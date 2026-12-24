//! Filter planning: streamed scans, index pushdown for single predicates,
//! AND driven by its smallest index range, OR-union and unique-`Eq` probes.

use rhypedb_engine::ReadSnapshot;
use rhypedb_engine::database::Database;
use rhypedb_engine::object::{Object, Value};

use super::and_driver::pick_driver;
use super::predicate::{evaluate_predicate, field_scalar_type, literal_to_value};
use super::ExecContext;
use crate::ast::{CompareOp, Literal, Predicate, Step};
use crate::error::{QueryError, QueryResult};

/// Walk every live object of `type_name` in bounded chunks (one MVCC
/// snapshot), keeping those matching `filter` — tested on a decode of just
/// the predicate's fields; only matches are decoded whole — and stopping
/// after `limit` kept objects. Peak memory is one chunk plus the result,
/// never the whole type.
///
/// Governor: rows examined are charged as they are walked. With no `limit`,
/// an over-budget type is refused up front (fail-closed, before decoding
/// anything), as an unbounded unindexed scan always was; with a `limit` the
/// walk is bounded by it and the running charge enforces the cap.
pub(super) fn stream_objects(
    ctx: &ExecContext<'_>,
    type_name: &str,
    filter: Option<(&Predicate, &[&str])>,
    limit: Option<usize>,
) -> QueryResult<Vec<Object>> {
    const CHARGE_EVERY: u64 = 256;
    let g = &ctx.governor;
    let db = ctx.db;
    if limit.is_none()
        && let Some(cap) = g.scan_cap()
    {
        // The count is bool-per-key (no object payloads), so this bounds peak
        // memory of an over-budget scan to the key-set — and it never truncates.
        let live = db.count_type(type_name)?;
        if live > cap as u64 {
            return Err(QueryError::ResourceLimitExceeded(format!(
                "query scans more than {cap} rows of type '{type_name}'; \
                 narrow it with an indexed filter or a smaller query"
            )));
        }
    }
    if limit == Some(0) {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    let mut uncharged = 0u64;
    db.for_each_raw_object(type_name, &db.read_snapshot(), |id, data| {
        uncharged += 1;
        if uncharged == CHARGE_EVERY {
            g.charge(uncharged)?;
            uncharged = 0;
        }
        let keep = match filter {
            None => true,
            Some((predicate, fields)) => {
                let probe = db.decode_object_projected(type_name, id, data, fields);
                evaluate_predicate(predicate, &probe.fields)
            }
        };
        if keep {
            out.push(db.decode_object(type_name, id, data));
            if limit.is_some_and(|n| out.len() >= n) {
                return Ok(false);
            }
        }
        Ok::<_, QueryError>(true)
    })?;
    g.charge(uncharged)?;
    Ok(out)
}

/// Recognize the shape `Filter(Compare { int_field, op, int_literal })` and
/// push it down to `Database::filter_scan` so storage can use the secondary
/// index (when available) or zone-prune blocks (when not). Returns
/// `Ok(Some(objects))` on match, `Ok(None)` if the predicate is too complex
/// for the fast path (And/Or, string compare, missing field, etc.) — in
/// which case the caller falls back to the full scan + filter.
///
/// `limit` is the caller's request to stop after N matches (typically
/// extracted from a trailing `.limit(N)` step). Best-effort.
pub(super) fn try_filter_scan(
    db: &Database,
    snapshot: &ReadSnapshot,
    type_name: &str,
    predicate: &Predicate,
    limit: Option<usize>,
) -> QueryResult<Option<Vec<Object>>> {
    let Predicate::Compare { field_path, op, value } = predicate else {
        return Ok(None);
    };
    // No nested field paths for now — only top-level field.
    if field_path.contains('.') {
        return Ok(None);
    }
    // Alias to disambiguate from the query crate's CompareOp imported via
    // `use crate::ast::*`. The engine re-exports the storage enum so this
    // crate doesn't need to depend on storage directly.
    use rhypedb_engine::CompareOp as StorageOp;
    let storage_op = match op {
        CompareOp::Eq => StorageOp::Eq,
        CompareOp::Ne => StorageOp::Ne,
        CompareOp::Lt => StorageOp::Lt,
        CompareOp::Le => StorageOp::Le,
        CompareOp::Gt => StorageOp::Gt,
        CompareOp::Ge => StorageOp::Ge,
    };
    // DateTime and Json fields don't fit the generic literal dispatch below
    // (their stored `Value` variant isn't one of int/string/bool/float):
    //   * Json — no total order; equality is handled by the full scan + the
    //     engine's `json_eq`. (Ordering is already rejected up front by
    //     `validate_predicate_for_type`.) Route to the full scan.
    //   * DateTime — push down to the *integer* `filter_scan` after coercing
    //     the literal to epoch-millis (DateTime shares the I64 ordered
    //     index/zone encoding). An int literal IS millis; an RFC 3339 string
    //     is parsed to millis. A malformed string — or any other literal kind
    //     — routes to the full scan, so `compare_values` owns those semantics
    //     (a malformed string matches nothing, identically) and there is one
    //     source of truth.
    if let Some(st) = field_scalar_type(db, type_name, field_path) {
        use rhypedb_schema::ScalarType as ST;
        match st {
            ST::Json => return Ok(None),
            ST::DateTime => {
                let millis = match value {
                    Literal::Int(i) => *i,
                    Literal::String(s) => {
                        match rhypedb_engine::object::datetime_millis_from_rfc3339(s) {
                            Ok(ms) => ms,
                            Err(_) => return Ok(None),
                        }
                    }
                    _ => return Ok(None),
                };
                return Ok(Some(db.filter_scan_at(
                    snapshot, type_name, field_path, storage_op, millis, limit,
                )?));
            }
            _ => {}
        }
    }
    // Every scalar-typed literal can route to a typed filter_scan; null
    // falls through. Bytes-indexed predicates don't have a query-language
    // form yet (no Bytes literal at the parser level) — engine API users
    // call `Database::filter_scan_bytes` directly.
    match value {
        Literal::Int(i) => Ok(Some(db.filter_scan_at(
            snapshot, type_name, field_path, storage_op, *i, limit,
        )?)),
        Literal::String(s) => Ok(Some(db.filter_scan_str_at(
            snapshot, type_name, field_path, storage_op, s, limit,
        )?)),
        Literal::Bool(b) => Ok(Some(db.filter_scan_bool_at(
            snapshot, type_name, field_path, storage_op, *b, limit,
        )?)),
        Literal::Float(f) => Ok(Some(db.filter_scan_float_at(
            snapshot, type_name, field_path, storage_op, *f, limit,
        )?)),
        // A raw JSON container literal has no typed pushdown; the full scan +
        // `compare_values` handles it. (DateTime fields were already pushed
        // down, and Json fields routed to `Ok(None)`, by the field-type guard
        // above; this arm only fires for a Json literal on some other field.)
        Literal::Json(_) => Ok(None),
        Literal::Null => Ok(None),
    }
}

/// The rows a planned filter returns, and the work it did to find them.
pub(super) struct Planned {
    /// The matching objects: in ascending id order, except from a single
    /// non-`==` comparison served by an index walk, which returns them in
    /// index-key order (by value, then id).
    pub objects: Vec<Object>,
    /// Rows and index entries read to produce them: every candidate object
    /// read from an index or a unique probe (matching or not), plus the index
    /// keys counted to choose an `AND`'s driving index. The governor charges
    /// this, so a query is charged for the work it really does.
    pub rows_read: u64,
}

impl Planned {
    /// Re-filter `candidates` (read at a cost of `candidates.len()` rows plus
    /// `counted` index keys) by the full predicate, in id order.
    fn refiltered(predicate: &Predicate, candidates: Vec<Object>, counted: u64) -> Planned {
        let rows_read = (candidates.len() as u64).saturating_add(counted);
        Planned {
            objects: refilter_and_sort(predicate, candidates),
            rows_read,
        }
    }
}

/// Rule-based access-path picker for a `Source::Filter`. Returns
/// `Ok(Some(objects))` when the filter can be served from a secondary / unique
/// index, or `Ok(None)` when the caller should do a full scan.
///
/// Strategies, most selective first:
///   * **single `Compare`** — a `@unique` equality is a ≤1-row `u:` point lookup;
///     otherwise the existing index/zone pushdown (`try_filter_scan`).
///   * **top-level `AND`** — a `@unique`-equality conjunct (≤1 row), else the
///     `@indexed` conjunct whose index range is smallest (measured from the
///     index keys, see `and_driver`); the FULL predicate is then re-filtered in
///     memory.
///   * **top-level `OR`** — when EVERY disjunct is index-eligible, the union of
///     each disjunct's matches (else a full scan).
///
/// Behavior-preserving by construction: every materialized branch produces a
/// SUPERSET of the result, re-filters by the full predicate, and restores
/// object-id order — so the output equals `the streamed full scan + evaluate_predicate`,
/// incl. a trailing `.limit`/`.offset`. One snapshot is pinned for the whole
/// filter, so a multi-scan plan (sizing then reading, or a union) is a single
/// point-in-time view.
pub(super) fn plan_filter_scan(
    db: &Database,
    type_name: &str,
    predicate: &Predicate,
    pushed_limit: Option<usize>,
) -> QueryResult<Option<Planned>> {
    // Pin ONE snapshot: every scan/probe below reads at the same point-in-time,
    // so a sized AND or a union can't blend several committed states.
    let snapshot = db.read_snapshot();

    // A single comparison: a @unique equality is the most selective path (≤1
    // row); otherwise the existing index/zone fast path (limit preserved).
    if matches!(predicate, Predicate::Compare { .. }) {
        if let Some(objs) = unique_eq_probe(db, &snapshot, type_name, predicate)? {
            return Ok(Some(Planned::refiltered(predicate, objs, 0)));
        }
        let scanned = try_filter_scan(db, &snapshot, type_name, predicate, pushed_limit)?;
        return Ok(scanned.map(|objects| Planned {
            rows_read: objects.len() as u64,
            objects,
        }));
    }

    // Dispatch on the predicate ROOT so the OR path isn't swallowed by the AND
    // flatten (and vice-versa).
    match predicate {
        Predicate::And(..) => {
            let mut conjuncts: Vec<&Predicate> = Vec::new();
            flatten_and(predicate, &mut conjuncts);
            plan_and(db, &snapshot, type_name, predicate, &conjuncts)
        }
        Predicate::Or(..) => {
            let mut disjuncts: Vec<&Predicate> = Vec::new();
            flatten_or(predicate, &mut disjuncts);
            plan_or_union(db, &snapshot, type_name, predicate, &disjuncts)
        }
        // `Compare` is handled above; `Contains` is never index-eligible
        // (substring has no ordered-key form) → full scan + in-memory filter.
        Predicate::Compare { .. } | Predicate::Contains { .. } => Ok(None),
    }
}

/// Plan a top-level `AND` (its flattened `conjuncts`). A `@unique` equality
/// conjunct (≤1 candidate) wins outright. Otherwise ONE index range drives:
/// the smallest among the `@indexed` conjuncts, measured by
/// [`pick_driver`] from the index keys (see `and_driver`). Only that range is
/// read; every other conjunct is checked per candidate by the full re-filter.
/// Each conjunct is a NECESSARY condition, so the driver's range is a SUPERSET
/// of the result that the re-filter narrows exactly — whichever is chosen.
///
/// No range is intersected with another: a second range is at least as large
/// as the driver's (it lost the race), so reading it costs more than checking
/// its conjunct on the driver's candidates, which are decoded anyway.
pub(super) fn plan_and(
    db: &Database,
    snapshot: &ReadSnapshot,
    type_name: &str,
    predicate: &Predicate,
    conjuncts: &[&Predicate],
) -> QueryResult<Option<Planned>> {
    // 1) A @unique-equality conjunct yields ≤1 candidate — unbeatable.
    for c in conjuncts {
        if let Some(objs) = unique_eq_probe(db, snapshot, type_name, c)? {
            return Ok(Some(Planned::refiltered(predicate, objs, 0)));
        }
    }

    // 2) The smallest @indexed range drives, scanned UNBOUNDED so the candidate
    //    set is complete: the residual conjuncts filter it afterwards, so a
    //    limit on the driver alone could cut rows the residual keeps.
    let generators: Vec<(u8, &Predicate)> = conjuncts
        .iter()
        .filter_map(|c| conjunct_index_generator(db, type_name, c))
        .collect();
    let Some(driver) = pick_driver(db, snapshot, type_name, &generators)? else {
        return Ok(None);
    };
    let Some(candidates) = try_filter_scan(db, snapshot, type_name, driver.conjunct, None)? else {
        // Defensive: e.g. a malformed RFC 3339 DateTime literal pushes nothing.
        return Ok(None);
    };
    Ok(Some(Planned::refiltered(
        predicate,
        candidates,
        driver.entries_read,
    )))
}

/// Plan a top-level `OR` (its flattened `disjuncts`) as a UNION of per-disjunct
/// index scans — but only when EVERY disjunct is index-eligible. If any disjunct
/// would need a full scan (non-indexed field, nested And/Or, Ne, Json/Null,
/// etc.), a row matching ONLY that disjunct could be missed, so we bail to the
/// full scan (`Ok(None)`).
pub(super) fn plan_or_union(
    db: &Database,
    snapshot: &ReadSnapshot,
    type_name: &str,
    predicate: &Predicate,
    disjuncts: &[&Predicate],
) -> QueryResult<Option<Planned>> {
    if disjuncts.len() < 2 {
        return Ok(None);
    }
    let mut unioned: Vec<Object> = Vec::new();
    for d in disjuncts {
        // A @unique-equality disjunct (≤1 row).
        if let Some(objs) = unique_eq_probe(db, snapshot, type_name, d)? {
            unioned.extend(objs);
            continue;
        }
        // An @indexed-generator disjunct (Eq / range).
        if conjunct_index_generator(db, type_name, d).is_some() {
            match try_filter_scan(db, snapshot, type_name, d, None)? {
                Some(objs) => unioned.extend(objs),
                None => return Ok(None), // defensive: eligible but unpushable
            }
            continue;
        }
        // Ineligible disjunct → can't union soundly.
        return Ok(None);
    }
    // `unioned` ⊇ result (the union of each disjunct's matches). Re-filter the
    // full predicate, dedup by id (an object can match several disjuncts), sort.
    Ok(Some(Planned::refiltered(predicate, unioned, 0)))
}

/// If `compare` is `field == value` on a `@unique`, non-float, non-Json field
/// whose literal coerces to a non-null Value, return the ≤1 matching object via
/// the `u:` index. `Ok(None)` when it's not a usable unique-equality probe
/// (wrong op/type, not unique, Null/uncoercible literal).
///
/// The CALLER must still re-filter the full predicate over the returned object:
/// a `@unique` field updated to Null leaves a stale `u:` entry, and the probe is
/// often only one conjunct/disjunct of a larger predicate.
pub(super) fn unique_eq_probe(
    db: &Database,
    snapshot: &ReadSnapshot,
    type_name: &str,
    compare: &Predicate,
) -> QueryResult<Option<Vec<Object>>> {
    let Predicate::Compare { field_path, op, value } = compare else {
        return Ok(None);
    };
    if !matches!(op, CompareOp::Eq) || field_path.contains('.') {
        return Ok(None);
    }
    if !db.is_field_unique(type_name, field_path) {
        return Ok(None);
    }
    use rhypedb_schema::ScalarType as ST;
    let Some(st) = field_scalar_type(db, type_name, field_path) else {
        return Ok(None);
    };
    // Float Eq: the `u:` bytes for -0.0 differ from +0.0, but `compare_values`
    // treats them equal → a probe could MISS a stored -0.0. Json: serialized-byte
    // equality may diverge from `json_eq`. Both stay on the full-scan path.
    if !matches!(
        &st,
        ST::String | ST::U32 | ST::U64 | ST::I32 | ST::I64 | ST::DateTime | ST::Bool
    ) {
        return Ok(None);
    }
    // Coerce the literal to the field's declared Value so the probe's index bytes
    // match what was written. A coercion error (type mismatch) or a Null value
    // means "not a usable unique probe".
    let Ok(coerced) = literal_to_value(value, Some(st)) else {
        return Ok(None);
    };
    if matches!(coerced, Value::Null) {
        return Ok(None);
    }
    let found = db.find_by_unique_at(snapshot, type_name, field_path, &coerced)?;
    Ok(Some(found.into_iter().collect()))
}

/// Re-filter `candidates` (a superset of the result) by the FULL predicate, then
/// restore object-id order and dedup by id. Shared by every materialized planner
/// branch so each is a drop-in for `the streamed full scan + evaluate_predicate` (the
/// index yields value order, and a union can repeat an object across disjuncts).
pub(super) fn refilter_and_sort(predicate: &Predicate, mut candidates: Vec<Object>) -> Vec<Object> {
    for obj in &mut candidates {
        obj.ensure_fields_deserialized();
    }
    let mut result: Vec<Object> = candidates
        .into_iter()
        .filter(|obj| evaluate_predicate(predicate, &obj.fields))
        .collect();
    result.sort_by_key(|obj| obj.id);
    result.dedup_by_key(|obj| obj.id);
    result
}

/// Collect the top-level AND conjuncts of `predicate`, flattening nested ANDs.
/// A `Compare` or an `Or(..)` subtree is one opaque conjunct (the latter is
/// never an index generator but is still enforced by the in-memory re-filter).
pub(super) fn flatten_and<'a>(predicate: &'a Predicate, out: &mut Vec<&'a Predicate>) {
    match predicate {
        Predicate::And(left, right) => {
            flatten_and(left, out);
            flatten_and(right, out);
        }
        other => out.push(other),
    }
}

/// Collect the top-level OR disjuncts of `predicate`, flattening nested ORs.
/// A `Compare` or an `And(..)` subtree is one opaque disjunct.
pub(super) fn flatten_or<'a>(predicate: &'a Predicate, out: &mut Vec<&'a Predicate>) {
    match predicate {
        Predicate::Or(left, right) => {
            flatten_or(left, out);
            flatten_or(right, out);
        }
        other => out.push(other),
    }
}

/// If `conjunct` is a `Compare` that can drive a genuine secondary-index probe,
/// return `(selectivity_rank, conjunct)` — lower rank = likelier more selective
/// (non-`Bool` `Eq` = 0, range = 1, `Bool` `Eq` = 2). Otherwise `None`. Excludes:
///   * nested field paths (`a.b`) — no index pushdown form;
///   * `Ne` — matches most rows, a poor narrowing term;
///   * non-`@indexed` fields — `filter_scan` would do a zone/full scan, not an
///     index scan, so pushing gains nothing over the residual filter;
///   * `Null`/`Json`/`*` literals — no typed pushdown;
///   * literal/field type mismatches and out-of-domain literals — `is_field_indexed`
///     is membership-only, so a mismatched literal (e.g. an `Int` against an
///     `@indexed String`) or an out-of-range int (e.g. a negative literal against
///     a `u32`) would silently route `filter_scan` to its non-index fallback (a
///     full scan). We admit a literal only when it matches the field's scalar
///     type AND fits its domain the way `try_filter_scan`/`filter_scan` route it,
///     guaranteeing the index path is actually taken.
///
/// Float comparisons are admitted, `Eq` included: `-0.0` and `+0.0` have
/// different index keys but compare equal, and `filter_scan_float_at` bounds a
/// zero target so its walk returns exactly the rows `compare_values` keeps.
pub(super) fn conjunct_index_generator<'a>(
    db: &Database,
    type_name: &str,
    conjunct: &'a Predicate,
) -> Option<(u8, &'a Predicate)> {
    let Predicate::Compare {
        field_path,
        op,
        value,
    } = conjunct
    else {
        return None;
    };
    if field_path.contains('.') || matches!(op, CompareOp::Ne) {
        return None;
    }
    if !db.is_field_indexed(type_name, field_path) {
        return None;
    }
    use rhypedb_schema::ScalarType as ST;
    let st = field_scalar_type(db, type_name, field_path)?;
    let hits_index = match (&st, value) {
        // Integer fields: the literal must fit the declared width, or
        // `filter_scan` takes its out-of-range fallback (a full scan).
        (ST::U32, Literal::Int(i)) => (0..=u32::MAX as i64).contains(i),
        (ST::U64, Literal::Int(i)) => *i >= 0,
        (ST::I32, Literal::Int(i)) => (i32::MIN as i64..=i32::MAX as i64).contains(i),
        (ST::I64, Literal::Int(_)) => true,
        // DateTime shares the i64 ordered encoding; an int literal IS millis and
        // an RFC 3339 string is coerced to millis by `try_filter_scan`.
        (ST::DateTime, Literal::Int(_) | Literal::String(_)) => true,
        (ST::String, Literal::String(_)) => true,
        (ST::Bool, Literal::Bool(_)) => true,
        (ST::F32 | ST::F64, Literal::Float(_)) => true,
        _ => false,
    };
    if !hits_index {
        return None;
    }
    // Selectivity rank: equality is usually the most selective, EXCEPT on a
    // 2-valued `Bool` — rank that LAST. An AND drives from the range it MEASURES
    // smallest (`and_driver::pick_driver`); the rank only breaks ties between
    // equal sizes and orders ranges whose size can't be measured. Every choice
    // is a correct superset, so it never affects results.
    let rank = match (op, &st) {
        (CompareOp::Eq, ST::Bool) => 2,
        (CompareOp::Eq, _) => 0,
        _ => 1, // ranges Lt/Le/Gt/Ge (Ne already excluded above)
    };
    Some((rank, conjunct))
}

/// If the query's first step is `.limit(N)`, return `Some(N)` so the filter
/// scan can stop after N matches.
///
/// Sound under the language's sequential pipeline semantics: a trailing
/// `.offset(M)` after the limit can't occur, because the parser rejects
/// `.limit(...).offset(...)` (offset must precede limit). A *leading*
/// `.offset(M)` instead makes `steps.first()` an `Offset`, so this returns
/// `None` and no limit is pushed. Steps that only shrink/transform the result
/// after a leading limit (a further filter or traverse) still honor the cap,
/// since the scan already returned at most N rows.
pub(super) fn leading_limit(steps: &[Step]) -> Option<usize> {
    match steps.first()? {
        Step::Limit { count } => Some(*count),
        _ => None,
    }
}
