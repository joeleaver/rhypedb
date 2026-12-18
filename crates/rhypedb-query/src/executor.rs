use std::collections::HashMap;

use bytes::Bytes;
use rhypedb_engine::database::Database;
use rhypedb_engine::object::Object;
use rhypedb_engine::vectorizer::Vectorizer;
use rhypedb_engine::{EngineError, EngineResult};

use crate::ast::*;
use crate::error::{QueryError, QueryResult};
use crate::governor::Governor;

mod and_driver;
mod id_set;
mod mutate;
mod ordered;
mod planner;
mod predicate;
mod relation_field;
mod search;
mod source;
mod step;
mod txn;
use mutate::WriteGuard;
use search::{run_matches, run_similar};
use source::execute_source;
use step::execute_step;
pub use txn::{execute_statement, execute_transaction, TxnOpOutput, TxnOutput};

/// Result of executing a query (intermediate or terminal).
///
/// `IdSet` is the streaming traversal variant: between `Step::Traverse` hops we
/// carry just (type, ids) and skip the per-object deserialize entirely. Every
/// step that doesn't need field data (Update, Delete, Link, Unlink, Limit,
/// Offset) consumes IdSet directly; only Filter materializes. The terminal
/// `execute()` call collapses any remaining IdSet to Objects so server
/// response code and tests see the same shape they always have.
///
/// `IdSetWithFields` extends IdSet for the inverse-traversal fusion path:
/// the reverse-edge index in this DB stores the source object's effective
/// fields as the entry value. After an inverse traversal we carry both the
/// dedup'd source ids AND those carried FieldMaps. A subsequent forward-1:1
/// `.field` traversal can then satisfy itself by reading the target id out
/// of those FieldMaps — saving a per-source forward-edge prefix scan, which
/// is the hot path that dominates multi-hop traversal at scale.
/// The score(s) of one row of a ranked result. `score` is always on the
/// step's own, stable scale — BM25 for `.matches` (higher is better), the
/// index distance under the field's metric for `.similar` (lower is closer)
/// — regardless of any reranking. `rerank_score` is the cross-encoder's
/// relevance (higher is better), present only on rows the cross-encoder
/// actually scored (a text `.similar` with `[vectorizer] cross_encoder` on,
/// the reranker loaded, and the object's source text readable). Rows are in
/// rank order either way: by `rerank_score` where the cross-encoder ran,
/// else by `score`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RowScore {
    pub score: f32,
    pub rerank_score: Option<f32>,
}

impl RowScore {
    pub fn plain(score: f32) -> Self {
        Self { score, rerank_score: None }
    }
}

#[derive(Debug)]
pub enum QueryOutput {
    /// A list of objects (from get, filter, scan_type, materialized traversal).
    Objects(Vec<Object>),

    /// A single created/updated object.
    Single(Object),

    /// Void result (delete, link, unlink).
    Done,

    /// A RANKED list with a per-row [`RowScore`] (`.matches` BM25, `.similar`
    /// distance, plus the cross-encoder's relevance when it ran), in rank
    /// order. Reaches the wire as `RESP_SCORED` / `RESP_RERANKED` and as
    /// `"score"` (+ `"rerank_score"`) on each JSON object. Downstream
    /// `filter`/`limit`/`offset` keep the scores; a traversal or mutation
    /// collapses it to ids like `Objects`.
    Scored(Vec<(Object, RowScore)>),

    /// A dedup'd set of (type_name, ids) carried between traversal hops. Never
    /// reaches the wire — terminal-materialized in `execute()`.
    IdSet { type_name: String, ids: Vec<u64> },

    /// Like IdSet, but also carries per-id source fields (as raw
    /// serialized-FieldMap bytes) produced by an inverse traversal's
    /// covering reverse-edge values. Consumed by a subsequent forward-1:1
    /// traversal to skip the edge scan — the fusion path extracts the next
    /// hop's target id via `find_u64_field_in_raw` without building a
    /// HashMap. Falls back to plain IdSet semantics for any downstream step
    /// that doesn't take advantage of the fields; `Filter` / terminal
    /// materialize call `deserialize_fields` lazily.
    IdSetWithFields {
        type_name: String,
        items: Vec<(u64, Bytes)>,
    },

    /// One page of an ordered set (`.order_by(...)`), in order, and the
    /// cursor (for `.after(...)`) of the next page, or `None` when no row
    /// follows. Always terminal: `.order_by` ends a pipeline. Reaches the
    /// wire as `RESP_PAGE` and as `"next_cursor"` in JSON.
    Page {
        objects: Vec<Object>,
        next_cursor: Option<String>,
    },

    /// A committed `transaction { ... }` (see [`execute_statement`]): its
    /// version and one result per operation. Never produced by [`execute`].
    Transaction(TxnOutput),
}

/// Context for query execution.
pub struct ExecContext<'a> {
    pub db: &'a Database,
    pub vectorizer: Option<&'a Vectorizer>,
    /// Server-wide default HNSW search width (`ef`) for `.similar` queries that
    /// omit an explicit `ef:`. `None` = use the engine's per-shape heuristic. An
    /// explicit per-query `ef:` always wins. The server sets this from
    /// `RHYPEDB_EF`; embedded/library callers leave it `None`.
    pub default_ef: Option<usize>,
    /// Server-wide default rerank pool size for `.similar` queries that omit an
    /// explicit `rerank:`. `None` (or `Some(0)`) = no full-precision rerank by
    /// default. An explicit per-query `rerank:` — including `rerank: 0` (off) —
    /// always wins. The server sets this from `RHYPEDB_RERANK`.
    pub default_rerank: Option<usize>,
    /// Per-query resource governor (row/depth/result/wall-clock caps + `.limit`/`k`
    /// clamps). [`Governor::disabled`] for embedded/library callers (the default);
    /// the server arms it from `RHYPEDB_MAX_QUERY_*`. See [`crate::governor`].
    pub governor: Governor,
    /// The verified end-user identity for this query (P4). The **anonymous** principal for
    /// embedded/library callers and for any request without a valid token — which, under a rules
    /// program, is subject to default-deny (never fail-open). See [`crate::authz`].
    pub principal: rhypedb_authz::Principal,
    /// The compiled default-deny security-rules program, or `None` = **authz disabled**: the
    /// executor takes its exact pre-P4 path (no gate, no principal check), so every rules-off
    /// deployment is byte-unchanged. `Some` ⇒ create/write/read are gated (P0-DBA-1).
    pub rules: Option<std::sync::Arc<rhypedb_authz::RulesProgram>>,
    /// The write origin to stamp on every change event this query's writes produce — the
    /// `origin` the engine's `*_with_origin` verbs take: creates (`create`, `create_batch`),
    /// `.update()` and `.delete()` (with every cascaded delete), and `.link()`/`.unlink()` (the
    /// source's edge event and each `@inverse` target's); a read-only query ignores it. `None`
    /// (the default) is an untagged write. It is an opaque loop-breaker tag chosen by the
    /// caller, never an identity: it plays no part in authorization.
    pub origin: Option<u64>,
}

impl<'a> ExecContext<'a> {
    /// A context with no server-wide vector-search defaults and the governor
    /// disabled: `.similar` queries fall back to the engine's per-shape `ef`/
    /// `rerank` heuristics, and no resource caps apply. Server callers construct
    /// this then set `default_ef`/`default_rerank` and `governor` from config.
    pub fn new(db: &'a Database, vectorizer: Option<&'a Vectorizer>) -> Self {
        Self {
            db,
            vectorizer,
            default_ef: None,
            default_rerank: None,
            governor: Governor::disabled(),
            principal: rhypedb_authz::Principal::anonymous(),
            rules: None,
            origin: None,
        }
    }
}

/// Execute a parsed query against the database.
pub fn execute(ctx: &ExecContext<'_>, query: &Query) -> QueryResult<QueryOutput> {
    let result = match query.steps.iter().position(|s| matches!(s, Step::OrderBy { .. })) {
        Some(at) => ordered::execute_ordered(ctx, query, at)?,
        None => run_pipeline(ctx, query, query.steps.len())?.0,
    };
    finish(ctx, result)
}

/// Run the source and `query.steps[..end]`. Returns the result and whether
/// it may hold rows not yet checked against the read rule.
fn run_pipeline(ctx: &ExecContext<'_>, query: &Query, end: usize) -> QueryResult<(QueryOutput, bool)> {
    let steps = &query.steps[..end];
    // Bare `Type.similar(...)` is a global vector search. Handle it before the
    // generic source scan: `Source::All` would otherwise materialize the entire
    // type just to build an all-permissive candidate set, turning an O(k) k-NN
    // lookup into an O(type-size) scan.
    let (mut result, first_step) = match (&query.source, steps.first()) {
        // Not under rules: the global HNSW top-k would be cut before the read rule, so hidden
        // rows could crowd readable ones out (and the count would leak). Under rules a bare
        // `.similar` runs over the readable rows of the type, via the generic source + filter.
        (
            Source::All { type_name },
            Some(Step::Similar { field_name, query: sq, k, ef, rerank }),
        ) if ctx.rules.is_none() => (
            run_similar(ctx, type_name, field_name, sq, *k, None, *ef, *rerank)?,
            1,
        ),
        // Same for a bare `Type.matches(...)`: a global full-text search reads
        // only the query terms' postings, never the whole type. (Under rules it
        // ranks only the readable candidates — see `run_matches`.)
        (Source::All { type_name }, Some(Step::Matches { field_name, query: text, k })) => {
            (run_matches(ctx, type_name, field_name, text, *k, None)?, 1)
        }
        _ => (execute_source(ctx, &query.source, steps)?, 0),
    };

    // Governor: bound the wall-clock and the traversal depth as the pipeline runs.
    // `depth` counts relationship hops (`Step::Traverse`), whose chained fan-out is
    // the multiplicative-cost risk; the deadline is re-checked before every step so
    // a long-running pipeline fails closed between stages (each step's inner loops
    // also charge rows, which re-checks the deadline in bulk).
    let mut depth = 0usize;
    // A point source (`get(id)`, `get_many([ids])`, a create) inspects no data, so a write step
    // straight after it gates the named objects themselves — delete/update need not imply read,
    // as in Firestore.
    let point_source = matches!(
        query.source,
        Source::Get { .. }
            | Source::GetMany { .. }
            | Source::Create { .. }
            | Source::CreateBatch { .. }
    );
    // Whether `result` may hold rows not yet checked against the read rule: the source's rows,
    // and whatever a traversal or a mutation brings in. `filter`/`limit`/`offset` only drop
    // rows, and a ranked step only ranks rows that were already readable, so their output needs
    // no second pass.
    // (A bare `Type.matches` fast path already ranked only readable rows.)
    let mut unfiltered = first_step == 0;
    for (i, step) in steps.iter().enumerate().skip(first_step) {
        ctx.governor.check_deadline()?;
        if matches!(step, Step::Traverse { .. }) {
            depth += 1;
            ctx.governor.check_depth(depth)?;
        }
        // P4 read authz, per stage: the step sees only rows the principal may read (no-op when
        // rules are off). See `authz::read_filter_stage`.
        if ctx.rules.is_some() && unfiltered && !(i == 0 && point_source && step.is_write()) {
            result = crate::authz::read_filter_stage(ctx, result)?;
            unfiltered = false;
        }
        // A write re-checks the predicates that selected its objects, inside
        // each object's own transaction (compare-and-set; see `mutate`).
        let guard = if step.is_write() {
            mutate::write_guard(&query.source, &steps[..i])
        } else {
            WriteGuard::Point
        };
        result = execute_step(ctx, result, step, &query.source, &guard)?;
        if !matches!(
            step,
            Step::Filter { .. } | Step::Limit { .. } | Step::Offset { .. } | Step::Matches { .. } | Step::Similar { .. }
        ) {
            unfiltered = true;
        }
    }

    Ok((result, unfiltered))
}

/// Shape a pipeline's result for the caller: materialize a streaming id set,
/// strip cover bookkeeping, apply the read rule, enforce the result-row cap.
fn finish(ctx: &ExecContext<'_>, mut result: QueryOutput) -> QueryResult<QueryOutput> {
    // Streaming-traversal: if the pipeline ended on an `IdSet` or
    // `IdSetWithFields`, materialize it to `Objects` so callers (server
    // response, tests) see the historical shape. This is the only `get`
    // cost we still pay for those IDs.
    match result {
        QueryOutput::IdSet { type_name, ids } => {
            // The final id set is about to be returned — enforce the result-row
            // ceiling before paying the per-id `get` to materialize it.
            ctx.governor.check_result_rows(ids.len())?;
            ctx.governor.charge(ids.len() as u64)?;
            result = QueryOutput::Objects(materialize_ids(ctx.db, &type_name, &ids)?);
        }
        QueryOutput::IdSetWithFields { type_name, items } => {
            // Terminal materialize: ignore the carried raw bytes (would only
            // hold edge_fields, not the target's object fields) and probe the
            // LSM for the full Object data.
            ctx.governor.check_result_rows(items.len())?;
            ctx.governor.charge(items.len() as u64)?;
            let ids: Vec<u64> = items.into_iter().map(|(id, _)| id).collect();
            result = QueryOutput::Objects(materialize_ids(ctx.db, &type_name, &ids)?);
        }
        _ => {}
    }
    if let QueryOutput::Objects(objs) | QueryOutput::Page { objects: objs, .. } = &mut result {
        strip_cover_internals(ctx.db, objs);
    }

    // P4 read authz: filter the terminal result through the `read` rule (no-op when rules are off);
    // every intermediate stage was filtered on the way in above.
    // Applies to EVERY returned object shape — Objects AND a mutation's returned Single/post-image —
    // because any object surfaced to the caller is a read: a create/update that returns a row the
    // principal may not read must not leak it (a denied Single collapses to void). Denied rows are
    // dropped (Firestore semantics), so a point-`get` of an unreadable id returns an empty result.
    if ctx.rules.is_some() {
        // The terminal check is per-row work like any other stage's.
        match &result {
            QueryOutput::Objects(o) => ctx.governor.charge(o.len() as u64)?,
            QueryOutput::Scored(r) => ctx.governor.charge(r.len() as u64)?,
            _ => {}
        }
        result = crate::authz::apply_read_filter(ctx, result)?;
        ctx.governor.check_exhausted()?;
    }

    // A pipeline that produced `Objects` directly (filter, scan, similar, get)
    // rather than a streaming IdSet still owes the result-row ceiling.
    match &result {
        QueryOutput::Objects(objs) => ctx.governor.check_result_rows(objs.len())?,
        QueryOutput::Scored(rows) => ctx.governor.check_result_rows(rows.len())?,
        QueryOutput::Page { objects, .. } => ctx.governor.check_result_rows(objects.len())?,
        _ => {}
    }

    Ok(result)
}

/// Remove the bookkeeping a covered object carries from the result. 1:1
/// fusion builds an Object straight from a peer's cover blob, and a cover of
/// an object with to-one relations has that object's own peers nested inside
/// it (`<rel>` ids plus `<rel>__cover` / `<rel>__cover_v`), for a further hop
/// to fuse through. Once the pipeline ends they are internal state: a row
/// must hold the same fields whether it came from a cover or from `o:`.
///
/// A row keeps exactly its type's declared stored fields: relation names and
/// any name the type no longer declares (a relation's pre-rename name nested
/// in an older copy, say) are dropped. The check walks the stored names in
/// place, so a blob that holds only declared fields keeps its zero-copy path.
fn strip_cover_internals(db: &Database, objs: &mut [Object]) {
    let mut plain: HashMap<String, Option<Vec<String>>> = HashMap::new();
    for obj in objs.iter_mut() {
        let Some(raw) = &obj.raw_fields else { continue };
        let keep = plain.entry(obj.type_name.clone()).or_insert_with(|| {
            let schema = db.schema();
            // Only a to-one relation's target is ever copied into a cover, so
            // only rows of such a type can come from one; any other type's
            // rows are plain `o:` reads and skip the check entirely.
            let copied = schema.types.values().any(|t| {
                t.fields.iter().any(|f| {
                    matches!(&f.field_type, rhypedb_schema::FieldType::Relation(r)
                        if !r.is_many && r.target_type == obj.type_name)
                        && f.inverse().is_none()
                })
            });
            if !copied {
                return None;
            }
            schema.get_type(&obj.type_name).map(|td| {
                td.fields
                    .iter()
                    .filter(|f| !matches!(&f.field_type, rhypedb_schema::FieldType::Relation(_)))
                    .map(|f| f.name.clone())
                    .collect()
            })
        });
        // A type never copied, or one the schema doesn't know, is left as
        // stored (never emptied).
        let Some(keep) = keep else { continue };
        let mut foreign = false;
        rhypedb_engine::object::for_each_raw_field(raw, |name, _, _| {
            foreign = !keep.iter().any(|k| k.as_bytes() == name);
            !foreign
        });
        if !foreign {
            continue;
        }
        let mut fields = rhypedb_engine::object::deserialize_fields(raw);
        fields.retain(|name, _| keep.iter().any(|k| k == name));
        obj.fields = fields;
        obj.raw_fields = None;
    }
}

/// Read the type_name from any QueryOutput shape, without consuming it.
/// Used by `Step::Traverse` to look up schema metadata before deciding
/// whether to take the fusion fast-path or the streaming path.
fn output_type_name(output: &QueryOutput, source: &Source) -> Option<String> {
    match output {
        QueryOutput::IdSet { type_name, .. } => Some(type_name.clone()),
        QueryOutput::IdSetWithFields { type_name, .. } => Some(type_name.clone()),
        QueryOutput::Single(obj) => Some(obj.type_name.clone()),
        QueryOutput::Objects(objs) => objs
            .first()
            .map(|o| o.type_name.clone())
            .or_else(|| source_type_name(source)),
        QueryOutput::Scored(rows) => rows
            .first()
            .map(|(o, _)| o.type_name.clone())
            .or_else(|| source_type_name(source)),
        QueryOutput::Page { objects, .. } => objects
            .first()
            .map(|o| o.type_name.clone())
            .or_else(|| source_type_name(source)),
        QueryOutput::Done => source_type_name(source),
        // A transaction is a whole statement, never a pipeline stage.
        QueryOutput::Transaction(_) => None,
    }
}

/// Pull (type_name, ids) from any QueryOutput shape.
///
/// IdSet/IdSetWithFields: zero-copy. Objects/Single: extract `(type, id)`
/// pairs without touching field data. Done: empty set, type derived from
/// `source`.
fn ids_from_output(
    output: QueryOutput,
    source: &Source,
) -> QueryResult<(String, Vec<u64>)> {
    match output {
        QueryOutput::IdSet { type_name, ids } => Ok((type_name, ids)),
        QueryOutput::IdSetWithFields { type_name, items } => {
            Ok((type_name, items.into_iter().map(|(id, _)| id).collect()))
        }
        QueryOutput::Single(obj) => Ok((obj.type_name, vec![obj.id])),
        QueryOutput::Objects(objs) | QueryOutput::Page { objects: objs, .. } => {
            // Empty: derive type from source for a sensible error/no-op shape.
            if objs.is_empty() {
                let t = source_type_name(source).unwrap_or_default();
                return Ok((t, Vec::new()));
            }
            let type_name = objs[0].type_name.clone();
            let ids: Vec<u64> = objs.into_iter().map(|o| o.id).collect();
            Ok((type_name, ids))
        }
        QueryOutput::Scored(rows) => {
            if rows.is_empty() {
                let t = source_type_name(source).unwrap_or_default();
                return Ok((t, Vec::new()));
            }
            let type_name = rows[0].0.type_name.clone();
            let ids: Vec<u64> = rows.into_iter().map(|(o, _)| o.id).collect();
            Ok((type_name, ids))
        }
        QueryOutput::Done => {
            let t = source_type_name(source).unwrap_or_default();
            Ok((t, Vec::new()))
        }
        QueryOutput::Transaction(_) => Err(QueryError::Type(
            "internal: a transaction result is not a pipeline stage".into(),
        )),
    }
}

fn source_type_name(source: &Source) -> Option<String> {
    match source {
        Source::Get { type_name, .. }
        | Source::GetMany { type_name, .. }
        | Source::Filter { type_name, .. }
        | Source::Create { type_name, .. }
        | Source::CreateBatch { type_name, .. }
        | Source::All { type_name } => Some(type_name.clone()),
    }
}

/// Bulk materialize a list of IDs into Objects. Uses the engine's batched
/// `get_many_lazy` so each Object carries `raw_fields = Some(bytes)` — the
/// wire encoder ships the stored payload directly, skipping
/// `deserialize_fields` + HashMap construction + drop for objects that flow
/// straight from LSM to the TCP response. Consumers that read `obj.fields`
/// (Filter predicate, HTTP/JSON path) call `ensure_fields_deserialized`
/// first.
fn materialize_ids(db: &Database, type_name: &str, ids: &[u64]) -> QueryResult<Vec<Object>> {
    Ok(db.get_many_lazy(type_name, ids)?)
}

/// The object a point read found, or `None` if there is none (any more). Any
/// other failure is an error: it must not pass for a missing object.
pub(crate) fn if_found(read: EngineResult<Object>) -> QueryResult<Option<Object>> {
    match read {
        Ok(object) => Ok(Some(object)),
        Err(EngineError::ObjectNotFound { .. }) => Ok(None),
        Err(e) => Err(e.into()),
    }
}

fn extract_objects(output: QueryOutput) -> QueryResult<Vec<Object>> {
    match output {
        QueryOutput::Objects(objs) | QueryOutput::Page { objects: objs, .. } => Ok(objs),
        QueryOutput::Scored(rows) => Ok(rows.into_iter().map(|(o, _)| o).collect()),
        QueryOutput::Single(obj) => Ok(vec![obj]),
        QueryOutput::Done => Ok(Vec::new()),
        QueryOutput::Transaction(_) => Err(QueryError::Type(
            "internal: a transaction result is not a pipeline stage".into(),
        )),
        QueryOutput::IdSet { .. } | QueryOutput::IdSetWithFields { .. } => {
            Err(QueryError::Type(
                "internal: extract_objects called on IdSet variant — should have \
                 been materialized first via ids_from_output or the terminal materialize"
                    .into(),
            ))
        }
    }
}

#[cfg(test)]
mod tests;
