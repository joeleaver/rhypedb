use super::*;
use crate::executor::planner::{conjunct_index_generator, plan_filter_scan, unique_eq_probe};
use crate::executor::predicate::evaluate_predicate;

// ===== Query plan picker (AND-conjunct index pushdown) =====
//
// The planner must be behavior-preserving: every query returns exactly the
// rows (and, for the AND path, the object-id order) that
// `the streamed full scan + evaluate_predicate` would. These tests compare the
// live `execute` path against an independent full-scan oracle across many
// predicate shapes — including the counterexamples the design review raised:
// value-order vs id-order under `.limit`, non-selective indexed conjuncts
// past the probe cap, absent/null fields, and `Ne` residuals.

fn planner_db(dir: &std::path::Path) -> std::sync::Arc<Database> {
    let schema = parse_schema(
        r#"
            type Person {
                name: String
                slug: String @unique
                age: u32 @indexed
                score: f64 @indexed
                active: Bool @indexed
                country: String @indexed
                nick: String
                rank: i64
            }
            "#,
    )
    .unwrap();
    Database::open(schema, dir).unwrap()
}

/// Insert a Person. `country`/`nick` = `None` omits the field entirely
/// (absent), exercising the null/absent comparison semantics. Returns its id.
#[allow(clippy::too_many_arguments)]
fn person(
    db: &Database,
    name: &str,
    age: u32,
    score: f64,
    active: bool,
    country: Option<&str>,
    nick: Option<&str>,
    rank: i64,
) -> u64 {
    let mut f = FieldMap::new();
    f.insert("name".into(), Value::String(name.into()));
    // slug = name (the names in each test dataset are unique).
    f.insert("slug".into(), Value::String(name.into()));
    f.insert("age".into(), Value::U32(age));
    f.insert("score".into(), Value::F64(score));
    f.insert("active".into(), Value::Bool(active));
    if let Some(c) = country {
        f.insert("country".into(), Value::String(c.into()));
    }
    if let Some(n) = nick {
        f.insert("nick".into(), Value::String(n.into()));
    }
    f.insert("rank".into(), Value::I64(rank));
    db.create("Person", f).unwrap().id
}

fn seed_people(db: &Database) {
    // Insertion (= id) order deliberately DIFFERS from age order, so an
    // index (value-ordered) scan that forgot to restore id order would be
    // caught by the `.limit` parity test below.
    // name, age, score, active, country,    nick,     rank
    person(db, "Ann", 50, 1.5, true, Some("US"), Some("a"), 10);
    person(db, "Bob", 20, 2.5, true, Some("US"), None, 20);
    person(db, "Cy", 60, 3.5, true, Some("CA"), Some("c"), 30);
    person(db, "Dee", 30, 4.5, true, Some("US"), Some("d"), 40);
    person(db, "Eve", 70, 5.5, false, Some("CA"), None, 50);
    person(db, "Fay", 30, 2.5, true, None, Some("f"), 60); // country absent
    person(db, "Gus", 40, 9.9, false, Some("UK"), Some("g"), 70);
    person(db, "Hal", 20, 1.5, true, Some("US"), Some("h"), 80);
}

/// Full-scan oracle: ids (ascending) where `evaluate_predicate` holds —
/// exactly the baseline the planner must reproduce.
fn oracle_ids(db: &Database, predicate: &Predicate) -> Vec<u64> {
    // The oracle wants the full unbounded scan (the governor-disabled shape).
    let mut all = db.scan_type("Person").unwrap();
    for o in &mut all {
        o.ensure_fields_deserialized();
    }
    let mut ids: Vec<u64> = all
        .into_iter()
        .filter(|o| evaluate_predicate(predicate, &o.fields))
        .map(|o| o.id)
        .collect();
    ids.sort_unstable();
    ids
}

fn predicate_of(filter_query: &str) -> Predicate {
    match parse_query(filter_query).unwrap().source {
        Source::Filter { predicate, .. } => predicate,
        other => panic!("expected a filter source, got {other:?}"),
    }
}

fn exec_ids(ctx: &ExecContext<'_>, query: &str) -> Vec<u64> {
    match execute(ctx, &parse_query(query).unwrap()).unwrap() {
        QueryOutput::Objects(objs) => objs.into_iter().map(|o| o.id).collect(),
        other => panic!("expected Objects, got {other:?}"),
    }
}

#[test]
fn planner_result_set_parity_across_shapes() {
    let dir = tempfile::tempdir().unwrap();
    let db = planner_db(dir.path());
    seed_people(&db);
    let ctx = ExecContext::new(&db, None);

    let queries = [
        r#"Person.filter(.age > 25)"#,
        r#"Person.filter(.country == "US")"#,
        r#"Person.filter(.age > 25 && .country == "US")"#,
        r#"Person.filter(.country == "US" && .age > 25)"#,
        r#"Person.filter(.active == true && .age >= 30)"#,
        r#"Person.filter(.age >= 20 && .age <= 40)"#,
        r#"Person.filter(.country == "US" && .nick == "h")"#, // 2nd term non-indexed
        r#"Person.filter(.age > 25 && .rank < 45)"#,          // 2nd term non-indexed
        r#"Person.filter(.age > 100 && .country == "US")"#,   // empty result
        r#"Person.filter(.age != 20 && .country == "US")"#,   // Ne residual
        r#"Person.filter(.score > 2.0 && .active == true)"#,
        r#"Person.filter(.country == "US" || .country == "CA")"#, // OR → full scan
        r#"Person.filter(.age > 25 && (.country == "US" || .country == "CA"))"#, // nested OR
        r#"Person.filter(.age > 25 && .country == "US" && .active == true)"#, // 3-way AND
        r#"Person.filter(.nick == "a" && .rank > 5)"#, // no indexed term → full scan
    ];
    for q in queries {
        let want = oracle_ids(&db, &predicate_of(q));
        let mut got = exec_ids(&ctx, q);
        got.sort_unstable();
        assert_eq!(got, want, "set parity failed for `{q}`");
    }
}

#[test]
fn planner_and_path_preserves_id_order_and_limit() {
    // Design-review counterexample: the AND path pushes a RANGE conjunct on
    // an @indexed field, whose index scan yields rows in value (age) order,
    // NOT id order. The planner must restore id order so `.limit(N)` returns
    // the same rows the full-scan baseline would.
    let dir = tempfile::tempdir().unwrap();
    let db = planner_db(dir.path());
    seed_people(&db);
    let ctx = ExecContext::new(&db, None);

    // `.rank < 1000` is true for everyone and is NON-indexed, so the only
    // generator is the @indexed RANGE `.age > 18` — forcing value-order.
    let base = r#"Person.filter(.age > 18 && .rank < 1000)"#;
    let pred = predicate_of(base);
    assert!(
        plan_filter_scan(&db, "Person", &pred, None)
            .unwrap()
            .is_some(),
        "planner should engage by pushing the @indexed range conjunct"
    );

    let want = oracle_ids(&db, &pred); // id-ascending
    assert_eq!(exec_ids(&ctx, base), want, "unbounded AND must be id-order");
    for k in 0..=want.len() + 1 {
        let got = exec_ids(&ctx, &format!("{base}.limit({k})"));
        let expect: Vec<u64> = want.iter().copied().take(k).collect();
        assert_eq!(got, expect, "limit({k}) parity failed");
    }
}

#[test]
fn planner_null_and_ne_residual_parity() {
    let dir = tempfile::tempdir().unwrap();
    let db = planner_db(dir.path());
    seed_people(&db); // Fay has country absent
    let ctx = ExecContext::new(&db, None);

    for q in [
        r#"Person.filter(.age > 25 && .country != "US")"#, // absent country excluded by Ne
        r#"Person.filter(.country != "CA" && .age > 25)"#,
        r#"Person.filter(.age >= 30 && .country == "US")"#,
    ] {
        let want = oracle_ids(&db, &predicate_of(q));
        let mut got = exec_ids(&ctx, q);
        got.sort_unstable();
        assert_eq!(got, want, "null/Ne parity failed for `{q}`");
    }
}

#[test]
fn planner_engages_or_falls_back_appropriately() {
    let dir = tempfile::tempdir().unwrap();
    let db = planner_db(dir.path());
    seed_people(&db);
    let engages = |q: &str| {
        plan_filter_scan(&db, "Person", &predicate_of(q), None)
            .unwrap()
            .is_some()
    };

    // Engages: AND with a selective @indexed conjunct (Eq or range).
    assert!(engages(r#"Person.filter(.country == "US" && .rank < 50)"#));
    assert!(engages(r#"Person.filter(.age > 18 && .nick == "a")"#));
    // Single Compare → existing fast path (delegated), still Some.
    assert!(engages(r#"Person.filter(.age > 18)"#));
    // v2 OR-union: engages when EVERY disjunct is index-eligible.
    assert!(engages(r#"Person.filter(.country == "US" || .age > 10)"#));
    // Falls back: an OR with a non-indexed disjunct (a row matching only it
    // would be missed by a union of index scans).
    assert!(!engages(r#"Person.filter(.country == "US" || .nick == "x")"#));
    // Falls back: no @indexed conjunct at all.
    assert!(!engages(r#"Person.filter(.nick == "a" && .rank > 5)"#));
    // Falls back: the only @indexed conjunct is `Ne` (excluded as generator).
    assert!(!engages(r#"Person.filter(.age != 20 && .nick == "x")"#));

    // Selectivity ranking: string Eq (0) < range (1) < bool Eq (2).
    let rank = |q: &str| {
        conjunct_index_generator(&db, "Person", &predicate_of(q))
            .unwrap()
            .0
    };
    let country_eq = rank(r#"Person.filter(.country == "US")"#);
    let age_range = rank(r#"Person.filter(.age > 18)"#);
    let active_eq = rank(r#"Person.filter(.active == true)"#);
    assert!(
        country_eq < age_range && age_range < active_eq,
        "expected string Eq < range < bool Eq, got {country_eq}/{age_range}/{active_eq}"
    );
}

#[test]
fn planner_correct_across_index_tombstone_run() {
    // Regression for the bounded-probe blocker: a *bounded* index scan counts
    // tombstones against its row budget, so a long tombstone run at an indexed
    // value could make the AND-path probe under-return live rows and silently
    // drop results. The planner now scans the generator UNBOUNDED, which is
    // tombstone-sound. Build a tombstone run larger than any plausible probe
    // cap, then query a range that spans it plus a non-indexed residual.
    let dir = tempfile::tempdir().unwrap();
    let db = planner_db(dir.path());

    // Insert many age==1 rows, then delete them all → a long run of index
    // tombstones at `i:Person:age:<1>:` (which sorts first in the keyspace).
    let bulk = 9000usize;
    let low: Vec<FieldMap> = (0..bulk)
        .map(|_| {
            let mut f = FieldMap::new();
            f.insert("name".into(), Value::String("low".into()));
            f.insert("age".into(), Value::U32(1));
            f.insert("score".into(), Value::F64(1.0));
            f.insert("active".into(), Value::Bool(true));
            f.insert("rank".into(), Value::I64(0));
            f
        })
        .collect();
    for o in db.create_batch("Person", low).unwrap() {
        db.delete("Person", o.id).unwrap();
    }
    // Live rows at age==1000, sorting AFTER the age==1 tombstone run.
    let n_live = 200usize;
    let high: Vec<FieldMap> = (0..n_live)
        .map(|i| {
            let mut f = FieldMap::new();
            f.insert("name".into(), Value::String("high".into()));
            f.insert("age".into(), Value::U32(1000));
            f.insert("score".into(), Value::F64(1.0));
            f.insert("active".into(), Value::Bool(true));
            f.insert("rank".into(), Value::I64(i as i64));
            f
        })
        .collect();
    db.create_batch("Person", high).unwrap();
    let ctx = ExecContext::new(&db, None);

    // Generator is the @indexed range `age >= 1`; its scan must not be
    // truncated by the age==1 tombstone run. `rank >= 0` is a non-indexed
    // residual so the AND path (not the single-Compare path) is exercised.
    let q = r#"Person.filter(.age >= 1 && .rank >= 0)"#;
    let pred = predicate_of(q);
    assert!(
        plan_filter_scan(&db, "Person", &pred, None)
            .unwrap()
            .is_some(),
        "planner should engage by pushing the @indexed range"
    );
    let want = oracle_ids(&db, &pred);
    assert_eq!(want.len(), n_live, "only the live age==1000 rows match");
    let mut got = exec_ids(&ctx, q);
    got.sort_unstable();
    assert_eq!(got, want, "tombstone-run parity failed (under-returned)");
}

#[test]
fn planner_float_eq_matches_negative_zero() {
    // `compare_values` treats -0.0 == 0.0, but the float index key for -0.0
    // differs from +0.0. Float Eq drives from the index, which must still
    // return the stored -0.0 for `== 0.0` (and +0.0 for `== -0.0`), alone or
    // as an AND's driver.
    let dir = tempfile::tempdir().unwrap();
    let db = planner_db(dir.path());
    let id_neg = person(&db, "Neg", 20, -0.0, true, Some("US"), None, 1);
    let id_pos = person(&db, "Pos", 20, 1.0, true, Some("US"), None, 2);
    let id_zero = person(&db, "Zero", 5, 0.0, true, Some("US"), None, 3);
    let ctx = ExecContext::new(&db, None);

    let score_eq = predicate_of(r#"Person.filter(.score == 0.0)"#);
    assert!(
        conjunct_index_generator(&db, "Person", &score_eq).is_some(),
        "float Eq is an index generator"
    );

    for (q, expected) in [
        (r#"Person.filter(.score == 0.0 && .age > 10)"#, vec![id_neg]),
        (
            r#"Person.filter(.score == -0.0 && .age < 10)"#,
            vec![id_zero],
        ),
        (r#"Person.filter(.score == 0.0)"#, vec![id_neg, id_zero]),
        (r#"Person.filter(.score == -0.0)"#, vec![id_neg, id_zero]),
        (
            r#"Person.filter(.score <= -0.0 && .active == true)"#,
            vec![id_neg, id_zero],
        ),
        (
            r#"Person.filter(.score >= 0.0 && .active == true)"#,
            vec![id_neg, id_pos, id_zero],
        ),
    ] {
        let pred = predicate_of(q);
        let want = oracle_ids(&db, &pred);
        assert_eq!(want, expected, "oracle for {q}");
        let mut got = exec_ids(&ctx, q);
        got.sort_unstable();
        assert_eq!(got, want, "float zero parity failed for {q}");
    }
}

// ===== v2: unique-Eq probe + multi-index intersection + OR-union =====

#[test]
fn planner_unique_eq_probe_parity_and_engages() {
    let dir = tempfile::tempdir().unwrap();
    let db = planner_db(dir.path());
    seed_people(&db); // slug == name, @unique
    let ctx = ExecContext::new(&db, None);

    // A @unique equality engages the unique probe and returns the one row.
    let q = r#"Person.filter(.slug == "Cy")"#;
    assert!(
        plan_filter_scan(&db, "Person", &predicate_of(q), None)
            .unwrap()
            .is_some(),
        "unique-eq should engage"
    );
    let want = oracle_ids(&db, &predicate_of(q));
    assert_eq!(want.len(), 1);
    let mut got = exec_ids(&ctx, q);
    got.sort_unstable();
    assert_eq!(got, want, "unique-eq parity failed");

    // A unique-equality CONJUNCT in an AND yields ≤1 candidate, re-filtered.
    for q in [
        r#"Person.filter(.slug == "Dee" && .age > 25)"#, // Dee age 30 → matches
        r#"Person.filter(.slug == "Bob" && .age > 25)"#, // Bob age 20 → residual drops it
        r#"Person.filter(.slug == "nope" && .age > 0)"#, // no such slug → empty
    ] {
        let want = oracle_ids(&db, &predicate_of(q));
        let mut got = exec_ids(&ctx, q);
        got.sort_unstable();
        assert_eq!(got, want, "unique-conjunct parity failed for `{q}`");
    }
}

#[test]
fn planner_unique_probe_drops_stale_entry_after_update_to_null() {
    // A @unique field updated to Null leaves a stale `u:` entry pointing at
    // the (now null) object. The probe's re-filter must drop it, matching the
    // full-scan oracle (which sees the live null field). Without the re-filter
    // the planner would over-return the stale row.
    let dir = tempfile::tempdir().unwrap();
    let db = planner_db(dir.path());
    let id = person(&db, "Zed", 33, 1.0, true, Some("US"), None, 1);
    let ctx = ExecContext::new(&db, None);

    let mut upd = FieldMap::new();
    upd.insert("slug".into(), Value::Null);
    db.update("Person", id, upd).unwrap();

    let q = r#"Person.filter(.slug == "Zed")"#;
    assert!(
        oracle_ids(&db, &predicate_of(q)).is_empty(),
        "no live row has slug == Zed"
    );
    assert!(
        exec_ids(&ctx, q).is_empty(),
        "planner must drop the stale u: entry via the re-filter"
    );
}

#[test]
fn planner_unique_probe_excludes_non_eq_and_non_unique() {
    let dir = tempfile::tempdir().unwrap();
    let db = planner_db(dir.path());
    seed_people(&db);
    let snap = db.read_snapshot();
    // Non-Eq on a @unique field is not a point lookup.
    assert!(
        unique_eq_probe(&db, &snap, "Person", &predicate_of(r#"Person.filter(.slug > "a")"#))
            .unwrap()
            .is_none()
    );
    // A non-unique field is not a unique probe.
    assert!(
        unique_eq_probe(
            &db,
            &snap,
            "Person",
            &predicate_of(r#"Person.filter(.country == "US")"#)
        )
        .unwrap()
        .is_none()
    );
}

#[test]
fn planner_unique_probe_excludes_float_eq_negative_zero() {
    // A float @unique field: -0.0 and +0.0 hash to different `u:` bytes but
    // compare equal, so the probe must be excluded (it would MISS a stored
    // -0.0). The full-scan path stays correct via compare_values.
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(r#"type M { ratio: f64 @unique }"#).unwrap();
    let db = Database::open(schema, dir.path()).unwrap();
    let mut f = FieldMap::new();
    f.insert("ratio".into(), Value::F64(-0.0));
    let id = db.create("M", f).unwrap().id;
    let ctx = ExecContext::new(&db, None);

    let q = r#"M.filter(.ratio == 0.0)"#;
    assert!(
        unique_eq_probe(&db, &db.read_snapshot(), "M", &predicate_of(q))
            .unwrap()
            .is_none(),
        "float @unique Eq must be excluded from the unique probe"
    );
    // The full-scan path finds the -0.0 row (compare_values: -0.0 == 0.0).
    assert_eq!(exec_ids(&ctx, q), vec![id]);
}

#[test]
fn planner_intersection_and_union_parity() {
    let dir = tempfile::tempdir().unwrap();
    let db = planner_db(dir.path());
    seed_people(&db);
    let ctx = ExecContext::new(&db, None);

    for q in [
        // AND of two @indexed equality conjuncts → intersection.
        r#"Person.filter(.country == "US" && .age == 20)"#,
        r#"Person.filter(.age == 30 && .country == "US")"#,
        // country Eq is the only rank-0 generator; active Eq (Bool) stays residual.
        r#"Person.filter(.country == "CA" && .active == true)"#,
        // Top-level OR of @indexed disjuncts → union (+ dedup where they overlap).
        r#"Person.filter(.country == "CA" || .age == 70)"#,
        r#"Person.filter(.age == 20 || .country == "CA")"#,
        // OR mixing a @unique disjunct with an @indexed disjunct.
        r#"Person.filter(.slug == "Ann" || .country == "CA")"#,
        // Nested OR inside an AND: the inner OR stays a residual conjunct
        // (NOT routed to the union path).
        r#"Person.filter(.active == true && (.country == "US" || .country == "CA"))"#,
    ] {
        assert!(
            plan_filter_scan(&db, "Person", &predicate_of(q), None)
                .unwrap()
                .is_some(),
            "planner should engage for `{q}`"
        );
        let want = oracle_ids(&db, &predicate_of(q));
        let mut got = exec_ids(&ctx, q);
        got.sort_unstable();
        assert_eq!(got, want, "intersection/union parity failed for `{q}`");
    }
}
