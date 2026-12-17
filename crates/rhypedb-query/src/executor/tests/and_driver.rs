use super::*;
use crate::executor::and_driver::{FIRST_BUDGET, pick_driver};
use crate::executor::planner::{conjunct_index_generator, flatten_and, plan_filter_scan};

// ===== AND planning: drive from the smallest index range =====
//
// `owner == X && status == "active"` pairs a range of a few rows with one
// holding most of the table. The planner must read the small one and check
// `status` per candidate, never read the big one.

fn runs_db(dir: &std::path::Path) -> std::sync::Arc<Database> {
    let schema = parse_schema(
        r#"
            type Run {
                owner: String @indexed
                status: String @indexed
                n: u32 @indexed
                done: Bool @indexed
            }
            "#,
    )
    .unwrap();
    Database::open(schema, dir).unwrap()
}

fn run(db: &Database, owner: &str, status: &str, n: u32, done: bool) -> u64 {
    let mut f = FieldMap::new();
    f.insert("owner".into(), Value::String(owner.into()));
    f.insert("status".into(), Value::String(status.into()));
    f.insert("n".into(), Value::U32(n));
    f.insert("done".into(), Value::Bool(done));
    db.create("Run", f).unwrap().id
}

/// `count` active runs of other owners: the non-selective `status` range grows.
fn add_filler(db: &Database, from: u32, count: u32) {
    for i in from..from + count {
        run(db, &format!("other-{}", i % 97), "active", 1_000 + i, false);
    }
}

fn predicate_of(filter_query: &str) -> Predicate {
    match parse_query(filter_query).unwrap().source {
        Source::Filter { predicate, .. } => predicate,
        other => panic!("expected a filter source, got {other:?}"),
    }
}

/// The ids and rows read of the planned filter.
fn planned(db: &Database, q: &str) -> (Vec<u64>, u64) {
    let p = plan_filter_scan(db, "Run", &predicate_of(q), None)
        .unwrap()
        .expect("an indexed AND is planned");
    (p.objects.iter().map(|o| o.id).collect(), p.rows_read)
}

#[test]
fn and_rows_read_does_not_grow_with_the_non_selective_range() {
    let dir = tempfile::tempdir().unwrap();
    let db = runs_db(dir.path());
    let mut mine = Vec::new();
    for i in 0..8 {
        mine.push(run(&db, "me", "active", i, false));
    }
    run(&db, "me", "archived", 99, true);
    add_filler(&db, 0, 500);
    let q = r#"Run.filter(.owner == "me" && .status == "active")"#;

    let (ids_small, read_small) = planned(&db, q);
    assert_eq!(ids_small, mine);

    add_filler(&db, 500, 3_500);
    let (ids_large, read_large) = planned(&db, q);
    assert_eq!(ids_large, mine);

    // The 9 `me` rows are read once to size the range and once as candidates;
    // the `status` range is counted only for the first budget.
    let bound = 2 * 9 + FIRST_BUDGET as u64 + 1;
    assert!(
        read_small <= bound,
        "read {read_small} rows at 500 filler rows (bound {bound})"
    );
    assert_eq!(
        read_small, read_large,
        "rows read must not grow with the `status` range (500 → 4000 filler rows)"
    );
    // Either conjunct order plans the same way.
    let (ids_swapped, read_swapped) =
        planned(&db, r#"Run.filter(.status == "active" && .owner == "me")"#);
    assert_eq!(ids_swapped, mine);
    assert_eq!(read_swapped, read_large);
}

/// The driver `pick_driver` chooses for `q`'s conjuncts, and the keys it read.
fn driver_of(db: &Database, q: &str) -> (Predicate, u64) {
    let predicate = predicate_of(q);
    let mut conjuncts = Vec::new();
    flatten_and(&predicate, &mut conjuncts);
    let generators: Vec<(u8, &Predicate)> = conjuncts
        .iter()
        .filter_map(|c| conjunct_index_generator(db, "Run", c))
        .collect();
    let driver = pick_driver(db, &db.read_snapshot(), "Run", &generators)
        .unwrap()
        .expect("a driver");
    (driver.conjunct.clone(), driver.entries_read)
}

#[test]
fn pick_driver_chooses_the_smallest_measured_range() {
    let dir = tempfile::tempdir().unwrap();
    let db = runs_db(dir.path());
    for i in 0..8 {
        run(&db, "me", "active", i, false); // n = 0..=7
    }
    run(&db, "me", "archived", 99, true); // the only `done` row
    add_filler(&db, 0, 500); // n = 1000..=1499, all active

    // Eq vs Eq: the 9-row owner range, not the 508-row status range, in
    // either conjunct order; the status range is counted only for the first budget.
    for q in [
        r#"Run.filter(.owner == "me" && .status == "active")"#,
        r#"Run.filter(.status == "active" && .owner == "me")"#,
    ] {
        let (driver, read) = driver_of(&db, q);
        assert_eq!(driver, predicate_of(r#"Run.filter(.owner == "me")"#), "{q}");
        assert_eq!(read, 9 + FIRST_BUDGET as u64 + 1, "{q}");
    }

    // Size beats rank: a 50-row range beats a 508-row equality, and a 1-row
    // Bool equality (ranked last) beats both.
    let (driver, _) = driver_of(&db, r#"Run.filter(.status == "active" && .n >= 1450)"#);
    assert_eq!(driver, predicate_of("Run.filter(.n >= 1450)"));
    let (driver, _) = driver_of(
        &db,
        r#"Run.filter(.status == "active" && .n >= 1450 && .done == true)"#,
    );
    assert_eq!(driver, predicate_of("Run.filter(.done == true)"));

    // Both ranges large: the budget grows until the smaller one runs out.
    let (driver, _) = driver_of(&db, r#"Run.filter(.status == "active" && .n > 1100)"#);
    assert_eq!(driver, predicate_of("Run.filter(.n > 1100)"));
    let (driver, _) = driver_of(&db, r#"Run.filter(.n < 1400 && .done == false)"#);
    assert_eq!(driver, predicate_of("Run.filter(.n < 1400)"));

    // Equal sizes (9 and 9): the lower rank (equality) wins, then the earlier
    // conjunct among equal ranks.
    let (driver, _) = driver_of(&db, r#"Run.filter(.n <= 99 && .owner == "me")"#);
    assert_eq!(driver, predicate_of(r#"Run.filter(.owner == "me")"#));
    let (driver, _) = driver_of(&db, r#"Run.filter(.n <= 99 && .n >= 0 && .n < 100)"#);
    assert_eq!(driver, predicate_of("Run.filter(.n <= 99)"));

    // An empty range ends the race at once.
    let (driver, read) = driver_of(
        &db,
        r#"Run.filter(.status == "active" && .owner == "nobody")"#,
    );
    assert_eq!(driver, predicate_of(r#"Run.filter(.owner == "nobody")"#));
    assert_eq!(read, FIRST_BUDGET as u64 + 1);

    // A lone indexed conjunct is used without counting anything.
    let (driver, read) = driver_of(&db, r#"Run.filter(.status == "active")"#);
    assert_eq!(driver, predicate_of(r#"Run.filter(.status == "active")"#));
    assert_eq!(read, 0);
}

#[test]
fn and_plan_charges_the_rows_it_reads() {
    // The governor is charged for the plan's candidates and counted keys, not
    // just the matches: a budget below that work refuses the query.
    let dir = tempfile::tempdir().unwrap();
    let db = runs_db(dir.path());
    for i in 0..8 {
        run(&db, "me", "active", i, false);
    }
    add_filler(&db, 0, 200);
    let q = r#"Run.filter(.owner == "me" && .status == "archived")"#; // no match
    let (ids, read) = planned(&db, q);
    assert!(ids.is_empty());
    let query = parse_query(q).unwrap();
    let limits = |max_rows_scanned| crate::governor::GovernorLimits {
        max_rows_scanned,
        ..crate::governor::GovernorLimits::DEFAULT
    };
    let enough = gov_ctx(&db, limits(read as usize));
    assert!(execute(&enough, &query).is_ok());
    let short = gov_ctx(&db, limits(read as usize - 1));
    assert!(matches!(
        execute(&short, &query),
        Err(crate::error::QueryError::ResourceLimitExceeded(_))
    ));
}
