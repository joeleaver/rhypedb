//! A query plans and reads at one snapshot, in several steps. Rows updated or
//! deleted between two of them, then compacted, must still be found: without a
//! hold they would be missing from the result (GH #126).

use super::*;
use crate::executor::planner::{
    Planned, flatten_and, flatten_or, plan_and, plan_or_union, try_filter_scan,
};

fn db_with_rows(dir: &std::path::Path) -> (std::sync::Arc<Database>, Vec<u64>) {
    let schema = parse_schema(
        r#"
            type Run {
                slug: String @unique
                owner: String @indexed
                n: u32 @indexed
            }
            "#,
    )
    .unwrap();
    let db = Database::open(schema, dir).unwrap();
    let ids = (0..12)
        .map(|n| {
            db.create("Run", run(&format!("run-{n}"), "ann", n))
                .unwrap()
                .id
        })
        .collect();
    db.storage().flush().unwrap();
    (db, ids)
}

fn run(slug: &str, owner: &str, n: u32) -> FieldMap {
    FieldMap::from([
        ("slug".to_string(), Value::String(slug.into())),
        ("owner".to_string(), Value::String(owner.into())),
        ("n".to_string(), Value::U32(n)),
    ])
}

fn filter_of(query: &str) -> Predicate {
    match parse_query(query).unwrap().source {
        Source::Filter { predicate, .. } => predicate,
        other => panic!("expected a filter source, got {other:?}"),
    }
}

#[test]
fn every_plan_survives_a_compaction_after_its_snapshot() {
    let dir = tempfile::tempdir().unwrap();
    let (db, ids) = db_with_rows(dir.path());

    // Where `plan_filter_scan` takes the filter's snapshot. What it does next
    // now happens after a compaction.
    let snapshot = db.read_snapshot();
    db.update("Run", ids[10], run("renamed", "bob", 500))
        .unwrap();
    db.delete("Run", ids[11]).unwrap();
    db.storage().flush().unwrap();
    db.storage().compact().unwrap();

    let found = |planned: Option<Planned>| -> Vec<u64> {
        planned
            .expect("an index plan")
            .objects
            .iter()
            .map(|o| o.id)
            .collect()
    };
    let and = |query: &str| {
        let predicate = filter_of(query);
        let mut conjuncts = Vec::new();
        flatten_and(&predicate, &mut conjuncts);
        found(plan_and(&db, &snapshot, "Run", &predicate, &conjuncts).unwrap())
    };
    let or = |query: &str| {
        let predicate = filter_of(query);
        let mut disjuncts = Vec::new();
        flatten_or(&predicate, &mut disjuncts);
        found(plan_or_union(&db, &snapshot, "Run", &predicate, &disjuncts).unwrap())
    };
    // Sizes both index ranges, then reads the smaller one.
    assert_eq!(and(r#"Run.filter(.owner == "ann" && .n >= 9)"#), ids[9..]);
    // A unique probe, then the object it names.
    assert_eq!(and(r#"Run.filter(.slug == "run-11" && .n > 0)"#), ids[11..]);
    // One index range per disjunct.
    assert_eq!(or(r#"Run.filter(.n == 10 || .n == 11)"#), ids[10..]);
    let single = filter_of(r#"Run.filter(.n >= 9)"#);
    let rows = try_filter_scan(&db, &snapshot, "Run", &single, None)
        .unwrap()
        .unwrap();
    assert_eq!(rows.iter().map(|o| o.id).collect::<Vec<_>>(), ids[9..]);

    // A query started now sees the new state.
    let query = parse_query(r#"Run.filter(.n >= 9)"#).unwrap();
    match execute(&ExecContext::new(&db, None), &query).unwrap() {
        QueryOutput::Objects(objects) => {
            assert_eq!(objects.iter().map(|o| o.id).collect::<Vec<_>>(), ids[9..11]);
        }
        other => panic!("expected objects, got {other:?}"),
    }
}
