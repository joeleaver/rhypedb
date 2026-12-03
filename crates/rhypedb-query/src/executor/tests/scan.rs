use super::*;
use crate::executor::predicate::evaluate_predicate;

#[test]
fn execute_limit() {
    let dir = tempfile::tempdir().unwrap();
    let db = test_db(dir.path());

    for i in 0..5 {
        create_user(&db, &format!("User{i}"), 20 + i);
    }

    let q = parse_query("User.filter(.age >= 0).limit(2)").unwrap();
    let result = execute(&ExecContext::new(&db, None), &q).unwrap();
    match result {
        QueryOutput::Objects(objs) => {
            assert_eq!(objs.len(), 2);
        }
        _ => panic!("expected Objects"),
    }
}

// --- Streamed unindexed scans -------------------------------------------

/// 2,600 objects (crossing the stream's 1,024-key chunks), with runs of
/// deleted ids at the front and straddling a chunk boundary.
fn streamed_db() -> (tempfile::TempDir, std::sync::Arc<Database>, Vec<u64>) {
    let dir = tempfile::tempdir().unwrap();
    let schema = rhypedb_schema::parser::parse_schema(
        "type Item { n: i64  tag: String  body: String }",
    )
    .unwrap();
    let db = Database::open(schema, dir.path()).unwrap();
    let mut live = Vec::new();
    for i in 0..2600i64 {
        let mut f = FieldMap::new();
        f.insert("n".into(), Value::I64(i));
        f.insert("tag".into(), Value::String(if i % 3 == 0 { "x".into() } else { "y".into() }));
        f.insert("body".into(), Value::String(format!("body {i}")));
        let id = db.create("Item", f).unwrap().id;
        let deleted = i < 700 || (1000..1100).contains(&i);
        if deleted {
            db.delete("Item", id).unwrap();
        } else {
            live.push(id);
        }
    }
    (dir, db, live)
}

fn objects(out: QueryOutput) -> Vec<Object> {
    match out {
        QueryOutput::Objects(o) => o,
        other => panic!("expected objects, got {other:?}"),
    }
}

#[test]
fn streamed_scans_match_a_full_materialization() {
    let (_dir, db, live) = streamed_db();
    let ctx = ExecContext::new(&db, None);
    let run = |q: &str| objects(execute(&ctx, &parse_query(q).unwrap()).unwrap());
    let all = db.scan_type("Item").unwrap();
    assert_eq!(all.iter().map(|o| o.id).collect::<Vec<_>>(), live);

    // Bare listing: every live object, whole, in id order.
    let listed = run("Item");
    assert_eq!(listed.len(), live.len());
    assert_eq!(listed.iter().map(|o| o.id).collect::<Vec<_>>(), live);
    assert_eq!(listed[0].fields, all[0].fields, "whole objects, not projections");

    // Unindexed filter (String compare, AND/OR, contains): same rows as
    // filtering the full materialization, and matches come back whole.
    for q in [
        r#"Item.filter(.tag == "x")"#,
        r#"Item.filter(.tag == "x" && .n > 2000)"#,
        r#"Item.filter(.tag == "y" || .body.contains("99"))"#,
    ] {
        let pred = match parse_query(q).unwrap().source {
            Source::Filter { predicate, .. } => predicate,
            _ => unreachable!(),
        };
        let want: Vec<u64> = all
            .iter()
            .filter(|o| evaluate_predicate(&pred, &o.fields))
            .map(|o| o.id)
            .collect();
        let got = run(q);
        assert_eq!(got.iter().map(|o| o.id).collect::<Vec<_>>(), want, "{q}");
        assert!(got.iter().all(|o| o.fields.contains_key("body")), "{q}: whole objects");
    }
}

#[test]
fn leading_limit_stops_the_stream_at_the_first_n_live_rows() {
    let (_dir, db, live) = streamed_db();
    let ctx = ExecContext::new(&db, None);
    let run = |q: &str| objects(execute(&ctx, &parse_query(q).unwrap()).unwrap());
    // Past 700 leading tombstones: still the 10 lowest LIVE ids.
    let ids: Vec<u64> = run("Item.limit(10)").iter().map(|o| o.id).collect();
    assert_eq!(ids, live[..10].to_vec());
    // Across the deleted run near the chunk boundary.
    let ids: Vec<u64> = run("Item.limit(400)").iter().map(|o| o.id).collect();
    assert_eq!(ids, live[..400].to_vec());
    // Filter + limit: the first N matches in id order.
    let all = db.scan_type("Item").unwrap();
    let want: Vec<u64> = all
        .iter()
        .filter(|o| o.fields.get("tag") == Some(&Value::String("x".into())))
        .take(25)
        .map(|o| o.id)
        .collect();
    let ids: Vec<u64> =
        run(r#"Item.filter(.tag == "x").limit(25)"#).iter().map(|o| o.id).collect();
    assert_eq!(ids, want);
    assert!(run("Item.limit(0)").is_empty());
}

/// A limited listing walks only as far as its limit, so it fits a row
/// budget the whole type would exceed; an unlimited one is still refused
/// up front, and a filter that would scan past the budget still fails.
#[test]
fn governor_bounds_streamed_scans() {
    let (_dir, db, _live) = streamed_db();
    let limits = crate::governor::GovernorLimits {
        max_rows_scanned: 500,
        ..crate::governor::GovernorLimits::DEFAULT
    };
    let run = |q: &str| {
        let mut ctx = ExecContext::new(&db, None);
        ctx.governor = Governor::new(limits, rhypedb_engine::time::Instant::now());
        execute(&ctx, &parse_query(q).unwrap())
    };
    assert_eq!(objects(run("Item.limit(20)").unwrap()).len(), 20);
    assert!(matches!(run("Item"), Err(QueryError::ResourceLimitExceeded(_))));
    assert!(matches!(
        run(r#"Item.filter(.tag == "nope")"#),
        Err(QueryError::ResourceLimitExceeded(_))
    ));
    // A limited filter whose matches are too rare to find within budget.
    assert!(matches!(
        run(r#"Item.filter(.tag == "nope").limit(1)"#),
        Err(QueryError::ResourceLimitExceeded(_))
    ));
}
