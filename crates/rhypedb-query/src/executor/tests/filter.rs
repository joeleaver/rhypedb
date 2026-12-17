use super::*;
use crate::executor::planner::try_filter_scan;

#[test]
fn filter_int_field_with_float_literal_does_not_overmatch() {
    // `.rating > 4.5` on an i32 field used to return ALL rows
    // (filter_scan_float fell back to scan_type); now it filters
    // correctly via the per-row numeric fallback.
    let dir = tempfile::tempdir().unwrap();
    let db = product_db(dir.path());
    let ctx = ExecContext::new(&db, None);
    for (n, r) in [("a", 1), ("b", 5), ("c", 10)] {
        let q = parse_query(&format!(
            r#"Product.create({{ name: "{n}", price: 1.0, big: 1, rating: {r}, delta: 0 }})"#
        ))
        .unwrap();
        execute(&ctx, &q).unwrap();
    }
    let q = parse_query("Product.filter(.rating > 4.5)").unwrap();
    let objs = match execute(&ctx, &q).unwrap() {
        QueryOutput::Objects(o) => o,
        other => panic!("expected Objects, got {other:?}"),
    };
    let mut names: Vec<String> = objs
        .iter()
        .filter_map(|o| match o.fields.get("name") {
            Some(Value::String(s)) => Some(s.clone()),
            _ => None,
        })
        .collect();
    names.sort();
    assert_eq!(names, vec!["b".to_string(), "c".to_string()]);
}

#[test]
fn and_predicate_compares_int_field_against_float_literal() {
    // An And predicate bypasses the filter_scan fast path and evaluates
    // via compare_values, which previously lacked I32/I64-vs-Float arms
    // (so `.rating >= 5.0` silently matched nothing).
    let dir = tempfile::tempdir().unwrap();
    let db = product_db(dir.path());
    let ctx = ExecContext::new(&db, None);
    for (n, r, p) in [("a", 1, 10.0), ("b", 5, 20.0), ("c", 8, 200.0)] {
        let q = parse_query(&format!(
            r#"Product.create({{ name: "{n}", price: {p}, big: 1, rating: {r}, delta: 0 }})"#
        ))
        .unwrap();
        execute(&ctx, &q).unwrap();
    }
    let q = parse_query("Product.filter(.rating >= 5.0 && .price < 100.0)").unwrap();
    let objs = match execute(&ctx, &q).unwrap() {
        QueryOutput::Objects(o) => o,
        other => panic!("expected Objects, got {other:?}"),
    };
    let names: Vec<String> = objs
        .iter()
        .filter_map(|o| match o.fields.get("name") {
            Some(Value::String(s)) => Some(s.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(names, vec!["b".to_string()]);
}

#[test]
fn json_ordering_is_rejected_everywhere_equality_works() {
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(
        r#"
            type Author { name: String  docs: [Doc] @inverse(Doc.author) }
            type Doc { name: String  meta: Json  author: Author }
            "#,
    )
    .unwrap();
    let db = Database::open(schema, dir.path()).unwrap();
    let run = |q: &str| execute(&ExecContext::new(&db, None), &parse_query(q).unwrap());

    let a = match run(r#"Author.create({ name: "ada" })"#).unwrap() {
        QueryOutput::Single(o) => o.id,
        _ => panic!(),
    };
    run(&format!(
        r#"Doc.create({{ name: "d", meta: {{ "k": 1 }}, author: {a} }})"#
    ))
    .unwrap();

    // Ordering on a Json field is a hard error — NOT a silent empty result —
    // as a single comparison, inside a compound predicate, AND in a
    // post-traversal `.filter()` step.
    assert!(run(r#"Doc.filter(.meta > 5)"#).is_err());
    assert!(run(r#"Doc.filter(.meta > 5 && .name == "d")"#).is_err());
    assert!(run(r#"Doc.filter(.name == "d" || .meta >= 1)"#).is_err());
    assert!(run(&format!(r#"Author.get({a}).docs.filter(.meta >= 1)"#)).is_err());

    // Equality on a Json field is allowed (and matches the stored value).
    match run(r#"Doc.filter(.meta == { "k": 1 })"#).unwrap() {
        QueryOutput::Objects(objs) => assert_eq!(objs.len(), 1),
        _ => panic!("expected Objects"),
    }
    match run(r#"Doc.filter(.meta == { "k": 2 })"#).unwrap() {
        QueryOutput::Objects(objs) => assert!(objs.is_empty()),
        _ => panic!("expected Objects"),
    }
}

#[test]
fn bytes_comparisons_and_json_path_filters_are_rejected_loudly() {
    // Two silent-empty footguns turned into hard errors:
    //   * a value comparison on a Bytes field (only `== null` / `!= null`
    //     is meaningful), and
    //   * descending into a Json key/path (whole-value `==`/`!=` only;
    //     real JSON path querying is a future card).
    // Both used to fall through to an empty result with no error.
    let dir = tempfile::tempdir().unwrap();
    let schema =
        parse_schema(r#"type Event { name: String  blob: Bytes  meta: Json }"#).unwrap();
    let db = Database::open(schema, dir.path()).unwrap();
    let run = |q: &str| execute(&ExecContext::new(&db, None), &parse_query(q).unwrap());

    run(r#"Event.create({ name: "a", blob: "aGVsbG8=", meta: { "k": 1 } })"#).unwrap();
    run(r#"Event.create({ name: "b", meta: { "k": 2 } })"#).unwrap();

    // Bytes value comparisons are a hard error — as a single comparison,
    // inside a compound predicate, and for ordering ops.
    assert!(run(r#"Event.filter(.blob == "aGVsbG8=")"#).is_err());
    assert!(run(r#"Event.filter(.blob != "aGVsbG8=")"#).is_err());
    assert!(run(r#"Event.filter(.blob > "aGVsbG8=")"#).is_err());
    assert!(run(r#"Event.filter(.name == "a" && .blob == "aGVsbG8=")"#).is_err());
    // Even a malformed-base64 literal errors at validation — as an
    // unsupported Bytes comparison, before (and regardless of) any decode.
    assert!(run(r#"Event.filter(.blob == "@@@")"#).is_err());

    // Bytes null-checks remain allowed (the meaningful "is it set?").
    assert!(run(r#"Event.filter(.blob == null)"#).is_ok());
    assert!(run(r#"Event.filter(.blob != null)"#).is_ok());

    // Descending into a Json key/path is a hard error — single, nested,
    // and post-traversal-step shapes.
    assert!(run(r#"Event.filter(.meta.k == 1)"#).is_err());
    assert!(run(r#"Event.filter(.name == "a" || .meta.k == 1)"#).is_err());

    // Whole-value Json equality still works (regression guard).
    match run(r#"Event.filter(.meta == { "k": 1 })"#).unwrap() {
        QueryOutput::Objects(objs) => assert_eq!(objs.len(), 1),
        _ => panic!("expected Objects"),
    }
}

#[test]
fn contains_predicate_is_case_sensitive_substring_on_strings_only() {
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(
        r#"type Note { title: String  body: String @indexed  n: i64  meta: Json  blob: Bytes  parent: Note }"#,
    )
    .unwrap();
    let db = Database::open(schema, dir.path()).unwrap();
    let run = |q: &str| execute(&ExecContext::new(&db, None), &parse_query(q).unwrap());
    let ids = |out: QueryOutput| -> Vec<u64> {
        match out {
            QueryOutput::Objects(objs) => {
                let mut v: Vec<u64> = objs.iter().map(|o| o.id).collect();
                v.sort_unstable();
                v
            }
            other => panic!("expected Objects, got {other:?}"),
        }
    };

    run(r#"Note.create({ title: "Invoice 4471 draft", body: "pay the invoice", n: 1 })"#)
        .unwrap();
    run(r#"Note.create({ title: "groceries", body: "milk, Invoice", n: 2 })"#).unwrap();
    run(r#"Note.create({ title: "empty body", n: 3 })"#).unwrap();

    // Substring, case-sensitive, as a source predicate.
    assert_eq!(ids(run(r#"Note.filter(.title.contains("voice 44"))"#).unwrap()), vec![1]);
    assert_eq!(ids(run(r#"Note.filter(.title.contains("invoice"))"#).unwrap()), Vec::<u64>::new());
    assert_eq!(ids(run(r#"Note.filter(.body.contains("nvoice"))"#).unwrap()), vec![1, 2]);
    assert_eq!(ids(run(r#"Note.filter(.body.contains("the invoice"))"#).unwrap()), vec![1]);
    assert_eq!(ids(run(r#"Note.filter(.body.contains("Invoice"))"#).unwrap()), vec![2]);
    // Empty needle matches every non-null value (Rust `contains("")`), not
    // a null one.
    assert_eq!(ids(run(r#"Note.filter(.body.contains(""))"#).unwrap()), vec![1, 2]);
    // An @indexed String field still works (no index pushdown, full scan).
    assert_eq!(ids(run(r#"Note.filter(.body.contains("milk"))"#).unwrap()), vec![2]);

    // Composes under AND / OR with comparisons, and as a step after a
    // source filter.
    assert_eq!(
        ids(run(r#"Note.filter(.n >= 1 && .title.contains("e"))"#).unwrap()),
        vec![1, 2, 3]
    );
    assert_eq!(
        ids(run(r#"Note.filter(.n == 3 || .title.contains("4471"))"#).unwrap()),
        vec![1, 3]
    );
    assert_eq!(
        ids(run(r#"Note.filter(.n < 3).filter(.title.contains("gro"))"#).unwrap()),
        vec![2]
    );

    // Non-String fields are rejected loudly (not a silent empty result),
    // including inside a compound predicate; descending into a String
    // field is rejected too.
    for q in [
        r#"Note.filter(.n.contains("1"))"#,
        r#"Note.filter(.meta.contains("k"))"#,
        r#"Note.filter(.blob.contains("aGVs"))"#,
        r#"Note.filter(.n == 1 && .meta.contains("k"))"#,
        r#"Note.filter(.title.sub.contains("x"))"#,
        // Unknown field, relation head, relation descent — all loud, not
        // silently empty, in single and compound positions.
        r#"Note.filter(.nosuch.contains("x"))"#,
        r#"Note.filter(.n == 1 && .nosuch.contains("x"))"#,
        r#"Note.filter(.parent.contains("x"))"#,
        r#"Note.filter(.parent.title.contains("x"))"#,
        r#"Note.filter(.n == 1 || .parent.contains("x"))"#,
    ] {
        let err = run(q).unwrap_err();
        assert!(matches!(err, QueryError::Type(_)), "{q}: {err:?}");
    }
    // The validation applies to the post-traversal type on a step as well.
    assert!(matches!(
        run(r#"Note.get(1).parent.filter(.n.contains("1"))"#).unwrap_err(),
        QueryError::Type(_)
    ));
}

// -----------------------------------------------------------------
// DateTime range pushdown via try_filter_scan (card cmqn571cn)
// -----------------------------------------------------------------

fn datetime_event_db(dir: &std::path::Path, indexed: bool) -> std::sync::Arc<Database> {
    let decl = if indexed {
        "created: DateTime @indexed"
    } else {
        "created: DateTime"
    };
    let schema = parse_schema(&format!("type Event {{ name: String  {decl} }}")).unwrap();
    let db = Database::open(schema, dir).unwrap();
    for (i, ms) in [-10_000i64, 0, 500, 1000, 1500].iter().enumerate() {
        let mut f = FieldMap::new();
        f.insert("name".into(), Value::String(format!("e{i}")));
        f.insert("created".into(), Value::DateTime(*ms));
        db.create("Event", f).unwrap();
    }
    db
}

/// The sorted `created` millis returned by running `q` against `db`.
fn run_created(db: &Database, q: &str) -> Vec<i64> {
    match execute(&ExecContext::new(db, None), &parse_query(q).unwrap()).unwrap() {
        QueryOutput::Objects(objs) => {
            let mut v: Vec<i64> = objs
                .iter()
                .map(|o| match o.fields.get("created") {
                    Some(Value::DateTime(ms)) => *ms,
                    other => panic!("missing/bad created: {other:?}"),
                })
                .collect();
            v.sort_unstable();
            v
        }
        other => panic!("expected Objects, got {other:?}"),
    }
}

#[test]
fn try_filter_scan_routes_datetime_literals() {
    let dir = tempfile::tempdir().unwrap();
    let db = datetime_event_db(dir.path(), true);

    let compare = |lit: Literal| Predicate::Compare {
        field_path: "created".into(),
        op: CompareOp::Gt,
        value: lit,
    };

    let snap = db.read_snapshot();
    // Int and RFC 3339 string literals push down (Some) and find the 3 rows > 0.
    let pushed_int =
        try_filter_scan(&db, &snap, "Event", &compare(Literal::Int(0)), None).unwrap();
    assert_eq!(pushed_int.as_ref().map(|v| v.len()), Some(3));
    let pushed_str = try_filter_scan(
        &db,
        &snap,
        "Event",
        &compare(Literal::String("1970-01-01T00:00:00Z".into())),
        None,
    )
    .unwrap();
    assert_eq!(pushed_str.as_ref().map(|v| v.len()), Some(3));

    // A malformed RFC 3339 string, and non-int/non-string literals, fall back
    // to the full scan (None) so `compare_values` owns those semantics.
    for lit in [
        Literal::String("not-a-date".into()),
        Literal::Float(1.0),
        Literal::Bool(true),
        Literal::Null,
    ] {
        assert!(
            try_filter_scan(&db, &snap, "Event", &compare(lit.clone()), None)
                .unwrap()
                .is_none(),
            "literal {lit:?} should fall back to the full scan"
        );
    }
}

#[test]
fn datetime_pushdown_matches_full_scan_and_is_literal_agnostic() {
    let dir_idx = tempfile::tempdir().unwrap();
    let dir_plain = tempfile::tempdir().unwrap();
    let db_idx = datetime_event_db(dir_idx.path(), true);
    let db_plain = datetime_event_db(dir_plain.path(), false);

    // For every query, the @indexed (secondary-index pushdown) and the plain
    // (zone-map) DB must return identical, correct result sets.
    let cases: &[(&str, Vec<i64>)] = &[
        (r#"Event.filter(.created > 0)"#, vec![500, 1000, 1500]),
        (r#"Event.filter(.created >= 0)"#, vec![0, 500, 1000, 1500]),
        (r#"Event.filter(.created < 1000)"#, vec![-10_000, 0, 500]),
        (r#"Event.filter(.created <= 0)"#, vec![-10_000, 0]),
        (r#"Event.filter(.created == 500)"#, vec![500]),
        (r#"Event.filter(.created != 500)"#, vec![-10_000, 0, 1000, 1500]),
        // RFC 3339 string literal == the equivalent int literal.
        (
            r#"Event.filter(.created > "1970-01-01T00:00:00Z")"#,
            vec![500, 1000, 1500],
        ),
        // Sub-millisecond precision truncates to 1000ms (so < 1000.5 == < 1000).
        (
            r#"Event.filter(.created < "1970-01-01T00:00:01.0005Z")"#,
            vec![-10_000, 0, 500],
        ),
        // Malformed RFC 3339 string matches nothing (full-scan semantics).
        (r#"Event.filter(.created < "not-a-date")"#, vec![]),
    ];
    for (q, expect) in cases {
        assert_eq!(&run_created(&db_idx, q), expect, "indexed: {q}");
        assert_eq!(&run_created(&db_plain, q), expect, "zone-map: {q}");
    }
}

#[test]
fn execute_filter() {
    let dir = tempfile::tempdir().unwrap();
    let db = test_db(dir.path());

    create_user(&db, "Alice", 25);
    create_user(&db, "Bob", 35);
    create_user(&db, "Carol", 20);

    let q = parse_query("User.filter(.age > 22)").unwrap();
    let result = execute(&ExecContext::new(&db, None), &q).unwrap();
    match result {
        QueryOutput::Objects(objs) => {
            assert_eq!(objs.len(), 2);
            let names: Vec<_> = objs
                .iter()
                .map(|o| o.fields.get("name").unwrap().clone())
                .collect();
            assert!(names.contains(&Value::String("Alice".into())));
            assert!(names.contains(&Value::String("Bob".into())));
        }
        _ => panic!("expected Objects"),
    }
}

#[test]
fn execute_boolean_filter() {
    let dir = tempfile::tempdir().unwrap();
    let db = test_db(dir.path());

    create_user(&db, "Alice", 25);
    let mut f = FieldMap::new();
    f.insert("name".into(), Value::String("Inactive".into()));
    f.insert("age".into(), Value::U32(40));
    f.insert("active".into(), Value::Bool(false));
    db.create("User", f).unwrap();

    let q = parse_query("User.filter(.active == true)").unwrap();
    let result = execute(&ExecContext::new(&db, None), &q).unwrap();
    match result {
        QueryOutput::Objects(objs) => {
            assert_eq!(objs.len(), 1);
            assert_eq!(
                objs[0].fields.get("name"),
                Some(&Value::String("Alice".into()))
            );
        }
        _ => panic!("expected Objects"),
    }
}
