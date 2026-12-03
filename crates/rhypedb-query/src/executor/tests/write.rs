use super::*;

#[test]
fn create_coerces_literals_to_declared_scalar_types() {
    // Before the fix every Float -> F32 and every small Int -> U32, so
    // f64/u64/i32/i64 fields rejected the value with TypeMismatch. Now the
    // literal is coerced to the field's declared scalar type.
    let dir = tempfile::tempdir().unwrap();
    let db = product_db(dir.path());
    let ctx = ExecContext::new(&db, None);

    let q = parse_query(
        r#"Product.create({ name: "a", price: 3.5, big: 5, rating: -7, delta: 9 })"#,
    )
    .unwrap();
    let obj = match execute(&ctx, &q).unwrap() {
        QueryOutput::Single(o) => o,
        other => panic!("expected Single, got {other:?}"),
    };
    assert_eq!(obj.fields.get("price"), Some(&Value::F64(3.5)));
    assert_eq!(obj.fields.get("big"), Some(&Value::U64(5)));
    assert_eq!(obj.fields.get("rating"), Some(&Value::I32(-7)));
    assert_eq!(obj.fields.get("delta"), Some(&Value::I64(9)));
}

#[test]
fn execute_create_and_get() {
    let dir = tempfile::tempdir().unwrap();
    let db = test_db(dir.path());

    let q = parse_query(r#"User.create({ name: "Alice", age: 30 })"#).unwrap();
    let result = execute(&ExecContext::new(&db, None), &q).unwrap();
    let obj = match result {
        QueryOutput::Single(o) => o,
        _ => panic!("expected Single"),
    };
    assert_eq!(obj.fields.get("name"), Some(&Value::String("Alice".into())));

    let q = parse_query(&format!("User.get({})", obj.id)).unwrap();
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

#[test]
fn create_and_read_datetime_bytes_json() {
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(
        r#"type Event { name: String  created: DateTime  blob: Bytes  meta: Json }"#,
    )
    .unwrap();
    let db = Database::open(schema, dir.path()).unwrap();

    // RFC 3339 datetime, base64 bytes, and a raw JSON object literal.
    let q = parse_query(
        r#"Event.create({ name: "launch", created: "1970-01-01T00:00:00.500Z", blob: "aGVsbG8=", meta: { "k": 1, "tags": ["a", "b"] } })"#,
    )
    .unwrap();
    let id = match execute(&ExecContext::new(&db, None), &q).unwrap() {
        QueryOutput::Single(o) => o.id,
        _ => panic!("expected Single"),
    };
    let obj = db.get("Event", id).unwrap();
    assert_eq!(obj.fields.get("created"), Some(&Value::DateTime(500)));
    assert_eq!(
        obj.fields.get("blob"),
        Some(&Value::Bytes(bytes::Bytes::from_static(b"hello")))
    );
    assert_eq!(
        obj.fields.get("meta"),
        Some(&Value::Json(serde_json::json!({"k": 1, "tags": ["a", "b"]})))
    );

    // An integer epoch-millis literal also coerces to DateTime.
    let q2 = parse_query(r#"Event.create({ name: "x", created: 1234 })"#).unwrap();
    let id2 = match execute(&ExecContext::new(&db, None), &q2).unwrap() {
        QueryOutput::Single(o) => o.id,
        _ => panic!(),
    };
    assert_eq!(
        db.get("Event", id2).unwrap().fields.get("created"),
        Some(&Value::DateTime(1234))
    );

    // A malformed datetime / base64 is a clean type error, not a panic.
    let bad_dt = parse_query(r#"Event.create({ created: "not-a-date" })"#).unwrap();
    assert!(execute(&ExecContext::new(&db, None), &bad_dt).is_err());
    let bad_b64 = parse_query(r#"Event.create({ blob: "@@@@" })"#).unwrap();
    assert!(execute(&ExecContext::new(&db, None), &bad_b64).is_err());
}

#[test]
fn execute_create_batch() {
    let dir = tempfile::tempdir().unwrap();
    let db = test_db(dir.path());

    let q = parse_query(
        r#"User.create_batch([
                { name: "Alice", age: 25, active: true },
                { name: "Bob", age: 30, active: true },
                { name: "Carol", age: 35, active: false }
            ])"#,
    )
    .unwrap();
    let result = execute(&ExecContext::new(&db, None), &q).unwrap();
    let objs = match result {
        QueryOutput::Objects(objs) => objs,
        other => panic!("expected Objects, got {other:?}"),
    };
    assert_eq!(objs.len(), 3);
    let names: Vec<_> = objs
        .iter()
        .map(|o| o.fields.get("name").cloned().unwrap())
        .collect();
    assert!(names.contains(&Value::String("Alice".into())));
    assert!(names.contains(&Value::String("Bob".into())));
    assert!(names.contains(&Value::String("Carol".into())));

    // Round-trip: confirm we can read each back.
    for o in &objs {
        let q = parse_query(&format!("User.get({})", o.id)).unwrap();
        let result = execute(&ExecContext::new(&db, None), &q).unwrap();
        match result {
            QueryOutput::Objects(o2) => assert_eq!(o2.len(), 1),
            _ => panic!("expected Objects"),
        }
    }
}

#[test]
fn execute_update() {
    let dir = tempfile::tempdir().unwrap();
    let db = test_db(dir.path());

    let alice = create_user(&db, "Alice", 25);

    let q = parse_query(&format!(
        r#"User.get({}).update({{ age: 26 }})"#,
        alice.id
    ))
    .unwrap();
    let result = execute(&ExecContext::new(&db, None), &q).unwrap();

    match result {
        QueryOutput::Single(obj) => {
            assert_eq!(obj.fields.get("age"), Some(&Value::U32(26)));
        }
        _ => panic!("expected Single"),
    }
}

#[test]
fn execute_delete() {
    let dir = tempfile::tempdir().unwrap();
    let db = test_db(dir.path());

    let alice = create_user(&db, "Alice", 25);

    let q = parse_query(&format!("User.get({}).delete()", alice.id)).unwrap();
    let result = execute(&ExecContext::new(&db, None), &q).unwrap();
    assert!(matches!(result, QueryOutput::Done));

    assert!(db.get("User", alice.id).is_err());
}

#[test]
fn execute_link_via_query() {
    let dir = tempfile::tempdir().unwrap();
    let db = test_db(dir.path());

    let alice = create_user(&db, "Alice", 25);
    let bob = create_user(&db, "Bob", 30);

    // Link via the query language — resolver finds the friends field automatically.
    let q = parse_query(&format!(
        "User.get({}).link(User.get({}))",
        alice.id, bob.id
    ))
    .unwrap();
    let result = execute(&ExecContext::new(&db, None), &q).unwrap();
    assert!(matches!(result, QueryOutput::Done));

    // Verify the link landed via direct db query.
    let links = db.get_links("User", alice.id, "friends").unwrap();
    assert_eq!(links.len(), 1);
    assert_eq!(links[0].0, bob.id);
}

fn edge_typed_db(dir: &std::path::Path) -> std::sync::Arc<Database> {
    let schema = parse_schema(
        r#"
            type Tag { label: String }
            type Item {
                name: String
                tags: [Tag] {
                    score: f64
                    count: u64
                    rank: i32
                    big: i64
                    weight: f32
                } @on_delete(remove)
            }
            "#,
    )
    .unwrap();
    Database::open(schema, dir).unwrap()
}

fn make_item_and_tag(db: &Database) -> (u64, u64) {
    let mut itf = FieldMap::new();
    itf.insert("name".into(), Value::String("widget".into()));
    let item = db.create("Item", itf).unwrap();
    let mut tgf = FieldMap::new();
    tgf.insert("label".into(), Value::String("red".into()));
    let tag = db.create("Tag", tgf).unwrap();
    (item.id, tag.id)
}

#[test]
fn link_edge_literals_coerce_to_declared_types() {
    let dir = tempfile::tempdir().unwrap();
    let db = edge_typed_db(dir.path());
    let (item, tag) = make_item_and_tag(&db);

    let q = parse_query(&format!(
        "Item.get({item}).link(Tag.get({tag}), \
             {{ score: 3.5, count: 5, rank: -7, big: 9000000000, weight: 1.25 }})"
    ))
    .unwrap();
    let res = execute(&ExecContext::new(&db, None), &q).unwrap();
    assert!(matches!(res, QueryOutput::Done));

    let links = db.get_links("Item", item, "tags").unwrap();
    assert_eq!(links.len(), 1);
    let e = &links[0].1;
    // Each edge literal must land in its DECLARED Value variant — the
    // best-effort default would store F32/U32/I64 here (the bug).
    assert_eq!(e.get("score"), Some(&Value::F64(3.5)), "f64 -> F64, not F32");
    assert_eq!(e.get("count"), Some(&Value::U64(5)), "u64 -> U64, not U32");
    assert_eq!(e.get("rank"), Some(&Value::I32(-7)), "i32 -> I32, not I64");
    assert_eq!(e.get("big"), Some(&Value::I64(9_000_000_000)), "i64 -> I64");
    assert_eq!(e.get("weight"), Some(&Value::F32(1.25)), "f32 -> F32");
}

#[test]
fn link_edge_int_literal_widens_into_float_field() {
    let dir = tempfile::tempdir().unwrap();
    let db = edge_typed_db(dir.path());
    let (item, tag) = make_item_and_tag(&db);

    // `score: 5` (an Int literal) must widen into the declared f64 field.
    let q = parse_query(&format!(
        "Item.get({item}).link(Tag.get({tag}), {{ score: 5 }})"
    ))
    .unwrap();
    execute(&ExecContext::new(&db, None), &q).unwrap();

    let links = db.get_links("Item", item, "tags").unwrap();
    assert_eq!(links[0].1.get("score"), Some(&Value::F64(5.0)));
}

#[test]
fn link_edge_null_literal_is_allowed() {
    let dir = tempfile::tempdir().unwrap();
    let db = edge_typed_db(dir.path());
    let (item, tag) = make_item_and_tag(&db);

    // `null` is valid for any edge-field type (matches validate_edge_value).
    let q = parse_query(&format!(
        "Item.get({item}).link(Tag.get({tag}), {{ score: null }})"
    ))
    .unwrap();
    execute(&ExecContext::new(&db, None), &q).unwrap();
    assert_eq!(db.get_links("Item", item, "tags").unwrap()[0].1.get("score"), Some(&Value::Null));
}

#[test]
fn link_edge_unknown_field_is_rejected() {
    let dir = tempfile::tempdir().unwrap();
    let db = edge_typed_db(dir.path());
    let (item, tag) = make_item_and_tag(&db);

    let q = parse_query(&format!(
        "Item.get({item}).link(Tag.get({tag}), {{ nope: 1 }})"
    ))
    .unwrap();
    let res = execute(&ExecContext::new(&db, None), &q);
    assert!(res.is_err(), "an undeclared edge field must be rejected");
}
