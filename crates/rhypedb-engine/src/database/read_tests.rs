//! Basic reads: create-and-get, type scans, projections, chunked scans, and
//! id-only / projected multi-gets.

use rhypedb_schema::parser::parse_schema;

use super::test_support::test_schema;
use super::*;

#[test]
fn create_and_get_object() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(test_schema(), dir.path()).unwrap();

    let mut fields = FieldMap::new();
    fields.insert("name".into(), Value::String("Alice".into()));
    fields.insert("email".into(), Value::String("alice@example.com".into()));
    fields.insert("age".into(), Value::U32(30));

    let user = db.create("User", fields).unwrap();
    assert_eq!(user.type_name, "User");
    assert_eq!(
        user.fields.get("name"),
        Some(&Value::String("Alice".into()))
    );

    let fetched = db.get("User", user.id).unwrap();
    assert_eq!(fetched.fields.get("name"), user.fields.get("name"));
    assert_eq!(fetched.fields.get("email"), user.fields.get("email"));
    assert_eq!(fetched.fields.get("age"), user.fields.get("age"));
}

#[test]
fn scan_type_returns_all_objects() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(test_schema(), dir.path()).unwrap();

    for i in 0..5 {
        let mut f = FieldMap::new();
        f.insert("name".into(), Value::String(format!("User{i}")));
        db.create("User", f).unwrap();
    }

    let all = db.scan_type("User").unwrap();
    assert_eq!(all.len(), 5);

    let names: Vec<_> = all
        .iter()
        .filter_map(|o| match o.fields.get("name") {
            Some(Value::String(s)) => Some(s.clone()),
            _ => None,
        })
        .collect();
    assert!(names.contains(&"User0".to_string()));
    assert!(names.contains(&"User4".to_string()));
}

#[test]
fn scan_type_excludes_deleted() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(test_schema(), dir.path()).unwrap();

    let mut f1 = FieldMap::new();
    f1.insert("name".into(), Value::String("Alice".into()));
    let alice = db.create("User", f1).unwrap();

    let mut f2 = FieldMap::new();
    f2.insert("name".into(), Value::String("Bob".into()));
    db.create("User", f2).unwrap();

    db.delete("User", alice.id).unwrap();

    let all = db.scan_type("User").unwrap();
    assert_eq!(all.len(), 1);
    assert_eq!(
        all[0].fields.get("name"),
        Some(&Value::String("Bob".into()))
    );
}

#[test]
fn get_projected_returns_only_requested_fields() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(test_schema(), dir.path()).unwrap();

    let mut fields = FieldMap::new();
    fields.insert("name".into(), Value::String("Alice".into()));
    fields.insert("email".into(), Value::String("alice@example.com".into()));
    fields.insert("age".into(), Value::U32(30));
    let user = db.create("User", fields).unwrap();

    let proj = db.get_projected("User", user.id, &["name", "age"]).unwrap();
    assert_eq!(proj.id, user.id);
    assert_eq!(proj.fields.len(), 2);
    assert_eq!(proj.fields.get("name"), Some(&Value::String("Alice".into())));
    assert_eq!(proj.fields.get("age"), Some(&Value::U32(30)));
    assert!(!proj.fields.contains_key("email"), "email was not projected");

    // Projected values agree with a full get.
    let full = db.get("User", user.id).unwrap();
    assert_eq!(proj.fields.get("name"), full.fields.get("name"));
    assert_eq!(proj.fields.get("age"), full.fields.get("age"));
}

#[test]
fn get_projected_missing_object_errors() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(test_schema(), dir.path()).unwrap();
    let err = db.get_projected("User", 9999, &["name"]).unwrap_err();
    assert!(
        matches!(err, EngineError::ObjectNotFound { .. }),
        "expected ObjectNotFound, got {err:?}"
    );
}

#[test]
fn scan_type_projected_returns_only_requested_fields() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(test_schema(), dir.path()).unwrap();

    for i in 0..5 {
        let mut f = FieldMap::new();
        f.insert("name".into(), Value::String(format!("User{i}")));
        f.insert("email".into(), Value::String(format!("u{i}@x.com")));
        f.insert("age".into(), Value::U32(20 + i));
        db.create("User", f).unwrap();
    }

    let projected = db.scan_type_projected("User", &["name"]).unwrap();
    assert_eq!(projected.len(), 5);
    for obj in &projected {
        assert_eq!(obj.fields.len(), 1, "only `name` should be materialized");
        assert!(matches!(obj.fields.get("name"), Some(Value::String(_))));
    }

    // Same id set + same name values as a full scan.
    let mut proj_names: Vec<_> = projected
        .iter()
        .filter_map(|o| match o.fields.get("name") {
            Some(Value::String(s)) => Some(s.clone()),
            _ => None,
        })
        .collect();
    let mut full_names: Vec<_> = db
        .scan_type("User")
        .unwrap()
        .iter()
        .filter_map(|o| match o.fields.get("name") {
            Some(Value::String(s)) => Some(s.clone()),
            _ => None,
        })
        .collect();
    proj_names.sort();
    full_names.sort();
    assert_eq!(proj_names, full_names);
}

#[test]
fn scan_chunk_visits_every_object_ascending_and_bounded() {
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(r#"type Item { n: u32 }"#).unwrap();
    let db = Database::open(schema, dir.path()).unwrap();

    // Far more objects than the chunk cap, so the walk spans many chunks.
    let count = 250u32;
    for n in 0..count {
        let mut f = FieldMap::new();
        f.insert("n".into(), Value::U32(n));
        db.create("Item", f).unwrap();
    }

    let snapshot = db.storage.read_snapshot();
    let max_distinct = 16usize;
    let mut cursor = 0u64;
    let mut collected: Vec<(u64, u32)> = Vec::new();
    let mut chunks = 0;
    loop {
        let chunk = db.scan_chunk("Item", &snapshot, cursor, max_distinct).unwrap();
        assert!(chunk.objects.len() <= max_distinct, "chunk respects the cap");
        for obj in &chunk.objects {
            let Some(Value::U32(n)) = obj.fields.get("n") else {
                panic!("missing/bad field on {}", obj.id)
            };
            collected.push((obj.id, *n));
        }
        chunks += 1;
        match chunk.next_cursor {
            Some(next) if chunk.more => cursor = next,
            _ => break,
        }
    }

    assert!(chunks > 1, "walk should span multiple chunks, got {chunks}");
    assert!(
        collected.windows(2).all(|w| w[0].0 < w[1].0),
        "ascending, de-duplicated ids"
    );
    assert_eq!(collected.len() as u32, count);

    // Identical set to the materializing scan_type.
    let mut want: Vec<(u64, u32)> = db
        .scan_type("Item")
        .unwrap()
        .into_iter()
        .map(|o| match o.fields.get("n") {
            Some(Value::U32(n)) => (o.id, *n),
            _ => panic!("bad object"),
        })
        .collect();
    want.sort_by_key(|(id, _)| *id);
    assert_eq!(collected, want, "chunked scan == scan_type set");
}

#[test]
fn scan_chunk_empty_type_terminates_immediately() {
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(r#"type Item { n: u32 }"#).unwrap();
    let db = Database::open(schema, dir.path()).unwrap();
    let snapshot = db.storage.read_snapshot();
    let chunk = db.scan_chunk("Item", &snapshot, 0, 16).unwrap();
    assert!(chunk.objects.is_empty());
    assert_eq!(chunk.next_cursor, None);
    assert!(!chunk.more, "exhausted range must report more=false");
}

#[test]
fn scan_chunk_advances_past_long_tombstone_run() {
    // A contiguous deleted run longer than the chunk cap must NOT strand the
    // live objects beyond it — the sound stop condition is `!more`, not a
    // short/empty chunk. This is the invariant scan_chunk_raw was built for.
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(r#"type Item { n: u32 }"#).unwrap();
    let db = Database::open(schema, dir.path()).unwrap();
    let count = 100u32;
    let mut ids = Vec::new();
    for n in 0..count {
        let mut f = FieldMap::new();
        f.insert("n".into(), Value::U32(n));
        ids.push(db.create("Item", f).unwrap().id);
    }
    // Delete a 40-wide contiguous run in the middle; chunk cap is 8, so some
    // chunk lands entirely inside the run (zero live, more=true).
    let max_distinct = 8usize;
    for id in &ids[20..60] {
        db.delete("Item", *id).unwrap();
    }

    let snapshot = db.storage.read_snapshot();
    let mut cursor = 0u64;
    let mut seen = std::collections::BTreeSet::new();
    let mut saw_empty_nonfinal_chunk = false;
    loop {
        let chunk = db.scan_chunk("Item", &snapshot, cursor, max_distinct).unwrap();
        if chunk.objects.is_empty() && chunk.more {
            saw_empty_nonfinal_chunk = true;
        }
        for o in &chunk.objects {
            seen.insert(o.id);
        }
        match chunk.next_cursor {
            Some(next) if chunk.more => cursor = next,
            _ => break,
        }
    }

    let expect: std::collections::BTreeSet<u64> =
        ids[..20].iter().chain(ids[60..].iter()).copied().collect();
    assert_eq!(seen, expect, "no live object stranded behind the tombstone run");
    assert!(
        saw_empty_nonfinal_chunk,
        "a chunk should land entirely inside the tombstone run"
    );
}

/// `get_link_ids` returns exactly the ids `get_links` does (forward and
/// `@inverse` relations, in the same order, nothing for an object without
/// links), and `get_many_projected` exactly `get_many`'s objects with only
/// the requested fields (same order, dedup, missing ids skipped, unknown
/// field names ignored).
#[test]
fn id_only_links_and_projected_get_many_match_their_full_forms() {
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(
        r#"
        type Label { name: String  messages: [Message] @inverse(Message.labels) }
        type Thread { subject: String }
        type Message {
            unread: Bool
            body: String
            thread: Thread
            account: Thread
            labels: [Label]
        }
        "#,
    )
    .unwrap();
    let db = Database::open(schema, dir.path()).unwrap();
    let mk = |t: &str, f: &[(&str, Value)]| {
        let mut m = FieldMap::new();
        for (k, v) in f {
            m.insert((*k).into(), v.clone());
        }
        db.create(t, m).unwrap().id
    };
    let t = mk("Thread", &[("subject", Value::String("s".into()))]);
    let labels: Vec<u64> = (0..3).map(|i| mk("Label", &[("name", Value::String(format!("L{i}")))])).collect();
    let mut msgs = Vec::new();
    for i in 0..20u64 {
        let m = mk("Message", &[("unread", Value::Bool(i % 2 == 0)), ("body", Value::String("b".repeat(50 * i as usize)))]);
        db.link("Message", m, "thread", t, None).unwrap();
        db.link("Message", m, "account", t, None).unwrap();
        for l in 0..=(i % 3) {
            db.link("Message", m, "labels", labels[l as usize], None).unwrap();
        }
        msgs.push(m);
    }
    let ids = |v: Vec<(u64, FieldMap)>| v.into_iter().map(|(id, _)| id).collect::<Vec<_>>();
    for &l in &labels {
        assert_eq!(db.get_link_ids("Label", l, "messages").unwrap(), ids(db.get_links("Label", l, "messages").unwrap()));
    }
    for &m in &msgs {
        for f in ["labels", "thread", "account"] {
            assert_eq!(db.get_link_ids("Message", m, f).unwrap(), ids(db.get_links("Message", m, f).unwrap()));
        }
    }
    let lone = mk("Label", &[("name", Value::String("none".into()))]);
    assert!(db.get_link_ids("Label", lone, "messages").unwrap().is_empty());
    assert!(db.get_link_ids("Label", lone, "nope").is_err());

    let mut wanted: Vec<u64> = msgs.iter().rev().copied().collect();
    wanted.push(msgs[3]); // duplicate
    wanted.push(999_999); // missing
    let full = db.get_many("Message", &wanted).unwrap();
    let proj = db.get_many_projected("Message", &wanted, &["unread", "no_such_field"]).unwrap();
    assert_eq!(proj.len(), full.len());
    for (p, f) in proj.iter().zip(&full) {
        assert_eq!(p.id, f.id);
        assert_eq!(p.fields.len(), 1);
        assert_eq!(p.fields.get("unread"), f.fields.get("unread"));
    }
}
