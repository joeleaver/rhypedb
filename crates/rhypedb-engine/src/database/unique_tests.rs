//! Unique constraints: on create, update and batches, lookups by unique value,
//! freeing a value on null, and index cleanup on cascade.

use rhypedb_schema::parser::parse_schema;

use super::test_support::test_schema;
use super::*;

#[test]
fn unique_constraint_on_create() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(test_schema(), dir.path()).unwrap();

    let mut f1 = FieldMap::new();
    f1.insert("name".into(), Value::String("Alice".into()));
    f1.insert("email".into(), Value::String("alice@example.com".into()));
    db.create("User", f1).unwrap();

    // Same email should fail.
    let mut f2 = FieldMap::new();
    f2.insert("name".into(), Value::String("Bob".into()));
    f2.insert("email".into(), Value::String("alice@example.com".into()));
    let result = db.create("User", f2);
    assert!(matches!(result, Err(EngineError::UniqueViolation { .. })));
}

#[test]
fn unique_constraint_allows_different_values() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(test_schema(), dir.path()).unwrap();

    let mut f1 = FieldMap::new();
    f1.insert("name".into(), Value::String("Alice".into()));
    f1.insert("email".into(), Value::String("alice@example.com".into()));
    db.create("User", f1).unwrap();

    let mut f2 = FieldMap::new();
    f2.insert("name".into(), Value::String("Bob".into()));
    f2.insert("email".into(), Value::String("bob@example.com".into()));
    db.create("User", f2).unwrap(); // should succeed
}

#[test]
fn find_by_unique_returns_matching_object_or_none() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(test_schema(), dir.path()).unwrap();

    let mut f = FieldMap::new();
    f.insert("name".into(), Value::String("Alice".into()));
    f.insert("email".into(), Value::String("alice@example.com".into()));
    let alice = db.create("User", f).unwrap();

    // Hit: the unique email resolves to exactly Alice.
    let got = db
        .find_by_unique("User", "email", &Value::String("alice@example.com".into()))
        .unwrap();
    assert_eq!(got.map(|o| o.id), Some(alice.id));

    // Miss: no row with that email.
    assert!(
        db.find_by_unique("User", "email", &Value::String("nobody@example.com".into()))
            .unwrap()
            .is_none()
    );

    // After delete, the unique lookup no longer finds it.
    db.delete("User", alice.id).unwrap();
    assert!(
        db.find_by_unique("User", "email", &Value::String("alice@example.com".into()))
            .unwrap()
            .is_none()
    );

    // is_field_unique reflects the schema.
    assert!(db.is_field_unique("User", "email"));
    assert!(!db.is_field_unique("User", "name"));
}

/// GH #27: after a reopen (data in SSTs, not the memtable), a `@unique`
/// String that is a prefix of another stored value (`a1` vs `a10`) must
/// still be found, and creating a duplicate must still be refused.
#[test]
fn find_by_unique_prefix_value_survives_reopen() {
    const SCHEMA: &str = "type Thing {\n    key: String @unique\n}\n";
    let dir = tempfile::tempdir().unwrap();
    let create = |db: &DatabaseCore, k: &str| {
        let mut f = FieldMap::new();
        f.insert("key".to_string(), Value::String(k.into()));
        db.create("Thing", f)
    };
    let find = |db: &DatabaseCore, k: &str| {
        db.find_by_unique("Thing", "key", &Value::String(k.into()))
            .unwrap()
            .map(|o| o.id)
    };
    let (id_a1, id_a10);
    {
        let db = Database::open(parse_schema(SCHEMA).unwrap(), dir.path()).unwrap();
        id_a1 = create(&db, "a1").unwrap().id;
        id_a10 = create(&db, "a10").unwrap().id;
        create(&db, "a100").unwrap();
        assert_eq!(find(&db, "a1"), Some(id_a1));
        assert!(create(&db, "a1").is_err());
    }
    let db = Database::open(parse_schema(SCHEMA).unwrap(), dir.path()).unwrap();
    assert_eq!(find(&db, "a10"), Some(id_a10));
    assert_eq!(find(&db, "a1"), Some(id_a1), "prefix key lost after reopen");
    assert!(
        create(&db, "a1").is_err(),
        "duplicate @unique value accepted after reopen"
    );
    assert_eq!(db.scan_type("Thing").unwrap().len(), 3);
}

#[test]
fn unique_constraint_on_update() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(test_schema(), dir.path()).unwrap();

    let mut f1 = FieldMap::new();
    f1.insert("name".into(), Value::String("Alice".into()));
    f1.insert("email".into(), Value::String("alice@example.com".into()));
    db.create("User", f1).unwrap();

    let mut f2 = FieldMap::new();
    f2.insert("name".into(), Value::String("Bob".into()));
    f2.insert("email".into(), Value::String("bob@example.com".into()));
    let bob = db.create("User", f2).unwrap();

    // Updating bob's email to alice's should fail.
    let mut updates = FieldMap::new();
    updates.insert("email".into(), Value::String("alice@example.com".into()));
    let result = db.update("User", bob.id, updates);
    assert!(matches!(result, Err(EngineError::UniqueViolation { .. })));
}

#[test]
fn update_unique_field_to_null_frees_value_for_reuse() {
    // Regression: updating a `@unique` field FROM a value TO Null used to
    // skip the `u:` removal entirely (the old guard gated removal on the
    // NEW value being non-null), dangling `u:<type>:<field>:<old>` -> the
    // freed value could no longer be re-created/re-assigned (false
    // UniqueViolation) and a bare `find_by_unique` probe returned the stale
    // row. After update-to-null the value must be fully released.
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(test_schema(), dir.path()).unwrap();

    let mut f = FieldMap::new();
    f.insert("name".into(), Value::String("Alice".into()));
    f.insert("email".into(), Value::String("alice@example.com".into()));
    let alice = db.create("User", f).unwrap();

    // Null out the unique field.
    let mut updates = FieldMap::new();
    updates.insert("email".into(), Value::Null);
    db.update("User", alice.id, updates).unwrap();

    // (b/c) The bare unique probe no longer resolves the freed value — i.e.
    // the `u:` key is actually gone (find_by_unique does NOT re-filter, so a
    // hit here would mean a dangling key still on disk).
    assert!(
        db.find_by_unique("User", "email", &Value::String("alice@example.com".into()))
            .unwrap()
            .is_none(),
        "the old unique key must be removed when the field is set to Null"
    );

    // (a) The freed value can be claimed by a brand-new row.
    let mut f2 = FieldMap::new();
    f2.insert("name".into(), Value::String("Bob".into()));
    f2.insert("email".into(), Value::String("alice@example.com".into()));
    let bob = db
        .create("User", f2)
        .expect("re-creating the freed unique value must succeed");

    // ...and the probe now resolves to the NEW owner.
    assert_eq!(
        db.find_by_unique("User", "email", &Value::String("alice@example.com".into()))
            .unwrap()
            .map(|o| o.id),
        Some(bob.id)
    );

    // The nulled row is still live, just no longer holding the value.
    let alice_now = db.get("User", alice.id).unwrap();
    assert_ne!(
        alice_now.fields.get("email"),
        Some(&Value::String("alice@example.com".into()))
    );
}

#[test]
fn update_unique_field_can_be_claimed_again_via_update() {
    // The freed value must also be reusable via UPDATE (not only create),
    // and the uniqueness constraint must re-apply once it is re-claimed.
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(test_schema(), dir.path()).unwrap();

    let mut f = FieldMap::new();
    f.insert("email".into(), Value::String("a@x.com".into()));
    let a = db.create("User", f).unwrap();

    let mut f = FieldMap::new();
    f.insert("email".into(), Value::String("b@x.com".into()));
    let b = db.create("User", f).unwrap();

    // a -> Null releases "a@x.com".
    let mut up = FieldMap::new();
    up.insert("email".into(), Value::Null);
    db.update("User", a.id, up).unwrap();

    // b can now take the freed value.
    let mut up = FieldMap::new();
    up.insert("email".into(), Value::String("a@x.com".into()));
    db.update("User", b.id, up)
        .expect("re-claiming the freed value via update must succeed");
    assert_eq!(
        db.find_by_unique("User", "email", &Value::String("a@x.com".into()))
            .unwrap()
            .map(|o| o.id),
        Some(b.id)
    );

    // Constraint re-applies: a trying to re-take it now collides with b.
    let mut up = FieldMap::new();
    up.insert("email".into(), Value::String("a@x.com".into()));
    assert!(matches!(
        db.update("User", a.id, up),
        Err(EngineError::UniqueViolation { .. })
    ));
}

#[test]
fn update_to_null_on_one_unique_field_leaves_a_sibling_unique_field_intact() {
    // Two @unique fields on one type: nulling ONE in an update must free
    // exactly that value and leave the other field's claim untouched (the
    // per-field loop must not over-remove). Uses a local schema so the
    // shared test_schema fixture stays single-unique.
    let schema = parse_schema(
        r#"
        type Account {
            email: String @unique
            handle: String @unique
        }
        "#,
    )
    .unwrap();
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(schema, dir.path()).unwrap();

    let mut f = FieldMap::new();
    f.insert("email".into(), Value::String("e@x.com".into()));
    f.insert("handle".into(), Value::String("h1".into()));
    let acc = db.create("Account", f).unwrap();

    // Null ONLY email; handle is left as-is in the same update call.
    let mut up = FieldMap::new();
    up.insert("email".into(), Value::Null);
    db.update("Account", acc.id, up).unwrap();

    // email freed...
    assert!(
        db.find_by_unique("Account", "email", &Value::String("e@x.com".into()))
            .unwrap()
            .is_none()
    );
    let mut f2 = FieldMap::new();
    f2.insert("email".into(), Value::String("e@x.com".into()));
    db.create("Account", f2)
        .expect("the nulled unique value must be reusable");

    // ...but handle is STILL held by acc (not collaterally removed).
    assert_eq!(
        db.find_by_unique("Account", "handle", &Value::String("h1".into()))
            .unwrap()
            .map(|o| o.id),
        Some(acc.id)
    );
    let mut f3 = FieldMap::new();
    f3.insert("handle".into(), Value::String("h1".into()));
    assert!(
        matches!(
            db.create("Account", f3),
            Err(EngineError::UniqueViolation { .. })
        ),
        "the sibling unique value must remain claimed"
    );
}

#[test]
fn unique_constraint_within_create_batch() {
    // Rows in ONE create_batch carrying the same @unique value must be
    // rejected wherever the collision sits. Regression: before the
    // staged-set fix, a buffered unique-index put was invisible to a later
    // row's storage read, so the dup rows committed silently (only
    // collisions vs ALREADY-committed rows were caught).
    let row = |name: &str, email: &str| {
        let mut f = FieldMap::new();
        f.insert("name".into(), Value::String(name.into()));
        f.insert("email".into(), Value::String(email.into()));
        f
    };

    // The duplicate's position inside the batch must not matter: adjacent,
    // non-adjacent, and a triple all have to fail. Each runs in a fresh db
    // so the atomicity assertion below is independent.
    let layouts: Vec<Vec<FieldMap>> = vec![
        // adjacent (rows 0,1)
        vec![row("A", "dup@x.com"), row("B", "dup@x.com")],
        // non-adjacent (rows 0,2; row 1 distinct)
        vec![row("A", "dup@x.com"), row("B", "mid@x.com"), row("C", "dup@x.com")],
        // triple identical
        vec![row("A", "dup@x.com"), row("B", "dup@x.com"), row("C", "dup@x.com")],
    ];
    for layout in layouts {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(test_schema(), dir.path()).unwrap();
        let result = db.create_batch("User", layout);
        assert!(
            matches!(result, Err(EngineError::UniqueViolation { .. })),
            "a duplicate @unique value anywhere in one batch must violate, got {result:?}"
        );
        // Atomicity: the batch failed, so NO row may have landed — not even
        // the distinct ones, otherwise the slot would now be taken.
        assert!(
            db.scan_type("User").unwrap().is_empty(),
            "a failed create_batch must leave no rows behind"
        );
        // And the value is still free: a single create with it now succeeds.
        db.create("User", row("Late", "dup@x.com")).unwrap();
    }
}

#[test]
fn create_batch_rejects_dup_against_both_committed_and_staged() {
    // Both checks must fire in the same batch: a value already committed
    // (caught by the storage probe) AND an intra-batch dup (caught by the
    // staged set).
    let row = |name: &str, email: &str| {
        let mut f = FieldMap::new();
        f.insert("name".into(), Value::String(name.into()));
        f.insert("email".into(), Value::String(email.into()));
        f
    };
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(test_schema(), dir.path()).unwrap();

    // Pre-commit one row.
    db.create("User", row("Alice", "alice@example.com")).unwrap();

    // A batch colliding with the committed row (storage probe path).
    assert!(matches!(
        db.create_batch("User", vec![row("Eve", "alice@example.com")]),
        Err(EngineError::UniqueViolation { .. })
    ));
    // A batch with a fresh-but-internally-duplicated value (staged path).
    assert!(matches!(
        db.create_batch("User", vec![row("Bob", "bob@example.com"), row("Bob2", "bob@example.com")]),
        Err(EngineError::UniqueViolation { .. })
    ));
    // Only Alice ever committed.
    assert_eq!(db.scan_type("User").unwrap().len(), 1);
}

#[test]
fn create_batch_allows_distinct_unique_values() {
    // The staged-set check must NOT reject a batch whose @unique values are
    // all distinct.
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(test_schema(), dir.path()).unwrap();

    let row = |name: &str, email: &str| {
        let mut f = FieldMap::new();
        f.insert("name".into(), Value::String(name.into()));
        f.insert("email".into(), Value::String(email.into()));
        f
    };

    let rows = vec![
        row("Alice", "alice@example.com"),
        row("Bob", "bob@example.com"),
        row("Carol", "carol@example.com"),
    ];
    let out = db.create_batch("User", rows).unwrap();
    assert_eq!(out.len(), 3);
    assert_eq!(db.scan_type("User").unwrap().len(), 3);

    // A second batch colliding with an ALREADY-committed value still fails.
    let collide = vec![row("Dave", "alice@example.com")];
    assert!(matches!(
        db.create_batch("User", collide),
        Err(EngineError::UniqueViolation { .. })
    ));
}

#[test]
fn unique_index_cleaned_on_cascade_delete() {
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(
        r#"
        type User {
            name: String
        }
        type Post {
            slug: String @unique
            author: User @on_delete(cascade)
        }
        "#,
    )
    .unwrap();
    let db = Database::open(schema, dir.path()).unwrap();

    let mut uf = FieldMap::new();
    uf.insert("name".into(), Value::String("Alice".into()));
    let alice = db.create("User", uf).unwrap();

    let mut pf = FieldMap::new();
    pf.insert("slug".into(), Value::String("hello-world".into()));
    let post = db.create("Post", pf).unwrap();
    db.link("Post", post.id, "author", alice.id, None).unwrap();

    // Delete alice — cascades to post.
    db.delete("User", alice.id).unwrap();

    // Now creating a new post with the same slug should succeed
    // because the unique index was cleaned up.
    let mut uf2 = FieldMap::new();
    uf2.insert("name".into(), Value::String("Bob".into()));
    let bob = db.create("User", uf2).unwrap();

    let mut pf2 = FieldMap::new();
    pf2.insert("slug".into(), Value::String("hello-world".into()));
    let post2 = db.create("Post", pf2).unwrap();
    db.link("Post", post2.id, "author", bob.id, None).unwrap();

    assert_eq!(
        db.get("Post", post2.id).unwrap().fields.get("slug"),
        Some(&Value::String("hello-world".into()))
    );
}
