//! Change subscriptions: create, update, delete and cascade-delete events.

use rhypedb_schema::parser::parse_schema;

use super::test_support::test_schema;
use super::*;

#[test]
fn subscription_receives_create_event() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(test_schema(), dir.path()).unwrap();

    let (_id, rx) = db
        .subscriptions()
        .subscribe(rhypedb_subscribe::SubscriptionFilter::for_type("User"));

    let mut f = FieldMap::new();
    f.insert("name".into(), Value::String("Alice".into()));
    let user = db.create("User", f).unwrap();

    let event = rx.recv_timeout(std::time::Duration::from_secs(1)).unwrap();
    assert_eq!(event.kind, rhypedb_subscribe::ChangeKind::Create);
    assert_eq!(event.type_name, "User");
    assert_eq!(event.object_id, user.id);
}

#[test]
fn subscription_receives_update_event() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(test_schema(), dir.path()).unwrap();

    let mut f = FieldMap::new();
    f.insert("name".into(), Value::String("Alice".into()));
    let user = db.create("User", f).unwrap();

    let (_id, rx) =
        db.subscriptions()
            .subscribe(rhypedb_subscribe::SubscriptionFilter::for_object(
                "User", user.id,
            ));

    let mut updates = FieldMap::new();
    updates.insert("name".into(), Value::String("Bob".into()));
    db.update("User", user.id, updates).unwrap();

    let event = rx.recv_timeout(std::time::Duration::from_secs(1)).unwrap();
    assert_eq!(event.kind, rhypedb_subscribe::ChangeKind::Update);
    assert_eq!(event.object_id, user.id);
}

#[test]
fn subscription_receives_delete_event() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(test_schema(), dir.path()).unwrap();

    let mut f = FieldMap::new();
    f.insert("name".into(), Value::String("Alice".into()));
    let user = db.create("User", f).unwrap();

    let (_id, rx) = db
        .subscriptions()
        .subscribe(rhypedb_subscribe::SubscriptionFilter::for_type("User"));
    // Drain the create event.
    let _ = rx.recv_timeout(std::time::Duration::from_secs(1));

    db.delete("User", user.id).unwrap();

    let event = rx.recv_timeout(std::time::Duration::from_secs(1)).unwrap();
    assert_eq!(event.kind, rhypedb_subscribe::ChangeKind::Delete);
    assert_eq!(event.object_id, user.id);
    // The Delete event now carries the deleted object's scalar fields,
    // the same payload create/update emit — a subscriber learns *which*
    // object went away, not just an opaque id.
    let fields = event
        .fields
        .expect("delete event carries the deleted object's scalar fields");
    assert_eq!(fields.get("name").and_then(|v| v.as_str()), Some("Alice"));
}

#[test]
fn subscription_receives_cascade_delete_events() {
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(
        r#"
        type User { name: String }
        type Post {
            title: String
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
    pf.insert("title".into(), Value::String("Post 1".into()));
    let post = db.create("Post", pf).unwrap();
    db.link("Post", post.id, "author", alice.id, None).unwrap();

    // Subscribe to all delete events.
    let mut filter = rhypedb_subscribe::SubscriptionFilter::all();
    filter.kinds = vec![rhypedb_subscribe::ChangeKind::Delete];
    let (_id, rx) = db.subscriptions().subscribe(filter);

    db.delete("User", alice.id).unwrap();

    // Should receive delete events for both User and Post.
    let mut by_type: std::collections::HashMap<
        String,
        Option<std::collections::HashMap<String, serde_json::Value>>,
    > = std::collections::HashMap::new();
    for _ in 0..2 {
        if let Ok(event) = rx.recv_timeout(std::time::Duration::from_secs(1)) {
            by_type.insert(event.type_name.clone(), event.fields.clone());
        }
    }
    let mut deleted_types: Vec<String> = by_type.keys().cloned().collect();
    deleted_types.sort();
    assert_eq!(deleted_types, vec!["Post", "User"]);

    // The directly-deleted User carries its scalar fields...
    let user_fields = by_type
        .get("User")
        .unwrap()
        .as_ref()
        .expect("User delete carries fields");
    assert_eq!(
        user_fields.get("name").and_then(|v| v.as_str()),
        Some("Alice")
    );
    // ...and so does the CASCADE-deleted Post (Option B: scalar-bearing
    // types get their blob read on the cascade path so the Delete event is
    // as informative as a direct delete's).
    let post_fields = by_type
        .get("Post")
        .unwrap()
        .as_ref()
        .expect("cascade-deleted Post carries fields");
    assert_eq!(
        post_fields.get("title").and_then(|v| v.as_str()),
        Some("Post 1")
    );
}

#[test]
fn cascade_delete_event_for_edge_only_type_has_no_fields() {
    // An edge-only join row (only relation fields, no scalars) keeps the
    // zero-read cascade fast path: its blob is never read, so its Delete
    // event carries `fields: None`. This is the deliberate Option-B
    // boundary — there's no identifying scalar data to report anyway.
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(
        r#"
        type User { name: String }
        type Membership {
            user: User @on_delete(cascade)
        }
        "#,
    )
    .unwrap();
    let db = Database::open(schema, dir.path()).unwrap();

    let mut uf = FieldMap::new();
    uf.insert("name".into(), Value::String("Alice".into()));
    let alice = db.create("User", uf).unwrap();

    let membership = db.create("Membership", FieldMap::new()).unwrap();
    db.link("Membership", membership.id, "user", alice.id, None)
        .unwrap();

    let mut filter = rhypedb_subscribe::SubscriptionFilter::all();
    filter.kinds = vec![rhypedb_subscribe::ChangeKind::Delete];
    let (_id, rx) = db.subscriptions().subscribe(filter);

    db.delete("User", alice.id).unwrap();

    let mut by_type: std::collections::HashMap<
        String,
        Option<std::collections::HashMap<String, serde_json::Value>>,
    > = std::collections::HashMap::new();
    for _ in 0..2 {
        if let Ok(event) = rx.recv_timeout(std::time::Duration::from_secs(1)) {
            by_type.insert(event.type_name.clone(), event.fields.clone());
        }
    }

    // User (scalar-bearing, direct) carries fields.
    assert_eq!(
        by_type
            .get("User")
            .unwrap()
            .as_ref()
            .and_then(|f| f.get("name"))
            .and_then(|v| v.as_str()),
        Some("Alice")
    );
    // Membership (edge-only, cascade) carries NO fields — blob never read.
    assert_eq!(
        *by_type
            .get("Membership")
            .expect("Membership delete event delivered"),
        None
    );
}

#[test]
fn direct_delete_event_for_edge_only_type_has_no_fields() {
    // A TOP-LEVEL delete of an edge-only type must agree with the cascade
    // case: `fields: None`. The top-level path reads the blob for the
    // existence check even though the type has no scalar fields, so the
    // capture is gated on `has_scalar` (not merely "the blob was read") to
    // avoid emitting an empty `Some({})` that would disagree with a cascade
    // delete of the same type.
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(
        r#"
        type User { name: String }
        type Membership {
            user: User @on_delete(cascade)
        }
        "#,
    )
    .unwrap();
    let db = Database::open(schema, dir.path()).unwrap();

    let mut uf = FieldMap::new();
    uf.insert("name".into(), Value::String("Alice".into()));
    let alice = db.create("User", uf).unwrap();
    let membership = db.create("Membership", FieldMap::new()).unwrap();
    db.link("Membership", membership.id, "user", alice.id, None)
        .unwrap();

    let (_id, rx) = db
        .subscriptions()
        .subscribe(rhypedb_subscribe::SubscriptionFilter::for_type("Membership"));

    // Delete the Membership DIRECTLY (top-level, verify_exists=true).
    db.delete("Membership", membership.id).unwrap();

    let event = rx.recv_timeout(std::time::Duration::from_secs(1)).unwrap();
    assert_eq!(event.kind, rhypedb_subscribe::ChangeKind::Delete);
    assert_eq!(event.object_id, membership.id);
    assert_eq!(
        event.fields, None,
        "a direct delete of an edge-only type must carry no fields (not Some({{}}))"
    );
}
