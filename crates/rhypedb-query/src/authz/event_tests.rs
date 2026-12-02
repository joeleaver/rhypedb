//! [`change_event_read_allowed`](super::change_event_read_allowed) on the events the engine
//! really publishes: a field event needs its object readable; an edge event needs both its object
//! and the edge's peer readable, each judged on its snapshot as of the commit.

use std::sync::Arc;

use rhypedb_authz::{Principal, RulesProgram};
use rhypedb_engine::database::Database;
use rhypedb_engine::object::{FieldMap, Value};
use rhypedb_schema::parser::parse_schema;
use rhypedb_subscribe::{ChangeEvent, SubscriptionFilter};

use super::change_event_read_allowed;

const SCHEMA: &str = r#"
    type User {
        uid: String
    }
    type Post {
        ownerUid: String
        author: User
    }
"#;

/// Each object is readable by the principal its scalar field names.
const RULES: &str = "
    match Post { allow read: if request.auth.uid == resource.ownerUid; }
    match User { allow read: if request.auth.uid == resource.uid; }
";

fn user(uid: &str) -> Principal {
    Principal::new_authenticated(uid, serde_json::Value::Null)
}

fn create(db: &Database, type_name: &str, field: &str, uid: &str) -> u64 {
    let fields = FieldMap::from([(field.to_string(), Value::String(uid.into()))]);
    db.create(type_name, fields).unwrap().id
}

/// The events `write` publishes.
fn events_of(db: &Database, write: impl FnOnce()) -> Vec<ChangeEvent> {
    let (_sub, rx) = db.subscriptions().subscribe(SubscriptionFilter::all());
    write();
    rx.try_iter().collect()
}

#[test]
fn an_edge_event_needs_its_object_and_its_peer_readable() {
    let dir = tempfile::tempdir().unwrap();
    let db: Arc<Database> = Database::open(parse_schema(SCHEMA).unwrap(), dir.path()).unwrap();
    let rules = RulesProgram::compile(RULES, db.schema()).unwrap();
    let allowed = |ev: &ChangeEvent, uid: &str| change_event_read_allowed(&rules, &user(uid), ev);

    let post = create(&db, "Post", "ownerUid", "u1");
    let (mine, theirs) = (create(&db, "User", "uid", "u1"), create(&db, "User", "uid", "u2"));

    // u1 may read the post and its new author: delivered to u1 only.
    let ev = events_of(&db, || db.link("Post", post, "author", mine, None).unwrap());
    assert_eq!(ev.len(), 1, "User declares no inverse: {ev:?}");
    assert!(ev[0].edge.is_some());
    assert!(allowed(&ev[0], "u1"));
    assert!(!allowed(&ev[0], "u2"), "u2 may not read the post");
    assert!(!change_event_read_allowed(&rules, &Principal::anonymous(), &ev[0]));

    // Relinking to u2's user (to-one: the old edge's Unlink, then the Link).
    // u1 may read the post, but the Link names a user u1 may not read: denied,
    // as a query of the post's author would not show it to u1. The Unlink's
    // peer is u1's own user.
    let ev = events_of(&db, || db.link("Post", post, "author", theirs, None).unwrap());
    let peers: Vec<_> = ev.iter().map(|e| e.edge.as_ref().unwrap().peer_id).collect();
    assert_eq!(peers, [mine, theirs]);
    assert!(allowed(&ev[0], "u1"));
    assert!(!allowed(&ev[1], "u1"), "the peer is unreadable to u1");
    assert!(!allowed(&ev[1], "u2"), "the post is unreadable to u2");

    // A field event is judged on its object alone.
    let rename = FieldMap::from([("ownerUid".to_string(), Value::String("u1".into()))]);
    let ev = events_of(&db, || {
        db.update("Post", post, rename).unwrap();
    });
    assert!(ev[0].edge.is_none() && allowed(&ev[0], "u1"));
}

#[test]
fn an_edge_event_without_a_snapshot_is_denied() {
    let dir = tempfile::tempdir().unwrap();
    let db: Arc<Database> = Database::open(parse_schema(SCHEMA).unwrap(), dir.path()).unwrap();
    let rules = RulesProgram::compile(RULES, db.schema()).unwrap();
    let post = create(&db, "Post", "ownerUid", "u1");
    let mine = create(&db, "User", "uid", "u1");
    let ev = events_of(&db, || db.link("Post", post, "author", mine, None).unwrap());
    let full = ev.into_iter().next().unwrap();

    let mut no_peer = full.clone();
    no_peer.peer_fields = None;
    assert!(!change_event_read_allowed(&rules, &user("u1"), &no_peer));
    let mut no_fields = full;
    no_fields.fields = None;
    assert!(!change_event_read_allowed(&rules, &user("u1"), &no_fields));
}
