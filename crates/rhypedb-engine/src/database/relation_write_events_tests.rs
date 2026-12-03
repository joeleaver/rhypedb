//! Creates with inline relations and cascade deletes publish the edge events a
//! `link` / `unlink` of the same edges would (GH #80), for every end that is
//! still there: a create's targets get a `Link` on each `@inverse` field (the
//! new object's `Create` covers its own side), and an object that survives a
//! cascade gets an `Unlink` for each edge to a deleted object. They share the
//! commit's version and the write's origin, follow that commit's
//! `Create` / `Delete` events, and are not published when nothing commits.

use std::sync::mpsc::Receiver;

use super::*;
use std::path::Path;
use rhypedb_schema::parser::parse_schema;
use rhypedb_subscribe::{ChangeEvent, ChangeKind, EdgeChange, EdgeOp, SubscriptionFilter};

/// `Post.author` and `Comment.by` have `@inverse` fields on `User`;
/// `Note.about` has none. Deleting a user leaves its posts, comments and notes
/// behind (`remove`); deleting a post deletes its comments (`cascade`).
pub(super) fn open(dir: &Path) -> Arc<Database> {
    let schema = parse_schema(
        r#"
        type User {
            name: String
            posts: [Post] @inverse(Post.author)
            comments: [Comment] @inverse(Comment.by)
        }
        type Tag {
            name: String
            posts: [Post] @inverse(Post.tags)
        }
        type Post {
            title: String
            author: User @on_delete(remove)
            tags: [Tag]
            comments: [Comment] @inverse(Comment.post)
        }
        type Comment {
            body: String
            post: Post @on_delete(cascade)
            by: User @on_delete(remove)
        }
        type Note {
            body: String
            about: User @on_delete(remove)
        }
        "#,
    )
    .unwrap();
    Database::open(schema, dir).unwrap()
}

pub(super) fn fields(pairs: &[(&str, Value)]) -> FieldMap {
    pairs.iter().map(|(k, v)| (k.to_string(), v.clone())).collect()
}

pub(super) fn named(db: &Database, type_name: &str, name: &str) -> u64 {
    db.create(type_name, fields(&[("name", Value::String(name.into()))])).unwrap().id
}

pub(super) fn s(v: &str) -> Value {
    Value::String(v.into())
}

pub(super) fn drain(rx: &Receiver<ChangeEvent>) -> Vec<ChangeEvent> {
    rx.try_iter().collect()
}

pub(super) fn edge(op: EdgeOp, field: &str, peer_type: &str, peer_id: u64) -> EdgeChange {
    EdgeChange {
        op,
        field: field.into(),
        peer_type: peer_type.into(),
        peer_id,
    }
}

/// `(kind, type, id, edge)` of each event, after checking that each edge event
/// carries both ends' fields, as `link` / `unlink`'s do (read rules authorize
/// it on them).
pub(super) fn summary(events: &[ChangeEvent]) -> Vec<(ChangeKind, &str, u64, Option<EdgeChange>)> {
    events
        .iter()
        .map(|e| {
            if e.edge.is_some() {
                assert_eq!(e.kind, ChangeKind::Update, "{e:?}");
                assert!(e.fields.is_some(), "an edge event carries its object's fields: {e:?}");
                assert!(e.peer_fields.is_some(), "and its peer's: {e:?}");
            }
            (e.kind, e.type_name.as_str(), e.object_id, e.edge.clone())
        })
        .collect()
}

pub(super) fn field<'e>(fields: &'e Option<HashMap<String, serde_json::Value>>, name: &str) -> Option<&'e str> {
    fields.as_ref()?.get(name)?.as_str()
}

fn assert_one_commit(events: &[ChangeEvent], origin: Option<u64>) {
    assert!(!events.is_empty());
    assert!(
        events.iter().all(|e| e.version == events[0].version && e.origin == origin),
        "{events:?}"
    );
}

#[test]
fn create_with_an_inline_relation_publishes_the_targets_inverse_link() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let alice = named(&db, "User", "alice");
    let tag = named(&db, "Tag", "rust");
    let (_s, rx) = db.subscriptions().subscribe(SubscriptionFilter::all());

    let post = db
        .create_with_origin(
            "Post",
            fields(&[("title", s("hello")), ("author", Value::U64(alice)), ("tags", Value::U64(tag))]),
            Some(7),
        )
        .unwrap()
        .id;
    let events = drain(&rx);
    let mut got = summary(&events);
    // The Create comes first; the targets' events follow in field order,
    // which a FieldMap does not fix.
    assert_eq!(got.remove(0), (ChangeKind::Create, "Post", post, None));
    got.sort_by_key(|(_, t, ..)| *t);
    assert_eq!(
        got,
        [
            (ChangeKind::Update, "Tag", tag, Some(edge(EdgeOp::Link, "posts", "Post", post))),
            (ChangeKind::Update, "User", alice, Some(edge(EdgeOp::Link, "posts", "Post", post))),
        ]
    );
    assert_one_commit(&events, Some(7));
    assert_eq!(events[0].version, db.storage.read_snapshot());
    // Each end's fields as of the commit: the target's own, the new post's.
    let alice_event = events.iter().find(|e| e.type_name == "User").unwrap();
    assert_eq!(field(&alice_event.fields, "name"), Some("alice"));
    assert_eq!(field(&alice_event.peer_fields, "title"), Some("hello"));

    // The same edge made with `link` publishes the same target event.
    let linked = db.create("Post", fields(&[("title", s("later"))])).unwrap().id;
    drain(&rx);
    db.link("Post", linked, "author", alice, None).unwrap();
    let via_link = drain(&rx);
    assert_eq!(
        summary(&via_link)[1],
        (ChangeKind::Update, "User", alice, Some(edge(EdgeOp::Link, "posts", "Post", linked)))
    );
}

#[test]
fn a_target_without_an_inverse_gets_no_event_and_null_links_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let alice = named(&db, "User", "alice");
    let (_s, rx) = db.subscriptions().subscribe(SubscriptionFilter::all());

    let note = db.create("Note", fields(&[("about", Value::U64(alice))])).unwrap().id;
    assert_eq!(summary(&drain(&rx)), [(ChangeKind::Create, "Note", note, None)]);
    let post = db.create("Post", fields(&[("author", Value::Null)])).unwrap().id;
    assert_eq!(summary(&drain(&rx)), [(ChangeKind::Create, "Post", post, None)]);
}

#[test]
fn create_batch_publishes_every_rows_target_events_after_the_creates() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let (alice, bob) = (named(&db, "User", "alice"), named(&db, "User", "bob"));
    let (_s, rx) = db.subscriptions().subscribe(SubscriptionFilter::all());

    let posts = db
        .create_batch_with_origin(
            "Post",
            vec![
                fields(&[("title", s("a")), ("author", Value::U64(alice))]),
                fields(&[("title", s("b"))]),
                fields(&[("title", s("c")), ("author", Value::U64(bob))]),
            ],
            Some(3),
        )
        .unwrap();
    let ids: Vec<u64> = posts.iter().map(|p| p.id).collect();
    let events = drain(&rx);
    assert_eq!(
        summary(&events),
        [
            (ChangeKind::Create, "Post", ids[0], None),
            (ChangeKind::Create, "Post", ids[1], None),
            (ChangeKind::Create, "Post", ids[2], None),
            (ChangeKind::Update, "User", alice, Some(edge(EdgeOp::Link, "posts", "Post", ids[0]))),
            (ChangeKind::Update, "User", bob, Some(edge(EdgeOp::Link, "posts", "Post", ids[2]))),
        ]
    );
    assert_one_commit(&events, Some(3));
    assert_eq!(field(&events[4].peer_fields, "title"), Some("c"));
}

#[test]
fn restore_objects_publishes_the_targets_inverse_links() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let alice = named(&db, "User", "alice");
    let (_s, rx) = db.subscriptions().subscribe(SubscriptionFilter::all());

    let rows = vec![(500, fields(&[("title", s("restored")), ("author", Value::U64(alice))]))];
    db.restore_objects_with_origin("Post", rows, true, Some(11)).unwrap();
    let events = drain(&rx);
    assert_eq!(
        summary(&events),
        [
            (ChangeKind::Create, "Post", 500, None),
            (ChangeKind::Update, "User", alice, Some(edge(EdgeOp::Link, "posts", "Post", 500))),
        ]
    );
    assert_one_commit(&events, Some(11));
    assert_eq!(field(&events[1].peer_fields, "title"), Some("restored"));
}

#[test]
fn creates_that_do_not_commit_publish_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let alice = named(&db, "User", "alice");
    let existing = db.create("Post", fields(&[("author", Value::U64(alice))])).unwrap().id;
    let (_s, rx) = db.subscriptions().subscribe(SubscriptionFilter::all());

    // A missing target fails the create.
    assert!(db.create("Post", fields(&[("author", Value::U64(9_999))])).is_err());
    // A later row's failure rolls back the earlier row's edge.
    let rows = vec![
        fields(&[("author", Value::U64(alice))]),
        fields(&[("author", Value::U64(9_999))]),
    ];
    assert!(db.create_batch("Post", rows).is_err());
    // A restore refusing an existing id rolls back its other rows.
    let rows = vec![
        (600, fields(&[("author", Value::U64(alice))])),
        (existing, fields(&[("author", Value::U64(alice))])),
    ];
    assert!(db.restore_objects("Post", rows, true).is_err());

    assert!(drain(&rx).is_empty());
    assert_eq!(db.get_links("User", alice, "posts").unwrap().len(), 1);
}

#[test]
fn a_deleted_objects_remove_sources_get_an_unlink() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let alice = named(&db, "User", "alice");
    let post = db.create("Post", fields(&[("title", s("p")), ("author", Value::U64(alice))])).unwrap().id;
    let comment = db
        .create("Comment", fields(&[("post", Value::U64(post)), ("by", Value::U64(alice))]))
        .unwrap()
        .id;
    let note = db.create("Note", fields(&[("about", Value::U64(alice))])).unwrap().id;
    let (_s, rx) = db.subscriptions().subscribe(SubscriptionFilter::all());

    db.delete_with_origin("User", alice, Some(9)).unwrap();
    let events = drain(&rx);
    let mut got = summary(&events);
    assert_eq!(got.remove(0), (ChangeKind::Delete, "User", alice, None));
    got.sort_by_key(|(_, t, ..)| *t);
    // Each survivor hears of its own forward field losing alice; alice, gone,
    // gets no event for her inverse fields.
    assert_eq!(
        got,
        [
            (ChangeKind::Update, "Comment", comment, Some(edge(EdgeOp::Unlink, "by", "User", alice))),
            (ChangeKind::Update, "Note", note, Some(edge(EdgeOp::Unlink, "about", "User", alice))),
            (ChangeKind::Update, "Post", post, Some(edge(EdgeOp::Unlink, "author", "User", alice))),
        ]
    );
    assert_one_commit(&events, Some(9));
    // The deleted peer's fields are those its Delete event reports: as they
    // were just before the commit.
    assert_eq!(field(&events[0].fields, "name"), Some("alice"));
    assert!(events[1..].iter().all(|e| field(&e.peer_fields, "name") == Some("alice")));
    let post_event = events.iter().find(|e| e.type_name == "Post").unwrap();
    assert_eq!(field(&post_event.fields, "title"), Some("p"));
}

#[test]
fn a_cascades_surviving_targets_get_an_unlink_on_each_inverse() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let (alice, bob) = (named(&db, "User", "alice"), named(&db, "User", "bob"));
    let tag = named(&db, "Tag", "rust");
    let post = db
        .create(
            "Post",
            fields(&[("title", s("p")), ("author", Value::U64(alice)), ("tags", Value::U64(tag))]),
        )
        .unwrap()
        .id;
    let comment = db
        .create(
            "Comment",
            fields(&[("body", s("hi")), ("post", Value::U64(post)), ("by", Value::U64(bob))]),
        )
        .unwrap()
        .id;
    let (_s, rx) = db.subscriptions().subscribe(SubscriptionFilter::all());

    // Deleting the post cascades to its comment. The comment → post edge has
    // both ends deleted: their Delete events cover it.
    db.delete_with_origin("Post", post, Some(4)).unwrap();
    let events = drain(&rx);
    let got = summary(&events);
    let (deletes, unlinks) = got.split_at(2);
    let mut deletes = deletes.to_vec();
    deletes.sort_by_key(|(_, t, ..)| *t);
    assert_eq!(
        deletes,
        [(ChangeKind::Delete, "Comment", comment, None), (ChangeKind::Delete, "Post", post, None)]
    );
    let mut unlinks = unlinks.to_vec();
    unlinks.sort_by_key(|(_, t, id, _)| (*t, *id));
    assert_eq!(
        unlinks,
        [
            (ChangeKind::Update, "Tag", tag, Some(edge(EdgeOp::Unlink, "posts", "Post", post))),
            (ChangeKind::Update, "User", alice, Some(edge(EdgeOp::Unlink, "posts", "Post", post))),
            (ChangeKind::Update, "User", bob, Some(edge(EdgeOp::Unlink, "comments", "Comment", comment))),
        ]
    );
    assert_one_commit(&events, Some(4));
    let bob_event = events.iter().find(|e| e.object_id == bob && e.type_name == "User").unwrap();
    assert_eq!(field(&bob_event.fields, "name"), Some("bob"));
    assert_eq!(field(&bob_event.peer_fields, "body"), Some("hi"));

    // An `unlink` of the same kind of edge publishes the same target event.
    let other = db.create("Post", fields(&[("author", Value::U64(alice))])).unwrap().id;
    drain(&rx);
    db.unlink("Post", other, "author", alice).unwrap();
    assert_eq!(
        summary(&drain(&rx))[1],
        (ChangeKind::Update, "User", alice, Some(edge(EdgeOp::Unlink, "posts", "Post", other)))
    );
}

#[test]
fn a_delete_that_does_not_commit_publishes_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(
        r#"
        type User { name: String  posts: [Post] @inverse(Post.author) }
        type Post { author: User  tags: [Tag] }
        type Tag { name: String  posts: [Post] @inverse(Post.tags) }
        "#,
    )
    .unwrap();
    let db = Database::open(schema, dir.path()).unwrap();
    let alice = named(&db, "User", "alice");
    let tag = named(&db, "Tag", "t");
    let post = db
        .create("Post", fields(&[("author", Value::U64(alice)), ("tags", Value::U64(tag))]))
        .unwrap()
        .id;
    let (_s, rx) = db.subscriptions().subscribe(SubscriptionFilter::all());

    // `Post.author` defaults to `deny`: alice cannot go while the post points
    // at her, and nothing of the attempt is published.
    assert!(db.delete("User", alice).is_err());
    // A guard that rejects deletes nothing.
    assert!(!db.delete_if("Post", post, Some(1), &|_| false).unwrap());
    assert!(drain(&rx).is_empty());
    assert_eq!(db.get_links("Post", post, "tags").unwrap().len(), 1);
}

#[test]
fn writes_before_a_subscription_are_not_published_to_it() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let (alice, bob) = (named(&db, "User", "alice"), named(&db, "User", "bob"));
    // Committed while nobody is subscribed: a create linking inline, and a
    // delete whose survivor loses an edge.
    let post = db.create("Post", fields(&[("author", Value::U64(alice))])).unwrap().id;
    let gone = db.create("Post", fields(&[("author", Value::U64(bob))])).unwrap().id;
    db.delete("Post", gone).unwrap();

    // A later subscriber hears only the later write's events.
    let (_s, rx) = db.subscriptions().subscribe(SubscriptionFilter::all());
    db.delete("Post", post).unwrap();
    assert_eq!(
        summary(&drain(&rx)),
        [
            (ChangeKind::Delete, "Post", post, None),
            (ChangeKind::Update, "User", alice, Some(edge(EdgeOp::Unlink, "posts", "Post", post))),
        ]
    );
}
