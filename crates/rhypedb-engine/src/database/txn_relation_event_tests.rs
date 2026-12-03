//! A `WriteTxn`'s inline-relation creates and cascade deletes publish the
//! edge events a single `create` / `delete` does (GH #80): a created object's
//! targets get a `Link` on each `@inverse` field, and an object that survives a
//! cascade gets an `Unlink` for each edge to a deleted object. In a
//! transaction they are coalesced with its other edge changes to each edge's
//! net change, share the commit's version and origin, and come after the
//! commit's object events; an end the transaction created or deleted gets no
//! edge event of its own.

use super::relation_write_events_tests::{drain, edge, field, fields, named, open, s, summary};
use super::*;
use rhypedb_subscribe::{ChangeKind, EdgeOp, SubscriptionFilter};

#[test]
fn an_inline_relation_create_links_its_targets_inverse_at_the_commit() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let alice = named(&db, "User", "alice");
    let (_s, rx) = db.subscriptions().subscribe(SubscriptionFilter::all());

    let mut tx = db.write_txn();
    tx.set_origin(Some(5));
    let post = tx.create("Post", fields(&[("title", s("hello")), ("author", Value::U64(alice))]));
    tx.update("User", alice, fields(&[("name", s("alice2"))]));
    let done = tx.commit().unwrap();

    let events = drain(&rx);
    assert_eq!(
        summary(&events),
        [
            (ChangeKind::Create, "Post", post, None),
            (ChangeKind::Update, "User", alice, None),
            (ChangeKind::Update, "User", alice, Some(edge(EdgeOp::Link, "posts", "Post", post))),
        ]
    );
    assert!(events.iter().all(|e| e.version == done.version && e.origin == Some(5)), "{events:?}");
    // Both ends' fields as of the commit: the target's after its update.
    assert_eq!(field(&events[2].fields, "name"), Some("alice2"));
    assert_eq!(field(&events[2].peer_fields, "title"), Some("hello"));
}

#[test]
fn an_inline_relation_to_an_object_the_same_commit_creates_has_no_edge_event() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let (_s, rx) = db.subscriptions().subscribe(SubscriptionFilter::all());

    let mut tx = db.write_txn();
    let bob = tx.create("User", fields(&[("name", s("bob"))]));
    let post = tx.create("Post", fields(&[("author", Value::U64(bob))]));
    tx.commit().unwrap();
    // Both ends are new: their `Create` events report them.
    assert_eq!(
        summary(&drain(&rx)),
        [(ChangeKind::Create, "User", bob, None), (ChangeKind::Create, "Post", post, None)]
    );
}

#[test]
fn a_delete_in_a_transaction_unlinks_the_survivors() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let alice = named(&db, "User", "alice");
    let post = db.create("Post", fields(&[("title", s("p")), ("author", Value::U64(alice))])).unwrap().id;
    let note = db.create("Note", fields(&[("about", Value::U64(alice))])).unwrap().id;
    let (_s, rx) = db.subscriptions().subscribe(SubscriptionFilter::all());

    let mut tx = db.write_txn();
    tx.set_origin(Some(3));
    tx.update("Note", note, fields(&[("body", s("b"))]));
    tx.delete("User", alice);
    let done = tx.commit().unwrap();

    let events = drain(&rx);
    let mut got = summary(&events);
    assert_eq!(
        got.drain(..2).collect::<Vec<_>>(),
        [(ChangeKind::Update, "Note", note, None), (ChangeKind::Delete, "User", alice, None)]
    );
    got.sort_by_key(|(_, t, ..)| *t);
    assert_eq!(
        got,
        [
            (ChangeKind::Update, "Note", note, Some(edge(EdgeOp::Unlink, "about", "User", alice))),
            (ChangeKind::Update, "Post", post, Some(edge(EdgeOp::Unlink, "author", "User", alice))),
        ]
    );
    assert!(events.iter().all(|e| e.version == done.version && e.origin == Some(3)), "{events:?}");
    // The deleted peer is read as it was just before the commit; the survivor
    // as of the commit, with the transaction's update.
    assert!(events[2..].iter().all(|e| field(&e.peer_fields, "name") == Some("alice")));
    let note_edge = events.iter().find(|e| e.type_name == "Note" && e.edge.is_some()).unwrap();
    assert_eq!(field(&note_edge.fields, "body"), Some("b"));
}

#[test]
fn a_cascade_coalesces_with_the_transactions_other_edge_changes() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let alice = named(&db, "User", "alice");
    let post = db.create("Post", fields(&[("author", Value::U64(alice))])).unwrap().id;
    let note = db.create("Note", fields(&[("body", s("n"))])).unwrap().id;
    let (_s, rx) = db.subscriptions().subscribe(SubscriptionFilter::all());

    let mut tx = db.write_txn();
    // Linked in this commit, then removed by the cascade: the note survives,
    // but the edge never existed for any reader, so it hears nothing.
    tx.link("Note", note, "about", alice, None);
    // Unlinked first: the cascade no longer sees the edge, and the post gets
    // the one Unlink, and alice none (she is deleted).
    tx.unlink("Post", post, "author", alice);
    tx.delete("User", alice);
    tx.commit().unwrap();
    assert_eq!(
        summary(&drain(&rx)),
        [
            (ChangeKind::Delete, "User", alice, None),
            (ChangeKind::Update, "Post", post, Some(edge(EdgeOp::Unlink, "author", "User", alice))),
        ]
    );
}

#[test]
fn a_cascade_through_the_transaction_reaches_its_survivors_inverse_fields() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let alice = named(&db, "User", "alice");
    let post = db.create("Post", fields(&[("author", Value::U64(alice))])).unwrap().id;
    let (_s, rx) = db.subscriptions().subscribe(SubscriptionFilter::all());

    let mut tx = db.write_txn();
    // A comment created in this commit is cascaded by the post's delete:
    // it vanishes, and its edge to alice with it.
    let comment = tx.create("Comment", fields(&[("post", Value::U64(post)), ("by", Value::U64(alice))]));
    tx.delete("Post", post);
    tx.commit().unwrap();
    // alice survives: she hears of the post's edge on her `posts`, and
    // nothing of the comment's, which no reader ever saw.
    assert_eq!(
        summary(&drain(&rx)),
        [
            (ChangeKind::Delete, "Post", post, None),
            (ChangeKind::Update, "User", alice, Some(edge(EdgeOp::Unlink, "posts", "Post", post))),
        ]
    );
    assert!(db.get("Comment", comment).is_err(), "the comment was cascaded");
}

#[test]
fn a_transaction_that_does_not_commit_publishes_no_relation_events() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let alice = named(&db, "User", "alice");
    let old = named(&db, "User", "old");
    db.create("Note", fields(&[("about", Value::U64(old))])).unwrap();
    let (_s, rx) = db.subscriptions().subscribe(SubscriptionFilter::all());

    let mut tx = db.write_txn();
    tx.create("Post", fields(&[("author", Value::U64(alice))]));
    tx.delete("User", old);
    tx.delete("Tag", u64::MAX);
    tx.commit().unwrap_err();
    assert!(drain(&rx).is_empty());
}
