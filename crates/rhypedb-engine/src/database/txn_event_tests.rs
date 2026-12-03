//! The change events of a `WriteTxn` (GH #75): every event carries the
//! commit's version and origin; one object event per changed object, for its
//! net change; one edge event per changed edge, for its net change, and none
//! for a side whose object the commit created or deleted; object events
//! before edge events; nothing at all when the transaction does not commit.

use std::sync::mpsc::Receiver;

use super::txn_tests::{fields, label, open};
use super::*;
use rhypedb_subscribe::{ChangeEvent, ChangeKind, EdgeChange, EdgeOp, SubscriptionFilter};

fn drain(rx: &Receiver<ChangeEvent>) -> Vec<ChangeEvent> {
    rx.try_iter().collect()
}

/// `(kind, type, id, edge)` of each event.
fn summary(events: &[ChangeEvent]) -> Vec<(ChangeKind, &str, u64, Option<EdgeChange>)> {
    events
        .iter()
        .map(|e| (e.kind, e.type_name.as_str(), e.object_id, e.edge.clone()))
        .collect()
}

fn edge(op: EdgeOp, field: &str, peer_type: &str, peer_id: u64) -> Option<EdgeChange> {
    Some(EdgeChange {
        op,
        field: field.into(),
        peer_type: peer_type.into(),
        peer_id,
    })
}

fn json_field<'e>(e: &'e ChangeEvent, name: &str) -> Option<&'e serde_json::Value> {
    e.fields.as_ref()?.get(name)
}

#[test]
fn one_event_per_object_at_the_commit_version_then_the_edges() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let inbox = label(&db, "inbox");
    let old = db.create("Message", fields(&[("step", Value::U64(0))])).unwrap().id;
    let (_s, rx) = db.subscriptions().subscribe(SubscriptionFilter::all());

    let mut tx = db.write_txn();
    tx.set_origin(Some(9));
    let m = tx.create("Message", fields(&[("step", Value::U64(1))]));
    tx.update("Message", m, fields(&[("step", Value::U64(2))]));
    tx.update("Message", old, fields(&[("step", Value::U64(3))]));
    tx.update("Message", old, fields(&[("step", Value::U64(4))]));
    tx.link("Message", m, "labels", inbox, None);
    tx.link("Message", old, "labels", inbox, None);
    let done = tx.commit().unwrap();

    let events = drain(&rx);
    assert_eq!(
        summary(&events),
        [
            // The new message: one Create, with its final fields; its side of
            // its own link is reported by the Create.
            (ChangeKind::Create, "Message", m, None),
            (ChangeKind::Update, "Message", old, None),
            (ChangeKind::Update, "Label", inbox, edge(EdgeOp::Link, "messages", "Message", m)),
            (ChangeKind::Update, "Message", old, edge(EdgeOp::Link, "labels", "Label", inbox)),
            (ChangeKind::Update, "Label", inbox, edge(EdgeOp::Link, "messages", "Message", old)),
        ]
    );
    assert_eq!(json_field(&events[0], "step"), Some(&serde_json::json!(2)));
    assert_eq!(json_field(&events[1], "step"), Some(&serde_json::json!(4)));
    assert!(events.iter().all(|e| e.version == done.version && e.origin == Some(9)), "{events:?}");
}

#[test]
fn an_object_created_and_deleted_in_one_commit_has_no_event() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let inbox = label(&db, "inbox");
    let old = db.create("Message", FieldMap::new()).unwrap().id;
    let (_s, rx) = db.subscriptions().subscribe(SubscriptionFilter::all());

    let mut tx = db.write_txn();
    let m = tx.create("Message", FieldMap::new());
    tx.link("Message", m, "labels", inbox, None);
    tx.delete("Message", m);
    tx.update("Message", old, fields(&[("step", Value::U64(1))]));
    tx.delete("Message", old);
    tx.commit().unwrap();

    // `m` never existed for any reader; `old`'s update is subsumed by its
    // delete. The label's side of `m`'s edge: the edge never existed either.
    assert_eq!(summary(&drain(&rx)), [(ChangeKind::Delete, "Message", old, None)]);
}

#[test]
fn an_edge_reports_its_net_change() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let (inbox, sent) = (label(&db, "inbox"), label(&db, "sent"));
    let m = db.create("Message", FieldMap::new()).unwrap().id;
    db.link("Message", m, "labels", sent, None).unwrap();
    let (_s, rx) = db.subscriptions().subscribe(SubscriptionFilter::all());

    let mut tx = db.write_txn();
    // Linked then unlinked, having not existed: no event.
    tx.link("Message", m, "labels", inbox, None);
    tx.unlink("Message", m, "labels", inbox);
    // Unlinked then linked again, having existed: still linked, a Link.
    tx.unlink("Message", m, "labels", sent);
    tx.link("Message", m, "labels", sent, None);
    tx.commit().unwrap();
    assert_eq!(
        summary(&drain(&rx)),
        [
            (ChangeKind::Update, "Message", m, edge(EdgeOp::Link, "labels", "Label", sent)),
            (ChangeKind::Update, "Label", sent, edge(EdgeOp::Link, "messages", "Message", m)),
        ]
    );

    // Linked then unlinked, having existed: an Unlink.
    let mut tx = db.write_txn();
    tx.link("Message", m, "labels", sent, None);
    tx.unlink("Message", m, "labels", sent);
    tx.commit().unwrap();
    assert_eq!(
        summary(&drain(&rx)),
        [
            (ChangeKind::Update, "Message", m, edge(EdgeOp::Unlink, "labels", "Label", sent)),
            (ChangeKind::Update, "Label", sent, edge(EdgeOp::Unlink, "messages", "Message", m)),
        ]
    );
}

#[test]
fn a_link_to_an_object_the_commit_deletes_has_no_event() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let inbox = label(&db, "inbox");
    let m = db.create("Message", FieldMap::new()).unwrap().id;
    let (_s, rx) = db.subscriptions().subscribe(SubscriptionFilter::all());

    let mut tx = db.write_txn();
    tx.link("Message", m, "labels", inbox, None);
    tx.delete("Label", inbox);
    tx.commit().unwrap();
    assert_eq!(summary(&drain(&rx)), [(ChangeKind::Delete, "Label", inbox, None)]);
}

#[test]
fn a_transaction_that_does_not_commit_publishes_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let inbox = label(&db, "inbox");
    let old = db.create("Message", FieldMap::new()).unwrap().id;
    let (_s, rx) = db.subscriptions().subscribe(SubscriptionFilter::all());

    let mut tx = db.write_txn();
    tx.create("Message", FieldMap::new());
    tx.update("Message", old, fields(&[("step", Value::U64(1))]));
    tx.link("Message", old, "labels", inbox, None);
    tx.delete("Label", u64::MAX);
    tx.commit().unwrap_err();
    assert!(drain(&rx).is_empty());
}

#[test]
fn an_edge_event_whose_peer_the_commit_deletes_carries_the_peers_last_fields() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let inbox = label(&db, "inbox");
    let m = db.create("Message", FieldMap::new()).unwrap().id;
    db.link("Message", m, "labels", inbox, None).unwrap();
    let (_s, rx) = db.subscriptions().subscribe(SubscriptionFilter::all());

    let mut tx = db.write_txn();
    tx.unlink("Message", m, "labels", inbox);
    tx.delete("Label", inbox);
    tx.commit().unwrap();
    let events = drain(&rx);
    assert_eq!(
        summary(&events),
        [
            (ChangeKind::Delete, "Label", inbox, None),
            (ChangeKind::Update, "Message", m, edge(EdgeOp::Unlink, "labels", "Label", inbox)),
        ]
    );
    // Read at the version before the commit: a server's read rules need the
    // peer's fields to authorize the event.
    let peer = events[1].peer_fields.as_ref().expect("the deleted peer's fields");
    assert_eq!(peer.get("name"), Some(&serde_json::json!("inbox")));
    assert!(events[1].fields.is_some());
}

/// A subscriber that arrives while a write stages has read state from
/// before it, so it must get the write's event: whether anyone is subscribed
/// is decided when the commit publishes, not while it stages. (The guard runs
/// mid-staging; it opens the subscription there.)
#[test]
fn a_subscriber_arriving_while_a_write_stages_gets_its_event() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let m = db.create("Message", fields(&[("step", Value::U64(0))])).unwrap().id;

    // A single guarded update.
    let rx = std::cell::RefCell::new(None);
    let subscribe = |_: &GuardView<'_>| {
        rx.borrow_mut().get_or_insert_with(|| db.subscriptions().subscribe(SubscriptionFilter::all()));
        true
    };
    db.update_if("Message", m, &fields(&[("step", Value::U64(1))]), None, &subscribe).unwrap();
    let (_s, events) = rx.take().expect("the guard ran");
    let events = drain(&events);
    assert_eq!(summary(&events), [(ChangeKind::Update, "Message", m, None)]);
    assert_eq!(json_field(&events[0], "step"), Some(&serde_json::json!(1)));

    // A transaction whose create staged before the subscription opened.
    let mut tx = db.write_txn();
    let created = tx.create("Message", fields(&[("step", Value::U64(5))]));
    tx.update_if("Message", m, fields(&[("step", Value::U64(2))]), &subscribe);
    tx.commit().unwrap();
    let (_s, events) = rx.take().expect("the guard ran");
    let events = drain(&events);
    assert_eq!(
        summary(&events),
        [(ChangeKind::Create, "Message", created, None), (ChangeKind::Update, "Message", m, None)]
    );
    assert_eq!(json_field(&events[0], "step"), Some(&serde_json::json!(5)));
}
