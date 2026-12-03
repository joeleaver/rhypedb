//! `link` / `unlink` and their guarded forms publish change events (GH #66):
//! an `Update` with an `EdgeChange`, for the source and for each `@inverse`
//! field of the target, at the commit's version, carrying the write's origin
//! and both ends' fields as of that version — and nothing when nothing
//! commits.

use std::sync::mpsc::Receiver;

use super::*;
use std::path::Path;
use rhypedb_schema::parser::parse_schema;
use rhypedb_subscribe::{ChangeEvent, ChangeKind, EdgeChange, EdgeOp, SubscriptionFilter};

fn open(dir: &Path) -> Arc<Database> {
    let schema = parse_schema(
        r#"
        type User { name: String }
        type Tag {
            name: String
            pages: [Page] @inverse(Page.tags)
            taggedPages: [Page] @inverse(Page.tags)
        }
        type Page {
            title: String
            parent: Page
            children: [Page] @inverse(Page.parent)
            tags: [Tag]
            author: User
        }
        "#,
    )
    .unwrap();
    Database::open(schema, dir).unwrap()
}

fn create(db: &Database, type_name: &str) -> u64 {
    db.create(type_name, FieldMap::new()).unwrap().id
}

fn titled(db: &Database, title: &str) -> u64 {
    let fields = FieldMap::from([("title".to_string(), Value::String(title.into()))]);
    db.create("Page", fields).unwrap().id
}

fn title(fields: &Option<HashMap<String, serde_json::Value>>) -> Option<&str> {
    fields.as_ref()?.get("title")?.as_str()
}

/// Every event delivered so far. Publishing is synchronous with the commit,
/// so everything a returned call published is already queued.
fn drain(rx: &Receiver<ChangeEvent>) -> Vec<ChangeEvent> {
    rx.try_iter().collect()
}

/// `(type, id, edge)` of each event, after checking it is an edge event:
/// an `Update` carrying both ends' fields.
fn edges(events: &[ChangeEvent]) -> Vec<(&str, u64, EdgeChange)> {
    events
        .iter()
        .map(|e| {
            assert_eq!(e.kind, ChangeKind::Update, "{e:?}");
            assert!(e.fields.is_some(), "an edge event carries its object's fields: {e:?}");
            assert!(e.peer_fields.is_some(), "and its peer's: {e:?}");
            let edge = e.edge.clone().unwrap_or_else(|| panic!("not an edge event: {e:?}"));
            (e.type_name.as_str(), e.object_id, edge)
        })
        .collect()
}

fn edge(op: EdgeOp, field: &str, peer_type: &str, peer_id: u64) -> EdgeChange {
    EdgeChange {
        op,
        field: field.into(),
        peer_type: peer_type.into(),
        peer_id,
    }
}

#[test]
fn link_publishes_for_the_source_and_each_inverse_target_at_the_commit_version() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let (page, tag) = (create(&db, "Page"), create(&db, "Tag"));
    let (_s, rx) = db.subscriptions().subscribe(SubscriptionFilter::all());

    db.link_with_origin("Page", page, "tags", tag, None, Some(5)).unwrap();
    let events = drain(&rx);
    assert_eq!(
        edges(&events),
        [
            ("Page", page, edge(EdgeOp::Link, "tags", "Tag", tag)),
            ("Tag", tag, edge(EdgeOp::Link, "pages", "Page", page)),
            ("Tag", tag, edge(EdgeOp::Link, "taggedPages", "Page", page)),
        ]
    );
    // A to-many link commits once and queues no background work, so the
    // latest committed version is this link's.
    let committed = db.storage.read_snapshot();
    assert!(events.iter().all(|e| e.version == committed && e.origin == Some(5)), "{events:?}");

    // The plain verb is the untagged write.
    db.unlink("Page", page, "tags", tag).unwrap();
    let events = drain(&rx);
    assert_eq!(
        edges(&events),
        [
            ("Page", page, edge(EdgeOp::Unlink, "tags", "Tag", tag)),
            ("Tag", tag, edge(EdgeOp::Unlink, "pages", "Page", page)),
            ("Tag", tag, edge(EdgeOp::Unlink, "taggedPages", "Page", page)),
        ]
    );
    assert!(events.iter().all(|e| e.version > committed && e.origin.is_none()), "{events:?}");
    assert!(events.iter().all(|e| e.version == events[0].version));
}

#[test]
fn a_target_without_an_inverse_gets_no_event() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let (page, user) = (create(&db, "Page"), create(&db, "User"));
    let (_s, rx) = db.subscriptions().subscribe(SubscriptionFilter::all());

    db.link("Page", page, "author", user, None).unwrap();
    assert_eq!(
        edges(&drain(&rx)),
        [("Page", page, edge(EdgeOp::Link, "author", "User", user))]
    );
    db.unlink("Page", page, "author", user).unwrap();
    assert_eq!(
        edges(&drain(&rx)),
        [("Page", page, edge(EdgeOp::Unlink, "author", "User", user))]
    );
}

#[test]
fn a_to_one_relink_publishes_the_replaced_edge_before_the_new_one() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let (child, old, new) = (create(&db, "Page"), create(&db, "Page"), create(&db, "Page"));
    db.link("Page", child, "parent", old, None).unwrap();
    let (_s, rx) = db.subscriptions().subscribe(SubscriptionFilter::all());

    db.link_with_origin("Page", child, "parent", new, None, Some(8)).unwrap();
    let events = drain(&rx);
    assert_eq!(
        edges(&events),
        [
            ("Page", child, edge(EdgeOp::Unlink, "parent", "Page", old)),
            ("Page", old, edge(EdgeOp::Unlink, "children", "Page", child)),
            ("Page", child, edge(EdgeOp::Link, "parent", "Page", new)),
            ("Page", new, edge(EdgeOp::Link, "children", "Page", child)),
        ]
    );
    assert!(events.iter().all(|e| e.version == events[0].version && e.origin == Some(8)));

    // Relinking the same target replaces nothing.
    db.link("Page", child, "parent", new, None).unwrap();
    assert_eq!(
        edges(&drain(&rx)),
        [
            ("Page", child, edge(EdgeOp::Link, "parent", "Page", new)),
            ("Page", new, edge(EdgeOp::Link, "children", "Page", child)),
        ]
    );
}

#[test]
fn nothing_is_published_when_nothing_commits() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let (page, tag) = (create(&db, "Page"), create(&db, "Tag"));
    let (_s, rx) = db.subscriptions().subscribe(SubscriptionFilter::all());

    // Unlinking an edge that does not exist, or from a missing source.
    db.unlink_with_origin("Page", page, "tags", tag, Some(1)).unwrap();
    db.unlink("Page", 9_999, "tags", tag).unwrap();
    // A failed link: missing target, missing source, inverse field.
    assert!(db.link("Page", page, "tags", 9_999, None).is_err());
    assert!(db.link("Page", 9_999, "tags", tag, None).is_err());
    assert!(db.link("Tag", tag, "pages", page, None).is_err());
    assert!(drain(&rx).is_empty());
}

#[test]
fn guarded_link_and_unlink_publish_only_when_the_guard_accepts() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let (page, tag) = (create(&db, "Page"), create(&db, "Tag"));
    let (_s, rx) = db.subscriptions().subscribe(SubscriptionFilter::all());
    let reject: ObjectGuard<'_> = &|_| false;
    let accept: ObjectGuard<'_> = &|_| true;

    assert!(!db.link_if("Page", page, "tags", tag, None, Some(3), reject).unwrap());
    assert!(drain(&rx).is_empty(), "a rejected link_if publishes nothing");

    assert!(db.link_if("Page", page, "tags", tag, None, Some(3), accept).unwrap());
    let events = drain(&rx);
    assert_eq!(
        edges(&events),
        [
            ("Page", page, edge(EdgeOp::Link, "tags", "Tag", tag)),
            ("Tag", tag, edge(EdgeOp::Link, "pages", "Page", page)),
            ("Tag", tag, edge(EdgeOp::Link, "taggedPages", "Page", page)),
        ]
    );
    assert!(events.iter().all(|e| e.origin == Some(3)));

    assert!(!db.unlink_if("Page", page, "tags", tag, Some(4), reject).unwrap());
    assert!(drain(&rx).is_empty(), "a rejected unlink_if publishes nothing");
    assert_eq!(db.get_links("Page", page, "tags").unwrap().len(), 1);

    assert!(db.unlink_if("Page", page, "tags", tag, Some(4), accept).unwrap());
    let events = drain(&rx);
    assert_eq!(
        edges(&events),
        [
            ("Page", page, edge(EdgeOp::Unlink, "tags", "Tag", tag)),
            ("Tag", tag, edge(EdgeOp::Unlink, "pages", "Page", page)),
            ("Tag", tag, edge(EdgeOp::Unlink, "taggedPages", "Page", page)),
        ]
    );
    assert!(events.iter().all(|e| e.origin == Some(4)));

    // Accepted, but the edge is already gone: nothing changed, no event.
    assert!(db.unlink_if("Page", page, "tags", tag, Some(4), accept).unwrap());
    assert!(drain(&rx).is_empty());
}

#[test]
fn subscription_filters_match_edge_events_by_their_header() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let (page, tag, other_tag) = (create(&db, "Page"), create(&db, "Tag"), create(&db, "Tag"));
    let hub = db.subscriptions();
    let (_a, target_rx) = hub.subscribe(SubscriptionFilter::for_object("Tag", tag));
    let (_b, other_rx) = hub.subscribe(SubscriptionFilter::for_object("Tag", other_tag));
    let mut updates = SubscriptionFilter::for_type("Page");
    updates.kinds = vec![ChangeKind::Update];
    let (_c, updates_rx) = hub.subscribe(updates);
    let mut creates = SubscriptionFilter::all();
    creates.kinds = vec![ChangeKind::Create, ChangeKind::Delete];
    let (_d, creates_rx) = hub.subscribe(creates);
    let (_e, mine_rx) = hub.subscribe(SubscriptionFilter::all().excluding_origin(6));
    let (_f, users_rx) = hub.subscribe(SubscriptionFilter::for_type("User"));

    db.link_with_origin("Page", page, "tags", tag, None, Some(6)).unwrap();

    // The target's own subscriber hears of it through the inverse field.
    assert_eq!(
        edges(&drain(&target_rx)),
        [
            ("Tag", tag, edge(EdgeOp::Link, "pages", "Page", page)),
            ("Tag", tag, edge(EdgeOp::Link, "taggedPages", "Page", page)),
        ]
    );
    // An Update subscriber on the source's type gets the source event only.
    assert_eq!(
        edges(&drain(&updates_rx)),
        [("Page", page, edge(EdgeOp::Link, "tags", "Tag", tag))]
    );
    // Another object, other kinds, the write's own origin, another type: no.
    assert!(drain(&other_rx).is_empty());
    assert!(drain(&creates_rx).is_empty());
    assert!(drain(&mine_rx).is_empty());
    assert!(drain(&users_rx).is_empty());

    // An untagged unlink reaches the origin-excluding subscriber.
    db.unlink("Page", page, "tags", tag).unwrap();
    assert_eq!(drain(&mine_rx).len(), 3);
}

#[test]
fn edge_events_carry_both_ends_fields_as_of_the_commit() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let (child, parent) = (titled(&db, "child"), titled(&db, "parent"));
    let (_s, rx) = db.subscriptions().subscribe(SubscriptionFilter::all());

    db.link("Page", child, "parent", parent, None).unwrap();
    let events = drain(&rx);
    let ends: Vec<_> = events
        .iter()
        .map(|e| (e.object_id, title(&e.fields), title(&e.peer_fields)))
        .collect();
    assert_eq!(
        ends,
        [(child, Some("child"), Some("parent")), (parent, Some("parent"), Some("child"))]
    );
}

#[test]
fn event_fields_are_read_at_the_given_version_not_the_latest() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let page = titled(&db, "before");
    let before = db.storage.read_snapshot();
    let renamed = FieldMap::from([("title".to_string(), Value::String("after".into()))]);
    db.update("Page", page, renamed).unwrap();
    let after = db.storage.read_snapshot();

    assert_eq!(title(&db.event_fields_at(before, ("Page", page))), Some("before"));
    assert_eq!(title(&db.event_fields_at(after, ("Page", page))), Some("after"));
    // Not there at that version (or of an unknown type): no fields, which a
    // server's read rules deny.
    assert_eq!(db.event_fields_at(before, ("Page", 9_999)), None);
    assert_eq!(db.event_fields_at(after, ("Nope", page)), None);
}
