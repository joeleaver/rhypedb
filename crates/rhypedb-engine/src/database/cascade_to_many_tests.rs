//! A delete that cascades through a to-many relation deletes the cascaded
//! object's edges on that relation to its *other* targets too, on both sides
//! (`e:` and `r:`), and each surviving target gets the `Unlink` an `unlink` of
//! that edge would give it (GH #85). An `@on_delete(remove)` to-many source
//! keeps its edges to the targets that survive.

use std::sync::mpsc::Receiver;

use super::*;
use std::path::Path;
use rhypedb_schema::parser::parse_schema;
use rhypedb_subscribe::{ChangeEvent, ChangeKind, EdgeChange, EdgeOp, SubscriptionFilter};

/// Deleting a post deletes every comment on it (`cascade`, to-many) and
/// leaves its notes behind (`remove`, to-many). Deleting a node deletes its
/// children, whose parents are nodes too.
fn open(dir: &Path) -> Arc<Database> {
    let schema = parse_schema(
        r#"
        type Post {
            title: String
            comments: [Comment] @inverse(Comment.posts)
            notes: [Note] @inverse(Note.posts)
        }
        type Comment {
            body: String
            posts: [Post] @on_delete(cascade)
        }
        type Note {
            body: String
            posts: [Post] @on_delete(remove)
        }
        type Node {
            name: String
            parents: [Node] @on_delete(cascade)
            children: [Node] @inverse(Node.parents)
        }
        "#,
    )
    .unwrap();
    Database::open(schema, dir).unwrap()
}

fn create(db: &Database, type_name: &str) -> u64 {
    db.create(type_name, FieldMap::new()).unwrap().id
}

/// A `source_type` object linked through `field` to each of `targets`.
fn linked(db: &Database, source_type: &str, field: &str, targets: &[u64]) -> u64 {
    let id = create(db, source_type);
    for &t in targets {
        db.link(source_type, id, field, t, None).unwrap();
    }
    id
}

fn ids(db: &Database, type_name: &str, id: u64, field: &str) -> Vec<u64> {
    let mut ids: Vec<u64> =
        db.get_links(type_name, id, field).unwrap().into_iter().map(|(t, _)| t).collect();
    ids.sort_unstable();
    ids
}

fn gone(db: &Database, type_name: &str, id: u64) -> bool {
    matches!(db.get(type_name, id), Err(EngineError::ObjectNotFound { .. }))
}

fn drain(rx: &Receiver<ChangeEvent>) -> Vec<ChangeEvent> {
    rx.try_iter().collect()
}

fn unlink(field: &str, peer_type: &str, peer_id: u64) -> EdgeChange {
    EdgeChange {
        op: EdgeOp::Unlink,
        field: field.into(),
        peer_type: peer_type.into(),
        peer_id,
    }
}

/// `(kind, type, id, edge)` of each event, sorted.
fn summary(events: &[ChangeEvent]) -> Vec<(ChangeKind, String, u64, Option<EdgeChange>)> {
    let mut got: Vec<_> = events
        .iter()
        .map(|e| (e.kind, e.type_name.clone(), e.object_id, e.edge.clone()))
        .collect();
    got.sort_by(|a, b| format!("{a:?}").cmp(&format!("{b:?}")));
    got
}

#[test]
fn a_cascaded_objects_edges_to_other_targets_are_deleted() {
    // The repro from GH #85.
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let p1 = create(&db, "Post");
    let p2 = create(&db, "Post");
    let c = db
        .create("Comment", FieldMap::from([("posts".to_string(), Value::U64(p1))]))
        .unwrap()
        .id;
    db.link("Comment", c, "posts", p2, None).unwrap();

    db.delete("Post", p1).unwrap();

    assert!(gone(&db, "Comment", c));
    assert_eq!(ids(&db, "Post", p2, "comments"), [0u64; 0], "the r: edge p2 → c");
    assert_eq!(ids(&db, "Comment", c, "posts"), [0u64; 0], "the e: edge c → p2");
    // p2 itself is untouched, and still takes new comments.
    assert!(db.get("Post", p2).is_ok());
    let c2 = linked(&db, "Comment", "posts", &[p2]);
    assert_eq!(ids(&db, "Post", p2, "comments"), [c2]);
}

#[test]
fn every_other_target_loses_its_edge_and_other_comments_keep_theirs() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let posts: Vec<u64> = (0..5).map(|_| create(&db, "Post")).collect();
    let (p1, others) = (posts[0], &posts[1..]);
    // c is on every post; c2 on two of the others only; c3 on p1 alone.
    let c = linked(&db, "Comment", "posts", &posts);
    let c2 = linked(&db, "Comment", "posts", &[others[0], others[2]]);
    let c3 = linked(&db, "Comment", "posts", &[p1]);

    db.delete("Post", p1).unwrap();

    assert!(gone(&db, "Comment", c));
    assert!(gone(&db, "Comment", c3));
    assert_eq!(ids(&db, "Comment", c, "posts"), [0u64; 0]);
    assert_eq!(ids(&db, "Comment", c3, "posts"), [0u64; 0]);
    assert_eq!(ids(&db, "Post", others[0], "comments"), [c2]);
    assert_eq!(ids(&db, "Post", others[1], "comments"), [0u64; 0]);
    assert_eq!(ids(&db, "Post", others[2], "comments"), [c2]);
    assert_eq!(ids(&db, "Post", others[3], "comments"), [0u64; 0]);
    // The surviving comment's edges are all still there, both ways.
    assert!(db.get("Comment", c2).is_ok());
    let mut c2_posts = vec![others[0], others[2]];
    c2_posts.sort_unstable();
    assert_eq!(ids(&db, "Comment", c2, "posts"), c2_posts);
}

#[test]
fn a_self_relation_cascade_deletes_the_childs_edges_to_its_other_parents() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let (n1, n2) = (create(&db, "Node"), create(&db, "Node"));
    let child = linked(&db, "Node", "parents", &[n1, n2]);
    let sibling = linked(&db, "Node", "parents", &[n2]);

    db.delete("Node", n1).unwrap();

    assert!(gone(&db, "Node", child));
    assert_eq!(ids(&db, "Node", child, "parents"), [0u64; 0]);
    assert_eq!(ids(&db, "Node", n2, "children"), [sibling]);
}

#[test]
fn each_other_target_gets_an_unlink_for_the_cascaded_edge() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let (p1, p2, p3) = (create(&db, "Post"), create(&db, "Post"), create(&db, "Post"));
    let c = linked(&db, "Comment", "posts", &[p1, p2, p3]);
    let (_s, rx) = db.subscriptions().subscribe(SubscriptionFilter::all());

    db.delete_with_origin("Post", p1, Some(7)).unwrap();

    let events = drain(&rx);
    // The c → p1 edge has both ends deleted: their Delete events cover it.
    let mut want = vec![
        (ChangeKind::Delete, "Comment".to_string(), c, None),
        (ChangeKind::Delete, "Post".to_string(), p1, None),
        (ChangeKind::Update, "Post".to_string(), p2, Some(unlink("comments", "Comment", c))),
        (ChangeKind::Update, "Post".to_string(), p3, Some(unlink("comments", "Comment", c))),
    ];
    want.sort_by(|a, b| format!("{a:?}").cmp(&format!("{b:?}")));
    assert_eq!(summary(&events), want);
    assert!(events.iter().all(|e| e.version == events[0].version && e.origin == Some(7)));
    // Each Unlink carries both ends' fields, as an `unlink`'s does.
    for e in events.iter().filter(|e| e.edge.is_some()) {
        assert!(e.fields.is_some() && e.peer_fields.is_some(), "{e:?}");
    }
}

#[test]
fn a_remove_source_keeps_its_edges_to_the_surviving_targets() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let (p1, p2, p3) = (create(&db, "Post"), create(&db, "Post"), create(&db, "Post"));
    let note = linked(&db, "Note", "posts", &[p1, p2, p3]);
    let (_s, rx) = db.subscriptions().subscribe(SubscriptionFilter::all());

    db.delete("Post", p1).unwrap();

    assert!(db.get("Note", note).is_ok());
    let mut rest = vec![p2, p3];
    rest.sort_unstable();
    assert_eq!(ids(&db, "Note", note, "posts"), rest);
    assert_eq!(ids(&db, "Post", p2, "notes"), [note]);
    assert_eq!(ids(&db, "Post", p3, "notes"), [note]);
    let mut want = vec![
        (ChangeKind::Delete, "Post".to_string(), p1, None),
        (ChangeKind::Update, "Note".to_string(), note, Some(unlink("posts", "Post", p1))),
    ];
    want.sort_by(|a, b| format!("{a:?}").cmp(&format!("{b:?}")));
    assert_eq!(summary(&drain(&rx)), want);
}

#[test]
fn a_child_of_two_deleted_parents_loses_every_edge_and_only_survivors_hear() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let root = create(&db, "Node");
    // n1 and n2 both die with root; n3 survives.
    let n1 = linked(&db, "Node", "parents", &[root]);
    let n2 = linked(&db, "Node", "parents", &[root]);
    let n3 = create(&db, "Node");
    let child = linked(&db, "Node", "parents", &[n1, n2, n3]);
    let (_s, rx) = db.subscriptions().subscribe(SubscriptionFilter::all());

    db.delete("Node", root).unwrap();

    for id in [root, n1, n2, child] {
        assert!(gone(&db, "Node", id));
        assert_eq!(ids(&db, "Node", id, "parents"), [0u64; 0]);
        assert_eq!(ids(&db, "Node", id, "children"), [0u64; 0]);
    }
    assert_eq!(ids(&db, "Node", n3, "children"), [0u64; 0]);
    // Edges with both ends deleted get no event, however many paths reach them.
    let mut want: Vec<_> = [root, n1, n2, child]
        .into_iter()
        .map(|id| (ChangeKind::Delete, "Node".to_string(), id, None))
        .collect();
    want.push((ChangeKind::Update, "Node".to_string(), n3, Some(unlink("children", "Node", child))));
    want.sort_by(|a, b| format!("{a:?}").cmp(&format!("{b:?}")));
    assert_eq!(summary(&drain(&rx)), want);
}

#[test]
fn a_write_txn_cascade_deletes_the_childs_other_edges_too() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let (p1, p2, p3) = (create(&db, "Post"), create(&db, "Post"), create(&db, "Post"));
    let c = linked(&db, "Comment", "posts", &[p1, p3]);
    let (_s, rx) = db.subscriptions().subscribe(SubscriptionFilter::all());

    let mut tx = db.write_txn();
    // Linked in this commit, then removed by the cascade: no reader ever saw
    // the edge, so p2 hears nothing. p3's edge was committed: it hears the
    // Unlink.
    tx.link("Comment", c, "posts", p2, None);
    tx.delete("Post", p1);
    tx.commit().unwrap();

    assert!(gone(&db, "Comment", c));
    assert_eq!(ids(&db, "Comment", c, "posts"), [0u64; 0]);
    assert_eq!(ids(&db, "Post", p2, "comments"), [0u64; 0]);
    assert_eq!(ids(&db, "Post", p3, "comments"), [0u64; 0]);
    let mut want = vec![
        (ChangeKind::Delete, "Comment".to_string(), c, None),
        (ChangeKind::Delete, "Post".to_string(), p1, None),
        (ChangeKind::Update, "Post".to_string(), p3, Some(unlink("comments", "Comment", c))),
    ];
    want.sort_by(|a, b| format!("{a:?}").cmp(&format!("{b:?}")));
    assert_eq!(summary(&drain(&rx)), want);
}
