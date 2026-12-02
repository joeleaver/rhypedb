//! A query's write origin (`ExecContext::origin`) is stamped on every change
//! event its writes produce, exactly as the engine's `*_with_origin` verbs
//! stamp it: creates, batch creates, updates and deletes (cascades included),
//! links and unlinks, on the point path, the filter-guarded (compare-and-set)
//! path, and the rules-gated path alike. An untagged query stamps `None`, and
//! a read-only query ignores the origin.

use std::sync::Arc;
use std::sync::mpsc::Receiver;
use std::time::Duration;

use rhypedb_authz::{Principal, RulesProgram};
use rhypedb_engine::database::Database;
use rhypedb_query::executor::{ExecContext, QueryOutput, execute};
use rhypedb_query::parser::parse_query;
use rhypedb_schema::parser::parse_schema;
use rhypedb_subscribe::{ChangeEvent, ChangeKind, EdgeOp, SubscriptionFilter};

/// 2^53 + 1: an origin that only survives as an integer, never as a double.
const ORIGIN: u64 = 9_007_199_254_740_993;

const SDL: &str = r#"
type User {
    name: String @indexed
    ownerUid: String
    friend: User
}
type Post {
    title: String
    author: User @on_delete(cascade)
}
"#;

struct Fixture {
    _dir: tempfile::TempDir,
    db: Arc<Database>,
    events: Receiver<ChangeEvent>,
}

fn fixture() -> Fixture {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(parse_schema(SDL).unwrap(), dir.path()).unwrap();
    let (_id, events) = db.subscriptions().subscribe(SubscriptionFilter::all());
    Fixture { _dir: dir, db, events }
}

impl Fixture {
    fn run(&self, origin: Option<u64>, q: &str) -> QueryOutput {
        let mut ctx = ExecContext::new(&self.db, None);
        ctx.origin = origin;
        execute(&ctx, &parse_query(q).unwrap()).unwrap()
    }

    fn create_user(&self, name: &str) -> u64 {
        let q = format!(r#"User.create({{ name: "{name}", ownerUid: "u1" }})"#);
        let QueryOutput::Single(user) = self.run(None, &q) else {
            panic!("create returns the object")
        };
        self.drain();
        user.id
    }

    /// Every event published so far, in order, after a short settle.
    fn drain(&self) -> Vec<ChangeEvent> {
        let mut out = Vec::new();
        while let Ok(e) = self.events.recv_timeout(Duration::from_millis(200)) {
            out.push(e);
        }
        out
    }
}

fn kinds_and_origins(events: &[ChangeEvent]) -> Vec<(ChangeKind, &str, Option<u64>)> {
    events
        .iter()
        .map(|e| (e.kind, e.type_name.as_str(), e.origin))
        .collect()
}

#[test]
fn tagged_creates_stamp_every_event() {
    let f = fixture();
    f.run(Some(ORIGIN), r#"User.create({ name: "ada" })"#);
    assert_eq!(
        kinds_and_origins(&f.drain()),
        [(ChangeKind::Create, "User", Some(ORIGIN))]
    );

    f.run(Some(7), r#"User.create_batch([{ name: "a" }, { name: "b" }, { name: "c" }])"#);
    let events = f.drain();
    assert_eq!(events.len(), 3);
    assert!(events.iter().all(|e| e.kind == ChangeKind::Create && e.origin == Some(7)));

    // A create that links in the same statement is still one tagged Create.
    let ada = f.create_user("linked");
    f.run(Some(8), &format!(r#"Post.create({{ title: "p", author: {ada} }})"#));
    assert_eq!(
        kinds_and_origins(&f.drain()),
        [(ChangeKind::Create, "Post", Some(8))]
    );
}

#[test]
fn untagged_writes_stamp_none() {
    let f = fixture();
    let id = f.create_user("plain");
    f.run(None, &format!(r#"User.get({id}).update({{ name: "plain2" }})"#));
    f.run(None, &format!("User.get({id}).delete()"));
    let events = f.drain();
    assert_eq!(events.len(), 2);
    assert!(events.iter().all(|e| e.origin.is_none()), "{events:?}");
}

#[test]
fn point_and_guarded_updates_stamp_the_origin() {
    let f = fixture();
    let a = f.create_user("a");
    let b = f.create_user("b");

    // Point write: the unguarded engine path.
    f.run(Some(ORIGIN), &format!(r#"User.get({a}).update({{ name: "a2" }})"#));
    assert_eq!(
        kinds_and_origins(&f.drain()),
        [(ChangeKind::Update, "User", Some(ORIGIN))]
    );

    // Set write: the compare-and-set (`update_if`) path, one event per row.
    f.run(Some(11), r#"User.filter(.ownerUid == "u1").update({ ownerUid: "u2" })"#);
    let events = f.drain();
    let ids: std::collections::HashSet<u64> = events.iter().map(|e| e.object_id).collect();
    assert_eq!(ids, [a, b].into_iter().collect());
    assert!(events.iter().all(|e| e.kind == ChangeKind::Update && e.origin == Some(11)));
}

#[test]
fn deletes_stamp_the_origin_on_every_cascade() {
    let f = fixture();
    let a = f.create_user("a");
    f.run(None, &format!(r#"Post.create({{ title: "p", author: {a} }})"#));
    f.drain();

    // Point delete with an @on_delete(cascade) follower.
    f.run(Some(ORIGIN), &format!("User.get({a}).delete()"));
    let events = f.drain();
    assert_eq!(events.len(), 2, "the user and its cascaded post: {events:?}");
    assert!(events.iter().all(|e| e.kind == ChangeKind::Delete && e.origin == Some(ORIGIN)));
    let types: std::collections::HashSet<&str> =
        events.iter().map(|e| e.type_name.as_str()).collect();
    assert_eq!(types, ["User", "Post"].into_iter().collect());

    // Guarded set delete (`delete_if`), cascading too.
    let b = f.create_user("b");
    f.run(None, &format!(r#"Post.create({{ title: "q", author: {b} }})"#));
    f.drain();
    f.run(Some(12), r#"User.filter(.name == "b").delete()"#);
    let events = f.drain();
    assert_eq!(events.len(), 2, "{events:?}");
    assert!(events.iter().all(|e| e.kind == ChangeKind::Delete && e.origin == Some(12)));
}

#[test]
fn link_and_unlink_stamp_the_origin_and_reads_ignore_it() {
    let f = fixture();
    let a = f.create_user("a");
    let QueryOutput::Single(post) = f.run(None, r#"Post.create({ title: "p" })"#) else {
        panic!("create returns the object")
    };
    f.drain();

    // Point path.
    f.run(Some(ORIGIN), &format!("Post.get({}).link(User.get({a}))", post.id));
    assert_eq!(f.db.get_links("Post", post.id, "author").unwrap().len(), 1, "linked");
    f.run(Some(ORIGIN), &format!("Post.get({}).unlink(User.get({a}))", post.id));
    assert!(f.db.get_links("Post", post.id, "author").unwrap().is_empty(), "unlinked");
    let events = f.drain();
    assert_eq!(
        kinds_and_origins(&events),
        [
            (ChangeKind::Update, "Post", Some(ORIGIN)),
            (ChangeKind::Update, "Post", Some(ORIGIN)),
        ]
    );
    let ops: Vec<_> = events.iter().map(|e| e.edge.as_ref().unwrap().op).collect();
    assert_eq!(ops, [EdgeOp::Link, EdgeOp::Unlink]);

    // Filter-guarded path, and an untagged link.
    f.run(Some(13), &format!(r#"Post.filter(.title == "p").link(User.get({a}))"#));
    f.run(None, &format!("Post.get({}).unlink(User.get({a}))", post.id));
    assert_eq!(
        kinds_and_origins(&f.drain()),
        [
            (ChangeKind::Update, "Post", Some(13)),
            (ChangeKind::Update, "Post", None),
        ]
    );

    // A filter that matches nothing links nothing and publishes nothing.
    f.run(Some(13), &format!(r#"Post.filter(.title == "none").link(User.get({a}))"#));
    // A read with an origin is just a read.
    let QueryOutput::Objects(rows) = f.run(Some(ORIGIN), "User.filter(.name == \"a\")") else {
        panic!("a filter returns objects")
    };
    assert_eq!(rows.len(), 1);
    assert!(f.drain().is_empty(), "an empty link and a read publish nothing");
}

#[test]
fn rules_gated_writes_stamp_the_origin() {
    let f = fixture();
    let a = f.create_user("a");
    let rules = "match User { allow read, update, delete: if request.auth.uid == resource.ownerUid; }";
    let mut ctx = ExecContext::new(&f.db, None);
    ctx.principal = Principal::new_authenticated("u1", serde_json::Value::Null);
    ctx.rules = Some(Arc::new(RulesProgram::compile(rules, f.db.schema()).unwrap()));
    ctx.origin = Some(ORIGIN);

    // Under rules a point write runs through the guarded engine verbs.
    let q = parse_query(&format!(r#"User.get({a}).update({{ name: "a2" }})"#)).unwrap();
    execute(&ctx, &q).unwrap();
    let q = parse_query(&format!("User.get({a}).delete()")).unwrap();
    execute(&ctx, &q).unwrap();
    assert_eq!(
        kinds_and_origins(&f.drain()),
        [
            (ChangeKind::Update, "User", Some(ORIGIN)),
            (ChangeKind::Delete, "User", Some(ORIGIN)),
        ]
    );

    // A gated link runs through `link_if` and stamps the origin too.
    let b = f.create_user("b");
    let other = f.create_user("c");
    let q = parse_query(&format!("User.get({b}).link(.friend, User.get({other}))")).unwrap();
    execute(&ctx, &q).unwrap();
    let events = f.drain();
    assert_eq!(kinds_and_origins(&events), [(ChangeKind::Update, "User", Some(ORIGIN))]);
    assert_eq!(events[0].edge.as_ref().unwrap().op, EdgeOp::Link);
}
