//! A query over a damaged file fails: it neither leaves rows out nor decides a
//! rule without the data it asked for (issue #134).

use std::sync::Arc;

use super::*;
use crate::error::QueryError;
use crate::executor::execute;
use crate::parser::parse_query;
use rhypedb_authz::Principal;
use rhypedb_engine::object::Value;
use rhypedb_engine::test_support::damage_row;
use rhypedb_schema::parser::parse_schema;
use rhypedb_storage::key::KeyBuilder;

const SCHEMA: &str = r#"
    type User {
        uid: String
        bio: String @fulltext
    }
    type Post {
        title: String
        blocked: [User]
    }
"#;

/// Not for the users on the post's `blocked` list.
const RULES: &str = "match Post { \
    allow read: if !(request.auth.uid in resource.blocked.uid); \
    allow update: if !(request.auth.uid in resource.blocked.uid); } \
    match User { allow read: if true; }";

/// 60 users and a post that blocks the 31st, whose row is then damaged.
/// Returns the post.
fn damaged_db(dir: &std::path::Path) -> (Arc<Database>, u64) {
    let open = || Database::open(parse_schema(SCHEMA).unwrap(), dir).unwrap();
    let text = |field: &str, value: String| (field.to_string(), Value::String(value));
    let db = open();
    let users: Vec<u64> = (0..60)
        .map(|i| {
            let fields = FieldMap::from_iter([text("uid", format!("u{i}")), text("bio", "hello".into())]);
            db.create("User", fields).unwrap().id
        })
        .collect();
    let post = db.create("Post", FieldMap::from_iter([text("title", "t".into())])).unwrap().id;
    db.link("Post", post, "blocked", users[30], None).unwrap();
    db.storage().flush().unwrap();
    let row = KeyBuilder::object(db.type_ids()["User"], users[30]);
    drop(db);
    damage_row(dir, &row);
    (open(), post)
}

fn is_damage<T>(result: &QueryResult<T>) -> bool {
    matches!(
        result,
        Err(QueryError::Engine(EngineError::Storage(rhypedb_storage::Error::SstCorrupted(_))))
    )
}

fn run(db: &Database, uid: Option<&str>, query: &str) -> QueryResult<QueryOutput> {
    let mut ctx = ExecContext::new(db, None);
    if let Some(uid) = uid {
        ctx.principal = Principal::new_authenticated(uid, serde_json::Value::Null);
        ctx.rules = Some(Arc::new(RulesProgram::compile(RULES, db.schema()).unwrap()));
    }
    execute(&ctx, &parse_query(query).unwrap())
}

#[test]
fn queries_that_need_a_damaged_row_fail() {
    let dir = tempfile::tempdir().unwrap();
    let (db, post) = damaged_db(dir.path());
    for query in [
        "User".to_string(),
        "User.order_by(.uid).limit(5)".to_string(),
        r#"User.filter(.uid == "u1")"#.to_string(),
        r#"User.matches(.bio, "hello", k: 60)"#.to_string(),
        format!("Post.get({post}).blocked"),
    ] {
        let result = run(&db, None, &query);
        assert!(is_damage(&result), "{query}: {result:?}");
    }
}

/// The blocked user's name can't be read, so the list looks empty to the rule.
#[test]
fn a_rule_over_a_damaged_row_fails_the_query() {
    let dir = tempfile::tempdir().unwrap();
    let (db, post) = damaged_db(dir.path());
    for query in ["Post".to_string(), format!("Post.get({post})"), "Post.limit(5)".to_string()] {
        let result = run(&db, Some("u30"), &query);
        assert!(is_damage(&result), "{query}: {result:?}");
    }
}

#[test]
fn a_rule_over_a_damaged_row_fails_the_write() {
    let dir = tempfile::tempdir().unwrap();
    let (db, post) = damaged_db(dir.path());
    for query in [
        format!(r#"Post.get({post}).update({{ title: "changed" }})"#),
        r#"Post.filter(.title == "t").update({ title: "changed" })"#.to_string(),
    ] {
        let result = run(&db, Some("u30"), &query);
        assert!(is_damage(&result), "{query}: {result:?}");
    }
    let mut object = db.get("Post", post).unwrap();
    object.ensure_fields_deserialized();
    assert_eq!(object.fields["title"], Value::String("t".into()));
}
