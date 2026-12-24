//! A row that can't be read is an error, not a missing row (issue #134).

use bytes::Bytes;
use rhypedb_schema::parser::parse_schema;
use rhypedb_storage::key::KeyBuilder;

use super::migration_driver::drive_async_migration;
use super::migration_types::MigrationEventHub;
use super::*;
use crate::test_support::damage_row;

const SDL: &str = r#"
type User { name: String }
type Post {
    title: String
    author: User
    reviewer: User
}
"#;

fn open(dir: &std::path::Path) -> EngineResult<Arc<Database>> {
    Database::open(parse_schema(SDL).unwrap(), dir)
}

fn named(field: &str, value: &str) -> FieldMap {
    FieldMap::from_iter([(field.to_string(), Value::String(value.into()))])
}

fn is_damage<T>(result: EngineResult<T>) -> bool {
    matches!(result, Err(EngineError::Storage(rhypedb_storage::Error::SstCorrupted(_))))
}

/// Flush and close a database of 60 users, each written twice so it has a
/// generation row. Returns the users and the type's id. (The blocks of the
/// first and last few hold rows that opening reads too.)
fn closed_database(dir: &std::path::Path) -> (Vec<u64>, u64) {
    let db = open(dir).unwrap();
    let ids: Vec<u64> =
        (0..60).map(|i| db.create("User", named("name", &format!("u{i}"))).unwrap().id).collect();
    for &id in &ids {
        db.update("User", id, named("name", "renamed")).unwrap();
    }
    db.storage().flush().unwrap();
    (ids, db.type_ids()["User"])
}

/// Opening on without the generations would start them over, and a reader
/// would take an old copy of a row for the current one.
#[test]
fn open_refuses_generations_it_cannot_read() {
    let dir = tempfile::tempdir().unwrap();
    let (ids, user) = closed_database(dir.path());
    drop(open(dir.path()).expect("undamaged, it opens"));
    damage_row(dir.path(), &KeyBuilder::object_version(user, ids[20]));
    assert!(is_damage(open(dir.path())));
}

#[test]
fn reads_of_a_damaged_object_fail() {
    let dir = tempfile::tempdir().unwrap();
    let (ids, user) = closed_database(dir.path());
    damage_row(dir.path(), &KeyBuilder::object(user, ids[30]));
    let db = open(dir.path()).unwrap();
    assert!(is_damage(db.get("User", ids[30])));
    assert!(is_damage(db.get_many_lazy("User", &ids)));
    assert!(is_damage(db.count_objects()));
    assert!(is_damage(db.update("User", ids[30], named("name", "again"))));
    assert_eq!(db.get("User", ids[5]).unwrap().id, ids[5], "another block");
}

/// A link copies the source's other targets into the edge it writes. One that
/// can't be read fails the link instead of being left out.
#[test]
fn a_link_fails_if_a_target_it_copies_is_damaged() {
    let dir = tempfile::tempdir().unwrap();
    let (ids, user) = closed_database(dir.path());
    let post = {
        let db = open(dir.path()).unwrap();
        let post = db.create("Post", named("title", "t")).unwrap().id;
        db.link("Post", post, "author", ids[30], None).unwrap();
        db.storage().flush().unwrap();
        post
    };
    damage_row(dir.path(), &KeyBuilder::object(user, ids[30]));
    let db = open(dir.path()).unwrap();
    assert!(is_damage(db.link("Post", post, "reviewer", ids[5], None)));
    assert!(db.get_links("Post", post, "reviewer").unwrap().is_empty());
}

/// The driver gives up quietly on a plan that is gone, and only then: one it
/// can't read is still there, with a migration to finish.
#[test]
fn the_driver_fails_on_a_plan_it_cannot_read() {
    use rhypedb_storage::lsm::LsmConfig;
    let dir = tempfile::tempdir().unwrap();
    let plan = KeyBuilder::catalog_migration_plan(7);
    {
        let storage = LsmTree::open(LsmConfig::new(dir.path())).unwrap();
        let mut txn = storage.begin_txn();
        // Rows on both sides, so the plan's block is neither the first nor the last.
        for n in 0..40u64 {
            let mut key = plan.to_vec();
            key[2] = if n < 20 { b'A' } else { b'Z' };
            key.extend_from_slice(&n.to_be_bytes());
            storage.put(&mut txn, &key, Bytes::from_static(b"filler")).unwrap();
        }
        storage.put(&mut txn, &plan, Bytes::from_static(b"a plan")).unwrap();
        storage.commit(&mut txn).unwrap();
        storage.flush().unwrap();
    }
    let drive = |plan_id| {
        let storage = LsmTree::open(LsmConfig::new(dir.path())).unwrap();
        let converter: crate::catalog::RegisteredConverter = Arc::new(|_, v: &Value| Ok(v.clone()));
        let control = std::sync::atomic::AtomicU8::new(0);
        let events = MigrationEventHub::new();
        drive_async_migration(&std::sync::Weak::new(), &storage, &converter, &control, plan_id, 1, &events)
    };
    assert!(drive(8).is_ok(), "no plan 8: nothing to drive");
    damage_row(dir.path(), &plan);
    assert!(is_damage(drive(7)));
}
