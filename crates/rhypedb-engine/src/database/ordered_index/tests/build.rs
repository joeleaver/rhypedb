//! The open-time reconcile: building an index declared on a populated type,
//! sweeping one whose declaration went away, and finishing a build a crash
//! interrupted.

use std::sync::Arc;

use bytes::Bytes;
use rhypedb_schema::parser::parse_schema;
use rhypedb_storage::key::KeyBuilder;

use super::support::{index_entry_count, msg, oracle, page_all, state_row_count};
use crate::database::{Database, OrderedPageRequest};
use crate::object::Value;

const PLAIN: &str = r#"type Msg { place: String at: i64 score: f64 n: u32 body: Json }"#;
const INDEXED: &str =
    r#"type Msg @index(place, at desc) { place: String at: i64 score: f64 n: u32 body: Json }"#;
const OTHER: &str =
    r#"type Msg @index(place, at) { place: String at: i64 score: f64 n: u32 body: Json }"#;

fn open_at(schema: &str, dir: &std::path::Path) -> Arc<Database> {
    Database::open(parse_schema(schema).unwrap(), dir).unwrap()
}

fn populate(db: &Database) {
    for n in 0..300u32 {
        let place = ["a", "b", "c"][(n % 3) as usize];
        msg(db, Some(place), Some((n % 17) as i64), n);
    }
}

fn eq_a() -> [(&'static str, Value); 1] {
    [("place", Value::String("a".into()))]
}

#[test]
fn an_index_declared_on_a_populated_type_is_built_at_open() {
    let dir = tempfile::tempdir().unwrap();
    {
        let db = open_at(PLAIN, dir.path());
        populate(&db);
        assert_eq!(index_entry_count(&db), 0);
    }
    let db = open_at(INDEXED, dir.path());
    assert_eq!(index_entry_count(&db), 300);
    assert_eq!(state_row_count(&db), 1);
    assert_eq!(page_all(&db, &eq_a(), "at", true, 9), oracle(&db, &eq_a(), "at", true));
    // A second open finds it built and does nothing.
    drop(db);
    let db = open_at(INDEXED, dir.path());
    assert_eq!(db.reconcile_ordered_indexes().unwrap(), Default::default());
}

#[test]
fn a_changed_declaration_sweeps_the_old_index_and_builds_the_new() {
    let dir = tempfile::tempdir().unwrap();
    {
        let db = open_at(INDEXED, dir.path());
        populate(&db);
    }
    {
        let db = open_at(OTHER, dir.path());
        assert_eq!(index_entry_count(&db), 300);
        assert_eq!(state_row_count(&db), 1);
        assert_eq!(page_all(&db, &eq_a(), "at", false, 9), oracle(&db, &eq_a(), "at", false));
    }
    let db = open_at(PLAIN, dir.path());
    assert_eq!(index_entry_count(&db), 0);
    assert_eq!(state_row_count(&db), 0);
}

#[test]
fn an_interrupted_build_is_swept_and_redone() {
    let dir = tempfile::tempdir().unwrap();
    let (type_id, index_id) = {
        let db = open_at(INDEXED, dir.path());
        populate(&db);
        let type_id = db.resolve_type_id("Msg").unwrap();
        let index = &db.ordered_indexes_of("Msg")[0];
        let index_id = index.index_id;
        // Fake a crash mid-build: the state row says BUILDING, one entry is
        // gone and a stray entry for an object that does not exist is left.
        let snapshot = db.storage.read_snapshot();
        let entries = db
            .storage
            .scan_prefix_at(&snapshot, &KeyBuilder::ordered_index_prefix(type_id, index_id))
            .unwrap();
        let mut state = db
            .storage
            .get_at(&snapshot, &KeyBuilder::ordered_index_state(type_id, index_id))
            .unwrap()
            .unwrap()
            .to_vec();
        state[0] = 1;
        let mut stray = entries[0].0.to_vec();
        let len = stray.len();
        stray[len - 8..].copy_from_slice(&(!999_999u64).to_be_bytes());
        db.commit_ordered_rows(
            &[
                (KeyBuilder::ordered_index_state(type_id, index_id), Bytes::from(state)),
                (Bytes::from(stray), Bytes::new()),
            ],
            &[entries[5].0.clone()],
        )
        .unwrap();
        (type_id, index_id)
    };
    let db = open_at(INDEXED, dir.path());
    assert_eq!(index_entry_count(&db), 300);
    let state = db
        .storage
        .get_at(&db.storage.read_snapshot(), &KeyBuilder::ordered_index_state(type_id, index_id))
        .unwrap()
        .unwrap();
    assert_eq!(state[0], 2);
    assert_eq!(page_all(&db, &eq_a(), "at", true, 1000), oracle(&db, &eq_a(), "at", true));
}

#[test]
fn reload_builds_an_index_the_new_schema_declares() {
    let dir = tempfile::tempdir().unwrap();
    let db = open_at(PLAIN, dir.path());
    populate(&db);
    let reloaded = db.reload_handle(parse_schema(INDEXED).unwrap()).unwrap();
    drop(db);
    assert_eq!(index_entry_count(&reloaded), 300);
    let eq = eq_a();
    let page = reloaded
        .ordered_page(
            "Msg",
            &OrderedPageRequest { eq: &eq, order_field: "at", descending: true, after: None, limit: 3 },
        )
        .unwrap();
    assert_eq!(page.objects.len(), 3);
    assert_eq!(page.entries_read, 4);
}

#[test]
fn a_field_named_by_an_index_cannot_change_type() {
    let dir = tempfile::tempdir().unwrap();
    let db = open_at(INDEXED, dir.path());
    let err = db
        .change_field_type(
            "Msg",
            "at",
            rhypedb_schema::FieldType::Scalar(rhypedb_schema::ScalarType::F64),
            |_, v| Ok(v.clone()),
        )
        .unwrap_err();
    assert!(err.to_string().contains("@index"), "{err}");
}

/// A schema that adds an index over a field a type-change plan is still
/// rewriting is refused at open: the plan would leave the index stale. An
/// index over the type's other fields is fine.
#[test]
fn an_index_over_a_migrating_field_is_refused_at_open() {
    let dir = tempfile::tempdir().unwrap();
    {
        let db = open_at(PLAIN, dir.path());
        populate(&db);
        // A plan persisted Running and not driven, as after a crash.
        crate::database::test_support::persist_running_plan(&db, "Msg", "at");
    }
    let over_at = r#"type Msg @index(place, at desc) { place: String at: f64 score: f64 n: u32 body: Json }"#;
    let Err(err) = Database::open(parse_schema(over_at).unwrap(), dir.path()) else {
        panic!("an index over a migrating field must be refused at open");
    };
    assert!(
        matches!(&err, crate::error::EngineError::OrderedIndexOverMigratingField { qualified, .. } if qualified == "Msg.at"),
        "{err}"
    );

    let over_n = r#"type Msg @index(place, n) { place: String at: f64 score: f64 n: u32 body: Json }"#;
    let db = Database::open(parse_schema(over_n).unwrap(), dir.path()).unwrap();
    let eq = eq_a();
    let request =
        OrderedPageRequest { eq: &eq, order_field: "n", descending: false, after: None, limit: 1_000 };
    assert_eq!(db.ordered_page("Msg", &request).unwrap().objects.len(), 100);
}
