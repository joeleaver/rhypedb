//! Object generations: which writes store a generation key, and the born bit
//! rebuilt at reopen.

use rhypedb_schema::parser::parse_schema;
use rhypedb_storage::key::KeyBuilder;

use super::*;

#[test]
fn create_writes_no_generation_key_update_does() {
    // born-at-1 lives in memory only: a create persists NO `g:` key
    // (existence is the born bit, reconstructed at open from the `o:*`
    // scan). A `g:` key appears only once an object is UPDATED.
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(r#"type User { name: String }"#).unwrap();
    let db = Database::open(schema, dir.path()).unwrap();

    let mut f = FieldMap::new();
    f.insert("name".into(), Value::String("Alice".into()));
    let alice = db.create("User", f).unwrap();
    assert_eq!(
        db.object_version("User", alice.id),
        1,
        "born at generation 1 in memory"
    );

    let g_prefix = KeyBuilder::object_version_prefix();
    let txn = db.storage().begin_txn();
    let g_after_create = db.storage().scan_prefix(&txn, &g_prefix).unwrap();
    drop(txn);
    assert!(
        g_after_create.is_empty(),
        "create must persist no g: key, found {}",
        g_after_create.len()
    );

    // An update bumps to generation 2 AND persists exactly one g: key.
    let mut uf = FieldMap::new();
    uf.insert("name".into(), Value::String("Alicia".into()));
    db.update("User", alice.id, uf).unwrap();
    assert_eq!(db.object_version("User", alice.id), 2);

    let txn2 = db.storage().begin_txn();
    let g_after_update = db.storage().scan_prefix(&txn2, &g_prefix).unwrap();
    drop(txn2);
    assert_eq!(
        g_after_update.len(),
        1,
        "update must persist exactly one g: key"
    );
}

#[test]
fn born_bit_reconstructed_from_object_scan_on_reopen() {
    // Dropping the persisted create-time `g:` key must not lose the born
    // bit across a restart: open() re-seeds generation 1 for every live
    // object from the `o:*` scan. A live never-updated object reads 1 after
    // reopen; a deleted one reads 0 (its `o:` key is gone, so never seeded).
    let dir = tempfile::tempdir().unwrap();
    let schema_text = r#"type User { name: String }"#;

    let (live_id, dead_id) = {
        let db = Database::open(parse_schema(schema_text).unwrap(), dir.path()).unwrap();
        let mut a = FieldMap::new();
        a.insert("name".into(), Value::String("Live".into()));
        let live = db.create("User", a).unwrap();
        let mut b = FieldMap::new();
        b.insert("name".into(), Value::String("Dead".into()));
        let dead = db.create("User", b).unwrap();
        db.delete("User", dead.id).unwrap();
        (live.id, dead.id)
    };

    // Reopen: version_counters rebuilt purely from disk (o:* seed, no g:).
    let db = Database::open(parse_schema(schema_text).unwrap(), dir.path()).unwrap();
    assert_eq!(
        db.object_version("User", live_id),
        1,
        "live never-updated object must reconstruct generation 1 from existence"
    );
    assert_eq!(
        db.object_version("User", dead_id),
        0,
        "deleted object must read generation 0 after reopen (o: key gone, never seeded)"
    );
}
