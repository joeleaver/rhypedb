//! Object ids are never handed out twice (GH #115): not after the newest
//! object is deleted and the store reopened, not after compaction erased its
//! tombstone, not for a type the schema dropped, and not below an id range
//! an import reserved.

use rhypedb_schema::parser::parse_schema;
use rhypedb_storage::key::KeyBuilder;

use super::*;

const SDL: &str = "type T { n: u32 }";

fn open(dir: &std::path::Path) -> Arc<Database> {
    Database::open(parse_schema(SDL).unwrap(), dir).unwrap()
}

fn create(db: &Database, n: u32) -> u64 {
    let mut fields = FieldMap::new();
    fields.insert("n".into(), Value::U32(n));
    db.create("T", fields).unwrap().id
}

/// Flush the memtable and merge every SST into one, so the WAL holds nothing
/// and the merge is bottommost: the case where a tombstone used to vanish.
fn flush_and_compact(db: &Database) {
    db.storage().flush().unwrap();
    db.storage().compact().unwrap();
}

#[test]
fn deleting_the_newest_object_then_reopening_does_not_reuse_its_id() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let a = create(&db, 1);
    let b = create(&db, 2);
    db.delete("T", b).unwrap();
    drop(db);

    let db = open(dir.path());
    let c = create(&db, 3);
    assert_ne!(c, b, "the deleted object's id was handed out again");
    assert!(c > b && b > a, "ids stay monotonic: a={a} b={b} c={c}");
}

#[test]
fn the_high_water_survives_flush_and_full_compaction() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let a = create(&db, 1);
    let b = create(&db, 2);
    db.delete("T", b).unwrap();
    // A second SST, so the full compaction really merges (and drops what a
    // bottommost merge drops).
    db.storage().flush().unwrap();
    db.update("T", a, {
        let mut f = FieldMap::new();
        f.insert("n".into(), Value::U32(10));
        f
    })
    .unwrap();
    flush_and_compact(&db);
    drop(db);

    let db = open(dir.path());
    let c = create(&db, 3);
    assert!(c > b, "compaction lost the deleted id {b}: next create got {c}");
    assert_eq!(db.get("T", a).unwrap().fields.get("n"), Some(&Value::U32(10)));
    assert!(db.get("T", b).is_err(), "the deleted object stays deleted");
}

#[test]
fn the_high_water_survives_deleting_everything_and_compacting() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let ids: Vec<u64> = (0..5).map(|n| create(&db, n)).collect();
    db.storage().flush().unwrap();
    for id in &ids {
        db.delete("T", *id).unwrap();
    }
    // Everything merged is deleted: before the fix the output was empty and
    // no SST was kept at all.
    flush_and_compact(&db);
    drop(db);

    let db = open(dir.path());
    let next = create(&db, 9);
    let top = *ids.iter().max().unwrap();
    assert!(next > top, "id {next} reuses one of {ids:?}");
    // Repeated compactions keep it too.
    db.delete("T", next).unwrap();
    flush_and_compact(&db);
    flush_and_compact(&db);
    drop(db);
    let db = open(dir.path());
    assert!(create(&db, 10) > next);
}

/// The newest objects deleted by a storage range delete, which leaves no
/// tombstone of any id: reopened from the WAL, from SSTs, and compacted.
#[test]
fn range_deleted_ids_are_not_reused() {
    for stage in 0..3 {
        let dir = tempfile::tempdir().unwrap();
        let db = open(dir.path());
        let ids: Vec<u64> = (0..20).map(|n| create(&db, n)).collect();
        let (kept, top) = (ids[0], *ids.last().unwrap());
        if stage > 0 {
            db.storage().flush().unwrap();
        }
        let type_id = db.resolve_type_id("T").unwrap();
        let mut txn = db.storage().begin_txn();
        let (from, to) =
            (KeyBuilder::object(type_id, kept + 1), KeyBuilder::object(type_id + 1, 0));
        db.storage().delete_range(&mut txn, &from, &to).unwrap();
        db.storage().commit(&mut txn).unwrap();
        match stage {
            0 => {}
            1 => db.storage().flush().unwrap(),
            _ => flush_and_compact(&db),
        }
        drop(db);

        let db = open(dir.path());
        assert_eq!(db.count_type("T").unwrap(), 1, "stage {stage}");
        let next = create(&db, 99);
        assert!(next > top, "stage {stage}: id {next} was handed out before, up to {top}");
    }
}

/// A retired type keeps its catalog id, so its objects were counted before
/// too; this guards that the census-based seeding still counts them.
#[test]
fn ids_of_a_type_the_schema_dropped_are_not_reused() {
    let dir = tempfile::tempdir().unwrap();
    let both = parse_schema("type T { n: u32 }  type Gone { n: u32 }").unwrap();
    let db = Database::open(both, dir.path()).unwrap();
    create(&db, 1);
    let mut fields = FieldMap::new();
    fields.insert("n".into(), Value::U32(2));
    let gone = db.create("Gone", fields).unwrap().id;
    drop(db);

    let opts = OpenOptions {
        allow_schema_shrink: true,
        ..Default::default()
    };
    let db = Database::open_with_options(parse_schema(SDL).unwrap(), dir.path(), opts).unwrap();
    let next = create(&db, 3);
    assert!(next > gone, "id {next} reuses the retired type's object {gone}");
}

/// Imports of one source's types, run side by side, reserve the same ids.
#[test]
fn concurrent_reservations_of_the_same_ids_all_succeed() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    for round in 1..=20u64 {
        let start = std::sync::Barrier::new(4);
        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    start.wait();
                    db.reserve_object_ids(round * 100).unwrap();
                });
            }
        });
        assert_eq!(db.next_object_id(), round * 100);
    }
}

#[test]
fn reserved_ids_stay_reserved_across_reopen_and_compaction() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let a = create(&db, 1);
    db.reserve_object_ids(1000).unwrap();
    assert_eq!(db.next_object_id(), 1000);
    // A reservation below the counter changes nothing.
    db.reserve_object_ids(5).unwrap();
    db.reserve_object_ids(0).unwrap();
    assert_eq!(db.next_object_id(), 1000);
    flush_and_compact(&db);
    drop(db);

    let db = open(dir.path());
    assert_eq!(db.next_object_id(), 1000);
    assert_eq!(create(&db, 2), 1000);
    assert_eq!(db.count_type("T").unwrap(), 2);
    assert_eq!(db.count_objects().unwrap(), 2, "the reservation is no object");
    assert!(db.get("T", a).is_ok());
}
