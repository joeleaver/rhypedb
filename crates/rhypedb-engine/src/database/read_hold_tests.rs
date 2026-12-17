//! An overwrite, a flush and a compaction in the MIDDLE of a long read: it
//! must still find every version it needs (GH #126). And the other side: an
//! operation that goes on long after its reads does not hold them meanwhile.

use std::io::Write;

use rhypedb_schema::parser::parse_schema;
use rhypedb_storage::ReadSnapshot;
use rhypedb_storage::zone::CompareOp;

use super::*;
use crate::catalog::Migration;

const SCHEMA: &str = r#"
    type Item {
        name: String
        n: u32 @indexed
        parent: Item
        children: [Item] @inverse(Item.parent)
    }
"#;

/// More than one chunk of a streamed scan (1024 rows).
const ROWS: u32 = 1500;

/// A database of `rows` items, in SSTs, each but the first linked to it.
fn seeded(dir: &std::path::Path, rows: u32) -> (Arc<Database>, Vec<u64>) {
    // No background writer: some tests count the snapshots held.
    let options = OpenOptions {
        sync_on_commit: false,
        background_cover_refresh: false,
        ..OpenOptions::default()
    };
    let db = Database::open_with_options(parse_schema(SCHEMA).unwrap(), dir, options).unwrap();
    let mut ids = Vec::new();
    for n in 0..rows {
        let id = db.create("Item", item("original", n)).unwrap().id;
        if let Some(&first) = ids.first() {
            db.link("Item", id, "parent", first, None).unwrap();
        }
        ids.push(id);
    }
    db.storage.flush().unwrap();
    (db, ids)
}

fn item(name: &str, n: u32) -> FieldMap {
    FieldMap::from([
        ("name".to_string(), Value::String(name.into())),
        ("n".to_string(), Value::U32(n)),
    ])
}

/// Rewrite the last item, delete the one before it (with its link), and merge
/// every file, so nothing but a registered hold keeps the old versions.
fn change_the_tail_and_compact(db: &Database, ids: &[u64]) {
    let [.., deleted, updated] = ids else { panic!("too few items") };
    db.update("Item", *updated, item("rewritten", 1_000_000)).unwrap();
    db.delete("Item", *deleted).unwrap();
    db.storage.flush().unwrap();
    db.storage.compact().unwrap();
}

#[test]
fn a_streamed_scan_survives_a_compaction_between_its_chunks() {
    let dir = tempfile::tempdir().unwrap();
    let (db, ids) = seeded(dir.path(), ROWS);

    let mut seen = Vec::new();
    db.for_each_raw_object("Item", &db.read_snapshot(), |id, data| {
        if seen.is_empty() {
            change_the_tail_and_compact(&db, &ids);
        }
        let object = db.decode_object("Item", id, data);
        assert_eq!(object.fields["name"], Value::String("original".into()), "item {id}");
        seen.push(id);
        Ok::<_, EngineError>(true)
    })
    .unwrap();
    assert_eq!(seen, ids, "every row of the snapshot, in order");

    // The same through the public resumable scan, over what is there now.
    let snapshot = db.read_snapshot();
    let first = db.scan_chunk("Item", &snapshot, 0, 100).unwrap();
    let left = &ids[..ids.len() - 2];
    change_the_tail_and_compact(&db, left);
    let mut walked: Vec<u64> = first.objects.iter().map(|o| o.id).collect();
    let mut cursor = first.next_cursor;
    while let Some(at) = cursor {
        let chunk = db.scan_chunk("Item", &snapshot, at, 100).unwrap();
        walked.extend(chunk.objects.iter().map(|o| o.id));
        cursor = chunk.next_cursor.filter(|_| chunk.more);
    }
    let mut expected = left.to_vec();
    expected.push(*ids.last().unwrap());
    assert_eq!(walked, expected);
}

/// An index read, then the objects it named, then their links: three steps
/// that have to agree.
#[test]
fn a_multi_step_read_survives_a_compaction_between_its_steps() {
    let dir = tempfile::tempdir().unwrap();
    let (db, ids) = seeded(dir.path(), 20);

    let snapshot = db.read_snapshot();
    change_the_tail_and_compact(&db, &ids);

    let found = db
        .filter_scan_at(&snapshot, "Item", "n", CompareOp::Ge, 18, None)
        .unwrap();
    let found: Vec<u64> = found.iter().map(|o| o.id).collect();
    assert_eq!(found, ids[18..]);
    let objects = db.get_many_at(&snapshot, "Item", &found).unwrap();
    let names: Vec<&Value> = objects.iter().map(|o| &o.fields["name"]).collect();
    assert_eq!(names, vec![&Value::String("original".into()); 2]);
    let parent = db.rel_ids["Item.parent"];
    let targets = db.to_one_targets_at(&snapshot, parent, &found).unwrap();
    assert_eq!(targets.len(), 2, "the deleted item's link is still there");
}

/// Compacts the database the first time an object line goes by.
struct CompactingWriter<'a> {
    out: Vec<u8>,
    on_first_object: Option<Box<dyn FnOnce() + 'a>>,
}

impl Write for CompactingWriter<'_> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.out.extend_from_slice(buf);
        if self.out.windows(15).any(|w| w == br#""kind":"object""#)
            && let Some(f) = self.on_first_object.take()
        {
            f();
        }
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[test]
fn an_export_survives_a_compaction_half_way() {
    let dir = tempfile::tempdir().unwrap();
    let (db, ids) = seeded(dir.path(), 40);
    let version = db.head_version();

    let mut writer = CompactingWriter {
        out: Vec::new(),
        on_first_object: Some(Box::new(|| {
            change_the_tail_and_compact(&db, &ids);
            assert_eq!(db.storage.txn_manager().gc_horizon(), version, "held by the export");
        })),
    };
    db.logical_export_stream(&mut writer, &crate::logical::LogicalExportOptions::default())
        .unwrap();
    assert!(writer.on_first_object.is_none(), "the compaction ran");

    let dump = String::from_utf8(writer.out).unwrap();
    let count = |kind: &str| dump.matches(&format!(r#""kind":"{kind}""#)).count();
    assert_eq!(count("object"), ids.len());
    assert_eq!(count("edge"), ids.len() - 1, "edges are read after the objects");
    assert!(!dump.contains("rewritten"));
    assert!(dump.contains(&format!(r#""export_version":{version}"#)));
    assert_eq!(db.storage.txn_manager().active_snapshot_stats(), (0, 0));
}

/// An export that fails half way (a client hung up) holds nothing after.
#[test]
fn a_failed_export_releases_its_snapshot() {
    struct HungUp;
    impl Write for HungUp {
        fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
            Err(std::io::ErrorKind::BrokenPipe.into())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let dir = tempfile::tempdir().unwrap();
    let (db, _) = seeded(dir.path(), 3);
    db.logical_export_stream(&mut HungUp, &crate::logical::LogicalExportOptions::default())
        .unwrap_err();
    assert_eq!(db.storage.txn_manager().active_snapshot_stats(), (0, 0));
}

/// A commit's edge events read at its version, and just below it, though both
/// were overwritten and compacted before the events were built.
#[test]
fn event_fields_survive_a_compaction_after_the_commit() {
    let dir = tempfile::tempdir().unwrap();
    let (db, ids) = seeded(dir.path(), 1);
    let pin = Arc::new(db.read_snapshot());
    db.update("Item", ids[0], item("committed", 1)).unwrap();
    let version = db.head_version();
    db.update("Item", ids[0], item("later", 2)).unwrap();
    db.storage.flush().unwrap();
    db.storage.compact().unwrap();

    let name = |at: ReadSnapshot| db.event_fields_at(&at, ("Item", ids[0])).unwrap()["name"].clone();
    assert_eq!(name(pin.at_later(version)), "committed");
    assert_eq!(name(pin.at_later(version - 1)), "original");
}

/// Each migration runs with no read hold left over from reading the log: it
/// can rewrite a whole type, and compaction must be able to keep up.
#[test]
fn applying_migrations_holds_no_snapshot_of_the_log() {
    let dir = tempfile::tempdir().unwrap();
    let (db, _) = seeded(dir.path(), 1);
    let held = Arc::new(std::sync::Mutex::new(Vec::new()));
    let migration = |name: &str| {
        let (held, storage) = (Arc::clone(&held), Arc::clone(&db.storage));
        Migration::new(name, move |_| {
            held.lock().unwrap().push(storage.txn_manager().active_snapshot_stats());
            Ok(())
        })
    };
    db.run_migrations(vec![migration("001"), migration("002")]).unwrap();
    assert_eq!(*held.lock().unwrap(), [(0, 0), (0, 0)]);
}
