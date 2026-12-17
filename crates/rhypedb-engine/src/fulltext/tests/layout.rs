//! The compact key layout (GH #98) and the migration to it: a store whose
//! indexes are in the fixed layout (as every rhypedb before #98 wrote them)
//! is rebuilt at open into the compact layout, with identical query results,
//! and the migration survives being stopped part-way.

use super::*;
use crate::database::fulltext_test_layout;
use crate::fulltext::BuildState;
use crate::fulltext::build::BuildMarker;

/// The queries whose results must not change across the migration: single
/// terms, required terms, a phrase, prefixes, and the positions-less field.
const QUERIES: &[(&str, &str)] = &[
    ("title", "invoice"),
    ("title", "+draft +common"),
    ("title", "\"invoice 4\""),
    ("title", "inv*"),
    ("title", "w1* common"),
    ("title", "nul"),
    ("body", "common"),
    ("body", "bod*"),
];

fn all_results(db: &Database) -> Vec<Vec<(u64, f32)>> {
    QUERIES.iter().map(|(field, q)| scored(db, field, q)).collect()
}

/// `(posting rows, document rows, posting key bytes)` of `Note.<field>` in
/// one layout, across all generations.
fn layout_rows(db: &Database, field: &str, layout: FulltextLayout) -> (usize, usize, usize) {
    let type_id = db.type_ids()["Note"];
    let field_id = db.field_ids()[&format!("Note.{field}")];
    let snap = db.storage().read_snapshot();
    let [p, d] = layout.all_generations_prefixes(type_id, field_id);
    let postings = db.storage().scan_prefix_at(&snap, &p).unwrap();
    let key_bytes = postings.iter().map(|(k, _)| k.len()).sum();
    let docs = db.storage().scan_prefix_at(&snap, &d).unwrap().len();
    (postings.len(), docs, key_bytes)
}

/// Check that every stored build marker is byte for byte what a rhypedb
/// from before GH #98 wrote for it (format 1, plain analyzer definition):
/// a fixed-layout store made by this build IS an old store.
fn assert_markers_are_pre_98_bytes(db: &Database) {
    let snap = db.storage().read_snapshot();
    for (key, stored) in db
        .storage()
        .scan_prefix_at(&snap, &KeyBuilder::catalog_fulltext_marker_prefix())
        .unwrap()
    {
        let m = BuildMarker::decode(&stored).unwrap();
        assert_eq!(m.layout, FulltextLayout::Fixed);
        let mut v1 = vec![1u8, m.state as u8];
        v1.extend_from_slice(&m.generation.to_be_bytes());
        v1.extend_from_slice(&m.cursor.to_be_bytes());
        v1.push(m.positions as u8);
        v1.push(m.stale_generations as u8);
        v1.extend_from_slice(&(m.analyzer.len() as u16).to_be_bytes());
        v1.extend_from_slice(m.analyzer.as_bytes());
        assert_eq!(stored.to_vec(), v1, "marker {key:?}");
    }
}

/// A store as a rhypedb from before GH #98 leaves it: both indexes in the
/// fixed layout, and its markers. The writes cover create, update (to new
/// text, to the empty string, to null), delete, and a NUL inside a term.
fn legacy_store(dir: &TempDir) {
    fulltext_test_layout::with(FulltextLayout::Fixed, || {
        let db = open(dir);
        let mut ids = Vec::new();
        for i in 0..60u64 {
            let title = format!("invoice {i} draft {} common w{}", i % 5, i % 13);
            ids.push(note(&db, &title, &format!("b{} common body", i % 4), &format!("t{i}")));
        }
        note(&db, "a nul\0inside term", "b0", "nul");
        for (k, id) in ids.iter().enumerate() {
            match k % 6 {
                0 => {
                    db.update("Note", *id, fields(&[("title", s(&format!("rewritten {k} common invoice")))]))
                        .unwrap();
                }
                1 => {
                    db.update("Note", *id, fields(&[("title", s(""))])).unwrap();
                }
                2 => {
                    db.update("Note", *id, fields(&[("title", Value::Null)])).unwrap();
                }
                3 => db.delete("Note", *id).unwrap(),
                _ => {}
            }
        }
        for (_, m) in markers(&db) {
            assert_eq!((m.layout, m.state, m.generation), (FulltextLayout::Fixed, BuildState::Built, 0));
        }
        for field in ["title", "body"] {
            assert_eq!(layout_rows(&db, field, FulltextLayout::Compact), (0, 0, 0));
        }
        assert_markers_are_pre_98_bytes(&db);
    });
}

#[test]
fn new_indexes_are_built_in_the_compact_layout() {
    let dir = TempDir::new().unwrap();
    let db = open(&dir);
    note(&db, "invoice draft", "b1", "a");
    for (_, m) in markers(&db) {
        assert_eq!((m.layout, m.generation, m.state), (FulltextLayout::CURRENT, 0, BuildState::Built));
    }
    assert_eq!(FulltextLayout::CURRENT, FulltextLayout::Compact);
    assert_eq!(layout_rows(&db, "title", FulltextLayout::Fixed), (0, 0, 0));
    let (postings, docs, _) = layout_rows(&db, "title", FulltextLayout::Compact);
    assert_eq!((postings, docs), (2, 1));
    assert_eq!(ids(&db, "title", "draft", 5).len(), 1);
}

#[test]
fn a_fixed_layout_store_is_rebuilt_compact_with_identical_results() {
    let dir = TempDir::new().unwrap();
    legacy_store(&dir);
    let (before, before_stats, before_rows) = {
        let db = open_no_build(&dir, SCHEMA);
        // Opening with this build already rebuilds the markers: generation
        // 1 in the compact layout, the fixed rows flagged stale, and every
        // search refusing with progress until the backfill ends.
        for (_, m) in markers(&db) {
            assert_eq!(
                (m.layout, m.generation, m.state, m.stale_generations),
                (FulltextLayout::Compact, 1, BuildState::Building, true)
            );
        }
        assert!(matches!(
            db.fulltext_search("Note", "title", "invoice", 10, None, None),
            Err(EngineError::FulltextIndexBuilding { .. })
        ));
        drop(db);
        // The legacy results, read by a database pinned to the old layout
        // (an exact stand-in for the old binary: same rows, same marker).
        fulltext_test_layout::with(FulltextLayout::Fixed, || {
            let dir2 = TempDir::new().unwrap();
            legacy_store(&dir2);
            let db = open(&dir2);
            let rows: Vec<_> = ["title", "body"].iter().map(|f| layout_rows(&db, f, FulltextLayout::Fixed)).collect();
            (all_results(&db), [stats(&db, "title"), stats(&db, "body")], rows)
        })
    };
    assert!(before.iter().all(|r| !r.is_empty()), "every query must hit something: {before:?}");

    let db = open(&dir);
    assert!(db.wait_for_fulltext_builds(BUILD_TIMEOUT));
    for (_, m) in markers(&db) {
        assert_eq!(
            (m.layout, m.generation, m.state, m.stale_generations),
            (FulltextLayout::Compact, 1, BuildState::Built, false)
        );
    }
    assert_eq!(all_results(&db), before, "query results changed across the migration");
    assert_eq!([stats(&db, "title"), stats(&db, "body")], before_stats);
    for (field, (fixed_postings, fixed_docs, fixed_bytes)) in ["title", "body"].iter().zip(before_rows) {
        // The old rows are gone, the new ones are the same index…
        assert_eq!(layout_rows(&db, field, FulltextLayout::Fixed), (0, 0, 0), "{field}");
        let (postings, docs, bytes) = layout_rows(&db, field, FulltextLayout::Compact);
        assert_eq!((postings, docs), (fixed_postings, fixed_docs), "{field}");
        // …in keys 25 bytes shorter: a 5-byte head instead of 25 (small
        // catalog ids and generation), and object ids below 248 in 1 byte
        // instead of 8.
        assert_eq!(bytes, fixed_bytes - 27 * postings, "{field}");
    }

    // Writes after the migration go to the compact keys and are found.
    let id = note(&db, "zebra crossing", "b9", "z");
    assert_eq!(ids(&db, "title", "zebra", 5), vec![id]);
    // A second open changes nothing.
    let after = all_results(&db);
    drop(db);
    let db = open(&dir);
    assert!(db.wait_for_fulltext_builds(BUILD_TIMEOUT));
    for (_, m) in markers(&db) {
        assert_eq!((m.generation, m.state, m.stale_generations), (1, BuildState::Built, false));
    }
    assert_eq!(all_results(&db), after);
}

/// The migration is stopped part-way (the last handle dropped while the
/// builder is inside a chunk), with writes landing between the stop and
/// the resume. The resumed migration ends in exactly a clean build.
#[test]
fn a_migration_stopped_part_way_resumes_to_a_clean_build() {
    let rows = sample_rows(1300); // three backfill chunks per field
    let restore = |db: &Database| {
        let batch: Vec<(u64, FieldMap)> = rows
            .iter()
            .map(|(id, title, tag)| {
                let mut f = fields(&[("body", s("b")), ("tag", s(tag)), ("n", Value::I64(1))]);
                if let Some(t) = title {
                    f.insert("title".into(), s(t));
                }
                (*id, f)
            })
            .collect();
        db.restore_objects("Note", batch, true).unwrap();
    };
    let dir = TempDir::new().unwrap();
    fulltext_test_layout::with(FulltextLayout::Fixed, || {
        let db = open(&dir);
        restore(&db);
        assert_markers_are_pre_98_bytes(&db);
    });

    // Park the builder in its second chunk, drop the last handle, release.
    let db = open_no_build(&dir, SCHEMA);
    let (parked_tx, parked_rx) = std::sync::mpsc::channel::<()>();
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let release_rx = parking_lot::Mutex::new(Some(release_rx));
    let mut chunks = 0;
    *db.fulltext_builder_test_hook() = Some(Box::new(move |_cursor: u64| {
        chunks += 1;
        if chunks == 2
            && let Some(rx) = release_rx.lock().take()
        {
            parked_tx.send(()).unwrap();
            rx.recv().unwrap();
        }
    }));
    db.spawn_fulltext_builder_for_test();
    parked_rx.recv_timeout(BUILD_TIMEOUT).expect("builder reached its second chunk");
    let dropper = std::thread::spawn(move || drop(db));
    std::thread::sleep(std::time::Duration::from_millis(50));
    release_tx.send(()).unwrap();
    dropper.join().unwrap();

    // Mid-migration: the marker is Building past cursor 0, both layouts hold
    // rows, and searches refuse. Writes still work (and index compactly).
    let db = open_no_build(&dir, SCHEMA);
    let title = markers(&db)
        .into_iter()
        .map(|(_, m)| m)
        .find(|m| m.positions)
        .expect("the title marker");
    assert_eq!((title.layout, title.generation, title.state), (FulltextLayout::Compact, 1, BuildState::Building));
    assert!(title.cursor > 0 && title.cursor < 1300, "stopped part-way, at {}", title.cursor);
    assert!(layout_rows(&db, "title", FulltextLayout::Fixed).0 > 0);
    assert!(layout_rows(&db, "title", FulltextLayout::Compact).0 > 0);
    assert!(matches!(
        db.fulltext_search("Note", "title", "invoice", 10, None, None),
        Err(EngineError::FulltextIndexBuilding { .. })
    ));
    db.update("Note", 3, fields(&[("title", s("edited mid migration"))])).unwrap();
    db.update("Note", 1200, fields(&[("title", s("edited past the cursor"))])).unwrap();
    db.delete("Note", 4).unwrap();
    db.delete("Note", 1201).unwrap();
    drop(db);

    let db = open(&dir);
    assert!(db.wait_for_fulltext_builds(BUILD_TIMEOUT));
    let mut expected: Vec<(u64, Option<String>, String)> = rows
        .iter()
        .filter(|(id, _, _)| *id != 4 && *id != 1201)
        .cloned()
        .collect();
    for (id, title, _) in expected.iter_mut() {
        match *id {
            3 => *title = Some("edited mid migration".into()),
            1200 => *title = Some("edited past the cursor".into()),
            _ => {}
        }
    }
    let expected: Vec<(u64, Option<&str>, &str)> =
        expected.iter().map(|(id, t, tag)| (*id, t.as_deref(), tag.as_str())).collect();
    let (_clean_dir, clean) = clean_build(SCHEMA, &expected);
    for field in ["title", "body"] {
        assert_eq!(layout_rows(&db, field, FulltextLayout::Fixed), (0, 0, 0), "{field}");
        assert_eq!(raw_rows(&db, field), raw_rows(&clean, field), "{field}");
        assert_eq!(stats(&db, field), stats(&clean, field), "{field}");
    }
    for (field, q) in [
        ("title", "invoice"),
        ("title", "\"draft 3\""),
        ("title", "edited"),
        ("title", "inv*"),
        ("body", "b"),
    ] {
        assert_eq!(scored(&db, field, q), scored(&clean, field, q), "{field}: {q}");
    }
}

/// A store whose compact-layout marker was lost while an older rhypedb owned
/// it (that release reads a lost or malformed marker as "none": a rebuild
/// from scratch at generation 0, in its own layout, with no sweep). The
/// compact rows it leaves miss every write it then made. When this build
/// reopens the store, it must not number its rebuild like those rows and
/// take them as already indexed: the new generation goes past them, and
/// they are swept. (A marker that is NOT lost takes the older release's
/// analyzer-change path instead; see `downgrade.rs`.)
#[test]
fn a_rebuild_never_inherits_compact_rows_it_did_not_write() {
    let dir = TempDir::new().unwrap();
    let db = open(&dir);
    let kept = note(&db, "alpha shared", "b", "k");
    let edited = note(&db, "beta shared", "b", "e");
    drop(db);
    // What the older binary leaves once the marker is lost: compact rows of
    // generation 0 (stale for `edited`), a fresh fixed-layout index of
    // generation 0, and its marker.
    fulltext_test_layout::with(FulltextLayout::Fixed, || {
        let db = open_no_build(&dir, SCHEMA);
        let mut txn = db.storage().begin_txn();
        for ((type_id, field_id), _) in markers(&db) {
            db.storage()
                .delete(&mut txn, &KeyBuilder::catalog_fulltext_marker(type_id, field_id))
                .unwrap();
        }
        db.storage().commit(&mut txn).unwrap();
        drop(db);
        let db = open(&dir);
        assert!(db.wait_for_fulltext_builds(BUILD_TIMEOUT));
        // The no-marker open flagged the compact rows stale and swept them;
        // its own layout held no rows, so it numbered its build 0.
        let m = markers(&db).into_iter().map(|(_, m)| m).find(|m| m.positions).unwrap();
        assert_eq!((m.layout, m.generation, m.stale_generations), (FulltextLayout::Fixed, 0, false));
        assert_eq!(layout_rows(&db, "title", FulltextLayout::Compact), (0, 0, 0));
        // Emulate the older binary's blind spot: compact rows of the ORIGINAL
        // text (the sweep above removed the real ones; an older binary never
        // would), then an edit of the object in the fixed layout only. They
        // sit at generation 1, exactly where a plain "marker generation + 1"
        // would put the next rebuild.
        let ff = db.fulltext_field("Note", "title").unwrap().clone();
        let stale = FulltextKeys::new(FulltextLayout::Compact, db.type_ids()["Note"], ff.field_id, 1);
        let doc = crate::fulltext::tokenize_for_index(&ff, "beta shared");
        let mut puts = Vec::new();
        let stale_field = crate::fulltext::FulltextField { keys: stale, ..ff.clone() };
        crate::fulltext::stage_doc_puts(&stale_field, edited, &doc, &mut puts);
        let mut txn = db.storage().begin_txn();
        db.storage().put_batch(&mut txn, &puts).unwrap();
        db.storage().commit(&mut txn).unwrap();
        db.update("Note", edited, fields(&[("title", s("gamma"))])).unwrap();
        assert_markers_are_pre_98_bytes(&db);
    });

    let db = open(&dir);
    assert!(db.wait_for_fulltext_builds(BUILD_TIMEOUT));
    let m = markers(&db).into_iter().map(|(_, m)| m).find(|m| m.positions).unwrap();
    // Generation 1 holds the planted stale rows, so the rebuild takes 2.
    assert_eq!((m.layout, m.generation, m.stale_generations), (FulltextLayout::Compact, 2, false));
    assert_eq!(ids(&db, "title", "gamma", 5), vec![edited]);
    assert_eq!(ids(&db, "title", "beta", 5), Vec::<u64>::new(), "a stale compact row was inherited");
    assert_eq!(ids(&db, "title", "shared", 5), vec![kept]);
    assert_eq!(raw_rows(&db, "title"), (3, 2));
}

/// A rebuild needs a generation past the marker's; one at `u32::MAX`
/// (only a corrupt marker can hold it) leaves none. Reusing a number could
/// serve an older index's rows, so the open fails and says which index.
#[test]
fn a_rebuild_with_no_generation_left_fails_the_open() {
    let dir = TempDir::new().unwrap();
    let db = open(&dir);
    note(&db, "alpha", "b", "a");
    let mut txn = db.storage().begin_txn();
    for ((type_id, field_id), m) in markers(&db) {
        let worn = BuildMarker { generation: u32::MAX, layout: FulltextLayout::Fixed, ..m };
        db.storage()
            .put(&mut txn, &KeyBuilder::catalog_fulltext_marker(type_id, field_id), worn.encode())
            .unwrap();
    }
    db.storage().commit(&mut txn).unwrap();
    drop(db);
    let err = Database::open(parse_schema(SCHEMA).unwrap(), dir.path()).err().expect("the open fails");
    assert!(
        matches!(&err, EngineError::FulltextIndexCorrupt { type_name, detail, .. }
            if type_name == "Note" && detail.contains("no generation")),
        "{err:?}"
    );
}
