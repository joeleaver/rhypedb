//! Basic reads and writes, and recovery across a reopen (WAL replay, SST discovery, version counter).

use super::*;

// Upgrade path: a pre-framing (legacy, un-magic'd) WAL is recovered with old
// per-record semantics AND converted to a framed (magic'd) WAL on open, so
// subsequent framed appends are never mixed into an un-magic'd file.
#[test]
fn legacy_wal_converted_to_framed_on_open() {
    let dir = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(dir.path().join("sst")).unwrap();
    let wal_path = dir.path().join("wal.log");

    // Hand-build a legacy WAL: raw un-framed records, NO magic header.
    let mut raw = Vec::new();
    for i in 0..3u64 {
        crate::wal::WalRecord {
            record_type: RecordType::Put,
            key: Bytes::from(format!("lk{i}")),
            value: Bytes::from_static(b"v"),
            version: i + 1,
        }
        .encode_into(&mut raw);
    }
    std::fs::write(&wal_path, &raw).unwrap();
    assert!(crate::wal::Wal::file_is_legacy(&wal_path).unwrap());

    let cfg = LsmConfig {
        data_dir: dir.path().to_path_buf(),
        memtable_flush_size: 1 << 20,
        compact_trigger_ssts: usize::MAX,
        zone_extractor: None,
        sync_on_commit: true,
        background_compaction: false,
        block_compression: SstCompression::Lz4,
    };
    let tree = LsmTree::open(cfg).unwrap();
    // Legacy records recovered.
    let snap = tree.read_snapshot();
    for i in 0..3u64 {
        assert!(
            tree.get_at(snap, format!("lk{i}").as_bytes())
                .unwrap()
                .is_some(),
            "legacy record lk{i} lost on upgrade open"
        );
    }
    // WAL converted to framed (magic now present, no longer legacy).
    assert!(
        !crate::wal::Wal::file_is_legacy(&wal_path).unwrap(),
        "legacy WAL was not converted to framed on open"
    );

    // A subsequent committed write + reopen still works on the framed WAL.
    let mut txn = tree.begin_txn();
    tree.put(&mut txn, b"lk_new", Bytes::from_static(b"v"))
        .unwrap();
    tree.commit(&mut txn).unwrap();
    drop(tree);
    let reopened = LsmTree::open(LsmConfig {
        data_dir: dir.path().to_path_buf(),
        memtable_flush_size: 1 << 20,
        compact_trigger_ssts: usize::MAX,
        zone_extractor: None,
        sync_on_commit: true,
        background_compaction: false,
        block_compression: SstCompression::Lz4,
    })
    .unwrap();
    let snap = reopened.read_snapshot();
    assert!(reopened.get_at(snap, b"lk0").unwrap().is_some());
    assert!(reopened.get_at(snap, b"lk_new").unwrap().is_some());
}

// Recovery must order SSTs by the versions they hold, NOT by file id. A
// concurrent flush during compaction can leave OLD data in a higher-id file
// and NEW data in a lower-id file (the merged output gets a fresh high id but
// holds pre-snapshot data). A file-id sort would then shadow the new value
// with the old one across a restart. This reproduces that exact on-disk
// state directly and asserts the newest version still wins.
#[test]
fn recovery_orders_ssts_by_version_not_file_id() {
    let dir = tempfile::tempdir().unwrap();
    let sst_dir = dir.path().join("sst");
    std::fs::create_dir_all(&sst_dir).unwrap();

    let key: &[u8] = b"v:\x00\x00\x00\x00\x00\x00\x00\x01";
    let write_sst = |id: u64, version: u64, value: &str| {
        let path = sst_dir.join(format!("{id:08}.sst"));
        let mut w = SstWriter::new(&path).unwrap();
        // Internal key = user_key || !version (big-endian), matching the
        // engine's inverted-version encoding (newer versions sort first).
        let mut ik = key.to_vec();
        ik.extend_from_slice(&(!version).to_be_bytes());
        let mv = Some(Bytes::copy_from_slice(value.as_bytes()));
        w.add(&ik, &mv).unwrap();
        w.finish().unwrap();
    };

    // NEWER value (v=200) in the LOWER file id; OLDER value (v=100) in the
    // HIGHER file id — the post-inversion state.
    write_sst(3, 200, "new");
    write_sst(5, 100, "old");

    let tree = LsmTree::open(LsmConfig {
        data_dir: dir.path().to_path_buf(),
        memtable_flush_size: 64 * 1024,
        compact_trigger_ssts: usize::MAX,
        zone_extractor: None,
        sync_on_commit: false,
        background_compaction: false,
        block_compression: SstCompression::Lz4,
    })
    .unwrap();

    let snap = tree.read_snapshot();
    let new = Some(Bytes::copy_from_slice(b"new"));
    assert_eq!(
        tree.get_at(snap, key).unwrap(),
        new,
        "point read must resolve the newest version regardless of file id"
    );
    assert_eq!(
        tree.multi_get_at(snap, &[key]).unwrap(),
        vec![new.clone()],
        "batch read must too"
    );
    let scanned = tree.scan_prefix_at(snap, b"v:").unwrap();
    assert_eq!(scanned.len(), 1);
    assert_eq!(
        scanned[0].1,
        Bytes::copy_from_slice(b"new"),
        "scan must too"
    );
}

#[test]
fn basic_put_get() {
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();

    let mut txn = tree.begin_txn();
    tree.put(&mut txn, b"hello", Bytes::from("world")).unwrap();
    tree.commit(&mut txn).unwrap();

    let txn2 = tree.begin_txn();
    let val = tree.get(&txn2, b"hello").unwrap();
    assert_eq!(val, Some(Bytes::from("world")));
}

#[test]
fn delete_makes_key_invisible() {
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();

    let mut txn = tree.begin_txn();
    tree.put(&mut txn, b"key", Bytes::from("value")).unwrap();
    tree.commit(&mut txn).unwrap();

    let mut txn2 = tree.begin_txn();
    tree.delete(&mut txn2, b"key").unwrap();
    tree.commit(&mut txn2).unwrap();

    let txn3 = tree.begin_txn();
    assert_eq!(tree.get(&txn3, b"key").unwrap(), None);
}

#[test]
fn flush_persists_to_sst() {
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();

    let mut txn = tree.begin_txn();
    tree.put(&mut txn, b"persisted", Bytes::from("data"))
        .unwrap();
    tree.commit(&mut txn).unwrap();

    tree.flush().unwrap();

    // Verify SST was created.
    let sst_dir = dir.path().join("sst");
    let sst_count = std::fs::read_dir(&sst_dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .count();
    assert!(sst_count > 0);

    // Should still be readable.
    let txn2 = tree.begin_txn();
    assert_eq!(
        tree.get(&txn2, b"persisted").unwrap(),
        Some(Bytes::from("data"))
    );
}

#[test]
fn write_conflict_detected() {
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();

    let mut txn1 = tree.begin_txn();
    let mut txn2 = tree.begin_txn();

    tree.put(&mut txn1, b"contested", Bytes::from("v1"))
        .unwrap();
    tree.put(&mut txn2, b"contested", Bytes::from("v2"))
        .unwrap();

    tree.commit(&mut txn1).unwrap();
    let result = tree.commit(&mut txn2);
    assert!(matches!(result, Err(Error::WriteConflict)));
    tree.abort(&mut txn2);
}

#[test]
fn many_writes_trigger_flush() {
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();

    // Write enough data to exceed the 1KB memtable threshold.
    for i in 0..100u64 {
        let mut txn = tree.begin_txn();
        let key = format!("key-{i:04}");
        let value = format!("value-{i:04}-padding-to-make-this-bigger");
        tree.put(&mut txn, key.as_bytes(), Bytes::from(value))
            .unwrap();
        tree.commit(&mut txn).unwrap();
    }

    // Should have flushed at least once.
    let sst_dir = dir.path().join("sst");
    let sst_count = std::fs::read_dir(&sst_dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .count();
    assert!(sst_count > 0);

    // All keys should still be readable.
    let txn = tree.begin_txn();
    for i in 0..100u64 {
        let key = format!("key-{i:04}");
        let val = tree.get(&txn, key.as_bytes()).unwrap();
        assert!(val.is_some(), "key {key} missing after flush");
    }
}

#[test]
fn recovery_from_wal_after_reopen() {
    let dir = tempfile::tempdir().unwrap();

    // Write data, don't flush (stays in WAL only).
    {
        let tree = LsmTree::open(test_config(dir.path())).unwrap();
        let mut txn = tree.begin_txn();
        tree.put(&mut txn, b"wal-key", Bytes::from("wal-value"))
            .unwrap();
        tree.commit(&mut txn).unwrap();
    }
    // Tree dropped — simulates process exit.

    // Reopen — should recover from WAL.
    {
        let tree = LsmTree::open(test_config(dir.path())).unwrap();
        let txn = tree.begin_txn();
        let val = tree.get(&txn, b"wal-key").unwrap();
        assert_eq!(val, Some(Bytes::from("wal-value")));
    }
}

#[test]
fn recovery_from_sst_after_reopen() {
    let dir = tempfile::tempdir().unwrap();

    // Write and flush (data in SST).
    {
        let tree = LsmTree::open(test_config(dir.path())).unwrap();
        let mut txn = tree.begin_txn();
        tree.put(&mut txn, b"sst-key", Bytes::from("sst-value"))
            .unwrap();
        tree.commit(&mut txn).unwrap();
        tree.flush().unwrap();
    }

    // Reopen — should find data in SST.
    {
        let tree = LsmTree::open(test_config(dir.path())).unwrap();
        let txn = tree.begin_txn();
        let val = tree.get(&txn, b"sst-key").unwrap();
        assert_eq!(val, Some(Bytes::from("sst-value")));
    }
}

#[test]
fn version_counter_survives_reopen() {
    let dir = tempfile::tempdir().unwrap();

    let version_after_writes;
    {
        let tree = LsmTree::open(test_config(dir.path())).unwrap();
        for i in 0..10u64 {
            let mut txn = tree.begin_txn();
            tree.put(&mut txn, format!("k{i}").as_bytes(), Bytes::from("v"))
                .unwrap();
            tree.commit(&mut txn).unwrap();
        }
        version_after_writes = tree.txn_manager().current_version();
    }

    // Reopen — version counter should resume, not reset.
    {
        let tree = LsmTree::open(test_config(dir.path())).unwrap();
        let recovered_version = tree.txn_manager().current_version();
        assert!(
            recovered_version >= version_after_writes,
            "version counter went backwards: {recovered_version} < {version_after_writes}"
        );

        // New writes should get higher versions.
        let mut txn = tree.begin_txn();
        tree.put(&mut txn, b"new-key", Bytes::from("new-val"))
            .unwrap();
        let new_version = tree.commit(&mut txn).unwrap();
        assert!(
            new_version > version_after_writes,
            "new version {new_version} should be > {version_after_writes}"
        );
    }
}

#[test]
fn wal_truncated_after_flush() {
    let dir = tempfile::tempdir().unwrap();
    let wal_path = dir.path().join("wal.log");

    {
        let tree = LsmTree::open(test_config(dir.path())).unwrap();
        let mut txn = tree.begin_txn();
        tree.put(&mut txn, b"before-flush", Bytes::from("val"))
            .unwrap();
        tree.commit(&mut txn).unwrap();

        // WAL should have records before flush.
        let records_before = Wal::replay(&wal_path).unwrap();
        assert!(!records_before.is_empty());

        tree.flush().unwrap();

        // WAL should be empty after flush.
        let records_after = Wal::replay(&wal_path).unwrap();
        assert!(
            records_after.is_empty(),
            "WAL should be empty after flush, has {} records",
            records_after.len()
        );
    }
}

#[test]
fn new_writes_after_reopen_dont_conflict() {
    let dir = tempfile::tempdir().unwrap();

    {
        let tree = LsmTree::open(test_config(dir.path())).unwrap();
        let mut txn = tree.begin_txn();
        tree.put(&mut txn, b"key", Bytes::from("v1")).unwrap();
        tree.commit(&mut txn).unwrap();
    }

    // Reopen and overwrite the same key — should succeed, not conflict.
    {
        let tree = LsmTree::open(test_config(dir.path())).unwrap();
        let mut txn = tree.begin_txn();
        tree.put(&mut txn, b"key", Bytes::from("v2")).unwrap();
        tree.commit(&mut txn).unwrap();

        let txn2 = tree.begin_txn();
        assert_eq!(tree.get(&txn2, b"key").unwrap(), Some(Bytes::from("v2")));
    }
}

#[test]
fn read_snapshot_sees_committed_writes() {
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();

    let mut txn = tree.begin_txn();
    tree.put(&mut txn, b"key", Bytes::from("value")).unwrap();
    tree.commit(&mut txn).unwrap();

    let snapshot = tree.read_snapshot();
    assert_eq!(
        tree.get_at(snapshot, b"key").unwrap(),
        Some(Bytes::from("value"))
    );
}

#[test]
fn read_snapshot_scan_prefix_works() {
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();

    let mut txn = tree.begin_txn();
    tree.put(&mut txn, b"a:1", Bytes::from("one")).unwrap();
    tree.put(&mut txn, b"a:2", Bytes::from("two")).unwrap();
    tree.put(&mut txn, b"b:1", Bytes::from("other")).unwrap();
    tree.commit(&mut txn).unwrap();

    let snapshot = tree.read_snapshot();
    let results = tree.scan_prefix_at(snapshot, b"a:").unwrap();
    assert_eq!(results.len(), 2);
}

#[test]
fn count_prefix_at_counts_live_keys_only() {
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();

    let mut txn = tree.begin_txn();
    tree.put(&mut txn, b"a:1", Bytes::from("one")).unwrap();
    tree.put(&mut txn, b"a:2", Bytes::from("two")).unwrap();
    tree.put(&mut txn, b"a:3", Bytes::from("three")).unwrap();
    tree.put(&mut txn, b"b:1", Bytes::from("other")).unwrap();
    tree.commit(&mut txn).unwrap();

    let snap = tree.read_snapshot();
    assert_eq!(
        tree.count_prefix_at(snap, b"a:").unwrap(),
        3,
        "3 live under a:"
    );
    assert_eq!(
        tree.count_prefix_at(snap, b"b:").unwrap(),
        1,
        "prefix isolates b:"
    );
    assert_eq!(tree.count_prefix_at(snap, b"z:").unwrap(), 0, "no match");

    // A tombstone is not counted; the count tracks the delete's snapshot,
    // matching scan_prefix_at's live-only semantics.
    let mut txn = tree.begin_txn();
    tree.delete(&mut txn, b"a:2").unwrap();
    tree.commit(&mut txn).unwrap();
    let snap2 = tree.read_snapshot();
    assert_eq!(
        tree.count_prefix_at(snap2, b"a:").unwrap(),
        2,
        "deleted key not counted"
    );
    // The old snapshot still sees the pre-delete count (MVCC).
    assert_eq!(
        tree.count_prefix_at(snap, b"a:").unwrap(),
        3,
        "pre-delete snapshot unchanged"
    );
}

#[test]
fn read_snapshot_does_not_register_in_active_set() {
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();
    let before = tree.txn_manager().min_active_snapshot();

    let _snapshot = tree.read_snapshot();
    let _snapshot2 = tree.read_snapshot();
    let _snapshot3 = tree.read_snapshot();

    // Read snapshots should NOT show up in active_snapshots.
    // min_active_snapshot is u64::MAX when nothing is registered.
    let after = tree.txn_manager().min_active_snapshot();
    assert_eq!(before, after);
}
