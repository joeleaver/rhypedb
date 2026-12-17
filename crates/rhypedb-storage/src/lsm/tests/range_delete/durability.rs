//! WAL replay, flushes that fail, compaction, copies, and the mark that keeps
//! older releases out.

use super::*;
use crate::lsm::pause::FailPoint;
use crate::sst::{SstReader, SstWriter};
use crate::wal::{RecordType, Wal, WalRecord};

/// A copy of the directory of a tree still open: what a crash at this moment
/// would leave.
fn crash_copy(tree: &LsmTree) -> tempfile::TempDir {
    let dir = &tree.config.data_dir;
    let copy = tempfile::tempdir().unwrap();
    std::fs::create_dir(copy.path().join("sst")).unwrap();
    for sub in ["", "sst"] {
        for entry in std::fs::read_dir(dir.join(sub)).unwrap() {
            let entry = entry.unwrap();
            // Windows lets only the handle that holds the lock read LOCK.
            if entry.file_type().unwrap().is_file() && entry.file_name() != "LOCK" {
                std::fs::copy(entry.path(), copy.path().join(sub).join(entry.file_name())).unwrap();
            }
        }
    }
    let stamp = tree.dir_guard.as_ref().unwrap().stamp();
    std::fs::write(copy.path().join("LOCK"), stamp).unwrap();
    copy
}

/// Whether a file here has a version (the 4 bytes after its magic) that releases
/// without range deletes refuse: they know versions up to 8.
fn refuses_older_releases(dir: &Path) -> bool {
    sst_files(dir).iter().any(|path| {
        let file = std::fs::read(path).unwrap();
        u32::from_be_bytes(file[4..8].try_into().unwrap()) > 8
    })
}

#[test]
fn a_store_that_never_deletes_a_range_stays_readable_by_older_releases() {
    let dir = tempfile::tempdir().unwrap();
    let tree = open(dir.path());
    for round in 0..3 {
        put_kv(&tree, b"a", format!("{round}").as_bytes());
        del_k(&tree, b"b");
        tree.flush().unwrap();
    }
    assert_eq!(tree.sst_count(), 3);
    tree.compact().unwrap();
    put_kv(&tree, b"c", b"1");
    drop(tree);
    let tree = open(dir.path());
    tree.flush().unwrap();
    assert!(!refuses_older_releases(dir.path()));
    assert!(!tree.range_deletes_marked());
    let replayed = Wal::replay(dir.path().join("wal.log")).unwrap();
    assert!(replayed.iter().all(|r| r.record_type != RecordType::RangeDelete));
}

/// At every moment a range delete is in the WAL, or ever was in the store, an
/// SST that older releases refuse is there too.
#[test]
fn a_store_that_deleted_a_range_is_marked_for_good() {
    let dir = tempfile::tempdir().unwrap();
    let tree = open(dir.path());
    put_kv(&tree, b"k", b"v");
    assert!(sst_files(dir.path()).is_empty());
    del_range(&tree, b"a", b"z");

    // A crash now leaves the range delete in the WAL alone.
    let crashed = crash_copy(&tree);
    let replayed = Wal::replay(crashed.path().join("wal.log")).unwrap();
    assert!(replayed.iter().any(|r| r.record_type == RecordType::RangeDelete));
    assert!(refuses_older_releases(crashed.path()));
    let reopened = open(crashed.path());
    assert!(reopened.range_deletes_marked());
    assert!(rows(&reopened, b"").is_empty());

    // One mark is enough.
    del_range(&tree, b"a", b"z");
    assert_eq!(sst_files(dir.path()).len(), 1);

    tree.flush().unwrap();
    assert!(refuses_older_releases(dir.path()));
    tree.compact().unwrap();
    assert_eq!((sst_entries(&tree), sst_tombstones(&tree)), (0, 0));
    assert!(refuses_older_releases(dir.path()), "compaction dropped the mark");

    // New rows merged with the mark alone keep it, and so does a copy.
    for _ in 0..2 {
        put_kv(&tree, b"k", b"v");
        tree.flush().unwrap();
        tree.compact().unwrap();
        assert!(refuses_older_releases(dir.path()));
    }
    let copy = tempfile::tempdir().unwrap();
    tree.snapshot_to(copy.path()).unwrap();
    assert!(refuses_older_releases(copy.path()));
    assert_eq!(rows(&open(copy.path()), b""), pairs(&[("k", "v")]));
}

#[test]
fn a_copy_taken_with_the_range_delete_in_any_place_has_it() {
    let dir = tempfile::tempdir().unwrap();
    let tree = open(dir.path());
    put_kv(&tree, b"a", b"1");
    put_kv(&tree, b"k", b"1");
    tree.flush().unwrap();
    del_range(&tree, b"k", b"l");
    let check = |stage| {
        let copy = tempfile::tempdir().unwrap();
        tree.snapshot_to(copy.path()).unwrap();
        assert!(refuses_older_releases(copy.path()), "{stage}");
        let copied = open(copy.path());
        assert_eq!(rows(&copied, b""), pairs(&[("a", "1")]), "{stage}");
    };
    check("in the WAL");
    tree.flush().unwrap();
    check("in an SST");
    tree.compact().unwrap();
    check("compacted");
}

/// A memtable and an SST with nothing but a range tombstone are not "empty".
#[test]
fn a_range_tombstone_alone_is_flushed_and_kept() {
    let dir = tempfile::tempdir().unwrap();
    let tree = open(dir.path());
    put_kv(&tree, b"k", b"v");
    tree.flush().unwrap();
    let version = del_range(&tree, b"a", b"z");
    assert!(!tree.levels().active.is_empty());
    assert_eq!(tree.levels().active.iter().count(), 0);
    tree.flush().unwrap();
    assert!(tree.levels().active.is_empty());
    assert_eq!(sst_tombstones(&tree), 1);
    assert!(rows(&tree, b"").is_empty());

    // Its version counts, or the next commit would take it again.
    drop(tree);
    let tree = open(dir.path());
    assert_eq!(tree.read_snapshot().version(), version);
    assert!(rows(&tree, b"").is_empty());
    put_kv(&tree, b"k", b"new");
    assert_eq!(tree.read_snapshot().version(), version + 1);
    assert_eq!(rows(&tree, b""), pairs(&[("k", "new")]));
}

#[test]
fn the_version_of_a_dropped_tombstone_is_never_issued_again() {
    let dir = tempfile::tempdir().unwrap();
    let tree = open(dir.path());
    put_kv(&tree, b"k", b"v");
    let version = del_range(&tree, b"a", b"z");
    tree.flush().unwrap();
    tree.compact().unwrap();
    assert_eq!((sst_entries(&tree), sst_tombstones(&tree)), (0, 0));
    drop(tree);
    assert_eq!(open(dir.path()).read_snapshot().version(), version);
}

#[test]
fn a_failed_flush_keeps_the_range_delete_and_its_retry_writes_it() {
    for point in [FailPoint::WriteSst, FailPoint::ResetWal, FailPoint::InstallWal] {
        let dir = tempfile::tempdir().unwrap();
        let tree = open(dir.path());
        put_kv(&tree, b"a", b"1");
        put_kv(&tree, b"k", b"1");
        tree.flush().unwrap();
        del_range(&tree, b"k", b"l");
        tree.set_fail_hook(Some(Arc::new(move |at| match at == point {
            true => Err(std::io::Error::other("disk full").into()),
            false => Ok(()),
        })));
        assert!(tree.flush().is_err(), "{point:?}");
        tree.set_fail_hook(None);

        let want = pairs(&[("a", "1")]);
        assert_eq!(rows(&tree, b""), want, "{point:?}");
        assert_eq!(rows(&open(crash_copy(&tree).path()), b""), want, "{point:?}");
        // The next commit finishes the flush first, and lands after it.
        put_kv(&tree, b"k", b"2");
        let want = pairs(&[("a", "1"), ("k", "2")]);
        at_every_stage(dir.path(), tree, |tree, stage| {
            assert_eq!(rows(tree, b""), want, "{point:?} {stage}");
        });
    }
}

/// If the store can't be marked, the range delete's commit fails and leaves
/// nothing: no mark, no file, no WAL record. The next one marks the store.
#[test]
fn a_range_delete_fails_whole_if_the_store_cannot_be_marked() {
    for while_publishing in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let tree = open(dir.path());
        put_kv(&tree, b"a", b"1");
        put_kv(&tree, b"k", b"1");
        tree.flush().unwrap();
        let wal = std::fs::read(dir.path().join("wal.log")).unwrap();
        // A directory in the place of the file the manifest is written to.
        let blocked = dir.path().join("sst").join("MANIFEST.tmp");
        if while_publishing {
            std::fs::create_dir(&blocked).unwrap();
        } else {
            tree.set_fail_hook(Some(Arc::new(|at| match at {
                FailPoint::WriteRangeMark => Err(std::io::Error::other("disk full").into()),
                _ => Ok(()),
            })));
        }
        let mut txn = tree.begin_txn();
        tree.delete_range(&mut txn, b"k", b"l").unwrap();
        assert!(matches!(tree.commit(&mut txn), Err(Error::Io(_))));
        assert!(!tree.range_deletes_marked());
        assert_eq!(std::fs::read(dir.path().join("wal.log")).unwrap(), wal);
        let before = pairs(&[("a", "1"), ("k", "1")]);
        assert_eq!(rows(&tree, b""), before);

        // Reopened there, it is a store that never deleted a range.
        let copy = crash_copy(&tree);
        let reopened = open(copy.path());
        assert_eq!(rows(&reopened, b""), before);
        drop(reopened);
        assert!(!refuses_older_releases(copy.path()));

        if while_publishing {
            std::fs::remove_dir(&blocked).unwrap();
        }
        tree.set_fail_hook(None);
        del_range(&tree, b"k", b"l");
        assert!(refuses_older_releases(crash_copy(&tree).path()));
        at_every_stage(dir.path(), tree, |tree, stage| {
            assert_eq!(rows(tree, b""), pairs(&[("a", "1")]), "{stage}");
        });
    }
}

/// A range delete still in a frozen memtable hides rows of older sources, and
/// not newer ones.
#[test]
fn a_frozen_memtable_holds_its_range_deletes() {
    let dir = tempfile::tempdir().unwrap();
    let tree = open(dir.path());
    put_kv(&tree, b"k1", b"old");
    put_kv(&tree, b"k2", b"old");
    del_range(&tree, b"k", b"l");
    tree.set_fail_hook(Some(Arc::new(|at| match at {
        FailPoint::WriteSst => Err(std::io::Error::other("disk full").into()),
        _ => Ok(()),
    })));
    assert!(tree.flush().is_err());
    assert_eq!(tree.levels().immutables.len(), 1);
    assert!(rows(&tree, b"").is_empty());
    tree.set_fail_hook(None);
    put_kv(&tree, b"k2", b"new");
    assert_eq!(rows(&tree, b""), pairs(&[("k2", "new")]));
}

/// A power failure can leave an SST whose rows the WAL still holds in part. The
/// replayed older put then sits in a source newer than the tombstone hiding it.
#[test]
fn compaction_keeps_a_tombstone_that_a_newer_source_still_needs() {
    let dir = tempfile::tempdir().unwrap();
    let tree = open(dir.path());
    put_kv(&tree, b"k", b"deleted");
    let wal = std::fs::read(dir.path().join("wal.log")).unwrap();
    del_range(&tree, b"a", b"z");
    tree.flush().unwrap();
    drop(tree);
    std::fs::write(dir.path().join("wal.log"), wal).unwrap();

    let tree = open(dir.path());
    assert_eq!(tree.levels().active.len(), 1);
    assert!(rows(&tree, b"").is_empty());
    tree.compact().unwrap();
    assert!(rows(&tree, b"").is_empty(), "the old put came back");
    assert_eq!(sst_tombstones(&tree), 1);
    // With the put flushed the tombstone meets it, and both go.
    tree.flush().unwrap();
    tree.compact().unwrap();
    assert!(rows(&tree, b"").is_empty());
    assert_eq!((sst_entries(&tree), sst_tombstones(&tree)), (0, 0));
}

#[test]
fn a_partial_compaction_keeps_the_tombstone_for_what_is_older() {
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(LsmConfig {
        compact_trigger_ssts: 2,
        block_compression: SstCompression::None,
        ..manual_config(dir.path())
    })
    .unwrap();
    // One big old file the range does not reach, and one it does only in a
    // corner: the tombstone's weight stays far below theirs.
    for id in 0..400 {
        put_kv(&tree, format!("z{id:04}").as_bytes(), &[7; 500]);
    }
    put_kv(&tree, b"k1", b"old");
    tree.flush().unwrap();
    put_kv(&tree, b"k2", b"old");
    tree.flush().unwrap();
    del_range(&tree, b"k", b"l");
    tree.flush().unwrap();
    tree.compact_tiered().unwrap();
    assert_eq!(tree.sst_count(), 2, "the big file stayed out of the merge");
    assert_eq!(sst_entries(&tree), 401, "`k2` was dropped and `k1` is untouched");
    assert_eq!(sst_tombstones(&tree), 1);
    assert!(rows(&tree, b"k").is_empty());
    drop(tree);
    let tree = open(dir.path());
    assert!(rows(&tree, b"k").is_empty());
    tree.compact().unwrap();
    assert_eq!((sst_entries(&tree), sst_tombstones(&tree)), (400, 0));
}

/// Tiering counts a tombstone for what it covers, so deleting most of the store
/// gives the space back without waiting for as much new data.
#[test]
fn a_tombstone_over_much_data_is_soon_merged_with_it() {
    let dir = tempfile::tempdir().unwrap();
    let config = LsmConfig { compact_trigger_ssts: 2, ..manual_config(dir.path()) };
    let tree = LsmTree::open(config).unwrap();
    for id in 0..400 {
        put_kv(&tree, format!("k{id:04}").as_bytes(), &[id as u8; 500]);
    }
    tree.flush().unwrap();
    del_range(&tree, b"k", b"l");
    tree.flush().unwrap();
    tree.compact_tiered().unwrap();
    assert_eq!((sst_entries(&tree), sst_tombstones(&tree)), (0, 0));
}

#[test]
fn compacting_one_file_drops_the_rows_its_own_tombstone_hides() {
    let dir = tempfile::tempdir().unwrap();
    let tree = open(dir.path());
    // Marked at once, so that the flush below adds to one file only.
    put_kv(&tree, b"k", b"v");
    del_range(&tree, b"a", b"z");
    tree.flush().unwrap();
    tree.compact().unwrap();
    assert_eq!(tree.sst_count(), 1);
    assert_eq!((sst_entries(&tree), sst_tombstones(&tree)), (0, 0));
}

/// A merge with range deletes meets a damaged key too short to hold a version.
#[test]
fn a_merge_does_not_panic_on_a_key_too_short_for_a_version() {
    let tree = LsmTree::open_in_memory(manual_config(Path::new(""))).unwrap();
    put_kv(&tree, b"a", b"1");
    del_range(&tree, b"k", b"l");
    tree.flush().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("damaged.sst");
    let mut writer = SstWriter::new(&path).unwrap();
    writer.add(b"k", &Some(Bytes::from("v"))).unwrap();
    writer.finish().unwrap();
    let damaged = Arc::new(SstReader::open(&path).unwrap());
    tree.publish_levels(|levels| levels.with_sst(Arc::clone(&damaged)));

    match tree.compact() {
        Ok(_) | Err(Error::SstCorrupted(_)) => {}
        Err(e) => panic!("{e}"),
    }
    assert_eq!(rows(&tree, b"a"), pairs(&[("a", "1")]));
}

#[test]
fn an_in_memory_tree_deletes_ranges_and_frees_them() {
    let tree = LsmTree::open_in_memory(manual_config(Path::new(""))).unwrap();
    put_kv(&tree, b"a", b"1");
    put_kv(&tree, b"k", b"1");
    tree.flush().unwrap();
    del_range(&tree, b"k", b"l");
    assert_eq!(rows(&tree, b""), pairs(&[("a", "1")]));
    tree.flush().unwrap();
    assert_eq!(rows(&tree, b""), pairs(&[("a", "1")]));
    tree.compact().unwrap();
    assert_eq!(rows(&tree, b""), pairs(&[("a", "1")]));
    assert_eq!((sst_entries(&tree), sst_tombstones(&tree)), (1, 0));
    // No release will ever open it, so it carries no mark.
    del_range(&tree, b"a", b"b");
    tree.flush().unwrap();
    tree.compact().unwrap();
    assert_eq!(tree.sst_count(), 0);
}

/// A record or a format from a newer release is refused, with the file left as
/// it is. Taken for a torn tail it would be cut off, and every commit after it.
#[test]
fn a_wal_from_a_newer_release_is_refused_and_left_alone() {
    let dir = tempfile::tempdir().unwrap();
    let tree = open(dir.path());
    put_kv(&tree, b"k", b"v");
    drop(tree);
    let path = dir.path().join("wal.log");
    let good = std::fs::read(&path).unwrap();

    let record = WalRecord {
        record_type: RecordType::Put,
        key: Bytes::from("k"),
        value: Bytes::from("w"),
        version: 2,
    };
    let mut unknown = Vec::new();
    record.encode_into(&mut unknown);
    const TYPE_AT: usize = 4 + 8; // After the checksum and the version.
    assert_eq!(unknown[TYPE_AT], RecordType::Put as u8);
    unknown[TYPE_AT] = 99;
    let crc = crc32fast::hash(&unknown[4..]);
    unknown[..4].copy_from_slice(&crc.to_be_bytes());
    let mut newer_format = good.clone();
    newer_format[7] = 2;

    for bytes in [[&good[..], &unknown].concat(), newer_format] {
        std::fs::write(&path, &bytes).unwrap();
        let opened = LsmTree::open(manual_config(dir.path()));
        assert!(matches!(opened, Err(Error::UnsupportedWal(_))));
        assert_eq!(std::fs::read(&path).unwrap(), bytes);
    }
    // The same record with a bad checksum is a torn tail, as before.
    unknown[0] ^= 1;
    std::fs::write(&path, [&good[..], &unknown].concat()).unwrap();
    assert_eq!(rows(&open(dir.path()), b""), pairs(&[("k", "v")]));
}

/// A range delete is replayed with its transaction or not at all.
#[test]
fn a_torn_commit_loses_its_range_delete_too() {
    let dir = tempfile::tempdir().unwrap();
    let tree = open(dir.path());
    put_kv(&tree, b"k", b"v");
    let path = dir.path().join("wal.log");
    let mut txn = tree.begin_txn();
    tree.delete_range(&mut txn, b"k", b"l").unwrap();
    put(&tree, &mut txn, b"moved", b"v");
    tree.commit(&mut txn).unwrap();
    drop(tree);
    let len = std::fs::metadata(&path).unwrap().len();
    std::fs::OpenOptions::new().write(true).open(&path).unwrap().set_len(len - 1).unwrap();
    assert_eq!(rows(&open(dir.path()), b""), pairs(&[("k", "v")]));
}
