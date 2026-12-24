//! Range deletes while a snapshot is held (GH #146): tiering must not rewrite
//! the data a tombstone covers while a reader can still see it, and must give
//! the space back once the reader is gone.

use std::collections::HashMap;
use std::ops::Bound;
use std::path::PathBuf;

use super::*;
use crate::lsm::{RangeScanOptions, ScanDirection};

/// Rows of the one big old file.
const ROWS: usize = 3000;
/// Files that make the automatic trigger compact: the default.
const TRIGGER: usize = 4;

fn key(id: usize) -> Vec<u8> {
    format!("m:{id:05}").into_bytes()
}

fn tree_with_big_file(dir: &Path) -> Arc<LsmTree> {
    let tree = LsmTree::open(LsmConfig {
        compact_trigger_ssts: TRIGGER,
        block_compression: SstCompression::None,
        ..manual_config(dir)
    })
    .unwrap();
    let mut txn = tree.begin_txn();
    for id in 0..ROWS {
        put(&tree, &mut txn, &key(id), format!("{id:0100}").as_bytes());
    }
    tree.commit(&mut txn).unwrap();
    tree.flush().unwrap();
    tree
}

/// What compaction wrote: the bytes of every file it made, and how many of
/// them were at least `big` bytes (rewrites of the big file).
#[derive(Default, Debug)]
struct Written {
    bytes: u64,
    big_files: usize,
}

/// Flush, then compact if a flush would (`LsmCore::maybe_flush`), counting
/// what the compaction wrote.
fn flush_and_compact(tree: &LsmTree, big: u64, written: &mut Written) {
    tree.flush().unwrap();
    if !tree.compaction_due() {
        return;
    }
    let files = |tree: &LsmTree| -> HashMap<PathBuf, u64> {
        tree.levels().ssts.iter().map(|s| (s.path().to_path_buf(), s.file_size())).collect()
    };
    let before = files(tree);
    tree.compact_tiered().unwrap();
    for (path, size) in files(tree) {
        if !before.contains_key(&path) {
            written.bytes += size;
            written.big_files += usize::from(size >= big);
        }
    }
}

/// Every live row the transaction sees, by a forward and by a reverse scan,
/// which must agree.
fn scanned(tree: &LsmTree, txn: &Transaction) -> Vec<(Bytes, Bytes)> {
    let mut seen = Vec::new();
    for direction in [ScanDirection::Forward, ScanDirection::Reverse] {
        let opts = RangeScanOptions { direction, keys_only: false };
        let scan = tree.scan_range(txn, Bound::Unbounded, Bound::Unbounded, opts).unwrap();
        let mut rows: Vec<_> = scan.map(|row| row.unwrap()).collect();
        if direction == ScanDirection::Reverse {
            rows.reverse();
        }
        seen.push(rows);
    }
    let reverse = seen.pop().unwrap();
    let forward = seen.pop().unwrap();
    assert_eq!(forward, reverse, "a reverse scan disagrees with a forward one");
    forward
}

/// The rows from `first` on, as stored.
fn rows_from(first: usize) -> Vec<(Bytes, Bytes)> {
    (first..ROWS)
        .map(|id| (Bytes::from(key(id)), Bytes::from(format!("{id:0100}"))))
        .collect()
}

/// A retention purge: deletes every row older than `cutoff`, as the last one
/// did and more. Each covers most of the big file.
fn purge(tree: &LsmTree, cutoff: usize) {
    del_range(tree, &key(0), &key(cutoff));
}

const CUTOFFS: [usize; 9] = [1000, 1200, 1400, 1600, 1800, 2000, 2200, 2400, 2600];

/// The reproducer. Before the fix every third purge (every one, with a trigger
/// of 2) merged the tombstones into the big file, which the held snapshot kept
/// whole, so each merge rewrote it and freed nothing.
#[test]
fn purges_under_a_held_snapshot_do_not_rewrite_the_data_they_cover() {
    let dir = tempfile::tempdir().unwrap();
    let tree = tree_with_big_file(dir.path());
    let big = tree.levels().ssts[0].file_size();
    let held = tree.begin_txn();
    let all = rows_from(0);
    assert_eq!(scanned(&tree, &held), all);

    let mut written = Written::default();
    for cutoff in CUTOFFS {
        purge(&tree, cutoff);
        flush_and_compact(&tree, big, &mut written);
        assert_eq!(scanned(&tree, &held), all, "the held snapshot after the purge to {cutoff}");
        assert_eq!(scanned(&tree, &tree.begin_txn()), rows_from(cutoff), "after the purge to {cutoff}");
    }
    eprintln!("big file {big} bytes; under the held snapshot compaction wrote {written:?}");
    assert_eq!(written.big_files, 0, "the big file was rewritten while the snapshot held its rows");
    assert!(written.bytes < big / 10, "compaction wrote {} bytes", written.bytes);
    drop(held);
}

/// Once the snapshot is gone, the next compaction gives the space back.
#[test]
fn purged_space_is_reclaimed_once_the_snapshot_is_released() {
    let dir = tempfile::tempdir().unwrap();
    let tree = tree_with_big_file(dir.path());
    let big = tree.levels().ssts[0].file_size();
    let mut held = tree.begin_txn();
    let mut written = Written::default();
    for cutoff in CUTOFFS {
        purge(&tree, cutoff);
        flush_and_compact(&tree, big, &mut written);
    }
    assert_eq!(sst_entries(&tree), ROWS, "the held snapshot keeps every row");
    tree.abort(&mut held);
    drop(held);

    // The next flush that compacts at all reclaims.
    put_kv(&tree, b"new", b"row");
    flush_and_compact(&tree, big, &mut written);
    let last = *CUTOFFS.last().unwrap();
    assert_eq!(sst_entries(&tree), ROWS - last + 1, "the purged rows were dropped");
    let mut want = rows_from(last);
    want.push((Bytes::from_static(b"new"), Bytes::from_static(b"row")));
    assert_eq!(scanned(&tree, &tree.begin_txn()), want);
    drop(tree);
    let tree = open(dir.path());
    assert_eq!(scanned(&tree, &tree.begin_txn()), want, "after a reopen");
}

/// Ordinary data written meanwhile is still merged, and the big file is left
/// alone.
#[test]
fn ordinary_compaction_runs_while_the_snapshot_is_held() {
    let dir = tempfile::tempdir().unwrap();
    let tree = tree_with_big_file(dir.path());
    let big_path = tree.levels().ssts[0].path().to_path_buf();
    let big = tree.levels().ssts[0].file_size();
    let held = tree.begin_txn();
    let mut written = Written::default();
    let mut want = rows_from(*CUTOFFS.last().unwrap());
    for (i, cutoff) in CUTOFFS.into_iter().enumerate() {
        purge(&tree, cutoff);
        flush_and_compact(&tree, big, &mut written);
        let mut txn = tree.begin_txn();
        for n in 0..20 {
            let k = format!("x:{i}:{n:02}");
            put(&tree, &mut txn, k.as_bytes(), b"ordinary");
            want.push((Bytes::from(k), Bytes::from_static(b"ordinary")));
        }
        tree.commit(&mut txn).unwrap();
        flush_and_compact(&tree, big, &mut written);
        assert!(tree.sst_count() < 2 * TRIGGER, "{} files after round {i}", tree.sst_count());
    }
    assert!(written.bytes > 0, "the small files were merged");
    assert_eq!(tree.levels().ssts[0].path(), big_path, "the big file was not rewritten");
    assert_eq!(scanned(&tree, &held), rows_from(0));
    want.sort();
    assert_eq!(scanned(&tree, &tree.begin_txn()), want);
}

/// Under time-ordered keys a purge hides rows of the oldest file only, with
/// newer files of newer keys between it and the tombstone. The run must reach
/// past them.
#[test]
fn a_purge_reaches_rows_behind_newer_files() {
    let dir = tempfile::tempdir().unwrap();
    let tree = tree_with_big_file(dir.path());
    for (prefix, rows) in [("n", 600), ("o", 20)] {
        let mut txn = tree.begin_txn();
        for id in 0..rows {
            put(&tree, &mut txn, format!("{prefix}:{id:05}").as_bytes(), &[1; 100]);
        }
        tree.commit(&mut txn).unwrap();
        tree.flush().unwrap();
    }
    let last = *CUTOFFS.last().unwrap();
    purge(&tree, last);
    flush_and_compact(&tree, u64::MAX, &mut Written::default());
    assert_eq!(sst_entries(&tree), ROWS - last + 620, "the purged rows were dropped");
    let mut txn = tree.begin_txn();
    assert_eq!(tree.scan_prefix(&txn, b"m:").unwrap(), rows_from(last));
    tree.abort(&mut txn);
}

/// Hold a snapshot over the purges, compacting as flushes do; it is then
/// released by the caller, with nothing written after.
fn purge_under(tree: &LsmTree, held: ReadSnapshot) {
    for cutoff in CUTOFFS {
        purge(tree, cutoff);
        flush_and_compact(tree, u64::MAX, &mut Written::default());
    }
    assert_eq!(sst_entries(tree), ROWS, "the held snapshot keeps every row");
    drop(held);
}

/// Waits for the background worker to give the purged rows back.
fn reclaimed_in_background(tree: &LsmTree) -> bool {
    let rows = ROWS - CUTOFFS.last().unwrap();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while std::time::Instant::now() < deadline {
        tree.wait_for_compaction();
        if sst_entries(tree) == rows {
            return true;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    false
}

/// Releasing a read snapshot has no hook: the background worker notices.
#[test]
fn releasing_a_read_snapshot_reclaims_with_nothing_written_after() {
    let dir = tempfile::tempdir().unwrap();
    let tree = tree_with_big_file(dir.path());
    drop(tree);
    let tree = LsmTree::open(LsmConfig {
        compact_trigger_ssts: TRIGGER,
        block_compression: SstCompression::None,
        background_compaction: true,
        ..manual_config(dir.path())
    })
    .unwrap();
    purge_under(&tree, tree.read_snapshot());
    assert!(reclaimed_in_background(&tree), "{} entries left", sst_entries(&tree));
}

/// The end of a transaction that held the horizon back starts the compaction.
#[test]
fn ending_the_holding_transaction_reclaims_with_nothing_written_after() {
    let dir = tempfile::tempdir().unwrap();
    let tree = tree_with_big_file(dir.path());
    let mut held = tree.begin_txn();
    let snapshot_of_another_read = tree.read_snapshot();
    purge_under(&tree, snapshot_of_another_read);
    assert_eq!(sst_entries(&tree), ROWS, "the transaction still holds them");
    tree.abort(&mut held);
    assert_eq!(sst_entries(&tree), ROWS - CUTOFFS.last().unwrap());
}

/// However it ends: a commit, of writes or of nothing, does what an abort does.
#[test]
fn committing_the_holding_transaction_reclaims_too() {
    for writes in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let tree = tree_with_big_file(dir.path());
        let mut held = tree.begin_txn();
        if writes {
            put(&tree, &mut held, b"other", b"v");
        }
        let snapshot_of_another_read = tree.read_snapshot();
        purge_under(&tree, snapshot_of_another_read);
        assert_eq!(sst_entries(&tree), ROWS, "the transaction still holds them");
        tree.commit(&mut held).unwrap();
        assert_eq!(sst_entries(&tree), ROWS - CUTOFFS.last().unwrap(), "writes: {writes}");
    }
}

/// A store closed while a snapshot pinned its tombstones reclaims after a
/// reopen, with nothing written.
#[test]
fn a_reopen_reclaims_what_a_snapshot_pinned() {
    let dir = tempfile::tempdir().unwrap();
    let tree = tree_with_big_file(dir.path());
    let held = tree.read_snapshot();
    for cutoff in CUTOFFS {
        purge(&tree, cutoff);
        flush_and_compact(&tree, u64::MAX, &mut Written::default());
    }
    drop(held);
    drop(tree);
    let tree = LsmTree::open(LsmConfig {
        compact_trigger_ssts: TRIGGER,
        background_compaction: true,
        ..manual_config(dir.path())
    })
    .unwrap();
    assert!(reclaimed_in_background(&tree), "{} entries left", sst_entries(&tree));
}
