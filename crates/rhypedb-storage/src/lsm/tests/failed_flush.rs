//! A flush that fails must never lose or hide an acknowledged write.
//!
//! A flush freezes the active memtable onto the frozen list, writes it to an
//! SST, and only then replaces the WAL. When the SST write fails (a full disk,
//! an I/O error) the frozen memtable is still the only in-memory home of its
//! rows, and the WAL their only durable one. These tests make flush steps fail
//! through the tree's fail points and check that every read sees the newest
//! acknowledged value, that a later flush cannot replace the WAL while those
//! rows are in no SST, and that a reopen recovers every acknowledged row.

use std::sync::Arc;

use bytes::Bytes;

use super::*;
use crate::lsm::pause::FailPoint;

/// The error a full disk gives.
fn disk_full() -> Error {
    Error::Io(std::io::Error::from(std::io::ErrorKind::StorageFull))
}

/// Make every step at `point` fail until the hook is removed.
fn fail_at(tree: &LsmTree, point: FailPoint) {
    tree.set_fail_hook(Some(Arc::new(move |at| {
        if at == point {
            Err(disk_full())
        } else {
            Ok(())
        }
    })));
}

/// Only the tests flush, unless a test sets a flush size.
fn config(dir: &Path) -> LsmConfig {
    let mut c = test_config(dir);
    c.memtable_flush_size = usize::MAX;
    c
}

fn get(tree: &LsmTree, key: &[u8]) -> Option<Bytes> {
    tree.get_at(tree.read_snapshot(), key).unwrap()
}

/// Every row of the `k`-prefixed keyspace, as a scan sees it.
fn scan(tree: &LsmTree) -> Vec<(Bytes, Bytes)> {
    tree.scan_prefix_at(tree.read_snapshot(), b"k").unwrap()
}

fn rows(pairs: &[(&str, &str)]) -> Vec<(Bytes, Bytes)> {
    pairs
        .iter()
        .map(|(k, v)| {
            (
                Bytes::copy_from_slice(k.as_bytes()),
                Bytes::copy_from_slice(v.as_bytes()),
            )
        })
        .collect()
}

fn is_disk_full(err: &Error) -> bool {
    matches!(err, Error::Io(e) if e.kind() == std::io::ErrorKind::StorageFull)
}

/// The stranded-memtable case on one tree: a flush fails after freezing the
/// memtable, a newer value is written, and a later flush succeeds. Reads must
/// see the newer value throughout, and the later flush must take the older
/// memtable's rows to an SST with it.
fn fail_then_flush_again(tree: &LsmTree) {
    put_kv(tree, b"ka", b"a1");
    put_kv(tree, b"kb", b"b1");
    fail_at(tree, FailPoint::FlushWriteSst);
    assert!(is_disk_full(&tree.flush().unwrap_err()));
    tree.set_fail_hook(None);

    // During the failure window every acknowledged row reads back.
    assert_eq!(get(tree, b"ka").as_deref(), Some(&b"a1"[..]));
    assert_eq!(scan(tree), rows(&[("ka", "a1"), ("kb", "b1")]));

    // A newer value for `ka`, then a flush that succeeds.
    put_kv(tree, b"ka", b"a2");
    tree.flush().unwrap();

    // The newer value wins on every read path; the frozen memtable's older
    // value must not shadow it from the frozen list.
    assert_eq!(get(tree, b"ka").as_deref(), Some(&b"a2"[..]));
    assert_eq!(get(tree, b"kb").as_deref(), Some(&b"b1"[..]));
    assert_eq!(scan(tree), rows(&[("ka", "a2"), ("kb", "b1")]));
    let levels = tree.levels();
    assert!(
        levels.immutables.is_empty(),
        "the failed memtable was flushed"
    );
    assert!(levels.active.is_empty());
    assert_eq!(levels.ssts.len(), 2, "oldest memtable first, one SST each");
}

#[test]
fn a_failed_flush_is_flushed_first_by_the_next_and_survives_a_reopen() {
    let dir = tempfile::tempdir().unwrap();
    {
        let tree = LsmTree::open(config(dir.path())).unwrap();
        fail_then_flush_again(&tree);
    }
    // The later flush replaced the WAL: `kb` lives only in an SST now.
    let tree = LsmTree::open(config(dir.path())).unwrap();
    assert_eq!(scan(&tree), rows(&[("ka", "a2"), ("kb", "b1")]));
}

#[test]
fn an_in_memory_tree_flushes_a_failed_memtable_first() {
    let tree = LsmTree::open_in_memory(config(Path::new("unused"))).unwrap();
    fail_then_flush_again(&tree);
}

/// Commit `key` = `value`; `Ok` if the tree acknowledged it.
fn try_put(tree: &LsmTree, key: &str, value: &[u8]) -> Result<u64> {
    let mut txn = tree.begin_txn();
    tree.put(&mut txn, key.as_bytes(), Bytes::copy_from_slice(value))
        .unwrap();
    tree.commit(&mut txn)
}

/// A tree whose flushes all fail, written to until a commit's own flush
/// failed. Returns the acknowledged keys. The commit that triggered the
/// failed flush is acknowledged: its rows were already in the WAL and the
/// memtable when the flush ran.
fn fill_until_a_flush_fails(tree: &LsmTree) -> Vec<String> {
    fail_at(tree, FailPoint::FlushWriteSst);
    let value = [7u8; 200];
    let mut acked = Vec::new();
    while tree.levels().immutables.is_empty() {
        let key = format!("k{:04}", acked.len());
        try_put(tree, &key, &value).unwrap();
        acked.push(key);
        assert!(acked.len() < 1000, "the flush size was never reached");
    }
    acked
}

fn assert_all_present(tree: &LsmTree, keys: &[String]) {
    for key in keys {
        assert!(get(tree, key.as_bytes()).is_some(), "{key} lost");
    }
    assert_eq!(scan(tree).len(), keys.len());
}

#[test]
fn while_flushes_keep_failing_writes_are_refused_and_nothing_is_lost() {
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = config(dir.path());
    cfg.memtable_flush_size = 1024;
    let acked = {
        let tree = LsmTree::open(cfg).unwrap();
        let acked = fill_until_a_flush_fails(&tree);
        assert_all_present(&tree, &acked);

        // The next write retries the flush first; it fails again, so the
        // write is refused and applies nothing.
        let err = try_put(&tree, "kzz", b"refused").unwrap_err();
        assert!(is_disk_full(&err), "got {err:?}");
        assert_eq!(get(&tree, b"kzz"), None);
        assert!(is_disk_full(&tree.flush().unwrap_err()));

        // A read-only transaction still commits, and reads see every
        // acknowledged row. Repeated failures strand one memtable, not more.
        let mut read_only = tree.begin_txn();
        tree.commit(&mut read_only).unwrap();
        assert_all_present(&tree, &acked);
        let levels = tree.levels();
        assert_eq!(levels.immutables.len(), 1);
        assert!(levels.active.is_empty(), "a refused write applied nothing");
        assert_eq!(levels.ssts.len(), 0);
        acked
    };
    // Closed while still failing: the WAL holds every acknowledged row.
    let tree = LsmTree::open(config(dir.path())).unwrap();
    assert_all_present(&tree, &acked);
    assert_eq!(get(&tree, b"kzz"), None);
}

#[test]
fn writes_resume_once_a_flush_succeeds_again() {
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = config(dir.path());
    cfg.memtable_flush_size = 1024;
    let acked = {
        let tree = LsmTree::open(cfg).unwrap();
        let mut acked = fill_until_a_flush_fails(&tree);
        assert!(try_put(&tree, "kzz", b"refused").is_err());

        // Space comes back: the next write flushes the stranded memtable,
        // then applies.
        tree.set_fail_hook(None);
        try_put(&tree, "kzz", b"accepted").unwrap();
        acked.push("kzz".to_owned());
        assert!(tree.levels().immutables.is_empty());
        assert_eq!(tree.sst_count(), 1);
        assert_all_present(&tree, &acked);

        tree.flush().unwrap();
        acked
    };
    let tree = LsmTree::open(config(dir.path())).unwrap();
    assert_all_present(&tree, &acked);
    assert_eq!(get(&tree, b"kzz").as_deref(), Some(&b"accepted"[..]));
}

#[test]
fn a_failed_wal_replacement_keeps_the_wal_whole() {
    let dir = tempfile::tempdir().unwrap();
    let wal = dir.path().join("wal.log");
    {
        let tree = LsmTree::open(config(dir.path())).unwrap();
        put_kv(&tree, b"ka", b"a1");
        let wal_before = std::fs::read(&wal).unwrap();
        fail_at(&tree, FailPoint::FlushResetWal);
        assert!(is_disk_full(&tree.flush().unwrap_err()));

        // The SST is in place; the old WAL is untouched, and the fresh file
        // that failed to replace it is gone.
        assert_eq!(tree.sst_count(), 1);
        assert!(tree.levels().immutables.is_empty());
        assert_eq!(std::fs::read(&wal).unwrap(), wal_before);
        assert!(!dir.path().join("wal.log.tmp").exists());

        // The flush is unfinished, so a write retries it, and is refused
        // while that fails.
        assert!(is_disk_full(&try_put(&tree, "kb", b"b1").unwrap_err()));
        assert_eq!(std::fs::read(&wal).unwrap(), wal_before);
        assert_eq!(scan(&tree), rows(&[("ka", "a1")]));
    }
    // Closed while unfinished: the SST and the whole WAL both hold `ka`.
    let tree = LsmTree::open(config(dir.path())).unwrap();
    assert_eq!(scan(&tree), rows(&[("ka", "a1")]));
    drop(tree);

    let tree = LsmTree::open(config(dir.path())).unwrap();
    fail_at(&tree, FailPoint::FlushResetWal);
    assert!(tree.flush().is_err());
    // The next write finishes the flush, replacing the WAL, then applies.
    tree.set_fail_hook(None);
    try_put(&tree, "kb", b"b1").unwrap();
    drop(tree);
    let tree = LsmTree::open(config(dir.path())).unwrap();
    assert_eq!(scan(&tree), rows(&[("ka", "a1"), ("kb", "b1")]));
    let levels = tree.levels();
    assert_eq!(levels.active.len(), 1, "the WAL held only `kb`");
}

/// A fresh WAL a flush wrote but never put in place is removed at open.
#[test]
fn open_removes_a_fresh_wal_left_behind() {
    let dir = tempfile::tempdir().unwrap();
    {
        let tree = LsmTree::open(config(dir.path())).unwrap();
        put_kv(&tree, b"ka", b"a1");
    }
    let tmp = dir.path().join("wal.log.tmp");
    std::fs::write(&tmp, b"left by a crash").unwrap();
    let tree = LsmTree::open(config(dir.path())).unwrap();
    assert!(!tmp.exists());
    assert_eq!(scan(&tree), rows(&[("ka", "a1")]));
}

#[test]
fn a_snapshot_after_a_failed_flush_holds_every_row() {
    let dir = tempfile::tempdir().unwrap();
    let dst = tempfile::tempdir().unwrap();
    let snap = dst.path().join("snap");
    {
        let tree = LsmTree::open(config(dir.path())).unwrap();
        put_kv(&tree, b"ka", b"a1");
        fail_at(&tree, FailPoint::FlushWriteSst);
        assert!(tree.flush().is_err());
        tree.set_fail_hook(None);
        put_kv(&tree, b"kb", b"b1");
        tree.snapshot_to(&snap).unwrap();
    }
    let tree = LsmTree::open(config(&snap)).unwrap();
    assert_eq!(scan(&tree), rows(&[("ka", "a1"), ("kb", "b1")]));
}
