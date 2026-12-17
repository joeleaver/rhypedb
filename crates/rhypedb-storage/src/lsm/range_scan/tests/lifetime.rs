//! What an open scan holds, what it outlives, and what it lets go of.

use super::*;
use std::ops::Bound::Unbounded;

fn assert_owned<T: Send + 'static>(_: &T) {}

fn drain(scan: &mut RangeScan) -> Vec<(u64, Bytes)> {
    scan.map(|row| row.map(|(k, v)| (id_of(&k), v)).unwrap())
        .collect()
}

/// Started on rows in every layer; then everything under it is overwritten,
/// deleted, flushed and compacted, and its transaction is gone.
#[test]
fn an_open_scan_survives_its_transaction_and_compaction() {
    for compression in [SstCompression::None, SstCompression::Lz4] {
        for opts in [FORWARD, REVERSE] {
            let dir = tempfile::tempdir().unwrap();
            let tree = LsmTree::open(config(dir.path(), compression)).unwrap();
            for part in 0..4u64 {
                write(
                    &tree,
                    (0..400)
                        .filter(|id| id % 4 == part)
                        .map(|id| (id_key(id), Some("old"))),
                );
                if part < 3 {
                    tree.flush().unwrap();
                }
            }
            let mut txn = tree.begin_txn();
            let mut scan = tree.scan_range(&txn, Unbounded, Unbounded, opts).unwrap();
            assert_owned(&scan);
            let first: Vec<_> = scan
                .by_ref()
                .take(10)
                .map(|row| id_of(&row.unwrap().0))
                .collect();
            tree.commit(&mut txn).unwrap();
            drop(txn);

            write(
                &tree,
                (0..400).map(|id| (id_key(id), (id % 2 == 0).then_some("new"))),
            );
            tree.flush().unwrap();
            tree.compact().unwrap();
            assert_eq!(tree.sst_count(), 1);
            // A scan started now sees the new state...
            assert_eq!(keys(&tree, Unbounded, Unbounded, opts).len(), 200);
            drop(tree);

            // ...and the old one still sees its own, from another thread.
            let rest = std::thread::spawn(move || drain(&mut scan)).join().unwrap();
            assert!(rest.iter().all(|(_, v)| v.as_ref() == b"old"));
            let mut ids: Vec<u64> = first
                .into_iter()
                .chain(rest.into_iter().map(|(id, _)| id))
                .collect();
            if opts.direction == ScanDirection::Reverse {
                ids.reverse();
            }
            assert_eq!(ids, (0..400).collect::<Vec<_>>());
        }
    }
}

#[test]
fn the_scan_holds_the_snapshot_until_it_ends() {
    let tree = in_memory();
    write(&tree, [("a", Some("1")), ("b", Some("1"))]);
    let held = |tree: &LsmTree| tree.txn_manager().active_snapshot_stats().1;

    // Dropped early, read to the end, and over an empty range.
    for (rows, upper) in [
        (1, Unbounded),
        (3, Unbounded),
        (1, Bound::Excluded(&b""[..])),
    ] {
        let mut txn = tree.begin_txn();
        let snapshot = txn.snapshot_version();
        let mut scan = tree.scan_range(&txn, Unbounded, upper, FORWARD).unwrap();
        assert_eq!(held(&tree), 1);
        tree.abort(&mut txn);
        drop(txn);
        assert_eq!(tree.txn_manager().min_active_snapshot(), snapshot);
        let ended = (0..rows).map(|_| scan.next()).last().unwrap().is_none();
        assert_eq!(held(&tree), if ended { 0 } else { 1 });
        drop(scan);
        assert_eq!(held(&tree), 0);
    }
}

/// The hold keeps the snapshot's versions in the tree itself, not only in the
/// sources the scan already has.
#[test]
fn compaction_keeps_the_held_versions() {
    let tree = in_memory();
    write(&tree, [("a", Some("old"))]);
    tree.flush().unwrap();
    let txn = tree.begin_txn();
    let snapshot = txn.snapshot_version();
    let scan = tree
        .scan_range(&txn, Unbounded, Unbounded, FORWARD)
        .unwrap();
    drop(txn);
    write(&tree, [("a", Some("new"))]);
    tree.flush().unwrap();
    tree.compact().unwrap();
    let view = tree.levels();
    let [sst] = &view.ssts[..] else {
        panic!("compacted into one file")
    };
    let kept = sst.get_versioned(b"a", snapshot).unwrap();
    assert_eq!(kept, Some(Some(Bytes::from_static(b"old"))));
    drop(scan);
}

#[test]
fn a_finished_transaction_cannot_start_a_scan() {
    let tree = in_memory();
    write(&tree, [("a", Some("1"))]);
    let mut committed = tree.begin_txn();
    tree.commit(&mut committed).unwrap();
    let mut aborted = tree.begin_txn();
    tree.abort(&mut aborted);
    for txn in [committed, aborted] {
        let scan = tree.scan_range(&txn, Unbounded, Unbounded, FORWARD);
        assert!(matches!(scan, Err(Error::TransactionAborted)));
    }
}

#[test]
fn statement_writes_show_as_they_were_when_the_scan_started() {
    let tree = in_memory();
    write(
        &tree,
        [("a", Some("1")), ("b", Some("1")), ("c", Some("1"))],
    );
    tree.flush().unwrap();
    let mut txn = tree.begin_txn();
    tree.put(&mut txn, b"b", Bytes::from_static(b"2")).unwrap();
    tree.delete(&mut txn, b"c").unwrap();
    tree.put(&mut txn, b"d", Bytes::from_static(b"2")).unwrap();
    let rows = |scan: RangeScan| -> Vec<(Bytes, Bytes)> { scan.map(|r| r.unwrap()).collect() };
    let open = |txn: &Transaction, opts| tree.scan_range(txn, Unbounded, Unbounded, opts).unwrap();

    let before = open(&txn, FORWARD);
    txn.end_statement();
    let after = open(&txn, REVERSE);
    tree.put(&mut txn, b"a", Bytes::from_static(b"3")).unwrap();
    tree.delete(&mut txn, b"d").unwrap();
    let unfinished = open(&txn, FORWARD);
    txn.end_statement();
    let last = open(&txn, FORWARD);

    let b = Bytes::from_static;
    assert_eq!(
        rows(before),
        [(b(b"a"), b(b"1")), (b(b"b"), b(b"1")), (b(b"c"), b(b"1"))]
    );
    assert_eq!(
        rows(after),
        [(b(b"d"), b(b"2")), (b(b"b"), b(b"2")), (b(b"a"), b(b"1"))]
    );
    assert_eq!(
        rows(unfinished),
        [(b(b"a"), b(b"1")), (b(b"b"), b(b"2")), (b(b"d"), b(b"2"))]
    );
    assert_eq!(rows(last), [(b(b"a"), b(b"3")), (b(b"b"), b(b"2"))]);
}

/// Scans racing with commits, flushes and background compactions always see one
/// commit's state: every commit rewrites all rows to one value.
#[test]
fn concurrent_scans_see_one_state() {
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = config(dir.path(), SstCompression::Lz4);
    cfg.memtable_flush_size = 64 * 1024;
    cfg.compact_trigger_ssts = 2;
    cfg.background_compaction = true;
    let tree = LsmTree::open(cfg).unwrap();
    let commit = |round: u64| {
        let mut txn = tree.begin_txn();
        for id in 0..100 {
            tree.put(
                &mut txn,
                &id_key(id),
                Bytes::copy_from_slice(&id_key(round)),
            )
            .unwrap();
        }
        tree.commit(&mut txn).unwrap();
    };
    commit(0);
    let done = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|s| {
        for opts in [FORWARD, REVERSE] {
            let (tree, done) = (&tree, &done);
            s.spawn(move || {
                while !done.load(std::sync::atomic::Ordering::Relaxed) {
                    let txn = tree.begin_txn();
                    let mut scan = tree.scan_range(&txn, Unbounded, Unbounded, opts).unwrap();
                    drop(txn);
                    let rows = drain(&mut scan);
                    assert_eq!(rows.len(), 100);
                    assert!(rows.iter().all(|(_, v)| *v == rows[0].1));
                }
            });
        }
        for round in 1..400 {
            commit(round);
        }
        done.store(true, std::sync::atomic::Ordering::Relaxed);
    });
}

/// The version decides between sources, not their age: commits may reach the
/// memtables in another order than their versions.
#[test]
fn the_newest_version_wins_whichever_source_holds_it() {
    let tree = in_memory();
    for _ in 0..30 {
        write(&tree, [("z", Some("z"))]);
    }
    tree.levels()
        .active
        .put(b"a", 20, Bytes::from_static(b"newer"));
    tree.levels().active.delete(b"b", 20);
    tree.publish_levels(|levels| levels.rotated());
    tree.levels()
        .active
        .put(b"a", 10, Bytes::from_static(b"older"));
    tree.levels()
        .active
        .put(b"b", 10, Bytes::from_static(b"older"));
    let txn = tree.begin_txn();
    for opts in [FORWARD, REVERSE] {
        let scan = tree
            .scan_range(&txn, Unbounded, Bound::Excluded(b"z"), opts)
            .unwrap();
        let rows: Vec<_> = scan.map(|row| row.unwrap()).collect();
        assert_eq!(
            rows,
            [(Bytes::from_static(b"a"), Bytes::from_static(b"newer"))]
        );
    }
}
