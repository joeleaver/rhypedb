//! The background compaction worker and the single-writer data-dir guard.

use super::*;

/// Same config as `test_config` but with the background compaction
/// worker turned ON. Tests in this group exercise the signaling +
/// worker thread path; `wait_for_compaction` makes the assertions
/// deterministic without a fixed sleep.
fn test_config_with_bg_compaction(dir: &Path) -> LsmConfig {
    let mut c = test_config(dir);
    c.background_compaction = true;
    // Auto-compact at 3 SSTs so we can drive the trigger from the test
    // without forcing the legacy 4-SST default.
    c.compact_trigger_ssts = 3;
    c
}

#[test]
fn background_compaction_worker_merges_ssts_on_threshold() {
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config_with_bg_compaction(dir.path())).unwrap();

    for i in 0..3 {
        let mut txn = tree.begin_txn();
        tree.put(
            &mut txn,
            format!("k{i}").as_bytes(),
            Bytes::from(format!("v{i}")),
        )
        .unwrap();
        tree.commit(&mut txn).unwrap();
        tree.flush().unwrap();
    }

    // Crossing the threshold should have signalled the worker; the
    // explicit flush doesn't call maybe_flush, so kick it.
    tree.signal_compaction();
    tree.wait_for_compaction();

    assert_eq!(
        tree.sst_count(),
        1,
        "background worker should have merged the 3 SSTs into one"
    );

    // Data still readable post-merge.
    let txn = tree.begin_txn();
    for i in 0..3 {
        let v = tree.get(&txn, format!("k{i}").as_bytes()).unwrap();
        assert_eq!(v, Some(Bytes::from(format!("v{i}"))));
    }
}

#[test]
fn background_compaction_signals_coalesce() {
    // Multiple signal_compaction() calls before the worker picks up
    // the first one should NOT trigger multiple separate merges —
    // they coalesce into one. We assert quiescence via
    // wait_for_compaction and observe the merge count via sst_count.
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config_with_bg_compaction(dir.path())).unwrap();

    for i in 0..3 {
        let mut txn = tree.begin_txn();
        tree.put(
            &mut txn,
            format!("k{i}").as_bytes(),
            Bytes::from(format!("v{i}")),
        )
        .unwrap();
        tree.commit(&mut txn).unwrap();
        tree.flush().unwrap();
    }

    // Many signals before quiescing — the worker should still end in
    // a single merged SST.
    for _ in 0..10 {
        tree.signal_compaction();
    }
    tree.wait_for_compaction();
    assert_eq!(tree.sst_count(), 1);
}

#[test]
fn drop_joins_compaction_worker_cleanly() {
    // Dropping a tree with the worker alive must not hang. We start
    // the worker, optionally let it process one round, then drop.
    // No assertion beyond "returns within a reasonable time" — if the
    // drop deadlocks, the test will hang and the harness will time out.
    let dir = tempfile::tempdir().unwrap();
    {
        let tree = LsmTree::open(test_config_with_bg_compaction(dir.path())).unwrap();
        for i in 0..3 {
            let mut txn = tree.begin_txn();
            tree.put(
                &mut txn,
                format!("k{i}").as_bytes(),
                Bytes::from(format!("v{i}")),
            )
            .unwrap();
            tree.commit(&mut txn).unwrap();
            tree.flush().unwrap();
        }
        tree.signal_compaction();
        // No explicit wait — Drop must handle a pending worker too.
    }
    // If we got here, Drop returned. Reopen and verify state is sane.
    let tree2 = LsmTree::open(test_config(dir.path())).unwrap();
    let txn = tree2.begin_txn();
    let v = tree2.get(&txn, b"k0").unwrap();
    assert_eq!(v, Some(Bytes::from("v0")));
}

/// GH #29: dropping the last caller handle while the background worker is
/// mid-compaction (holding its reference to the core) must not return
/// until the files and the data-dir lock are released — an immediate
/// reopen must succeed. The worker is parked at the point it holds the
/// core; under the old design the drop returned right there, with the
/// worker still holding the lock.
#[test]
fn drop_during_background_compaction_releases_the_lock_before_returning() {
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config_with_bg_compaction(dir.path())).unwrap();
    let state = Arc::clone(&tree.compaction_state);
    state.0.lock().hold = true;
    for i in 0..3 {
        put_kv(&tree, format!("k{i}").as_bytes(), b"v");
        tree.flush().unwrap();
    }
    tree.signal_compaction();
    // Wait until the worker holds the core and is parked at the gate.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while !state.0.lock().running {
        assert!(std::time::Instant::now() < deadline, "worker never started");
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    let core = Arc::downgrade(&tree.core);

    let dropper = std::thread::spawn(move || drop(tree));
    std::thread::sleep(std::time::Duration::from_millis(100));
    assert!(
        !dropper.is_finished(),
        "drop returned while the worker still held the core"
    );

    {
        let mut g = state.0.lock();
        g.hold = false;
        state.1.notify_all();
    }
    dropper.join().unwrap();
    assert!(
        core.upgrade().is_none(),
        "core (files + lock) outlived drop"
    );
    let reopened = LsmTree::open(test_config(dir.path())).expect("reopen right after drop");
    let txn = reopened.begin_txn();
    assert_eq!(
        reopened.get(&txn, b"k0").unwrap(),
        Some(Bytes::from_static(b"v"))
    );
}

// --- single-writer data-dir guard (crate::lock) ---------------------

#[cfg(unix)]
#[test]
fn open_refuses_second_tree_on_same_dir() {
    let dir = tempfile::tempdir().unwrap();
    let _t1 = LsmTree::open(test_config(dir.path())).unwrap();
    // Second open while the first is alive must be refused, not silently
    // allowed to corrupt the shared LSM. (`Arc<LsmTree>` isn't `Debug`, so
    // match rather than `unwrap_err`.)
    let err = match LsmTree::open(test_config(dir.path())) {
        Err(e) => e,
        Ok(_) => panic!("second open should be refused while first is alive"),
    };
    assert!(matches!(err, crate::Error::DataDirLocked(_)), "got {err:?}");
}

#[cfg(unix)]
#[test]
fn dropped_tree_releases_dir_lock() {
    let dir = tempfile::tempdir().unwrap();
    {
        let _t1 = LsmTree::open(test_config(dir.path())).unwrap();
    }
    // Lock released on drop → a fresh open succeeds.
    let _t2 = LsmTree::open(test_config(dir.path())).unwrap();
}

// Stamps LOCK by path while held, simulating a no-op lock; Windows'
// mandatory lock refuses the write (see `crate::lock`).
#[cfg(unix)]
#[test]
fn flush_halts_when_owner_token_stomped() {
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();
    let mut txn = tree.begin_txn();
    tree.put(&mut txn, b"k", Bytes::from("v")).unwrap();
    tree.commit(&mut txn).unwrap();

    // Simulate a second writer that got past a no-op flock (network FS)
    // stamping its own owner token over the LOCK file.
    std::fs::write(
        dir.path().join("LOCK"),
        "owner_id=0000000000000000000000000000beef\npid=1\nhost=other\n",
    )
    .unwrap();

    // The destructive flush detects the foreign owner and halts BEFORE
    // writing a colliding SST / truncating the WAL.
    let err = tree.flush().unwrap_err();
    assert!(
        matches!(err, crate::Error::DataDirOwnershipLost(_)),
        "got {err:?}"
    );

    // Guard is poisoned: further commits fail fast.
    let mut txn2 = tree.begin_txn();
    tree.put(&mut txn2, b"k2", Bytes::from("v2")).unwrap();
    let err2 = tree.commit(&mut txn2).unwrap_err();
    assert!(
        matches!(err2, crate::Error::DataDirOwnershipLost(_)),
        "got {err2:?}"
    );
}

/// Sorted list of `*.sst` filenames in a data dir's `sst/` subdir — used to
/// assert a halted destructive boundary did NOT touch the on-disk SST set.
#[cfg(unix)] // only the unix-only owner-fence tests use it
fn sst_file_names(sst_dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(sst_dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|n| n.ends_with(".sst"))
        .collect();
    names.sort();
    names
}

/// Owner-fence at the COMPACTION boundary (the flush test covers the flush
/// boundary; compaction is a separate `verify_owner` call site). A foreign
/// owner-stamp must halt compaction BEFORE it writes the merged SST or unlinks
/// any input — proven by the SST set being byte-for-byte unchanged after the halt.
// Stamps LOCK by path while held, simulating a no-op lock; Windows'
// mandatory lock refuses the write (see `crate::lock`).
#[cfg(unix)]
#[test]
fn compaction_halts_when_owner_token_stomped() {
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();

    // Build several SSTs so compaction has real inputs to merge + unlink.
    for i in 0..3 {
        let mut txn = tree.begin_txn();
        tree.put(
            &mut txn,
            format!("k{i}").as_bytes(),
            Bytes::from(format!("v{i}")),
        )
        .unwrap();
        tree.commit(&mut txn).unwrap();
        tree.flush().unwrap();
    }
    let sst_dir = dir.path().join("sst");
    let before = sst_file_names(&sst_dir);
    assert!(
        before.len() >= 2,
        "need >= 2 SSTs to compact, got {}",
        before.len()
    );

    // A second writer that got past a no-op flock (network FS) stamps its own
    // owner token over the LOCK file.
    std::fs::write(
        dir.path().join("LOCK"),
        "owner_id=0000000000000000000000000000beef\npid=1\nhost=other\n",
    )
    .unwrap();

    // Compaction's destructive boundary detects the foreign owner and halts.
    let err = tree.compact().unwrap_err();
    assert!(
        matches!(err, crate::Error::DataDirOwnershipLost(_)),
        "got {err:?}"
    );

    // Teeth: the SST set is unchanged — no merged output published, no input
    // unlinked. A halt AFTER the merge/swap/unlink would change this set.
    assert_eq!(
        before,
        sst_file_names(&sst_dir),
        "a halted compaction must not touch the SST set"
    );

    // Poison is sticky: the cheap commit path now fails fast too.
    let mut txn = tree.begin_txn();
    tree.put(&mut txn, b"k9", Bytes::from("v9")).unwrap();
    assert!(
        matches!(
            tree.commit(&mut txn).unwrap_err(),
            crate::Error::DataDirOwnershipLost(_)
        ),
        "commit after a fenced compaction must fail fast"
    );
}

/// The fence's promise — "writes are halted to avoid corrupting the other
/// writer" — must actually PRESERVE this writer's committed data, not just
/// return an error. After a halted flush, a cold reopen must still recover
/// both the SST-resident group AND the WAL-resident group: a halt that
/// truncated the WAL or wrote a colliding SST first would lose/corrupt one.
// Stamps LOCK by path while held, simulating a no-op lock; Windows'
// mandatory lock refuses the write (see `crate::lock`).
#[cfg(unix)]
#[test]
fn owner_fence_halt_preserves_committed_data() {
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();

    // Group A: committed AND flushed to an SST.
    let mut ta = tree.begin_txn();
    tree.put(&mut ta, b"a1", Bytes::from("A1")).unwrap();
    tree.put(&mut ta, b"a2", Bytes::from("A2")).unwrap();
    tree.commit(&mut ta).unwrap();
    tree.flush().unwrap();

    // Group B: committed but NOT flushed — lives only in the WAL + memtable.
    let mut tb = tree.begin_txn();
    tree.put(&mut tb, b"b1", Bytes::from("B1")).unwrap();
    tree.commit(&mut tb).unwrap();

    let sst_dir = dir.path().join("sst");
    let ssts_before = sst_file_names(&sst_dir); // group A's single SST

    // A second writer stamps its own owner token.
    std::fs::write(
        dir.path().join("LOCK"),
        "owner_id=0000000000000000000000000000beef\npid=1\nhost=other\n",
    )
    .unwrap();

    // The flush halts at the boundary BEFORE rotating the memtable, writing a
    // colliding SST, or truncating the WAL.
    assert!(
        matches!(
            tree.flush().unwrap_err(),
            crate::Error::DataDirOwnershipLost(_)
        ),
        "flush must halt on a foreign owner-stamp"
    );

    // The halt wrote no SST, so group B never reached disk as an SST — it is
    // provably WAL-only. (Without this, the reopen below couldn't distinguish a
    // halted flush from one that completed by writing B's SST then truncating
    // the WAL.) This pins the survival proof to "the WAL itself was preserved".
    assert_eq!(
        ssts_before,
        sst_file_names(&sst_dir),
        "a halted flush must not write an SST"
    );

    // Release the poisoned guard's flock so a fresh owner can reopen.
    drop(tree);

    // Cold reopen: a new owner stamps over the foreign token, then recovers
    // from the on-disk SST(A) + WAL(B). Both groups must be intact.
    let reopened = LsmTree::open(test_config(dir.path())).unwrap();
    let txn = reopened.begin_txn();
    assert_eq!(reopened.get(&txn, b"a1").unwrap(), Some(Bytes::from("A1")));
    assert_eq!(reopened.get(&txn, b"a2").unwrap(), Some(Bytes::from("A2")));
    assert_eq!(
        reopened.get(&txn, b"b1").unwrap(),
        Some(Bytes::from("B1")),
        "the WAL-resident group must survive the halted flush (WAL not truncated)"
    );
}

#[test]
fn sync_compact_serializes_with_background_worker() {
    // Even with the worker enabled, an explicit `compact()` call runs
    // to completion synchronously thanks to the compaction mutex.
    // No double-merge / no race.
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config_with_bg_compaction(dir.path())).unwrap();

    for i in 0..3 {
        let mut txn = tree.begin_txn();
        tree.put(
            &mut txn,
            format!("k{i}").as_bytes(),
            Bytes::from(format!("v{i}")),
        )
        .unwrap();
        tree.commit(&mut txn).unwrap();
        tree.flush().unwrap();
    }

    tree.signal_compaction();
    tree.compact().unwrap();
    tree.wait_for_compaction();

    assert_eq!(tree.sst_count(), 1);
}
