use std::sync::atomic::AtomicBool;

use bytes::Bytes;

use super::*;
use crate::mvcc::TransactionManager;

/// Commit one key, advancing the visible version.
fn commit(tm: &TransactionManager, key: &str) -> u64 {
    let mut txn = tm.begin();
    txn.record_put(
        Bytes::copy_from_slice(key.as_bytes()),
        Bytes::from_static(b"v"),
    );
    tm.commit(&mut txn, |_, _| Ok(())).unwrap()
}

#[test]
fn a_snapshot_holds_its_version_until_dropped() {
    let tm = TransactionManager::new();
    let v1 = commit(&tm, "k");
    let old = tm.read_snapshot();
    assert_eq!(old.version(), v1);

    let v2 = commit(&tm, "k");
    let new = tm.read_snapshot();
    assert_eq!(new.version(), v2);
    assert_eq!(tm.gc_horizon(), v1);
    assert_eq!(tm.min_active_snapshot(), v1);
    assert_eq!(tm.active_snapshot_stats(), (2, 2));

    drop(old);
    assert_eq!(tm.gc_horizon(), v2);
    let v3 = commit(&tm, "k");
    assert_eq!(tm.gc_horizon(), v2, "the newer snapshot still holds");
    drop(new);
    assert_eq!(
        tm.gc_horizon(),
        v3,
        "nothing held: up to the visible version"
    );
    assert_eq!(tm.min_active_snapshot(), u64::MAX);
    assert_eq!(tm.active_snapshot_stats(), (0, 0));
}

#[test]
fn snapshots_of_one_version_are_released_separately() {
    let tm = TransactionManager::new();
    let v1 = commit(&tm, "k");
    let (a, b) = (tm.read_snapshot(), tm.read_snapshot());
    let txn = tm.begin();
    assert_eq!(tm.active_snapshot_stats(), (1, 3));
    commit(&tm, "other");
    drop(a);
    assert_eq!(tm.gc_horizon(), v1);
    drop(txn);
    assert_eq!(tm.gc_horizon(), v1);
    drop(b);
    assert_eq!(tm.gc_horizon(), v1 + 1);
}

/// More reads at once than there are slots: the rest are held too.
#[test]
fn reads_beyond_the_slots_are_held_as_well() {
    let tm = TransactionManager::new();
    let slotted = (0..SLOTS).map(|_| tm.read_snapshot()).collect::<Vec<_>>();
    let v1 = commit(&tm, "k");
    let overflow = (0..3).map(|_| tm.read_snapshot()).collect::<Vec<_>>();
    assert_eq!(tm.active_snapshot_stats(), (2, SLOTS as u64 + 3));
    commit(&tm, "k");

    drop(slotted);
    assert_eq!(tm.gc_horizon(), v1, "only overflow holds are left");
    // With slots free again, a new hold takes one; the old ones stay.
    let slotted = tm.read_snapshot();
    assert!(matches!(slotted.hold, Hold::Slot(_)));
    for hold in overflow {
        assert!(matches!(hold.hold, Hold::Shared(_)));
        assert_eq!(tm.gc_horizon(), v1);
        drop(hold);
    }
    assert_eq!(tm.gc_horizon(), v1 + 1);
}

/// A snapshot moves to another thread, and is released wherever it drops.
#[test]
fn a_snapshot_can_be_dropped_on_another_thread() {
    let tm = TransactionManager::new();
    let v1 = commit(&tm, "k");
    let snapshot = tm.read_snapshot();
    commit(&tm, "k");
    assert_eq!(tm.gc_horizon(), v1);
    std::thread::spawn(move || drop(snapshot)).join().unwrap();
    assert_eq!(tm.gc_horizon(), v1 + 1);
}

#[test]
fn a_later_snapshot_keeps_the_hold_it_was_made_under() {
    let tm = TransactionManager::new();
    let v1 = commit(&tm, "k");
    let base = Arc::new(tm.read_snapshot());
    let v2 = commit(&tm, "k");
    let later = base.at_later(v2);
    assert_eq!(later.version(), v2);
    commit(&tm, "k");
    drop(base);
    assert_eq!(tm.gc_horizon(), v1);
    drop(later);
    assert_eq!(tm.gc_horizon(), v2 + 1);
}

#[test]
#[should_panic(expected = "does not hold version 0")]
fn an_older_snapshot_cannot_be_made_under_a_newer_hold() {
    let tm = TransactionManager::new();
    commit(&tm, "k");
    let _ = Arc::new(tm.read_snapshot()).at_later(0);
}

#[test]
#[should_panic(expected = "committed or aborted")]
fn a_finished_transaction_has_no_snapshot_to_read_at() {
    let tm = TransactionManager::new();
    let mut txn = tm.begin();
    tm.abort(&mut txn);
    let _ = txn.snapshot();
}

/// The registration protocol under real concurrency: no horizon computed
/// before or during a snapshot's life is ever above it. Covers the slots and,
/// with more nested holds than slots, the overflow map.
#[test]
fn no_horizon_ever_passes_a_held_snapshot() {
    for nested in [1, SLOTS / 2] {
        let tm = TransactionManager::new();
        let stop = AtomicBool::new(false);
        // The highest horizon any "compaction" has computed.
        let collected = AtomicU64::new(0);
        std::thread::scope(|s| {
            s.spawn(|| {
                while !stop.load(Ordering::Relaxed) {
                    commit(&tm, "k");
                }
            });
            for _ in 0..2 {
                s.spawn(|| {
                    while !stop.load(Ordering::Relaxed) {
                        collected.fetch_max(tm.gc_horizon(), Ordering::SeqCst);
                    }
                });
            }
            let readers: Vec<_> = (0..4)
                .map(|_| {
                    s.spawn(|| {
                        for _ in 0..40_000 / nested {
                            let held: Vec<_> = (0..nested).map(|_| tm.read_snapshot()).collect();
                            for _ in 0..4 {
                                let horizon = collected.load(Ordering::SeqCst);
                                for snapshot in &held {
                                    if horizon > snapshot.version() {
                                        return Err((horizon, snapshot.version()));
                                    }
                                }
                            }
                        }
                        Ok(())
                    })
                })
                .collect();
            let results: Vec<_> = readers.into_iter().map(|r| r.join()).collect();
            stop.store(true, Ordering::Relaxed);
            for result in results {
                assert_eq!(
                    result.expect("a reader panicked"),
                    Ok(()),
                    "(horizon, held snapshot)"
                );
            }
        });
        assert_eq!(tm.active_snapshot_stats(), (0, 0));
    }
}
