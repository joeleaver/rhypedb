//! A leader that panics: nobody is left waiting, nobody is told anything
//! untrue, and a tree that may hold part of a group takes no more writes.

use std::panic::{AssertUnwindSafe, catch_unwind};

use super::*;
use crate::lsm::tests::wal_failure::says_unknown;

/// What a thread's commit came to: `None` if it panicked.
type Fate = Option<Result<u64>>;

/// As [`commit_on_threads`], for a tree whose leader panics.
fn fates(tree: &LsmTree, txns: &mut [Transaction]) -> Vec<Fate> {
    thread::scope(|s| {
        let threads: Vec<_> = txns
            .iter_mut()
            .map(|txn| s.spawn(move || catch_unwind(AssertUnwindSafe(|| tree.commit(txn))).ok()))
            .collect();
        threads.into_iter().map(|t| t.join().unwrap()).collect()
    })
}

fn panicked(fates: &[Fate]) -> usize {
    fates.iter().filter(|f| f.is_none()).count()
}

fn is_dead(error: &Error) -> bool {
    error.to_string().contains("takes no more writes")
}

/// Before anything is written a panic costs the leader its commit and nobody
/// else theirs.
#[test]
fn a_panic_before_the_group_is_taken_costs_only_its_leader() {
    let dir = tempfile::tempdir().unwrap();
    let tree = open(dir.path());
    let mut txns: Vec<_> = (0..6).map(|i| putting(&tree, &format!("k{i}"), "v")).collect();
    first_leader_waits_for(&tree, 6, || panic!("on purpose"));
    let fates = fates(&tree, &mut txns);
    assert_eq!(panicked(&fates), 1);
    assert!(fates.iter().flatten().all(|outcome| outcome.is_ok()));
    assert_eq!(live(&tree).len(), 5);

    // The caller may have caught it, and holds its transaction as it was.
    let leader = fates.iter().position(|f| f.is_none()).unwrap();
    assert!(!txns[leader].is_empty());
    tree.commit(&mut txns[leader]).unwrap();
    assert_eq!(live(&tree).len(), 6);
}

/// Once it may have written, the members' outcome is unknown and the tree is
/// dead: it still reads, and a reopen finds all of the group or none of it.
#[test]
fn a_panic_while_writing_leaves_a_tree_that_only_reads() {
    // The panic comes before the step it names.
    for (at, survives) in [(Step::Append, false), (Step::Sync, true)] {
        let dir = tempfile::tempdir().unwrap();
        let dst = tempfile::tempdir().unwrap();
        let tree = open(dir.path());
        put_kv(&tree, b"ka", b"a");
        let mut txns = vec![
            putting(&tree, "k1", "v"),
            putting(&tree, "k2", "v"),
            putting(&tree, "k3", "v"),
            putting(&tree, "k3", "v"),
        ];
        first_leader_waits_for(&tree, 4, || {});
        let faults = inject(&wal_path(dir.path()), move |step| {
            assert_ne!(step, at, "on purpose");
            None
        });
        let fates = fates(&tree, &mut txns);
        drop(faults);
        assert_eq!(panicked(&fates), 1, "{at:?}");
        let errors: Vec<&Error> =
            fates.iter().flatten().map(|outcome| outcome.as_ref().unwrap_err()).collect();
        assert!(errors.iter().all(|e| e.to_string().contains("panicked")), "{errors:?}");
        // The two that wrote `k3` can't both have been written. If one of them
        // led, it was the first, and the other is the loser.
        assert_eq!(errors.iter().filter(|e| !says_unknown(e)).count(), 1, "{errors:?}");
        assert!(txns.iter().all(|txn| !txn.is_empty()), "each has its transaction back");

        for txn in &mut txns {
            assert!(is_dead(&tree.commit(txn).unwrap_err()));
        }
        assert!(is_dead(&tree.flush().unwrap_err()));
        assert!(is_dead(&tree.snapshot_to(&dst.path().join("copy")).unwrap_err()));
        let mut range = tree.begin_txn();
        tree.delete_range(&mut range, b"k", b"l").unwrap();
        assert!(is_dead(&tree.commit(&mut range).unwrap_err()));
        assert_eq!(live(&tree), owned(&[("ka", "a")]));

        drop((range, txns, tree));
        let tree = open(dir.path());
        assert_eq!(live(&tree).len(), if survives { 4 } else { 1 }, "{at:?}");
        put_kv(&tree, b"kz", b"z");
    }
}

/// Once the group is published every member has committed, and is told so.
#[test]
fn a_panic_after_the_publish_takes_nothing_back() {
    let dir = tempfile::tempdir().unwrap();
    let tree = open(dir.path());
    let mut txns = vec![
        putting(&tree, "k1", "v"),
        putting(&tree, "k2", "v"),
        putting(&tree, "k3", "v"),
        putting(&tree, "k3", "v"),
    ];
    let weak = Arc::downgrade(&tree);
    tree.set_pause_hook(Some(Arc::new(move |at| match at {
        PausePoint::GroupBeforeGather => {
            let tree = weak.upgrade().unwrap();
            wait_until("a full group", || tree.commit_queue.waiting() == 4);
        }
        PausePoint::GroupBeforeAnswer => panic!("on purpose"),
        _ => {}
    })));
    let fates = fates(&tree, &mut txns);
    tree.set_pause_hook(None);
    assert_eq!(panicked(&fates), 1);
    let conflicts =
        fates.iter().flatten().filter(|o| matches!(o, Err(Error::WriteConflict))).count();
    let committed = fates.iter().flatten().filter(|o| o.is_ok()).count();
    assert_eq!((committed, conflicts), (2, 1));
    let rows = owned(&[("k1", "v"), ("k2", "v"), ("k3", "v")]);
    assert_eq!(live(&tree), rows);
    put_kv(&tree, b"k4", b"v");
    tree.flush().unwrap();
    drop((txns, tree));
    assert_eq!(live(&open(dir.path())).len(), 4);
}
