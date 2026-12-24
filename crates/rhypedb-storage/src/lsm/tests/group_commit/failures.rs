//! A write or fsync that fails for a whole group: every member gets an error,
//! none of them is ever seen again, and their transactions can be tried again.

use super::*;
use crate::lsm::pause::FailPoint;
use crate::lsm::tests::failed_flush::{fail_at, is_disk_full};
use crate::lsm::tests::wal_failure::{FULL, copy_tree, full_after, says_unknown};

/// Three members and, third, a commit that loses to the first.
fn group(tree: &LsmTree) -> [Transaction; 4] {
    let mut range = putting(tree, "kc", "c");
    tree.delete_range(&mut range, b"kold", b"kole").unwrap();
    [putting(tree, "ka", "new"), putting(tree, "kb", "b"), putting(tree, "ka", "loser"), range]
}

/// Every way a group's write can go wrong, and every way the repair can after
/// it. The steps are what the WAL does, in order: a failed fsync is not tried
/// again, on the file it failed for, other than to make a cut durable. (A cut
/// that failed is tried again before the WAL is replaced: see
/// `Wal::retry_cut`.)
#[test]
fn a_failed_group_fails_whole() {
    use Step::*;
    // What fails, how many bytes a failed append wrote, whether anyone can know
    // the outcome, and the steps taken.
    let cases: [(&[Step], usize, bool, &[Step]); 10] = [
        (&[Append], 0, true, &[Append, Cut, CutSync]),
        (&[Append], 40, true, &[Append, Cut, CutSync]),
        (&[Append], 100, true, &[Append, Cut, CutSync]),
        (&[Append], usize::MAX, true, &[Append, Cut, CutSync]),
        (&[Sync], 0, true, &[Append, Sync, Cut, CutSync]),
        (&[Sync, Cut], 0, true, &[Append, Sync, Cut, Cut, FreshWrite, FreshSync]),
        (&[Sync, CutSync], 0, true, &[Append, Sync, Cut, CutSync, Cut, CutSync, FreshWrite, FreshSync]),
        (&[Append, Cut], usize::MAX, true, &[Append, Cut, Cut, FreshWrite, FreshSync]),
        (&[Sync, Cut, FreshWrite], 0, false, &[Append, Sync, Cut, Cut, FreshWrite]),
        (&[Append, Cut, FreshSync], 100, false, &[Append, Cut, Cut, FreshWrite, FreshSync]),
    ];
    for (failing, written, known, want_steps) in cases {
        let ctx = format!("{failing:?} after {written} bytes");
        let dir = tempfile::tempdir().unwrap();
        let tree = open(dir.path());
        put_kv(&tree, b"ka", b"a");
        put_kv(&tree, b"kold", b"o");
        let before = owned(&[("ka", "a"), ("kold", "o")]);
        // The store's mark, so that the group is all that happens below.
        let mut marks = putting(&tree, "z", "z");
        tree.delete_range(&mut marks, b"y", b"z").unwrap();
        tree.commit(&mut marks).unwrap();

        let mut txns = group(&tree);
        let steps = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&steps);
        let faults = inject(&wal_path(dir.path()), move |step| {
            seen.lock().push(step);
            failing.contains(&step).then(|| full_after(written).unwrap())
        });
        let outcomes = tree.commit_together(&mut txns);
        assert_eq!(*steps.lock(), want_steps, "{ctx}");
        for (i, outcome) in outcomes.iter().enumerate() {
            let error = outcome.as_ref().unwrap_err();
            assert!(is_disk_full(error), "member {i}: {error}, {ctx}");
            // The loser was never written, so its outcome is always known.
            assert_eq!(says_unknown(error), !known && i != 2, "member {i}: {error}, {ctx}");
        }
        assert_eq!(live(&tree), before, "{ctx}");
        if known {
            // As a crash now would leave it.
            let image = tempfile::tempdir().unwrap();
            copy_tree(dir.path(), image.path());
            assert_eq!(live(&open(image.path())), before, "{ctx}");
        }

        // The disk is well again: the same transactions commit, the loser now
        // loses for good, and nothing of the failed attempt is left.
        drop(faults);
        let outcomes = tree.commit_together(&mut txns);
        assert!(
            matches!(outcomes[..], [Ok(_), Ok(_), Err(Error::WriteConflict), Ok(_)]),
            "{outcomes:?}, {ctx}"
        );
        let after = owned(&[("ka", "new"), ("kb", "b"), ("kc", "c")]);
        assert_eq!(live(&tree), after, "{ctx}");
        drop((txns, tree));
        assert_eq!(live(&open(dir.path())), after, "{ctx}");
    }
}

/// The same with the members on threads of their own: each gets the error, and
/// the next commits go through.
#[test]
fn every_waiting_thread_gets_the_error() {
    let dir = tempfile::tempdir().unwrap();
    let tree = open(dir.path());
    let mut txns: Vec<_> = (0..8).map(|i| putting(&tree, &format!("k{i}"), "v")).collect();
    first_leader_waits_for(&tree, 8, || {});
    let faults = inject(&wal_path(dir.path()), |step| (step == Step::Sync).then_some(FULL?));
    for outcome in commit_on_threads(&tree, &mut txns) {
        assert!(is_disk_full(&outcome.unwrap_err()));
    }
    assert!(live(&tree).is_empty());
    drop(faults);
    for outcome in commit_on_threads(&tree, &mut txns) {
        outcome.unwrap();
    }
    assert_eq!(live(&tree).len(), 8);
}

/// A transaction that failed keeps its snapshot's hold, so that a commit since
/// is still remembered when it is tried again, however many followed it.
#[test]
fn a_failed_member_tried_again_still_conflicts() {
    let dir = tempfile::tempdir().unwrap();
    let tree = open(dir.path());
    let mut txns = [putting(&tree, "ka", "1"), putting(&tree, "kb", "1")];
    let faults = inject(&wal_path(dir.path()), |step| (step == Step::Append).then_some(FULL?));
    assert!(tree.commit_together(&mut txns).iter().all(|o| o.is_err()));
    drop(faults);
    put_kv(&tree, b"kb", b"2");
    for i in 0..20 {
        put_kv(&tree, format!("kx{i}").as_bytes(), b"x");
    }
    let outcomes = tree.commit_together(&mut txns);
    assert!(matches!(outcomes[..], [Ok(_), Err(Error::WriteConflict)]), "{outcomes:?}");
    assert_eq!(live(&tree)[..2], owned(&[("ka", "1"), ("kb", "2")]));
}

/// While a failed flush can't be completed no commit is accepted. Each one in
/// the queue finds out for itself, and none is left waiting.
#[test]
fn a_queue_whose_leaders_cannot_start_drains() {
    let dir = tempfile::tempdir().unwrap();
    let tree = open(dir.path());
    put_kv(&tree, b"ka", b"a");
    fail_at(&tree, FailPoint::WriteSst);
    tree.flush().unwrap_err();
    let mut txns: Vec<_> = (0..8).map(|i| putting(&tree, &format!("k{i}"), "v")).collect();
    for outcome in tree.commit_together(&mut txns) {
        assert!(is_disk_full(&outcome.unwrap_err()));
    }
    for outcome in commit_on_threads(&tree, &mut txns) {
        assert!(is_disk_full(&outcome.unwrap_err()));
    }
    assert!(!tree.commit_queue.has_leader() && tree.commit_queue.waiting() == 0);
    tree.set_fail_hook(None);
    for outcome in commit_on_threads(&tree, &mut txns) {
        outcome.unwrap();
    }
    assert_eq!(live(&tree).len(), 9);
}
