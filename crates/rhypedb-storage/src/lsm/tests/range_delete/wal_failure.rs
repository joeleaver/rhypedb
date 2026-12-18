//! A range delete whose WAL write or fsync fails goes the way of any failed
//! commit (GH #133): it is cut off the WAL, never seen again, and commits
//! after it survive a reopen.

use std::sync::atomic::{AtomicUsize, Ordering};

use super::super::failed_flush::{fail_at, is_disk_full, try_put};
use super::super::wal_failure::{full_after, says_unknown};
use super::*;
use crate::lsm::pause::FailPoint;
use crate::wal::faults::{Step, inject};

fn wal_len(dir: &Path) -> u64 {
    std::fs::metadata(dir.join("wal.log")).unwrap().len()
}

fn reopened(dir: &Path) -> Vec<(String, String)> {
    rows(&LsmTree::open(manual_config(dir)).unwrap(), b"k")
}

#[test]
fn a_range_delete_whose_wal_write_fails_is_gone_and_later_ones_survive() {
    let steps: [(Step, usize); 4] =
        [(Step::Append, 0), (Step::Append, 30), (Step::Append, usize::MAX), (Step::Sync, 0)];
    for (failing, written) in steps {
        // The failing commit is the store's first range delete, or a later one.
        for marked_before in [false, true] {
            for commits_after in [false, true] {
                let case = format!("{failing:?} {written} {marked_before} {commits_after}");
                let dir = tempfile::tempdir().unwrap();
                let mut want = vec![("ka", "1"), ("kb", "1"), ("kc", "1"), ("kd", "1"), ("ke", "1")];
                {
                    let tree = LsmTree::open(manual_config(dir.path())).unwrap();
                    for (k, v) in &want {
                        put_kv(&tree, k.as_bytes(), v.as_bytes());
                    }
                    if marked_before {
                        del_range(&tree, b"z", b"zz");
                    }
                    let len = wal_len(dir.path());
                    let faults = inject(&dir.path().join("wal.log"), move |step| {
                        (step == failing).then_some(full_after(written)?)
                    });
                    let mut txn = tree.begin_txn();
                    tree.delete_range(&mut txn, b"kb", b"kd").unwrap();
                    put(&tree, &mut txn, b"kx", b"never");
                    let error = tree.commit(&mut txn).unwrap_err();
                    assert!(!says_unknown(&error), "{case}: {error}");
                    assert_eq!(wal_len(dir.path()), len, "{case}");
                    drop(faults);
                    assert_eq!(rows(&tree, b"k"), pairs(&want), "{case}");
                    if commits_after {
                        let mut txn = tree.begin_txn();
                        tree.delete_range(&mut txn, b"kd", b"kf").unwrap();
                        put(&tree, &mut txn, b"ke", b"2");
                        tree.commit(&mut txn).unwrap();
                        want = vec![("ka", "1"), ("kb", "1"), ("kc", "1"), ("ke", "2")];
                    }
                    assert_eq!(rows(&tree, b"k"), pairs(&want), "{case}");
                }
                assert_eq!(reopened(dir.path()), pairs(&want), "{case}");
            }
        }
    }
}

/// With `sync_on_commit` off, a flush makes the WAL durable before its SSTs
/// are published. If that fsync fails, the flush still replaces the WAL, the
/// only repair, and nothing committed is lost. If the flush fails too, writes
/// are refused, and nothing reaches the bad WAL, until a flush completes.
#[test]
fn a_flush_whose_wal_fsync_fails_goes_on_and_loses_nothing() {
    for flush_fails_too in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let config = || LsmConfig { sync_on_commit: false, ..manual_config(dir.path()) };
        let want = pairs(&[("ka", "1"), ("kc", "1"), ("kd", "1")]);
        {
            let tree = LsmTree::open(config()).unwrap();
            for k in [b"ka", b"kb", b"kc"] {
                put_kv(&tree, k, b"1");
            }
            del_range(&tree, b"kb", b"kc");
            let syncs = Arc::new(AtomicUsize::new(0));
            let counted = Arc::clone(&syncs);
            let faults = inject(&dir.path().join("wal.log"), move |step| {
                (step == Step::Sync).then(|| counted.fetch_add(1, Ordering::SeqCst));
                (step == Step::Sync).then_some(full_after(0)?)
            });
            if flush_fails_too {
                fail_at(&tree, FailPoint::WriteSst);
                assert!(is_disk_full(&tree.flush().unwrap_err()));
                let len = wal_len(dir.path());
                assert!(is_disk_full(&try_put(&tree, "kx", b"never").unwrap_err()));
                assert_eq!(wal_len(dir.path()), len, "nothing appended to the bad WAL");
                tree.set_fail_hook(None);
            }
            tree.flush().unwrap();
            drop(faults);
            assert_eq!(syncs.load(Ordering::SeqCst), 1, "the flush's fsync failed once");
            put_kv(&tree, b"kd", b"1");
            assert_eq!(rows(&tree, b"k"), want);
        }
        assert_eq!(reopened(dir.path()), want, "{flush_fails_too}");
    }
}

/// `open` copies the WAL it recovered to a new file. A range delete in it is
/// copied too, and comes back whichever step of the copy fails; the next
/// write replaces the WAL then.
#[test]
fn a_range_delete_in_the_wal_survives_the_copy_at_open_and_its_failure() {
    const STEPS: [Step; 4] =
        [Step::SettleWrite, Step::SettleSync, Step::SettleRename, Step::SettleSyncDir];
    for failing in [None, Some(0), Some(1), Some(2), Some(3)].map(|i| i.map(|i: usize| STEPS[i])) {
        let dir = tempfile::tempdir().unwrap();
        {
            let tree = LsmTree::open(manual_config(dir.path())).unwrap();
            for k in [b"ka", b"kb", b"kc"] {
                put_kv(&tree, k, b"1");
            }
            del_range(&tree, b"kb", b"kc");
        }
        let want = pairs(&[("ka", "1"), ("kc", "1")]);
        let (reached, replaced) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
        let (counted, fresh) = (Arc::clone(&reached), Arc::clone(&replaced));
        let faults = inject(&dir.path().join("wal.log"), move |step| {
            // `SettleWrite` comes once a buffer: this WAL fits in one.
            STEPS.contains(&step).then(|| counted.fetch_add(1, Ordering::SeqCst));
            (step == Step::FreshWrite).then(|| fresh.fetch_add(1, Ordering::SeqCst));
            (Some(step) == failing).then_some(full_after(20)?)
        });
        let tree = LsmTree::open(manual_config(dir.path())).unwrap();
        let upto = failing.map_or(STEPS.len(), |f| STEPS.iter().position(|s| *s == f).unwrap() + 1);
        assert_eq!(reached.load(Ordering::SeqCst), upto, "{failing:?}");
        assert_eq!(rows(&tree, b"k"), want, "{failing:?}");
        put_kv(&tree, b"kd", b"1");
        // A failed copy leaves the WAL to be replaced, by the first write.
        let replacements = usize::from(failing.is_some());
        assert_eq!(replaced.load(Ordering::SeqCst), replacements, "{failing:?}");
        drop(faults);
        drop(tree);
        let want = pairs(&[("ka", "1"), ("kc", "1"), ("kd", "1")]);
        assert_eq!(reopened(dir.path()), want, "{failing:?}");
    }
}
