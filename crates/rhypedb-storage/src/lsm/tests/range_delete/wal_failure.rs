//! A range delete whose WAL write or fsync fails goes the way of any failed
//! commit (GH #133): it is cut off the WAL, never seen again, and commits
//! after it survive a reopen.

use super::super::wal_failure::{full_after, says_unknown};
use super::*;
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
/// only repair, and nothing committed is lost.
#[test]
fn a_flush_whose_wal_fsync_fails_goes_on_and_loses_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let config = || LsmConfig { sync_on_commit: false, ..manual_config(dir.path()) };
    {
        let tree = LsmTree::open(config()).unwrap();
        for k in [b"ka", b"kb", b"kc"] {
            put_kv(&tree, k, b"1");
        }
        del_range(&tree, b"kb", b"kc");
        let faults = inject(&dir.path().join("wal.log"), |step| {
            (step == Step::Sync).then_some(full_after(0)?)
        });
        tree.flush().unwrap();
        drop(faults);
        put_kv(&tree, b"kd", b"1");
        tree.flush().unwrap();
        assert_eq!(rows(&tree, b"k"), pairs(&[("ka", "1"), ("kc", "1"), ("kd", "1")]));
    }
    let tree = LsmTree::open(config()).unwrap();
    assert_eq!(rows(&tree, b"k"), pairs(&[("ka", "1"), ("kc", "1"), ("kd", "1")]));
}
