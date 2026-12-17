//! Every combination of a failed WAL write or fsync with a failed repair and a
//! failed replacement, checked against a model of what was acknowledged: live,
//! after a reopen, and after a crash at each step on the way.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};

use super::failed_flush::{config, disk_full, get, scan, try_put};
use super::wal_failure::{FULL, copy_tree, full_after, says_unknown};
use super::*;
use crate::lsm::pause::FailPoint;
use crate::wal::faults::{Step, inject};

/// What makes the commit fail. `written` is how much of its batch gets out.
#[derive(Debug, Clone, Copy)]
enum First {
    Append { written: usize },
    Sync,
}

/// What then goes wrong with cutting it off.
#[derive(Debug, Clone, Copy)]
enum Cut {
    Works,
    FailsOnce(Step),
    Fails(Step),
}

/// What goes wrong with replacing the WAL, until the disk works again.
#[derive(Debug, Clone, Copy)]
enum Replace {
    Works,
    Wal(Step),
    Flush(FailPoint),
}

#[derive(Debug, Clone, Copy)]
struct Case {
    first: First,
    cut: Cut,
    replace: Replace,
    sync_on_commit: bool,
    rows_before: bool,
}

type Model = BTreeMap<String, String>;

struct Run {
    case: Case,
    dir: tempfile::TempDir,
    tree: Arc<LsmTree>,
    acked: Model,
    /// The key of a failed commit whose error said nobody knows its outcome.
    unknown: Option<&'static str>,
}

impl Run {
    fn config(case: Case, dir: &Path) -> LsmConfig {
        let mut cfg = config(dir);
        cfg.sync_on_commit = case.sync_on_commit;
        cfg
    }

    /// Commit, and hold the tree to its answer.
    fn put(&mut self, key: &'static str, value: &str) -> Result<()> {
        let result = try_put(&self.tree, key, value.as_bytes());
        match &result {
            Ok(_) => {
                self.acked.insert(key.to_owned(), value.to_owned());
            }
            Err(e) if says_unknown(e) => {
                assert!(
                    self.unknown.replace(key).is_none(),
                    "only one can be in doubt"
                );
            }
            Err(_) => {}
        }
        self.check_live();
        result.map(|_| ())
    }

    fn check_live(&self) {
        assert_eq!(contents(&self.tree), self.acked, "live, {:?}", self.case);
    }

    /// Reopen a copy of the files as they are now, as after a crash.
    fn check_crash(&self, when: &str) {
        let image = tempfile::tempdir().unwrap();
        copy_tree(self.dir.path(), image.path());
        check_reopened(self.case, image.path(), &self.acked, self.unknown, when);
    }
}

fn contents(tree: &LsmTree) -> Model {
    let text = |b: Bytes| String::from_utf8(b.to_vec()).unwrap();
    scan(tree)
        .into_iter()
        .map(|(k, v)| (text(k), text(v)))
        .collect()
}

/// Open the store in `dir`: it holds exactly `acked`, plus perhaps the commit
/// `in_doubt`.
fn check_found(
    case: Case,
    dir: &Path,
    acked: &Model,
    in_doubt: Option<&str>,
    when: &str,
) -> Arc<LsmTree> {
    let tree = LsmTree::open(Run::config(case, dir)).unwrap();
    let mut found = contents(&tree);
    if let Some(key) = in_doubt {
        found.remove(key);
    }
    assert_eq!(&found, acked, "reopened {when}, {case:?}");
    tree
}

/// [`check_found`], and a commit made there survives another reopen, which
/// finds the same again.
fn check_reopened(case: Case, dir: &Path, acked: &Model, in_doubt: Option<&str>, when: &str) {
    let tree = check_found(case, dir, acked, in_doubt, when);
    let expected = contents(&tree);
    put_kv(&tree, b"z", b"later");
    drop(tree);
    let tree = LsmTree::open(Run::config(case, dir)).unwrap();
    assert_eq!(contents(&tree), expected, "reopened twice {when}, {case:?}");
    assert!(get(&tree, b"z").is_some(), "{when}, {case:?}");
}

fn run(case: Case) {
    let dir = tempfile::tempdir().unwrap();
    let wal = dir.path().join("wal.log");
    let tree = LsmTree::open(Run::config(case, dir.path())).unwrap();
    let mut run = Run {
        case,
        dir,
        tree,
        acked: Model::new(),
        unknown: None,
    };
    if case.rows_before {
        // Some of it in an SST, some in the WAL, one key in both.
        run.put("ka", "old").unwrap();
        run.put("kb", "b").unwrap();
        run.tree.flush().unwrap();
        run.put("ka", "new").unwrap();
    }

    let broken = Arc::new(AtomicBool::new(true));
    let cut_failed = AtomicBool::new(false);
    // The files are copied at each step of the failing commit. How its WAL
    // replacement then fails makes no difference to most of the copies, so one
    // way each is enough.
    let committing = Arc::new(AtomicBool::new(matches!(
        case.replace,
        Replace::Works | Replace::Flush(FailPoint::SyncWalDir)
    )));
    let images = Arc::new(parking_lot::Mutex::new(Vec::new()));
    let _faults = {
        let (broken, images) = (Arc::clone(&broken), Arc::clone(&images));
        let committing = Arc::clone(&committing);
        let dir = run.dir.path().to_path_buf();
        inject(&wal, move |step| {
            if !broken.load(Ordering::SeqCst) {
                return None;
            }
            if committing.load(Ordering::SeqCst) {
                let image = tempfile::tempdir().unwrap();
                copy_tree(&dir, image.path());
                images.lock().push((step, image));
            }
            match (step, case.first, case.cut, case.replace) {
                (Step::Append, First::Append { written }, ..) => full_after(written),
                (Step::Sync, First::Sync, ..) => FULL,
                (_, _, Cut::Fails(at), _) if at == step => FULL,
                (_, _, Cut::FailsOnce(at), _) if at == step => {
                    if cut_failed.swap(true, Ordering::SeqCst) {
                        None
                    } else {
                        FULL
                    }
                }
                (_, _, _, Replace::Wal(at)) if at == step => FULL,
                _ => None,
            }
        })
    };
    if let Replace::Flush(point) = case.replace {
        let broken = Arc::clone(&broken);
        run.tree.set_fail_hook(Some(Arc::new(move |at| {
            if at == point && broken.load(Ordering::SeqCst) {
                Err(disk_full())
            } else {
                Ok(())
            }
        })));
    }

    let acked_before = run.acked.clone();
    run.put("kfailed", "x").unwrap_err();
    committing.store(false, Ordering::SeqCst);
    // The doubt is only ever there if neither repair worked.
    let can_know = matches!(case.cut, Cut::Works) || matches!(case.replace, Replace::Works);
    assert!(!(can_know && run.unknown.is_some()), "{case:?}");
    // A crash while the commit was failing: it may be there or not, whole.
    for (step, image) in images.lock().drain(..) {
        let when = format!("after a crash at {step:?}");
        check_found(case, image.path(), &acked_before, Some("kfailed"), &when);
    }
    run.check_crash("after the failure");

    // The disk is still broken. Every further write fails, or is really there.
    let _ = run.put("kc", "c");
    let _ = run.tree.flush();
    run.check_live();
    run.check_crash("after more writes on a broken disk");

    broken.store(false, Ordering::SeqCst);
    run.put("kd", "d").unwrap();
    // The WAL holding it has been replaced, or it was cut off since.
    run.unknown = None;
    run.check_crash("after the recovery");
    run.put("ka", "newest").unwrap();
    run.tree.flush().unwrap();
    run.put("kfailed", "at last").unwrap();

    let Run {
        dir, tree, acked, ..
    } = run;
    drop(tree);
    check_reopened(case, dir.path(), &acked, None, "at the end");
}

fn run_all(sync_on_commit: bool, rows_before: bool) {
    // (A write that fails with nothing written is in `wal_failure`.)
    let mut firsts = vec![First::Append {
        written: usize::MAX,
    }];
    if rows_before {
        firsts.push(First::Append { written: 25 });
    }
    if sync_on_commit {
        firsts.push(First::Sync);
    }
    let cuts = [
        Cut::Works,
        Cut::FailsOnce(Step::Cut),
        Cut::FailsOnce(Step::CutSync),
        Cut::Fails(Step::Cut),
        Cut::Fails(Step::CutSync),
    ];
    let replaces = [
        Replace::Works,
        Replace::Wal(Step::FreshWrite),
        Replace::Wal(Step::FreshSync),
        Replace::Flush(FailPoint::WriteSst),
        Replace::Flush(FailPoint::ResetWal),
        Replace::Flush(FailPoint::InstallWal),
        Replace::Flush(FailPoint::SyncWalDir),
    ];
    for &first in &firsts {
        for cut in cuts {
            for replace in replaces {
                // A write that is cut off at once leaves nothing to replace.
                if matches!(
                    (first, cut, replace),
                    (
                        First::Append { .. },
                        Cut::Works,
                        Replace::Wal(_) | Replace::Flush(_)
                    )
                ) {
                    continue;
                }
                run(Case {
                    first,
                    cut,
                    replace,
                    sync_on_commit,
                    rows_before,
                });
            }
        }
    }
}

#[test]
fn every_failure_with_fsync_and_rows() {
    run_all(true, true);
}

#[test]
fn every_failure_with_fsync_on_an_empty_tree() {
    run_all(true, false);
}

#[test]
fn every_failure_without_fsync() {
    run_all(false, true);
}
