//! A failed write or fsync of the WAL, case by case (GH #133): an acknowledged
//! commit survives a reopen, a failed one is never seen again, nothing lands
//! behind a failed write, and the tree recovers by itself.
//! [`wal_failure_matrix`](super::wal_failure_matrix) tries the combinations.

use std::io::ErrorKind;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::time::Duration;

use super::failed_flush::{config, disk_full, fail_at, get, is_disk_full, rows, scan, try_put};
use super::*;
use crate::lsm::pause::FailPoint;
use crate::wal::faults::{Fault, Step, inject};

/// Fail with a full disk, after `written` bytes if the step is a write.
pub(super) fn full_after(written: usize) -> Option<Fault> {
    Some(Fault { kind: ErrorKind::StorageFull, written })
}

pub(super) const FULL: Option<Fault> = Some(Fault { kind: ErrorKind::StorageFull, written: 0 });

/// A hook that fails the steps in `failing` while `armed` is set.
fn failing(
    armed: &Arc<AtomicBool>,
    failing: &'static [Step],
) -> impl Fn(Step) -> Option<Fault> + Send + Sync + 'static {
    let armed = Arc::clone(armed);
    move |step| (armed.load(Ordering::SeqCst) && failing.contains(&step)).then_some(FULL?)
}

pub(super) fn says_unknown(error: &Error) -> bool {
    error.to_string().contains("outcome of this commit is unknown")
}

fn wal_path(dir: &Path) -> PathBuf {
    dir.join("wal.log")
}

fn reopened(dir: &Path) -> Vec<(Bytes, Bytes)> {
    scan(&LsmTree::open(config(dir)).unwrap())
}

/// Both cases reproduced in the issue, and the one after a failed fsync: a
/// commit fails after some or all of its bytes were written, and the tree is
/// closed at once or after further commits.
#[test]
fn a_failed_commit_is_gone_and_later_ones_survive() {
    let steps: [(Step, usize); 4] =
        [(Step::Append, 0), (Step::Append, 30), (Step::Append, usize::MAX), (Step::Sync, 0)];
    for (failing, written) in steps {
        for commits_after in [false, true] {
            let dir = tempfile::tempdir().unwrap();
            let mut acked = vec![("ka", "a1")];
            {
                let tree = LsmTree::open(config(dir.path())).unwrap();
                put_kv(&tree, b"ka", b"a1");
                let len = std::fs::metadata(wal_path(dir.path())).unwrap().len();
                let faults = inject(&wal_path(dir.path()), move |step| {
                    (step == failing).then_some(full_after(written)?)
                });
                let error = try_put(&tree, "kfailed", b"never").unwrap_err();
                assert!(is_disk_full(&error) && !says_unknown(&error), "{error}");
                assert_eq!(std::fs::metadata(wal_path(dir.path())).unwrap().len(), len);
                drop(faults);
                if commits_after {
                    put_kv(&tree, b"kb", b"b1");
                    put_kv(&tree, b"kc", b"c1");
                    acked.extend([("kb", "b1"), ("kc", "c1")]);
                }
                assert_eq!(scan(&tree), rows(&acked));
                // Only a failed fsync costs a new WAL, and only once someone
                // writes: cutting off a failed write repairs the file.
                let replaced = usize::from(failing == Step::Sync && commits_after);
                assert_eq!(tree.sst_count(), replaced);
            }
            assert_eq!(reopened(dir.path()), rows(&acked), "{failing:?} {written} {commits_after}");
        }
    }
}

/// The disk stays full: each write is refused with the real error, makes one
/// attempt and leaves no file behind, and reads go on. Then there is room.
#[test]
fn a_full_disk_refuses_writes_without_filling_up_and_recovers() {
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(config(dir.path())).unwrap();
    put_kv(&tree, b"ka", b"a1");
    let armed = Arc::new(AtomicBool::new(true));
    let steps = Arc::new(AtomicUsize::new(0));
    let full = failing(&armed, &[Step::Append, Step::Sync, Step::Cut, Step::FreshWrite]);
    let counted = Arc::clone(&steps);
    let _faults = inject(&wal_path(dir.path()), move |step| {
        counted.fetch_add(1, Ordering::SeqCst);
        full(step)
    });

    let error = try_put(&tree, "kfailed", b"never").unwrap_err();
    assert!(is_disk_full(&error) && says_unknown(&error), "{error}");
    for _ in 0..20 {
        let before = steps.load(Ordering::SeqCst);
        let error = try_put(&tree, "krefused", b"never").unwrap_err();
        assert!(is_disk_full(&error) && !says_unknown(&error), "{error}");
        // The cut and the fresh WAL, once each; nothing was appended.
        assert_eq!(steps.load(Ordering::SeqCst) - before, 2);
        assert_eq!(scan(&tree), rows(&[("ka", "a1")]));
    }
    assert_eq!(sst_files(dir.path()).len(), 1);
    assert!(!dir.path().join("wal.log.tmp").exists());

    armed.store(false, Ordering::SeqCst);
    put_kv(&tree, b"kb", b"b1");
    drop(tree);
    assert_eq!(reopened(dir.path()), rows(&[("ka", "a1"), ("kb", "b1")]));
}

/// With no rows in memory a flush has nothing to write, but a WAL holding a
/// failed commit must be replaced all the same: by the next write, and before
/// a snapshot copies it.
#[test]
fn a_bad_wal_is_replaced_though_the_memtable_is_empty() {
    for snapshot in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let dst = tempfile::tempdir().unwrap();
        let tree = LsmTree::open(config(dir.path())).unwrap();
        let armed = Arc::new(AtomicBool::new(true));
        let _faults = inject(
            &wal_path(dir.path()),
            failing(&armed, &[Step::Sync, Step::Cut, Step::FreshWrite]),
        );
        assert!(says_unknown(&try_put(&tree, "kfailed", b"never").unwrap_err()));
        assert_eq!(Wal::replay(wal_path(dir.path())).unwrap().len(), 1, "it is in there");
        let mut acked = vec![];
        let left = if snapshot {
            assert!(tree.snapshot_to(&dst.path().join("early")).is_err());
            armed.store(false, Ordering::SeqCst);
            tree.snapshot_to(&dst.path().join("snap")).unwrap();
            dst.path().join("snap")
        } else {
            armed.store(false, Ordering::SeqCst);
            put_kv(&tree, b"ka", b"a1");
            acked.push(("ka", "a1"));
            dir.path().to_path_buf()
        };
        assert_eq!(scan(&tree), rows(&acked));
        drop(tree);
        assert_eq!(reopened(&left), rows(&acked));
    }
}

/// When the failed bytes can't be cut off, the WAL is replaced before the
/// commit returns, and then its outcome is known.
#[test]
fn a_replacement_settles_the_outcome_when_the_cut_fails() {
    for step in [Step::Cut, Step::CutSync] {
        let dir = tempfile::tempdir().unwrap();
        let tree = LsmTree::open(config(dir.path())).unwrap();
        put_kv(&tree, b"ka", b"a1");
        let faults = inject(&wal_path(dir.path()), move |at| {
            (at == Step::Sync || at == step).then_some(FULL?)
        });
        let error = try_put(&tree, "kfailed", b"never").unwrap_err();
        assert!(is_disk_full(&error) && !says_unknown(&error), "{error}");
        assert!(Wal::replay(wal_path(dir.path())).unwrap().is_empty(), "a new WAL");
        drop(faults);
        drop(tree);
        assert_eq!(reopened(dir.path()), rows(&[("ka", "a1")]));
    }
}

/// After a failed fsync the kernel may drop what it could not write, and the
/// file reads back as it was on disk. With `sync_on_commit` off the first fsync
/// is the cut's, and what it loses are acknowledged commits: they must be saved
/// from memory before the failed commit even returns.
#[test]
fn rows_the_kernel_dropped_after_a_failed_fsync_are_saved_from_memory() {
    for sync_on_commit in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = config(dir.path());
        cfg.sync_on_commit = sync_on_commit;
        let tree = LsmTree::open(cfg).unwrap();
        put_kv(&tree, b"ka", b"a1");
        put_kv(&tree, b"kb", b"b1");
        let path = wal_path(dir.path());
        let durable = if sync_on_commit { std::fs::metadata(&path).unwrap().len() } else { 8 };
        let dropped = path.clone();
        let faults = inject(&path, move |step| match step {
            Step::Append if !sync_on_commit => full_after(30),
            Step::Sync | Step::CutSync => {
                use std::io::{Seek, SeekFrom, Write};
                let mut file = std::fs::OpenOptions::new().write(true).open(&dropped).unwrap();
                let len = file.metadata().unwrap().len();
                file.seek(SeekFrom::Start(durable)).unwrap();
                file.write_all(&vec![0; (len - durable) as usize]).unwrap();
                FULL
            }
            _ => None,
        });
        assert!(!says_unknown(&try_put(&tree, "kfailed", b"never").unwrap_err()));
        drop(faults);
        // A crash here already has both rows.
        let image = tempfile::tempdir().unwrap();
        copy_tree(dir.path(), image.path());
        assert_eq!(reopened(image.path()), rows(&[("ka", "a1"), ("kb", "b1")]));
        put_kv(&tree, b"kc", b"c1");
        drop(tree);
        assert_eq!(reopened(dir.path()), rows(&[("ka", "a1"), ("kb", "b1"), ("kc", "c1")]));
    }
}

/// What a crash at this moment would leave: the files as they are, except
/// `LOCK`, which Windows won't let anyone read while it is held.
pub(super) fn copy_tree(from: &Path, to: &Path) {
    std::fs::create_dir_all(to.join("sst")).unwrap();
    for dir in ["", "sst"] {
        for entry in std::fs::read_dir(from.join(dir)).unwrap() {
            let entry = entry.unwrap();
            if entry.file_type().unwrap().is_file() && entry.file_name() != "LOCK" {
                std::fs::copy(entry.path(), to.join(dir).join(entry.file_name())).unwrap();
            }
        }
    }
}

/// A commit already past the check for a bad WAL waits its turn while the one
/// before it leaves the WAL bad. It must not append to it.
#[test]
fn a_commit_queued_behind_the_failing_one_does_not_use_the_bad_wal() {
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(config(dir.path())).unwrap();
    put_kv(&tree, b"ka", b"a1");
    let (reached, at_sync) = mpsc::channel();
    let (go_on, resume) = mpsc::channel::<()>();
    let resume = parking_lot::Mutex::new(resume);
    let first = AtomicBool::new(true);
    // The failing commit stops at its fsync, inside the commit lock, until the
    // other one has had time to queue for that lock.
    let faults = inject(&wal_path(dir.path()), move |step| {
        if step == Step::Sync && first.swap(false, Ordering::SeqCst) {
            reached.send(()).unwrap();
            resume.lock().recv().unwrap();
            return FULL;
        }
        None
    });
    std::thread::scope(|s| {
        let failing = s.spawn(|| try_put(&tree, "kfailed", b"never"));
        at_sync.recv().unwrap();
        let queued = s.spawn(|| try_put(&tree, "kb", b"b1"));
        std::thread::sleep(Duration::from_millis(200));
        go_on.send(()).unwrap();
        assert!(is_disk_full(&failing.join().unwrap().unwrap_err()));
        queued.join().unwrap().unwrap();
    });
    drop(faults);
    assert!(tree.sst_count() >= 1, "the WAL was replaced before `kb` was logged");
    let all = rows(&[("ka", "a1"), ("kb", "b1")]);
    assert_eq!(scan(&tree), all);
    drop(tree);
    assert_eq!(reopened(dir.path()), all);
}

/// A failed transaction can be committed again as it is.
#[test]
fn a_failed_transaction_can_be_committed_again() {
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(config(dir.path())).unwrap();
    let mut txn = tree.begin_txn();
    tree.put(&mut txn, b"ka", Bytes::from_static(b"a1")).unwrap();
    let faults = inject(&wal_path(dir.path()), |step| (step == Step::Sync).then_some(FULL?));
    assert!(tree.commit(&mut txn).is_err());
    drop(faults);
    assert_eq!(get(&tree, b"ka"), None);
    tree.commit(&mut txn).unwrap();
    drop(tree);
    assert_eq!(reopened(dir.path()), rows(&[("ka", "a1")]));
}

/// Opening a store syncs the WAL it recovers before anything is acknowledged
/// behind it. If that fails, reads work and the first write replaces the WAL.
#[test]
fn open_makes_the_recovered_wal_durable_or_replaces_it() {
    let dir = tempfile::tempdir().unwrap();
    let settles = Arc::new(AtomicUsize::new(0));
    let count = |fail: bool| {
        let settles = Arc::clone(&settles);
        settles.store(0, Ordering::SeqCst);
        inject(&wal_path(dir.path()), move |step| {
            if step == Step::Settle {
                settles.fetch_add(1, Ordering::SeqCst);
                return if fail { FULL } else { None };
            }
            None
        })
    };
    {
        let _counting = count(false);
        let tree = LsmTree::open(config(dir.path())).unwrap();
        put_kv(&tree, b"ka", b"a1");
    }
    assert_eq!(settles.load(Ordering::SeqCst), 0, "a new store has nothing to settle");
    let before = std::fs::read(wal_path(dir.path())).unwrap();
    {
        let _counting = count(false);
        drop(LsmTree::open(config(dir.path())).unwrap());
    }
    assert_eq!(settles.load(Ordering::SeqCst), 2, "written back, then synced");
    assert_eq!(std::fs::read(wal_path(dir.path())).unwrap(), before);

    let failing = count(true);
    let tree = LsmTree::open(config(dir.path())).unwrap();
    drop(failing);
    assert_eq!(scan(&tree), rows(&[("ka", "a1")]));
    tree.set_fail_hook(Some(Arc::new(|_| Err(disk_full()))));
    assert!(is_disk_full(&try_put(&tree, "krefused", b"never").unwrap_err()));
    assert_eq!(std::fs::read(wal_path(dir.path())).unwrap(), before, "nothing appended");
    tree.set_fail_hook(None);
    put_kv(&tree, b"kb", b"b1");
    drop(tree);
    assert_eq!(Wal::replay(wal_path(dir.path())).unwrap().len(), 1, "a new WAL, with `kb`");
    let _counting = count(false);
    assert_eq!(reopened(dir.path()), rows(&[("ka", "a1"), ("kb", "b1")]));
}

/// A new WAL whose header was torn (by a crash, or a disk that was full when
/// the store was created) holds nothing, and must not be appended to as it is.
#[test]
fn a_torn_wal_header_is_replaced_at_open() {
    for header in [&b"RHY"[..], &[0; 8], b"garbage that is longer than a header"] {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(wal_path(dir.path()), header).unwrap();
        let tree = LsmTree::open(config(dir.path())).unwrap();
        put_kv(&tree, b"ka", b"a1");
        put_kv(&tree, b"kb", b"b1");
        drop(tree);
        assert_eq!(reopened(dir.path()), rows(&[("ka", "a1"), ("kb", "b1")]));
    }
}

/// The replacement itself fails for a while, at the rename's directory sync:
/// the fresh WAL has the name already, but is not appended to until a flush has
/// completed.
#[test]
fn a_replacement_that_is_not_durable_yet_is_not_used() {
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(config(dir.path())).unwrap();
    put_kv(&tree, b"ka", b"a1");
    let faults = inject(&wal_path(dir.path()), |step| {
        matches!(step, Step::Sync | Step::Cut).then_some(FULL?)
    });
    fail_at(&tree, FailPoint::SyncWalDir);
    // A power failure could still bring the old WAL back.
    assert!(says_unknown(&try_put(&tree, "kfailed", b"never").unwrap_err()));
    assert!(is_disk_full(&try_put(&tree, "krefused", b"never").unwrap_err()));
    assert!(Wal::replay(wal_path(dir.path())).unwrap().is_empty());
    drop(faults);
    tree.set_fail_hook(None);
    put_kv(&tree, b"kb", b"b1");
    drop(tree);
    assert_eq!(reopened(dir.path()), rows(&[("ka", "a1"), ("kb", "b1")]));
}
