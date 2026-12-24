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

/// A commit waits its turn while the one before it leaves the WAL bad. It must
/// not append to it. With sync on it waits in the queue, and first looks at the
/// WAL when it leads. With sync off it is already past its first look, and waits
/// for the commit lock: it has to look again once it has that.
#[test]
fn a_commit_queued_behind_the_failing_one_does_not_use_the_bad_wal() {
    for sync_on_commit in [true, false] {
        let dir = tempfile::tempdir().unwrap();
        let tree = LsmTree::open(LsmConfig { sync_on_commit, ..config(dir.path()) }).unwrap();
        put_kv(&tree, b"ka", b"a1");
        let (reached, at_failure) = mpsc::channel();
        let (go_on, resume) = mpsc::channel::<()>();
        let resume = parking_lot::Mutex::new(resume);
        let failing_step = if sync_on_commit { Step::Sync } else { Step::Append };
        let first = AtomicBool::new(true);
        let first_cut = AtomicBool::new(true);
        // The failing commit stops inside the commit lock until the other one
        // has had time to queue behind it. A failed write that was cut off
        // would leave the WAL good, so the cut fails too.
        let faults = inject(&wal_path(dir.path()), move |step| {
            if step == failing_step && first.swap(false, Ordering::SeqCst) {
                reached.send(()).unwrap();
                resume.lock().recv().unwrap();
                return FULL;
            }
            if step == Step::Cut && first_cut.swap(false, Ordering::SeqCst) {
                return FULL;
            }
            None
        });
        std::thread::scope(|s| {
            let failing = s.spawn(|| try_put(&tree, "kfailed", b"never"));
            at_failure.recv().unwrap();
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

/// A commit's fsync fails, the process dies before it can take the batch off,
/// and the next one reads the batch from the page cache, though it will never
/// reach the disk. Commits acknowledged after that must not depend on it.
#[test]
fn commits_after_a_reopen_survive_the_loss_of_a_batch_that_was_never_synced() {
    use std::io::{Seek, SeekFrom, Write};
    let dir = tempfile::tempdir().unwrap();
    let path = wal_path(dir.path());
    {
        let tree = LsmTree::open(config(dir.path())).unwrap();
        put_kv(&tree, b"ka", b"a1");
        let start = std::fs::metadata(&path).unwrap().len();
        let faults = inject(&path, |step| {
            matches!(step, Step::Sync | Step::Cut | Step::FreshWrite).then_some(FULL?)
        });
        assert!(says_unknown(&try_put(&tree, "kfailed", b"maybe").unwrap_err()));
        drop(faults);
        let end = std::fs::metadata(&path).unwrap().len();
        // The file whose pages were dropped, whatever it is called later.
        let mut never_written = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        drop(tree);

        let tree = LsmTree::open(config(dir.path())).unwrap();
        let mut found = scan(&tree);
        assert_eq!(found, rows(&[("ka", "a1"), ("kfailed", "maybe")]));
        put_kv(&tree, b"kz", b"z1");
        found.extend(rows(&[("kz", "z1")]));
        drop(tree);

        // The power goes: the pages are gone from that file.
        never_written.seek(SeekFrom::Start(start)).unwrap();
        never_written.write_all(&vec![0; (end - start) as usize]).unwrap();
        assert_eq!(reopened(dir.path()), found);
    }
}

/// Opening a store replaces the WAL it recovers with a synced copy. If any step
/// of that fails, reads work, nothing is appended to the WAL, and the first
/// write that can replaces it. A crash at any step loses nothing.
#[test]
fn open_replaces_the_recovered_wal_at_every_failure_and_crash() {
    const STEPS: [Step; 4] =
        [Step::SettleWrite, Step::SettleSync, Step::SettleRename, Step::SettleSyncDir];
    let reached: Arc<parking_lot::Mutex<Vec<Step>>> = Arc::default();
    let is_settle = |step: &Step| STEPS.contains(step);
    for failing in [None, Some(0), Some(1), Some(2), Some(3)].map(|i| i.map(|i: usize| STEPS[i])) {
        let dir = tempfile::tempdir().unwrap();
        let path = wal_path(dir.path());
        let inject_here = || {
            reached.lock().clear();
            let (reached, files) = (Arc::clone(&reached), dir.path().to_path_buf());
            inject(&path, move |step| {
                if !is_settle(&step) {
                    return None;
                }
                reached.lock().push(step);
                if Some(step) == failing {
                    // Part of the copy is written when the write fails.
                    let image = tempfile::tempdir().unwrap();
                    copy_tree(&files, image.path());
                    assert_eq!(reopened(image.path()), rows(&[("ka", "a1")]), "{step:?}");
                    return full_after(20);
                }
                None
            })
        };
        {
            let _faults = inject_here();
            let tree = LsmTree::open(config(dir.path())).unwrap();
            assert!(reached.lock().is_empty(), "a new store has nothing to copy");
            put_kv(&tree, b"ka", b"a1");
        }
        let before = std::fs::read(&path).unwrap();
        let faults = inject_here();
        let tree = LsmTree::open(config(dir.path())).unwrap();
        drop(faults);
        let upto = failing.map_or(STEPS.len(), |f| f as usize - STEPS[0] as usize + 1);
        assert_eq!(*reached.lock(), STEPS[..upto]);
        assert_eq!(std::fs::read(&path).unwrap(), before);
        assert!(!dir.path().join("wal.log.tmp").exists());
        assert_eq!(scan(&tree), rows(&[("ka", "a1")]));

        if failing.is_some() {
            tree.set_fail_hook(Some(Arc::new(|_| Err(disk_full()))));
            assert!(is_disk_full(&try_put(&tree, "krefused", b"never").unwrap_err()));
            assert_eq!(std::fs::read(&path).unwrap(), before, "nothing appended");
            tree.set_fail_hook(None);
        }
        put_kv(&tree, b"kb", b"b1");
        drop(tree);
        let logged = Wal::replay(&path).unwrap().len();
        assert_eq!(logged, if failing.is_some() { 1 } else { 2 }, "{failing:?}");
        assert_eq!(reopened(dir.path()), rows(&[("ka", "a1"), ("kb", "b1")]));
    }
}

/// The copy of the WAL at open goes a piece at a time: every acknowledged
/// commit of a WAL many pieces long comes back, a torn batch at its end does
/// not, and the new file holds exactly what replay used.
#[test]
fn open_copies_a_long_wal_whole_up_to_a_torn_batch() {
    let dir = tempfile::tempdir().unwrap();
    let path = wal_path(dir.path());
    let value = "v".repeat(1000);
    let acked: Vec<_> = (0..300).map(|i| (format!("k{i:04}"), value.clone())).collect();
    {
        let tree = LsmTree::open(config(dir.path())).unwrap();
        for (key, value) in &acked {
            put_kv(&tree, key.as_bytes(), value.as_bytes());
        }
    }
    let replayed = std::fs::metadata(&path).unwrap().len();
    assert!(replayed > 4 * 64 * 1024, "{replayed}");
    // A batch cut off half way, as a crash in the middle of a write leaves it.
    let other = dir.path().join("other.wal");
    let mut wal = Wal::open(&other).unwrap();
    let header = wal.end() as usize;
    wal.append_txn(&[(Bytes::from_static(b"ktorn"), Some(Bytes::from(value.clone())))], 9999)
        .unwrap();
    drop(wal);
    let batch = std::fs::read(&other).unwrap()[header..].to_vec();
    let mut file = std::fs::OpenOptions::new().append(true).open(&path).unwrap();
    std::io::Write::write_all(&mut file, &batch[..batch.len() / 2]).unwrap();
    drop(file);

    let tree = LsmTree::open(config(dir.path())).unwrap();
    let expected: Vec<_> = acked.iter().map(|(k, v)| (k.as_str(), v.as_str())).collect();
    assert_eq!(scan(&tree), rows(&expected));
    assert_eq!(std::fs::metadata(&path).unwrap().len(), replayed);
    drop(tree);
    assert_eq!(reopened(dir.path()), rows(&expected));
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
