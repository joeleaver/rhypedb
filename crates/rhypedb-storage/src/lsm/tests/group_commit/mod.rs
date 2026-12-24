//! Commits that share a WAL fsync (GH #132; see [`crate::lsm::commit`]): how
//! groups form here, what happens when one fails in [`failures`], when its
//! leader panics in [`panics`], and random concurrent runs in [`model`].

mod failures;
mod model;
mod panics;

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

use parking_lot::Mutex;

use super::failed_flush::{config, scan};
use super::*;
use crate::lsm::commit::{MAX_GROUP, MAX_GROUP_BYTES};
use crate::lsm::pause::PausePoint;
use crate::mvcc::Transaction;
use crate::wal::faults::{Step, inject};

/// Longer than any test takes unless it hangs.
const PATIENCE: Duration = Duration::from_secs(60);

fn wal_path(dir: &Path) -> PathBuf {
    dir.join("wal.log")
}

fn open(dir: &Path) -> Arc<LsmTree> {
    LsmTree::open(config(dir)).unwrap()
}

/// A transaction that puts `value` at `key`.
fn putting(tree: &LsmTree, key: &str, value: &str) -> Transaction {
    let mut txn = tree.begin_txn();
    tree.put(&mut txn, key.as_bytes(), Bytes::copy_from_slice(value.as_bytes())).unwrap();
    txn
}

/// Every `k` row, as text.
fn live(tree: &LsmTree) -> Vec<(String, String)> {
    let text = |b: &Bytes| String::from_utf8(b.to_vec()).unwrap();
    scan(tree).iter().map(|(k, v)| (text(k), text(v))).collect()
}

fn owned(rows: &[(&str, &str)]) -> Vec<(String, String)> {
    rows.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()
}

fn wait_until(what: &str, mut done: impl FnMut() -> bool) {
    let start = Instant::now();
    while !done() {
        assert!(start.elapsed() < PATIENCE, "gave up waiting: {what}");
        thread::yield_now();
    }
}

/// Make the first leader from now on wait until `n` commits, its own included,
/// are queued, and then run `then`.
fn first_leader_waits_for(
    tree: &Arc<LsmTree>,
    n: usize,
    then: impl Fn() + Send + Sync + 'static,
) {
    let weak = Arc::downgrade(tree);
    let first = AtomicBool::new(true);
    tree.set_pause_hook(Some(Arc::new(move |at| {
        if at == PausePoint::GroupBeforeGather && first.swap(false, Ordering::SeqCst) {
            let tree = weak.upgrade().unwrap();
            wait_until("a full group", || tree.commit_queue.waiting() >= n);
            then();
        }
    })));
}

/// Commit each of `txns` on a thread of its own.
fn commit_on_threads(tree: &LsmTree, txns: &mut [Transaction]) -> Vec<Result<u64>> {
    thread::scope(|s| {
        let threads: Vec<_> =
            txns.iter_mut().map(|txn| s.spawn(move || tree.commit(txn))).collect();
        threads.into_iter().map(|t| t.join().unwrap()).collect()
    })
}

/// Sixteen threads, one write, one fsync, and every commit is there afterwards.
#[test]
fn commits_that_arrive_together_share_one_fsync() {
    let dir = tempfile::tempdir().unwrap();
    let tree = open(dir.path());
    let steps = Arc::new(Mutex::new(Vec::new()));
    let seen = Arc::clone(&steps);
    let _steps = inject(&wal_path(dir.path()), move |step| {
        seen.lock().push(step);
        None
    });
    let mut txns: Vec<_> = (0..16).map(|i| putting(&tree, &format!("k{i:02}"), "v")).collect();
    first_leader_waits_for(&tree, 16, || {});
    let mut versions: Vec<u64> =
        commit_on_threads(&tree, &mut txns).into_iter().map(|r| r.unwrap()).collect();

    assert_eq!(*steps.lock(), [Step::Append, Step::Sync]);
    assert_eq!(tree.wal_syncs(), 1);
    versions.sort_unstable();
    assert_eq!(versions, (1..=16).collect::<Vec<u64>>(), "each has a version of its own");
    assert!(!tree.commit_queue.has_leader() && tree.commit_queue.waiting() == 0);
    let rows: Vec<_> = (0..16).map(|i| (format!("k{i:02}"), "v".to_string())).collect();
    assert_eq!(live(&tree), rows);
    drop((txns, tree));
    assert_eq!(live(&open(dir.path())), rows);
}

/// Until the fsync has returned no reader sees any of the group, a transaction
/// begun meanwhile doesn't either, and no caller has an answer: not a member's,
/// and not that of a commit that lost to a member, which would tell of it.
#[test]
fn nothing_of_a_group_shows_before_its_fsync() {
    let dir = tempfile::tempdir().unwrap();
    let tree = open(dir.path());
    put_kv(&tree, b"ka", b"old");
    let mut txns = [
        putting(&tree, "ka", "first"),
        putting(&tree, "ka", "second"),
        putting(&tree, "kb", "b"),
    ];
    first_leader_waits_for(&tree, 3, || {});
    let answered = Arc::new(AtomicUsize::new(0));
    let looked = Arc::new(AtomicBool::new(false));
    let _look = {
        let (weak, answered, looked) =
            (Arc::downgrade(&tree), Arc::clone(&answered), Arc::clone(&looked));
        inject(&wal_path(dir.path()), move |step| {
            if step == Step::Sync {
                // Long enough for a thread answered too early to say so.
                thread::sleep(Duration::from_millis(50));
                let tree = weak.upgrade().unwrap();
                assert_eq!(live(&tree), owned(&[("ka", "old")]));
                assert_eq!(tree.begin_txn().snapshot_version(), 1);
                assert_eq!(answered.load(Ordering::SeqCst), 0);
                looked.store(true, Ordering::SeqCst);
            }
            None
        })
    };
    let outcomes: Vec<_> = thread::scope(|s| {
        let threads: Vec<_> = txns
            .iter_mut()
            .map(|txn| {
                let (tree, answered) = (&tree, &answered);
                s.spawn(move || {
                    let outcome = tree.commit(txn);
                    answered.fetch_add(1, Ordering::SeqCst);
                    outcome
                })
            })
            .collect();
        threads.into_iter().map(|t| t.join().unwrap()).collect()
    });
    assert!(looked.load(Ordering::SeqCst));
    let lost = outcomes.iter().filter(|o| matches!(o, Err(Error::WriteConflict))).count();
    assert_eq!((lost, outcomes.iter().filter(|o| o.is_ok()).count()), (1, 2));
}

/// Members commit in queue order: the first to claim a key wins, whether the
/// other wrote it, deleted a range with it, or only relied on it, and versions
/// leave no gap for the losers.
#[test]
fn the_first_member_to_commit_wins() {
    let dir = tempfile::tempdir().unwrap();
    let tree = open(dir.path());
    let mut writer = putting(&tree, "kc", "1");
    let mut same_key = putting(&tree, "kc", "2");
    tree.put(&mut same_key, b"kother", Bytes::from_static(b"never")).unwrap();
    let mut relies = putting(&tree, "kd", "never");
    relies.record_read_guard(Bytes::from_static(b"kc"));
    let mut range = tree.begin_txn();
    tree.delete_range(&mut range, b"kb", b"kd").unwrap();
    let mut other_range = putting(&tree, "ke", "5");
    tree.delete_range(&mut other_range, b"kx", b"kz").unwrap();
    let in_that_range = putting(&tree, "ky", "never");
    // Lost only to a loser, which is to say to nobody.
    let past_a_loser = putting(&tree, "kother", "7");
    tree.put(&mut writer, b"ka", Bytes::from_static(b"1")).unwrap();

    let mut txns =
        [writer, same_key, relies, range, other_range, in_that_range, past_a_loser];
    let outcomes = tree.commit_together(&mut txns);
    let versions: Vec<Option<u64>> = outcomes
        .into_iter()
        .map(|o| match o {
            Ok(version) => Some(version),
            Err(Error::WriteConflict) => None,
            Err(e) => panic!("{e}"),
        })
        .collect();
    // (The store was marked before its first range delete, which takes no version.)
    assert_eq!(versions, [Some(1), None, None, None, Some(2), None, Some(3)]);
    assert_eq!(tree.wal_syncs(), 1);
    let rows = owned(&[("ka", "1"), ("kc", "1"), ("ke", "5"), ("kother", "7")]);
    assert_eq!(live(&tree), rows);
    drop((txns, tree));
    assert_eq!(live(&open(dir.path())), rows);
}

/// A commit that lost to one already durable depends on nothing in the group.
/// If all of them have, nothing is written.
#[test]
fn losers_to_a_durable_commit_cost_no_fsync() {
    let dir = tempfile::tempdir().unwrap();
    let tree = open(dir.path());
    let mut stale = [putting(&tree, "ka", "x"), putting(&tree, "ka", "y")];
    let mut mixed = [putting(&tree, "ka", "z"), putting(&tree, "kb", "b")];
    put_kv(&tree, b"ka", b"a");
    for outcome in tree.commit_together(&mut stale) {
        assert!(matches!(outcome, Err(Error::WriteConflict)));
    }
    assert_eq!(tree.wal_syncs(), 1);
    let outcomes = tree.commit_together(&mut mixed);
    assert!(matches!(outcomes[..], [Err(Error::WriteConflict), Ok(2)]), "{outcomes:?}");
    assert_eq!(tree.wal_syncs(), 2);
    assert_eq!(live(&tree), owned(&[("ka", "a"), ("kb", "b")]));
}

/// Alone, a commit leads at once, whatever came before it, and the queue is
/// left as it was found: each costs its own write and fsync, and no waiting.
#[test]
fn a_lone_commit_leads_at_once() {
    let dir = tempfile::tempdir().unwrap();
    let tree = open(dir.path());
    let queued = Arc::new(Mutex::new(Vec::new()));
    let (weak, seen) = (Arc::downgrade(&tree), Arc::clone(&queued));
    tree.set_pause_hook(Some(Arc::new(move |at| {
        if at == PausePoint::GroupBeforeGather {
            seen.lock().push(weak.upgrade().unwrap().commit_queue.waiting());
        }
    })));
    for i in 1..=20u64 {
        put_kv(&tree, format!("k{i}").as_bytes(), b"v");
        assert_eq!(tree.wal_syncs(), i);
        assert!(!tree.commit_queue.has_leader() && tree.commit_queue.waiting() == 0);
    }
    assert_eq!(*queued.lock(), [1; 20]);
}

/// Without an fsync to share a commit never queues.
#[test]
fn commits_that_do_not_fsync_never_queue() {
    let dir = tempfile::tempdir().unwrap();
    let no_sync = LsmConfig { sync_on_commit: false, ..config(dir.path()) };
    let trees = [
        LsmTree::open(no_sync).unwrap(),
        LsmTree::open_in_memory(config(Path::new(""))).unwrap(),
    ];
    for tree in trees {
        tree.set_pause_hook(Some(Arc::new(|at| assert_ne!(at, PausePoint::GroupBeforeGather))));
        let mut txns: Vec<_> = (0..8).map(|i| putting(&tree, &format!("k{i}"), "v")).collect();
        for outcome in commit_on_threads(&tree, &mut txns) {
            outcome.unwrap();
        }
        assert_eq!(tree.wal_syncs(), 0);
        assert_eq!(live(&tree).len(), 8);
    }
}

/// A group takes only so many commits, and only so many bytes, but always one:
/// what doesn't fit is the next group's, led by one of its own.
#[test]
fn a_group_is_limited_in_commits_and_bytes() {
    let dir = tempfile::tempdir().unwrap();
    let tree = open(dir.path());
    let sizes = |tree: &Arc<LsmTree>, sizes: &[usize]| {
        let before = tree.wal_syncs();
        let mut txns: Vec<_> = (0..sizes.len())
            .map(|i| putting(tree, &format!("k{i:03}"), &"x".repeat(sizes[i])))
            .collect();
        for outcome in tree.commit_together(&mut txns) {
            outcome.unwrap();
        }
        assert!(!tree.commit_queue.has_leader() && tree.commit_queue.waiting() == 0);
        tree.wal_syncs() - before
    };
    assert_eq!(sizes(&tree, &[1; MAX_GROUP]), 1);
    assert_eq!(sizes(&tree, &[1; MAX_GROUP + 1]), 2);
    assert_eq!(sizes(&tree, &[MAX_GROUP_BYTES / 2 - 100; 2]), 1);
    assert_eq!(sizes(&tree, &[MAX_GROUP_BYTES / 2 + 1; 2]), 2);
    // One larger than the limit goes alone, wherever it stands.
    assert_eq!(sizes(&tree, &[1, MAX_GROUP_BYTES * 2, 1, 1]), 3);
    assert_eq!(live(&tree).len(), MAX_GROUP + 1);
}

/// Commits that queue while a group is written are the next one, and one of
/// their own threads leads it.
#[test]
fn commits_gather_while_an_fsync_is_under_way() {
    let dir = tempfile::tempdir().unwrap();
    let tree = open(dir.path());
    let first = AtomicBool::new(true);
    let weak = Arc::downgrade(&tree);
    let _slow = inject(&wal_path(dir.path()), move |step| {
        if step == Step::Sync && first.swap(false, Ordering::SeqCst) {
            let tree = weak.upgrade().unwrap();
            wait_until("the next group", || tree.commit_queue.waiting() == 7);
        }
        None
    });
    let mut txns: Vec<_> = (0..8).map(|i| putting(&tree, &format!("k{i}"), "v")).collect();
    // Only the first may lead before the others are queued.
    let (head, rest) = txns.split_first_mut().unwrap();
    thread::scope(|s| {
        s.spawn(|| tree.commit(head).unwrap());
        wait_until("the first group", || {
            tree.commit_queue.has_leader() && tree.commit_queue.waiting() == 0
        });
        for outcome in commit_on_threads(&tree, rest) {
            outcome.unwrap();
        }
    });
    assert_eq!(tree.wal_syncs(), 2);
}

/// A flush needs the locks a leader holds, and gets them between two groups
/// however busy the queue is; and the leader's followers hold none it waits for.
#[test]
fn flushes_get_their_turn_among_busy_committers() {
    let dir = tempfile::tempdir().unwrap();
    let tree = open(dir.path());
    let stop = AtomicBool::new(false);
    let (flushed, done) = mpsc::channel();
    thread::scope(|s| {
        for t in 0..8 {
            let (tree, stop) = (&tree, &stop);
            s.spawn(move || {
                for i in 0.. {
                    if stop.load(Ordering::SeqCst) {
                        break;
                    }
                    put_kv(tree, format!("k{t}-{:03}", i % 100).as_bytes(), b"v");
                }
            });
        }
        s.spawn(|| {
            for _ in 0..20 {
                tree.flush().unwrap();
            }
            flushed.send(()).unwrap();
        });
        let in_time = done.recv_timeout(PATIENCE);
        stop.store(true, Ordering::SeqCst);
        in_time.expect("a flush starved");
    });
}

/// The memtable is still flushed when it is full, by the group that fills it.
#[test]
fn a_group_that_fills_the_memtable_flushes_it() {
    let dir = tempfile::tempdir().unwrap();
    let tree =
        LsmTree::open(LsmConfig { memtable_flush_size: 4096, ..config(dir.path()) }).unwrap();
    let mut txns: Vec<_> =
        (0..8).map(|i| putting(&tree, &format!("k{i}"), &"x".repeat(1000))).collect();
    for outcome in tree.commit_together(&mut txns) {
        outcome.unwrap();
    }
    assert_eq!(tree.sst_count(), 1);
    assert_eq!(live(&tree).len(), 8);
}

/// A commit that fills the memtable flushes it only once the next group may go
/// ahead, and once its own snapshot is released, which an inline compaction
/// would otherwise keep old versions for. Queued or not.
#[test]
fn a_commit_flushes_after_it_hands_off_and_releases_its_snapshot() {
    for sync_on_commit in [true, false] {
        let dir = tempfile::tempdir().unwrap();
        let tree = LsmTree::open(LsmConfig {
            memtable_flush_size: 1024,
            sync_on_commit,
            ..config(dir.path())
        })
        .unwrap();
        let at_flush = Arc::new(Mutex::new(Vec::new()));
        let (weak, seen) = (Arc::downgrade(&tree), Arc::clone(&at_flush));
        tree.set_pause_hook(Some(Arc::new(move |at| {
            if at == PausePoint::FlushAfterRotate {
                let tree = weak.upgrade().unwrap();
                let (_, holds) = tree.txn_manager.active_snapshot_stats();
                seen.lock().push((tree.commit_queue.has_leader(), holds));
            }
        })));
        tree.commit(&mut putting(&tree, "k", &"x".repeat(2000))).unwrap();
        assert_eq!(*at_flush.lock(), [(false, 0)], "sync {sync_on_commit}");
    }
}
