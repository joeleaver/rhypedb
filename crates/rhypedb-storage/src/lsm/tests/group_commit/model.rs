//! Random transactions on several threads, with flushes, compactions,
//! snapshots and failing disks among them. What each thread saw is written
//! down, and checked afterwards against a model that commits the same
//! transactions one by one, in the order of their versions.

use std::collections::BTreeMap;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::*;
use crate::lsm::tests::range_delete::model::{Key, Model, Op, OpenTxn, random_key, random_range};
use crate::lsm::tests::wal_failure::{full_after, says_unknown};

const THREADS: u64 = 6;
const TXNS_PER_THREAD: usize = 60;

type Rows = BTreeMap<Key, Bytes>;

/// Every row of a tree at `at`.
fn all_rows(tree: &LsmTree, at: &ReadSnapshot) -> Rows {
    // Copied out: on Windows a mapped file can't be replaced, and these are kept.
    let rows = tree.scan_prefix_at(at, b"").unwrap();
    rows.into_iter().map(|(k, v)| (k.to_vec(), Bytes::copy_from_slice(&v))).collect()
}

/// What one thread did and saw.
#[derive(Default)]
struct Seen {
    committed: Vec<(u64, OpenTxn)>,
    conflicted: Vec<OpenTxn>,
    /// Failed for good, with an error of the disk.
    failed: Vec<OpenTxn>,
    /// All rows at a version.
    reads: Vec<(u64, Rows)>,
}

fn random_txn(tree: &LsmTree, rng: &mut StdRng, unique: &mut u64) -> OpenTxn {
    let mut open = OpenTxn { txn: tree.begin_txn(), ops: vec![], guards: vec![] };
    for _ in 0..rng.random_range(1..5) {
        match rng.random_range(0..20) {
            0..12 => {
                *unique += 1;
                let (key, value) = (random_key(rng), Bytes::from(unique.to_be_bytes().to_vec()));
                let unchecked = rng.random_bool(0.1);
                if unchecked {
                    tree.put_unchecked(&mut open.txn, &key, value.clone()).unwrap();
                } else {
                    tree.put(&mut open.txn, &key, value.clone()).unwrap();
                }
                open.ops.push(Op::Write { key, value: Some(value), unchecked });
            }
            12..15 => {
                let key = random_key(rng);
                tree.delete(&mut open.txn, &key).unwrap();
                open.ops.push(Op::Write { key, value: None, unchecked: false });
            }
            15 => {
                let (a, b) = random_range(rng);
                tree.delete_range(&mut open.txn, &a, &b).unwrap();
                open.ops.push(Op::Range(a, b));
            }
            _ => {
                let key = random_key(rng);
                open.txn.record_read_guard(Bytes::copy_from_slice(&key));
                open.guards.push(key);
            }
        }
    }
    open
}

fn commit_randomly(tree: &LsmTree, seed: u64) -> Seen {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut unique = seed << 32;
    let mut seen = Seen::default();
    for _ in 0..TXNS_PER_THREAD {
        let mut open = random_txn(tree, &mut rng, &mut unique);
        if rng.random_bool(0.2) {
            let at = tree.read_snapshot();
            seen.reads.push((at.version(), all_rows(tree, &at)));
        }
        let mut tries = rng.random_range(1..4);
        loop {
            tries -= 1;
            match tree.commit(&mut open.txn) {
                Ok(version) => {
                    assert!(tree.read_snapshot().version() >= version, "own commit unseen");
                    if !(open.final_writes().is_empty() && open.ranges().is_empty()) {
                        seen.committed.push((version, open));
                    }
                }
                Err(Error::WriteConflict) => seen.conflicted.push(open),
                Err(e @ Error::Io(_)) if tries == 0 || says_unknown(&e) => seen.failed.push(open),
                Err(Error::Io(_)) => continue,
                Err(e) => panic!("{e}"),
            }
            break;
        }
    }
    seen
}

struct Outcomes {
    commits: usize,
    syncs: u64,
    conflicts: usize,
    failures: usize,
}

fn run(seed: u64, failing: bool) -> Outcomes {
    let dir = tempfile::tempdir().unwrap();
    let copies = tempfile::tempdir().unwrap();
    let config = |dir: &Path| LsmConfig {
        memtable_flush_size: if seed.is_multiple_of(2) { 2048 } else { usize::MAX },
        compact_trigger_ssts: 3,
        ..config(dir)
    };
    let tree = LsmTree::open(config(dir.path())).unwrap();
    // As in the single-threaded model: no spurious conflict for the first
    // range delete of the process.
    tree.txn_manager().start_key_log();

    let armed = Arc::new(AtomicBool::new(failing));
    let _faults = {
        let armed = Arc::clone(&armed);
        let rng = Mutex::new(StdRng::seed_from_u64(seed));
        inject(&wal_path(dir.path()), move |step| {
            let mut rng = rng.lock();
            let odds = match step {
                // Slow, as a disk is, so that groups form on a tmpfs too.
                Step::Sync => {
                    thread::sleep(Duration::from_micros(300));
                    0.05
                }
                Step::Append => 0.05,
                _ => 0.3,
            };
            let fails = armed.load(Ordering::SeqCst) && rng.random_bool(odds);
            fails.then(|| full_after(rng.random_range(0..400)).unwrap())
        })
    };

    let busy = AtomicBool::new(true);
    let mut seen = Seen::default();
    let mut snapshots = 0;
    thread::scope(|s| {
        let (tree, busy, copies) = (&tree, &busy, copies.path());
        let committers: Vec<_> = (0..THREADS)
            .map(|t| s.spawn(move || commit_randomly(tree, seed * THREADS + t + 1)))
            .collect();
        let janitor = s.spawn(move || {
            let mut rng = StdRng::seed_from_u64(!seed);
            let mut taken = Vec::new();
            while busy.load(Ordering::SeqCst) {
                // Any of these may fail while the WAL can't be replaced.
                match rng.random_range(0..8) {
                    0..3 => drop(tree.flush()),
                    3 => drop(tree.compact_tiered()),
                    4 => {
                        let to = copies.join(taken.len().to_string());
                        let published = tree.read_snapshot().version();
                        if tree.snapshot_to(&to).is_ok() {
                            taken.push((to, published));
                        } else {
                            let _ = std::fs::remove_dir_all(&to);
                        }
                    }
                    _ => thread::sleep(Duration::from_millis(1)),
                }
            }
            taken
        });
        for committer in committers {
            let theirs = committer.join().unwrap();
            seen.committed.extend(theirs.committed);
            seen.conflicted.extend(theirs.conflicted);
            seen.failed.extend(theirs.failed);
            seen.reads.extend(theirs.reads);
        }
        busy.store(false, Ordering::SeqCst);
        for (copy, published) in janitor.join().unwrap() {
            let copy = LsmTree::open(config(&copy)).unwrap();
            let at = copy.read_snapshot();
            assert!(at.version() >= published, "a copy without an acknowledged commit");
            seen.reads.push((at.version(), all_rows(&copy, &at)));
            snapshots += 1;
        }
    });
    assert!(!tree.commit_queue.has_leader() && tree.commit_queue.waiting() == 0);

    // The disk is well again, and one more commit settles what is in the WAL.
    armed.store(false, Ordering::SeqCst);
    let mut last = random_txn(&tree, &mut StdRng::seed_from_u64(seed), &mut 0);
    let key = b"o:last".to_vec();
    let value = Bytes::from_static(b"last");
    tree.put_unchecked(&mut last.txn, &key, value.clone()).unwrap();
    last.ops.push(Op::Write { key, value: Some(value), unchecked: true });
    let version = tree.commit(&mut last.txn).unwrap();
    seen.committed.push((version, last));
    let at = tree.read_snapshot();
    seen.reads.push((at.version(), all_rows(&tree, &at)));
    let syncs = tree.wal_syncs();
    drop(at);

    // Now commit the same one by one.
    let ctx = format!("(seed {seed}, failing {failing}, {snapshots} snapshots)");
    seen.committed.sort_by_key(|(version, _)| *version);
    let mut model = Model::default();
    for (version, txn) in &seen.committed {
        assert!(model.commits.last().is_none_or(|c| c.version < *version), "{version} twice {ctx}");
        assert!(!txn.must_conflict(&model.commits), "{version} missed a conflict {ctx}");
        model.commit(*version, txn);
    }
    for txn in &seen.conflicted {
        // (Which commits were there by then isn't known, so this is only that
        // some commit since its snapshot, if any, justifies it.)
        assert!(txn.must_conflict(&model.commits), "a needless conflict {ctx}");
    }
    for (version, rows) in &seen.reads {
        assert_eq!(*rows, model.live_at(*version), "at {version} {ctx}");
    }
    let outcomes = Outcomes {
        commits: seen.committed.len(),
        syncs,
        conflicts: seen.conflicted.len(),
        failures: seen.failed.len(),
    };
    drop((seen, tree));
    let tree = LsmTree::open(config(dir.path())).unwrap();
    let at = tree.read_snapshot();
    assert_eq!(all_rows(&tree, &at), model.live_at(u64::MAX), "after a reopen {ctx}");
    outcomes
}

#[test]
fn concurrent_commits_match_a_model_that_commits_one_by_one() {
    let mut total = Outcomes { commits: 0, syncs: 0, conflicts: 0, failures: 0 };
    for seed in 0..12 {
        for failing in [false, true] {
            let outcomes = run(seed, failing);
            assert!(failing || outcomes.failures == 0);
            total.commits += outcomes.commits;
            total.syncs += outcomes.syncs;
            total.conflicts += outcomes.conflicts;
            total.failures += outcomes.failures;
        }
    }
    // All of it must have happened for the comparison to mean anything.
    let Outcomes { commits, syncs, conflicts, failures } = total;
    let ctx = format!("{commits} commits, {syncs} fsyncs, {conflicts} conflicts, {failures} failed");
    assert!(syncs < commits as u64 * 3 / 4 && conflicts > 100 && failures > 10, "{ctx}");
}
