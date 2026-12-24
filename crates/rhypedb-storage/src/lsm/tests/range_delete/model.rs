//! Seeded runs of concurrent transactions, flushes, compactions, reopens and
//! snapshots against a model that keeps every version of every key, comparing
//! every read path at every snapshot still held.

use std::collections::{BTreeMap, BTreeSet};

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::*;
use crate::lsm::{RangeScanOptions, ScanDirection};
use crate::zone::{CompareOp, FieldPredicate};

const FIELD: u32 = 7;

pub(in crate::lsm::tests) type Key = Vec<u8>;

/// Keys in three spaces: objects (what `live_object_ids` reads), fixed-width
/// ids, and short keys that prefix one another and hold 00 and FF bytes.
pub(in crate::lsm::tests) fn random_key(rng: &mut StdRng) -> Key {
    match rng.random_range(0..3) {
        0 => {
            let mut k = b"o:".to_vec();
            k.extend(rng.random_range(1..3u64).to_be_bytes());
            k.push(b':');
            k.extend(rng.random_range(0..40u64).to_be_bytes());
            k
        }
        1 => {
            let mut k = b"p:".to_vec();
            k.push(rng.random_range(0..2));
            k.extend(rng.random_range(0..60u64).to_be_bytes());
            k
        }
        _ => {
            let mut k = b"v:".to_vec();
            let len = rng.random_range(0..4);
            k.extend((0..len).map(|_| [0x00, b'a', b'b', 0xFF][rng.random_range(0..4)]));
            k
        }
    }
}

/// The spaces whose keys don't prefix one another, as bounded scans need.
const PREFIX_FREE: [&[u8]; 6] =
    [b"o:", b"o:\0\0\0\0\0\0\0\x01:", b"p:", b"p:\0", b"p:\x01", b"p:\x01\0\0\0\0\0\0\0"];
/// (Not one ending in FF: a scan of `K ‖ FF` stops short where `K` is stored too.)
const OTHERS: [&[u8]; 7] = [b"", b"v:", b"v:\0", b"v:\0\0", b"v:a", b"v:ab", b"z"];
/// What a batch of prefix scans may ask for at once. `v:`'s keys prefix one
/// another, which batched reads take since GH #143.
const DISJOINT: [&[u8]; 5] = [b"z", b"o:", b"p:\x01", b"p:\0", b"v:"];

fn random_bound(rng: &mut StdRng) -> Key {
    let mut k = random_key(rng);
    match rng.random_range(0..6) {
        0 => k.truncate(rng.random_range(0..=k.len())),
        1 => k.push(0),
        2 => k.extend([0xFF; 9]),
        _ => {}
    }
    k
}

pub(in crate::lsm::tests) fn random_range(rng: &mut StdRng) -> (Key, Key) {
    let a = random_bound(rng);
    if rng.random_bool(0.1) {
        return (a, vec![]); // Inverted or empty.
    }
    // Mostly within one space, or everything would always be deleted.
    let mut b = random_bound(rng);
    for _ in 0..20 {
        if a < b && a.first() == b.first() {
            break;
        }
        b = random_bound(rng);
    }
    (a, b)
}

#[derive(Clone)]
pub(in crate::lsm::tests) enum Op {
    Write { key: Key, value: Option<Bytes>, unchecked: bool },
    Range(Key, Key),
    EndStatement,
}

pub(in crate::lsm::tests) struct OpenTxn {
    pub(in crate::lsm::tests) txn: Transaction,
    pub(in crate::lsm::tests) ops: Vec<Op>,
    pub(in crate::lsm::tests) guards: Vec<Key>,
}

/// A commit, for predicting conflicts.
pub(in crate::lsm::tests) struct Commit {
    pub(in crate::lsm::tests) version: u64,
    pub(in crate::lsm::tests) written: BTreeSet<Key>,
    pub(in crate::lsm::tests) ranges: Vec<(Key, Key)>,
}

fn holds(range: &(Key, Key), key: &Key) -> bool {
    range.0 <= *key && *key < range.1
}

impl OpenTxn {
    /// The writes left at commit, with whether each is checked.
    pub(in crate::lsm::tests) fn final_writes(&self) -> BTreeMap<Key, (Option<Bytes>, bool)> {
        let mut writes = BTreeMap::new();
        for op in &self.ops {
            match op {
                Op::Write { key, value, unchecked } => {
                    writes.insert(key.clone(), (value.clone(), !unchecked));
                }
                Op::Range(a, b) => writes.retain(|k, _| !holds(&(a.clone(), b.clone()), k)),
                Op::EndStatement => {}
            }
        }
        writes
    }

    pub(in crate::lsm::tests) fn ranges(&self) -> Vec<(Key, Key)> {
        let ranges = self.ops.iter().filter_map(|op| match op {
            Op::Range(a, b) if a < b => Some((a.clone(), b.clone())),
            _ => None,
        });
        ranges.collect()
    }

    pub(in crate::lsm::tests) fn must_conflict(&self, commits: &[Commit]) -> bool {
        let writes = self.final_writes();
        let ranges = self.ranges();
        if writes.is_empty() && ranges.is_empty() {
            return false;
        }
        let checked: Vec<&Key> =
            writes.iter().filter(|(_, w)| w.1).map(|(k, _)| k).chain(&self.guards).collect();
        commits.iter().filter(|c| c.version > self.txn.snapshot_version()).any(|c| {
            checked.iter().any(|k| c.written.contains(*k) || c.ranges.iter().any(|r| holds(r, k)))
                || ranges.iter().any(|r| {
                    c.written.iter().any(|k| holds(r, k))
                        || c.ranges.iter().any(|o| r.0 < o.1 && o.0 < r.1)
                })
        })
    }

    /// What its own reads see, over `base`, the live rows at its snapshot.
    fn view(&self, mut base: BTreeMap<Key, Bytes>) -> BTreeMap<Key, Bytes> {
        let finished = self.ops.iter().rposition(|op| matches!(op, Op::EndStatement)).unwrap_or(0);
        for op in &self.ops[..finished] {
            match op {
                Op::Write { key, value: Some(v), .. } => {
                    base.insert(key.clone(), v.clone());
                }
                Op::Write { key, value: None, .. } => {
                    base.remove(key);
                }
                Op::Range(a, b) => base.retain(|k, _| !holds(&(a.clone(), b.clone()), k)),
                Op::EndStatement => {}
            }
        }
        base
    }
}

#[derive(Default)]
pub(in crate::lsm::tests) struct Model {
    /// Every version of every key, ascending; a range delete is one `None` per
    /// key it found.
    history: BTreeMap<Key, Vec<(u64, Option<Bytes>)>>,
    pub(in crate::lsm::tests) commits: Vec<Commit>,
    /// The highest object id any committed transaction wrote, put or delete,
    /// even if it range-deleted the object itself afterwards.
    highest_object: Option<u64>,
}

impl Model {
    pub(in crate::lsm::tests) fn live_at(&self, version: u64) -> BTreeMap<Key, Bytes> {
        let mut live = BTreeMap::new();
        for (key, versions) in &self.history {
            let newest = versions.iter().rev().find(|(v, _)| *v <= version);
            if let Some((_, Some(value))) = newest {
                live.insert(key.clone(), value.clone());
            }
        }
        live
    }

    pub(in crate::lsm::tests) fn commit(&mut self, version: u64, txn: &OpenTxn) {
        let (writes, ranges) = (txn.final_writes(), txn.ranges());
        for op in &txn.ops {
            if let Op::Write { key, .. } = op {
                let id = crate::idsum::object_key_ids(key).map(|(_, id)| id);
                self.highest_object = self.highest_object.max(id);
            }
        }
        for (key, versions) in &mut self.history {
            if !writes.contains_key(key) && ranges.iter().any(|r| holds(r, key)) {
                versions.push((version, None));
            }
        }
        for (key, (value, _)) in &writes {
            self.history.entry(key.clone()).or_default().push((version, value.clone()));
        }
        self.commits.push(Commit { version, written: writes.into_keys().collect(), ranges });
    }

    /// Whether a reader at `at` may be shown this row by a scan that leaves
    /// point deletes and overwrites to its caller: some version of the key held
    /// this value and no range delete has hidden it.
    fn not_range_deleted(&self, at: u64, key: &Key, value: &Bytes) -> bool {
        let written = self.history[key].iter().find(|(_, v)| v.as_ref() == Some(value)).unwrap().0;
        written <= at
            && !self.commits.iter().any(|c| {
                written < c.version && c.version <= at && c.ranges.iter().any(|r| holds(r, key))
            })
    }
}

fn under(live: &BTreeMap<Key, Bytes>, prefix: &[u8]) -> Vec<(Bytes, Bytes)> {
    let rows = live.iter().filter(|(k, _)| k.starts_with(prefix));
    rows.map(|(k, v)| (Bytes::copy_from_slice(k), v.clone())).collect()
}

/// Compare every read path at `at` with the model.
fn check_reads(
    tree: &LsmTree,
    model: &Model,
    at: &ReadSnapshot,
    rng: &mut StdRng,
    ctx: &str,
) {
    let live = model.live_at(at.version());
    let absent = random_key(rng);
    for key in model.history.keys().chain([&absent]) {
        assert_eq!(tree.get_at(at, key).unwrap().as_ref(), live.get(key), "get_at {key:?} {ctx}");
    }
    // Keys that prefix one another (`v:`) too, since GH #143.
    let batch = model.history.keys().filter(|_| rng.random_bool(0.4));
    let batch: Vec<&[u8]> = batch.map(|k| k.as_slice()).collect();
    for (key, got) in batch.iter().zip(tree.multi_get_at(at, &batch).unwrap()) {
        assert_eq!(got.as_ref(), live.get(*key), "multi_get_at {key:?} {ctx}");
    }

    let many = tree.multi_scan_prefix_at(at, &DISJOINT).unwrap();
    for (prefix, got) in DISJOINT.iter().zip(many) {
        assert_eq!(got, under(&live, prefix), "multi_scan_prefix_at {prefix:?} {ctx}");
    }

    for prefix in PREFIX_FREE.iter().chain(&OTHERS) {
        let want = under(&live, prefix);
        assert_eq!(tree.scan_prefix_at(at, prefix).unwrap(), want, "scan {prefix:?} {ctx}");
        assert_eq!(tree.count_prefix_at(at, prefix).unwrap(), want.len() as u64, "count {ctx}");

        let target = rng.random_range(0..100);
        let predicate = FieldPredicate { field_id: FIELD, op: CompareOp::Ge, target };
        let got = tree.scan_prefix_filtered_at(at, prefix, &predicate).unwrap();
        for (k, v) in &got {
            let kept = model.not_range_deleted(at.version(), &k.to_vec(), v);
            assert!(kept, "filtered scan shows {k:?}, range-deleted, {ctx}");
        }
        // Re-checked, exactly the rows that match: no stale version of a key
        // whose newest is in a block the zone map skipped (GH #144).
        let passes = |v: &Bytes| u64::from_be_bytes(v[..8].try_into().unwrap()) >= target;
        let got: Vec<_> = got.into_iter().filter(|(_, v)| passes(v)).collect();
        let want: Vec<_> = want.iter().filter(|(_, v)| passes(v)).cloned().collect();
        assert_eq!(got, want, "filtered scan {prefix:?} {ctx}");
    }

    for prefix in PREFIX_FREE {
        let mut start = random_bound(rng);
        if !start.starts_with(prefix) || rng.random_bool(0.3) {
            start = prefix.to_vec();
        }
        let mut want = under(&live, prefix);
        want.retain(|(k, _)| k.as_ref() >= start.as_slice());
        let limit = rng.random_range(1..12);
        let got = tree.scan_from_at_limited(at, prefix, &start, limit).unwrap();
        assert_eq!(got, want[..limit.min(want.len())], "limited scan {prefix:?} {ctx}");

        // Chunk by chunk to the end, as a resumable job does.
        let (mut from, mut got) = (start.clone(), Vec::new());
        loop {
            let chunk = tree.scan_chunk_raw(at, prefix, &from, limit).unwrap();
            assert!(chunk.live.len() <= chunk.visited && chunk.visited <= limit, "{ctx}");
            assert_eq!(chunk.visited == 0, chunk.high_water.is_none(), "{ctx}");
            got.extend(chunk.live);
            let (Some(high), true) = (chunk.high_water, chunk.more) else {
                break;
            };
            assert!(high.as_ref() >= from.as_slice() && high.starts_with(prefix), "{ctx}");
            from = [&high, &b"\0"[..]].concat();
        }
        assert_eq!(got, want, "chunks of {limit} {prefix:?} from {start:?} {ctx}");
    }
}

/// `scan_range` over the two prefix-free spaces, both ways, between random
/// bounds: what `txn` sees must be `view`.
fn check_range_scans(
    tree: &LsmTree,
    txn: &Transaction,
    view: &BTreeMap<Key, Bytes>,
    rng: &mut StdRng,
    ctx: &str,
) {
    use std::ops::Bound::{Excluded, Included};
    for _ in 0..4 {
        let mut bound = |whole: &[u8]| loop {
            let b = if rng.random_bool(0.3) { whole.to_vec() } else { random_bound(rng) };
            if !b.starts_with(b"v") {
                return if rng.random_bool(0.5) { Included(b) } else { Excluded(b) };
            }
        };
        let (lower, upper) = (bound(b"o:"), bound(b"q"));
        let (lower, upper) = (lower.as_ref().map(Vec::as_slice), upper.as_ref().map(Vec::as_slice));
        let want = view.iter().filter(|(k, _)| {
            (match lower {
                Included(b) => k.as_slice() >= b,
                Excluded(b) => k.as_slice() > b,
                _ => true,
            }) && match upper {
                Included(b) => k.as_slice() <= b,
                Excluded(b) => k.as_slice() < b,
                _ => true,
            }
        });
        let mut want: Vec<_> =
            want.map(|(k, v)| (Bytes::copy_from_slice(k), v.clone())).collect();
        for direction in [ScanDirection::Forward, ScanDirection::Reverse] {
            let opts = RangeScanOptions { direction, keys_only: false };
            let scan = tree.scan_range(txn, lower, upper, opts).unwrap();
            let got: Vec<_> = scan.map(|row| row.unwrap()).collect();
            assert_eq!(got, want, "scan_range {direction:?} {lower:?}..{upper:?} {ctx}");
            want.reverse();
        }
    }
}

fn check_object_ids(tree: &LsmTree, model: &Model, ctx: &str) {
    let mut want: BTreeMap<u64, Vec<u64>> = BTreeMap::new();
    for key in model.live_at(tree.read_snapshot().version()).keys() {
        if let Some((ty, id)) = crate::idsum::object_key_ids(key) {
            want.entry(ty).or_default().push(id);
        }
    }
    let census = tree.object_id_census().unwrap();
    assert_eq!(census.high_water, model.highest_object, "the highest object id {ctx}");
    let got = census.live;
    assert_eq!(got, tree.live_object_ids().unwrap(), "{ctx}");
    let got: BTreeMap<u64, Vec<u64>> = got
        .into_iter()
        .map(|(ty, ids)| (ty, ids.iter().collect::<Vec<_>>()))
        .filter(|(_, ids)| !ids.is_empty())
        .collect();
    assert_eq!(got, want, "live_object_ids {ctx}");
}

fn check_own_reads(tree: &LsmTree, model: &Model, open: &OpenTxn, rng: &mut StdRng, ctx: &str) {
    let view = open.view(model.live_at(open.txn.snapshot_version()));
    let written = open.ops.iter().filter_map(|op| match op {
        Op::Write { key, .. } => Some(key),
        _ => None,
    });
    for key in model.history.keys().chain(written) {
        let got = tree.get(&open.txn, key).unwrap();
        assert_eq!(got.as_ref(), view.get(key), "own get {key:?} {ctx}");
    }
    for prefix in PREFIX_FREE.iter().chain(&OTHERS) {
        let got = tree.scan_prefix(&open.txn, prefix).unwrap();
        assert_eq!(got, under(&view, prefix), "own scan {prefix:?} {ctx}");
    }
    check_range_scans(tree, &open.txn, &view, rng, ctx);
}

struct Outcomes {
    range_commits: usize,
    conflicts: usize,
}

fn run(seed: u64, dir: Option<&Path>) -> Outcomes {
    let mut rng = StdRng::seed_from_u64(seed);
    let compression = [SstCompression::Lz4, SstCompression::None][rng.random_range(0..2)];
    let config = |dir: &Path| LsmConfig {
        // Some seeds flush and compact by themselves as well.
        memtable_flush_size: if seed.is_multiple_of(3) { 4096 } else { usize::MAX },
        compact_trigger_ssts: 3,
        sync_on_commit: false,
        block_compression: compression,
        zone_extractor: Some(Arc::new(|_, value: &[u8]| {
            value.first_chunk().map(|field| (FIELD, *field)).into_iter().collect()
        })),
        ..test_config(dir)
    };
    let open_tree = || {
        let tree = match dir {
            Some(dir) => LsmTree::open(config(dir)).unwrap(),
            None => LsmTree::open_in_memory(config(Path::new(""))).unwrap(),
        };
        // Conflicts are predicted exactly, so leave no room for the spurious
        // one the first range delete of a process may get.
        tree.txn_manager().start_key_log();
        tree
    };
    let mut tree = open_tree();
    let mut model = Model::default();
    let mut open: Vec<OpenTxn> = Vec::new();
    // Reads in progress: they keep their rows, but fail no commit.
    let mut held: Vec<ReadSnapshot> = Vec::new();
    let mut outcomes = Outcomes { range_commits: 0, conflicts: 0 };
    let mut writes = 0u64;

    for step in 0..500 {
        let ctx = format!("(seed {seed}, step {step})");
        match rng.random_range(0..100) {
            0..12 if open.len() < 4 => {
                open.push(OpenTxn { txn: tree.begin_txn(), ops: vec![], guards: vec![] });
            }
            0..75 if !open.is_empty() => {
                let i = rng.random_range(0..open.len());
                let t = &mut open[i];
                for _ in 0..rng.random_range(1..8) {
                    match rng.random_range(0..40) {
                        0..24 => {
                            writes += 1;
                            let key = random_key(&mut rng);
                            let field = rng.random_range(0..100u64);
                            let value = [field.to_be_bytes(), writes.to_be_bytes()].concat();
                            let value = Bytes::from(value);
                            let unchecked = rng.random_bool(0.1);
                            if unchecked {
                                tree.put_unchecked(&mut t.txn, &key, value.clone()).unwrap();
                            } else {
                                tree.put(&mut t.txn, &key, value.clone()).unwrap();
                            }
                            t.ops.push(Op::Write { key, value: Some(value), unchecked });
                        }
                        24..30 => {
                            let key = random_key(&mut rng);
                            tree.delete(&mut t.txn, &key).unwrap();
                            t.ops.push(Op::Write { key, value: None, unchecked: false });
                        }
                        30..34 => {
                            let (a, b) = random_range(&mut rng);
                            tree.delete_range(&mut t.txn, &a, &b).unwrap();
                            t.ops.push(Op::Range(a, b));
                        }
                        34 => {
                            let key = random_key(&mut rng);
                            t.txn.record_read_guard(Bytes::copy_from_slice(&key));
                            t.guards.push(key);
                        }
                        _ => {
                            t.txn.end_statement();
                            t.ops.push(Op::EndStatement);
                        }
                    }
                }
                if rng.random_bool(0.2) {
                    check_own_reads(&tree, &model, t, &mut rng, &ctx);
                }
            }
            75..88 if !open.is_empty() => {
                let mut t = open.swap_remove(rng.random_range(0..open.len()));
                let conflict = t.must_conflict(&model.commits);
                match tree.commit(&mut t.txn) {
                    Ok(version) => {
                        assert!(!conflict, "a conflict was missed {ctx}");
                        if !(t.final_writes().is_empty() && t.ranges().is_empty()) {
                            outcomes.range_commits += usize::from(!t.ranges().is_empty());
                            model.commit(version, &t);
                        }
                    }
                    Err(Error::WriteConflict) => {
                        assert!(conflict, "a needless conflict {ctx}");
                        outcomes.conflicts += 1;
                    }
                    Err(e) => panic!("{e} {ctx}"),
                }
            }
            88..92 => tree.flush().unwrap(),
            92 | 93 => tree.compact().unwrap(),
            94 | 95 => tree.compact_tiered().unwrap(),
            96 => {
                if let Some(dir) = dir {
                    open.clear();
                    held.clear();
                    drop(tree);
                    tree = open_tree();
                    assert_eq!(
                        tree.read_snapshot().version(),
                        model.commits.last().map_or(0, |c| c.version),
                        "{ctx}"
                    );
                    let copy = dir.join(format!("copy-{step}"));
                    std::fs::create_dir(&copy).unwrap();
                    tree.snapshot_to(&copy).unwrap();
                    let copied = LsmTree::open(config(&copy)).unwrap();
                    check_reads(&copied, &model, &copied.read_snapshot(), &mut rng, &ctx);
                    check_object_ids(&tree, &model, &ctx);
                    check_object_ids(&copied, &model, &ctx);
                }
            }
            _ => {
                let now = tree.read_snapshot();
                let old = open.iter().map(|t| t.txn.snapshot().as_ref()).chain(&held);
                for at in old.chain([&now]) {
                    check_reads(&tree, &model, at, &mut rng, &ctx);
                }
                check_object_ids(&tree, &model, &ctx);
                let txn = tree.begin_txn();
                let live = model.live_at(txn.snapshot_version());
                check_range_scans(&tree, &txn, &live, &mut rng, &ctx);
                match rng.random_range(0..4) {
                    0 if held.len() < 2 => held.push(now),
                    1 if !held.is_empty() => drop(held.remove(0)),
                    _ => {}
                }
            }
        }
    }
    for t in &open {
        check_own_reads(&tree, &model, t, &mut rng, "at the end");
        check_reads(&tree, &model, t.txn.snapshot(), &mut rng, "at the end");
    }
    outcomes
}

/// The seeds to run: `RANGE_DELETE_SEEDS=from..to` for a longer search.
fn seeds(default: std::ops::Range<u64>) -> std::ops::Range<u64> {
    let Ok(range) = std::env::var("RANGE_DELETE_SEEDS") else {
        return default;
    };
    let (from, to) = range.split_once("..").expect("from..to");
    from.parse().unwrap()..to.parse().unwrap()
}

#[test]
fn every_read_path_matches_the_model() {
    let (mut range_commits, mut conflicts) = (0, 0);
    for seed in seeds(0..40) {
        let dir = tempfile::tempdir().unwrap();
        let outcomes = run(seed, Some(dir.path()));
        range_commits += outcomes.range_commits;
        conflicts += outcomes.conflicts;
    }
    // Both must have been exercised for the comparison to mean anything.
    assert!(range_commits > 100 && conflicts > 100, "{range_commits} {conflicts}");
}

#[test]
fn an_in_memory_tree_matches_the_model() {
    for seed in seeds(1000..1020) {
        run(seed, None);
    }
}
