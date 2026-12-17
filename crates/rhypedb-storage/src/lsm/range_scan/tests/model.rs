//! Random histories checked against a `BTreeMap`: every scan, in both
//! directions, at current and old snapshots, with and without statement
//! writes, must return exactly what the map's `range` returns, however the rows
//! are spread over memtables and SSTs.

use std::collections::{BTreeMap, VecDeque};

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::*;
use crate::mvcc::Transaction;

pub(super) type Model = BTreeMap<Vec<u8>, Vec<u8>>;
pub(super) type Row = (Vec<u8>, Vec<u8>);

#[derive(Clone, Copy, Debug)]
enum Store {
    Memory(SstCompression),
    Disk(SstCompression),
    /// Uncompressed, and at each reopen every file is rewritten as this
    /// version.
    Legacy(u32),
    /// LZ4 as above, rewritten as v6.
    LegacyLz4,
}

/// A prefix-free key: short, from few byte values so that keys collide and
/// nearly prefix one another, with the extremes `00` and `FF` well represented.
fn random_key(rng: &mut StdRng) -> Vec<u8> {
    if rng.random_bool(0.4) {
        // Fixed width, any bytes.
        let byte = |rng: &mut StdRng| [0x00, 0x01, 0x7F, 0xFE, 0xFF][rng.random_range(0..5)];
        vec![0x02, byte(rng), byte(rng), byte(rng)]
    } else {
        // Variable width, terminated by a byte that can't occur inside.
        let mut key = vec![0x03];
        for _ in 0..rng.random_range(0..5) {
            key.push([0x01, 0x61, 0xFE, 0xFF][rng.random_range(0..4)]);
        }
        key.push(0x00);
        key
    }
}

/// A bound: a key, or one cut short, extended, or nudged, so that it can be a
/// prefix of stored keys or have a stored key as a prefix.
fn random_bound(rng: &mut StdRng) -> Bound<Vec<u8>> {
    if rng.random_bool(0.1) {
        return Bound::Unbounded;
    }
    let key = random_bound_key(rng);
    if rng.random_bool(0.5) { Bound::Included(key) } else { Bound::Excluded(key) }
}

fn random_bound_key(rng: &mut StdRng) -> Vec<u8> {
    let mut key = random_key(rng);
    match rng.random_range(1..9) {
        1 => key.truncate(rng.random_range(0..=key.len())),
        2 => key.push(0x00),
        3 => key.push(0xFF),
        // Past the version suffix of the key it extends, or inside it.
        4 => key.extend([0xFF; 9]),
        5 => key.extend([0xFF, 0xFF, 0x00]),
        _ => {}
    }
    key
}

pub(super) fn expected(model: &Model, lower: &Bound<Vec<u8>>, upper: &Bound<Vec<u8>>, opts: RangeScanOptions) -> Vec<Row> {
    let in_range = |key: &Vec<u8>| {
        (match lower {
            Bound::Included(b) => key >= b,
            Bound::Excluded(b) => key > b,
            Bound::Unbounded => true,
        }) && match upper {
            Bound::Included(b) => key <= b,
            Bound::Excluded(b) => key < b,
            Bound::Unbounded => true,
        }
    };
    let mut rows: Vec<Row> = model
        .iter()
        .filter(|(key, _)| in_range(key))
        .map(|(key, value)| (key.clone(), if opts.keys_only { Vec::new() } else { value.clone() }))
        .collect();
    if opts.direction == ScanDirection::Reverse {
        rows.reverse();
    }
    rows
}

/// An open transaction and what it should see.
struct Reader {
    txn: Transaction,
    sees: Model,
}

/// A scan left open, with the rows it still owes.
struct OpenScan {
    scan: RangeScan,
    owes: VecDeque<Row>,
}

impl OpenScan {
    fn advance(&mut self, rows: usize, context: &str) {
        for _ in 0..rows {
            let got = self.scan.next().map(|row| {
                let (key, value) = row.unwrap();
                (key.to_vec(), value.to_vec())
            });
            assert_eq!(got, self.owes.pop_front(), "open scan, {context}");
        }
    }
}

struct Run {
    rng: StdRng,
    store: Store,
    dir: tempfile::TempDir,
    tree: Option<Arc<LsmTree>>,
    committed: Model,
    readers: Vec<Reader>,
    scans: Vec<OpenScan>,
    next_value: u32,
    deletes_ranges: bool,
    rows_checked: usize,
    context: String,
}

impl Run {
    fn new(store: Store, seed: u64) -> Self {
        let dir = tempfile::tempdir().unwrap();
        let mut run = Self {
            rng: StdRng::seed_from_u64(seed),
            store,
            dir,
            tree: None,
            committed: Model::new(),
            readers: Vec::new(),
            scans: Vec::new(),
            next_value: 0,
            deletes_ranges: seed % 2 == 1,
            rows_checked: 0,
            context: format!("{store:?} seed {seed}"),
        };
        run.open();
        run
    }

    fn open(&mut self) {
        self.tree = Some(match self.store {
            Store::Memory(c) => {
                LsmTree::open_in_memory(config(Path::new(""), c)).unwrap()
            }
            Store::Disk(c) => LsmTree::open(config(self.dir.path(), c)).unwrap(),
            Store::Legacy(_) => {
                LsmTree::open(config(self.dir.path(), SstCompression::None)).unwrap()
            }
            Store::LegacyLz4 => LsmTree::open(config(self.dir.path(), SstCompression::Lz4)).unwrap(),
        });
    }

    fn tree(&self) -> Arc<LsmTree> {
        Arc::clone(self.tree.as_ref().unwrap())
    }

    /// Random puts, deletes and (in some seeds) range deletes, buffered in `txn` and applied to `model`.
    fn stage(&mut self, txn: &mut Transaction, model: &mut Model) {
        let tree = self.tree();
        for _ in 0..self.rng.random_range(1..12) {
            let key = random_key(&mut self.rng);
            if self.deletes_ranges && self.rng.random_bool(0.04) {
                let (from, to) = (random_bound_key(&mut self.rng), random_bound_key(&mut self.rng));
                tree.delete_range(txn, &from, &to).unwrap();
                model.retain(|key, _| !(from <= *key && *key < to));
            } else if self.rng.random_bool(0.35) {
                tree.delete(txn, &key).unwrap();
                model.remove(&key);
            } else {
                self.next_value += 1;
                let value = format!("value-{}", self.next_value).into_bytes();
                tree.put(txn, &key, Bytes::from(value.clone())).unwrap();
                model.insert(key, value);
            }
        }
    }

    fn commit_some(&mut self) {
        let mut txn = self.tree().begin_txn();
        let mut model = self.committed.clone();
        self.stage(&mut txn, &mut model);
        self.tree().commit(&mut txn).unwrap();
        self.committed = model;
    }

    fn reopen(&mut self) {
        if matches!(self.store, Store::Memory(_)) {
            return;
        }
        // Snapshots don't outlive the process, but an open scan reads only what
        // it owns. (Rewriting a file it has mapped would pull it from under it.)
        self.readers.clear();
        if matches!(self.store, Store::Legacy(_) | Store::LegacyLz4) {
            self.scans.clear();
        }
        self.tree = None;
        for entry in std::fs::read_dir(self.dir.path().join("sst")).unwrap() {
            let path = entry.unwrap().path();
            if path.extension().is_none_or(|e| e != "sst") {
                continue;
            }
            // (A file that knows range deletes has no older counterpart.)
            let written_now = matches!(std::fs::read(&path).unwrap()[7], 7 | 8);
            match self.store {
                Store::Legacy(version) if written_now => {
                    crate::sst::legacy::rewrite_uncompressed_as(&path, version);
                }
                Store::LegacyLz4 if written_now => {
                    crate::sst::legacy::strip_meta_to_legacy(&path);
                }
                _ => {}
            }
        }
        self.open();
    }

    /// Scan a random range through `txn` and compare; sometimes leave the scan
    /// open part way.
    fn check(&mut self, txn: &Transaction, sees: &Model) {
        let (lower, upper) = (random_bound(&mut self.rng), random_bound(&mut self.rng));
        let opts = RangeScanOptions {
            direction: if self.rng.random_bool(0.5) {
                ScanDirection::Forward
            } else {
                ScanDirection::Reverse
            },
            keys_only: self.rng.random_bool(0.2),
        };
        let owes = expected(sees, &lower, &upper, opts);
        let context = format!("{} {lower:?}..{upper:?} {opts:?}", self.context);
        let scan = self
            .tree()
            .scan_range(
                txn,
                lower.as_ref().map(Vec::as_slice),
                upper.as_ref().map(Vec::as_slice),
                opts,
            )
            .unwrap();
        self.rows_checked += owes.len();
        let mut open = OpenScan { scan, owes: owes.into() };
        let total = open.owes.len();
        if self.rng.random_bool(0.1) {
            let rows = self.rng.random_range(0..=total);
            open.advance(rows, &context);
            self.scans.push(open);
        } else {
            open.advance(total + 2, &context);
        }
    }

    fn step(&mut self) {
        match self.rng.random_range(0..100) {
            0..30 => self.commit_some(),
            30..38 => self.tree().flush().unwrap(),
            38..41 => self.tree().compact().unwrap(),
            41..43 => self.reopen(),
            43..48 => {
                let txn = self.tree().begin_txn();
                self.readers.push(Reader { txn, sees: self.committed.clone() });
            }
            48..52 if !self.readers.is_empty() => {
                let i = self.rng.random_range(0..self.readers.len());
                self.readers.swap_remove(i);
            }
            52..58 if !self.readers.is_empty() => {
                // A finished statement shows; the one after it doesn't.
                let i = self.rng.random_range(0..self.readers.len());
                let mut reader = self.readers.swap_remove(i);
                // First settle what an earlier, unfinished statement wrote.
                reader.txn.end_statement();
                // (A write still buffered came after every range that holds it.)
                if let Some(deleted) = reader.txn.finished_ranges() {
                    reader.sees.retain(|key, _| !deleted.contains(key));
                }
                for (key, value) in reader.txn.writes() {
                    match value {
                        Some(v) => reader.sees.insert(key.to_vec(), v.to_vec()),
                        None => reader.sees.remove(key.as_ref()),
                    };
                }
                self.stage(&mut reader.txn, &mut reader.sees);
                reader.txn.end_statement();
                self.stage(&mut reader.txn, &mut Model::new());
                self.readers.push(reader);
            }
            58..66 if !self.scans.is_empty() => {
                let i = self.rng.random_range(0..self.scans.len());
                let mut open = self.scans.swap_remove(i);
                let rows = self.rng.random_range(0..6);
                open.advance(rows, &self.context);
                if self.rng.random_bool(0.7) {
                    self.scans.push(open);
                }
            }
            66..85 if !self.readers.is_empty() => {
                let i = self.rng.random_range(0..self.readers.len());
                let reader = self.readers.swap_remove(i);
                self.check(&reader.txn, &reader.sees);
                self.readers.push(reader);
            }
            _ => {
                let txn = self.tree().begin_txn();
                let sees = self.committed.clone();
                self.check(&txn, &sees);
            }
        }
    }

    fn finish(mut self) -> usize {
        for mut open in std::mem::take(&mut self.scans) {
            let rest = open.owes.len() + 2;
            open.advance(rest, &self.context);
        }
        for reader in std::mem::take(&mut self.readers) {
            for _ in 0..10 {
                self.check(&reader.txn, &reader.sees);
            }
        }
        self.rows_checked
    }
}

fn run(store: Store) {
    // Seeds are fixed, so a failure reproduces; RANGE_SCAN_SEEDS runs more.
    let seeds = std::env::var("RANGE_SCAN_SEEDS").map_or(4, |s| s.parse().unwrap());
    let mut rows = 0;
    for seed in 0..seeds {
        let mut run = Run::new(store, seed);
        for _ in 0..600 {
            run.step();
        }
        rows += run.finish();
    }
    assert!(rows > 1000, "the ranges hardly matched anything: {rows} rows");
}

#[test]
fn matches_the_model_in_memory() {
    run(Store::Memory(SstCompression::None));
    run(Store::Memory(SstCompression::Lz4));
}

#[test]
fn matches_the_model_on_disk_uncompressed() {
    run(Store::Disk(SstCompression::None));
}

#[test]
fn matches_the_model_on_disk_lz4() {
    run(Store::Disk(SstCompression::Lz4));
}

#[test]
fn matches_the_model_on_legacy_files() {
    for version in [1, 3, 4, 5] {
        run(Store::Legacy(version));
    }
    run(Store::LegacyLz4);
}
