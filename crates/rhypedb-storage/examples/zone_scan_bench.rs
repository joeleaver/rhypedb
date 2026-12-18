//! Zone-mapped filtered prefix scan benchmark (`scan_prefix_filtered_at`).
//!
//! Builds a tree of `N` objects whose zone-mapped field rises with the key
//! (like a timestamp), so the zone maps can rule out most blocks, then times a
//! selective filter (the top 5% of the field) against the full prefix scan:
//!
//!   * **one file**: everything compacted into one SST;
//!   * **with updates**: then four flushed rounds, each updating 2% of the
//!     objects at random to a random field value, so newer files hold blocks
//!     that are skipped over keys the older file returns.
//!
//! Run (release for realistic numbers):
//!   cargo run --release -p rhypedb-storage --example zone_scan_bench
//!   cargo run --release -p rhypedb-storage --example zone_scan_bench -- 400000
//!
//! Args: [num_objects]. Default: 200000. Deterministic (splitmix64).

use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use rhypedb_storage::lsm::{LsmConfig, LsmTree};
use rhypedb_storage::zone::{CompareOp, FieldPredicate};

const RUNS: usize = 101;
const FIELD: u32 = 0;
/// Field values run from 0 to `SPAN` across the keys.
const SPAN: u64 = 1_000_000;

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn key(id: u64) -> Vec<u8> {
    [&b"o:"[..], &id.to_be_bytes()].concat()
}

/// The field (8 bytes, big-endian) followed by 120 bytes of payload.
fn value(field: u64) -> Bytes {
    let mut v = field.to_be_bytes().to_vec();
    v.resize(128, b'x');
    Bytes::from(v)
}

fn field_of(value: &[u8]) -> u64 {
    u64::from_be_bytes(value[..8].try_into().unwrap())
}

fn write(tree: &LsmTree, rows: impl Iterator<Item = (u64, u64)>) {
    let rows: Vec<_> = rows.collect();
    for batch in rows.chunks(1000) {
        let mut txn = tree.begin_txn();
        for &(id, field) in batch {
            tree.put(&mut txn, &key(id), value(field)).unwrap();
        }
        tree.commit(&mut txn).unwrap();
    }
}

/// Fastest time of `f` over `RUNS` runs, and what its last run returned. The
/// fastest, not the median: it is the one other work on the machine disturbs
/// least.
fn time<T>(mut f: impl FnMut() -> T) -> (Duration, T) {
    let mut times = Vec::with_capacity(RUNS);
    let mut out = None;
    for _ in 0..RUNS {
        let start = Instant::now();
        out = Some(f());
        times.push(start.elapsed());
    }
    (times.into_iter().min().unwrap(), out.unwrap())
}

fn report(label: &str, tree: &LsmTree) {
    let pred = FieldPredicate { field_id: FIELD, op: CompareOp::Ge, target: SPAN * 95 / 100 };
    let snap = tree.read_snapshot();
    let (filtered, rows) = time(|| {
        let rows = tree.scan_prefix_filtered_at(&snap, b"o:", &pred).unwrap();
        let candidates = rows.len();
        let matches = rows.iter().filter(|(_, v)| field_of(v) >= pred.target).count();
        (candidates, matches)
    });
    let (full, expected) = time(|| {
        let rows = tree.scan_prefix_at(&snap, b"o:").unwrap();
        rows.iter().filter(|(_, v)| field_of(v) >= pred.target).count()
    });
    println!(
        "{label:<14} filtered {:>9.3} ms ({} rows back, {} match)   full scan {:>9.3} ms ({} match)",
        filtered.as_secs_f64() * 1e3,
        rows.0,
        rows.1,
        full.as_secs_f64() * 1e3,
        expected,
    );
}

fn main() {
    let n: u64 = std::env::args().nth(1).map(|a| a.parse().expect("num_objects")).unwrap_or(200_000);
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = LsmConfig::new(dir.path());
    cfg.memtable_flush_size = 1 << 30;
    cfg.compact_trigger_ssts = usize::MAX;
    cfg.background_compaction = false;
    cfg.sync_on_commit = false;
    cfg.zone_extractor = Some(Arc::new(|_key: &[u8], value: &[u8]| {
        if value.len() < 8 {
            return Vec::new();
        }
        vec![(FIELD, value[..8].try_into().unwrap())]
    }));
    let tree = LsmTree::open(cfg).unwrap();

    write(&tree, (0..n).map(|id| (id, id * SPAN / n)));
    tree.flush().unwrap();
    tree.compact().unwrap();
    report("one file", &tree);

    let mut rng = 0x5EED;
    for _ in 0..4 {
        let updates: Vec<(u64, u64)> =
            (0..n / 50).map(|_| (splitmix64(&mut rng) % n, splitmix64(&mut rng) % SPAN)).collect();
        write(&tree, updates.into_iter());
        tree.flush().unwrap();
    }
    report("with updates", &tree);
}
