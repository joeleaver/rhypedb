//! What range tombstones cost reads and commits.
//!
//! ```text
//! cargo run --release -p rhypedb-storage --example range_delete_bench
//! ```
//!
//! 200k rows in four SSTs and a memtable. The first line is a store that has
//! never deleted a range; each later one has deleted that many, each of them a
//! few keys long and spread over the same keyspace as the reads. The last part
//! deletes ranges of growing size.

use std::hint::black_box;
use std::ops::Bound;
use std::time::Instant;

use bytes::Bytes;
use rhypedb_storage::lsm::{LsmConfig, LsmTree, RangeScanOptions};

const GROUPS: u64 = 2_000;
const ROWS: u64 = 100;

fn key(group: u64, row: u64) -> [u8; 18] {
    let mut k = *b"r:????????????????";
    k[2..10].copy_from_slice(&group.to_be_bytes());
    k[10..].copy_from_slice(&row.to_be_bytes());
    k
}

/// The fastest of 7 runs of `n` calls, in nanoseconds per call.
fn time(n: u64, mut f: impl FnMut(u64)) -> f64 {
    (0..7)
        .map(|_| {
            let start = Instant::now();
            (0..n).for_each(&mut f);
            start.elapsed().as_nanos() as f64 / n as f64
        })
        .fold(f64::INFINITY, f64::min)
}

/// A scattered group for the `i`th call.
fn group(i: u64) -> u64 {
    i.wrapping_mul(0x9E37_79B9_7F4A_7C15) % GROUPS
}

fn fill() -> (tempfile::TempDir, std::sync::Arc<LsmTree>) {
    let dir = tempfile::tempdir().unwrap();
    let mut config = LsmConfig::new(dir.path());
    config.background_compaction = false;
    config.sync_on_commit = false;
    config.compact_trigger_ssts = usize::MAX;
    config.memtable_flush_size = usize::MAX;
    let tree = LsmTree::open(config).unwrap();
    for part in 0..5 {
        for g in 0..GROUPS {
            let mut txn = tree.begin_txn();
            for row in (part..ROWS).step_by(5) {
                tree.put(&mut txn, &key(g, row), Bytes::from(vec![row as u8; 64])).unwrap();
            }
            tree.commit(&mut txn).unwrap();
        }
        if part < 4 {
            tree.flush().unwrap();
        }
    }
    (dir, tree)
}

/// The first 100 rows `scan_range` yields from `from` on.
fn range_scan(tree: &LsmTree, from: &[u8]) {
    let txn = tree.begin_txn();
    let scan = tree
        .scan_range(&txn, Bound::Included(from), Bound::Unbounded, RangeScanOptions::default())
        .unwrap();
    for row in scan.take(100) {
        black_box(row.unwrap());
    }
}

fn measure(tree: &LsmTree, label: &str) {
    let at = tree.read_snapshot();
    let get = time(50_000, |i| {
        black_box(tree.get_at(&at, &key(group(i), i % ROWS)).unwrap());
    });
    let absent = time(50_000, |i| {
        black_box(tree.get_at(&at, &key(group(i), ROWS + i)).unwrap());
    });
    let many = time(1_000, |i| {
        let keys: Vec<_> = (0..100).map(|j| key(group(i * 100 + j), j)).collect();
        let keys: Vec<&[u8]> = keys.iter().map(|k| k.as_slice()).collect();
        black_box(tree.multi_get_at(&at, &keys).unwrap());
    });
    let group_scan = time(2_000, |i| {
        black_box(tree.scan_prefix_at(&at, &key(group(i), 0)[..10]).unwrap());
    });
    let chunk = time(2_000, |i| {
        black_box(tree.scan_chunk_raw(&at, b"r:", &key(group(i), 0), 100).unwrap());
    });
    let ordered = time(2_000, |i| range_scan(tree, &key(group(i), 0)));
    let full = time(1, |_| {
        black_box(tree.scan_prefix_at(&at, b"r:").unwrap());
    });
    println!(
        "{label:>16} {get:>9.0} {absent:>9.0} {:>11.1} {:>11.1} {:>11.1} {:>11.1} {:>10.1}",
        many / 1e3,
        group_scan / 1e3,
        chunk / 1e3,
        ordered / 1e3,
        full / 1e6
    );
}

fn main() {
    println!(
        "{:>16} {:>9} {:>9} {:>11} {:>11} {:>11} {:>11} {:>10}",
        "tombstones", "get ns", "absent ns", "100 gets us", "scan 100 us", "chunk us", "range us", "all ms"
    );
    let (_dir, tree) = fill();
    measure(&tree, "never");
    let mut done = 0;
    for count in [1, 100, 10_000, 100_000] {
        while done < count {
            let mut txn = tree.begin_txn();
            for _ in 0..100.min(count - done) {
                // Between the rows of a group, so that the rows stay.
                let (g, row) = (group(done), done / GROUPS % ROWS);
                let from = [&key(g, row)[..], &done.to_be_bytes()].concat();
                tree.delete_range(&mut txn, &from, &[&from[..], b"\xFF"].concat()).unwrap();
                done += 1;
            }
            tree.commit(&mut txn).unwrap();
        }
        measure(&tree, &format!("{count}"));
        tree.flush().unwrap();
        measure(&tree, &format!("{count}, flushed"));
    }

    println!(
        "\n{:>16} {:>14} {:>16} {:>16}",
        "rows deleted", "delete+commit", "chunk scan over", "range scan over"
    );
    let (_dir, tree) = fill();
    for groups in [1, 10, 100, 1_000] {
        let start = Instant::now();
        let mut txn = tree.begin_txn();
        tree.delete_range(&mut txn, &key(groups, 0), &key(groups * 2, 0)).unwrap();
        tree.commit(&mut txn).unwrap();
        let commit = start.elapsed();
        let at = tree.read_snapshot();
        let scan = time(200, |_| {
            black_box(tree.scan_chunk_raw(&at, b"r:", &key(groups, 0), 100).unwrap());
        });
        let ordered = time(200, |_| range_scan(&tree, &key(groups, 0)));
        println!(
            "{:>16} {:>14} {:>14.0}us {:>14.0}us",
            groups * ROWS,
            format!("{commit:.0?}"),
            scan / 1e3,
            ordered / 1e3
        );
    }
}
