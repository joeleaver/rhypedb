//! Range deletes through the whole tree (see [`crate::range_delete`]).

mod conflicts;
mod durability;
mod held_snapshot;
pub(super) mod model;
mod reads;
mod transactions;
mod wal_failure;

use super::*;
use crate::mvcc::Transaction;

/// Delete `[from, to)` in a transaction of its own; its commit version.
fn del_range(tree: &LsmTree, from: &[u8], to: &[u8]) -> u64 {
    let mut txn = tree.begin_txn();
    tree.delete_range(&mut txn, from, to).unwrap();
    tree.commit(&mut txn).unwrap()
}

fn put(tree: &LsmTree, txn: &mut Transaction, k: &[u8], v: &[u8]) {
    tree.put(txn, k, Bytes::copy_from_slice(v)).unwrap();
}

/// Every live key under `prefix` with its value, as text.
fn rows(tree: &LsmTree, prefix: &[u8]) -> Vec<(String, String)> {
    text(tree.scan_prefix_at(&tree.read_snapshot(), prefix).unwrap())
}

fn text(rows: Vec<(Bytes, Bytes)>) -> Vec<(String, String)> {
    let s = |b: Bytes| String::from_utf8(b.to_vec()).unwrap();
    rows.into_iter().map(|(k, v)| (s(k), s(v))).collect()
}

fn pairs(want: &[(&str, &str)]) -> Vec<(String, String)> {
    want.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()
}

/// `test_config` without automatic flushes: each test places its rows itself.
fn manual_config(dir: &Path) -> LsmConfig {
    LsmConfig { memtable_flush_size: usize::MAX, ..test_config(dir) }
}

fn open(dir: &Path) -> Arc<LsmTree> {
    LsmTree::open(manual_config(dir)).unwrap()
}

/// Run `check` on the tree right away, then after a reopen that replays the WAL,
/// a flush, a compaction, and a reopen from SSTs alone.
fn at_every_stage(dir: &Path, tree: Arc<LsmTree>, check: impl Fn(&LsmTree, &str)) {
    check(&tree, "after the commit");
    drop(tree);
    let tree = open(dir);
    check(&tree, "after a reopen from the WAL");
    tree.flush().unwrap();
    check(&tree, "after a flush");
    tree.compact().unwrap();
    check(&tree, "after a compaction");
    drop(tree);
    let tree = open(dir);
    check(&tree, "after a reopen from SSTs");
}

/// All the range tombstones in the tree's SSTs.
fn sst_tombstones(tree: &LsmTree) -> usize {
    tree.levels().ssts.iter().filter_map(|s| s.tombstones()).map(|t| t.tombstones().len()).sum()
}

/// All the entries in the tree's SSTs, every version of every key.
fn sst_entries(tree: &LsmTree) -> usize {
    let mut n = 0;
    for sst in &tree.levels().ssts {
        sst.try_for_each_entry(|_, _| n += 1).unwrap();
    }
    n
}
