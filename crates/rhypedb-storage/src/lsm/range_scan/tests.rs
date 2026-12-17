//! Range scan tests: a seeded comparison with a model ([`model`]), then one
//! file per property: bounds, the prefix-free guard, laziness, lifetime, corruption.

use std::ops::Bound;
use std::path::Path;
use std::sync::Arc;

use bytes::Bytes;

use super::*;
use crate::lsm::{LsmConfig, LsmTree};
use crate::range::count_reads;
use crate::sst::SstCompression;

mod bounds;
#[cfg(debug_assertions)]
mod broken_rule;
mod corrupt;
mod lazy;
mod lifetime;
mod model;

const FORWARD: RangeScanOptions = RangeScanOptions {
    direction: ScanDirection::Forward,
    keys_only: false,
};
const REVERSE: RangeScanOptions = RangeScanOptions {
    direction: ScanDirection::Reverse,
    keys_only: false,
};

/// A tree that flushes and compacts only when told to.
fn config(dir: &Path, compression: SstCompression) -> LsmConfig {
    LsmConfig {
        data_dir: dir.to_path_buf(),
        memtable_flush_size: usize::MAX,
        compact_trigger_ssts: usize::MAX,
        zone_extractor: None,
        sync_on_commit: false,
        background_compaction: false,
        block_compression: compression,
    }
}

fn in_memory() -> Arc<LsmTree> {
    LsmTree::open_in_memory(config(Path::new(""), SstCompression::Lz4)).unwrap()
}

/// Commit `rows` in one transaction (`None` deletes).
fn write<K: AsRef<[u8]>>(
    tree: &LsmTree,
    rows: impl IntoIterator<Item = (K, Option<&'static str>)>,
) {
    let mut txn = tree.begin_txn();
    for (key, value) in rows {
        match value {
            Some(v) => tree
                .put(&mut txn, key.as_ref(), Bytes::from_static(v.as_bytes()))
                .unwrap(),
            None => tree.delete(&mut txn, key.as_ref()).unwrap(),
        }
    }
    tree.commit(&mut txn).unwrap();
}

/// The keys of a full scan in a fresh transaction.
fn keys(
    tree: &LsmTree,
    lower: Bound<&[u8]>,
    upper: Bound<&[u8]>,
    opts: RangeScanOptions,
) -> Vec<Vec<u8>> {
    let txn = tree.begin_txn();
    tree.scan_range(&txn, lower, upper, opts)
        .unwrap()
        .map(|row| row.unwrap().0.to_vec())
        .collect()
}

/// An 8-byte fixed-width key.
fn id_key(id: u64) -> [u8; 8] {
    id.to_be_bytes()
}

fn id_of(key: &[u8]) -> u64 {
    u64::from_be_bytes(key.try_into().unwrap())
}
