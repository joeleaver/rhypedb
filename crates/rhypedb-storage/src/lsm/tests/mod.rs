//! Unit tests for the LSM tree, by area. Shared helpers live here.

mod background;
mod batch_reads;
mod chunk_scan;
mod compaction;
mod concurrency;
mod corrupt_reads;
mod failed_flush;
mod filtered_scan;
mod group_commit;
mod high_water;
mod keys_and_snapshots;
mod manifest;
mod prefix_ff;
mod prefix_keys;
mod range_delete;
mod read_holds;
mod recovery;
mod rollback;
mod statements;
mod visibility;
mod wal_failure;
mod wal_failure_matrix;

use bytes::Bytes;

use super::*;
use crate::Error;
use crate::ReadSnapshot;
use crate::sst::SstWriter;

fn test_config(dir: &Path) -> LsmConfig {
    LsmConfig {
        data_dir: dir.to_path_buf(),
        memtable_flush_size: 1024, // small for testing
        // Don't auto-compact in unit tests — they assert against specific
        // SST counts mid-flow. Tests that want compaction call it
        // explicitly via `tree.compact()`.
        compact_trigger_ssts: usize::MAX,
        zone_extractor: None,
        sync_on_commit: true,
        // Tests run inline so the existing assertions on SST counts
        // immediately after `compact()` stay deterministic. Targeted
        // tests below opt this back on to exercise the worker.
        background_compaction: false,
        block_compression: SstCompression::Lz4,
    }
}

fn put_kv(tree: &LsmTree, k: &[u8], v: &[u8]) {
    let mut txn = tree.begin_txn();
    tree.put(&mut txn, k, Bytes::copy_from_slice(v)).unwrap();
    tree.commit(&mut txn).unwrap();
}

fn del_k(tree: &LsmTree, k: &[u8]) {
    let mut txn = tree.begin_txn();
    tree.delete(&mut txn, k).unwrap();
    tree.commit(&mut txn).unwrap();
}

/// The `.sst` files in `dir/sst`, sorted.
pub(super) fn sst_files(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir.join("sst"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "sst"))
        .collect();
    files.sort();
    files
}
