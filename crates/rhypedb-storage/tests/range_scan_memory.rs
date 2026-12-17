//! A range scan's heap use must depend on the number of sources, not on the
//! range's length or on how many versions a key has; and what `keys_only` is
//! for: keys kept from a compressed file must not keep their blocks.
//!
//! Installs a counting global allocator, so everything here is one `#[test]`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::ops::Bound::Unbounded;
use std::sync::atomic::{AtomicUsize, Ordering};

use bytes::Bytes;
use rhypedb_storage::lsm::{LsmConfig, LsmTree, RangeScan, RangeScanOptions, ScanDirection};
use rhypedb_storage::sst::SstCompression;

struct Counting;

static CURRENT: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let p = unsafe { System.alloc(layout) };
        if !p.is_null() {
            let now = CURRENT.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
            PEAK.fetch_max(now, Ordering::Relaxed);
        }
        p
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
        CURRENT.fetch_sub(layout.size(), Ordering::Relaxed);
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let p = unsafe { System.realloc(ptr, layout, new_size) };
        if !p.is_null() {
            if new_size >= layout.size() {
                let now = CURRENT.fetch_add(new_size - layout.size(), Ordering::Relaxed)
                    + (new_size - layout.size());
                PEAK.fetch_max(now, Ordering::Relaxed);
            } else {
                CURRENT.fetch_sub(layout.size() - new_size, Ordering::Relaxed);
            }
        }
        p
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

const KEYS: u32 = 100_000;
const SSTS: u32 = 4;
const HOT_VERSIONS: u32 = 20_000;

/// `KEYS` keys dealt over `SSTS` parts, with one key among them that has
/// `HOT_VERSIONS` versions. The last of the four parts stays in the memtable,
/// with the newest of those versions.
fn build(dir: &std::path::Path, compression: SstCompression) -> std::sync::Arc<LsmTree> {
    let mut cfg = LsmConfig::new(dir);
    cfg.memtable_flush_size = usize::MAX;
    cfg.compact_trigger_ssts = usize::MAX;
    cfg.background_compaction = false;
    cfg.sync_on_commit = false;
    cfg.block_compression = compression;
    let tree = LsmTree::open(cfg).unwrap();
    for s in 0..SSTS {
        let mut txn = tree.begin_txn();
        for i in (s..KEYS).step_by(SSTS as usize) {
            tree.put(&mut txn, format!("o:{i:010}").as_bytes(), value(i))
                .unwrap();
        }
        tree.commit(&mut txn).unwrap();
        // A flush keeps every version, so they need no snapshots.
        for i in 0..HOT_VERSIONS / SSTS {
            let mut txn = tree.begin_txn();
            tree.put(&mut txn, b"o:0000050000", value(i)).unwrap();
            tree.commit(&mut txn).unwrap();
        }
        if s + 1 < SSTS {
            tree.flush().unwrap();
        }
    }
    tree
}

fn value(i: u32) -> Bytes {
    Bytes::from(format!("value-{i:0120}"))
}

fn count(scan: RangeScan) -> usize {
    scan.map(|row| row.expect("no corruption"))
        .fold(0, |n, _| n + 1)
}

/// Peak heap growth while `f` runs.
fn peak_of<T>(f: impl FnOnce() -> T) -> (T, usize) {
    let before = CURRENT.load(Ordering::Relaxed);
    PEAK.store(before, Ordering::Relaxed);
    let out = f();
    (out, PEAK.load(Ordering::Relaxed) - before)
}

/// Heap still in use by what `f` returns.
fn kept_by<T>(f: impl FnOnce() -> T) -> (T, usize) {
    let before = CURRENT.load(Ordering::Relaxed);
    let out = f();
    (out, CURRENT.load(Ordering::Relaxed) - before)
}

#[test]
fn a_scan_is_bounded_and_keys_only_keeps_only_keys() {
    for compression in [SstCompression::None, SstCompression::Lz4] {
        let dir = tempfile::tempdir().unwrap();
        let tree = build(dir.path(), compression);
        let txn = tree.begin_txn();

        // The first reader of any kind to take a memtable key makes `bytes`
        // allocate its 24-byte reference count, which belongs to the memtable
        // from then on. That is all the first full scan leaves behind.
        let in_memtable = (KEYS + HOT_VERSIONS) / SSTS;
        let opts = RangeScanOptions::default();
        let (_, left) =
            kept_by(|| count(tree.scan_range(&txn, Unbounded, Unbounded, opts).unwrap()));
        assert!(
            left <= 24 * in_memtable as usize,
            "{left} bytes left behind"
        );

        for direction in [ScanDirection::Forward, ScanDirection::Reverse] {
            for keys_only in [false, true] {
                let opts = RangeScanOptions {
                    direction,
                    keys_only,
                };
                let scan = || tree.scan_range(&txn, Unbounded, Unbounded, opts).unwrap();
                let started = std::time::Instant::now();
                let (rows, peak) = peak_of(|| count(scan()));
                let took = started.elapsed();
                assert_eq!(rows, KEYS as usize);
                // ~14 MB of rows are read; a block is ~2.5 KB.
                assert!(
                    peak < 100_000,
                    "{compression:?} {opts:?}: peak {peak} bytes"
                );

                // One key in 64 is one per 16-entry block, as the 4 sources are
                // interleaved: the worst case for keeping keys. (The
                // one skipped puts them in a file in both directions.)
                let (keys, kept) = kept_by(|| {
                    scan()
                        .map(|row| row.unwrap().0)
                        .skip(1)
                        .step_by(64)
                        .collect::<Vec<Bytes>>()
                });
                let per_key = kept / keys.len();
                println!("{compression:?} {opts:?}: {took:?}, peak {peak}, kept/key {per_key}");
                if keys_only {
                    assert!(
                        per_key < 150,
                        "{compression:?} {opts:?}: {per_key} bytes per key"
                    );
                } else if compression == SstCompression::Lz4 {
                    assert!(
                        per_key > 1_000,
                        "keys_only saves nothing here any more: {per_key}"
                    );
                }
            }
        }
    }
}
