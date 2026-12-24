//! `scan_prefix_filtered_at`: a block its zone map lets it skip holds no row
//! that matches, but may hold a key's newest version, so it must still hide
//! that key's older versions (GH #144).

use std::sync::Arc;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::*;
use crate::zone::{CompareOp, FieldPredicate};

/// A tree whose zone maps track field 0: the value's bytes, read big-endian.
/// Its memtable never flushes on its own, so each test decides the files.
fn zone_tree(dir: &Path) -> Arc<LsmTree> {
    let mut cfg = test_config(dir);
    cfg.memtable_flush_size = 64 << 20;
    cfg.zone_extractor = Some(Arc::new(|_key: &[u8], value: &[u8]| vec![(0, field_bytes(value))]));
    LsmTree::open(cfg).unwrap()
}

fn field_bytes(value: &[u8]) -> [u8; 8] {
    let mut field = [0u8; 8];
    let n = value.len().min(8);
    field[8 - n..].copy_from_slice(&value[..n]);
    field
}

fn field(value: &[u8]) -> u64 {
    u64::from_be_bytes(field_bytes(value))
}

/// Whether a field value passes `op target`, as the caller's re-check decides.
fn passes(op: CompareOp, value: u64, target: u64) -> bool {
    match op {
        CompareOp::Eq => value == target,
        CompareOp::Ne => value != target,
        CompareOp::Lt => value < target,
        CompareOp::Le => value <= target,
        CompareOp::Gt => value > target,
        CompareOp::Ge => value >= target,
    }
}

fn gt(target: u64) -> FieldPredicate {
    FieldPredicate { field_id: 0, op: CompareOp::Gt, target }
}

/// The rows a filter query returns: the filtered scan, re-checked.
fn filtered(tree: &LsmTree, at: &ReadSnapshot, prefix: &[u8], pred: &FieldPredicate) -> Vec<(Bytes, Bytes)> {
    let rows = tree.scan_prefix_filtered_at(at, prefix, pred).unwrap();
    rows.into_iter().filter(|(_, v)| passes(pred.op, field(v), pred.target)).collect()
}

/// What `filtered` must return: the full scan, filtered.
fn expected(tree: &LsmTree, at: &ReadSnapshot, prefix: &[u8], pred: &FieldPredicate) -> Vec<(Bytes, Bytes)> {
    let rows = tree.scan_prefix_at(at, prefix).unwrap();
    rows.into_iter().filter(|(_, v)| passes(pred.op, field(v), pred.target)).collect()
}

fn row(key: &str, value: u8) -> (Bytes, Bytes) {
    (Bytes::copy_from_slice(key.as_bytes()), Bytes::copy_from_slice(&[value]))
}

fn key(i: usize) -> String {
    format!("k:{i:03}")
}

#[test]
fn a_filtered_scan_returns_no_stale_row_when_the_newer_block_is_pruned() {
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = test_config(dir.path());
    cfg.zone_extractor = Some(Arc::new(|_key: &[u8], value: &[u8]| {
        let mut field = [0u8; 8];
        let n = value.len().min(8);
        field[8 - n..].copy_from_slice(&value[..n]);
        vec![(0, field)]
    }));
    let tree = LsmTree::open(cfg).unwrap();
    put_kv(&tree, b"k:a", &[50]);
    put_kv(&tree, b"k:b", &[50]);
    tree.flush().unwrap();
    put_kv(&tree, b"k:a", &[10]);
    del_k(&tree, b"k:b");
    tree.flush().unwrap();
    let s = tree.read_snapshot();
    let pred = FieldPredicate { field_id: 0, op: CompareOp::Gt, target: 40 };
    assert_eq!(tree.scan_prefix_at(&s, b"k:").unwrap(), vec![(Bytes::from("k:a"), Bytes::from_static(&[10]))]);
    // The caller re-checks the predicate on each row, and the stale rows the
    // scan returned before #144 (`k:a = 50`, `k:b = 50`) pass it.
    assert_eq!(tree.scan_prefix_filtered_at(&s, b"k:", &pred).unwrap(), vec![]);
}

#[test]
fn an_update_that_no_longer_matches_hides_the_older_match() {
    let dir = tempfile::tempdir().unwrap();
    let tree = zone_tree(dir.path());
    put_kv(&tree, b"k:a", &[50]);
    tree.flush().unwrap();
    put_kv(&tree, b"k:a", &[10]);
    tree.flush().unwrap();
    let s = tree.read_snapshot();
    assert_eq!(tree.scan_prefix_filtered_at(&s, b"k:", &gt(40)).unwrap(), vec![]);
}

#[test]
fn a_delete_in_a_pruned_block_hides_the_older_match() {
    let dir = tempfile::tempdir().unwrap();
    let tree = zone_tree(dir.path());
    put_kv(&tree, b"k:a", &[50]);
    put_kv(&tree, b"k:b", &[50]);
    tree.flush().unwrap();
    // The block holds a non-matching row besides the tombstone, so its zone
    // bounds rule it out (a block of tombstones alone has no bounds).
    del_k(&tree, b"k:a");
    put_kv(&tree, b"k:c", &[10]);
    tree.flush().unwrap();
    let s = tree.read_snapshot();
    assert_eq!(tree.scan_prefix_filtered_at(&s, b"k:", &gt(40)).unwrap(), vec![row("k:b", 50)]);
}

#[test]
fn pruned_blocks_in_several_newer_files_hide_older_matches() {
    let dir = tempfile::tempdir().unwrap();
    let tree = zone_tree(dir.path());
    for k in ["k:a", "k:b", "k:c", "k:d"] {
        put_kv(&tree, k.as_bytes(), &[50]);
    }
    tree.flush().unwrap();
    put_kv(&tree, b"k:a", &[10]);
    tree.flush().unwrap();
    put_kv(&tree, b"k:b", &[20]);
    del_k(&tree, b"k:c");
    tree.flush().unwrap();
    let s = tree.read_snapshot();
    assert_eq!(tree.scan_prefix_filtered_at(&s, b"k:", &gt(40)).unwrap(), vec![row("k:d", 50)]);

    // A newer file that matches again wins over the pruned one between.
    put_kv(&tree, b"k:a", &[70]);
    tree.flush().unwrap();
    let s = tree.read_snapshot();
    assert_eq!(
        tree.scan_prefix_filtered_at(&s, b"k:", &gt(40)).unwrap(),
        vec![row("k:a", 70), row("k:d", 50)],
    );
}

#[test]
fn the_memtable_over_files_with_pruned_blocks() {
    let dir = tempfile::tempdir().unwrap();
    let tree = zone_tree(dir.path());
    for k in ["k:a", "k:b", "k:c"] {
        put_kv(&tree, k.as_bytes(), &[50]);
    }
    tree.flush().unwrap();
    put_kv(&tree, b"k:a", &[10]);
    tree.flush().unwrap();
    // Unflushed: a new match, an update that no longer matches, a delete.
    put_kv(&tree, b"k:d", &[60]);
    put_kv(&tree, b"k:b", &[5]);
    del_k(&tree, b"k:c");
    let s = tree.read_snapshot();
    let rows = tree.scan_prefix_filtered_at(&s, b"k:", &gt(40)).unwrap();
    let rows: Vec<_> = rows.into_iter().filter(|(_, v)| field(v) > 40).collect();
    assert_eq!(rows, vec![row("k:d", 60)]);
}

#[test]
fn pruned_blocks_first_and_last_in_the_newer_file() {
    let dir = tempfile::tempdir().unwrap();
    let tree = zone_tree(dir.path());
    // 48 keys: three blocks of 16 in each file.
    for i in 0..48 {
        put_kv(&tree, key(i).as_bytes(), &[50]);
    }
    tree.flush().unwrap();
    // Rewrite every key: the first and last blocks stop matching, the middle
    // one still does.
    for i in 0..48 {
        let value = if (16..32).contains(&i) { 60 } else { 10 };
        put_kv(&tree, key(i).as_bytes(), &[value]);
    }
    tree.flush().unwrap();
    let s = tree.read_snapshot();
    let want: Vec<_> = (16..32).map(|i| row(&key(i), 60)).collect();
    assert_eq!(filtered(&tree, &s, b"k:", &gt(40)), want);
    assert_eq!(expected(&tree, &s, b"k:", &gt(40)), want);
}

/// One file, one key whose versions straddle two blocks: the newest, which
/// doesn't match, ends a block the zone map rules out, and the older match
/// starts the next block, which is read.
#[test]
fn a_key_straddling_a_pruned_block_in_one_file_reads_its_newest_version() {
    let dir = tempfile::tempdir().unwrap();
    let tree = zone_tree(dir.path());
    // 15 keys before the target: block 0 is them and the target's newest
    // version.
    for i in 0..15 {
        put_kv(&tree, format!("k:a{i:02}").as_bytes(), &[10]);
    }
    put_kv(&tree, b"k:b", &[50]);
    // A snapshot keeps the older version through the flush.
    let before = tree.read_snapshot();
    put_kv(&tree, b"k:b", &[10]);
    for i in 0..15 {
        put_kv(&tree, format!("k:c{i:02}").as_bytes(), &[50]);
    }
    tree.flush().unwrap();
    let now = tree.read_snapshot();

    let want_now: Vec<_> = (0..15).map(|i| row(&format!("k:c{i:02}"), 50)).collect();
    assert_eq!(filtered(&tree, &now, b"k:", &gt(40)), want_now);
    assert_eq!(expected(&tree, &now, b"k:", &gt(40)), want_now);
    // At the older snapshot the newest version isn't visible: the older one,
    // which matches, is the row.
    assert_eq!(filtered(&tree, &before, b"k:", &gt(40)), vec![row("k:b", 50)]);
}

/// A newer file's pruned block may hold only versions newer than the read's
/// snapshot: the older match is then the row, and must not be hidden.
#[test]
fn a_pruned_block_newer_than_the_snapshot_hides_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let tree = zone_tree(dir.path());
    put_kv(&tree, b"k:a", &[50]);
    tree.flush().unwrap();
    let before = tree.read_snapshot();
    put_kv(&tree, b"k:a", &[10]);
    tree.flush().unwrap();
    assert_eq!(tree.scan_prefix_filtered_at(&before, b"k:", &gt(40)).unwrap(), vec![row("k:a", 50)]);
    let now = tree.read_snapshot();
    assert_eq!(tree.scan_prefix_filtered_at(&now, b"k:", &gt(40)).unwrap(), vec![]);
}

/// Random histories of puts, deletes and flushes, read at snapshots taken
/// along the way: the filtered scan, re-checked, must equal the full scan,
/// filtered, for every operator.
#[test]
fn filtered_scans_match_the_full_scan_over_random_histories() {
    for seed in 0..30 {
        let rng = &mut StdRng::seed_from_u64(seed);
        let keys = rng.random_range(8..80);
        check_random_history(seed, rng, false, |rng| key(rng.random_range(0..keys)).into_bytes());
    }
}

/// The same with range deletes among the writes: a row one hides is never
/// returned, and neither is an older version behind it.
#[test]
fn filtered_scans_match_the_full_scan_with_range_deletes() {
    for seed in 0..30 {
        let rng = &mut StdRng::seed_from_u64(seed);
        let keys = rng.random_range(8..80);
        check_random_history(seed, rng, true, |rng| key(rng.random_range(0..keys)).into_bytes());
        check_random_history(seed, rng, true, extending_key);
    }
}

/// The same, with keys that extend each other (`k:a`, `k:a\0`, `k:a\xff…`),
/// whose versions sort apart from their user-key order.
#[test]
fn filtered_scans_match_the_full_scan_with_keys_extending_each_other() {
    for seed in 0..30 {
        let rng = &mut StdRng::seed_from_u64(seed);
        check_random_history(seed, rng, false, extending_key);
    }
}

/// `k:` and up to three of 00, `a` and FF.
fn extending_key(rng: &mut StdRng) -> Vec<u8> {
    let mut key = b"k:".to_vec();
    for _ in 0..rng.random_range(0..4) {
        key.push([0x00, 0x61, 0xFF][rng.random_range(0..3)]);
    }
    key
}

/// With `range_deletes`, one write in twenty deletes the keys from `k` up to
/// another random key (an empty range when that one isn't above `k`).
fn check_random_history(
    seed: u64,
    rng: &mut StdRng,
    range_deletes: bool,
    mut key: impl FnMut(&mut StdRng) -> Vec<u8>,
) {
    let dir = tempfile::tempdir().unwrap();
    let tree = zone_tree(dir.path());
    let mut snapshots = Vec::new();
    for _ in 0..rng.random_range(50..400) {
        let k = key(rng);
        match rng.random_range(0..20) {
            0 if range_deletes => {
                let to = key(rng);
                let mut txn = tree.begin_txn();
                tree.delete_range(&mut txn, &k, &to).unwrap();
                tree.commit(&mut txn).unwrap();
            }
            0..=2 => del_k(&tree, &k),
            3 => tree.flush().unwrap(),
            4 => snapshots.push(tree.read_snapshot()),
            _ => put_kv(&tree, &k, &[rng.random_range(0..100u8)]),
        }
    }
    snapshots.push(tree.read_snapshot());
    for s in &snapshots {
        for op in [CompareOp::Eq, CompareOp::Ne, CompareOp::Lt, CompareOp::Le, CompareOp::Gt, CompareOp::Ge] {
            for target in [0, 10, 40, 50, 90, 99] {
                let pred = FieldPredicate { field_id: 0, op, target };
                assert_eq!(
                    filtered(&tree, s, b"k:", &pred),
                    expected(&tree, s, b"k:", &pred),
                    "seed {seed}, {op:?} {target}, snapshot {}",
                    s.version(),
                );
            }
        }
    }
}

/// One key whose versions run through a block that is read, a skipped one
/// and another read one: the file's run holds the key once, at its newest.
#[test]
fn a_key_through_a_skipped_block_comes_once_from_its_file() {
    let dir = tempfile::tempdir().unwrap();
    let tree = zone_tree(dir.path());
    for i in 0..15 {
        put_kv(&tree, format!("k:a{i:02}").as_bytes(), &[50]);
    }
    // Snapshots keep every version through the flush.
    let mut held = Vec::new();
    for _ in 0..17 {
        put_kv(&tree, b"k:b", &[10]);
        held.push(tree.read_snapshot());
    }
    put_kv(&tree, b"k:b", &[60]);
    for i in 0..15 {
        put_kv(&tree, format!("k:c{i:02}").as_bytes(), &[50]);
    }
    tree.flush().unwrap();
    // Entries: 15 `k:a`, then `k:b` newest (60) to oldest, then 15 `k:c`.
    // Block 0 ends with `k:b = 60`; block 1 is 16 versions of 10; block 2
    // starts with the oldest `k:b`.
    let file = crate::sst::SstReader::open(&sst_files(dir.path())[0]).unwrap();
    let scan = file.scan_prefix_filtered(b"k:", u64::MAX, &gt(40)).unwrap();
    assert_eq!(scan.skipped, vec![1]);
    let b: Vec<_> = scan.rows.iter().filter(|(k, _)| k.as_ref() == b"k:b").collect();
    assert_eq!(b, vec![&(Bytes::from("k:b"), Some(Bytes::from_static(&[60])))]);
    drop((scan, file, held));
}

/// `k`'s versions with its extensions between them (`k ‖ FF×7 ‖ x` sorts
/// among `k`'s version suffixes, GH #149), so its newest version lies in a
/// skipped block and its older one past another key in a block read.
#[test]
fn a_key_whose_versions_have_extensions_between_them_reads_its_newest_through_a_skipped_block() {
    // Entries: `j`'s 20 versions, `k = 10`, 21 extensions, `k = 50`. Block 0
    // is `j`'s, block 1 (skipped) ends `j`'s and holds `k = 10`, and block 2
    // starts with extensions and holds `k = 50`.
    check_extensions_between_versions(20, &[1]);
    // `j`'s 40 versions, `k = 10`, 41 extensions, `k = 50`: `k = 10` is in
    // block 2, blocks 3 and 4 hold only extensions, and block 5 holds
    // `k = 50`. The check looks back past the skipped blocks nearest it.
    check_extensions_between_versions(40, &[2, 3, 4]);
}

/// Writes `k = 50`, `fill` versions of `j`, extensions of `k` filling the room
/// among `k`'s version suffixes, then `k = 10`; flushes; and checks the file
/// skips `want_skipped` and every read finds `k`'s newest version.
fn check_extensions_between_versions(fill: usize, want_skipped: &[usize]) {
    let dir = tempfile::tempdir().unwrap();
    let tree = zone_tree(dir.path());
    put_kv(&tree, b"k", &[50]);
    let old = tree.read_snapshot();
    for _ in 0..fill {
        put_kv(&tree, b"j", &[10]);
    }
    let older = old.version();
    let newer = tree.read_snapshot().version() + 2;
    assert!(newer < 0xFF, "the versions differ only in their last byte");
    // Between `k ‖ !newer` and `k ‖ !older`, both `k ‖ FF×7 ‖ _`.
    let between: Vec<Vec<u8>> = (0xFF - newer as u8 + 1..0xFF - older as u8)
        .map(|x| [&b"k"[..], &[0xFF; 7], &[x]].concat())
        .collect();
    let mut txn = tree.begin_txn();
    for key in &between {
        tree.put(&mut txn, key, Bytes::from_static(&[10])).unwrap();
    }
    tree.commit(&mut txn).unwrap();
    put_kv(&tree, b"k", &[10]);
    assert_eq!(tree.read_snapshot().version(), newer);
    tree.flush().unwrap();

    let file = crate::sst::SstReader::open(&sst_files(dir.path())[0]).unwrap();
    let scan = file.scan_prefix_filtered(b"k", u64::MAX, &gt(40)).unwrap();
    assert_eq!(scan.skipped, want_skipped, "the layout this test is about");
    let k: Vec<_> = scan.rows.iter().filter(|(key, _)| key.as_ref() == b"k").cloned().collect();
    assert_eq!(k, vec![(Bytes::from_static(b"k"), None)]);
    let at = tree.read_snapshot();
    assert_eq!(filtered(&tree, &at, b"k", &gt(40)), vec![]);
    assert_eq!(filtered(&tree, &old, b"k", &gt(40)), vec![row("k", 50)]);
    drop((k, scan, file, at, old));
}
