//! Every read of a tree that needs a damaged block fails, and one that doesn't
//! still works. (What counts as damage, byte by byte: `sst/tests/corrupt.rs`.
//! Range scans: `lsm/range_scan/tests/corrupt.rs`.)

use super::*;
use crate::zone::{CompareOp, FieldPredicate};

const PREFIX: &[u8] = b"k:";

/// 160 rows of 17-byte internal keys: 10 blocks of 16.
const ROWS: usize = 160;

fn key(n: usize) -> Vec<u8> {
    format!("k:{n:07}").into_bytes()
}

fn config(dir: &Path, compression: SstCompression) -> LsmConfig {
    LsmConfig {
        memtable_flush_size: usize::MAX,
        block_compression: compression,
        ..test_config(dir)
    }
}

/// Offset of the `n`th frame of a compressed file. Frames, from offset 8:
/// `[flag u8][uncomp_len u32][payload_len u32][payload]`.
fn frame(bytes: &[u8], n: usize) -> usize {
    (0..n).fold(8, |at, _| at + 9 + u32::from_be_bytes(bytes[at + 5..at + 9].try_into().unwrap()) as usize)
}

/// Offset of the first stored key for row `n`.
fn key_at(bytes: &[u8], n: usize) -> usize {
    bytes.windows(9).position(|w| w == key(n)).unwrap()
}

type Damage = fn(&mut [u8]);

/// Ways to damage block 5 (rows 80..96) or its index entry.
const DAMAGE: [(&str, SstCompression, Damage); 7] = [
    ("a key length past the block", SstCompression::None, |b| {
        let at = key_at(b, 80);
        b[at - 8] = 0x7F;
    }),
    ("a value length past the block", SstCompression::None, |b| {
        let at = key_at(b, 90);
        b[at - 4] = 0x7F;
    }),
    ("bytes left over", SstCompression::None, |b| {
        let at = key_at(b, 95);
        b[at - 1] -= 1;
    }),
    ("a key that moved", SstCompression::None, |b| {
        let at = key_at(b, 88);
        b[at] = b'z';
    }),
    ("a block that does not decompress", SstCompression::Lz4, |b| {
        let at = frame(b, 5);
        assert_eq!(b[at], 1, "stored compressed");
        b[at + 4] ^= 1;
    }),
    ("a compressed length past the data", SstCompression::Lz4, |b| {
        let at = frame(b, 5);
        b[at + 5] = 0x7F;
    }),
    ("a damaged index key", SstCompression::None, |b| {
        // Only the index repeats a key, and it comes after the data.
        let at = b.windows(9).rposition(|w| w == key(80)).unwrap();
        b[at + 8] = b'9';
    }),
];

/// A tree of one file that `damage` has changed, opened again.
fn damaged_tree(dir: &Path, compression: SstCompression, damage: Damage) -> Arc<LsmTree> {
    let tree = LsmTree::open(config(dir, compression)).unwrap();
    let mut txn = tree.begin_txn();
    for n in 0..ROWS {
        tree.put(&mut txn, &key(n), Bytes::from_static(b"a value, a value")).unwrap();
    }
    tree.commit(&mut txn).unwrap();
    drop(txn);
    tree.flush().unwrap();
    // Windows won't overwrite a file that is still mapped.
    drop(tree);
    let path = sst_files(dir).pop().unwrap();
    let mut bytes = std::fs::read(&path).unwrap();
    damage(&mut bytes);
    std::fs::write(&path, bytes).unwrap();
    LsmTree::open(config(dir, compression)).unwrap()
}

fn assert_corrupted<T: std::fmt::Debug>(what: &str, read: &str, result: crate::Result<T>) {
    // The error names the file, so an operator can find it.
    assert!(
        matches!(&result, Err(Error::SstCorrupted(e)) if e.contains(".sst")),
        "{what}: {read} returned {result:?}"
    );
}

#[test]
fn every_read_that_needs_a_damaged_block_fails() {
    for (what, compression, damage) in DAMAGE {
        let dir = tempfile::tempdir().unwrap();
        let tree = damaged_tree(dir.path(), compression, damage);
        let txn = tree.begin_txn();
        let snap = tree.read_snapshot();
        let all: Vec<Vec<u8>> = (0..ROWS).map(key).collect();
        let all: Vec<&[u8]> = all.iter().map(|k| k.as_ref()).collect();
        let ge = FieldPredicate { field_id: 1, op: CompareOp::Ge, target: 0 };

        assert_corrupted(what, "scan_prefix", tree.scan_prefix(&txn, PREFIX));
        assert_corrupted(what, "scan_prefix_at", tree.scan_prefix_at(&snap, PREFIX));
        assert_corrupted(what, "scan_prefix_filtered_at", tree.scan_prefix_filtered_at(&snap, PREFIX, &ge));
        assert_corrupted(what, "multi_scan_prefix_at", tree.multi_scan_prefix_at(&snap, &[PREFIX]));
        assert_corrupted(what, "multi_scan_prefix_at of each", tree.multi_scan_prefix_at(&snap, &all));
        assert_corrupted(what, "count_prefix_at", tree.count_prefix_at(&snap, PREFIX));
        assert_corrupted(what, "scan_prefix_at_limited", tree.scan_prefix_at_limited(&snap, PREFIX, 100));
        assert_corrupted(what, "scan_from_at_limited", tree.scan_from_at_limited(&snap, PREFIX, &key(70), 40));
        assert_corrupted(what, "scan_chunk_raw", tree.scan_chunk_raw(&snap, PREFIX, &key(70), 40).map(|_| ()));
        assert_corrupted(what, "multi_get_at", tree.multi_get_at(&snap, &all));
        // Existence checks: no row of the block may be reported missing.
        for n in 80..96 {
            for (read, result) in [
                ("get", tree.get(&txn, &key(n)).map(|v| v.is_some())),
                ("get_at", tree.get_at(&snap, &key(n)).map(|v| v.is_some())),
                ("scan", tree.scan_prefix_at_limited(&snap, &key(n), 1).map(|rows| !rows.is_empty())),
            ] {
                match result {
                    Ok(found) => assert!(found, "{what}: {read} says row {n} is not there"),
                    Err(e) => assert!(matches!(e, Error::SstCorrupted(_)), "{what}: {read}: {e}"),
                }
            }
        }

        // Reads that end before the block, or start behind it.
        assert_eq!(tree.scan_prefix_at_limited(&snap, PREFIX, 70).unwrap().len(), 70, "{what}");
        assert_eq!(tree.scan_prefix_at(&snap, b"k:000001").unwrap().len(), 10, "{what}");
        assert_eq!(tree.scan_prefix_at(&snap, b"k:000012").unwrap().len(), 10, "{what}");
        assert_eq!(tree.scan_from_at_limited(&snap, PREFIX, &key(100), 500).unwrap().len(), 60, "{what}");
        assert!(tree.get_at(&snap, &key(20)).unwrap().is_some(), "{what}");
        assert!(tree.get_at(&snap, &key(120)).unwrap().is_some(), "{what}");
    }
}

/// Merging a damaged file would write the loss down for good, and then delete
/// the file it could still be recovered from.
#[test]
fn compaction_refuses_a_damaged_file_and_keeps_it() {
    for (what, compression, damage) in DAMAGE {
        let dir = tempfile::tempdir().unwrap();
        let tree = damaged_tree(dir.path(), compression, damage);
        let damaged_file = sst_files(dir.path()).pop().unwrap();
        put_kv(&tree, b"k:other", b"v");
        tree.flush().unwrap();
        assert_corrupted(what, "compact", tree.compact());
        assert!(damaged_file.exists(), "{what}");
        assert_corrupted(what, "scan_prefix_at", tree.scan_prefix_at(&tree.read_snapshot(), PREFIX));
    }
}

/// `live_object_ids` walks the files that have no object-id summary.
#[test]
fn live_object_ids_fails_on_a_damaged_block() {
    use crate::key::KeyBuilder;

    for compression in [SstCompression::None, SstCompression::Lz4] {
        let dir = tempfile::tempdir().unwrap();
        let tree = LsmTree::open(config(dir.path(), compression)).unwrap();
        let mut txn = tree.begin_txn();
        for id in 0..ROWS as u64 {
            tree.put(&mut txn, &KeyBuilder::object(1, id), Bytes::from_static(b"a value, a value")).unwrap();
        }
        tree.commit(&mut txn).unwrap();
        drop(txn);
        tree.flush().unwrap();
        drop(tree);
        let path = sst_files(dir.path()).pop().unwrap();
        crate::sst::legacy::strip_meta_to_legacy(&path);
        let mut bytes = std::fs::read(&path).unwrap();
        let at = match compression {
            SstCompression::None => {
                let key = KeyBuilder::object(1, 85);
                bytes.windows(key.len()).position(|w| w == key).unwrap() - 8
            }
            SstCompression::Lz4 => frame(&bytes, 5) + 1,
        };
        bytes[at] = 0x7F;
        std::fs::write(&path, bytes).unwrap();
        // Opening walks such a file for its newest version, which is the first
        // read to meet the block.
        let opened = LsmTree::open(config(dir.path(), compression)).and_then(|t| t.live_object_ids());
        assert_corrupted("no summary", "live_object_ids", opened);
    }
}
