//! A damaged block is an error at the point the scan needs it, never a result
//! that is quietly short.

use super::*;
use std::ops::Bound::Unbounded;

const ROWS: u64 = 160;

/// One SST of 10 blocks whose bytes `damage` has changed, opened again.
fn damaged(dir: &Path, compression: SstCompression, damage: impl Fn(&mut [u8])) -> Arc<LsmTree> {
    let tree = LsmTree::open(config(dir, compression)).unwrap();
    write(
        &tree,
        (0..ROWS).map(|id| (id_key(id), Some("some value or other"))),
    );
    tree.flush().unwrap();
    drop(tree);
    let file = std::fs::read_dir(dir.join("sst"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .find(|p| p.extension().is_some_and(|e| e == "sst"))
        .unwrap();
    let mut bytes = std::fs::read(&file).unwrap();
    damage(&mut bytes);
    std::fs::write(&file, bytes).unwrap();
    LsmTree::open(config(dir, compression)).unwrap()
}

/// Offset of the first stored entry key for `id` (the data region comes first).
fn key_at(bytes: &[u8], id: u64) -> usize {
    bytes.windows(8).position(|w| w == id_key(id)).unwrap()
}

/// Scan in both directions: exactly the rows before block 5 (ids 80..96) in
/// scan order, then one error, then the end, with nothing held any more.
fn assert_stops_at_block_5(tree: &LsmTree) {
    for opts in [FORWARD, REVERSE] {
        let txn = tree.begin_txn();
        let mut scan = tree.scan_range(&txn, Unbounded, Unbounded, opts).unwrap();
        drop(txn);
        let mut ids = Vec::new();
        let error = loop {
            match scan.next().expect("the scan must not end quietly") {
                Ok((key, _)) => ids.push(id_of(&key)),
                Err(e) => break e,
            }
        };
        assert!(matches!(error, Error::SstCorrupted(_)), "{error}");
        // Walking back, the row just before the bad block can't be decided
        // without it: a newer version might be in there.
        let want: Vec<u64> = match opts.direction {
            ScanDirection::Forward => (0..80).collect(),
            ScanDirection::Reverse => (97..ROWS).rev().collect(),
        };
        assert_eq!(ids, want);
        assert!(scan.next().is_none());
        assert!(scan.next().is_none());
        assert_eq!(tree.txn_manager().active_snapshot_stats().1, 0);
    }
    // Ranges that don't need the block still work. (One up to 79 does: only the
    // block can confirm that nothing more is in range.)
    let (a, b) = (id_key(0), id_key(78));
    assert_eq!(
        keys(tree, Bound::Included(&a), Bound::Included(&b), FORWARD).len(),
        79
    );
    let (a, b) = (id_key(97), id_key(ROWS));
    assert_eq!(
        keys(tree, Bound::Included(&a), Bound::Included(&b), FORWARD).len(),
        63
    );
}

#[test]
fn entry_lengths_that_overrun_the_block() {
    let dir = tempfile::tempdir().unwrap();
    // Entry layout: [key_len u32][value_len u32][key][value].
    let tree = damaged(dir.path(), SstCompression::None, |bytes| {
        let at = key_at(bytes, 90);
        bytes[at - 8] = 0x7F;
    });
    assert_stops_at_block_5(&tree);
}

#[test]
fn a_value_length_that_leaves_bytes_over() {
    let dir = tempfile::tempdir().unwrap();
    let tree = damaged(dir.path(), SstCompression::None, |bytes| {
        // The block's last value, 3 bytes shorter: a walk that stops at the
        // last whole header would take this for the end of the block.
        let at = key_at(bytes, 95);
        bytes[at - 1] -= 3;
    });
    assert_stops_at_block_5(&tree);
}

#[test]
fn keys_that_moved() {
    for id in [80, 88, 95] {
        let dir = tempfile::tempdir().unwrap();
        let tree = damaged(dir.path(), SstCompression::None, |bytes| {
            let at = key_at(bytes, id);
            bytes[at] = 0x55;
        });
        assert_stops_at_block_5(&tree);
    }
}

#[test]
fn a_compressed_block_that_does_not_decompress() {
    let dir = tempfile::tempdir().unwrap();
    let tree = damaged(dir.path(), SstCompression::Lz4, |bytes| {
        // Frames, from offset 8: [flag u8][uncomp_len u32][payload_len u32][payload].
        let mut header = 8;
        for _ in 0..5 {
            let payload_len = bytes[header + 5..header + 9].try_into().unwrap();
            header += 9 + u32::from_be_bytes(payload_len) as usize;
        }
        assert_eq!(bytes[header], 1, "block 5 is stored compressed");
        bytes[header + 4] ^= 1;
    });
    assert_stops_at_block_5(&tree);
}

/// Still in order, so only the sparse index can tell: the version of the
/// block's first entry, which decides who sees it, is not what was written.
#[test]
fn a_first_key_that_is_not_the_one_in_the_index() {
    let dir = tempfile::tempdir().unwrap();
    let tree = damaged(dir.path(), SstCompression::None, |bytes| {
        let at = key_at(bytes, 80);
        bytes[at + 15] ^= 1;
    });
    assert_stops_at_block_5(&tree);
}

/// The index says where a block starts, so a wrong key there could make a scan
/// pass the block by. The block itself is intact.
#[test]
fn a_damaged_index_key() {
    for compression in [SstCompression::None, SstCompression::Lz4] {
        // Block 5 holds ids 80..96; its index key becomes a later one, or (one
        // version up) an earlier one, leaving the index in order.
        for damage in [|key: &mut [u8]| key[7] = 95, |key: &mut [u8]| key[15] -= 1] {
            let dir = tempfile::tempdir().unwrap();
            let tree = damaged(dir.path(), compression, |bytes| {
                let footer_start = bytes.len() - 100;
                let at = bytes[..footer_start]
                    .windows(8)
                    .rposition(|w| w == id_key(80))
                    .unwrap();
                damage(&mut bytes[at..at + 16]);
            });
            assert_stops_at_block_5(&tree);
            // Bounds inside the block, so that the index decides where to look.
            for id in 81..96 {
                let (low, high, at) = (id_key(0), id_key(ROWS), id_key(id));
                for (lower, upper) in [(&low, &at), (&at, &high)] {
                    for opts in [FORWARD, REVERSE] {
                        let txn = tree.begin_txn();
                        let scan = tree
                            .scan_range(&txn, Bound::Included(lower), Bound::Included(upper), opts)
                            .unwrap();
                        assert!(scan.last().unwrap().is_err(), "{id} {opts:?}");
                    }
                }
            }
        }
    }
}

/// The walk back over the bound's own key starts at its oldest version. A
/// damaged index key must not make it start a block early, in the middle of the
/// versions, and miss the one an old snapshot sees.
#[test]
fn a_damaged_index_key_among_the_versions_of_the_bound() {
    use crate::range::KeyRange;
    use crate::range::visible::VisibleCursor;
    use crate::sst::{SstRangeCursor, SstReader};

    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(config(dir.path(), SstCompression::None)).unwrap();
    // Versions 20 down to 1: the last 4 are in the second and last block.
    let key = id_key(7);
    for _ in 0..20 {
        write(&tree, [(key, Some("v"))]);
    }
    tree.flush().unwrap();
    // Windows won't overwrite a file that is still mapped.
    drop(tree);
    let path = crate::lsm::tests::sst_files(dir.path()).pop().unwrap();
    let decide = || {
        let reader = Arc::new(SstReader::open(&path).unwrap());
        let mut cursor = VisibleCursor::new(SstRangeCursor::new(reader), 3, ScanDirection::Reverse);
        cursor.next(&KeyRange::new(Unbounded, Bound::Included(&key)))
    };
    assert_eq!(decide().unwrap().unwrap().version, 3);

    let mut bytes = std::fs::read(&path).unwrap();
    let indexed = crate::key::InternalKey::new(&key, 4).into_bytes();
    let at = bytes.windows(16).rposition(|w| w == indexed).unwrap();
    bytes[at + 7] = 8;
    std::fs::write(&path, bytes).unwrap();
    assert!(matches!(decide(), Err(Error::SstCorrupted(_))));
}
