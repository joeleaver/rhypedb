//! Prefix scans over keys that continue with 0xFF bytes (GH #145).
//!
//! Internal keys are `user_key ‖ !version`, and `!version` starts with 0xFF
//! bytes, so a stored key `K` sorts among the keys that extend it with 0xFF:
//! after `K‖FF‖01`, before `K‖FF×9`, and even between two of `K`'s own versions
//! when another key continues `K‖FF×7‖…`. A scan must neither stop at `K` when
//! it is below the prefix nor take it twice when it is in it.

use std::ops::Bound::{self, Included, Unbounded};
use std::ops::RangeBounds;

use super::*;
use crate::lsm::{RangeScanOptions, ScanDirection};
use crate::zone::{CompareOp, FieldPredicate};

/// Where a test's rows live when it reads them.
#[derive(Debug, Clone, Copy)]
enum Placement {
    Memtable,
    Sst,
    /// All in an SST without compression, which `multi_scan_prefix_at` walks
    /// for all its prefixes at once.
    UncompressedSst,
    /// The first half of the writes in an SST, the rest in the memtable.
    Both,
}

const PLACEMENTS: [Placement; 4] =
    [Placement::Memtable, Placement::Sst, Placement::UncompressedSst, Placement::Both];

/// A tree holding `writes` (in order, one commit each) as `placement` says.
fn tree_with(dir: &Path, writes: &[(Vec<u8>, Vec<u8>)], placement: Placement) -> Arc<LsmTree> {
    let tree = LsmTree::open(LsmConfig {
        // Flush only when the test says so.
        memtable_flush_size: 1 << 30,
        sync_on_commit: false,
        block_compression: match placement {
            Placement::UncompressedSst => SstCompression::None,
            _ => SstCompression::Lz4,
        },
        ..test_config(dir)
    })
    .unwrap();
    for (i, (k, v)) in writes.iter().enumerate() {
        put_kv(&tree, k, v);
        if matches!(placement, Placement::Both) && i + 1 == writes.len() / 2 {
            tree.flush().unwrap();
        }
    }
    if matches!(placement, Placement::Sst | Placement::UncompressedSst) {
        tree.flush().unwrap();
    }
    tree
}

fn rows(rows: Vec<(Bytes, Bytes)>) -> Vec<(Vec<u8>, Vec<u8>)> {
    rows.into_iter().map(|(k, v)| (k.to_vec(), v.to_vec())).collect()
}

fn names(rows: Vec<(Bytes, Bytes)>) -> Vec<Vec<u8>> {
    rows.into_iter().map(|(k, _)| k.to_vec()).collect()
}

/// What a sorted map holding `writes` has under `prefix`.
fn model(writes: &[(Vec<u8>, Vec<u8>)], prefix: &[u8]) -> Vec<(Vec<u8>, Vec<u8>)> {
    let map: std::collections::BTreeMap<_, _> = writes.iter().cloned().collect();
    map.into_iter().filter(|(k, _)| k.starts_with(prefix)).collect()
}

/// Every unbounded prefix read of `tree` under `prefix` returns `want`.
fn assert_prefix_reads(tree: &LsmTree, prefix: &[u8], want: &[(Vec<u8>, Vec<u8>)], what: &str) {
    assert_filtered_read(tree, prefix, want, what);
    assert_unfiltered_reads(tree, prefix, want, what);
}

fn assert_filtered_read(tree: &LsmTree, prefix: &[u8], want: &[(Vec<u8>, Vec<u8>)], what: &str) {
    let snap = tree.read_snapshot();
    // Every value matches: the predicate prunes no block.
    let any = FieldPredicate { field_id: 1, op: CompareOp::Ge, target: 0 };
    assert_eq!(
        rows(tree.scan_prefix_filtered_at(&snap, prefix, &any).unwrap()),
        want,
        "scan_prefix_filtered_at {what}"
    );
}

/// The prefix reads but `scan_prefix_filtered_at`.
fn assert_unfiltered_reads(tree: &LsmTree, prefix: &[u8], want: &[(Vec<u8>, Vec<u8>)], what: &str) {
    let snap = tree.read_snapshot();
    assert_eq!(rows(tree.scan_prefix_at(&snap, prefix).unwrap()), want, "scan_prefix_at {what}");
    let txn = tree.begin_txn();
    assert_eq!(rows(tree.scan_prefix(&txn, prefix).unwrap()), want, "txn scan_prefix {what}");
    // The batch's prefixes must be disjoint: add one only beside a non-empty prefix.
    let batch: &[&[u8]] = if prefix.is_empty() { &[prefix] } else { &[prefix, b"zz"] };
    let multi = tree.multi_scan_prefix_at(&snap, batch).unwrap();
    assert_eq!(rows(multi[0].clone()), want, "multi_scan_prefix_at {what}");
    assert_eq!(tree.count_prefix_at(&snap, prefix).unwrap(), want.len() as u64, "count_prefix_at {what}");
}

fn writes_of(keys: &[&[u8]]) -> Vec<(Vec<u8>, Vec<u8>)> {
    keys.iter().map(|k| (k.to_vec(), b"v".to_vec())).collect()
}

#[test]
fn a_prefix_scan_under_k_ff_finds_every_key_when_k_is_stored() {
    let keys: [&[u8]; 3] = [b"k", b"k\xff\x01", b"k\xff\xff\xff\xff\xff\xff\xff\xff\xff"];
    for flush in [true, false] {
        let dir = tempfile::tempdir().unwrap();
        let tree = LsmTree::open(test_config(dir.path())).unwrap();
        for k in keys {
            put_kv(&tree, k, b"v");
        }
        if flush {
            tree.flush().unwrap();
        }
        let s = tree.read_snapshot();
        let want: Vec<Bytes> = keys[1..].iter().map(|k| Bytes::copy_from_slice(k)).collect();
        let names = |rows: Vec<(Bytes, Bytes)>| rows.into_iter().map(|(k, _)| k).collect::<Vec<_>>();
        assert_eq!(names(tree.scan_prefix_at(&s, b"k\xff").unwrap()), want, "scan_prefix_at flush={flush}");
        assert_eq!(
            names(tree.scan_chunk_raw(&s, b"k\xff", b"k\xff", 10).unwrap().live),
            want,
            "scan_chunk_raw flush={flush}"
        );
    }
}

#[test]
fn every_prefix_read_skips_a_stored_key_below_the_prefix() {
    let writes = writes_of(&[b"k", b"k\xff\x01", b"k\xff\xff\xff\xff\xff\xff\xff\xff\xff"]);
    for placement in PLACEMENTS {
        let dir = tempfile::tempdir().unwrap();
        let tree = tree_with(dir.path(), &writes, placement);
        let what = format!("{placement:?}");
        assert_prefix_reads(&tree, b"k\xff", &model(&writes, b"k\xff"), &what);
        assert_prefix_reads(&tree, b"k\xff\xff", &model(&writes, b"k\xff\xff"), &what);
    }
}

#[test]
fn a_prefix_of_only_ff_bytes_finds_every_key() {
    let writes = writes_of(&[
        b"\xff",
        b"\xff\x01",
        b"\xff\xff",
        b"\xff\xff\x01",
        b"\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff",
    ]);
    for placement in PLACEMENTS {
        let dir = tempfile::tempdir().unwrap();
        let tree = tree_with(dir.path(), &writes, placement);
        for prefix in [&b"\xff"[..], b"\xff\xff", b"\xff\xff\xff", b"\xff\xff\xff\xff\xff\xff\xff\xff\xff"] {
            let what = format!("{placement:?} prefix {prefix:x?}");
            assert_prefix_reads(&tree, prefix, &model(&writes, prefix), &what);
        }
    }
}

/// `k` written again and again, between writes of keys `k‖FF×7‖x`. With
/// versions counting up from 1, `k`'s version `v` is `k‖FF×7‖(FF-v)`, so these
/// keys sort between `k`'s versions.
fn interleaved_writes() -> Vec<(Vec<u8>, Vec<u8>)> {
    let mut writes = Vec::new();
    for x in 0..64u8 {
        let mut key = b"k".to_vec();
        key.extend_from_slice(&[0xff; 7]);
        key.push(0xff - x);
        writes.push((key, vec![x]));
        if x % 4 == 0 {
            writes.push((b"k".to_vec(), format!("k{x}").into_bytes()));
        }
    }
    writes.push((b"j".to_vec(), b"j".to_vec()));
    writes.push((b"l".to_vec(), b"l".to_vec()));
    writes
}

#[test]
fn a_key_whose_versions_have_other_keys_between_them_comes_once_at_its_newest() {
    let writes = interleaved_writes();
    for placement in PLACEMENTS {
        let dir = tempfile::tempdir().unwrap();
        let tree = tree_with(dir.path(), &writes, placement);
        for prefix in [&b""[..], b"k", b"k\xff\xff\xff\xff\xff\xff\xff"] {
            let what = format!("{placement:?} prefix {prefix:x?}");
            let want = model(&writes, prefix);
            assert_unfiltered_reads(&tree, prefix, &want, &what);
            // An SST's zone-filtered walk (`SstReader::scan_prefix_filtered`)
            // is being reworked for GH #144, which brings this case for it.
            if matches!(placement, Placement::Memtable) {
                assert_filtered_read(&tree, prefix, &want, &what);
            }
        }
    }
}

#[test]
fn an_older_snapshot_reads_the_version_it_sees() {
    let writes = interleaved_writes();
    let (early, late) = writes.split_at(writes.len() / 2);
    let dir = tempfile::tempdir().unwrap();
    let tree = tree_with(dir.path(), early, Placement::Memtable);
    let snap = tree.read_snapshot();
    for (k, v) in late {
        put_kv(&tree, k, v);
    }
    for prefix in [&b""[..], b"k"] {
        let want = model(early, prefix);
        assert_eq!(rows(tree.scan_prefix_at(&snap, prefix).unwrap()), want, "prefix {prefix:x?}");
        let multi = tree.multi_scan_prefix_at(&snap, &[prefix]).unwrap();
        assert_eq!(rows(multi[0].clone()), want, "multi prefix {prefix:x?}");
    }
}

#[test]
fn the_empty_prefix_reads_every_key() {
    // `k` written first and last, with keys that sort between its two versions.
    let mut writes = writes_of(&[b"", b"\x00", b"k", b"k\xff\x01", b"k\xff\xff\xff\xff\xff\xff\xff\xff\xff", b"\xff"]);
    for x in 0xf0..=0xfe {
        let mut key = b"k".to_vec();
        key.extend_from_slice(&[0xff; 7]);
        key.push(x);
        writes.push((key, b"v".to_vec()));
    }
    writes.push((b"k".to_vec(), b"newest".to_vec()));
    for placement in PLACEMENTS {
        let dir = tempfile::tempdir().unwrap();
        let tree = tree_with(dir.path(), &writes, placement);
        let what = format!("{placement:?}");
        let want = model(&writes, b"");
        assert_unfiltered_reads(&tree, b"", &want, &what);
        // See `a_key_whose_versions_have_other_keys_between_them_comes_once_at_its_newest`.
        if matches!(placement, Placement::Memtable) {
            assert_filtered_read(&tree, b"", &want, &what);
        }
    }
}

/// A lower and an upper bound.
type KeyRange<'a> = (Bound<&'a [u8]>, Bound<&'a [u8]>);

/// `scan_range` needs a prefix-free keyspace, so `k` itself isn't stored here;
/// the keys still continue with long runs of 0xFF.
#[test]
fn a_range_scan_over_keys_of_ff_runs_reads_both_ways() {
    let writes = writes_of(&[
        b"k\x00",
        b"k\xff\x01",
        b"k\xff\xfe",
        b"k\xff\xff\xff\xff\xff\xff\xff\xfe",
        b"k\xff\xff\xff\xff\xff\xff\xff\xff\xff",
        b"l",
    ]);
    let bounds: [KeyRange<'_>; 4] = [
        (Included(b"k\xff"), Unbounded),
        (Included(b"k\xff"), Included(b"k\xff\xff\xff\xff\xff\xff\xff\xff\xff")),
        (Included(b"k\xff\xff"), Included(b"k\xff\xff\xff\xff\xff\xff\xff\xff\xff\xff")),
        (Unbounded, Unbounded),
    ];
    for placement in PLACEMENTS {
        let dir = tempfile::tempdir().unwrap();
        let tree = tree_with(dir.path(), &writes, placement);
        for (lower, upper) in bounds {
            let mut want: Vec<Vec<u8>> = writes
                .iter()
                .map(|(k, _)| k.clone())
                .filter(|k| RangeBounds::<[u8]>::contains(&(lower, upper), k.as_slice()))
                .collect();
            for direction in [ScanDirection::Forward, ScanDirection::Reverse] {
                let txn = tree.begin_txn();
                let opts = RangeScanOptions { direction, keys_only: false };
                let got: Vec<Vec<u8>> =
                    tree.scan_range(&txn, lower, upper, opts).unwrap().map(|r| r.unwrap().0.to_vec()).collect();
                if matches!(direction, ScanDirection::Reverse) {
                    want.reverse();
                }
                assert_eq!(got, want, "{placement:?} {lower:x?}..{upper:x?} {direction:?}");
                if matches!(direction, ScanDirection::Reverse) {
                    want.reverse();
                }
            }
        }
    }
}

#[test]
fn bounded_scans_under_k_ff_skip_a_stored_k() {
    let writes = writes_of(&[b"k", b"k\xff\x01", b"k\xff\xff\xff\xff\xff\xff\xff\xff\xff"]);
    for placement in PLACEMENTS {
        let dir = tempfile::tempdir().unwrap();
        let tree = tree_with(dir.path(), &writes, placement);
        let snap = tree.read_snapshot();
        let want = names(model(&writes, b"k\xff").into_iter().map(|(k, v)| (k.into(), v.into())).collect());
        for max in [1, 2, 10] {
            let what = format!("{placement:?} max {max}");
            let got = tree.scan_prefix_at_limited(&snap, b"k\xff", max).unwrap();
            assert_eq!(names(got), want[..max.min(want.len())], "scan_prefix_at_limited {what}");
            let got = tree.scan_from_at_limited(&snap, b"k\xff", b"k\xff\x01", max).unwrap();
            assert_eq!(names(got), want[..max.min(want.len())], "scan_from_at_limited {what}");
        }
    }
}

/// `a` at version 1 (`a‖FF×7‖FE`) sorts between `a\xff`'s versions 512
/// (`a‖FF×7‖FD‖FF`) and 2 (`a‖FF×8‖FD`): `a\xff` must come once, as of 512,
/// and stay deleted when 512 deletes it.
#[test]
fn a_shorter_key_between_two_versions_of_a_longer_one_does_not_bring_back_the_older() {
    for delete in [false, true] {
        let mut writes = vec![(b"a".to_vec(), b"a".to_vec()), (b"a\xff".to_vec(), b"old".to_vec())];
        // Filler commits, so the next write of `a\xff` is past version 256.
        writes.extend((0..600u32).map(|i| (format!("z{i:04}").into_bytes(), b"z".to_vec())));
        for placement in PLACEMENTS {
            let dir = tempfile::tempdir().unwrap();
            let tree = tree_with(dir.path(), &writes, placement);
            // One version per commit from 1, so `a` is at 1 and the next
            // `a\xff` past 512: the order the test is about.
            assert_eq!(tree.read_snapshot().version(), writes.len() as u64, "versions are commit counts");
            let mut want = model(&writes, b"a");
            if delete {
                del_k(&tree, b"a\xff");
                want.retain(|(k, _)| k != b"a\xff");
            } else {
                put_kv(&tree, b"a\xff", b"new");
                want[1].1 = b"new".to_vec();
            }
            let what = format!("{placement:?} delete {delete}");
            assert_unfiltered_reads(&tree, b"a", &want, &what);
            assert_unfiltered_reads(&tree, b"", &[want.clone(), model(&writes, b"z")].concat(), &what);
            if matches!(placement, Placement::Memtable) {
                assert_filtered_read(&tree, b"a", &want, &what);
            }
        }
    }
}
