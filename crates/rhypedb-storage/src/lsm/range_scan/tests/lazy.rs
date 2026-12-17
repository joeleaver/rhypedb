//! A scan reads only what the rows taken from it need.

use super::*;
use crate::range::ReadCount;
use std::ops::Bound::{Excluded, Included, Unbounded};

const ROWS: u64 = 20_000;

/// `ROWS` keys dealt round-robin over 3 SSTs, a frozen memtable and the active
/// one, so every source spans the whole range.
fn big_tree(dir: &Path, compression: SstCompression) -> Arc<LsmTree> {
    let tree = LsmTree::open(config(dir, compression)).unwrap();
    for part in 0..5 {
        write(
            &tree,
            (0..ROWS)
                .filter(|id| id % 5 == part)
                .map(|id| (id_key(id), Some("value"))),
        );
        match part {
            0..3 => tree.flush().unwrap(),
            3 => tree.publish_levels(|levels| levels.rotated()),
            _ => {}
        }
    }
    assert_eq!((tree.sst_count(), tree.levels().immutables.len()), (3, 1));
    tree
}

fn take(
    tree: &LsmTree,
    lower: Bound<&[u8]>,
    upper: Bound<&[u8]>,
    opts: RangeScanOptions,
    n: usize,
) -> (Vec<u64>, ReadCount) {
    let txn = tree.begin_txn();
    count_reads(|| {
        tree.scan_range(&txn, lower, upper, opts)
            .unwrap()
            .take(n)
            .map(|row| id_of(&row.unwrap().0))
            .collect()
    })
}

#[test]
fn one_row_of_a_huge_range_reads_a_few_blocks() {
    for compression in [SstCompression::None, SstCompression::Lz4] {
        let dir = tempfile::tempdir().unwrap();
        let tree = big_tree(dir.path(), compression);
        let middle = id_key(ROWS / 2);
        for (lower, upper, opts, want) in [
            (Unbounded, Unbounded, REVERSE, ROWS - 1),
            (Unbounded, Excluded(&middle[..]), REVERSE, ROWS / 2 - 1),
            (Unbounded, Unbounded, FORWARD, 0),
            (Excluded(&middle[..]), Unbounded, FORWARD, ROWS / 2 + 1),
        ] {
            let (ids, read) = take(&tree, lower, upper, opts, 1);
            assert_eq!(ids, [want]);
            // Per SST, at most the block at the bound, the one after it and the
            // one before it, out of 250. Per memtable, two small windows.
            let per_sst = 3;
            assert!((1..=3 * per_sst).contains(&read.blocks), "{read:?}");
            assert!((1..=2 * 12).contains(&read.entries), "{read:?}");

            let (ids, read) = take(&tree, lower, upper, opts, 50);
            assert_eq!(ids.len(), 50);
            assert!(
                read.blocks <= 3 * (per_sst + 1) && read.entries <= 2 * 60,
                "{read:?}"
            );
        }
    }
}

#[test]
fn an_open_scan_that_is_never_read_reads_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let tree = big_tree(dir.path(), SstCompression::None);
    let (_, read) = take(&tree, Unbounded, Unbounded, REVERSE, 0);
    assert_eq!(read, ReadCount::default());
}

#[test]
fn a_short_range_reads_only_its_own_part() {
    let dir = tempfile::tempdir().unwrap();
    let tree = big_tree(dir.path(), SstCompression::Lz4);
    let (from, to) = (id_key(7_000), id_key(7_004));
    for opts in [FORWARD, REVERSE] {
        let (ids, read) = take(&tree, Included(&from), Included(&to), opts, usize::MAX);
        assert_eq!(ids.len(), 5);
        assert!(read.blocks <= 3 * 3 && read.entries <= 2 * 12, "{read:?}");
    }
}

#[test]
fn a_key_with_more_versions_than_fit_in_many_blocks() {
    for compression in [SstCompression::None, SstCompression::Lz4] {
        let dir = tempfile::tempdir().unwrap();
        let tree = LsmTree::open(config(dir.path(), compression)).unwrap();
        write(&tree, [("a", Some("a")), ("z", Some("z"))]);
        // 200 versions is 13 blocks. Each snapshot keeps its version alive.
        let mut snapshots = Vec::new();
        for i in 0..200 {
            let mut txn = tree.begin_txn();
            tree.put(&mut txn, b"hot", Bytes::from(format!("{i}")))
                .unwrap();
            tree.commit(&mut txn).unwrap();
            snapshots.push(tree.begin_txn());
            if i == 120 {
                tree.flush().unwrap();
            }
        }
        for stage in 0..3 {
            match stage {
                1 => tree.flush().unwrap(),
                2 => tree.compact().unwrap(),
                _ => {}
            }
            for (i, txn) in snapshots.iter().enumerate() {
                for opts in [FORWARD, REVERSE] {
                    let mut rows: Vec<_> = tree
                        .scan_range(txn, Unbounded, Unbounded, opts)
                        .unwrap()
                        .map(|row| row.unwrap())
                        .collect();
                    if opts.direction == ScanDirection::Reverse {
                        rows.reverse();
                    }
                    let values: Vec<_> = rows.iter().map(|(_, v)| v.as_ref()).collect();
                    assert_eq!(
                        values,
                        [b"a", format!("{i}").as_bytes(), b"z"],
                        "stage {stage}"
                    );
                }
            }
        }
    }
}

#[test]
fn a_long_run_of_tombstones_is_passed_over() {
    let tree = in_memory();
    write(&tree, (0..10_000).map(|id| (id_key(id), Some("v"))));
    tree.flush().unwrap();
    // Newer SST and memtable each delete half of what lies between the ends.
    write(&tree, (1..5_000).map(|id| (id_key(id), None)));
    tree.flush().unwrap();
    write(&tree, (5_000..9_999).map(|id| (id_key(id), None)));
    let forward = keys(&tree, Unbounded, Unbounded, FORWARD);
    assert_eq!(forward, [id_key(0), id_key(9_999)]);
    let reverse = keys(&tree, Unbounded, Unbounded, REVERSE);
    assert_eq!(reverse, [id_key(9_999), id_key(0)]);
    assert!(
        keys(
            &tree,
            Included(&id_key(1)),
            Excluded(&id_key(9_999)),
            REVERSE
        )
        .is_empty()
    );
}
