//! The object-id high-water through flushes, bottommost compactions and
//! reopens (GH #115): a deleted object's id stays counted even once its
//! tombstone shadows nothing, or a range delete hid its row.

use super::*;
use crate::key::KeyBuilder;

fn write(tree: &LsmTree, key: &[u8], put: bool) {
    let mut txn = tree.begin_txn();
    if put {
        tree.put(&mut txn, key, Bytes::from_static(b"v")).unwrap();
    } else {
        tree.delete(&mut txn, key).unwrap();
    }
    tree.commit(&mut txn).unwrap();
}

/// Objects 1:3 and 1:7 and 2:9, then 1:7 and 2:9 deleted, each step flushed
/// so the full compaction merges several SSTs and is bottommost.
fn seed(tree: &LsmTree) {
    for (t, id) in [(1, 3), (1, 7), (2, 9)] {
        write(tree, &KeyBuilder::object(t, id), true);
    }
    tree.flush().unwrap();
    write(tree, &KeyBuilder::object(1, 7), false);
    tree.flush().unwrap();
    write(tree, &KeyBuilder::object(2, 9), false);
    tree.flush().unwrap();
}

fn assert_census(tree: &LsmTree) {
    let census = tree.object_id_census().unwrap();
    assert_eq!(census.high_water, Some(9), "the deleted 2:9 is the highest id ever stored");
    assert_eq!(census.live.len(), 1);
    assert_eq!(census.live[&1].iter().collect::<Vec<_>>(), vec![3]);
}

#[test]
fn bottommost_compaction_keeps_each_types_highest_tombstone_on_disk() {
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();
    seed(&tree);
    assert_census(&tree);
    tree.compact().unwrap();
    assert_eq!(tree.sst_count(), 1);
    assert_census(&tree);
    // The kept tombstones still read as absent.
    let snap = tree.read_snapshot();
    assert_eq!(tree.get_at(&snap, &KeyBuilder::object(1, 7)).unwrap(), None);
    assert_eq!(tree.get_at(&snap, &KeyBuilder::object(2, 9)).unwrap(), None);
    assert_eq!(tree.scan_prefix_at(&snap, &KeyBuilder::all_objects_prefix()).unwrap().len(), 1);
    drop(tree);

    // After a reopen (the WAL holds nothing: every write was flushed).
    let tree = LsmTree::open(test_config(dir.path())).unwrap();
    assert_census(&tree);
}

#[test]
fn bottommost_compaction_keeps_each_types_highest_tombstone_in_memory() {
    let tree = LsmTree::open_in_memory(LsmConfig::new("unused")).unwrap();
    seed(&tree);
    tree.compact().unwrap();
    assert_census(&tree);
}

#[test]
fn compacting_only_tombstones_still_leaves_the_high_water() {
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();
    write(&tree, &KeyBuilder::object(4, 11), true);
    tree.flush().unwrap();
    write(&tree, &KeyBuilder::object(4, 11), false);
    tree.flush().unwrap();
    tree.compact().unwrap();
    // Before, everything merged was erased and no SST was kept.
    assert_eq!(tree.sst_count(), 1);
    drop(tree);
    let tree = LsmTree::open(test_config(dir.path())).unwrap();
    let census = tree.object_id_census().unwrap();
    assert_eq!(census.high_water, Some(11));
    assert!(census.live.is_empty());
}

/// Objects `first..=last` of type 1, in one commit.
fn put_objects(tree: &LsmTree, first: u64, last: u64) {
    let mut txn = tree.begin_txn();
    for id in first..=last {
        tree.put(&mut txn, &KeyBuilder::object(1, id), Bytes::from(vec![b'v'; 100])).unwrap();
    }
    tree.commit(&mut txn).unwrap();
}

/// Delete type 1's objects from `first` on, whatever their number.
fn delete_from(tree: &LsmTree, first: u64) {
    let mut txn = tree.begin_txn();
    tree.delete_range(&mut txn, &KeyBuilder::object(1, first), &KeyBuilder::object(2, 0)).unwrap();
    tree.commit(&mut txn).unwrap();
}

/// Type 1 holds the objects `1..=live`, and `highest` is the highest id ever used.
fn assert_ids(tree: &LsmTree, live: u64, highest: u64, ctx: &str) {
    let census = tree.object_id_census().unwrap();
    assert_eq!(census.high_water, Some(highest), "the highest id, {ctx}");
    let got: Vec<u64> = census.live.get(&1).into_iter().flatten().collect();
    assert_eq!(got, (1..=live).collect::<Vec<_>>(), "the live ids, {ctx}");
    let rows = tree.scan_prefix_at(&tree.read_snapshot(), &KeyBuilder::object_prefix(1)).unwrap();
    assert_eq!(rows.len() as u64, live, "the live rows, {ctx}");
}

fn manual_config(dir: &std::path::Path) -> LsmConfig {
    LsmConfig { memtable_flush_size: usize::MAX, ..test_config(dir) }
}

/// The newest objects range-deleted, seen from the WAL, from SSTs and after
/// compactions, each time right away and after a reopen.
#[test]
fn range_deleted_ids_stay_counted_at_every_stage() {
    // Whether the rows are in an SST of their own, older than the delete's.
    for apart in [false, true] {
        for first_deleted in [4, 1] {
            let dir = tempfile::tempdir().unwrap();
            let mut tree = LsmTree::open(manual_config(dir.path())).unwrap();
            put_objects(&tree, 1, 60);
            if apart {
                tree.flush().unwrap();
            }
            delete_from(&tree, first_deleted);
            for stage in ["commit", "flush", "compaction", "second compaction"] {
                match stage {
                    "commit" => {}
                    "flush" => tree.flush().unwrap(),
                    _ => tree.compact().unwrap(),
                }
                let ctx = format!("after the {stage}, apart: {apart}, from {first_deleted}");
                assert_ids(&tree, first_deleted - 1, 60, &ctx);
                drop(tree);
                tree = LsmTree::open(manual_config(dir.path())).unwrap();
                assert_ids(&tree, first_deleted - 1, 60, &format!("{ctx}, reopened"));
            }
            // The space did come back: the live rows and one tombstone.
            let mut entries = 0;
            for sst in &tree.levels().ssts {
                assert!(sst.tombstones().is_none());
                sst.try_for_each_entry(|_, _| entries += 1).unwrap();
            }
            assert_eq!(entries, first_deleted, "from {first_deleted}");
        }
    }
}

#[test]
fn range_deleted_ids_stay_counted_in_memory() {
    let tree = LsmTree::open_in_memory(LsmConfig::new("unused")).unwrap();
    put_objects(&tree, 1, 60);
    tree.flush().unwrap();
    delete_from(&tree, 1);
    tree.flush().unwrap();
    assert_ids(&tree, 0, 60, "flushed");
    tree.compact().unwrap();
    assert_ids(&tree, 0, 60, "compacted");
}

/// A merge above an older file keeps every point tombstone, but drops the rows
/// a range tombstone hides all the same.
#[test]
fn a_merge_that_is_not_bottommost_keeps_range_deleted_ids_counted() {
    let dir = tempfile::tempdir().unwrap();
    let config = || LsmConfig { compact_trigger_ssts: 2, ..manual_config(dir.path()) };
    let tree = LsmTree::open(config()).unwrap();
    put_objects(&tree, 1, 1000);
    tree.flush().unwrap();
    let oldest = tree.levels().ssts[0].path().to_path_buf();
    put_objects(&tree, 1001, 1060);
    tree.flush().unwrap();
    delete_from(&tree, 1001);
    tree.flush().unwrap();
    tree.compact_tiered().unwrap();
    let levels = tree.levels();
    assert_eq!(levels.ssts.len(), 2, "the two newer files were merged");
    assert_eq!(levels.ssts[0].path(), oldest, "the oldest was not");
    assert_eq!(levels.ssts[1].max_entry_count(), 1, "the hidden rows are gone, but one");
    drop(levels);
    assert_ids(&tree, 1000, 1060, "merged");
    drop(tree);
    let tree = LsmTree::open(config()).unwrap();
    assert_ids(&tree, 1000, 1060, "reopened");
    tree.compact().unwrap();
    assert_ids(&tree, 1000, 1060, "all merged");
}

/// An id given out in a transaction that range-deletes the object before it
/// commits is used too.
#[test]
fn an_id_created_and_range_deleted_in_one_transaction_stays_counted() {
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(manual_config(dir.path())).unwrap();
    let mut txn = tree.begin_txn();
    for (t, id) in [(1, 1), (1, 8), (1, 9), (2, 7)] {
        tree.put(&mut txn, &KeyBuilder::object(t, id), Bytes::from_static(b"v")).unwrap();
    }
    tree.put_unchecked(&mut txn, &KeyBuilder::object(2, 12), Bytes::from_static(b"v")).unwrap();
    txn.end_statement();
    let (from, to) = (KeyBuilder::object(1, 2), KeyBuilder::object(3, 0));
    tree.delete_range(&mut txn, &from, &to).unwrap();
    txn.end_statement();
    assert_eq!(tree.scan_prefix(&txn, &KeyBuilder::all_objects_prefix()).unwrap().len(), 1);
    // Again, over what the first left; then a row it must not touch.
    tree.delete_range(&mut txn, &from, &to).unwrap();
    tree.put(&mut txn, &KeyBuilder::object(1, 3), Bytes::from_static(b"w")).unwrap();
    tree.commit(&mut txn).unwrap();
    let check = |tree: &LsmTree| {
        let census = tree.object_id_census().unwrap();
        assert_eq!(census.high_water, Some(12));
        assert_eq!(census.live.len(), 1);
        assert_eq!(census.live[&1].iter().collect::<Vec<_>>(), vec![1, 3]);
    };
    check(&tree);
    drop(tree);
    let tree = LsmTree::open(manual_config(dir.path())).unwrap();
    check(&tree);
    tree.flush().unwrap();
    tree.compact().unwrap();
    check(&tree);
}

/// The kept tombstones are too small to draw compactions: with nothing new to
/// merge there is none, and purge after purge rewrites only what is new, not
/// the big file (GH #146).
#[test]
fn kept_tombstones_do_not_make_compaction_repeat() {
    let dir = tempfile::tempdir().unwrap();
    let config = || LsmConfig { compact_trigger_ssts: 2, ..manual_config(dir.path()) };
    let mut tree = LsmTree::open(config()).unwrap();
    let purge = |tree: &LsmTree| {
        let mut txn = tree.begin_txn();
        tree.delete_range(&mut txn, b"o:", b"o;").unwrap();
        tree.commit(&mut txn).unwrap();
    };
    // The big file: other data, and the tombstones the first purge leaves, of
    // enough types to fill several blocks. Every later purge covers them.
    let mut txn = tree.begin_txn();
    for i in 0..3000u32 {
        tree.put(&mut txn, format!("z:{i:05}").as_bytes(), Bytes::from(vec![b'v'; 100])).unwrap();
    }
    for type_id in 1..=200 {
        tree.put(&mut txn, &KeyBuilder::object(type_id, 50), Bytes::from_static(b"v")).unwrap();
    }
    tree.commit(&mut txn).unwrap();
    purge(&tree);
    tree.flush().unwrap();
    tree.compact().unwrap();
    let paths = |tree: &LsmTree| -> Vec<_> {
        tree.levels().ssts.iter().map(|s| s.path().to_path_buf()).collect()
    };
    let big = paths(&tree)[0].clone();
    assert!(tree.levels().ssts[0].size_between(b"o:", b"o;") > 0, "the kept ones have blocks");
    for round in 1..=12u64 {
        put_objects(&tree, round * 50 + 1, round * 50 + 50);
        tree.flush().unwrap();
        purge(&tree);
        tree.flush().unwrap();
        tree.compact_tiered().unwrap();
        let settled = paths(&tree);
        assert_eq!(settled[0], big, "round {round} rewrote the big file");
        assert!(settled.len() <= 3, "round {round} left {} files", settled.len());
        tree.compact_tiered().unwrap();
        assert_eq!(paths(&tree), settled, "round {round}: compacted again with nothing new");
        if round % 4 == 0 {
            drop(tree);
            tree = LsmTree::open(config()).unwrap();
            tree.compact_tiered().unwrap();
            assert_eq!(paths(&tree), settled, "round {round}: compacted again after a reopen");
        }
        assert_ids(&tree, 0, round * 50 + 50, &format!("round {round}"));
    }
}

/// Without range deletes, the files keep the version older releases read,
/// kept tombstones or not.
#[test]
fn kept_tombstones_do_not_change_the_file_version() {
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(manual_config(dir.path())).unwrap();
    seed(&tree);
    tree.compact().unwrap();
    assert_census(&tree);
    assert!(tree.levels().ssts.iter().all(|s| !s.needs_range_deletes()));
}
