//! The object-id high-water through flushes, bottommost compactions and
//! reopens (GH #115): a deleted object's id stays counted even once its
//! tombstone shadows nothing.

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
    assert_eq!(tree.get_at(snap, &KeyBuilder::object(1, 7)).unwrap(), None);
    assert_eq!(tree.get_at(snap, &KeyBuilder::object(2, 9)).unwrap(), None);
    assert_eq!(tree.scan_prefix_at(snap, &KeyBuilder::all_objects_prefix()).unwrap().len(), 1);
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
