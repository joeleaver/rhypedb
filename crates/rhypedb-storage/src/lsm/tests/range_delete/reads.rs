//! What reads cost, and what keeps a source's range tombstones from being
//! skipped with its rows.

use super::*;
use crate::zone::{CompareOp, FieldPredicate};

const ROWS: u64 = 3000;

fn key(id: u64) -> Vec<u8> {
    [&b"k:"[..], &id.to_be_bytes()].concat()
}

fn filled(config: LsmConfig) -> Arc<LsmTree> {
    let tree = LsmTree::open(config).unwrap();
    let mut txn = tree.begin_txn();
    for id in 0..ROWS {
        put(&tree, &mut txn, &key(id), &id.to_be_bytes());
    }
    tree.commit(&mut txn).unwrap();
    tree
}

/// A long deleted run costs a chunk scan two of its keys per source, whatever
/// its length, in a memtable and in an SST.
#[test]
fn a_bounded_scan_seeks_past_a_deleted_run() {
    for flushed in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let tree = filled(manual_config(dir.path()));
        if flushed {
            tree.flush().unwrap();
        }
        del_range(&tree, &key(10), &key(ROWS - 10));
        let at = tree.read_snapshot();

        let chunk = tree.scan_chunk_raw(&at, b"k:", b"k:", 100).unwrap();
        assert_eq!(chunk.live.len(), 20, "flushed: {flushed}");
        assert_eq!(chunk.visited, 22, "flushed: {flushed}");
        assert_eq!(chunk.high_water.as_deref(), Some(&key(ROWS - 1)[..]));
        assert!(!chunk.more);

        // From inside the run, with a window smaller than the keys it takes.
        let chunk = tree.scan_chunk_raw(&at, b"k:", &key(500), 1).unwrap();
        assert_eq!((chunk.live.len(), chunk.visited, chunk.more), (0, 1, true));
        assert_eq!(chunk.high_water.as_deref(), Some(&key(500)[..]));
        let limited = tree.scan_from_at_limited(&at, b"k:", &key(500), 1).unwrap();
        assert_eq!(limited[0].0, key(ROWS - 10));
    }
}

/// Many one-row deletes are no run: each costs its place in the window, so a
/// chunk's work stays bounded.
#[test]
fn many_small_range_deletes_keep_a_chunk_bounded() {
    let dir = tempfile::tempdir().unwrap();
    let tree = filled(manual_config(dir.path()));
    let mut txn = tree.begin_txn();
    // Not adjacent: those are one range.
    for id in (0..ROWS).step_by(2) {
        tree.delete_range(&mut txn, &key(id), &key(id + 1)).unwrap();
    }
    tree.commit(&mut txn).unwrap();
    let at = tree.read_snapshot();
    let (mut from, mut chunks, mut live) = (b"k:".to_vec(), 0, Vec::new());
    loop {
        let chunk = tree.scan_chunk_raw(&at, b"k:", &from, 100).unwrap();
        assert!(chunk.visited <= 100);
        chunks += 1;
        live.extend(chunk.live);
        match chunk.high_water {
            Some(high) if chunk.more => from = [&high, &b"\0"[..]].concat(),
            _ => break,
        }
    }
    // The last full chunk cannot tell that nothing follows it.
    assert!((ROWS / 100..=ROWS / 100 + 1).contains(&chunks), "{chunks}");
    assert_eq!(live.len() as u64, ROWS / 2);
}

/// The newest SST holds a range tombstone over keys its own key range, bloom
/// filter, blocks and zones say nothing of.
#[test]
fn pruning_a_source_does_not_lose_its_range_tombstones() {
    let dir = tempfile::tempdir().unwrap();
    let tree = filled(LsmConfig {
        zone_extractor: Some(Arc::new(|_, value: &[u8]| {
            value.first_chunk().map(|field| (1, *field)).into_iter().collect()
        })),
        ..manual_config(dir.path())
    });
    tree.flush().unwrap();
    let mut txn = tree.begin_txn();
    tree.delete_range(&mut txn, &key(100), &key(200)).unwrap();
    put(&tree, &mut txn, b"zz", &0u64.to_be_bytes());
    tree.commit(&mut txn).unwrap();
    tree.flush().unwrap();

    let at = tree.read_snapshot();
    assert_eq!(tree.get_at(&at, &key(150)).unwrap(), None);
    assert!(tree.get_at(&at, &key(200)).unwrap().is_some());
    let keys = [key(99), key(100), key(199)];
    let keys: Vec<&[u8]> = keys.iter().map(|k| k.as_slice()).collect();
    let found = tree.multi_get_at(&at, &keys).unwrap();
    assert_eq!(found.iter().map(Option::is_some).collect::<Vec<_>>(), [true, false, false]);
    assert_eq!(tree.count_prefix_at(&at, b"k:").unwrap(), ROWS - 100);
    let prefixes = [&key(150)[..], &key(250)[..]];
    let found = tree.multi_scan_prefix_at(&at, &prefixes).unwrap();
    assert_eq!((found[0].len(), found[1].len()), (0, 1));
    // Every block of the newest SST fails this predicate.
    let predicate = FieldPredicate { field_id: 1, op: CompareOp::Ge, target: 150 };
    let found = tree.scan_prefix_filtered_at(&at, b"k:", &predicate).unwrap();
    assert!(found.iter().all(|(k, _)| !(key(100)..key(200)).contains(&k.to_vec())));
    assert!(found.iter().any(|(k, _)| *k == key(200)));
    assert!(tree.scan_prefix_filtered_at(&at, &key(150), &predicate).unwrap().is_empty());
}

#[test]
fn live_object_ids_leave_out_range_deleted_objects() {
    let object = |ty: u64, id: u64| {
        [&b"o:"[..], &ty.to_be_bytes(), b":", &id.to_be_bytes()].concat()
    };
    let dir = tempfile::tempdir().unwrap();
    let tree = open(dir.path());
    for ty in 1..4 {
        for id in 1..10 {
            put_kv(&tree, &object(ty, id), b"v");
        }
    }
    tree.flush().unwrap();
    del_range(&tree, &object(1, 3), &object(2, 5));
    put_kv(&tree, &object(1, 7), b"again");
    at_every_stage(dir.path(), tree, |tree, stage| {
        let ids = tree.live_object_ids().unwrap();
        let of = |ty: u64| {
            let of_type = ids.iter().filter(|(t, _)| **t == ty);
            of_type.flat_map(|(_, ids)| ids.iter()).collect::<Vec<u64>>()
        };
        assert_eq!(of(1), [1, 2, 7], "{stage}");
        assert_eq!(of(2), [5, 6, 7, 8, 9], "{stage}");
        assert_eq!(of(3).len(), 9, "{stage}");
    });
}

/// Keys and bounds that prefix one another: user keys decide, not the order
/// they are stored in.
#[test]
fn bounds_and_keys_that_prefix_one_another() {
    let keys: [&[u8]; 7] = [b"k", b"k\0", b"k\0\0", b"ka", b"k\xFF", b"k\xFF\xFF\xFF", b"l"];
    for from in keys {
        for to in keys {
            let dir = tempfile::tempdir().unwrap();
            let tree = open(dir.path());
            for k in keys {
                put_kv(&tree, k, b"v");
            }
            del_range(&tree, from, to);
            let check = |stage| {
                for k in keys {
                    let deleted = from <= k && k < to;
                    let got = tree.get_at(&tree.read_snapshot(), k).unwrap();
                    assert_eq!(got.is_none(), deleted, "{k:?} in {from:?}..{to:?} {stage}");
                }
            };
            check("in the memtable");
            tree.flush().unwrap();
            check("flushed");
            tree.compact().unwrap();
            check("compacted");
        }
    }
}

/// Compaction drops neither the rows a read in progress still sees nor the
/// tombstone that hides them from later ones.
#[test]
fn a_read_in_progress_keeps_its_rows_through_compaction() {
    for in_memory in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let config = manual_config(dir.path());
        let tree = if in_memory {
            LsmTree::open_in_memory(config).unwrap()
        } else {
            LsmTree::open(config).unwrap()
        };
        put_kv(&tree, b"k1", b"v");
        put_kv(&tree, b"k2", b"v");
        tree.flush().unwrap();
        let before = tree.read_snapshot();
        del_range(&tree, b"k1", b"k2");
        for _ in 0..2 {
            put_kv(&tree, b"other", b"x");
            tree.flush().unwrap();
            tree.compact().unwrap();
            let seen = tree.scan_prefix_at(&before, b"k").unwrap();
            assert_eq!(text(seen), pairs(&[("k1", "v"), ("k2", "v")]));
            assert!(tree.get_at(&before, b"k1").unwrap().is_some());
            assert_eq!(rows(&tree, b"k"), pairs(&[("k2", "v")]));
            assert_eq!(sst_tombstones(&tree), 1);
        }
        drop(before);
        tree.compact().unwrap();
        assert_eq!((sst_entries(&tree), sst_tombstones(&tree)), (2, 0));
        assert_eq!(rows(&tree, b"k"), pairs(&[("k2", "v")]));
    }
}
