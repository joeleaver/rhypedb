//! Batched reads (`multi_get_at`, `multi_scan_prefix_at`) and batched writes.

use super::*;

// --- multi_get_at (sorted-batch across layers) --------------------------

#[test]
fn multi_get_at_returns_input_order_with_unsorted_keys() {
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();

    let mut txn = tree.begin_txn();
    tree.put(&mut txn, b"k:1", Bytes::from("v1")).unwrap();
    tree.put(&mut txn, b"k:2", Bytes::from("v2")).unwrap();
    tree.put(&mut txn, b"k:3", Bytes::from("v3")).unwrap();
    tree.commit(&mut txn).unwrap();

    let snapshot = tree.read_snapshot();
    // Pass keys out of order; output must still match input positions.
    let inputs: Vec<&[u8]> = vec![b"k:3", b"k:1", b"k:2", b"k:missing"];
    let results = tree.multi_get_at(&snapshot, &inputs).unwrap();
    assert_eq!(
        results,
        vec![
            Some(Bytes::from("v3")),
            Some(Bytes::from("v1")),
            Some(Bytes::from("v2")),
            None,
        ]
    );
}

#[test]
fn multi_get_at_memtable_shadows_sst() {
    // Write+flush a value to SST, then overwrite in memtable. The newer
    // memtable entry must win for that key while the others come from SST.
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();

    let mut txn = tree.begin_txn();
    tree.put(&mut txn, b"k:1", Bytes::from("old1")).unwrap();
    tree.put(&mut txn, b"k:2", Bytes::from("old2")).unwrap();
    tree.commit(&mut txn).unwrap();
    tree.flush().unwrap();

    let mut txn2 = tree.begin_txn();
    tree.put(&mut txn2, b"k:1", Bytes::from("new1")).unwrap();
    tree.commit(&mut txn2).unwrap();

    let snapshot = tree.read_snapshot();
    let inputs: Vec<&[u8]> = vec![b"k:1", b"k:2"];
    let results = tree.multi_get_at(&snapshot, &inputs).unwrap();
    assert_eq!(
        results,
        vec![Some(Bytes::from("new1")), Some(Bytes::from("old2"))]
    );
}

#[test]
fn multi_get_at_tombstone_in_newer_layer_shadows_put_in_sst() {
    // SST has a put; memtable has a tombstone for the same key. The
    // tombstone must win — caller sees None, NOT the old SST value.
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();

    let mut txn = tree.begin_txn();
    tree.put(&mut txn, b"alive", Bytes::from("a")).unwrap();
    tree.put(&mut txn, b"dead", Bytes::from("rip")).unwrap();
    tree.commit(&mut txn).unwrap();
    tree.flush().unwrap();

    let mut txn2 = tree.begin_txn();
    tree.delete(&mut txn2, b"dead").unwrap();
    tree.commit(&mut txn2).unwrap();

    let snapshot = tree.read_snapshot();
    let inputs: Vec<&[u8]> = vec![b"alive", b"dead"];
    let results = tree.multi_get_at(&snapshot, &inputs).unwrap();
    assert_eq!(results, vec![Some(Bytes::from("a")), None]);
}

#[test]
fn multi_get_at_empty_input() {
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();
    let snapshot = tree.read_snapshot();
    let results = tree.multi_get_at(&snapshot, &[]).unwrap();
    assert!(results.is_empty());
}

#[test]
fn multi_get_at_duplicate_keys_in_input() {
    // Same key appears twice in input. Both output positions must receive
    // the same value — the sort/reorder must not drop one.
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();

    let mut txn = tree.begin_txn();
    tree.put(&mut txn, b"k", Bytes::from("v")).unwrap();
    tree.commit(&mut txn).unwrap();

    let snapshot = tree.read_snapshot();
    let inputs: Vec<&[u8]> = vec![b"k", b"missing", b"k"];
    let results = tree.multi_get_at(&snapshot, &inputs).unwrap();
    assert_eq!(
        results,
        vec![Some(Bytes::from("v")), None, Some(Bytes::from("v"))]
    );
}

// --- multi_scan_prefix_at (sorted-batch prefix across layers) ----------

#[test]
fn multi_scan_prefix_at_empty_input() {
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();
    let snapshot = tree.read_snapshot();
    let results = tree.multi_scan_prefix_at(&snapshot, &[]).unwrap();
    assert!(results.is_empty());
}

#[test]
fn multi_scan_prefix_at_returns_input_order_with_unsorted_prefixes() {
    // Pass prefixes in non-sorted order; output positions must match input.
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();

    let mut txn = tree.begin_txn();
    tree.put(&mut txn, b"a:1", Bytes::from("a1")).unwrap();
    tree.put(&mut txn, b"b:1", Bytes::from("b1")).unwrap();
    tree.put(&mut txn, b"b:2", Bytes::from("b2")).unwrap();
    tree.put(&mut txn, b"c:1", Bytes::from("c1")).unwrap();
    tree.commit(&mut txn).unwrap();

    let snapshot = tree.read_snapshot();
    // Input order: c, a, b — sorted is a, b, c. Reordering must restore.
    let prefixes: Vec<&[u8]> = vec![b"c:", b"a:", b"b:"];
    let results = tree.multi_scan_prefix_at(&snapshot, &prefixes).unwrap();

    assert_eq!(results.len(), 3);
    // results[0] corresponds to input "c:"
    assert_eq!(results[0].len(), 1);
    assert_eq!(results[0][0].1, Bytes::from("c1"));
    // results[1] corresponds to input "a:"
    assert_eq!(results[1].len(), 1);
    assert_eq!(results[1][0].1, Bytes::from("a1"));
    // results[2] corresponds to input "b:"
    assert_eq!(results[2].len(), 2);
}

#[test]
fn multi_scan_prefix_at_memtable_overwrites_sst() {
    // Write+flush a value to SST, then overwrite a same-prefix key in
    // memtable. The memtable entry must win for that user key while
    // siblings (same prefix, different key) still come from SST.
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();

    let mut txn = tree.begin_txn();
    tree.put(&mut txn, b"p:1", Bytes::from("old1")).unwrap();
    tree.put(&mut txn, b"p:2", Bytes::from("old2")).unwrap();
    tree.commit(&mut txn).unwrap();
    tree.flush().unwrap();

    let mut txn2 = tree.begin_txn();
    tree.put(&mut txn2, b"p:1", Bytes::from("new1")).unwrap();
    tree.commit(&mut txn2).unwrap();

    let snapshot = tree.read_snapshot();
    let prefixes: Vec<&[u8]> = vec![b"p:"];
    let results = tree.multi_scan_prefix_at(&snapshot, &prefixes).unwrap();

    assert_eq!(results[0].len(), 2);
    // BTreeMap output is user-key-sorted.
    assert_eq!(results[0][0].0.as_ref(), b"p:1");
    assert_eq!(results[0][0].1, Bytes::from("new1"));
    assert_eq!(results[0][1].0.as_ref(), b"p:2");
    assert_eq!(results[0][1].1, Bytes::from("old2"));
}

#[test]
fn multi_scan_prefix_at_tombstone_in_newer_layer_drops_sst_entry() {
    // SST has p:1 = "v1" and p:2 = "v2". Memtable tombstones p:1. The
    // prefix scan must return only p:2.
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();

    let mut txn = tree.begin_txn();
    tree.put(&mut txn, b"p:1", Bytes::from("v1")).unwrap();
    tree.put(&mut txn, b"p:2", Bytes::from("v2")).unwrap();
    tree.commit(&mut txn).unwrap();
    tree.flush().unwrap();

    let mut txn2 = tree.begin_txn();
    tree.delete(&mut txn2, b"p:1").unwrap();
    tree.commit(&mut txn2).unwrap();

    let snapshot = tree.read_snapshot();
    let prefixes: Vec<&[u8]> = vec![b"p:"];
    let results = tree.multi_scan_prefix_at(&snapshot, &prefixes).unwrap();

    assert_eq!(results[0].len(), 1);
    assert_eq!(results[0][0].0.as_ref(), b"p:2");
    assert_eq!(results[0][0].1, Bytes::from("v2"));
}

#[test]
fn multi_scan_prefix_at_merges_across_multiple_ssts() {
    // Two flushes → two SSTs. One prefix has entries split across both
    // SSTs; the merge must union them without duplication.
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();

    let mut txn = tree.begin_txn();
    tree.put(&mut txn, b"p:1", Bytes::from("v1")).unwrap();
    tree.put(&mut txn, b"q:1", Bytes::from("q1")).unwrap();
    tree.commit(&mut txn).unwrap();
    tree.flush().unwrap();

    let mut txn2 = tree.begin_txn();
    tree.put(&mut txn2, b"p:2", Bytes::from("v2")).unwrap();
    tree.put(&mut txn2, b"r:1", Bytes::from("r1")).unwrap();
    tree.commit(&mut txn2).unwrap();
    tree.flush().unwrap();

    let snapshot = tree.read_snapshot();
    let prefixes: Vec<&[u8]> = vec![b"p:", b"q:", b"r:"];
    let results = tree.multi_scan_prefix_at(&snapshot, &prefixes).unwrap();

    // p: spans both SSTs (p:1 in older, p:2 in newer).
    assert_eq!(results[0].len(), 2);
    assert_eq!(results[1].len(), 1);
    assert_eq!(results[2].len(), 1);
}

#[test]
fn multi_scan_prefix_at_spans_layers_with_overlapping_entries() {
    // p:1 lives in SST. p:2 lives in active memtable.
    // p:1 then has a fresh put in active memtable — that must overwrite the SST.
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();

    let mut txn = tree.begin_txn();
    tree.put(&mut txn, b"p:1", Bytes::from("sst1")).unwrap();
    tree.commit(&mut txn).unwrap();
    tree.flush().unwrap();

    let mut txn2 = tree.begin_txn();
    tree.put(&mut txn2, b"p:1", Bytes::from("memnew")).unwrap();
    tree.put(&mut txn2, b"p:2", Bytes::from("mem2")).unwrap();
    tree.commit(&mut txn2).unwrap();

    let snapshot = tree.read_snapshot();
    let prefixes: Vec<&[u8]> = vec![b"p:"];
    let results = tree.multi_scan_prefix_at(&snapshot, &prefixes).unwrap();

    assert_eq!(results[0].len(), 2);
    assert_eq!(results[0][0].0.as_ref(), b"p:1");
    assert_eq!(results[0][0].1, Bytes::from("memnew"));
    assert_eq!(results[0][1].0.as_ref(), b"p:2");
    assert_eq!(results[0][1].1, Bytes::from("mem2"));
}

#[test]
fn multi_get_at_correct_across_many_non_overlapping_ssts() {
    // Make 10 SSTs whose key ranges don't overlap (sequential block of
    // user keys per flush). Then look up a mix of present + absent keys
    // that spans multiple SSTs. The range-pruning fast path must produce
    // the same answer as the per-key scan would.
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();

    for block in 0u64..10 {
        let mut txn = tree.begin_txn();
        for i in 0u64..10 {
            let id = block * 100 + i; // ids 0..9, 100..109, 200..209, ...
            let key = format!("k:{id:08}");
            let val = format!("v{id}");
            tree.put(&mut txn, key.as_bytes(), Bytes::from(val))
                .unwrap();
        }
        tree.commit(&mut txn).unwrap();
        tree.flush().unwrap();
    }

    let snapshot = tree.read_snapshot();

    // Mix of present (one per block) + absent (gaps + above the top).
    let present_ids: Vec<u64> = (0u64..10).map(|b| b * 100 + 5).collect();
    let absent_ids: Vec<u64> = vec![50, 150, 250, 5000];
    let mut all: Vec<String> = present_ids.iter().map(|i| format!("k:{i:08}")).collect();
    all.extend(absent_ids.iter().map(|i| format!("k:{i:08}")));

    let refs: Vec<&[u8]> = all.iter().map(|s| s.as_bytes()).collect();
    let results = tree.multi_get_at(&snapshot, &refs).unwrap();

    for (i, id) in present_ids.iter().enumerate() {
        assert_eq!(
            results[i],
            Some(Bytes::from(format!("v{id}"))),
            "missing present id {id} at idx {i}"
        );
    }
    for (offset, absent_id) in absent_ids.iter().enumerate() {
        let idx = present_ids.len() + offset;
        assert!(
            results[idx].is_none(),
            "absent id {absent_id} at idx {idx} unexpectedly returned {:?}",
            results[idx]
        );
    }
}

#[test]
fn multi_scan_prefix_at_correct_across_many_non_overlapping_ssts() {
    // Similar shape, but for prefix scans. 5 SSTs, each holding a few
    // distinct prefix-groups; queries hit a subset; range-prune path
    // must produce the same answers.
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();

    for block in 0u64..5 {
        let mut txn = tree.begin_txn();
        for sub in 0u64..5 {
            // user_key format: "p:<block>:<sub>:item"
            let key = format!("p:{block:02}:{sub:02}:item");
            let val = format!("b{block}s{sub}");
            tree.put(&mut txn, key.as_bytes(), Bytes::from(val))
                .unwrap();
        }
        tree.commit(&mut txn).unwrap();
        tree.flush().unwrap();
    }

    let snapshot = tree.read_snapshot();

    // Scan three prefixes: one from block 1, one from block 3, one absent.
    let prefixes: Vec<&[u8]> = vec![b"p:01:", b"p:03:", b"p:99:"];
    let results = tree.multi_scan_prefix_at(&snapshot, &prefixes).unwrap();

    assert_eq!(results[0].len(), 5, "p:01: should yield 5 entries");
    assert_eq!(results[1].len(), 5, "p:03: should yield 5 entries");
    assert_eq!(results[2].len(), 0, "p:99: should yield nothing");
}

#[test]
fn multi_get_at_spans_multiple_ssts() {
    // Two flushes → two SSTs. Newer SST has the winning version for one
    // key, older SST is the only source for another. Batch must merge
    // newest-first across SSTs.
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();

    let mut txn = tree.begin_txn();
    tree.put(&mut txn, b"a", Bytes::from("a-old")).unwrap();
    tree.put(&mut txn, b"b", Bytes::from("b-only")).unwrap();
    tree.commit(&mut txn).unwrap();
    tree.flush().unwrap();

    let mut txn2 = tree.begin_txn();
    tree.put(&mut txn2, b"a", Bytes::from("a-new")).unwrap();
    tree.put(&mut txn2, b"c", Bytes::from("c-only")).unwrap();
    tree.commit(&mut txn2).unwrap();
    tree.flush().unwrap();

    let snapshot = tree.read_snapshot();
    let inputs: Vec<&[u8]> = vec![b"a", b"b", b"c", b"d"];
    let results = tree.multi_get_at(&snapshot, &inputs).unwrap();
    assert_eq!(
        results,
        vec![
            Some(Bytes::from("a-new")),
            Some(Bytes::from("b-only")),
            Some(Bytes::from("c-only")),
            None,
        ]
    );
}

#[test]
fn put_batch_matches_individual_puts() {
    // Differential test: same N writes via the batch primitive vs N
    // single-call puts must land the same logical state. Catches any
    // version-stamp / write-set mismatch between the two paths.
    let dir_a = tempfile::tempdir().unwrap();
    let tree_a = LsmTree::open(test_config(dir_a.path())).unwrap();
    let dir_b = tempfile::tempdir().unwrap();
    let tree_b = LsmTree::open(test_config(dir_b.path())).unwrap();

    let entries: Vec<(Bytes, Bytes)> = (0..50u64)
        .map(|i| {
            (
                Bytes::from(format!("k{i:03}")),
                Bytes::from(format!("v{i:03}-pad")),
            )
        })
        .collect();

    // Tree A: single-op loop.
    let mut txn_a = tree_a.begin_txn();
    for (k, v) in &entries {
        tree_a.put(&mut txn_a, k, v.clone()).unwrap();
    }
    tree_a.commit(&mut txn_a).unwrap();

    // Tree B: one put_batch call.
    let mut txn_b = tree_b.begin_txn();
    tree_b.put_batch(&mut txn_b, &entries).unwrap();
    tree_b.commit(&mut txn_b).unwrap();

    let snap_a = tree_a.read_snapshot();
    let snap_b = tree_b.read_snapshot();
    for (k, v) in &entries {
        assert_eq!(tree_a.get_at(&snap_a, k).unwrap(), Some(v.clone()));
        assert_eq!(tree_b.get_at(&snap_b, k).unwrap(), Some(v.clone()));
    }
}

#[test]
fn delete_batch_matches_individual_deletes() {
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();

    // Seed 30 keys.
    let mut txn = tree.begin_txn();
    let entries: Vec<(Bytes, Bytes)> = (0..30u64)
        .map(|i| {
            (
                Bytes::from(format!("k{i:03}")),
                Bytes::from(format!("v{i:03}")),
            )
        })
        .collect();
    for (k, v) in &entries {
        tree.put(&mut txn, k, v.clone()).unwrap();
    }
    tree.commit(&mut txn).unwrap();

    // Delete the first 10 single-op and the next 10 via delete_batch;
    // last 10 stay live.
    let mut txn = tree.begin_txn();
    for (k, _) in &entries[..10] {
        tree.delete(&mut txn, k).unwrap();
    }
    let batch_keys: Vec<Bytes> = entries[10..20].iter().map(|(k, _)| k.clone()).collect();
    tree.delete_batch(&mut txn, &batch_keys).unwrap();
    tree.commit(&mut txn).unwrap();

    let snap = tree.read_snapshot();
    for (k, _) in &entries[..20] {
        assert_eq!(
            tree.get_at(&snap, k).unwrap(),
            None,
            "should be tombstoned: {k:?}"
        );
    }
    for (k, v) in &entries[20..] {
        assert_eq!(
            tree.get_at(&snap, k).unwrap(),
            Some(v.clone()),
            "should remain live: {k:?}"
        );
    }
}

#[test]
fn batch_writes_survive_replay() {
    // WAL replay path: a crash after batch writes (no flush) must
    // restore exactly the keys/values the batch staged.
    let dir = tempfile::tempdir().unwrap();
    let entries: Vec<(Bytes, Bytes)> = (0..20u64)
        .map(|i| (Bytes::from(format!("k{i}")), Bytes::from(format!("v{i}"))))
        .collect();

    {
        let tree = LsmTree::open(test_config(dir.path())).unwrap();
        let mut txn = tree.begin_txn();
        tree.put_batch(&mut txn, &entries).unwrap();
        tree.commit(&mut txn).unwrap();
        // Drop without flush — WAL replay must rebuild memtable state.
    }

    let tree = LsmTree::open(test_config(dir.path())).unwrap();
    let snap = tree.read_snapshot();
    for (k, v) in &entries {
        assert_eq!(tree.get_at(&snap, k).unwrap(), Some(v.clone()));
    }
}

#[test]
fn batch_empty_input_is_noop() {
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();
    let mut txn = tree.begin_txn();
    tree.put_batch(&mut txn, &[]).unwrap();
    tree.delete_batch(&mut txn, &[]).unwrap();
    tree.commit(&mut txn).unwrap();
}
