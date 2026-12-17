use super::*;

// --- multi_get_versioned (sorted-batch SST sweep) -----------------------

fn ok_value(s: &str) -> Option<MemValue> {
    Some(Some(Bytes::from(s.to_string())))
}

#[test]
fn multi_get_versioned_empty_batch() {
    let dir = tempfile::tempdir().unwrap();
    let reader = build_dense_object_sst(&dir.path().join("e.sst"), 10);
    let results = reader.multi_get_versioned(&[], u64::MAX).unwrap();
    assert!(results.is_empty());
}

#[test]
fn multi_get_versioned_all_hits_within_one_block() {
    let dir = tempfile::tempdir().unwrap();
    let reader = build_dense_object_sst(&dir.path().join("dense.sst"), 32);

    // 5 contiguous needles in the second block (ids 16..21).
    let keys: Vec<Bytes> = (16u64..21).map(|i| KeyBuilder::object(1, i)).collect();
    let refs: Vec<&[u8]> = keys.iter().map(|k| k.as_ref()).collect();
    let results = reader.multi_get_versioned(&refs, u64::MAX).unwrap();

    assert_eq!(results.len(), 5);
    for (offset, val) in results.into_iter().enumerate() {
        let id = 16 + offset as u64;
        assert_eq!(val, ok_value(&format!("v-{id}")));
    }
}

#[test]
fn multi_get_versioned_scattered_triggers_gallop() {
    // 256 objects = 16 sparse blocks. Needles spread across blocks force
    // the threshold gallop to re-seek the sparse index between matches.
    let dir = tempfile::tempdir().unwrap();
    let reader = build_dense_object_sst(&dir.path().join("scattered.sst"), 256);

    let ids: Vec<u64> = vec![3, 47, 100, 175, 230];
    let keys: Vec<Bytes> = ids.iter().map(|&i| KeyBuilder::object(1, i)).collect();
    let refs: Vec<&[u8]> = keys.iter().map(|k| k.as_ref()).collect();
    let results = reader.multi_get_versioned(&refs, u64::MAX).unwrap();

    assert_eq!(results.len(), ids.len());
    for (idx, &id) in ids.iter().enumerate() {
        assert_eq!(results[idx], ok_value(&format!("v-{id}")));
    }
}

#[test]
fn multi_get_versioned_mixed_hits_and_misses() {
    let dir = tempfile::tempdir().unwrap();
    let reader = build_dense_object_sst(&dir.path().join("mixed.sst"), 100);

    // Mix present (in 0..100) with absent (>=100). Sorted ascending.
    let ids: Vec<u64> = vec![5, 42, 99, 150, 200];
    let keys: Vec<Bytes> = ids.iter().map(|&i| KeyBuilder::object(1, i)).collect();
    let refs: Vec<&[u8]> = keys.iter().map(|k| k.as_ref()).collect();
    let results = reader.multi_get_versioned(&refs, u64::MAX).unwrap();

    assert_eq!(results[0], ok_value("v-5"));
    assert_eq!(results[1], ok_value("v-42"));
    assert_eq!(results[2], ok_value("v-99"));
    assert_eq!(results[3], None); // absent
    assert_eq!(results[4], None); // absent
}

#[test]
fn multi_get_versioned_misses_only() {
    // All-misses path: bloom rejects every needle, fast exit.
    let dir = tempfile::tempdir().unwrap();
    let reader = build_dense_object_sst(&dir.path().join("only_low.sst"), 20);

    let ids: Vec<u64> = vec![1000, 2000, 3000];
    let keys: Vec<Bytes> = ids.iter().map(|&i| KeyBuilder::object(1, i)).collect();
    let refs: Vec<&[u8]> = keys.iter().map(|k| k.as_ref()).collect();
    let results = reader.multi_get_versioned(&refs, u64::MAX).unwrap();

    assert_eq!(results, vec![None, None, None]);
}

#[test]
fn multi_get_versioned_tombstone_returned_as_some_none() {
    // Tombstone is the latest visible entry for a key. multi_get_versioned
    // must report Some(None) so the LsmTree caller knows to STOP searching
    // older layers (matching get_versioned's contract).
    let dir = tempfile::tempdir().unwrap();
    let sst_path = dir.path().join("tomb.sst");
    let mut writer = SstWriter::new(&sst_path).unwrap();

    // Sorted order: ids 1..3, with id=2 having a tombstone at version 2 and a put at version 1.
    // InternalKey ordering: higher version first per user key, so tombstone (v2) comes before put (v1).
    let k1 = InternalKey::new(&KeyBuilder::object(1, 1), 1);
    writer
        .add(k1.as_bytes(), &Some(Bytes::from("alive")))
        .unwrap();

    let k2_tomb = InternalKey::new(&KeyBuilder::object(1, 2), 2);
    writer.add(k2_tomb.as_bytes(), &None).unwrap();
    let k2_put = InternalKey::new(&KeyBuilder::object(1, 2), 1);
    writer
        .add(k2_put.as_bytes(), &Some(Bytes::from("dead")))
        .unwrap();

    let k3 = InternalKey::new(&KeyBuilder::object(1, 3), 1);
    writer
        .add(k3.as_bytes(), &Some(Bytes::from("third")))
        .unwrap();

    writer.finish().unwrap();
    let reader = SstReader::open(&sst_path).unwrap();

    let keys: Vec<Bytes> = (1u64..=3).map(|i| KeyBuilder::object(1, i)).collect();
    let refs: Vec<&[u8]> = keys.iter().map(|k| k.as_ref()).collect();
    let results = reader.multi_get_versioned(&refs, u64::MAX).unwrap();

    assert_eq!(results[0], ok_value("alive"));
    assert_eq!(
        results[1],
        Some(None),
        "tombstone must surface as Some(None)"
    );
    assert_eq!(results[2], ok_value("third"));
}

#[test]
fn multi_get_versioned_respects_snapshot_version() {
    // Same user key at v1, v5, v10. Snapshots see the right one.
    let dir = tempfile::tempdir().unwrap();
    let sst_path = dir.path().join("ver.sst");
    let mut writer = SstWriter::new(&sst_path).unwrap();

    let user = KeyBuilder::object(1, 42);
    for &v in &[10u64, 5, 1] {
        let key = InternalKey::new(&user, v);
        writer
            .add(key.as_bytes(), &Some(Bytes::from(format!("v{v}"))))
            .unwrap();
    }
    writer.finish().unwrap();
    let reader = SstReader::open(&sst_path).unwrap();

    let refs: Vec<&[u8]> = vec![user.as_ref()];

    assert_eq!(
        reader.multi_get_versioned(&refs, 10).unwrap()[0],
        ok_value("v10")
    );
    assert_eq!(
        reader.multi_get_versioned(&refs, 7).unwrap()[0],
        ok_value("v5")
    );
    assert_eq!(
        reader.multi_get_versioned(&refs, 3).unwrap()[0],
        ok_value("v1")
    );
    assert_eq!(reader.multi_get_versioned(&refs, 0).unwrap()[0], None);
}

// --- multi_scan_prefix_versioned (sorted-batch SST prefix sweep) -------

/// Build an SST holding `per_src` edges from each source id in 1..=`src_count`
/// on rel_id 7. Edge value is `b"edge-{src}-{tgt}"`. Returns the reader.
fn build_edge_sst(path: &Path, src_count: u64, per_src: u64) -> SstReader {
    let mut writer = SstWriter::new(path).unwrap();
    for src in 1..=src_count {
        for tgt in 0..per_src {
            let user = KeyBuilder::edge(src, 7, tgt);
            let key = InternalKey::new(&user, 1);
            writer
                .add(
                    key.as_bytes(),
                    &Some(Bytes::from(format!("edge-{src}-{tgt}"))),
                )
                .unwrap();
        }
    }
    writer.finish().unwrap();
    SstReader::open(path).unwrap()
}

#[test]
fn multi_scan_prefix_versioned_empty_batch() {
    let dir = tempfile::tempdir().unwrap();
    let reader = build_edge_sst(&dir.path().join("e.sst"), 5, 3);
    let results = reader.multi_scan_prefix_versioned(&[], u64::MAX);
    assert!(results.is_empty());
}

#[test]
fn multi_scan_prefix_versioned_single_prefix_matches_scan_prefix() {
    let dir = tempfile::tempdir().unwrap();
    let reader = build_edge_sst(&dir.path().join("e.sst"), 5, 4);

    let p = KeyBuilder::edge_prefix(3, 7);
    let refs: Vec<&[u8]> = vec![p.as_ref()];
    let batched = reader.multi_scan_prefix_versioned(&refs, u64::MAX);
    let single = reader.scan_prefix(&p, u64::MAX);

    assert_eq!(batched.len(), 1);
    assert_eq!(batched[0], single);
    assert_eq!(batched[0].len(), 4);
}

#[test]
fn multi_scan_prefix_versioned_multiple_disjoint_prefixes() {
    let dir = tempfile::tempdir().unwrap();
    let reader = build_edge_sst(&dir.path().join("e.sst"), 10, 5);

    // Sorted by src id (= sorted bytewise since edge prefix is fixed-width BE).
    let prefixes: Vec<Bytes> = vec![1u64, 3, 7]
        .into_iter()
        .map(|s| KeyBuilder::edge_prefix(s, 7))
        .collect();
    let refs: Vec<&[u8]> = prefixes.iter().map(|p| p.as_ref()).collect();
    let batched = reader.multi_scan_prefix_versioned(&refs, u64::MAX);

    assert_eq!(batched.len(), 3);
    for (idx, src) in [1u64, 3, 7].iter().enumerate() {
        assert_eq!(batched[idx].len(), 5, "src {src} should have 5 entries");
        for (i, (key, _)) in batched[idx].iter().enumerate() {
            let want = KeyBuilder::edge(*src, 7, i as u64);
            assert_eq!(key.as_ref(), want.as_ref());
        }
    }
}

#[test]
fn multi_scan_prefix_versioned_mixed_present_and_absent() {
    // src 1, 5, 9 exist; src 100 and 500 don't. Sorted ascending.
    let dir = tempfile::tempdir().unwrap();
    let reader = build_edge_sst(&dir.path().join("e.sst"), 10, 3);

    let prefixes: Vec<Bytes> = vec![1u64, 5, 9, 100, 500]
        .into_iter()
        .map(|s| KeyBuilder::edge_prefix(s, 7))
        .collect();
    let refs: Vec<&[u8]> = prefixes.iter().map(|p| p.as_ref()).collect();
    let batched = reader.multi_scan_prefix_versioned(&refs, u64::MAX);

    assert_eq!(batched[0].len(), 3); // src 1
    assert_eq!(batched[1].len(), 3); // src 5
    assert_eq!(batched[2].len(), 3); // src 9
    assert_eq!(batched[3].len(), 0); // absent
    assert_eq!(batched[4].len(), 0); // absent
}

#[test]
fn multi_scan_prefix_versioned_scattered_triggers_gallop() {
    // Many SST entries to span multiple sparse blocks; a few far-apart
    // prefixes exercise the threshold gallop in the Less branch.
    let dir = tempfile::tempdir().unwrap();
    let reader = build_edge_sst(&dir.path().join("e.sst"), 200, 2);

    let prefixes: Vec<Bytes> = vec![1u64, 50, 150, 199]
        .into_iter()
        .map(|s| KeyBuilder::edge_prefix(s, 7))
        .collect();
    let refs: Vec<&[u8]> = prefixes.iter().map(|p| p.as_ref()).collect();
    let batched = reader.multi_scan_prefix_versioned(&refs, u64::MAX);

    for (idx, src) in [1u64, 50, 150, 199].iter().enumerate() {
        assert_eq!(batched[idx].len(), 2, "src {src}");
    }
}

#[test]
fn multi_scan_prefix_versioned_tombstone_preserved_as_some_none() {
    // Latest version for an edge is a tombstone; multi_scan_prefix must
    // surface it as Some(None) so the LsmTree merge can suppress an
    // older put from the same or an older layer.
    let dir = tempfile::tempdir().unwrap();
    let sst_path = dir.path().join("e.sst");
    let mut writer = SstWriter::new(&sst_path).unwrap();

    // src 1 has two edges: (1,7,10) live; (1,7,20) tombstoned at v2, put at v1.
    let k_a = InternalKey::new(&KeyBuilder::edge(1, 7, 10), 1);
    writer
        .add(k_a.as_bytes(), &Some(Bytes::from("live")))
        .unwrap();

    let k_b_tomb = InternalKey::new(&KeyBuilder::edge(1, 7, 20), 2);
    writer.add(k_b_tomb.as_bytes(), &None).unwrap();
    let k_b_put = InternalKey::new(&KeyBuilder::edge(1, 7, 20), 1);
    writer
        .add(k_b_put.as_bytes(), &Some(Bytes::from("old")))
        .unwrap();

    // src 3 just to ensure the cursor advances past src 1 cleanly.
    let k_c = InternalKey::new(&KeyBuilder::edge(3, 7, 0), 1);
    writer
        .add(k_c.as_bytes(), &Some(Bytes::from("other")))
        .unwrap();
    writer.finish().unwrap();
    let reader = SstReader::open(&sst_path).unwrap();

    let p = KeyBuilder::edge_prefix(1, 7);
    let refs: Vec<&[u8]> = vec![p.as_ref()];
    let batched = reader.multi_scan_prefix_versioned(&refs, u64::MAX);

    assert_eq!(batched[0].len(), 2);
    // Entries sorted by user_key: (1,7,10) first, then (1,7,20).
    assert_eq!(batched[0][0].1, Some(Bytes::from("live")));
    assert_eq!(batched[0][1].1, None, "tombstone surfaces as Some(None)");
}

#[test]
fn multi_scan_prefix_versioned_respects_snapshot_version() {
    // Edge (1,7,0) at v10 and v5; snapshots at 3, 7, 10 pick the right one.
    let dir = tempfile::tempdir().unwrap();
    let sst_path = dir.path().join("e.sst");
    let mut writer = SstWriter::new(&sst_path).unwrap();

    let user = KeyBuilder::edge(1, 7, 0);
    for &v in &[10u64, 5] {
        let key = InternalKey::new(&user, v);
        writer
            .add(key.as_bytes(), &Some(Bytes::from(format!("v{v}"))))
            .unwrap();
    }
    writer.finish().unwrap();
    let reader = SstReader::open(&sst_path).unwrap();

    let p = KeyBuilder::edge_prefix(1, 7);
    let refs: Vec<&[u8]> = vec![p.as_ref()];

    let r10 = reader.multi_scan_prefix_versioned(&refs, 10);
    assert_eq!(r10[0][0].1, Some(Bytes::from("v10")));

    let r7 = reader.multi_scan_prefix_versioned(&refs, 7);
    assert_eq!(r7[0][0].1, Some(Bytes::from("v5")));

    let r3 = reader.multi_scan_prefix_versioned(&refs, 3);
    assert!(r3[0].is_empty(), "no version <= 3 should be visible");
}

#[test]
fn multi_scan_prefix_versioned_matches_scan_prefix_at_scale() {
    // Differential test: for many prefixes at once, the batch result must
    // exactly equal calling scan_prefix per prefix.
    let dir = tempfile::tempdir().unwrap();
    let reader = build_edge_sst(&dir.path().join("e.sst"), 200, 8);

    let mut srcs: Vec<u64> = (1u64..=200).step_by(5).collect();
    srcs.extend([1, 7, 13, 137, 199]);
    srcs.sort_unstable();
    srcs.dedup();

    let prefixes: Vec<Bytes> = srcs
        .iter()
        .map(|s| KeyBuilder::edge_prefix(*s, 7))
        .collect();
    let refs: Vec<&[u8]> = prefixes.iter().map(|p| p.as_ref()).collect();
    let batched = reader.multi_scan_prefix_versioned(&refs, u64::MAX);

    for (idx, p) in prefixes.iter().enumerate() {
        let single = reader.scan_prefix(p, u64::MAX);
        assert_eq!(
            batched[idx], single,
            "mismatch at prefix idx {idx} (src={})",
            srcs[idx]
        );
    }
}

#[test]
fn multi_get_versioned_matches_get_versioned_at_scale() {
    // Differential test: for a random-ish batch, every result must match
    // calling get_versioned independently. Catches off-by-ones in the
    // gallop and the same-user-key advance.
    let dir = tempfile::tempdir().unwrap();
    let reader = build_dense_object_sst(&dir.path().join("diff.sst"), 1024);

    let ids: Vec<u64> = (0u64..1024)
        .step_by(7)
        .chain([5, 11, 17, 999, 1023, 1500])
        .collect();
    let mut sorted = ids.clone();
    sorted.sort_unstable();
    sorted.dedup();

    let keys: Vec<Bytes> = sorted.iter().map(|&i| KeyBuilder::object(1, i)).collect();
    let refs: Vec<&[u8]> = keys.iter().map(|k| k.as_ref()).collect();
    let batched = reader.multi_get_versioned(&refs, u64::MAX).unwrap();

    for (idx, &id) in sorted.iter().enumerate() {
        let user = KeyBuilder::object(1, id);
        let single = reader.get_versioned(&user, u64::MAX).unwrap();
        assert_eq!(
            batched[idx], single,
            "mismatch at id {id}: batched={:?} single={:?}",
            batched[idx], single
        );
    }
}
