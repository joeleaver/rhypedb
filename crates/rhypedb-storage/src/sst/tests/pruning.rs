use super::*;

#[test]
fn bloom_filter_persists_in_sst() {
    let dir = tempfile::tempdir().unwrap();
    let sst_path = dir.path().join("bloom.sst");

    let mut writer = SstWriter::new(&sst_path).unwrap();
    let user_key = KeyBuilder::object(1, 42);
    let key = InternalKey::new(&user_key, 1);
    writer.add(key.as_bytes(), &Some(Bytes::from("hi"))).unwrap();
    writer.finish().unwrap();

    let reader = SstReader::open(&sst_path).unwrap();
    // Present key — bloom says might-contain.
    assert!(reader.might_contain(&user_key));
    // Absent key — bloom should say definitely not.
    let absent = KeyBuilder::object(1, 99);
    assert!(!reader.might_contain(&absent));
}

#[test]
fn bloom_filter_no_false_negatives_at_scale() {
    let dir = tempfile::tempdir().unwrap();
    let sst_path = dir.path().join("bloom_scale.sst");
    let count = build_multi_type_sst(&sst_path, 10, 100);
    assert_eq!(count, 1000);

    let reader = SstReader::open(&sst_path).unwrap();

    // All inserted keys must report might-contain (no false negatives).
    for type_id in 1u64..=10 {
        for obj_id in 0u64..100 {
            let key = KeyBuilder::object(type_id, obj_id);
            assert!(
                reader.might_contain(&key),
                "false negative for type {type_id} obj {obj_id}"
            );
        }
    }
}

#[test]
fn bloom_filter_rejects_absent_keys() {
    let dir = tempfile::tempdir().unwrap();
    let sst_path = dir.path().join("bloom_absent.sst");
    build_multi_type_sst(&sst_path, 5, 100);

    let reader = SstReader::open(&sst_path).unwrap();

    // Keys from types not in the SST should mostly be rejected.
    let mut rejected = 0;
    let total = 500;
    for type_id in 100u64..600 {
        let key = KeyBuilder::object(type_id, 0);
        if !reader.might_contain(&key) {
            rejected += 1;
        }
    }
    let rejection_rate = rejected as f64 / total as f64;
    eprintln!(
        "bloom rejection rate for absent keys: {:.3} ({rejected}/{total})",
        rejection_rate
    );
    // With ~1% FPR, we should reject ~99% of absent keys.
    assert!(
        rejection_rate > 0.95,
        "bloom rejected only {rejection_rate} of absent keys, expected > 0.95"
    );
}

#[test]
fn get_short_circuits_via_bloom() {
    let dir = tempfile::tempdir().unwrap();
    let sst_path = dir.path().join("short_circuit.sst");
    build_multi_type_sst(&sst_path, 3, 50);

    let reader = SstReader::open(&sst_path).unwrap();

    // Key for a type not in the SST.
    let absent_user = KeyBuilder::object(99, 0);
    let absent_internal = InternalKey::new(&absent_user, 1);
    assert_eq!(reader.get(absent_internal.as_bytes()).unwrap(), None);
    assert_eq!(reader.get_versioned(&absent_user, u64::MAX).unwrap(), None);

    // Present key still works.
    let present_user = KeyBuilder::object(2, 10);
    let present_internal = InternalKey::new(&present_user, 1);
    let result = reader.get(present_internal.as_bytes()).unwrap();
    assert!(result.is_some());
}

#[test]
fn empty_sst_has_no_bloom_false_match() {
    let dir = tempfile::tempdir().unwrap();
    let sst_path = dir.path().join("empty_bloom.sst");
    let writer = SstWriter::new(&sst_path).unwrap();
    writer.finish().unwrap();

    let reader = SstReader::open(&sst_path).unwrap();
    let key = KeyBuilder::object(1, 0);
    // Empty bloom filter must reject everything.
    assert!(!reader.might_contain(&key));
}

// --- range pruning (first_key / last_key + overlap checks) ---

#[test]
fn first_and_last_key_are_accurate() {
    // Write 50 entries; the first key should be obj(1,0), the last obj(1,49).
    // last_key is computed by walking the last data block (not just
    // the last sparse-index entry, which only records each block's first
    // key — so a naive impl would return obj(1,48) here).
    let dir = tempfile::tempdir().unwrap();
    let sst_path = dir.path().join("range.sst");
    let mut writer = SstWriter::new(&sst_path).unwrap();
    for id in 0..50u64 {
        let key = InternalKey::new(&KeyBuilder::object(1, id), 1);
        writer.add(key.as_bytes(), &Some(Bytes::from("v"))).unwrap();
    }
    writer.finish().unwrap();
    let reader = SstReader::open(&sst_path).unwrap();

    let first = InternalKey::new(&KeyBuilder::object(1, 0), 1);
    let last = InternalKey::new(&KeyBuilder::object(1, 49), 1);
    assert_eq!(reader.first_key.as_deref(), Some(first.as_bytes()));
    assert_eq!(reader.last_key.as_deref(), Some(last.as_bytes()));
}

#[test]
fn first_and_last_key_for_empty_sst() {
    let dir = tempfile::tempdir().unwrap();
    let sst_path = dir.path().join("empty.sst");
    SstWriter::new(&sst_path).unwrap().finish().unwrap();
    let reader = SstReader::open(&sst_path).unwrap();
    assert!(reader.first_key.is_none());
    assert!(reader.last_key.is_none());
}

#[test]
fn range_overlaps_sorted_skips_above_and_below() {
    let dir = tempfile::tempdir().unwrap();
    let reader = build_dense_object_sst(&dir.path().join("e.sst"), 100);
    // Range is obj(1,0)..obj(1,99).

    // Entirely below.
    let below: Vec<Bytes> = vec![KeyBuilder::object(0, 5), KeyBuilder::object(0, 9)];
    let refs: Vec<&[u8]> = below.iter().map(|k| k.as_ref()).collect();
    assert!(
        !reader.range_overlaps_sorted(&refs),
        "all-below batch should be pruned"
    );

    // Entirely above.
    let above: Vec<Bytes> = vec![KeyBuilder::object(2, 0), KeyBuilder::object(2, 9)];
    let refs: Vec<&[u8]> = above.iter().map(|k| k.as_ref()).collect();
    assert!(
        !reader.range_overlaps_sorted(&refs),
        "all-above batch should be pruned"
    );

    // Straddling — must not be pruned.
    let straddle: Vec<Bytes> = vec![KeyBuilder::object(0, 5), KeyBuilder::object(1, 50)];
    let refs: Vec<&[u8]> = straddle.iter().map(|k| k.as_ref()).collect();
    assert!(reader.range_overlaps_sorted(&refs));

    // Entirely inside.
    let inside: Vec<Bytes> = vec![KeyBuilder::object(1, 10), KeyBuilder::object(1, 20)];
    let refs: Vec<&[u8]> = inside.iter().map(|k| k.as_ref()).collect();
    assert!(reader.range_overlaps_sorted(&refs));
}

#[test]
fn range_overlaps_sorted_empty_inputs() {
    let dir = tempfile::tempdir().unwrap();
    let reader = build_dense_object_sst(&dir.path().join("e.sst"), 10);
    // Empty needle batch: never overlaps (nothing to look up).
    assert!(!reader.range_overlaps_sorted(&[]));

    // Empty SST: never overlaps (no entries to match).
    let empty_sst_path = dir.path().join("empty.sst");
    SstWriter::new(&empty_sst_path).unwrap().finish().unwrap();
    let empty_reader = SstReader::open(&empty_sst_path).unwrap();
    let needle = KeyBuilder::object(1, 0);
    assert!(!empty_reader.range_overlaps_sorted(&[needle.as_ref()]));
}

#[test]
fn prefix_range_overlaps_sorted_skips_above_and_below() {
    // SST has edges from src 10..20 on rel 7. Range is e:10..7.. to e:19..7..N.
    let dir = tempfile::tempdir().unwrap();
    let sst_path = dir.path().join("e.sst");
    let mut writer = SstWriter::new(&sst_path).unwrap();
    for src in 10u64..20 {
        for tgt in 0u64..3 {
            let key = InternalKey::new(&KeyBuilder::edge(src, 7, tgt), 1);
            writer.add(key.as_bytes(), &Some(Bytes::from("v"))).unwrap();
        }
    }
    writer.finish().unwrap();
    let reader = SstReader::open(&sst_path).unwrap();

    // All prefixes target src > 19 — entirely above.
    let above: Vec<Bytes> =
        vec![KeyBuilder::edge_prefix(50, 7), KeyBuilder::edge_prefix(100, 7)];
    let refs: Vec<&[u8]> = above.iter().map(|p| p.as_ref()).collect();
    assert!(
        !reader.prefix_range_overlaps_sorted(&refs),
        "all-above prefix batch should be pruned"
    );

    // All prefixes target src < 10 — entirely below.
    let below: Vec<Bytes> =
        vec![KeyBuilder::edge_prefix(1, 7), KeyBuilder::edge_prefix(5, 7)];
    let refs: Vec<&[u8]> = below.iter().map(|p| p.as_ref()).collect();
    assert!(
        !reader.prefix_range_overlaps_sorted(&refs),
        "all-below prefix batch should be pruned"
    );

    // Prefix that lands inside the range — must not be pruned.
    let inside: Vec<Bytes> = vec![KeyBuilder::edge_prefix(15, 7)];
    let refs: Vec<&[u8]> = inside.iter().map(|p| p.as_ref()).collect();
    assert!(reader.prefix_range_overlaps_sorted(&refs));
}

/// A file of `keys`, each at version 1, written in internal-key order.
fn sst_of(path: &std::path::Path, keys: &[&[u8]]) -> SstReader {
    let mut entries: Vec<InternalKey> = keys.iter().map(|k| InternalKey::new(k, 1)).collect();
    entries.sort_by(|a, b| a.as_bytes().cmp(b.as_bytes()));
    let mut writer = SstWriter::new(path).unwrap();
    for key in &entries {
        writer.add(key.as_bytes(), &Some(Bytes::from("v"))).unwrap();
    }
    writer.finish().unwrap();
    SstReader::open(path).unwrap()
}

#[test]
fn overlap_checks_with_prefix_keys_at_both_ends() {
    // GH #143. In internal order the file is `m:b`, `m`, `n:b`, `n`: the
    // first entry's user key is `m:b`, above `m`, and the last's is `n`,
    // below `n:b`.
    let dir = tempfile::tempdir().unwrap();
    let reader = sst_of(&dir.path().join("p.sst"), &[b"m", b"m:b", b"n", b"n:b"]);

    for key in [&b"m"[..], b"m:b", b"n", b"n:b"] {
        assert!(reader.range_overlaps_sorted(&[key]), "{key:?} is in the file");
    }
    for prefix in [&b"m"[..], b"m:", b"n", b"n:", b"n:b", b""] {
        assert!(reader.prefix_range_overlaps_sorted(&[prefix]), "{prefix:?} has rows in the file");
    }

    // Still pruned: needles and prefixes wholly below or above the file's
    // internal-key span. (One inside it, such as `n:c`, which would sort
    // between `n:b` and `n`, keeps the file in play.)
    for key in [&b"l"[..], b"l:b", b"o", b"o:b"] {
        assert!(!reader.range_overlaps_sorted(&[key]), "{key:?} is not in the file");
    }
    assert!(!reader.range_overlaps_sorted(&[b"a", b"b"]));
    assert!(!reader.range_overlaps_sorted(&[b"x", b"y"]));
    for prefix in [&b"l"[..], b"l:", b"o", b"o:"] {
        assert!(!reader.prefix_range_overlaps_sorted(&[prefix]), "{prefix:?} has no rows in the file");
    }
    assert!(!reader.prefix_range_overlaps_sorted(&[b"a", b"l"]));
    // `n:c` would sort between `n:b` and `n`, so the file can't be ruled out.
    assert!(reader.range_overlaps_sorted(&[b"n:c"]));
    assert!(reader.prefix_range_overlaps_sorted(&[b"n:c"]));
    // A batch is in play when any one of its members is.
    assert!(reader.range_overlaps_sorted(&[b"a", b"m", b"z"]));
    assert!(reader.prefix_range_overlaps_sorted(&[b"a", b"n:", b"z"]));
}

#[test]
fn overlap_checks_with_the_empty_key() {
    // The empty key's entries come last: its user key is below every other.
    let dir = tempfile::tempdir().unwrap();
    let reader = sst_of(&dir.path().join("e.sst"), &[b"", b"q"]);
    assert!(reader.range_overlaps_sorted(&[b""]));
    assert!(reader.range_overlaps_sorted(&[b"q"]));
    assert!(reader.prefix_range_overlaps_sorted(&[b"q"]));
    assert!(reader.prefix_range_overlaps_sorted(&[b""]));
    // Below the file's first entry, `q`, it is pruned. Above `q` it is not:
    // the empty key's entries, `FF…`, come after every key but `FF…` ones.
    assert!(!reader.range_overlaps_sorted(&[b"a"]));
    assert!(!reader.prefix_range_overlaps_sorted(&[b"a"]));
    assert!(reader.range_overlaps_sorted(&[b"r"]));
    assert!(reader.prefix_range_overlaps_sorted(&[b"r"]));
}
