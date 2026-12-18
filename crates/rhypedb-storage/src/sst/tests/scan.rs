use super::*;

#[test]
fn scan_prefix_returns_matching_entries() {
    let dir = tempfile::tempdir().unwrap();
    let sst_path = dir.path().join("prefix.sst");
    build_multi_type_sst(&sst_path, 5, 100);

    let reader = SstReader::open(&sst_path).unwrap();

    // Scan for objects of type 3 only.
    let prefix = KeyBuilder::object_prefix(3);
    let results = reader.scan_prefix(&prefix, u64::MAX).unwrap();
    assert_eq!(results.len(), 100, "should find all 100 objects of type 3");

    // Verify all results belong to type 3.
    for (user_key, _) in &results {
        assert!(
            user_key.starts_with(&prefix),
            "result {:?} does not start with prefix",
            user_key
        );
    }
}

#[test]
fn scan_prefix_uses_sparse_index() {
    let dir = tempfile::tempdir().unwrap();
    let sst_path = dir.path().join("sparse_scan.sst");
    build_multi_type_sst(&sst_path, 5, 200);

    let reader = SstReader::open(&sst_path).unwrap();

    // Scanning for type 5 (the last block) should start past the first
    // sparse index entry — not at offset 8.
    let prefix = KeyBuilder::object_prefix(5);
    let start = reader.prefix_start_offset(&prefix);
    assert!(
        start > (SST_MAGIC.len() + 4),
        "expected sparse index to skip past header for last-type prefix, got offset {start}"
    );

    // And it should still return the right results.
    let results = reader.scan_prefix(&prefix, u64::MAX).unwrap();
    assert_eq!(results.len(), 200);
}

#[test]
fn scan_prefix_at_start_of_file() {
    let dir = tempfile::tempdir().unwrap();
    let sst_path = dir.path().join("first.sst");
    build_multi_type_sst(&sst_path, 5, 100);

    let reader = SstReader::open(&sst_path).unwrap();
    let prefix = KeyBuilder::object_prefix(1);
    let results = reader.scan_prefix(&prefix, u64::MAX).unwrap();
    assert_eq!(results.len(), 100);
}

#[test]
fn scan_prefix_no_match() {
    let dir = tempfile::tempdir().unwrap();
    let sst_path = dir.path().join("nomatch.sst");
    build_multi_type_sst(&sst_path, 5, 100);

    let reader = SstReader::open(&sst_path).unwrap();
    // Type 99 doesn't exist.
    let prefix = KeyBuilder::object_prefix(99);
    let results = reader.scan_prefix(&prefix, u64::MAX).unwrap();
    assert!(results.is_empty());
}

#[test]
fn scan_prefix_before_all_keys() {
    let dir = tempfile::tempdir().unwrap();
    let sst_path = dir.path().join("before.sst");
    // type ids 10..=14
    let mut writer = SstWriter::new(&sst_path).unwrap();
    for type_id in 10u64..=14 {
        for obj_id in 0u64..50 {
            let key = InternalKey::new(&KeyBuilder::object(type_id, obj_id), 1);
            writer.add(key.as_bytes(), &Some(Bytes::from("x"))).unwrap();
        }
    }
    writer.finish().unwrap();

    let reader = SstReader::open(&sst_path).unwrap();
    // Looking for type 1 — sorts before everything.
    let prefix = KeyBuilder::object_prefix(1);
    let results = reader.scan_prefix(&prefix, u64::MAX).unwrap();
    assert!(results.is_empty());
}

#[test]
fn scan_prefix_empty_sst() {
    let dir = tempfile::tempdir().unwrap();
    let sst_path = dir.path().join("empty.sst");
    let writer = SstWriter::new(&sst_path).unwrap();
    writer.finish().unwrap();

    let reader = SstReader::open(&sst_path).unwrap();
    let prefix = KeyBuilder::object_prefix(1);
    let results = reader.scan_prefix(&prefix, u64::MAX).unwrap();
    assert!(results.is_empty());
}

#[test]
fn scan_prefix_only_returns_latest_version_per_key() {
    let dir = tempfile::tempdir().unwrap();
    let sst_path = dir.path().join("versioned.sst");

    let mut writer = SstWriter::new(&sst_path).unwrap();
    let user_key = KeyBuilder::object(1, 0);
    // Versions in sorted order: highest first (smallest InternalKey bytes).
    for &v in &[10u64, 5, 1] {
        let key = InternalKey::new(&user_key, v);
        writer
            .add(key.as_bytes(), &Some(Bytes::from(format!("v{v}"))))
            .unwrap();
    }
    writer.finish().unwrap();

    let reader = SstReader::open(&sst_path).unwrap();
    let prefix = KeyBuilder::object_prefix(1);
    let results = reader.scan_prefix(&prefix, 7).unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].1, Some(Bytes::from("v5")));
}

#[test]
fn scan_prefix_speedup_via_sparse_index() {
    // Build a 10K-entry SST with 100 types × 100 objects.
    // Scan for the last type (100) — should jump past ~99% of the file.
    let dir = tempfile::tempdir().unwrap();
    let sst_path = dir.path().join("bench.sst");
    let total = build_multi_type_sst(&sst_path, 100, 100);
    assert_eq!(total, 10_000);

    let reader = SstReader::open(&sst_path).unwrap();
    let prefix = KeyBuilder::object_prefix(100);

    let header_size = SST_MAGIC.len() + 4;
    let data_size = reader.data_end - header_size;

    let start = reader.prefix_start_offset(&prefix);
    let bytes_skipped = start - header_size;
    let skipped_pct = (bytes_skipped as f64 / data_size as f64) * 100.0;

    eprintln!(
        "scan_prefix sparse index: skipped {bytes_skipped} / {data_size} bytes ({skipped_pct:.1}%)"
    );

    // For a prefix matching only the last type, we should skip the vast
    // majority of the file (>90%).
    assert!(
        skipped_pct > 90.0,
        "expected to skip >90% of the file, got {skipped_pct:.1}%"
    );

    // And results must be correct.
    let results = reader.scan_prefix(&prefix, u64::MAX).unwrap();
    assert_eq!(results.len(), 100);
}
