use super::*;

// --- v5 zone map + scan_prefix_filtered --------------------------------

/// Synthetic field_id for the `year` column in zone-map tests. In
/// production this comes from the catalog (`c:F:` rows); here we use a
/// small constant so the test is hermetic.
const YEAR_FIELD_ID: u32 = 1;

/// Build an SST of "movie" entries (one int field "year") with the given
/// (id, year) pairs, in id-sorted order. Returns the reader.
fn build_movie_sst(path: &Path, entries: &[(u64, u32)]) -> SstReader {
    use crate::zone::ZoneFieldExtractor;

    // Naive extractor: parse our test format (just the year as the value).
    let extractor: ZoneFieldExtractor = std::sync::Arc::new(
        move |_internal_key: &[u8], value: &[u8]| -> Vec<(u32, [u8; 8])> {
            // Test value format: 4 bytes BE u32 of `year`.
            if value.len() != 4 {
                return Vec::new();
            }
            let year = u32::from_be_bytes(value.try_into().unwrap()) as u64;
            vec![(YEAR_FIELD_ID, year.to_be_bytes())]
        },
    );

    let mut writer = SstWriter::new_with_zone_extractor(path, Some(extractor)).unwrap();
    for &(id, year) in entries {
        let user_key = KeyBuilder::object(1, id);
        let internal_key = InternalKey::new(&user_key, 1);
        let value = Bytes::copy_from_slice(&year.to_be_bytes());
        writer.add(internal_key.as_bytes(), &Some(value)).unwrap();
    }
    writer.finish().unwrap();
    SstReader::open(path).unwrap()
}

#[test]
fn v5_sst_carries_zone_map() {
    let dir = tempfile::tempdir().unwrap();
    let entries: Vec<(u64, u32)> = (0u64..32).map(|i| (i, 1900 + i as u32)).collect();
    let reader = build_movie_sst(&dir.path().join("v5.sst"), &entries);

    let zone = reader.zone_map().expect("v5 SST must carry zone map");
    // 32 entries / 16-per-block = 2 blocks. Block 0: years 1900-1915.
    // Block 1: years 1916-1931.
    let (min0, max0) = zone.bounds(0, YEAR_FIELD_ID).unwrap();
    assert_eq!(min0, 1900);
    assert_eq!(max0, 1915);
    let (min1, max1) = zone.bounds(1, YEAR_FIELD_ID).unwrap();
    assert_eq!(min1, 1916);
    assert_eq!(max1, 1931);
}

#[test]
fn scan_prefix_filtered_skips_blocks_that_cant_match() {
    use crate::zone::{CompareOp, FieldPredicate};

    let dir = tempfile::tempdir().unwrap();
    // 4 blocks of 16 entries each. Years are tightly clustered per block:
    // block 0: 1900-1915, 1: 1916-1931, 2: 1932-1947, 3: 1948-1963.
    let entries: Vec<(u64, u32)> = (0u64..64).map(|i| (i, 1900 + i as u32)).collect();
    let reader = build_movie_sst(&dir.path().join("filt.sst"), &entries);

    // year > 1940 must skip blocks 0 and 1 entirely (their max < 1940).
    // Predicate target = 1940 encoded as u64.
    let predicate = FieldPredicate {
        field_id: YEAR_FIELD_ID,
        op: CompareOp::Gt,
        target: 1940,
    };
    let prefix = KeyBuilder::object_prefix(1);
    let results = reader.scan_prefix_filtered(&prefix, u64::MAX, &predicate).unwrap();
    // Block 2 entries 32..47 → years 1932..1947, of which 1941..1947 match (>1940 → 7 entries).
    // Block 3 entries 48..63 → years 1948..1963, all 16 match.
    // Caller re-evaluates predicate; for now we just check the candidate
    // set was correctly narrowed to entries in blocks 2 & 3 = 32 entries
    // (the filter doesn't apply the predicate itself).
    assert_eq!(results.rows.len(), 32, "should include entries from blocks 2+3 only");
    assert_eq!(results.skipped, vec![0, 1], "blocks 0 and 1 are skipped");
}

/// Build the movie SST (one int field "year" + a zone extractor) with a
/// chosen compression, so the v6 `scan_prefix_filtered` path can be compared
/// against the v5 oracle.
fn build_movie_sst_with(
    path: &Path,
    entries: &[(u64, u32)],
    compression: SstCompression,
) -> SstReader {
    use crate::zone::ZoneFieldExtractor;
    let extractor: ZoneFieldExtractor = std::sync::Arc::new(
        move |_k: &[u8], value: &[u8]| -> Vec<(u32, [u8; 8])> {
            if value.len() != 4 {
                return Vec::new();
            }
            let year = u32::from_be_bytes(value.try_into().unwrap()) as u64;
            vec![(YEAR_FIELD_ID, year.to_be_bytes())]
        },
    );
    let mut writer =
        SstWriter::new_with_options(path, Some(extractor), compression).unwrap();
    for &(id, year) in entries {
        let user_key = KeyBuilder::object(1, id);
        let internal_key = InternalKey::new(&user_key, 1);
        writer
            .add(internal_key.as_bytes(), &Some(Bytes::copy_from_slice(&year.to_be_bytes())))
            .unwrap();
    }
    writer.finish().unwrap();
    SstReader::open(path).unwrap()
}

#[test]
fn v6_scan_prefix_filtered_matches_v5() {
    use crate::zone::{CompareOp, FieldPredicate};
    let dir = tempfile::tempdir().unwrap();
    // 64 entries / 4 blocks, years tightly clustered per block so the zone
    // map prunes some blocks. The v6 path must skip pruned blocks WITHOUT
    // decompressing them, yet return the same candidate set as v5.
    let entries: Vec<(u64, u32)> = (0u64..64).map(|i| (i, 1900 + i as u32)).collect();
    let r5 = build_movie_sst_with(&dir.path().join("v5.sst"), &entries, SstCompression::None);
    let r6 = build_movie_sst_with(&dir.path().join("v6.sst"), &entries, SstCompression::Lz4);
    assert_eq!(r5.version, SST_VERSION_UNCOMPRESSED);
    assert_eq!(r6.version, SST_VERSION_COMPRESSED);

    let prefix = KeyBuilder::object_prefix(1);
    for (op, target) in [
        (CompareOp::Gt, 1940u64),
        (CompareOp::Ge, 1916),
        (CompareOp::Lt, 1920),
        (CompareOp::Le, 1963),
        (CompareOp::Eq, 1950),
        (CompareOp::Ne, 1900),
    ] {
        let pred = FieldPredicate { field_id: YEAR_FIELD_ID, op, target };
        assert_eq!(
            r5.scan_prefix_filtered(&prefix, u64::MAX, &pred).unwrap(),
            r6.scan_prefix_filtered(&prefix, u64::MAX, &pred).unwrap(),
            "scan_prefix_filtered mismatch for {op:?} {target}"
        );
    }
}

#[test]
fn scan_prefix_filtered_falls_back_when_no_zone_map() {
    use crate::zone::{CompareOp, FieldPredicate};

    // SST built WITHOUT an extractor — no zone map (well, an empty one).
    // scan_prefix_filtered should behave like scan_prefix.
    let dir = tempfile::tempdir().unwrap();
    let sst_path = dir.path().join("nofilt.sst");
    let mut writer = SstWriter::new(&sst_path).unwrap();
    for id in 0u64..10 {
        let user_key = KeyBuilder::object(1, id);
        let internal_key = InternalKey::new(&user_key, 1);
        writer
            .add(internal_key.as_bytes(), &Some(Bytes::from("v")))
            .unwrap();
    }
    writer.finish().unwrap();
    let reader = SstReader::open(&sst_path).unwrap();

    let predicate = FieldPredicate {
        field_id: YEAR_FIELD_ID,
        op: CompareOp::Gt,
        target: 1900,
    };
    let prefix = KeyBuilder::object_prefix(1);
    // Empty zone map → can't rule out anything → returns everything.
    let results = reader.scan_prefix_filtered(&prefix, u64::MAX, &predicate).unwrap();
    assert_eq!(results.rows.len(), 10);
    assert!(results.skipped.is_empty());
}
