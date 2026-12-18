use super::*;

// -----------------------------------------------------------------
// v6 per-block LZ4 compression: v5-vs-v6 parity (card cmpzqwhse)
// -----------------------------------------------------------------

/// Write `entries` (already in sorted internal-key order) to `path` with the
/// given compression.
fn write_entries(path: &Path, entries: &[(Vec<u8>, MemValue)], compression: SstCompression) {
    let mut w = SstWriter::new_with_options(path, None, compression).unwrap();
    for (k, v) in entries {
        w.add(k, v).unwrap();
    }
    w.finish().unwrap();
}

/// Build the same data as v5 (uncompressed) and v6 (LZ4) and assert every
/// read API returns identical results. v5 is the trusted oracle.
fn assert_v5_v6_parity(
    entries: &[(Vec<u8>, MemValue)],
    probe_user_keys: &[Vec<u8>],
    prefixes: &[Vec<u8>],
    versions: &[u64],
) {
    let dir = tempfile::tempdir().unwrap();
    let p5 = dir.path().join("v5.sst");
    let p6 = dir.path().join("v6.sst");
    write_entries(&p5, entries, SstCompression::None);
    write_entries(&p6, entries, SstCompression::Lz4);
    let r5 = SstReader::open(&p5).unwrap();
    let r6 = SstReader::open(&p6).unwrap();

    // Sanity: the LZ4 file records the compressed version, the other the
    // uncompressed one (v8 / v7: the v6 / v5 layouts plus a meta block).
    assert_eq!(r5.version, SST_VERSION_UNCOMPRESSED);
    assert_eq!(r6.version, SST_VERSION_COMPRESSED);

    // Full iteration order + values.
    let i5: Vec<_> = r5.entry_cursor().map(Result::unwrap).collect();
    let i6: Vec<_> = r6.entry_cursor().map(Result::unwrap).collect();
    assert_eq!(i5, i6, "entry_cursor() mismatch");

    assert_eq!(
        r5.max_version().unwrap(),
        r6.max_version().unwrap(),
        "max_version mismatch"
    );
    assert_eq!(r5.first_user_key, r6.first_user_key, "first_user_key");
    assert_eq!(r5.last_user_key, r6.last_user_key, "last_user_key");

    // Exact-key get for every entry.
    for (k, _) in entries {
        assert_eq!(r5.get(k).unwrap(), r6.get(k).unwrap(), "get({k:?})");
    }

    // get_versioned across snapshots.
    for uk in probe_user_keys {
        for &ver in versions {
            assert_eq!(
                r5.get_versioned(uk, ver).unwrap(),
                r6.get_versioned(uk, ver).unwrap(),
                "get_versioned({uk:?}, {ver})"
            );
        }
    }

    // Batched point lookups (needles must be sorted ascending).
    let needles: Vec<&[u8]> = probe_user_keys.iter().map(|k| k.as_slice()).collect();
    for &ver in versions {
        assert_eq!(
            r5.multi_get_versioned(&needles, ver).unwrap(),
            r6.multi_get_versioned(&needles, ver).unwrap(),
            "multi_get_versioned @ {ver}"
        );
    }

    // Prefix scans (single + batched) across snapshots.
    let pref_refs: Vec<&[u8]> = prefixes.iter().map(|p| p.as_slice()).collect();
    for p in prefixes {
        for &ver in versions {
            assert_eq!(
                r5.scan_prefix(p, ver).unwrap(),
                r6.scan_prefix(p, ver).unwrap(),
                "scan_prefix({p:?}, {ver})"
            );
            assert_eq!(
                r5.scan_prefix_max(p, ver, 3).unwrap(),
                r6.scan_prefix_max(p, ver, 3).unwrap(),
                "scan_prefix_max({p:?}, {ver})"
            );
        }
    }
    for &ver in versions {
        assert_eq!(
            r5.multi_scan_prefix_versioned(&pref_refs, ver).unwrap(),
            r6.multi_scan_prefix_versioned(&pref_refs, ver).unwrap(),
            "multi_scan_prefix_versioned @ {ver}"
        );
    }
}

/// Generate `count` single-version objects under `type_id`, values chosen to
/// be compressible (repetitive) so v6 actually compresses.
fn gen_objects(type_id: u64, count: u64, version: u64) -> Vec<(Vec<u8>, MemValue)> {
    (0..count)
        .map(|i| {
            let key = InternalKey::new(&KeyBuilder::object(type_id, i), version);
            let val = Bytes::from(format!("the-quick-brown-fox-value-number-{}", i % 7));
            (key.as_bytes().to_vec(), Some(val))
        })
        .collect()
}

#[test]
fn v6_parity_single_block() {
    let entries = gen_objects(1, 10, 1); // < 16 entries = one block
    let probes: Vec<Vec<u8>> = (0..12).map(|i| KeyBuilder::object(1, i).to_vec()).collect();
    assert_v5_v6_parity(
        &entries,
        &probes,
        &[KeyBuilder::object_prefix(1).to_vec()],
        &[0, 1, 2],
    );
}

#[test]
fn v6_parity_multi_block() {
    // 100 entries across multiple types -> many 16-entry blocks.
    let mut entries = gen_objects(1, 100, 1);
    entries.extend(gen_objects(2, 100, 1));
    let mut probes: Vec<Vec<u8>> =
        (0..100).map(|i| KeyBuilder::object(1, i).to_vec()).collect();
    probes.extend((0..100).map(|i| KeyBuilder::object(2, i).to_vec()));
    // A miss past the end.
    probes.push(KeyBuilder::object(2, 999).to_vec());
    assert_v5_v6_parity(
        &entries,
        &probes,
        &[
            KeyBuilder::object_prefix(1).to_vec(),
            KeyBuilder::object_prefix(2).to_vec(),
        ],
        &[0, 1, 2],
    );
}

#[test]
fn v6_parity_straddle_block_versions() {
    // One user key carries many versions so they straddle the 16-entry
    // sparse-index block boundary (the documented data-loss class). Pad with
    // single-version neighbors so the multi-version key lands across 15->16.
    let mut entries: Vec<(Vec<u8>, MemValue)> = Vec::new();
    // 14 filler keys (ids 0..14), one version each.
    for i in 0..14u64 {
        let k = InternalKey::new(&KeyBuilder::object(1, i), 1);
        entries.push((k.as_bytes().to_vec(), Some(Bytes::from(format!("f{i}")))));
    }
    // Key id=14 with 6 descending versions (10,8,6,4,2,1) -> spans the
    // block-0/block-1 boundary (entry index 14..20).
    for ver in [10u64, 8, 6, 4, 2, 1] {
        let k = InternalKey::new(&KeyBuilder::object(1, 14), ver);
        entries.push((k.as_bytes().to_vec(), Some(Bytes::from(format!("v{ver}")))));
    }
    // Trailing keys after the multi-version run.
    for i in 15..40u64 {
        let k = InternalKey::new(&KeyBuilder::object(1, i), 1);
        entries.push((k.as_bytes().to_vec(), Some(Bytes::from(format!("t{i}")))));
    }
    let probes: Vec<Vec<u8>> = (0..40).map(|i| KeyBuilder::object(1, i).to_vec()).collect();
    // Snapshots that select different versions of key 14.
    assert_v5_v6_parity(
        &entries,
        &probes,
        &[KeyBuilder::object_prefix(1).to_vec()],
        &[0, 1, 2, 3, 5, 7, 9, 10, 11],
    );
}

#[test]
fn v6_parity_tombstones() {
    let mut entries: Vec<(Vec<u8>, MemValue)> = Vec::new();
    for i in 0..30u64 {
        let k = InternalKey::new(&KeyBuilder::object(1, i), 1);
        // Every 5th key is a tombstone, including across block boundaries.
        let v: MemValue = if i % 5 == 0 {
            None
        } else {
            Some(Bytes::from(format!("v{i}")))
        };
        entries.push((k.as_bytes().to_vec(), v));
    }
    let probes: Vec<Vec<u8>> = (0..30).map(|i| KeyBuilder::object(1, i).to_vec()).collect();
    assert_v5_v6_parity(
        &entries,
        &probes,
        &[KeyBuilder::object_prefix(1).to_vec()],
        &[0, 1],
    );
}

#[test]
fn v6_parity_empty_and_single() {
    // Empty SST.
    let dir = tempfile::tempdir().unwrap();
    let pe = dir.path().join("empty.sst");
    write_entries(&pe, &[], SstCompression::Lz4);
    let re = SstReader::open(&pe).unwrap();
    assert_eq!(re.version, SST_VERSION_COMPRESSED);
    assert_eq!(re.entry_cursor().count(), 0);
    assert_eq!(re.max_version().unwrap(), 0);
    assert!(re.get(b"anything........").unwrap().is_none());
    assert!(re.get_versioned(b"x", 1).unwrap().is_none());

    // Single-entry SST.
    let entries = gen_objects(1, 1, 7);
    let probes = vec![
        KeyBuilder::object(1, 0).to_vec(),
        KeyBuilder::object(1, 1).to_vec(),
    ];
    assert_v5_v6_parity(
        &entries,
        &probes,
        &[KeyBuilder::object_prefix(1).to_vec()],
        &[0, 7, 8],
    );
}

#[test]
fn v6_incompressible_block_round_trips_via_raw_fallback() {
    // Random-ish, high-entropy values so LZ4 would expand -> raw frame
    // fallback. Must still round-trip exactly.
    let mut entries: Vec<(Vec<u8>, MemValue)> = Vec::new();
    for i in 0..40u64 {
        let k = InternalKey::new(&KeyBuilder::object(1, i), 1);
        // Pseudo-random bytes from a splitmix-ish hash.
        let mut v = Vec::with_capacity(32);
        let mut x = i.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        for _ in 0..32 {
            x ^= x >> 30;
            x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
            v.push((x >> 24) as u8);
        }
        entries.push((k.as_bytes().to_vec(), Some(Bytes::from(v))));
    }
    let probes: Vec<Vec<u8>> = (0..40).map(|i| KeyBuilder::object(1, i).to_vec()).collect();
    assert_v5_v6_parity(
        &entries,
        &probes,
        &[KeyBuilder::object_prefix(1).to_vec()],
        &[0, 1],
    );
}

#[test]
fn v6_compresses_repetitive_data() {
    // Sanity: a v6 file of compressible data is meaningfully smaller than v5.
    let entries: Vec<(Vec<u8>, MemValue)> = (0..500u64)
        .map(|i| {
            let k = InternalKey::new(&KeyBuilder::object(1, i), 1);
            (
                k.as_bytes().to_vec(),
                Some(Bytes::from(
                    "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA".to_string(),
                )),
            )
        })
        .collect();
    let dir = tempfile::tempdir().unwrap();
    let p5 = dir.path().join("v5.sst");
    let p6 = dir.path().join("v6.sst");
    write_entries(&p5, &entries, SstCompression::None);
    write_entries(&p6, &entries, SstCompression::Lz4);
    let s5 = std::fs::metadata(&p5).unwrap().len();
    let s6 = std::fs::metadata(&p6).unwrap().len();
    assert!(s6 * 2 < s5, "v6 ({s6}) should be <half v5 ({s5}) here");
    // And it still reads back correctly.
    let r6 = SstReader::open(&p6).unwrap();
    assert_eq!(r6.entry_cursor().map(Result::unwrap).count(), 500);
}

#[test]
fn v6_corrupt_block_errors_without_panic() {
    // Build a >=2-block v6 SST, corrupt block 0's uncomp_len so it exceeds
    // the cap, and confirm a read into block 0 returns SstCorrupted (not a
    // panic). open() succeeds because last_user_key only walks the LAST block.
    let entries = gen_objects(1, 40, 1); // ~3 blocks
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("corrupt.sst");
    write_entries(&path, &entries, SstCompression::Lz4);

    let mut bytes = std::fs::read(&path).unwrap();
    // Block 0 frame starts at offset 8 (after MAGIC+version). uncomp_len is
    // bytes [9..13]; set the high byte huge.
    bytes[9] = 0xFF;
    std::fs::write(&path, &bytes).unwrap();

    let r = SstReader::open(&path).unwrap(); // last block intact
    let k0 = InternalKey::new(&KeyBuilder::object(1, 0), 1);
    assert!(matches!(r.get(k0.as_bytes()), Err(Error::SstCorrupted(_))));
    assert!(matches!(
        r.get_versioned(&KeyBuilder::object(1, 0), 1),
        Err(Error::SstCorrupted(_))
    ));
}

#[test]
fn v6_corrupt_block_fails_fallible_walks() {
    // The fallible walks — used by compaction and (for legacy files)
    // version recovery — must ERROR on a corrupt block, not silently
    // truncate (which would lose data on a compaction rewrite or restore a
    // too-low version counter). A v8 file answers `max_version` from its
    // meta block, which a corrupt data block cannot make too low.
    let entries = gen_objects(1, 40, 1); // ~3 blocks
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("corrupt.sst");
    write_entries(&path, &entries, SstCompression::Lz4);
    let mut bytes = std::fs::read(&path).unwrap();
    bytes[9] = 0xFF; // block 0 uncomp_len MSB -> exceeds the cap
    std::fs::write(&path, &bytes).unwrap();

    let r = SstReader::open(&path).unwrap(); // last block intact
    assert!(matches!(
        r.try_for_each_entry(|_, _| {}),
        Err(Error::SstCorrupted(_))
    ));
    let true_max = entries.iter().map(|(k, _)| InternalKey_version(k)).max().unwrap();
    assert_eq!(r.max_version().unwrap(), true_max, "meta block: exact, never undercounted");
    drop(r);

    // The same corrupt file as a legacy v6 (no meta) must still error.
    strip_meta_to_legacy(&path);
    let legacy = SstReader::open(&path).unwrap();
    assert!(matches!(legacy.max_version(), Err(Error::SstCorrupted(_))));
}

#[allow(non_snake_case)]
fn InternalKey_version(internal_key: &[u8]) -> u64 {
    !u64::from_be_bytes(internal_key[internal_key.len() - 8..].try_into().unwrap())
}
