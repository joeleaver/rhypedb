use std::path::Path;

use bytes::Bytes;

use crate::key::InternalKey;
use crate::memtable::MemValue;
use crate::Error;

use super::format::{
    SST_MAGIC, SST_VERSION_COMPRESSED, SST_VERSION_UNCOMPRESSED, SST_VERSION_V5,
    SST_VERSION_V6_LZ4,
};
use super::legacy::strip_meta_to_legacy;
use super::*;

/// A releasing walk (compaction's) yields exactly the plain walk's entries,
/// on both layouts, and slices it handed out before their pages were
/// released still read the original bytes afterwards (they re-fault from
/// the file).
#[test]
fn releasing_cursor_matches_plain_cursor_and_released_slices_stay_valid() {
    for compression in [SstCompression::None, SstCompression::Lz4] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("r.sst");
        let mut w = SstWriter::new_with_options(&path, None, compression).unwrap();
        // ~40 MB: several RELEASE_STEPs, so pages really are released mid-walk.
        for i in 0..20_000u32 {
            let key = InternalKey::new(format!("k{i:08}").as_bytes(), 7);
            let value: Vec<u8> = (0..2000).map(|j| (i as usize * 31 + j) as u8).collect();
            w.add(key.as_bytes(), &Some(Bytes::from(value))).unwrap();
        }
        w.finish().unwrap();
        let r = SstReader::open(&path).unwrap();
        let plain: Vec<_> = r.entry_cursor().map(|e| e.unwrap()).collect();
        let mut early: Option<(Bytes, MemValue)> = None;
        let mut n = 0usize;
        for (i, e) in r.entry_cursor_releasing().enumerate() {
            let e = e.unwrap();
            assert_eq!(e, plain[i], "{compression:?} entry {i}");
            if i == 3 {
                early = Some(e);
            }
            n += 1;
        }
        assert_eq!(n, plain.len());
        // The walk has released everything behind it, including entry 3's
        // pages; its slices must still read the original bytes.
        let (k, v) = early.unwrap();
        assert_eq!(k, plain[3].0);
        assert_eq!(v, plain[3].1);
        let expected: Vec<u8> = (0..2000).map(|j| (3usize * 31 + j) as u8).collect();
        assert_eq!(v.as_deref(), Some(&expected[..]));
        // And the reader still serves point reads over released ranges.
        let key = InternalKey::new(format!("k{:08}", 10u32).as_bytes(), 7);
        assert_eq!(r.get(key.as_bytes()).unwrap(), Some(plain[10].1.clone()));
    }
}

#[test]
fn meta_block_records_versions_and_legacy_files_still_walk() {
    for compression in [SstCompression::None, SstCompression::Lz4] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.sst");
        let mut w = SstWriter::new_with_options(&path, None, compression).unwrap();
        // Versions deliberately out of key order: max is NOT the last entry.
        let entries: Vec<(Vec<u8>, u64)> = vec![
            (b"a".to_vec(), 3),
            (b"b".to_vec(), 900),
            (b"c".to_vec(), 7),
            (b"c".to_vec(), 2),
        ];
        for (k, v) in &entries {
            let ik = InternalKey::new(k, *v);
            w.add(ik.as_bytes(), &Some(Bytes::from_static(b"x"))).unwrap();
        }
        w.finish().unwrap();

        let r = SstReader::open(&path).unwrap();
        assert_eq!(
            r.file_meta(),
            Some(SstFileMeta { min_version: 2, max_version: 900, entry_count: 4 }),
            "{compression:?}"
        );
        assert_eq!(r.max_version().unwrap(), 900);
        assert_eq!(r.max_entry_count(), 4);
        // Copy out of the mmap: `iter` hands back zero-copy slices, and a
        // live slice keeps the file mapped. Windows refuses to rewrite a
        // mapped file (ERROR_USER_MAPPED_FILE), so nothing may still point
        // into it when `strip_meta_to_legacy` runs.
        let all: Vec<_> = r
            .iter()
            .map(|(k, v)| (Bytes::copy_from_slice(&k), v.map(|b| Bytes::copy_from_slice(&b))))
            .collect();
        drop(r);

        strip_meta_to_legacy(&path);
        let legacy = SstReader::open(&path).unwrap();
        assert!(legacy.version == SST_VERSION_V5 || legacy.version == SST_VERSION_V6_LZ4);
        assert_eq!(legacy.file_meta(), None);
        assert_eq!(legacy.max_version().unwrap(), 900, "legacy walk");
        assert_eq!(legacy.iter().collect::<Vec<_>>(), all, "legacy data identical");
        assert_eq!(
            legacy.get_versioned(b"b", u64::MAX).unwrap(),
            Some(Some(Bytes::from_static(b"x")))
        );
    }
}

#[test]
fn empty_sst_meta_is_zero() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("e.sst");
    SstWriter::new(&path).unwrap().finish().unwrap();
    let r = SstReader::open(&path).unwrap();
    assert_eq!(
        r.file_meta(),
        Some(SstFileMeta { min_version: 0, max_version: 0, entry_count: 0 })
    );
}
use crate::key::KeyBuilder;

#[test]
fn write_and_read_sst() {
    let dir = tempfile::tempdir().unwrap();
    let sst_path = dir.path().join("test.sst");

    // Write entries.
    let mut writer = SstWriter::new(&sst_path).unwrap();
    for i in 0u64..100 {
        let key = InternalKey::new(&KeyBuilder::object(1, i), 1);
        let value = Bytes::from(format!("value-{i}"));
        writer.add(key.as_bytes(), &Some(value)).unwrap();
    }
    let meta = writer.finish().unwrap();
    assert_eq!(meta.entry_count, 100);

    // Read back.
    let reader = SstReader::open(&sst_path).unwrap();
    let key = InternalKey::new(&KeyBuilder::object(1, 42), 1);
    let result = reader.get(key.as_bytes()).unwrap();
    assert_eq!(result, Some(Some(Bytes::from("value-42"))));
}

#[test]
fn tombstones_round_trip() {
    let dir = tempfile::tempdir().unwrap();
    let sst_path = dir.path().join("tomb.sst");

    let mut writer = SstWriter::new(&sst_path).unwrap();
    let key = InternalKey::new(b"deleted", 1);
    writer.add(key.as_bytes(), &None).unwrap();
    writer.finish().unwrap();

    let reader = SstReader::open(&sst_path).unwrap();
    let result = reader.get(key.as_bytes()).unwrap();
    assert_eq!(result, Some(None)); // tombstone
}

#[test]
fn missing_key_returns_none() {
    let dir = tempfile::tempdir().unwrap();
    let sst_path = dir.path().join("sparse.sst");

    let mut writer = SstWriter::new(&sst_path).unwrap();
    let key = InternalKey::new(b"exists", 1);
    writer.add(key.as_bytes(), &Some(Bytes::from("yes"))).unwrap();
    writer.finish().unwrap();

    let reader = SstReader::open(&sst_path).unwrap();
    let missing = InternalKey::new(b"missing", 1);
    assert_eq!(reader.get(missing.as_bytes()).unwrap(), None);
}

#[test]
fn versioned_get() {
    let dir = tempfile::tempdir().unwrap();
    let sst_path = dir.path().join("ver.sst");

    let user_key = b"mykey";
    let mut writer = SstWriter::new(&sst_path).unwrap();

    // Add versions in sorted order (version 10 sorts before version 5 due to inversion).
    let k10 = InternalKey::new(user_key, 10);
    let k5 = InternalKey::new(user_key, 5);
    let k1 = InternalKey::new(user_key, 1);

    writer
        .add(k10.as_bytes(), &Some(Bytes::from("v10")))
        .unwrap();
    writer
        .add(k5.as_bytes(), &Some(Bytes::from("v5")))
        .unwrap();
    writer
        .add(k1.as_bytes(), &Some(Bytes::from("v1")))
        .unwrap();
    writer.finish().unwrap();

    let reader = SstReader::open(&sst_path).unwrap();

    assert_eq!(
        reader.get_versioned(user_key, 10).unwrap(),
        Some(Some(Bytes::from("v10")))
    );
    assert_eq!(
        reader.get_versioned(user_key, 7).unwrap(),
        Some(Some(Bytes::from("v5")))
    );
    assert_eq!(
        reader.get_versioned(user_key, 1).unwrap(),
        Some(Some(Bytes::from("v1")))
    );
    assert_eq!(reader.get_versioned(user_key, 0).unwrap(), None);
}

#[test]
fn iterate_all_entries() {
    let dir = tempfile::tempdir().unwrap();
    let sst_path = dir.path().join("iter.sst");

    let mut writer = SstWriter::new(&sst_path).unwrap();
    for i in 0u64..50 {
        let key = InternalKey::new(&KeyBuilder::object(1, i), 1);
        writer
            .add(key.as_bytes(), &Some(Bytes::from(format!("v{i}"))))
            .unwrap();
    }
    writer.finish().unwrap();

    let reader = SstReader::open(&sst_path).unwrap();
    let entries: Vec<_> = reader.iter().collect();
    assert_eq!(entries.len(), 50);
}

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
    let i5: Vec<_> = r5.iter().collect();
    let i6: Vec<_> = r6.iter().collect();
    assert_eq!(i5, i6, "iter() mismatch");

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
                r5.scan_prefix(p, ver),
                r6.scan_prefix(p, ver),
                "scan_prefix({p:?}, {ver})"
            );
            assert_eq!(
                r5.scan_prefix_max(p, ver, 3),
                r6.scan_prefix_max(p, ver, 3),
                "scan_prefix_max({p:?}, {ver})"
            );
        }
    }
    for &ver in versions {
        assert_eq!(
            r5.multi_scan_prefix_versioned(&pref_refs, ver),
            r6.multi_scan_prefix_versioned(&pref_refs, ver),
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
    assert_eq!(re.iter().count(), 0);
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
    assert_eq!(r6.iter().count(), 500);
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

/// Build an SST where each type_id (1..type_count) has `per_type` objects.
/// Returns the path. Keys are written in sorted order.
fn build_multi_type_sst(
    path: &Path,
    type_count: u64,
    per_type: u64,
) -> usize {
    let mut writer = SstWriter::new(path).unwrap();
    for type_id in 1..=type_count {
        for obj_id in 0..per_type {
            let key = InternalKey::new(&KeyBuilder::object(type_id, obj_id), 1);
            writer
                .add(
                    key.as_bytes(),
                    &Some(Bytes::from(format!("t{type_id}-o{obj_id}"))),
                )
                .unwrap();
        }
    }
    let meta = writer.finish().unwrap();
    meta.entry_count
}

#[test]
fn scan_prefix_returns_matching_entries() {
    let dir = tempfile::tempdir().unwrap();
    let sst_path = dir.path().join("prefix.sst");
    build_multi_type_sst(&sst_path, 5, 100);

    let reader = SstReader::open(&sst_path).unwrap();

    // Scan for objects of type 3 only.
    let prefix = KeyBuilder::object_prefix(3);
    let results = reader.scan_prefix(&prefix, u64::MAX);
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
    let results = reader.scan_prefix(&prefix, u64::MAX);
    assert_eq!(results.len(), 200);
}

#[test]
fn scan_prefix_at_start_of_file() {
    let dir = tempfile::tempdir().unwrap();
    let sst_path = dir.path().join("first.sst");
    build_multi_type_sst(&sst_path, 5, 100);

    let reader = SstReader::open(&sst_path).unwrap();
    let prefix = KeyBuilder::object_prefix(1);
    let results = reader.scan_prefix(&prefix, u64::MAX);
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
    let results = reader.scan_prefix(&prefix, u64::MAX);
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
    let results = reader.scan_prefix(&prefix, u64::MAX);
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
    let results = reader.scan_prefix(&prefix, u64::MAX);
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
    let results = reader.scan_prefix(&prefix, 7);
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
    let results = reader.scan_prefix(&prefix, u64::MAX);
    assert_eq!(results.len(), 100);
}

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

// --- multi_get_versioned (sorted-batch SST sweep) -----------------------

/// Build an SST with `count` objects of type 1, ids 0..count, version 1.
/// Value is `b"v-{id}"`. Returns the path.
fn build_dense_object_sst(path: &Path, count: u64) -> SstReader {
    let mut writer = SstWriter::new(path).unwrap();
    for id in 0..count {
        let user = KeyBuilder::object(1, id);
        let key = InternalKey::new(&user, 1);
        writer
            .add(key.as_bytes(), &Some(Bytes::from(format!("v-{id}"))))
            .unwrap();
    }
    writer.finish().unwrap();
    SstReader::open(path).unwrap()
}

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
    writer.add(k1.as_bytes(), &Some(Bytes::from("alive"))).unwrap();

    let k2_tomb = InternalKey::new(&KeyBuilder::object(1, 2), 2);
    writer.add(k2_tomb.as_bytes(), &None).unwrap();
    let k2_put = InternalKey::new(&KeyBuilder::object(1, 2), 1);
    writer.add(k2_put.as_bytes(), &Some(Bytes::from("dead"))).unwrap();

    let k3 = InternalKey::new(&KeyBuilder::object(1, 3), 1);
    writer.add(k3.as_bytes(), &Some(Bytes::from("third"))).unwrap();

    writer.finish().unwrap();
    let reader = SstReader::open(&sst_path).unwrap();

    let keys: Vec<Bytes> = (1u64..=3).map(|i| KeyBuilder::object(1, i)).collect();
    let refs: Vec<&[u8]> = keys.iter().map(|k| k.as_ref()).collect();
    let results = reader.multi_get_versioned(&refs, u64::MAX).unwrap();

    assert_eq!(results[0], ok_value("alive"));
    assert_eq!(results[1], Some(None), "tombstone must surface as Some(None)");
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
    writer.add(k_a.as_bytes(), &Some(Bytes::from("live"))).unwrap();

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

// --- range pruning (first_user_key / last_user_key + overlap checks) ---

#[test]
fn first_and_last_user_key_are_accurate() {
    // Write 50 entries; first user key should be obj(1,0), last obj(1,49).
    // last_user_key is computed by walking the last data block (not just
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

    let first = KeyBuilder::object(1, 0);
    let last = KeyBuilder::object(1, 49);
    assert_eq!(reader.first_user_key.as_deref(), Some(first.as_ref()));
    assert_eq!(reader.last_user_key.as_deref(), Some(last.as_ref()));
}

#[test]
fn first_and_last_user_key_for_empty_sst() {
    let dir = tempfile::tempdir().unwrap();
    let sst_path = dir.path().join("empty.sst");
    SstWriter::new(&sst_path).unwrap().finish().unwrap();
    let reader = SstReader::open(&sst_path).unwrap();
    assert!(reader.first_user_key.is_none());
    assert!(reader.last_user_key.is_none());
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
    let results = reader.scan_prefix_filtered(&prefix, u64::MAX, &predicate);
    // Block 2 entries 32..47 → years 1932..1947, of which 1941..1947 match (>1940 → 7 entries).
    // Block 3 entries 48..63 → years 1948..1963, all 16 match.
    // Caller re-evaluates predicate; for now we just check the candidate
    // set was correctly narrowed to entries in blocks 2 & 3 = 32 entries
    // (the filter doesn't apply the predicate itself).
    assert_eq!(results.len(), 32, "should include entries from blocks 2+3 only");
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
            r5.scan_prefix_filtered(&prefix, u64::MAX, &pred),
            r6.scan_prefix_filtered(&prefix, u64::MAX, &pred),
            "scan_prefix_filtered mismatch for {op:?} {target}"
        );
    }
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
    let results = reader.scan_prefix_filtered(&prefix, u64::MAX, &predicate);
    assert_eq!(results.len(), 10);
}

#[test]
fn multi_get_versioned_matches_get_versioned_at_scale() {
    // Differential test: for a random-ish batch, every result must match
    // calling get_versioned independently. Catches off-by-ones in the
    // gallop and the same-user-key advance.
    let dir = tempfile::tempdir().unwrap();
    let reader = build_dense_object_sst(&dir.path().join("diff.sst"), 1024);

    let ids: Vec<u64> = (0u64..1024).step_by(7).chain([5, 11, 17, 999, 1023, 1500]).collect();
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
