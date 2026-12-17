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
            w.add(ik.as_bytes(), &Some(Bytes::from_static(b"x")))
                .unwrap();
        }
        w.finish().unwrap();

        let r = SstReader::open(&path).unwrap();
        assert_eq!(
            r.file_meta(),
            Some(SstFileMeta {
                min_version: 2,
                max_version: 900,
                entry_count: 4
            }),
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
            .map(|(k, v)| {
                (
                    Bytes::copy_from_slice(&k),
                    v.map(|b| Bytes::copy_from_slice(&b)),
                )
            })
            .collect();
        drop(r);

        strip_meta_to_legacy(&path);
        let legacy = SstReader::open(&path).unwrap();
        assert!(legacy.version == SST_VERSION_V5 || legacy.version == SST_VERSION_V6_LZ4);
        assert_eq!(legacy.file_meta(), None);
        assert_eq!(legacy.max_version().unwrap(), 900, "legacy walk");
        assert_eq!(
            legacy.iter().collect::<Vec<_>>(),
            all,
            "legacy data identical"
        );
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
        Some(SstFileMeta {
            min_version: 0,
            max_version: 0,
            entry_count: 0
        })
    );
}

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
    writer
        .add(key.as_bytes(), &Some(Bytes::from("yes")))
        .unwrap();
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
    writer.add(k5.as_bytes(), &Some(Bytes::from("v5"))).unwrap();
    writer.add(k1.as_bytes(), &Some(Bytes::from("v1"))).unwrap();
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
