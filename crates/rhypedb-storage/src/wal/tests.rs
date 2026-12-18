use super::*;

#[test]
fn record_roundtrip() {
    let record = WalRecord {
        record_type: RecordType::Put,
        key: Bytes::from_static(b"hello"),
        value: Bytes::from_static(b"world"),
        version: 42,
    };
    let encoded = record.encode();
    let (decoded, size) = WalRecord::decode(&encoded).unwrap();
    assert_eq!(size, encoded.len());
    assert_eq!(decoded.record_type, RecordType::Put);
    assert_eq!(decoded.key, record.key);
    assert_eq!(decoded.value, record.value);
    assert_eq!(decoded.version, 42);
}

#[test]
fn corrupted_crc_detected() {
    let record = WalRecord {
        record_type: RecordType::Put,
        key: Bytes::from_static(b"key"),
        value: Bytes::from_static(b"val"),
        version: 1,
    };
    let mut encoded = record.encode().to_vec();
    encoded[5] ^= 0xFF; // corrupt a byte
    assert!(WalRecord::decode(&encoded).is_err());
}

#[test]
fn wal_write_and_replay() {
    let dir = tempfile::tempdir().unwrap();
    let wal_path = dir.path().join("test.wal");

    {
        let mut wal = Wal::open(&wal_path).unwrap();
        for i in 0..10u64 {
            wal.append_txn(
                &[(Bytes::from(format!("key{i}")), Some(Bytes::from(format!("val{i}"))))],
                i + 1,
            )
            .unwrap();
        }
        wal.sync().unwrap();
    }

    let records = Wal::replay(&wal_path).unwrap();
    assert_eq!(records.len(), 10);
    assert_eq!(records[0].key, Bytes::from("key0"));
    assert_eq!(records[9].version, 10);
}

#[test]
fn framed_txn_replay_applies_all_records() {
    let dir = tempfile::tempdir().unwrap();
    let wal_path = dir.path().join("test.wal");
    {
        let mut wal = Wal::open(&wal_path).unwrap();
        wal.append_txn(
            &[
                (Bytes::from_static(b"a"), Some(Bytes::from_static(b"1"))),
                (Bytes::from_static(b"b"), None), // tombstone
                (Bytes::from_static(b"c"), Some(Bytes::from_static(b"3"))),
            ],
            7,
        )
        .unwrap();
        wal.sync().unwrap();
    }
    let records = Wal::replay(&wal_path).unwrap();
    // Footer is resolved internally; only the 3 data records come back.
    assert_eq!(records.len(), 3);
    assert_eq!(records[0].key, Bytes::from_static(b"a"));
    assert_eq!(records[0].record_type, RecordType::Put);
    assert_eq!(records[1].record_type, RecordType::Delete);
    assert_eq!(records[2].version, 7);
}

/// After a cut the next batch lands right behind the last good one, for a
/// WAL opened by name and for a fresh one that replaced another: neither
/// handle's cursor may stay past the cut.
#[test]
fn a_batch_after_a_cut_follows_the_last_good_one() {
    let dir = tempfile::tempdir().unwrap();
    let wal_path = dir.path().join("test.wal");
    let put = |k: &'static str| [(Bytes::from(k), Some(Bytes::from_static(b"v")))];
    for fresh in [false, true] {
        let mut wal = if fresh {
            FreshWal::prepare(&wal_path).unwrap().install().unwrap()
        } else {
            Wal::open(&wal_path).unwrap()
        };
        wal.append_txn(&put("good"), 1).unwrap();
        let good = wal.end();
        // Two batches go at once, as a group of commits would.
        wal.append_txn(&put("undone"), 2).unwrap();
        wal.append_txn(&put("undone too"), 3).unwrap();
        assert_eq!(wal.cut_back(good), FailedBytes::Gone);
        assert!(!wal.is_bad());
        assert_eq!(std::fs::metadata(&wal_path).unwrap().len(), good);
        wal.append_txn(&put("next"), 4).unwrap();
        wal.sync().unwrap();
        let keys: Vec<_> =
            Wal::replay(&wal_path).unwrap().into_iter().map(|r| r.key).collect();
        assert_eq!(keys, ["good", "next"]);
    }
}

/// A failed append leaves the WAL refusing appends and fsyncs until it is
/// cut, whoever calls it.
#[test]
fn a_failed_append_is_refused_until_cut() {
    use super::faults::{Fault, inject};
    let dir = tempfile::tempdir().unwrap();
    let wal_path = dir.path().join("test.wal");
    let put = |k: &'static str| [(Bytes::from(k), Some(Bytes::from_static(b"v")))];
    let mut wal = Wal::open(&wal_path).unwrap();
    wal.append_txn(&put("good"), 1).unwrap();
    let good = wal.end();
    let faults = inject(&wal_path, |step| {
        (step == Step::Append)
            .then_some(Fault { kind: std::io::ErrorKind::StorageFull, written: 7 })
    });
    wal.append_txn(&put("failed"), 2).unwrap_err();
    drop(faults);
    let torn = std::fs::metadata(&wal_path).unwrap().len();
    assert_eq!(torn, good + 7);
    assert!(wal.is_bad());
    wal.append_txn(&put("behind"), 3).unwrap_err();
    wal.sync().unwrap_err();
    assert_eq!(std::fs::metadata(&wal_path).unwrap().len(), torn);
    assert_eq!(wal.cut_back(good), FailedBytes::Gone);
    wal.append_txn(&put("next"), 4).unwrap();
    let keys: Vec<_> = Wal::replay(&wal_path).unwrap().into_iter().map(|r| r.key).collect();
    assert_eq!(keys, ["good", "next"]);
}

// Commit framing: a crash that tears off (or never wrote) the footer of the
// trailing transaction must drop that WHOLE transaction on replay, not apply
// it as a partial prefix. Here two framed txns are written, then the last
// footer is truncated away — replay keeps txn 1 and discards txn 2 entirely.
#[test]
fn torn_batch_replay_drops_whole_unterminated_txn() {
    let dir = tempfile::tempdir().unwrap();
    let wal_path = dir.path().join("test.wal");
    {
        let mut wal = Wal::open(&wal_path).unwrap();
        wal.append_txn(&[(Bytes::from_static(b"k1"), Some(Bytes::from_static(b"v1")))], 1)
            .unwrap();
        wal.append_txn(
            &[
                (Bytes::from_static(b"k2"), Some(Bytes::from_static(b"v2"))),
                (Bytes::from_static(b"k3"), Some(Bytes::from_static(b"v3"))),
            ],
            2,
        )
        .unwrap();
        wal.sync().unwrap();
    }
    // Truncate off the second txn's footer (Commit record: 21B header + 0 key
    // + 8B count = 29 bytes), leaving its data records present but unterminated.
    let len = std::fs::metadata(&wal_path).unwrap().len();
    let f = OpenOptions::new().write(true).open(&wal_path).unwrap();
    f.set_len(len - 29).unwrap();
    drop(f);

    let records = Wal::replay(&wal_path).unwrap();
    // Only txn 1 survives; txn 2 (k2, k3) is dropped wholesale.
    assert_eq!(records.len(), 1, "partial txn must not be applied");
    assert_eq!(records[0].key, Bytes::from_static(b"k1"));
}

// BLOCKER regression: a torn footer on the FIRST (and only) txn in a framed
// file must still drop the whole txn — the framing magic, not "have I seen a
// footer", drives the decision. (flush() re-creates the WAL after every
// flush, so "first txn in the file" recurs constantly.)
#[test]
fn torn_first_txn_in_framed_file_drops_whole_txn() {
    let dir = tempfile::tempdir().unwrap();
    let wal_path = dir.path().join("test.wal");
    {
        let mut wal = Wal::open(&wal_path).unwrap(); // writes the magic header
        wal.append_txn(
            &[
                (Bytes::from_static(b"k1"), Some(Bytes::from_static(b"v1"))),
                (Bytes::from_static(b"k2"), Some(Bytes::from_static(b"v2"))),
            ],
            1,
        )
        .unwrap();
        wal.sync().unwrap();
    }
    // Truncate off the only footer (29 bytes), leaving magic + 2 data records.
    let len = std::fs::metadata(&wal_path).unwrap().len();
    let f = OpenOptions::new().write(true).open(&wal_path).unwrap();
    f.set_len(len - 29).unwrap();
    drop(f);

    let records = Wal::replay(&wal_path).unwrap();
    assert!(
        records.is_empty(),
        "torn first/only txn must be dropped wholesale, got {records:?}"
    );
}

// A pre-framing (legacy, un-magic'd) WAL replays with old per-record
// semantics: the valid prefix is applied even past a torn tail.
#[test]
fn legacy_no_magic_applies_valid_prefix() {
    let dir = tempfile::tempdir().unwrap();
    let wal_path = dir.path().join("test.wal");
    // Write raw un-framed records (NO magic header) directly, then a torn tail.
    let mut raw = Vec::new();
    for i in 0..3u64 {
        WalRecord {
            record_type: RecordType::Put,
            key: Bytes::from(format!("k{i}")),
            value: Bytes::from_static(b"v"),
            version: i + 1,
        }
        .encode_into(&mut raw);
    }
    raw.extend_from_slice(b"torn garbage tail");
    std::fs::write(&wal_path, &raw).unwrap();

    assert!(Wal::file_is_legacy(&wal_path).unwrap());
    let records = Wal::replay(&wal_path).unwrap();
    assert_eq!(records.len(), 3, "legacy prefix must be applied");
    assert_eq!(records[2].key, Bytes::from_static(b"k2"));
}

#[test]
fn wal_handles_truncated_tail() {
    let dir = tempfile::tempdir().unwrap();
    let wal_path = dir.path().join("test.wal");

    {
        let mut wal = Wal::open(&wal_path).unwrap();
        wal.append_txn(&[(Bytes::from_static(b"good"), Some(Bytes::from_static(b"record")))], 1)
            .unwrap();
        wal.sync().unwrap();
    }

    // Append garbage to simulate a crash mid-write of the NEXT txn.
    {
        let mut file = OpenOptions::new().append(true).open(&wal_path).unwrap();
        file.write_all(b"truncated garbage").unwrap();
    }

    let records = Wal::replay(&wal_path).unwrap();
    // The first (footered) txn survives; the torn trailing garbage is dropped.
    assert_eq!(records.len(), 1);
    assert_eq!(records[0].key, Bytes::from_static(b"good"));
}
