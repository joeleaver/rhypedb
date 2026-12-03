//! Encoding unit tests: id-entries, counters, migration plans, quarantine
//! records and partition cursors.

use crate::error::{CatalogError, EngineError};
use bytes::Bytes;

use super::test_support::*;
use super::*;

// -----------------------------------------------------------------
// 9.1 Encoding unit tests
// -----------------------------------------------------------------

#[test]
fn encode_decode_id_entry_roundtrip() {
    let entry = IdEntry::fresh(42, kind_byte::SCALAR_I64, 1_700_000_000_000);
    let bytes = encode_id_entry(&entry);
    let back = decode_id_entry("c:T:X", &bytes).unwrap();
    assert_eq!(back, entry);
}

#[test]
fn encode_decode_id_entry_preserves_unknown_tlvs() {
    let mut entry = IdEntry::fresh(7, kind_byte::SCALAR_STRING, 100);
    // Tag 0xF7 is in the experimental range; 0x16 is reserved in
    // the tombstone range for a future free-form retire-note. Both
    // must round-trip verbatim through a current binary.
    entry.unknown_tlvs = vec![
        (0xF7, Bytes::from_static(b"future")),
        (0x16, Bytes::from_static(b"note")),
    ];
    let first = encode_id_entry(&entry);
    let back = decode_id_entry("c:T:X", &first).unwrap();
    assert_eq!(back, entry);
    // Round-trip-future-tag: a current binary must rewrite byte-for-byte.
    let second = encode_id_entry(&back);
    assert_eq!(first, second);
}

#[test]
fn decode_id_entry_rejects_unknown_record_format() {
    let mut bytes = vec![0x99, KIND_ID_ENTRY, 0, 0];
    bytes.extend_from_slice(&encode_id_entry(&IdEntry::fresh(1, 0, 0))[4..]);
    let err = decode_id_entry("c:T:X", &bytes).unwrap_err();
    assert!(matches!(
        err,
        EngineError::Catalog(CatalogError::UnsupportedRecordFormat { got: 0x99, .. })
    ));
}

#[test]
fn decode_id_entry_rejects_unknown_value_kind() {
    let bytes = [RECORD_FORMAT_V1, 0x77, 0, 0];
    let err = decode_id_entry("c:T:X", &bytes).unwrap_err();
    assert!(matches!(
        err,
        EngineError::Catalog(CatalogError::UnknownValueKind { tag: 0x77, .. })
    ));
}

#[test]
fn decode_id_entry_rejects_wrong_value_kind() {
    let counter = encode_counter(42);
    let err = decode_id_entry("c:T:X", &counter).unwrap_err();
    assert!(matches!(
        err,
        EngineError::Catalog(CatalogError::WrongValueKind {
            expected: "IdEntry",
            ..
        })
    ));
}

#[test]
fn decode_id_entry_rejects_truncated_body() {
    let mut bytes = encode_id_entry(&IdEntry::fresh(1, 0, 0)).to_vec();
    bytes.truncate(bytes.len() - 1);
    let err = decode_id_entry("c:T:X", &bytes).unwrap_err();
    assert!(matches!(
        err,
        EngineError::Catalog(CatalogError::Truncated { .. })
    ));
}

#[test]
fn decode_id_entry_rejects_duplicate_tlv() {
    // Manually build a body with TLV_ID twice.
    let mut body: Vec<u8> = Vec::new();
    write_tlv(&mut body, TLV_ID, &1u64.to_be_bytes());
    write_tlv(&mut body, TLV_ID, &2u64.to_be_bytes());
    write_tlv(&mut body, TLV_ASSIGNED_AT, &0u64.to_be_bytes());
    write_tlv(&mut body, TLV_ASSIGNED_BY, &[0]);
    write_tlv(&mut body, TLV_KIND, &[0]);
    let mut bytes: Vec<u8> = vec![RECORD_FORMAT_V1, KIND_ID_ENTRY];
    bytes.extend_from_slice(&(body.len() as u16).to_be_bytes());
    bytes.extend_from_slice(&body);
    let err = decode_id_entry("c:T:X", &bytes).unwrap_err();
    assert!(matches!(
        err,
        EngineError::Catalog(CatalogError::DuplicateTlv { tag: TLV_ID, .. })
    ));
}

#[test]
fn decode_id_entry_rejects_missing_required_tlv_id() {
    let mut body: Vec<u8> = Vec::new();
    write_tlv(&mut body, TLV_ASSIGNED_AT, &0u64.to_be_bytes());
    write_tlv(&mut body, TLV_ASSIGNED_BY, &[0]);
    write_tlv(&mut body, TLV_KIND, &[0]);
    let mut bytes: Vec<u8> = vec![RECORD_FORMAT_V1, KIND_ID_ENTRY];
    bytes.extend_from_slice(&(body.len() as u16).to_be_bytes());
    bytes.extend_from_slice(&body);
    let err = decode_id_entry("c:T:X", &bytes).unwrap_err();
    assert!(matches!(
        err,
        EngineError::Catalog(CatalogError::MissingRequiredTlv { tag: TLV_ID, .. })
    ));
}

#[test]
fn encode_decode_counter_roundtrip() {
    for v in [0u64, 1, u64::MAX / 2, u64::MAX] {
        let bytes = encode_counter(v);
        let back = decode_counter("c:N:T", &bytes).unwrap();
        assert_eq!(back, v);
    }
}

#[test]
fn decode_counter_rejects_truncated() {
    let err = decode_counter("c:N:T", &[1, 2, 3, 4]).unwrap_err();
    assert!(matches!(
        err,
        EngineError::Catalog(CatalogError::Truncated { .. })
    ));
}

// --- Shadow-field migration plan codec (card 1/5) ---

/// Hand-rolled encoder so a test can plant a chosen raw status byte
/// without searching the encoded bytes.
fn encode_plan_with_raw_status(status_byte: u8) -> Vec<u8> {
    let mut body = Vec::new();
    write_tlv(&mut body, TLV_MP_TYPE_NAME, b"User");
    write_tlv(&mut body, TLV_MP_FIELD_NAME, b"age");
    write_tlv(&mut body, TLV_MP_FIELD_ID, &42u64.to_be_bytes());
    write_tlv(&mut body, TLV_MP_SRC_KIND, &[0x04]);
    write_tlv(&mut body, TLV_MP_TARGET_KIND, &[0x05]);
    write_tlv(&mut body, TLV_MP_STATUS, &[status_byte]);
    write_tlv(&mut body, TLV_MP_CURSOR, &0u64.to_be_bytes());
    write_tlv(&mut body, TLV_MP_CHUNK_SIZE, &1024u64.to_be_bytes());
    write_tlv(&mut body, TLV_MP_CREATED_AT_MS, &0u64.to_be_bytes());
    write_tlv(&mut body, TLV_MP_CONVERTER_NAME, b"c");
    write_tlv(&mut body, TLV_MP_CONVERTER_VERSION, &1u32.to_be_bytes());
    write_tlv(&mut body, TLV_MP_OBJECTS_CONVERTED, &0u64.to_be_bytes());
    let mut out = vec![RECORD_FORMAT_V1, KIND_MIGRATION_PLAN];
    out.extend_from_slice(&(body.len() as u16).to_be_bytes());
    out.extend_from_slice(&body);
    out
}

#[test]
fn migration_plan_roundtrip() {
    let p = sample_plan();
    let bytes = encode_migration_plan(&p);
    let back = decode_migration_plan(p.plan_id, "c:P:7", &bytes).unwrap();
    assert_eq!(p, back);
}

#[test]
fn migration_plan_roundtrip_parallel() {
    // Card 3: a parallel plan carries parallel_degree + id_upper_bound.
    let mut p = sample_plan();
    p.parallel_degree = Some(8);
    p.id_upper_bound = 1_000_000;
    p.cursor = 0; // parallel plans leave the legacy cursor at 0
    let bytes = encode_migration_plan(&p);
    let back = decode_migration_plan(p.plan_id, "c:P:7", &bytes).unwrap();
    assert_eq!(p, back);
    assert_eq!(back.parallel_degree, Some(8));
    assert_eq!(back.id_upper_bound, 1_000_000);
}

#[test]
fn legacy_plan_decodes_as_non_parallel() {
    // A card-1/2 row (sample_plan has no parallel tags) decodes to None/0.
    let back = decode_migration_plan(7, "c:P:7", &encode_migration_plan(&sample_plan())).unwrap();
    assert_eq!(back.parallel_degree, None);
    assert_eq!(back.id_upper_bound, 0);
}

#[test]
fn migration_plan_roundtrip_card4_fields() {
    // Card 4: non-default error_policy / dry_run / error_count / cap round-trip.
    let mut p = sample_plan();
    p.error_policy = ErrorPolicy::Quarantine;
    p.dry_run = true;
    p.error_count = 1234;
    p.quarantine_cap = 50_000;
    p.status = MigrationStatus::DryRunCompleted;
    let back = decode_migration_plan(p.plan_id, "c:P:7", &encode_migration_plan(&p)).unwrap();
    assert_eq!(p, back);
    assert_eq!(back.error_policy, ErrorPolicy::Quarantine);
    assert!(back.dry_run);
    assert_eq!(back.error_count, 1234);
    assert_eq!(back.quarantine_cap, 50_000);
    assert_eq!(back.status, MigrationStatus::DryRunCompleted);
}

#[test]
fn card1_plan_decodes_card4_defaults() {
    // A pre-card-4 row (the hand-rolled encoder writes no 0x24-0x27 tags)
    // decodes to Stop / not-dry-run / 0 errors / the default cap.
    let raw = encode_plan_with_raw_status(MP_STATUS_RUNNING);
    let back = decode_migration_plan(7, "c:P:7", &raw).unwrap();
    assert_eq!(back.error_policy, ErrorPolicy::Stop);
    assert!(!back.dry_run);
    assert_eq!(back.error_count, 0);
    assert_eq!(back.quarantine_cap, DEFAULT_QUARANTINE_CAP);
}

#[test]
fn quarantine_record_roundtrip_and_truncates_long_msg() {
    let src = b"\x00\x01some-serialized-value";
    let rec = decode_quarantine_record(
        "c:Q:1#2",
        &encode_quarantine_record(src, 1_700_000_000_000, "converter blew up", "widen"),
    )
    .unwrap();
    assert_eq!(&rec.source_value[..], &src[..]);
    assert_eq!(rec.errored_at_ms, 1_700_000_000_000);
    assert_eq!(rec.error_msg, "converter blew up");
    assert_eq!(rec.attempted_converter_name, "widen");
    // A >1 KiB message is truncated (on a char boundary).
    let long = "x".repeat(5000);
    let rec2 = decode_quarantine_record(
        "c:Q:1#2",
        &encode_quarantine_record(b"v", 0, &long, "c"),
    )
    .unwrap();
    assert_eq!(rec2.error_msg.len(), MAX_QUARANTINE_ERROR_MSG);
}

#[test]
fn decode_migration_plan_rejects_out_of_range_parallel_degree() {
    // Hand-plant a parallel_degree TLV (0x22) with an illegal value 0.
    let mut p = sample_plan();
    p.parallel_degree = Some(8);
    p.id_upper_bound = 10;
    let mut bytes = encode_migration_plan(&p).to_vec();
    // Find the 0x22 TLV in the body (after the 4-byte record header) and
    // overwrite its 1-byte payload with 0. Body starts at offset 4; each TLV
    // is [tag u8][len u16 BE][payload].
    let body = &mut bytes[4..];
    let mut i = 0;
    let mut patched = false;
    while i + 3 <= body.len() {
        let tag = body[i];
        let len = u16::from_be_bytes([body[i + 1], body[i + 2]]) as usize;
        if tag == TLV_MP_PARALLEL_DEGREE {
            body[i + 3] = 0; // illegal degree
            patched = true;
            break;
        }
        i += 3 + len;
    }
    assert!(patched, "parallel_degree TLV not found");
    assert!(decode_migration_plan(7, "c:P:7", &bytes).is_err());
}

#[test]
fn partition_cursor_roundtrip_and_rejects_corruption() {
    let pc = PartitionCursor {
        cursor: 123456,
        objects_converted: 789,
        errors: 12,
        done: true,
    };
    let bytes = encode_partition_cursor(&pc);
    assert_eq!(bytes.len(), PARTITION_CURSOR_LEN);
    assert_eq!(decode_partition_cursor("c:S:1#0", &bytes).unwrap(), pc);

    // Wrong length, wrong kind, bad done byte all fail cleanly.
    assert!(decode_partition_cursor("x", &bytes[..bytes.len() - 1]).is_err());
    let mut bad_kind = bytes.to_vec();
    bad_kind[1] = 0xFF;
    assert!(decode_partition_cursor("x", &bad_kind).is_err());
    let mut bad_done = bytes.to_vec();
    bad_done[PARTITION_CURSOR_LEN - 1] = 2;
    assert!(decode_partition_cursor("x", &bad_done).is_err());
}

#[test]
fn partition_range_covers_domain_exactly_once() {
    // For several (n, U), every id in [1, U) lands in exactly one partition.
    for &u in &[1u64, 2, 7, 100, 1000, 1001, 4096] {
        for &n in &[1u8, 2, 3, 4, 8, 16, 64] {
            let ranges: Vec<(u64, u64)> =
                (0..n).map(|i| partition_range(n, u, i)).collect();
            // Disjoint + ascending, and within the domain.
            for w in ranges.windows(2) {
                assert!(w[0].1 <= w[1].0, "overlap at n={n} u={u}: {ranges:?}");
            }
            for &(lo, hi) in &ranges {
                assert!(lo <= hi && hi <= u.max(1), "bad range n={n} u={u}: ({lo},{hi})");
            }
            // Every id in [1, U) covered exactly once.
            for id in 1..u {
                let hits = ranges.iter().filter(|&&(lo, hi)| id >= lo && id < hi).count();
                assert_eq!(hits, 1, "id {id} hit {hits}× at n={n} u={u}: {ranges:?}");
            }
        }
    }
}

#[test]
fn migration_plan_preserves_unknown_tlvs_byte_identical() {
    // Simulate a future-card row carrying a reserved tag (0x30, still in
    // the unallocated 0x22-0x3F range) that this binary doesn't understand.
    // It must survive a decode→encode cycle verbatim so a reopen-and-rewrite
    // doesn't mangle a newer row.
    let mut p = sample_plan();
    p.unknown_tlvs.push((0x30, Bytes::from_static(&[0xAB, 0xCD])));
    let bytes = encode_migration_plan(&p);
    let back = decode_migration_plan(p.plan_id, "c:P:7", &bytes).unwrap();
    assert_eq!(
        back.unknown_tlvs,
        vec![(0x30u8, Bytes::from_static(&[0xAB, 0xCD]))]
    );
    assert_eq!(encode_migration_plan(&back), bytes);
}

#[test]
fn decode_migration_plan_rejects_wrong_value_kind() {
    let counter = encode_counter(5); // KIND_COUNTER, not a plan
    let err = decode_migration_plan(1, "c:P:1", &counter).unwrap_err();
    assert!(matches!(
        err,
        EngineError::Catalog(CatalogError::WrongValueKind { .. })
    ));
}

#[test]
fn decode_id_entry_rejects_migration_plan_kind() {
    // A stray plan row landing where an id-entry is expected must error,
    // not be silently misread.
    let bytes = encode_migration_plan(&sample_plan());
    let err = decode_id_entry("c:E:User\0age", &bytes).unwrap_err();
    assert!(matches!(
        err,
        EngineError::Catalog(CatalogError::WrongValueKind {
            expected: "IdEntry",
            ..
        })
    ));
}

#[test]
fn decode_migration_plan_rejects_unknown_status() {
    let bytes = encode_plan_with_raw_status(0x7F);
    let err = decode_migration_plan(7, "c:P:7", &bytes).unwrap_err();
    assert!(matches!(
        err,
        EngineError::Catalog(CatalogError::UnknownMigrationStatus { status: 0x7F, .. })
    ));
    // Sanity: a valid status byte decodes.
    let ok = decode_migration_plan(7, "c:P:7", &encode_plan_with_raw_status(MP_STATUS_RUNNING));
    assert_eq!(ok.unwrap().status, MigrationStatus::Running);
}

#[test]
fn decode_migration_plan_rejects_missing_required_tlv() {
    let mut body: Vec<u8> = Vec::new();
    write_tlv(&mut body, TLV_MP_TYPE_NAME, b"User"); // only one of many
    let mut out = vec![RECORD_FORMAT_V1, KIND_MIGRATION_PLAN];
    out.extend_from_slice(&(body.len() as u16).to_be_bytes());
    out.extend_from_slice(&body);
    let err = decode_migration_plan(1, "c:P:1", &out).unwrap_err();
    assert!(matches!(
        err,
        EngineError::Catalog(CatalogError::MissingRequiredTlv { .. })
    ));
}
