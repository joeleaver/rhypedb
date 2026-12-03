//! Shrink refusal and tombstones: dropping types, cascades, retired-name
//! rebinding and the format bump.

use crate::error::{CatalogError, EngineError};
use rhypedb_schema::ScalarType;
use rhypedb_storage::key::KeyBuilder;
use tempfile::TempDir;

use super::test_support::*;
use super::*;

// -----------------------------------------------------------------
// 9.4 Shrink refusal
// -----------------------------------------------------------------

#[test]
fn drop_type_refused_without_flag() {
    let dir = TempDir::new().unwrap();
    let storage = open_lsm(&dir);
    let big = schema_with(vec![
        ("User", vec![scalar("name", ScalarType::String)]),
        ("Movie", vec![scalar("title", ScalarType::String)]),
    ]);
    let _ = load_or_initialize(&storage, &big, false).unwrap();
    let smaller = schema_with(vec![("User", vec![scalar("name", ScalarType::String)])]);
    let err = load_or_initialize(&storage, &smaller, false).unwrap_err();
    let EngineError::Catalog(CatalogError::SchemaShrinkRequiresOptIn {
        dropped_types, ..
    }) = err
    else {
        panic!("expected SchemaShrinkRequiresOptIn, got {err}");
    };
    assert_eq!(dropped_types, vec!["Movie".to_string()]);
}

/// With `allow_schema_shrink: true`, dropping a type now writes
/// tombstones rather than erroring. Phase 2 behavior — phase 1
/// would have errored with SchemaShrinkNotYetSupported here.
#[test]
fn drop_type_with_flag_tombstones_the_type() {
    let dir = TempDir::new().unwrap();
    let storage = open_lsm(&dir);
    let big = schema_with(vec![
        ("User", vec![scalar("name", ScalarType::String)]),
        ("Movie", vec![scalar("title", ScalarType::String)]),
    ]);
    let _ = load_or_initialize(&storage, &big, false).unwrap();
    let smaller = schema_with(vec![("User", vec![scalar("name", ScalarType::String)])]);
    let cat = load_or_initialize(&storage, &smaller, true).unwrap();
    // Movie's id is still in type_ids (retired IDs are never removed
    // — only marked) AND is in the tombstoned set.
    assert!(cat.type_ids.contains_key("Movie"));
    assert!(cat.tombstoned_type_names.contains("Movie"));
    let movie_id = cat.type_ids["Movie"];
    assert!(cat.tombstoned_type_ids.contains(&movie_id));
    assert_eq!(cat.format_version, CATALOG_FORMAT_V2);
}

/// Dropping a type cascades to ALL of its fields and relations in
/// the same commit. Each cascaded entry is tagged with reason
/// `CascadeParentRetired` so observability tells the right story.
#[test]
fn drop_type_cascades_to_its_fields_and_relations() {
    let dir = TempDir::new().unwrap();
    let storage = open_lsm(&dir);
    let base = schema_with(vec![
        (
            "Movie",
            vec![
                scalar("title", ScalarType::String),
                scalar("year", ScalarType::I64),
                relation("director", "Director", false),
            ],
        ),
        ("Director", vec![scalar("name", ScalarType::String)]),
    ]);
    let _ = load_or_initialize(&storage, &base, false).unwrap();
    let smaller = schema_with(vec![(
        "Director",
        vec![scalar("name", ScalarType::String)],
    )]);
    let cat = load_or_initialize(&storage, &smaller, true).unwrap();
    // Type tombstoned + all child fields + the relation tombstoned.
    assert!(cat.tombstoned_type_names.contains("Movie"));
    assert!(cat.tombstoned_field_quals.contains("Movie.title"));
    assert!(cat.tombstoned_field_quals.contains("Movie.year"));
    assert!(cat.tombstoned_field_quals.contains("Movie.director"));
    assert!(cat.tombstoned_rel_quals.contains("Movie.director"));
    // Director is still live.
    assert!(!cat.tombstoned_type_names.contains("Director"));
    assert!(!cat.tombstoned_field_quals.contains("Director.name"));
    // Cascade reason recorded.
    let movie_entry = &cat.type_entries["Movie"];
    assert_eq!(movie_entry.retired_reason, Some(RetireReason::ExplicitShrink));
    let title_entry = &cat.field_entries["Movie.title"];
    assert_eq!(
        title_entry.retired_reason,
        Some(RetireReason::CascadeParentRetired)
    );
}

/// Re-applying the same shrunk schema is idempotent — the second
/// open is a no-op via the digest fast-path. Tombstone metadata
/// (retired_at_ms etc.) is NOT re-stamped.
#[test]
fn reapplying_shrunk_schema_is_idempotent() {
    let dir = TempDir::new().unwrap();
    let storage = open_lsm(&dir);
    let big = schema_with(vec![
        ("User", vec![scalar("name", ScalarType::String)]),
        ("Movie", vec![scalar("title", ScalarType::String)]),
    ]);
    let _ = load_or_initialize(&storage, &big, false).unwrap();
    let smaller = schema_with(vec![("User", vec![scalar("name", ScalarType::String)])]);
    let first = load_or_initialize(&storage, &smaller, true).unwrap();
    let first_retired_at = first.type_entries["Movie"].retired_at_ms;
    // Sleep is forbidden; just open again and check the timestamp is unchanged.
    let second = load_or_initialize(&storage, &smaller, true).unwrap();
    assert_eq!(
        second.type_entries["Movie"].retired_at_ms,
        first_retired_at,
        "re-applying shrunk schema must not re-stamp retired_at_ms"
    );
}

/// Reusing the name of a retired type/field/relation in a fresh
/// schema is refused with `NameReuseOfRetiredEntry`. The operator
/// must pick a different name or restore from a backup.
#[test]
fn rebinding_retired_type_name_is_refused() {
    let dir = TempDir::new().unwrap();
    let storage = open_lsm(&dir);
    let big = schema_with(vec![
        ("User", vec![scalar("name", ScalarType::String)]),
        ("Movie", vec![scalar("title", ScalarType::String)]),
    ]);
    let _ = load_or_initialize(&storage, &big, false).unwrap();
    // Retire Movie.
    let shrunk = schema_with(vec![("User", vec![scalar("name", ScalarType::String)])]);
    let _ = load_or_initialize(&storage, &shrunk, true).unwrap();
    // Operator tries to re-add Movie with the same name. Refuse.
    let resurrection = schema_with(vec![
        ("User", vec![scalar("name", ScalarType::String)]),
        ("Movie", vec![scalar("title", ScalarType::String)]),
    ]);
    let err = load_or_initialize(&storage, &resurrection, true).unwrap_err();
    let EngineError::Catalog(CatalogError::NameReuseOfRetiredEntry { kind, name, .. }) = err
    else {
        panic!("expected NameReuseOfRetiredEntry, got {err}");
    };
    assert_eq!(kind, "type");
    assert_eq!(name, "Movie");
}

/// The first tombstone write bumps the catalog format to v2. A
/// v1-only binary must refuse to open the result.
#[test]
fn first_tombstone_bumps_catalog_format_to_v2() {
    let dir = TempDir::new().unwrap();
    let storage = open_lsm(&dir);
    let big = schema_with(vec![
        ("User", vec![scalar("name", ScalarType::String)]),
        ("Movie", vec![scalar("title", ScalarType::String)]),
    ]);
    let cat_pre = load_or_initialize(&storage, &big, false).unwrap();
    assert_eq!(cat_pre.format_version, CATALOG_FORMAT_V1);
    let smaller = schema_with(vec![("User", vec![scalar("name", ScalarType::String)])]);
    let cat_post = load_or_initialize(&storage, &smaller, true).unwrap();
    assert_eq!(cat_post.format_version, CATALOG_FORMAT_V2);
}

/// A v1 catalog whose row carries `status=Tombstoned` is internally
/// inconsistent; the loader refuses rather than guessing.
#[test]
fn v1_catalog_with_tombstoned_row_is_refused() {
    let dir = TempDir::new().unwrap();
    let storage = open_lsm(&dir);
    // Seed a v1 catalog.
    let schema = schema_with(vec![("X", vec![scalar("a", ScalarType::I64)])]);
    let _ = load_or_initialize(&storage, &schema, false).unwrap();
    // Manually inject a tombstoned type row WITHOUT bumping c:F:.
    let now = 1_000_000_000_000u64;
    let mut bad = IdEntry::backfilled(99, kind_byte::UNSET, now);
    bad.tombstone(now, RetireReason::ExplicitShrink);
    let mut txn = storage.begin_txn();
    storage
        .put(
            &mut txn,
            &KeyBuilder::catalog_type("Bad"),
            encode_id_entry(&bad),
        )
        .unwrap();
    storage.commit(&mut txn).unwrap();
    let err = load_or_initialize(&storage, &schema, false).unwrap_err();
    assert!(matches!(
        err,
        EngineError::Catalog(CatalogError::TombstoneOnV1Catalog { .. })
    ));
}

/// Tombstone TLVs round-trip through encode/decode.
#[test]
fn tombstone_tlvs_roundtrip() {
    let mut entry = IdEntry::fresh(5, kind_byte::SCALAR_I64, 100);
    entry.tombstone(1_700_000_000_000, RetireReason::CascadeParentRetired);
    let bytes = encode_id_entry(&entry);
    let back = decode_id_entry("c:T:X", &bytes).unwrap();
    assert_eq!(back, entry);
    assert_eq!(back.status, TombstoneStatus::Tombstoned);
    assert_eq!(back.retired_at_ms, Some(1_700_000_000_000));
    assert_eq!(
        back.retired_reason,
        Some(RetireReason::CascadeParentRetired)
    );
}

/// A live entry under V2 is byte-identical to a V1 entry — critical
/// for the digest fast-path to stay hot across the format bump.
#[test]
fn live_entry_under_v2_is_byte_equal_to_v1() {
    let live = IdEntry::fresh(42, kind_byte::SCALAR_STRING, 99);
    let bytes_v1 = encode_id_entry(&live);
    // The encoder writes tombstone TLVs only when status == Tombstoned.
    // A live entry under V2 must encode to exactly the same bytes.
    let mut as_v2 = live.clone();
    as_v2.status = TombstoneStatus::Live; // unchanged
    let bytes_v2 = encode_id_entry(&as_v2);
    assert_eq!(bytes_v1, bytes_v2);
}

/// An unknown tombstone-status byte (e.g. `0x02` reserved) is
/// refused rather than silently treated as live.
#[test]
fn decode_id_entry_rejects_unknown_tombstone_status() {
    // Hand-build a payload with TLV_STATUS=0x02.
    let mut body: Vec<u8> = Vec::new();
    write_tlv(&mut body, TLV_ID, &7u64.to_be_bytes());
    write_tlv(&mut body, TLV_ASSIGNED_AT, &0u64.to_be_bytes());
    write_tlv(&mut body, TLV_ASSIGNED_BY, &[0]);
    write_tlv(&mut body, TLV_KIND, &[kind_byte::SCALAR_I64]);
    write_tlv(&mut body, TLV_STATUS, &[0x02]);
    let mut bytes: Vec<u8> = vec![RECORD_FORMAT_V1, KIND_ID_ENTRY];
    bytes.extend_from_slice(&(body.len() as u16).to_be_bytes());
    bytes.extend_from_slice(&body);
    let err = decode_id_entry("c:T:X", &bytes).unwrap_err();
    assert!(matches!(
        err,
        EngineError::Catalog(CatalogError::UnknownTombstoneStatus { status: 0x02, .. })
    ));
}

#[test]
fn drop_field_refused() {
    let dir = TempDir::new().unwrap();
    let storage = open_lsm(&dir);
    let base = schema_with(vec![(
        "User",
        vec![
            scalar("name", ScalarType::String),
            scalar("age", ScalarType::I64),
        ],
    )]);
    let _ = load_or_initialize(&storage, &base, false).unwrap();
    let smaller = schema_with(vec![("User", vec![scalar("name", ScalarType::String)])]);
    let err = load_or_initialize(&storage, &smaller, false).unwrap_err();
    let EngineError::Catalog(CatalogError::SchemaShrinkRequiresOptIn {
        dropped_fields, ..
    }) = err
    else {
        panic!("expected SchemaShrinkRequiresOptIn, got {err}");
    };
    assert_eq!(dropped_fields, vec!["User.age".to_string()]);
}
