//! The type-change history codec and kind-change detection at open.

use crate::error::{CatalogError, EngineError};
use rhypedb_schema::ScalarType;
use tempfile::TempDir;

use super::test_support::*;
use super::*;

// -----------------------------------------------------------------
// Type-change history (card 4/5) — encoding tests
// -----------------------------------------------------------------

#[test]
fn type_change_chain_roundtrip() {
    let mut entry = IdEntry::fresh(7, kind_byte::SCALAR_I64, 100);
    entry.type_change_history = vec![
        TypeChangeRecord {
            from_kind: kind_byte::SCALAR_F64,
            to_kind: kind_byte::SCALAR_STRING,
            wall_time_unix_ms: 200,
        },
        TypeChangeRecord {
            from_kind: kind_byte::SCALAR_I64,
            to_kind: kind_byte::SCALAR_F64,
            wall_time_unix_ms: 100,
        },
    ];
    entry.last_type_change_at_ms = Some(200);
    let bytes = encode_id_entry(&entry);
    let back = decode_id_entry("c:E:User.x", &bytes).unwrap();
    assert_eq!(back, entry);
}

/// A never-migrated field under v4 encodes byte-identical to a
/// pre-v4 field — keeps the digest fast-path hot.
#[test]
fn never_migrated_field_under_v4_is_byte_equal_to_pre_v4() {
    let entry = IdEntry::fresh(42, kind_byte::SCALAR_I64, 99);
    let bytes_a = encode_id_entry(&entry);
    let mut other = entry.clone();
    other.type_change_history.clear();
    other.last_type_change_at_ms = None;
    let bytes_b = encode_id_entry(&other);
    assert_eq!(bytes_a, bytes_b);
}

#[test]
fn type_change_chain_decoder_rejects_count_zero() {
    let body = vec![0u8];
    let err = decode_type_change_chain("c:E:User.x", &body).unwrap_err();
    assert!(matches!(
        err,
        EngineError::Catalog(CatalogError::EmptyTypeChangeChain { .. })
    ));
}

#[test]
fn type_change_chain_decoder_rejects_count_over_cap() {
    let body = vec![(MAX_TYPE_CHANGE_HISTORY as u8) + 1];
    let err = decode_type_change_chain("c:E:User.x", &body).unwrap_err();
    assert!(matches!(
        err,
        EngineError::Catalog(CatalogError::TypeChangeChainOverCap { .. })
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

// -----------------------------------------------------------------
// 9.5 Kind-change detection
// -----------------------------------------------------------------

#[test]
fn field_kind_change_int_to_string_refused() {
    let dir = TempDir::new().unwrap();
    let storage = open_lsm(&dir);
    let int_schema = schema_with(vec![("User", vec![scalar("age", ScalarType::I64)])]);
    let _ = load_or_initialize(&storage, &int_schema, false).unwrap();
    let str_schema = schema_with(vec![("User", vec![scalar("age", ScalarType::String)])]);
    let err = load_or_initialize(&storage, &str_schema, false).unwrap_err();
    let EngineError::Catalog(CatalogError::FieldKindChanged {
        qualified,
        was,
        now,
    }) = err
    else {
        panic!("expected FieldKindChanged, got {err}");
    };
    assert_eq!(qualified, "User.age");
    assert_eq!(was, "Scalar(I64)");
    assert_eq!(now, "Scalar(String)");
}

#[test]
fn field_kind_change_scalar_to_relation_refused() {
    let dir = TempDir::new().unwrap();
    let storage = open_lsm(&dir);
    let scalar_schema = schema_with(vec![
        ("User", vec![scalar("friend", ScalarType::I64)]),
        ("Other", vec![]),
    ]);
    let _ = load_or_initialize(&storage, &scalar_schema, false).unwrap();
    let rel_schema = schema_with(vec![
        ("User", vec![relation("friend", "Other", false)]),
        ("Other", vec![]),
    ]);
    let err = load_or_initialize(&storage, &rel_schema, false).unwrap_err();
    assert!(matches!(
        err,
        EngineError::Catalog(CatalogError::FieldKindChanged { .. })
    ));
}
