//! Type renames: the rename chain codec and `apply_migration` with type-rename
//! verbs.

use crate::error::{CatalogError, EngineError};
use rhypedb_schema::ScalarType;
use tempfile::TempDir;

use super::test_support::*;
use super::*;

// -----------------------------------------------------------------
// Rename (card 3/5) — encoding + apply_migration tests
// -----------------------------------------------------------------

/// previous_names TLV roundtrips through encode/decode unchanged.
#[test]
fn rename_chain_roundtrip() {
    let mut entry = IdEntry::fresh(7, kind_byte::UNSET, 100);
    entry.previous_names = vec![
        RenameRecord { from: "User".into(), to: "Account".into(), wall_time_unix_ms: 1_700_000_000_000 },
        RenameRecord { from: "Person".into(), to: "User".into(), wall_time_unix_ms: 1_600_000_000_000 },
    ];
    entry.last_renamed_at_ms = Some(1_700_000_000_000);
    let bytes = encode_id_entry(&entry);
    let back = decode_id_entry("c:T:Account", &bytes).unwrap();
    assert_eq!(back, entry);
}

/// A never-renamed entry under v3 must encode byte-identical to a
/// pre-rename entry — preserves digest fast-path locality.
#[test]
fn never_renamed_entry_under_v3_is_byte_equal_to_pre_v3() {
    let entry = IdEntry::fresh(42, kind_byte::SCALAR_STRING, 99);
    let bytes_a = encode_id_entry(&entry);
    let mut other = entry.clone();
    other.previous_names = Vec::new();
    other.last_renamed_at_ms = None;
    let bytes_b = encode_id_entry(&other);
    assert_eq!(bytes_a, bytes_b);
}

#[test]
fn rename_type_preserves_type_id() {
    let dir = TempDir::new().unwrap();
    let storage = open_lsm(&dir);
    let schema_before = schema_with(vec![
        ("User", vec![scalar("name", ScalarType::String)]),
        ("Movie", vec![scalar("title", ScalarType::String)]),
    ]);
    let cat_before = load_or_initialize(&storage, &schema_before, false).unwrap();
    let user_id = cat_before.type_ids["User"];

    let report = apply_migration(
        &storage,
        &schema_before,
        &[RenameVerb::Type {
            old: "User".into(),
            new: "Account".into(),
        }],
    )
    .unwrap();
    assert_eq!(report.renamed_types.len(), 1);
    assert_eq!(report.renamed_types[0].id, user_id);
    assert_eq!(report.catalog_format_after, CATALOG_FORMAT_V3);

    // Reopen with post-rename schema. Account inherits User's ID.
    let schema_after = schema_with(vec![
        ("Account", vec![scalar("name", ScalarType::String)]),
        ("Movie", vec![scalar("title", ScalarType::String)]),
    ]);
    let cat_after = load_or_initialize(&storage, &schema_after, false).unwrap();
    assert_eq!(cat_after.type_ids["Account"], user_id);
    // Old name is gone from type_ids.
    assert!(!cat_after.type_ids.contains_key("User"));
}

#[test]
fn rename_type_cascades_child_field_and_relation_rows() {
    let dir = TempDir::new().unwrap();
    let storage = open_lsm(&dir);
    let schema_before = schema_with(vec![
        (
            "User",
            vec![
                scalar("name", ScalarType::String),
                relation("favourite", "Movie", false),
            ],
        ),
        ("Movie", vec![scalar("title", ScalarType::String)]),
    ]);
    let cat_before = load_or_initialize(&storage, &schema_before, false).unwrap();
    let name_id = cat_before.field_ids["User.name"];
    let fav_field_id = cat_before.field_ids["User.favourite"];
    let fav_rel_id = cat_before.rel_ids["User.favourite"];

    apply_migration(
        &storage,
        &schema_before,
        &[RenameVerb::Type {
            old: "User".into(),
            new: "Account".into(),
        }],
    )
    .unwrap();

    // Reopen with the post-rename schema. Field & relation IDs are
    // preserved under the new qualified names.
    let schema_after = schema_with(vec![
        (
            "Account",
            vec![
                scalar("name", ScalarType::String),
                relation("favourite", "Movie", false),
            ],
        ),
        ("Movie", vec![scalar("title", ScalarType::String)]),
    ]);
    let cat_after = load_or_initialize(&storage, &schema_after, false).unwrap();
    assert_eq!(cat_after.field_ids["Account.name"], name_id);
    assert_eq!(cat_after.field_ids["Account.favourite"], fav_field_id);
    assert_eq!(cat_after.rel_ids["Account.favourite"], fav_rel_id);
    // Old qualified names are GONE — no orphaned children.
    assert!(!cat_after.field_ids.contains_key("User.name"));
    assert!(!cat_after.field_ids.contains_key("User.favourite"));
    assert!(!cat_after.rel_ids.contains_key("User.favourite"));
}

#[test]
fn rename_type_records_audit_chain() {
    let dir = TempDir::new().unwrap();
    let storage = open_lsm(&dir);
    let schema = schema_with(vec![("User", vec![scalar("name", ScalarType::String)])]);
    let _ = load_or_initialize(&storage, &schema, false).unwrap();

    apply_migration(
        &storage,
        &schema,
        &[RenameVerb::Type {
            old: "User".into(),
            new: "Account".into(),
        }],
    )
    .unwrap();
    apply_migration(
        &storage,
        &schema,
        &[RenameVerb::Type {
            old: "Account".into(),
            new: "Member".into(),
        }],
    )
    .unwrap();

    // Re-open. The Member row's previous_names chain shows the
    // full audit history.
    let schema_after =
        schema_with(vec![("Member", vec![scalar("name", ScalarType::String)])]);
    let cat = load_or_initialize(&storage, &schema_after, false).unwrap();
    let entry = &cat.type_entries["Member"];
    assert_eq!(entry.previous_names.len(), 2);
    // Most recent first.
    assert_eq!(entry.previous_names[0].from, "Account");
    assert_eq!(entry.previous_names[0].to, "Member");
    assert_eq!(entry.previous_names[1].from, "User");
    assert_eq!(entry.previous_names[1].to, "Account");
}

#[test]
fn rename_type_source_not_found_refused() {
    let dir = TempDir::new().unwrap();
    let storage = open_lsm(&dir);
    let schema = schema_with(vec![("User", vec![scalar("name", ScalarType::String)])]);
    let _ = load_or_initialize(&storage, &schema, false).unwrap();
    let err = apply_migration(
        &storage,
        &schema,
        &[RenameVerb::Type {
            old: "Missing".into(),
            new: "Other".into(),
        }],
    )
    .unwrap_err();
    assert!(matches!(
        err,
        EngineError::Catalog(CatalogError::RenameSourceNotFound { kind: "type", .. })
    ));
}

#[test]
fn rename_type_target_collision_refused() {
    let dir = TempDir::new().unwrap();
    let storage = open_lsm(&dir);
    let schema = schema_with(vec![
        ("User", vec![scalar("name", ScalarType::String)]),
        ("Movie", vec![scalar("title", ScalarType::String)]),
    ]);
    let _ = load_or_initialize(&storage, &schema, false).unwrap();
    let err = apply_migration(
        &storage,
        &schema,
        &[RenameVerb::Type {
            old: "User".into(),
            new: "Movie".into(),
        }],
    )
    .unwrap_err();
    assert!(matches!(
        err,
        EngineError::Catalog(CatalogError::RenameTargetCollision { kind: "type", .. })
    ));
}

#[test]
fn rename_type_target_is_retired_refused() {
    let dir = TempDir::new().unwrap();
    let storage = open_lsm(&dir);
    let schema = schema_with(vec![
        ("User", vec![scalar("name", ScalarType::String)]),
        ("Movie", vec![scalar("title", ScalarType::String)]),
    ]);
    let _ = load_or_initialize(&storage, &schema, false).unwrap();
    // Retire Movie.
    let smaller =
        schema_with(vec![("User", vec![scalar("name", ScalarType::String)])]);
    let _ = load_or_initialize(&storage, &smaller, true).unwrap();
    // Try to rename User → Movie (Movie is tombstoned).
    let err = apply_migration(
        &storage,
        &smaller,
        &[RenameVerb::Type {
            old: "User".into(),
            new: "Movie".into(),
        }],
    )
    .unwrap_err();
    assert!(matches!(
        err,
        EngineError::Catalog(CatalogError::RenameTargetIsRetired { kind: "type", .. })
    ));
}

#[test]
fn rename_type_no_op_refused() {
    let dir = TempDir::new().unwrap();
    let storage = open_lsm(&dir);
    let schema = schema_with(vec![("User", vec![scalar("name", ScalarType::String)])]);
    let _ = load_or_initialize(&storage, &schema, false).unwrap();
    let err = apply_migration(
        &storage,
        &schema,
        &[RenameVerb::Type {
            old: "User".into(),
            new: "User".into(),
        }],
    )
    .unwrap_err();
    assert!(matches!(
        err,
        EngineError::Catalog(CatalogError::RenameNoOp { kind: "type", .. })
    ));
}

#[test]
fn rename_type_first_rename_bumps_format_to_v3() {
    let dir = TempDir::new().unwrap();
    let storage = open_lsm(&dir);
    let schema = schema_with(vec![("User", vec![scalar("name", ScalarType::String)])]);
    let cat_pre = load_or_initialize(&storage, &schema, false).unwrap();
    assert_eq!(cat_pre.format_version, CATALOG_FORMAT_V1);
    let report = apply_migration(
        &storage,
        &schema,
        &[RenameVerb::Type {
            old: "User".into(),
            new: "Account".into(),
        }],
    )
    .unwrap();
    assert_eq!(report.catalog_format_before, CATALOG_FORMAT_V1);
    assert_eq!(report.catalog_format_after, CATALOG_FORMAT_V3);
}

/// Renaming a type after the source-type was retired refuses
/// cleanly — retired entries cannot be renamed.
#[test]
fn rename_type_source_retired_refused() {
    let dir = TempDir::new().unwrap();
    let storage = open_lsm(&dir);
    let schema = schema_with(vec![
        ("User", vec![scalar("name", ScalarType::String)]),
        ("Movie", vec![scalar("title", ScalarType::String)]),
    ]);
    let _ = load_or_initialize(&storage, &schema, false).unwrap();
    let smaller =
        schema_with(vec![("User", vec![scalar("name", ScalarType::String)])]);
    let _ = load_or_initialize(&storage, &smaller, true).unwrap();
    // Movie is tombstoned. Try to rename it.
    let err = apply_migration(
        &storage,
        &smaller,
        &[RenameVerb::Type {
            old: "Movie".into(),
            new: "Film".into(),
        }],
    )
    .unwrap_err();
    // The entry exists in type_entries but is tombstoned, so we
    // get RenameSourceRetired (not RenameSourceNotFound).
    assert!(matches!(
        err,
        EngineError::Catalog(CatalogError::RenameSourceRetired { kind: "type", .. })
    ));
}

/// After rename, the old name is FREE — operator can add a new
/// type at the old name and it gets a fresh numeric id.
#[test]
fn old_name_is_free_after_rename_and_allocates_fresh_id_if_readded() {
    let dir = TempDir::new().unwrap();
    let storage = open_lsm(&dir);
    let schema_before =
        schema_with(vec![("User", vec![scalar("name", ScalarType::String)])]);
    let cat_pre = load_or_initialize(&storage, &schema_before, false).unwrap();
    let original_user_id = cat_pre.type_ids["User"];

    apply_migration(
        &storage,
        &schema_before,
        &[RenameVerb::Type {
            old: "User".into(),
            new: "Account".into(),
        }],
    )
    .unwrap();

    // Re-open with a schema that has BOTH the renamed-to name AND
    // a fresh type at the old name.
    let schema_after = schema_with(vec![
        ("Account", vec![scalar("name", ScalarType::String)]),
        ("User", vec![scalar("name", ScalarType::String)]),
    ]);
    let cat_after = load_or_initialize(&storage, &schema_after, false).unwrap();
    assert_eq!(cat_after.type_ids["Account"], original_user_id);
    // The new User must have a fresh id, NOT the original.
    assert_ne!(cat_after.type_ids["User"], original_user_id);
    // No tombstone — rename doesn't tombstone.
    assert!(!cat_after.tombstoned_type_names.contains("User"));
}

#[test]
fn rename_type_new_name_with_double_underscore_refused() {
    let dir = TempDir::new().unwrap();
    let storage = open_lsm(&dir);
    let schema = schema_with(vec![(
        "User",
        vec![scalar("name", ScalarType::String)],
    )]);
    let _ = load_or_initialize(&storage, &schema, false).unwrap();
    let err = apply_migration(
        &storage,
        &schema,
        &[RenameVerb::Type {
            old: "User".into(),
            new: "User__internal".into(),
        }],
    )
    .unwrap_err();
    assert!(matches!(
        err,
        EngineError::Catalog(CatalogError::ReservedDoubleUnderscoreInIdentifier { .. })
    ));
}
