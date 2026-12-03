//! Field renames through `apply_migration`: ids, audit chain, refusals, chained
//! and multi-verb plans.

use crate::error::{CatalogError, EngineError};
use rhypedb_schema::ScalarType;
use tempfile::TempDir;

use super::test_support::*;
use super::*;

// -----------------------------------------------------------------
// rename_field (card 3/5 phase 2) — apply_migration tests
// -----------------------------------------------------------------

#[test]
fn rename_field_preserves_field_id_and_bumps_format_to_v5() {
    let dir = TempDir::new().unwrap();
    let storage = open_lsm(&dir);
    let schema_before = schema_with(vec![(
        "User",
        vec![
            scalar("name", ScalarType::String),
            scalar("age", ScalarType::U32),
        ],
    )]);
    let cat_before = load_or_initialize(&storage, &schema_before, false).unwrap();
    let name_id = cat_before.field_ids["User.name"];

    let report = apply_migration(
        &storage,
        &schema_before,
        &[RenameVerb::Field {
            type_name: "User".into(),
            old: "name".into(),
            new: "handle".into(),
        }],
    )
    .unwrap();
    assert_eq!(report.renamed_fields.len(), 1);
    let rep = &report.renamed_fields[0];
    assert_eq!(rep.from, "name");
    assert_eq!(rep.to, "handle");
    assert_eq!(rep.field_id, name_id);
    assert_eq!(report.catalog_format_after, CATALOG_FORMAT_V5);

    // Reopen with the post-rename schema. Field ID is preserved under
    // the new qualified name; the old qualified name is gone.
    let schema_after = schema_with(vec![(
        "User",
        vec![
            scalar("handle", ScalarType::String),
            scalar("age", ScalarType::U32),
        ],
    )]);
    let cat_after = load_or_initialize(&storage, &schema_after, false).unwrap();
    assert_eq!(cat_after.field_ids["User.handle"], name_id);
    assert!(!cat_after.field_ids.contains_key("User.name"));
}

#[test]
fn rename_field_records_audit_chain() {
    let dir = TempDir::new().unwrap();
    let storage = open_lsm(&dir);
    let schema = schema_with(vec![(
        "User",
        vec![scalar("name", ScalarType::String)],
    )]);
    let _ = load_or_initialize(&storage, &schema, false).unwrap();

    apply_migration(
        &storage,
        &schema,
        &[RenameVerb::Field {
            type_name: "User".into(),
            old: "name".into(),
            new: "handle".into(),
        }],
    )
    .unwrap();
    apply_migration(
        &storage,
        &schema,
        &[RenameVerb::Field {
            type_name: "User".into(),
            old: "handle".into(),
            new: "username".into(),
        }],
    )
    .unwrap();

    // Re-open with the post-rename schema; the field's
    // previous_names chain shows the full audit history.
    let schema_after = schema_with(vec![(
        "User",
        vec![scalar("username", ScalarType::String)],
    )]);
    let cat = load_or_initialize(&storage, &schema_after, false).unwrap();
    let entry = &cat.field_entries["User.username"];
    assert_eq!(entry.previous_names.len(), 2);
    // Most recent first.
    assert_eq!(entry.previous_names[0].from, "handle");
    assert_eq!(entry.previous_names[0].to, "username");
    assert_eq!(entry.previous_names[1].from, "name");
    assert_eq!(entry.previous_names[1].to, "handle");
}

#[test]
fn rename_field_source_not_found_refused() {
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
        &[RenameVerb::Field {
            type_name: "User".into(),
            old: "missing".into(),
            new: "other".into(),
        }],
    )
    .unwrap_err();
    assert!(matches!(
        err,
        EngineError::Catalog(CatalogError::RenameSourceNotFound { kind: "field", .. })
    ));
}

#[test]
fn rename_field_parent_type_not_found_refused() {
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
        &[RenameVerb::Field {
            type_name: "Missing".into(),
            old: "name".into(),
            new: "handle".into(),
        }],
    )
    .unwrap_err();
    assert!(matches!(
        err,
        EngineError::Catalog(CatalogError::RenameSourceNotFound { kind: "type", .. })
    ));
}

#[test]
fn rename_field_target_collision_refused() {
    let dir = TempDir::new().unwrap();
    let storage = open_lsm(&dir);
    let schema = schema_with(vec![(
        "User",
        vec![
            scalar("name", ScalarType::String),
            scalar("nickname", ScalarType::String),
        ],
    )]);
    let _ = load_or_initialize(&storage, &schema, false).unwrap();
    let err = apply_migration(
        &storage,
        &schema,
        &[RenameVerb::Field {
            type_name: "User".into(),
            old: "name".into(),
            new: "nickname".into(),
        }],
    )
    .unwrap_err();
    assert!(matches!(
        err,
        EngineError::Catalog(CatalogError::RenameTargetCollision { kind: "field", .. })
    ));
}

#[test]
fn rename_field_no_op_refused() {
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
        &[RenameVerb::Field {
            type_name: "User".into(),
            old: "name".into(),
            new: "name".into(),
        }],
    )
    .unwrap_err();
    assert!(matches!(
        err,
        EngineError::Catalog(CatalogError::RenameNoOp { kind: "field", .. })
    ));
}

#[test]
fn rename_field_new_name_with_double_underscore_refused() {
    // `check_identifier` must reject `__` anywhere — otherwise
    // rename_field can mint a name that the schema parser will refuse
    // on the next open, locking the operator out. Regression for the
    // PR #6 adversarial-review finding.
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
        &[RenameVerb::Field {
            type_name: "User".into(),
            old: "name".into(),
            new: "__internal".into(),
        }],
    )
    .unwrap_err();
    assert!(matches!(
        err,
        EngineError::Catalog(CatalogError::ReservedDoubleUnderscoreInIdentifier { .. })
    ));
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

/// Chain of field renames in a single `apply_migration` plan must
/// refuse the entire plan up front if the underlying field carries
/// `@indexed` — even when the schema only shows the CHAIN-TERMINAL
/// name (and so the OLD per-verb directive check would miss the
/// intermediate verb whose `old`/`new` aren't in the schema).
/// Regression for PR #6 adversarial-review finding #5.
#[test]
fn rename_field_chained_indexed_succeeds() {
    // Phase 3: a field can be renamed THROUGH a chain when each link is a
    // SEPARATE migration — the safe pattern, since each commits on its own
    // snapshot. (A single plan with both verbs is refused — see
    // `rename_plan_multi_verb_same_type_refused`.) field_id is preserved.
    let dir = TempDir::new().unwrap();
    let storage = open_lsm(&dir);
    let pre = schema_with(vec![(
        "Movie",
        vec![
            scalar("title", ScalarType::String),
            scalar_indexed("year", ScalarType::U32),
        ],
    )]);
    let cat_pre = load_or_initialize(&storage, &pre, false).unwrap();
    let orig_id = cat_pre.field_ids["Movie.year"];

    let mid = schema_with(vec![(
        "Movie",
        vec![
            scalar("title", ScalarType::String),
            scalar_indexed("released_in", ScalarType::U32),
        ],
    )]);
    let post = schema_with(vec![(
        "Movie",
        vec![
            scalar("title", ScalarType::String),
            scalar_indexed("year_released", ScalarType::U32),
        ],
    )]);
    apply_migration(
        &storage,
        &mid,
        &[RenameVerb::Field {
            type_name: "Movie".into(),
            old: "year".into(),
            new: "released_in".into(),
        }],
    )
    .unwrap();
    apply_migration(
        &storage,
        &post,
        &[RenameVerb::Field {
            type_name: "Movie".into(),
            old: "released_in".into(),
            new: "year_released".into(),
        }],
    )
    .unwrap();
    let cat_after = load_or_initialize(&storage, &post, false).unwrap();
    assert!(!cat_after.field_ids.contains_key("Movie.year"));
    assert!(!cat_after.field_ids.contains_key("Movie.released_in"));
    assert_eq!(cat_after.field_ids["Movie.year_released"], orig_id);
}

#[test]
fn rename_plan_multi_verb_two_fields_same_type_succeeds() {
    // Overboard cmqgvlf6b: a single plan may now rename TWO fields of one
    // type. (Formerly refused with RenameMultiVerbSameType.) Both land and
    // each field_id is preserved. Catalog-only check (no objects/covers); the
    // object + @indexed-cover behaviour is exercised in the database tests.
    let dir = TempDir::new().unwrap();
    let storage = open_lsm(&dir);
    let schema = schema_with(vec![(
        "Movie",
        vec![
            scalar("title", ScalarType::String),
            scalar("year", ScalarType::U32),
        ],
    )]);
    let cat_pre = load_or_initialize(&storage, &schema, false).unwrap();
    let year_id = cat_pre.field_ids["Movie.year"];
    let title_id = cat_pre.field_ids["Movie.title"];
    apply_migration(
        &storage,
        &schema,
        &[
            RenameVerb::Field {
                type_name: "Movie".into(),
                old: "year".into(),
                new: "released_in".into(),
            },
            RenameVerb::Field {
                type_name: "Movie".into(),
                old: "title".into(),
                new: "name".into(),
            },
        ],
    )
    .unwrap();
    // Load with the TERMINAL schema (the rename left the names re-keyed).
    let post = schema_with(vec![(
        "Movie",
        vec![
            scalar("name", ScalarType::String),
            scalar("released_in", ScalarType::U32),
        ],
    )]);
    let cat = load_or_initialize(&storage, &post, false).unwrap();
    assert!(!cat.field_ids.contains_key("Movie.year"));
    assert!(!cat.field_ids.contains_key("Movie.title"));
    assert_eq!(cat.field_ids["Movie.released_in"], year_id);
    assert_eq!(cat.field_ids["Movie.name"], title_id);
}

#[test]
fn rename_type_and_field_same_type_one_plan_refused() {
    // Out of cmqgvlf6b's scope (field renames). A TYPE rename + a FIELD rename
    // of that type in ONE plan stays refused (either order): the field verb's
    // @indexed cover maintainer keys by the pre-rename type name, which the
    // same-plan type rename makes stale. Split into separate migrations.
    let dir = TempDir::new().unwrap();
    let storage = open_lsm(&dir);
    let schema = schema_with(vec![("Movie", vec![scalar("year", ScalarType::U32)])]);
    let _ = load_or_initialize(&storage, &schema, false).unwrap();

    // Type first, field on the NEW type name.
    let err = apply_migration(
        &storage,
        &schema,
        &[
            RenameVerb::Type {
                old: "Movie".into(),
                new: "Film".into(),
            },
            RenameVerb::Field {
                type_name: "Film".into(),
                old: "year".into(),
                new: "released_in".into(),
            },
        ],
    )
    .unwrap_err();
    assert!(matches!(
        err,
        EngineError::Catalog(CatalogError::RenameTypeWithFieldSamePlan { .. })
    ));

    // Field first (on the OLD type name), type second — also refused.
    let err2 = apply_migration(
        &storage,
        &schema,
        &[
            RenameVerb::Field {
                type_name: "Movie".into(),
                old: "year".into(),
                new: "released_in".into(),
            },
            RenameVerb::Type {
                old: "Movie".into(),
                new: "Film".into(),
            },
        ],
    )
    .unwrap_err();
    assert!(matches!(
        err2,
        EngineError::Catalog(CatalogError::RenameTypeWithFieldSamePlan { .. })
    ));

    // Nothing committed: original names intact.
    let cat = load_or_initialize(&storage, &schema, false).unwrap();
    assert!(cat.type_ids.contains_key("Movie"));
    assert!(cat.field_ids.contains_key("Movie.year"));
}
