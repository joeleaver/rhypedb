//! Backfill correctness and additive drift: adding types, fields, relations
//! or directives never renumbers existing ids.

use rhypedb_schema::{FieldType, ScalarType, Schema};
use rhypedb_storage::key::KeyBuilder;
use std::collections::HashMap;
use tempfile::TempDir;

use super::test_support::*;
use super::*;

// -----------------------------------------------------------------
// 9.2 Backfill correctness
// -----------------------------------------------------------------

/// The single most important guarantee in this module: backfill
/// must produce byte-identical IDs to the legacy alphabetical
/// algorithm, otherwise every existing object on disk decodes as
/// garbage. We replicate the legacy 4-line loop inline as the
/// oracle.
#[test]
fn backfill_from_alphabetical_matches_legacy_ids() {
    let dir = TempDir::new().unwrap();
    let storage = open_lsm(&dir);
    let schema = bench_like_schema();

    let cat = load_or_initialize(&storage, &schema, false).unwrap();

    let (legacy_type, legacy_field, legacy_rel) = legacy_assign(&schema);
    assert_eq!(cat.type_ids, legacy_type);
    assert_eq!(cat.field_ids, legacy_field);
    assert_eq!(cat.rel_ids, legacy_rel);
}

fn legacy_assign(
    schema: &Schema,
) -> (
    HashMap<String, u64>,
    HashMap<String, u64>,
    HashMap<String, u64>,
) {
    let mut type_ids = HashMap::new();
    let mut field_ids = HashMap::new();
    let mut rel_ids = HashMap::new();
    let mut next_field = 1u64;
    let mut next_rel = 1u64;
    let mut names: Vec<_> = schema.types.keys().cloned().collect();
    names.sort();
    for (type_id, name) in (1u64..).zip(names.iter()) {
        type_ids.insert(name.clone(), type_id);
        let td = &schema.types[name];
        for field in &td.fields {
            let qual = format!("{}.{}", name, field.name);
            field_ids.insert(qual.clone(), next_field);
            next_field += 1;
            if matches!(field.field_type, FieldType::Relation(_)) {
                rel_ids.insert(qual, next_rel);
                next_rel += 1;
            }
        }
    }
    (type_ids, field_ids, rel_ids)
}

#[test]
fn backfill_writes_format_initialized_digest_and_counters() {
    let dir = TempDir::new().unwrap();
    let storage = open_lsm(&dir);
    let schema = bench_like_schema();
    let _ = load_or_initialize(&storage, &schema, false).unwrap();
    let snap = storage.read_snapshot();

    assert!(
        storage
            .get_at(&snap, &KeyBuilder::catalog_format())
            .unwrap()
            .is_some()
    );
    assert!(
        storage
            .get_at(&snap, &KeyBuilder::catalog_initialized())
            .unwrap()
            .is_some()
    );
    assert!(
        storage
            .get_at(&snap, &KeyBuilder::catalog_digest())
            .unwrap()
            .is_some()
    );
    assert!(
        storage
            .get_at(&snap, &KeyBuilder::catalog_next_type())
            .unwrap()
            .is_some()
    );
    assert!(
        storage
            .get_at(&snap, &KeyBuilder::catalog_next_field())
            .unwrap()
            .is_some()
    );
    assert!(
        storage
            .get_at(&snap, &KeyBuilder::catalog_next_rel())
            .unwrap()
            .is_some()
    );
}

#[test]
fn backfill_idempotent_on_repeat_open() {
    let dir = TempDir::new().unwrap();
    let storage = open_lsm(&dir);
    let schema = bench_like_schema();

    let first = load_or_initialize(&storage, &schema, false).unwrap();
    let second = load_or_initialize(&storage, &schema, false).unwrap();
    assert_eq!(first.type_ids, second.type_ids);
    assert_eq!(first.field_ids, second.field_ids);
    assert_eq!(first.rel_ids, second.rel_ids);
    assert_eq!(first.next_type, second.next_type);
    assert_eq!(first.next_field, second.next_field);
    assert_eq!(first.next_rel, second.next_rel);
}

#[test]
fn backfill_is_deterministic_modulo_timestamp() {
    let s = bench_like_schema();
    let d1 = TempDir::new().unwrap();
    let d2 = TempDir::new().unwrap();
    let s1 = open_lsm(&d1);
    let s2 = open_lsm(&d2);
    let c1 = load_or_initialize(&s1, &s, false).unwrap();
    let c2 = load_or_initialize(&s2, &s, false).unwrap();
    assert_eq!(c1.type_ids, c2.type_ids);
    assert_eq!(c1.field_ids, c2.field_ids);
    assert_eq!(c1.rel_ids, c2.rel_ids);
    assert_eq!(c1.field_kinds, c2.field_kinds);
}

// -----------------------------------------------------------------
// 9.3 Additive drift — no renumbering
// -----------------------------------------------------------------

#[test]
fn add_type_does_not_renumber_existing() {
    let dir = TempDir::new().unwrap();
    let storage = open_lsm(&dir);
    let base = schema_with(vec![
        ("Movie", vec![scalar("title", ScalarType::String)]),
        ("User", vec![scalar("name", ScalarType::String)]),
    ]);
    let before = load_or_initialize(&storage, &base, false).unwrap();
    let movie_id_before = before.type_ids["Movie"];
    let user_id_before = before.type_ids["User"];

    let extended = schema_with(vec![
        ("Movie", vec![scalar("title", ScalarType::String)]),
        ("User", vec![scalar("name", ScalarType::String)]),
        // 'Director' sorts before 'Movie' and 'User' alphabetically.
        // Pre-catalog code would renumber every existing type ID.
        ("Director", vec![scalar("name", ScalarType::String)]),
    ]);
    let after = load_or_initialize(&storage, &extended, false).unwrap();
    assert_eq!(after.type_ids["Movie"], movie_id_before);
    assert_eq!(after.type_ids["User"], user_id_before);
    assert!(after.type_ids["Director"] > movie_id_before.max(user_id_before));
}

#[test]
fn add_field_does_not_renumber_existing() {
    let dir = TempDir::new().unwrap();
    let storage = open_lsm(&dir);
    let base = schema_with(vec![("User", vec![scalar("name", ScalarType::String)])]);
    let before = load_or_initialize(&storage, &base, false).unwrap();
    let name_id = before.field_ids["User.name"];

    let extended = schema_with(vec![(
        "User",
        vec![
            scalar("name", ScalarType::String),
            scalar("age", ScalarType::I64),
        ],
    )]);
    let after = load_or_initialize(&storage, &extended, false).unwrap();
    assert_eq!(after.field_ids["User.name"], name_id);
    assert!(after.field_ids["User.age"] > name_id);
}

#[test]
fn add_relation_does_not_renumber_existing() {
    let dir = TempDir::new().unwrap();
    let storage = open_lsm(&dir);
    let base = schema_with(vec![
        ("User", vec![scalar("name", ScalarType::String)]),
        ("Movie", vec![scalar("title", ScalarType::String)]),
    ]);
    let before = load_or_initialize(&storage, &base, false).unwrap();
    let user_id = before.type_ids["User"];

    let extended = schema_with(vec![
        (
            "User",
            vec![
                scalar("name", ScalarType::String),
                relation("favourite", "Movie", false),
            ],
        ),
        ("Movie", vec![scalar("title", ScalarType::String)]),
    ]);
    let after = load_or_initialize(&storage, &extended, false).unwrap();
    assert_eq!(after.type_ids["User"], user_id);
    assert!(after.field_ids.contains_key("User.favourite"));
    assert!(after.rel_ids.contains_key("User.favourite"));
}

#[test]
fn add_indexed_directive_does_not_renumber_existing() {
    let dir = TempDir::new().unwrap();
    let storage = open_lsm(&dir);
    let base = schema_with(vec![("User", vec![scalar("age", ScalarType::I64)])]);
    let before = load_or_initialize(&storage, &base, false).unwrap();
    let age_id = before.field_ids["User.age"];

    let with_index = schema_with(vec![("User", vec![scalar_indexed("age", ScalarType::I64)])]);
    let after = load_or_initialize(&storage, &with_index, false).unwrap();
    assert_eq!(after.field_ids["User.age"], age_id);
}

#[test]
fn add_fulltext_directive_does_not_renumber_existing() {
    // Adding @fulltext to a populated catalog is a pure directive change:
    // reconcile runs (digest changed) but allocates nothing.
    let dir = TempDir::new().unwrap();
    let storage = open_lsm(&dir);
    let before = schema_with(vec![(
        "Post",
        vec![scalar("title", ScalarType::String), scalar("body", ScalarType::String)],
    )]);
    let cat1 = load_or_initialize(&storage, &before, false).unwrap();
    let title_id = cat1.field_ids["Post.title"];
    let body_id = cat1.field_ids["Post.body"];

    let after = schema_with(vec![(
        "Post",
        vec![scalar("title", ScalarType::String), scalar_fulltext("body", true)],
    )]);
    let cat2 = load_or_initialize(&storage, &after, false).unwrap();
    assert_eq!(cat2.field_ids["Post.title"], title_id);
    assert_eq!(cat2.field_ids["Post.body"], body_id);
    assert_eq!(cat2.type_ids["Post"], cat1.type_ids["Post"]);
    assert_eq!(cat2.next_field, cat1.next_field);
}
