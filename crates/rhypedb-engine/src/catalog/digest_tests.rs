//! Schema digest stability and sensitivity.

use rhypedb_schema::ScalarType;
use tempfile::TempDir;

use super::test_support::*;
use super::*;

#[test]
fn schema_digest_is_stable_across_runs() {
    let s = schema_with(vec![(
        "User",
        vec![
            scalar("name", ScalarType::String),
            scalar("age", ScalarType::I64),
        ],
    )]);
    let a = compute_schema_digest(&s);
    let b = compute_schema_digest(&s);
    assert_eq!(a, b);
}

#[test]
fn schema_digest_changes_when_field_type_changes() {
    let int_schema = schema_with(vec![("User", vec![scalar("age", ScalarType::I64)])]);
    let str_schema = schema_with(vec![("User", vec![scalar("age", ScalarType::String)])]);
    assert_ne!(
        compute_schema_digest(&int_schema),
        compute_schema_digest(&str_schema)
    );
}

#[test]
fn schema_digest_changes_when_indexed_directive_added() {
    let plain = schema_with(vec![("User", vec![scalar("age", ScalarType::I64)])]);
    let indexed = schema_with(vec![("User", vec![scalar_indexed("age", ScalarType::I64)])]);
    assert_ne!(
        compute_schema_digest(&plain),
        compute_schema_digest(&indexed)
    );
}

#[test]
fn schema_digest_changes_when_fulltext_directive_added_or_reconfigured() {
    let plain = schema_with(vec![("Post", vec![scalar("body", ScalarType::String)])]);
    let ft = schema_with(vec![("Post", vec![scalar_fulltext("body", true)])]);
    let ft_nopos = schema_with(vec![("Post", vec![scalar_fulltext("body", false)])]);
    assert_ne!(compute_schema_digest(&plain), compute_schema_digest(&ft));
    // The index identity (positions / analyzer) is part of the digest.
    assert_ne!(compute_schema_digest(&ft), compute_schema_digest(&ft_nopos));
    // Stable across runs for the same config.
    assert_eq!(compute_schema_digest(&ft), compute_schema_digest(&ft));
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

#[test]
fn schema_digest_changes_when_relation_target_changes() {
    let to_user = schema_with(vec![
        ("User", vec![]),
        ("Movie", vec![]),
        ("Rating", vec![relation("user", "User", false)]),
    ]);
    let to_movie = schema_with(vec![
        ("User", vec![]),
        ("Movie", vec![]),
        ("Rating", vec![relation("user", "Movie", false)]),
    ]);
    assert_ne!(
        compute_schema_digest(&to_user),
        compute_schema_digest(&to_movie)
    );
}
