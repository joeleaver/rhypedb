//! The multi-verb write overlay, renames of fields that carry directives or
//! are relations, name reuse after a rename, and the rename-chain cap.

use crate::error::{CatalogError, EngineError};
use bytes::Bytes;
use rhypedb_schema::ScalarType;
use tempfile::TempDir;

use super::test_support::*;
use super::*;

#[test]
fn write_overlay_layers_reads_and_net_sets() {
    // Unit test for the WriteOverlay mechanics, incl. the None-in-snap-scan
    // removal branch that the rename verbs don't otherwise exercise (object/
    // cover/rev-edge keys are put-only).
    let dir = TempDir::new().unwrap();
    let storage = open_lsm(&dir);
    // Seed three keys under a common prefix at a snapshot.
    let pfx: &[u8] = b"o:test:";
    let k1 = Bytes::from_static(b"o:test:1");
    let k2 = Bytes::from_static(b"o:test:2");
    let k3 = Bytes::from_static(b"o:test:3");
    let mut txn = storage.begin_txn();
    storage
        .put_batch(
            &mut txn,
            &[
                (k1.clone(), Bytes::from_static(b"v1")),
                (k2.clone(), Bytes::from_static(b"v2")),
                (k3.clone(), Bytes::from_static(b"v3")),
            ],
        )
        .unwrap();
    storage.commit(&mut txn).unwrap();
    let snap = storage.begin_txn().snapshot();

    let mut overlay = WriteOverlay::new();
    // verb-1-style writes: override k1, tombstone k2, leave k3, add k4.
    let k4 = Bytes::from_static(b"o:test:4");
    overlay.absorb(
        &[
            (k1.clone(), Bytes::from_static(b"v1b")),
            (k4.clone(), Bytes::from_static(b"v4")),
        ],
        std::slice::from_ref(&k2),
    );

    // get_at: override wins, tombstone reads None, untouched falls through.
    assert_eq!(
        overlay.get_at(&storage, snap, &k1).unwrap().as_deref(),
        Some(&b"v1b"[..])
    );
    assert_eq!(overlay.get_at(&storage, snap, &k2).unwrap(), None);
    assert_eq!(
        overlay.get_at(&storage, snap, &k3).unwrap().as_deref(),
        Some(&b"v3"[..])
    );
    assert_eq!(
        overlay.get_at(&storage, snap, &k4).unwrap().as_deref(),
        Some(&b"v4"[..])
    );

    // scan_prefix_at: k1 overridden, k2 removed (tombstone branch), k3 base,
    // k4 added — sorted by key.
    let scanned = overlay.scan_prefix_at(&storage, snap, pfx).unwrap();
    assert_eq!(
        scanned,
        vec![
            (k1.clone(), Bytes::from_static(b"v1b")),
            (k3.clone(), Bytes::from_static(b"v3")),
            (k4.clone(), Bytes::from_static(b"v4")),
        ]
    );

    // net_sets: puts sorted, the tombstoned key in deletes.
    let (puts, deletes) = overlay.net_sets();
    assert_eq!(
        puts,
        vec![
            (k1, Bytes::from_static(b"v1b")),
            (k4, Bytes::from_static(b"v4")),
        ]
    );
    assert_eq!(deletes, vec![k2]);
}

#[test]
fn rename_field_indexed_succeeds() {
    // Phase 3: renaming an @indexed field is allowed. The i: keys are
    // field_id-keyed (preserved); covering payloads are refreshed by the
    // Database maintainer (exercised end-to-end in the database tests). At
    // the catalog layer there are no objects, so assert the catalog re-key.
    let dir = TempDir::new().unwrap();
    let storage = open_lsm(&dir);
    let schema = schema_with(vec![(
        "Movie",
        vec![
            scalar("title", ScalarType::String),
            scalar_indexed("year", ScalarType::U32),
        ],
    )]);
    let cat_pre = load_or_initialize(&storage, &schema, false).unwrap();
    let orig_id = cat_pre.field_ids["Movie.year"];
    apply_migration(
        &storage,
        &schema,
        &[RenameVerb::Field {
            type_name: "Movie".into(),
            old: "year".into(),
            new: "released_in".into(),
        }],
    )
    .unwrap();
    let post = schema_with(vec![(
        "Movie",
        vec![
            scalar("title", ScalarType::String),
            scalar_indexed("released_in", ScalarType::U32),
        ],
    )]);
    let cat_after = load_or_initialize(&storage, &post, false).unwrap();
    assert!(!cat_after.field_ids.contains_key("Movie.year"));
    assert_eq!(cat_after.field_ids["Movie.released_in"], orig_id);
}

#[test]
fn rename_field_unique_succeeds() {
    // Phase 3: renaming a @unique field is allowed. u: keys are field_id-
    // keyed with the object_id as value — nothing on disk references the
    // name, so it's a pure catalog re-key.
    let dir = TempDir::new().unwrap();
    let storage = open_lsm(&dir);
    let schema = schema_with(vec![(
        "User",
        vec![
            scalar("name", ScalarType::String),
            scalar_unique("email", ScalarType::String),
        ],
    )]);
    let cat_pre = load_or_initialize(&storage, &schema, false).unwrap();
    let orig_id = cat_pre.field_ids["User.email"];
    apply_migration(
        &storage,
        &schema,
        &[RenameVerb::Field {
            type_name: "User".into(),
            old: "email".into(),
            new: "email_addr".into(),
        }],
    )
    .unwrap();
    let post = schema_with(vec![(
        "User",
        vec![
            scalar("name", ScalarType::String),
            scalar_unique("email_addr", ScalarType::String),
        ],
    )]);
    let cat_after = load_or_initialize(&storage, &post, false).unwrap();
    assert!(!cat_after.field_ids.contains_key("User.email"));
    assert_eq!(cat_after.field_ids["User.email_addr"], orig_id);
}

#[test]
fn rename_field_vectorize_succeeds() {
    // Phase 3: renaming a Vector field carrying @vectorize is allowed.
    // v:/s: keys are field_id-keyed (stable); the directive's `source`
    // ref points at another field by name and is unchanged. Pure re-key.
    let dir = TempDir::new().unwrap();
    let storage = open_lsm(&dir);
    let schema = schema_with(vec![(
        "Doc",
        vec![
            scalar("body", ScalarType::String),
            vector_vectorize("embedding", 8, "body"),
        ],
    )]);
    let cat_pre = load_or_initialize(&storage, &schema, false).unwrap();
    let orig_id = cat_pre.field_ids["Doc.embedding"];
    apply_migration(
        &storage,
        &schema,
        &[RenameVerb::Field {
            type_name: "Doc".into(),
            old: "embedding".into(),
            new: "embedding_v2".into(),
        }],
    )
    .unwrap();
    let post = schema_with(vec![(
        "Doc",
        vec![
            scalar("body", ScalarType::String),
            vector_vectorize("embedding_v2", 8, "body"),
        ],
    )]);
    let cat_after = load_or_initialize(&storage, &post, false).unwrap();
    assert!(!cat_after.field_ids.contains_key("Doc.embedding"));
    assert_eq!(cat_after.field_ids["Doc.embedding_v2"], orig_id);
}

#[test]
fn rename_field_relation_succeeds() {
    // Phase 3: relation fields can be renamed (routed to
    // apply_relation_rename_verb). rel_id is preserved; old name freed.
    let dir = TempDir::new().unwrap();
    let storage = open_lsm(&dir);
    let schema = schema_with(vec![
        (
            "User",
            vec![
                scalar("name", ScalarType::String),
                relation("favourite", "Movie", false),
            ],
        ),
        ("Movie", vec![scalar("title", ScalarType::String)]),
    ]);
    let cat_pre = load_or_initialize(&storage, &schema, false).unwrap();
    let orig_rel_id = cat_pre.rel_ids["User.favourite"];
    apply_migration(
        &storage,
        &schema,
        &[RenameVerb::Field {
            type_name: "User".into(),
            old: "favourite".into(),
            new: "pick".into(),
        }],
    )
    .unwrap();
    let post = schema_with(vec![
        (
            "User",
            vec![
                scalar("name", ScalarType::String),
                relation("pick", "Movie", false),
            ],
        ),
        ("Movie", vec![scalar("title", ScalarType::String)]),
    ]);
    let cat_after = load_or_initialize(&storage, &post, false).unwrap();
    assert!(!cat_after.rel_ids.contains_key("User.favourite"));
    assert_eq!(cat_after.rel_ids["User.pick"], orig_rel_id);
}

#[test]
fn rename_field_old_name_freed_for_reuse() {
    // After rename, the old name should be free to allocate a fresh
    // field at — same precedent as type rename. We don't tombstone.
    let dir = TempDir::new().unwrap();
    let storage = open_lsm(&dir);
    let schema_before = schema_with(vec![(
        "User",
        vec![scalar("name", ScalarType::String)],
    )]);
    let cat_pre = load_or_initialize(&storage, &schema_before, false).unwrap();
    let orig_field_id = cat_pre.field_ids["User.name"];

    apply_migration(
        &storage,
        &schema_before,
        &[RenameVerb::Field {
            type_name: "User".into(),
            old: "name".into(),
            new: "handle".into(),
        }],
    )
    .unwrap();

    // Re-open with a schema that has BOTH the renamed-to name AND
    // a fresh field at the old name.
    let schema_after = schema_with(vec![(
        "User",
        vec![
            scalar("handle", ScalarType::String),
            scalar("name", ScalarType::String),
        ],
    )]);
    let cat_after = load_or_initialize(&storage, &schema_after, false).unwrap();
    assert_eq!(cat_after.field_ids["User.handle"], orig_field_id);
    // The new `name` must have a fresh id, NOT the original.
    assert_ne!(cat_after.field_ids["User.name"], orig_field_id);
}

#[test]
fn rename_chain_cap_overflow_refused() {
    // Hand-construct an entry whose chain is already at the cap.
    let mut entry = IdEntry::fresh(1, kind_byte::UNSET, 0);
    entry.previous_names = (0..MAX_RENAME_HISTORY)
        .map(|i| RenameRecord {
            from: format!("Name{i}"),
            to: format!("Name{}", i + 1),
            wall_time_unix_ms: i as u64,
        })
        .collect();
    // Build a Catalog with this one type at name "Name32" (the last `to`).
    let mut cat = Catalog::empty();
    cat.format_version = CATALOG_FORMAT_V3;
    cat.insert_type("Name32".to_string(), entry);
    let mut puts: Vec<(Bytes, Bytes)> = Vec::new();
    let mut deletes: Vec<Bytes> = Vec::new();
    let mut report = MigrationReport::default();
    let err = apply_type_rename_verb(
        &mut cat,
        "Name32",
        "Name33",
        999,
        &mut puts,
        &mut deletes,
        &mut report,
    )
    .unwrap_err();
    assert!(matches!(
        err,
        EngineError::Catalog(CatalogError::RenameHistoryCapExceeded {
            kind: "type",
            cap: MAX_RENAME_HISTORY,
            ..
        })
    ));
}

#[test]
fn rename_chain_decoder_rejects_count_zero() {
    let body = vec![0u8]; // count = 0
    let err = decode_rename_chain("c:T:X", &body).unwrap_err();
    assert!(matches!(
        err,
        EngineError::Catalog(CatalogError::EmptyRenameChain { .. })
    ));
}

#[test]
fn rename_chain_decoder_rejects_count_over_cap() {
    let body = vec![(MAX_RENAME_HISTORY as u8) + 1];
    let err = decode_rename_chain("c:T:X", &body).unwrap_err();
    assert!(matches!(
        err,
        EngineError::Catalog(CatalogError::RenameChainOverCap { .. })
    ));
}
