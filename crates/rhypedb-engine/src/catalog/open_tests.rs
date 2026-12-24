//! Opening the catalog: concurrency, format and decoder safety, the digest
//! fast path, partial-catalog recovery, counter self-heal, duplicate-id
//! detection and identifier safety.

use crate::error::{CatalogError, EngineError};
use bytes::Bytes;
use rhypedb_schema::ScalarType;
use rhypedb_storage::key::KeyBuilder;
use tempfile::TempDir;

use super::test_support::*;
use super::*;

// -----------------------------------------------------------------
// 9.6 Concurrency
// -----------------------------------------------------------------

#[test]
fn concurrent_open_is_safe() {
    let dir = TempDir::new().unwrap();
    let storage = std::sync::Arc::new(open_lsm(&dir));
    let schema = std::sync::Arc::new(bench_like_schema());

    // Backfill once so both threads enter the load path.
    let _ = load_or_initialize(&storage, &schema, false).unwrap();

    // Two threads each add a DIFFERENT field. Their additive
    // deltas don't overlap on the new c:E:* rows, but both rewrite
    // c:D: and bump c:N:E, which forces write-set intersection and
    // triggers the internal retry path.
    let s1 = std::sync::Arc::clone(&storage);
    let s2 = std::sync::Arc::clone(&storage);
    let h1 = std::thread::spawn(move || {
        let extended = schema_with(vec![
            (
                "User",
                vec![
                    scalar("name", ScalarType::String),
                    scalar_indexed("birth_year", ScalarType::I64),
                    scalar("alpha", ScalarType::I64),
                    relation("ratings", "Rating", true),
                ],
            ),
            (
                "Movie",
                vec![
                    scalar("title", ScalarType::String),
                    scalar("year", ScalarType::I64),
                    relation("ratings", "Rating", true),
                    relation("director", "Director", false),
                ],
            ),
            ("Director", vec![scalar("name", ScalarType::String)]),
            (
                "Rating",
                vec![
                    scalar("stars", ScalarType::I64),
                    relation("user", "User", false),
                    relation("movie", "Movie", false),
                ],
            ),
        ]);
        load_or_initialize(&s1, &extended, false)
    });
    let h2 = std::thread::spawn(move || {
        let extended = schema_with(vec![
            (
                "User",
                vec![
                    scalar("name", ScalarType::String),
                    scalar_indexed("birth_year", ScalarType::I64),
                    scalar("beta", ScalarType::I64),
                    relation("ratings", "Rating", true),
                ],
            ),
            (
                "Movie",
                vec![
                    scalar("title", ScalarType::String),
                    scalar("year", ScalarType::I64),
                    relation("ratings", "Rating", true),
                    relation("director", "Director", false),
                ],
            ),
            ("Director", vec![scalar("name", ScalarType::String)]),
            (
                "Rating",
                vec![
                    scalar("stars", ScalarType::I64),
                    relation("user", "User", false),
                    relation("movie", "Movie", false),
                ],
            ),
        ]);
        load_or_initialize(&s2, &extended, false)
    });

    // One or both may succeed; the loser may exhaust retries or
    // succeed after retry. Either way, the final catalog must
    // have no duplicate IDs and counters must be self-consistent.
    let _ = (h1.join().unwrap(), h2.join().unwrap());

    // Reopen with the union schema and validate.
    let union = schema_with(vec![
        (
            "User",
            vec![
                scalar("name", ScalarType::String),
                scalar_indexed("birth_year", ScalarType::I64),
                scalar("alpha", ScalarType::I64),
                scalar("beta", ScalarType::I64),
                relation("ratings", "Rating", true),
            ],
        ),
        (
            "Movie",
            vec![
                scalar("title", ScalarType::String),
                scalar("year", ScalarType::I64),
                relation("ratings", "Rating", true),
                relation("director", "Director", false),
            ],
        ),
        ("Director", vec![scalar("name", ScalarType::String)]),
        (
            "Rating",
            vec![
                scalar("stars", ScalarType::I64),
                relation("user", "User", false),
                relation("movie", "Movie", false),
            ],
        ),
    ]);
    let cat = load_or_initialize(&storage, &union, false).unwrap();

    // No duplicate type / field / rel IDs.
    let type_ids: std::collections::HashSet<u64> = cat.type_ids.values().copied().collect();
    assert_eq!(type_ids.len(), cat.type_ids.len());
    let field_ids: std::collections::HashSet<u64> = cat.field_ids.values().copied().collect();
    assert_eq!(field_ids.len(), cat.field_ids.len());
    let rel_ids: std::collections::HashSet<u64> = cat.rel_ids.values().copied().collect();
    assert_eq!(rel_ids.len(), cat.rel_ids.len());
}

// -----------------------------------------------------------------
// 9.7 Format / decoder safety
// -----------------------------------------------------------------

#[test]
fn unknown_format_version_refused() {
    let dir = TempDir::new().unwrap();
    let storage = open_lsm(&dir);
    let schema = schema_with(vec![("X", vec![])]);
    let _ = load_or_initialize(&storage, &schema, false).unwrap();

    // Overwrite c:F: with a future version. We don't go through
    // backfill again — we open afresh.
    let mut txn = storage.begin_txn();
    storage
        .put(
            &mut txn,
            &KeyBuilder::catalog_format(),
            Bytes::copy_from_slice(&99u64.to_be_bytes()),
        )
        .unwrap();
    storage.commit(&mut txn).unwrap();

    let err = load_or_initialize(&storage, &schema, false).unwrap_err();
    assert!(matches!(
        err,
        EngineError::Catalog(CatalogError::UnsupportedFormat { got: 99, .. })
    ));
}

// -----------------------------------------------------------------
// 9.8 Digest fast-path (instrumented via a smoke test rather than
//     an explicit counter — the fast path is taken iff reconcile
//     would otherwise allocate; the absence of new entries proves
//     no work happened)
// -----------------------------------------------------------------

#[test]
fn reopen_unchanged_schema_does_not_change_catalog_state() {
    let dir = TempDir::new().unwrap();
    let storage = open_lsm(&dir);
    let schema = bench_like_schema();
    let _ = load_or_initialize(&storage, &schema, false).unwrap();
    let snap1 = storage.txn_manager().current_version();
    let _ = load_or_initialize(&storage, &schema, false).unwrap();
    let snap2 = storage.txn_manager().current_version();
    // No additional commit happened on the no-op reopen.
    assert_eq!(snap1, snap2);
}

#[test]
fn digest_mismatch_triggers_reconcile_and_self_corrects_digest() {
    let dir = TempDir::new().unwrap();
    let storage = open_lsm(&dir);
    let schema = schema_with(vec![("X", vec![scalar("a", ScalarType::I64)])]);
    let _ = load_or_initialize(&storage, &schema, false).unwrap();

    // Corrupt the digest in place.
    let mut txn = storage.begin_txn();
    storage
        .put(
            &mut txn,
            &KeyBuilder::catalog_digest(),
            Bytes::copy_from_slice(&[0u8; 32]),
        )
        .unwrap();
    storage.commit(&mut txn).unwrap();

    // Reopen with the same schema — reconcile runs (digest
    // mismatched) but no drops or kind changes; it succeeds and
    // rewrites the digest to the correct value.
    let _ = load_or_initialize(&storage, &schema, false).unwrap();

    let snap = storage.read_snapshot();
    let stored = storage
        .get_at(&snap, &KeyBuilder::catalog_digest())
        .unwrap()
        .unwrap();
    assert_eq!(stored.as_ref(), &compute_schema_digest(&schema)[..]);

    // And the next open after that takes the fast path.
    let snap_before = storage.txn_manager().current_version();
    let _ = load_or_initialize(&storage, &schema, false).unwrap();
    let snap_after = storage.txn_manager().current_version();
    assert_eq!(snap_before, snap_after);
}

// -----------------------------------------------------------------
// 9.9 Crash safety / partial catalog recovery
// -----------------------------------------------------------------

#[test]
fn partial_catalog_recovers_via_clear_and_rebackfill() {
    let dir = TempDir::new().unwrap();
    let storage = open_lsm(&dir);
    // Inject a torn write: only c:F: present, no c:I:.
    let mut txn = storage.begin_txn();
    storage
        .put(
            &mut txn,
            &KeyBuilder::catalog_format(),
            encode_format_version(CATALOG_FORMAT_V1),
        )
        .unwrap();
    // Also write a stray catalog type row so the recovery has to
    // actually delete something.
    storage
        .put(
            &mut txn,
            &KeyBuilder::catalog_type("Garbage"),
            encode_id_entry(&IdEntry::fresh(99, kind_byte::UNSET, 0)),
        )
        .unwrap();
    storage.commit(&mut txn).unwrap();

    let schema = schema_with(vec![("User", vec![scalar("name", ScalarType::String)])]);
    let cat = load_or_initialize(&storage, &schema, false).unwrap();
    assert!(cat.type_ids.contains_key("User"));
    assert!(!cat.type_ids.contains_key("Garbage"));
}

// -----------------------------------------------------------------
// Adversary fixes — counter self-heal + duplicate ID detection
// -----------------------------------------------------------------

#[test]
fn load_existing_self_heals_stale_counter() {
    let dir = TempDir::new().unwrap();
    let storage = open_lsm(&dir);
    let schema = schema_with(vec![(
        "User",
        vec![
            scalar("name", ScalarType::String),
            scalar("age", ScalarType::I64),
        ],
    )]);
    let _ = load_or_initialize(&storage, &schema, false).unwrap();

    // Roll back c:N:E by hand — simulates a torn tail that
    // dropped the counter-bump record. Self-heal must clamp to
    // max(allocated)+1 on next open.
    let mut txn = storage.begin_txn();
    storage
        .put(
            &mut txn,
            &KeyBuilder::catalog_next_field(),
            encode_counter(0),
        )
        .unwrap();
    storage.commit(&mut txn).unwrap();

    let cat = load_or_initialize(&storage, &schema, false).unwrap();
    let max_field = *cat.field_ids.values().max().unwrap();
    assert!(
        cat.next_field > max_field,
        "next_field {} must exceed max {}",
        cat.next_field,
        max_field
    );
}

#[test]
fn duplicate_type_id_detected_on_load() {
    let dir = TempDir::new().unwrap();
    let storage = open_lsm(&dir);
    // Write a self-consistent catalog header but two type rows
    // sharing the same ID — only reachable via external tampering.
    let now = 0;
    let mut txn = storage.begin_txn();
    storage
        .put(
            &mut txn,
            &KeyBuilder::catalog_format(),
            encode_format_version(CATALOG_FORMAT_V1),
        )
        .unwrap();
    storage
        .put(
            &mut txn,
            &KeyBuilder::catalog_initialized(),
            encode_marker(now),
        )
        .unwrap();
    storage
        .put(
            &mut txn,
            &KeyBuilder::catalog_digest(),
            Bytes::copy_from_slice(&[0u8; 32]),
        )
        .unwrap();
    storage
        .put(
            &mut txn,
            &KeyBuilder::catalog_next_type(),
            encode_counter(5),
        )
        .unwrap();
    storage
        .put(
            &mut txn,
            &KeyBuilder::catalog_next_field(),
            encode_counter(1),
        )
        .unwrap();
    storage
        .put(&mut txn, &KeyBuilder::catalog_next_rel(), encode_counter(1))
        .unwrap();
    storage
        .put(
            &mut txn,
            &KeyBuilder::catalog_type("Alpha"),
            encode_id_entry(&IdEntry::backfilled(1, kind_byte::UNSET, now)),
        )
        .unwrap();
    storage
        .put(
            &mut txn,
            &KeyBuilder::catalog_type("Beta"),
            encode_id_entry(&IdEntry::backfilled(1, kind_byte::UNSET, now)),
        )
        .unwrap();
    storage.commit(&mut txn).unwrap();

    let schema = schema_with(vec![("Alpha", vec![]), ("Beta", vec![])]);
    let err = load_or_initialize(&storage, &schema, false).unwrap_err();
    assert!(matches!(
        err,
        EngineError::Catalog(CatalogError::DuplicateId {
            kind: "type",
            id: 1,
            ..
        })
    ));
}

// -----------------------------------------------------------------
// Identifier safety
// -----------------------------------------------------------------

#[test]
fn reserved_byte_in_type_name_refused() {
    let dir = TempDir::new().unwrap();
    let storage = open_lsm(&dir);
    let schema = schema_with(vec![("Bad:Name", vec![])]);
    let err = load_or_initialize(&storage, &schema, false).unwrap_err();
    assert!(matches!(
        err,
        EngineError::Catalog(CatalogError::ReservedByteInIdentifier { .. })
    ));
}
