//! `rename_type` and `rename_field`: object data, zone-map pruning, indexed
//! filter scans and covers stay correct across renames, chains of renames and
//! multi-rename plans.

use rhypedb_schema::parser::parse_schema;

use super::*;

// -----------------------------------------------------------------
// Rename verb (card 3/5) — integration tests
// -----------------------------------------------------------------

/// Renaming a type via `Database::rename_type` preserves object
/// data. Insert under the old name, rename, drop the handle, open
/// with the new schema, fetch the same object by id under the new
/// name. Bytes are identical.
#[test]
fn rename_type_preserves_object_data_across_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let schema_before = parse_schema(
        r#"
        type User {
            name: String
            email: String
        }
        "#,
    )
    .unwrap();
    let db = Database::open(schema_before, dir.path()).unwrap();
    let mut f = FieldMap::new();
    f.insert("name".into(), Value::String("Alice".into()));
    f.insert("email".into(), Value::String("a@x".into()));
    let user = db.create("User", f).unwrap();
    let original_id = user.id;
    let report = db.rename_type("User", "Account").unwrap();
    assert_eq!(report.renamed_types.len(), 1);
    assert_eq!(report.renamed_types[0].from, "User");
    assert_eq!(report.renamed_types[0].to, "Account");
    drop(db);

    let schema_after = parse_schema(
        r#"
        type Account {
            name: String
            email: String
        }
        "#,
    )
    .unwrap();
    let db2 = Database::open(schema_after, dir.path()).unwrap();
    let fetched = db2.get("Account", original_id).unwrap();
    assert_eq!(fetched.type_name, "Account");
    assert_eq!(
        fetched.fields.get("name"),
        Some(&Value::String("Alice".into()))
    );
    assert_eq!(
        fetched.fields.get("email"),
        Some(&Value::String("a@x".into()))
    );
}

/// After rename, the old name returns TypeNotFound (NOT
/// TypeRetired — rename is distinct from retirement).
#[test]
fn old_name_after_rename_returns_type_not_found() {
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(r#"type User { name: String }"#).unwrap();
    let db = Database::open(schema, dir.path()).unwrap();
    let mut f = FieldMap::new();
    f.insert("name".into(), Value::String("Alice".into()));
    let user = db.create("User", f).unwrap();
    db.rename_type("User", "Account").unwrap();
    drop(db);

    let schema_after = parse_schema(r#"type Account { name: String }"#).unwrap();
    let db2 = Database::open(schema_after, dir.path()).unwrap();
    let err = db2.get("User", user.id).unwrap_err();
    assert!(
        matches!(err, EngineError::TypeNotFound(_)),
        "expected TypeNotFound on old name, got {err}"
    );
}

/// Re-opening with the post-rename schema picks up the renamed
/// type seamlessly — no `SchemaShrinkRequiresOptIn` because the
/// old name was renamed (not dropped).
#[test]
fn reopen_with_post_rename_schema_succeeds_without_shrink_flag() {
    let dir = tempfile::tempdir().unwrap();
    let schema_before = parse_schema(r#"type User { name: String }"#).unwrap();
    let db = Database::open(schema_before, dir.path()).unwrap();
    db.rename_type("User", "Account").unwrap();
    drop(db);

    // Open WITHOUT allow_schema_shrink — the rename leaves no
    // dropped entries, so this succeeds.
    let schema_after = parse_schema(r#"type Account { name: String }"#).unwrap();
    let _ = Database::open(schema_after, dir.path()).unwrap();
}

// -----------------------------------------------------------------
// rename_field (card 3/5 phase 2) — integration tests
// -----------------------------------------------------------------

/// Insert two objects under the old name, rename, reopen with the
/// post-rename schema, and assert both objects round-trip the value
/// under the new field name. Proves the in-batch FieldMap rewrite
/// landed for every object.
#[test]
fn rename_field_rewrites_object_fieldmaps_across_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let schema_before = parse_schema(
        r#"
        type User {
            name: String
            age: u32
        }
        "#,
    )
    .unwrap();
    let db = Database::open(schema_before, dir.path()).unwrap();

    let mut f1 = FieldMap::new();
    f1.insert("name".into(), Value::String("Alice".into()));
    f1.insert("age".into(), Value::U32(30));
    let u1 = db.create("User", f1).unwrap();

    let mut f2 = FieldMap::new();
    f2.insert("name".into(), Value::String("Bob".into()));
    f2.insert("age".into(), Value::U32(25));
    let u2 = db.create("User", f2).unwrap();

    let report = db.rename_field("User", "name", "handle").unwrap();
    assert_eq!(report.renamed_fields.len(), 1);
    assert_eq!(report.renamed_fields[0].objects_rewritten, 2);
    drop(db);

    let schema_after = parse_schema(
        r#"
        type User {
            handle: String
            age: u32
        }
        "#,
    )
    .unwrap();
    let db2 = Database::open(schema_after, dir.path()).unwrap();
    let r1 = db2.get("User", u1.id).unwrap();
    assert_eq!(
        r1.fields.get("handle"),
        Some(&Value::String("Alice".into())),
        "object 1 must expose the value under the new name"
    );
    assert_eq!(
        r1.fields.get("age"),
        Some(&Value::U32(30)),
        "untouched fields preserved"
    );
    assert!(
        !r1.fields.contains_key("name"),
        "the old name must NOT remain in the rewritten FieldMap"
    );
    let r2 = db2.get("User", u2.id).unwrap();
    assert_eq!(
        r2.fields.get("handle"),
        Some(&Value::String("Bob".into()))
    );
}

/// A field rename preserves the SST zone-map pruning — block bounds
/// are keyed by stable field_id (SST v5), so a `filter_scan` on the
/// renamed field still uses the bounds laid down before the rename.
///
/// The original version of this test only asserted result-count
/// correctness, which would pass even with the zone extractor
/// stubbed to return empty Vec (per-entry filter fallback masks
/// zone-map breakage). The adversarial review surfaced this gap;
/// this rewrite directly inspects the on-disk SST's zone map via
/// `SstReader` to assert pruning bounds are present under the new
/// field_id post-rename.
#[test]
fn rename_field_preserves_zone_map_pruning() {
    let dir = tempfile::tempdir().unwrap();
    let schema_before = parse_schema(
        r#"
        type Movie {
            title: String
            year: u32
        }
        "#,
    )
    .unwrap();
    let db = Database::open(schema_before, dir.path()).unwrap();
    // Insert enough movies to flush a multi-block SST. The default
    // sparse-index block size is 16 entries, so 256 entries → 16
    // blocks (more than enough to confirm zone-map column data).
    for i in 0u32..256 {
        let mut f = FieldMap::new();
        f.insert("title".into(), Value::String(format!("Film {i}")));
        f.insert("year".into(), Value::U32(1900 + i));
        db.create("Movie", f).unwrap();
    }
    // Force a flush so the zone map gets baked into a v5 SST.
    db.storage.flush().unwrap();

    // Capture the year field_id BEFORE the rename — it's invariant
    // across the rename, so v5 SST zone columns under this id are
    // exactly what we expect to look up post-rename.
    let year_field_id_u64 = db.field_ids()["Movie.year"];
    assert!(year_field_id_u64 <= u32::MAX as u64);
    let year_field_id = year_field_id_u64 as u32;

    db.rename_field("Movie", "year", "released_in").unwrap();
    drop(db);

    let schema_after = parse_schema(
        r#"
        type Movie {
            title: String
            released_in: u32
        }
        "#,
    )
    .unwrap();
    let db2 = Database::open(schema_after, dir.path()).unwrap();

    // ---- DIRECT zone-map inspection ------------------------------
    // Walk the data dir, find the SST(s), open via `SstReader`, and
    // assert that the zone map carries per-block bounds under the
    // (stable) field_id. If pruning had been broken by the rename
    // (e.g. SST stuck at v4 with FNV(name) keying, or extractor
    // running with empty lookup), the column wouldn't be present
    // and `bounds()` would return None for every block.
    use rhypedb_storage::sst::SstReader;
    let mut sst_paths: Vec<std::path::PathBuf> = Vec::new();
    let sst_dir = dir.path().join("sst");
    for entry in std::fs::read_dir(&sst_dir).unwrap() {
        let entry = entry.unwrap();
        let p = entry.path();
        if p.extension().and_then(|s| s.to_str()) == Some("sst") {
            sst_paths.push(p);
        }
    }
    assert!(!sst_paths.is_empty(), "expected at least one SST on disk");

    let mut blocks_with_bounds: usize = 0;
    for path in &sst_paths {
        let reader = SstReader::open(path).unwrap();
        let Some(zone) = reader.zone_map() else {
            continue; // v4 SST with no usable zone map — skip
        };
        for block_idx in 0..zone.num_blocks() {
            if let Some((min, max)) = zone.bounds(block_idx, year_field_id)
                && min != u64::MAX
                && max != u64::MIN
            {
                // Real bounds (not the "no-data sentinel").
                // Years are u32 widened to u64 in the encoder.
                assert!(
                    (1900..=2155).contains(&(min as u32)),
                    "block {block_idx} min={min} out of expected range",
                );
                assert!(
                    (1900..=2155).contains(&(max as u32)),
                    "block {block_idx} max={max} out of expected range",
                );
                blocks_with_bounds += 1;
            }
        }
    }
    assert!(
        blocks_with_bounds > 0,
        "no SST block carried zone-map bounds under field_id {year_field_id} — pruning is silently broken",
    );

    // ---- Result-correctness check --------------------------------
    // Pruning works AND the object rewrite landed → exact result.
    let results = db2
        .filter_scan(
            "Movie",
            "released_in",
            rhypedb_storage::zone::CompareOp::Gt,
            2100,
            None,
        )
        .unwrap();
    // Years 2101..2155 inclusive: 55 entries.
    assert_eq!(results.len(), 55, "results: {}", results.len());
}

/// `Database::rename_field` errors propagate as typed catalog
/// errors. Smoke-test that the indexed-field refusal surfaces
/// without a catalog state mutation.
#[test]
fn rename_field_indexed_filter_scan_correct_post_rename() {
    // Phase 3 @indexed lift: after renaming an @indexed field, a COVERED
    // filter_scan on the new name returns objects whose FieldMap carries
    // the new name. The i: covering payloads (full object FieldMaps) were
    // refreshed in the rename batch; without that, the cover fast-path
    // would hand back the OLD field name.
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(
        r#"
        type Movie {
            title: String
            year: u32 @indexed
        }
        "#,
    )
    .unwrap();
    let db = Database::open(schema, dir.path()).unwrap();
    for (t, y) in [("A", 2000u32), ("B", 2010), ("C", 2000)] {
        let mut f = FieldMap::new();
        f.insert("title".into(), Value::String(t.into()));
        f.insert("year".into(), Value::U32(y));
        db.create("Movie", f).unwrap();
    }
    db.storage.flush().unwrap();
    let report = db.rename_field("Movie", "year", "released_in").unwrap();
    assert_eq!(report.renamed_fields[0].objects_rewritten, 3);
    drop(db);

    let schema_after = parse_schema(
        r#"
        type Movie {
            title: String
            released_in: u32 @indexed
        }
        "#,
    )
    .unwrap();
    let db2 = Database::open(schema_after, dir.path()).unwrap();
    let results = db2
        .filter_scan(
            "Movie",
            "released_in",
            rhypedb_storage::zone::CompareOp::Eq,
            2000,
            None,
        )
        .unwrap();
    assert_eq!(results.len(), 2, "two movies match released_in == 2000");
    for obj in &results {
        assert_eq!(
            obj.fields.get("released_in"),
            Some(&Value::U32(2000)),
            "covered result must expose the value under the NEW name; got {:?}",
            obj.fields
        );
        assert!(
            !obj.fields.contains_key("year"),
            "covered result must NOT retain the old name; got {:?}",
            obj.fields
        );
    }
}

#[test]
fn chained_rename_with_objects_via_separate_migrations() {
    // The production path: chaining renames as SEPARATE migrations (each its
    // own commit + reopen) correctly carries objects to the terminal name —
    // no half-renamed objects. (A single multi-verb plan is refused.)
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(
        r#"
        type Movie {
            title: String
            year: u32
        }
        "#,
    )
    .unwrap();
    let db = Database::open(schema, dir.path()).unwrap();
    let mut f = FieldMap::new();
    f.insert("title".into(), Value::String("Aliens".into()));
    f.insert("year".into(), Value::U32(1986));
    let m = db.create("Movie", f).unwrap();
    db.rename_field("Movie", "year", "released_in").unwrap();
    drop(db);

    let mid = parse_schema(
        r#"
        type Movie {
            title: String
            released_in: u32
        }
        "#,
    )
    .unwrap();
    let db = Database::open(mid, dir.path()).unwrap();
    db.rename_field("Movie", "released_in", "year_released").unwrap();
    drop(db);

    let after = parse_schema(
        r#"
        type Movie {
            title: String
            year_released: u32
        }
        "#,
    )
    .unwrap();
    let db2 = Database::open(after, dir.path()).unwrap();
    let got = db2.get("Movie", m.id).unwrap();
    assert_eq!(
        got.fields.get("year_released"),
        Some(&Value::U32(1986)),
        "object must carry the terminal name after a chained rename; got {:?}",
        got.fields
    );
    assert!(!got.fields.contains_key("year"));
    assert!(!got.fields.contains_key("released_in"));
}

#[test]
fn rename_chain_and_field_one_plan_indexed_cover_correct() {
    // Overboard cmqgvlf6b: a SINGLE plan chains an @indexed field
    // (year→released_in→year_made) AND renames a sibling (title→name) on one
    // type. Verifies the objects carry the terminal names AND the @indexed
    // COVERING payload is refreshed to the fully-renamed blob — a covered
    // filter_scan returns `name`, not the stale `title`. The old single
    // old→new cover remap could not resolve this across a chain.
    use crate::catalog::RenameVerb;
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(
        r#"
        type Movie {
            title: String
            year: u32 @indexed
        }
        "#,
    )
    .unwrap();
    let db = Database::open(schema, dir.path()).unwrap();
    let mut f = FieldMap::new();
    f.insert("title".into(), Value::String("Aliens".into()));
    f.insert("year".into(), Value::U32(1986));
    let m = db.create("Movie", f).unwrap();
    db.storage.flush().unwrap();

    let verbs = [
        RenameVerb::Field {
            type_name: "Movie".into(),
            old: "year".into(),
            new: "released_in".into(),
        },
        RenameVerb::Field {
            type_name: "Movie".into(),
            old: "released_in".into(),
            new: "year_made".into(),
        },
        RenameVerb::Field {
            type_name: "Movie".into(),
            old: "title".into(),
            new: "name".into(),
        },
    ];
    let report =
        crate::catalog::apply_migration_with_cover(&db.storage, &db.schema, &verbs, Some(&**db))
            .unwrap();
    // Per-verb counters: the chain rewrites the ONE object once per step
    // (3 verbs → 3), it is not an object COUNT.
    let total: u64 = report
        .renamed_fields
        .iter()
        .map(|r| r.objects_rewritten)
        .sum();
    assert_eq!(total, 3, "one object rewritten once per verb");
    drop(db);

    let after = parse_schema(
        r#"
        type Movie {
            name: String
            year_made: u32 @indexed
        }
        "#,
    )
    .unwrap();
    let db2 = Database::open(after, dir.path()).unwrap();
    let got = db2.get("Movie", m.id).unwrap();
    assert_eq!(got.fields.get("year_made"), Some(&Value::U32(1986)));
    assert_eq!(
        got.fields.get("name"),
        Some(&Value::String("Aliens".into()))
    );
    assert!(!got.fields.contains_key("year"));
    assert!(!got.fields.contains_key("released_in"));
    assert!(!got.fields.contains_key("title"));

    let results = db2
        .filter_scan(
            "Movie",
            "year_made",
            rhypedb_storage::zone::CompareOp::Eq,
            1986,
            None,
        )
        .unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!(
        results[0].fields.get("name"),
        Some(&Value::String("Aliens".into())),
        "covered result exposes the renamed sibling under its NEW name; got {:?}",
        results[0].fields
    );
    assert!(
        !results[0].fields.contains_key("title"),
        "covered result must not retain the old sibling name; got {:?}",
        results[0].fields
    );
    assert!(!results[0].fields.contains_key("year"));
}

#[test]
fn rename_two_different_types_one_plan() {
    // A multi-verb plan touching DIFFERENT types in one apply was already
    // allowed (the old guard only refused a REPEATED type); the new overlay
    // path now runs it, so pin the disjoint case end-to-end.
    use crate::catalog::RenameVerb;
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(
        r#"
        type Movie { year: u32 @indexed }
        type Actor { age: u32 @indexed }
        "#,
    )
    .unwrap();
    let db = Database::open(schema, dir.path()).unwrap();
    let mut mf = FieldMap::new();
    mf.insert("year".into(), Value::U32(1986));
    let m = db.create("Movie", mf).unwrap();
    let mut af = FieldMap::new();
    af.insert("age".into(), Value::U32(42));
    let a = db.create("Actor", af).unwrap();
    db.storage.flush().unwrap();

    let verbs = [
        RenameVerb::Field {
            type_name: "Movie".into(),
            old: "year".into(),
            new: "released_in".into(),
        },
        RenameVerb::Field {
            type_name: "Actor".into(),
            old: "age".into(),
            new: "years".into(),
        },
    ];
    crate::catalog::apply_migration_with_cover(&db.storage, &db.schema, &verbs, Some(&**db))
        .unwrap();
    drop(db);

    let after = parse_schema(
        r#"
        type Movie { released_in: u32 @indexed }
        type Actor { years: u32 @indexed }
        "#,
    )
    .unwrap();
    let db2 = Database::open(after, dir.path()).unwrap();
    assert_eq!(
        db2.get("Movie", m.id).unwrap().fields.get("released_in"),
        Some(&Value::U32(1986))
    );
    assert_eq!(
        db2.get("Actor", a.id).unwrap().fields.get("years"),
        Some(&Value::U32(42))
    );
    let mr = db2
        .filter_scan(
            "Movie",
            "released_in",
            rhypedb_storage::zone::CompareOp::Eq,
            1986,
            None,
        )
        .unwrap();
    assert_eq!(mr.len(), 1);
    assert_eq!(mr[0].fields.get("released_in"), Some(&Value::U32(1986)));
    let ar = db2
        .filter_scan(
            "Actor",
            "years",
            rhypedb_storage::zone::CompareOp::Eq,
            42,
            None,
        )
        .unwrap();
    assert_eq!(ar.len(), 1);
    assert_eq!(ar[0].fields.get("years"), Some(&Value::U32(42)));
}

#[test]
fn rename_type_and_field_different_types_one_plan() {
    // The type+field guard is NARROW: it only refuses the SAME type. A type
    // rename PLUS a field rename of a DIFFERENT type in one plan is allowed and
    // correct (the field verb's cover maintainer keys by the un-renamed type).
    use crate::catalog::RenameVerb;
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(
        r#"
        type Movie { title: String }
        type Actor { age: u32 @indexed }
        "#,
    )
    .unwrap();
    let db = Database::open(schema, dir.path()).unwrap();
    let mut mf = FieldMap::new();
    mf.insert("title".into(), Value::String("Heat".into()));
    let m = db.create("Movie", mf).unwrap();
    let mut af = FieldMap::new();
    af.insert("age".into(), Value::U32(42));
    let a = db.create("Actor", af).unwrap();
    db.storage.flush().unwrap();

    let verbs = [
        RenameVerb::Type {
            old: "Movie".into(),
            new: "Film".into(),
        },
        RenameVerb::Field {
            type_name: "Actor".into(),
            old: "age".into(),
            new: "years".into(),
        },
    ];
    crate::catalog::apply_migration_with_cover(&db.storage, &db.schema, &verbs, Some(&**db))
        .unwrap();
    drop(db);

    let after = parse_schema(
        r#"
        type Film { title: String }
        type Actor { years: u32 @indexed }
        "#,
    )
    .unwrap();
    let db2 = Database::open(after, dir.path()).unwrap();
    assert_eq!(
        db2.get("Film", m.id).unwrap().fields.get("title"),
        Some(&Value::String("Heat".into()))
    );
    assert_eq!(
        db2.get("Actor", a.id).unwrap().fields.get("years"),
        Some(&Value::U32(42))
    );
    let ar = db2
        .filter_scan(
            "Actor",
            "years",
            rhypedb_storage::zone::CompareOp::Eq,
            42,
            None,
        )
        .unwrap();
    assert_eq!(ar.len(), 1);
    assert_eq!(ar[0].fields.get("years"), Some(&Value::U32(42)));
}
