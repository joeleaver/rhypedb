//! `change_field_type` (offline field-type changes and their refusals), the
//! converter registry, and the declarative `run_migrations` log.

use rhypedb_schema::parser::parse_schema;

use super::test_support::{persist_running_plan, quiesce_cascade_db, widen_i64_to_f64};
use super::*;

// -----------------------------------------------------------------
// change_field_type (card 4/5) — integration tests
// -----------------------------------------------------------------

/// Convert i64 age values to f64. All existing rows are re-encoded
/// in one atomic batch; reopening with the new schema reads them
/// back as floats.
#[test]
fn change_field_type_int_to_float_round_trip() {
    use rhypedb_schema::{FieldType, ScalarType};
    let dir = tempfile::tempdir().unwrap();
    let schema_before =
        parse_schema(r#"type User { name: String  score: i64 }"#).unwrap();
    let db = Database::open(schema_before, dir.path()).unwrap();
    let scores = [5i64, 10, 15, 20];
    let mut ids = Vec::new();
    for s in scores {
        let mut f = FieldMap::new();
        f.insert("name".into(), Value::String(format!("u{s}")));
        f.insert("score".into(), Value::I64(s));
        ids.push(db.create("User", f).unwrap().id);
    }
    let report = db
        .change_field_type(
            "User",
            "score",
            FieldType::Scalar(ScalarType::F64),
            |_oid, v| {
                let i = match v {
                    Value::I64(i) => *i,
                    other => {
                        return Err(EngineError::Catalog(
                            crate::CatalogError::FieldTypeChangeConverterFailed {
                                qualified: "User.score".into(),
                                object_id: 0,
                                reason: format!("expected I64, got {}", other.type_name()),
                            },
                        ));
                    }
                };
                Ok(Value::F64(i as f64))
            },
        )
        .unwrap();
    assert_eq!(report.field_type_changes.len(), 1);
    assert_eq!(report.field_type_changes[0].objects_converted, 4);
    assert_eq!(report.catalog_format_after, 4); // CATALOG_FORMAT_V4
    drop(db);

    // Reopen with the post-change schema.
    let schema_after =
        parse_schema(r#"type User { name: String  score: f64 }"#).unwrap();
    let db2 = Database::open(schema_after, dir.path()).unwrap();
    for (id, expected) in ids.iter().zip(scores.iter()) {
        let obj = db2.get("User", *id).unwrap();
        match obj.fields.get("score") {
            Some(Value::F64(f)) => assert_eq!(*f, *expected as f64),
            other => panic!("expected F64, got {other:?}"),
        }
    }
}

/// Trying to change the type of an @indexed field is refused.
/// Index rebuild is deferred to a follow-on card.
#[test]
fn change_field_type_on_indexed_field_refused() {
    use rhypedb_schema::{FieldType, ScalarType};
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(r#"type User { age: i64 @indexed }"#).unwrap();
    let db = Database::open(schema, dir.path()).unwrap();
    let err = db
        .change_field_type(
            "User",
            "age",
            FieldType::Scalar(ScalarType::F64),
            |_, _| Ok(Value::F64(0.0)),
        )
        .unwrap_err();
    assert!(matches!(
        err,
        EngineError::Catalog(crate::CatalogError::FieldTypeChangeDirectiveUnsupported {
            directive: "@indexed",
            ..
        })
    ));
}

/// A `@fulltext` source field is refused like `@indexed` (its postings
/// would be orphaned by a non-String target).
#[test]
fn change_field_type_refuses_fulltext_source() {
    use rhypedb_schema::{FieldType, ScalarType};
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(r#"type Post { body: String @fulltext }"#).unwrap();
    let db = Database::open(schema, dir.path()).unwrap();
    let err = db
        .change_field_type(
            "Post",
            "body",
            FieldType::Scalar(ScalarType::I64),
            |_, _| Ok(Value::I64(0)),
        )
        .unwrap_err();
    assert!(matches!(
        err,
        EngineError::Catalog(crate::CatalogError::FieldTypeChangeDirectiveUnsupported {
            directive: "@fulltext",
            ..
        })
    ));
}

/// Same source and target kind → NoOp refusal.
#[test]
fn change_field_type_same_kind_is_no_op_refused() {
    use rhypedb_schema::{FieldType, ScalarType};
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(r#"type User { age: i64 }"#).unwrap();
    let db = Database::open(schema, dir.path()).unwrap();
    let err = db
        .change_field_type(
            "User",
            "age",
            FieldType::Scalar(ScalarType::I64),
            |_, v| Ok(v.clone()),
        )
        .unwrap_err();
    assert!(matches!(
        err,
        EngineError::Catalog(crate::CatalogError::FieldTypeChangeNoOp { .. })
    ));
}

/// Converter returning the wrong kind is caught.
#[test]
fn change_field_type_converter_wrong_kind_refused() {
    use rhypedb_schema::{FieldType, ScalarType};
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(r#"type User { age: i64 }"#).unwrap();
    let db = Database::open(schema, dir.path()).unwrap();
    let mut f = FieldMap::new();
    f.insert("age".into(), Value::I64(42));
    db.create("User", f).unwrap();
    // Closure returns String even though target is F64.
    let err = db
        .change_field_type(
            "User",
            "age",
            FieldType::Scalar(ScalarType::F64),
            |_, _| Ok(Value::String("nope".into())),
        )
        .unwrap_err();
    assert!(matches!(
        err,
        EngineError::Catalog(
            crate::CatalogError::FieldTypeChangeConverterReturnedWrongKind { .. }
        )
    ));
}

/// Converter returning Err aborts the migration; catalog state is
/// unchanged.
#[test]
fn change_field_type_converter_error_aborts_atomically() {
    use rhypedb_schema::{FieldType, ScalarType};
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(r#"type User { age: i64 }"#).unwrap();
    let db = Database::open(schema.clone(), dir.path()).unwrap();
    let mut f = FieldMap::new();
    f.insert("age".into(), Value::I64(42));
    let user = db.create("User", f).unwrap();
    let err = db
        .change_field_type(
            "User",
            "age",
            FieldType::Scalar(ScalarType::F64),
            |_, _| {
                Err(EngineError::Catalog(
                    crate::CatalogError::FieldTypeChangeConverterFailed {
                        qualified: "User.age".into(),
                        object_id: 0,
                        reason: "user said no".into(),
                    },
                ))
            },
        )
        .unwrap_err();
    assert!(matches!(
        err,
        EngineError::Catalog(crate::CatalogError::FieldTypeChangeConverterFailed { .. })
    ));
    drop(db);
    // Reopen — object is unchanged.
    let db2 = Database::open(schema, dir.path()).unwrap();
    let obj = db2.get("User", user.id).unwrap();
    assert_eq!(obj.fields.get("age"), Some(&Value::I64(42)));
}

/// Offline regression: a field-type change with zero objects flips the
/// catalog kind, reports `objects_converted == 0`, bumps format to V4,
/// and creates NO migration plan (the offline path is plan-free).
#[test]
fn apply_field_type_change_no_objects_noop_is_unchanged() {
    use rhypedb_schema::{FieldType, ScalarType};
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(
        parse_schema(r#"type User { score: i64 }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    let report = db
        .change_field_type(
            "User",
            "score",
            FieldType::Scalar(ScalarType::F64),
            |_, v| match v {
                Value::I64(i) => Ok(Value::F64(*i as f64)),
                _ => Ok(Value::F64(0.0)),
            },
        )
        .unwrap();
    assert_eq!(report.field_type_changes[0].objects_converted, 0);
    assert_eq!(report.catalog_format_after, 4);
    drop(db);
    let db2 = Database::open(
        parse_schema(r#"type User { score: f64 }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    // Catalog flipped (reopen with f64 succeeds); offline path persists
    // no plan.
    assert!(db2.list_migrations().unwrap().is_empty());
}

// -----------------------------------------------------------------
// Chunked field-type migration (shadow-field card 1/5, increment 3)
// -----------------------------------------------------------------

/// A field-type change must BUMP each converted object's generation so a
/// rev-edge cover embedding the old field value is invalidated (the fusion
/// reader serves a cover iff `cover_v == object_version`; born-at-1 makes
/// every live object generation >= 1, so without a bump `cover_v ==
/// object_version` keeps holding and a covered read serves the STALE source
/// value). Verified for BOTH the offline single-commit path and the
/// chunked migration path. Fails (object_version stays 1) without the
/// bump (the offline path's type-epoch bump, the cutover's per-object one).
#[test]
fn field_type_change_bumps_generation_to_invalidate_covers() {
    use rhypedb_schema::{FieldType, ScalarType};
    // --- offline single-commit path ---
    let dir = tempfile::tempdir().unwrap();
    let off_id = {
        let db = Database::open(
            parse_schema(r#"type User { score: i64 }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        let mut f = FieldMap::new();
        f.insert("score".into(), Value::I64(5));
        let id = db.create("User", f).unwrap().id;
        assert_eq!(db.object_version("User", id), 1, "born-at-1");
        db.change_field_type(
            "User",
            "score",
            FieldType::Scalar(ScalarType::F64),
            |_, v| match v {
                Value::I64(i) => Ok(Value::F64(*i as f64)),
                _ => Ok(Value::F64(0.0)),
            },
        )
        .unwrap();
        id
    };
    let db = Database::open(
        parse_schema(r#"type User { score: f64 }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    assert!(
        db.object_version("User", off_id) > 1,
        "offline change_field_type must bump generation (covers would serve stale source); got {}",
        db.object_version("User", off_id)
    );

    // --- chunked migration path ---
    let dir2 = tempfile::tempdir().unwrap();
    let chunk_id = {
        let db = Database::open(
            parse_schema(r#"type User { score: i64 }"#).unwrap(),
            dir2.path(),
        )
        .unwrap();
        db.register_converter("widen", 1, widen_i64_to_f64("User.score"));
        let mut f = FieldMap::new();
        f.insert("score".into(), Value::I64(7));
        let id = db.create("User", f).unwrap().id;
        let plan_id = db
            .create_field_type_migration(MigrationPlanSpec {
                type_name: "User".into(),
                field_name: "score".into(),
                target_field_type: FieldType::Scalar(ScalarType::F64),
                converter_name: "widen".into(),
                converter_version: 1,
                chunk_size: 4, ..Default::default()
            })
            .unwrap();
        db.wait_for_migration(plan_id).unwrap();
        id
    };
    let db2 = Database::open(
        parse_schema(r#"type User { score: f64 }"#).unwrap(),
        dir2.path(),
    )
    .unwrap();
    assert!(
        db2.object_version("User", chunk_id) > 1,
        "chunked migration must bump generation; got {}",
        db2.object_version("User", chunk_id)
    );
}

/// A migration on User.age must block a field-type change on User.score
/// (a DIFFERENT field of the SAME type) — the worker rewrites the whole
/// object blob, so concurrent plans on one type clobber each other
/// (BUG-3, type-scoped interlock).
#[test]
fn change_field_type_refused_on_sibling_field_during_migration() {
    use rhypedb_schema::{FieldType, ScalarType};
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(
        parse_schema(r#"type User { age: i64  score: i64 }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    let mut f = FieldMap::new();
    f.insert("age".into(), Value::I64(1));
    f.insert("score".into(), Value::I64(2));
    db.create("User", f).unwrap();
    db.register_converter("widen", 1, widen_i64_to_f64("User"));
    // Unsettled plan on User.age.
    persist_running_plan(&db, "User", "age");

    // Offline change on the sibling field is refused.
    let err = db
        .change_field_type(
            "User",
            "score",
            FieldType::Scalar(ScalarType::F64),
            |_, v| match v {
                Value::I64(i) => Ok(Value::F64(*i as f64)),
                _ => Ok(Value::F64(0.0)),
            },
        )
        .unwrap_err();
    assert!(matches!(
        err,
        EngineError::Catalog(crate::CatalogError::MigrationFieldHasActivePlan { .. })
    ));

    // A chunked migration on the sibling field is also refused.
    let err = db
        .create_field_type_migration(MigrationPlanSpec {
            type_name: "User".into(),
            field_name: "score".into(),
            target_field_type: FieldType::Scalar(ScalarType::F64),
            converter_name: "widen".into(),
            converter_version: 1,
            chunk_size: 4, ..Default::default()
        })
        .unwrap_err();
    assert!(matches!(
        err,
        EngineError::Catalog(crate::CatalogError::MigrationFieldHasActivePlan { .. })
    ));
}

// -----------------------------------------------------------------
// Migration log (card 5/5)
// -----------------------------------------------------------------

/// Running a list of named migrations applies them in order, records
/// each in the log, and bumps the catalog's migration version.
#[test]
fn run_migrations_applies_and_records() {
    use crate::catalog::Migration;
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(r#"type User { name: String }"#).unwrap();
    let db = Database::open(schema, dir.path()).unwrap();
    let report = db
        .run_migrations(vec![
            Migration::new("001_rename_user_to_account", |m| {
                m.rename_type("User", "Account")
            }),
        ])
        .unwrap();
    assert_eq!(report.version_before, 0);
    assert_eq!(report.version_after, 1);
    assert_eq!(report.applied.len(), 1);
    assert_eq!(report.applied[0].ordinal, 0);
    assert_eq!(report.applied[0].name, "001_rename_user_to_account");
}

/// Re-running the same list is a no-op — already-applied
/// migrations are skipped.
#[test]
fn run_migrations_is_idempotent_across_reopens() {
    use crate::catalog::Migration;
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(r#"type User { name: String }"#).unwrap();
    let db = Database::open(schema.clone(), dir.path()).unwrap();
    let _ = db
        .run_migrations(vec![Migration::new("001", |m| {
            m.rename_type("User", "Account")
        })])
        .unwrap();
    drop(db);

    // Reopen with the post-rename schema and re-run the same
    // migration list. Nothing should happen.
    let post_schema = parse_schema(r#"type Account { name: String }"#).unwrap();
    let db2 = Database::open(post_schema, dir.path()).unwrap();
    let report = db2
        .run_migrations(vec![Migration::new("001", |_m| Ok(()))])
        .unwrap();
    assert_eq!(report.version_before, 1);
    assert_eq!(report.version_after, 1);
    assert!(report.applied.is_empty());
}

/// Renaming an applied migration is refused.
#[test]
fn run_migrations_refuses_renamed_migration() {
    use crate::catalog::Migration;
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(r#"type User { name: String }"#).unwrap();
    let db = Database::open(schema, dir.path()).unwrap();
    let _ = db
        .run_migrations(vec![Migration::new("original_name", |m| {
            m.rename_type("User", "Account")
        })])
        .unwrap();
    drop(db);

    // Same logic but with a different name at ordinal 0.
    let post_schema = parse_schema(r#"type Account { name: String }"#).unwrap();
    let db2 = Database::open(post_schema, dir.path()).unwrap();
    let err = db2
        .run_migrations(vec![Migration::new("renamed_after_applied", |_| Ok(()))])
        .unwrap_err();
    assert!(matches!(
        err,
        EngineError::Catalog(crate::CatalogError::MigrationNameMismatch {
            ordinal: 0,
            ..
        })
    ));
}

/// Code list shorter than catalog → DB-ahead-of-code error.
#[test]
fn run_migrations_refuses_when_db_is_ahead_of_code() {
    use crate::catalog::Migration;
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(r#"type User { name: String }"#).unwrap();
    let db = Database::open(schema, dir.path()).unwrap();
    let _ = db
        .run_migrations(vec![Migration::new("001", |m| {
            m.rename_type("User", "Account")
        })])
        .unwrap();
    drop(db);

    let post_schema = parse_schema(r#"type Account { name: String }"#).unwrap();
    let db2 = Database::open(post_schema, dir.path()).unwrap();
    let err = db2.run_migrations(vec![]).unwrap_err();
    assert!(matches!(
        err,
        EngineError::Catalog(crate::CatalogError::MigrationListShorterThanApplied {
            code_count: 0,
            catalog_count: 1,
        })
    ));
}

/// Adding one more migration runs only the new one.
#[test]
fn run_migrations_only_runs_new_entries() {
    use crate::catalog::Migration;
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(r#"type User { name: String }"#).unwrap();
    let db = Database::open(schema, dir.path()).unwrap();
    let _ = db
        .run_migrations(vec![Migration::new("001", |m| {
            m.rename_type("User", "Account")
        })])
        .unwrap();
    drop(db);

    let post = parse_schema(r#"type Account { name: String }"#).unwrap();
    let db2 = Database::open(post, dir.path()).unwrap();
    let report = db2
        .run_migrations(vec![
            Migration::new("001", |_| Ok(())),
            Migration::new("002", |m| m.rename_type("Account", "Member")),
        ])
        .unwrap();
    assert_eq!(report.version_before, 1);
    assert_eq!(report.version_after, 2);
    assert_eq!(report.applied.len(), 1);
    assert_eq!(report.applied[0].ordinal, 1);
    assert_eq!(report.applied[0].name, "002");
}

#[test]
fn converter_registry_resolves_by_name_and_version() {
    let (db, _dir) = quiesce_cascade_db();
    db.register_converter("widen", 1, |_id, v| Ok(v.clone()));
    assert!(db.resolve_converter("widen", 1).is_some()); // exact match
    assert!(db.resolve_converter("widen", 2).is_none()); // version skew → park
    assert!(db.resolve_converter("nope", 1).is_none()); // missing → park
}

#[test]
fn converter_registry_survives_consuming_rebuild() {
    // Per-Database registry must ride the _consuming carry so a converter
    // registered before a migrate verb is still resolvable on the new
    // handle. clone_into_new_handle is the carry path every _consuming
    // verb funnels through.
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema("type User { name: String }").unwrap();
    let db = Database::open(schema.clone(), dir.path()).unwrap();
    db.register_converter("widen", 1, |_id, v| Ok(v.clone()));
    let db2 = db.clone_into_new_handle(schema).unwrap();
    assert!(db2.resolve_converter("widen", 1).is_some());
}

#[test]
fn change_field_type_accepts_datetime_target() {
    // DateTime/Json now have writable `Value` variants, so they are
    // representable migration targets — the up-front "unrepresentable target"
    // refusal no longer applies, and a converter that yields a DateTime value
    // is accepted.
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema("type User { age: i64 }").unwrap();
    let db = Database::open(schema, dir.path()).unwrap();
    let res = db.change_field_type(
        "User",
        "age",
        rhypedb_schema::FieldType::Scalar(rhypedb_schema::ScalarType::DateTime),
        |_id, v| {
            Ok(match v {
                Value::I64(ms) => Value::DateTime(*ms),
                other => other.clone(),
            })
        },
    );
    assert!(
        res.is_ok(),
        "DateTime is now a representable migration target: {res:?}"
    );
}
