//! Migration cutover: index-cover refresh, refusals on a missing or stale
//! shadow, and recovery from a partial cutover.

use rhypedb_schema::parser::parse_schema;

use super::migration_types::is_shadow_sibling_key;
use super::test_support::widen_i64_to_f64;
use super::*;

/// G1 REGRESSION (card 2): a covered query on a SIBLING `@indexed` field
/// must return the migrated field at its TARGET kind after cutover. The
/// secondary-index covering payload embeds a full copy of the object incl.
/// the (non-indexed) migrating field and carries NO `<field>__cover_v`
/// generation stamp — so the cutover generation-bump alone can't invalidate
/// it; cutover must REWRITE the covering payload. Without that fix this read
/// serves the stale SOURCE value/kind. (Also a latent card-1 / offline bug.)
#[test]
fn cutover_refreshes_index_cover_on_sibling_indexed_field() {
    use rhypedb_schema::{FieldType, ScalarType};
    use rhypedb_storage::zone::CompareOp;
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(
        parse_schema(r#"type T { x: i64  y: i64 @indexed }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    db.register_converter("widen", 1, widen_i64_to_f64("T.x"));
    for i in 0..6i64 {
        let mut f = FieldMap::new();
        f.insert("x".into(), Value::I64(i * 10));
        f.insert("y".into(), Value::I64(i));
        db.create("T", f).unwrap();
    }
    let plan_id = db
        .create_field_type_migration(MigrationPlanSpec {
            type_name: "T".into(),
            field_name: "x".into(),
            target_field_type: FieldType::Scalar(ScalarType::F64),
            converter_name: "widen".into(),
            converter_version: 1,
            chunk_size: 4, ..Default::default()
        })
        .unwrap();
    db.wait_for_migration(plan_id).unwrap();
    drop(db);
    let db2 = Database::open(
        parse_schema(r#"type T { x: f64  y: i64 @indexed }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    // Covered read through the @indexed sibling `y` (filter_scan_via_index
    // materializes straight from the i: covering payload).
    let results = db2.filter_scan("T", "y", CompareOp::Ge, 0, None).unwrap();
    assert_eq!(results.len(), 6, "covered scan must see every row");
    for obj in &results {
        let y = match obj.fields.get("y") {
            Some(Value::I64(v)) => *v,
            other => panic!("y missing/wrong: {other:?}"),
        };
        match obj.fields.get("x") {
            Some(Value::F64(f)) => assert_eq!(*f, (y * 10) as f64, "stale x value"),
            other => panic!("covered read served stale/source x: {other:?}"),
        }
        assert!(
            obj.fields.keys().all(|k| !is_shadow_sibling_key(k)),
            "shadow leaked into covered read: {:?}",
            obj.fields.keys().collect::<Vec<_>>()
        );
    }
}

/// G2 REGRESSION (offline): the single-commit `change_field_type` must also
/// refresh sibling `@indexed` covering payloads, or a covered query on the
/// sibling returns the migrated field's stale source value/kind (latent
/// since card 1). Mirrors `cutover_refreshes_index_cover_on_sibling_indexed_field`
/// for the offline path.
#[test]
fn offline_field_type_change_refreshes_index_cover() {
    use rhypedb_schema::{FieldType, ScalarType};
    use rhypedb_storage::zone::CompareOp;
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(
        parse_schema(r#"type T { x: i64  y: i64 @indexed }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    for i in 0..5i64 {
        let mut f = FieldMap::new();
        f.insert("x".into(), Value::I64(i * 10));
        f.insert("y".into(), Value::I64(i));
        db.create("T", f).unwrap();
    }
    db.change_field_type(
        "T",
        "x",
        FieldType::Scalar(ScalarType::F64),
        |_oid, v| match v {
            Value::I64(i) => Ok(Value::F64(*i as f64)),
            _ => unreachable!(),
        },
    )
    .unwrap();
    drop(db);
    let db2 = Database::open(
        parse_schema(r#"type T { x: f64  y: i64 @indexed }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    let results = db2.filter_scan("T", "y", CompareOp::Ge, 0, None).unwrap();
    assert_eq!(results.len(), 5);
    for obj in &results {
        let y = match obj.fields.get("y") {
            Some(Value::I64(v)) => *v,
            other => panic!("y: {other:?}"),
        };
        match obj.fields.get("x") {
            Some(Value::F64(f)) => assert_eq!(*f, (y * 10) as f64, "stale x via offline change"),
            other => panic!("offline covered read served stale/source x: {other:?}"),
        }
    }
}

/// Cutover refuses (and parks `Failed`) an object whose source is still at
/// the source kind with NO shadow — the converter never reached it.
#[test]
fn cutover_refuses_missing_shadow() {
    use rhypedb_schema::{FieldType, ScalarType};
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(
        parse_schema(r#"type User { score: i64 }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    for i in 0..3i64 {
        let mut f = FieldMap::new();
        f.insert("score".into(), Value::I64(i));
        db.create("User", f).unwrap();
    }
    let target =
        crate::catalog::schema_kind_byte_public(&FieldType::Scalar(ScalarType::F64));
    let created = crate::catalog::create_migration_plan(
        &db.storage, &db.schema, "User", "score", target, "widen", 1, 16, None, 0, crate::catalog::ErrorPolicy::Stop, false, 0,
    )
    .unwrap();
    // Cut over WITHOUT backfilling any shadows → first row refuses.
    let err = db.run_terminal_pass(created.plan_id, created.type_id).unwrap_err();
    assert!(
        matches!(err, EngineError::MigrationCutoverShadowMissing { .. }),
        "got {err:?}"
    );
    assert_eq!(
        db.list_migrations().unwrap()[0].status,
        crate::catalog::MigrationStatus::Failed
    );
}

/// Cutover refuses (and parks `Failed`) an object whose `<field>__shadow_cv`
/// stamp doesn't match the plan's pinned converter version.
#[test]
fn cutover_refuses_stale_shadow_cv() {
    use rhypedb_schema::{FieldType, ScalarType};
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(
        parse_schema(r#"type User { score: i64 }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    let id = {
        let mut f = FieldMap::new();
        f.insert("score".into(), Value::I64(7));
        db.create("User", f).unwrap().id
    };
    let target =
        crate::catalog::schema_kind_byte_public(&FieldType::Scalar(ScalarType::F64));
    // Plan pins converter_version = 2.
    let created = crate::catalog::create_migration_plan(
        &db.storage, &db.schema, "User", "score", target, "widen", 2, 16, None, 0, crate::catalog::ErrorPolicy::Stop, false, 0,
    )
    .unwrap();
    // Craft a blob with a shadow stamped at the WRONG converter version (1).
    let tid = db.resolve_type_id("User").unwrap();
    let mut nf = FieldMap::new();
    nf.insert("score".into(), Value::I64(7));
    nf.insert("score__shadow".into(), Value::F64(7.0));
    nf.insert("score__shadow_cv".into(), Value::U32(1));
    let mut txn = db.storage.begin_txn();
    db.storage
        .put_batch(
            &mut txn,
            &[(
                rhypedb_storage::key::KeyBuilder::object(tid, id),
                crate::object::serialize_fields(&nf),
            )],
        )
        .unwrap();
    db.storage.commit(&mut txn).unwrap();
    let err = db.run_terminal_pass(created.plan_id, created.type_id).unwrap_err();
    assert!(
        matches!(
            err,
            EngineError::MigrationCutoverShadowStale {
                found_cv: 1,
                want_cv: 2,
                ..
            }
        ),
        "got {err:?}"
    );
    assert_eq!(
        db.list_migrations().unwrap()[0].status,
        crate::catalog::MigrationStatus::Failed
    );
}

/// A2 (review): a cutover that refuses a missing shadow must REWIND the
/// plan to Converting (not leave it stuck at CuttingOver) so a resume
/// re-backfills the missing shadow and completes — rather than re-refusing
/// forever with quiesce held.
#[test]
fn cutover_missing_shadow_rewinds_and_recovers_via_resume() {
    use rhypedb_schema::{FieldType, ScalarType};
    use std::sync::Arc;
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(
        parse_schema(r#"type User { score: i64 }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    let mut ids = Vec::new();
    for i in 0..4i64 {
        let mut f = FieldMap::new();
        f.insert("score".into(), Value::I64(i));
        ids.push(db.create("User", f).unwrap().id);
    }
    let target =
        crate::catalog::schema_kind_byte_public(&FieldType::Scalar(ScalarType::F64));
    let created = crate::catalog::create_migration_plan(
        &db.storage, &db.schema, "User", "score", target, "widen", 1, 16, None, 0, crate::catalog::ErrorPolicy::Stop, false, 0,
    )
    .unwrap();
    let conv: crate::catalog::RegisteredConverter = Arc::new(widen_i64_to_f64("User.score"));
    crate::catalog::run_migration_chunks(&db.storage, created.plan_id, &conv).unwrap();
    // Corrupt one row back to source-only (drop its shadow) so cutover hits
    // the missing-shadow refusal.
    let tid = db.resolve_type_id("User").unwrap();
    let mut src_only = FieldMap::new();
    src_only.insert("score".into(), Value::I64(1));
    let mut txn = db.storage.begin_txn();
    db.storage
        .put_batch(
            &mut txn,
            &[(
                rhypedb_storage::key::KeyBuilder::object(tid, ids[1]),
                crate::object::serialize_fields(&src_only),
            )],
        )
        .unwrap();
    db.storage.commit(&mut txn).unwrap();

    let err = db.run_terminal_pass(created.plan_id, created.type_id).unwrap_err();
    assert!(matches!(err, EngineError::MigrationCutoverShadowMissing { .. }));
    // REWOUND to a clean Converting start (status Failed, cursors reset).
    let plans = crate::catalog::scan_migration_plans(&db.storage, db.storage.begin_txn().snapshot())
        .unwrap();
    let p = plans.iter().find(|p| p.plan_id == created.plan_id).unwrap();
    assert_eq!(p.status, crate::catalog::MigrationStatus::Failed);
    assert_eq!(p.phase, crate::catalog::MigrationPhase::Converting);
    assert_eq!(p.cursor, 0);
    assert_eq!(p.cutover_cursor, 0);
    drop(db);

    // Recover: reopen at the target schema (licensed mid-migration), register
    // the converter, resume → re-backfills the missing shadow + cuts over.
    let db2 = Database::open(
        parse_schema(r#"type User { score: f64 }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    db2.register_converter("widen", 1, widen_i64_to_f64("User.score"));
    db2.resume_field_type_migration(created.plan_id).unwrap();
    assert_eq!(
        db2.list_migrations().unwrap()[0].status,
        crate::catalog::MigrationStatus::Completed
    );
    for (id, i) in ids.iter().zip(0i64..) {
        match db2.get("User", *id).unwrap().fields.get("score") {
            Some(Value::F64(f)) => assert_eq!(*f, i as f64),
            other => panic!("id {id}: expected F64, got {other:?}"),
        }
    }
}

/// A3 (review): crash mid-cutover, then reopen — auto-resume must finish the
/// CuttingOver pass from the persisted `cutover_cursor` WITHOUT a converter
/// (a rename-only pass), re-scanning already-promoted rows idempotently (the
/// `source already target, no shadow → skip` arm).
#[test]
fn cutover_resumes_from_partial_via_reopen() {
    use rhypedb_schema::{FieldType, ScalarType};
    use std::sync::Arc;
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(
        parse_schema(r#"type User { score: i64 }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    let mut ids = Vec::new();
    for i in 0..6i64 {
        let mut f = FieldMap::new();
        f.insert("score".into(), Value::I64(i));
        ids.push(db.create("User", f).unwrap().id);
    }
    let target =
        crate::catalog::schema_kind_byte_public(&FieldType::Scalar(ScalarType::F64));
    let created = crate::catalog::create_migration_plan(
        &db.storage, &db.schema, "User", "score", target, "widen", 1, 2, None, 0, crate::catalog::ErrorPolicy::Stop, false, 0,
    )
    .unwrap();
    let conv: crate::catalog::RegisteredConverter = Arc::new(widen_i64_to_f64("User.score"));
    crate::catalog::run_migration_chunks(&db.storage, created.plan_id, &conv).unwrap();

    // Simulate a crash PART WAY through the cutover: promote rows 0 and 1 by
    // hand (source := f64, drop the shadow) and mark the plan CuttingOver,
    // BUT leave cutover_cursor = 0 so resume re-scans from the start and must
    // skip the already-promoted rows.
    let tid = db.resolve_type_id("User").unwrap();
    let mut txn = db.storage.begin_txn();
    for &promoted in &ids[..2] {
        let mut f = FieldMap::new();
        let orig = ids.iter().position(|x| *x == promoted).unwrap() as f64;
        f.insert("score".into(), Value::F64(orig));
        db.storage
            .put_batch(
                &mut txn,
                &[(
                    rhypedb_storage::key::KeyBuilder::object(tid, promoted),
                    crate::object::serialize_fields(&f),
                )],
            )
            .unwrap();
    }
    let mut plan = crate::catalog::load_migration_plan(&db.storage, &txn, created.plan_id)
        .unwrap();
    plan.phase = crate::catalog::MigrationPhase::CuttingOver;
    plan.cutover_cursor = 0;
    let (k, v) = crate::catalog::migration_plan_record(&plan);
    db.storage.put(&mut txn, &k, v).unwrap();
    db.storage.commit(&mut txn).unwrap();
    drop(db);

    // Reopen at the target schema; the converter registry is EMPTY after
    // restart. auto-resume must still finish the CuttingOver rename pass.
    let db2 = Database::open(
        parse_schema(r#"type User { score: f64 }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    assert_eq!(
        db2.list_migrations().unwrap()[0].status,
        crate::catalog::MigrationStatus::Completed
    );
    for (id, i) in ids.iter().zip(0i64..) {
        match db2.get("User", *id).unwrap().fields.get("score") {
            Some(Value::F64(f)) => assert_eq!(*f, i as f64),
            other => panic!("id {id}: expected F64, got {other:?}"),
        }
    }
}

/// A7 (review): a Null-source (and an already-target) row reads back
/// correctly through a COVERED scan on a sibling @indexed field after
/// cutover — the cutover's `None => continue` arm leaves the create-time
/// covering payload, which is already cutover-correct for those rows.
#[test]
fn cutover_covered_read_of_null_and_target_rows() {
    use rhypedb_schema::{FieldType, ScalarType};
    use rhypedb_storage::zone::CompareOp;
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(
        parse_schema(r#"type T { x: i64  y: i64 @indexed }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    db.register_converter("widen", 1, widen_i64_to_f64("T.x"));
    // Normal rows.
    for i in 0..3i64 {
        let mut f = FieldMap::new();
        f.insert("x".into(), Value::I64(i * 10));
        f.insert("y".into(), Value::I64(i));
        db.create("T", f).unwrap();
    }
    // A row with a Null migrating field. Created through the normal path so
    // its o: blob AND its sibling-y covering payload are written
    // consistently (both Null) — the worker + cutover both skip it, leaving
    // those create-time entries, which must already read back as Null.
    let null_y = 99i64;
    {
        let mut f = FieldMap::new();
        f.insert("x".into(), Value::Null);
        f.insert("y".into(), Value::I64(null_y));
        db.create("T", f).unwrap();
    }

    let plan_id = db
        .create_field_type_migration(MigrationPlanSpec {
            type_name: "T".into(),
            field_name: "x".into(),
            target_field_type: FieldType::Scalar(ScalarType::F64),
            converter_name: "widen".into(),
            converter_version: 1,
            chunk_size: 8, ..Default::default()
        })
        .unwrap();
    db.wait_for_migration(plan_id).unwrap();
    drop(db);
    let db2 = Database::open(
        parse_schema(r#"type T { x: f64  y: i64 @indexed }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    let results = db2.filter_scan("T", "y", CompareOp::Ge, 0, None).unwrap();
    assert_eq!(results.len(), 4);
    for obj in &results {
        assert!(obj.fields.keys().all(|k| !is_shadow_sibling_key(k)));
        let y = match obj.fields.get("y") {
            Some(Value::I64(v)) => *v,
            other => panic!("y: {other:?}"),
        };
        match obj.fields.get("x") {
            // The Null row stays Null; the rest are the converted f64.
            Some(Value::Null) | None if y == null_y => {}
            Some(Value::F64(f)) if y != null_y => assert_eq!(*f, (y * 10) as f64),
            other => panic!("covered read y={y} served wrong x: {other:?}"),
        }
    }
}
