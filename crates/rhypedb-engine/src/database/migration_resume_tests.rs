//! Migration plans across restarts: refusals at start, the id counter,
//! auto-resume at open, resume refusals, partial-recovery preservation and
//! public resume.

use rhypedb_schema::parser::parse_schema;

use super::test_support::{persist_running_plan, widen_i64_to_f64};
use super::*;

/// An on-disk row whose migrating-field kind is neither source nor target
/// parks the plan `Failed` (quiesce held) rather than guessing.
#[test]
fn create_field_type_migration_unexpected_kind_fails() {
    use rhypedb_schema::{FieldType, ScalarType};
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(
        parse_schema(r#"type User { score: i64 }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    db.register_converter("widen", 1, widen_i64_to_f64("User.score"));
    let id = {
        let mut f = FieldMap::new();
        f.insert("score".into(), Value::I64(1));
        db.create("User", f).unwrap().id
    };
    // Overwrite with a String value: kind SCALAR_STRING, neither I64
    // (src) nor F64 (target).
    let tid = db.resolve_type_id("User").unwrap();
    let mut sf = FieldMap::new();
    sf.insert("score".into(), Value::String("oops".into()));
    let mut txn = db.storage.begin_txn();
    db.storage
        .put_batch(
            &mut txn,
            &[(
                rhypedb_storage::key::KeyBuilder::object(tid, id),
                crate::object::serialize_fields(&sf),
            )],
        )
        .unwrap();
    db.storage.commit(&mut txn).unwrap();

    // Async create returns Ok immediately; the unexpected-kind error surfaces
    // on the driver thread and is delivered to the first `wait_for_migration`.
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
    let err = db.wait_for_migration(plan_id).unwrap_err();
    assert!(matches!(
        err,
        EngineError::Catalog(crate::CatalogError::MigrationRowUnexpectedKind { .. })
    ));
    assert_eq!(
        db.list_migrations().unwrap()[0].status,
        crate::catalog::MigrationStatus::Failed
    );
}

/// Creating a migration against an unregistered converter fails fast and
/// persists NO plan.
#[test]
fn create_field_type_migration_unregistered_converter_refused() {
    use rhypedb_schema::{FieldType, ScalarType};
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(
        parse_schema(r#"type User { score: i64 }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    let err = db
        .create_field_type_migration(MigrationPlanSpec {
            type_name: "User".into(),
            field_name: "score".into(),
            target_field_type: FieldType::Scalar(ScalarType::F64),
            converter_name: "missing".into(),
            converter_version: 1,
            chunk_size: 0, ..Default::default()
        })
        .unwrap_err();
    assert!(matches!(err, EngineError::ConverterNotRegistered { .. }));
    assert!(db.list_migrations().unwrap().is_empty());
}

/// Plan ids are monotonic and never reused across a restart (the c:N:M
/// counter self-heals against the max persisted plan id).
#[test]
fn migration_id_counter_monotonic_across_restart() {
    use rhypedb_schema::{FieldType, ScalarType};
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(
        parse_schema(r#"type User { a: i64  b: i64 }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    db.register_converter("widen", 1, widen_i64_to_f64("User"));
    let mut f = FieldMap::new();
    f.insert("a".into(), Value::I64(1));
    f.insert("b".into(), Value::I64(2));
    db.create("User", f).unwrap();
    let p1 = db
        .create_field_type_migration(MigrationPlanSpec {
            type_name: "User".into(),
            field_name: "a".into(),
            target_field_type: FieldType::Scalar(ScalarType::F64),
            converter_name: "widen".into(),
            converter_version: 1,
            chunk_size: 0, ..Default::default()
        })
        .unwrap();
    assert_eq!(p1, 1);
    db.wait_for_migration(p1).unwrap();
    drop(db);
    let db2 = Database::open(
        parse_schema(r#"type User { a: f64  b: i64 }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    db2.register_converter("widen", 1, widen_i64_to_f64("User"));
    let p2 = db2
        .create_field_type_migration(MigrationPlanSpec {
            type_name: "User".into(),
            field_name: "b".into(),
            target_field_type: FieldType::Scalar(ScalarType::F64),
            converter_name: "widen".into(),
            converter_version: 1,
            chunk_size: 0, ..Default::default()
        })
        .unwrap();
    assert_eq!(p2, 2, "plan id must not reset or reuse across restart");
    db2.wait_for_migration(p2).unwrap();
}

/// A second migration on a field that already has an unsettled plan is
/// refused.
#[test]
fn create_field_type_migration_refused_with_active_plan() {
    use rhypedb_schema::{FieldType, ScalarType};
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(
        parse_schema(r#"type User { score: i64 }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    db.register_converter("widen", 1, widen_i64_to_f64("User.score"));
    let mut f = FieldMap::new();
    f.insert("score".into(), Value::I64(3));
    db.create("User", f).unwrap();
    // Persist a Running plan directly (don't drive it to completion).
    let target =
        crate::catalog::schema_kind_byte_public(&FieldType::Scalar(ScalarType::F64));
    let _created = crate::catalog::create_migration_plan(
        &db.storage, &db.schema, "User", "score", target, "widen", 1, 4, None, 0, crate::catalog::ErrorPolicy::Stop, false, 0,
    )
    .unwrap();
    // A create against the same field now refuses.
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

/// Open scans `c:P:`, re-arms the double-write hook for a Running plan
/// (writes to the migrating field fail closed until the converter is
/// registered), and — once registered — `resume_field_type_migration`
/// drives it to completion. Also exercises the plan-aware reconcile (open
/// with the TARGET schema while the catalog is still the source kind).
#[test]
fn database_open_auto_resumes_running_migrations() {
    let dir = tempfile::tempdir().unwrap();
    let mut ids = Vec::new();
    {
        let db = Database::open(
            parse_schema(r#"type User { score: i64 }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        for i in 0..6i64 {
            let mut f = FieldMap::new();
            f.insert("score".into(), Value::I64(i));
            ids.push(db.create("User", f).unwrap().id);
        }
        // Crash after the plan is persisted Running, before any drive.
        persist_running_plan(&db, "User", "score");
    }

    // Reopen with the TARGET schema: plan-aware reconcile accepts the
    // still-source catalog kind because a drivable plan covers it.
    let db = Database::open(
        parse_schema(r#"type User { score: f64 }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    // Card 2d: open re-armed the double-write hook in a REJECTING state
    // (converter not registered yet) — a write to the MIGRATING field fails
    // closed, while other writes proceed.
    let mut f = FieldMap::new();
    f.insert("score".into(), Value::F64(1.0));
    assert!(matches!(
        db.create("User", f),
        Err(EngineError::MigrationFieldConverterUnresolved { .. })
    ));
    let plan_id = db.list_migrations().unwrap()[0].plan_id;
    assert_eq!(
        db.list_migrations().unwrap()[0].status,
        crate::catalog::MigrationStatus::Running
    );

    // Register the converter and resume; the migration completes.
    db.register_converter("widen", 1, widen_i64_to_f64("User.score"));
    db.resume_field_type_migration(plan_id).unwrap();
    assert_eq!(
        db.list_migrations().unwrap()[0].status,
        crate::catalog::MigrationStatus::Completed
    );
    drop(db);

    let db = Database::open(
        parse_schema(r#"type User { score: f64 }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    for (id, i) in ids.iter().zip(0i64..) {
        match db.get("User", *id).unwrap().fields.get("score") {
            Some(Value::F64(v)) => assert_eq!(*v, i as f64),
            other => panic!("id {id}: expected F64, got {other:?}"),
        }
    }
    // Quiesce released — writes flow again.
    let mut f = FieldMap::new();
    f.insert("score".into(), Value::F64(9.0));
    assert!(db.create("User", f).is_ok());
}

/// The converter is NOT persisted — only its `(name, version)` is, in the
/// plan. After a restart the operator re-registers the same name/version
/// and resume resolves it. A version skew leaves the plan unresumable.
#[test]
fn converter_registry_round_trip_through_restart() {
    let dir = tempfile::tempdir().unwrap();
    let plan_id;
    {
        let db = Database::open(
            parse_schema(r#"type User { score: i64 }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        let mut f = FieldMap::new();
        f.insert("score".into(), Value::I64(3));
        db.create("User", f).unwrap();
        plan_id = persist_running_plan(&db, "User", "score");
    }
    let db = Database::open(
        parse_schema(r#"type User { score: f64 }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    // Wrong version registered -> resume can't resolve -> refused.
    db.register_converter("widen", 2, widen_i64_to_f64("User.score"));
    assert!(matches!(
        db.resume_field_type_migration(plan_id),
        Err(EngineError::ConverterNotRegistered { version: 1, .. })
    ));
    // Correct (name, version) -> resolves and completes.
    db.register_converter("widen", 1, widen_i64_to_f64("User.score"));
    db.resume_field_type_migration(plan_id).unwrap();
    assert_eq!(
        db.list_migrations().unwrap()[0].status,
        crate::catalog::MigrationStatus::Completed
    );
}

/// Reopening with the SOURCE schema while a migration is in flight lets
/// open succeed (catalog == schema), but driving the migration is refused
/// — finishing it would flip the catalog to the target under a handle
/// still validating against the source kind (blocker F3).
#[test]
fn resume_refused_when_reopened_with_source_schema() {
    let dir = tempfile::tempdir().unwrap();
    let plan_id;
    {
        let db = Database::open(
            parse_schema(r#"type User { score: i64 }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        let mut f = FieldMap::new();
        f.insert("score".into(), Value::I64(3));
        db.create("User", f).unwrap();
        plan_id = persist_running_plan(&db, "User", "score");
    }
    // Reopen with the OLD (source) schema — open succeeds, hook re-armed.
    let db = Database::open(
        parse_schema(r#"type User { score: i64 }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    db.register_converter("widen", 1, widen_i64_to_f64("User.score"));
    assert!(matches!(
        db.resume_field_type_migration(plan_id),
        Err(EngineError::MigrationResumeSchemaMismatch { .. })
    ));
}

/// A torn-init reopen (exactly one of c:F:/c:I: present) blanket-clears the
/// catalog keyspace and re-backfills — but the migration plan (`c:P:`) and
/// the id counter (`c:N:M`) must survive (they aren't schema-derived), or
/// crash-resume is lost and a freed id could be reissued (blocker G).
#[test]
fn recover_partial_preserves_migration_plan_and_counter() {
    let dir = tempfile::tempdir().unwrap();
    let plan_id;
    {
        let db = Database::open(
            parse_schema(r#"type User { score: i64 }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        let mut f = FieldMap::new();
        f.insert("score".into(), Value::I64(3));
        db.create("User", f).unwrap();
        plan_id = persist_running_plan(&db, "User", "score");
        // Force the torn-init recovery branch on the next open by removing
        // the `c:I:` initialized marker (c:F: stays).
        let mut txn = db.storage.begin_txn();
        db.storage
            .delete_batch(
                &mut txn,
                &[rhypedb_storage::key::KeyBuilder::catalog_initialized()],
            )
            .unwrap();
        db.storage.commit(&mut txn).unwrap();
    }
    // Reopen (source schema) -> recover_partial runs -> plan + counter
    // must survive.
    let db = Database::open(
        parse_schema(r#"type User { score: i64 }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    let migs = db.list_migrations().unwrap();
    assert_eq!(migs.len(), 1, "plan wiped by recover_partial");
    assert_eq!(migs[0].plan_id, plan_id);
    // Drop this handle before reopening: the data-dir guard holds an
    // exclusive lock for a handle's lifetime, so the next open must not
    // overlap it (a real reopen follows a process exit, which releases it).
    drop(db);
    // Counter survived: a new plan on a DIFFERENT type gets the NEXT id,
    // not a reissued one. (A second plan on the SAME type is refused by
    // the type-scoped interlock, so use Post.)
    let db = Database::open(
        parse_schema(r#"type User { score: i64 }  type Post { score: i64 }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    let next = persist_running_plan(&db, "Post", "score");
    assert!(next > plan_id, "counter reissued a freed id: {next} <= {plan_id}");
}

/// A rename verb (here a type rename) is refused while an unsettled plan
/// covers the type — the plan's name-keyed cutover would go stale
/// (blocker F2).
#[test]
fn rename_refused_while_migration_plan_unsettled() {
    use crate::catalog::Migration;
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(
        parse_schema(r#"type User { score: i64 }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    let mut f = FieldMap::new();
    f.insert("score".into(), Value::I64(3));
    db.create("User", f).unwrap();
    persist_running_plan(&db, "User", "score");
    let err = db
        .run_migrations(vec![Migration::new("rename_user", |m| {
            m.rename_type("User", "Account")
        })])
        .unwrap_err();
    // run_migrations wraps the verb failure; the underlying reason is the
    // active-plan refusal.
    match err {
        EngineError::Catalog(crate::CatalogError::MigrationVerbFailed {
            reason, ..
        }) => assert!(
            reason.contains("active migration plan"),
            "unexpected reason: {reason}"
        ),
        other => panic!("expected MigrationVerbFailed, got {other:?}"),
    }
}

/// End-to-end migration where the objects live in an SST (not just the
/// memtable): forces a flush between create and migrate so the chunk scan
/// reads from disk, then reads results back through BOTH get() and
/// get_many() — guards the SST scan + multi_get block-straddle paths at
/// the engine level.
#[test]
fn migration_over_sst_flush_reads_via_get_and_get_many() {
    use rhypedb_schema::{FieldType, ScalarType};
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(
        parse_schema(r#"type User { score: i64 }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    db.register_converter("widen", 1, widen_i64_to_f64("User.score"));
    let mut ids = Vec::new();
    for i in 0..40i64 {
        let mut f = FieldMap::new();
        f.insert("score".into(), Value::I64(i));
        ids.push(db.create("User", f).unwrap().id);
    }
    // Push the originals to an SST so the migration scan + the converted
    // writes produce multi-version keys on disk after the cutover.
    db.storage.flush().unwrap();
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
    drop(db);
    let db = Database::open(
        parse_schema(r#"type User { score: f64 }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    // get()
    for (id, i) in ids.iter().zip(0i64..) {
        assert_eq!(
            db.get("User", *id).unwrap().fields.get("score"),
            Some(&Value::F64(i as f64)),
            "get() id {id}"
        );
    }
    // get_many() (multi_get_at path)
    let objs = db.get_many("User", &ids).unwrap();
    assert_eq!(objs.len(), ids.len());
    for obj in objs {
        assert!(
            matches!(obj.fields.get("score"), Some(Value::F64(_))),
            "get_many id {} stale: {:?}",
            obj.id,
            obj.fields.get("score")
        );
    }
}

/// A converter that fails mid-run leaves the plan `Failed` (quiesce held).
/// The operator fixes the converter (same name/version), reopens with the
/// target schema (reconcile must accept the still-source catalog for a
/// Failed plan — BUG-2), and `resume_field_type_migration` completes it.
#[test]
fn failed_migration_recovers_via_public_resume() {
    use rhypedb_schema::{FieldType, ScalarType};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;
    let dir = tempfile::tempdir().unwrap();
    let mut ids = Vec::new();
    let plan_id;
    {
        let db = Database::open(
            parse_schema(r#"type User { score: i64 }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        for i in 0..8i64 {
            let mut f = FieldMap::new();
            f.insert("score".into(), Value::I64(i));
            ids.push(db.create("User", f).unwrap().id);
        }
        // Converter that errors once it reaches the back half of the ids.
        let cutoff = ids[ids.len() / 2];
        let bad_calls = Arc::new(AtomicU64::new(0));
        let bc = Arc::clone(&bad_calls);
        db.register_converter("widen", 1, move |oid, v| {
            bc.fetch_add(1, Ordering::SeqCst);
            if oid >= cutoff {
                return Err(EngineError::Catalog(
                    crate::CatalogError::FieldTypeChangeConverterFailed {
                        qualified: "User.score".into(),
                        object_id: oid,
                        reason: "transient".into(),
                    },
                ));
            }
            match v {
                Value::I64(i) => Ok(Value::F64(*i as f64)),
                _ => unreachable!(),
            }
        });
        // Async create returns Ok; the converter failure surfaces on the
        // driver thread and is delivered to the first `wait_for_migration`.
        plan_id = db
            .create_field_type_migration(MigrationPlanSpec {
                type_name: "User".into(),
                field_name: "score".into(),
                target_field_type: FieldType::Scalar(ScalarType::F64),
                converter_name: "widen".into(),
                converter_version: 1,
                chunk_size: 2, ..Default::default()
            })
            .unwrap();
        let err = db.wait_for_migration(plan_id).unwrap_err();
        assert!(matches!(
            err,
            EngineError::Catalog(crate::CatalogError::FieldTypeChangeConverterFailed { .. })
        ));
        assert_eq!(
            db.list_migrations().unwrap()[0].status,
            crate::catalog::MigrationStatus::Failed
        );
    }
    // Reopen with the TARGET schema — reconcile must accept the Failed
    // plan's still-source catalog kind (else the type is bricked).
    let db = Database::open(
        parse_schema(r#"type User { score: f64 }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    // Re-register the SAME (name, version) with a WORKING body.
    db.register_converter("widen", 1, widen_i64_to_f64("User.score"));
    db.resume_field_type_migration(plan_id).unwrap();
    assert_eq!(
        db.list_migrations().unwrap()[0].status,
        crate::catalog::MigrationStatus::Completed
    );
    drop(db);
    let db = Database::open(
        parse_schema(r#"type User { score: f64 }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    for (id, i) in ids.iter().zip(0i64..) {
        assert_eq!(
            db.get("User", *id).unwrap().fields.get("score"),
            Some(&Value::F64(i as f64))
        );
    }
}
