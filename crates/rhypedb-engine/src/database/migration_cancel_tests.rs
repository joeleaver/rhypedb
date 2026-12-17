//! Pausing and cancelling migrations: pause/resume, cancel with rollback (also
//! across reopen and after a backfill error), and the driver gate.

use rhypedb_schema::parser::parse_schema;

use super::test_support::register_gated_widen;
use super::*;

/// AC6: a pause request stops the parallel backfill BEFORE completion (every
/// worker polls the control byte between chunks), leaving the plan resumable;
/// resume then completes it. Deterministic via a gated converter: the pause is
/// set while a worker is provably blocked on the first row of its first chunk
/// (no chunk committed yet), so every worker stops after exactly one chunk.
#[test]
fn pause_migration_stops_before_completion_then_resumes() {
    use rhypedb_schema::{FieldType, ScalarType};
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir.path())
        .unwrap();
    let (started, release) = register_gated_widen(&db);
    let mut ids = Vec::new();
    for i in 0..150i64 {
        let mut f = FieldMap::new();
        f.insert("score".into(), Value::I64(i));
        ids.push(db.create("User", f).unwrap().id);
    }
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
    // A worker has reached the (blocked) converter → backfill is mid-flight,
    // nothing committed. Pause now, THEN release: every worker stops after its
    // first chunk.
    started.recv().unwrap();
    db.pause_migration(plan_id).unwrap();
    release();
    db.wait_for_migration(plan_id).unwrap();

    let st = db.list_migrations().unwrap()[0].status;
    assert!(
        st.quiesces() && st != crate::catalog::MigrationStatus::Completed,
        "expected a paused/resumable plan, got {st:?}"
    );
    // Strictly fewer than all rows converted (proves it stopped early).
    let tid = db.resolve_type_id("User").unwrap();
    let snap = db.storage.read_snapshot();
    let converted = ids
        .iter()
        .filter(|&&id| {
            let blob = db
                .storage
                .get_at(&snap, &rhypedb_storage::key::KeyBuilder::object(tid, id))
                .unwrap()
                .unwrap();
            crate::object::deserialize_fields(&blob).contains_key("score__shadow")
        })
        .count();
    assert!(
        converted < ids.len(),
        "pause must stop before converting all rows (converted {converted}/{})",
        ids.len()
    );
    drop(db);

    // Resume requires reopening with the TARGET schema (the F3 guard refuses
    // to drive a plan whose handle still validates against the source kind).
    let db2 = Database::open(parse_schema(r#"type User { score: f64 }"#).unwrap(), dir.path())
        .unwrap();
    db2.register_converter("widen", 1, |_oid, v| match v {
        Value::I64(i) => Ok(Value::F64(*i as f64)),
        _ => unreachable!(),
    });
    db2.resume_field_type_migration(plan_id).unwrap();
    assert_eq!(
        db2.list_migrations().unwrap()[0].status,
        crate::catalog::MigrationStatus::Completed
    );
    for (id, i) in ids.iter().zip(0i64..) {
        assert_eq!(
            db2.get("User", *id).unwrap().fields.get("score"),
            Some(&Value::F64(i as f64)),
            "row {id} must be converted exactly once"
        );
    }
}

/// Card 5 (5c): a TERMINAL cancel rolls the migration back — strips every
/// partial `<field>__shadow` sibling, leaves the source value intact, settles
/// `Cancelled`, and disarms the hook (migrating_field_count → 0). Deterministic
/// via the gated converter: cancel is issued while a worker is provably
/// mid-backfill, so some shadows exist to strip.
#[test]
fn card5_cancel_rolls_back_strips_shadows_and_disarms() {
    use rhypedb_schema::{FieldType, ScalarType};
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir.path())
        .unwrap();
    let (started, release) = register_gated_widen(&db);
    let mut ids = Vec::new();
    for i in 0..120i64 {
        let mut f = FieldMap::new();
        f.insert("score".into(), Value::I64(i));
        ids.push(db.create("User", f).unwrap().id);
    }
    let plan_id = db
        .create_field_type_migration(MigrationPlanSpec {
            type_name: "User".into(),
            field_name: "score".into(),
            target_field_type: FieldType::Scalar(ScalarType::F64),
            converter_name: "widen".into(),
            converter_version: 1,
            chunk_size: 4,
            ..Default::default()
        })
        .unwrap();
    // Backfill is provably mid-flight (a worker blocked in the converter).
    started.recv().unwrap();
    // An active driver owns the plan → cancel marks RollingBack + CANCEL and
    // returns; the driver completes the rollback on winddown.
    db.cancel_migration(plan_id).unwrap();
    release();
    db.wait_for_migration(plan_id).unwrap();

    // Settled Cancelled, the catalog kind NOT flipped (still i64).
    assert_eq!(
        db.list_migrations().unwrap()[0].status,
        crate::catalog::MigrationStatus::Cancelled
    );
    // Hook disarmed.
    assert_eq!(
        db.migrating_field_count
            .load(std::sync::atomic::Ordering::Acquire),
        0,
        "cancel must disarm the double-write hook"
    );
    // NO shadow remains on any object; the source value is intact (I64).
    let tid = db.resolve_type_id("User").unwrap();
    let snap = db.storage.read_snapshot();
    for (id, i) in ids.iter().zip(0i64..) {
        let blob = db
            .storage
            .get_at(&snap, &rhypedb_storage::key::KeyBuilder::object(tid, *id))
            .unwrap()
            .unwrap();
        let fields = crate::object::deserialize_fields(&blob);
        assert!(
            !fields.contains_key("score__shadow")
                && !fields.contains_key("score__shadow_cv"),
            "row {id} still carries a shadow after rollback"
        );
        assert_eq!(fields.get("score"), Some(&Value::I64(i)), "source row {id} mutated");
    }
    // Reads return the source value (no kind flip, handle still valid).
    assert_eq!(
        db.get("User", ids[0]).unwrap().fields.get("score"),
        Some(&Value::I64(0))
    );
    // A subsequent cancel is idempotent.
    db.cancel_migration(plan_id).unwrap();
}

/// Card 5 (5c): a terminal cancel that CRASHES mid-rollback resumes on the
/// next open. The durable `RollingBack` phase survives; auto-resume re-drives
/// the strip from a fresh open with the SOURCE schema (no converter), settling
/// `Cancelled` and stripping every shadow. Deterministic: a paused plan with
/// partial shadows is durably flipped to RollingBack, the handle dropped, then
/// reopened.
#[test]
fn card5_cancel_rollback_resumes_after_reopen() {
    use rhypedb_schema::{FieldType, ScalarType};
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir.path())
        .unwrap();
    let (started, release) = register_gated_widen(&db);
    let mut ids = Vec::new();
    for i in 0..120i64 {
        let mut f = FieldMap::new();
        f.insert("score".into(), Value::I64(i));
        ids.push(db.create("User", f).unwrap().id);
    }
    let plan_id = db
        .create_field_type_migration(MigrationPlanSpec {
            type_name: "User".into(),
            field_name: "score".into(),
            target_field_type: FieldType::Scalar(ScalarType::F64),
            converter_name: "widen".into(),
            converter_version: 1,
            chunk_size: 4,
            ..Default::default()
        })
        .unwrap();
    // Pause mid-flight so SOME shadows are durably written, then quiesce.
    started.recv().unwrap();
    db.pause_migration(plan_id).unwrap();
    release();
    db.wait_for_migration(plan_id).unwrap();
    // Simulate a cancel whose rollback crashed before completing AND whose
    // backfill had errored: park Failed, then durably mark RollingBack WITHOUT
    // driving it. A RollingBack plan must complete its rollback on reopen EVEN
    // when Failed (Failed is not normally drivable; the rollback is gated in
    // separately).
    crate::catalog::park_migration_failed_keep_cursors(&db.storage, plan_id).unwrap();
    crate::catalog::set_plan_phase_rolling_back(&db.storage, plan_id).unwrap();
    drop(db);

    // Reopen with the SOURCE schema (the operator abandoned the migration).
    // auto-resume must complete the rollback even with no converter registered.
    let db2 = Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir.path())
        .unwrap();
    assert_eq!(
        db2.list_migrations().unwrap()[0].status,
        crate::catalog::MigrationStatus::Cancelled,
        "auto-resume must complete the rollback (even from Failed)"
    );
    assert_eq!(
        db2.migrating_field_count
            .load(std::sync::atomic::Ordering::Acquire),
        0,
        "rollback must disarm the hook"
    );
    let tid = db2.resolve_type_id("User").unwrap();
    let snap = db2.storage.read_snapshot();
    for (id, i) in ids.iter().zip(0i64..) {
        let blob = db2
            .storage
            .get_at(&snap, &rhypedb_storage::key::KeyBuilder::object(tid, *id))
            .unwrap()
            .unwrap();
        let fields = crate::object::deserialize_fields(&blob);
        assert!(
            !fields.contains_key("score__shadow")
                && !fields.contains_key("score__shadow_cv"),
            "row {id} still carries a shadow after resumed rollback"
        );
        assert_eq!(fields.get("score"), Some(&Value::I64(i)));
    }
}

/// Card 5 (5c, impl-review regression): a cancel that RACES a Stop-policy
/// backfill error still rolls back. The worker's converter fails (parking the
/// plan Failed + returning Err) AFTER cancel durably set RollingBack — the
/// driver must complete the rollback (→ Cancelled, shadows stripped, hook
/// disarmed) and NOT surface the backfill error or wedge Failed+RollingBack.
#[test]
fn card5_cancel_then_backfill_error_still_rolls_back() {
    use rhypedb_schema::{FieldType, ScalarType};
    use std::sync::{Arc, Condvar, Mutex};
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir.path())
        .unwrap();
    // A gated converter that, once released, FAILS (Stop policy → park Failed).
    let release = Arc::new((Mutex::new(false), Condvar::new()));
    let (tx, started) = std::sync::mpsc::channel::<()>();
    let tx = Mutex::new(Some(tx));
    let rel = Arc::clone(&release);
    db.register_converter("widen", 1, move |oid, _v| {
        if let Some(t) = tx.lock().unwrap().take() {
            let _ = t.send(());
        }
        let (m, cv) = &*rel;
        let mut g = m.lock().unwrap();
        while !*g {
            g = cv.wait(g).unwrap();
        }
        drop(g);
        Err(EngineError::Catalog(
            crate::CatalogError::FieldTypeChangeConverterFailed {
                qualified: "User.score".into(),
                object_id: oid,
                reason: "boom".into(),
            },
        ))
    });
    let mut ids = Vec::new();
    for i in 0..40i64 {
        let mut f = FieldMap::new();
        f.insert("score".into(), Value::I64(i));
        ids.push(db.create("User", f).unwrap().id);
    }
    let plan_id = db
        .create_field_type_migration(MigrationPlanSpec {
            type_name: "User".into(),
            field_name: "score".into(),
            target_field_type: FieldType::Scalar(ScalarType::F64),
            converter_name: "widen".into(),
            converter_version: 1,
            chunk_size: 4,
            ..Default::default()
        })
        .unwrap();
    // Worker is blocked in the converter; cancel durably marks RollingBack,
    // THEN release so the converter fails (parks Failed + returns Err).
    started.recv().unwrap();
    db.cancel_migration(plan_id).unwrap();
    {
        let (m, cv) = &*release;
        *m.lock().unwrap() = true;
        cv.notify_all();
    }
    // Must NOT surface the backfill error — the rollback supersedes it.
    db.wait_for_migration(plan_id).unwrap();

    assert_eq!(
        db.list_migrations().unwrap()[0].status,
        crate::catalog::MigrationStatus::Cancelled,
        "cancel must win over the Stop-policy backfill error"
    );
    assert_eq!(
        db.migrating_field_count
            .load(std::sync::atomic::Ordering::Acquire),
        0
    );
    let tid = db.resolve_type_id("User").unwrap();
    let snap = db.storage.read_snapshot();
    for (id, i) in ids.iter().zip(0i64..) {
        let blob = db
            .storage
            .get_at(&snap, &rhypedb_storage::key::KeyBuilder::object(tid, *id))
            .unwrap()
            .unwrap();
        let fields = crate::object::deserialize_fields(&blob);
        assert!(
            !fields.contains_key("score__shadow")
                && !fields.contains_key("score__shadow_cv")
        );
        assert_eq!(fields.get("score"), Some(&Value::I64(i)));
    }
}

/// Card 5 (5c) AC `cancel_does_not_run_cutover`: an explicit cutover of a
/// cancelled plan is refused with `MigrationCancelledCannotCutover`.
#[test]
fn card5_cancel_does_not_run_cutover() {
    use rhypedb_schema::{FieldType, ScalarType};
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir.path())
        .unwrap();
    let (started, release) = register_gated_widen(&db);
    for i in 0..40i64 {
        let mut f = FieldMap::new();
        f.insert("score".into(), Value::I64(i));
        db.create("User", f).unwrap();
    }
    let plan_id = db
        .create_field_type_migration(MigrationPlanSpec {
            type_name: "User".into(),
            field_name: "score".into(),
            target_field_type: FieldType::Scalar(ScalarType::F64),
            converter_name: "widen".into(),
            converter_version: 1,
            chunk_size: 4,
            ..Default::default()
        })
        .unwrap();
    started.recv().unwrap();
    db.cancel_migration(plan_id).unwrap();
    release();
    db.wait_for_migration(plan_id).unwrap();
    assert_eq!(
        db.list_migrations().unwrap()[0].status,
        crate::catalog::MigrationStatus::Cancelled
    );
    assert!(matches!(
        db.cutover_migration(plan_id),
        Err(EngineError::MigrationCancelledCannotCutover { plan_id: p }) if p == plan_id
    ));
}

/// Card 5 (5c) AC `start_pause_resume_cancel_progress_via_public_api`: drive
/// the full operator surface through the PUBLIC verbs. Plan A exercises
/// start_async → progress → pause → resume → complete; plan B exercises
/// cancel. Deterministic via the gated converter.
#[test]
fn card5_start_pause_resume_cancel_progress_via_public_api() {
    use rhypedb_schema::{FieldType, ScalarType};
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir.path())
        .unwrap();
    let (started, release) = register_gated_widen(&db);
    let mut ids = Vec::new();
    for i in 0..150i64 {
        let mut f = FieldMap::new();
        f.insert("score".into(), Value::I64(i));
        ids.push(db.create("User", f).unwrap().id);
    }
    let handle = db
        .start_field_type_migration_async(MigrationPlanSpec {
            type_name: "User".into(),
            field_name: "score".into(),
            target_field_type: FieldType::Scalar(ScalarType::F64),
            converter_name: "widen".into(),
            converter_version: 1,
            chunk_size: 4,
            ..Default::default()
        })
        .unwrap();
    started.recv().unwrap();
    // progress while Running.
    let p = db.query_migration_progress(handle.plan_id).unwrap();
    assert_eq!(p.status, crate::catalog::MigrationStatus::Running);
    assert_eq!(p.total_objects, 150);
    // pause → release → wait (resumable, partial).
    db.pause_migration(handle.plan_id).unwrap();
    release();
    db.wait_for_migration(handle.plan_id).unwrap();
    let st = db.list_migrations().unwrap()[0].status;
    assert!(st.quiesces() && st != crate::catalog::MigrationStatus::Completed);
    drop(db);

    // resume to completion (reopen with the TARGET schema + a plain converter).
    let db2 = Database::open(parse_schema(r#"type User { score: f64 }"#).unwrap(), dir.path())
        .unwrap();
    db2.register_converter("widen", 1, |_oid, v| match v {
        Value::I64(i) => Ok(Value::F64(*i as f64)),
        _ => unreachable!(),
    });
    db2.resume_field_type_migration(handle.plan_id).unwrap();
    let done = db2.query_migration_progress(handle.plan_id).unwrap();
    assert_eq!(done.status, crate::catalog::MigrationStatus::Completed);
    assert!(done.eta_unix_ms.is_none(), "completed plan has no ETA");
    drop(db2);

    // Plan B: cancel via the public verb (fresh db, source schema).
    let dir_b = tempfile::tempdir().unwrap();
    let db_b =
        Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir_b.path())
            .unwrap();
    let (started_b, release_b) = register_gated_widen(&db_b);
    for i in 0..40i64 {
        let mut f = FieldMap::new();
        f.insert("score".into(), Value::I64(i));
        db_b.create("User", f).unwrap();
    }
    let hb = db_b
        .start_field_type_migration_async(MigrationPlanSpec {
            type_name: "User".into(),
            field_name: "score".into(),
            target_field_type: FieldType::Scalar(ScalarType::F64),
            converter_name: "widen".into(),
            converter_version: 1,
            chunk_size: 4,
            ..Default::default()
        })
        .unwrap();
    started_b.recv().unwrap();
    db_b.cancel_migration(hb.plan_id).unwrap();
    release_b();
    db_b.wait_for_migration(hb.plan_id).unwrap();
    assert_eq!(
        db_b.query_migration_progress(hb.plan_id).unwrap().status,
        crate::catalog::MigrationStatus::Cancelled
    );
}

/// The double-driver gate (card 3/5): at most one ACTIVE driver per plan id
/// (a second registration is refused `MigrationAlreadyRunning`), but a
/// FINISHED leftover is reaped so a later resume can register cleanly.
#[test]
fn migration_driver_gate_rejects_second_and_reaps_finished() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir.path())
        .unwrap();
    let (_ctrl, sig) = db.register_inline_driver(7).unwrap();
    // A second registration while the first is active is refused.
    assert!(matches!(
        db.register_inline_driver(7),
        Err(EngineError::MigrationAlreadyRunning { plan_id: 7 })
    ));
    // Once the first signals finished, the gate reaps it and admits a new one.
    sig.mark_done(None);
    assert!(db.register_inline_driver(7).is_ok());
}
