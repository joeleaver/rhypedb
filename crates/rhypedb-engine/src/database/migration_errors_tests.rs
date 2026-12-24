//! Migration error policies (stop, skip-and-log, quarantine), dry runs,
//! quarantine retry and caps, and shadow handling on the lazy read path and on
//! resume.

use rhypedb_schema::parser::parse_schema;

use super::migration_types::is_shadow_sibling_key;
use super::test_support::{register_gated_widen, widen_i64_to_f64};
use super::*;

// =====================================================================
// Card 4/5: ErrorPolicy + quarantine sidecar + dry-run
// =====================================================================

/// A widen converter that ERRORS on a sentinel value (`poison`) and widens
/// every other `I64` to `F64`. Models a row the operator's converter can't
/// handle (e.g. a forgotten edge case).
fn widen_or_fail_on(poison: i64) -> impl Fn(u64, &Value) -> EngineResult<Value> + Send + Sync {
    move |oid, v| match v {
        Value::I64(i) if *i == poison => Err(EngineError::Catalog(
            crate::CatalogError::FieldTypeChangeConverterFailed {
                qualified: "User.score".into(),
                object_id: oid,
                reason: format!("poison value {poison}"),
            },
        )),
        Value::I64(i) => Ok(Value::F64(*i as f64)),
        other => Err(EngineError::Catalog(
            crate::CatalogError::FieldTypeChangeConverterFailed {
                qualified: "User.score".into(),
                object_id: oid,
                reason: format!("unexpected {}", other.type_name()),
            },
        )),
    }
}

/// Seed `n` User rows with `score = i`, planting `score = -1` (the poison
/// value) at `poison_ids` positions. Returns the created object ids.
fn seed_scores(db: &DatabaseCore, n: i64, poison_idxs: &[i64]) -> Vec<u64> {
    let mut ids = Vec::new();
    for i in 0..n {
        let mut f = FieldMap::new();
        let v = if poison_idxs.contains(&i) { -1 } else { i };
        f.insert("score".into(), Value::I64(v));
        ids.push(db.create("User", f).unwrap().id);
    }
    ids
}

fn card4_spec(error_policy: crate::catalog::ErrorPolicy, dry_run: bool) -> MigrationPlanSpec {
    use rhypedb_schema::{FieldType, ScalarType};
    MigrationPlanSpec {
        type_name: "User".into(),
        field_name: "score".into(),
        target_field_type: FieldType::Scalar(ScalarType::F64),
        converter_name: "widen".into(),
        converter_version: 1,
        chunk_size: 4,
        error_policy,
        dry_run,
        ..Default::default()
    }
}

/// AC: `Stop` (the default) halts the whole migration on the first converter
/// failure — parked `Failed`, no cutover.
#[test]
fn error_policy_stop_halts_all_partitions_on_first_failure() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir.path())
        .unwrap();
    db.register_converter("widen", 1, widen_or_fail_on(-1));
    seed_scores(&db, 30, &[15]); // one poison row
    let plan_id = db
        .create_field_type_migration(card4_spec(crate::catalog::ErrorPolicy::Stop, false))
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

/// AC: `SkipAndLog` counts the failure, leaves the row source-shape, and the
/// migration continues + cuts over (the errored rows stay source-shape).
#[test]
fn error_policy_skip_and_log_continues_and_increments_error_count() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir.path())
        .unwrap();
    db.register_converter("widen", 1, widen_or_fail_on(-1));
    let ids = seed_scores(&db, 30, &[5, 15, 25]); // 3 poison rows
    let plan_id = db
        .create_field_type_migration(card4_spec(crate::catalog::ErrorPolicy::SkipAndLog, false))
        .unwrap();
    db.wait_for_migration(plan_id).unwrap();
    let summary = &db.list_migrations().unwrap()[0];
    assert_eq!(summary.status, crate::catalog::MigrationStatus::Completed);
    assert_eq!(summary.error_count, 3);
    assert_eq!(summary.objects_converted, 27);
    // A non-poison row is converted (f64); a poison row stays source-shape.
    drop(db);
    let db2 = Database::open(parse_schema(r#"type User { score: f64 }"#).unwrap(), dir.path())
        .unwrap();
    assert_eq!(
        db2.get("User", ids[0]).unwrap().fields.get("score"),
        Some(&Value::F64(0.0))
    );
    // The poison row (id at index 5) was LEFT source-shape (still I64(-1)).
    assert_eq!(
        db2.get("User", ids[5]).unwrap().fields.get("score"),
        Some(&Value::I64(-1))
    );
}

/// AC: `Quarantine` writes a `c:Q:` sidecar per failed row + continues the
/// backfill (the good rows are converted).
#[test]
fn error_policy_quarantine_writes_sidecar_and_continues() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir.path())
        .unwrap();
    db.register_converter("widen", 1, widen_or_fail_on(-1));
    let ids = seed_scores(&db, 30, &[5, 15, 25]);
    let plan_id = db
        .create_field_type_migration(card4_spec(crate::catalog::ErrorPolicy::Quarantine, false))
        .unwrap();
    // The backfill continues + quarantines; the driver then refuses cutover
    // (unresolved quarantine) — but the SIDECARS prove the backfill continued.
    let _ = db.wait_for_migration(plan_id);
    let q = db.list_quarantined(plan_id).unwrap();
    assert_eq!(q.len(), 3, "one sidecar per failed row");
    assert!(q.iter().all(|e| e.error_msg.contains("poison")));
    assert_eq!(db.list_migrations().unwrap()[0].error_count, 3);
    // A good row was converted (shadow present) despite the errors.
    let tid = db.resolve_type_id("User").unwrap();
    let snap = db.storage.read_snapshot();
    let blob = db
        .storage
        .get_at(&snap, &rhypedb_storage::key::KeyBuilder::object(tid, ids[0]))
        .unwrap()
        .unwrap();
    assert!(crate::object::deserialize_fields(&blob).contains_key("score__shadow"));
}

/// AC: cutover refuses a `Quarantine` plan with unresolved quarantine rows
/// (`MigrationCutoverHasErrors`), parking `Failed`.
#[test]
fn cutover_refuses_with_non_skip_errors() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir.path())
        .unwrap();
    db.register_converter("widen", 1, widen_or_fail_on(-1));
    seed_scores(&db, 30, &[5, 15, 25]);
    let plan_id = db
        .create_field_type_migration(card4_spec(crate::catalog::ErrorPolicy::Quarantine, false))
        .unwrap();
    let err = db.wait_for_migration(plan_id).unwrap_err();
    assert!(
        matches!(
            err,
            EngineError::MigrationCutoverHasErrors { error_count: 3, .. }
        ),
        "got {err:?}"
    );
    assert_eq!(
        db.list_migrations().unwrap()[0].status,
        crate::catalog::MigrationStatus::Failed
    );
}

/// AC: a `dry_run` invokes the converter on every row but writes NO `o:` /
/// `c:Q:` / lingering `c:S:` rows, and never flips the catalog kind.
#[test]
fn dry_run_invokes_converter_without_storage_writes() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir.path())
        .unwrap();
    db.register_converter("widen", 1, widen_i64_to_f64("User.score"));
    let ids = seed_scores(&db, 20, &[]);
    let plan_id = db
        .create_field_type_migration(card4_spec(crate::catalog::ErrorPolicy::Stop, true))
        .unwrap();
    db.wait_for_migration(plan_id).unwrap();
    let summary = &db.list_migrations().unwrap()[0];
    assert_eq!(summary.status, crate::catalog::MigrationStatus::DryRunCompleted);
    assert!(summary.dry_run);
    assert_eq!(summary.objects_converted, 20, "counted, not written");
    // NO shadow on any object.
    let tid = db.resolve_type_id("User").unwrap();
    let snap = db.storage.read_snapshot();
    for id in &ids {
        let blob = db
            .storage
            .get_at(&snap, &rhypedb_storage::key::KeyBuilder::object(tid, *id))
            .unwrap()
            .unwrap();
        let f = crate::object::deserialize_fields(&blob);
        assert!(!f.contains_key("score__shadow"), "dry-run wrote a shadow");
        assert!(matches!(f.get("score"), Some(Value::I64(_))), "source untouched");
    }
    // c:S: cursors were cleaned up.
    let cs = db
        .storage
        .scan_prefix_at(
            &snap,
            &rhypedb_storage::key::KeyBuilder::catalog_partition_cursor_plan_prefix(plan_id),
        )
        .unwrap();
    assert!(cs.is_empty(), "dry-run left c:S: cursors");
    // Catalog kind NOT flipped — reopening with the SOURCE schema still works.
    drop(db);
    let db2 = Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir.path())
        .unwrap();
    assert_eq!(
        db2.get("User", ids[0]).unwrap().fields.get("score"),
        Some(&Value::I64(0))
    );
}

/// AC: a dry-run's `error_count` matches a real run over the same data.
#[test]
fn dry_run_error_count_matches_actual_run() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir.path())
        .unwrap();
    db.register_converter("widen", 1, widen_or_fail_on(-1));
    seed_scores(&db, 30, &[5, 15, 25]); // 3 poison rows
    // Dry run (preflight) — SkipAndLog so the converter failures are counted.
    let dry = db
        .create_field_type_migration(card4_spec(crate::catalog::ErrorPolicy::SkipAndLog, true))
        .unwrap();
    db.wait_for_migration(dry).unwrap();
    let dry_errors = db.list_migrations().unwrap()[0].error_count;
    assert_eq!(dry_errors, 3);
    // A real run over the SAME data (the settled dry-run plan doesn't block it).
    let real = db
        .create_field_type_migration(card4_spec(crate::catalog::ErrorPolicy::SkipAndLog, false))
        .unwrap();
    db.wait_for_migration(real).unwrap();
    let real_errors = db
        .list_migrations()
        .unwrap()
        .into_iter()
        .find(|m| m.plan_id == real)
        .unwrap()
        .error_count;
    assert_eq!(real_errors, dry_errors, "preflight estimate must be accurate");
}

/// A dry-run paused/crashed mid-flight must NOT brick writes to the field on
/// reopen — it never arms the double-write hook, and it remains resumable on
/// the SOURCE-schema handle (no F3 target-schema guard). (impl-review BLOCKER)
#[test]
fn paused_dry_run_does_not_brick_writes_and_resumes() {
    use std::sync::atomic::Ordering;
    let dir = tempfile::tempdir().unwrap();
    let plan_id;
    {
        let db =
            Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir.path())
                .unwrap();
        let (started, release) = register_gated_widen(&db);
        seed_scores(&db, 120, &[]);
        plan_id = db
            .create_field_type_migration(card4_spec(crate::catalog::ErrorPolicy::Stop, true))
            .unwrap();
        // A dry-run never arms the hook — even mid-flight.
        assert_eq!(db.migrating_field_count.load(Ordering::SeqCst), 0);
        started.recv().unwrap();
        db.pause_migration(plan_id).unwrap();
        release();
        db.wait_for_migration(plan_id).unwrap();
        assert_ne!(
            db.list_migrations().unwrap()[0].status,
            crate::catalog::MigrationStatus::DryRunCompleted
        );
        drop(db);
    }
    // Reopen on the SOURCE schema (a dry-run never flipped the kind).
    let db = Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir.path())
        .unwrap();
    // auto_resume must NOT have armed the hook for the dry-run.
    assert_eq!(db.migrating_field_count.load(Ordering::SeqCst), 0);
    // A write to the migrating field SUCCEEDS (not failed-closed).
    let mut f = FieldMap::new();
    f.insert("score".into(), Value::I64(999));
    db.create("User", f).unwrap();
    // Resume completes the preflight on the source-schema handle (no F3 guard).
    db.register_converter("widen", 1, |_oid, v| match v {
        Value::I64(i) => Ok(Value::F64(*i as f64)),
        _ => unreachable!(),
    });
    db.resume_field_type_migration(plan_id).unwrap();
    assert_eq!(
        db.list_migrations()
            .unwrap()
            .into_iter()
            .find(|m| m.plan_id == plan_id)
            .unwrap()
            .status,
        crate::catalog::MigrationStatus::DryRunCompleted
    );
}

/// AC: exceeding the quarantine cap auto-STOPS the migration (parks `Failed`).
#[test]
fn quarantine_cap_auto_stops_migration() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir.path())
        .unwrap();
    // A converter that fails on EVERY row → a runaway error field.
    db.register_converter("widen", 1, |oid, _v| -> EngineResult<Value> {
        Err(EngineError::Catalog(
            crate::CatalogError::FieldTypeChangeConverterFailed {
                qualified: "User.score".into(),
                object_id: oid,
                reason: "always fails".into(),
            },
        ))
    });
    seed_scores(&db, 200, &[]);
    let mut spec = card4_spec(crate::catalog::ErrorPolicy::Quarantine, false);
    spec.quarantine_cap = 10; // tiny cap
    let plan_id = db.create_field_type_migration(spec).unwrap();
    let err = db.wait_for_migration(plan_id).unwrap_err();
    assert!(
        matches!(err, EngineError::MigrationQuarantineCapExceeded { cap: 10, .. }),
        "got {err:?}"
    );
    assert_eq!(
        db.list_migrations().unwrap()[0].status,
        crate::catalog::MigrationStatus::Failed
    );
}

/// AC: `retry_quarantined` with a fixed converter clears the `c:Q:` keys +
/// writes the shadow; the plan then cuts over cleanly.
#[test]
fn retry_quarantined_rerunning_with_fixed_converter_clears_q_keys() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir.path())
        .unwrap();
    db.register_converter("widen", 1, widen_or_fail_on(-1));
    let ids = seed_scores(&db, 30, &[5, 15, 25]);
    let plan_id = db
        .create_field_type_migration(card4_spec(crate::catalog::ErrorPolicy::Quarantine, false))
        .unwrap();
    let _ = db.wait_for_migration(plan_id); // cutover refused; 3 quarantined
    let poison_ids: Vec<u64> = vec![ids[5], ids[15], ids[25]];
    assert_eq!(db.list_quarantined(plan_id).unwrap().len(), 3);
    // Register a GOOD converter at the plan's pinned name+version and retry.
    db.register_converter("good", 1, |_oid, v| match v {
        Value::I64(i) => Ok(Value::F64(*i as f64)),
        _ => unreachable!(),
    });
    let n = db.retry_quarantined(plan_id, &poison_ids, "good").unwrap();
    assert_eq!(n, 3);
    assert!(
        db.list_quarantined(plan_id).unwrap().is_empty(),
        "retry must clear the c:Q: keys"
    );
    // Resume (reopen with target schema; the pinned converter name is "widen",
    // re-register it with a good body) → cutover now passes → Completed.
    drop(db);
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
}

/// A STRUCTURAL error (on-disk kind mismatch) ALWAYS halts, regardless of
/// policy — it is never quarantined/skipped.
#[test]
fn structural_kind_mismatch_always_stops_under_quarantine() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir.path())
        .unwrap();
    db.register_converter("widen", 1, widen_i64_to_f64("User.score"));
    let ids = seed_scores(&db, 12, &[]);
    // Overwrite one row's score with a String (kind SCALAR_STRING) — neither
    // src (i64) nor target (f64).
    let tid = db.resolve_type_id("User").unwrap();
    let mut sf = FieldMap::new();
    sf.insert("score".into(), Value::String("oops".into()));
    let mut txn = db.storage.begin_txn();
    db.storage
        .put_batch(
            &mut txn,
            &[(
                rhypedb_storage::key::KeyBuilder::object(tid, ids[6]),
                crate::object::serialize_fields(&sf),
            )],
        )
        .unwrap();
    db.storage.commit(&mut txn).unwrap();
    let plan_id = db
        .create_field_type_migration(card4_spec(crate::catalog::ErrorPolicy::Quarantine, false))
        .unwrap();
    let err = db.wait_for_migration(plan_id).unwrap_err();
    assert!(
        matches!(
            err,
            EngineError::Catalog(crate::CatalogError::MigrationRowUnexpectedKind { .. })
        ),
        "structural mismatch must halt, not quarantine; got {err:?}"
    );
    assert_eq!(
        db.list_migrations().unwrap()[0].status,
        crate::catalog::MigrationStatus::Failed
    );
    // It was NOT quarantined.
    assert!(db.list_quarantined(plan_id).unwrap().is_empty());
}

/// G3: while a migration is in flight the lazy/raw wire path
/// (`get_many_lazy`) must NOT leak the worker-written `<field>__shadow`
/// siblings — it ships `raw_fields` verbatim, bypassing the eager strip.
#[test]
fn lazy_path_strips_shadow_during_migration() {
    use rhypedb_schema::{FieldType, ScalarType};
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
    // Arm the hook so migrating_field_count > 0 (drives the strip gate).
    db.arm_field_hook(
        created.type_id,
        MigratingFieldHook {
            field_name: "score".into(),
            converter: None,
            target_kind: target,
            converter_version: 1,
            plan_id: created.plan_id,
        },
    );
    // Backfill shadows (Converting), leaving source intact.
    let good = widen_i64_to_f64("User.score");
    let conv: crate::catalog::RegisteredConverter = std::sync::Arc::new(good);
    crate::catalog::run_migration_chunks(&db.storage, created.plan_id, &conv).unwrap();

    let lazy = db.get_many_lazy("User", &ids).unwrap();
    assert_eq!(lazy.len(), ids.len());
    for mut obj in lazy {
        obj.ensure_fields_deserialized();
        assert!(
            obj.fields.keys().all(|k| !is_shadow_sibling_key(k)),
            "lazy path leaked shadow: {:?}",
            obj.fields.keys().collect::<Vec<_>>()
        );
        // Source still served (not yet cut over).
        assert!(matches!(obj.fields.get("score"), Some(Value::I64(_))));
    }
}

/// The backfill worker is idempotent across a resume: a second pass over
/// already-shadowed rows (shadow present, current converter version) must
/// skip them — it never re-invokes the converter.
#[test]
fn worker_shadow_backfill_idempotent_on_resume() {
    use rhypedb_schema::{FieldType, ScalarType};
    use std::sync::Arc;
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(
        parse_schema(r#"type User { score: i64 }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    for i in 0..5i64 {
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
    let good: crate::catalog::RegisteredConverter =
        Arc::new(widen_i64_to_f64("User.score"));
    crate::catalog::run_migration_chunks(&db.storage, created.plan_id, &good).unwrap();
    // Second pass: every row is already shadowed at the current version, so
    // this converter (which panics if called) must never run.
    let poison: crate::catalog::RegisteredConverter = Arc::new(|_oid, _v: &Value| {
        panic!("converter must not be re-invoked for an already-shadowed row")
    });
    crate::catalog::run_migration_chunks(&db.storage, created.plan_id, &poison).unwrap();
    // Cutover still completes correctly.
    db.run_terminal_pass(created.plan_id, created.type_id).unwrap();
    drop(db);
    let db2 = Database::open(
        parse_schema(r#"type User { score: f64 }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    let all = db2.scan_type("User").unwrap();
    assert_eq!(all.len(), 5);
    for obj in all {
        assert!(matches!(obj.fields.get("score"), Some(Value::F64(_))));
    }
}
