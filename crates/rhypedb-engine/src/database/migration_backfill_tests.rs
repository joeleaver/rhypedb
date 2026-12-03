//! Chunked field-type migrations: converting every object, progress and ETA
//! reporting, the event stream, chunk commits, cursor resume and null rows.

use rhypedb_schema::parser::parse_schema;

use super::test_support::widen_i64_to_f64;
use super::*;

#[test]
fn create_field_type_migration_converts_all_and_completes() {
    use rhypedb_schema::{FieldType, ScalarType};
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(
        parse_schema(r#"type User { name: String  score: i64 }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    db.register_converter("widen", 1, widen_i64_to_f64("User.score"));
    let scores = [5i64, 10, 15, 20, 25, 30, 35];
    let mut ids = Vec::new();
    for s in scores {
        let mut f = FieldMap::new();
        f.insert("name".into(), Value::String(format!("u{s}")));
        f.insert("score".into(), Value::I64(s));
        ids.push(db.create("User", f).unwrap().id);
    }
    let plan_id = db
        .create_field_type_migration(MigrationPlanSpec {
            type_name: "User".into(),
            field_name: "score".into(),
            target_field_type: FieldType::Scalar(ScalarType::F64),
            converter_name: "widen".into(),
            converter_version: 1,
            chunk_size: 2, ..Default::default()
        })
        .unwrap();
    assert_eq!(plan_id, 1);
    db.wait_for_migration(plan_id).unwrap();
    let summary = db.list_migrations().unwrap();
    assert_eq!(summary.len(), 1);
    assert_eq!(
        summary[0].status,
        crate::catalog::MigrationStatus::Completed
    );
    assert_eq!(summary[0].objects_converted, scores.len() as u64);
    drop(db);
    let db2 = Database::open(
        parse_schema(r#"type User { name: String  score: f64 }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    for (id, s) in ids.iter().zip(scores.iter()) {
        match db2.get("User", *id).unwrap().fields.get("score") {
            Some(Value::F64(f)) => assert_eq!(*f, *s as f64),
            other => panic!("expected F64, got {other:?}"),
        }
    }
}

/// Card 5 (5a): `start_field_type_migration_async` returns a handle;
/// `query_migration_progress` aggregates the per-partition cursors and
/// reports a settled plan with no ETA; `list_migrations_filtered` ANDs the
/// status + type filters.
#[test]
fn card5_query_progress_and_filter() {
    use rhypedb_schema::{FieldType, ScalarType};
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(
        parse_schema(r#"type User { score: i64 }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    db.register_converter("widen", 1, widen_i64_to_f64("User.score"));
    for s in [1i64, 2, 3, 4, 5] {
        let mut f = FieldMap::new();
        f.insert("score".into(), Value::I64(s));
        db.create("User", f).unwrap();
    }
    let handle = db
        .start_field_type_migration_async(MigrationPlanSpec {
            type_name: "User".into(),
            field_name: "score".into(),
            target_field_type: FieldType::Scalar(ScalarType::F64),
            converter_name: "widen".into(),
            converter_version: 1,
            chunk_size: 2,
            ..Default::default()
        })
        .unwrap();
    assert!(handle.created_at_ms > 0, "handle carries created_at_ms");
    db.wait_for_migration(handle.plan_id).unwrap();

    let p = db.query_migration_progress(handle.plan_id).unwrap();
    assert_eq!(p.status, crate::catalog::MigrationStatus::Completed);
    assert_eq!(p.objects_converted, 5);
    assert_eq!(p.total_objects, 5, "U-1 over [1,U) with 5 objects");
    assert!(p.eta_unix_ms.is_none(), "settled plan has no ETA");
    assert!(p.objects_per_sec.is_none());
    assert!(!p.partitions.is_empty());
    assert!(p.partitions.iter().all(|pp| pp.done));
    assert_eq!(
        p.partitions.iter().map(|pp| pp.objects_converted).sum::<u64>(),
        5
    );

    // Filters.
    assert!(
        db.list_migrations_filtered(&MigrationFilter {
            status: Some(crate::catalog::MigrationStatus::Running),
            ..Default::default()
        })
        .unwrap()
        .is_empty()
    );
    assert_eq!(
        db.list_migrations_filtered(&MigrationFilter {
            status: Some(crate::catalog::MigrationStatus::Completed),
            type_name: Some("User".into()),
        })
        .unwrap()
        .len(),
        1
    );
    assert!(
        db.list_migrations_filtered(&MigrationFilter {
            type_name: Some("Other".into()),
            ..Default::default()
        })
        .unwrap()
        .is_empty()
    );
}

/// Card 5 AC `progress_eta_within_25pct_of_actual_on_uniform_load`: with a
/// converter that takes a fixed time per row (uniform load), the rate-based
/// ETA sampled mid-flight predicts the actual end of conversion within 25%.
/// Single-partition for deterministic linear pacing.
///
/// The ETA extrapolates the conversion rate, so it predicts when the last
/// row converts, not when cutover finishes. "Actual" is therefore the
/// moment every row has converted. Measuring to `wait_for_migration` adds
/// cutover, negligible on Linux but ~1.4s on a Windows CI runner, which
/// failed the bound with a uniform rate.
///
/// "Uniform" is the PREMISE, and a loaded machine can break it: `sleep(2ms)`
/// overshoots by a varying amount, so a run can slow down after the sample
/// and the (correctly computed) ETA then misses — this test flaked that way
/// under full-suite load. So each attempt also samples LATER in the
/// conversion and compares the conversion rate up to the ETA sample with
/// the rate between the two samples (both windows are pure conversion;
/// cutover is excluded). The 25% bound is asserted only on an attempt whose
/// load really was uniform (rates within 15%), retrying otherwise.
#[test]
fn card5_eta_within_25pct_on_uniform_load() {
    use rhypedb_schema::{FieldType, ScalarType};
    use std::time::{Duration, Instant};
    const N: i64 = 400;
    const ATTEMPTS: usize = 5;
    let mut skewed = Vec::new();
    for attempt in 0..ATTEMPTS {
        let dir = tempfile::tempdir().unwrap();
        let db =
            Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir.path())
                .unwrap();
        // ~2ms per row → ~800ms over 400 rows; uniform load.
        db.register_converter("widen", 1, |_oid, v| {
            std::thread::sleep(Duration::from_millis(2));
            match v {
                Value::I64(i) => Ok(Value::F64(*i as f64)),
                _ => unreachable!(),
            }
        });
        for i in 0..N {
            let mut f = FieldMap::new();
            f.insert("score".into(), Value::I64(i));
            db.create("User", f).unwrap();
        }
        let t0 = Instant::now();
        let handle = db
            .start_field_type_migration_async(MigrationPlanSpec {
                type_name: "User".into(),
                field_name: "score".into(),
                target_field_type: FieldType::Scalar(ScalarType::F64),
                converter_name: "widen".into(),
                converter_version: 1,
                chunk_size: 8,
                parallel_degree: Some(1), // single worker → linear pacing
                ..Default::default()
            })
            .unwrap();
        // ETA sample once 20–45% has converted; a second, uniformity-check
        // sample once 70–95% has, while still converting.
        let mut sample = None;
        let mut later: Option<(u64, Duration)> = None;
        let mut conversion_done: Option<Duration> = None;
        for _ in 0..10_000 {
            let p = db.query_migration_progress(handle.plan_id).unwrap();
            let running = p.status == crate::catalog::MigrationStatus::Running;
            if sample.is_none()
                && running
                && (80..=180).contains(&p.objects_converted)
                && p.eta_unix_ms.is_some()
            {
                let at = t0.elapsed();
                sample = Some((p, at));
            } else if sample.is_some()
                && running
                && (280..=380).contains(&p.objects_converted)
            {
                later = Some((p.objects_converted, t0.elapsed()));
            } else if later.is_some()
                && (p.objects_converted >= p.total_objects
                    || p.phase != crate::catalog::MigrationPhase::Converting)
            {
                conversion_done = Some(t0.elapsed());
                break;
            } else if !p.status.quiesces() {
                break; // finished before a sample — handled below
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        db.wait_for_migration(handle.plan_id).unwrap();
        let (p, at_sample) = sample.expect("should have caught an in-flight sample");
        let Some((later_done, at_later)) = later else {
            skewed.push(format!("attempt {attempt}: no second in-flight sample"));
            continue;
        };
        let Some(actual) = conversion_done else {
            skewed.push(format!("attempt {attempt}: missed the end of conversion"));
            continue;
        };

        // Was the load uniform on THIS attempt? Conversion rate up to the
        // ETA sample vs. between the two samples.
        let done = p.objects_converted as f64;
        let pre_rate = done / at_sample.as_secs_f64();
        let mid_rate = (later_done as f64 - done)
            / (at_later - at_sample).as_secs_f64().max(1e-3);
        let skew = (pre_rate / mid_rate - 1.0).abs();
        if skew > 0.15 {
            skewed.push(format!(
                "attempt {attempt}: {pre_rate:.0}/s before vs {mid_rate:.0}/s after the sample"
            ));
            continue;
        }

        let actual_ms = actual.as_millis() as u64;
        let predicted_total_ms = p.eta_unix_ms.unwrap().saturating_sub(p.created_at_ms);
        let lo = actual_ms * 75 / 100;
        let hi = actual_ms * 125 / 100;
        assert!(
            predicted_total_ms >= lo && predicted_total_ms <= hi,
            "ETA predicted total {predicted_total_ms}ms not within 25% of actual conversion \
             time {actual_ms}ms under uniform load (rate skew {:.0}%, sampled at {} / {} converted)",
            skew * 100.0,
            p.objects_converted,
            p.total_objects
        );
        return;
    }
    panic!(
        "no attempt ran under uniform load (machine too busy to test the ETA): {}",
        skewed.join("; ")
    );
}

/// Card 5 (5b) AC `events_stream_emits_chunkcompleted_partitiondone_and_cutoverdone`:
/// a subscriber attached before start sees >=1 ChunkCompleted, >=1
/// PartitionDone, and exactly 1 CutoverDone (+ the Completed StatusChanged).
#[test]
fn card5_events_stream_emits_expected_sequence() {
    use rhypedb_schema::{FieldType, ScalarType};
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(
        parse_schema(r#"type User { score: i64 }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    db.register_converter("widen", 1, widen_i64_to_f64("User.score"));
    for s in 0i64..10 {
        let mut f = FieldMap::new();
        f.insert("score".into(), Value::I64(s));
        db.create("User", f).unwrap();
    }
    // Subscribe BEFORE starting so the full sequence is observed.
    let plan_id = 1u64;
    let rx = db.subscribe_migration_events(plan_id);
    let started = db
        .create_field_type_migration(MigrationPlanSpec {
            type_name: "User".into(),
            field_name: "score".into(),
            target_field_type: FieldType::Scalar(ScalarType::F64),
            converter_name: "widen".into(),
            converter_version: 1,
            chunk_size: 3,
            ..Default::default()
        })
        .unwrap();
    assert_eq!(started, plan_id);
    db.wait_for_migration(plan_id).unwrap();

    // Drain (sender side is closed once the driver thread exits + the hub is
    // dropped at db drop; here we just collect what arrived).
    let mut chunk = 0usize;
    let mut part_done = 0usize;
    let mut cutover_started = 0usize;
    let mut cutover_done = 0usize;
    let mut completed = 0usize;
    while let Ok(ev) = rx.recv_timeout(std::time::Duration::from_secs(2)) {
        match ev {
            MigrationEvent::ChunkCompleted { plan_id: p, .. } => {
                assert_eq!(p, plan_id);
                chunk += 1;
            }
            MigrationEvent::PartitionDone { .. } => part_done += 1,
            MigrationEvent::CutoverStarted { .. } => cutover_started += 1,
            MigrationEvent::CutoverDone { .. } => cutover_done += 1,
            MigrationEvent::StatusChanged {
                status: crate::catalog::MigrationStatus::Completed,
                ..
            } => {
                completed += 1;
                break; // terminal
            }
            _ => {}
        }
    }
    assert!(chunk >= 1, "expected >=1 ChunkCompleted, got {chunk}");
    assert!(part_done >= 1, "expected >=1 PartitionDone, got {part_done}");
    assert_eq!(cutover_started, 1, "exactly one CutoverStarted");
    assert_eq!(cutover_done, 1, "exactly one CutoverDone");
    assert_eq!(completed, 1, "exactly one Completed StatusChanged");
}

/// Acceptance: both passes commit at chunk boundaries — `ceil(rows/chunk)`
/// commits each for the shadow backfill AND the cutover, NOT one big commit.
#[test]
fn create_field_type_migration_chunks_commit_at_chunk_boundary() {
    use rhypedb_schema::{FieldType, ScalarType};
    let dir = tempfile::tempdir().unwrap();
    // Disable the cover-refresh worker so commit counting is
    // deterministic (it never fires here — no updates — but be explicit).
    let opts = OpenOptions {
        background_cover_refresh: false,
        ..OpenOptions::default()
    };
    let db = Database::open_with_options(
        parse_schema(r#"type User { score: i64 }"#).unwrap(),
        dir.path(),
        opts,
    )
    .unwrap();
    db.register_converter("widen", 1, widen_i64_to_f64("User.score"));
    for i in 0..10i64 {
        let mut f = FieldMap::new();
        f.insert("score".into(), Value::I64(i));
        db.create("User", f).unwrap();
    }
    let before = db.storage.txn_manager().current_version();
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
    // Must wait for the ASYNC driver to finish before counting commits.
    db.wait_for_migration(plan_id).unwrap();
    let after = db.storage.txn_manager().current_version();
    let chunks = 10u64.div_ceil(4);
    assert!(chunks > 1, "test must exercise multiple chunks");
    // Card-3 online flow with the ASYNC parallel driver, per-chunk commits
    // throughout (NOT one big batch):
    //   1 plan-create
    // + the shadow backfill: each of the N partitions commits per chunk +
    //   a `done` marker, so the backfill commit count is DEGREE-dependent
    //   (splitting only adds partial-chunk commits) — at LEAST `chunks`
    //   (the single-partition floor on a 1-CPU host).
    // + 1 phase-flip commit (Converting → CuttingOver)
    // + `chunks` single-threaded cutover commits (deterministic)
    // + 1 finalize commit (catalog kind flip + Completed)
    // Assert the incremental LOWER BOUND — proves chunked commits in both
    // passes regardless of the resolved parallel degree.
    let min_commits = 1 + chunks + 1 + chunks + 1;
    assert!(
        after - before >= min_commits,
        "expected per-chunk commits in both passes (got {}, want >= {min_commits}), not a single batch",
        after - before
    );
}

/// Acceptance: crash mid-migration, then resume from the persisted
/// cursor — every row ends converted exactly once. Drives the catalog
/// backfill worker + the cutover directly (the synchronous create path's
/// seam) so we can inject a converter that fails partway, leaving a
/// `Running`→`Failed` plan with a mid-range cursor, then re-drive with a
/// good converter. Under the card-2 shadow model the backfill writes
/// `<field>__shadow` siblings and LEAVES the source — reads return the
/// SOURCE until the cutover promotes the shadows.
#[test]
fn create_field_type_migration_resumes_from_cursor_after_simulated_crash() {
    use rhypedb_schema::{FieldType, ScalarType};
    use std::sync::Arc;
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(
        parse_schema(r#"type User { score: i64 }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    let mut ids = Vec::new();
    for i in 0..12i64 {
        let mut f = FieldMap::new();
        f.insert("score".into(), Value::I64(i));
        ids.push(db.create("User", f).unwrap().id);
    }
    let target =
        crate::catalog::schema_kind_byte_public(&FieldType::Scalar(ScalarType::F64));
    let created = crate::catalog::create_migration_plan(
        &db.storage, &db.schema, "User", "score", target, "widen", 1, 4, None, 0, crate::catalog::ErrorPolicy::Stop, false, 0,
    )
    .unwrap();

    // "Crash": a converter that errors once it reaches the back half.
    let cutoff = ids[ids.len() / 2];
    let bad: crate::catalog::RegisteredConverter = Arc::new(move |oid: u64, v: &Value| {
        if oid >= cutoff {
            return Err(EngineError::Catalog(
                crate::CatalogError::FieldTypeChangeConverterFailed {
                    qualified: "User.score".into(),
                    object_id: oid,
                    reason: "boom".into(),
                },
            ));
        }
        match v {
            Value::I64(i) => Ok(Value::F64(*i as f64)),
            _ => unreachable!(),
        }
    });
    let err =
        crate::catalog::run_migration_chunks(&db.storage, created.plan_id, &bad).unwrap_err();
    assert!(matches!(
        err,
        EngineError::Catalog(crate::CatalogError::FieldTypeChangeConverterFailed { .. })
    ));
    let mid = db.list_migrations().unwrap();
    assert_eq!(mid[0].status, crate::catalog::MigrationStatus::Failed);
    assert!(
        mid[0].cursor > 0 && mid[0].cursor < *ids.last().unwrap(),
        "cursor should be mid-range, got {}",
        mid[0].cursor
    );
    let partial = mid[0].objects_converted;
    assert!(partial > 0 && partial < 12, "partial progress: {partial}");

    // Resume the backfill with a good converter from the persisted cursor.
    // Already-shadowed rows are idempotently skipped (the good converter
    // reads the SOURCE i64, never an f64 — the source is left intact).
    let good: crate::catalog::RegisteredConverter = Arc::new(|_oid: u64, v: &Value| match v {
        Value::I64(i) => Ok(Value::F64(*i as f64)),
        _ => unreachable!("the converter reads the source; it never sees an f64"),
    });
    crate::catalog::run_migration_chunks(&db.storage, created.plan_id, &good).unwrap();

    // Mid-migration (Converting done, NOT yet cut over): reads still return
    // the SOURCE value — the shadow is invisible and the kind is unchanged.
    match db.get("User", ids[0]).unwrap().fields.get("score") {
        Some(Value::I64(0)) => {}
        other => panic!("pre-cutover read must return source I64(0), got {other:?}"),
    }

    // Cut over: promote every shadow to the source field + flip the kind.
    db.run_terminal_pass(created.plan_id, created.type_id).unwrap();
    assert_eq!(
        db.list_migrations().unwrap()[0].status,
        crate::catalog::MigrationStatus::Completed
    );
    drop(db);

    let db2 = Database::open(
        parse_schema(r#"type User { score: f64 }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    for (id, i) in ids.iter().zip(0i64..) {
        match db2.get("User", *id).unwrap().fields.get("score") {
            Some(Value::F64(f)) => assert_eq!(*f, i as f64),
            other => panic!("id {id}: expected F64, got {other:?}"),
        }
    }
}

/// A present `Value::Null` (kind UNSET) in the migrating field is skipped
/// exactly like an absent field — it must NOT brick the migration.
#[test]
fn create_field_type_migration_skips_null_rows() {
    use rhypedb_schema::{FieldType, ScalarType};
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(
        parse_schema(r#"type User { score: i64 }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    db.register_converter("widen", 1, widen_i64_to_f64("User.score"));
    let normal = {
        let mut f = FieldMap::new();
        f.insert("score".into(), Value::I64(7));
        db.create("User", f).unwrap().id
    };
    // Overwrite a second row's blob with a present-Null score, bypassing
    // create() validation, to exercise the UNSET-skip arm.
    let null_id = {
        let mut f = FieldMap::new();
        f.insert("score".into(), Value::I64(9));
        db.create("User", f).unwrap().id
    };
    let tid = db.resolve_type_id("User").unwrap();
    let mut nf = FieldMap::new();
    nf.insert("score".into(), Value::Null);
    let mut txn = db.storage.begin_txn();
    db.storage
        .put_batch(
            &mut txn,
            &[(
                rhypedb_storage::key::KeyBuilder::object(tid, null_id),
                crate::object::serialize_fields(&nf),
            )],
        )
        .unwrap();
    db.storage.commit(&mut txn).unwrap();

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
    assert_eq!(
        db.list_migrations().unwrap()[0].status,
        crate::catalog::MigrationStatus::Completed
    );
    // The Null row converted nothing; only the normal row counts.
    assert_eq!(db.list_migrations().unwrap()[0].objects_converted, 1);
    drop(db);
    let db2 = Database::open(
        parse_schema(r#"type User { score: f64 }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    assert!(matches!(
        db2.get("User", normal).unwrap().fields.get("score"),
        Some(Value::F64(_))
    ));
    // The Null row is left Null (read-tolerant), not converted.
    assert!(matches!(
        db2.get("User", null_id).unwrap().fields.get("score"),
        Some(Value::Null) | None
    ));
}
