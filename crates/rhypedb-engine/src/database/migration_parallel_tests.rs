//! Parallel partition backfill: idempotent range coverage, single-worker
//! equivalence, cutover refusal and per-partition resume.

use rhypedb_schema::parser::parse_schema;

use super::test_support::register_gated_widen;
use super::*;

/// Card 3 worker: N partitions over `[1, U)` back-fill the shadow for every
/// object exactly once, each advancing its own `c:S:` cursor; re-running is
/// idempotent (done partitions return immediately, convert nothing more).
#[test]
fn parallel_partition_backfill_covers_range_idempotently() {
    use rhypedb_schema::{FieldType, ScalarType};
    use std::sync::atomic::{AtomicU8, Ordering};
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(
        parse_schema(r#"type User { score: i64 }"#).unwrap(),
        dir.path(),
    )
    .unwrap();

    const N: i64 = 250;
    for i in 0..N {
        let mut f = FieldMap::new();
        f.insert("score".into(), Value::I64(i));
        db.create("User", f).unwrap();
    }
    let i64_kind = crate::catalog::schema_kind_byte_public(&FieldType::Scalar(ScalarType::I64));
    let target = crate::catalog::schema_kind_byte_public(&FieldType::Scalar(ScalarType::F64));
    let u = db.next_object_id.load(Ordering::SeqCst); // exclusive id upper bound
    let degree = 4u8;
    let created = crate::catalog::create_migration_plan(
        &db.storage, &db.schema, "User", "score", target, "widen", 1, 16, Some(degree), u, crate::catalog::ErrorPolicy::Stop, false, 0,
    )
    .unwrap();
    let converter: crate::catalog::RegisteredConverter =
        std::sync::Arc::new(|_oid: u64, v: &Value| match v {
            Value::I64(i) => Ok(Value::F64(*i as f64)),
            other => Err(EngineError::Catalog(
                crate::CatalogError::FieldTypeChangeConverterFailed {
                    qualified: "User.score".into(),
                    object_id: 0,
                    reason: format!("unexpected {other:?}"),
                },
            )),
        });
    let control = AtomicU8::new(crate::catalog::migration_control::RUN);
    let errs = std::sync::atomic::AtomicU64::new(0);

    let run_all = || {
        for idx in 0..degree {
            let (lo, hi) = crate::catalog::partition_range(degree, u, idx);
            let outcome = crate::catalog::run_migration_partition(
                &db.storage, created.plan_id, created.type_id, idx, lo, hi,
                "User", "score", i64_kind, target, 1, 16, &converter, &control,
                crate::catalog::ErrorPolicy::Stop, false, &errs, 0, "widen", None,
            )
            .unwrap();
            assert_eq!(outcome, crate::catalog::PartitionDriveOutcome::Done);
        }
    };

    run_all();

    // Every object carries a converted shadow (score i64 → shadow f64, cv 1).
    let tid = created.type_id;
    let snap = db.storage.read_snapshot();
    let mut shadows = 0usize;
    for id in 1..u {
        let key = rhypedb_storage::key::KeyBuilder::object(tid, id);
        let blob = db.storage.get_at(&snap, &key).unwrap().expect("object missing");
        let fields = crate::object::deserialize_fields(&blob);
        match (
            fields.get("score"),
            fields.get("score__shadow"),
            fields.get("score__shadow_cv"),
        ) {
            (Some(Value::I64(s)), Some(Value::F64(sh)), Some(Value::U32(1))) => {
                assert_eq!(*sh, *s as f64);
                shadows += 1;
            }
            other => panic!("object {id} missing/bad shadow: {other:?}"),
        }
    }
    assert_eq!(shadows, N as usize, "every object backfilled exactly once");

    // Sum of per-partition converted counts == N (counted once), all done.
    let mut total = 0u64;
    for idx in 0..degree {
        let key = rhypedb_storage::key::KeyBuilder::catalog_partition_cursor(created.plan_id, idx);
        let txn = db.storage.begin_txn();
        let bytes = db.storage.get(&txn, &key).unwrap().expect("partition cursor missing");
        let pc = crate::catalog::decode_partition_cursor("c:S", &bytes).unwrap();
        assert!(pc.done, "partition {idx} not done");
        total += pc.objects_converted;
    }
    assert_eq!(total, N as u64, "objects_converted summed over partitions");

    // Idempotent re-run: done partitions return Done, convert nothing more.
    run_all();
    let mut total2 = 0u64;
    for idx in 0..degree {
        let key = rhypedb_storage::key::KeyBuilder::catalog_partition_cursor(created.plan_id, idx);
        let txn = db.storage.begin_txn();
        let pc = crate::catalog::decode_partition_cursor(
            "c:S",
            &db.storage.get(&txn, &key).unwrap().unwrap(),
        )
        .unwrap();
        total2 += pc.objects_converted;
    }
    assert_eq!(total2, N as u64, "re-run must not double-count");
}

/// AC4: a `parallel_degree == 1` backfill produces the SAME converted object
/// content as the legacy single-worker `run_migration_chunks` — both go
/// through the one shared `convert_row_for_backfill`, and a single partition
/// covers the identical `[1, U)` range. (Compared as deserialized field maps,
/// since the on-disk byte order of a `FieldMap` is hash-nondeterministic and
/// not part of the contract.)
#[test]
fn parallel_degree_1_backfill_matches_single_worker_byte_for_byte() {
    use rhypedb_schema::{FieldType, ScalarType};
    use std::sync::atomic::{AtomicU8, Ordering};
    use std::sync::Arc;
    let i64k = crate::catalog::schema_kind_byte_public(&FieldType::Scalar(ScalarType::I64));
    let f64k = crate::catalog::schema_kind_byte_public(&FieldType::Scalar(ScalarType::F64));
    let converter: crate::catalog::RegisteredConverter = Arc::new(|_o: u64, v: &Value| match v {
        Value::I64(i) => Ok(Value::F64(*i as f64)),
        _ => unreachable!(),
    });
    let seed = |db: &DatabaseCore| -> Vec<u64> {
        let mut ids = Vec::new();
        for i in 0..20i64 {
            let mut f = FieldMap::new();
            f.insert("score".into(), Value::I64(i * 3 - 7));
            ids.push(db.create("User", f).unwrap().id);
        }
        ids
    };

    // A: degree-1 parallel backfill.
    let dir_a = tempfile::tempdir().unwrap();
    let db_a =
        Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir_a.path())
            .unwrap();
    let ids_a = seed(&db_a);
    let u_a = db_a.next_object_id.load(Ordering::SeqCst);
    let created_a = crate::catalog::create_migration_plan(
        &db_a.storage,
        &db_a.schema,
        "User",
        "score",
        f64k,
        "widen",
        1,
        4,
        Some(1),
        u_a, crate::catalog::ErrorPolicy::Stop, false, 0,
    )
    .unwrap();
    let ctrl = AtomicU8::new(crate::catalog::migration_control::RUN);
    let disp = crate::catalog::run_parallel_backfill(
        &db_a.storage,
        created_a.plan_id,
        created_a.type_id,
        1,
        u_a,
        "User",
        "score",
        i64k,
        f64k,
        1,
        4,
        &converter,
        &ctrl,
        crate::catalog::ErrorPolicy::Stop,
        false,
        0,
        "widen",
        None,
    )
    .unwrap();
    assert_eq!(disp, crate::catalog::BackfillDisposition::AllDone);

    // B: legacy single-worker backfill.
    let dir_b = tempfile::tempdir().unwrap();
    let db_b =
        Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir_b.path())
            .unwrap();
    let ids_b = seed(&db_b);
    let created_b = crate::catalog::create_migration_plan(
        &db_b.storage,
        &db_b.schema,
        "User",
        "score",
        f64k,
        "widen",
        1,
        4,
        None,
        0, crate::catalog::ErrorPolicy::Stop, false, 0,
    )
    .unwrap();
    crate::catalog::run_migration_chunks(&db_b.storage, created_b.plan_id, &converter).unwrap();

    // Identical ids (fresh DBs, same create order) → compare converted content.
    assert_eq!(ids_a, ids_b);
    assert_eq!(created_a.type_id, created_b.type_id);
    let snap_a = db_a.storage.read_snapshot();
    let snap_b = db_b.storage.read_snapshot();
    for &id in &ids_a {
        let key = rhypedb_storage::key::KeyBuilder::object(created_a.type_id, id);
        let blob_a = db_a.storage.get_at(&snap_a, &key).unwrap().unwrap();
        let blob_b = db_b.storage.get_at(&snap_b, &key).unwrap().unwrap();
        let fields_a = crate::object::deserialize_fields(&blob_a);
        let fields_b = crate::object::deserialize_fields(&blob_b);
        assert_eq!(
            fields_a, fields_b,
            "object {id} converted content differs (degree-1 vs single-worker)"
        );
    }
}

/// Card 3 BLOCKER regression: a CUTOVER refusal on a parallel (N>1) plan must
/// reset the per-partition `c:S:` cursors (via `park_migration_failed_rewind`),
/// else the re-driven backfill fast-returns `Done` for every partition and
/// cutover re-refuses the same missing shadow FOREVER. Backfill, delete one
/// row's shadow to force `MigrationCutoverShadowMissing`, confirm the rewind
/// cleared the cursors, then re-backfill + cutover and assert it COMPLETES.
#[test]
fn parallel_cutover_refusal_resets_cursors_and_completes() {
    use rhypedb_schema::{FieldType, ScalarType};
    use std::sync::atomic::{AtomicU8, Ordering};
    use std::sync::Arc;
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir.path())
        .unwrap();
    let mut ids = Vec::new();
    for i in 0..30i64 {
        let mut f = FieldMap::new();
        f.insert("score".into(), Value::I64(i));
        ids.push(db.create("User", f).unwrap().id);
    }
    let i64k = crate::catalog::schema_kind_byte_public(&FieldType::Scalar(ScalarType::I64));
    let f64k = crate::catalog::schema_kind_byte_public(&FieldType::Scalar(ScalarType::F64));
    let converter: crate::catalog::RegisteredConverter = Arc::new(|_o: u64, v: &Value| match v {
        Value::I64(i) => Ok(Value::F64(*i as f64)),
        _ => unreachable!(),
    });
    let degree = 4u8;
    let u = db.next_object_id.load(Ordering::SeqCst);
    let created = crate::catalog::create_migration_plan(
        &db.storage,
        &db.schema,
        "User",
        "score",
        f64k,
        "widen",
        1,
        4,
        Some(degree),
        u, crate::catalog::ErrorPolicy::Stop, false, 0,
    )
    .unwrap();
    let plan_id = created.plan_id;
    let tid = created.type_id;
    let ctrl = AtomicU8::new(crate::catalog::migration_control::RUN);
    let backfill = || {
        crate::catalog::run_parallel_backfill(
            &db.storage, plan_id, tid, degree, u, "User", "score", i64k, f64k, 1, 4, &converter,
            &ctrl, crate::catalog::ErrorPolicy::Stop, false, 0, "widen", None,
        )
    };
    assert_eq!(
        backfill().unwrap(),
        crate::catalog::BackfillDisposition::AllDone
    );

    // Corrupt: strip the shadow from one row so cutover refuses it.
    let victim = ids[ids.len() / 2];
    {
        let key = rhypedb_storage::key::KeyBuilder::object(tid, victim);
        let snap = db.storage.read_snapshot();
        let blob = db.storage.get_at(&snap, &key).unwrap().unwrap();
        let mut fields = crate::object::deserialize_fields(&blob);
        fields.remove("score__shadow");
        fields.remove("score__shadow_cv");
        let mut txn = db.storage.begin_txn();
        db.storage
            .put(&mut txn, &key, crate::object::serialize_fields(&fields))
            .unwrap();
        db.storage.commit(&mut txn).unwrap();
    }

    // Cutover refuses the missing shadow → park_migration_failed_rewind.
    let err = db.run_terminal_pass(plan_id, tid).unwrap_err();
    assert!(matches!(
        err,
        EngineError::MigrationCutoverShadowMissing { .. }
    ));

    // BLOCKER fix: the rewind deleted every c:S: cursor.
    for idx in 0..degree {
        let key = rhypedb_storage::key::KeyBuilder::catalog_partition_cursor(plan_id, idx);
        let txn = db.storage.begin_txn();
        assert!(
            db.storage.get(&txn, &key).unwrap().is_none(),
            "c:S cursor {idx} must be deleted by the rewind"
        );
    }

    // Re-backfill (re-stamps the deleted shadow) then cutover — must COMPLETE
    // (not loop). The full-range re-scan re-converts idempotently.
    assert_eq!(
        backfill().unwrap(),
        crate::catalog::BackfillDisposition::AllDone
    );
    db.run_terminal_pass(plan_id, tid).unwrap();
    assert_eq!(
        db.list_migrations().unwrap()[0].status,
        crate::catalog::MigrationStatus::Completed
    );
}

/// AC2: a parallel plan paused mid-backfill resumes PER-PARTITION across a
/// REOPEN (simulated restart) — each partition continues from its persisted
/// `c:S:` cursor — and every row ends converted exactly once.
#[test]
fn parallel_migration_resumes_per_partition_across_reopen() {
    use rhypedb_schema::{FieldType, ScalarType};
    let dir = tempfile::tempdir().unwrap();
    let plan_id;
    let ids: Vec<u64>;
    {
        let db =
            Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir.path())
                .unwrap();
        // Gated converter so the pause lands mid-backfill deterministically
        // (a partial set of partitions converted → resume must finish them).
        let (started, release) = register_gated_widen(&db);
        let mut v = Vec::new();
        for i in 0..150i64 {
            let mut f = FieldMap::new();
            f.insert("score".into(), Value::I64(i));
            v.push(db.create("User", f).unwrap().id);
        }
        ids = v;
        plan_id = db
            .create_field_type_migration(MigrationPlanSpec {
                type_name: "User".into(),
                field_name: "score".into(),
                target_field_type: FieldType::Scalar(ScalarType::F64),
                converter_name: "widen".into(),
                converter_version: 1,
                chunk_size: 4, ..Default::default()
            })
            .unwrap();
        started.recv().unwrap();
        db.pause_migration(plan_id).unwrap();
        release();
        db.wait_for_migration(plan_id).unwrap();
        assert_ne!(
            db.list_migrations().unwrap()[0].status,
            crate::catalog::MigrationStatus::Completed
        );
        drop(db);
    }
    // Reopen with the TARGET schema (simulated restart); register the
    // converter, then resume — each partition continues from its c:S: cursor.
    let db = Database::open(parse_schema(r#"type User { score: f64 }"#).unwrap(), dir.path())
        .unwrap();
    db.register_converter("widen", 1, |_oid, v| match v {
        Value::I64(i) => Ok(Value::F64(*i as f64)),
        _ => unreachable!(),
    });
    db.resume_field_type_migration(plan_id).unwrap();
    assert_eq!(
        db.list_migrations().unwrap()[0].status,
        crate::catalog::MigrationStatus::Completed
    );
    for (id, i) in ids.iter().zip(0i64..) {
        assert_eq!(
            db.get("User", *id).unwrap().fields.get("score"),
            Some(&Value::F64(i as f64)),
            "row {id} must be converted exactly once across the reopen"
        );
    }
}
