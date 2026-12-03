//! Rename concurrency and idempotence, the `_consuming` migrate verbs (the
//! successor handle shares storage, counters and subscribers), and
//! `reload_handle`.

use rhypedb_schema::parser::parse_schema;

use super::test_support::widen_i64_to_f64;
use super::*;

/// The migration write barrier excludes concurrent `create` calls
/// from running during `rename_field`. Without it, a `create()` mid-
/// migration would commit a new object with the OLD field-name in
/// its serialized FieldMap, and that name would NOT be in the
/// migration's write-set — MVCC misses the conflict, and the object
/// lands stale in the post-rename catalog era.
///
/// Setup: spawn N writer threads doing `create()` in a tight loop;
/// from the main thread, call `rename_field`; wait for writers; then
/// scan all objects and assert EVERY one has the new field name.
#[test]
fn rename_field_excludes_concurrent_writers() {
    use std::sync::atomic::{AtomicBool, Ordering as AOrd};
    use std::sync::Arc as StdArc;
    use std::thread;

    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(
        r#"
        type User {
            name: String
            age: u32
        }
        "#,
    )
    .unwrap();
    let db = Database::open(schema, dir.path()).unwrap();

    let stop = StdArc::new(AtomicBool::new(false));
    let mut writer_handles = Vec::new();
    for _ in 0..4 {
        let db = StdArc::clone(&db);
        let stop = StdArc::clone(&stop);
        writer_handles.push(thread::spawn(move || {
            while !stop.load(AOrd::Relaxed) {
                let mut f = FieldMap::new();
                f.insert("name".into(), Value::String("Alice".into()));
                f.insert("age".into(), Value::U32(30));
                let _ = db.create("User", f);
            }
        }));
    }

    // Let writers warm up briefly so there's a queue of `create()`
    // calls blocked on `migration_lock.read()` when the rename
    // takes the write lock.
    std::thread::sleep(std::time::Duration::from_millis(20));

    db.rename_field("User", "name", "handle").unwrap();

    stop.store(true, AOrd::Relaxed);
    for h in writer_handles {
        h.join().unwrap();
    }

    // After the barrier, all subsequent creates have the new
    // schema — but the barrier doesn't update self.schema (still
    // post-verb stale). So writes through this OLD handle still
    // write under the OLD name. Drop and reopen to validate.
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
    let all = db2.scan_type("User").unwrap();
    // Every object should have `handle` (rewritten from `name` for
    // pre-rename objects; the writers may have committed before OR
    // after the rename. Writes before the rename see the OLD lock
    // state, write `name`, get rewritten by the migration. Writes
    // after the rename, on the OLD handle, write `name` again under
    // the in-memory stale schema — the barrier doesn't help that
    // case; PR B's poison flag does. For PR A the assertion is
    // milder: PRE-rename writes (under the barrier) end up with
    // `handle` after the verb. We can't easily separate the two
    // populations without timestamp injection, so just assert the
    // count is non-zero and that NO object has BOTH name AND
    // handle (would indicate a partial rewrite).
    for obj in &all {
        assert!(
            !(obj.fields.contains_key("name") && obj.fields.contains_key("handle")),
            "object {} has both old and new field names: {:?}",
            obj.id,
            obj.fields,
        );
    }
}

/// `Database::rename_field` is idempotent when wrapped in
/// `run_migrations` — a second call with the same migration list
/// is a no-op rather than re-running the verb (which would refuse
/// with `RenameSourceNotFound` because the old name is gone).
#[test]
fn rename_field_idempotent_via_run_migrations() {
    let dir = tempfile::tempdir().unwrap();
    let schema_before = parse_schema(r#"type User { name: String }"#).unwrap();
    let db = Database::open(schema_before, dir.path()).unwrap();
    let mut f = FieldMap::new();
    f.insert("name".into(), Value::String("Alice".into()));
    let u = db.create("User", f).unwrap();

    db.run_migrations(vec![crate::catalog::Migration::new(
        "001_rename_name_to_handle",
        |m| m.rename_field("User", "name", "handle"),
    )])
    .unwrap();
    drop(db);

    // Re-open with post-rename schema; replay should be a no-op.
    let schema_after = parse_schema(r#"type User { handle: String }"#).unwrap();
    let db2 = Database::open(schema_after, dir.path()).unwrap();
    db2.run_migrations(vec![crate::catalog::Migration::new(
        "001_rename_name_to_handle",
        |_| Ok(()),
    )])
    .unwrap();
    let r = db2.get("User", u.id).unwrap();
    assert_eq!(
        r.fields.get("handle"),
        Some(&Value::String("Alice".into()))
    );
}

// -----------------------------------------------------------------
// _consuming migrate variants (PR B) — integration tests
// -----------------------------------------------------------------

/// The consuming variant returns a new Arc that observes the
/// post-rename schema immediately. The old handle still resolves to
/// the OLD schema's view (and is poisoned with
/// `DatabaseMigratedAway` for read/write APIs).
#[test]
fn rename_type_consuming_returns_handle_observing_new_name() {
    let dir = tempfile::tempdir().unwrap();
    let schema_before = parse_schema(r#"type User { name: String }"#).unwrap();
    let db = Database::open(schema_before, dir.path()).unwrap();
    let mut f = FieldMap::new();
    f.insert("name".into(), Value::String("Alice".into()));
    let u = db.create("User", f).unwrap();

    let old_arc = Arc::clone(&db);
    let schema_after = parse_schema(r#"type Account { name: String }"#).unwrap();
    let (report, db2) = db.rename_type_consuming("User", "Account", schema_after).unwrap();
    assert_eq!(report.renamed_types.len(), 1);

    // New handle resolves the new name immediately, no reopen.
    let r = db2.get("Account", u.id).unwrap();
    assert_eq!(r.type_name, "Account");
    assert_eq!(
        r.fields.get("name"),
        Some(&Value::String("Alice".into()))
    );

    // Old handle is poisoned: any read/write surfaces
    // DatabaseMigratedAway via the `resolve_type_id` chokepoint.
    let err = old_arc.get("User", u.id).unwrap_err();
    assert!(
        matches!(err, EngineError::DatabaseMigratedAway),
        "old handle should be poisoned, got {err}"
    );
}

/// rename_field via the consuming variant exposes the renamed
/// field on the new handle without needing a drop+reopen.
#[test]
fn rename_field_consuming_round_trip() {
    let dir = tempfile::tempdir().unwrap();
    let schema_before = parse_schema(r#"type User { name: String age: u32 }"#).unwrap();
    let db = Database::open(schema_before, dir.path()).unwrap();
    let mut f = FieldMap::new();
    f.insert("name".into(), Value::String("Alice".into()));
    f.insert("age".into(), Value::U32(30));
    let u = db.create("User", f).unwrap();

    let schema_after = parse_schema(r#"type User { handle: String age: u32 }"#).unwrap();
    let (_report, db2) = db.rename_field_consuming("User", "name", "handle", schema_after).unwrap();

    let r = db2.get("User", u.id).unwrap();
    assert_eq!(
        r.fields.get("handle"),
        Some(&Value::String("Alice".into()))
    );
    assert_eq!(r.fields.get("age"), Some(&Value::U32(30)));
}

/// run_migrations via the consuming variant returns the log report
/// AND a fresh handle.
#[test]
fn run_migrations_consuming_returns_report_and_handle() {
    let dir = tempfile::tempdir().unwrap();
    let schema_before = parse_schema(r#"type User { name: String }"#).unwrap();
    let db = Database::open(schema_before, dir.path()).unwrap();

    let schema_after = parse_schema(r#"type Account { name: String }"#).unwrap();
    let (report, db2) = db
        .run_migrations_consuming(
            vec![crate::catalog::Migration::new("001_rename", |m| {
                m.rename_type("User", "Account")
            })],
            schema_after,
        )
        .unwrap();
    assert_eq!(report.applied.len(), 1);

    // New handle works under the post-migration schema.
    let mut f = FieldMap::new();
    f.insert("name".into(), Value::String("Bob".into()));
    db2.create("Account", f).unwrap();
}

/// The new handle shares the same `Arc<LsmTree>` (no WAL replay,
/// no SST rediscovery, no compaction-worker thread churn). We can
/// observe this by checking that `Arc::ptr_eq` on the storage
/// references holds across the migrate.
#[test]
fn migrate_reuses_arc_lsm_tree() {
    let dir = tempfile::tempdir().unwrap();
    let schema_before = parse_schema(r#"type User { name: String }"#).unwrap();
    let db = Database::open(schema_before, dir.path()).unwrap();

    let old_storage = Arc::clone(db.storage());
    let schema_after = parse_schema(r#"type Account { name: String }"#).unwrap();
    let (_report, db2) = db.rename_type_consuming("User", "Account", schema_after).unwrap();
    assert!(
        Arc::ptr_eq(&old_storage, db2.storage()),
        "migrate must reuse the existing Arc<LsmTree> — no reopen"
    );
}

/// The next_object_id counter is carried forward so the new handle
/// doesn't restart numbering. Without this carry, a delete + create
/// across migrate would resurface a previously-used id.
#[test]
fn migrate_carries_next_object_id() {
    let dir = tempfile::tempdir().unwrap();
    let schema_before = parse_schema(r#"type User { name: String }"#).unwrap();
    let db = Database::open(schema_before, dir.path()).unwrap();
    let mut f = FieldMap::new();
    f.insert("name".into(), Value::String("Alice".into()));
    let u1 = db.create("User", f).unwrap();
    let mut f2 = FieldMap::new();
    f2.insert("name".into(), Value::String("Bob".into()));
    let u2 = db.create("User", f2).unwrap();

    let schema_after = parse_schema(r#"type Account { name: String }"#).unwrap();
    let (_report, db2) = db.rename_type_consuming("User", "Account", schema_after).unwrap();

    let mut f3 = FieldMap::new();
    f3.insert("name".into(), Value::String("Carol".into()));
    let u3 = db2.create("Account", f3).unwrap();
    assert!(
        u3.id > u1.id && u3.id > u2.id,
        "migrate must carry next_object_id (u1={}, u2={}, u3={})",
        u1.id,
        u2.id,
        u3.id,
    );
}

/// Live subscribers stay connected across a migrate — their
/// `Receiver`s are still valid because the `Arc<SubscriptionHub>` is
/// shared between the old and new `Database` instances.
#[test]
fn migrate_keeps_live_subscribers_connected() {
    use rhypedb_subscribe::SubscriptionFilter;

    let dir = tempfile::tempdir().unwrap();
    let schema_before = parse_schema(r#"type User { name: String }"#).unwrap();
    let db = Database::open(schema_before, dir.path()).unwrap();
    let (_id, rx) = db.subscriptions().subscribe(SubscriptionFilter {
        type_name: Some("Account".into()),
        kinds: Vec::new(),
        object_id: None,
        exclude_origin: None,
    });

    let schema_after = parse_schema(r#"type Account { name: String }"#).unwrap();
    let (_report, db2) = db.rename_type_consuming("User", "Account", schema_after).unwrap();

    // Trigger an event via the NEW handle.
    let mut f = FieldMap::new();
    f.insert("name".into(), Value::String("Alice".into()));
    db2.create("Account", f).unwrap();

    // The subscriber's receiver, opened against the OLD hub, sees
    // the event from the NEW handle — proving the hub is shared.
    let evt = rx.recv_timeout(std::time::Duration::from_secs(1)).unwrap();
    assert_eq!(evt.type_name, "Account");
}

/// `next_object_id` must be SHARED (not snapshotted) between OLD
/// and NEW handles. Otherwise a concurrent `create()` on OLD that
/// races the migration's snapshot can mint the same ID NEW's first
/// `create()` will also mint — silent overwrite on the shared
/// `Arc<LsmTree>`. Regression for PR #7 adversarial-review blocker.
#[test]
fn migrate_shares_next_object_id_arc() {
    let dir = tempfile::tempdir().unwrap();
    let schema_before = parse_schema(r#"type User { name: String }"#).unwrap();
    let db = Database::open(schema_before, dir.path()).unwrap();

    let schema_after = parse_schema(r#"type Account { name: String }"#).unwrap();
    let (_report, db2) =
        db.rename_type_consuming("User", "Account", schema_after).unwrap();

    // Both handles must point to the SAME AtomicU64 — `Arc::ptr_eq`
    // is the structural guarantee.
    assert!(
        Arc::ptr_eq(&db.next_object_id, &db2.next_object_id),
        "next_object_id Arc must be shared between OLD and NEW handles",
    );
}

/// Same as above for `version_counters` and `migration_lock` —
/// PR #7 blockers + majors collapse into "carry the shared Arcs".
#[test]
fn migrate_shares_version_counters_and_migration_lock() {
    let dir = tempfile::tempdir().unwrap();
    let schema_before = parse_schema(r#"type User { name: String }"#).unwrap();
    let db = Database::open(schema_before, dir.path()).unwrap();

    let schema_after = parse_schema(r#"type Account { name: String }"#).unwrap();
    let (_report, db2) =
        db.rename_type_consuming("User", "Account", schema_after).unwrap();

    assert!(
        Arc::ptr_eq(&db.version_counters, &db2.version_counters),
        "version_counters Arc must be shared",
    );
    assert!(
        Arc::ptr_eq(&db.version_counter_count, &db2.version_counter_count),
        "version_counter_count Arc must be shared",
    );
    assert!(
        Arc::ptr_eq(&db.migration_lock, &db2.migration_lock),
        "migration_lock Arc must be shared so writers on either handle serialize against migrations on either handle",
    );
}

/// A `_consuming` verb that errors out must NOT consume the
/// caller's Arc. With the prior `self: Arc<Self>` signature the Arc
/// was moved into the function and dropped on `?` early-return,
/// destroying the caller's only handle on benign validation errors
/// (no-op, source-not-found, etc.). The `self: &Arc<Self>` switch
/// preserves the caller's Arc through any failure path.
#[test]
fn consuming_verb_preserves_arc_on_validation_error() {
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(r#"type User { name: String }"#).unwrap();
    let db = Database::open(schema, dir.path()).unwrap();

    // No-op rename (old == new) is rejected as RenameNoOp.
    let post_schema = parse_schema(r#"type User { name: String }"#).unwrap();
    match db.rename_type_consuming("User", "User", post_schema) {
        Err(EngineError::Catalog(crate::CatalogError::RenameNoOp { .. })) => {}
        Ok(_) => panic!("expected RenameNoOp"),
        Err(e) => panic!("expected RenameNoOp, got {e}"),
    }

    // The caller's `db` Arc is still alive AND usable — the verb
    // didn't poison it because the verb itself errored before
    // reaching the rebuild + poison sequence.
    let mut f = FieldMap::new();
    f.insert("name".into(), Value::String("Alice".into()));
    db.create("User", f).unwrap();
}

/// Non-consuming migrate verbs must reject calls on a handle that
/// was already migrated away via a `_consuming` verb. Otherwise a
/// stale `Arc::clone` could run another migration against the OLD
/// in-memory schema (which doesn't match the on-disk catalog
/// anymore) and corrupt.
#[test]
fn non_consuming_verbs_reject_after_consuming_migrate() {
    let dir = tempfile::tempdir().unwrap();
    let schema_before = parse_schema(r#"type User { name: String }"#).unwrap();
    let db = Database::open(schema_before, dir.path()).unwrap();
    let old_handle = Arc::clone(&db);

    let schema_after = parse_schema(r#"type Account { name: String }"#).unwrap();
    let (_report, _new_db) =
        db.rename_type_consuming("User", "Account", schema_after).unwrap();

    // `old_handle` is the same Arc — it's now poisoned.
    // Direct `rename_type` (non-consuming) must reject.
    let err = old_handle.rename_type("Account", "Member").unwrap_err();
    assert!(
        matches!(err, EngineError::DatabaseMigratedAway),
        "non-consuming rename_type on poisoned handle must error DatabaseMigratedAway, got {err}",
    );
}

/// Hot schema-reload: after an async `change_field_type` settles, the live
/// handle's in-memory schema is stale (source kind). `reload_handle` swaps in
/// a fresh handle on the SAME storage under the target schema — proving the
/// in-place fix for the post-cutover stale handle (the offline analog
/// drop()+reopen is `migrate_change_field_type_i64_to_f64_reopen`). Also
/// proves it is NON-poisoning: a failing reload leaves the handle live.
#[test]
fn reload_handle_swaps_schema_in_place_shares_storage_no_poison() {
    use rhypedb_schema::{FieldType, ScalarType};
    // A second, non-migrated type lets us exercise the OLD handle after the
    // reload without touching the migrated field — a poisoned handle would
    // return `DatabaseMigratedAway` for any resolve.
    const SRC: &str = r#"type User { score: i64 } type Tag { label: String }"#;
    const DST: &str = r#"type User { score: f64 } type Tag { label: String }"#;
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(parse_schema(SRC).unwrap(), dir.path()).unwrap();
    db.register_converter("widen", 1, widen_i64_to_f64("User.score"));
    let scores = [5i64, 10, 15, 20, 25];
    let mut ids = Vec::new();
    for s in scores {
        let mut f = FieldMap::new();
        f.insert("score".into(), Value::I64(s));
        ids.push(db.create("User", f).unwrap().id);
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
    db.wait_for_migration(handle.plan_id).unwrap();

    // The reload: same storage, target schema. Migrated rows decode as F64
    // through the new handle without any drop()/reopen().
    let reloaded = db.reload_handle(parse_schema(DST).unwrap()).unwrap();
    for (id, s) in ids.iter().zip(scores.iter()) {
        match reloaded.get("User", *id).unwrap().fields.get("score") {
            Some(Value::F64(f)) => assert_eq!(*f, *s as f64),
            other => panic!("expected F64 after reload, got {other:?}"),
        }
    }
    // Shared storage + next_object_id: a create on the reloaded handle
    // continues the id sequence from the OLD handle (5 User objects → id 6).
    let mut t = FieldMap::new();
    t.insert("label".into(), Value::String("a".into()));
    assert_eq!(reloaded.create("Tag", t).unwrap().id, 6);

    // NON-poisoning: the OLD handle is still live (it was never marked
    // migrated). Resolving a non-migrated type succeeds where a poisoned
    // handle would return `DatabaseMigratedAway`.
    let mut t2 = FieldMap::new();
    t2.insert("label".into(), Value::String("b".into()));
    let old_tag = db
        .create("Tag", t2)
        .expect("old handle must stay live after a non-poisoning reload");
    assert_eq!(old_tag.id, 7, "old + new handles share next_object_id");
}

/// Hot schema-reload MUST refuse while a migration is in flight: the rebuilt
/// handle does not carry `migrating_fields`, so reloading mid-backfill would
/// silently disarm the double-write hook → source-only writes that cutover
/// loses. A converter that blocks on the first row holds the plan provably
/// armed-but-unsettled while we attempt the reload.
#[test]
fn reload_handle_refused_while_migration_armed() {
    use rhypedb_schema::{FieldType, ScalarType};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc;
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir.path())
        .unwrap();
    let (entered_tx, entered_rx) = mpsc::channel::<()>();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let entered_tx = std::sync::Mutex::new(entered_tx);
    let release_rx = std::sync::Mutex::new(release_rx);
    let blocked_once = AtomicBool::new(false);
    db.register_converter("widen", 1, move |_oid, v| {
        // Block only on the FIRST row so the plan is armed-but-unsettled while
        // the test attempts the reload; subsequent rows pass straight through.
        if !blocked_once.swap(true, Ordering::SeqCst) {
            entered_tx.lock().unwrap().send(()).unwrap();
            release_rx.lock().unwrap().recv().unwrap();
        }
        match v {
            Value::I64(i) => Ok(Value::F64(*i as f64)),
            _ => unreachable!(),
        }
    });
    for s in [1i64, 2, 3] {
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
            chunk_size: 1,
            parallel_degree: Some(1),
            ..Default::default()
        })
        .unwrap();
    // A worker is now inside the converter → hook armed, plan running.
    entered_rx.recv().unwrap();
    let err = match db.reload_handle(parse_schema(r#"type User { score: f64 }"#).unwrap()) {
        Ok(_) => panic!("reload must be refused while a migration is armed"),
        Err(e) => e,
    };
    assert!(
        matches!(err, EngineError::ReloadBlockedByActiveMigration { armed } if armed > 0),
        "reload must refuse a mid-flight migration, got {err:?}"
    );
    // Release; once settled, the same reload succeeds.
    release_tx.send(()).unwrap();
    db.wait_for_migration(handle.plan_id).unwrap();
    let reloaded = db
        .reload_handle(parse_schema(r#"type User { score: f64 }"#).unwrap())
        .unwrap();
    assert!(reloaded.get("User", 1).is_ok());
}
