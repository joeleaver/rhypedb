//! Writes while a migration runs: the double-write producer hook, the reader's
//! shadow strip, cascades into a migrating type and cover refresh under the
//! migration write lock.

use rhypedb_schema::parser::parse_schema;

use super::migration_types::is_shadow_sibling_key;
use super::test_support::{named, quiesce_cascade_db, widen_i64_to_f64};
use super::*;

// -----------------------------------------------------------------
// Double-write producer hook + reader strip (isolation tests — the hook is
// exercised directly and the strip via a hand-written shadow blob, so they
// pin the mechanism independent of the live create/update path)
// -----------------------------------------------------------------

fn f64_conv() -> crate::catalog::RegisteredConverter {
    std::sync::Arc::new(|_oid: u64, v: &Value| match v {
        Value::I64(i) => Ok(Value::F64(*i as f64)),
        _ => Ok(Value::F64(0.0)),
    })
}

fn f64_target() -> u8 {
    use rhypedb_schema::{FieldType, ScalarType};
    crate::catalog::schema_kind_byte_public(&FieldType::Scalar(ScalarType::F64))
}

#[test]
fn migrating_field_hook_stamps_shadow_and_cv() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(
        parse_schema(r#"type User { score: i64  name: String }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    let tid = db.resolve_type_id("User").unwrap();
    db.arm_field_hook(
        tid,
        MigratingFieldHook {
            field_name: "score".into(),
            converter: Some(f64_conv()),
            target_kind: f64_target(),
            converter_version: 7,
            plan_id: 1,
        },
    );
    let mut fields = FieldMap::new();
    fields.insert("score".into(), Value::I64(5));
    fields.insert("name".into(), Value::String("x".into()));
    db.apply_migrating_field_hook(tid, "User", 42, &mut fields)
        .unwrap();
    // Source preserved; shadow + cv stamped; unrelated field untouched.
    assert_eq!(fields.get("score"), Some(&Value::I64(5)));
    assert_eq!(fields.get("score__shadow"), Some(&Value::F64(5.0)));
    assert_eq!(fields.get("score__shadow_cv"), Some(&Value::U32(7)));
    assert_eq!(fields.get("name"), Some(&Value::String("x".into())));
}

#[test]
fn migrating_field_hook_fails_closed_when_converter_unresolved() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(
        parse_schema(r#"type User { score: i64 }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    let tid = db.resolve_type_id("User").unwrap();
    db.arm_field_hook(
        tid,
        MigratingFieldHook {
            field_name: "score".into(),
            converter: None, // not registered yet
            target_kind: f64_target(),
            converter_version: 1,
            plan_id: 3,
        },
    );
    let mut fields = FieldMap::new();
    fields.insert("score".into(), Value::I64(5));
    assert!(matches!(
        db.apply_migrating_field_hook(tid, "User", 1, &mut fields),
        Err(EngineError::MigrationFieldConverterUnresolved { plan_id: 3, .. })
    ));
    // No shadow leaked on the fail-closed path.
    assert!(!fields.contains_key("score__shadow"));
}

#[test]
fn migrating_field_hook_skips_null_and_absent_source() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(
        parse_schema(r#"type User { score: i64 }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    let tid = db.resolve_type_id("User").unwrap();
    db.arm_field_hook(
        tid,
        MigratingFieldHook {
            field_name: "score".into(),
            converter: Some(f64_conv()),
            target_kind: f64_target(),
            converter_version: 1,
            plan_id: 1,
        },
    );
    // Null source → no shadow.
    let mut nf = FieldMap::new();
    nf.insert("score".into(), Value::Null);
    db.apply_migrating_field_hook(tid, "User", 1, &mut nf).unwrap();
    assert!(!nf.contains_key("score__shadow"));
    // Field absent from this write → no shadow.
    let mut af = FieldMap::new();
    af.insert("other".into(), Value::I64(1));
    db.apply_migrating_field_hook(tid, "User", 1, &mut af).unwrap();
    assert!(!af.contains_key("score__shadow"));
}

#[test]
fn reader_strips_shadow_siblings() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(
        parse_schema(r#"type User { score: i64 }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    let id = {
        let mut f = FieldMap::new();
        f.insert("score".into(), Value::I64(5));
        db.create("User", f).unwrap().id
    };
    // Hand-write a blob carrying shadow siblings (simulates a double-write).
    let tid = db.resolve_type_id("User").unwrap();
    let mut blob = FieldMap::new();
    blob.insert("score".into(), Value::I64(5));
    blob.insert("score__shadow".into(), Value::F64(5.0));
    blob.insert("score__shadow_cv".into(), Value::U32(1));
    let mut txn = db.storage.begin_txn();
    db.storage
        .put_batch(
            &mut txn,
            &[(
                rhypedb_storage::key::KeyBuilder::object(tid, id),
                crate::object::serialize_fields(&blob),
            )],
        )
        .unwrap();
    db.storage.commit(&mut txn).unwrap();
    // Arm a hook so the strip is active (count > 0).
    db.arm_field_hook(
        tid,
        MigratingFieldHook {
            field_name: "score".into(),
            converter: Some(f64_conv()),
            target_kind: f64_target(),
            converter_version: 1,
            plan_id: 1,
        },
    );
    // get() and get_many() must NOT expose the shadow siblings.
    let obj = db.get("User", id).unwrap();
    assert_eq!(obj.fields.get("score"), Some(&Value::I64(5)));
    assert!(!obj.fields.contains_key("score__shadow"));
    assert!(!obj.fields.contains_key("score__shadow_cv"));
    let many = db.get_many("User", &[id]).unwrap();
    assert_eq!(many.len(), 1);
    assert!(!many[0].fields.contains_key("score__shadow"));
    assert!(!many[0].fields.contains_key("score__shadow_cv"));
}

/// Card 2d: live writes to a migrating type PROCEED (no quiesce). The
/// double-write hook stamps a converted shadow on each create/update, the
/// backfill worker skips those already-shadowed rows, and the cutover
/// promotes everything — so a row written DURING the migration ends at the
/// target with its latest value.
#[test]
fn writes_proceed_and_double_write_during_migration() {
    use rhypedb_schema::{FieldType, ScalarType};
    use std::sync::Arc;
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(
        parse_schema(r#"type User { score: i64 }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    db.register_converter("widen", 1, widen_i64_to_f64("User.score"));
    let mut ids = Vec::new();
    for i in 0..4i64 {
        let mut f = FieldMap::new();
        f.insert("score".into(), Value::I64(i));
        ids.push(db.create("User", f).unwrap().id);
    }
    // Begin a migration (plan + hook armed) but do NOT cut over yet.
    let target =
        crate::catalog::schema_kind_byte_public(&FieldType::Scalar(ScalarType::F64));
    let converter: crate::catalog::RegisteredConverter =
        Arc::new(widen_i64_to_f64("User.score"));
    let created = crate::catalog::create_migration_plan(
        &db.storage, &db.schema, "User", "score", target, "widen", 1, 16, None, 0, crate::catalog::ErrorPolicy::Stop, false, 0,
    )
    .unwrap();
    db.arm_field_hook(
        created.type_id,
        MigratingFieldHook {
            field_name: "score".into(),
            converter: Some(Arc::clone(&converter)),
            target_kind: target,
            converter_version: 1,
            plan_id: created.plan_id,
        },
    );

    // Live writes mid-migration PROCEED + double-write a shadow; the
    // returned Object is shadow-free.
    let live_created = {
        let mut f = FieldMap::new();
        f.insert("score".into(), Value::I64(100));
        let obj = db.create("User", f).unwrap();
        assert!(obj.fields.keys().all(|k| !is_shadow_sibling_key(k)));
        obj.id
    };
    {
        let mut f = FieldMap::new();
        f.insert("score".into(), Value::I64(999));
        let obj = db.update("User", ids[0], f).unwrap();
        assert!(obj.fields.keys().all(|k| !is_shadow_sibling_key(k)));
    }

    // Backfill the remaining rows + cut over.
    crate::catalog::run_migration_chunks(&db.storage, created.plan_id, &converter).unwrap();
    db.run_terminal_pass(created.plan_id, created.type_id).unwrap();
    drop(db);

    let db2 = Database::open(
        parse_schema(r#"type User { score: f64 }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    // Live-updated row reflects the NEW value, converted.
    assert!(matches!(
        db2.get("User", ids[0]).unwrap().fields.get("score"),
        Some(Value::F64(f)) if *f == 999.0
    ));
    // Live-created row converted.
    assert!(matches!(
        db2.get("User", live_created).unwrap().fields.get("score"),
        Some(Value::F64(f)) if *f == 100.0
    ));
    // Untouched originals converted.
    for (id, i) in ids[1..].iter().zip(1i64..) {
        assert!(matches!(
            db2.get("User", *id).unwrap().fields.get("score"),
            Some(Value::F64(f)) if *f == i as f64
        ));
    }
}

/// Card 2d open-to-register window: a write that TOUCHES a migrating field
/// whose converter is unresolved FAILS CLOSED — never lands a source-only
/// value the cutover would later refuse. A write that doesn't touch the
/// migrating field proceeds.
#[test]
fn write_to_migrating_field_with_unresolved_converter_fails_closed() {
    use rhypedb_schema::{FieldType, ScalarType};
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(
        parse_schema(r#"type User { score: i64  tag: String }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    let target =
        crate::catalog::schema_kind_byte_public(&FieldType::Scalar(ScalarType::F64));
    let created = crate::catalog::create_migration_plan(
        &db.storage, &db.schema, "User", "score", target, "widen", 1, 16, None, 0, crate::catalog::ErrorPolicy::Stop, false, 0,
    )
    .unwrap();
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
    let mut f = FieldMap::new();
    f.insert("score".into(), Value::I64(5));
    assert!(matches!(
        db.create("User", f),
        Err(EngineError::MigrationFieldConverterUnresolved { .. })
    ));
    let mut f = FieldMap::new();
    f.insert("tag".into(), Value::String("ok".into()));
    assert!(db.create("User", f).is_ok());
}

/// Card 2d: a delete (incl. a cascade) into a migrating type is now ALLOWED
/// — the object and any `<field>__shadow` siblings drop together.
#[test]
fn delete_cascade_into_migrating_type_proceeds() {
    let (db, _dir) = quiesce_cascade_db();
    let alice = db.create("User", named("Alice")).unwrap();
    let mut pf = FieldMap::new();
    pf.insert("title".into(), Value::String("Hello".into()));
    let post = db.create("Post", pf).unwrap();
    db.link("Post", post.id, "author", alice.id, None).unwrap();

    // Arm a migration hook on the CHILD (Post). Deleting the PARENT (User)
    // cascades into Post — under card 1 this was rejected; under 2d it
    // proceeds and removes BOTH objects. (delete drops the whole blob, so
    // it never invokes the hook's converter.)
    let post_tid = db.resolve_type_id("Post").unwrap();
    db.arm_field_hook(
        post_tid,
        MigratingFieldHook {
            field_name: "title".into(),
            converter: None,
            target_kind: crate::catalog::schema_kind_byte_public(
                &rhypedb_schema::FieldType::Scalar(rhypedb_schema::ScalarType::Bytes),
            ),
            converter_version: 1,
            plan_id: 9,
        },
    );
    db.delete("User", alice.id).unwrap();
    assert!(matches!(
        db.get("User", alice.id),
        Err(EngineError::ObjectNotFound { .. })
    ));
    assert!(matches!(
        db.get("Post", post.id),
        Err(EngineError::ObjectNotFound { .. })
    ));
}

/// Card 2d regression (review #1/#2): the background cover-refresh worker
/// MUST take `migration_lock.read()`, so the cutover's
/// `migration_lock.write()` pass mutually excludes it. Without the lock a
/// refresh racing the cutover could bake a `<field>__shadow` into a cover
/// (disarm between blob-read and strip-decision) or stamp a post-bump
/// `cover_v` onto a stale blob (defeating the cutover generation-bump).
/// Deterministic lock-discipline check: while a `write()` guard is held the
/// worker call must BLOCK; it completes only once the guard drops.
#[test]
fn cover_refresh_excluded_under_migration_write_lock() {
    use std::sync::mpsc;
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(
        parse_schema(r#"type User { name: String }"#).unwrap(),
        dir.path(),
    )
    .unwrap();
    let tid = db.resolve_type_id("User").unwrap();
    let guard = db.migration_lock.write();
    let (tx, rx) = mpsc::channel();
    let db2 = Arc::clone(&db);
    let handle = std::thread::spawn(move || {
        tx.send(()).unwrap(); // signal: about to take migration_lock.read()
        db2.refresh_covers_for_target(tid, 1)
    });
    rx.recv().unwrap();
    std::thread::sleep(std::time::Duration::from_millis(100));
    assert!(
        !handle.is_finished(),
        "cover-refresh ran while migration_lock.write() was held — it must take migration_lock.read()"
    );
    drop(guard);
    handle.join().unwrap().unwrap();
}
