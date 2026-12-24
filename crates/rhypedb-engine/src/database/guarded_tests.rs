//! Guarded writes (`update_if` / `delete_if` / `link_if` / `unlink_if`) are
//! compare-and-set on the object's current committed version.
//!
//! The race they close: a filter matched the object on an older snapshot, and
//! another writer committed before the guarded write ran. These tests replay
//! it deterministically by committing the competing write from INSIDE the
//! guard, i.e. after the guarded attempt took its snapshot and read the object
//! but before it commits. That attempt must then fail its commit and be
//! retried on a fresh read, where the guard sees the competing write.

use std::cell::Cell;
use std::time::Duration;

use super::*;
use std::path::Path;
use rhypedb_schema::parser::parse_schema;

fn open(dir: &Path) -> Arc<Database> {
    let schema = parse_schema(
        r#"
        type Account {
            step: u64
            peers: [Account]
        }
        "#,
    )
    .unwrap();
    Database::open(schema, dir).unwrap()
}

fn step_fields(step: u64) -> FieldMap {
    let mut f = FieldMap::new();
    f.insert("step".into(), Value::U64(step));
    f
}

fn create(db: &Database, step: u64) -> u64 {
    db.create("Account", step_fields(step)).unwrap().id
}

fn step_of(db: &Database, id: u64) -> u64 {
    let mut obj = db.get("Account", id).unwrap();
    obj.ensure_fields_deserialized();
    match obj.fields.get("step") {
        Some(Value::U64(s)) => *s,
        other => panic!("unexpected step {other:?}"),
    }
}

fn step_is(want: u64) -> impl Fn(&GuardView<'_>) -> bool {
    move |v| v.fields().get("step") == Some(&Value::U64(want))
}

/// A guard for `step == want` that, on its FIRST call only, commits
/// `step = competing` to `id` first: the write lands after the guarded
/// attempt's snapshot, exactly the stale-filter race.
fn racing_guard(
    db: &Database,
    id: u64,
    want: u64,
    competing: u64,
) -> impl Fn(&GuardView<'_>) -> bool {
    let raced = Cell::new(false);
    move |v| {
        if !raced.replace(true) {
            db.update("Account", id, step_fields(competing)).unwrap();
        }
        v.fields().get("step") == Some(&Value::U64(want))
    }
}

#[test]
fn update_if_applies_when_the_guard_accepts() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let id = create(&db, 0);
    let out = db
        .update_if("Account", id, &step_fields(1), None, &step_is(0))
        .unwrap();
    assert_eq!(out.map(|o| o.id), Some(id));
    assert_eq!(step_of(&db, id), 1);
}

#[test]
fn update_if_skips_a_rejected_or_missing_object() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let id = create(&db, 3);
    assert!(
        db.update_if("Account", id, &step_fields(9), None, &step_is(0))
            .unwrap()
            .is_none()
    );
    assert_eq!(step_of(&db, id), 3);
    assert_eq!(
        db.object_version("Account", id),
        1,
        "a skipped update must not bump the generation"
    );
    // A missing object no longer matches: skipped, not ObjectNotFound...
    assert!(
        db.update_if("Account", 9_999, &step_fields(1), None, &|_| true)
            .unwrap()
            .is_none()
    );
    // ...while the unguarded update keeps its contract.
    assert!(matches!(
        db.update("Account", 9_999, step_fields(1)),
        Err(EngineError::ObjectNotFound { .. })
    ));
}

#[test]
fn update_if_rechecks_after_a_competing_commit() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let id = create(&db, 0);
    let guard = racing_guard(&db, id, 0, 5);
    let out = db
        .update_if("Account", id, &step_fields(1), None, &guard)
        .unwrap();
    assert!(out.is_none(), "the guard matched a stale version: {out:?}");
    assert_eq!(step_of(&db, id), 5, "the competing write must survive");
}

#[test]
fn update_if_applies_when_the_row_still_matches_after_a_conflict() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let id = create(&db, 0);
    // The competing write keeps `step == 0`: the retry still matches, so the
    // guarded update applies on top of it.
    let guard = racing_guard(&db, id, 0, 0);
    assert!(
        db.update_if("Account", id, &step_fields(1), None, &guard)
            .unwrap()
            .is_some()
    );
    assert_eq!(step_of(&db, id), 1);
}

#[test]
fn update_if_gives_up_after_bounded_conflicts() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let id = create(&db, 0);
    let calls = Cell::new(0usize);
    // Every attempt loses to a fresh competing commit that keeps the guard true.
    let guard = |v: &GuardView<'_>| {
        calls.set(calls.get() + 1);
        db.update("Account", id, step_fields(0)).unwrap();
        v.fields().get("step") == Some(&Value::U64(0))
    };
    let out = db.update_if("Account", id, &step_fields(1), None, &guard);
    assert!(matches!(out, Err(EngineError::WriteConflict)), "{out:?}");
    assert_eq!(calls.get(), guarded::MAX_GUARDED_ATTEMPTS);
    assert_eq!(step_of(&db, id), 0);
}

#[test]
fn delete_if_rechecks_after_a_competing_commit() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let id = create(&db, 0);
    assert!(!db.delete_if("Account", id, None, &step_is(7)).unwrap());
    let guard = racing_guard(&db, id, 0, 5);
    assert!(!db.delete_if("Account", id, None, &guard).unwrap());
    assert_eq!(step_of(&db, id), 5, "deleted on a stale match");
    assert!(db.delete_if("Account", id, None, &step_is(5)).unwrap());
    assert!(db.get("Account", id).is_err());
    // Gone: a second guarded delete is a clean no-op.
    assert!(!db.delete_if("Account", id, None, &|_| true).unwrap());
}

#[test]
fn link_if_rechecks_the_source_after_a_competing_commit() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let id = create(&db, 0);
    let peer = create(&db, 0);
    // A link does not write the source's blob: only the read guard on it makes
    // the competing update conflict with this link.
    let guard = racing_guard(&db, id, 0, 5);
    assert!(
        !db.link_if("Account", id, "peers", peer, None, None, &guard)
            .unwrap()
    );
    assert!(db.get_links("Account", id, "peers").unwrap().is_empty());
    assert!(
        db.link_if("Account", id, "peers", peer, None, None, &step_is(5))
            .unwrap()
    );
    assert_eq!(db.get_links("Account", id, "peers").unwrap().len(), 1);
    // A missing target is still an error, not a skip.
    assert!(matches!(
        db.link_if("Account", id, "peers", 9_999, None, None, &|_| true),
        Err(EngineError::ObjectNotFound { .. })
    ));
}

#[test]
fn unlink_if_rechecks_the_source_after_a_competing_commit() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let id = create(&db, 0);
    let peer = create(&db, 0);
    db.link("Account", id, "peers", peer, None).unwrap();
    let guard = racing_guard(&db, id, 0, 5);
    assert!(!db.unlink_if("Account", id, "peers", peer, None, &guard).unwrap());
    assert_eq!(db.get_links("Account", id, "peers").unwrap().len(), 1);
    assert!(
        db.unlink_if("Account", id, "peers", peer, None, &step_is(5))
            .unwrap()
    );
    assert!(db.get_links("Account", id, "peers").unwrap().is_empty());
}

fn gate(max_wait: Duration) -> guarded::RetryGate {
    guarded::RetryGate { max_wait, ..Default::default() }
}

/// Far longer than a test takes unless something waits that should not.
const FOR_EVER: Duration = Duration::from_secs(20);

/// Fails `losses` times and then does `last`. Returns how often it was tried.
fn losing(gate: &guarded::RetryGate, losses: usize, last: &dyn Fn()) -> usize {
    let mut tries = 0;
    guarded::retry_on_conflict(gate, || {
        tries += 1;
        if tries <= losses {
            return Err(EngineError::WriteConflict);
        }
        last();
        Ok(())
    })
    .unwrap();
    tries
}

/// Writes are tried side by side, until one has lost too often: it waits for
/// those under way, and then nobody else is tried until it is done.
#[test]
fn a_write_that_keeps_losing_is_tried_alone() {
    use std::sync::mpsc::channel;
    const SOON: Duration = Duration::from_millis(200);
    let gate = gate(FOR_EVER);
    let (first_in, first_is_in) = channel();
    let (let_first_go, first_may_go) = channel::<()>();
    let (loser_in, loser_is_in) = channel();
    let (let_loser_go, loser_may_go) = channel::<()>();
    let (last_in, last_is_in) = channel();
    std::thread::scope(|s| {
        let gate = &gate;
        s.spawn(move || {
            losing(gate, guarded::TRIES_AMONG_OTHERS - 1, &|| {
                first_in.send(()).unwrap();
                first_may_go.recv_timeout(FOR_EVER).unwrap();
            })
        });
        first_is_in.recv().unwrap();
        // Beside the first one, which is still under way.
        assert_eq!(losing(gate, 1, &|| ()), 2);
        s.spawn(move || {
            // Not its thread's first write: that one left nothing behind.
            losing(gate, 0, &|| ());
            losing(gate, guarded::TRIES_AMONG_OTHERS, &|| {
                loser_in.send(()).unwrap();
                loser_may_go.recv_timeout(FOR_EVER).unwrap();
            })
        });
        loser_is_in.recv_timeout(SOON).expect_err("it did not wait for the first");
        let_first_go.send(()).unwrap();
        loser_is_in.recv().unwrap();
        s.spawn(move || losing(gate, 0, &|| last_in.send(()).unwrap()));
        last_is_in.recv_timeout(SOON).expect_err("the loser was not alone");
        let_loser_go.send(()).unwrap();
        last_is_in.recv().unwrap();
    });
}

/// The wait has an end, should the write that goes alone wait for this one.
#[test]
fn a_write_never_waits_for_ever_at_the_gate() {
    let gate = gate(Duration::from_millis(300));
    losing(&gate, guarded::TRIES_AMONG_OTHERS, &|| {
        let begun = std::time::Instant::now();
        std::thread::scope(|s| {
            s.spawn(|| losing(&gate, guarded::TRIES_AMONG_OTHERS + 9, &|| ()));
        });
        // Once among others and once to go alone, not before every try.
        let waited = begun.elapsed();
        assert!(waited >= gate.max_wait * 2);
        assert!(waited < gate.max_wait * guarded::TRIES_AMONG_OTHERS as u32, "{waited:?}");
    });
}

/// A guard's own writes don't wait for the write it guards, however many it
/// makes, in every attempt, the one that is alone included.
#[test]
fn a_guards_own_writes_do_not_wait_at_the_gate() {
    let gate = gate(FOR_EVER);
    let begun = std::time::Instant::now();
    let mut tries = 0;
    guarded::retry_on_conflict(&gate, || {
        tries += 1;
        for losses in [0, guarded::TRIES_AMONG_OTHERS + 1, 0] {
            losing(&gate, losses, &|| ());
        }
        assert!(begun.elapsed() < FOR_EVER, "try {tries} waited for itself");
        if tries <= guarded::TRIES_AMONG_OTHERS + 2 { Err(EngineError::WriteConflict) } else { Ok(()) }
    })
    .unwrap();
    assert!(gate.lock.try_write().is_some(), "it is done, and gone from the gate");
}

/// A transaction waits at the gate without the locks a migration or a cover
/// refresh needs: the write it waits for may be waiting behind one of those.
#[test]
fn a_transaction_holds_no_lock_while_it_waits_at_the_gate() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    std::thread::scope(|s| {
        let alone = db.retry_gate.lock.write();
        let txn = s.spawn(|| {
            let mut txn = db.write_txn();
            txn.create("Account", step_fields(0));
            txn.commit().unwrap();
        });
        std::thread::sleep(Duration::from_millis(200));
        let free = db.migration_lock.try_write().is_some() && db.maintenance_lock.try_write().is_some();
        drop(alone);
        txn.join().unwrap();
        assert!(free);
    });
}
