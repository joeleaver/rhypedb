//! `WriteTxn` (GH #75): several writes, on objects of several types, commit
//! as one. All or nothing, whatever step fails; each step sees the steps
//! before it; conflicts retry the whole transaction; a rejecting guard aborts
//! it; and a committed transaction survives a reopen whole.

use std::cell::Cell;
use std::sync::atomic::AtomicBool;

use super::*;
use rhypedb_storage::key::KeyBuilder;
use std::path::Path;
use rhypedb_schema::parser::parse_schema;

fn schema() -> Schema {
    parse_schema(
        r#"
        type Label {
            name: String @unique
            messages: [Message] @inverse(Message.labels)
        }
        type Message {
            subject: String @fulltext
            step: u64
            labels: [Label]
        }
        type MessageContent {
            body: String
            message: Message @on_delete(cascade)
        }
        "#,
    )
    .unwrap()
}

pub(super) fn open(dir: &Path) -> Arc<Database> {
    Database::open(schema(), dir).unwrap()
}

pub(super) fn fields(pairs: &[(&str, Value)]) -> FieldMap {
    pairs.iter().map(|(k, v)| (k.to_string(), v.clone())).collect()
}

fn s(v: &str) -> Value {
    Value::String(v.into())
}

pub(super) fn label(db: &Database, name: &str) -> u64 {
    db.create("Label", fields(&[("name", s(name))])).unwrap().id
}

/// Whether `type_name` `id` exists, at the latest committed version.
fn exists(db: &Database, type_name: &str, id: u64) -> bool {
    match db.get(type_name, id) {
        Ok(_) => true,
        Err(EngineError::ObjectNotFound { .. }) => false,
        Err(e) => panic!("get {type_name}:{id}: {e}"),
    }
}

fn field(db: &Database, type_name: &str, id: u64, name: &str) -> Option<Value> {
    let mut obj = db.get(type_name, id).unwrap();
    obj.ensure_fields_deserialized();
    obj.fields.get(name).cloned()
}

/// The issue's write: a Message, its MessageContent (whose inline relation
/// names the new Message's id) and the Message's label, recorded on `tx`.
fn record_message(tx: &mut WriteTxn<'_, '_>, label: u64) -> (u64, u64) {
    let message = tx.create("Message", fields(&[("subject", s("hello world"))]));
    let content = tx.create(
        "MessageContent",
        fields(&[("body", s("the body")), ("message", Value::U64(message))]),
    );
    tx.link("Message", message, "labels", label, None);
    (message, content)
}

#[test]
fn a_message_its_content_and_its_label_commit_as_one() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let inbox = label(&db, "inbox");

    let mut tx = db.write_txn();
    let (message, content) = record_message(&mut tx, inbox);
    assert_eq!(tx.len(), 3);
    let done = tx.commit().unwrap();

    assert_eq!(done.version, db.head_version());
    assert!(matches!(&done.results[0], TxnOpResult::Created(o) if o.id == message));
    assert!(matches!(&done.results[1], TxnOpResult::Created(o) if o.id == content));
    assert!(matches!(done.results[2], TxnOpResult::Linked));
    assert_eq!(field(&db, "Message", message, "subject"), Some(s("hello world")));
    assert_eq!(db.get_link_ids("MessageContent", content, "message").unwrap(), [message]);
    assert_eq!(db.get_link_ids("Message", message, "labels").unwrap(), [inbox]);
    // Full-text rows and statistics landed with the commit.
    let hits = db.fulltext_search("Message", "subject", "hello", 10, None, None).unwrap();
    assert_eq!(hits.hits.iter().map(|h| h.object_id).collect::<Vec<_>>(), [message]);
}

/// The transaction's ops, the `fail_at`-th of which fails, with the error
/// it fails with. Earlier ops write every kind of state: objects, unique
/// keys, edges, covers, full-text rows, generations (the update of `existing`
/// and the to-many link to `inbox`).
fn failing_txn(
    tx: &mut WriteTxn<'_, '_>,
    fail_at: usize,
    (inbox, existing): (u64, u64),
) -> EngineError {
    let mut step = 0;
    let mut next = |tx: &mut WriteTxn<'_, '_>, op: &dyn Fn(&mut WriteTxn<'_, '_>)| {
        if step == fail_at {
            tx.update("Message", u64::MAX, fields(&[("step", Value::U64(1))]));
        } else {
            op(tx);
        }
        step += 1;
    };
    next(tx, &|tx| {
        tx.create("Label", fields(&[("name", s("fresh"))]));
    });
    next(tx, &|tx| {
        tx.update("Message", existing, fields(&[("subject", s("rewritten text"))]));
    });
    next(tx, &|tx| {
        tx.link("Message", existing, "labels", inbox, None);
    });
    next(tx, &|tx| {
        tx.create(
            "MessageContent",
            fields(&[("body", s("b")), ("message", Value::U64(existing))]),
        );
    });
    EngineError::ObjectNotFound {
        type_name: "Message".into(),
        object_id: u64::MAX,
    }
}

#[test]
fn a_failure_at_any_step_applies_nothing() {
    for fail_at in 0..4 {
        let dir = tempfile::tempdir().unwrap();
        let db = open(dir.path());
        let inbox = label(&db, "inbox");
        let existing = db
            .create("Message", fields(&[("subject", s("original text"))]))
            .unwrap()
            .id;
        let generation = db.object_version("Message", existing);
        let before = db.head_version();

        let mut tx = db.write_txn();
        let want = failing_txn(&mut tx, fail_at, (inbox, existing));
        let err = tx.commit().unwrap_err();
        assert_eq!(err.to_string(), want.to_string(), "fail_at {fail_at}");

        assert_eq!(db.head_version(), before, "fail_at {fail_at}: nothing committed");
        assert_eq!(field(&db, "Message", existing, "subject"), Some(s("original text")));
        assert!(db.get_link_ids("Message", existing, "labels").unwrap().is_empty());
        // The in-memory generation bump of the update was rolled back.
        assert_eq!(db.object_version("Message", existing), generation, "fail_at {fail_at}");
        // The unique value the failed create claimed is free.
        assert!(db.find_by_unique("Label", "name", &s("fresh")).unwrap().is_none());
        label(&db, "fresh");
        // Full text still indexes the original subject only.
        let hits = db.fulltext_search("Message", "subject", "rewritten", 10, None, None).unwrap();
        assert!(hits.hits.is_empty(), "fail_at {fail_at}");
        let hits = db.fulltext_search("Message", "subject", "original", 10, None, None).unwrap();
        assert_eq!(hits.hits.len(), 1, "fail_at {fail_at}");
    }
}

#[test]
fn an_object_created_by_a_failed_transaction_has_no_generation_left_behind() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let mut tx = db.write_txn();
    let message = tx.create("Message", fields(&[("subject", s("a"))]));
    tx.update("Message", message, fields(&[("step", Value::U64(1))]));
    tx.update("Message", u64::MAX, FieldMap::new());
    tx.commit().unwrap_err();
    assert_eq!(db.object_version("Message", message), 0);
    assert!(!exists(&db, "Message", message));
}

#[test]
fn each_step_sees_the_steps_before_it() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let mut tx = db.write_txn();
    // Unique values: a claim made by an earlier step conflicts, one released
    // by an earlier step is free again.
    let a = tx.create("Label", fields(&[("name", s("x"))]));
    tx.update("Label", a, fields(&[("name", s("y"))]));
    let b = tx.create("Label", fields(&[("name", s("x"))]));
    // An update reads the object an earlier step created and updated.
    let m = tx.create("Message", fields(&[("subject", s("first"))]));
    tx.update("Message", m, fields(&[("step", Value::U64(7))]));
    tx.link("Message", m, "labels", a, None);
    tx.link("Message", m, "labels", b, None);
    tx.unlink("Message", m, "labels", a);
    let done = tx.commit().unwrap();

    match &done.results[4] {
        TxnOpResult::Updated(o) => {
            assert_eq!(o.fields.get("subject"), Some(&s("first")));
            assert_eq!(o.fields.get("step"), Some(&Value::U64(7)));
        }
        other => panic!("{other:?}"),
    }
    assert!(matches!(done.results[7], TxnOpResult::Unlinked { existed: true }));
    assert_eq!(db.find_by_unique("Label", "name", &s("x")).unwrap().map(|o| o.id), Some(b));
    assert_eq!(db.find_by_unique("Label", "name", &s("y")).unwrap().map(|o| o.id), Some(a));
    assert_eq!(db.get_link_ids("Message", m, "labels").unwrap(), [b]);

    // A second claim of one value inside one transaction is refused.
    let mut tx = db.write_txn();
    tx.create("Label", fields(&[("name", s("z"))]));
    tx.create("Label", fields(&[("name", s("z"))]));
    assert!(matches!(tx.commit(), Err(EngineError::UniqueViolation { .. })));
    assert!(db.find_by_unique("Label", "name", &s("z")).unwrap().is_none());
}

#[test]
fn a_delete_cascades_through_what_earlier_steps_wrote() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let inbox = label(&db, "inbox");
    let mut tx = db.write_txn();
    let (message, content) = record_message(&mut tx, inbox);
    // `MessageContent.message` cascades: deleting the message deletes the
    // content an earlier step linked to it.
    tx.delete("Message", message);
    let done = tx.commit().unwrap();
    assert!(matches!(done.results[3], TxnOpResult::Deleted));
    assert!(!exists(&db, "Message", message));
    assert!(!exists(&db, "MessageContent", content));
    assert!(db.get_link_ids("Label", inbox, "messages").unwrap().is_empty());
    assert_eq!(db.object_version("Message", message), 0);
}

#[test]
fn a_rejecting_guard_aborts_the_whole_transaction() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let inbox = label(&db, "inbox");
    let m = db.create("Message", fields(&[("step", Value::U64(0))])).unwrap().id;
    let step_is = |want: u64| {
        move |v: &GuardView<'_>| v.fields().get("step") == Some(&Value::U64(want))
    };
    let (at_one, at_zero) = (step_is(1), step_is(0));

    // The guard sees the earlier step's update: accepted.
    let mut tx = db.write_txn();
    tx.update("Message", m, fields(&[("step", Value::U64(1))]));
    tx.update_if("Message", m, fields(&[("step", Value::U64(2))]), &at_one);
    tx.commit().unwrap();
    assert_eq!(field(&db, "Message", m, "step"), Some(Value::U64(2)));

    // Rejected by its guard, or by a missing object: nothing applies.
    for i in 0..4 {
        let mut tx = db.write_txn();
        let created = tx.create("Label", fields(&[("name", s("never"))]));
        match i {
            0 => tx.update_if("Message", m, FieldMap::new(), &at_zero),
            1 => tx.delete_if("Message", m, &at_zero),
            2 => tx.link_if(("Message", m, "labels", inbox), None, &at_zero),
            _ => tx.unlink_if(("Message", u64::MAX, "labels", inbox), &at_zero),
        };
        match tx.commit() {
            Err(EngineError::TransactionGuardRejected { op: 1 }) => {}
            other => panic!("case {i}: {other:?}"),
        }
        assert!(!exists(&db, "Label", created), "case {i}");
        assert!(exists(&db, "Message", m), "case {i}");
        assert_eq!(field(&db, "Message", m, "step"), Some(Value::U64(2)), "case {i}");
    }
}

#[test]
fn a_conflict_reruns_the_whole_transaction_on_a_fresh_snapshot() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let m = db.create("Message", fields(&[("step", Value::U64(0))])).unwrap().id;
    let other = db.create("Message", fields(&[("step", Value::U64(0))])).unwrap().id;

    // On its first call only, the guard commits a competing write to `other`
    // (which the transaction also writes) after the attempt's snapshot: that
    // attempt's commit conflicts, and the rerun applies on top of it.
    let calls = Cell::new(0);
    let racing = |v: &GuardView<'_>| {
        calls.set(calls.get() + 1);
        if calls.get() == 1 {
            db.update("Message", other, fields(&[("subject", s("raced"))])).unwrap();
        }
        v.fields().get("step") == Some(&Value::U64(0))
    };
    let mut tx = db.write_txn();
    let created = tx.create("Label", fields(&[("name", s("once"))]));
    tx.update_if("Message", m, fields(&[("step", Value::U64(1))]), &racing);
    tx.update("Message", other, fields(&[("step", Value::U64(1))]));
    let done = tx.commit().unwrap();

    assert_eq!(calls.get(), 2, "one conflicting attempt, one rerun");
    // The created id is the one returned, reused by the rerun; one object.
    assert!(matches!(&done.results[0], TxnOpResult::Created(o) if o.id == created));
    assert_eq!(db.find_by_unique("Label", "name", &s("once")).unwrap().map(|o| o.id), Some(created));
    assert_eq!(db.object_version("Label", created), 1, "born once, not bumped by the rerun");
    // The rerun read the competing write: both survive.
    assert_eq!(field(&db, "Message", other, "subject"), Some(s("raced")));
    assert_eq!(field(&db, "Message", other, "step"), Some(Value::U64(1)));
    assert_eq!(field(&db, "Message", m, "step"), Some(Value::U64(1)));
}

#[test]
fn a_rerun_whose_guard_no_longer_holds_aborts() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let m = db.create("Message", fields(&[("step", Value::U64(0))])).unwrap().id;
    // The competing write changes the very field the guard tests.
    let raced = Cell::new(false);
    let racing = |v: &GuardView<'_>| {
        if !raced.replace(true) {
            db.update("Message", m, fields(&[("step", Value::U64(5))])).unwrap();
        }
        v.fields().get("step") == Some(&Value::U64(0))
    };
    let mut tx = db.write_txn();
    let created = tx.create("Label", fields(&[("name", s("never"))]));
    tx.update_if("Message", m, fields(&[("step", Value::U64(1))]), &racing);
    assert!(matches!(tx.commit(), Err(EngineError::TransactionGuardRejected { op: 1 })));
    assert!(!exists(&db, "Label", created));
    assert_eq!(field(&db, "Message", m, "step"), Some(Value::U64(5)));
}

/// A conflict on every attempt exhausts the retries: the commit itself
/// fails, and still nothing of any attempt is left behind.
#[test]
fn exhausted_conflict_retries_apply_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let m = db.create("Message", fields(&[("step", Value::U64(0))])).unwrap().id;
    let other = db.create("Message", fields(&[("step", Value::U64(0))])).unwrap().id;
    // Every attempt, after its snapshot, a competing write lands on `other`,
    // which the transaction also writes.
    let calls = Cell::new(0u64);
    let racing = |_: &GuardView<'_>| {
        calls.set(calls.get() + 1);
        db.update("Message", other, fields(&[("subject", s(&calls.get().to_string()))])).unwrap();
        true
    };
    let mut tx = db.write_txn();
    let created = tx.create("Label", fields(&[("name", s("never"))]));
    tx.update("Message", other, fields(&[("step", Value::U64(1))]));
    tx.update_if("Message", m, fields(&[("step", Value::U64(1))]), &racing);
    assert!(matches!(tx.commit(), Err(EngineError::WriteConflict)));

    assert_eq!(calls.get(), 64, "every attempt ran, then the conflict surfaced");
    assert!(!exists(&db, "Label", created));
    assert_eq!(db.object_version("Label", created), 0, "the creates' births were undone");
    assert!(db.find_by_unique("Label", "name", &s("never")).unwrap().is_none());
    assert_eq!(field(&db, "Message", m, "step"), Some(Value::U64(0)));
    assert_eq!(field(&db, "Message", other, "step"), Some(Value::U64(0)));
    assert_eq!(field(&db, "Message", other, "subject"), Some(s("64")));
}

#[test]
fn concurrent_transactions_are_never_seen_half_done() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let inbox = label(&db, "inbox");
    let (message_t, content_t) = (db.type_ids["Message"], db.type_ids["MessageContent"]);
    let done = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let reader = scope.spawn(|| {
            let mut checks = 0;
            while !done.load(Ordering::Acquire) || checks == 0 {
                let at = db.storage.read_snapshot();
                let count = |t| db.storage.count_prefix_at(&at, &KeyBuilder::object_prefix(t)).unwrap();
                assert_eq!(count(message_t), count(content_t), "a half-applied transaction at {at:?}");
                checks += 1;
            }
        });
        let writers: Vec<_> = (0..4)
            .map(|_| {
                scope.spawn(|| {
                    for _ in 0..50 {
                        let mut tx = db.write_txn();
                        record_message(&mut tx, inbox);
                        tx.commit().unwrap();
                    }
                })
            })
            .collect();
        // Stop the reader before a failed writer panics, or it reads forever.
        let written: Vec<_> = writers.into_iter().map(|w| w.join()).collect();
        done.store(true, Ordering::Release);
        reader.join().unwrap();
        written.into_iter().for_each(|w| w.unwrap());
    });
    // Every to-many link to the shared label landed (they conflict, and retry).
    assert_eq!(db.get_link_ids("Label", inbox, "messages").unwrap().len(), 200);
}

#[test]
fn a_create_whose_id_was_taken_meanwhile_fails_whole() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let mut tx = db.write_txn();
    let first = tx.create("Label", fields(&[("name", s("a"))]));
    let taken = tx.create("Label", fields(&[("name", s("b"))]));
    // An online restore takes the id the transaction was given.
    db.restore_objects("Label", vec![(taken, fields(&[("name", s("restored"))]))], true)
        .unwrap();
    match tx.commit() {
        Err(EngineError::ObjectIdTaken { object_id, .. }) => assert_eq!(object_id, taken),
        other => panic!("{other:?}"),
    }
    assert!(!exists(&db, "Label", first));
    assert_eq!(field(&db, "Label", taken, "name"), Some(s("restored")));
    assert_eq!(db.find_by_unique("Label", "name", &s("restored")).unwrap().map(|o| o.id), Some(taken));
}

#[test]
fn a_committed_transaction_survives_a_reopen_whole_and_a_failed_one_leaves_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let (inbox, message, content, failed) = {
        let db = open(dir.path());
        let inbox = label(&db, "inbox");
        let mut tx = db.write_txn();
        let (message, content) = record_message(&mut tx, inbox);
        tx.commit().unwrap();

        let mut tx = db.write_txn();
        let failed = tx.create("Message", fields(&[("subject", s("lost"))]));
        tx.delete("Message", u64::MAX);
        tx.commit().unwrap_err();
        (inbox, message, content, failed)
    };
    let db = open(dir.path());
    assert!(exists(&db, "Message", message));
    assert_eq!(db.get_link_ids("MessageContent", content, "message").unwrap(), [message]);
    assert_eq!(db.get_link_ids("Message", message, "labels").unwrap(), [inbox]);
    assert!(!exists(&db, "Message", failed));
}

#[test]
fn an_empty_transaction_commits_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    label(&db, "inbox");
    let before = db.head_version();
    let tx = db.write_txn();
    assert!(tx.is_empty());
    let done = tx.commit().unwrap();
    assert!(done.results.is_empty());
    assert_eq!(db.head_version(), before);
}
