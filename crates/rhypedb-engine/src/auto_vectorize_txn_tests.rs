//! `@vectorize` jobs of a multi-object [`WriteTxn`](crate::database::WriteTxn):
//! staged in the transaction itself, so a committed object always owes its
//! vector durably, and a transaction that does not commit owes nothing.

use super::{fields, Fixture};
use crate::error::EngineError;
use crate::vectorizer::VectorState;

/// Every object the transaction writes gets its job, all in the one commit:
/// before the worker runs, each is durably `Pending`.
#[test]
fn a_transaction_stages_a_job_for_every_object_it_writes() {
    let f = Fixture::new(true);
    let old = f.db.create("Note", fields(&[("body", "old")])).unwrap().id;
    assert_eq!(f.drain(), 1);
    f.take_embedded();

    let mut tx = f.db.write_txn();
    let a = tx.create("Note", fields(&[("body", "alpha")]));
    let b = tx.create("Note", fields(&[("body", "bravo")]));
    tx.update("Note", old, fields(&[("body", "old rewritten")]));
    tx.commit().unwrap();

    assert_eq!(f.pending(), 3);
    for id in [a, b, old] {
        assert_eq!(f.state(id), VectorState::Pending, "object {id} owes a vector");
    }
    assert_eq!(f.drain(), 3);
    for id in [a, b, old] {
        assert_eq!(f.state(id), VectorState::Indexed);
    }
    assert_eq!(f.take_embedded(), ["alpha", "bravo", "old rewritten"]);
}

/// An object written by several steps owes one job, which embeds the text it
/// has once the transaction commits.
#[test]
fn an_object_written_twice_in_a_transaction_gets_one_job() {
    let f = Fixture::new(true);
    let mut tx = f.db.write_txn();
    let id = tx.create("Note", fields(&[("body", "first")]));
    tx.update("Note", id, fields(&[("body", "second")]));
    tx.update("Note", id, fields(&[("title", "no source")]));
    tx.commit().unwrap();

    assert_eq!(f.pending(), 1);
    assert_eq!(f.drain(), 1);
    assert_eq!(f.state(id), VectorState::Indexed);
    assert_eq!(f.take_embedded(), ["second"]);
}

/// An update in a transaction that leaves the source field alone does not
/// re-embed, as a single update doesn't.
#[test]
fn a_transaction_update_not_naming_the_source_does_not_reembed() {
    let f = Fixture::new(true);
    let id = f.db.create("Note", fields(&[("body", "kept")])).unwrap().id;
    assert_eq!(f.drain(), 1);

    let mut tx = f.db.write_txn();
    tx.update("Note", id, fields(&[("title", "renamed")]));
    tx.commit().unwrap();
    assert_eq!(f.pending(), 0);
    assert_eq!(f.state(id), VectorState::Indexed);
}

/// An object created and deleted in one transaction never existed for any
/// reader: it owes nothing and leaves no state or queue entry behind.
#[test]
fn an_object_created_and_deleted_in_a_transaction_owes_nothing() {
    let f = Fixture::new(true);
    let mut tx = f.db.write_txn();
    let kept = tx.create("Note", fields(&[("body", "kept")]));
    let gone = tx.create("Note", fields(&[("body", "gone")]));
    tx.delete("Note", gone);
    tx.commit().unwrap();

    assert_eq!(f.pending(), 1);
    assert!(!f.has_state(gone));
    assert_eq!(f.drain(), 1);
    assert_eq!(f.state(kept), VectorState::Indexed);
    assert!(!f.has_state(gone));
    assert_eq!(f.take_embedded(), ["kept"]);
}

/// A transaction that fails stages nothing: no queue entry, no state, and the
/// next transaction is not held back by a leftover reservation.
#[test]
fn a_failed_transaction_owes_nothing() {
    let f = Fixture::new(true);
    let mut tx = f.db.write_txn();
    let lost = tx.create("Note", fields(&[("body", "lost")]));
    tx.update("Note", 999_999, fields(&[("body", "missing")]));
    let err = tx.commit().unwrap_err();
    assert!(matches!(err, EngineError::ObjectNotFound { .. }), "{err:?}");

    assert_eq!(f.pending(), 0);
    assert!(!f.has_state(lost));

    let mut tx = f.db.write_txn();
    let id = tx.create("Note", fields(&[("body", "next")]));
    tx.commit().unwrap();
    assert_eq!(f.drain(), 1);
    assert_eq!(f.state(id), VectorState::Indexed);
    assert_eq!(f.take_embedded(), ["next"]);
}

/// With no vectorizer attached a transaction's objects are durably `Pending`
/// and counted; attaching one enqueues them.
#[test]
fn a_transaction_with_no_vectorizer_attached_is_embedded_on_attach() {
    let f = Fixture::new(false);
    let mut tx = f.db.write_txn();
    let a = tx.create("Note", fields(&[("body", "alpha")]));
    let b = tx.create("Note", fields(&[("body", "bravo")]));
    tx.commit().unwrap();

    assert_eq!(f.state(a), VectorState::Pending);
    assert_eq!(f.state(b), VectorState::Pending);
    assert_eq!(f.db.writes_awaiting_vectorizer(), 2);

    f.db.attach_vectorizer(std::sync::Arc::clone(&f.vz));
    assert_eq!(f.db.writes_awaiting_vectorizer(), 0);
    assert_eq!(f.pending(), 2);
    assert_eq!(f.drain(), 2);
    assert_eq!(f.take_embedded(), ["alpha", "bravo"]);
}

/// Two `@vectorize` fields on one type: a transaction writing both sources
/// owes each field its own job, even for an object it writes twice.
#[test]
fn each_vectorize_field_of_an_object_gets_its_own_job() {
    const TWO_FIELDS: &str = r#"
type Note {
    title: String
    body: String
    embedding: Vector<4> @vectorize(source: "body", model: "mock")
    title_embedding: Vector<4> @vectorize(source: "title", model: "mock")
}
"#;
    let f = Fixture::with_schema(TWO_FIELDS, true);
    let mut tx = f.db.write_txn();
    let id = tx.create("Note", fields(&[("body", "the body")]));
    tx.update("Note", id, fields(&[("title", "the title")]));
    tx.commit().unwrap();

    assert_eq!(f.pending(), 2);
    assert_eq!(f.drain(), 2);
    assert_eq!(f.state(id), VectorState::Indexed);
    assert_eq!(
        f.vz.get_state("Note", id, "title_embedding").unwrap(),
        VectorState::Indexed
    );
    assert_eq!(f.take_embedded(), ["the body", "the title"]);
}
