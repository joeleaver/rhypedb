//! Multi-object write transactions: [`WriteTxn`].
//!
//! Every single-object write (`create`, `update`, `delete`, `link`, `unlink`
//! and their guarded forms) commits on its own. A [`WriteTxn`] stages any
//! number of them, on objects of any types, into ONE storage transaction and
//! commits them as one: one WAL batch with one commit footer, at one commit
//! version. A reader sees all of it or none of it, a crash replays all of it
//! or none of it, and an error at any step applies nothing.
//!
//! ```ignore
//! let mut tx = db.write_txn();
//! let message = tx.create("Message", message_fields);
//! tx.create("MessageContent", fieldmap! { "message" => Value::Ref(message), .. });
//! tx.link("Message", message, "labels", inbox, None);
//! let done = tx.commit()?;
//! ```
//!
//! # A declarative builder
//!
//! The builder records an ordered list of operations; nothing is read,
//! locked or written until [`commit`](WriteTxn::commit), which runs the whole
//! list. So the caller's own code between the calls holds no engine lock and
//! no snapshot: it cannot deadlock against the engine (say, by calling
//! `db.create` meanwhile) nor hold back garbage collection. Everything is
//! validated at commit, against the schema as it is then.
//!
//! [`create`](WriteTxn::create) takes the new object's id from the database's
//! counter at once and returns it, so later operations can refer to the
//! object (an inline relation value, a link source or target, an update).
//! If the transaction does not commit, the id is burned, as a failed single
//! `create` burns its id: nothing is stored under it, and a reopened database
//! may hand it out again. An operation may refer only to
//! objects that exist by the time it runs: those committed before, or
//! created by an EARLIER operation of the transaction.
//!
//! # What each operation sees
//!
//! Each operation sees the database as of the transaction's snapshot plus
//! the writes of the operations before it (statement-level
//! read-your-own-writes, `Transaction::end_statement`), and has the semantics
//! and validation of the single call: `@unique`, covers, full-text, inline
//! relations, `@on_delete`, retired schema entities, migration double-write.
//! Embedding jobs for `@vectorize` fields are staged into the same
//! transaction just before it commits (see [`crate::auto_vectorize`]): one per
//! object and field the transaction writes the source of, none for an object
//! it deletes, so the objects and the record that they owe vectors commit
//! together.
//!
//! # Conflicts, guards, errors
//!
//! Isolation is snapshot isolation, as for the single calls. If another
//! transaction commits to a key this one wrote or pinned since its snapshot,
//! the commit fails with `WriteConflict`, and the whole list is staged again
//! from a fresh snapshot (up to 64 times, as the guarded single calls retry). Guards are
//! decided again on each attempt; values are not recomputed, so a
//! read-modify-write belongs in a guard (compare-and-set) that aborts when
//! its premise no longer holds.
//!
//! The guarded operations (`update_if`, `delete_if`, `link_if`, `unlink_if`)
//! run their [`ObjectGuard`] inside the transaction, at its snapshot plus the
//! earlier operations, with whatever it read pinned into the commit. Where
//! the single `*_if` call reports "not applied", a transaction cannot skip
//! one operation and keep the ones that may depend on it: a guard that
//! rejects (or finds its object gone) aborts the whole transaction with
//! [`EngineError::TransactionGuardRejected`]. Any other error of an operation
//! is returned unchanged (`UniqueViolation`, `ObjectNotFound`,
//! `DeleteDenied`, ...), and nothing is applied.
//!
//! # Events
//!
//! All events of the commit carry its version and the transaction's origin,
//! and are published once it has landed: object events first, one per changed
//! object for its net change (see `WriteCtx::object_event`), then edge events
//! in operation order, one per changed edge for its net change (see
//! `WriteCtx::edge_event`). An edge event for an object created or deleted in
//! the same commit is not published: that object's Create or Delete reports
//! it. (A Create carries the object's scalar fields only, as a single
//! `create` does.)
//!
//! # Size
//!
//! There is no cap on the number of operations, as for `create_batch`: the
//! staged writes are held in memory until the commit.

use super::guarded::retry_on_conflict;
use super::write_create::CreateKind;
use super::write_ctx::WriteCtx;
use super::{DatabaseCore, ObjectGuard};
use crate::error::{EngineError, EngineResult};
use crate::object::{FieldMap, Object};
use std::collections::HashMap;
use std::sync::atomic::Ordering;

/// One recorded operation.
enum Op<'g> {
    Create {
        type_name: String,
        id: u64,
        fields: FieldMap,
    },
    Update {
        type_name: String,
        id: u64,
        updates: FieldMap,
        guard: Option<ObjectGuard<'g>>,
    },
    Delete {
        type_name: String,
        id: u64,
        guard: Option<ObjectGuard<'g>>,
    },
    Link {
        edge: Edge,
        edge_fields: Option<FieldMap>,
        guard: Option<ObjectGuard<'g>>,
    },
    Unlink {
        edge: Edge,
        guard: Option<ObjectGuard<'g>>,
    },
}

/// An edge an operation names.
struct Edge {
    source_type: String,
    source_id: u64,
    field: String,
    target_id: u64,
}

impl Edge {
    fn parts(&self) -> (&str, u64, &str, u64) {
        (&self.source_type, self.source_id, &self.field, self.target_id)
    }
}

/// What one operation of a committed [`WriteTxn`] did, in operation order.
#[derive(Debug, Clone)]
pub enum TxnOpResult {
    /// The created object, with its scalar fields.
    Created(Object),
    /// The object as the update left it.
    Updated(Object),
    /// The object (and its `@on_delete` cascades) deleted.
    Deleted,
    /// The edge written.
    Linked,
    /// The edge removed. `existed`: whether there was one to remove (as the
    /// transaction saw it, earlier operations included).
    Unlinked { existed: bool },
}

/// A committed [`WriteTxn`].
#[derive(Debug, Clone)]
pub struct TxnCommit {
    /// The commit version every write of the transaction carries, as do its
    /// change events.
    pub version: u64,
    /// One result per operation, in the order they were added.
    pub results: Vec<TxnOpResult>,
}

/// A multi-object write transaction (see the module docs). Made by
/// [`DatabaseCore::write_txn`]; nothing happens until
/// [`commit`](Self::commit), and dropping it uncommitted does nothing.
///
/// `'g` is the lifetime of the guards the `*_if` operations borrow.
#[must_use = "a WriteTxn does nothing until it is committed"]
pub struct WriteTxn<'db, 'g> {
    db: &'db DatabaseCore,
    origin: Option<u64>,
    ops: Vec<Op<'g>>,
}

impl DatabaseCore {
    /// Start a multi-object write transaction. See [`WriteTxn`].
    pub fn write_txn<'g>(&self) -> WriteTxn<'_, 'g> {
        WriteTxn {
            db: self,
            origin: None,
            ops: Vec::new(),
        }
    }
}

impl<'g> WriteTxn<'_, 'g> {
    /// Tag every change event of the commit with `origin` (see
    /// [`create_with_origin`](DatabaseCore::create_with_origin)).
    pub fn set_origin(&mut self, origin: Option<u64>) -> &mut Self {
        self.origin = origin;
        self
    }

    /// The number of operations recorded.
    pub fn len(&self) -> usize {
        self.ops.len()
    }

    /// Whether no operation is recorded.
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    /// Create an object, as [`create`](DatabaseCore::create) does (inline
    /// relations included). Returns the id the object will have, for later
    /// operations to refer to; the id is taken now and burned if the
    /// transaction does not commit.
    pub fn create(&mut self, type_name: &str, fields: FieldMap) -> u64 {
        let id = self.db.next_object_id.fetch_add(1, Ordering::SeqCst);
        self.ops.push(Op::Create {
            type_name: type_name.into(),
            id,
            fields,
        });
        id
    }

    /// Update an object's named fields, as [`update`](DatabaseCore::update)
    /// does. A missing object is `ObjectNotFound`.
    pub fn update(&mut self, type_name: &str, id: u64, updates: FieldMap) -> &mut Self {
        self.push_update(type_name, id, updates, None)
    }

    /// [`update`](Self::update) if the object exists and `guard` accepts it,
    /// as [`update_if`](DatabaseCore::update_if) decides it; otherwise the
    /// transaction aborts with `TransactionGuardRejected`.
    pub fn update_if(
        &mut self,
        type_name: &str,
        id: u64,
        updates: FieldMap,
        guard: ObjectGuard<'g>,
    ) -> &mut Self {
        self.push_update(type_name, id, updates, Some(guard))
    }

    fn push_update(
        &mut self,
        type_name: &str,
        id: u64,
        updates: FieldMap,
        guard: Option<ObjectGuard<'g>>,
    ) -> &mut Self {
        self.ops.push(Op::Update {
            type_name: type_name.into(),
            id,
            updates,
            guard,
        });
        self
    }

    /// Delete an object and its `@on_delete` cascades, as
    /// [`delete`](DatabaseCore::delete) does.
    pub fn delete(&mut self, type_name: &str, id: u64) -> &mut Self {
        self.push_delete(type_name, id, None)
    }

    /// [`delete`](Self::delete) if the object exists and `guard` accepts it;
    /// otherwise the transaction aborts with `TransactionGuardRejected`.
    pub fn delete_if(&mut self, type_name: &str, id: u64, guard: ObjectGuard<'g>) -> &mut Self {
        self.push_delete(type_name, id, Some(guard))
    }

    fn push_delete(&mut self, type_name: &str, id: u64, guard: Option<ObjectGuard<'g>>) -> &mut Self {
        self.ops.push(Op::Delete {
            type_name: type_name.into(),
            id,
            guard,
        });
        self
    }

    /// Link `source_id.field` to `target_id`, as [`link`](DatabaseCore::link)
    /// does.
    pub fn link(
        &mut self,
        source_type: &str,
        source_id: u64,
        field: &str,
        target_id: u64,
        edge_fields: Option<FieldMap>,
    ) -> &mut Self {
        self.push_link((source_type, source_id, field, target_id), edge_fields, None)
    }

    /// [`link`](Self::link) if the source exists and `guard` accepts it;
    /// otherwise the transaction aborts with `TransactionGuardRejected`.
    pub fn link_if(
        &mut self,
        (source_type, source_id, field, target_id): (&str, u64, &str, u64),
        edge_fields: Option<FieldMap>,
        guard: ObjectGuard<'g>,
    ) -> &mut Self {
        self.push_link((source_type, source_id, field, target_id), edge_fields, Some(guard))
    }

    fn push_link(
        &mut self,
        edge: (&str, u64, &str, u64),
        edge_fields: Option<FieldMap>,
        guard: Option<ObjectGuard<'g>>,
    ) -> &mut Self {
        self.ops.push(Op::Link {
            edge: edge_of(edge),
            edge_fields,
            guard,
        });
        self
    }

    /// Remove the edge `source_id.field -> target_id`, as
    /// [`unlink`](DatabaseCore::unlink) does (a missing edge is no error).
    pub fn unlink(&mut self, source_type: &str, source_id: u64, field: &str, target_id: u64) -> &mut Self {
        self.ops.push(Op::Unlink {
            edge: edge_of((source_type, source_id, field, target_id)),
            guard: None,
        });
        self
    }

    /// [`unlink`](Self::unlink) if the source exists and `guard` accepts it;
    /// otherwise the transaction aborts with `TransactionGuardRejected`.
    pub fn unlink_if(
        &mut self,
        (source_type, source_id, field, target_id): (&str, u64, &str, u64),
        guard: ObjectGuard<'g>,
    ) -> &mut Self {
        self.ops.push(Op::Unlink {
            edge: edge_of((source_type, source_id, field, target_id)),
            guard: Some(guard),
        });
        self
    }

    /// Run every operation, in order, in one transaction, and commit it (see
    /// the module docs). On any error nothing is applied: no write, no
    /// in-memory change, no event. A transaction with no operations commits
    /// nothing (its version is the one it read at).
    pub fn commit(self) -> EngineResult<TxnCommit> {
        let db = self.db;
        // Held across every attempt, as each single write holds them across
        // its staging and commit.
        let _migration_guard = db.migration_lock.read();
        let _maintenance_guard = db.maintenance_lock.read();
        retry_on_conflict(&db.retry_gate, || attempt(db, self.origin, &self.ops))
    }
}

fn edge_of((source_type, source_id, field, target_id): (&str, u64, &str, u64)) -> Edge {
    Edge {
        source_type: source_type.into(),
        source_id,
        field: field.into(),
        target_id,
    }
}

/// One attempt: stage every operation into a fresh [`WriteCtx`], each seeing
/// the ones before it, and commit. The context is dropped (undoing its
/// in-memory bumps) before any retry stages again.
fn attempt(db: &DatabaseCore, origin: Option<u64>, ops: &[Op<'_>]) -> EngineResult<TxnCommit> {
    let mut cx = WriteCtx::new(db, origin);
    let mut results = Vec::with_capacity(ops.len());
    for (index, op) in ops.iter().enumerate() {
        let rejected = || EngineError::TransactionGuardRejected { op: index };
        let result = match op {
            Op::Create { type_name, id, fields } => {
                let fields = db.stage_create(
                    &mut cx,
                    type_name,
                    *id,
                    fields,
                    &mut HashMap::new(),
                    CreateKind::New,
                )?;
                TxnOpResult::Created(Object {
                    type_name: type_name.clone(),
                    id: *id,
                    fields,
                    raw_fields: None,
                })
            }
            Op::Update { type_name, id, updates, guard } => {
                // Without a guard a missing object is `ObjectNotFound`, never
                // `None`; with one, `None` is the guard's "no".
                let updated = db.stage_update(&mut cx, type_name, *id, updates.clone(), *guard)?;
                TxnOpResult::Updated(updated.ok_or_else(rejected)?)
            }
            Op::Delete { type_name, id, guard } => {
                if !db.stage_delete(&mut cx, type_name, *id, *guard)? {
                    return Err(rejected());
                }
                TxnOpResult::Deleted
            }
            Op::Link { edge, edge_fields, guard } => {
                if !db.stage_link(&mut cx, edge.parts(), edge_fields.clone(), *guard)? {
                    return Err(rejected());
                }
                TxnOpResult::Linked
            }
            Op::Unlink { edge, guard } => {
                let existed = db.stage_unlink(&mut cx, edge.parts(), *guard)?.ok_or_else(rejected)?;
                TxnOpResult::Unlinked { existed }
            }
        };
        results.push(result);
        // The next operation sees this one's writes.
        cx.txn.end_statement();
    }
    let version = cx.commit()?;
    Ok(TxnCommit { version, results })
}
