//! Engine-driven enqueue of `@vectorize` embedding jobs, in the write's own
//! transaction.
//!
//! A [`Vectorizer`] attached to a [`Database`](crate::database::Database) with
//! [`attach_vectorizer`](crate::database::DatabaseCore::attach_vectorizer) gets
//! an embedding job for every committed write that sets a `@vectorize`
//! source field — `create`, `create_batch`, `update`, the guarded
//! `update_if`, and every create or update step of a multi-object
//! [`WriteTxn`](crate::database::WriteTxn) — whatever issued it: the server's
//! HTTP or TCP query paths, or an embedded caller using the `Database`
//! directly. Before this lived in the engine, only the server's
//! `QueryOutput::Single` response arms enqueued, so batch creates and
//! multi-object updates were never embedded (issue #64).
//!
//! **When a write is embedded.** A create, or an update, gets a job for a
//! `@vectorize` field when its own field set names that field's source field
//! (whatever the value — the worker drops, and clears the state of, a job whose
//! source is not a string when it runs). An update that does not name the source
//! field gets no job: the vector is a function of the source text and the model
//! only, so re-embedding it would recompute the same vector. An update that
//! writes the source field with an unchanged value IS re-embedded: rewriting
//! the field is the caller's way to force a fresh embedding of an object (for
//! example one written before this hook existed).
//!
//! **In the write's own transaction.** The job — its queue entry, and the
//! object's vector state set `Pending` — is staged in the same transaction as
//! the object write, so the object and the durable record that it owes a
//! vector commit together or not at all: a crash can never leave a committed
//! `@vectorize` object with neither a vector nor a `Pending` marker (W1).
//! The write context (`database::write_ctx`) collects the jobs of every step
//! of an attempt and stages them just before it commits: one job per object
//! and field (it embeds whatever text the object has when the job runs), and
//! none for an object the same attempt deleted. The `Pending` state is an
//! unchecked put, so the write never fails with `WriteConflict` because the
//! embedding worker was settling the same object; the worker detects the
//! newer job instead (see `vectorizer::jobs`).
//!
//! **Which fields.** The jobs come from the database handle's OWN schema, so a
//! schema reload that adds a `@vectorize` field, or renames a source field,
//! takes effect for the next write. A vectorizer built from an older schema
//! cannot embed a field it does not know: it defers those jobs, counting them
//! in [`IndexingStatus::awaiting_reopen`](crate::vectorizer::IndexingStatus::awaiting_reopen)
//! and reporting each field once, and they stay `Pending` until a vectorizer
//! built from the current schema opens. With no vectorizer attached at all, a
//! write stages only the `Pending` state and is counted in
//! [`writes_awaiting_vectorizer`](crate::database::DatabaseCore::writes_awaiting_vectorizer);
//! attaching a vectorizer enqueues every such state, and so does the next
//! vectorizer to open over the storage.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use arc_swap::ArcSwapOption;
use parking_lot::lock_api::ArcRwLockReadGuard;
use parking_lot::{RawRwLock, RwLock};
use rhypedb_schema::{FieldType, Schema};

use rhypedb_storage::key::KeyBuilder;
use rhypedb_storage::mvcc::Transaction;

use crate::database::DatabaseCore;
use crate::object::FieldMap;
use crate::vectorizer::jobs::JobReservation;
use crate::vectorizer::{
    state_value, StagedJob, VectorState, VectorizeJob, Vectorizer, UNASSIGNED_JOB,
};
use crate::{EngineError, EngineResult};

/// The attached-vectorizer slot. Shared (`Arc`) by every handle a schema
/// reload or `_consuming` migration rebuilds from the original one, so a
/// vectorizer attached once stays attached across handle swaps.
pub(crate) type VectorizerSlot = Arc<AttachedVectorizer>;

/// See [`VectorizerSlot`].
pub(crate) struct AttachedVectorizer {
    current: ArcSwapOption<Vectorizer>,
    /// Held shared by every write that stages jobs, from BEFORE it reads
    /// `current` until its transaction has committed or been abandoned, when
    /// it found no vectorizer. Attaching stores the vectorizer and then takes
    /// it exclusively, so once that returns every write that saw no vectorizer
    /// has finished, and the attach sweep's snapshot sees all their states.
    unattached_writes: Arc<RwLock<()>>,
    /// Embedding jobs staged with no vectorizer attached, since this database
    /// opened or since the last attach that enqueued them.
    awaiting_vectorizer: AtomicU64,
}

impl AttachedVectorizer {
    pub(crate) fn empty() -> Self {
        Self {
            current: ArcSwapOption::empty(),
            unattached_writes: Arc::new(RwLock::new(())),
            awaiting_vectorizer: AtomicU64::new(0),
        }
    }
}

/// One `@vectorize` field of a type: what a job for it carries.
#[derive(Debug, Clone)]
pub(crate) struct WriteTemplate {
    source_field: String,
    vector_field: String,
    model: String,
}

/// `type name -> its @vectorize fields`, built once per [`Vectorizer`] from
/// that vectorizer's own schema. Only fields whose type and field ids resolve
/// are included, so every job built from it can be enqueued.
pub(crate) type WriteTemplates = HashMap<String, Vec<WriteTemplate>>;

/// Build the per-type `@vectorize` templates for a vectorizer.
pub(crate) fn write_templates(
    schema: &Schema,
    type_ids: &HashMap<String, u64>,
    field_ids: &HashMap<String, u64>,
) -> WriteTemplates {
    let mut out: WriteTemplates = HashMap::new();
    for type_def in schema.types.values() {
        if !type_ids.contains_key(&type_def.name) {
            continue;
        }
        for field in &type_def.fields {
            if !matches!(field.field_type, FieldType::Vector(_)) {
                continue;
            }
            let Some(vd) = field.vectorize() else {
                continue;
            };
            if !field_ids.contains_key(&format!("{}.{}", type_def.name, field.name)) {
                continue;
            }
            out.entry(type_def.name.clone()).or_default().push(WriteTemplate {
                source_field: vd.source_field.clone(),
                vector_field: field.name.clone(),
                model: vd.model.clone(),
            });
        }
    }
    out
}

impl Vectorizer {
    /// The embedding jobs a write of `written` to object
    /// `(type_name, object_id)` owes under THIS vectorizer's schema: one per
    /// `@vectorize` field of the type whose source field `written` names. An
    /// update that leaves the source field out gets none: the vector depends
    /// only on the source text and the model. A
    /// [`Database`](crate::database::Database) with this vectorizer attached
    /// does not call this: it stages the same jobs, from its own current
    /// schema, inside the write's transaction.
    pub fn jobs_for_write(
        &self,
        type_name: &str,
        object_id: u64,
        written: &FieldMap,
    ) -> Vec<VectorizeJob> {
        let mut jobs = Vec::new();
        self.push_jobs_for_write(type_name, object_id, written, &mut jobs);
        jobs
    }

    fn push_jobs_for_write(
        &self,
        type_name: &str,
        object_id: u64,
        written: &FieldMap,
        out: &mut Vec<VectorizeJob>,
    ) {
        let Some(templates) = self.write_templates.get(type_name) else {
            return;
        };
        for t in templates {
            if written.contains_key(&t.source_field) {
                out.push(VectorizeJob {
                    type_name: type_name.to_string(),
                    object_id,
                    source_field: t.source_field.clone(),
                    vector_field: t.vector_field.clone(),
                    model: t.model.clone(),
                });
            }
        }
    }
}

/// The `@vectorize` work a write staged in its transaction. Keep it until the
/// transaction has committed or been abandoned: it holds the staged jobs' ids
/// in flight, so no claim moves past them before they commit.
///
/// Call [`committed`](Self::committed) once the transaction has committed;
/// dropping it instead means the transaction was abandoned.
#[must_use]
#[derive(Default)]
pub(crate) struct StagedVectorize {
    _reservation: Option<JobReservation>,
    /// Set when no vectorizer was attached: the slot to count the staged
    /// jobs in once they commit, and the guard that holds an attach back
    /// until then (see [`AttachedVectorizer::unattached_writes`]).
    unattached: Option<(VectorizerSlot, u64, ArcRwLockReadGuard<RawRwLock, ()>)>,
}

impl StagedVectorize {
    /// The transaction committed: release its job ids to the claim, and count
    /// jobs staged with no vectorizer attached.
    pub(crate) fn committed(self) {
        if let Some((slot, jobs, _guard)) = &self.unattached {
            slot.awaiting_vectorizer.fetch_add(*jobs, Ordering::AcqRel);
        }
    }
}

/// The embedding jobs a write attempt owes, collected step by step (a
/// [`WriteTxn`](crate::database::WriteTxn) writes many objects) and staged
/// into its transaction just before it commits.
#[derive(Default)]
pub(crate) struct PendingVectorize {
    jobs: Vec<StagedJob>,
}

impl PendingVectorize {
    /// Add the jobs of a later step of the same attempt.
    pub(crate) fn extend(&mut self, jobs: Vec<StagedJob>) {
        self.jobs.extend(jobs);
    }

    /// The jobs to stage: without the jobs of objects `gone` says the attempt
    /// deleted, and with one job per object and vector field. A second write
    /// of an object's source field owes nothing more: the job embeds the text
    /// current when it runs.
    pub(crate) fn into_owed(self, gone: impl Fn(u64, u64) -> bool) -> Vec<StagedJob> {
        let mut seen = std::collections::HashSet::new();
        let mut jobs = self.jobs;
        jobs.retain(|j| {
            !gone(j.type_id, j.job.object_id)
                && seen.insert((j.type_id, j.job.object_id, j.field_id))
        });
        jobs
    }
}

impl DatabaseCore {
    /// Attach `vectorizer`, so every `create`, `create_batch`, `update`,
    /// `update_if` and [`WriteTxn`](crate::database::WriteTxn) step that sets
    /// a `@vectorize` source field stages its embedding job on it, in the
    /// write's own transaction — whatever path issued the write. Replaces any previously attached vectorizer. The attachment is
    /// shared with every handle later rebuilt from this one (schema reload,
    /// `_consuming` migrations), and the database keeps `vectorizer` alive
    /// while attached.
    ///
    /// A write committed while no vectorizer is attached still records that
    /// its object owes a vector (a `Pending` state). Attaching enqueues every
    /// such state on `vectorizer`, after waiting for any write still staging
    /// one to finish; if that fails (a storage error, logged), the states stay
    /// `Pending`, still counted in
    /// [`writes_awaiting_vectorizer`](Self::writes_awaiting_vectorizer), and
    /// the next vectorizer opened over this storage enqueues them.
    /// `restore_objects` (logical import) is deliberately not covered — an
    /// import either carries its vectors over or enqueues a re-embed itself.
    ///
    /// # Panics
    ///
    /// If `vectorizer` was built over a different storage than this database:
    /// its jobs would be written where it never reads them.
    pub fn attach_vectorizer(&self, vectorizer: Arc<Vectorizer>) {
        assert!(
            vectorizer.uses_storage(self.storage()),
            "attach_vectorizer: the vectorizer must be built over this database's storage"
        );
        let slot = &self.vectorizer;
        slot.current.store(Some(Arc::clone(&vectorizer)));
        // Wait out every write that read `current` before the store.
        drop(slot.unattached_writes.write());
        let staged = slot.awaiting_vectorizer.load(Ordering::Acquire);
        match vectorizer.adopt_unassigned_jobs() {
            Ok(()) => {
                // Saturating: two attaches racing may both have adopted the
                // same writes.
                let _ = slot.awaiting_vectorizer.try_update(
                    Ordering::AcqRel,
                    Ordering::Acquire,
                    |n| Some(n.saturating_sub(staged)),
                );
            }
            Err(e) => eprintln!(
                "attach_vectorizer: could not enqueue the writes made with no \
                 vectorizer attached ({e}); they stay pending until the next open"
            ),
        }
    }

    /// The vectorizer attached with [`attach_vectorizer`](Self::attach_vectorizer), if any.
    pub fn attached_vectorizer(&self) -> Option<Arc<Vectorizer>> {
        self.vectorizer.current.load_full()
    }

    /// How many embedding jobs writes have staged while no vectorizer was
    /// attached, since this database opened, that no vectorizer has enqueued
    /// yet. Their objects are durably `Pending`: attaching a vectorizer, or
    /// the next open of one, enqueues them.
    pub fn writes_awaiting_vectorizer(&self) -> u64 {
        self.vectorizer.awaiting_vectorizer.load(Ordering::Acquire)
    }

    /// The embedding jobs a write of `(object_id, fields)` rows of one type
    /// owes: one per row and `@vectorize` field of the type whose source field
    /// the row names. The common case, a write that owes nothing, costs one
    /// scan of the type's fields.
    pub(crate) fn vectorize_jobs<'a>(
        &self,
        type_name: &str,
        rows: impl IntoIterator<Item = (u64, &'a FieldMap)>,
    ) -> EngineResult<Vec<StagedJob>> {
        let Some(templates) = self.vectorize_templates(type_name)? else {
            return Ok(Vec::new());
        };
        let mut jobs = Vec::new();
        for (object_id, fields) in rows {
            for t in &templates {
                if fields.contains_key(&t.source_field) {
                    jobs.push(StagedJob {
                        type_id: t.type_id,
                        field_id: t.field_id,
                        job: VectorizeJob {
                            type_name: type_name.to_string(),
                            object_id,
                            source_field: t.source_field.clone(),
                            vector_field: t.vector_field.clone(),
                            model: t.model.clone(),
                        },
                    });
                }
            }
        }
        Ok(jobs)
    }

    /// Stage `jobs` in `txn`. With a vectorizer attached each job is queued;
    /// without one only the `Pending` state is written (stamped
    /// [`UNASSIGNED_JOB`]). Keep the result until `txn` has committed (then
    /// call [`StagedVectorize::committed`]) or been abandoned.
    pub(crate) fn stage_vectorize(
        &self,
        txn: &mut Transaction,
        jobs: &[StagedJob],
    ) -> EngineResult<StagedVectorize> {
        if jobs.is_empty() {
            return Ok(StagedVectorize::default());
        }
        let slot = &self.vectorizer;
        // With no vectorizer seen, take the guard and look again: an attach
        // that stored its vectorizer before the guard was taken is seen now,
        // and one that stores it later waits for this write.
        let (attached, guard) = match slot.current.load_full() {
            Some(vectorizer) => (Some(vectorizer), None),
            None => {
                let guard = slot.unattached_writes.read_arc();
                match slot.current.load_full() {
                    Some(vectorizer) => (Some(vectorizer), None),
                    None => (None, Some(guard)),
                }
            }
        };
        let (reservation, unattached) = match (attached, guard) {
            (Some(vectorizer), _) => (Some(vectorizer.stage_jobs(txn, jobs)?), None),
            (None, guard) => {
                let owed = state_value(VectorState::Pending, UNASSIGNED_JOB);
                for staged in jobs {
                    let key = KeyBuilder::vector_state(
                        staged.type_id,
                        staged.job.object_id,
                        staged.field_id,
                    );
                    self.storage().put_unchecked(txn, &key, owed.clone())?;
                }
                let unattached = guard.map(|g| (Arc::clone(slot), jobs.len() as u64, g));
                (None, unattached)
            }
        };
        Ok(StagedVectorize {
            _reservation: reservation,
            unattached,
        })
    }

    /// The `@vectorize` fields of `type_name` in this handle's schema, with
    /// their catalog ids; `None` when it has none.
    fn vectorize_templates(&self, type_name: &str) -> EngineResult<Option<Vec<DbTemplate>>> {
        let Some(type_def) = self.schema().get_type(type_name) else {
            return Ok(None);
        };
        let mut out = Vec::new();
        for field in &type_def.fields {
            if !matches!(field.field_type, FieldType::Vector(_)) {
                continue;
            }
            let Some(vd) = field.vectorize() else {
                continue;
            };
            // Every field of the handle's schema has a catalog id; a missing
            // one would silently drop the job, so it is an error instead.
            let missing = || EngineError::FieldNotFound {
                type_name: type_name.into(),
                field: field.name.clone(),
            };
            let type_id = *self.type_ids().get(type_name).ok_or_else(missing)?;
            let field_id = *self
                .field_ids()
                .get(&format!("{type_name}.{}", field.name))
                .ok_or_else(missing)?;
            out.push(DbTemplate {
                type_id,
                field_id,
                source_field: vd.source_field.clone(),
                vector_field: field.name.clone(),
                model: vd.model.clone(),
            });
        }
        Ok((!out.is_empty()).then_some(out))
    }
}

/// One `@vectorize` field of a type in the database's schema.
struct DbTemplate {
    type_id: u64,
    field_id: u64,
    source_field: String,
    vector_field: String,
    model: String,
}

#[cfg(test)]
#[path = "auto_vectorize_tests.rs"]
mod tests;

#[cfg(all(test, feature = "crash-fuzz"))]
#[path = "auto_vectorize_crash_fuzz.rs"]
mod crash_fuzz;
