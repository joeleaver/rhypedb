//! Engine-driven enqueue of `@vectorize` embedding jobs, in the write's own
//! transaction.
//!
//! A [`Vectorizer`] attached to a [`Database`](crate::database::Database) with
//! [`attach_vectorizer`](crate::database::DatabaseCore::attach_vectorizer) gets
//! an embedding job for every committed write that sets a `@vectorize`
//! source field — `create`, `create_batch`, `update` and the guarded
//! `update_if` — whatever issued it: the server's HTTP or TCP query paths, a
//! single-object or multi-object update, or an embedded caller using the
//! `Database` directly. Before this lived in the engine, only the server's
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
//! `@vectorize` object with neither a vector nor a `Pending` marker (W1). The
//! `Pending` state is an unchecked put, so the write never fails with
//! `WriteConflict` because the embedding worker was settling the same object;
//! the worker detects the newer job instead (see `vectorizer::jobs`).
//!
//! **Which fields.** The jobs come from the database handle's OWN schema, so a
//! schema reload that adds a `@vectorize` field, or renames a source field,
//! takes effect for the next write. A vectorizer built from an older schema
//! cannot embed a field it does not know: it defers those jobs, counting them
//! in [`IndexingStatus::awaiting_reopen`](crate::vectorizer::IndexingStatus::awaiting_reopen)
//! and reporting each field once, and they stay `Pending` until a vectorizer
//! built from the current schema opens. With no vectorizer attached at all, a
//! write stages only the `Pending` state; the next vectorizer to open over the
//! storage enqueues it.

use std::collections::HashMap;
use std::sync::Arc;

use arc_swap::ArcSwapOption;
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
pub(crate) type VectorizerSlot = Arc<ArcSwapOption<Vectorizer>>;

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
pub(crate) struct StagedVectorize {
    _reservation: Option<JobReservation>,
}

impl DatabaseCore {
    /// Attach `vectorizer`, so every `create`, `create_batch`, `update` and
    /// `update_if` that sets a `@vectorize` source field stages its embedding
    /// job on it, in the write's own transaction — whatever path issued the
    /// write. Replaces any previously attached vectorizer. The attachment is
    /// shared with every handle later rebuilt from this one (schema reload,
    /// `_consuming` migrations), and the database keeps `vectorizer` alive
    /// while attached.
    ///
    /// A write committed while no vectorizer is attached still records that
    /// its object owes a vector (a `Pending` state), which the next vectorizer
    /// opened over this storage enqueues; attaching does not sweep for them.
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
        self.vectorizer.store(Some(vectorizer));
    }

    /// The vectorizer attached with [`attach_vectorizer`](Self::attach_vectorizer), if any.
    pub fn attached_vectorizer(&self) -> Option<Arc<Vectorizer>> {
        self.vectorizer.load_full()
    }

    /// Stage, in `txn`, the embedding jobs a write of `(object_id, fields)`
    /// rows of one type owes: one per row and `@vectorize` field of the type
    /// whose source field the row names. With a vectorizer attached each job
    /// is queued; without one only the `Pending` state is written (stamped
    /// [`UNASSIGNED_JOB`]). `None` when the write owes nothing — the common
    /// case costs one scan of the type's fields. Keep the result until `txn`
    /// has committed or been abandoned.
    pub(crate) fn stage_vectorize<'a>(
        &self,
        txn: &mut Transaction,
        type_name: &str,
        rows: impl IntoIterator<Item = (u64, &'a FieldMap)>,
    ) -> EngineResult<Option<StagedVectorize>> {
        let Some(templates) = self.vectorize_templates(type_name)? else {
            return Ok(None);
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
        if jobs.is_empty() {
            return Ok(None);
        }
        let reservation = match self.vectorizer.load_full() {
            Some(vectorizer) => Some(vectorizer.stage_jobs(txn, &jobs)?),
            None => {
                let owed = state_value(VectorState::Pending, UNASSIGNED_JOB);
                for staged in &jobs {
                    let key = KeyBuilder::vector_state(
                        staged.type_id,
                        staged.job.object_id,
                        staged.field_id,
                    );
                    self.storage().put_unchecked(txn, &key, owed.clone())?;
                }
                None
            }
        };
        Ok(Some(StagedVectorize { _reservation: reservation }))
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
