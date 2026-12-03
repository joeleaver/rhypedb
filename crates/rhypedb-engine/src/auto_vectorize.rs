//! Engine-driven enqueue of `@vectorize` embedding jobs on committed writes.
//!
//! A [`Vectorizer`] attached to a [`Database`] with
//! [`attach_vectorizer`](crate::database::DatabaseCore::attach_vectorizer) is
//! handed an embedding job for every committed write that sets a `@vectorize`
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
//! example one written before this hook existed, or one whose post-commit
//! enqueue failed — see below).
//!
//! **Not transactional.** The job is enqueued in its own transaction right
//! after the object's commit (as the server did before), not inside it: the
//! enqueue re-asserts the object's `Pending` vector-state key, which the
//! embedding worker also writes, so staging it in the object's transaction
//! would make a foreground write fail with `WriteConflict` whenever the worker
//! happened to index the same object concurrently. A crash between the two
//! commits therefore still leaves the object unembedded with no `Pending`
//! marker (tracked as W1 in `vectorizer_crash_fuzz.rs`). An enqueue that fails
//! is reported on stderr; the write itself has committed and is not failed.

use std::collections::HashMap;
use std::sync::Arc;

use arc_swap::ArcSwapOption;
use rhypedb_schema::{FieldType, Schema};

use crate::database::DatabaseCore;
use crate::object::FieldMap;
use crate::vectorizer::{VectorizeJob, Vectorizer};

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
    /// The embedding jobs a committed write of `written` to object
    /// `(type_name, object_id)` needs: one per `@vectorize` field of the type
    /// whose source field `written` names. An update that leaves the source
    /// field out gets none: the vector depends only on the source text and
    /// the model. A [`Database`](crate::database::Database) with this
    /// vectorizer attached (`attach_vectorizer`) enqueues these after every
    /// committed write.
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

/// Jobs staged by a write, to enqueue once its commit has landed. Holds the
/// vectorizer that was attached when the jobs were computed, so the same one
/// receives them.
pub(crate) struct PendingVectorize {
    vectorizer: Arc<Vectorizer>,
    jobs: Vec<VectorizeJob>,
}

impl PendingVectorize {
    /// Add `other`'s jobs (a later write of the same transaction) after these.
    /// Both were computed against the vectorizer attached at the time; the
    /// later one is kept, as the one a single write would have used.
    /// Duplicates are dropped once, by [`without`](Self::without).
    pub(crate) fn absorb(&mut self, other: PendingVectorize) {
        self.vectorizer = other.vectorizer;
        self.jobs.extend(other.jobs);
    }

    /// Drop the jobs of objects `gone` says no longer exist (deleted later in
    /// the same transaction), and repeats of a job: one write of an object's
    /// source field after another queues the same job again, and one job
    /// covers both, since it embeds the text current when it runs. `None`
    /// when no job is left.
    pub(crate) fn without(mut self, gone: impl Fn(&str, u64) -> bool) -> Option<Self> {
        let mut seen = std::collections::HashSet::new();
        self.jobs.retain(|j| {
            !gone(&j.type_name, j.object_id)
                && seen.insert((
                    j.type_name.clone(),
                    j.object_id,
                    j.source_field.clone(),
                    j.vector_field.clone(),
                    j.model.clone(),
                ))
        });
        (!self.jobs.is_empty()).then_some(self)
    }
}

impl DatabaseCore {
    /// Attach `vectorizer`, so every committed `create`, `create_batch`,
    /// `update` and `update_if` that sets a `@vectorize` source field enqueues
    /// its embedding job on it — whatever path issued the write. Replaces any
    /// previously attached vectorizer. The attachment is shared with every
    /// handle later rebuilt from this one (schema reload, `_consuming`
    /// migrations), and the database keeps `vectorizer` alive while attached.
    ///
    /// Attach before serving writes: a write committed while no vectorizer is
    /// attached is not embedded until its source field is written again.
    /// `restore_objects` (logical import) is deliberately not covered — an
    /// import either carries its vectors over or enqueues a re-embed itself.
    pub fn attach_vectorizer(&self, vectorizer: Arc<Vectorizer>) {
        self.vectorizer.store(Some(vectorizer));
    }

    /// The vectorizer attached with [`attach_vectorizer`](Self::attach_vectorizer), if any.
    pub fn attached_vectorizer(&self) -> Option<Arc<Vectorizer>> {
        self.vectorizer.load_full()
    }

    /// Compute the jobs for a batch of written `(object_id, fields)` rows of
    /// one type. `None` when no vectorizer is attached or no row names a
    /// `@vectorize` source field — the common case costs one atomic load.
    pub(crate) fn vectorize_jobs<'a>(
        &self,
        type_name: &str,
        rows: impl IntoIterator<Item = (u64, &'a FieldMap)>,
    ) -> Option<PendingVectorize> {
        let vectorizer = self.vectorizer.load_full()?;
        let mut jobs = Vec::new();
        for (object_id, fields) in rows {
            vectorizer.push_jobs_for_write(type_name, object_id, fields, &mut jobs);
        }
        if jobs.is_empty() {
            return None;
        }
        Some(PendingVectorize { vectorizer, jobs })
    }

    /// Enqueue jobs staged by [`vectorize_jobs`](Self::vectorize_jobs) after
    /// the write committed. All of one write's jobs go in one transaction.
    /// A failure is logged, not returned: the write has already committed, and
    /// reporting it as failed would invite the caller to repeat it.
    pub(crate) fn enqueue_vectorize(&self, pending: Option<PendingVectorize>) {
        let Some(PendingVectorize { vectorizer, jobs }) = pending else {
            return;
        };
        if let Err(e) = vectorizer.enqueue_many(&jobs) {
            eprintln!(
                "vectorizer: failed to enqueue {} embedding job(s) after a committed \
                 write to {}; rewrite the source field to retry: {e}",
                jobs.len(),
                jobs[0].type_name,
            );
        }
    }
}

#[cfg(test)]
#[path = "auto_vectorize_tests.rs"]
mod tests;
