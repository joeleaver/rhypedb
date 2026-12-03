//! One write attempt: the storage transaction every staged write goes into,
//! plus everything the write does outside storage, kept until the commit
//! decides its fate.
//!
//! A write (a single `create`/`update`/`delete`/`link`/`unlink`, a batch, or a
//! multi-object [`WriteTxn`](super::WriteTxn)) changes more than storage:
//!
//! * **in-memory generation bumps**, made while staging (covers stamped in the
//!   same transaction read them). They go on an undo log, rolled back in
//!   reverse order if the attempt does not commit, which `Drop` guarantees on
//!   every way out (an error, a conflict, a rejected guard, a panic);
//! * **embedding jobs**, collected step by step and staged into the
//!   transaction just before it commits (see [`crate::auto_vectorize`]), so a
//!   committed `@vectorize` object always has its queue entry and `Pending`
//!   state, crash or not, and an attempt that does not commit owes nothing;
//! * **deferred effects**, applied only once the commit has landed: full-text
//!   statistics, cover refreshes, forgetting the generations of deleted
//!   objects, and the change events.
//!
//! Events are collected, not published inline, so that every event of a
//! commit carries its version, and so that one object written by several
//! steps of a transaction gets one event for its net change (see
//! [`WriteCtx::object_event`]).

use std::collections::{HashMap, HashSet};

use bytes::Bytes;
use rhypedb_storage::key::KeyBuilder;
use rhypedb_storage::mvcc::Transaction;
use rhypedb_subscribe::{ChangeKind, EdgeOp};

use super::link_events::End;
use super::{DatabaseCore, EdgeWrite, fields_to_json};
use crate::auto_vectorize::PendingVectorize;
use crate::vectorizer::StagedJob;
use crate::error::{EngineError, EngineResult};
use crate::fulltext::StatsDelta;
use crate::object::deserialize_fields;

/// The scalar fields a Delete event carries (captured as JSON by the delete
/// staging only while someone is subscribed).
pub(super) type DeletedFields = Option<HashMap<String, serde_json::Value>>;

/// An in-memory generation change to undo if the attempt does not commit.
enum Undo {
    /// A create's born-at-1 bump.
    Create { type_id: u64, object_id: u64 },
    /// An update's (or peer change's) bump to `generation`.
    Bump { type_id: u64, object_id: u64, generation: u64 },
}

/// An object's pending change event: its net change so far in this attempt.
/// A Create or Update holds the object's stored blob (shared, not copied);
/// its fields are decoded at publish time, only if someone is subscribed
/// then.
enum ObjectEvent {
    Create(Bytes),
    Update(Bytes),
    Delete(DeletedFields),
    /// Created and deleted in the same commit: no reader can ever see it, so
    /// there is nothing to report.
    Vanished,
}

/// An edge change, owned (the attempt outlives the borrowed names of the step
/// that staged it): the edge's latest op in this attempt.
struct PendingEdge {
    op: EdgeOp,
    source_type: String,
    source_id: u64,
    field: String,
    target_type: String,
    target_id: u64,
    /// Whether the edge existed at the attempt's snapshot. Read only once a
    /// second step touches the same edge (a single step's op is its net
    /// change); `None` until then.
    existed_before: Option<bool>,
}

/// One write attempt. See the module docs.
pub(super) struct WriteCtx<'a> {
    core: &'a DatabaseCore,
    /// The storage transaction every step stages into.
    pub(super) txn: Transaction,
    origin: Option<u64>,
    undo: Vec<Undo>,
    committed: bool,
    /// The full-text statistics delta, applied after the commit.
    pub(super) ft_delta: StatsDelta,
    vectorize: PendingVectorize,
    cover_refresh: Vec<(u64, u64)>,
    /// `(type_id, object_id)` of objects created / deleted by this attempt.
    created: HashSet<(u64, u64)>,
    deleted: HashSet<(u64, u64)>,
    /// Object events in first-touch order, with each object's slot.
    objects: Vec<((u64, u64), String, ObjectEvent)>,
    object_slot: HashMap<(u64, u64), usize>,
    /// Edge events in first-touch order, with each edge's slot, keyed by
    /// `(source_type, source_id, field, target_id)`.
    edges: Vec<PendingEdge>,
    edge_slot: HashMap<(String, u64, String, u64), usize>,
}

impl<'a> WriteCtx<'a> {
    /// A fresh attempt on a fresh snapshot, whose events carry `origin`.
    pub(super) fn new(core: &'a DatabaseCore, origin: Option<u64>) -> Self {
        Self {
            core,
            txn: core.storage.begin_txn(),
            origin,
            undo: Vec::new(),
            committed: false,
            ft_delta: StatsDelta::default(),
            vectorize: PendingVectorize::default(),
            cover_refresh: Vec::new(),
            created: HashSet::new(),
            deleted: HashSet::new(),
            objects: Vec::new(),
            object_slot: HashMap::new(),
            edges: Vec::new(),
            edge_slot: HashMap::new(),
        }
    }

    /// A create's born-at-1 bump, made by `stage_create_writes`.
    pub(super) fn undo_create(&mut self, type_id: u64, object_id: u64) {
        self.undo.push(Undo::Create { type_id, object_id });
    }

    /// A generation bump to `generation`.
    pub(super) fn undo_bump(&mut self, type_id: u64, object_id: u64, generation: u64) {
        self.undo.push(Undo::Bump { type_id, object_id, generation });
    }

    /// Embedding jobs a step owes, staged into the transaction at commit.
    pub(super) fn vectorize(&mut self, jobs: Vec<StagedJob>) {
        self.vectorize.extend(jobs);
    }

    /// A cover refresh to enqueue after the commit (an object whose
    /// generation this attempt bumped).
    pub(super) fn refresh_covers(&mut self, type_id: u64, object_id: u64) {
        self.cover_refresh.push((type_id, object_id));
    }

    /// Record an object's change for its event. Events coalesce per object to
    /// its net change over the attempt: a create followed by updates is one
    /// `Create` with the final fields; updates are one `Update` with the final
    /// fields; anything followed by a delete is one `Delete`, except that an
    /// object created and deleted in the same commit gets no event at all.
    ///
    /// `blob` is a create's or update's stored object blob. Whether anyone
    /// is subscribed is decided at publish time, not now: a subscriber that
    /// arrives while the write stages has read state from before it, and must
    /// get its event. `deleted` is what a delete captured for its event.
    pub(super) fn object_event(
        &mut self,
        kind: ChangeKind,
        (type_name, type_id, object_id): (&str, u64, u64),
        blob: Option<Bytes>,
        deleted: DeletedFields,
    ) {
        let key = (type_id, object_id);
        let next = match (kind, blob) {
            (ChangeKind::Create, Some(b)) => {
                self.created.insert(key);
                ObjectEvent::Create(b)
            }
            (ChangeKind::Update, Some(b)) => ObjectEvent::Update(b),
            (ChangeKind::Delete, _) => {
                self.deleted.insert(key);
                ObjectEvent::Delete(deleted)
            }
            (kind, None) => unreachable!("a {kind:?} event records its object's blob"),
        };
        let Some(&slot) = self.object_slot.get(&key) else {
            self.object_slot.insert(key, self.objects.len());
            self.objects.push((key, type_name.to_string(), next));
            return;
        };
        let event = &mut self.objects[slot].2;
        *event = match (std::mem::replace(event, ObjectEvent::Vanished), next) {
            (ObjectEvent::Create(_), ObjectEvent::Update(b)) => ObjectEvent::Create(b),
            (ObjectEvent::Create(_), ObjectEvent::Delete(_)) => ObjectEvent::Vanished,
            (ObjectEvent::Vanished, _) => ObjectEvent::Vanished,
            (_, next) => next,
        };
    }

    /// Record an edge added or removed, for its edge events. Events coalesce
    /// per edge to its net change over the attempt: the edge's last op, and
    /// nothing at all for an edge that neither existed before nor exists after
    /// (linked, then unlinked).
    pub(super) fn edge_event(&mut self, e: &EdgeWrite<'_>) -> EngineResult<()> {
        let key = (e.source_type.to_string(), e.source_id, e.field.to_string(), e.target_id);
        if let Some(&slot) = self.edge_slot.get(&key) {
            if self.edges[slot].existed_before.is_none() {
                let existed = self.edge_existed_before(e)?;
                self.edges[slot].existed_before = Some(existed);
            }
            self.edges[slot].op = e.op;
            return Ok(());
        }
        self.edge_slot.insert(key, self.edges.len());
        self.edges.push(PendingEdge {
            op: e.op,
            source_type: e.source_type.to_string(),
            source_id: e.source_id,
            field: e.field.to_string(),
            target_type: e.target_type.to_string(),
            target_id: e.target_id,
            existed_before: None,
        });
        Ok(())
    }

    /// Whether `e`'s edge existed at the attempt's snapshot (before any of its
    /// steps).
    fn edge_existed_before(&self, e: &EdgeWrite<'_>) -> EngineResult<bool> {
        let Some(&rel_id) = self.core.rel_ids.get(&format!("{}.{}", e.source_type, e.field)) else {
            return Ok(false);
        };
        let key = KeyBuilder::edge(e.source_id, rel_id, e.target_id);
        Ok(self.core.storage.get_at(self.txn.snapshot(), &key)?.is_some())
    }

    /// Commit the attempt and, once it has landed, apply its deferred effects
    /// and publish its events at the commit version. On failure nothing was
    /// applied and the in-memory bumps are rolled back (by `Drop`).
    pub(super) fn commit(mut self) -> EngineResult<u64> {
        let core = self.core;
        // Taken before the commit, so its snapshot is older than the commit
        // version: it keeps both the commit version and the one before it
        // (where a deleted peer's fields are read) readable for the events.
        let pin = if self.edges.is_empty() { None } else { core.edge_event_pin() };
        // Stage the embedding jobs in the transaction itself, so they commit
        // (or not) with the writes that owe them. An object this attempt
        // deleted owes none; one written by several steps owes one per field.
        let deleted = &self.deleted;
        let jobs = std::mem::take(&mut self.vectorize)
            .into_owed(|type_id, id| deleted.contains(&(type_id, id)));
        let staged = core.stage_vectorize(&mut self.txn, &jobs)?;
        let version = core.storage.commit(&mut self.txn).map_err(|e| match e {
            rhypedb_storage::Error::WriteConflict => EngineError::WriteConflict,
            other => EngineError::Storage(other),
        })?;
        self.committed = true;
        staged.committed();

        core.apply_fulltext_delta(&self.ft_delta);
        let deleted = &self.deleted;
        let gone = |type_name: &str, id: u64| {
            core.type_ids.get(type_name).is_some_and(|t| deleted.contains(&(*t, id)))
        };
        let mut refreshed = HashSet::new();
        for &(type_id, object_id) in &self.cover_refresh {
            if !deleted.contains(&(type_id, object_id)) && refreshed.insert((type_id, object_id)) {
                core.enqueue_cover_refresh(type_id, object_id);
            }
        }
        // Drop the in-memory generations of everything the commit removed
        // (their persisted `g:` keys were tombstoned inside the transaction).
        for &(type_id, object_id) in deleted {
            core.forget_version(type_id, object_id);
        }

        let origin = self.origin;
        for ((_, object_id), type_name, event) in std::mem::take(&mut self.objects) {
            let (kind, payload) = match event {
                ObjectEvent::Create(b) => (ChangeKind::Create, Ok(b)),
                ObjectEvent::Update(b) => (ChangeKind::Update, Ok(b)),
                ObjectEvent::Delete(d) => (ChangeKind::Delete, Err(d)),
                ObjectEvent::Vanished => continue,
            };
            core.subscriptions
                .publish_with(version, kind, &type_name, object_id, origin, || match payload {
                    Ok(blob) => {
                        // As a read returns it: no migration shadow siblings,
                        // no retired fields.
                        let mut fields = deserialize_fields(&blob);
                        core.strip_tombstoned_fields(&type_name, &mut fields);
                        Some(fields_to_json(&fields))
                    }
                    Err(d) => d,
                });
        }

        if !self.edges.is_empty() {
            let created = &self.created;
            let end = |type_name: &str, id: u64| {
                let key = core.type_ids.get(type_name).map(|t| (*t, id));
                match key {
                    Some(k) if deleted.contains(&k) => End::Deleted,
                    Some(k) if created.contains(&k) => End::Created,
                    _ => End::Kept,
                }
            };
            let edges: Vec<EdgeWrite<'_>> = self
                .edges
                .iter()
                .filter(|e| match e.op {
                    // Removed, having never existed: no reader saw it.
                    EdgeOp::Unlink => e.existed_before != Some(false),
                    // An edge to or from an object this commit deleted does
                    // not exist after it (the delete removed it).
                    EdgeOp::Link => {
                        !gone(&e.source_type, e.source_id) && !gone(&e.target_type, e.target_id)
                    }
                })
                .map(|e| EdgeWrite {
                    op: e.op,
                    source_type: &e.source_type,
                    source_id: e.source_id,
                    field: &e.field,
                    target_type: &e.target_type,
                    target_id: e.target_id,
                })
                .collect();
            core.publish_edge_writes(version, origin, &edges, pin, &end);
        }
        Ok(version)
    }
}

impl Drop for WriteCtx<'_> {
    /// An attempt that did not commit leaves no in-memory trace: undo its
    /// generation bumps, newest first, so an object bumped twice (created then
    /// updated) steps back through each. The buffered writes are discarded
    /// with the transaction.
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        for undo in self.undo.drain(..).rev() {
            match undo {
                Undo::Create { type_id, object_id } => {
                    self.core.rollback_create_version(type_id, object_id);
                }
                Undo::Bump { type_id, object_id, generation } => {
                    self.core.rollback_version(type_id, object_id, generation);
                }
            }
        }
    }
}
