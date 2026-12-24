//! The create paths: `create`, `create_batch` and `restore_objects`, and the
//! per-object staging a multi-object [`WriteTxn`](super::WriteTxn) shares
//! with them.

use std::collections::HashMap;
use std::sync::atomic::Ordering;

use bytes::Bytes;
use rhypedb_schema::FieldType;
use rhypedb_storage::key::KeyBuilder;
use rhypedb_subscribe::{ChangeKind, EdgeOp};

use super::link_events::InlineEdge;
use super::write_ctx::WriteCtx;
use super::{DatabaseCore, EdgeWrite, build_field_index_key, build_inflight_cover, conflict_tokens, validate_value};
use crate::error::{EngineError, EngineResult};
use crate::fulltext::{StatsDelta, tokenize_for_index};
use crate::object::{FieldMap, Object, Value, serialize_fields};

/// What a staged create is.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum CreateKind {
    /// A new object, under an id taken from `next_object_id`. The id is
    /// checked free in the transaction's view: an allocated id is not yet
    /// stored while the write is staged, and a restore with caller-chosen ids
    /// could take it meanwhile. The check makes that an `ObjectIdTaken`
    /// error rather than an overwrite; a restore committing after this
    /// transaction's snapshot writes the same `o:` key, so the commit
    /// conflicts instead. The object's embedding jobs are enqueued after the
    /// commit.
    New,
    /// A restored object, under a caller-chosen id (`restore_objects` checks
    /// it itself, when asked to). No embedding jobs: an import carries its
    /// vectors over or re-embeds itself.
    Restore,
}

impl DatabaseCore {
    /// Create a new object of the given type.
    ///
    /// `fields` may include forward (non-inverse) relation fields whose
    /// value is an integer target id — the engine then writes the forward
    /// edge AND rev_edge as part of the same txn, with symmetric covers
    /// built from the in-memory FieldMap (no per-link `scan_prefix` for
    /// other targets, no extra commits). This collapses the historical
    /// `Type.create + link + link` 3-txn dance into one batched txn.
    /// Create an object. Untagged: delegates to
    /// [`create_with_origin`](Self::create_with_origin) with `origin = None`.
    pub fn create(&self, type_name: &str, fields: FieldMap) -> EngineResult<Object> {
        self.create_with_origin(type_name, fields, None)
    }

    /// Create an object, tagging the emitted [`ChangeEvent`](rhypedb_subscribe::ChangeEvent) with `origin`.
    ///
    /// `origin` is an opaque, caller-owned token surfaced on
    /// [`ChangeEvent::origin`](rhypedb_subscribe::ChangeEvent::origin); pass `None` for an untagged write. A subscriber
    /// that also writes in reaction to the change feed uses it — via
    /// [`SubscriptionFilter::exclude_origin`](rhypedb_subscribe::SubscriptionFilter::exclude_origin) — to skip its own writes and avoid
    /// a write → event → react → write loop.
    pub fn create_with_origin(
        &self,
        type_name: &str,
        fields: FieldMap,
        origin: Option<u64>,
    ) -> EngineResult<Object> {
        // Block under the migration write-barrier: if a rename / change
        // / run_migrations is in flight, wait until it commits so this
        // create observes the post-migration schema (and writes a
        // FieldMap whose keys match the catalog's view of the field).
        let _migration_guard = self.migration_lock.read();
        let _maintenance_guard = self.maintenance_lock.read();
        let object_id = self.next_object_id.fetch_add(1, Ordering::SeqCst);
        let mut cx = WriteCtx::new(self, origin);
        // Single object — no cross-row uniqueness to track, but the helper
        // takes a staged set, so hand it a throwaway one.
        let fields = self.stage_create(&mut cx, type_name, object_id, &fields, &mut HashMap::new(), CreateKind::New)?;
        cx.commit()?;
        Ok(Object {
            type_name: type_name.into(),
            id: object_id,
            fields,
            raw_fields: None,
        })
    }

    /// Stage the create of `object_id` (an id already taken from
    /// `next_object_id`, or a restored one) into `cx`: its writes, its
    /// born-at-1 generation (undone if `cx` does not commit), its full-text
    /// delta, embedding jobs and Create event. `staged_unique` carries the
    /// `@unique` values claimed by earlier rows of the same statement (see
    /// [`stage_create_writes`](Self::stage_create_writes)). Returns the
    /// object's scalar fields.
    ///
    /// Takes no locks: the caller holds `migration_lock` and
    /// `maintenance_lock` (read) across staging and commit.
    pub(super) fn stage_create(
        &self,
        cx: &mut WriteCtx<'_>,
        type_name: &str,
        object_id: u64,
        fields: &FieldMap,
        staged_unique: &mut HashMap<Bytes, u64>,
        kind: CreateKind,
    ) -> EngineResult<FieldMap> {
        // Check catalog state FIRST — a retired type isn't in `self.schema`
        // anymore (the operator removed it), so falling through to
        // `schema.get_type` would yield `TypeNotFound` for retired
        // entities. Surfacing `TypeRetired` instead tells the operator
        // "you removed this, not typoed it."
        let type_id = self.resolve_type_id(type_name)?;
        // Card 2d: writes to a migrating type are NO LONGER quiesced — the
        // double-write hook (apply_migrating_field_hook) stamps the converted
        // shadow inline, so the write carries the migration forward. A migrating
        // field whose converter is unresolved still FAILS CLOSED inside the hook.
        let type_def = self
            .schema
            .get_type(type_name)
            .ok_or_else(|| EngineError::TypeNotFound(type_name.into()))?;
        if kind == CreateKind::New
            && self.storage.get(&cx.txn, &KeyBuilder::object(type_id, object_id))?.is_some()
        {
            return Err(EngineError::ObjectIdTaken {
                type_name: type_name.into(),
                object_id,
            });
        }
        let mut puts: Vec<(Bytes, Bytes)> = Vec::new();
        let mut inline_edges: Vec<InlineEdge> = Vec::new();
        let scalar_fields = self.stage_create_writes(
            &mut cx.txn, type_name, type_def, type_id, object_id, fields, &mut puts,
            staged_unique, &mut cx.ft_delta, &mut inline_edges,
        )?;
        // `stage_create_writes` bumped this object's in-memory generation to 1
        // (born-at-1); `cx` undoes it unless the write lands.
        cx.undo_create(type_id, object_id);
        let object_key = KeyBuilder::object(type_id, object_id);
        let blob = puts
            .iter()
            .find(|(key, _)| *key == object_key)
            .map(|(_, blob)| blob.clone())
            .expect("stage_create_writes stages the object's blob");
        self.storage.put_batch(&mut cx.txn, &puts)?;
        if kind == CreateKind::New {
            cx.vectorize(self.vectorize_jobs(type_name, [(object_id, &scalar_fields)])?);
        }
        cx.object_event(
            ChangeKind::Create,
            (type_name, type_id, object_id),
            Some(blob),
            None,
        );
        // Each inline relation is an edge the create adds (GH #80): its
        // targets' `@inverse` sides get the `Link` a `link` would give them.
        // The new object's own side needs none (its end is `Created`).
        for e in &inline_edges {
            cx.edge_event(&EdgeWrite {
                op: EdgeOp::Link,
                source_type: type_name,
                source_id: object_id,
                field: &e.field,
                target_type: &e.target_type,
                target_id: e.target_id,
            })?;
        }
        Ok(scalar_fields)
    }

    /// Stage all writes for one create-with-inline-relations row.
    ///
    /// Splits `fields` into scalar fields (which form the object payload)
    /// and relation fields (which expand into forward edge + rev_edge
    /// writes). For every forward 1:1 relation being set in this row we
    /// fetch the target's serialized data so the rev_edge's `<name>__cover`
    /// can be populated symmetrically — both sides of a pair of 1:1 links
    /// land with full covers, instead of the historical sequence-dependent
    /// "second link gets a cover, first stays empty" pattern. Cover_v
    /// stamps are read from the in-memory `version_counters` map (a live
    /// never-updated target reads 1; an absent/deleted target reads 0).
    ///
    /// Unique-index puts are issued inline (not buffered into `puts`) so they
    /// commit atomically with the rest of the txn; intra-batch duplicate values
    /// are caught via `staged`, which the caller threads across every row of a
    /// `create_batch` (a buffered put can't be seen by a later row's
    /// `storage.get`). All other writes accumulate into `puts` for the caller to
    /// flush via `put_batch`. Every edge staged from an inline relation is
    /// appended to `inline_edges`, for the caller to record for its events.
    /// Returns the scalar-only `FieldMap` for the response.
    #[allow(clippy::too_many_arguments)]
    fn stage_create_writes(
        &self,
        txn: &mut rhypedb_storage::mvcc::Transaction,
        type_name: &str,
        type_def: &rhypedb_schema::TypeDef,
        type_id: u64,
        object_id: u64,
        fields: &FieldMap,
        puts: &mut Vec<(Bytes, Bytes)>,
        staged: &mut HashMap<Bytes, u64>,
        ft_delta: &mut StatsDelta,
        inline_edges: &mut Vec<InlineEdge>,
    ) -> EngineResult<FieldMap> {
        // First pass: validate, split scalars from relations.
        let mut scalar_fields = FieldMap::new();
        // (field_name, target_id, target_type, target_data, target_version, rel_id, is_1to1_forward)
        let mut links: Vec<(String, u64, String, Bytes, u64, u64, bool)> = Vec::new();

        for (field_name, value) in fields {
            let field_def =
                type_def
                    .get_field(field_name)
                    .ok_or_else(|| EngineError::FieldNotFound {
                        type_name: type_name.into(),
                        field: field_name.clone(),
                    })?;
            validate_value(field_def, value)?;

            match &field_def.field_type {
                FieldType::Relation(rel) => {
                    if field_def.inverse().is_some() {
                        // Inverse relations are virtual — they don't have
                        // their own forward edges, so a value here would
                        // have no place to land.
                        return Err(EngineError::TypeMismatch {
                            field: field_def.name.clone(),
                            expected: "scalar (inverse fields are virtual)".into(),
                            got: value.type_name().into(),
                        });
                    }
                    if matches!(value, Value::Null) {
                        continue;
                    }
                    let target_id: u64 = match value {
                        Value::U64(v) => *v,
                        Value::U32(v) => *v as u64,
                        Value::I32(v) if *v >= 0 => *v as u64,
                        Value::I64(v) if *v >= 0 => *v as u64,
                        _ => {
                            // validate_value already rejected non-integer
                            // values for Relation; this arm only fires on
                            // negative signed integers.
                            return Err(EngineError::TypeMismatch {
                                field: field_def.name.clone(),
                                expected: "relation target id (non-negative integer)".into(),
                                got: value.type_name().into(),
                            });
                        }
                    };
                    let target_type_id = *self
                        .type_ids
                        .get(&rel.target_type)
                        .ok_or_else(|| EngineError::TypeNotFound(rel.target_type.clone()))?;
                    let target_key = KeyBuilder::object(target_type_id, target_id);
                    let target_data = self.storage.get(txn, &target_key)?.ok_or_else(|| {
                        EngineError::ObjectNotFound {
                            type_name: rel.target_type.clone(),
                            object_id: target_id,
                        }
                    })?;
                    // The edge rests on the target existing at this
                    // snapshot: a delete of it committed after must fail
                    // this create (GH #120, see `conflict_tokens`). The new
                    // object's own `o:` key is written below, so a delete of
                    // it (a restored id) conflicts as a write already.
                    conflict_tokens::guard_object_exists(txn, target_type_id, target_id);
                    let target_version = self.snapshot_generation(txn, target_type_id, target_id)?;
                    let rel_key = format!("{type_name}.{field_name}");
                    let rel_id =
                        *self
                            .rel_ids
                            .get(&rel_key)
                            .ok_or_else(|| EngineError::FieldNotFound {
                                type_name: type_name.into(),
                                field: field_name.clone(),
                            })?;
                    let is_1to1_forward = !rel.is_many;
                    links.push((
                        field_name.clone(),
                        target_id,
                        rel.target_type.clone(),
                        target_data,
                        target_version,
                        rel_id,
                        is_1to1_forward,
                    ));
                }
                FieldType::Scalar(_) => {
                    scalar_fields.insert(field_name.clone(), value.clone());
                }
                FieldType::Vector(_) => {
                    return Err(EngineError::TypeMismatch {
                        field: field_def.name.clone(),
                        expected: "scalar or relation".into(),
                        got: value.type_name().into(),
                    });
                }
            }
        }

        // Card 2: double-write the shadow for any field mid-migration into the
        // SERIALIZED blob (shared by the object entry AND every covering-index
        // entry below). Apply it to a clone so `scalar_fields` itself stays
        // shadow-free — the unique-index loop, the in-memory covers, the change
        // event, and the returned Object all iterate `scalar_fields` and must
        // see only real fields. Cloned only while a migration is in flight.
        let serialized = if self
            .migrating_field_count
            .load(std::sync::atomic::Ordering::Relaxed)
            > 0
        {
            let mut with_shadow = scalar_fields.clone();
            self.apply_migrating_field_hook(type_id, type_name, object_id, &mut with_shadow)?;
            serialize_fields(&with_shadow)
        } else {
            serialize_fields(&scalar_fields)
        };

        // Unique-index writes for scalar fields. Issued inline (committed with
        // the txn); `staged` carries claimed values across rows so a duplicate
        // later in the same `create_batch` is rejected.
        for (field_name, value) in &scalar_fields {
            let field_def = type_def.get_field(field_name).unwrap();
            if field_def.is_unique() && !matches!(value, Value::Null) {
                self.check_unique_and_insert(
                    txn, type_name, type_id, field_name, value, object_id, staged,
                )?;
            }
        }

        // Secondary index entries — covering payload = serialized scalars,
        // or empty for `@indexed(cover: false)` and past `cover_max_bytes`
        // (the read then probes `o:`).
        if let Some(idx_fields) = self.indexed_fields.get(type_name) {
            for ifd in idx_fields {
                if let Some(value) = scalar_fields.get(&ifd.name)
                    && !matches!(value, Value::Null)
                    && let Some(key) =
                        build_field_index_key(type_id, ifd.field_id, ifd.kind, value, object_id)
                {
                    puts.push((key, self.index_cover_payload(ifd, &serialized)));
                }
            }
        }

        // Ordered (`@index(...)`) entries, one per declared index.
        self.stage_ordered_index_create(type_name, type_id, &scalar_fields, object_id, puts);

        // Full-text index rows — one posting per distinct term + the `l:`
        // doc row — staged into the same `puts` so they commit with the
        // object (an aborted txn leaves none). A Null / absent value is
        // simply not a document.
        if let Some(ft_fields) = self.fulltext_fields.get(type_name) {
            for ff in ft_fields {
                if let Some(Value::String(text)) = scalar_fields.get(&ff.name) {
                    let doc = tokenize_for_index(ff, text);
                    crate::fulltext::stage_doc_puts(ff, object_id, &doc, puts);
                    ft_delta.add(type_id, ff.field_id, 1, doc.doc_len as i64);
                }
            }
        }

        // Object key.
        puts.push((KeyBuilder::object(type_id, object_id), serialized.clone()));

        // Forward edges + rev_edges with in-memory-built covers. The set
        // of "other forward-1:1 targets" is just the other entries in
        // `links` (no LSM scan_prefix). Symmetric: every rev_edge for this
        // row carries the full peer set, instead of the historical
        // "first link empty, second link covers" asymmetry.
        for (i, link) in links.iter().enumerate() {
            let (field_name, target_id, _, _, _, rel_id, _) = link;
            conflict_tokens::claim_edge_sets(txn, object_id, *rel_id, *target_id);
            puts.push((
                KeyBuilder::edge(object_id, *rel_id, *target_id),
                Bytes::new(),
            ));

            let rev_value =
                build_inflight_cover(self, txn, field_name, *target_id, &links, i)?;
            puts.push((
                KeyBuilder::reverse_edge(*target_id, *rel_id, object_id),
                rev_value,
            ));
        }
        inline_edges.extend(links.into_iter().map(|(field, target_id, target_type, ..)| {
            InlineEdge { field, target_type, target_id }
        }));

        // Born at generation 1 — IN MEMORY ONLY, no persisted `g:` key.
        // Generation 0 means "absent": a live, never-updated object reads
        // version >= 1, while `delete` (via `forget_version`) drops it back to
        // 0, so the fusion reader's `cover_v == object_version && != 0` check
        // rejects a cover for a deleted target (its `cover_v`, taken while
        // alive, can never equal the post-delete live version 0) — closing the
        // never-updated-then-deleted phantom.
        //
        // The born bit is NOT persisted here: an object's existence is already
        // on disk as its `o:` key, and `open()` reconstructs generation 1 for
        // every live object from the `o:*` scan it already runs for
        // `next_object_id` (see `rebuild_with_arc_storage`). A `g:` key is
        // written only when an object is UPDATED (generation >= 2), where the
        // higher value can't be derived from existence alone — so creates and
        // never-updated deletes carry no generation write-amp. Done last so a
        // staging error above leaves no in-memory bump to undo; the caller
        // rolls this back if the commit doesn't land.
        let _ = self.bump_version(type_id, object_id);

        Ok(scalar_fields)
    }


    /// Bulk-create N objects in ONE transaction (one WAL append + commit).
    /// Schema/type lookup is amortized; per-row work mirrors `create` exactly
    /// (validate → build key → serialize → write unique-index entries → put).
    /// Subscription events fire after commit, one per object.
    ///
    /// If any row fails (validation, unique violation, write conflict), the
    /// whole batch rolls back — none of the rows land. This is intentional:
    /// callers reaching for the bulk path want the all-or-nothing shape of
    /// `COPY ... FROM STDIN`, not a partial insert.
    /// Batch-create objects. Untagged: delegates to
    /// [`create_batch_with_origin`](Self::create_batch_with_origin) with
    /// `origin = None`.
    pub fn create_batch(&self, type_name: &str, rows: Vec<FieldMap>) -> EngineResult<Vec<Object>> {
        self.create_batch_with_origin(type_name, rows, None)
    }

    /// Batch-create objects, stamping the SAME `origin` on every per-row Create
    /// event (see [`create_with_origin`](Self::create_with_origin)).
    pub fn create_batch_with_origin(
        &self,
        type_name: &str,
        rows: Vec<FieldMap>,
        origin: Option<u64>,
    ) -> EngineResult<Vec<Object>> {
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let _migration_guard = self.migration_lock.read();
        let _maintenance_guard = self.maintenance_lock.read();
        let mut cx = WriteCtx::new(self, origin);
        // Tracks the @unique values claimed so far in THIS batch. A buffered
        // unique-index put is invisible to a later row's `storage.get` (the
        // whole batch is one statement: reads resolve at the txn snapshot), so
        // without this two rows sharing a `@unique` value would both commit.
        let mut staged_unique: HashMap<Bytes, u64> = HashMap::new();
        let mut out = Vec::with_capacity(rows.len());
        for fields in &rows {
            let id = self.next_object_id.fetch_add(1, Ordering::SeqCst);
            let fields = self.stage_create(&mut cx, type_name, id, fields, &mut staged_unique, CreateKind::New)?;
            out.push(Object {
                type_name: type_name.into(),
                id,
                fields,
                raw_fields: None,
            });
        }
        cx.commit()?;
        Ok(out)
    }

    /// Bulk-insert objects with CALLER-SUPPLIED ids, preserving them exactly —
    /// the import counterpart of [`create_batch`](Self::create_batch), which
    /// instead assigns ids from `next_object_id`. Reuses `stage_create_writes`,
    /// so @unique / @indexed covering entries (and any inline-relation edges)
    /// are rebuilt identically, then advances `next_object_id` PAST the highest
    /// restored id via `fetch_max` — the same monotonic invariant `open()`
    /// reconstructs from the `o:*` scan — so a later `create` can never reuse a
    /// restored id. Because ids are preserved, edges and vectors import verbatim
    /// with no remap table.
    ///
    /// All-or-nothing per call (one txn, one commit), like `create_batch`: any
    /// row that fails validation / @unique rolls the whole call back. Each
    /// `FieldMap` is the object's SCALAR fields (a logical import recreates
    /// relations separately as edges, after every object exists); a relation
    /// field present here is staged inline and so requires its target to exist.
    /// Bulk-restore objects with caller-supplied ids. Untagged: delegates to
    /// [`restore_objects_with_origin`](Self::restore_objects_with_origin) with
    /// `origin = None`.
    pub fn restore_objects(
        &self,
        type_name: &str,
        rows: Vec<(u64, FieldMap)>,
        reject_existing: bool,
    ) -> EngineResult<()> {
        self.restore_objects_with_origin(type_name, rows, reject_existing, None)
    }

    /// Bulk-restore objects, stamping the SAME `origin` on every per-object
    /// Create event (see [`create_with_origin`](Self::create_with_origin)).
    ///
    /// Restored objects enqueue no embedding jobs: an import either carries
    /// its vectors over or enqueues a re-embed itself.
    pub fn restore_objects_with_origin(
        &self,
        type_name: &str,
        rows: Vec<(u64, FieldMap)>,
        reject_existing: bool,
        origin: Option<u64>,
    ) -> EngineResult<()> {
        if rows.is_empty() {
            return Ok(());
        }
        let _migration_guard = self.migration_lock.read();
        let _maintenance_guard = self.maintenance_lock.read();
        let type_id = self.resolve_type_id(type_name)?;
        let mut cx = WriteCtx::new(self, origin);
        let mut staged_unique: HashMap<Bytes, u64> = HashMap::new();
        let mut max_id = 0u64;
        for (object_id, fields) in &rows {
            // Additive (online) restore: refuse an id that already exists rather
            // than overwriting it — restore_objects is an insert path and would
            // leave the prior object's unique/index/edge/fulltext entries stale.
            // A deleted id reads as absent here, so the dump may bring it back:
            // ids are never reused by creates, but a restore names its own.
            if reject_existing {
                let key = KeyBuilder::object(type_id, *object_id);
                if self.storage.get(&cx.txn, &key)?.is_some() {
                    return Err(EngineError::RestoreObjectExists {
                        type_name: type_name.into(),
                        object_id: *object_id,
                    });
                }
            }
            self.stage_create(&mut cx, type_name, *object_id, fields, &mut staged_unique, CreateKind::Restore)?;
            max_id = max_id.max(*object_id);
        }
        cx.commit()?;
        // Advance the id counter past every restored id so a future create
        // cannot collide. fetch_max is monotonic, so chunked calls compose.
        self.next_object_id.fetch_max(max_id + 1, Ordering::SeqCst);
        Ok(())
    }

    /// The id the next create will take (ids already taken by creates still
    /// in flight included): every object id this database has handed out is
    /// below it. A logical export records it so an import can
    /// [`reserve_object_ids`](Self::reserve_object_ids) up to it.
    pub fn next_object_id(&self) -> u64 {
        self.next_object_id.load(Ordering::SeqCst)
    }

    /// Make sure no create hands out an object id below `next`, now or after
    /// any reopen: an import uses it to carry over the source's id
    /// high-water, so an id the source used for an object it then deleted is
    /// not handed out again here either.
    ///
    /// The reservation is stored the way the store remembers any used id
    /// whose object is gone: as a tombstone, here of the object key
    /// `o:<RESERVATION_TYPE_ID>:<next - 1>`. Type id 0 is never allocated
    /// (the catalog numbers types from 1), so the tombstone can shadow no
    /// object. Open seeds the id counter past the highest object id any
    /// tombstone or object names, and compaction keeps each type's highest
    /// tombstone (GH #115).
    pub fn reserve_object_ids(&self, next: u64) -> EngineResult<()> {
        let Some(last) = next.checked_sub(1).filter(|&id| id > 0) else {
            return Ok(());
        };
        let _migration_guard = self.migration_lock.read();
        let _maintenance_guard = self.maintenance_lock.read();
        self.next_object_id.fetch_max(next, Ordering::SeqCst);
        // Conflicts only with another reservation of the same id (or a trimmed
        // conflict log), which a fresh attempt gets past.
        const MAX_CONFLICT_RETRIES: usize = 8;
        let mut attempt = 0;
        loop {
            let mut txn = self.storage.begin_txn();
            let committed = self
                .storage
                .delete(&mut txn, &KeyBuilder::object(RESERVATION_TYPE_ID, last))
                .and_then(|()| self.storage.commit(&mut txn));
            match committed {
                Ok(_) => return Ok(()),
                Err(e) => {
                    self.storage.abort(&mut txn);
                    if !matches!(e, rhypedb_storage::Error::WriteConflict)
                        || attempt == MAX_CONFLICT_RETRIES
                    {
                        return Err(e.into());
                    }
                    attempt += 1;
                }
            }
        }
    }
}

/// The type id of [`reserve_object_ids`](DatabaseCore::reserve_object_ids)'s
/// tombstones. No type ever gets it: the catalog numbers types from 1.
pub(crate) const RESERVATION_TYPE_ID: u64 = 0;
