//! The delete path: `delete` (and, through `delete_once`, `delete_if`) with
//! its `@on_delete` cascades, and the per-object staging a multi-object
//! [`WriteTxn`](super::WriteTxn) shares with it.

use std::collections::HashMap;

use bytes::Bytes;
use rhypedb_schema::OnDeletePolicy;
use rhypedb_storage::key::KeyBuilder;
use rhypedb_subscribe::{ChangeKind, EdgeOp};

use super::link_events::CascadeEdge;
use super::write_ctx::{DeletedFields, WriteCtx};
use super::*;

/// How a cascaded object was reached: the parent whose delete cascaded to it,
/// the relation that links them, and the cover blob the parent's reverse-edge
/// scan returned for it.
pub(super) struct CascadeCtx {
    /// The parent object: the target of this object's `rel_id` edge.
    pub parent_id: u64,
    /// This object's forward relation to the parent (e.g. `Rating.user` when
    /// cascading from User → Rating).
    pub rel_id: u64,
    /// The rev_edge value of the parent's edge, carrying this object's
    /// forward to-one peer ids.
    pub cover: Bytes,
}

impl DatabaseCore {
    /// Delete an object, enforcing @on_delete policies on all inbound relationships.
    /// Cascades are recursive — if deleting A cascades to B, and B has its own
    /// cascade relationships, those are followed too.
    /// Delete an object (cascading to its owned edges). Untagged: delegates to
    /// [`delete_with_origin`](Self::delete_with_origin) with `origin = None`.
    pub fn delete(&self, type_name: &str, object_id: u64) -> EngineResult<()> {
        self.delete_with_origin(type_name, object_id, None)
    }

    /// Delete an object, tagging EVERY emitted [`ChangeEvent`](rhypedb_subscribe::ChangeEvent) — the top-level
    /// delete and every cascaded delete — with the SAME `origin` (see
    /// [`create_with_origin`](Self::create_with_origin) for the rationale).
    pub fn delete_with_origin(
        &self,
        type_name: &str,
        object_id: u64,
        origin: Option<u64>,
    ) -> EngineResult<()> {
        self.delete_once(type_name, object_id, origin, None).map(|_| ())
    }

    /// One delete attempt in one transaction. With `guard`, the object is
    /// deleted only if it exists and `guard` accepts its current committed
    /// fields; otherwise nothing is staged and the result is `Ok(false)`.
    /// Without one, a missing object is `ObjectNotFound`.
    /// [`delete_if`](Self::delete_if) owns the conflict retry.
    pub(super) fn delete_once(
        &self,
        type_name: &str,
        object_id: u64,
        origin: Option<u64>,
        guard: Option<ObjectGuard<'_>>,
    ) -> EngineResult<bool> {
        let _migration_guard = self.migration_lock.read();
        let _maintenance_guard = self.maintenance_lock.read();
        let mut cx = WriteCtx::new(self, origin);
        if !self.stage_delete(&mut cx, type_name, object_id, guard)? {
            return Ok(false);
        }
        cx.commit()?;
        Ok(true)
    }

    /// Stage the delete of `object_id` and its cascades into `cx` (see
    /// [`delete_once`](Self::delete_once) for `guard` and the result): every
    /// tombstone, the cover rebuilds and generation bumps of survivors that
    /// lost a to-one peer (undone unless `cx` commits), and a Delete event per
    /// deleted object.
    ///
    /// Takes no locks: the caller holds `migration_lock` and
    /// `maintenance_lock` (read) across staging and commit.
    pub(super) fn stage_delete(
        &self,
        cx: &mut WriteCtx<'_>,
        type_name: &str,
        object_id: u64,
        guard: Option<ObjectGuard<'_>>,
    ) -> EngineResult<bool> {
        let type_id = self.resolve_type_id(type_name)?;
        // The tombstone of the `o:` key puts it in the write set, so the guard's
        // decision is protected against a later commit to the object.
        if let Some(g) = guard
            && !self.guard_accepts(&mut cx.txn, (type_name, type_id), object_id, g)?
        {
            return Ok(false);
        }
        // type_id keyed instead of (String, u64) — drops a String alloc
        // per cascaded object. At K=100 that's 100 fewer allocations per
        // User delete. The value is the deleted object's scalar fields,
        // captured by `delete_inner` for the Delete change event (so a
        // subscriber learns *which* object went away — esp. its slug/
        // identifying fields — the same way create/update report them).
        // `None` means no scalar payload: a pure edge-only join row (no
        // scalar fields — capture is skipped even on a top-level delete that
        // read the blob for its existence check), or an object already gone
        // in a circular cascade.
        let mut deleted: HashMap<(u64, u64), DeletedFields> = HashMap::with_capacity(128);
        // Arena instead of `Vec<Bytes>` — every tombstone key lives in one
        // pre-sized buffer; `into_keys` produces refcount-only slices
        // when we hand them to `delete_batch`. At K=100 that's ~500
        // mallocs replaced by ONE.
        let mut arena = TombstoneArena::new();
        let mut peer_losses: Vec<PeerLoss> = Vec::new();
        // The edges the cascade removes, for the survivors' `Unlink` events.
        let mut removed: Vec<CascadeEdge<'_>> = Vec::new();

        // Top-level delete: verify existence (per public API contract).
        // Pass `None` for the cascade context — there's no parent rev_edge
        // value to extract peer targets from.
        self.delete_inner(
            &mut cx.txn,
            type_id,
            object_id,
            true,
            &mut deleted,
            &mut arena,
            &mut cx.ft_delta,
            None,
            &mut peer_losses,
            &mut removed,
        )?;

        // Surviving objects that lost a to-one peer (an `@on_delete(remove)`
        // edge to a deleted object): rebuild their other reverse-edge covers
        // so none still lists the deleted peer. Staged BEFORE the tombstones:
        // the last write per key wins, so an entry this cascade also deletes
        // stays deleted.
        let bumped = self.restage_after_peer_losses(&mut cx.txn, &deleted, &peer_losses)?;
        for (t, id, generation) in bumped {
            cx.undo_bump(t, id, generation);
            cx.refresh_covers(t, id);
        }

        self.storage.delete_batch(&mut cx.txn, &arena.into_keys())?;

        // An object that survives the cascade (the source of an
        // `@on_delete(remove)` edge to a deleted object, or the target of a
        // deleted object's edge) gets the `Unlink` an `unlink` of that edge
        // would give it (GH #80). The deleted end gets none: the commit
        // marks it `Deleted`, and its `Delete` event reports the change.
        // Recorded before the Delete events, which consume `deleted`; the
        // commit publishes object events first regardless.
        let name = |t: u64| self.type_name_by_id.get(&t).map(String::as_str).unwrap_or_default();
        let survives = |t: u64, id: u64| !deleted.contains_key(&(t, id));
        for e in &removed {
            if !survives(e.source_type_id, e.source_id) && !survives(e.target_type_id, e.target_id) {
                continue; // both ends' `Delete` events report it
            }
            cx.edge_event(&EdgeWrite {
                op: EdgeOp::Unlink,
                source_type: name(e.source_type_id),
                source_id: e.source_id,
                field: e.field,
                target_type: name(e.target_type_id),
                target_id: e.target_id,
            })?;
        }
        // One Delete event per deleted object; the commit also drops their
        // in-memory generations (their `g:` keys were tombstoned above).
        for ((del_type_id, del_id), fields) in deleted {
            let del_type = self
                .type_name_by_id
                .get(&del_type_id)
                .map(String::as_str)
                .unwrap_or_default();
            cx.object_event(ChangeKind::Delete, (del_type, del_type_id, del_id), None, fields);
        }
        Ok(true)
    }

    /// Internal recursive delete. The `deleted` set prevents infinite loops
    /// if there are circular cascade relationships.
    ///
    /// `verify_exists`: only the top-level public delete needs the
    /// existence check. Cascade-recursive calls receive IDs from the
    /// reverse-edge scan we just did — those objects provably exist, so the
    /// LSM probe is pure waste.
    /// `cascade_ctx` carries the [`CascadeCtx`] captured by the parent's
    /// inbound scan. When present:
    ///   * `rel_id` is the relation the parent used to find us (e.g.
    ///     `Rating.user` when cascading from User → Rating). The parent
    ///     already staged tombstones for both directions of the edge to
    ///     itself, so this call must NOT re-stage that edge. For a to-one
    ///     relation that edge is the relation's only one, so the outbound
    ///     walk skips the relation. For a to-many relation it still scans it
    ///     and skips only the edge to `parent_id`: the edges to every other
    ///     target die with this object too (GH #85).
    ///   * The cover bytes are the rev_edge value the parent's scan
    ///     returned. With symmetric covers (inline-relations create or
    ///     update-time refresh), this blob carries every OTHER forward 1:1
    ///     target id directly — extract via `find_u64_field_in_raw` and
    ///     stage tombstones without a per-relation `scan_prefix`. At
    ///     K=100 cascading Ratings this drops 200 LSM scans per User
    ///     delete.
    ///
    /// `removed` collects every edge the walk tombstones between an object it
    /// deletes and one it does not reach (an `@on_delete(remove)` source, or
    /// an outbound target), for the survivors' `Unlink` events. It may also
    /// hold edges whose ends both end up deleted; those get no event.
    // Internal staging helper: the args are cohesive (txn + identity +
    // delete-mode flags); grouping them into a struct would add indirection
    // without clarity.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn delete_inner<'s>(
        &'s self,
        txn: &mut rhypedb_storage::mvcc::Transaction,
        type_id: u64,
        object_id: u64,
        verify_exists: bool,
        deleted: &mut HashMap<(u64, u64), DeletedFields>,
        arena: &mut TombstoneArena,
        ft_delta: &mut StatsDelta,
        cascade_ctx: Option<CascadeCtx>,
        peer_losses: &mut Vec<PeerLoss>,
        removed: &mut Vec<CascadeEdge<'s>>,
    ) -> EngineResult<()> {
        if deleted.contains_key(&(type_id, object_id)) {
            return Ok(()); // already deleted in this cascade chain
        }
        // Reserve the slot now (no payload yet); the blob read below fills it
        // in when this type carries scalar fields. A plain insert here would
        // clobber a prior capture on a circular-cascade re-hit — but the
        // `contains_key` guard above already returned for that case.
        deleted.insert((type_id, object_id), None);

        // One HashMap lookup → all the per-type schema info the cascade
        // walk needs. Saves repeated `schema.get_type` / `rel_ids.get` /
        // `format!("Type.field")` per cascaded object.
        let meta = self.cascade_meta_by_id.get(&type_id).ok_or_else(|| {
            EngineError::TypeNotFound(
                self.type_name_by_id
                    .get(&type_id)
                    .cloned()
                    .unwrap_or_else(|| format!("type_id={type_id}")),
            )
        })?;

        // Card 2d: deletes (incl. cascades) into a migrating type are now
        // ALLOWED — the object and its `<field>__shadow` siblings are dropped
        // together with the rest of the object blob, so the migration stays
        // consistent (a deleted row simply never reaches cutover).

        // Read the object payload when we need it for: unique-index cleanup,
        // secondary-index cleanup, the top-level existence check, OR capturing
        // the deleted object's scalar fields for the Delete change event
        // (`has_scalar`). It's skipped entirely for pure edge-only join rows
        // (Rating in the bench) — they carry no scalar payload to clean up or
        // report, so the cascade never touches their object blob. `has_scalar`
        // is a superset of `has_unique`/`has_indexed`, so this gate is
        // effectively "scalar-bearing type OR a verify".
        let type_idx_fields = self.indexed_fields.get(&meta.type_name);
        // The Delete event's field payload is only worth reading the blob for
        // (and decoding + JSON-copying, inside the txn) when someone is
        // subscribed. A subscriber added mid-delete gets the event without
        // fields — the same shape an edge-only type's delete already has.
        let capture_fields = meta.has_scalar && self.subscriptions.has_subscribers();
        if meta.has_unique || meta.has_indexed || capture_fields || verify_exists {
            let obj_key = KeyBuilder::object(type_id, object_id);
            let obj_data = self.storage.get(txn, &obj_key)?;
            if obj_data.is_none() && verify_exists {
                return Err(EngineError::ObjectNotFound {
                    type_name: meta.type_name.clone(),
                    object_id,
                });
            }
            // Cascade-recursive call against an object that's already
            // gone (e.g. a circular cascade chain). Continue silently.
            if let Some(data) = &obj_data {
                let mut fields = deserialize_fields(data);
                self.stage_ordered_index_delete(
                    &meta.type_name,
                    type_id,
                    &fields,
                    object_id,
                    arena,
                );
                if meta.has_unique
                    && let Some(type_def) = self.schema.get_type(&meta.type_name)
                {
                    for field_def in &type_def.fields {
                        if field_def.is_unique()
                            && let Some(value) = fields.get(&field_def.name)
                            && !matches!(value, Value::Null)
                        {
                            let field_key = format!("{}.{}", meta.type_name, field_def.name);
                            let field_id = self.field_ids[&field_key];
                            let value_bytes = value_to_index_bytes(value);
                            arena.push_unique_index(type_id, field_id, &value_bytes);
                        }
                    }
                }
                if let Some(idx_fields) = type_idx_fields {
                    for ifd in idx_fields {
                        let Some(value) = fields.get(&ifd.name) else {
                            continue;
                        };
                        if matches!(value, Value::Null) {
                            continue;
                        }
                        match ifd.kind {
                            IndexedKind::Integer => {
                                if let Some(encoded) = encode_int_for_zone(value) {
                                    arena.push_field_index(
                                        type_id,
                                        ifd.field_id,
                                        &encoded,
                                        object_id,
                                    );
                                }
                            }
                            IndexedKind::Bool => {
                                if let Some(encoded) = encode_bool_for_index(value) {
                                    arena.push_field_index(
                                        type_id,
                                        ifd.field_id,
                                        &encoded,
                                        object_id,
                                    );
                                }
                            }
                            IndexedKind::Float => {
                                if let Some(encoded) = encode_float_for_index(value) {
                                    arena.push_field_index(
                                        type_id,
                                        ifd.field_id,
                                        &encoded,
                                        object_id,
                                    );
                                }
                            }
                            IndexedKind::String => {
                                if let Value::String(s) = value {
                                    let encoded = encode_str_for_index(s);
                                    arena.push_field_index_var(
                                        type_id,
                                        ifd.field_id,
                                        &encoded,
                                        object_id,
                                    );
                                }
                            }
                            IndexedKind::Bytes => {
                                if let Value::Bytes(b) = value {
                                    let encoded = encode_bytes_for_index(b);
                                    arena.push_field_index_var(
                                        type_id,
                                        ifd.field_id,
                                        &encoded,
                                        object_id,
                                    );
                                }
                            }
                        }
                    }
                }

                // Full-text rows: every posting of every term in the value,
                // plus the `l:` doc row. Re-tokenizing the stored value is
                // the only way to enumerate the postings (the index is keyed
                // term-first), and it is exactly what the write path did.
                if let Some(ft_fields) = self.fulltext_fields.get(&meta.type_name) {
                    for ff in ft_fields {
                        if let Some(Value::String(text)) = fields.get(&ff.name) {
                            // The `l:` row is ALWAYS tombstoned when the value was a
                            // String — even for an object written before `@fulltext`
                            // was added (no rows yet): the tombstone puts the key in
                            // this txn's write set, so a backfill chunk that is
                            // indexing this very object right now conflicts with us
                            // instead of resurrecting a deleted document. The
                            // posting tombstones and the stats delta, though, are
                            // gated on the row's presence (the witness that the
                            // object was indexed and counted).
                            let doc_key = KeyBuilder::fulltext_doc(
                                type_id,
                                ff.field_id,
                                ff.generation,
                                object_id,
                            );
                            let was_indexed = self.storage.get(txn, &doc_key)?.is_some();
                            if !was_indexed {
                                arena.push_fulltext_doc(type_id, ff.field_id, ff.generation, object_id);
                                continue;
                            }
                            let doc = tokenize_for_index(ff, text);
                            arena.reserve(doc.terms.len() + 1);
                            for (term, _) in &doc.terms {
                                arena.push_fulltext_posting(
                                    type_id,
                                    ff.field_id,
                                    ff.generation,
                                    &encode_term(term),
                                    object_id,
                                );
                            }
                            arena.push_fulltext_doc(type_id, ff.field_id, ff.generation, object_id);
                            ft_delta.add(type_id, ff.field_id, -1, -(doc.doc_len as i64));
                        }
                    }
                }

                // Capture the deleted object's scalar fields for the Delete
                // change event — the same payload create/update emit, so a
                // subscriber learns *which* object went away (esp. its
                // slug/identifying fields), not just an opaque id. Strip the
                // migration shadow siblings and retired-field names first: they
                // live in the on-disk blob but must NEVER reach a caller (a
                // reserved namespace / a name the current schema doesn't know).
                // `fields` is otherwise scalar-only — relations are edges, not
                // blob entries — so this mirrors create/update's scalar set.
                //
                // Gated on `has_scalar` (NOT just "the blob was read"): a
                // top-level delete reads the blob for the existence check even
                // for an edge-only type, but such a type has no identifying
                // scalar data — leave its slot `None` so a DIRECT delete of an
                // edge-only row agrees with a CASCADE delete of the same type
                // (both `None`) instead of emitting an empty `Some({})`.
                if capture_fields {
                    self.strip_tombstoned_fields(&meta.type_name, &mut fields);
                    if let Some(slot) = deleted.get_mut(&(type_id, object_id)) {
                        *slot = Some(fields_to_json(&fields));
                    }
                }
            }
        }

        // Inbound relationships. `scan_prefix_raw` returns rev_edge values
        // verbatim so the cover blob can ride along to the recursive call.
        // Stage tombstones directly into the arena as we scan — historical
        // `edges_to_remove` Vec was a 200-element intermediate at K=100,
        // paid for by Vec doublings + a second loop that just copied the
        // same tuples. Tracking `arena_start` lets us truncate on a deny
        // violation.
        let arena_start = arena.len();
        // (source_type_id, source_id, source_rel_id, source_cover_bytes)
        let mut objects_to_cascade: Vec<(u64, u64, u64, Bytes)> = Vec::new();
        let mut deny_info: Option<(String, String)> = None;

        if let Some(incoming) = self.incoming_relations.get(&type_id) {
            'incoming: for inc in incoming {
                let rev_prefix = KeyBuilder::reverse_edge_prefix(object_id, inc.rel_id);
                let reverse_edges = self.scan_prefix_raw(txn, &rev_prefix)?;
                if reverse_edges.is_empty() {
                    continue;
                }
                match inc.policy {
                    OnDeletePolicy::Deny => {
                        deny_info = Some((inc.source_type.clone(), inc.source_field.clone()));
                        break 'incoming;
                    }
                    OnDeletePolicy::Remove => {
                        arena.reserve(2 * reverse_edges.len());
                        for (source_id, _) in reverse_edges {
                            arena.push_edge(source_id, inc.rel_id, object_id);
                            arena.push_reverse_edge(object_id, inc.rel_id, source_id);
                            removed.push(CascadeEdge {
                                source_type_id: inc.source_type_id,
                                source_id,
                                field: &inc.source_field,
                                target_type_id: type_id,
                                target_id: object_id,
                            });
                            if !inc.is_many {
                                peer_losses.push(PeerLoss {
                                    source_type_id: inc.source_type_id,
                                    source_id,
                                    rel_id: inc.rel_id,
                                    field: inc.source_field.clone(),
                                    target_type_id: type_id,
                                });
                            }
                        }
                    }
                    OnDeletePolicy::Cascade => {
                        arena.reserve(2 * reverse_edges.len());
                        objects_to_cascade.reserve(reverse_edges.len());
                        for (source_id, source_cover) in reverse_edges {
                            arena.push_edge(source_id, inc.rel_id, object_id);
                            arena.push_reverse_edge(object_id, inc.rel_id, source_id);
                            objects_to_cascade.push((
                                inc.source_type_id,
                                source_id,
                                inc.rel_id,
                                source_cover,
                            ));
                        }
                    }
                }
            }
        }

        if let Some((ref_type, ref_field)) = deny_info {
            arena.truncate(arena_start);
            return Err(EngineError::DeleteDenied {
                type_name: meta.type_name.clone(),
                object_id,
                referencing_type: ref_type,
                referencing_field: ref_field,
            });
        }

        // Recursively delete cascade targets. The IDs came from a reverse-
        // edge scan we just did inside this same txn, so they provably
        // exist — skip the existence check on the recursive call. The
        // rev_edge value (cover blob) goes with each child, paired with
        // the rel_id that walked us there.
        for (cascade_type_id, cascade_id, cascade_rel_id, cascade_cover) in objects_to_cascade {
            self.delete_inner(
                txn,
                cascade_type_id,
                cascade_id,
                false,
                deleted,
                arena,
                ft_delta,
                Some(CascadeCtx {
                    parent_id: object_id,
                    rel_id: cascade_rel_id,
                    cover: cascade_cover,
                }),
                peer_losses,
                removed,
            )?;
        }

        // Outbound edge tombstones. Two halves:
        //   1) Cover-extract: pull every forward 1:1 peer target id out
        //      of the parent-supplied cover blob via
        //      `find_u64_field_in_raw`. Skip parent's rel_id (handled
        //      below). Mark covered.
        //   2) Fallback `scan_prefix_raw` for relations not covered
        //      (many-relations always; forward 1:1 with no peer at the
        //      cover-write time).
        // The parent's own edge was tombstoned by the parent. A to-one
        // parent relation holds nothing else, so it is covered outright; a
        // to-many one is scanned like any other, skipping only the edge to
        // the parent (`parent_edge`), so its edges to other targets don't
        // dangle (GH #85).
        // Tiny Vec — typical type has ≤ 4 forward relations, linear-scan
        // `contains` is faster than a HashSet at that size.
        let mut covered_rel_ids: Vec<u64> = Vec::with_capacity(4);
        let mut parent_edge: Option<(u64, u64)> = None;
        if let Some(CascadeCtx {
            parent_id,
            rel_id: parent_rel_id,
            ref cover,
        }) = cascade_ctx
        {
            let parent_rel_is_many = meta
                .forward_relations
                .iter()
                .any(|rel| rel.rel_id == parent_rel_id && rel.is_many);
            if parent_rel_is_many {
                parent_edge = Some((parent_rel_id, parent_id));
            } else {
                covered_rel_ids.push(parent_rel_id);
            }
            // Peer ids from an unsound store's cover may be stale: taking one
            // would tombstone an edge that is gone and leave the real one
            // dangling, so those stores scan the edge index instead.
            if !cover.is_empty() && self.cover_peers_sound() {
                for rel in &meta.forward_relations {
                    if rel.is_many || rel.rel_id == parent_rel_id {
                        continue;
                    }
                    if let Some(target_id) =
                        crate::object::find_u64_field_in_raw(cover, &rel.field_name)
                    {
                        arena.push_edge(object_id, rel.rel_id, target_id);
                        arena.push_reverse_edge(target_id, rel.rel_id, object_id);
                        covered_rel_ids.push(rel.rel_id);
                        removed.push(CascadeEdge {
                            source_type_id: type_id,
                            source_id: object_id,
                            field: &rel.field_name,
                            target_type_id: rel.target_type_id,
                            target_id,
                        });
                    }
                }
            }
        }

        for rel in &meta.forward_relations {
            if covered_rel_ids.contains(&rel.rel_id) {
                continue;
            }
            let edge_prefix = KeyBuilder::edge_prefix(object_id, rel.rel_id);
            let outbound = self.scan_prefix_raw(txn, &edge_prefix)?;
            for (target_id, _) in &outbound {
                if parent_edge == Some((rel.rel_id, *target_id)) {
                    continue; // the parent's edge: tombstoned by the parent
                }
                arena.push_edge(object_id, rel.rel_id, *target_id);
                arena.push_reverse_edge(*target_id, rel.rel_id, object_id);
                removed.push(CascadeEdge {
                    source_type_id: type_id,
                    source_id: object_id,
                    field: &rel.field_name,
                    target_type_id: rel.target_type_id,
                    target_id: *target_id,
                });
            }
        }

        // Stage the object's own tombstone.
        arena.push_object(type_id, object_id);

        // Drop the persisted `g:` generation key — but only for objects that
        // were UPDATED (generation >= 2). A never-updated object has no `g:`
        // key on disk (born-at-1 lives in memory; existence comes from the
        // `o:` key), so tombstoning it would be pure WAL+SST bloat. The atomic
        // `version_counter_count` skips even the RwLock acquire when the
        // counter map is empty.
        if self
            .version_counter_count
            .load(std::sync::atomic::Ordering::Relaxed)
            != 0
        {
            let was_updated = self.version_counters.read().was_updated(type_id, object_id);
            if was_updated {
                arena.push_object_version(type_id, object_id);
            }
        }

        Ok(())
    }

    /// The cascade-delete half of [`restage_peer_covers`](Self::restage_peer_covers):
    /// for every object that survives the cascade but lost a to-one edge to a
    /// deleted object, rebuild its other reverse-edge covers with the lost
    /// relations' new peers (an edge to a surviving target if the relation
    /// still has one, else none), and stage its generation bump. Returns the
    /// bumped objects, for the caller to roll back on a failed commit and to
    /// enqueue for cover refresh after a successful one.
    fn restage_after_peer_losses(
        &self,
        txn: &mut rhypedb_storage::mvcc::Transaction,
        deleted: &HashMap<(u64, u64), DeletedFields>,
        peer_losses: &[PeerLoss],
    ) -> EngineResult<Vec<(u64, u64, u64)>> {
        // Group by surviving source (in first-seen order), keeping one entry
        // per lost relation. A deleted User can cost 100k Rating losses, so
        // the grouping is hashed, not a scan per loss.
        let mut by_source: Vec<((u64, u64), Vec<&PeerLoss>)> = Vec::new();
        let mut slot: HashMap<(u64, u64), usize> = HashMap::new();
        for loss in peer_losses {
            let key = (loss.source_type_id, loss.source_id);
            if deleted.contains_key(&key) {
                continue;
            }
            match slot.get(&key) {
                Some(&i) => {
                    let losses = &mut by_source[i].1;
                    if !losses.iter().any(|l| l.rel_id == loss.rel_id) {
                        losses.push(loss);
                    }
                }
                None => {
                    slot.insert(key, by_source.len());
                    by_source.push((key, vec![loss]));
                }
            }
        }
        let mut bumped = Vec::new();
        let staged: EngineResult<()> = (|| {
            for ((source_type_id, source_id), losses) in &by_source {
                let Some(source_type) = self.type_name_by_id.get(source_type_id) else {
                    continue;
                };
                let mut overrides: Vec<(&str, Option<u64>)> = Vec::with_capacity(losses.len());
                for loss in losses {
                    let remaining = self
                        .scan_prefix_raw(txn, &KeyBuilder::edge_prefix(*source_id, loss.rel_id))?
                        .into_iter()
                        .map(|(t, _)| t)
                        .find(|t| !deleted.contains_key(&(loss.target_type_id, *t)));
                    overrides.push((loss.field.as_str(), remaining));
                }
                self.restage_peer_covers(txn, source_type, *source_id, &overrides)?;
                if let Some(generation) =
                    self.stage_peer_change_bump(txn, *source_type_id, *source_id)?
                {
                    bumped.push((*source_type_id, *source_id, generation));
                }
            }
            Ok(())
        })();
        if let Err(e) = staged {
            for (t, id, generation) in &bumped {
                self.rollback_version(*t, *id, *generation);
            }
            return Err(e);
        }
        Ok(bumped)
    }
}
