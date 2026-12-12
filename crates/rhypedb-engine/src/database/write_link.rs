//! The edge writes: `link` and `unlink` (and, through `link_once` /
//! `unlink_once`, their guarded `_if` forms), the per-edge staging a
//! multi-object [`WriteTxn`](super::WriteTxn) shares with them, and the
//! to-one peer-change helpers the delete path uses too.

use bytes::Bytes;
use rhypedb_schema::FieldType;
use rhypedb_storage::key::KeyBuilder;
use rhypedb_subscribe::EdgeOp;

use super::write_ctx::WriteCtx;
use super::*;

impl DatabaseCore {
    /// Create a relationship (edge) between two objects.
    /// [`link_with_origin`](Self::link_with_origin) with `origin = None`.
    pub fn link(
        &self,
        source_type: &str,
        source_id: u64,
        field_name: &str,
        target_id: u64,
        edge_fields: Option<FieldMap>,
    ) -> EngineResult<()> {
        self.link_with_origin(source_type, source_id, field_name, target_id, edge_fields, None)
    }

    /// [`link`](Self::link), stamping `origin` on the change events it
    /// publishes: an `Update` with an [`EdgeChange`](rhypedb_subscribe::EdgeChange)
    /// for the source and for each `@inverse` field of the target (see the
    /// `link_events` module). Like
    /// [`create_with_origin`](Self::create_with_origin) for the origin.
    pub fn link_with_origin(
        &self,
        source_type: &str,
        source_id: u64,
        field_name: &str,
        target_id: u64,
        edge_fields: Option<FieldMap>,
        origin: Option<u64>,
    ) -> EngineResult<()> {
        self.link_once(source_type, source_id, field_name, target_id, edge_fields, origin, None)
            .map(|_| ())
    }

    /// One link attempt in one transaction. With `guard`, the edge is written
    /// only if the SOURCE exists and `guard` accepts its current committed
    /// fields (`Ok(false)` otherwise); a missing target is still an error.
    /// [`link_if`](Self::link_if) owns the conflict retry. A commit publishes
    /// its edge events tagged `origin`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn link_once(
        &self,
        source_type: &str,
        source_id: u64,
        field_name: &str,
        target_id: u64,
        edge_fields: Option<FieldMap>,
        origin: Option<u64>,
        guard: Option<ObjectGuard<'_>>,
    ) -> EngineResult<bool> {
        let _migration_guard = self.migration_lock.read();
        let _maintenance_guard = self.maintenance_lock.read();
        let mut cx = WriteCtx::new(self, origin);
        let edge = (source_type, source_id, field_name, target_id);
        if !self.stage_link(&mut cx, edge, edge_fields, guard)? {
            return Ok(false);
        }
        cx.commit()?;
        Ok(true)
    }

    /// Stage linking `source_id.field_name` to `target_id` into `cx` (see
    /// [`link_once`](Self::link_once) for `guard` and the result): the edge
    /// and its covering reverse edge, for a to-one relation the replaced
    /// targets' removal and the source's cover rebuild and generation bump
    /// (undone unless `cx` commits), and the edge events.
    ///
    /// Takes no locks: the caller holds `migration_lock` and
    /// `maintenance_lock` (read) across staging and commit.
    pub(super) fn stage_link(
        &self,
        cx: &mut WriteCtx<'_>,
        (source_type, source_id, field_name, target_id): (&str, u64, &str, u64),
        edge_fields: Option<FieldMap>,
        guard: Option<ObjectGuard<'_>>,
    ) -> EngineResult<bool> {
        let source_type_id = self.resolve_type_id(source_type)?;
        let type_def = self
            .schema
            .get_type(source_type)
            .ok_or_else(|| EngineError::TypeNotFound(source_type.into()))?;

        let field = type_def.get_field(field_name).ok_or_else(|| {
            self.field_retired_error(source_type, field_name)
                .unwrap_or_else(|| EngineError::FieldNotFound {
                    type_name: source_type.into(),
                    field: field_name.into(),
                })
        })?;
        inverse_link::refuse_inverse(source_type, field)?;

        let rel = match &field.field_type {
            FieldType::Relation(r) => r,
            _ => {
                return Err(EngineError::FieldNotFound {
                    type_name: source_type.into(),
                    field: field_name.into(),
                });
            }
        };

        // Validate edge-field values against the relation's declared edge
        // fields — the symmetric guarantee to validate_value() for object
        // fields: every edge field must be declared, and its Value variant must
        // match the declared scalar type. The query language already coerces
        // edge literals to the declared type; this also guards direct callers,
        // so a wrong variant errors instead of silently round-tripping back
        // wrong.
        if let Some(ref ef) = edge_fields {
            for (name, value) in ef {
                let edge_def = rel
                    .edge_fields
                    .iter()
                    .find(|e| e.name == *name)
                    .ok_or_else(|| EngineError::FieldNotFound {
                        type_name: format!("{source_type}.{field_name}"),
                        field: name.clone(),
                    })?;
                validate_edge_value(edge_def, value)?;
            }
        }

        // Verify the target type isn't tombstoned.
        let target_type_id = self.resolve_type_id(&rel.target_type)?;


        // A link does not write the source's `o:` blob, so the guard records a
        // read guard on it: a later commit to the source fails this one.
        if let Some(g) = guard
            && !self.guard_accepts(&mut cx.txn, (source_type, source_type_id), source_id, g)?
        {
            return Ok(false);
        }
        let source_key = KeyBuilder::object(source_type_id, source_id);
        let source_data = self.storage.get(&cx.txn, &source_key)?;
        if source_data.is_none() {
            return Err(EngineError::ObjectNotFound {
                type_name: source_type.into(),
                object_id: source_id,
            });
        }

        let target_key = KeyBuilder::object(target_type_id, target_id);
        if self.storage.get(&cx.txn, &target_key)?.is_none() {
            return Err(EngineError::ObjectNotFound {
                type_name: rel.target_type.clone(),
                object_id: target_id,
            });
        }
        // The edge is written on the strength of both ends existing at this
        // snapshot: a delete of either committed after it must fail this
        // commit, or the edge would dangle (GH #120). The other order, this
        // link committing first, fails the delete through the edge sets
        // claimed below (see `conflict_tokens`).
        conflict_tokens::guard_object_exists(&mut cx.txn, source_type_id, source_id);
        conflict_tokens::guard_object_exists(&mut cx.txn, target_type_id, target_id);

        let rel_key = format!("{source_type}.{field_name}");
        let rel_id = self.rel_ids[&rel_key];
        if self.tombstoned_rel_ids.contains(&rel_id) {
            return Err(EngineError::RelationRetired {
                type_name: source_type.into(),
                relation: field_name.into(),
                relation_id: rel_id,
                retired_at_unix_ms: self
                    .retired_at_ms_by_rel_id
                    .get(&rel_id)
                    .copied()
                    .unwrap_or(0),
            });
        }

        // Write edge + reverse edge.
        let edge_key = KeyBuilder::edge(source_id, rel_id, target_id);
        let rev_key = KeyBuilder::reverse_edge(target_id, rel_id, source_id);

        let edge_value = match edge_fields {
            Some(ef) => serialize_fields(&ef),
            None => Bytes::new(),
        };

        // Covering reverse-edge value: serialize the source's effective fields
        // — its explicit object fields, plus the THIS link's target, plus any
        // other forward 1:1 outbound targets already in the edge index.
        // Inverse-traversal fusion in the executor reads these to satisfy a
        // subsequent forward-1:1 hop without an extra prefix scan per source.
        //
        // We do this on the write path so the reverse-edge scan in the hot
        // executor path stays a single LSM operation. Cost: a few extra
        // prefix scans per link() call (one per OTHER forward 1:1 field on
        // the source type) — paid once at setup, amortized across every
        // subsequent traversal.
        // The cover lists the source's to-one peers as of this snapshot; a
        // concurrent transaction changing one of them must conflict with this
        // one, or the cover keeps the old peer (see `KeyPrefix::PeerGuard`).
        let has_to_one = type_def.fields.iter().any(|f| {
            matches!(&f.field_type, FieldType::Relation(r) if !r.is_many) && f.inverse().is_none()
        });
        if has_to_one {
            self.storage.delete(&mut cx.txn, &KeyBuilder::peer_guard(source_type_id, source_id))?;
        }
        let rev_value = build_covering_rev_value(
            self,
            &cx.txn,
            source_type,
            source_id,
            field_name,
            target_id,
            &[],
        )?;

        self.storage.put(&mut cx.txn, &edge_key, edge_value)?;
        self.storage.put(&mut cx.txn, &rev_key, rev_value)?;
        conflict_tokens::claim_edge_sets(&mut cx.txn, source_id, rel_id, target_id);

        // A to-one link changes a peer id that the source's OTHER reverse
        // edges carry (and that covers embedding the source carry nested):
        // rebuild them in this transaction, or they keep the old peer.
        let to_one = !rel.is_many && field.inverse().is_none();
        // Targets a to-one relink removes, for their `Unlink` events.
        let mut replaced = Vec::new();
        let bumped = if to_one {
            // A to-one relation holds one target: linking a new one replaces
            // any other. (Keeping both left covers naming one while the edge
            // index held two, and a cascade that trusted the cover left the
            // other edge dangling.)
            for (old_target, _) in self.scan_prefix_raw(&cx.txn, &KeyBuilder::edge_prefix(source_id, rel_id))? {
                if old_target != target_id {
                    self.storage.delete(&mut cx.txn, &KeyBuilder::edge(source_id, rel_id, old_target))?;
                    self.storage.delete(&mut cx.txn, &KeyBuilder::reverse_edge(old_target, rel_id, source_id))?;
                    replaced.push(old_target);
                }
            }
            self.restage_peer_covers(&mut cx.txn, source_type, source_id, &[(field_name, Some(target_id))])?;
            self.stage_peer_change_bump(&mut cx.txn, source_type_id, source_id)?
        } else {
            None
        };
        if let Some(generation) = bumped {
            cx.undo_bump(source_type_id, source_id, generation);
            cx.refresh_covers(source_type_id, source_id);
        }

        let edge = |op, target_id| EdgeWrite {
            op,
            source_type,
            source_id,
            field: field_name,
            target_type: &rel.target_type,
            target_id,
        };
        for &old in &replaced {
            cx.edge_event(&edge(EdgeOp::Unlink, old))?;
        }
        cx.edge_event(&edge(EdgeOp::Link, target_id))?;
        Ok(true)
    }

    /// Remove a relationship between two objects.
    /// [`unlink_with_origin`](Self::unlink_with_origin) with `origin = None`.
    pub fn unlink(
        &self,
        source_type: &str,
        source_id: u64,
        field_name: &str,
        target_id: u64,
    ) -> EngineResult<()> {
        self.unlink_with_origin(source_type, source_id, field_name, target_id, None)
    }

    /// [`unlink`](Self::unlink), stamping `origin` on the change events it
    /// publishes (see [`link_with_origin`](Self::link_with_origin)). Unlinking
    /// an edge that does not exist commits nothing visible and publishes
    /// nothing.
    pub fn unlink_with_origin(
        &self,
        source_type: &str,
        source_id: u64,
        field_name: &str,
        target_id: u64,
        origin: Option<u64>,
    ) -> EngineResult<()> {
        self.unlink_once(source_type, source_id, field_name, target_id, origin, None)
            .map(|_| ())
    }

    /// One unlink attempt in one transaction. With `guard`, the edge is removed
    /// only if the source exists and `guard` accepts its current committed
    /// fields (`Ok(false)` otherwise). [`unlink_if`](Self::unlink_if) owns the
    /// conflict retry. Removing an edge that existed publishes its edge events
    /// tagged `origin`.
    pub(super) fn unlink_once(
        &self,
        source_type: &str,
        source_id: u64,
        field_name: &str,
        target_id: u64,
        origin: Option<u64>,
        guard: Option<ObjectGuard<'_>>,
    ) -> EngineResult<bool> {
        let _migration_guard = self.migration_lock.read();
        let _maintenance_guard = self.maintenance_lock.read();
        let mut cx = WriteCtx::new(self, origin);
        let edge = (source_type, source_id, field_name, target_id);
        if self.stage_unlink(&mut cx, edge, guard)?.is_none() {
            return Ok(false);
        }
        cx.commit()?;
        Ok(true)
    }

    /// Stage removing the edge `source_id.field_name -> target_id` into `cx`
    /// (see [`unlink_once`](Self::unlink_once) for `guard`). `Ok(None)`: the
    /// guard refused; `Ok(Some(existed))`: staged, `existed` saying whether
    /// there was an edge to remove (only then is there an edge event).
    ///
    /// Takes no locks: the caller holds `migration_lock` and
    /// `maintenance_lock` (read) across staging and commit.
    pub(super) fn stage_unlink(
        &self,
        cx: &mut WriteCtx<'_>,
        (source_type, source_id, field_name, target_id): (&str, u64, &str, u64),
        guard: Option<ObjectGuard<'_>>,
    ) -> EngineResult<Option<bool>> {
        let source_type_id = self.resolve_type_id(source_type)?;
        if let Some(field) = self.schema.get_type(source_type).and_then(|t| t.get_field(field_name)) {
            inverse_link::refuse_inverse(source_type, field)?;
        }
        let rel_key = format!("{source_type}.{field_name}");
        let rel_id = *self
            .rel_ids
            .get(&rel_key)
            .ok_or_else(|| EngineError::FieldNotFound {
                type_name: source_type.into(),
                field: field_name.into(),
            })?;
        if self.tombstoned_rel_ids.contains(&rel_id) {
            return Err(EngineError::RelationRetired {
                type_name: source_type.into(),
                relation: field_name.into(),
                relation_id: rel_id,
                retired_at_unix_ms: self
                    .retired_at_ms_by_rel_id
                    .get(&rel_id)
                    .copied()
                    .unwrap_or(0),
            });
        }

        // The relation as the schema declares it, for the change event's
        // target type. One the schema does not declare is refused, as `link`
        // refuses it (a retired one already was, above).
        let (field, rel) = match self
            .schema
            .get_type(source_type)
            .and_then(|t| t.get_field(field_name))
        {
            Some(f) => match &f.field_type {
                FieldType::Relation(r) => (f, r),
                _ => {
                    return Err(EngineError::FieldNotFound {
                        type_name: source_type.into(),
                        field: field_name.into(),
                    });
                }
            },
            None => {
                return Err(EngineError::FieldNotFound {
                    type_name: source_type.into(),
                    field: field_name.into(),
                });
            }
        };

        if let Some(g) = guard
            && !self.guard_accepts(&mut cx.txn, (source_type, source_type_id), source_id, g)?
        {
            return Ok(None);
        }

        let edge_key = KeyBuilder::edge(source_id, rel_id, target_id);
        let rev_key = KeyBuilder::reverse_edge(target_id, rel_id, source_id);

        // Whether there is an edge to remove: unlinking a missing edge changes
        // nothing, so it publishes nothing. (A concurrent link or unlink of the
        // same edge writes the same key, so the commit conflicts with it.)
        let existed = self.storage.get(&cx.txn, &edge_key)?.is_some();
        // Removing a to-one link changes a peer id the source's other reverse
        // edges carry (see `link`). Only when the edge exists.
        let to_one = !rel.is_many && field.inverse().is_none();

        self.storage.delete(&mut cx.txn, &edge_key)?;
        self.storage.delete(&mut cx.txn, &rev_key)?;
        conflict_tokens::claim_edge_sets(&mut cx.txn, source_id, rel_id, target_id);

        let bumped = if to_one && existed {
            // The relation's peer from now on: any OTHER edge it still has.
            let remaining = self
                .scan_prefix_raw(&cx.txn, &KeyBuilder::edge_prefix(source_id, rel_id))?
                .into_iter()
                .map(|(t, _)| t)
                .find(|t| *t != target_id);
            self.restage_peer_covers(&mut cx.txn, source_type, source_id, &[(field_name, remaining)])?;
            self.stage_peer_change_bump(&mut cx.txn, source_type_id, source_id)?
        } else {
            None
        };
        if let Some(generation) = bumped {
            cx.undo_bump(source_type_id, source_id, generation);
            cx.refresh_covers(source_type_id, source_id);
        }

        if existed {
            cx.edge_event(&EdgeWrite {
                op: EdgeOp::Unlink,
                source_type,
                source_id,
                field: field_name,
                target_type: &rel.target_type,
                target_id,
            })?;
        }
        Ok(Some(existed))
    }

    /// Rebuild, inside `txn`, the reverse-edge cover of every outbound edge
    /// of `(source_type, source_id)` EXCEPT those of the relations named in
    /// `overrides` — the to-one relations this transaction is relinking or
    /// unlinking (their own entries are written or tombstoned by the caller).
    /// Each rebuilt cover takes those relations' peers from `overrides`, since
    /// a write cannot read its own buffered edge writes (a step of a
    /// `WriteTxn` sees only the steps before it, not its own).
    ///
    /// A reverse edge's cover lists the source's to-one peer ids, which the
    /// query executor's fusion path and cascade delete read as the truth; a
    /// relink that left them alone would serve the old peer (or none).
    pub(super) fn restage_peer_covers(
        &self,
        txn: &mut rhypedb_storage::mvcc::Transaction,
        source_type: &str,
        source_id: u64,
        overrides: &[(&str, Option<u64>)],
    ) -> EngineResult<()> {
        let Some(type_def) = self.schema.get_type(source_type) else {
            return Ok(());
        };
        // Serialize against any other transaction changing a to-one peer of
        // this object (see `KeyPrefix::PeerGuard`).
        if let Some(&type_id) = self.type_ids.get(source_type) {
            self.storage.delete(txn, &KeyBuilder::peer_guard(type_id, source_id))?;
        }
        for field in &type_def.fields {
            if !matches!(field.field_type, FieldType::Relation(_)) || field.inverse().is_some() {
                continue;
            }
            if overrides.iter().any(|(name, _)| *name == field.name) {
                continue;
            }
            let Some(&rel_id) = self.rel_ids.get(&format!("{source_type}.{}", field.name)) else {
                continue;
            };
            if self.tombstoned_rel_ids.contains(&rel_id) {
                continue;
            }
            let edges = self.scan_prefix_raw(txn, &KeyBuilder::edge_prefix(source_id, rel_id))?;
            for (target_id, _) in edges {
                let value = build_covering_rev_value(
                    self,
                    txn,
                    source_type,
                    source_id,
                    &field.name,
                    target_id,
                    overrides,
                )?;
                self.storage.put(txn, &KeyBuilder::reverse_edge(target_id, rel_id, source_id), value)?;
            }
        }
        Ok(())
    }

    /// After a to-one peer of `(type_id, object_id)` changed: bump the
    /// object's generation (staging its persisted `g:` key in `txn`) when
    /// some cover can embed it. Such a cover carries the object's own to-one
    /// peers nested inside it (`with_nested_forward_covers`), so the bump is
    /// what makes readers stop trusting it. Returns whether it bumped — the
    /// caller then rolls the bump back if the commit fails, and enqueues a
    /// cover refresh after it succeeds.
    pub(super) fn stage_peer_change_bump(
        &self,
        txn: &mut rhypedb_storage::mvcc::Transaction,
        type_id: u64,
        object_id: u64,
    ) -> EngineResult<Option<u64>> {
        let embedded = self
            .incoming_relations
            .get(&type_id)
            .is_some_and(|incoming| incoming.iter().any(|inc| !inc.is_many && inc.embeds_target));
        if !embedded {
            return Ok(None);
        }
        let (new_version, own) = self.bump_version(type_id, object_id);
        if let Err(e) = self.storage.put(
            txn,
            &KeyBuilder::object_version(type_id, object_id),
            Bytes::copy_from_slice(&own.to_be_bytes()),
        ) {
            self.rollback_version(type_id, object_id, new_version);
            return Err(e.into());
        }
        Ok(Some(new_version))
    }
}
