//! The update path: `update` (and, through `update_once`, `update_if`), and
//! the per-object staging a multi-object [`WriteTxn`](super::WriteTxn) shares
//! with it.

use std::collections::HashMap;

use bytes::Bytes;
use rhypedb_storage::key::KeyBuilder;
use rhypedb_subscribe::ChangeKind;

use super::write_ctx::WriteCtx;
use super::{DatabaseCore, ObjectGuard, serialize_fields, validate_value};
use crate::error::{EngineError, EngineResult};
use crate::object::{FieldMap, Object, Value, deserialize_fields};

impl DatabaseCore {
    /// Update an object's fields. Only the provided fields are updated;
    /// unmentioned fields are preserved.
    /// Update an object. Untagged: delegates to
    /// [`update_with_origin`](Self::update_with_origin) with `origin = None`.
    pub fn update(
        &self,
        type_name: &str,
        object_id: u64,
        updates: FieldMap,
    ) -> EngineResult<Object> {
        self.update_with_origin(type_name, object_id, updates, None)
    }

    /// Update an object, tagging the emitted [`ChangeEvent`](rhypedb_subscribe::ChangeEvent) with `origin`
    /// (see [`create_with_origin`](Self::create_with_origin) for the rationale).
    pub fn update_with_origin(
        &self,
        type_name: &str,
        object_id: u64,
        updates: FieldMap,
        origin: Option<u64>,
    ) -> EngineResult<Object> {
        self.update_once(type_name, object_id, updates, origin, None)?
            .ok_or_else(|| EngineError::ObjectNotFound {
                type_name: type_name.into(),
                object_id,
            })
    }

    /// One update attempt in one transaction. With `guard`, the object is
    /// written only if it exists and `guard` accepts its current committed
    /// fields; otherwise nothing is staged and the result is `Ok(None)`.
    /// Without one, a missing object is `ObjectNotFound` (never `Ok(None)`).
    /// [`update_if`](Self::update_if) owns the conflict retry.
    pub(super) fn update_once(
        &self,
        type_name: &str,
        object_id: u64,
        updates: FieldMap,
        origin: Option<u64>,
        guard: Option<ObjectGuard<'_>>,
    ) -> EngineResult<Option<Object>> {
        let _migration_guard = self.migration_lock.read();
        let _maintenance_guard = self.maintenance_lock.read();
        let mut cx = WriteCtx::new(self, origin);
        let Some(object) = self.stage_update(&mut cx, type_name, object_id, updates, guard)? else {
            return Ok(None);
        };
        cx.commit()?;
        Ok(Some(object))
    }

    /// Stage an update of `object_id` into `cx` (see
    /// [`update_once`](Self::update_once) for `guard` and the result): the
    /// merged blob, its unique / secondary / full-text index maintenance, its
    /// generation bump (undone unless `cx` commits), the cover refresh and
    /// embedding jobs to run after the commit, and its Update event.
    ///
    /// Takes no locks: the caller holds `migration_lock` and
    /// `maintenance_lock` (read) across staging and commit.
    pub(super) fn stage_update(
        &self,
        cx: &mut WriteCtx<'_>,
        type_name: &str,
        object_id: u64,
        updates: FieldMap,
        guard: Option<ObjectGuard<'_>>,
    ) -> EngineResult<Option<Object>> {
        let type_id = self.resolve_type_id(type_name)?;
        // Card 2d: no quiesce — the double-write hook re-stamps the migrating
        // field's shadow over the merged blob (apply_migrating_field_hook).
        let type_def = self
            .schema
            .get_type(type_name)
            .ok_or_else(|| EngineError::TypeNotFound(type_name.into()))?;

        // Validate update fields. Retired fields surface as
        // `FieldRetired` so the operator learns their schema is stale,
        // not "you typoed a field name."
        for (field_name, value) in &updates {
            let field_def = type_def.get_field(field_name).ok_or_else(|| {
                self.field_retired_error(type_name, field_name)
                    .unwrap_or_else(|| EngineError::FieldNotFound {
                        type_name: type_name.into(),
                        field: field_name.clone(),
                    })
            })?;
            validate_value(field_def, value)?;
        }

        let key = KeyBuilder::object(type_id, object_id);

        let Some(existing_data) = self.storage.get(&cx.txn, &key)? else {
            if guard.is_some() {
                return Ok(None); // gone since the filter ran: no longer matches
            }
            return Err(EngineError::ObjectNotFound {
                type_name: type_name.into(),
                object_id,
            });
        };

        let mut fields = deserialize_fields(&existing_data);
        // The compare half of compare-and-set: decided on the version this
        // transaction read. The `o:` put below puts the key in the write set,
        // so a writer that commits after our snapshot makes this commit fail
        // with `WriteConflict` (and `update_if` re-reads and re-decides).
        if let Some(g) = guard
            && !self.run_guard(&mut cx.txn, (type_name, object_id), &fields, g)
        {
            return Ok(None);
        }

        // Check unique constraints for updated fields. This touches a SINGLE
        // object, so there are no earlier rows whose buffered unique puts a
        // later row would miss — the intra-batch hazard simply doesn't arise.
        // Hand the helper a throwaway staged set to satisfy its signature.
        let mut staged_unique: HashMap<Bytes, u64> = HashMap::new();
        for (field_name, value) in &updates {
            let field_def = type_def.get_field(field_name).unwrap();
            if field_def.is_unique() {
                // Remove the old `u:` entry whenever the field HELD a non-null
                // value — independent of the new value. Gating the removal on
                // the NEW value being non-null (as a single combined condition
                // once did) skipped cleanup on an update-to-Null, dangling the
                // `u:<type>:<field>:<old_value>` key → a false UniqueViolation
                // when the freed value is later reused. This mirrors the
                // keyspace contract create (insert-only) and delete
                // (remove-if-stored-non-null) already honour.
                if let Some(old_value) = fields.get(field_name)
                    && !matches!(old_value, Value::Null)
                {
                    self.remove_unique_index(&mut cx.txn, type_name, type_id, field_name, old_value)?;
                }
                // Claim the new value only when it is non-null (Null carries no
                // uniqueness constraint — many rows may be Null at once).
                if !matches!(value, Value::Null) {
                    self.check_unique_and_insert(
                        &mut cx.txn, type_name, type_id, field_name, value, object_id,
                        &mut staged_unique,
                    )?;
                }
            }
        }

        // Full-text index maintenance: for every @fulltext field this update
        // touches, diff the old and new token streams and stage only the
        // difference (deleted terms → tombstones, new/changed terms → puts,
        // the `l:` row when the length changes). Staged into the txn so it
        // commits — or aborts — with the object blob.
        if let Some(ft_fields) = self.fulltext_fields.get(type_name) {
            for ff in ft_fields {
                let Some(new_value) = updates.get(&ff.name) else {
                    continue;
                };
                let old_text = match fields.get(&ff.name) {
                    Some(Value::String(s)) => Some(s.as_str()),
                    _ => None,
                };
                let new_text = match new_value {
                    Value::String(s) => Some(s.as_str()),
                    _ => None,
                };
                self.stage_fulltext_update(
                    &mut cx.txn,
                    type_id,
                    ff,
                    object_id,
                    old_text,
                    new_text,
                    &mut cx.ft_delta,
                )?;
            }
        }

        // Build the NEW field set by merging updates into the old fields.
        // We need both the old values (to look up index entries to remove)
        // and the merged set (to build the covering payload AND the new
        // object entry).
        let old_indexed_snapshot: Vec<Option<Value>> =
            if let Some(idx_fields) = self.indexed_fields.get(type_name) {
                idx_fields
                    .iter()
                    .map(|ifd| fields.get(&ifd.name).cloned())
                    .collect()
            } else {
                Vec::new()
            };

        // `updates` is consumed by the merge below; the embedding jobs depend
        // on which fields THIS update names, so compute them first. The
        // context stages them into the transaction when it commits.
        let vectorize = self.vectorize_jobs(type_name, [(object_id, &updates)])?;
        let any_update = !updates.is_empty();
        let old_ordered_keys = self.ordered_index_keys(type_name, type_id, &fields, object_id);
        for (k, v) in updates {
            fields.insert(k, v);
        }
        self.stage_ordered_index_update(
            &mut cx.txn,
            type_name,
            type_id,
            &fields,
            object_id,
            &old_ordered_keys,
        )?;

        // Card 2: double-write the shadow over the MERGED field set into the
        // SERIALIZED blob. Apply to a clone so the hook adds no shadow to
        // `fields`, which the cover maintenance and returned Object use. (The
        // change event is decoded from the stored blob at publish time, with
        // shadow siblings stripped as a read strips them.) Cloned only while a
        // migration runs.
        let serialized = if self
            .migrating_field_count
            .load(std::sync::atomic::Ordering::Relaxed)
            > 0
        {
            let mut with_shadow = fields.clone();
            self.apply_migrating_field_hook(type_id, type_name, object_id, &mut with_shadow)?;
            serialize_fields(&with_shadow)
        } else {
            serialize_fields(&fields)
        };

        // Maintain secondary-index covering payloads, refresh outbound rev-edge
        // covers, and bump this object's generation — shared with the card-2
        // cutover via `rewrite_object_and_maintain_covers` so cutover provably
        // touches every keyspace a normal update touches (see that method).
        let bumped = self.rewrite_object_and_maintain_covers(
            &mut cx.txn,
            type_name,
            type_id,
            object_id,
            &fields,
            &serialized,
            &old_indexed_snapshot,
            any_update,
        )?;

        cx.undo_bump(type_id, object_id, bumped);
        // The event is built from the stored blob (a refcount clone), at
        // publish time and only if someone is subscribed then.
        self.storage.put(&mut cx.txn, &key, serialized.clone())?;
        cx.vectorize(vectorize);
        // Every other rev_edge that embedded this object as `<name>__cover`
        // (under a different source) now has a stale snapshot; once the commit
        // lands, the cover-refresh worker scans `r:<target>:*` to find those
        // sources and re-runs Phase 1 for each.
        cx.refresh_covers(type_id, object_id);
        cx.object_event(
            ChangeKind::Update,
            (type_name, type_id, object_id),
            Some(serialized),
            None,
        );
        Ok(Some(Object {
            type_name: type_name.into(),
            id: object_id,
            fields,
            raw_fields: None,
        }))
    }
}
