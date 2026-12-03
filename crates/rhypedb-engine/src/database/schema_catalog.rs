//! Schema catalog lookups and renames: resolving type, field and relation
//! names to their catalog ids, stripping tombstoned (retired) fields from read
//! results, the migrated-away and retired-field errors, and the `rename_type` /
//! `rename_field` catalog changes with their `_consuming` handle variants.

use std::sync::Arc;

use bytes::Bytes;
use rhypedb_schema::Schema;
use rhypedb_storage::key::KeyBuilder;

use crate::error::{EngineError, EngineResult};
use crate::object::FieldMap;

use super::migration_types::is_shadow_sibling_key;
use super::{Database, DatabaseCore};

/// Arena for tombstone keys produced by a single `delete` cascade walk.
/// All key bytes go into ONE owned `Vec<u8>` and each push records the
/// `(start, end)` byte range. When the cascade walk is done, the caller
/// freezes the buffer into a `Bytes` and slices each range into a
/// refcount-only view to hand to `storage.delete_batch`.
///
/// Replaces the historical `Vec<Bytes>` accumulator where every key was
/// a separate small `BytesMut::with_capacity` allocation — at K=100
/// cascading ratings that's ~500 mallocs per User-delete swapped for a
/// single buffer allocation.
pub(super) struct TombstoneArena {
    buf: Vec<u8>,
    ranges: Vec<(u32, u32)>,
}

impl TombstoneArena {
    pub(super) fn new() -> Self {
        Self {
            buf: Vec::with_capacity(16 * 1024),
            ranges: Vec::with_capacity(512),
        }
    }

    pub(super) fn push_object(&mut self, type_id: u64, object_id: u64) {
        let r = KeyBuilder::object_into(&mut self.buf, type_id, object_id);
        self.ranges.push(r);
    }

    pub(super) fn push_edge(&mut self, source_id: u64, rel_id: u64, target_id: u64) {
        let r = KeyBuilder::edge_into(&mut self.buf, source_id, rel_id, target_id);
        self.ranges.push(r);
    }

    pub(super) fn push_reverse_edge(&mut self, target_id: u64, rel_id: u64, source_id: u64) {
        let r = KeyBuilder::reverse_edge_into(&mut self.buf, target_id, rel_id, source_id);
        self.ranges.push(r);
    }

    pub(super) fn push_object_version(&mut self, type_id: u64, object_id: u64) {
        let r = KeyBuilder::object_version_into(&mut self.buf, type_id, object_id);
        self.ranges.push(r);
    }

    pub(super) fn push_unique_index(&mut self, type_id: u64, field_id: u64, value_bytes: &[u8]) {
        let r = KeyBuilder::unique_index_into(&mut self.buf, type_id, field_id, value_bytes);
        self.ranges.push(r);
    }

    pub(super) fn push_field_index(
        &mut self,
        type_id: u64,
        field_id: u64,
        encoded_value: &[u8; 8],
        object_id: u64,
    ) {
        let r = KeyBuilder::field_index_into(
            &mut self.buf,
            type_id,
            field_id,
            encoded_value,
            object_id,
        );
        self.ranges.push(r);
    }

    pub(super) fn push_field_index_var(
        &mut self,
        type_id: u64,
        field_id: u64,
        encoded_value: &[u8],
        object_id: u64,
    ) {
        let r = KeyBuilder::field_index_var_into(
            &mut self.buf,
            type_id,
            field_id,
            encoded_value,
            object_id,
        );
        self.ranges.push(r);
    }

    /// An ordered-index entry's key (`x:`), built whole by its index.
    pub(super) fn push_ordered_index_entry(&mut self, key: &[u8]) {
        let start = self.buf.len() as u32;
        self.buf.extend_from_slice(key);
        self.ranges.push((start, self.buf.len() as u32));
    }

    pub(super) fn push_fulltext_posting(
        &mut self,
        type_id: u64,
        field_id: u64,
        generation: u32,
        encoded_term: &[u8],
        object_id: u64,
    ) {
        let r = KeyBuilder::fulltext_posting_into(
            &mut self.buf,
            type_id,
            field_id,
            generation,
            encoded_term,
            object_id,
        );
        self.ranges.push(r);
    }

    pub(super) fn push_fulltext_doc(&mut self, type_id: u64, field_id: u64, generation: u32, object_id: u64) {
        let r = KeyBuilder::fulltext_doc_into(&mut self.buf, type_id, field_id, generation, object_id);
        self.ranges.push(r);
    }

    pub(super) fn len(&self) -> usize {
        self.ranges.len()
    }

    /// Reserve capacity for `n` additional ranges. Used at points where
    /// we know the inbound scan size to avoid Vec doublings.
    pub(super) fn reserve(&mut self, n: usize) {
        self.ranges.reserve(n);
    }

    /// Roll back to a previous range count — used when a deny violation
    /// aborts mid-cascade and we need the parent's earlier-staged keys
    /// to remain but our own to disappear. Truncating the byte buffer to
    /// match keeps the arena tight even on the error path.
    pub(super) fn truncate(&mut self, ranges_len: usize) {
        let new_buf_len = if ranges_len == 0 {
            0
        } else {
            self.ranges[ranges_len - 1].1 as usize
        };
        self.ranges.truncate(ranges_len);
        self.buf.truncate(new_buf_len);
    }

    /// Consume the arena and produce one `Bytes` per recorded range.
    /// `Bytes::from(buf)` is O(1) (owns the Vec) and `.slice(range)` is
    /// refcount-only — no per-key heap allocation.
    pub(super) fn into_keys(self) -> Vec<Bytes> {
        let buf_bytes = Bytes::from(self.buf);
        self.ranges
            .iter()
            .map(|&(s, e)| buf_bytes.slice(s as usize..e as usize))
            .collect()
    }
}

impl Database {
    /// `Arc<Self>`-consuming variant of `rename_type`. Renames the type
    /// in the catalog (single LSM commit), then rebuilds engine-level
    /// derived state under `post_schema` and returns a fresh
    /// `Arc<Database>` sharing storage + subscribers + counters with
    /// the consumed handle. The returned report is the same one
    /// `rename_type` would return.
    pub fn rename_type_consuming(
        self: &Arc<Self>,
        old: &str,
        new: &str,
        post_schema: Schema,
    ) -> EngineResult<(crate::catalog::MigrationReport, Arc<Self>)> {
        // Take `migration_lock.write()` once and HOLD IT through the
        // verb + rebuild + poison atomic sequence. Without the held
        // lock, the window between the verb's commit (catalog migrated
        // on disk) and the poison flag being set could let a concurrent
        // writer's `create()` (waiting on `migration_lock.read()`)
        // acquire the lock and commit OLD-shape data into the post-
        // migration catalog era. With the lock held, the concurrent
        // writer remains blocked until the new handle exists and the
        // poison fires.
        //
        // `self: &Arc<Self>` — caller's Arc isn't consumed by the call.
        // On Err, the caller still owns their original Arc; on Ok they
        // get both the (now poisoned) original AND the new handle.
        // This sidesteps the "destroy the only Arc on benign validation
        // error" hazard the adversarial review flagged for the prior
        // `self: Arc<Self>` signature.
        self.check_not_migrated()?;
        // Stop the builder before the write lock (see `reload_handle`).
        self.stop_fulltext_builder();
        let _guard = self.migration_lock.write();
        let report = self.rename_type_inner(old, new)?;
        let new_db = self.clone_into_new_handle(post_schema)?;
        Ok((report, new_db))
    }

    /// `Arc<Self>`-consuming variant of `rename_field`. See
    /// `rename_type_consuming` for the shared semantics.
    pub fn rename_field_consuming(
        self: &Arc<Self>,
        type_name: &str,
        old: &str,
        new: &str,
        post_schema: Schema,
    ) -> EngineResult<(crate::catalog::MigrationReport, Arc<Self>)> {
        self.check_not_migrated()?;
        // Stop the builder before the write lock (see `reload_handle`).
        self.stop_fulltext_builder();
        let _guard = self.migration_lock.write();
        let report = self.rename_field_inner(type_name, old, new)?;
        let new_db = self.clone_into_new_handle(post_schema)?;
        Ok((report, new_db))
    }
}

impl DatabaseCore {
    // -----------------------------------------------------------------
    // Tombstone resolution + strip helpers. Wrap every read/write
    // entrypoint that previously did `type_ids.get(name).ok_or(TypeNotFound)`
    // — for a retired entity, return the typed `*Retired` variant
    // INSTEAD of `*NotFound`. The retired entity is still in the
    // catalog (and so in `type_ids` / `field_ids` / `rel_ids`); the
    // distinction matters because the operator's mental model is
    // different: "you removed it from the schema" vs. "you typoed".
    // -----------------------------------------------------------------

    /// Resolve a type name to its numeric id. Returns `TypeRetired` if
    /// the type was tombstoned, `TypeNotFound` if it never existed.
    ///
    /// Also serves as the poison-check chokepoint: every public read
    /// or write method goes through `resolve_type_id` at least once,
    /// so checking `migrated` here gates the whole user-facing API
    /// without an inline branch at each entrypoint.
    pub(super) fn resolve_type_id(&self, type_name: &str) -> EngineResult<u64> {
        self.check_not_migrated()?;
        let type_id = self
            .type_ids
            .get(type_name)
            .copied()
            .ok_or_else(|| EngineError::TypeNotFound(type_name.into()))?;
        if self.tombstoned_type_ids.contains(&type_id) {
            return Err(EngineError::TypeRetired {
                name: type_name.into(),
                id: type_id,
                retired_at_unix_ms: self
                    .retired_at_ms_by_type_id
                    .get(&type_id)
                    .copied()
                    .unwrap_or(0),
            });
        }
        Ok(type_id)
    }

    /// Resolve a `Type.field` pair to `(type_id, field_id)`. Surfaces
    /// `TypeRetired` first (if the parent type itself was retired),
    /// then `FieldRetired`, then `FieldNotFound`. Reserved for the
    /// follow-on cards (rename / field-type change) — currently call
    /// sites use `field_retired_error` + `schema.get_field` directly
    /// because they also need the `FieldDef` for type-aware encoding.
    #[allow(dead_code)]
    pub(super) fn resolve_field_id(&self, type_name: &str, field: &str) -> EngineResult<(u64, u64)> {
        let type_id = self.resolve_type_id(type_name)?;
        let qual = format!("{}.{}", type_name, field);
        let field_id = self
            .field_ids
            .get(&qual)
            .copied()
            .ok_or_else(|| EngineError::FieldNotFound {
                type_name: type_name.into(),
                field: field.into(),
            })?;
        if self.tombstoned_field_ids.contains(&field_id) {
            return Err(EngineError::FieldRetired {
                type_name: type_name.into(),
                field: field.into(),
                field_id,
                retired_at_unix_ms: self
                    .retired_at_ms_by_field_id
                    .get(&field_id)
                    .copied()
                    .unwrap_or(0),
            });
        }
        Ok((type_id, field_id))
    }

    /// Resolve a `Type.relation` pair to `(type_id, rel_id)`. Surfaces
    /// `TypeRetired` first, then `RelationRetired`.
    #[allow(dead_code)]
    fn resolve_relation_id(&self, type_name: &str, relation: &str) -> EngineResult<(u64, u64)> {
        let type_id = self.resolve_type_id(type_name)?;
        let qual = format!("{}.{}", type_name, relation);
        let rel_id =
            self.rel_ids
                .get(&qual)
                .copied()
                .ok_or_else(|| EngineError::FieldNotFound {
                    type_name: type_name.into(),
                    field: relation.into(),
                })?;
        if self.tombstoned_rel_ids.contains(&rel_id) {
            return Err(EngineError::RelationRetired {
                type_name: type_name.into(),
                relation: relation.into(),
                relation_id: rel_id,
                retired_at_unix_ms: self
                    .retired_at_ms_by_rel_id
                    .get(&rel_id)
                    .copied()
                    .unwrap_or(0),
            });
        }
        Ok((type_id, rel_id))
    }

    /// Strip every retired field from a decoded `FieldMap` BEFORE it
    /// leaves the engine boundary. Called from every `deserialize_fields`
    /// site so on-disk bytes are preserved verbatim but callers never
    /// see a field name their current schema doesn't know. For the
    /// common case (a type with no retired fields) the HashMap lookup
    /// misses and the strip is a single hash + branch.
    pub(super) fn strip_tombstoned_fields(&self, type_name: &str, fields: &mut FieldMap) {
        if let Some(retired) = self.retired_field_names_by_type.get(type_name)
            && !retired.is_empty()
        {
            fields.retain(|name, _| !retired.contains(name));
        }
        // Card 2: never expose the migration shadow siblings (`<field>__shadow`,
        // `<field>__shadow_cv`) to callers. UNCONDITIONAL (not gated on an
        // active migration): a reader on a pre-cutover MVCC snapshot can
        // deserialize a shadow-bearing blob and then race a `disarm_field_hook`
        // that flips the count to 0 before the gate is checked — gating here
        // would leak the siblings on that read. `__`-suffixed siblings are a
        // reserved namespace that must never reach a caller regardless, and the
        // retain is cheap next to the deserialize this always follows. (The
        // lazy/raw wire path stays count-gated — its zero-copy fast path can't
        // afford an always-on deserialize, and it only ships verbatim bytes a
        // migration could have written.)
        fields.retain(|name, _| !is_shadow_sibling_key(name));
    }

    // -----------------------------------------------------------------
    // Schema migration verbs (card 3/5).
    //
    // `rename_type` shipped in card 3/5 phase 1. `rename_field` lands
    // in phase 2: SST v5 zone maps are keyed by stable catalog
    // field_id (rename-invariant), and FieldMap rewrites at rename
    // time keep `o:` object data and `r:` cover blobs consistent.
    // -----------------------------------------------------------------

    /// Rename a live type from `old` to `new`. The numeric type_id is
    /// preserved; every child catalog row (`c:E:<type>\\x00*` and
    /// `c:R:<type>\\x00*`) is cascaded to the new type name in the
    /// same atomic commit. Object data (`o:<type_id>:*`), index data
    /// (`i:<type_id>:*`), edge data (`r:` / `e:`), and cover blobs
    /// are NOT touched — they're keyed by `type_id` (stable) and by
    /// field-name strings (unchanged by a type rename).
    ///
    /// On-disk effect: deletes `c:T:<old>` and `c:E:<old>\\x00*` and
    /// `c:R:<old>\\x00*`; puts `c:T:<new>` and the renamed child rows;
    /// deletes `c:D:` (digest) so the next open recomputes it; bumps
    /// `c:F:` to v3 the first time.
    ///
    /// **Caller MUST drop this `Database` handle after a successful
    /// rename and re-open with the post-rename schema.** Several
    /// derived caches (`incoming_relations`, `cascade_meta_by_id`,
    /// `indexed_fields`) are built at `open()` and not rebuilt in
    /// place; this `Database`'s in-memory `type_ids` and `schema` are
    /// also stale after the call. The follow-on card may add an
    /// `Arc<Self>`-consuming variant that returns a fresh `Arc<Database>`
    /// in one call.
    pub fn rename_type(&self, old: &str, new: &str) -> EngineResult<crate::catalog::MigrationReport> {
        // Reject calls on a handle that's been migrated away (a held
        // Arc::clone after a `_consuming` verb produced a new handle).
        // The catalog state on disk would be valid but the in-memory
        // schema / type_ids / field_ids of this stale handle don't
        // match it — running another verb against it would corrupt.
        self.check_not_migrated()?;
        // Write-lock excludes concurrent `create` / `update` / `link` /
        // `unlink` / `delete` so they can't commit OLD-shape data while
        // the catalog migration runs and atomically rewrites the
        // affected on-disk state. Closes the during-verb race window
        // the adversarial review surfaced.
        let _migration_guard = self.migration_lock.write();
        self.rename_type_inner(old, new)
    }

    /// Inner body of `rename_type` without locking. Callers MUST hold
    /// `migration_lock.write()` (and have already run the
    /// `check_not_migrated` guard if appropriate). Used by the
    /// `_consuming` variant so the lock + poison + rebuild can be one
    /// atomic critical section.
    fn rename_type_inner(&self, old: &str, new: &str) -> EngineResult<crate::catalog::MigrationReport> {
        let verbs = [crate::catalog::RenameVerb::Type {
            old: old.into(),
            new: new.into(),
        }];
        crate::catalog::apply_migration_with_cover(&self.storage, &self.schema, &verbs, Some(self))
    }

    /// Rename a live field from `type_name.old` to `type_name.new`. The
    /// numeric `field_id` is preserved; every existing object's
    /// serialized FieldMap (`o:<type_id>:<obj_id>` value) is rewritten
    /// to use the new name in the same atomic LSM batch as the catalog
    /// row update.
    ///
    /// What stays consistent by construction (all in the same atomic
    /// LSM batch):
    /// * Object reads of the new name — every existing object has been
    ///   rewritten.
    /// * Reverse-edge cover blobs (`r:<target>:<rel>:<source>` values)
    ///   whose source is an object of this type — the embedded
    ///   source-side FieldMap is rewritten to use the new name. Without
    ///   this, the executor's covering fast-path would return Objects
    ///   with the OLD field name (the `cover_v` stamp matches because
    ///   rename doesn't bump it, so the existing staleness fall-through
    ///   never fires).
    /// * Unique index entries (`u:<type>:<field_id>:…`) — keyed by
    ///   `field_id` with the object_id as value, untouched by the rename.
    /// * Secondary index entries (`i:<type>:<field_id>:…`) — the KEYS are
    ///   keyed by `field_id` (untouched), but each entry's covering value is
    ///   a full object FieldMap embedding field names, so it is rewritten with
    ///   the new name in the same atomic batch (any sibling `@indexed` field's
    ///   cover too, since it also embeds the renamed field).
    /// * SST zone-map pruning — v5 zone columns are also keyed by
    ///   `field_id`, so existing block bounds keep pruning correctly
    ///   under the new name.
    ///
    /// **Caller MUST drop this `Database` handle after a successful
    /// rename and re-open with the post-rename schema** — the in-memory
    /// `schema`, `field_ids`, derived caches, and the zone-field-id
    /// lookup are all stale until reopened. PR B's `Arc<Self>`-consuming
    /// `migrate` variant lifts this requirement.
    pub fn rename_field(
        &self,
        type_name: &str,
        old: &str,
        new: &str,
    ) -> EngineResult<crate::catalog::MigrationReport> {
        self.check_not_migrated()?;
        let _migration_guard = self.migration_lock.write();
        self.rename_field_inner(type_name, old, new)
    }

    /// Lock-less inner body of `rename_field`. See `rename_type_inner`.
    fn rename_field_inner(
        &self,
        type_name: &str,
        old: &str,
        new: &str,
    ) -> EngineResult<crate::catalog::MigrationReport> {
        let verbs = [crate::catalog::RenameVerb::Field {
            type_name: type_name.into(),
            old: old.into(),
            new: new.into(),
        }];
        crate::catalog::apply_migration_with_cover(&self.storage, &self.schema, &verbs, Some(self))
    }

    // -----------------------------------------------------------------
    // Arc<Self>-consuming migrate variants (PR B).
    //
    // The non-consuming `rename_type` / `rename_field` / `change_field_type`
    // / `run_migrations` methods leave the caller responsible for
    // dropping the Database and reopening with the post-migration
    // schema. The `_consuming` variants take `self: Arc<Self>`, apply
    // the verb against the shared `Arc<LsmTree>`, rebuild the engine-
    // level derived state under the post-migration schema, and return a
    // fresh `Arc<Self>` — sharing storage, compaction worker,
    // subscription hub, in-memory generation counters, and
    // `next_object_id` with the old handle. The old handle is marked
    // `migrated` so any retained `Arc` surfaces `DatabaseMigratedAway`
    // instead of returning stale-cache results from the OLD schema's
    // `type_ids` / `indexed_fields`.
    //
    // What is reused (no rescan, no thread churn):
    // * `Arc<LsmTree>` — the storage stays open. WAL replay / SST
    //   rediscovery / compaction-worker thread all skipped.
    // * `Arc<SubscriptionHub>` — live subscriber channel receivers
    //   keep working across the migrate.
    // * `next_object_id` — preserved verbatim (no migration changes
    //   existing object IDs).
    // * In-memory `version_counters` map (cloned, since the old handle
    //   may still drop concurrently with the new handle running).
    // * `zone_field_id_lookup` Arc — the SAME `ArcSwap` instance the
    //   `LsmConfig::zone_extractor` closure already captured; the
    //   rebuild swaps in a new per-type table under the post-migration
    //   schema. No need to recreate or rewire the closure.
    //
    // What is fresh on the new handle:
    // * Cover-refresh worker. The old handle's worker exits naturally
    //   when the caller's old `Arc<Database>` drops (via the Drop impl's
    //   self-join guard); the new handle spawns its own worker if
    //   `options.background_cover_refresh` is set.
    // * All schema-shaped derived caches: `type_ids`, `field_ids`,
    //   `rel_ids`, `indexed_fields`, `incoming_relations`,
    //   `cascade_meta_by_id`, `type_name_by_id`, `retired_*`.
    // -----------------------------------------------------------------







    /// Guardrail for read/write entry points. Returns
    /// `DatabaseMigratedAway` if this handle has been consumed by one
    /// of the `_consuming` migrate verbs.
    pub(super) fn check_not_migrated(&self) -> EngineResult<()> {
        if self
            .migrated
            .load(std::sync::atomic::Ordering::Acquire)
        {
            Err(EngineError::DatabaseMigratedAway)
        } else {
            Ok(())
        }
    }

    /// If `Type.field` is tombstoned, return the typed `FieldRetired`
    /// error so callers using `schema.get_field` can short-circuit to
    /// a precise "this was retired" message before they encounter the
    /// inevitable `FieldNotFound` from the schema. Returns `None` if
    /// the field is live (or never existed — that's the caller's
    /// `FieldNotFound` path).
    pub(super) fn field_retired_error(&self, type_name: &str, field: &str) -> Option<EngineError> {
        let qual = format!("{}.{}", type_name, field);
        if !self.tombstoned_field_quals.contains(&qual) {
            return None;
        }
        let field_id = self.field_ids.get(&qual).copied().unwrap_or(0);
        Some(EngineError::FieldRetired {
            type_name: type_name.into(),
            field: field.into(),
            field_id,
            retired_at_unix_ms: self
                .retired_at_ms_by_field_id
                .get(&field_id)
                .copied()
                .unwrap_or(0),
        })
    }
}
