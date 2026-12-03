//! Rewriting covers: `rewrite_covers` (bringing a store written by an older
//! rhypedb up to the current covering rules), the per-object rewrite that
//! keeps an object's covers and index payloads in step, and the catalog's
//! [`FieldCoverMaintainer`](crate::catalog::FieldCoverMaintainer) hook.

use bytes::Bytes;
use rhypedb_schema::FieldType;
use rhypedb_storage::key::KeyBuilder;

use crate::error::{EngineError, EngineResult};
use crate::object::{FieldMap, Value, deserialize_fields};

use super::cover_build::{build_covering_rev_value, covers_equivalent};
use super::cover_refresh::COVER_REFRESH_BATCH;
use super::indexes::build_field_index_key;
use super::open::write_cover_peers_marker;
use super::{DatabaseCore, IndexedField};

/// What [`DatabaseCore::rewrite_covers`] did.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CoverRewriteStats {
    /// Objects visited (of types with forward relations or `@indexed` fields).
    pub objects: u64,
    /// Reverse-edge values rewritten (they differed from what a fresh link
    /// writes today).
    pub rev_edges_rewritten: u64,
    /// Secondary-index payloads rewritten (they differed from the current
    /// covering rule, e.g. a copy of an object past `cover_max_bytes`).
    pub index_entries_rewritten: u64,
}

impl DatabaseCore {
    /// Stage all cover/index maintenance for an object whose `o:` blob is being
    /// (re)written: rewrite the secondary-index covering payload for every
    /// `@indexed` field, refresh this object's outbound rev-edge covers, and
    /// bump its generation so incoming `<name>__cover` snapshots re-probe.
    ///
    /// Shared by `update()` and the card-2 cutover (`cutover_field_type_migration`).
    /// The migrated field's value otherwise goes stale in the `i:` covering
    /// payloads — which carry no `<field>__cover_v` generation stamp, so the
    /// cutover generation-bump alone can NOT invalidate them (the covered
    /// `filter_scan_via_index` reads the payload verbatim). Routing both writers
    /// through one helper guarantees cutover touches exactly the keyspaces a
    /// normal update touches.
    ///
    /// Stages into `txn`; the CALLER stages the `o:` blob put and commits, and
    /// owns `rollback_version` on a commit failure (this bumps the in-memory
    /// generation). Does NOT enqueue the background cover-refresh or publish a
    /// change event — those are live-write concerns, not part of a cutover.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn rewrite_object_and_maintain_covers(
        &self,
        txn: &mut rhypedb_storage::mvcc::Transaction,
        type_name: &str,
        type_id: u64,
        object_id: u64,
        new_fields: &FieldMap,
        serialized: &Bytes,
        old_indexed_snapshot: &[Option<Value>],
        any_update: bool,
    ) -> EngineResult<u64> {
        // Maintain secondary index entries for any @indexed fields. Covering
        // value = the new serialized fields, so subsequent filter_scans can
        // read full Objects from the index without per-id LSM probes.
        //
        // Three sub-cases per indexed field:
        //   * Value changed (old != new): delete old entry, insert new (with covering).
        //   * Value unchanged but ANY field changed: re-write the entry's
        //     covering payload (same key, fresh value bytes).
        //   * No update at all: nothing to do (skipped at the outer level).
        if let Some(idx_fields) = self.indexed_fields.get(type_name) {
            for (ifd, old_value_opt) in idx_fields.iter().zip(old_indexed_snapshot.iter()) {
                let new_value_opt = new_fields.get(&ifd.name).cloned();
                let value_changed = old_value_opt != &new_value_opt;
                if value_changed {
                    if let Some(old_v) = old_value_opt
                        && !matches!(old_v, Value::Null)
                    {
                        self.remove_field_index(
                            txn,
                            type_id,
                            ifd.field_id,
                            ifd.kind,
                            old_v,
                            object_id,
                        )?;
                    }
                    if let Some(new_v) = &new_value_opt
                        && !matches!(new_v, Value::Null)
                    {
                        self.insert_field_index(
                            txn,
                            type_id,
                            ifd.field_id,
                            ifd.kind,
                            new_v,
                            object_id,
                            serialized.clone(),
                        )?;
                    }
                } else if any_update
                    && let Some(new_v) = &new_value_opt
                    && !matches!(new_v, Value::Null)
                {
                    // Same key — `put` overwrites the value with the new
                    // covering payload.
                    self.insert_field_index(
                        txn,
                        type_id,
                        ifd.field_id,
                        ifd.kind,
                        new_v,
                        object_id,
                        serialized.clone(),
                    )?;
                }
            }
        }

        // No outbound rev-edge rewrite: a rev_edge value carries only peer
        // ids and the PEERS' covers, never this object's own fields (GH #26),
        // so rewriting this object's blob stales none of its outbound
        // entries. (It used to rewrite every one of them on every update.)

        // Phase 2: bump this object's generation. Every rev_edge that
        // embedded us as `<name>__cover` earlier now has a stale snapshot;
        // the executor's fusion path detects mismatch via a HashMap lookup
        // against this counter and falls through to a fresh LSM probe for
        // those specific targets. Bounded write cost (one in-memory bump +
        // one persisted `g:` put) regardless of how many incoming references
        // this object has — that fan-in could be millions.
        //
        // Returns the new generation: the caller rolls it back
        // (`rollback_version`) if the transaction doesn't commit.
        let (new_version, own) = self.bump_version(type_id, object_id);
        if let Err(e) = self.storage.put(
            txn,
            &KeyBuilder::object_version(type_id, object_id),
            Bytes::copy_from_slice(&own.to_be_bytes()),
        ) {
            self.rollback_version(type_id, object_id, new_version);
            return Err(e.into());
        }
        Ok(new_version)
    }

    /// Bring every stored cover up to the current covering rules, once — for
    /// databases written by an older rhypedb (GH #26).
    ///
    /// Before #26, each reverse edge carried a full copy of its source object
    /// and every `@indexed` entry a copy of its object at any size. New writes
    /// no longer do that, but compaction carries existing values over
    /// verbatim, so an old store keeps the copies — dead weight on disk and,
    /// because listings walk those entries, in resident file pages. This pass
    /// visits every object of every type with forward relations or `@indexed`
    /// fields and recomputes each of its non-empty reverse-edge values as the
    /// current cover writer builds it (peer ids and capped peer covers, never
    /// the source's own fields; stale peer covers refreshed), and each index
    /// payload under [`OpenOptions::cover_max_bytes`](super::OpenOptions::cover_max_bytes). Only entries whose
    /// content differs are written. Run a compaction afterwards
    /// (`storage().compact()`) to reclaim the space.
    ///
    /// It also repairs covers' to-one peer ids, which an older rhypedb let go
    /// stale: an object's first link got an empty cover that never learned
    /// its later to-one targets, and relinking or unlinking a to-one relation
    /// left the old peer in its other covers. Until a store has had this pass
    /// (or was created by a rhypedb that keeps peers in step),
    /// [`cover_peers_sound`](Self::cover_peers_sound) is false and readers
    /// resolve to-one hops through the edge index — correct, but without the
    /// covers' shortcut. A completed pass sets it, persistently.
    ///
    /// Works in batches of [`COVER_REFRESH_BATCH`] objects, each one
    /// transaction under the same locks the background cover refresh uses, so
    /// a user write waits at most one batch and a concurrent migration is
    /// excluded. Every entry is valid in its old and its new form, so the pass
    /// is safe to interrupt (a crash, an error) and simply run again: a rerun
    /// rewrites only what is still out of date. Returns
    /// [`EngineError::WriteConflict`] in the unlikely case a batch loses a
    /// conflict; run it again.
    pub fn rewrite_covers(&self) -> EngineResult<CoverRewriteStats> {
        /// Batches between hand-backs of the files' mapped pages.
        const RELEASE_EVERY_BATCHES: u64 = 16;
        let _migration_guard = self.migration_lock.read();
        let mut stats = CoverRewriteStats::default();
        let mut batches = 0u64;
        for type_def in self.schema.types.values() {
            let Some(&type_id) = self.type_ids.get(&type_def.name) else {
                continue;
            };
            if self.tombstoned_type_ids.contains(&type_id) {
                continue;
            }
            let forward: Vec<(String, u64)> = type_def
                .fields
                .iter()
                .filter(|f| matches!(f.field_type, FieldType::Relation(_)) && f.inverse().is_none())
                .filter_map(|f| {
                    let rel_id = *self.rel_ids.get(&format!("{}.{}", type_def.name, f.name))?;
                    Some((f.name.clone(), rel_id))
                })
                .collect();
            let indexed = self.indexed_fields.get(&type_def.name);
            if forward.is_empty() && indexed.is_none_or(|v| v.is_empty()) {
                continue;
            }

            let prefix = KeyBuilder::object_prefix(type_id);
            let mut start = prefix.clone();
            loop {
                let snapshot = self.storage.read_snapshot();
                let chunk = self.storage.scan_chunk_raw(snapshot, &prefix, &start, COVER_REFRESH_BATCH)?;
                let ids: Vec<u64> = chunk
                    .live
                    .iter()
                    .filter(|(k, _)| k.len() >= 8)
                    .map(|(k, _)| u64::from_be_bytes(k[k.len() - 8..].try_into().unwrap()))
                    .collect();
                if !ids.is_empty() {
                    self.rewrite_covers_batch(&type_def.name, type_id, &forward, indexed, &ids, &mut stats)?;
                    batches += 1;
                    // The pass reads objects and edges all over the files; keep
                    // what it has touched from piling up in resident pages.
                    if batches.is_multiple_of(RELEASE_EVERY_BATCHES) {
                        self.storage.release_file_pages();
                    }
                }
                let (Some(hw), true) = (chunk.high_water, chunk.more) else {
                    break;
                };
                let hw_id = u64::from_be_bytes(hw[hw.len() - 8..].try_into().unwrap());
                let Some(next) = hw_id.checked_add(1) else { break };
                start = KeyBuilder::object(type_id, next);
            }
        }
        // Every live object's covers now match the edge index, and every write
        // since the pass began kept them so: record that readers may trust
        // their peer ids.
        if !self.cover_peers_sound() {
            write_cover_peers_marker(&self.storage)?;
            self.cover_peers_sound.store(true, std::sync::atomic::Ordering::Release);
        }
        self.storage.release_file_pages();
        rhypedb_storage::mem::maybe_release_free_memory();
        Ok(stats)
    }

    /// One batch of [`rewrite_covers`](Self::rewrite_covers): one transaction,
    /// holding `maintenance_lock.write()` from before `begin_txn` to after
    /// commit (as the cover refresh does), objects re-read inside it.
    fn rewrite_covers_batch(
        &self,
        type_name: &str,
        type_id: u64,
        forward: &[(String, u64)],
        indexed: Option<&Vec<IndexedField>>,
        ids: &[u64],
        stats: &mut CoverRewriteStats,
    ) -> EngineResult<()> {
        let _maintenance_guard = self.maintenance_lock.write();
        let mut txn = self.storage.begin_txn();
        let mut wrote = false;
        let staged: EngineResult<()> = (|| {
            for &id in ids {
                // Re-read inside the txn: an object deleted since the chunk
                // scan has nothing to rewrite (and must not get entries back).
                let Some(blob) = self.storage.get(&txn, &KeyBuilder::object(type_id, id))? else {
                    continue;
                };
                stats.objects += 1;
                for (field, rel_id) in forward {
                    let edges = self.scan_prefix_raw(&txn, &KeyBuilder::edge_prefix(id, *rel_id))?;
                    for (target, _) in edges {
                        let key = KeyBuilder::reverse_edge(target, *rel_id, id);
                        // Every entry is rebuilt, empty ones included: an older
                        // rhypedb wrote an object's first link with no cover
                        // even once its other to-one targets existed, and left
                        // covers listing a peer that was later relinked or
                        // unlinked. (A missing entry would be damage this pass
                        // doesn't invent a repair for.)
                        let Some(have) = self.storage.get(&txn, &key)? else { continue };
                        let want = build_covering_rev_value(self, &txn, type_name, id, field, target, &[])?;
                        if !covers_equivalent(&have, &want) {
                            self.storage.put(&mut txn, &key, want)?;
                            stats.rev_edges_rewritten += 1;
                            wrote = true;
                        }
                    }
                }
                if let Some(indexed) = indexed {
                    let payload = self.index_cover_payload(&blob);
                    let fields = deserialize_fields(&blob);
                    for ifd in indexed {
                        let Some(value) = fields.get(&ifd.name) else { continue };
                        if matches!(value, Value::Null) {
                            continue;
                        }
                        let Some(key) = build_field_index_key(type_id, ifd.field_id, ifd.kind, value, id)
                        else {
                            continue;
                        };
                        // Only an existing entry is rewritten (never created).
                        if let Some(have) = self.storage.get(&txn, &key)?
                            && have != payload
                        {
                            self.storage.put(&mut txn, &key, payload.clone())?;
                            stats.index_entries_rewritten += 1;
                            wrote = true;
                        }
                    }
                }
            }
            Ok(())
        })();
        if let Err(e) = staged {
            self.storage.abort(&mut txn);
            return Err(e);
        }
        if !wrote {
            self.storage.abort(&mut txn);
            return Ok(());
        }
        if let Err(e) = self.storage.commit(&mut txn) {
            self.storage.abort(&mut txn);
            return Err(match e {
                rhypedb_storage::Error::WriteConflict => EngineError::WriteConflict,
                other => EngineError::Storage(other),
            });
        }
        Ok(())
    }
}

impl crate::catalog::FieldCoverMaintainer for DatabaseCore {
    /// Offline field-type change (`change_field_type` / `run_migrations`) cover
    /// maintenance: overwrite every SIBLING `@indexed` field's covering payload
    /// with the converted blob, so a covered `filter_scan` on that sibling stops
    /// returning the migrated field's stale source value. The indexed values are
    /// unchanged by the migration (the migrating field is never @indexed), so
    /// each existing index key is reproduced exactly and `put` overwrites the
    /// stale value in place. Mirrors the `any_update` re-put branch the online
    /// cutover hits via `rewrite_object_and_maintain_covers`.
    fn sibling_index_cover_puts(
        &self,
        type_name: &str,
        object_id: u64,
        fields: &FieldMap,
        serialized: &Bytes,
    ) -> Vec<(Bytes, Bytes)> {
        let mut out = Vec::new();
        let Some(idx_fields) = self.indexed_fields.get(type_name) else {
            return out;
        };
        let Some(&type_id) = self.type_ids.get(type_name) else {
            return out;
        };
        for ifd in idx_fields {
            if let Some(value) = fields.get(&ifd.name)
                && !matches!(value, Value::Null)
                && let Some(key) =
                    build_field_index_key(type_id, ifd.field_id, ifd.kind, value, object_id)
            {
                out.push((key, self.index_cover_payload(serialized)));
            }
        }
        out
    }

    fn live_epoch(&self, type_id: u64) -> u64 {
        self.version_counters.read().epoch(type_id)
    }

    fn raise_epoch(&self, type_id: u64, epoch: u64) {
        self.version_counters.write().raise_epoch(type_id, epoch);
    }

    fn rename_index_cover_puts(
        &self,
        type_name: &str,
        object_id: u64,
        fields: &FieldMap,
        serialized: &Bytes,
        current_field_name: &std::collections::HashMap<u64, String>,
    ) -> Vec<(Bytes, Bytes)> {
        let mut out = Vec::new();
        let Some(idx_fields) = self.indexed_fields.get(type_name) else {
            return out;
        };
        let Some(&type_id) = self.type_ids.get(type_name) else {
            return out;
        };
        for ifd in idx_fields {
            // `indexed_fields` still carries the pre-plan name (the live handle
            // hasn't reopened), so resolve each indexed field's CURRENT name via
            // its stable field_id. This tracks a field renamed by an EARLIER verb
            // in the same plan — which a single old→new remap could not — and the
            // caller folds in THIS verb's own rename too. field_id/kind are stable,
            // so the rebuilt i: key matches the existing entry and overwrites it.
            let Some(lookup) = current_field_name.get(&ifd.field_id) else {
                continue;
            };
            if let Some(value) = fields.get(lookup.as_str())
                && !matches!(value, Value::Null)
                && let Some(key) =
                    build_field_index_key(type_id, ifd.field_id, ifd.kind, value, object_id)
            {
                out.push((key, self.index_cover_payload(serialized)));
            }
        }
        out
    }
}
