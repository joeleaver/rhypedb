//! Applying a plan of rename verbs in one atomic commit:
//! [`apply_migration_with_cover`] and the [`WriteOverlay`] multi-verb plans read
//! their earlier verbs' writes through.

use std::sync::Arc;
use crate::error::{CatalogError, EngineError, EngineResult};
use bytes::Bytes;
use rhypedb_schema::Schema;
use rhypedb_storage::ReadSnapshot;
use rhypedb_storage::key::KeyBuilder;
use rhypedb_storage::lsm::LsmTree;

use super::*;

/// Apply a migration plan against the current catalog state. Holds
/// `CATALOG_INIT_LOCK` for the entire call so a concurrent reconcile
/// or other migrate cannot race. Commits exactly one atomic LSM batch
/// per `apply` call. Returns a structured report or a typed error.
/// Cover-less convenience wrapper used by catalog-only tests (no `Database`
/// maintainer in hand). Production callers go through `apply_migration_with_cover`
/// so a field rename can refresh `@indexed` covers.
#[cfg(test)]
pub(super) fn apply_migration(
    storage: &LsmTree,
    schema: &Schema,
    verbs: &[RenameVerb],
) -> EngineResult<MigrationReport> {
    apply_migration_with_cover(storage, schema, verbs, None)
}

/// `apply_migration` plus a [`FieldCoverMaintainer`] so a field rename can
/// refresh the renamed type's `@indexed` covering payloads in the same atomic
/// batch (the covers embed field names, which change under a rename). Callers
/// that hold a `Database` (or a `MigrationContext` carrying one) thread it in;
/// catalog-only callers pass `None`.
/// In-memory view of the writes a multi-verb rename plan has buffered SO FAR,
/// layered over the plan's storage snapshot. Storage has NO read-your-own-writes
/// (a `Transaction`'s puts/deletes only reach the memtable at commit), so within
/// `apply_migration_with_cover` a later verb reading at `snap` cannot otherwise
/// see an earlier verb's object/cover rewrites — committing both would leave the
/// type's objects/covers half-renamed. This overlay closes that gap: it is folded
/// forward one verb at a time (`absorb`) and consulted at every storage read site
/// (`get_at` / `scan_prefix_at`).
///
/// It is ALSO the authoritative net write-set for the commit (`net_sets`): folding
/// verb-ordered last-write-wins resolves every key to a single `Some(put)` /
/// `None(delete)`, so a key never lands in BOTH the put and the delete batch.
/// That matters because storage applies all puts THEN all deletes — for a chain
/// `A→B→C` the intermediate `c:E:T\0B` is put by verb 1 then deleted by verb 2
/// (net = delete, correct), while a name-reuse `[A→B, X→A]` re-PUTs `c:E:T\0A`
/// after deleting it (net = put, correct); the raw put-then-delete batches would
/// mis-resolve the reuse case and drop the field.
///
/// Only built for multi-verb plans (`verbs.len() > 1`); single-verb plans leave it
/// empty and never call `net_sets`, so the common production path is byte-for-byte
/// unchanged.
#[derive(Default)]
pub(super) struct WriteOverlay {
    /// Net state per key: `Some(value)` = put, `None` = delete. A `BTreeMap`
    /// (not a hash map) so a prefix scan is a `range`, not a full-map walk.
    map: std::collections::BTreeMap<Bytes, Option<Bytes>>,
}

impl WriteOverlay {
    pub(super) fn new() -> Self {
        Self::default()
    }

    /// Fold one verb's freshly-appended writes into the net state, in order
    /// (later wins: a delete after a put tombstones the key; a put after a delete
    /// revives it — matching the sequential composition of the verbs).
    pub(super) fn absorb(&mut self, puts: &[(Bytes, Bytes)], deletes: &[Bytes]) {
        for (k, v) in puts {
            self.map.insert(k.clone(), Some(v.clone()));
        }
        for k in deletes {
            self.map.insert(k.clone(), None);
        }
    }

    /// Point read layered over `snap`: an overlay hit wins (`Some` = value,
    /// `None` = deleted); otherwise fall through to the snapshot.
    pub(super) fn get_at(&self, storage: &LsmTree, snap: &ReadSnapshot, key: &[u8]) -> EngineResult<Option<Bytes>> {
        match self.map.get(key) {
            Some(Some(v)) => Ok(Some(v.clone())),
            Some(None) => Ok(None),
            None => Ok(storage.get_at(snap, key)?),
        }
    }

    /// Prefix scan layered over `snap`: take the snapshot scan, then apply every
    /// overlay entry under `prefix` (`Some` overrides/adds, `None` removes).
    ///
    /// The `None`-removal branch is currently UNREACHABLE through the rename verbs
    /// (the only scanned prefixes are `o:`/`e:`, both put-only; catalog `c:` rows
    /// are the only deletes and are read from the in-memory `Catalog`, never
    /// scanned through storage). It is implemented for generality and pinned by a
    /// unit test so it can't silently rot.
    pub(super) fn scan_prefix_at(
        &self,
        storage: &LsmTree,
        snap: &ReadSnapshot,
        prefix: &[u8],
    ) -> EngineResult<Vec<(Bytes, Bytes)>> {
        let base = storage.scan_prefix_at(snap, prefix)?;
        let lower = Bytes::copy_from_slice(prefix);
        // Fast path: no buffered write under this prefix → return the snapshot
        // scan verbatim (avoids rebuilding a BTreeMap for the per-edge `e:` scans,
        // which never have overlay entries — keeps the scan from going quadratic).
        let any_overlay = self
            .map
            .range(lower.clone()..)
            .next()
            .is_some_and(|(k, _)| k.starts_with(prefix));
        if !any_overlay {
            return Ok(base);
        }
        let mut merged: std::collections::BTreeMap<Bytes, Bytes> = base.into_iter().collect();
        for (k, v) in self.map.range(lower..) {
            if !k.starts_with(prefix) {
                break;
            }
            match v {
                Some(val) => {
                    merged.insert(k.clone(), val.clone());
                }
                None => {
                    merged.remove(k);
                }
            }
        }
        Ok(merged.into_iter().collect())
    }

    /// The net write-set for the commit: every key resolved to exactly ONE of a
    /// put (`Some`) or a delete (`None`), so the put and delete batches are
    /// disjoint (the storage commit's put-then-delete ordering becomes moot).
    pub(super) fn net_sets(&self) -> (Vec<(Bytes, Bytes)>, Vec<Bytes>) {
        let mut puts = Vec::new();
        let mut deletes = Vec::new();
        for (k, v) in &self.map {
            match v {
                Some(val) => puts.push((k.clone(), val.clone())),
                None => deletes.push(k.clone()),
            }
        }
        (puts, deletes)
    }
}

pub(crate) fn apply_migration_with_cover(
    storage: &LsmTree,
    schema: &Schema,
    verbs: &[RenameVerb],
    cover: Option<&dyn FieldCoverMaintainer>,
) -> EngineResult<MigrationReport> {
    let _guard = CATALOG_INIT_LOCK.lock();

    let mut txn = storage.begin_txn();
    let snap = Arc::clone(txn.snapshot());

    #[allow(clippy::type_complexity)]
    let result = (|| -> EngineResult<(MigrationReport, bool, Vec<(u64, u64)>)> {
        // Read current format. We support v1, v2, v3 catalogs as input.
        let fv_raw = storage
            .get(&txn, &KeyBuilder::catalog_format())?
            .ok_or_else(|| {
                EngineError::Catalog(CatalogError::MissingRequiredKey {
                    key_debug: "c:F:".into(),
                })
            })?;
        let format_before = decode_format_version("c:F:", &fv_raw)?;
        if format_before > CATALOG_FORMAT_CURRENT {
            return Err(EngineError::Catalog(CatalogError::UnsupportedFormat {
                got: format_before,
                max_supported: CATALOG_FORMAT_CURRENT,
            }));
        }
        let mut cat = load_existing(storage, &snap, format_before)?;

        let mut report = MigrationReport {
            catalog_format_before: format_before,
            catalog_format_after: format_before,
            ..MigrationReport::default()
        };

        // Phase 3 lifted the former pre-flight directive refusal (renaming a field
        // carrying @indexed / @unique / @vectorize, or a relation field, is
        // supported). The multi-verb-same-type refusal it left behind is ALSO
        // lifted now (Overboard cmqgvlf6b): a single plan may chain renames of one
        // type (`A→B→C`) or rename several of its fields. Every verb still reads
        // from ONE storage snapshot (`snap`) with no read-your-own-writes, so a
        // later verb is handed a `WriteOverlay` (`overlay`) layering the prior
        // verbs' buffered object/cover rewrites over `snap`. For a multi-verb plan
        // the overlay's net state is also the commit write-set, so chained/reused
        // catalog keys resolve correctly (see `WriteOverlay`). Production still only
        // ever builds single-verb plans (each `Database` / `MigrationContext` rename
        // is its own commit), which skip the overlay entirely.
        let multi_verb = verbs.len() > 1;
        let mut overlay = WriteOverlay::new();

        // Narrow refusal retained: a TYPE rename combined with a FIELD rename of
        // that same type (either order). Field-only multi-verb plans are the lifted
        // case; this one stays refused because a field verb resolves its @indexed
        // cover maintainer (the live handle) by type NAME, which a same-plan type
        // rename makes stale — the index covering payload would silently not
        // refresh. Match the field's type against BOTH the old and new names of
        // every type verb. Out of scope for cmqgvlf6b (field renames); split it.
        if multi_verb {
            let mut renamed_type_names: std::collections::HashSet<&str> =
                std::collections::HashSet::new();
            for verb in verbs {
                if let RenameVerb::Type { old, new } = verb {
                    renamed_type_names.insert(old.as_str());
                    renamed_type_names.insert(new.as_str());
                }
            }
            if !renamed_type_names.is_empty() {
                for verb in verbs {
                    if let RenameVerb::Field { type_name, .. } = verb
                        && renamed_type_names.contains(type_name.as_str())
                    {
                        return Err(EngineError::Catalog(
                            CatalogError::RenameTypeWithFieldSamePlan {
                                type_name: type_name.clone(),
                            },
                        ));
                    }
                }
            }
        }

        // Refuse renaming a type or field that has an UNSETTLED chunked
        // field-type migration plan. A rename re-keys the catalog entry by
        // name (preserving the numeric id), but the plan and its name-keyed
        // lookups (`finalize_migration_cutover`, `active_plan_for_type`)
        // still reference the OLD name — the cutover would silently never
        // land and a later reopen would hard-error `FieldKindChanged`.
        // Symmetric to the offline `change_field_type` interlock.
        let plans = scan_migration_plans(storage, &snap)?;
        for verb in verbs {
            let blocked = match verb {
                RenameVerb::Type { old, .. } => plans
                    .iter()
                    .find(|p| p.status.quiesces() && &p.type_name == old)
                    .map(|p| (old.clone(), p.plan_id)),
                RenameVerb::Field {
                    type_name, old, ..
                } => plans
                    .iter()
                    .find(|p| {
                        p.status.quiesces() && &p.type_name == type_name && &p.field_name == old
                    })
                    .map(|p| (format!("{type_name}.{old}"), p.plan_id)),
            };
            if let Some((qualified, plan_id)) = blocked {
                return Err(EngineError::Catalog(
                    CatalogError::MigrationFieldHasActivePlan { qualified, plan_id },
                ));
            }
        }

        // Per-verb pre-flight + mutation. The whole plan succeeds or fails as a
        // unit before any storage write happens. Each verb's effect on the
        // IN-MEMORY catalog (`cat`) is visible to the next; its STORAGE rewrites
        // are buffered (not visible through `snap`) and made visible to later
        // verbs via the `overlay`, folded forward after each verb.
        let mut puts: Vec<(Bytes, Bytes)> = Vec::new();
        let mut deletes: Vec<Bytes> = Vec::new();
        let mut renamed_type_ids: Vec<u64> = Vec::new();
        let now_ms = now_unix_millis();
        for verb in verbs {
            let puts_before = puts.len();
            let deletes_before = deletes.len();
            let renamed_before = report.renamed_fields.len();
            // The renamed field's type, by STABLE id, resolved the way the
            // verb resolves it (against the catalog as earlier verbs left it).
            let field_type_id = match verb {
                RenameVerb::Field { type_name, .. } => cat.type_ids.get(type_name.as_str()).copied(),
                RenameVerb::Type { .. } => None,
            };
            match verb {
                RenameVerb::Type { old, new } => {
                    apply_type_rename_verb(
                        &mut cat,
                        old,
                        new,
                        now_ms,
                        &mut puts,
                        &mut deletes,
                        &mut report,
                    )?;
                }
                RenameVerb::Field {
                    type_name,
                    old,
                    new,
                } => {
                    // Relation fields live in a separate catalog namespace
                    // (`rel_entries`) and require edge-cover rewrites instead of
                    // an object-payload rewrite. Route a LIVE relation to its own
                    // verb; everything else (scalar/vector, or a not-found field)
                    // goes through the scalar verb, which also surfaces the
                    // "source not found" error.
                    let old_qual = format!("{type_name}.{old}");
                    let is_live_relation = cat
                        .rel_entries
                        .get(&old_qual)
                        .map(|e| e.status != TombstoneStatus::Tombstoned)
                        .unwrap_or(false);
                    if is_live_relation {
                        apply_relation_rename_verb(
                            storage,
                            schema,
                            &snap,
                            &overlay,
                            &mut cat,
                            type_name,
                            old,
                            new,
                            now_ms,
                            &mut puts,
                            &mut deletes,
                            &mut report,
                        )?;
                    } else {
                        apply_field_rename_verb(
                            storage,
                            schema,
                            &snap,
                            &overlay,
                            &mut cat,
                            type_name,
                            old,
                            new,
                            now_ms,
                            &mut puts,
                            &mut deletes,
                            &mut report,
                            cover,
                        )?;
                    }
                }
            }
            // Fold this verb's buffered writes forward so the NEXT verb's reads —
            // and, for a multi-verb plan, the final commit set (`net_sets` below) —
            // observe them. Single-verb plans have no next verb and commit the raw
            // batches unchanged, so skip the fold.
            if multi_verb {
                overlay.absorb(&puts[puts_before..], &deletes[deletes_before..]);
            }
            if let Some(type_id) = field_type_id
                && report.renamed_fields.len() > renamed_before
                && !renamed_type_ids.contains(&type_id)
            {
                renamed_type_ids.push(type_id);
            }
        }

        if report.renamed_types.is_empty() && report.renamed_fields.is_empty() {
            // No-op plan. Abort the txn; don't bump format or touch
            // digest.
            return Ok((report, false, Vec::new()));
        }

        // For a multi-verb plan the overlay's net state IS the commit write-set:
        // it collapses per-key last-write-wins across verbs so the put and delete
        // batches are disjoint (no put-then-delete mis-ordering for a chained or
        // reused catalog key). MUST run before the catalog-format put below, which
        // is a unique key never produced by a verb and is appended onto the rebuilt
        // `puts`. Single-verb plans keep their raw batches (overlay untouched).
        if multi_verb {
            let (net_puts, net_deletes) = overlay.net_sets();
            puts = net_puts;
            deletes = net_deletes;
        }

        // Bump catalog format. A rename_type plan minimally bumps to v3
        // (the historical type-rename marker). A rename_field plan that
        // lands at all forces v5 — v4 readers can't safely resolve a
        // renamed field to its pre-rename name (the schema names are now
        // out of sync with the v4 binary's expectations).
        let mut target_format = cat.format_version.max(CATALOG_FORMAT_V3);
        if !report.renamed_fields.is_empty() {
            target_format = target_format.max(CATALOG_FORMAT_V5);
        }
        if cat.format_version < target_format {
            cat.format_version = target_format;
            puts.push((
                KeyBuilder::catalog_format(),
                encode_format_version(target_format),
            ));
        }
        report.catalog_format_after = cat.format_version;

        // Leave c:D: in place. The next open with the post-rename
        // schema computes a different digest (names contribute to the
        // hash), the digest comparison mismatches, reconcile runs, and
        // — because the in-memory catalog is already keyed by post-
        // rename names — reconcile finds no drops, no adds, no kind
        // changes, and rewrites the digest in its tail commit. Net
        // effect: one fast-path miss on the first post-rename open,
        // then steady fast-path forever after.
        // Retire every copy of a renamed type's objects (GH #54). Reverse-edge
        // covers hold copies of OTHER objects (`<peer>__cover`, nested inside
        // further copies too), named by field — and a rename changes names
        // without changing content, so nothing else would mark those copies
        // stale: readers would keep returning the old name. One epoch bump per
        // renamed type, in this same atomic batch, moves every object of it to
        // a generation no copy carries; readers then probe `o:` (already
        // rewritten above) until a cover is rebuilt.
        let mut raised: Vec<(u64, u64)> = Vec::new();
        for &type_id in &renamed_type_ids {
            let epoch = stage_epoch_bump(storage, &snap, Some(&overlay), cover, type_id, &mut puts)?;
            raised.push((type_id, epoch));
        }

        storage.put_batch(&mut txn, &puts)?;
        if !deletes.is_empty() {
            storage.delete_batch(&mut txn, &deletes)?;
        }
        Ok((report, true, raised))
    })();

    match result {
        Ok((report, wrote, raised)) => {
            if wrote {
                // Released first: committing may compact, which would keep
                // whatever a snapshot still held can see.
                drop(snap);
                storage.commit(&mut txn)?;
                if let Some(c) = cover {
                    for (type_id, epoch) in raised {
                        c.raise_epoch(type_id, epoch);
                    }
                }
            } else {
                storage.abort(&mut txn);
            }
            Ok(report)
        }
        Err(e) => {
            storage.abort(&mut txn);
            Err(e)
        }
    }
}
