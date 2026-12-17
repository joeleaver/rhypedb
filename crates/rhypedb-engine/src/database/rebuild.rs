//! Building a handle over an already-open LSM tree: the recovery body every
//! open runs (`rebuild_with_arc_storage`), and the successor handles the
//! `_consuming` migrate verbs (`clone_into_new_handle`) and hot schema reload
//! (`reload_handle`) build on the same storage, carrying [`CarryState`] across.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::AtomicU64;

use parking_lot::RwLock;
use rhypedb_schema::{FieldType, OnDeletePolicy, ScalarType, Schema};
use rhypedb_storage::key::KeyBuilder;
use rhypedb_storage::lsm::LsmTree;
use rhypedb_subscribe::SubscriptionHub;

use crate::error::{EngineError, EngineResult};

use super::cover_build::IncomingRelation;
use super::cover_refresh::{CoverRefreshStats, cover_refresh_worker};
use super::migration_types::MigrationEventHub;
use super::open::{OpenOptions, open_cover_peers_state};
use super::versions::VersionCounters;
use super::zone_fields::{ZoneFieldIdLookup, build_zone_field_id_lookup};
use super::{
    CascadeMeta, Database, DatabaseCore, ForwardRelMeta, IndexedField, IndexedKind, fulltext_build,
};

/// Bundle of in-memory state the `_consuming` migrate variants carry
/// from the old `Database` into the rebuilt one. Skips re-scanning the
/// LSM for state that is invariant across the migration (object IDs
/// haven't changed; the generation counters haven't changed; the
/// subscription hub keeps live channel receivers).
pub(crate) struct CarryState {
    pub subscriptions: Arc<SubscriptionHub>,
    /// SAME hub the OLD handle holds, so a `_consuming` rebuild keeps live
    /// migration-event subscribers' channels (card 5).
    pub migration_events: Arc<MigrationEventHub>,
    /// SAME `Arc<AtomicU64>` the OLD handle holds. Any `fetch_add` on
    /// either handle's pointer increments the same counter.
    pub next_object_id: Arc<AtomicU64>,
    /// SAME `Arc<RwLock<...>>` the OLD handle holds — see
    /// `Database::version_counters` for the rationale.
    pub version_counters: Arc<RwLock<VersionCounters>>,
    pub version_counter_count: Arc<std::sync::atomic::AtomicUsize>,
    pub migration_lock: Arc<parking_lot::RwLock<()>>,
    /// SAME lock the OLD handle's cover-refresh worker takes, so it cannot
    /// straddle a write on the NEW handle either (see `Database::maintenance_lock`).
    pub maintenance_lock: Arc<parking_lot::RwLock<()>>,
    /// SAME registry Arc the OLD handle holds, so converters registered
    /// before a `_consuming` verb stay resolvable on the new handle.
    pub converters: Arc<parking_lot::RwLock<HashMap<String, (u32, crate::catalog::RegisteredConverter)>>>,
    /// SAME attached-vectorizer slot the OLD handle holds, so writes through
    /// the new handle keep enqueueing embedding jobs.
    pub vectorizer: crate::auto_vectorize::VectorizerSlot,
}

impl Database {
    /// Shared post-`LsmTree::open` body. Used by:
    /// * `open_with_options` (`carry = None`) — fresh start, scans
    ///   `o:*` for `next_object_id`, scans `g:*` for `version_counters`,
    ///   creates a fresh `SubscriptionHub`.
    /// * The `_consuming` migrate variants (`carry = Some(...)`) —
    ///   reuse the existing `Arc<LsmTree>`, carry forward in-memory
    ///   counters + subscribers from the old handle, rebuild derived
    ///   schema-shaped caches (`type_ids`, `cascade_meta_by_id`,
    ///   `indexed_fields`, …) under the post-migration schema.
    ///
    /// The `zone_field_id_lookup` `Arc` is shared with the extractor
    /// closure baked into `LsmConfig` — when migrate calls this fn it
    /// passes the same `Arc` so the table swap takes effect for the
    /// already-installed closure.
    pub(crate) fn rebuild_with_arc_storage(
        storage: Arc<LsmTree>,
        schema: Schema,
        options: OpenOptions,
        zone_field_id_lookup: Arc<arc_swap::ArcSwap<ZoneFieldIdLookup>>,
        carry: Option<CarryState>,
    ) -> EngineResult<Arc<Self>> {
        // Pull stable numeric IDs from the persisted schema catalog
        // (see `catalog.rs`). For a legacy / fresh database the
        // catalog backfill produces the same IDs the prior
        // alphabetical algorithm did, so existing on-disk data is
        // untouched; for an extended schema the catalog allocates new
        // IDs from persisted counters without renumbering anything.
        let cat =
            crate::catalog::load_or_initialize(&storage, &schema, options.allow_schema_shrink)?;
        let type_ids = cat.type_ids;
        let rel_ids = cat.rel_ids;
        let field_ids = cat.field_ids;
        let tombstoned_type_ids = cat.tombstoned_type_ids;
        let tombstoned_field_ids = cat.tombstoned_field_ids;
        let tombstoned_rel_ids = cat.tombstoned_rel_ids;
        let tombstoned_type_names = cat.tombstoned_type_names;
        let tombstoned_field_quals = cat.tombstoned_field_quals;
        let tombstoned_rel_quals = cat.tombstoned_rel_quals;

        // Retirement timestamps keyed by numeric id, populated from
        // catalog entries' `retired_at_ms` TLV. Used to build the
        // `*Retired` error variants without re-loading the catalog.
        let mut retired_at_ms_by_type_id: HashMap<u64, u64> = HashMap::new();
        let mut retired_at_ms_by_field_id: HashMap<u64, u64> = HashMap::new();
        let mut retired_at_ms_by_rel_id: HashMap<u64, u64> = HashMap::new();
        for entry in cat.type_entries.values() {
            if let Some(ms) = entry.retired_at_ms {
                retired_at_ms_by_type_id.insert(entry.id, ms);
            }
        }
        for entry in cat.field_entries.values() {
            if let Some(ms) = entry.retired_at_ms {
                retired_at_ms_by_field_id.insert(entry.id, ms);
            }
        }
        for entry in cat.rel_entries.values() {
            if let Some(ms) = entry.retired_at_ms {
                retired_at_ms_by_rel_id.insert(entry.id, ms);
            }
        }

        // Per-type set of retired field NAMES (not qualified). Used by
        // the FieldMap strip path — for a type with no retired fields,
        // the HashMap lookup misses and the strip is a single hash.
        let mut retired_field_names_by_type: HashMap<String, std::collections::HashSet<String>> =
            HashMap::new();
        for qual in &tombstoned_field_quals {
            if let Some(dot) = qual.find('.') {
                let (t, f) = (&qual[..dot], &qual[dot + 1..]);
                retired_field_names_by_type
                    .entry(t.to_string())
                    .or_default()
                    .insert(f.to_string());
            }
        }

        // Recover the max object ID by scanning existing objects —
        // skipped when carry provides the shared `Arc<AtomicU64>`
        // (migrate doesn't change existing object IDs, and the SAME
        // atomic counter is carried verbatim through to the new
        // handle).
        // One `o:*` scan recovers two things: the high-water object id (for
        // `next_object_id`) and the born bit for every live object. Each
        // existing `o:` key seeds `version_counters` to generation 1 — this is
        // what lets a create skip a persisted `g:` key entirely: an object's
        // existence on disk IS its born bit, reconstructed here at open. The
        // `g:*` override scan below only bumps the few objects that were
        // UPDATED (generation >= 2). The carry path skips this — it clones the
        // in-memory counters from the old handle verbatim.
        let (max_object_id, mut version_counters): (u64, VersionCounters) =
            if carry.is_some() {
                // Unused: carry path constructs `next_object_id` from
                // `Arc::clone(&c.next_object_id)` and clones `version_counters`.
                (0u64, VersionCounters::default())
            } else {
                // Read from each source's object-id summary, not by scanning
                // `o:` — a scan pages in the data around every object key
                // (about half of all object bytes in a text-heavy store) on
                // every open. Only the schema's types are kept, as the scan
                // did.
                //
                // The counter starts past the census's high-water, not past
                // the highest LIVE id: the high-water also counts deleted ids
                // (their tombstones, which compaction keeps for each type's
                // highest id) and every type id's objects, the schema's or
                // not (an import's reservation is type 0's). An id
                // is a stable reference: one handed out before must never be
                // handed out again, even after its object was deleted and the
                // store reopened (GH #115).
                let census = storage.object_id_census()?;
                let known: std::collections::HashSet<u64> = type_ids.values().copied().collect();
                let born: HashMap<u64, _> =
                    census.live.into_iter().filter(|(type_id, _)| known.contains(type_id)).collect();
                (census.high_water.unwrap_or(0), VersionCounters::from_born(born))
            };

        // Precompute the reverse-relation index used by cascade delete.
        // Without this, every delete_inner call walks the entire schema
        // looking for inbound edges. We deliberately skip @inverse fields:
        // those don't allocate their own forward edges (reads route through
        // the underlying forward field's rev_edges), so a cascade-time
        // `scan_prefix(r:<id>:<inverse_rel_id>:)` is guaranteed to return
        // empty and pay only bloom/sparse-index overhead. For the bench
        // schema that's two wasted scans per cascaded Rating (User.ratings
        // and Movie.ratings), or ~200 wasted scans per User-delete at
        // K=100 cascading ratings — a measurable cascade tax.
        let mut incoming_relations: HashMap<u64, Vec<IncomingRelation>> = HashMap::new();
        for (source_type, type_def) in &schema.types {
            let source_type_id = type_ids[source_type];
            for field in &type_def.fields {
                if let FieldType::Relation(rel) = &field.field_type {
                    if field.inverse().is_some() {
                        continue;
                    }
                    let rel_key = format!("{source_type}.{}", field.name);
                    let rel_id = rel_ids[&rel_key];
                    let policy = field.on_delete().cloned().unwrap_or(if rel.is_many {
                        OnDeletePolicy::Remove
                    } else {
                        OnDeletePolicy::Deny
                    });
                    let target_type_id = type_ids[&rel.target_type];
                    let embeds_target = !rel.is_many
                        && type_def.fields.iter().any(|other| {
                            other.name != field.name
                                && matches!(other.field_type, FieldType::Relation(_))
                                && other.inverse().is_none()
                        });
                    incoming_relations
                        .entry(target_type_id)
                        .or_default()
                        .push(IncomingRelation {
                            source_type_id,
                            source_type: source_type.clone(),
                            source_field: field.name.clone(),
                            rel_id,
                            is_many: rel.is_many,
                            policy,
                            embeds_target,
                        });
                }
            }
        }

        let types_with_unique: std::collections::HashSet<String> = schema
            .types
            .iter()
            .filter_map(|(name, td)| {
                if td.fields.iter().any(|f| f.is_unique()) {
                    Some(name.clone())
                } else {
                    None
                }
            })
            .collect();

        // type_id → name reverse map (for subscription publish + error
        // messages without re-walking type_ids each time).
        let mut type_name_by_id: HashMap<u64, String> = HashMap::new();
        for (name, id) in &type_ids {
            type_name_by_id.insert(*id, name.clone());
        }

        // Per-type cascade metadata. Lets `delete_inner` iterate a Vec of
        // pre-resolved (field_name, rel_id, is_many) tuples instead of
        // walking the schema + format!()-ing field keys + HashMap-looking-up
        // rel_ids on every cascade call. For K=100 cascading Ratings this
        // cuts ~6 allocations + ~10 HashMap lookups per Rating cascade →
        // ~1,600 fewer ops per User delete.
        let mut cascade_meta_by_id: HashMap<u64, CascadeMeta> = HashMap::new();
        for (name, type_def) in &schema.types {
            let type_id = type_ids[name];
            let mut forward_relations = Vec::new();
            for field in &type_def.fields {
                if let FieldType::Relation(rel) = &field.field_type {
                    if field.inverse().is_some() {
                        continue;
                    }
                    let rel_key = format!("{name}.{}", field.name);
                    let rel_id = rel_ids[&rel_key];
                    forward_relations.push(ForwardRelMeta {
                        field_name: field.name.clone(),
                        rel_id,
                        is_many: rel.is_many,
                        target_type_id: type_ids[&rel.target_type],
                    });
                }
            }
            cascade_meta_by_id.insert(
                type_id,
                CascadeMeta {
                    type_name: name.clone(),
                    has_unique: types_with_unique.contains(name),
                    // Ordered indexes need the deleted object's fields too.
                    has_indexed: type_def.fields.iter().any(|f| f.is_indexed())
                        || !type_def.indexes.is_empty(),
                    has_scalar: type_def
                        .fields
                        .iter()
                        .any(|f| matches!(f.field_type, FieldType::Scalar(_))),
                    forward_relations,
                },
            );
        }

        // Precompute the @indexed scalar fields per type. Each entry resolves
        // to the same `{Type.field}` → u64 ID we use for unique indexes so
        // write-path code can build idx: keys without re-traversing the schema.
        let mut indexed_fields: HashMap<String, Vec<IndexedField>> = HashMap::new();
        for (type_name, type_def) in &schema.types {
            let mut list = Vec::new();
            for field in &type_def.fields {
                if field.is_indexed() {
                    let key = format!("{type_name}.{}", field.name);
                    let field_id = field_ids[&key];
                    let kind = match &field.field_type {
                        FieldType::Scalar(ScalarType::String) => IndexedKind::String,
                        FieldType::Scalar(ScalarType::Bytes) => IndexedKind::Bytes,
                        FieldType::Scalar(ScalarType::Bool) => IndexedKind::Bool,
                        FieldType::Scalar(ScalarType::F32 | ScalarType::F64) => IndexedKind::Float,
                        // DateTime indexes through the Integer path — it shares
                        // the I64 MSB-flip ordered encoding in
                        // `encode_int_for_zone` / `build_field_index_key`.
                        FieldType::Scalar(ScalarType::DateTime) => IndexedKind::Integer,
                        _ => IndexedKind::Integer,
                    };
                    list.push(IndexedField {
                        name: field.name.clone(),
                        field_id,
                        kind,
                        cover: field.indexed().is_some_and(|d| d.cover),
                    });
                }
            }
            if !list.is_empty() {
                indexed_fields.insert(type_name.clone(), list);
            }
        }

        // Reconcile every @fulltext field's build marker against the schema
        // and rebuild its in-memory corpus stats; yields the write-path
        // tables plus the background task list (see `database/fulltext_build.rs`).
        let ft_plan = fulltext_build::plan_fulltext_open(&storage, &schema, &type_ids, &field_ids)?;
        let fulltext_fields = ft_plan.fields;
        let fulltext_stats = ft_plan.stats;
        let fulltext_builder = Arc::new(fulltext_build::FulltextBuilder::new(ft_plan.tasks));
        let cover_peers_sound = open_cover_peers_state(&storage, &schema)?;

        // Override the born-bit seed with persisted generations for objects
        // that have been UPDATED at least once. A `g:` key is written only on
        // update (generation >= 2), so this scan touches just those objects;
        // never-updated objects keep their seeded generation of 1. The carry
        // path skips this entirely — the SAME `Arc<RwLock<HashMap>>` is carried
        // verbatim to the new handle, so old and new observe one counter map.
        if carry.is_none() {
            let txn2 = storage.begin_txn();
            if let Ok(entries) = storage.scan_prefix(&txn2, &KeyBuilder::object_version_prefix()) {
                for (key, value) in entries {
                    if key.len() < 1 + 1 + 8 + 1 + 8 || value.len() != 8 {
                        continue;
                    }
                    let type_id_bytes: [u8; 8] = key[2..10].try_into().unwrap();
                    let obj_id_bytes: [u8; 8] = key[11..19].try_into().unwrap();
                    let v_bytes: [u8; 8] = value[..].try_into().unwrap();
                    version_counters.set(
                        u64::from_be_bytes(type_id_bytes),
                        u64::from_be_bytes(obj_id_bytes),
                        u64::from_be_bytes(v_bytes),
                    );
                }
            }
            // Per-type epochs (`t:`), added to every object's own count.
            if let Ok(entries) = storage.scan_prefix(&txn2, &KeyBuilder::type_epoch_prefix()) {
                for (key, value) in entries {
                    if key.len() != 1 + 1 + 8 || value.len() != 8 {
                        continue;
                    }
                    version_counters.raise_epoch(
                        u64::from_be_bytes(key[2..10].try_into().unwrap()),
                        u64::from_be_bytes(value[..].try_into().unwrap()),
                    );
                }
            }
            drop(txn2);
        }

        // Populate the zone-field-id lookup now that the catalog has
        // assigned IDs. The extractor closure already holds a clone of
        // this `Arc<ArcSwap>` and will pick up the new table on its
        // next load.
        //
        // **Subtlety:** the previous version of this comment claimed
        // "no flush has fired yet" — that's wrong. `LsmTree::open`
        // replays the WAL into the memtable, and then
        // `catalog::load_or_initialize` does `put_batch` of catalog
        // rows which can push the memtable over the flush threshold.
        // That flush calls the extractor while the lookup is still
        // empty, producing an SST with `num_blocks=0` in its zone map.
        // Correctness holds (per-entry filter fallback still runs) but
        // block pruning is dead on that SST until natural compaction
        // rewrites it.
        //
        // We force a follow-up flush below to recover pruning on any
        // such SST: anything left in the memtable now gets rewritten
        // under the populated extractor. Anything that already flushed
        // during the catalog load with an empty zone map will be
        // healed by the next compaction pass.
        zone_field_id_lookup
            .store(Arc::new(build_zone_field_id_lookup(&schema, &type_ids, &field_ids)));
        // Best-effort warmup flush. If the LSM is configured against
        // flushes (rare) or returns an io error, surface it — opening
        // would otherwise hide a real durability issue.
        storage.flush()?;

        let ordered_indexes = super::ordered_index::resolve_ordered_indexes(&schema, &field_ids)?;

        let core = Arc::new(DatabaseCore {
            schema,
            storage,
            type_ids,
            rel_ids,
            field_ids,
            ordered_indexes,
            tombstoned_type_ids,
            tombstoned_field_ids,
            tombstoned_rel_ids,
            tombstoned_type_names,
            tombstoned_field_quals,
            tombstoned_rel_quals,
            retired_field_names_by_type,
            retired_at_ms_by_type_id,
            retired_at_ms_by_field_id,
            retired_at_ms_by_rel_id,
            next_object_id: match &carry {
                Some(c) => Arc::clone(&c.next_object_id),
                None => Arc::new(AtomicU64::new(max_object_id + 1)),
            },
            subscriptions: match &carry {
                Some(c) => Arc::clone(&c.subscriptions),
                None => Arc::new(SubscriptionHub::new()),
            },
            migration_events: match &carry {
                Some(c) => Arc::clone(&c.migration_events),
                None => Arc::new(MigrationEventHub::new()),
            },
            incoming_relations,
            cascade_meta_by_id,
            type_name_by_id,
            indexed_fields,
            fulltext_fields,
            fulltext_stats,
            fulltext_builder,
            cover_peers_sound: std::sync::atomic::AtomicBool::new(cover_peers_sound),
            version_counter_count: match &carry {
                Some(c) => Arc::clone(&c.version_counter_count),
                None => Arc::new(std::sync::atomic::AtomicUsize::new(version_counters.updated_len())),
            },
            version_counters: match &carry {
                Some(c) => Arc::clone(&c.version_counters),
                None => Arc::new(RwLock::new(version_counters)),
            },
            cover_refresh_tx: parking_lot::Mutex::new(None),
            cover_refresh_handle: parking_lot::Mutex::new(None),
            cover_refresh_deferred: parking_lot::Mutex::new(None),
            cover_refresh_stats: CoverRefreshStats::default(),
            self_weak: parking_lot::Mutex::new(std::sync::Weak::new()),
            migration_drivers: parking_lot::Mutex::new(HashMap::new()),
            migration_lock: match &carry {
                Some(c) => Arc::clone(&c.migration_lock),
                None => Arc::new(parking_lot::RwLock::new(())),
            },
            maintenance_lock: match &carry {
                Some(c) => Arc::clone(&c.maintenance_lock),
                None => Arc::new(parking_lot::RwLock::new(())),
            },
            zone_field_id_lookup,
            // Card 2: double-write hooks — start empty, rebuilt from `c:P:` by
            // `auto_resume_migrations` on the open path (below) / armed by
            // create_field_type_migration under migration_lock.write(). (Not
            // carried via CarryState: a `_consuming` rebuild is refused while a
            // plan is unsettled, so carry is always migration-free.)
            migrating_fields: arc_swap::ArcSwap::from_pointee(std::collections::HashMap::new()),
            migrating_field_count: std::sync::atomic::AtomicUsize::new(0),
            converters: match &carry {
                Some(c) => Arc::clone(&c.converters),
                None => Arc::new(parking_lot::RwLock::new(HashMap::new())),
            },
            vectorizer: match &carry {
                Some(c) => Arc::clone(&c.vectorizer),
                None => Arc::new(crate::auto_vectorize::AttachedVectorizer::empty()),
            },
            opts: options.clone(),
            migrated: std::sync::atomic::AtomicBool::new(false),
        });

        // Stash a `Weak` to the core so a `&self` verb can hand a detached
        // migration driver a `Weak<DatabaseCore>` (card 3/5) without an
        // `Arc<Self>` signature. Set before any worker spawns / auto-resume runs.
        *core.self_weak.lock() = Arc::downgrade(&core);

        // Wrap the core in the caller's handle BEFORE any worker starts, so
        // every exit from here on — including an error in auto-resume below —
        // drops a handle whose `Drop` stops and joins whatever was started.
        let db = Arc::new(Database { core });

        // Build newly declared ordered indexes and sweep dropped ones before
        // any worker starts or any caller can write (see `ordered_index`).
        db.core.reconcile_ordered_indexes()?;

        // Spawn the cover-refresh worker. It holds a `Weak<DatabaseCore>`, never
        // a handle, so it neither extends the caller's handle's lifetime nor
        // runs its `Drop`: once the last handle drops, `Drop` closes the channel
        // and joins it. Skipped when the caller opts out via
        // `OpenOptions::background_cover_refresh`.
        // An in-memory database starts no thread at all: the same queue is
        // drained by `run_deferred_work` on the caller's thread.
        let in_memory = db.storage.is_in_memory();
        if options.background_cover_refresh && in_memory {
            let (tx, rx) = std::sync::mpsc::channel::<(u64, u64)>();
            *db.cover_refresh_tx.lock() = Some(tx);
            *db.cover_refresh_deferred.lock() = Some(rx);
        } else if options.background_cover_refresh {
            let (tx, rx) = std::sync::mpsc::channel::<(u64, u64)>();
            let weak = Arc::downgrade(&db.core);
            let handle = std::thread::Builder::new()
                .name("rhypedb-cover-refresh".into())
                .spawn(move || cover_refresh_worker(rx, weak))
                .map_err(|e| EngineError::Storage(rhypedb_storage::Error::Io(e)))?;
            *db.cover_refresh_tx.lock() = Some(tx);
            *db.cover_refresh_handle.lock() = Some(handle);
        }

        // Full-text backfills / generation sweeps, if the marker reconcile
        // produced any. Same `Weak` discipline as the cover-refresh worker.
        // (In memory, `run_deferred_work` runs them on the caller's thread.)
        if options.background_fulltext_build && !in_memory {
            db.core.spawn_fulltext_builder()?;
        }

        // Auto-resume in-flight chunked field-type migrations (shadow-field
        // card 1) — ONLY on the genuine open path (`carry.is_none()`). The
        // `_consuming` rebuild path (`carry.is_some()`) is reached while the
        // caller holds `migration_lock.write()`, and auto-resume re-takes it
        // (via finalize) — gating on `carry` avoids that self-deadlock and is
        // also correct: a `_consuming` verb is a schema op, not a fresh open.
        if carry.is_none() {
            db.auto_resume_migrations()?;
        }

        Ok(db)
    }

    /// Build a fresh `Arc<Database>` sharing `Arc<LsmTree>`,
    /// `Arc<SubscriptionHub>`, `next_object_id`, the `version_counters`
    /// map, and the `zone_field_id_lookup` `Arc<ArcSwap>` with `self`;
    /// then mark `self` as migrated so any retained `Arc` to the old
    /// handle surfaces `DatabaseMigratedAway` on next use.
    ///
    /// Private — every public entry point that constructs a successor
    /// handle goes through one of the `_consuming` verbs above.
    pub(super) fn clone_into_new_handle(
        self: &Arc<Self>,
        post_schema: Schema,
    ) -> EngineResult<Arc<Self>> {
        // Carry the SHARED Arc instances — not snapshots. This makes
        // `next_object_id`/`version_counters`/`migration_lock`/etc. one
        // and the same across OLD and NEW handles, closing the carry-
        // race window where the OLD handle could fetch_add a new id
        // (or bump a version_counter) after the snapshot but before
        // the poison and end up colliding with the NEW handle's first
        // operation.
        let carry = CarryState {
            subscriptions: Arc::clone(&self.subscriptions),
            migration_events: Arc::clone(&self.migration_events),
            next_object_id: Arc::clone(&self.next_object_id),
            version_counters: Arc::clone(&self.version_counters),
            version_counter_count: Arc::clone(&self.version_counter_count),
            migration_lock: Arc::clone(&self.migration_lock),
            maintenance_lock: Arc::clone(&self.maintenance_lock),
            converters: Arc::clone(&self.converters),
            vectorizer: Arc::clone(&self.vectorizer),
        };
        // Poison the OLD handle BEFORE rebuilding. If `rebuild_with_arc_storage`
        // succeeds, the OLD handle is already marked migrated so any
        // racing call to a public read/write method through `resolve_type_id`
        // surfaces `DatabaseMigratedAway` instead of stale-cache results.
        // If rebuild FAILS, the catalog change has already committed on
        // disk — the old handle is functionally dead (its in-memory
        // schema disagrees with the on-disk catalog), so poisoning it
        // is the safer failure mode than leaving it un-poisoned and
        // letting the caller observe inconsistent reads. The contract
        // becomes: on Err, drop the OLD handle and reopen.
        self.migrated
            .store(true, std::sync::atomic::Ordering::Release);
        Self::rebuild_with_arc_storage(
            Arc::clone(&self.storage),
            post_schema,
            self.opts.clone(),
            Arc::clone(&self.zone_field_id_lookup),
            Some(carry),
        )
    }

    /// Hot schema-reload primitive (server `/admin/reload` + auto-reload on
    /// migration completion). Rebuilds a fresh `Arc<Database>` under
    /// `post_schema`, sharing the SAME `Arc<LsmTree>` / subscribers / counters /
    /// converters as `self` (no second LSM/WAL open, no rescan) — i.e. exactly
    /// the `clone_into_new_handle` carry — but WITHOUT making a catalog change.
    ///
    /// Two deliberate differences from `clone_into_new_handle`:
    ///
    /// * **Non-poisoning.** `self.migrated` is left `false`, so the OLD handle
    ///   stays fully live. If the rebuild FAILS (e.g. the supplied SDL disagrees
    ///   with the on-disk catalog → `FieldKindChanged`), the caller still has a
    ///   working handle and the server keeps serving — a bad reload can't brick
    ///   it. The server quiesces in-flight requests around the swap (a
    ///   write-locked schema epoch), so nothing observes the old handle's stale
    ///   caches mid-request; the only other old-handle holders (the draining
    ///   cover-refresh worker, the vectorizer's schema snapshot) are benign for a
    ///   scalar field-type reload.
    ///
    /// * **Refuses while a migration is in flight.** The rebuilt handle does NOT
    ///   carry `migrating_fields` (CarryState omits it — the `_consuming`
    ///   invariant is "no unsettled plan"), so reloading mid-migration would
    ///   silently disarm the double-write hook → source-only writes that cutover
    ///   later loses/refuses. Holding `migration_lock.write()` across the check +
    ///   rebuild makes the guard race-free vs a concurrent migration arm/disarm.
    ///
    /// * **Old handles keep writing (full-text caveat).** Non-poisoning means a
    ///   caller that keeps the OLD `Arc` can still write through it, with the
    ///   OLD schema's `@fulltext` tables. If the reload changed a field's
    ///   analyzer/positions (a new index generation), such a stale write
    ///   indexes at the old generation and stays invisible to the new one until
    ///   the object is written again through the new handle. Ordered
    ///   (`@index(...)`) indexes the reload added are likewise not maintained
    ///   by an old handle's writes, and a page read that meets the resulting
    ///   stale entry reports `OrderedIndexCorrupt`. The server never
    ///   does this (it drains and swaps under `reload_lock`); embedded callers
    ///   must drop the old handle after a reload.
    pub fn reload_handle(self: &Arc<Self>, post_schema: Schema) -> EngineResult<Arc<Self>> {
        self.check_not_migrated()?;
        // Stop this handle's full-text builder BEFORE taking the write lock:
        // the builder takes `migration_lock.read()` per chunk, so joining it
        // while holding the write side would deadlock. The rebuilt handle
        // re-derives and resumes its tasks from the persisted markers.
        self.stop_fulltext_builder();
        let _guard = self.migration_lock.write();
        let armed = self
            .migrating_field_count
            .load(std::sync::atomic::Ordering::Relaxed);
        if armed > 0 {
            return Err(EngineError::ReloadBlockedByActiveMigration { armed });
        }
        let carry = CarryState {
            subscriptions: Arc::clone(&self.subscriptions),
            migration_events: Arc::clone(&self.migration_events),
            next_object_id: Arc::clone(&self.next_object_id),
            version_counters: Arc::clone(&self.version_counters),
            version_counter_count: Arc::clone(&self.version_counter_count),
            migration_lock: Arc::clone(&self.migration_lock),
            maintenance_lock: Arc::clone(&self.maintenance_lock),
            converters: Arc::clone(&self.converters),
            vectorizer: Arc::clone(&self.vectorizer),
        };
        // NON-poisoning: self.migrated stays false (see doc comment).
        Self::rebuild_with_arc_storage(
            Arc::clone(&self.storage),
            post_schema,
            self.opts.clone(),
            Arc::clone(&self.zone_field_id_lookup),
            Some(carry),
        )
    }
}
