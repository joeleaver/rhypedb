//! The database engine: [`Database`], the caller's handle, and
//! [`DatabaseCore`], the shared state behind it.
//!
//! This file holds the two types, the small accessors and the handle's
//! `Drop`. The behaviour lives in submodules, grouped by responsibility:
//!
//! - opening and recovery: `open`, `rebuild`;
//! - the schema catalog: `schema_catalog`;
//! - field-type migrations: `migration_types`, `migration_plan`,
//!   `migration_driver`, `migration_cutover`, `migration_cancel`,
//!   `migration_resume`, `migration_status`;
//! - writes: `write_ctx`, `write_create`, `write_update`, `write_delete`,
//!   `delete_arena`, `write_link`, `txn`, `guarded`, `guard_view`,
//!   `link_events`, `inverse_link`, `validate`;
//! - object generations: `versions`, `version_stamps`;
//! - the head (latest committed) version: `head`;
//! - covers: `cover_build`, `cover_rewrite`, `cover_refresh`;
//! - reads and traversals: `read_get`, `read_scan`, `links`, `link_peers`;
//! - filter scans and indexes: `filter_scan`, `filter_scan_typed`, `indexes`,
//!   `index_encoding`, `zone_fields`;
//! - full text: `fulltext_index`, `fulltext_build`;
//! - vectors: `vectors`;
//! - backups and logical export: `export`.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::RwLock;
use rhypedb_schema::Schema;
use rhypedb_storage::lsm::LsmTree;
use rhypedb_subscribe::SubscriptionHub;

use crate::error::{EngineError, EngineResult};
use crate::fulltext::{FulltextField, FulltextStats, StatsDelta, encode_term, tokenize_for_index};
use crate::object::{FieldMap, Value, deserialize_fields, serialize_fields};

mod cover_build;
mod cover_refresh;
mod cover_rewrite;
mod delete_arena;
mod delete_index_rows;
mod export;
mod filter_scan;
mod filter_scan_typed;
mod fulltext_build;
/// Test seam: pin the full-text key layout new index generations use.
#[cfg(test)]
pub(crate) use fulltext_build::test_layout as fulltext_test_layout;
mod fulltext_index;
mod conflict_tokens;
mod guard_view;
mod guarded;
mod head;
mod index_encoding;
mod index_range_count;
mod indexes;
mod inverse_link;
mod link_events;
mod link_peers;
mod links;
mod migration_cancel;
mod migration_cutover;
mod migration_driver;
mod migration_plan;
mod migration_resume;
mod migration_status;
mod migration_types;
mod open;
mod ordered_index;
mod read_get;
mod read_scan;
mod rebuild;
mod schema_catalog;
mod txn;
mod validate;
mod vectors;
mod version_stamps;
mod versions;
mod write_create;
mod write_ctx;
mod write_delete;
mod write_link;
mod write_update;
mod zone_fields;

#[cfg(test)]
mod cover_peer_tests;
#[cfg(test)]
mod cascade_to_many_tests;
#[cfg(test)]
mod txn_event_tests;
#[cfg(test)]
mod txn_tests;
#[cfg(test)]
mod link_peers_tests;
#[cfg(test)]
mod object_id_reuse_tests;
#[cfg(test)]
mod generation_race_tests;
#[cfg(test)]
mod guard_view_tests;
#[cfg(test)]
mod link_delete_race_tests;
#[cfg(test)]
mod guarded_tests;
#[cfg(test)]
mod inverse_link_tests;
#[cfg(test)]
mod link_events_tests;
#[cfg(test)]
mod relation_write_events_tests;
#[cfg(test)]
mod txn_relation_event_tests;
#[cfg(test)]
mod change_field_type_tests;
#[cfg(test)]
mod consuming_tests;
#[cfg(test)]
mod cover_refresh_tests;
#[cfg(test)]
mod cover_tests;
#[cfg(test)]
mod cover_opt_out_tests;
#[cfg(test)]
mod damaged_file_tests;
#[cfg(test)]
mod export_tests;
#[cfg(test)]
mod generation_tests;
#[cfg(test)]
mod index_range_count_tests;
#[cfg(test)]
mod index_tests;
#[cfg(test)]
mod filter_scan_tests;
#[cfg(test)]
mod migration_backfill_tests;
#[cfg(test)]
mod migration_cancel_tests;
#[cfg(test)]
mod migration_cutover_tests;
#[cfg(test)]
mod migration_errors_tests;
#[cfg(test)]
mod migration_hook_tests;
#[cfg(test)]
mod migration_parallel_tests;
#[cfg(test)]
mod migration_resume_tests;
#[cfg(test)]
mod read_hold_tests;
#[cfg(test)]
mod read_tests;
#[cfg(test)]
mod rename_relation_tests;
#[cfg(test)]
mod rename_tests;
#[cfg(test)]
mod subscription_tests;
#[cfg(test)]
mod test_support;
#[cfg(test)]
mod tombstone_tests;
#[cfg(test)]
mod typed_index_tests;
#[cfg(test)]
mod unique_tests;
#[cfg(test)]
mod write_tests;

pub use cover_rewrite::CoverRewriteStats;
pub use export::BackupManifest;
pub use guard_view::GuardView;
pub use index_range_count::{IndexProbe, IndexRangeCounter};
pub use guarded::ObjectGuard;
pub use ordered_index::{OrderedPage, OrderedPageRequest, PageCursor};
pub use link_peers::LinkPeersTop;
pub use migration_types::{
    MigrationEvent, MigrationFilter, MigrationHandle, MigrationPlanSpec, MigrationProgress,
    MigrationSummary, PartitionProgress, QuarantineEntry,
};
pub use open::{DEFAULT_COVER_MAX_BYTES, OpenOptions};
pub use read_get::Columns;
pub use read_scan::ObjectChunk;
pub use txn::{TxnCommit, TxnOpResult, WriteTxn};

pub(crate) use cover_refresh::CoverRefreshStats;
pub(crate) use index_encoding::{
    encode_bytes_for_index, encode_int_for_zone, encode_str_for_index,
};
pub(crate) use migration_types::{MigratingFieldHook, MigrationEventHub};
pub(crate) use versions::VersionCounters;
pub(crate) use zone_fields::ZoneFieldIdLookup;

use cover_build::{IncomingRelation, PeerLoss, build_covering_rev_value, build_inflight_cover};
use export::fields_to_json;
use index_encoding::{encode_bool_for_index, encode_float_for_index, value_to_index_bytes};
use indexes::build_field_index_key;
use link_events::EdgeWrite;
use migration_types::MigrationDriver;
use delete_arena::TombstoneArena;
use validate::{validate_edge_value, validate_value};

/// Pre-resolved per-type metadata the cascade hot path consults to avoid
/// `format!("Type.field")` + `HashMap::get` per relation per cascaded
/// object. For a User-delete at K=100 ratings, the bench used to do ~10
/// HashMap lookups + 4-6 `format!` allocations × 100 cascaded Ratings =
/// ~1000 hot-path allocations. With this struct each cascade call does
/// one `HashMap::get(&type_id)` and iterates a contiguous `Vec<ForwardRelMeta>`.
#[derive(Debug, Clone)]
struct CascadeMeta {
    type_name: String,
    has_unique: bool,
    has_indexed: bool,
    /// True when the type declares at least one scalar field — i.e. its
    /// `o:` blob carries identifying data worth surfacing on a Delete
    /// change event. Used to decide whether `delete_inner` should read the
    /// object payload for a cascade-deleted row: scalar-bearing types get a
    /// read (so the Delete event carries the same scalar fields create/update
    /// emit), while pure edge-only join rows skip it and keep the zero-read
    /// cascade fast path. `has_scalar` is a superset of `has_unique` /
    /// `has_indexed` (those are always scalar fields).
    has_scalar: bool,
    /// Forward (non-inverse) relations on this type, with rel_id pre-
    /// resolved. Used by the outbound-tombstone walk.
    forward_relations: Vec<ForwardRelMeta>,
}

#[derive(Debug, Clone)]
struct ForwardRelMeta {
    field_name: String,
    rel_id: u64,
    is_many: bool,
    /// The relation's target type, for a cascade's `Unlink` events.
    target_type_id: u64,
}

/// The rhypedb database engine.
///
/// Manages typed objects and relationships backed by the LSM storage engine,
/// enforcing the schema's type constraints and referential integrity.
///
/// This is the handle callers hold (as `Arc<Database>`); it derefs to the
/// [`DatabaseCore`] holding the state, so every method is called on it
/// directly. Background workers (cover refresh, full-text builder, migration
/// drivers) hold only the core, never a handle. So the handle's `Drop` always
/// runs on a caller's thread when the LAST caller lets go, and it stops and
/// joins those workers before the core — and with it the storage, its files
/// and the data-dir lock — is released. Once `drop` returns, the directory can
/// be opened again. (When a worker could hold the last strong reference, a
/// caller's drop could return while the worker still held the lock: GH #29.)
pub struct Database {
    core: Arc<DatabaseCore>,
}

impl std::ops::Deref for Database {
    type Target = DatabaseCore;

    fn deref(&self) -> &DatabaseCore {
        &self.core
    }
}

/// The state behind a [`Database`] handle (reached through it via `Deref`).
/// Shared with the database's background workers.
pub struct DatabaseCore {
    schema: Schema,
    storage: Arc<LsmTree>,
    type_ids: HashMap<String, u64>,
    rel_ids: HashMap<String, u64>,
    field_ids: HashMap<String, u64>,
    /// Retired numeric IDs, partitioned by row kind. Populated from the
    /// catalog at open(). Hot paths check the negative case (id is NOT
    /// in the tombstoned set) so the common case is one `HashSet::contains`
    /// against an empty/tiny set.
    tombstoned_type_ids: std::collections::HashSet<u64>,
    tombstoned_field_ids: std::collections::HashSet<u64>,
    tombstoned_rel_ids: std::collections::HashSet<u64>,
    /// Retired names, partitioned the same way. Used by resolve helpers
    /// to surface a typed `*Retired` error when a caller names a retired
    /// entity (e.g. `db.get("RetiredType", id)`). Type and relation
    /// name sets are reserved for the follow-on rename / migration
    /// cards; field quals are the hot path consulted by every read.
    #[allow(dead_code)]
    tombstoned_type_names: std::collections::HashSet<String>,
    tombstoned_field_quals: std::collections::HashSet<String>,
    #[allow(dead_code)]
    tombstoned_rel_quals: std::collections::HashSet<String>,
    /// Per-type set of retired field NAMES (NOT qualified). The FieldMap
    /// strip path uses `get(type_name)` once per object; for the common
    /// case (no retired fields on this type) the lookup misses and the
    /// strip is essentially free.
    retired_field_names_by_type: HashMap<String, std::collections::HashSet<String>>,
    /// Retirement timestamps (Unix millis) keyed by numeric id. Used to
    /// build the `*Retired` error variants without consulting the
    /// catalog at every error site.
    retired_at_ms_by_type_id: HashMap<u64, u64>,
    retired_at_ms_by_field_id: HashMap<u64, u64>,
    retired_at_ms_by_rel_id: HashMap<u64, u64>,
    /// `Arc`-shared so the `_consuming` migrate variants hand the SAME
    /// `AtomicU64` to the rebuilt handle. Without sharing, the OLD
    /// handle's `fetch_add` after carry-snapshot and the NEW handle's
    /// `fetch_add` from the snapshot can return the same id —
    /// collision + silent overwrite on the shared `Arc<LsmTree>`.
    next_object_id: Arc<AtomicU64>,
    /// Subscription hub for change events. Wrapped in `Arc` so the
    /// `_consuming` migrate variants can hand the same hub to the new
    /// `Database` handle without dropping live subscribers' channels.
    subscriptions: Arc<SubscriptionHub>,
    /// target_type_id → list of relations that point at it. Built once at
    /// open() so cascade delete doesn't iterate the whole schema per
    /// recursive call. Keyed by type_id to skip a String-keyed lookup on
    /// every cascade call.
    incoming_relations: HashMap<u64, Vec<IncomingRelation>>,
    /// type_id → per-type cascade metadata used by `delete_inner` to
    /// avoid repeated schema walks + `format!()` calls per relation per
    /// cascaded object.
    cascade_meta_by_id: HashMap<u64, CascadeMeta>,
    /// type_id → type name. Reverse of `type_ids`, used by cascade to
    /// resolve names for subscription events without consulting the schema.
    type_name_by_id: HashMap<u64, String>,
    /// type_name → list of @indexed scalar fields, with their pre-resolved
    /// (field_name, field_id). Cached so the create/update/delete write
    /// paths don't re-traverse the schema per object.
    indexed_fields: HashMap<String, Vec<IndexedField>>,
    /// type_name → list of `@fulltext` String fields with their pre-resolved
    /// field id, index generation, analyzer, positions flag and corpus
    /// stats. The write paths maintain the `f:`/`l:` rows from this table;
    /// `fulltext_search` reads it. See `crate::fulltext`.
    fulltext_fields: HashMap<String, Vec<FulltextField>>,
    /// type_name → its type-level `@index(...)` ordered indexes, resolved to
    /// stable ids. Maintained by the write paths; see `ordered_index`.
    ordered_indexes: ordered_index::OrderedIndexes,
    /// `(type_id, field_id)` → the same `Arc<FulltextStats>` the entry in
    /// `fulltext_fields` holds, for O(1) post-commit delta application
    /// (deletes cascade across types, so they need the id-keyed lookup).
    fulltext_stats: HashMap<(u64, u64), Arc<FulltextStats>>,
    /// Background full-text builder (backfills + generation sweeps) for this
    /// handle; see `database/fulltext_build.rs`. Stopped + joined on drop and
    /// before any rebuild of the handle.
    fulltext_builder: Arc<fulltext_build::FulltextBuilder>,
    /// Whether reverse-edge covers' to-one peer ids can be trusted: the
    /// persisted `c:C:` marker is present (see
    /// [`cover_peers_sound`](DatabaseCore::cover_peers_sound)).
    cover_peers_sound: std::sync::atomic::AtomicBool,
    /// Per-object monotonic generation counter, bumped on every successful
    /// `update`. Lives in-memory for cheap reads (cover-write stamps the
    /// target's current generation into `<name>__cover_v`; executor fusion
    /// compares against the live generation to detect stale covers). Backed
    /// by `g:<type_id>:<object_id>` keys for restart durability — the map is
    /// repopulated by scanning that prefix in `open()`.
    /// `Arc`-shared so the `_consuming` migrate variants hand the SAME
    /// RwLock to the rebuilt handle. Without sharing, the OLD handle's
    /// `update()` between carry-snapshot and the new handle taking over
    /// would persist to LSM but not to NEW's in-memory map, causing
    /// cover_v generation divergence on subsequent NEW updates.
    version_counters: Arc<RwLock<VersionCounters>>,
    /// Cheap lockless count of UPDATED objects (generation >= 2). Cascade
    /// delete uses it to skip the per-cascaded-object `was_updated` lookup
    /// when no object has ever been updated. For the bench (insert + delete,
    /// no updates) this saves 100 RwLock acquires per User-delete at K=100.
    /// Stored after every counter mutation.
    version_counter_count: Arc<std::sync::atomic::AtomicUsize>,
    /// Outbound channel to the cover-refresh worker. Each successful
    /// `update()` pushes the bumped target's `(type_id, object_id)` here;
    /// the worker scans `r:<target>:*` for incoming 1:1 forward sources
    /// and re-runs Phase 1 for each (rewriting their outbound rev_edges
    /// with the target's fresh cover).
    ///
    /// Wrapped in `Mutex<Option<...>>` so `Drop` can `take()` the sender,
    /// closing the channel and prompting the worker to exit cleanly.
    cover_refresh_tx: parking_lot::Mutex<Option<std::sync::mpsc::Sender<(u64, u64)>>>,
    /// Join handle for the cover-refresh worker thread. Taken on drop.
    cover_refresh_handle: parking_lot::Mutex<Option<std::thread::JoinHandle<()>>>,
    /// The receiving end of `cover_refresh_tx` when no worker thread holds it:
    /// a database opened with [`Database::open_in_memory`] queues its cover
    /// refreshes here, and [`Database::run_deferred_work`] drains them on the
    /// caller's thread. `None` for a database with a worker (or none at all).
    cover_refresh_deferred: parking_lot::Mutex<Option<std::sync::mpsc::Receiver<(u64, u64)>>>,
    /// Cover-refresh worker counters.
    pub(crate) cover_refresh_stats: CoverRefreshStats,
    /// A `Weak` to this very `Database`, stashed right after `Arc::new` so a
    /// `&self` method (`create_field_type_migration`) can hand a detached
    /// migration driver thread a `Weak<DatabaseCore>` WITHOUT changing the public
    /// `&self` signature. The driver upgrades it transiently (only for the
    /// cutover stage) so it never extends the database's lifetime — when external
    /// `Arc`s drop, the upgrade returns `None` and the driver leaves the plan
    /// resumable for the next open. Empty until set in `rebuild_with_arc_storage`.
    self_weak: parking_lot::Mutex<std::sync::Weak<DatabaseCore>>,
    /// Per-plan registry of in-flight migration drivers (shadow-field card 3/5).
    /// Keyed by `plan_id` (unique, monotonic — never reused). The single gate
    /// enforcing "at most one driver per plan" (async create OR inline
    /// resume/auto-resume register here before driving; a second registration
    /// fails `MigrationAlreadyRunning`). `Drop` drains this, signals every
    /// `control` to PAUSE, and joins each `Some(handle)` (mirrors the
    /// `cover_refresh_*` teardown, with the same self-join-skip guard).
    migration_drivers: parking_lot::Mutex<HashMap<u64, MigrationDriver>>,
    /// Where a retrying write that keeps losing holds up the others.
    retry_gate: guarded::RetryGate,
    /// Card 5: per-plan live event stream (ChunkCompleted / PartitionDone /
    /// CutoverStarted / CutoverDone / RollbackStarted / StatusChanged / Failed).
    /// `Arc` so the detached driver thread can publish independent of this
    /// handle's lifetime (mirrors `subscriptions`). Carried across a
    /// `_consuming` rebuild so live subscribers keep their channels.
    migration_events: Arc<MigrationEventHub>,
    /// Write barrier excluding user-facing mutations during the catalog
    /// migration verbs. Read-locked by `create` / `create_batch` /
    /// `update` / `delete` / `link` / `unlink`; write-locked by
    /// `rename_type` / `rename_field` / `change_field_type` /
    /// `run_migrations` (and their `_consuming` siblings).
    ///
    /// Without this lock, a concurrent writer can commit a new object
    /// with the OLD field-name layout while the migration is mid-scan;
    /// the migration's MVCC write_set doesn't intersect the new object's
    /// key, so the conflict goes undetected and the object lands in the
    /// post-rename catalog era with stale-named FieldMap entries.
    /// Wrapped in `Arc` so the `_consuming` migrate variants carry the
    /// same lock instance through to the rebuilt handle (both old and
    /// new Databases serialize through it).
    migration_lock: Arc<parking_lot::RwLock<()>>,
    /// Excludes BACKGROUND MAINTENANCE commits from straddling a foreground
    /// write's transaction. Every user-facing write verb (`create` /
    /// `create_batch` / `restore_objects` / `update` / `delete` / `link` /
    /// `unlink`) holds the READ side from before `begin_txn` until after
    /// `commit`; every background writer that touches keys a foreground
    /// write can also touch — the cover-refresh worker (rev-edge covers) and
    /// the full-text builder (`f:`/`l:` rows) — holds the WRITE side around
    /// its own `begin_txn` … `commit`. MVCC's conflict check is
    /// first-committer-wins on overlapping keys, so without this a
    /// maintenance commit landing between a user txn's begin and commit
    /// made the USER the conflict loser (`WriteConflict` surfaced to a
    /// caller who raced nothing but the engine's own housekeeping — e.g. a
    /// `delete` right after an `update` that had queued a cover refresh).
    /// With it, maintenance and foreground transactions never interleave,
    /// so neither side can lose to the other; user-vs-user conflicts are
    /// untouched (readers never take it). Lock order: `migration_lock`
    /// (read) → `maintenance_lock`. `Arc`-shared across rebuilt handles
    /// (CarryState) because the OLD handle's worker may still be draining.
    maintenance_lock: Arc<parking_lot::RwLock<()>>,
    /// The `OpenOptions` this handle was constructed with. Stored so the
    /// `_consuming` migrate variants can re-spawn workers with matching
    /// settings on the rebuilt handle.
    opts: OpenOptions,
    /// `true` once one of the `_consuming` migrate verbs has consumed
    /// this handle and returned a fresh `Arc<Database>`. Set under
    /// `Release` so any caller racing a method call observes the
    /// poison via `Acquire`. Public read/write entrypoints check this
    /// and surface `DatabaseMigratedAway` instead of returning stale-
    /// cache results.
    migrated: std::sync::atomic::AtomicBool,
    /// `(type_id, field_name) -> field_id` lookup used by the zone-map
    /// extractor (write path) and `filter_scan` predicate builder (read
    /// path). Wrapped in `Arc<ArcSwap<...>>` so:
    /// * the extractor closure can capture it BEFORE the catalog loads
    ///   (chicken-and-egg: `LsmConfig::zone_extractor` must be set before
    ///   `LsmTree::open`, but the catalog only loads after); and
    /// * a future migrate verb can rebuild and atomically swap the table
    ///   without touching `LsmConfig` or rebuilding the closure (PR B).
    zone_field_id_lookup: Arc<arc_swap::ArcSwap<ZoneFieldIdLookup>>,
    /// Per-`Database` named converter registry for chunked field-type
    /// migrations (shadow-field card 1). `name -> (version, converter)`.
    /// Per-`Database` (NOT a process-global) so two DBs in one process —
    /// the multi-tenant-in-VM deployment — can't collide on a converter
    /// name and bind the wrong body at resume. `Arc` so it is shared with
    /// the `_consuming` rebuilt handle. A migration pins `(name, version)`
    /// in its plan and re-resolves here at create and at resume; a missing
    /// or version-changed name parks the plan `AwaitingConverter`.
    converters: Arc<parking_lot::RwLock<HashMap<String, (u32, crate::catalog::RegisteredConverter)>>>,
    /// The vectorizer committed writes enqueue `@vectorize` embedding jobs on
    /// (see [`crate::auto_vectorize`]). `Arc` so a rebuilt handle shares it.
    pub(crate) vectorizer: crate::auto_vectorize::VectorizerSlot,
    /// Per-`(type_id, field_name)` double-write hooks for in-flight chunked
    /// field-type migrations (shadow-field card 2). While a field is migrating,
    /// every write to it ALSO stamps a converted `<field>__shadow` sibling so
    /// writes proceed during the migration (card 2d — no type-wide quiesce). A
    /// hook with an unresolved converter is REJECTING: a write to its field
    /// fails closed (`MigrationFieldConverterUnresolved`). Nested
    /// `type_id -> {field_name -> hook}` so the hot-path probe for a
    /// non-migrating type is a single Copy-`u64` miss. Lock-free read cache
    /// (ArcSwap), mutated ONLY under `migration_lock.write()` via
    /// `arm_field_hook`/`disarm_field_hook`, rebuilt from the `c:P:` plans on
    /// open/create. A non-zero `migrating_field_count` is the fast-path gate.
    migrating_fields: arc_swap::ArcSwap<
        std::collections::HashMap<u64, std::collections::HashMap<String, Arc<MigratingFieldHook>>>,
    >,
    /// Fast-path gate: total live hook count. Producers load this (`Relaxed`)
    /// and skip ALL hook work — no lock, no map probe, no `String` — when it's
    /// `0` (the common case, no migration active). Kept in sync with
    /// `migrating_fields` under `migration_lock.write()`.
    migrating_field_count: std::sync::atomic::AtomicUsize,
}

/// One @indexed scalar field on a type, with everything the write path needs
/// to emit/withdraw its `idx:` entry without re-resolving from the schema.
/// `field_id` is the same stable per-`{Type.field}` u64 the unique index uses.
/// `kind` decides which encoder + key layout the field uses:
///
///   * `Integer` / `Bool` / `Float` → fixed 8-byte sortable encoding,
///     written into the legacy `KeyBuilder::field_index` layout.
///   * `String` / `Bytes` → variable-length escape-encoded + NUL-NUL
///     terminator, written into `KeyBuilder::field_index_var`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IndexedKind {
    Integer,
    Bool,
    Float,
    String,
    Bytes,
}

#[derive(Debug, Clone)]
struct IndexedField {
    name: String,
    field_id: u64,
    kind: IndexedKind,
    /// `@indexed(cover: …)`: whether entries carry a copy of the object.
    cover: bool,
}

impl DatabaseCore {
    /// Stop counting the data files' pages toward this process's resident set
    /// (`MADV_DONTNEED` on their read-only mappings; a no-op off unix). The
    /// files are unchanged; later reads fault pages back in, usually from the
    /// page cache. Pairs with [`release_free_memory`](Self::release_free_memory)
    /// after large one-off reads — startup loads, an import, a maintenance pass
    /// — when RSS as shown by system monitors matters. Steady-state reads
    /// re-establish only the pages they keep using.
    pub fn release_file_pages(&self) {
        self.storage.release_file_pages();
    }

    /// Return freed heap memory to the operating system now (glibc
    /// `malloc_trim`; a no-op on other allocators). The engine already does
    /// this, throttled, after flushes, compactions and cover-refresh rounds;
    /// call it after your own large transient work (a bulk import, a big
    /// query) to bring RSS back down promptly. Never frees memory in use.
    /// Returns whether the allocator reported releasing anything.
    pub fn release_free_memory(&self) -> bool {
        rhypedb_storage::mem::release_free_memory()
    }

    /// Current generation of the object `(type_name, object_id)`. Returns 0
    /// when the object has never been updated (no entry in the counter map).
    /// Public so the query executor can compare against `<name>__cover_v`
    /// embedded in rev_edge values without pulling more `Database` internals.
    /// Whether the to-one peer ids that reverse-edge covers carry match the
    /// edge index, so a reader may take them as the truth (the query
    /// executor's 1:1 fusion and cascade delete do). True for a store this
    /// rhypedb created, or once [`rewrite_covers`](Self::rewrite_covers) has
    /// repaired an older one; false for a store an older rhypedb wrote, whose
    /// covers can list a peer that was since relinked or unlinked — readers
    /// then resolve to-one hops through the edge index instead.
    pub fn cover_peers_sound(&self) -> bool {
        self.cover_peers_sound.load(std::sync::atomic::Ordering::Acquire)
    }

    pub fn schema(&self) -> &Schema {
        &self.schema
    }

    pub fn subscriptions(&self) -> &SubscriptionHub {
        &self.subscriptions
    }

    /// Clone the `Arc<SubscriptionHub>` so a long-lived consumer (e.g. a network
    /// connection) can hold the hub directly. The hub `Arc` is preserved verbatim
    /// across a hot-reload (`reload_handle`/`clone_into_new_handle` carry the same
    /// `Arc`), so a subscription registered on the returned handle keeps receiving
    /// events from post-reload commits.
    pub fn subscriptions_arc(&self) -> Arc<SubscriptionHub> {
        Arc::clone(&self.subscriptions)
    }

    pub fn storage(&self) -> &Arc<LsmTree> {
        &self.storage
    }

    pub fn type_ids(&self) -> &HashMap<String, u64> {
        &self.type_ids
    }

    pub fn field_ids(&self) -> &HashMap<String, u64> {
        &self.field_ids
    }

    pub fn rel_ids(&self) -> &HashMap<String, u64> {
        &self.rel_ids
    }

    /// Number of fields currently undergoing a field-type migration. Non-zero
    /// means stored values may diverge from the declared schema, so a logical
    /// export is refused (see [`logical_export_stream`](Self::logical_export_stream)).
    /// A cheap lock-free read; lets the server pre-flight a clean 409 before
    /// committing to a streamed 200 response.
    pub fn migrating_fields(&self) -> usize {
        self.migrating_field_count.load(Ordering::SeqCst)
    }
}

impl Drop for Database {
    /// Stop and join every background worker, so that when this — the last
    /// caller handle — finishes dropping, the core (storage, files, data-dir
    /// lock) goes with it. Workers hold only the core (`Weak<DatabaseCore>`,
    /// upgraded per unit of work), never a handle, so this always runs on a
    /// caller's thread: a worker can't be the one dropping the last handle,
    /// and none of these joins can be a self-join (GH #29). Cover refresh:
    /// dropping the sender ends its `recv()` loop.
    fn drop(&mut self) {
        let here = std::thread::current().id();
        // Full-text builder first: it holds only a `Weak` between chunks, so
        // it exits at the next boundary once signalled (self-join guarded).
        self.stop_fulltext_builder();
        *self.cover_refresh_tx.lock() = None;
        if let Some(handle) = self.cover_refresh_handle.lock().take() {
            debug_assert_ne!(handle.thread().id(), here, "cover-refresh worker dropped a handle");
            if handle.thread().id() != here {
                let _ = handle.join();
            }
        }

        // Stop in-flight migration drivers (card 3/5). Drain the registry under
        // the lock, RELEASE it, then signal PAUSE + join — never hold the
        // registry lock across a join (a driver self-deregisters under that same
        // lock on its normal exit). PAUSE (not CANCEL) = "stop at a chunk
        // boundary, leave the plan resumable"; the next open's auto-resume
        // re-drives it. A driver holds only a `Weak<DatabaseCore>` (upgraded
        // for a cutover) — it can still reach the core while we join, but it
        // never takes the registry lock on that path and never holds a handle,
        // so there is no cycle and no self-join.
        let drivers: Vec<MigrationDriver> =
            std::mem::take(&mut *self.migration_drivers.lock())
                .into_values()
                .collect();
        for d in &drivers {
            d.control.store(
                crate::catalog::migration_control::PAUSE,
                std::sync::atomic::Ordering::SeqCst,
            );
        }
        for d in drivers {
            if let Some(handle) = d.handle {
                debug_assert_ne!(handle.thread().id(), here, "migration driver dropped a handle");
                if handle.thread().id() != here {
                    let _ = handle.join();
                }
            }
        }
    }
}
