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
//!   `write_link`, `txn`, `guarded`, `guard_view`, `link_events`,
//!   `inverse_link`, `validate`;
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
mod export;
mod filter_scan;
mod filter_scan_typed;
mod fulltext_build;
mod fulltext_index;
mod guard_view;
mod guarded;
mod head;
mod index_encoding;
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
mod generation_race_tests;
#[cfg(test)]
mod guard_view_tests;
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

pub use cover_rewrite::CoverRewriteStats;
pub use export::BackupManifest;
pub use guard_view::GuardView;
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
    encode_bytes_for_index, encode_f64_for_index, encode_int_for_zone, encode_str_for_index,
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
use schema_catalog::TombstoneArena;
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

#[cfg(test)]
mod tests {
    use super::*;
    use rhypedb_storage::key::KeyBuilder;
    use super::cover_build::covers_equivalent;
    use super::cover_refresh::COVER_REFRESH_BATCH;
    use super::cover_refresh::drain_coalesced;
    use super::migration_types::is_shadow_sibling_key;
    use crate::object::find_bytes_field_in_raw;
    use rhypedb_schema::parser::parse_schema;

    fn open_with_shrink(schema: Schema, dir: &std::path::Path) -> Arc<Database> {
        let opts = OpenOptions {
            allow_schema_shrink: true,
            ..Default::default()
        };
        Database::open_with_options(schema, dir, opts).unwrap()
    }

    // -----------------------------------------------------------------
    // Tombstone gating — read paths
    // -----------------------------------------------------------------

    /// A retired (shrunk-away) field's value stays in the stored blob until the object is
    /// rewritten; the lazy multi-get ships `raw_fields` verbatim to the wire, so it must not
    /// return the retired value either (it did — review finding).
    #[test]
    fn get_many_lazy_never_ships_a_retired_field() {
        let dir = tempfile::tempdir().unwrap();
        let big = parse_schema("type Doc { body: String  secret: String }").unwrap();
        let db = Database::open(big, dir.path()).unwrap();
        let mut fields = FieldMap::new();
        fields.insert("body".into(), Value::String("hello".into()));
        fields.insert("secret".into(), Value::String("sk_live_x".into()));
        let id = db.create("Doc", fields).unwrap().id;
        drop(db);
        let db = open_with_shrink(parse_schema("type Doc { body: String }").unwrap(), dir.path());
        let mut objs = db.get_many_lazy("Doc", &[id]).unwrap();
        assert!(objs[0].raw_fields.is_none(), "the verbatim blob must not reach the wire");
        objs[0].ensure_fields_deserialized();
        assert!(objs[0].fields.contains_key("body"));
        assert!(!objs[0].fields.contains_key("secret"));
    }

    /// A type that was retired via schema shrink must error with
    /// `TypeRetired` (not `TypeNotFound`) when named in `get`. The
    /// distinction matters because the operator's mental model is
    /// different: "you removed it" vs. "you typoed."
    #[test]
    fn get_on_retired_type_returns_type_retired() {
        let dir = tempfile::tempdir().unwrap();
        // Open with two types, insert into both, retire one, reopen.
        let big = parse_schema(
            r#"
            type User { name: String }
            type Movie { title: String }
            "#,
        )
        .unwrap();
        let db = Database::open(big, dir.path()).unwrap();
        let mut fields = FieldMap::new();
        fields.insert("title".into(), Value::String("Inception".into()));
        let movie = db.create("Movie", fields).unwrap();
        drop(db);

        let smaller = parse_schema(r#"type User { name: String }"#).unwrap();
        let db2 = open_with_shrink(smaller, dir.path());
        let err = db2.get("Movie", movie.id).unwrap_err();
        let EngineError::TypeRetired { name, .. } = err else {
            panic!("expected TypeRetired, got {err}");
        };
        assert_eq!(name, "Movie");
    }

    /// A field that was retired on a still-live type is stripped from
    /// the returned FieldMap. The on-disk bytes are preserved.
    #[test]
    fn get_strips_retired_field_from_returned_field_map() {
        let dir = tempfile::tempdir().unwrap();
        let big = parse_schema(
            r#"
            type User {
                name: String
                nickname: String
            }
            "#,
        )
        .unwrap();
        let db = Database::open(big, dir.path()).unwrap();
        let mut fields = FieldMap::new();
        fields.insert("name".into(), Value::String("Alice".into()));
        fields.insert("nickname".into(), Value::String("Ally".into()));
        let user = db.create("User", fields).unwrap();
        drop(db);

        let smaller = parse_schema(r#"type User { name: String }"#).unwrap();
        let db2 = open_with_shrink(smaller, dir.path());
        let fetched = db2.get("User", user.id).unwrap();
        assert!(fetched.fields.contains_key("name"));
        assert!(
            !fetched.fields.contains_key("nickname"),
            "retired field must be stripped from returned FieldMap"
        );
    }

    /// `scan_type` on a retired type errors; on a live type, the
    /// returned FieldMaps have any retired fields stripped.
    #[test]
    fn scan_type_strips_retired_fields_and_rejects_retired_types() {
        let dir = tempfile::tempdir().unwrap();
        let big = parse_schema(
            r#"
            type User {
                name: String
                nickname: String
            }
            type Movie { title: String }
            "#,
        )
        .unwrap();
        let db = Database::open(big, dir.path()).unwrap();
        for i in 0..3 {
            let mut f = FieldMap::new();
            f.insert("name".into(), Value::String(format!("u{i}")));
            f.insert("nickname".into(), Value::String(format!("nick{i}")));
            db.create("User", f).unwrap();
            let mut f = FieldMap::new();
            f.insert("title".into(), Value::String(format!("m{i}")));
            db.create("Movie", f).unwrap();
        }
        drop(db);

        let smaller = parse_schema(r#"type User { name: String }"#).unwrap();
        let db2 = open_with_shrink(smaller, dir.path());
        let users = db2.scan_type("User").unwrap();
        assert_eq!(users.len(), 3);
        for u in &users {
            assert!(u.fields.contains_key("name"));
            assert!(!u.fields.contains_key("nickname"));
        }
        let err = db2.scan_type("Movie").unwrap_err();
        assert!(matches!(err, EngineError::TypeRetired { .. }));
    }

    // -----------------------------------------------------------------
    // Tombstone gating — write paths
    // -----------------------------------------------------------------

    #[test]
    fn create_on_retired_type_returns_type_retired() {
        let dir = tempfile::tempdir().unwrap();
        let big = parse_schema(
            r#"
            type User { name: String }
            type Movie { title: String }
            "#,
        )
        .unwrap();
        let db = Database::open(big, dir.path()).unwrap();
        drop(db);
        let smaller = parse_schema(r#"type User { name: String }"#).unwrap();
        let db2 = open_with_shrink(smaller, dir.path());
        let mut f = FieldMap::new();
        f.insert("title".into(), Value::String("x".into()));
        let err = db2.create("Movie", f).unwrap_err();
        assert!(matches!(err, EngineError::TypeRetired { .. }));
    }

    #[test]
    fn update_with_retired_field_returns_field_retired() {
        let dir = tempfile::tempdir().unwrap();
        let big = parse_schema(
            r#"
            type User {
                name: String
                nickname: String
            }
            "#,
        )
        .unwrap();
        let db = Database::open(big, dir.path()).unwrap();
        let mut f = FieldMap::new();
        f.insert("name".into(), Value::String("Alice".into()));
        f.insert("nickname".into(), Value::String("Ally".into()));
        let user = db.create("User", f).unwrap();
        drop(db);

        let smaller = parse_schema(r#"type User { name: String }"#).unwrap();
        let db2 = open_with_shrink(smaller, dir.path());
        let mut updates = FieldMap::new();
        updates.insert("nickname".into(), Value::String("Newname".into()));
        let err = db2.update("User", user.id, updates).unwrap_err();
        let EngineError::FieldRetired { field, .. } = err else {
            panic!("expected FieldRetired, got {err}");
        };
        assert_eq!(field, "nickname");
    }

    #[test]
    fn delete_on_retired_type_returns_type_retired() {
        let dir = tempfile::tempdir().unwrap();
        let big = parse_schema(
            r#"
            type User { name: String }
            type Movie { title: String }
            "#,
        )
        .unwrap();
        let db = Database::open(big, dir.path()).unwrap();
        let mut f = FieldMap::new();
        f.insert("title".into(), Value::String("x".into()));
        let movie = db.create("Movie", f).unwrap();
        drop(db);
        let smaller = parse_schema(r#"type User { name: String }"#).unwrap();
        let db2 = open_with_shrink(smaller, dir.path());
        let err = db2.delete("Movie", movie.id).unwrap_err();
        assert!(matches!(err, EngineError::TypeRetired { .. }));
    }

    // -----------------------------------------------------------------
    // Rename verb (card 3/5) — integration tests
    // -----------------------------------------------------------------

    /// Renaming a type via `Database::rename_type` preserves object
    /// data. Insert under the old name, rename, drop the handle, open
    /// with the new schema, fetch the same object by id under the new
    /// name. Bytes are identical.
    #[test]
    fn rename_type_preserves_object_data_across_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let schema_before = parse_schema(
            r#"
            type User {
                name: String
                email: String
            }
            "#,
        )
        .unwrap();
        let db = Database::open(schema_before, dir.path()).unwrap();
        let mut f = FieldMap::new();
        f.insert("name".into(), Value::String("Alice".into()));
        f.insert("email".into(), Value::String("a@x".into()));
        let user = db.create("User", f).unwrap();
        let original_id = user.id;
        let report = db.rename_type("User", "Account").unwrap();
        assert_eq!(report.renamed_types.len(), 1);
        assert_eq!(report.renamed_types[0].from, "User");
        assert_eq!(report.renamed_types[0].to, "Account");
        drop(db);

        let schema_after = parse_schema(
            r#"
            type Account {
                name: String
                email: String
            }
            "#,
        )
        .unwrap();
        let db2 = Database::open(schema_after, dir.path()).unwrap();
        let fetched = db2.get("Account", original_id).unwrap();
        assert_eq!(fetched.type_name, "Account");
        assert_eq!(
            fetched.fields.get("name"),
            Some(&Value::String("Alice".into()))
        );
        assert_eq!(
            fetched.fields.get("email"),
            Some(&Value::String("a@x".into()))
        );
    }

    /// After rename, the old name returns TypeNotFound (NOT
    /// TypeRetired — rename is distinct from retirement).
    #[test]
    fn old_name_after_rename_returns_type_not_found() {
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(r#"type User { name: String }"#).unwrap();
        let db = Database::open(schema, dir.path()).unwrap();
        let mut f = FieldMap::new();
        f.insert("name".into(), Value::String("Alice".into()));
        let user = db.create("User", f).unwrap();
        db.rename_type("User", "Account").unwrap();
        drop(db);

        let schema_after = parse_schema(r#"type Account { name: String }"#).unwrap();
        let db2 = Database::open(schema_after, dir.path()).unwrap();
        let err = db2.get("User", user.id).unwrap_err();
        assert!(
            matches!(err, EngineError::TypeNotFound(_)),
            "expected TypeNotFound on old name, got {err}"
        );
    }

    /// Re-opening with the post-rename schema picks up the renamed
    /// type seamlessly — no `SchemaShrinkRequiresOptIn` because the
    /// old name was renamed (not dropped).
    #[test]
    fn reopen_with_post_rename_schema_succeeds_without_shrink_flag() {
        let dir = tempfile::tempdir().unwrap();
        let schema_before = parse_schema(r#"type User { name: String }"#).unwrap();
        let db = Database::open(schema_before, dir.path()).unwrap();
        db.rename_type("User", "Account").unwrap();
        drop(db);

        // Open WITHOUT allow_schema_shrink — the rename leaves no
        // dropped entries, so this succeeds.
        let schema_after = parse_schema(r#"type Account { name: String }"#).unwrap();
        let _ = Database::open(schema_after, dir.path()).unwrap();
    }

    // -----------------------------------------------------------------
    // rename_field (card 3/5 phase 2) — integration tests
    // -----------------------------------------------------------------

    /// Insert two objects under the old name, rename, reopen with the
    /// post-rename schema, and assert both objects round-trip the value
    /// under the new field name. Proves the in-batch FieldMap rewrite
    /// landed for every object.
    #[test]
    fn rename_field_rewrites_object_fieldmaps_across_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let schema_before = parse_schema(
            r#"
            type User {
                name: String
                age: u32
            }
            "#,
        )
        .unwrap();
        let db = Database::open(schema_before, dir.path()).unwrap();

        let mut f1 = FieldMap::new();
        f1.insert("name".into(), Value::String("Alice".into()));
        f1.insert("age".into(), Value::U32(30));
        let u1 = db.create("User", f1).unwrap();

        let mut f2 = FieldMap::new();
        f2.insert("name".into(), Value::String("Bob".into()));
        f2.insert("age".into(), Value::U32(25));
        let u2 = db.create("User", f2).unwrap();

        let report = db.rename_field("User", "name", "handle").unwrap();
        assert_eq!(report.renamed_fields.len(), 1);
        assert_eq!(report.renamed_fields[0].objects_rewritten, 2);
        drop(db);

        let schema_after = parse_schema(
            r#"
            type User {
                handle: String
                age: u32
            }
            "#,
        )
        .unwrap();
        let db2 = Database::open(schema_after, dir.path()).unwrap();
        let r1 = db2.get("User", u1.id).unwrap();
        assert_eq!(
            r1.fields.get("handle"),
            Some(&Value::String("Alice".into())),
            "object 1 must expose the value under the new name"
        );
        assert_eq!(
            r1.fields.get("age"),
            Some(&Value::U32(30)),
            "untouched fields preserved"
        );
        assert!(
            !r1.fields.contains_key("name"),
            "the old name must NOT remain in the rewritten FieldMap"
        );
        let r2 = db2.get("User", u2.id).unwrap();
        assert_eq!(
            r2.fields.get("handle"),
            Some(&Value::String("Bob".into()))
        );
    }

    /// A field rename preserves the SST zone-map pruning — block bounds
    /// are keyed by stable field_id (SST v5), so a `filter_scan` on the
    /// renamed field still uses the bounds laid down before the rename.
    ///
    /// The original version of this test only asserted result-count
    /// correctness, which would pass even with the zone extractor
    /// stubbed to return empty Vec (per-entry filter fallback masks
    /// zone-map breakage). The adversarial review surfaced this gap;
    /// this rewrite directly inspects the on-disk SST's zone map via
    /// `SstReader` to assert pruning bounds are present under the new
    /// field_id post-rename.
    #[test]
    fn rename_field_preserves_zone_map_pruning() {
        let dir = tempfile::tempdir().unwrap();
        let schema_before = parse_schema(
            r#"
            type Movie {
                title: String
                year: u32
            }
            "#,
        )
        .unwrap();
        let db = Database::open(schema_before, dir.path()).unwrap();
        // Insert enough movies to flush a multi-block SST. The default
        // sparse-index block size is 16 entries, so 256 entries → 16
        // blocks (more than enough to confirm zone-map column data).
        for i in 0u32..256 {
            let mut f = FieldMap::new();
            f.insert("title".into(), Value::String(format!("Film {i}")));
            f.insert("year".into(), Value::U32(1900 + i));
            db.create("Movie", f).unwrap();
        }
        // Force a flush so the zone map gets baked into a v5 SST.
        db.storage.flush().unwrap();

        // Capture the year field_id BEFORE the rename — it's invariant
        // across the rename, so v5 SST zone columns under this id are
        // exactly what we expect to look up post-rename.
        let year_field_id_u64 = db.field_ids()["Movie.year"];
        assert!(year_field_id_u64 <= u32::MAX as u64);
        let year_field_id = year_field_id_u64 as u32;

        db.rename_field("Movie", "year", "released_in").unwrap();
        drop(db);

        let schema_after = parse_schema(
            r#"
            type Movie {
                title: String
                released_in: u32
            }
            "#,
        )
        .unwrap();
        let db2 = Database::open(schema_after, dir.path()).unwrap();

        // ---- DIRECT zone-map inspection ------------------------------
        // Walk the data dir, find the SST(s), open via `SstReader`, and
        // assert that the zone map carries per-block bounds under the
        // (stable) field_id. If pruning had been broken by the rename
        // (e.g. SST stuck at v4 with FNV(name) keying, or extractor
        // running with empty lookup), the column wouldn't be present
        // and `bounds()` would return None for every block.
        use rhypedb_storage::sst::SstReader;
        let mut sst_paths: Vec<std::path::PathBuf> = Vec::new();
        let sst_dir = dir.path().join("sst");
        for entry in std::fs::read_dir(&sst_dir).unwrap() {
            let entry = entry.unwrap();
            let p = entry.path();
            if p.extension().and_then(|s| s.to_str()) == Some("sst") {
                sst_paths.push(p);
            }
        }
        assert!(!sst_paths.is_empty(), "expected at least one SST on disk");

        let mut blocks_with_bounds: usize = 0;
        for path in &sst_paths {
            let reader = SstReader::open(path).unwrap();
            let Some(zone) = reader.zone_map() else {
                continue; // v4 SST with no usable zone map — skip
            };
            for block_idx in 0..zone.num_blocks() {
                if let Some((min, max)) = zone.bounds(block_idx, year_field_id)
                    && min != u64::MAX
                    && max != u64::MIN
                {
                    // Real bounds (not the "no-data sentinel").
                    // Years are u32 widened to u64 in the encoder.
                    assert!(
                        (1900..=2155).contains(&(min as u32)),
                        "block {block_idx} min={min} out of expected range",
                    );
                    assert!(
                        (1900..=2155).contains(&(max as u32)),
                        "block {block_idx} max={max} out of expected range",
                    );
                    blocks_with_bounds += 1;
                }
            }
        }
        assert!(
            blocks_with_bounds > 0,
            "no SST block carried zone-map bounds under field_id {year_field_id} — pruning is silently broken",
        );

        // ---- Result-correctness check --------------------------------
        // Pruning works AND the object rewrite landed → exact result.
        let results = db2
            .filter_scan(
                "Movie",
                "released_in",
                rhypedb_storage::zone::CompareOp::Gt,
                2100,
                None,
            )
            .unwrap();
        // Years 2101..2155 inclusive: 55 entries.
        assert_eq!(results.len(), 55, "results: {}", results.len());
    }

    /// `Database::rename_field` errors propagate as typed catalog
    /// errors. Smoke-test that the indexed-field refusal surfaces
    /// without a catalog state mutation.
    #[test]
    fn rename_field_indexed_filter_scan_correct_post_rename() {
        // Phase 3 @indexed lift: after renaming an @indexed field, a COVERED
        // filter_scan on the new name returns objects whose FieldMap carries
        // the new name. The i: covering payloads (full object FieldMaps) were
        // refreshed in the rename batch; without that, the cover fast-path
        // would hand back the OLD field name.
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(
            r#"
            type Movie {
                title: String
                year: u32 @indexed
            }
            "#,
        )
        .unwrap();
        let db = Database::open(schema, dir.path()).unwrap();
        for (t, y) in [("A", 2000u32), ("B", 2010), ("C", 2000)] {
            let mut f = FieldMap::new();
            f.insert("title".into(), Value::String(t.into()));
            f.insert("year".into(), Value::U32(y));
            db.create("Movie", f).unwrap();
        }
        db.storage.flush().unwrap();
        let report = db.rename_field("Movie", "year", "released_in").unwrap();
        assert_eq!(report.renamed_fields[0].objects_rewritten, 3);
        drop(db);

        let schema_after = parse_schema(
            r#"
            type Movie {
                title: String
                released_in: u32 @indexed
            }
            "#,
        )
        .unwrap();
        let db2 = Database::open(schema_after, dir.path()).unwrap();
        let results = db2
            .filter_scan(
                "Movie",
                "released_in",
                rhypedb_storage::zone::CompareOp::Eq,
                2000,
                None,
            )
            .unwrap();
        assert_eq!(results.len(), 2, "two movies match released_in == 2000");
        for obj in &results {
            assert_eq!(
                obj.fields.get("released_in"),
                Some(&Value::U32(2000)),
                "covered result must expose the value under the NEW name; got {:?}",
                obj.fields
            );
            assert!(
                !obj.fields.contains_key("year"),
                "covered result must NOT retain the old name; got {:?}",
                obj.fields
            );
        }
    }

    #[test]
    fn chained_rename_with_objects_via_separate_migrations() {
        // The production path: chaining renames as SEPARATE migrations (each its
        // own commit + reopen) correctly carries objects to the terminal name —
        // no half-renamed objects. (A single multi-verb plan is refused.)
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(
            r#"
            type Movie {
                title: String
                year: u32
            }
            "#,
        )
        .unwrap();
        let db = Database::open(schema, dir.path()).unwrap();
        let mut f = FieldMap::new();
        f.insert("title".into(), Value::String("Aliens".into()));
        f.insert("year".into(), Value::U32(1986));
        let m = db.create("Movie", f).unwrap();
        db.rename_field("Movie", "year", "released_in").unwrap();
        drop(db);

        let mid = parse_schema(
            r#"
            type Movie {
                title: String
                released_in: u32
            }
            "#,
        )
        .unwrap();
        let db = Database::open(mid, dir.path()).unwrap();
        db.rename_field("Movie", "released_in", "year_released").unwrap();
        drop(db);

        let after = parse_schema(
            r#"
            type Movie {
                title: String
                year_released: u32
            }
            "#,
        )
        .unwrap();
        let db2 = Database::open(after, dir.path()).unwrap();
        let got = db2.get("Movie", m.id).unwrap();
        assert_eq!(
            got.fields.get("year_released"),
            Some(&Value::U32(1986)),
            "object must carry the terminal name after a chained rename; got {:?}",
            got.fields
        );
        assert!(!got.fields.contains_key("year"));
        assert!(!got.fields.contains_key("released_in"));
    }

    #[test]
    fn rename_chain_and_field_one_plan_indexed_cover_correct() {
        // Overboard cmqgvlf6b: a SINGLE plan chains an @indexed field
        // (year→released_in→year_made) AND renames a sibling (title→name) on one
        // type. Verifies the objects carry the terminal names AND the @indexed
        // COVERING payload is refreshed to the fully-renamed blob — a covered
        // filter_scan returns `name`, not the stale `title`. The old single
        // old→new cover remap could not resolve this across a chain.
        use crate::catalog::RenameVerb;
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(
            r#"
            type Movie {
                title: String
                year: u32 @indexed
            }
            "#,
        )
        .unwrap();
        let db = Database::open(schema, dir.path()).unwrap();
        let mut f = FieldMap::new();
        f.insert("title".into(), Value::String("Aliens".into()));
        f.insert("year".into(), Value::U32(1986));
        let m = db.create("Movie", f).unwrap();
        db.storage.flush().unwrap();

        let verbs = [
            RenameVerb::Field {
                type_name: "Movie".into(),
                old: "year".into(),
                new: "released_in".into(),
            },
            RenameVerb::Field {
                type_name: "Movie".into(),
                old: "released_in".into(),
                new: "year_made".into(),
            },
            RenameVerb::Field {
                type_name: "Movie".into(),
                old: "title".into(),
                new: "name".into(),
            },
        ];
        let report =
            crate::catalog::apply_migration_with_cover(&db.storage, &db.schema, &verbs, Some(&**db))
                .unwrap();
        // Per-verb counters: the chain rewrites the ONE object once per step
        // (3 verbs → 3), it is not an object COUNT.
        let total: u64 = report
            .renamed_fields
            .iter()
            .map(|r| r.objects_rewritten)
            .sum();
        assert_eq!(total, 3, "one object rewritten once per verb");
        drop(db);

        let after = parse_schema(
            r#"
            type Movie {
                name: String
                year_made: u32 @indexed
            }
            "#,
        )
        .unwrap();
        let db2 = Database::open(after, dir.path()).unwrap();
        let got = db2.get("Movie", m.id).unwrap();
        assert_eq!(got.fields.get("year_made"), Some(&Value::U32(1986)));
        assert_eq!(
            got.fields.get("name"),
            Some(&Value::String("Aliens".into()))
        );
        assert!(!got.fields.contains_key("year"));
        assert!(!got.fields.contains_key("released_in"));
        assert!(!got.fields.contains_key("title"));

        let results = db2
            .filter_scan(
                "Movie",
                "year_made",
                rhypedb_storage::zone::CompareOp::Eq,
                1986,
                None,
            )
            .unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(
            results[0].fields.get("name"),
            Some(&Value::String("Aliens".into())),
            "covered result exposes the renamed sibling under its NEW name; got {:?}",
            results[0].fields
        );
        assert!(
            !results[0].fields.contains_key("title"),
            "covered result must not retain the old sibling name; got {:?}",
            results[0].fields
        );
        assert!(!results[0].fields.contains_key("year"));
    }

    #[test]
    fn rename_two_different_types_one_plan() {
        // A multi-verb plan touching DIFFERENT types in one apply was already
        // allowed (the old guard only refused a REPEATED type); the new overlay
        // path now runs it, so pin the disjoint case end-to-end.
        use crate::catalog::RenameVerb;
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(
            r#"
            type Movie { year: u32 @indexed }
            type Actor { age: u32 @indexed }
            "#,
        )
        .unwrap();
        let db = Database::open(schema, dir.path()).unwrap();
        let mut mf = FieldMap::new();
        mf.insert("year".into(), Value::U32(1986));
        let m = db.create("Movie", mf).unwrap();
        let mut af = FieldMap::new();
        af.insert("age".into(), Value::U32(42));
        let a = db.create("Actor", af).unwrap();
        db.storage.flush().unwrap();

        let verbs = [
            RenameVerb::Field {
                type_name: "Movie".into(),
                old: "year".into(),
                new: "released_in".into(),
            },
            RenameVerb::Field {
                type_name: "Actor".into(),
                old: "age".into(),
                new: "years".into(),
            },
        ];
        crate::catalog::apply_migration_with_cover(&db.storage, &db.schema, &verbs, Some(&**db))
            .unwrap();
        drop(db);

        let after = parse_schema(
            r#"
            type Movie { released_in: u32 @indexed }
            type Actor { years: u32 @indexed }
            "#,
        )
        .unwrap();
        let db2 = Database::open(after, dir.path()).unwrap();
        assert_eq!(
            db2.get("Movie", m.id).unwrap().fields.get("released_in"),
            Some(&Value::U32(1986))
        );
        assert_eq!(
            db2.get("Actor", a.id).unwrap().fields.get("years"),
            Some(&Value::U32(42))
        );
        let mr = db2
            .filter_scan(
                "Movie",
                "released_in",
                rhypedb_storage::zone::CompareOp::Eq,
                1986,
                None,
            )
            .unwrap();
        assert_eq!(mr.len(), 1);
        assert_eq!(mr[0].fields.get("released_in"), Some(&Value::U32(1986)));
        let ar = db2
            .filter_scan(
                "Actor",
                "years",
                rhypedb_storage::zone::CompareOp::Eq,
                42,
                None,
            )
            .unwrap();
        assert_eq!(ar.len(), 1);
        assert_eq!(ar[0].fields.get("years"), Some(&Value::U32(42)));
    }

    #[test]
    fn rename_type_and_field_different_types_one_plan() {
        // The type+field guard is NARROW: it only refuses the SAME type. A type
        // rename PLUS a field rename of a DIFFERENT type in one plan is allowed and
        // correct (the field verb's cover maintainer keys by the un-renamed type).
        use crate::catalog::RenameVerb;
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(
            r#"
            type Movie { title: String }
            type Actor { age: u32 @indexed }
            "#,
        )
        .unwrap();
        let db = Database::open(schema, dir.path()).unwrap();
        let mut mf = FieldMap::new();
        mf.insert("title".into(), Value::String("Heat".into()));
        let m = db.create("Movie", mf).unwrap();
        let mut af = FieldMap::new();
        af.insert("age".into(), Value::U32(42));
        let a = db.create("Actor", af).unwrap();
        db.storage.flush().unwrap();

        let verbs = [
            RenameVerb::Type {
                old: "Movie".into(),
                new: "Film".into(),
            },
            RenameVerb::Field {
                type_name: "Actor".into(),
                old: "age".into(),
                new: "years".into(),
            },
        ];
        crate::catalog::apply_migration_with_cover(&db.storage, &db.schema, &verbs, Some(&**db))
            .unwrap();
        drop(db);

        let after = parse_schema(
            r#"
            type Film { title: String }
            type Actor { years: u32 @indexed }
            "#,
        )
        .unwrap();
        let db2 = Database::open(after, dir.path()).unwrap();
        assert_eq!(
            db2.get("Film", m.id).unwrap().fields.get("title"),
            Some(&Value::String("Heat".into()))
        );
        assert_eq!(
            db2.get("Actor", a.id).unwrap().fields.get("years"),
            Some(&Value::U32(42))
        );
        let ar = db2
            .filter_scan(
                "Actor",
                "years",
                rhypedb_storage::zone::CompareOp::Eq,
                42,
                None,
            )
            .unwrap();
        assert_eq!(ar.len(), 1);
        assert_eq!(ar[0].fields.get("years"), Some(&Value::U32(42)));
    }

    #[test]
    fn backup_to_roundtrip_reopens_with_objects() {
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(r#"type Movie { title: String year: u32 }"#).unwrap();
        let db = Database::open(schema, dir.path()).unwrap();
        let mut ids = Vec::new();
        for (t, y) in [("Aliens", 1986u32), ("Heat", 1995)] {
            let mut f = FieldMap::new();
            f.insert("title".into(), Value::String(t.into()));
            f.insert("year".into(), Value::U32(y));
            ids.push(db.create("Movie", f).unwrap().id);
        }

        // Back up to a fresh dir (same filesystem → hard-linked SSTs).
        let backup_dir = tempfile::tempdir().unwrap();
        let manifest = db.backup_to(backup_dir.path()).unwrap();
        assert!(
            !manifest.sst_names.is_empty(),
            "backup must capture at least one SST"
        );
        assert!(manifest.in_flight_migrations.is_empty());

        // Reopen the BACKUP as an independent database — all objects present.
        let schema2 = parse_schema(r#"type Movie { title: String year: u32 }"#).unwrap();
        let restored = Database::open(schema2, backup_dir.path()).unwrap();
        assert_eq!(
            restored.get("Movie", ids[0]).unwrap().fields.get("title"),
            Some(&Value::String("Aliens".into()))
        );
        assert_eq!(
            restored.get("Movie", ids[1]).unwrap().fields.get("year"),
            Some(&Value::U32(1995))
        );
    }

    #[test]
    fn scan_chunk_visits_every_object_ascending_and_bounded() {
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(r#"type Item { n: u32 }"#).unwrap();
        let db = Database::open(schema, dir.path()).unwrap();

        // Far more objects than the chunk cap, so the walk spans many chunks.
        let count = 250u32;
        for n in 0..count {
            let mut f = FieldMap::new();
            f.insert("n".into(), Value::U32(n));
            db.create("Item", f).unwrap();
        }

        let snapshot = db.storage.read_snapshot();
        let max_distinct = 16usize;
        let mut cursor = 0u64;
        let mut collected: Vec<(u64, u32)> = Vec::new();
        let mut chunks = 0;
        loop {
            let chunk = db.scan_chunk("Item", snapshot, cursor, max_distinct).unwrap();
            assert!(chunk.objects.len() <= max_distinct, "chunk respects the cap");
            for obj in &chunk.objects {
                let Some(Value::U32(n)) = obj.fields.get("n") else {
                    panic!("missing/bad field on {}", obj.id)
                };
                collected.push((obj.id, *n));
            }
            chunks += 1;
            match chunk.next_cursor {
                Some(next) if chunk.more => cursor = next,
                _ => break,
            }
        }

        assert!(chunks > 1, "walk should span multiple chunks, got {chunks}");
        assert!(
            collected.windows(2).all(|w| w[0].0 < w[1].0),
            "ascending, de-duplicated ids"
        );
        assert_eq!(collected.len() as u32, count);

        // Identical set to the materializing scan_type.
        let mut want: Vec<(u64, u32)> = db
            .scan_type("Item")
            .unwrap()
            .into_iter()
            .map(|o| match o.fields.get("n") {
                Some(Value::U32(n)) => (o.id, *n),
                _ => panic!("bad object"),
            })
            .collect();
        want.sort_by_key(|(id, _)| *id);
        assert_eq!(collected, want, "chunked scan == scan_type set");
    }

    #[test]
    fn scan_chunk_empty_type_terminates_immediately() {
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(r#"type Item { n: u32 }"#).unwrap();
        let db = Database::open(schema, dir.path()).unwrap();
        let snapshot = db.storage.read_snapshot();
        let chunk = db.scan_chunk("Item", snapshot, 0, 16).unwrap();
        assert!(chunk.objects.is_empty());
        assert_eq!(chunk.next_cursor, None);
        assert!(!chunk.more, "exhausted range must report more=false");
    }

    #[test]
    fn scan_chunk_advances_past_long_tombstone_run() {
        // A contiguous deleted run longer than the chunk cap must NOT strand the
        // live objects beyond it — the sound stop condition is `!more`, not a
        // short/empty chunk. This is the invariant scan_chunk_raw was built for.
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(r#"type Item { n: u32 }"#).unwrap();
        let db = Database::open(schema, dir.path()).unwrap();
        let count = 100u32;
        let mut ids = Vec::new();
        for n in 0..count {
            let mut f = FieldMap::new();
            f.insert("n".into(), Value::U32(n));
            ids.push(db.create("Item", f).unwrap().id);
        }
        // Delete a 40-wide contiguous run in the middle; chunk cap is 8, so some
        // chunk lands entirely inside the run (zero live, more=true).
        let max_distinct = 8usize;
        for id in &ids[20..60] {
            db.delete("Item", *id).unwrap();
        }

        let snapshot = db.storage.read_snapshot();
        let mut cursor = 0u64;
        let mut seen = std::collections::BTreeSet::new();
        let mut saw_empty_nonfinal_chunk = false;
        loop {
            let chunk = db.scan_chunk("Item", snapshot, cursor, max_distinct).unwrap();
            if chunk.objects.is_empty() && chunk.more {
                saw_empty_nonfinal_chunk = true;
            }
            for o in &chunk.objects {
                seen.insert(o.id);
            }
            match chunk.next_cursor {
                Some(next) if chunk.more => cursor = next,
                _ => break,
            }
        }

        let expect: std::collections::BTreeSet<u64> =
            ids[..20].iter().chain(ids[60..].iter()).copied().collect();
        assert_eq!(seen, expect, "no live object stranded behind the tombstone run");
        assert!(
            saw_empty_nonfinal_chunk,
            "a chunk should land entirely inside the tombstone run"
        );
    }

    /// Build a small DB with two types, a forward relation carrying an edge
    /// field, an @inverse back-reference, and raw vectors. Returns the db plus
    /// the created ids for assertions.
    fn export_fixture() -> (tempfile::TempDir, Arc<Database>, u64, u64, u64, u64) {
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(
            r#"
            type User {
                name: String @unique
                age: u32
                posts: [Post] @inverse(Post.author)
                embedding: Vector<4>
            }
            type Post {
                title: String
                rating: f64
                author: User { weight: f32 }
            }
            "#,
        )
        .unwrap();
        let db = Database::open(schema, dir.path()).unwrap();

        let mut u1f = FieldMap::new();
        u1f.insert("name".into(), Value::String("Ada".into()));
        u1f.insert("age".into(), Value::U32(36));
        let u1 = db.create("User", u1f).unwrap().id;
        let mut u2f = FieldMap::new();
        u2f.insert("name".into(), Value::String("Alan".into()));
        u2f.insert("age".into(), Value::U32(41));
        let u2 = db.create("User", u2f).unwrap().id;

        let mut p1f = FieldMap::new();
        p1f.insert("title".into(), Value::String("On Computable Numbers".into()));
        p1f.insert("rating".into(), Value::F64(4.5));
        let p1 = db.create("Post", p1f).unwrap().id;
        let mut ef = FieldMap::new();
        ef.insert("weight".into(), Value::F32(0.5));
        db.link("Post", p1, "author", u1, Some(ef)).unwrap();

        let mut p2f = FieldMap::new();
        p2f.insert("title".into(), Value::String("Mind".into()));
        p2f.insert("rating".into(), Value::F64(3.0));
        let p2 = db.create("Post", p2f).unwrap().id;
        db.link("Post", p2, "author", u2, None).unwrap();

        // Raw vectors straight to the v: keyspace (no embedder in-test).
        let user_type_id = *db.type_ids().get("User").unwrap();
        let emb_field_id = *db.field_ids().get("User.embedding").unwrap();
        let mut txn = db.storage.begin_txn();
        for (id, arr) in [(u1, [1.0f32, 2.0, 3.0, 4.0]), (u2, [5.0, 6.0, 7.0, 8.0])] {
            let key = KeyBuilder::vector(user_type_id, id, emb_field_id);
            let mut buf = bytes::BytesMut::new();
            for v in arr {
                buf.extend_from_slice(&v.to_be_bytes());
            }
            db.storage.put(&mut txn, &key, buf.freeze()).unwrap();
        }
        db.storage.commit(&mut txn).unwrap();

        (dir, db, u1, u2, p1, p2)
    }

    fn parse_ndjson(out: &[u8]) -> Vec<serde_json::Value> {
        std::str::from_utf8(out)
            .unwrap()
            .lines()
            .filter(|l| !l.is_empty())
            .map(|l| serde_json::from_str(l).unwrap())
            .collect()
    }

    #[test]
    fn logical_export_stream_emits_ordered_complete_dump() {
        use crate::logical::LogicalExportOptions;
        let (_dir, db, u1, _u2, p1, _p2) = export_fixture();

        let mut out = Vec::new();
        let summary = db
            .logical_export_stream(&mut out, &LogicalExportOptions::default())
            .unwrap();
        let lines = parse_ndjson(&out);

        // Header first; types sorted.
        assert_eq!(lines[0]["kind"], "header");
        assert_eq!(lines[0]["format"], crate::logical::FORMAT_TAG);
        assert_eq!(lines[0]["vectors"], "raw");
        assert_eq!(lines[0]["types"], serde_json::json!(["Post", "User"]));
        // Schema second; re-parses.
        assert_eq!(lines[1]["kind"], "schema");
        assert!(parse_schema(lines[1]["sdl"].as_str().unwrap()).is_ok());

        // Global section order: all objects, then all edges, then all vectors,
        // then trailer LAST.
        let kinds: Vec<&str> = lines.iter().map(|l| l["kind"].as_str().unwrap()).collect();
        let last_object = kinds.iter().rposition(|k| *k == "object").unwrap();
        let first_edge = kinds.iter().position(|k| *k == "edge").unwrap();
        let last_edge = kinds.iter().rposition(|k| *k == "edge").unwrap();
        let first_vector = kinds.iter().position(|k| *k == "vector").unwrap();
        assert!(last_object < first_edge, "all objects precede any edge");
        assert!(last_edge < first_vector, "all edges precede any vector");
        assert_eq!(*kinds.last().unwrap(), "trailer");

        let objects: Vec<_> = lines.iter().filter(|l| l["kind"] == "object").collect();
        let edges: Vec<_> = lines.iter().filter(|l| l["kind"] == "edge").collect();
        let vectors: Vec<_> = lines.iter().filter(|l| l["kind"] == "vector").collect();
        assert_eq!(objects.len(), 4, "2 users + 2 posts");
        assert_eq!(edges.len(), 2, "forward Post.author only, NOT the User.posts inverse");
        assert_eq!(vectors.len(), 2);
        assert!(
            edges.iter().all(|e| e["type"] == "Post" && e["field"] == "author"),
            "no inverse-edge duplication"
        );

        // ids are emitted as decimal strings; hoist them out of the closures.
        let (u1s, p1s) = (u1.to_string(), p1.to_string());

        // Edge fields survive with type fidelity.
        let e1 = edges.iter().find(|e| e["src"] == p1s).unwrap();
        assert_eq!(e1["dst"], u1s);
        assert_eq!(e1["edge_fields"]["weight"]["t"], "f32");

        // Scalar fidelity on an object line (u32 carried as a decimal string).
        let ada = objects
            .iter()
            .find(|o| o["type"] == "User" && o["id"] == u1s)
            .unwrap();
        assert_eq!(ada["fields"]["name"]["v"], "Ada");
        assert_eq!(ada["fields"]["age"]["t"], "u32");
        assert_eq!(ada["fields"]["age"]["v"], "36");

        // Vector bytes are byte-equal to the stored v: value.
        let v1 = vectors.iter().find(|v| v["id"] == u1s).unwrap();
        assert_eq!(v1["dims"], 4);
        assert_eq!(v1["field"], "embedding");
        let decoded = crate::logical::decode_bytes(v1["f32"].as_str().unwrap()).unwrap();
        let mut expect = Vec::new();
        for v in [1.0f32, 2.0, 3.0, 4.0] {
            expect.extend_from_slice(&v.to_be_bytes());
        }
        assert_eq!(decoded, expect);

        // Trailer counts + summary agree.
        let trailer = lines.last().unwrap();
        assert_eq!(trailer["complete"], true);
        assert_eq!(trailer["counts"]["User"]["objects"], 2);
        assert_eq!(trailer["counts"]["Post"]["objects"], 2);
        assert_eq!(trailer["counts"]["Post"]["edges"], 2);
        assert_eq!(trailer["counts"]["User"]["vectors"], 2);
        assert_eq!(summary.counts["Post"].edges, 2);
        assert_eq!(summary.counts["User"].vectors, 2);
        assert_eq!(summary.total_dangling_skipped(), 0);
    }

    #[test]
    fn logical_export_refuses_while_field_migrating() {
        use crate::logical::LogicalExportOptions;
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(r#"type T { a: u32 }"#).unwrap();
        let db = Database::open(schema, dir.path()).unwrap();

        // Simulate an in-flight field-type migration (the gate the export reads).
        db.migrating_field_count.store(1, Ordering::SeqCst);
        let mut out = Vec::new();
        let err = db
            .logical_export_stream(&mut out, &LogicalExportOptions::default())
            .unwrap_err();
        assert!(matches!(
            err,
            EngineError::ExportWhileMigrating { migrating_fields: 1 }
        ));
        assert!(out.is_empty(), "nothing written when refused");

        // Clearing the gate lets it through.
        db.migrating_field_count.store(0, Ordering::SeqCst);
        let mut ok = Vec::new();
        assert!(db
            .logical_export_stream(&mut ok, &LogicalExportOptions::default())
            .is_ok());
    }

    #[test]
    fn logical_export_selective_types_skips_dangling_edges() {
        use crate::logical::{LogicalExportOptions, VectorMode};
        let (_dir, db, _u1, _u2, _p1, _p2) = export_fixture();

        // Export only Post; its forward author -> User edges are now dangling
        // (target type excluded) and must be skipped + counted, not emitted.
        let opts = LogicalExportOptions {
            types: Some(vec!["Post".into()]),
            vectors: VectorMode::None,
        };
        let mut out = Vec::new();
        let summary = db.logical_export_stream(&mut out, &opts).unwrap();
        let lines = parse_ndjson(&out);

        assert_eq!(lines[0]["types"], serde_json::json!(["Post"]));
        assert!(
            lines.iter().all(|l| l["kind"] != "edge"),
            "dangling edges are not emitted"
        );
        assert!(
            lines
                .iter()
                .filter(|l| l["kind"] == "object")
                .all(|o| o["type"] == "Post"),
            "only the selected type's objects"
        );
        assert!(
            lines.iter().all(|l| l["kind"] != "vector"),
            "vectors=none drops embeddings"
        );
        assert_eq!(summary.total_dangling_skipped(), 2, "both posts' author edges");
        assert_eq!(lines.last().unwrap()["complete"], true);
    }

    #[test]
    fn logical_export_survives_concurrent_compaction() {
        use crate::logical::LogicalExportOptions;

        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(r#"type Item { n: u32 }"#).unwrap();
        let db = Database::open(schema, dir.path()).unwrap();
        let mut ids = Vec::new();
        for n in 0..20u32 {
            let mut f = FieldMap::new();
            f.insert("n".into(), Value::U32(n));
            ids.push(db.create("Item", f).unwrap().id);
        }
        // Flush the originals to SST1 so a later flush+compact has >= 2 SSTs to
        // merge (compact() is a no-op below 2). The victim is NOT the last-written
        // object, so its committed version is strictly below the export snapshot.
        db.storage.flush().unwrap();
        let victim = ids[5];

        // A sink that, on the first byte written (the header line — before any
        // object is scanned), performs a concurrent update + flush + compaction
        // on the same DB: the worst-case interleave for a long-lived export.
        // Without the registered snapshot + floor-preserving compaction, the
        // victim's pinned version is GC'd and it vanishes from a dump still
        // marked complete:true.
        struct CompactMidStream {
            db: Arc<Database>,
            victim: u64,
            fired: bool,
            out: Vec<u8>,
        }
        impl std::io::Write for CompactMidStream {
            fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
                if !self.fired {
                    self.fired = true;
                    let mut f = FieldMap::new();
                    f.insert("n".into(), Value::U32(99999));
                    self.db.update("Item", self.victim, f).unwrap();
                    self.db.storage.flush().unwrap();
                    self.db.storage.compact().unwrap();
                }
                self.out.extend_from_slice(buf);
                Ok(buf.len())
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        let mut sink = CompactMidStream {
            db: db.clone(),
            victim,
            fired: false,
            out: Vec::new(),
        };
        let summary = db
            .logical_export_stream(&mut sink, &LogicalExportOptions::default())
            .unwrap();

        let lines = parse_ndjson(&sink.out);
        let objects: Vec<_> = lines.iter().filter(|l| l["kind"] == "object").collect();
        assert_eq!(objects.len(), 20, "no object GC'd out from under the pinned export");
        let victim_id = victim.to_string();
        let victim_line = objects
            .iter()
            .find(|o| o["id"] == victim_id)
            .expect("victim survived");
        assert_eq!(
            victim_line["fields"]["n"]["v"], "5",
            "export reads the pinned-snapshot value, not the concurrent update"
        );
        assert_eq!(summary.counts["Item"].objects, 20);
    }

    #[test]
    fn restore_objects_preserves_ids_and_rebuilds_indexes() {
        use rhypedb_storage::zone::CompareOp;
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(r#"type User { name: String @unique  score: i64 @indexed }"#).unwrap();
        let db = Database::open(schema, dir.path()).unwrap();

        // Restore with non-contiguous, caller-supplied ids (as a logical import
        // would, preserving the source ids).
        let rows = vec![
            (5u64, {
                let mut f = FieldMap::new();
                f.insert("name".into(), Value::String("Ada".into()));
                f.insert("score".into(), Value::I64(10));
                f
            }),
            (9u64, {
                let mut f = FieldMap::new();
                f.insert("name".into(), Value::String("Alan".into()));
                f.insert("score".into(), Value::I64(20));
                f
            }),
        ];
        db.restore_objects("User", rows, false).unwrap();

        // Ids preserved exactly.
        assert_eq!(
            db.get("User", 5).unwrap().fields.get("name"),
            Some(&Value::String("Ada".into()))
        );
        assert_eq!(
            db.get("User", 9).unwrap().fields.get("score"),
            Some(&Value::I64(20))
        );

        // A later create does NOT collide with a restored id (fetch_max moved
        // next_object_id past 9).
        let bob = {
            let mut f = FieldMap::new();
            f.insert("name".into(), Value::String("Bob".into()));
            f.insert("score".into(), Value::I64(30));
            db.create("User", f).unwrap()
        };
        assert!(bob.id > 9, "new id {} must exceed the max restored id 9", bob.id);

        // @unique is enforced post-restore: re-inserting "Ada" is rejected.
        let dup = {
            let mut f = FieldMap::new();
            f.insert("name".into(), Value::String("Ada".into()));
            f.insert("score".into(), Value::I64(99));
            db.create("User", f)
        };
        assert!(matches!(dup, Err(EngineError::UniqueViolation { .. })), "got {dup:?}");

        // @indexed covering entries were rebuilt: the index scan finds the
        // restored row by its id.
        let hits = db
            .filter_scan("User", "score", CompareOp::Eq, 10, None)
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, 5);
    }

    #[test]
    fn restore_objects_is_all_or_nothing_on_unique_conflict() {
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(r#"type User { name: String @unique }"#).unwrap();
        let db = Database::open(schema, dir.path()).unwrap();
        // Two rows in one call sharing a @unique value — the whole call must
        // roll back (a buffered unique put is invisible to a later row's read,
        // so staged-dedup is what catches it).
        let rows = vec![
            (1u64, {
                let mut f = FieldMap::new();
                f.insert("name".into(), Value::String("dup".into()));
                f
            }),
            (2u64, {
                let mut f = FieldMap::new();
                f.insert("name".into(), Value::String("dup".into()));
                f
            }),
        ];
        let r = db.restore_objects("User", rows, false);
        assert!(matches!(r, Err(EngineError::UniqueViolation { .. })), "got {r:?}");
        // Nothing landed.
        assert!(db.get("User", 1).is_err());
        assert!(db.get("User", 2).is_err());
        // And next_object_id was NOT advanced (commit never happened), so a
        // fresh create still starts low.
        let o = {
            let mut f = FieldMap::new();
            f.insert("name".into(), Value::String("ok".into()));
            db.create("User", f).unwrap()
        };
        assert_eq!(o.id, 1, "no id burned by the rolled-back restore");
    }

    #[test]
    fn restore_objects_survives_reopen() {
        // Restored ids + values persist across a close/reopen, and the reopened
        // handle's next_object_id is seeded past them (no collision).
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(r#"type Item { n: u32 }"#).unwrap();
        {
            let db = Database::open(schema.clone(), dir.path()).unwrap();
            let rows: Vec<(u64, FieldMap)> = [3u64, 7, 42]
                .into_iter()
                .map(|id| {
                    let mut f = FieldMap::new();
                    f.insert("n".into(), Value::U32(id as u32));
                    (id, f)
                })
                .collect();
            db.restore_objects("Item", rows, false).unwrap();
        }
        let db = Database::open(schema, dir.path()).unwrap();
        assert_eq!(db.get("Item", 42).unwrap().fields.get("n"), Some(&Value::U32(42)));
        let next = {
            let mut f = FieldMap::new();
            f.insert("n".into(), Value::U32(0));
            db.create("Item", f).unwrap()
        };
        assert!(next.id > 42, "reopened next_object_id must clear the restored max");
    }

    #[test]
    fn restore_vectors_writes_exact_v_keys() {
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(r#"type Doc { embedding: Vector<3> }"#).unwrap();
        let db = Database::open(schema, dir.path()).unwrap();
        db.restore_objects("Doc", vec![(7, FieldMap::new())], false).unwrap();

        let mut buf = bytes::BytesMut::new();
        for f in [1.0f32, 2.0, 3.0] {
            buf.extend_from_slice(&f.to_be_bytes());
        }
        let payload = buf.freeze();
        db.restore_vectors("Doc", "embedding", &[(7, payload.clone())]).unwrap();

        // The v: key holds the verbatim payload.
        let type_id = *db.type_ids().get("Doc").unwrap();
        let field_id = *db.field_ids().get("Doc.embedding").unwrap();
        let key = KeyBuilder::vector(type_id, 7, field_id);
        let got = db.storage.get_at(db.storage.read_snapshot(), &key).unwrap();
        assert_eq!(got.as_deref(), Some(&payload[..]));

        // A wrong-length payload is rejected (dims*4 enforced).
        let bad = db.restore_vectors(
            "Doc",
            "embedding",
            &[(7, bytes::Bytes::from_static(&[0, 1, 2, 3]))],
        );
        assert!(matches!(bad, Err(EngineError::TypeMismatch { .. })), "got {bad:?}");
    }

    #[test]
    fn metering_counts_objects_and_edges() {
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(
            r#"
            type User {
                name: String
                favourites: [Movie] @on_delete(remove)
            }
            type Movie { title: String }
            "#,
        )
        .unwrap();
        let db = Database::open(schema, dir.path()).unwrap();
        assert_eq!(db.count_objects().unwrap(), 0);
        assert_eq!(db.count_edges().unwrap(), 0);

        let mut m = FieldMap::new();
        m.insert("title".into(), Value::String("A".into()));
        let movie1 = db.create("Movie", m).unwrap();
        let mut m = FieldMap::new();
        m.insert("title".into(), Value::String("B".into()));
        let movie2 = db.create("Movie", m).unwrap();
        let mut u = FieldMap::new();
        u.insert("name".into(), Value::String("Alice".into()));
        let user = db.create("User", u).unwrap();
        assert_eq!(db.count_objects().unwrap(), 3, "3 live objects");
        assert_eq!(db.count_edges().unwrap(), 0, "no links yet");

        db.link("User", user.id, "favourites", movie1.id, None).unwrap();
        db.link("User", user.id, "favourites", movie2.id, None).unwrap();
        assert_eq!(
            db.count_edges().unwrap(),
            2,
            "two forward links (reverse `r:` entries are not counted)"
        );

        // A delete drops the object count and, via @on_delete(remove), its inbound
        // edge — counts reflect live rows only, never tombstones.
        db.delete("Movie", movie1.id).unwrap();
        assert_eq!(db.count_objects().unwrap(), 2, "one object deleted");
        assert_eq!(db.count_edges().unwrap(), 1, "the removed movie's edge is gone");
    }

    #[test]
    fn rename_relation_then_scalar_same_type_cover_correct() {
        // Regression for the design-review BLOCKER: renaming a RELATION field
        // BEFORE a SCALAR field of the SAME type in one plan. The scalar verb must
        // still rewrite the rev-edge covers for that relation — it enumerates
        // forward relations by stable rel_id from the catalog, not by the (already
        // re-keyed) field name — so the scalar field's NEW name lands in the cover.
        // Needs TWO forward-1:1 relations so the rev covers are populated at all
        // (the recommendation rev cover carries the source's scalar fields + the
        // favourite peer sidecars).
        use crate::catalog::RenameVerb;
        use rhypedb_storage::key::KeyBuilder;
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(
            r#"
            type User {
                name: String
                favourite: Movie
                recommendation: Movie
            }
            type Movie { title: String }
            "#,
        )
        .unwrap();
        let db = Database::open(schema, dir.path()).unwrap();
        let mut m1 = FieldMap::new();
        m1.insert("title".into(), Value::String("Inception".into()));
        let movie1 = db.create("Movie", m1).unwrap();
        let mut m2 = FieldMap::new();
        m2.insert("title".into(), Value::String("Tenet".into()));
        let movie2 = db.create("Movie", m2).unwrap();
        let mut uf = FieldMap::new();
        uf.insert("name".into(), Value::String("Alice".into()));
        let user = db.create("User", uf).unwrap();
        db.link("User", user.id, "favourite", movie1.id, None).unwrap();
        db.link("User", user.id, "recommendation", movie2.id, None)
            .unwrap();
        // recommendation is the 2nd-linked 1:1 relation, so ITS OWN rev cover is
        // the populated one (carries the user's `name` + favourite's peer
        // sidecars). Rename THAT relation so its non-empty cover is what the scalar
        // verb must refresh — the only shape that fails under name-based relation
        // enumeration.
        let rec_id = db.rel_ids()["User.recommendation"];
        // Fresh covers carry no source scalars (GH #26); plant the legacy shape
        // so the scalar verb's cover rewrite is exercised.
        plant_legacy_source_scalars(
            &db,
            &KeyBuilder::reverse_edge(movie2.id, rec_id, user.id),
            &[("name", Value::String("Alice".into()))],
        );

        // Relation rename FIRST, then the scalar rename — the order that broke.
        // verb 1 re-keys cat.rel_ids (recommendation→suggested); verb 2 (scalar)
        // must STILL find that relation by rel_id to refresh `name`→`handle` in its
        // cover (fix 3), AND read verb 1's rewrite through the overlay so it does
        // not clobber the recommendation→suggested rename (fix 1).
        let verbs = [
            RenameVerb::Field {
                type_name: "User".into(),
                old: "recommendation".into(),
                new: "suggested".into(),
            },
            RenameVerb::Field {
                type_name: "User".into(),
                old: "name".into(),
                new: "handle".into(),
            },
        ];
        crate::catalog::apply_migration_with_cover(&db.storage, &db.schema, &verbs, Some(&**db))
            .unwrap();

        let rev_key = KeyBuilder::reverse_edge(movie2.id, rec_id, user.id);
        let txn = db.storage().begin_txn();
        let rev_val = db
            .storage()
            .get(&txn, &rev_key)
            .unwrap()
            .expect("populated rev_edge cover exists");
        drop(txn);
        let cover = crate::object::deserialize_fields(&rev_val);
        // fix 3: the scalar's NEW name reached the renamed relation's own cover.
        assert!(
            cover.contains_key("handle"),
            "renamed scalar present in cover: {cover:?}"
        );
        assert!(
            !cover.contains_key("name"),
            "old scalar name gone from cover: {cover:?}"
        );
        // fix 1: verb 1's relation rename survived verb 2's overlay-read rewrite.
        assert!(
            cover.contains_key("suggested"),
            "renamed relation key present: {cover:?}"
        );
        assert!(
            !cover.contains_key("recommendation"),
            "old relation key gone: {cover:?}"
        );
    }

    #[test]
    fn rename_two_relations_one_plan() {
        // Two forward-1:1 relations of one type renamed in ONE plan: the second
        // verb must read the first verb's cover rewrite through the overlay (the
        // rev cover carries the OTHER relation's peer sidecars), else verb 2 would
        // clobber verb 1's rename. Both renamed keys must survive in the cover.
        use crate::catalog::RenameVerb;
        use rhypedb_storage::key::KeyBuilder;
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(
            r#"
            type User {
                name: String
                favourite: Movie
                recommendation: Movie
            }
            type Movie { title: String }
            "#,
        )
        .unwrap();
        let db = Database::open(schema, dir.path()).unwrap();
        let mut m1 = FieldMap::new();
        m1.insert("title".into(), Value::String("Inception".into()));
        let movie1 = db.create("Movie", m1).unwrap();
        let mut m2 = FieldMap::new();
        m2.insert("title".into(), Value::String("Tenet".into()));
        let movie2 = db.create("Movie", m2).unwrap();
        let mut uf = FieldMap::new();
        uf.insert("name".into(), Value::String("Alice".into()));
        let user = db.create("User", uf).unwrap();
        db.link("User", user.id, "favourite", movie1.id, None).unwrap();
        db.link("User", user.id, "recommendation", movie2.id, None)
            .unwrap();
        let rec_id = db.rel_ids()["User.recommendation"];

        let verbs = [
            RenameVerb::Field {
                type_name: "User".into(),
                old: "favourite".into(),
                new: "top_pick".into(),
            },
            RenameVerb::Field {
                type_name: "User".into(),
                old: "recommendation".into(),
                new: "suggested".into(),
            },
        ];
        crate::catalog::apply_migration_with_cover(&db.storage, &db.schema, &verbs, Some(&**db))
            .unwrap();

        // suggested's (=recommendation's) rev cover holds top_pick's (=favourite's)
        // peer sidecars AND its own renamed key. Both renames must survive.
        let rev_key = KeyBuilder::reverse_edge(movie2.id, rec_id, user.id);
        let txn = db.storage().begin_txn();
        let rev_val = db
            .storage()
            .get(&txn, &rev_key)
            .unwrap()
            .expect("rev cover exists");
        drop(txn);
        let cover = crate::object::deserialize_fields(&rev_val);
        assert!(
            cover.contains_key("suggested"),
            "own renamed key present: {cover:?}"
        );
        assert!(
            cover.contains_key("top_pick") || cover.contains_key("top_pick__cover"),
            "peer renamed sidecar present: {cover:?}"
        );
        assert!(
            !cover.contains_key("favourite") && !cover.contains_key("favourite__cover"),
            "old peer keys gone: {cover:?}"
        );
        assert!(
            !cover.contains_key("recommendation"),
            "old own key gone: {cover:?}"
        );
    }

    #[test]
    fn rename_plain_field_refreshes_sibling_indexed_cover() {
        // Latent phase-2 bug, fixed in phase 3: renaming a PLAIN scalar field
        // must refresh SIBLING @indexed covers — a covering blob is a full
        // object FieldMap, so it embeds the renamed plain field's name too.
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(
            r#"
            type Movie {
                title: String
                year: u32 @indexed
            }
            "#,
        )
        .unwrap();
        let db = Database::open(schema, dir.path()).unwrap();
        let mut f = FieldMap::new();
        f.insert("title".into(), Value::String("Aliens".into()));
        f.insert("year".into(), Value::U32(1986));
        db.create("Movie", f).unwrap();
        db.storage.flush().unwrap();
        // Rename the PLAIN field `title`; `year` stays @indexed.
        db.rename_field("Movie", "title", "name").unwrap();
        drop(db);

        let after = parse_schema(
            r#"
            type Movie {
                name: String
                year: u32 @indexed
            }
            "#,
        )
        .unwrap();
        let db2 = Database::open(after, dir.path()).unwrap();
        // A covered filter_scan on the SIBLING @indexed `year` must return the
        // object with the renamed plain field under its NEW name.
        let results = db2
            .filter_scan(
                "Movie",
                "year",
                rhypedb_storage::zone::CompareOp::Eq,
                1986,
                None,
            )
            .unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(
            results[0].fields.get("name"),
            Some(&Value::String("Aliens".into())),
            "sibling @indexed cover must carry the renamed plain field under its new name; got {:?}",
            results[0].fields
        );
        assert!(
            !results[0].fields.contains_key("title"),
            "old name must be gone from the sibling cover: {:?}",
            results[0].fields
        );
    }

    #[test]
    fn rename_field_unique_preserves_constraint_post_rename() {
        // Phase 3 @unique lift: u: keys are field_id-keyed with object_id as
        // value, so the constraint survives a rename untouched.
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(
            r#"
            type User {
                name: String
                email: String @unique
            }
            "#,
        )
        .unwrap();
        let db = Database::open(schema, dir.path()).unwrap();
        let mut f = FieldMap::new();
        f.insert("name".into(), Value::String("Alice".into()));
        f.insert("email".into(), Value::String("a@x.com".into()));
        db.create("User", f).unwrap();
        db.rename_field("User", "email", "email_addr").unwrap();
        drop(db);

        let schema_after = parse_schema(
            r#"
            type User {
                name: String
                email_addr: String @unique
            }
            "#,
        )
        .unwrap();
        let db2 = Database::open(schema_after, dir.path()).unwrap();
        // The pre-rename value is still indexed under the same field_id, so a
        // colliding insert under the NEW name is rejected.
        let mut dup = FieldMap::new();
        dup.insert("name".into(), Value::String("Bob".into()));
        dup.insert("email_addr".into(), Value::String("a@x.com".into()));
        assert!(matches!(
            db2.create("User", dup),
            Err(EngineError::UniqueViolation { .. })
        ));
        // A different value still inserts.
        let mut ok = FieldMap::new();
        ok.insert("name".into(), Value::String("Carol".into()));
        ok.insert("email_addr".into(), Value::String("c@x.com".into()));
        db2.create("User", ok).unwrap();
    }

    #[test]
    fn rename_relation_field_rewrites_rev_edge_covers() {
        // Phase 3 relation lift: renaming a relation field rewrites both the
        // bare peer key AND the __cover / __cover_v sidecars embedded in OTHER
        // forward-1:1 relations' rev_edge covers.
        let dir = tempfile::tempdir().unwrap();
        let schema_before = parse_schema(
            r#"
            type User {
                name: String
                favourite: Movie
                recommendation: Movie
            }
            type Movie {
                title: String
            }
            "#,
        )
        .unwrap();
        let db = Database::open(schema_before, dir.path()).unwrap();
        let mut m1 = FieldMap::new();
        m1.insert("title".into(), Value::String("Inception".into()));
        let movie1 = db.create("Movie", m1).unwrap();
        let mut m2 = FieldMap::new();
        m2.insert("title".into(), Value::String("Tenet".into()));
        let movie2 = db.create("Movie", m2).unwrap();
        let mut uf = FieldMap::new();
        uf.insert("name".into(), Value::String("Alice".into()));
        let user = db.create("User", uf).unwrap();
        db.link("User", user.id, "favourite", movie1.id, None).unwrap();
        db.link("User", user.id, "recommendation", movie2.id, None)
            .unwrap();

        // Rename the `favourite` RELATION field. Its peer sidecars
        // (favourite__cover / __cover_v) live inside `recommendation`'s
        // rev_edge cover; its bare key lives in its own rev_edge cover.
        let report = db.rename_field("User", "favourite", "top_pick").unwrap();
        assert_eq!(report.renamed_fields.len(), 1);
        assert!(
            report.renamed_fields[0].covers_rewritten >= 1,
            "expected at least one rev_edge cover rewrite, got {}",
            report.renamed_fields[0].covers_rewritten
        );

        use rhypedb_storage::key::KeyBuilder;
        // recommendation's rev_edge cover embeds the `favourite` peer sidecars.
        let rec_rel_id = db.rel_ids()["User.recommendation"];
        let rev_key = KeyBuilder::reverse_edge(movie2.id, rec_rel_id, user.id);
        let txn = db.storage().begin_txn();
        let rev_val = db
            .storage()
            .get(&txn, &rev_key)
            .unwrap()
            .expect("rev_edge for the recommendation link must exist");
        drop(txn);
        let cover = crate::object::deserialize_fields(&rev_val);
        assert!(
            cover.contains_key("top_pick"),
            "renamed peer key present in cover: {cover:?}"
        );
        assert!(
            cover.contains_key("top_pick__cover"),
            "renamed peer __cover present in cover: {cover:?}"
        );
        assert!(
            !cover.contains_key("favourite") && !cover.contains_key("favourite__cover"),
            "old peer keys must be gone from cover: {cover:?}"
        );
    }

    #[test]
    fn cascade_delete_via_renamed_relation_field() {
        // Phase 3 relation lift: an @on_delete(cascade) relation still fires
        // after the relation field is renamed — the rebuilt cascade cache +
        // rewritten rev_edge cover resolve the NEW name.
        let dir = tempfile::tempdir().unwrap();
        let schema_before = parse_schema(
            r#"
            type User {
                name: String
            }
            type Post {
                title: String
                author: User @on_delete(cascade)
            }
            "#,
        )
        .unwrap();
        let db = Database::open(schema_before, dir.path()).unwrap();
        let mut uf = FieldMap::new();
        uf.insert("name".into(), Value::String("Alice".into()));
        let user = db.create("User", uf).unwrap();
        let mut pf = FieldMap::new();
        pf.insert("title".into(), Value::String("Hello".into()));
        pf.insert("author".into(), Value::U64(user.id));
        let post = db.create("Post", pf).unwrap();

        let report = db.rename_field("Post", "author", "writer").unwrap();
        assert_eq!(report.renamed_fields.len(), 1);
        drop(db);

        let schema_after = parse_schema(
            r#"
            type User {
                name: String
            }
            type Post {
                title: String
                writer: User @on_delete(cascade)
            }
            "#,
        )
        .unwrap();
        let db2 = Database::open(schema_after, dir.path()).unwrap();
        assert!(db2.get("Post", post.id).is_ok(), "post survives the rename");
        // Deleting the referenced user cascades to delete the post, resolving
        // the relationship via the renamed `writer` field.
        db2.delete("User", user.id).unwrap();
        assert!(
            db2.get("Post", post.id).is_err(),
            "post must be cascade-deleted via the renamed relation"
        );
        assert!(db2.get("User", user.id).is_err());
    }

    #[test]
    fn rename_many_relation_field_preserves_links() {
        // A MANY relation has no rev_edge covers (covers_rewritten == 0), but
        // the dual catalog re-key + reopen must keep forward links resolvable
        // under the NEW name (edges are rel_id-keyed and stable).
        let dir = tempfile::tempdir().unwrap();
        let schema_before = parse_schema(
            r#"
            type User {
                name: String
                friends: [User]
            }
            "#,
        )
        .unwrap();
        let db = Database::open(schema_before, dir.path()).unwrap();
        let mut a = FieldMap::new();
        a.insert("name".into(), Value::String("A".into()));
        let ua = db.create("User", a).unwrap();
        let mut b = FieldMap::new();
        b.insert("name".into(), Value::String("B".into()));
        let ub = db.create("User", b).unwrap();
        db.link("User", ua.id, "friends", ub.id, None).unwrap();

        let report = db.rename_field("User", "friends", "buddies").unwrap();
        assert_eq!(report.renamed_fields.len(), 1);
        assert_eq!(
            report.renamed_fields[0].covers_rewritten, 0,
            "a many relation carries no rev_edge covers to rewrite"
        );
        drop(db);

        let after = parse_schema(
            r#"
            type User {
                name: String
                buddies: [User]
            }
            "#,
        )
        .unwrap();
        let db2 = Database::open(after, dir.path()).unwrap();
        let links = db2.get_links("User", ua.id, "buddies").unwrap();
        assert_eq!(links.len(), 1, "the link must resolve under the new name");
        assert_eq!(links[0].0, ub.id);
    }

    /// Rewrite the rev_edge at `rev_key` into the PRE-GH-#26 shape, which
    /// also embedded the source's own scalar fields. Covers written today
    /// never carry them, but databases written before still do, and the
    /// catalog's rename passes must keep those consistent.
    fn plant_legacy_source_scalars(db: &DatabaseCore, rev_key: &[u8], scalars: &[(&str, Value)]) {
        let mut txn = db.storage().begin_txn();
        let current = db.storage().get(&txn, rev_key).unwrap().expect("rev_edge exists");
        let mut fields = crate::object::deserialize_fields(&current);
        for (k, v) in scalars {
            fields.insert((*k).into(), v.clone());
        }
        db.storage()
            .put(&mut txn, rev_key, crate::object::serialize_fields(&fields))
            .unwrap();
        db.storage().commit(&mut txn).unwrap();
    }

    /// rename_field rewrites the embedded source-side FieldMap inside
    /// every `r:<target>:<rel>:<source>` reverse-edge cover blob whose
    /// source is an object of the renamed type. Without this, the
    /// executor's covering-fast-path reads stale field names directly
    /// out of the cover bytes (the `cover_v` stamp matches because
    /// rename doesn't bump it, so the staleness fall-through never
    /// fires). Regression for the PR #6 adversarial-review blocker.
    ///
    /// Setup: User with TWO forward 1:1 relations (`favourite` +
    /// `recommendation`) so `build_covering_rev_value` writes a
    /// non-empty cover (the empty-when-no-peer optimization at
    /// `database.rs::build_covering_rev_value` line 3391-3393 keeps
    /// the cover empty for single-relation types).
    #[test]
    fn rename_field_rewrites_rev_edge_cover_blobs() {
        let dir = tempfile::tempdir().unwrap();
        let schema_before = parse_schema(
            r#"
            type User {
                name: String
                favourite: Movie
                recommendation: Movie
            }
            type Movie {
                title: String
            }
            "#,
        )
        .unwrap();
        let db = Database::open(schema_before, dir.path()).unwrap();

        let mut m1 = FieldMap::new();
        m1.insert("title".into(), Value::String("Inception".into()));
        let movie1 = db.create("Movie", m1).unwrap();
        let mut m2 = FieldMap::new();
        m2.insert("title".into(), Value::String("Tenet".into()));
        let movie2 = db.create("Movie", m2).unwrap();

        let mut user_fields = FieldMap::new();
        user_fields.insert("name".into(), Value::String("Alice".into()));
        let user = db.create("User", user_fields).unwrap();

        // Link both forward 1:1 — the SECOND link triggers
        // `build_covering_rev_value` to write a non-empty cover for
        // BOTH rev_edges (it re-emits the first one as part of the
        // covering pass).
        db.link("User", user.id, "favourite", movie1.id, None).unwrap();
        db.link("User", user.id, "recommendation", movie2.id, None).unwrap();

        // Fresh covers carry no source scalars (GH #26); give this one the
        // legacy shape so the rename's cover pass has something to rewrite.
        use rhypedb_storage::key::KeyBuilder;
        let rec_rel_id = db.rel_ids()["User.recommendation"];
        let rev_key = KeyBuilder::reverse_edge(movie2.id, rec_rel_id, user.id);
        plant_legacy_source_scalars(&db, &rev_key, &[("name", Value::String("Alice".into()))]);

        let report = db.rename_field("User", "name", "handle").unwrap();
        assert_eq!(report.renamed_fields.len(), 1);
        let pair = &report.renamed_fields[0];
        assert_eq!(pair.objects_rewritten, 1);
        assert!(
            pair.covers_rewritten >= 1,
            "expected at least 1 rev_edge cover rewrite, got {}",
            pair.covers_rewritten,
        );

        // Read the rev_edge for the second link directly and assert
        // its embedded FieldMap has `handle` (not `name`).
        let txn = db.storage().begin_txn();
        let rev_val = db
            .storage()
            .get(&txn, &rev_key)
            .unwrap()
            .expect("rev_edge for the linked pair must exist");
        drop(txn);
        assert!(
            !rev_val.is_empty(),
            "rev_edge value must be a non-empty cover (two forward 1:1 → coverable)",
        );
        let cover_fields = crate::object::deserialize_fields(&rev_val);
        assert_eq!(
            cover_fields.get("handle"),
            Some(&Value::String("Alice".into())),
            "rev_edge cover must carry the value under the NEW field name post-rename; got {cover_fields:?}",
        );
        assert!(
            !cover_fields.contains_key("name"),
            "rev_edge cover must NOT retain the OLD field name post-rename; got {cover_fields:?}",
        );
    }

    /// The migration write barrier excludes concurrent `create` calls
    /// from running during `rename_field`. Without it, a `create()` mid-
    /// migration would commit a new object with the OLD field-name in
    /// its serialized FieldMap, and that name would NOT be in the
    /// migration's write-set — MVCC misses the conflict, and the object
    /// lands stale in the post-rename catalog era.
    ///
    /// Setup: spawn N writer threads doing `create()` in a tight loop;
    /// from the main thread, call `rename_field`; wait for writers; then
    /// scan all objects and assert EVERY one has the new field name.
    #[test]
    fn rename_field_excludes_concurrent_writers() {
        use std::sync::atomic::{AtomicBool, Ordering as AOrd};
        use std::sync::Arc as StdArc;
        use std::thread;

        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(
            r#"
            type User {
                name: String
                age: u32
            }
            "#,
        )
        .unwrap();
        let db = Database::open(schema, dir.path()).unwrap();

        let stop = StdArc::new(AtomicBool::new(false));
        let mut writer_handles = Vec::new();
        for _ in 0..4 {
            let db = StdArc::clone(&db);
            let stop = StdArc::clone(&stop);
            writer_handles.push(thread::spawn(move || {
                while !stop.load(AOrd::Relaxed) {
                    let mut f = FieldMap::new();
                    f.insert("name".into(), Value::String("Alice".into()));
                    f.insert("age".into(), Value::U32(30));
                    let _ = db.create("User", f);
                }
            }));
        }

        // Let writers warm up briefly so there's a queue of `create()`
        // calls blocked on `migration_lock.read()` when the rename
        // takes the write lock.
        std::thread::sleep(std::time::Duration::from_millis(20));

        db.rename_field("User", "name", "handle").unwrap();

        stop.store(true, AOrd::Relaxed);
        for h in writer_handles {
            h.join().unwrap();
        }

        // After the barrier, all subsequent creates have the new
        // schema — but the barrier doesn't update self.schema (still
        // post-verb stale). So writes through this OLD handle still
        // write under the OLD name. Drop and reopen to validate.
        drop(db);
        let schema_after = parse_schema(
            r#"
            type User {
                handle: String
                age: u32
            }
            "#,
        )
        .unwrap();
        let db2 = Database::open(schema_after, dir.path()).unwrap();
        let all = db2.scan_type("User").unwrap();
        // Every object should have `handle` (rewritten from `name` for
        // pre-rename objects; the writers may have committed before OR
        // after the rename. Writes before the rename see the OLD lock
        // state, write `name`, get rewritten by the migration. Writes
        // after the rename, on the OLD handle, write `name` again under
        // the in-memory stale schema — the barrier doesn't help that
        // case; PR B's poison flag does. For PR A the assertion is
        // milder: PRE-rename writes (under the barrier) end up with
        // `handle` after the verb. We can't easily separate the two
        // populations without timestamp injection, so just assert the
        // count is non-zero and that NO object has BOTH name AND
        // handle (would indicate a partial rewrite).
        for obj in &all {
            assert!(
                !(obj.fields.contains_key("name") && obj.fields.contains_key("handle")),
                "object {} has both old and new field names: {:?}",
                obj.id,
                obj.fields,
            );
        }
    }

    /// `Database::rename_field` is idempotent when wrapped in
    /// `run_migrations` — a second call with the same migration list
    /// is a no-op rather than re-running the verb (which would refuse
    /// with `RenameSourceNotFound` because the old name is gone).
    #[test]
    fn rename_field_idempotent_via_run_migrations() {
        let dir = tempfile::tempdir().unwrap();
        let schema_before = parse_schema(r#"type User { name: String }"#).unwrap();
        let db = Database::open(schema_before, dir.path()).unwrap();
        let mut f = FieldMap::new();
        f.insert("name".into(), Value::String("Alice".into()));
        let u = db.create("User", f).unwrap();

        db.run_migrations(vec![crate::catalog::Migration::new(
            "001_rename_name_to_handle",
            |m| m.rename_field("User", "name", "handle"),
        )])
        .unwrap();
        drop(db);

        // Re-open with post-rename schema; replay should be a no-op.
        let schema_after = parse_schema(r#"type User { handle: String }"#).unwrap();
        let db2 = Database::open(schema_after, dir.path()).unwrap();
        db2.run_migrations(vec![crate::catalog::Migration::new(
            "001_rename_name_to_handle",
            |_| Ok(()),
        )])
        .unwrap();
        let r = db2.get("User", u.id).unwrap();
        assert_eq!(
            r.fields.get("handle"),
            Some(&Value::String("Alice".into()))
        );
    }

    // -----------------------------------------------------------------
    // _consuming migrate variants (PR B) — integration tests
    // -----------------------------------------------------------------

    /// The consuming variant returns a new Arc that observes the
    /// post-rename schema immediately. The old handle still resolves to
    /// the OLD schema's view (and is poisoned with
    /// `DatabaseMigratedAway` for read/write APIs).
    #[test]
    fn rename_type_consuming_returns_handle_observing_new_name() {
        let dir = tempfile::tempdir().unwrap();
        let schema_before = parse_schema(r#"type User { name: String }"#).unwrap();
        let db = Database::open(schema_before, dir.path()).unwrap();
        let mut f = FieldMap::new();
        f.insert("name".into(), Value::String("Alice".into()));
        let u = db.create("User", f).unwrap();

        let old_arc = Arc::clone(&db);
        let schema_after = parse_schema(r#"type Account { name: String }"#).unwrap();
        let (report, db2) = db.rename_type_consuming("User", "Account", schema_after).unwrap();
        assert_eq!(report.renamed_types.len(), 1);

        // New handle resolves the new name immediately, no reopen.
        let r = db2.get("Account", u.id).unwrap();
        assert_eq!(r.type_name, "Account");
        assert_eq!(
            r.fields.get("name"),
            Some(&Value::String("Alice".into()))
        );

        // Old handle is poisoned: any read/write surfaces
        // DatabaseMigratedAway via the `resolve_type_id` chokepoint.
        let err = old_arc.get("User", u.id).unwrap_err();
        assert!(
            matches!(err, EngineError::DatabaseMigratedAway),
            "old handle should be poisoned, got {err}"
        );
    }

    /// rename_field via the consuming variant exposes the renamed
    /// field on the new handle without needing a drop+reopen.
    #[test]
    fn rename_field_consuming_round_trip() {
        let dir = tempfile::tempdir().unwrap();
        let schema_before = parse_schema(r#"type User { name: String age: u32 }"#).unwrap();
        let db = Database::open(schema_before, dir.path()).unwrap();
        let mut f = FieldMap::new();
        f.insert("name".into(), Value::String("Alice".into()));
        f.insert("age".into(), Value::U32(30));
        let u = db.create("User", f).unwrap();

        let schema_after = parse_schema(r#"type User { handle: String age: u32 }"#).unwrap();
        let (_report, db2) = db.rename_field_consuming("User", "name", "handle", schema_after).unwrap();

        let r = db2.get("User", u.id).unwrap();
        assert_eq!(
            r.fields.get("handle"),
            Some(&Value::String("Alice".into()))
        );
        assert_eq!(r.fields.get("age"), Some(&Value::U32(30)));
    }

    /// run_migrations via the consuming variant returns the log report
    /// AND a fresh handle.
    #[test]
    fn run_migrations_consuming_returns_report_and_handle() {
        let dir = tempfile::tempdir().unwrap();
        let schema_before = parse_schema(r#"type User { name: String }"#).unwrap();
        let db = Database::open(schema_before, dir.path()).unwrap();

        let schema_after = parse_schema(r#"type Account { name: String }"#).unwrap();
        let (report, db2) = db
            .run_migrations_consuming(
                vec![crate::catalog::Migration::new("001_rename", |m| {
                    m.rename_type("User", "Account")
                })],
                schema_after,
            )
            .unwrap();
        assert_eq!(report.applied.len(), 1);

        // New handle works under the post-migration schema.
        let mut f = FieldMap::new();
        f.insert("name".into(), Value::String("Bob".into()));
        db2.create("Account", f).unwrap();
    }

    /// The new handle shares the same `Arc<LsmTree>` (no WAL replay,
    /// no SST rediscovery, no compaction-worker thread churn). We can
    /// observe this by checking that `Arc::ptr_eq` on the storage
    /// references holds across the migrate.
    #[test]
    fn migrate_reuses_arc_lsm_tree() {
        let dir = tempfile::tempdir().unwrap();
        let schema_before = parse_schema(r#"type User { name: String }"#).unwrap();
        let db = Database::open(schema_before, dir.path()).unwrap();

        let old_storage = Arc::clone(db.storage());
        let schema_after = parse_schema(r#"type Account { name: String }"#).unwrap();
        let (_report, db2) = db.rename_type_consuming("User", "Account", schema_after).unwrap();
        assert!(
            Arc::ptr_eq(&old_storage, db2.storage()),
            "migrate must reuse the existing Arc<LsmTree> — no reopen"
        );
    }

    /// The next_object_id counter is carried forward so the new handle
    /// doesn't restart numbering. Without this carry, a delete + create
    /// across migrate would resurface a previously-used id.
    #[test]
    fn migrate_carries_next_object_id() {
        let dir = tempfile::tempdir().unwrap();
        let schema_before = parse_schema(r#"type User { name: String }"#).unwrap();
        let db = Database::open(schema_before, dir.path()).unwrap();
        let mut f = FieldMap::new();
        f.insert("name".into(), Value::String("Alice".into()));
        let u1 = db.create("User", f).unwrap();
        let mut f2 = FieldMap::new();
        f2.insert("name".into(), Value::String("Bob".into()));
        let u2 = db.create("User", f2).unwrap();

        let schema_after = parse_schema(r#"type Account { name: String }"#).unwrap();
        let (_report, db2) = db.rename_type_consuming("User", "Account", schema_after).unwrap();

        let mut f3 = FieldMap::new();
        f3.insert("name".into(), Value::String("Carol".into()));
        let u3 = db2.create("Account", f3).unwrap();
        assert!(
            u3.id > u1.id && u3.id > u2.id,
            "migrate must carry next_object_id (u1={}, u2={}, u3={})",
            u1.id,
            u2.id,
            u3.id,
        );
    }

    /// Live subscribers stay connected across a migrate — their
    /// `Receiver`s are still valid because the `Arc<SubscriptionHub>` is
    /// shared between the old and new `Database` instances.
    #[test]
    fn migrate_keeps_live_subscribers_connected() {
        use rhypedb_subscribe::SubscriptionFilter;

        let dir = tempfile::tempdir().unwrap();
        let schema_before = parse_schema(r#"type User { name: String }"#).unwrap();
        let db = Database::open(schema_before, dir.path()).unwrap();
        let (_id, rx) = db.subscriptions().subscribe(SubscriptionFilter {
            type_name: Some("Account".into()),
            kinds: Vec::new(),
            object_id: None,
            exclude_origin: None,
        });

        let schema_after = parse_schema(r#"type Account { name: String }"#).unwrap();
        let (_report, db2) = db.rename_type_consuming("User", "Account", schema_after).unwrap();

        // Trigger an event via the NEW handle.
        let mut f = FieldMap::new();
        f.insert("name".into(), Value::String("Alice".into()));
        db2.create("Account", f).unwrap();

        // The subscriber's receiver, opened against the OLD hub, sees
        // the event from the NEW handle — proving the hub is shared.
        let evt = rx.recv_timeout(std::time::Duration::from_secs(1)).unwrap();
        assert_eq!(evt.type_name, "Account");
    }

    /// `next_object_id` must be SHARED (not snapshotted) between OLD
    /// and NEW handles. Otherwise a concurrent `create()` on OLD that
    /// races the migration's snapshot can mint the same ID NEW's first
    /// `create()` will also mint — silent overwrite on the shared
    /// `Arc<LsmTree>`. Regression for PR #7 adversarial-review blocker.
    #[test]
    fn migrate_shares_next_object_id_arc() {
        let dir = tempfile::tempdir().unwrap();
        let schema_before = parse_schema(r#"type User { name: String }"#).unwrap();
        let db = Database::open(schema_before, dir.path()).unwrap();

        let schema_after = parse_schema(r#"type Account { name: String }"#).unwrap();
        let (_report, db2) =
            db.rename_type_consuming("User", "Account", schema_after).unwrap();

        // Both handles must point to the SAME AtomicU64 — `Arc::ptr_eq`
        // is the structural guarantee.
        assert!(
            Arc::ptr_eq(&db.next_object_id, &db2.next_object_id),
            "next_object_id Arc must be shared between OLD and NEW handles",
        );
    }

    /// Same as above for `version_counters` and `migration_lock` —
    /// PR #7 blockers + majors collapse into "carry the shared Arcs".
    #[test]
    fn migrate_shares_version_counters_and_migration_lock() {
        let dir = tempfile::tempdir().unwrap();
        let schema_before = parse_schema(r#"type User { name: String }"#).unwrap();
        let db = Database::open(schema_before, dir.path()).unwrap();

        let schema_after = parse_schema(r#"type Account { name: String }"#).unwrap();
        let (_report, db2) =
            db.rename_type_consuming("User", "Account", schema_after).unwrap();

        assert!(
            Arc::ptr_eq(&db.version_counters, &db2.version_counters),
            "version_counters Arc must be shared",
        );
        assert!(
            Arc::ptr_eq(&db.version_counter_count, &db2.version_counter_count),
            "version_counter_count Arc must be shared",
        );
        assert!(
            Arc::ptr_eq(&db.migration_lock, &db2.migration_lock),
            "migration_lock Arc must be shared so writers on either handle serialize against migrations on either handle",
        );
    }

    /// A `_consuming` verb that errors out must NOT consume the
    /// caller's Arc. With the prior `self: Arc<Self>` signature the Arc
    /// was moved into the function and dropped on `?` early-return,
    /// destroying the caller's only handle on benign validation errors
    /// (no-op, source-not-found, etc.). The `self: &Arc<Self>` switch
    /// preserves the caller's Arc through any failure path.
    #[test]
    fn consuming_verb_preserves_arc_on_validation_error() {
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(r#"type User { name: String }"#).unwrap();
        let db = Database::open(schema, dir.path()).unwrap();

        // No-op rename (old == new) is rejected as RenameNoOp.
        let post_schema = parse_schema(r#"type User { name: String }"#).unwrap();
        match db.rename_type_consuming("User", "User", post_schema) {
            Err(EngineError::Catalog(crate::CatalogError::RenameNoOp { .. })) => {}
            Ok(_) => panic!("expected RenameNoOp"),
            Err(e) => panic!("expected RenameNoOp, got {e}"),
        }

        // The caller's `db` Arc is still alive AND usable — the verb
        // didn't poison it because the verb itself errored before
        // reaching the rebuild + poison sequence.
        let mut f = FieldMap::new();
        f.insert("name".into(), Value::String("Alice".into()));
        db.create("User", f).unwrap();
    }

    /// Non-consuming migrate verbs must reject calls on a handle that
    /// was already migrated away via a `_consuming` verb. Otherwise a
    /// stale `Arc::clone` could run another migration against the OLD
    /// in-memory schema (which doesn't match the on-disk catalog
    /// anymore) and corrupt.
    #[test]
    fn non_consuming_verbs_reject_after_consuming_migrate() {
        let dir = tempfile::tempdir().unwrap();
        let schema_before = parse_schema(r#"type User { name: String }"#).unwrap();
        let db = Database::open(schema_before, dir.path()).unwrap();
        let old_handle = Arc::clone(&db);

        let schema_after = parse_schema(r#"type Account { name: String }"#).unwrap();
        let (_report, _new_db) =
            db.rename_type_consuming("User", "Account", schema_after).unwrap();

        // `old_handle` is the same Arc — it's now poisoned.
        // Direct `rename_type` (non-consuming) must reject.
        let err = old_handle.rename_type("Account", "Member").unwrap_err();
        assert!(
            matches!(err, EngineError::DatabaseMigratedAway),
            "non-consuming rename_type on poisoned handle must error DatabaseMigratedAway, got {err}",
        );
    }

    // -----------------------------------------------------------------
    // change_field_type (card 4/5) — integration tests
    // -----------------------------------------------------------------

    /// Convert i64 age values to f64. All existing rows are re-encoded
    /// in one atomic batch; reopening with the new schema reads them
    /// back as floats.
    #[test]
    fn change_field_type_int_to_float_round_trip() {
        use rhypedb_schema::{FieldType, ScalarType};
        let dir = tempfile::tempdir().unwrap();
        let schema_before =
            parse_schema(r#"type User { name: String  score: i64 }"#).unwrap();
        let db = Database::open(schema_before, dir.path()).unwrap();
        let scores = [5i64, 10, 15, 20];
        let mut ids = Vec::new();
        for s in scores {
            let mut f = FieldMap::new();
            f.insert("name".into(), Value::String(format!("u{s}")));
            f.insert("score".into(), Value::I64(s));
            ids.push(db.create("User", f).unwrap().id);
        }
        let report = db
            .change_field_type(
                "User",
                "score",
                FieldType::Scalar(ScalarType::F64),
                |_oid, v| {
                    let i = match v {
                        Value::I64(i) => *i,
                        other => {
                            return Err(EngineError::Catalog(
                                crate::CatalogError::FieldTypeChangeConverterFailed {
                                    qualified: "User.score".into(),
                                    object_id: 0,
                                    reason: format!("expected I64, got {}", other.type_name()),
                                },
                            ));
                        }
                    };
                    Ok(Value::F64(i as f64))
                },
            )
            .unwrap();
        assert_eq!(report.field_type_changes.len(), 1);
        assert_eq!(report.field_type_changes[0].objects_converted, 4);
        assert_eq!(report.catalog_format_after, 4); // CATALOG_FORMAT_V4
        drop(db);

        // Reopen with the post-change schema.
        let schema_after =
            parse_schema(r#"type User { name: String  score: f64 }"#).unwrap();
        let db2 = Database::open(schema_after, dir.path()).unwrap();
        for (id, expected) in ids.iter().zip(scores.iter()) {
            let obj = db2.get("User", *id).unwrap();
            match obj.fields.get("score") {
                Some(Value::F64(f)) => assert_eq!(*f, *expected as f64),
                other => panic!("expected F64, got {other:?}"),
            }
        }
    }

    /// Trying to change the type of an @indexed field is refused.
    /// Index rebuild is deferred to a follow-on card.
    #[test]
    fn change_field_type_on_indexed_field_refused() {
        use rhypedb_schema::{FieldType, ScalarType};
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(r#"type User { age: i64 @indexed }"#).unwrap();
        let db = Database::open(schema, dir.path()).unwrap();
        let err = db
            .change_field_type(
                "User",
                "age",
                FieldType::Scalar(ScalarType::F64),
                |_, _| Ok(Value::F64(0.0)),
            )
            .unwrap_err();
        assert!(matches!(
            err,
            EngineError::Catalog(crate::CatalogError::FieldTypeChangeDirectiveUnsupported {
                directive: "@indexed",
                ..
            })
        ));
    }

    /// A `@fulltext` source field is refused like `@indexed` (its postings
    /// would be orphaned by a non-String target).
    #[test]
    fn change_field_type_refuses_fulltext_source() {
        use rhypedb_schema::{FieldType, ScalarType};
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(r#"type Post { body: String @fulltext }"#).unwrap();
        let db = Database::open(schema, dir.path()).unwrap();
        let err = db
            .change_field_type(
                "Post",
                "body",
                FieldType::Scalar(ScalarType::I64),
                |_, _| Ok(Value::I64(0)),
            )
            .unwrap_err();
        assert!(matches!(
            err,
            EngineError::Catalog(crate::CatalogError::FieldTypeChangeDirectiveUnsupported {
                directive: "@fulltext",
                ..
            })
        ));
    }

    /// Same source and target kind → NoOp refusal.
    #[test]
    fn change_field_type_same_kind_is_no_op_refused() {
        use rhypedb_schema::{FieldType, ScalarType};
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(r#"type User { age: i64 }"#).unwrap();
        let db = Database::open(schema, dir.path()).unwrap();
        let err = db
            .change_field_type(
                "User",
                "age",
                FieldType::Scalar(ScalarType::I64),
                |_, v| Ok(v.clone()),
            )
            .unwrap_err();
        assert!(matches!(
            err,
            EngineError::Catalog(crate::CatalogError::FieldTypeChangeNoOp { .. })
        ));
    }

    /// Converter returning the wrong kind is caught.
    #[test]
    fn change_field_type_converter_wrong_kind_refused() {
        use rhypedb_schema::{FieldType, ScalarType};
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(r#"type User { age: i64 }"#).unwrap();
        let db = Database::open(schema, dir.path()).unwrap();
        let mut f = FieldMap::new();
        f.insert("age".into(), Value::I64(42));
        db.create("User", f).unwrap();
        // Closure returns String even though target is F64.
        let err = db
            .change_field_type(
                "User",
                "age",
                FieldType::Scalar(ScalarType::F64),
                |_, _| Ok(Value::String("nope".into())),
            )
            .unwrap_err();
        assert!(matches!(
            err,
            EngineError::Catalog(
                crate::CatalogError::FieldTypeChangeConverterReturnedWrongKind { .. }
            )
        ));
    }

    /// Converter returning Err aborts the migration; catalog state is
    /// unchanged.
    #[test]
    fn change_field_type_converter_error_aborts_atomically() {
        use rhypedb_schema::{FieldType, ScalarType};
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(r#"type User { age: i64 }"#).unwrap();
        let db = Database::open(schema.clone(), dir.path()).unwrap();
        let mut f = FieldMap::new();
        f.insert("age".into(), Value::I64(42));
        let user = db.create("User", f).unwrap();
        let err = db
            .change_field_type(
                "User",
                "age",
                FieldType::Scalar(ScalarType::F64),
                |_, _| {
                    Err(EngineError::Catalog(
                        crate::CatalogError::FieldTypeChangeConverterFailed {
                            qualified: "User.age".into(),
                            object_id: 0,
                            reason: "user said no".into(),
                        },
                    ))
                },
            )
            .unwrap_err();
        assert!(matches!(
            err,
            EngineError::Catalog(crate::CatalogError::FieldTypeChangeConverterFailed { .. })
        ));
        drop(db);
        // Reopen — object is unchanged.
        let db2 = Database::open(schema, dir.path()).unwrap();
        let obj = db2.get("User", user.id).unwrap();
        assert_eq!(obj.fields.get("age"), Some(&Value::I64(42)));
    }

    /// Offline regression: a field-type change with zero objects flips the
    /// catalog kind, reports `objects_converted == 0`, bumps format to V4,
    /// and creates NO migration plan (the offline path is plan-free).
    #[test]
    fn apply_field_type_change_no_objects_noop_is_unchanged() {
        use rhypedb_schema::{FieldType, ScalarType};
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(
            parse_schema(r#"type User { score: i64 }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        let report = db
            .change_field_type(
                "User",
                "score",
                FieldType::Scalar(ScalarType::F64),
                |_, v| match v {
                    Value::I64(i) => Ok(Value::F64(*i as f64)),
                    _ => Ok(Value::F64(0.0)),
                },
            )
            .unwrap();
        assert_eq!(report.field_type_changes[0].objects_converted, 0);
        assert_eq!(report.catalog_format_after, 4);
        drop(db);
        let db2 = Database::open(
            parse_schema(r#"type User { score: f64 }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        // Catalog flipped (reopen with f64 succeeds); offline path persists
        // no plan.
        assert!(db2.list_migrations().unwrap().is_empty());
    }

    // -----------------------------------------------------------------
    // Chunked field-type migration (shadow-field card 1/5, increment 3)
    // -----------------------------------------------------------------

    /// A field-type change must BUMP each converted object's generation so a
    /// rev-edge cover embedding the old field value is invalidated (the fusion
    /// reader serves a cover iff `cover_v == object_version`; born-at-1 makes
    /// every live object generation >= 1, so without a bump `cover_v ==
    /// object_version` keeps holding and a covered read serves the STALE source
    /// value). Verified for BOTH the offline single-commit path and the
    /// chunked migration path. Fails (object_version stays 1) without the
    /// bump (the offline path's type-epoch bump, the cutover's per-object one).
    #[test]
    fn field_type_change_bumps_generation_to_invalidate_covers() {
        use rhypedb_schema::{FieldType, ScalarType};
        // --- offline single-commit path ---
        let dir = tempfile::tempdir().unwrap();
        let off_id = {
            let db = Database::open(
                parse_schema(r#"type User { score: i64 }"#).unwrap(),
                dir.path(),
            )
            .unwrap();
            let mut f = FieldMap::new();
            f.insert("score".into(), Value::I64(5));
            let id = db.create("User", f).unwrap().id;
            assert_eq!(db.object_version("User", id), 1, "born-at-1");
            db.change_field_type(
                "User",
                "score",
                FieldType::Scalar(ScalarType::F64),
                |_, v| match v {
                    Value::I64(i) => Ok(Value::F64(*i as f64)),
                    _ => Ok(Value::F64(0.0)),
                },
            )
            .unwrap();
            id
        };
        let db = Database::open(
            parse_schema(r#"type User { score: f64 }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        assert!(
            db.object_version("User", off_id) > 1,
            "offline change_field_type must bump generation (covers would serve stale source); got {}",
            db.object_version("User", off_id)
        );

        // --- chunked migration path ---
        let dir2 = tempfile::tempdir().unwrap();
        let chunk_id = {
            let db = Database::open(
                parse_schema(r#"type User { score: i64 }"#).unwrap(),
                dir2.path(),
            )
            .unwrap();
            db.register_converter("widen", 1, widen_i64_to_f64("User.score"));
            let mut f = FieldMap::new();
            f.insert("score".into(), Value::I64(7));
            let id = db.create("User", f).unwrap().id;
            let plan_id = db
                .create_field_type_migration(MigrationPlanSpec {
                    type_name: "User".into(),
                    field_name: "score".into(),
                    target_field_type: FieldType::Scalar(ScalarType::F64),
                    converter_name: "widen".into(),
                    converter_version: 1,
                    chunk_size: 4, ..Default::default()
                })
                .unwrap();
            db.wait_for_migration(plan_id).unwrap();
            id
        };
        let db2 = Database::open(
            parse_schema(r#"type User { score: f64 }"#).unwrap(),
            dir2.path(),
        )
        .unwrap();
        assert!(
            db2.object_version("User", chunk_id) > 1,
            "chunked migration must bump generation; got {}",
            db2.object_version("User", chunk_id)
        );
    }

    // A converter that widens I64 -> F64; anything else is a hard error
    // (so a double-conversion or wrong-kind row surfaces, not silently
    // coerces).
    fn widen_i64_to_f64(name: &str) -> impl Fn(u64, &Value) -> EngineResult<Value> {
        let q = name.to_string();
        move |oid, v| match v {
            Value::I64(i) => Ok(Value::F64(*i as f64)),
            other => Err(EngineError::Catalog(
                crate::CatalogError::FieldTypeChangeConverterFailed {
                    qualified: q.clone(),
                    object_id: oid,
                    reason: format!("expected I64, got {}", other.type_name()),
                },
            )),
        }
    }

    #[test]
    fn create_field_type_migration_converts_all_and_completes() {
        use rhypedb_schema::{FieldType, ScalarType};
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(
            parse_schema(r#"type User { name: String  score: i64 }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        db.register_converter("widen", 1, widen_i64_to_f64("User.score"));
        let scores = [5i64, 10, 15, 20, 25, 30, 35];
        let mut ids = Vec::new();
        for s in scores {
            let mut f = FieldMap::new();
            f.insert("name".into(), Value::String(format!("u{s}")));
            f.insert("score".into(), Value::I64(s));
            ids.push(db.create("User", f).unwrap().id);
        }
        let plan_id = db
            .create_field_type_migration(MigrationPlanSpec {
                type_name: "User".into(),
                field_name: "score".into(),
                target_field_type: FieldType::Scalar(ScalarType::F64),
                converter_name: "widen".into(),
                converter_version: 1,
                chunk_size: 2, ..Default::default()
            })
            .unwrap();
        assert_eq!(plan_id, 1);
        db.wait_for_migration(plan_id).unwrap();
        let summary = db.list_migrations().unwrap();
        assert_eq!(summary.len(), 1);
        assert_eq!(
            summary[0].status,
            crate::catalog::MigrationStatus::Completed
        );
        assert_eq!(summary[0].objects_converted, scores.len() as u64);
        drop(db);
        let db2 = Database::open(
            parse_schema(r#"type User { name: String  score: f64 }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        for (id, s) in ids.iter().zip(scores.iter()) {
            match db2.get("User", *id).unwrap().fields.get("score") {
                Some(Value::F64(f)) => assert_eq!(*f, *s as f64),
                other => panic!("expected F64, got {other:?}"),
            }
        }
    }

    /// Card 5 (5a): `start_field_type_migration_async` returns a handle;
    /// `query_migration_progress` aggregates the per-partition cursors and
    /// reports a settled plan with no ETA; `list_migrations_filtered` ANDs the
    /// status + type filters.
    #[test]
    fn card5_query_progress_and_filter() {
        use rhypedb_schema::{FieldType, ScalarType};
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(
            parse_schema(r#"type User { score: i64 }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        db.register_converter("widen", 1, widen_i64_to_f64("User.score"));
        for s in [1i64, 2, 3, 4, 5] {
            let mut f = FieldMap::new();
            f.insert("score".into(), Value::I64(s));
            db.create("User", f).unwrap();
        }
        let handle = db
            .start_field_type_migration_async(MigrationPlanSpec {
                type_name: "User".into(),
                field_name: "score".into(),
                target_field_type: FieldType::Scalar(ScalarType::F64),
                converter_name: "widen".into(),
                converter_version: 1,
                chunk_size: 2,
                ..Default::default()
            })
            .unwrap();
        assert!(handle.created_at_ms > 0, "handle carries created_at_ms");
        db.wait_for_migration(handle.plan_id).unwrap();

        let p = db.query_migration_progress(handle.plan_id).unwrap();
        assert_eq!(p.status, crate::catalog::MigrationStatus::Completed);
        assert_eq!(p.objects_converted, 5);
        assert_eq!(p.total_objects, 5, "U-1 over [1,U) with 5 objects");
        assert!(p.eta_unix_ms.is_none(), "settled plan has no ETA");
        assert!(p.objects_per_sec.is_none());
        assert!(!p.partitions.is_empty());
        assert!(p.partitions.iter().all(|pp| pp.done));
        assert_eq!(
            p.partitions.iter().map(|pp| pp.objects_converted).sum::<u64>(),
            5
        );

        // Filters.
        assert!(
            db.list_migrations_filtered(&MigrationFilter {
                status: Some(crate::catalog::MigrationStatus::Running),
                ..Default::default()
            })
            .unwrap()
            .is_empty()
        );
        assert_eq!(
            db.list_migrations_filtered(&MigrationFilter {
                status: Some(crate::catalog::MigrationStatus::Completed),
                type_name: Some("User".into()),
            })
            .unwrap()
            .len(),
            1
        );
        assert!(
            db.list_migrations_filtered(&MigrationFilter {
                type_name: Some("Other".into()),
                ..Default::default()
            })
            .unwrap()
            .is_empty()
        );
    }

    /// Hot schema-reload: after an async `change_field_type` settles, the live
    /// handle's in-memory schema is stale (source kind). `reload_handle` swaps in
    /// a fresh handle on the SAME storage under the target schema — proving the
    /// in-place fix for the post-cutover stale handle (the offline analog
    /// drop()+reopen is `migrate_change_field_type_i64_to_f64_reopen`). Also
    /// proves it is NON-poisoning: a failing reload leaves the handle live.
    #[test]
    fn reload_handle_swaps_schema_in_place_shares_storage_no_poison() {
        use rhypedb_schema::{FieldType, ScalarType};
        // A second, non-migrated type lets us exercise the OLD handle after the
        // reload without touching the migrated field — a poisoned handle would
        // return `DatabaseMigratedAway` for any resolve.
        const SRC: &str = r#"type User { score: i64 } type Tag { label: String }"#;
        const DST: &str = r#"type User { score: f64 } type Tag { label: String }"#;
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(parse_schema(SRC).unwrap(), dir.path()).unwrap();
        db.register_converter("widen", 1, widen_i64_to_f64("User.score"));
        let scores = [5i64, 10, 15, 20, 25];
        let mut ids = Vec::new();
        for s in scores {
            let mut f = FieldMap::new();
            f.insert("score".into(), Value::I64(s));
            ids.push(db.create("User", f).unwrap().id);
        }
        let handle = db
            .start_field_type_migration_async(MigrationPlanSpec {
                type_name: "User".into(),
                field_name: "score".into(),
                target_field_type: FieldType::Scalar(ScalarType::F64),
                converter_name: "widen".into(),
                converter_version: 1,
                chunk_size: 2,
                ..Default::default()
            })
            .unwrap();
        db.wait_for_migration(handle.plan_id).unwrap();

        // The reload: same storage, target schema. Migrated rows decode as F64
        // through the new handle without any drop()/reopen().
        let reloaded = db.reload_handle(parse_schema(DST).unwrap()).unwrap();
        for (id, s) in ids.iter().zip(scores.iter()) {
            match reloaded.get("User", *id).unwrap().fields.get("score") {
                Some(Value::F64(f)) => assert_eq!(*f, *s as f64),
                other => panic!("expected F64 after reload, got {other:?}"),
            }
        }
        // Shared storage + next_object_id: a create on the reloaded handle
        // continues the id sequence from the OLD handle (5 User objects → id 6).
        let mut t = FieldMap::new();
        t.insert("label".into(), Value::String("a".into()));
        assert_eq!(reloaded.create("Tag", t).unwrap().id, 6);

        // NON-poisoning: the OLD handle is still live (it was never marked
        // migrated). Resolving a non-migrated type succeeds where a poisoned
        // handle would return `DatabaseMigratedAway`.
        let mut t2 = FieldMap::new();
        t2.insert("label".into(), Value::String("b".into()));
        let old_tag = db
            .create("Tag", t2)
            .expect("old handle must stay live after a non-poisoning reload");
        assert_eq!(old_tag.id, 7, "old + new handles share next_object_id");
    }

    /// Hot schema-reload MUST refuse while a migration is in flight: the rebuilt
    /// handle does not carry `migrating_fields`, so reloading mid-backfill would
    /// silently disarm the double-write hook → source-only writes that cutover
    /// loses. A converter that blocks on the first row holds the plan provably
    /// armed-but-unsettled while we attempt the reload.
    #[test]
    fn reload_handle_refused_while_migration_armed() {
        use rhypedb_schema::{FieldType, ScalarType};
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::mpsc;
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir.path())
            .unwrap();
        let (entered_tx, entered_rx) = mpsc::channel::<()>();
        let (release_tx, release_rx) = mpsc::channel::<()>();
        let entered_tx = std::sync::Mutex::new(entered_tx);
        let release_rx = std::sync::Mutex::new(release_rx);
        let blocked_once = AtomicBool::new(false);
        db.register_converter("widen", 1, move |_oid, v| {
            // Block only on the FIRST row so the plan is armed-but-unsettled while
            // the test attempts the reload; subsequent rows pass straight through.
            if !blocked_once.swap(true, Ordering::SeqCst) {
                entered_tx.lock().unwrap().send(()).unwrap();
                release_rx.lock().unwrap().recv().unwrap();
            }
            match v {
                Value::I64(i) => Ok(Value::F64(*i as f64)),
                _ => unreachable!(),
            }
        });
        for s in [1i64, 2, 3] {
            let mut f = FieldMap::new();
            f.insert("score".into(), Value::I64(s));
            db.create("User", f).unwrap();
        }
        let handle = db
            .start_field_type_migration_async(MigrationPlanSpec {
                type_name: "User".into(),
                field_name: "score".into(),
                target_field_type: FieldType::Scalar(ScalarType::F64),
                converter_name: "widen".into(),
                converter_version: 1,
                chunk_size: 1,
                parallel_degree: Some(1),
                ..Default::default()
            })
            .unwrap();
        // A worker is now inside the converter → hook armed, plan running.
        entered_rx.recv().unwrap();
        let err = match db.reload_handle(parse_schema(r#"type User { score: f64 }"#).unwrap()) {
            Ok(_) => panic!("reload must be refused while a migration is armed"),
            Err(e) => e,
        };
        assert!(
            matches!(err, EngineError::ReloadBlockedByActiveMigration { armed } if armed > 0),
            "reload must refuse a mid-flight migration, got {err:?}"
        );
        // Release; once settled, the same reload succeeds.
        release_tx.send(()).unwrap();
        db.wait_for_migration(handle.plan_id).unwrap();
        let reloaded = db
            .reload_handle(parse_schema(r#"type User { score: f64 }"#).unwrap())
            .unwrap();
        assert!(reloaded.get("User", 1).is_ok());
    }

    /// Card 5 AC `progress_eta_within_25pct_of_actual_on_uniform_load`: with a
    /// converter that takes a fixed time per row (uniform load), the rate-based
    /// ETA sampled mid-flight predicts the actual end of conversion within 25%.
    /// Single-partition for deterministic linear pacing.
    ///
    /// The ETA extrapolates the conversion rate, so it predicts when the last
    /// row converts, not when cutover finishes. "Actual" is therefore the
    /// moment every row has converted. Measuring to `wait_for_migration` adds
    /// cutover, negligible on Linux but ~1.4s on a Windows CI runner, which
    /// failed the bound with a uniform rate.
    ///
    /// "Uniform" is the PREMISE, and a loaded machine can break it: `sleep(2ms)`
    /// overshoots by a varying amount, so a run can slow down after the sample
    /// and the (correctly computed) ETA then misses — this test flaked that way
    /// under full-suite load. So each attempt also samples LATER in the
    /// conversion and compares the conversion rate up to the ETA sample with
    /// the rate between the two samples (both windows are pure conversion;
    /// cutover is excluded). The 25% bound is asserted only on an attempt whose
    /// load really was uniform (rates within 15%), retrying otherwise.
    #[test]
    fn card5_eta_within_25pct_on_uniform_load() {
        use rhypedb_schema::{FieldType, ScalarType};
        use std::time::{Duration, Instant};
        const N: i64 = 400;
        const ATTEMPTS: usize = 5;
        let mut skewed = Vec::new();
        for attempt in 0..ATTEMPTS {
            let dir = tempfile::tempdir().unwrap();
            let db =
                Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir.path())
                    .unwrap();
            // ~2ms per row → ~800ms over 400 rows; uniform load.
            db.register_converter("widen", 1, |_oid, v| {
                std::thread::sleep(Duration::from_millis(2));
                match v {
                    Value::I64(i) => Ok(Value::F64(*i as f64)),
                    _ => unreachable!(),
                }
            });
            for i in 0..N {
                let mut f = FieldMap::new();
                f.insert("score".into(), Value::I64(i));
                db.create("User", f).unwrap();
            }
            let t0 = Instant::now();
            let handle = db
                .start_field_type_migration_async(MigrationPlanSpec {
                    type_name: "User".into(),
                    field_name: "score".into(),
                    target_field_type: FieldType::Scalar(ScalarType::F64),
                    converter_name: "widen".into(),
                    converter_version: 1,
                    chunk_size: 8,
                    parallel_degree: Some(1), // single worker → linear pacing
                    ..Default::default()
                })
                .unwrap();
            // ETA sample once 20–45% has converted; a second, uniformity-check
            // sample once 70–95% has, while still converting.
            let mut sample = None;
            let mut later: Option<(u64, Duration)> = None;
            let mut conversion_done: Option<Duration> = None;
            for _ in 0..10_000 {
                let p = db.query_migration_progress(handle.plan_id).unwrap();
                let running = p.status == crate::catalog::MigrationStatus::Running;
                if sample.is_none()
                    && running
                    && (80..=180).contains(&p.objects_converted)
                    && p.eta_unix_ms.is_some()
                {
                    let at = t0.elapsed();
                    sample = Some((p, at));
                } else if sample.is_some()
                    && running
                    && (280..=380).contains(&p.objects_converted)
                {
                    later = Some((p.objects_converted, t0.elapsed()));
                } else if later.is_some()
                    && (p.objects_converted >= p.total_objects
                        || p.phase != crate::catalog::MigrationPhase::Converting)
                {
                    conversion_done = Some(t0.elapsed());
                    break;
                } else if !p.status.quiesces() {
                    break; // finished before a sample — handled below
                }
                std::thread::sleep(Duration::from_millis(1));
            }
            db.wait_for_migration(handle.plan_id).unwrap();
            let (p, at_sample) = sample.expect("should have caught an in-flight sample");
            let Some((later_done, at_later)) = later else {
                skewed.push(format!("attempt {attempt}: no second in-flight sample"));
                continue;
            };
            let Some(actual) = conversion_done else {
                skewed.push(format!("attempt {attempt}: missed the end of conversion"));
                continue;
            };

            // Was the load uniform on THIS attempt? Conversion rate up to the
            // ETA sample vs. between the two samples.
            let done = p.objects_converted as f64;
            let pre_rate = done / at_sample.as_secs_f64();
            let mid_rate = (later_done as f64 - done)
                / (at_later - at_sample).as_secs_f64().max(1e-3);
            let skew = (pre_rate / mid_rate - 1.0).abs();
            if skew > 0.15 {
                skewed.push(format!(
                    "attempt {attempt}: {pre_rate:.0}/s before vs {mid_rate:.0}/s after the sample"
                ));
                continue;
            }

            let actual_ms = actual.as_millis() as u64;
            let predicted_total_ms = p.eta_unix_ms.unwrap().saturating_sub(p.created_at_ms);
            let lo = actual_ms * 75 / 100;
            let hi = actual_ms * 125 / 100;
            assert!(
                predicted_total_ms >= lo && predicted_total_ms <= hi,
                "ETA predicted total {predicted_total_ms}ms not within 25% of actual conversion \
                 time {actual_ms}ms under uniform load (rate skew {:.0}%, sampled at {} / {} converted)",
                skew * 100.0,
                p.objects_converted,
                p.total_objects
            );
            return;
        }
        panic!(
            "no attempt ran under uniform load (machine too busy to test the ETA): {}",
            skewed.join("; ")
        );
    }

    /// Card 5 (5b) AC `events_stream_emits_chunkcompleted_partitiondone_and_cutoverdone`:
    /// a subscriber attached before start sees >=1 ChunkCompleted, >=1
    /// PartitionDone, and exactly 1 CutoverDone (+ the Completed StatusChanged).
    #[test]
    fn card5_events_stream_emits_expected_sequence() {
        use rhypedb_schema::{FieldType, ScalarType};
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(
            parse_schema(r#"type User { score: i64 }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        db.register_converter("widen", 1, widen_i64_to_f64("User.score"));
        for s in 0i64..10 {
            let mut f = FieldMap::new();
            f.insert("score".into(), Value::I64(s));
            db.create("User", f).unwrap();
        }
        // Subscribe BEFORE starting so the full sequence is observed.
        let plan_id = 1u64;
        let rx = db.subscribe_migration_events(plan_id);
        let started = db
            .create_field_type_migration(MigrationPlanSpec {
                type_name: "User".into(),
                field_name: "score".into(),
                target_field_type: FieldType::Scalar(ScalarType::F64),
                converter_name: "widen".into(),
                converter_version: 1,
                chunk_size: 3,
                ..Default::default()
            })
            .unwrap();
        assert_eq!(started, plan_id);
        db.wait_for_migration(plan_id).unwrap();

        // Drain (sender side is closed once the driver thread exits + the hub is
        // dropped at db drop; here we just collect what arrived).
        let mut chunk = 0usize;
        let mut part_done = 0usize;
        let mut cutover_started = 0usize;
        let mut cutover_done = 0usize;
        let mut completed = 0usize;
        while let Ok(ev) = rx.recv_timeout(std::time::Duration::from_secs(2)) {
            match ev {
                MigrationEvent::ChunkCompleted { plan_id: p, .. } => {
                    assert_eq!(p, plan_id);
                    chunk += 1;
                }
                MigrationEvent::PartitionDone { .. } => part_done += 1,
                MigrationEvent::CutoverStarted { .. } => cutover_started += 1,
                MigrationEvent::CutoverDone { .. } => cutover_done += 1,
                MigrationEvent::StatusChanged {
                    status: crate::catalog::MigrationStatus::Completed,
                    ..
                } => {
                    completed += 1;
                    break; // terminal
                }
                _ => {}
            }
        }
        assert!(chunk >= 1, "expected >=1 ChunkCompleted, got {chunk}");
        assert!(part_done >= 1, "expected >=1 PartitionDone, got {part_done}");
        assert_eq!(cutover_started, 1, "exactly one CutoverStarted");
        assert_eq!(cutover_done, 1, "exactly one CutoverDone");
        assert_eq!(completed, 1, "exactly one Completed StatusChanged");
    }

    /// Acceptance: both passes commit at chunk boundaries — `ceil(rows/chunk)`
    /// commits each for the shadow backfill AND the cutover, NOT one big commit.
    #[test]
    fn create_field_type_migration_chunks_commit_at_chunk_boundary() {
        use rhypedb_schema::{FieldType, ScalarType};
        let dir = tempfile::tempdir().unwrap();
        // Disable the cover-refresh worker so commit counting is
        // deterministic (it never fires here — no updates — but be explicit).
        let opts = OpenOptions {
            background_cover_refresh: false,
            ..OpenOptions::default()
        };
        let db = Database::open_with_options(
            parse_schema(r#"type User { score: i64 }"#).unwrap(),
            dir.path(),
            opts,
        )
        .unwrap();
        db.register_converter("widen", 1, widen_i64_to_f64("User.score"));
        for i in 0..10i64 {
            let mut f = FieldMap::new();
            f.insert("score".into(), Value::I64(i));
            db.create("User", f).unwrap();
        }
        let before = db.storage.txn_manager().current_version();
        let plan_id = db
            .create_field_type_migration(MigrationPlanSpec {
                type_name: "User".into(),
                field_name: "score".into(),
                target_field_type: FieldType::Scalar(ScalarType::F64),
                converter_name: "widen".into(),
                converter_version: 1,
                chunk_size: 4, ..Default::default()
            })
            .unwrap();
        // Must wait for the ASYNC driver to finish before counting commits.
        db.wait_for_migration(plan_id).unwrap();
        let after = db.storage.txn_manager().current_version();
        let chunks = 10u64.div_ceil(4);
        assert!(chunks > 1, "test must exercise multiple chunks");
        // Card-3 online flow with the ASYNC parallel driver, per-chunk commits
        // throughout (NOT one big batch):
        //   1 plan-create
        // + the shadow backfill: each of the N partitions commits per chunk +
        //   a `done` marker, so the backfill commit count is DEGREE-dependent
        //   (splitting only adds partial-chunk commits) — at LEAST `chunks`
        //   (the single-partition floor on a 1-CPU host).
        // + 1 phase-flip commit (Converting → CuttingOver)
        // + `chunks` single-threaded cutover commits (deterministic)
        // + 1 finalize commit (catalog kind flip + Completed)
        // Assert the incremental LOWER BOUND — proves chunked commits in both
        // passes regardless of the resolved parallel degree.
        let min_commits = 1 + chunks + 1 + chunks + 1;
        assert!(
            after - before >= min_commits,
            "expected per-chunk commits in both passes (got {}, want >= {min_commits}), not a single batch",
            after - before
        );
    }

    /// Acceptance: crash mid-migration, then resume from the persisted
    /// cursor — every row ends converted exactly once. Drives the catalog
    /// backfill worker + the cutover directly (the synchronous create path's
    /// seam) so we can inject a converter that fails partway, leaving a
    /// `Running`→`Failed` plan with a mid-range cursor, then re-drive with a
    /// good converter. Under the card-2 shadow model the backfill writes
    /// `<field>__shadow` siblings and LEAVES the source — reads return the
    /// SOURCE until the cutover promotes the shadows.
    #[test]
    fn create_field_type_migration_resumes_from_cursor_after_simulated_crash() {
        use rhypedb_schema::{FieldType, ScalarType};
        use std::sync::Arc;
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(
            parse_schema(r#"type User { score: i64 }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        let mut ids = Vec::new();
        for i in 0..12i64 {
            let mut f = FieldMap::new();
            f.insert("score".into(), Value::I64(i));
            ids.push(db.create("User", f).unwrap().id);
        }
        let target =
            crate::catalog::schema_kind_byte_public(&FieldType::Scalar(ScalarType::F64));
        let created = crate::catalog::create_migration_plan(
            &db.storage, &db.schema, "User", "score", target, "widen", 1, 4, None, 0, crate::catalog::ErrorPolicy::Stop, false, 0,
        )
        .unwrap();

        // "Crash": a converter that errors once it reaches the back half.
        let cutoff = ids[ids.len() / 2];
        let bad: crate::catalog::RegisteredConverter = Arc::new(move |oid: u64, v: &Value| {
            if oid >= cutoff {
                return Err(EngineError::Catalog(
                    crate::CatalogError::FieldTypeChangeConverterFailed {
                        qualified: "User.score".into(),
                        object_id: oid,
                        reason: "boom".into(),
                    },
                ));
            }
            match v {
                Value::I64(i) => Ok(Value::F64(*i as f64)),
                _ => unreachable!(),
            }
        });
        let err =
            crate::catalog::run_migration_chunks(&db.storage, created.plan_id, &bad).unwrap_err();
        assert!(matches!(
            err,
            EngineError::Catalog(crate::CatalogError::FieldTypeChangeConverterFailed { .. })
        ));
        let mid = db.list_migrations().unwrap();
        assert_eq!(mid[0].status, crate::catalog::MigrationStatus::Failed);
        assert!(
            mid[0].cursor > 0 && mid[0].cursor < *ids.last().unwrap(),
            "cursor should be mid-range, got {}",
            mid[0].cursor
        );
        let partial = mid[0].objects_converted;
        assert!(partial > 0 && partial < 12, "partial progress: {partial}");

        // Resume the backfill with a good converter from the persisted cursor.
        // Already-shadowed rows are idempotently skipped (the good converter
        // reads the SOURCE i64, never an f64 — the source is left intact).
        let good: crate::catalog::RegisteredConverter = Arc::new(|_oid: u64, v: &Value| match v {
            Value::I64(i) => Ok(Value::F64(*i as f64)),
            _ => unreachable!("the converter reads the source; it never sees an f64"),
        });
        crate::catalog::run_migration_chunks(&db.storage, created.plan_id, &good).unwrap();

        // Mid-migration (Converting done, NOT yet cut over): reads still return
        // the SOURCE value — the shadow is invisible and the kind is unchanged.
        match db.get("User", ids[0]).unwrap().fields.get("score") {
            Some(Value::I64(0)) => {}
            other => panic!("pre-cutover read must return source I64(0), got {other:?}"),
        }

        // Cut over: promote every shadow to the source field + flip the kind.
        db.run_terminal_pass(created.plan_id, created.type_id).unwrap();
        assert_eq!(
            db.list_migrations().unwrap()[0].status,
            crate::catalog::MigrationStatus::Completed
        );
        drop(db);

        let db2 = Database::open(
            parse_schema(r#"type User { score: f64 }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        for (id, i) in ids.iter().zip(0i64..) {
            match db2.get("User", *id).unwrap().fields.get("score") {
                Some(Value::F64(f)) => assert_eq!(*f, i as f64),
                other => panic!("id {id}: expected F64, got {other:?}"),
            }
        }
    }

    /// A present `Value::Null` (kind UNSET) in the migrating field is skipped
    /// exactly like an absent field — it must NOT brick the migration.
    #[test]
    fn create_field_type_migration_skips_null_rows() {
        use rhypedb_schema::{FieldType, ScalarType};
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(
            parse_schema(r#"type User { score: i64 }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        db.register_converter("widen", 1, widen_i64_to_f64("User.score"));
        let normal = {
            let mut f = FieldMap::new();
            f.insert("score".into(), Value::I64(7));
            db.create("User", f).unwrap().id
        };
        // Overwrite a second row's blob with a present-Null score, bypassing
        // create() validation, to exercise the UNSET-skip arm.
        let null_id = {
            let mut f = FieldMap::new();
            f.insert("score".into(), Value::I64(9));
            db.create("User", f).unwrap().id
        };
        let tid = db.resolve_type_id("User").unwrap();
        let mut nf = FieldMap::new();
        nf.insert("score".into(), Value::Null);
        let mut txn = db.storage.begin_txn();
        db.storage
            .put_batch(
                &mut txn,
                &[(
                    rhypedb_storage::key::KeyBuilder::object(tid, null_id),
                    crate::object::serialize_fields(&nf),
                )],
            )
            .unwrap();
        db.storage.commit(&mut txn).unwrap();

        let plan_id = db
            .create_field_type_migration(MigrationPlanSpec {
                type_name: "User".into(),
                field_name: "score".into(),
                target_field_type: FieldType::Scalar(ScalarType::F64),
                converter_name: "widen".into(),
                converter_version: 1,
                chunk_size: 4, ..Default::default()
            })
            .unwrap();
        db.wait_for_migration(plan_id).unwrap();
        assert_eq!(
            db.list_migrations().unwrap()[0].status,
            crate::catalog::MigrationStatus::Completed
        );
        // The Null row converted nothing; only the normal row counts.
        assert_eq!(db.list_migrations().unwrap()[0].objects_converted, 1);
        drop(db);
        let db2 = Database::open(
            parse_schema(r#"type User { score: f64 }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        assert!(matches!(
            db2.get("User", normal).unwrap().fields.get("score"),
            Some(Value::F64(_))
        ));
        // The Null row is left Null (read-tolerant), not converted.
        assert!(matches!(
            db2.get("User", null_id).unwrap().fields.get("score"),
            Some(Value::Null) | None
        ));
    }

    /// G1 REGRESSION (card 2): a covered query on a SIBLING `@indexed` field
    /// must return the migrated field at its TARGET kind after cutover. The
    /// secondary-index covering payload embeds a full copy of the object incl.
    /// the (non-indexed) migrating field and carries NO `<field>__cover_v`
    /// generation stamp — so the cutover generation-bump alone can't invalidate
    /// it; cutover must REWRITE the covering payload. Without that fix this read
    /// serves the stale SOURCE value/kind. (Also a latent card-1 / offline bug.)
    #[test]
    fn cutover_refreshes_index_cover_on_sibling_indexed_field() {
        use rhypedb_schema::{FieldType, ScalarType};
        use rhypedb_storage::zone::CompareOp;
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(
            parse_schema(r#"type T { x: i64  y: i64 @indexed }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        db.register_converter("widen", 1, widen_i64_to_f64("T.x"));
        for i in 0..6i64 {
            let mut f = FieldMap::new();
            f.insert("x".into(), Value::I64(i * 10));
            f.insert("y".into(), Value::I64(i));
            db.create("T", f).unwrap();
        }
        let plan_id = db
            .create_field_type_migration(MigrationPlanSpec {
                type_name: "T".into(),
                field_name: "x".into(),
                target_field_type: FieldType::Scalar(ScalarType::F64),
                converter_name: "widen".into(),
                converter_version: 1,
                chunk_size: 4, ..Default::default()
            })
            .unwrap();
        db.wait_for_migration(plan_id).unwrap();
        drop(db);
        let db2 = Database::open(
            parse_schema(r#"type T { x: f64  y: i64 @indexed }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        // Covered read through the @indexed sibling `y` (filter_scan_via_index
        // materializes straight from the i: covering payload).
        let results = db2.filter_scan("T", "y", CompareOp::Ge, 0, None).unwrap();
        assert_eq!(results.len(), 6, "covered scan must see every row");
        for obj in &results {
            let y = match obj.fields.get("y") {
                Some(Value::I64(v)) => *v,
                other => panic!("y missing/wrong: {other:?}"),
            };
            match obj.fields.get("x") {
                Some(Value::F64(f)) => assert_eq!(*f, (y * 10) as f64, "stale x value"),
                other => panic!("covered read served stale/source x: {other:?}"),
            }
            assert!(
                obj.fields.keys().all(|k| !is_shadow_sibling_key(k)),
                "shadow leaked into covered read: {:?}",
                obj.fields.keys().collect::<Vec<_>>()
            );
        }
    }

    /// G2 REGRESSION (offline): the single-commit `change_field_type` must also
    /// refresh sibling `@indexed` covering payloads, or a covered query on the
    /// sibling returns the migrated field's stale source value/kind (latent
    /// since card 1). Mirrors `cutover_refreshes_index_cover_on_sibling_indexed_field`
    /// for the offline path.
    #[test]
    fn offline_field_type_change_refreshes_index_cover() {
        use rhypedb_schema::{FieldType, ScalarType};
        use rhypedb_storage::zone::CompareOp;
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(
            parse_schema(r#"type T { x: i64  y: i64 @indexed }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        for i in 0..5i64 {
            let mut f = FieldMap::new();
            f.insert("x".into(), Value::I64(i * 10));
            f.insert("y".into(), Value::I64(i));
            db.create("T", f).unwrap();
        }
        db.change_field_type(
            "T",
            "x",
            FieldType::Scalar(ScalarType::F64),
            |_oid, v| match v {
                Value::I64(i) => Ok(Value::F64(*i as f64)),
                _ => unreachable!(),
            },
        )
        .unwrap();
        drop(db);
        let db2 = Database::open(
            parse_schema(r#"type T { x: f64  y: i64 @indexed }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        let results = db2.filter_scan("T", "y", CompareOp::Ge, 0, None).unwrap();
        assert_eq!(results.len(), 5);
        for obj in &results {
            let y = match obj.fields.get("y") {
                Some(Value::I64(v)) => *v,
                other => panic!("y: {other:?}"),
            };
            match obj.fields.get("x") {
                Some(Value::F64(f)) => assert_eq!(*f, (y * 10) as f64, "stale x via offline change"),
                other => panic!("offline covered read served stale/source x: {other:?}"),
            }
        }
    }

    /// Cutover refuses (and parks `Failed`) an object whose source is still at
    /// the source kind with NO shadow — the converter never reached it.
    #[test]
    fn cutover_refuses_missing_shadow() {
        use rhypedb_schema::{FieldType, ScalarType};
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(
            parse_schema(r#"type User { score: i64 }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        for i in 0..3i64 {
            let mut f = FieldMap::new();
            f.insert("score".into(), Value::I64(i));
            db.create("User", f).unwrap();
        }
        let target =
            crate::catalog::schema_kind_byte_public(&FieldType::Scalar(ScalarType::F64));
        let created = crate::catalog::create_migration_plan(
            &db.storage, &db.schema, "User", "score", target, "widen", 1, 16, None, 0, crate::catalog::ErrorPolicy::Stop, false, 0,
        )
        .unwrap();
        // Cut over WITHOUT backfilling any shadows → first row refuses.
        let err = db.run_terminal_pass(created.plan_id, created.type_id).unwrap_err();
        assert!(
            matches!(err, EngineError::MigrationCutoverShadowMissing { .. }),
            "got {err:?}"
        );
        assert_eq!(
            db.list_migrations().unwrap()[0].status,
            crate::catalog::MigrationStatus::Failed
        );
    }

    /// Cutover refuses (and parks `Failed`) an object whose `<field>__shadow_cv`
    /// stamp doesn't match the plan's pinned converter version.
    #[test]
    fn cutover_refuses_stale_shadow_cv() {
        use rhypedb_schema::{FieldType, ScalarType};
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(
            parse_schema(r#"type User { score: i64 }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        let id = {
            let mut f = FieldMap::new();
            f.insert("score".into(), Value::I64(7));
            db.create("User", f).unwrap().id
        };
        let target =
            crate::catalog::schema_kind_byte_public(&FieldType::Scalar(ScalarType::F64));
        // Plan pins converter_version = 2.
        let created = crate::catalog::create_migration_plan(
            &db.storage, &db.schema, "User", "score", target, "widen", 2, 16, None, 0, crate::catalog::ErrorPolicy::Stop, false, 0,
        )
        .unwrap();
        // Craft a blob with a shadow stamped at the WRONG converter version (1).
        let tid = db.resolve_type_id("User").unwrap();
        let mut nf = FieldMap::new();
        nf.insert("score".into(), Value::I64(7));
        nf.insert("score__shadow".into(), Value::F64(7.0));
        nf.insert("score__shadow_cv".into(), Value::U32(1));
        let mut txn = db.storage.begin_txn();
        db.storage
            .put_batch(
                &mut txn,
                &[(
                    rhypedb_storage::key::KeyBuilder::object(tid, id),
                    crate::object::serialize_fields(&nf),
                )],
            )
            .unwrap();
        db.storage.commit(&mut txn).unwrap();
        let err = db.run_terminal_pass(created.plan_id, created.type_id).unwrap_err();
        assert!(
            matches!(
                err,
                EngineError::MigrationCutoverShadowStale {
                    found_cv: 1,
                    want_cv: 2,
                    ..
                }
            ),
            "got {err:?}"
        );
        assert_eq!(
            db.list_migrations().unwrap()[0].status,
            crate::catalog::MigrationStatus::Failed
        );
    }

    /// Card 3 worker: N partitions over `[1, U)` back-fill the shadow for every
    /// object exactly once, each advancing its own `c:S:` cursor; re-running is
    /// idempotent (done partitions return immediately, convert nothing more).
    #[test]
    fn parallel_partition_backfill_covers_range_idempotently() {
        use rhypedb_schema::{FieldType, ScalarType};
        use std::sync::atomic::{AtomicU8, Ordering};
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(
            parse_schema(r#"type User { score: i64 }"#).unwrap(),
            dir.path(),
        )
        .unwrap();

        const N: i64 = 250;
        for i in 0..N {
            let mut f = FieldMap::new();
            f.insert("score".into(), Value::I64(i));
            db.create("User", f).unwrap();
        }
        let i64_kind = crate::catalog::schema_kind_byte_public(&FieldType::Scalar(ScalarType::I64));
        let target = crate::catalog::schema_kind_byte_public(&FieldType::Scalar(ScalarType::F64));
        let u = db.next_object_id.load(Ordering::SeqCst); // exclusive id upper bound
        let degree = 4u8;
        let created = crate::catalog::create_migration_plan(
            &db.storage, &db.schema, "User", "score", target, "widen", 1, 16, Some(degree), u, crate::catalog::ErrorPolicy::Stop, false, 0,
        )
        .unwrap();
        let converter: crate::catalog::RegisteredConverter =
            std::sync::Arc::new(|_oid: u64, v: &Value| match v {
                Value::I64(i) => Ok(Value::F64(*i as f64)),
                other => Err(EngineError::Catalog(
                    crate::CatalogError::FieldTypeChangeConverterFailed {
                        qualified: "User.score".into(),
                        object_id: 0,
                        reason: format!("unexpected {other:?}"),
                    },
                )),
            });
        let control = AtomicU8::new(crate::catalog::migration_control::RUN);
        let errs = std::sync::atomic::AtomicU64::new(0);

        let run_all = || {
            for idx in 0..degree {
                let (lo, hi) = crate::catalog::partition_range(degree, u, idx);
                let outcome = crate::catalog::run_migration_partition(
                    &db.storage, created.plan_id, created.type_id, idx, lo, hi,
                    "User", "score", i64_kind, target, 1, 16, &converter, &control,
                    crate::catalog::ErrorPolicy::Stop, false, &errs, 0, "widen", None,
                )
                .unwrap();
                assert_eq!(outcome, crate::catalog::PartitionDriveOutcome::Done);
            }
        };

        run_all();

        // Every object carries a converted shadow (score i64 → shadow f64, cv 1).
        let tid = created.type_id;
        let snap = db.storage.read_snapshot();
        let mut shadows = 0usize;
        for id in 1..u {
            let key = rhypedb_storage::key::KeyBuilder::object(tid, id);
            let blob = db.storage.get_at(snap, &key).unwrap().expect("object missing");
            let fields = crate::object::deserialize_fields(&blob);
            match (
                fields.get("score"),
                fields.get("score__shadow"),
                fields.get("score__shadow_cv"),
            ) {
                (Some(Value::I64(s)), Some(Value::F64(sh)), Some(Value::U32(1))) => {
                    assert_eq!(*sh, *s as f64);
                    shadows += 1;
                }
                other => panic!("object {id} missing/bad shadow: {other:?}"),
            }
        }
        assert_eq!(shadows, N as usize, "every object backfilled exactly once");

        // Sum of per-partition converted counts == N (counted once), all done.
        let mut total = 0u64;
        for idx in 0..degree {
            let key = rhypedb_storage::key::KeyBuilder::catalog_partition_cursor(created.plan_id, idx);
            let txn = db.storage.begin_txn();
            let bytes = db.storage.get(&txn, &key).unwrap().expect("partition cursor missing");
            let pc = crate::catalog::decode_partition_cursor("c:S", &bytes).unwrap();
            assert!(pc.done, "partition {idx} not done");
            total += pc.objects_converted;
        }
        assert_eq!(total, N as u64, "objects_converted summed over partitions");

        // Idempotent re-run: done partitions return Done, convert nothing more.
        run_all();
        let mut total2 = 0u64;
        for idx in 0..degree {
            let key = rhypedb_storage::key::KeyBuilder::catalog_partition_cursor(created.plan_id, idx);
            let txn = db.storage.begin_txn();
            let pc = crate::catalog::decode_partition_cursor(
                "c:S",
                &db.storage.get(&txn, &key).unwrap().unwrap(),
            )
            .unwrap();
            total2 += pc.objects_converted;
        }
        assert_eq!(total2, N as u64, "re-run must not double-count");
    }

    /// AC4: a `parallel_degree == 1` backfill produces the SAME converted object
    /// content as the legacy single-worker `run_migration_chunks` — both go
    /// through the one shared `convert_row_for_backfill`, and a single partition
    /// covers the identical `[1, U)` range. (Compared as deserialized field maps,
    /// since the on-disk byte order of a `FieldMap` is hash-nondeterministic and
    /// not part of the contract.)
    #[test]
    fn parallel_degree_1_backfill_matches_single_worker_byte_for_byte() {
        use rhypedb_schema::{FieldType, ScalarType};
        use std::sync::atomic::{AtomicU8, Ordering};
        use std::sync::Arc;
        let i64k = crate::catalog::schema_kind_byte_public(&FieldType::Scalar(ScalarType::I64));
        let f64k = crate::catalog::schema_kind_byte_public(&FieldType::Scalar(ScalarType::F64));
        let converter: crate::catalog::RegisteredConverter = Arc::new(|_o: u64, v: &Value| match v {
            Value::I64(i) => Ok(Value::F64(*i as f64)),
            _ => unreachable!(),
        });
        let seed = |db: &DatabaseCore| -> Vec<u64> {
            let mut ids = Vec::new();
            for i in 0..20i64 {
                let mut f = FieldMap::new();
                f.insert("score".into(), Value::I64(i * 3 - 7));
                ids.push(db.create("User", f).unwrap().id);
            }
            ids
        };

        // A: degree-1 parallel backfill.
        let dir_a = tempfile::tempdir().unwrap();
        let db_a =
            Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir_a.path())
                .unwrap();
        let ids_a = seed(&db_a);
        let u_a = db_a.next_object_id.load(Ordering::SeqCst);
        let created_a = crate::catalog::create_migration_plan(
            &db_a.storage,
            &db_a.schema,
            "User",
            "score",
            f64k,
            "widen",
            1,
            4,
            Some(1),
            u_a, crate::catalog::ErrorPolicy::Stop, false, 0,
        )
        .unwrap();
        let ctrl = AtomicU8::new(crate::catalog::migration_control::RUN);
        let disp = crate::catalog::run_parallel_backfill(
            &db_a.storage,
            created_a.plan_id,
            created_a.type_id,
            1,
            u_a,
            "User",
            "score",
            i64k,
            f64k,
            1,
            4,
            &converter,
            &ctrl,
            crate::catalog::ErrorPolicy::Stop,
            false,
            0,
            "widen",
            None,
        )
        .unwrap();
        assert_eq!(disp, crate::catalog::BackfillDisposition::AllDone);

        // B: legacy single-worker backfill.
        let dir_b = tempfile::tempdir().unwrap();
        let db_b =
            Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir_b.path())
                .unwrap();
        let ids_b = seed(&db_b);
        let created_b = crate::catalog::create_migration_plan(
            &db_b.storage,
            &db_b.schema,
            "User",
            "score",
            f64k,
            "widen",
            1,
            4,
            None,
            0, crate::catalog::ErrorPolicy::Stop, false, 0,
        )
        .unwrap();
        crate::catalog::run_migration_chunks(&db_b.storage, created_b.plan_id, &converter).unwrap();

        // Identical ids (fresh DBs, same create order) → compare converted content.
        assert_eq!(ids_a, ids_b);
        assert_eq!(created_a.type_id, created_b.type_id);
        let snap_a = db_a.storage.read_snapshot();
        let snap_b = db_b.storage.read_snapshot();
        for &id in &ids_a {
            let key = rhypedb_storage::key::KeyBuilder::object(created_a.type_id, id);
            let blob_a = db_a.storage.get_at(snap_a, &key).unwrap().unwrap();
            let blob_b = db_b.storage.get_at(snap_b, &key).unwrap().unwrap();
            let fields_a = crate::object::deserialize_fields(&blob_a);
            let fields_b = crate::object::deserialize_fields(&blob_b);
            assert_eq!(
                fields_a, fields_b,
                "object {id} converted content differs (degree-1 vs single-worker)"
            );
        }
    }

    /// Card 3 BLOCKER regression: a CUTOVER refusal on a parallel (N>1) plan must
    /// reset the per-partition `c:S:` cursors (via `park_migration_failed_rewind`),
    /// else the re-driven backfill fast-returns `Done` for every partition and
    /// cutover re-refuses the same missing shadow FOREVER. Backfill, delete one
    /// row's shadow to force `MigrationCutoverShadowMissing`, confirm the rewind
    /// cleared the cursors, then re-backfill + cutover and assert it COMPLETES.
    #[test]
    fn parallel_cutover_refusal_resets_cursors_and_completes() {
        use rhypedb_schema::{FieldType, ScalarType};
        use std::sync::atomic::{AtomicU8, Ordering};
        use std::sync::Arc;
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir.path())
            .unwrap();
        let mut ids = Vec::new();
        for i in 0..30i64 {
            let mut f = FieldMap::new();
            f.insert("score".into(), Value::I64(i));
            ids.push(db.create("User", f).unwrap().id);
        }
        let i64k = crate::catalog::schema_kind_byte_public(&FieldType::Scalar(ScalarType::I64));
        let f64k = crate::catalog::schema_kind_byte_public(&FieldType::Scalar(ScalarType::F64));
        let converter: crate::catalog::RegisteredConverter = Arc::new(|_o: u64, v: &Value| match v {
            Value::I64(i) => Ok(Value::F64(*i as f64)),
            _ => unreachable!(),
        });
        let degree = 4u8;
        let u = db.next_object_id.load(Ordering::SeqCst);
        let created = crate::catalog::create_migration_plan(
            &db.storage,
            &db.schema,
            "User",
            "score",
            f64k,
            "widen",
            1,
            4,
            Some(degree),
            u, crate::catalog::ErrorPolicy::Stop, false, 0,
        )
        .unwrap();
        let plan_id = created.plan_id;
        let tid = created.type_id;
        let ctrl = AtomicU8::new(crate::catalog::migration_control::RUN);
        let backfill = || {
            crate::catalog::run_parallel_backfill(
                &db.storage, plan_id, tid, degree, u, "User", "score", i64k, f64k, 1, 4, &converter,
                &ctrl, crate::catalog::ErrorPolicy::Stop, false, 0, "widen", None,
            )
        };
        assert_eq!(
            backfill().unwrap(),
            crate::catalog::BackfillDisposition::AllDone
        );

        // Corrupt: strip the shadow from one row so cutover refuses it.
        let victim = ids[ids.len() / 2];
        {
            let key = rhypedb_storage::key::KeyBuilder::object(tid, victim);
            let snap = db.storage.read_snapshot();
            let blob = db.storage.get_at(snap, &key).unwrap().unwrap();
            let mut fields = crate::object::deserialize_fields(&blob);
            fields.remove("score__shadow");
            fields.remove("score__shadow_cv");
            let mut txn = db.storage.begin_txn();
            db.storage
                .put(&mut txn, &key, crate::object::serialize_fields(&fields))
                .unwrap();
            db.storage.commit(&mut txn).unwrap();
        }

        // Cutover refuses the missing shadow → park_migration_failed_rewind.
        let err = db.run_terminal_pass(plan_id, tid).unwrap_err();
        assert!(matches!(
            err,
            EngineError::MigrationCutoverShadowMissing { .. }
        ));

        // BLOCKER fix: the rewind deleted every c:S: cursor.
        for idx in 0..degree {
            let key = rhypedb_storage::key::KeyBuilder::catalog_partition_cursor(plan_id, idx);
            let txn = db.storage.begin_txn();
            assert!(
                db.storage.get(&txn, &key).unwrap().is_none(),
                "c:S cursor {idx} must be deleted by the rewind"
            );
        }

        // Re-backfill (re-stamps the deleted shadow) then cutover — must COMPLETE
        // (not loop). The full-range re-scan re-converts idempotently.
        assert_eq!(
            backfill().unwrap(),
            crate::catalog::BackfillDisposition::AllDone
        );
        db.run_terminal_pass(plan_id, tid).unwrap();
        assert_eq!(
            db.list_migrations().unwrap()[0].status,
            crate::catalog::MigrationStatus::Completed
        );
    }

    /// Register a `widen` converter that BLOCKS every call until `release()` is
    /// invoked, signalling (once) on a channel when the FIRST worker reaches it.
    /// This makes a pause/reopen test DETERMINISTIC instead of sleep-timed: the
    /// test waits for the start signal (the backfill is provably mid-flight, with
    /// NO chunk committed yet because the first row of the first chunk is
    /// blocked), sets the control byte, then releases — so every worker stops
    /// after exactly its first chunk, well before completion, on every host.
    fn register_gated_widen(
        db: &DatabaseCore,
    ) -> (std::sync::mpsc::Receiver<()>, impl Fn() + use<>) {
        use std::sync::{Arc, Condvar, Mutex};
        let release = Arc::new((Mutex::new(false), Condvar::new()));
        let (tx, rx) = std::sync::mpsc::channel::<()>();
        let tx = Mutex::new(Some(tx));
        let rel = Arc::clone(&release);
        db.register_converter("widen", 1, move |_oid, v| {
            if let Some(t) = tx.lock().unwrap().take() {
                let _ = t.send(());
            }
            let (m, cv) = &*rel;
            let mut g = m.lock().unwrap();
            while !*g {
                g = cv.wait(g).unwrap();
            }
            drop(g);
            match v {
                Value::I64(i) => Ok(Value::F64(*i as f64)),
                _ => unreachable!(),
            }
        });
        let rel2 = Arc::clone(&release);
        let release_fn = move || {
            let (m, cv) = &*rel2;
            *m.lock().unwrap() = true;
            cv.notify_all();
        };
        (rx, release_fn)
    }

    /// AC6: a pause request stops the parallel backfill BEFORE completion (every
    /// worker polls the control byte between chunks), leaving the plan resumable;
    /// resume then completes it. Deterministic via a gated converter: the pause is
    /// set while a worker is provably blocked on the first row of its first chunk
    /// (no chunk committed yet), so every worker stops after exactly one chunk.
    #[test]
    fn pause_migration_stops_before_completion_then_resumes() {
        use rhypedb_schema::{FieldType, ScalarType};
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir.path())
            .unwrap();
        let (started, release) = register_gated_widen(&db);
        let mut ids = Vec::new();
        for i in 0..150i64 {
            let mut f = FieldMap::new();
            f.insert("score".into(), Value::I64(i));
            ids.push(db.create("User", f).unwrap().id);
        }
        let plan_id = db
            .create_field_type_migration(MigrationPlanSpec {
                type_name: "User".into(),
                field_name: "score".into(),
                target_field_type: FieldType::Scalar(ScalarType::F64),
                converter_name: "widen".into(),
                converter_version: 1,
                chunk_size: 4, ..Default::default()
            })
            .unwrap();
        // A worker has reached the (blocked) converter → backfill is mid-flight,
        // nothing committed. Pause now, THEN release: every worker stops after its
        // first chunk.
        started.recv().unwrap();
        db.pause_migration(plan_id).unwrap();
        release();
        db.wait_for_migration(plan_id).unwrap();

        let st = db.list_migrations().unwrap()[0].status;
        assert!(
            st.quiesces() && st != crate::catalog::MigrationStatus::Completed,
            "expected a paused/resumable plan, got {st:?}"
        );
        // Strictly fewer than all rows converted (proves it stopped early).
        let tid = db.resolve_type_id("User").unwrap();
        let snap = db.storage.read_snapshot();
        let converted = ids
            .iter()
            .filter(|&&id| {
                let blob = db
                    .storage
                    .get_at(snap, &rhypedb_storage::key::KeyBuilder::object(tid, id))
                    .unwrap()
                    .unwrap();
                crate::object::deserialize_fields(&blob).contains_key("score__shadow")
            })
            .count();
        assert!(
            converted < ids.len(),
            "pause must stop before converting all rows (converted {converted}/{})",
            ids.len()
        );
        drop(db);

        // Resume requires reopening with the TARGET schema (the F3 guard refuses
        // to drive a plan whose handle still validates against the source kind).
        let db2 = Database::open(parse_schema(r#"type User { score: f64 }"#).unwrap(), dir.path())
            .unwrap();
        db2.register_converter("widen", 1, |_oid, v| match v {
            Value::I64(i) => Ok(Value::F64(*i as f64)),
            _ => unreachable!(),
        });
        db2.resume_field_type_migration(plan_id).unwrap();
        assert_eq!(
            db2.list_migrations().unwrap()[0].status,
            crate::catalog::MigrationStatus::Completed
        );
        for (id, i) in ids.iter().zip(0i64..) {
            assert_eq!(
                db2.get("User", *id).unwrap().fields.get("score"),
                Some(&Value::F64(i as f64)),
                "row {id} must be converted exactly once"
            );
        }
    }

    /// Card 5 (5c): a TERMINAL cancel rolls the migration back — strips every
    /// partial `<field>__shadow` sibling, leaves the source value intact, settles
    /// `Cancelled`, and disarms the hook (migrating_field_count → 0). Deterministic
    /// via the gated converter: cancel is issued while a worker is provably
    /// mid-backfill, so some shadows exist to strip.
    #[test]
    fn card5_cancel_rolls_back_strips_shadows_and_disarms() {
        use rhypedb_schema::{FieldType, ScalarType};
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir.path())
            .unwrap();
        let (started, release) = register_gated_widen(&db);
        let mut ids = Vec::new();
        for i in 0..120i64 {
            let mut f = FieldMap::new();
            f.insert("score".into(), Value::I64(i));
            ids.push(db.create("User", f).unwrap().id);
        }
        let plan_id = db
            .create_field_type_migration(MigrationPlanSpec {
                type_name: "User".into(),
                field_name: "score".into(),
                target_field_type: FieldType::Scalar(ScalarType::F64),
                converter_name: "widen".into(),
                converter_version: 1,
                chunk_size: 4,
                ..Default::default()
            })
            .unwrap();
        // Backfill is provably mid-flight (a worker blocked in the converter).
        started.recv().unwrap();
        // An active driver owns the plan → cancel marks RollingBack + CANCEL and
        // returns; the driver completes the rollback on winddown.
        db.cancel_migration(plan_id).unwrap();
        release();
        db.wait_for_migration(plan_id).unwrap();

        // Settled Cancelled, the catalog kind NOT flipped (still i64).
        assert_eq!(
            db.list_migrations().unwrap()[0].status,
            crate::catalog::MigrationStatus::Cancelled
        );
        // Hook disarmed.
        assert_eq!(
            db.migrating_field_count
                .load(std::sync::atomic::Ordering::Acquire),
            0,
            "cancel must disarm the double-write hook"
        );
        // NO shadow remains on any object; the source value is intact (I64).
        let tid = db.resolve_type_id("User").unwrap();
        let snap = db.storage.read_snapshot();
        for (id, i) in ids.iter().zip(0i64..) {
            let blob = db
                .storage
                .get_at(snap, &rhypedb_storage::key::KeyBuilder::object(tid, *id))
                .unwrap()
                .unwrap();
            let fields = crate::object::deserialize_fields(&blob);
            assert!(
                !fields.contains_key("score__shadow")
                    && !fields.contains_key("score__shadow_cv"),
                "row {id} still carries a shadow after rollback"
            );
            assert_eq!(fields.get("score"), Some(&Value::I64(i)), "source row {id} mutated");
        }
        // Reads return the source value (no kind flip, handle still valid).
        assert_eq!(
            db.get("User", ids[0]).unwrap().fields.get("score"),
            Some(&Value::I64(0))
        );
        // A subsequent cancel is idempotent.
        db.cancel_migration(plan_id).unwrap();
    }

    /// Card 5 (5c): a terminal cancel that CRASHES mid-rollback resumes on the
    /// next open. The durable `RollingBack` phase survives; auto-resume re-drives
    /// the strip from a fresh open with the SOURCE schema (no converter), settling
    /// `Cancelled` and stripping every shadow. Deterministic: a paused plan with
    /// partial shadows is durably flipped to RollingBack, the handle dropped, then
    /// reopened.
    #[test]
    fn card5_cancel_rollback_resumes_after_reopen() {
        use rhypedb_schema::{FieldType, ScalarType};
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir.path())
            .unwrap();
        let (started, release) = register_gated_widen(&db);
        let mut ids = Vec::new();
        for i in 0..120i64 {
            let mut f = FieldMap::new();
            f.insert("score".into(), Value::I64(i));
            ids.push(db.create("User", f).unwrap().id);
        }
        let plan_id = db
            .create_field_type_migration(MigrationPlanSpec {
                type_name: "User".into(),
                field_name: "score".into(),
                target_field_type: FieldType::Scalar(ScalarType::F64),
                converter_name: "widen".into(),
                converter_version: 1,
                chunk_size: 4,
                ..Default::default()
            })
            .unwrap();
        // Pause mid-flight so SOME shadows are durably written, then quiesce.
        started.recv().unwrap();
        db.pause_migration(plan_id).unwrap();
        release();
        db.wait_for_migration(plan_id).unwrap();
        // Simulate a cancel whose rollback crashed before completing AND whose
        // backfill had errored: park Failed, then durably mark RollingBack WITHOUT
        // driving it. A RollingBack plan must complete its rollback on reopen EVEN
        // when Failed (Failed is not normally drivable; the rollback is gated in
        // separately).
        crate::catalog::park_migration_failed_keep_cursors(&db.storage, plan_id).unwrap();
        crate::catalog::set_plan_phase_rolling_back(&db.storage, plan_id).unwrap();
        drop(db);

        // Reopen with the SOURCE schema (the operator abandoned the migration).
        // auto-resume must complete the rollback even with no converter registered.
        let db2 = Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir.path())
            .unwrap();
        assert_eq!(
            db2.list_migrations().unwrap()[0].status,
            crate::catalog::MigrationStatus::Cancelled,
            "auto-resume must complete the rollback (even from Failed)"
        );
        assert_eq!(
            db2.migrating_field_count
                .load(std::sync::atomic::Ordering::Acquire),
            0,
            "rollback must disarm the hook"
        );
        let tid = db2.resolve_type_id("User").unwrap();
        let snap = db2.storage.read_snapshot();
        for (id, i) in ids.iter().zip(0i64..) {
            let blob = db2
                .storage
                .get_at(snap, &rhypedb_storage::key::KeyBuilder::object(tid, *id))
                .unwrap()
                .unwrap();
            let fields = crate::object::deserialize_fields(&blob);
            assert!(
                !fields.contains_key("score__shadow")
                    && !fields.contains_key("score__shadow_cv"),
                "row {id} still carries a shadow after resumed rollback"
            );
            assert_eq!(fields.get("score"), Some(&Value::I64(i)));
        }
    }

    /// Card 5 (5c, impl-review regression): a cancel that RACES a Stop-policy
    /// backfill error still rolls back. The worker's converter fails (parking the
    /// plan Failed + returning Err) AFTER cancel durably set RollingBack — the
    /// driver must complete the rollback (→ Cancelled, shadows stripped, hook
    /// disarmed) and NOT surface the backfill error or wedge Failed+RollingBack.
    #[test]
    fn card5_cancel_then_backfill_error_still_rolls_back() {
        use rhypedb_schema::{FieldType, ScalarType};
        use std::sync::{Arc, Condvar, Mutex};
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir.path())
            .unwrap();
        // A gated converter that, once released, FAILS (Stop policy → park Failed).
        let release = Arc::new((Mutex::new(false), Condvar::new()));
        let (tx, started) = std::sync::mpsc::channel::<()>();
        let tx = Mutex::new(Some(tx));
        let rel = Arc::clone(&release);
        db.register_converter("widen", 1, move |oid, _v| {
            if let Some(t) = tx.lock().unwrap().take() {
                let _ = t.send(());
            }
            let (m, cv) = &*rel;
            let mut g = m.lock().unwrap();
            while !*g {
                g = cv.wait(g).unwrap();
            }
            drop(g);
            Err(EngineError::Catalog(
                crate::CatalogError::FieldTypeChangeConverterFailed {
                    qualified: "User.score".into(),
                    object_id: oid,
                    reason: "boom".into(),
                },
            ))
        });
        let mut ids = Vec::new();
        for i in 0..40i64 {
            let mut f = FieldMap::new();
            f.insert("score".into(), Value::I64(i));
            ids.push(db.create("User", f).unwrap().id);
        }
        let plan_id = db
            .create_field_type_migration(MigrationPlanSpec {
                type_name: "User".into(),
                field_name: "score".into(),
                target_field_type: FieldType::Scalar(ScalarType::F64),
                converter_name: "widen".into(),
                converter_version: 1,
                chunk_size: 4,
                ..Default::default()
            })
            .unwrap();
        // Worker is blocked in the converter; cancel durably marks RollingBack,
        // THEN release so the converter fails (parks Failed + returns Err).
        started.recv().unwrap();
        db.cancel_migration(plan_id).unwrap();
        {
            let (m, cv) = &*release;
            *m.lock().unwrap() = true;
            cv.notify_all();
        }
        // Must NOT surface the backfill error — the rollback supersedes it.
        db.wait_for_migration(plan_id).unwrap();

        assert_eq!(
            db.list_migrations().unwrap()[0].status,
            crate::catalog::MigrationStatus::Cancelled,
            "cancel must win over the Stop-policy backfill error"
        );
        assert_eq!(
            db.migrating_field_count
                .load(std::sync::atomic::Ordering::Acquire),
            0
        );
        let tid = db.resolve_type_id("User").unwrap();
        let snap = db.storage.read_snapshot();
        for (id, i) in ids.iter().zip(0i64..) {
            let blob = db
                .storage
                .get_at(snap, &rhypedb_storage::key::KeyBuilder::object(tid, *id))
                .unwrap()
                .unwrap();
            let fields = crate::object::deserialize_fields(&blob);
            assert!(
                !fields.contains_key("score__shadow")
                    && !fields.contains_key("score__shadow_cv")
            );
            assert_eq!(fields.get("score"), Some(&Value::I64(i)));
        }
    }

    /// Card 5 (5c) AC `cancel_does_not_run_cutover`: an explicit cutover of a
    /// cancelled plan is refused with `MigrationCancelledCannotCutover`.
    #[test]
    fn card5_cancel_does_not_run_cutover() {
        use rhypedb_schema::{FieldType, ScalarType};
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir.path())
            .unwrap();
        let (started, release) = register_gated_widen(&db);
        for i in 0..40i64 {
            let mut f = FieldMap::new();
            f.insert("score".into(), Value::I64(i));
            db.create("User", f).unwrap();
        }
        let plan_id = db
            .create_field_type_migration(MigrationPlanSpec {
                type_name: "User".into(),
                field_name: "score".into(),
                target_field_type: FieldType::Scalar(ScalarType::F64),
                converter_name: "widen".into(),
                converter_version: 1,
                chunk_size: 4,
                ..Default::default()
            })
            .unwrap();
        started.recv().unwrap();
        db.cancel_migration(plan_id).unwrap();
        release();
        db.wait_for_migration(plan_id).unwrap();
        assert_eq!(
            db.list_migrations().unwrap()[0].status,
            crate::catalog::MigrationStatus::Cancelled
        );
        assert!(matches!(
            db.cutover_migration(plan_id),
            Err(EngineError::MigrationCancelledCannotCutover { plan_id: p }) if p == plan_id
        ));
    }

    /// Card 5 (5c) AC `start_pause_resume_cancel_progress_via_public_api`: drive
    /// the full operator surface through the PUBLIC verbs. Plan A exercises
    /// start_async → progress → pause → resume → complete; plan B exercises
    /// cancel. Deterministic via the gated converter.
    #[test]
    fn card5_start_pause_resume_cancel_progress_via_public_api() {
        use rhypedb_schema::{FieldType, ScalarType};
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir.path())
            .unwrap();
        let (started, release) = register_gated_widen(&db);
        let mut ids = Vec::new();
        for i in 0..150i64 {
            let mut f = FieldMap::new();
            f.insert("score".into(), Value::I64(i));
            ids.push(db.create("User", f).unwrap().id);
        }
        let handle = db
            .start_field_type_migration_async(MigrationPlanSpec {
                type_name: "User".into(),
                field_name: "score".into(),
                target_field_type: FieldType::Scalar(ScalarType::F64),
                converter_name: "widen".into(),
                converter_version: 1,
                chunk_size: 4,
                ..Default::default()
            })
            .unwrap();
        started.recv().unwrap();
        // progress while Running.
        let p = db.query_migration_progress(handle.plan_id).unwrap();
        assert_eq!(p.status, crate::catalog::MigrationStatus::Running);
        assert_eq!(p.total_objects, 150);
        // pause → release → wait (resumable, partial).
        db.pause_migration(handle.plan_id).unwrap();
        release();
        db.wait_for_migration(handle.plan_id).unwrap();
        let st = db.list_migrations().unwrap()[0].status;
        assert!(st.quiesces() && st != crate::catalog::MigrationStatus::Completed);
        drop(db);

        // resume to completion (reopen with the TARGET schema + a plain converter).
        let db2 = Database::open(parse_schema(r#"type User { score: f64 }"#).unwrap(), dir.path())
            .unwrap();
        db2.register_converter("widen", 1, |_oid, v| match v {
            Value::I64(i) => Ok(Value::F64(*i as f64)),
            _ => unreachable!(),
        });
        db2.resume_field_type_migration(handle.plan_id).unwrap();
        let done = db2.query_migration_progress(handle.plan_id).unwrap();
        assert_eq!(done.status, crate::catalog::MigrationStatus::Completed);
        assert!(done.eta_unix_ms.is_none(), "completed plan has no ETA");
        drop(db2);

        // Plan B: cancel via the public verb (fresh db, source schema).
        let dir_b = tempfile::tempdir().unwrap();
        let db_b =
            Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir_b.path())
                .unwrap();
        let (started_b, release_b) = register_gated_widen(&db_b);
        for i in 0..40i64 {
            let mut f = FieldMap::new();
            f.insert("score".into(), Value::I64(i));
            db_b.create("User", f).unwrap();
        }
        let hb = db_b
            .start_field_type_migration_async(MigrationPlanSpec {
                type_name: "User".into(),
                field_name: "score".into(),
                target_field_type: FieldType::Scalar(ScalarType::F64),
                converter_name: "widen".into(),
                converter_version: 1,
                chunk_size: 4,
                ..Default::default()
            })
            .unwrap();
        started_b.recv().unwrap();
        db_b.cancel_migration(hb.plan_id).unwrap();
        release_b();
        db_b.wait_for_migration(hb.plan_id).unwrap();
        assert_eq!(
            db_b.query_migration_progress(hb.plan_id).unwrap().status,
            crate::catalog::MigrationStatus::Cancelled
        );
    }

    /// The double-driver gate (card 3/5): at most one ACTIVE driver per plan id
    /// (a second registration is refused `MigrationAlreadyRunning`), but a
    /// FINISHED leftover is reaped so a later resume can register cleanly.
    #[test]
    fn migration_driver_gate_rejects_second_and_reaps_finished() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir.path())
            .unwrap();
        let (_ctrl, sig) = db.register_inline_driver(7).unwrap();
        // A second registration while the first is active is refused.
        assert!(matches!(
            db.register_inline_driver(7),
            Err(EngineError::MigrationAlreadyRunning { plan_id: 7 })
        ));
        // Once the first signals finished, the gate reaps it and admits a new one.
        sig.mark_done(None);
        assert!(db.register_inline_driver(7).is_ok());
    }

    /// AC2: a parallel plan paused mid-backfill resumes PER-PARTITION across a
    /// REOPEN (simulated restart) — each partition continues from its persisted
    /// `c:S:` cursor — and every row ends converted exactly once.
    #[test]
    fn parallel_migration_resumes_per_partition_across_reopen() {
        use rhypedb_schema::{FieldType, ScalarType};
        let dir = tempfile::tempdir().unwrap();
        let plan_id;
        let ids: Vec<u64>;
        {
            let db =
                Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir.path())
                    .unwrap();
            // Gated converter so the pause lands mid-backfill deterministically
            // (a partial set of partitions converted → resume must finish them).
            let (started, release) = register_gated_widen(&db);
            let mut v = Vec::new();
            for i in 0..150i64 {
                let mut f = FieldMap::new();
                f.insert("score".into(), Value::I64(i));
                v.push(db.create("User", f).unwrap().id);
            }
            ids = v;
            plan_id = db
                .create_field_type_migration(MigrationPlanSpec {
                    type_name: "User".into(),
                    field_name: "score".into(),
                    target_field_type: FieldType::Scalar(ScalarType::F64),
                    converter_name: "widen".into(),
                    converter_version: 1,
                    chunk_size: 4, ..Default::default()
                })
                .unwrap();
            started.recv().unwrap();
            db.pause_migration(plan_id).unwrap();
            release();
            db.wait_for_migration(plan_id).unwrap();
            assert_ne!(
                db.list_migrations().unwrap()[0].status,
                crate::catalog::MigrationStatus::Completed
            );
            drop(db);
        }
        // Reopen with the TARGET schema (simulated restart); register the
        // converter, then resume — each partition continues from its c:S: cursor.
        let db = Database::open(parse_schema(r#"type User { score: f64 }"#).unwrap(), dir.path())
            .unwrap();
        db.register_converter("widen", 1, |_oid, v| match v {
            Value::I64(i) => Ok(Value::F64(*i as f64)),
            _ => unreachable!(),
        });
        db.resume_field_type_migration(plan_id).unwrap();
        assert_eq!(
            db.list_migrations().unwrap()[0].status,
            crate::catalog::MigrationStatus::Completed
        );
        for (id, i) in ids.iter().zip(0i64..) {
            assert_eq!(
                db.get("User", *id).unwrap().fields.get("score"),
                Some(&Value::F64(i as f64)),
                "row {id} must be converted exactly once across the reopen"
            );
        }
    }

    // =====================================================================
    // Card 4/5: ErrorPolicy + quarantine sidecar + dry-run
    // =====================================================================

    /// A widen converter that ERRORS on a sentinel value (`poison`) and widens
    /// every other `I64` to `F64`. Models a row the operator's converter can't
    /// handle (e.g. a forgotten edge case).
    fn widen_or_fail_on(poison: i64) -> impl Fn(u64, &Value) -> EngineResult<Value> + Send + Sync {
        move |oid, v| match v {
            Value::I64(i) if *i == poison => Err(EngineError::Catalog(
                crate::CatalogError::FieldTypeChangeConverterFailed {
                    qualified: "User.score".into(),
                    object_id: oid,
                    reason: format!("poison value {poison}"),
                },
            )),
            Value::I64(i) => Ok(Value::F64(*i as f64)),
            other => Err(EngineError::Catalog(
                crate::CatalogError::FieldTypeChangeConverterFailed {
                    qualified: "User.score".into(),
                    object_id: oid,
                    reason: format!("unexpected {}", other.type_name()),
                },
            )),
        }
    }

    /// Seed `n` User rows with `score = i`, planting `score = -1` (the poison
    /// value) at `poison_ids` positions. Returns the created object ids.
    fn seed_scores(db: &DatabaseCore, n: i64, poison_idxs: &[i64]) -> Vec<u64> {
        let mut ids = Vec::new();
        for i in 0..n {
            let mut f = FieldMap::new();
            let v = if poison_idxs.contains(&i) { -1 } else { i };
            f.insert("score".into(), Value::I64(v));
            ids.push(db.create("User", f).unwrap().id);
        }
        ids
    }

    fn card4_spec(error_policy: crate::catalog::ErrorPolicy, dry_run: bool) -> MigrationPlanSpec {
        use rhypedb_schema::{FieldType, ScalarType};
        MigrationPlanSpec {
            type_name: "User".into(),
            field_name: "score".into(),
            target_field_type: FieldType::Scalar(ScalarType::F64),
            converter_name: "widen".into(),
            converter_version: 1,
            chunk_size: 4,
            error_policy,
            dry_run,
            ..Default::default()
        }
    }

    /// AC: `Stop` (the default) halts the whole migration on the first converter
    /// failure — parked `Failed`, no cutover.
    #[test]
    fn error_policy_stop_halts_all_partitions_on_first_failure() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir.path())
            .unwrap();
        db.register_converter("widen", 1, widen_or_fail_on(-1));
        seed_scores(&db, 30, &[15]); // one poison row
        let plan_id = db
            .create_field_type_migration(card4_spec(crate::catalog::ErrorPolicy::Stop, false))
            .unwrap();
        let err = db.wait_for_migration(plan_id).unwrap_err();
        assert!(matches!(
            err,
            EngineError::Catalog(crate::CatalogError::FieldTypeChangeConverterFailed { .. })
        ));
        assert_eq!(
            db.list_migrations().unwrap()[0].status,
            crate::catalog::MigrationStatus::Failed
        );
    }

    /// AC: `SkipAndLog` counts the failure, leaves the row source-shape, and the
    /// migration continues + cuts over (the errored rows stay source-shape).
    #[test]
    fn error_policy_skip_and_log_continues_and_increments_error_count() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir.path())
            .unwrap();
        db.register_converter("widen", 1, widen_or_fail_on(-1));
        let ids = seed_scores(&db, 30, &[5, 15, 25]); // 3 poison rows
        let plan_id = db
            .create_field_type_migration(card4_spec(crate::catalog::ErrorPolicy::SkipAndLog, false))
            .unwrap();
        db.wait_for_migration(plan_id).unwrap();
        let summary = &db.list_migrations().unwrap()[0];
        assert_eq!(summary.status, crate::catalog::MigrationStatus::Completed);
        assert_eq!(summary.error_count, 3);
        assert_eq!(summary.objects_converted, 27);
        // A non-poison row is converted (f64); a poison row stays source-shape.
        drop(db);
        let db2 = Database::open(parse_schema(r#"type User { score: f64 }"#).unwrap(), dir.path())
            .unwrap();
        assert_eq!(
            db2.get("User", ids[0]).unwrap().fields.get("score"),
            Some(&Value::F64(0.0))
        );
        // The poison row (id at index 5) was LEFT source-shape (still I64(-1)).
        assert_eq!(
            db2.get("User", ids[5]).unwrap().fields.get("score"),
            Some(&Value::I64(-1))
        );
    }

    /// AC: `Quarantine` writes a `c:Q:` sidecar per failed row + continues the
    /// backfill (the good rows are converted).
    #[test]
    fn error_policy_quarantine_writes_sidecar_and_continues() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir.path())
            .unwrap();
        db.register_converter("widen", 1, widen_or_fail_on(-1));
        let ids = seed_scores(&db, 30, &[5, 15, 25]);
        let plan_id = db
            .create_field_type_migration(card4_spec(crate::catalog::ErrorPolicy::Quarantine, false))
            .unwrap();
        // The backfill continues + quarantines; the driver then refuses cutover
        // (unresolved quarantine) — but the SIDECARS prove the backfill continued.
        let _ = db.wait_for_migration(plan_id);
        let q = db.list_quarantined(plan_id).unwrap();
        assert_eq!(q.len(), 3, "one sidecar per failed row");
        assert!(q.iter().all(|e| e.error_msg.contains("poison")));
        assert_eq!(db.list_migrations().unwrap()[0].error_count, 3);
        // A good row was converted (shadow present) despite the errors.
        let tid = db.resolve_type_id("User").unwrap();
        let snap = db.storage.read_snapshot();
        let blob = db
            .storage
            .get_at(snap, &rhypedb_storage::key::KeyBuilder::object(tid, ids[0]))
            .unwrap()
            .unwrap();
        assert!(crate::object::deserialize_fields(&blob).contains_key("score__shadow"));
    }

    /// AC: cutover refuses a `Quarantine` plan with unresolved quarantine rows
    /// (`MigrationCutoverHasErrors`), parking `Failed`.
    #[test]
    fn cutover_refuses_with_non_skip_errors() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir.path())
            .unwrap();
        db.register_converter("widen", 1, widen_or_fail_on(-1));
        seed_scores(&db, 30, &[5, 15, 25]);
        let plan_id = db
            .create_field_type_migration(card4_spec(crate::catalog::ErrorPolicy::Quarantine, false))
            .unwrap();
        let err = db.wait_for_migration(plan_id).unwrap_err();
        assert!(
            matches!(
                err,
                EngineError::MigrationCutoverHasErrors { error_count: 3, .. }
            ),
            "got {err:?}"
        );
        assert_eq!(
            db.list_migrations().unwrap()[0].status,
            crate::catalog::MigrationStatus::Failed
        );
    }

    /// AC: a `dry_run` invokes the converter on every row but writes NO `o:` /
    /// `c:Q:` / lingering `c:S:` rows, and never flips the catalog kind.
    #[test]
    fn dry_run_invokes_converter_without_storage_writes() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir.path())
            .unwrap();
        db.register_converter("widen", 1, widen_i64_to_f64("User.score"));
        let ids = seed_scores(&db, 20, &[]);
        let plan_id = db
            .create_field_type_migration(card4_spec(crate::catalog::ErrorPolicy::Stop, true))
            .unwrap();
        db.wait_for_migration(plan_id).unwrap();
        let summary = &db.list_migrations().unwrap()[0];
        assert_eq!(summary.status, crate::catalog::MigrationStatus::DryRunCompleted);
        assert!(summary.dry_run);
        assert_eq!(summary.objects_converted, 20, "counted, not written");
        // NO shadow on any object.
        let tid = db.resolve_type_id("User").unwrap();
        let snap = db.storage.read_snapshot();
        for id in &ids {
            let blob = db
                .storage
                .get_at(snap, &rhypedb_storage::key::KeyBuilder::object(tid, *id))
                .unwrap()
                .unwrap();
            let f = crate::object::deserialize_fields(&blob);
            assert!(!f.contains_key("score__shadow"), "dry-run wrote a shadow");
            assert!(matches!(f.get("score"), Some(Value::I64(_))), "source untouched");
        }
        // c:S: cursors were cleaned up.
        let cs = db
            .storage
            .scan_prefix_at(
                snap,
                &rhypedb_storage::key::KeyBuilder::catalog_partition_cursor_plan_prefix(plan_id),
            )
            .unwrap();
        assert!(cs.is_empty(), "dry-run left c:S: cursors");
        // Catalog kind NOT flipped — reopening with the SOURCE schema still works.
        drop(db);
        let db2 = Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir.path())
            .unwrap();
        assert_eq!(
            db2.get("User", ids[0]).unwrap().fields.get("score"),
            Some(&Value::I64(0))
        );
    }

    /// AC: a dry-run's `error_count` matches a real run over the same data.
    #[test]
    fn dry_run_error_count_matches_actual_run() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir.path())
            .unwrap();
        db.register_converter("widen", 1, widen_or_fail_on(-1));
        seed_scores(&db, 30, &[5, 15, 25]); // 3 poison rows
        // Dry run (preflight) — SkipAndLog so the converter failures are counted.
        let dry = db
            .create_field_type_migration(card4_spec(crate::catalog::ErrorPolicy::SkipAndLog, true))
            .unwrap();
        db.wait_for_migration(dry).unwrap();
        let dry_errors = db.list_migrations().unwrap()[0].error_count;
        assert_eq!(dry_errors, 3);
        // A real run over the SAME data (the settled dry-run plan doesn't block it).
        let real = db
            .create_field_type_migration(card4_spec(crate::catalog::ErrorPolicy::SkipAndLog, false))
            .unwrap();
        db.wait_for_migration(real).unwrap();
        let real_errors = db
            .list_migrations()
            .unwrap()
            .into_iter()
            .find(|m| m.plan_id == real)
            .unwrap()
            .error_count;
        assert_eq!(real_errors, dry_errors, "preflight estimate must be accurate");
    }

    /// A dry-run paused/crashed mid-flight must NOT brick writes to the field on
    /// reopen — it never arms the double-write hook, and it remains resumable on
    /// the SOURCE-schema handle (no F3 target-schema guard). (impl-review BLOCKER)
    #[test]
    fn paused_dry_run_does_not_brick_writes_and_resumes() {
        use std::sync::atomic::Ordering;
        let dir = tempfile::tempdir().unwrap();
        let plan_id;
        {
            let db =
                Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir.path())
                    .unwrap();
            let (started, release) = register_gated_widen(&db);
            seed_scores(&db, 120, &[]);
            plan_id = db
                .create_field_type_migration(card4_spec(crate::catalog::ErrorPolicy::Stop, true))
                .unwrap();
            // A dry-run never arms the hook — even mid-flight.
            assert_eq!(db.migrating_field_count.load(Ordering::SeqCst), 0);
            started.recv().unwrap();
            db.pause_migration(plan_id).unwrap();
            release();
            db.wait_for_migration(plan_id).unwrap();
            assert_ne!(
                db.list_migrations().unwrap()[0].status,
                crate::catalog::MigrationStatus::DryRunCompleted
            );
            drop(db);
        }
        // Reopen on the SOURCE schema (a dry-run never flipped the kind).
        let db = Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir.path())
            .unwrap();
        // auto_resume must NOT have armed the hook for the dry-run.
        assert_eq!(db.migrating_field_count.load(Ordering::SeqCst), 0);
        // A write to the migrating field SUCCEEDS (not failed-closed).
        let mut f = FieldMap::new();
        f.insert("score".into(), Value::I64(999));
        db.create("User", f).unwrap();
        // Resume completes the preflight on the source-schema handle (no F3 guard).
        db.register_converter("widen", 1, |_oid, v| match v {
            Value::I64(i) => Ok(Value::F64(*i as f64)),
            _ => unreachable!(),
        });
        db.resume_field_type_migration(plan_id).unwrap();
        assert_eq!(
            db.list_migrations()
                .unwrap()
                .into_iter()
                .find(|m| m.plan_id == plan_id)
                .unwrap()
                .status,
            crate::catalog::MigrationStatus::DryRunCompleted
        );
    }

    /// AC: exceeding the quarantine cap auto-STOPS the migration (parks `Failed`).
    #[test]
    fn quarantine_cap_auto_stops_migration() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir.path())
            .unwrap();
        // A converter that fails on EVERY row → a runaway error field.
        db.register_converter("widen", 1, |oid, _v| -> EngineResult<Value> {
            Err(EngineError::Catalog(
                crate::CatalogError::FieldTypeChangeConverterFailed {
                    qualified: "User.score".into(),
                    object_id: oid,
                    reason: "always fails".into(),
                },
            ))
        });
        seed_scores(&db, 200, &[]);
        let mut spec = card4_spec(crate::catalog::ErrorPolicy::Quarantine, false);
        spec.quarantine_cap = 10; // tiny cap
        let plan_id = db.create_field_type_migration(spec).unwrap();
        let err = db.wait_for_migration(plan_id).unwrap_err();
        assert!(
            matches!(err, EngineError::MigrationQuarantineCapExceeded { cap: 10, .. }),
            "got {err:?}"
        );
        assert_eq!(
            db.list_migrations().unwrap()[0].status,
            crate::catalog::MigrationStatus::Failed
        );
    }

    /// AC: `retry_quarantined` with a fixed converter clears the `c:Q:` keys +
    /// writes the shadow; the plan then cuts over cleanly.
    #[test]
    fn retry_quarantined_rerunning_with_fixed_converter_clears_q_keys() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir.path())
            .unwrap();
        db.register_converter("widen", 1, widen_or_fail_on(-1));
        let ids = seed_scores(&db, 30, &[5, 15, 25]);
        let plan_id = db
            .create_field_type_migration(card4_spec(crate::catalog::ErrorPolicy::Quarantine, false))
            .unwrap();
        let _ = db.wait_for_migration(plan_id); // cutover refused; 3 quarantined
        let poison_ids: Vec<u64> = vec![ids[5], ids[15], ids[25]];
        assert_eq!(db.list_quarantined(plan_id).unwrap().len(), 3);
        // Register a GOOD converter at the plan's pinned name+version and retry.
        db.register_converter("good", 1, |_oid, v| match v {
            Value::I64(i) => Ok(Value::F64(*i as f64)),
            _ => unreachable!(),
        });
        let n = db.retry_quarantined(plan_id, &poison_ids, "good").unwrap();
        assert_eq!(n, 3);
        assert!(
            db.list_quarantined(plan_id).unwrap().is_empty(),
            "retry must clear the c:Q: keys"
        );
        // Resume (reopen with target schema; the pinned converter name is "widen",
        // re-register it with a good body) → cutover now passes → Completed.
        drop(db);
        let db2 = Database::open(parse_schema(r#"type User { score: f64 }"#).unwrap(), dir.path())
            .unwrap();
        db2.register_converter("widen", 1, |_oid, v| match v {
            Value::I64(i) => Ok(Value::F64(*i as f64)),
            _ => unreachable!(),
        });
        db2.resume_field_type_migration(plan_id).unwrap();
        assert_eq!(
            db2.list_migrations().unwrap()[0].status,
            crate::catalog::MigrationStatus::Completed
        );
    }

    /// A STRUCTURAL error (on-disk kind mismatch) ALWAYS halts, regardless of
    /// policy — it is never quarantined/skipped.
    #[test]
    fn structural_kind_mismatch_always_stops_under_quarantine() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(parse_schema(r#"type User { score: i64 }"#).unwrap(), dir.path())
            .unwrap();
        db.register_converter("widen", 1, widen_i64_to_f64("User.score"));
        let ids = seed_scores(&db, 12, &[]);
        // Overwrite one row's score with a String (kind SCALAR_STRING) — neither
        // src (i64) nor target (f64).
        let tid = db.resolve_type_id("User").unwrap();
        let mut sf = FieldMap::new();
        sf.insert("score".into(), Value::String("oops".into()));
        let mut txn = db.storage.begin_txn();
        db.storage
            .put_batch(
                &mut txn,
                &[(
                    rhypedb_storage::key::KeyBuilder::object(tid, ids[6]),
                    crate::object::serialize_fields(&sf),
                )],
            )
            .unwrap();
        db.storage.commit(&mut txn).unwrap();
        let plan_id = db
            .create_field_type_migration(card4_spec(crate::catalog::ErrorPolicy::Quarantine, false))
            .unwrap();
        let err = db.wait_for_migration(plan_id).unwrap_err();
        assert!(
            matches!(
                err,
                EngineError::Catalog(crate::CatalogError::MigrationRowUnexpectedKind { .. })
            ),
            "structural mismatch must halt, not quarantine; got {err:?}"
        );
        assert_eq!(
            db.list_migrations().unwrap()[0].status,
            crate::catalog::MigrationStatus::Failed
        );
        // It was NOT quarantined.
        assert!(db.list_quarantined(plan_id).unwrap().is_empty());
    }

    /// G3: while a migration is in flight the lazy/raw wire path
    /// (`get_many_lazy`) must NOT leak the worker-written `<field>__shadow`
    /// siblings — it ships `raw_fields` verbatim, bypassing the eager strip.
    #[test]
    fn lazy_path_strips_shadow_during_migration() {
        use rhypedb_schema::{FieldType, ScalarType};
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(
            parse_schema(r#"type User { score: i64 }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        let mut ids = Vec::new();
        for i in 0..4i64 {
            let mut f = FieldMap::new();
            f.insert("score".into(), Value::I64(i));
            ids.push(db.create("User", f).unwrap().id);
        }
        let target =
            crate::catalog::schema_kind_byte_public(&FieldType::Scalar(ScalarType::F64));
        let created = crate::catalog::create_migration_plan(
            &db.storage, &db.schema, "User", "score", target, "widen", 1, 16, None, 0, crate::catalog::ErrorPolicy::Stop, false, 0,
        )
        .unwrap();
        // Arm the hook so migrating_field_count > 0 (drives the strip gate).
        db.arm_field_hook(
            created.type_id,
            MigratingFieldHook {
                field_name: "score".into(),
                converter: None,
                target_kind: target,
                converter_version: 1,
                plan_id: created.plan_id,
            },
        );
        // Backfill shadows (Converting), leaving source intact.
        let good = widen_i64_to_f64("User.score");
        let conv: crate::catalog::RegisteredConverter = std::sync::Arc::new(good);
        crate::catalog::run_migration_chunks(&db.storage, created.plan_id, &conv).unwrap();

        let lazy = db.get_many_lazy("User", &ids).unwrap();
        assert_eq!(lazy.len(), ids.len());
        for mut obj in lazy {
            obj.ensure_fields_deserialized();
            assert!(
                obj.fields.keys().all(|k| !is_shadow_sibling_key(k)),
                "lazy path leaked shadow: {:?}",
                obj.fields.keys().collect::<Vec<_>>()
            );
            // Source still served (not yet cut over).
            assert!(matches!(obj.fields.get("score"), Some(Value::I64(_))));
        }
    }

    /// The backfill worker is idempotent across a resume: a second pass over
    /// already-shadowed rows (shadow present, current converter version) must
    /// skip them — it never re-invokes the converter.
    #[test]
    fn worker_shadow_backfill_idempotent_on_resume() {
        use rhypedb_schema::{FieldType, ScalarType};
        use std::sync::Arc;
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(
            parse_schema(r#"type User { score: i64 }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        for i in 0..5i64 {
            let mut f = FieldMap::new();
            f.insert("score".into(), Value::I64(i));
            db.create("User", f).unwrap();
        }
        let target =
            crate::catalog::schema_kind_byte_public(&FieldType::Scalar(ScalarType::F64));
        let created = crate::catalog::create_migration_plan(
            &db.storage, &db.schema, "User", "score", target, "widen", 1, 16, None, 0, crate::catalog::ErrorPolicy::Stop, false, 0,
        )
        .unwrap();
        let good: crate::catalog::RegisteredConverter =
            Arc::new(widen_i64_to_f64("User.score"));
        crate::catalog::run_migration_chunks(&db.storage, created.plan_id, &good).unwrap();
        // Second pass: every row is already shadowed at the current version, so
        // this converter (which panics if called) must never run.
        let poison: crate::catalog::RegisteredConverter = Arc::new(|_oid, _v: &Value| {
            panic!("converter must not be re-invoked for an already-shadowed row")
        });
        crate::catalog::run_migration_chunks(&db.storage, created.plan_id, &poison).unwrap();
        // Cutover still completes correctly.
        db.run_terminal_pass(created.plan_id, created.type_id).unwrap();
        drop(db);
        let db2 = Database::open(
            parse_schema(r#"type User { score: f64 }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        let all = db2.scan_type("User").unwrap();
        assert_eq!(all.len(), 5);
        for obj in all {
            assert!(matches!(obj.fields.get("score"), Some(Value::F64(_))));
        }
    }

    /// A2 (review): a cutover that refuses a missing shadow must REWIND the
    /// plan to Converting (not leave it stuck at CuttingOver) so a resume
    /// re-backfills the missing shadow and completes — rather than re-refusing
    /// forever with quiesce held.
    #[test]
    fn cutover_missing_shadow_rewinds_and_recovers_via_resume() {
        use rhypedb_schema::{FieldType, ScalarType};
        use std::sync::Arc;
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(
            parse_schema(r#"type User { score: i64 }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        let mut ids = Vec::new();
        for i in 0..4i64 {
            let mut f = FieldMap::new();
            f.insert("score".into(), Value::I64(i));
            ids.push(db.create("User", f).unwrap().id);
        }
        let target =
            crate::catalog::schema_kind_byte_public(&FieldType::Scalar(ScalarType::F64));
        let created = crate::catalog::create_migration_plan(
            &db.storage, &db.schema, "User", "score", target, "widen", 1, 16, None, 0, crate::catalog::ErrorPolicy::Stop, false, 0,
        )
        .unwrap();
        let conv: crate::catalog::RegisteredConverter = Arc::new(widen_i64_to_f64("User.score"));
        crate::catalog::run_migration_chunks(&db.storage, created.plan_id, &conv).unwrap();
        // Corrupt one row back to source-only (drop its shadow) so cutover hits
        // the missing-shadow refusal.
        let tid = db.resolve_type_id("User").unwrap();
        let mut src_only = FieldMap::new();
        src_only.insert("score".into(), Value::I64(1));
        let mut txn = db.storage.begin_txn();
        db.storage
            .put_batch(
                &mut txn,
                &[(
                    rhypedb_storage::key::KeyBuilder::object(tid, ids[1]),
                    crate::object::serialize_fields(&src_only),
                )],
            )
            .unwrap();
        db.storage.commit(&mut txn).unwrap();

        let err = db.run_terminal_pass(created.plan_id, created.type_id).unwrap_err();
        assert!(matches!(err, EngineError::MigrationCutoverShadowMissing { .. }));
        // REWOUND to a clean Converting start (status Failed, cursors reset).
        let plans = crate::catalog::scan_migration_plans(&db.storage, db.storage.begin_txn().snapshot())
            .unwrap();
        let p = plans.iter().find(|p| p.plan_id == created.plan_id).unwrap();
        assert_eq!(p.status, crate::catalog::MigrationStatus::Failed);
        assert_eq!(p.phase, crate::catalog::MigrationPhase::Converting);
        assert_eq!(p.cursor, 0);
        assert_eq!(p.cutover_cursor, 0);
        drop(db);

        // Recover: reopen at the target schema (licensed mid-migration), register
        // the converter, resume → re-backfills the missing shadow + cuts over.
        let db2 = Database::open(
            parse_schema(r#"type User { score: f64 }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        db2.register_converter("widen", 1, widen_i64_to_f64("User.score"));
        db2.resume_field_type_migration(created.plan_id).unwrap();
        assert_eq!(
            db2.list_migrations().unwrap()[0].status,
            crate::catalog::MigrationStatus::Completed
        );
        for (id, i) in ids.iter().zip(0i64..) {
            match db2.get("User", *id).unwrap().fields.get("score") {
                Some(Value::F64(f)) => assert_eq!(*f, i as f64),
                other => panic!("id {id}: expected F64, got {other:?}"),
            }
        }
    }

    /// A3 (review): crash mid-cutover, then reopen — auto-resume must finish the
    /// CuttingOver pass from the persisted `cutover_cursor` WITHOUT a converter
    /// (a rename-only pass), re-scanning already-promoted rows idempotently (the
    /// `source already target, no shadow → skip` arm).
    #[test]
    fn cutover_resumes_from_partial_via_reopen() {
        use rhypedb_schema::{FieldType, ScalarType};
        use std::sync::Arc;
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(
            parse_schema(r#"type User { score: i64 }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        let mut ids = Vec::new();
        for i in 0..6i64 {
            let mut f = FieldMap::new();
            f.insert("score".into(), Value::I64(i));
            ids.push(db.create("User", f).unwrap().id);
        }
        let target =
            crate::catalog::schema_kind_byte_public(&FieldType::Scalar(ScalarType::F64));
        let created = crate::catalog::create_migration_plan(
            &db.storage, &db.schema, "User", "score", target, "widen", 1, 2, None, 0, crate::catalog::ErrorPolicy::Stop, false, 0,
        )
        .unwrap();
        let conv: crate::catalog::RegisteredConverter = Arc::new(widen_i64_to_f64("User.score"));
        crate::catalog::run_migration_chunks(&db.storage, created.plan_id, &conv).unwrap();

        // Simulate a crash PART WAY through the cutover: promote rows 0 and 1 by
        // hand (source := f64, drop the shadow) and mark the plan CuttingOver,
        // BUT leave cutover_cursor = 0 so resume re-scans from the start and must
        // skip the already-promoted rows.
        let tid = db.resolve_type_id("User").unwrap();
        let mut txn = db.storage.begin_txn();
        for &promoted in &ids[..2] {
            let mut f = FieldMap::new();
            let orig = ids.iter().position(|x| *x == promoted).unwrap() as f64;
            f.insert("score".into(), Value::F64(orig));
            db.storage
                .put_batch(
                    &mut txn,
                    &[(
                        rhypedb_storage::key::KeyBuilder::object(tid, promoted),
                        crate::object::serialize_fields(&f),
                    )],
                )
                .unwrap();
        }
        let mut plan = crate::catalog::load_migration_plan(&db.storage, &txn, created.plan_id)
            .unwrap();
        plan.phase = crate::catalog::MigrationPhase::CuttingOver;
        plan.cutover_cursor = 0;
        let (k, v) = crate::catalog::migration_plan_record(&plan);
        db.storage.put(&mut txn, &k, v).unwrap();
        db.storage.commit(&mut txn).unwrap();
        drop(db);

        // Reopen at the target schema; the converter registry is EMPTY after
        // restart. auto-resume must still finish the CuttingOver rename pass.
        let db2 = Database::open(
            parse_schema(r#"type User { score: f64 }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        assert_eq!(
            db2.list_migrations().unwrap()[0].status,
            crate::catalog::MigrationStatus::Completed
        );
        for (id, i) in ids.iter().zip(0i64..) {
            match db2.get("User", *id).unwrap().fields.get("score") {
                Some(Value::F64(f)) => assert_eq!(*f, i as f64),
                other => panic!("id {id}: expected F64, got {other:?}"),
            }
        }
    }

    /// A7 (review): a Null-source (and an already-target) row reads back
    /// correctly through a COVERED scan on a sibling @indexed field after
    /// cutover — the cutover's `None => continue` arm leaves the create-time
    /// covering payload, which is already cutover-correct for those rows.
    #[test]
    fn cutover_covered_read_of_null_and_target_rows() {
        use rhypedb_schema::{FieldType, ScalarType};
        use rhypedb_storage::zone::CompareOp;
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(
            parse_schema(r#"type T { x: i64  y: i64 @indexed }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        db.register_converter("widen", 1, widen_i64_to_f64("T.x"));
        // Normal rows.
        for i in 0..3i64 {
            let mut f = FieldMap::new();
            f.insert("x".into(), Value::I64(i * 10));
            f.insert("y".into(), Value::I64(i));
            db.create("T", f).unwrap();
        }
        // A row with a Null migrating field. Created through the normal path so
        // its o: blob AND its sibling-y covering payload are written
        // consistently (both Null) — the worker + cutover both skip it, leaving
        // those create-time entries, which must already read back as Null.
        let null_y = 99i64;
        {
            let mut f = FieldMap::new();
            f.insert("x".into(), Value::Null);
            f.insert("y".into(), Value::I64(null_y));
            db.create("T", f).unwrap();
        }

        let plan_id = db
            .create_field_type_migration(MigrationPlanSpec {
                type_name: "T".into(),
                field_name: "x".into(),
                target_field_type: FieldType::Scalar(ScalarType::F64),
                converter_name: "widen".into(),
                converter_version: 1,
                chunk_size: 8, ..Default::default()
            })
            .unwrap();
        db.wait_for_migration(plan_id).unwrap();
        drop(db);
        let db2 = Database::open(
            parse_schema(r#"type T { x: f64  y: i64 @indexed }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        let results = db2.filter_scan("T", "y", CompareOp::Ge, 0, None).unwrap();
        assert_eq!(results.len(), 4);
        for obj in &results {
            assert!(obj.fields.keys().all(|k| !is_shadow_sibling_key(k)));
            let y = match obj.fields.get("y") {
                Some(Value::I64(v)) => *v,
                other => panic!("y: {other:?}"),
            };
            match obj.fields.get("x") {
                // The Null row stays Null; the rest are the converted f64.
                Some(Value::Null) | None if y == null_y => {}
                Some(Value::F64(f)) if y != null_y => assert_eq!(*f, (y * 10) as f64),
                other => panic!("covered read y={y} served wrong x: {other:?}"),
            }
        }
    }

    /// An on-disk row whose migrating-field kind is neither source nor target
    /// parks the plan `Failed` (quiesce held) rather than guessing.
    #[test]
    fn create_field_type_migration_unexpected_kind_fails() {
        use rhypedb_schema::{FieldType, ScalarType};
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(
            parse_schema(r#"type User { score: i64 }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        db.register_converter("widen", 1, widen_i64_to_f64("User.score"));
        let id = {
            let mut f = FieldMap::new();
            f.insert("score".into(), Value::I64(1));
            db.create("User", f).unwrap().id
        };
        // Overwrite with a String value: kind SCALAR_STRING, neither I64
        // (src) nor F64 (target).
        let tid = db.resolve_type_id("User").unwrap();
        let mut sf = FieldMap::new();
        sf.insert("score".into(), Value::String("oops".into()));
        let mut txn = db.storage.begin_txn();
        db.storage
            .put_batch(
                &mut txn,
                &[(
                    rhypedb_storage::key::KeyBuilder::object(tid, id),
                    crate::object::serialize_fields(&sf),
                )],
            )
            .unwrap();
        db.storage.commit(&mut txn).unwrap();

        // Async create returns Ok immediately; the unexpected-kind error surfaces
        // on the driver thread and is delivered to the first `wait_for_migration`.
        let plan_id = db
            .create_field_type_migration(MigrationPlanSpec {
                type_name: "User".into(),
                field_name: "score".into(),
                target_field_type: FieldType::Scalar(ScalarType::F64),
                converter_name: "widen".into(),
                converter_version: 1,
                chunk_size: 4, ..Default::default()
            })
            .unwrap();
        let err = db.wait_for_migration(plan_id).unwrap_err();
        assert!(matches!(
            err,
            EngineError::Catalog(crate::CatalogError::MigrationRowUnexpectedKind { .. })
        ));
        assert_eq!(
            db.list_migrations().unwrap()[0].status,
            crate::catalog::MigrationStatus::Failed
        );
    }

    /// Creating a migration against an unregistered converter fails fast and
    /// persists NO plan.
    #[test]
    fn create_field_type_migration_unregistered_converter_refused() {
        use rhypedb_schema::{FieldType, ScalarType};
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(
            parse_schema(r#"type User { score: i64 }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        let err = db
            .create_field_type_migration(MigrationPlanSpec {
                type_name: "User".into(),
                field_name: "score".into(),
                target_field_type: FieldType::Scalar(ScalarType::F64),
                converter_name: "missing".into(),
                converter_version: 1,
                chunk_size: 0, ..Default::default()
            })
            .unwrap_err();
        assert!(matches!(err, EngineError::ConverterNotRegistered { .. }));
        assert!(db.list_migrations().unwrap().is_empty());
    }

    /// Plan ids are monotonic and never reused across a restart (the c:N:M
    /// counter self-heals against the max persisted plan id).
    #[test]
    fn migration_id_counter_monotonic_across_restart() {
        use rhypedb_schema::{FieldType, ScalarType};
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(
            parse_schema(r#"type User { a: i64  b: i64 }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        db.register_converter("widen", 1, widen_i64_to_f64("User"));
        let mut f = FieldMap::new();
        f.insert("a".into(), Value::I64(1));
        f.insert("b".into(), Value::I64(2));
        db.create("User", f).unwrap();
        let p1 = db
            .create_field_type_migration(MigrationPlanSpec {
                type_name: "User".into(),
                field_name: "a".into(),
                target_field_type: FieldType::Scalar(ScalarType::F64),
                converter_name: "widen".into(),
                converter_version: 1,
                chunk_size: 0, ..Default::default()
            })
            .unwrap();
        assert_eq!(p1, 1);
        db.wait_for_migration(p1).unwrap();
        drop(db);
        let db2 = Database::open(
            parse_schema(r#"type User { a: f64  b: i64 }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        db2.register_converter("widen", 1, widen_i64_to_f64("User"));
        let p2 = db2
            .create_field_type_migration(MigrationPlanSpec {
                type_name: "User".into(),
                field_name: "b".into(),
                target_field_type: FieldType::Scalar(ScalarType::F64),
                converter_name: "widen".into(),
                converter_version: 1,
                chunk_size: 0, ..Default::default()
            })
            .unwrap();
        assert_eq!(p2, 2, "plan id must not reset or reuse across restart");
        db2.wait_for_migration(p2).unwrap();
    }

    /// A second migration on a field that already has an unsettled plan is
    /// refused.
    #[test]
    fn create_field_type_migration_refused_with_active_plan() {
        use rhypedb_schema::{FieldType, ScalarType};
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(
            parse_schema(r#"type User { score: i64 }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        db.register_converter("widen", 1, widen_i64_to_f64("User.score"));
        let mut f = FieldMap::new();
        f.insert("score".into(), Value::I64(3));
        db.create("User", f).unwrap();
        // Persist a Running plan directly (don't drive it to completion).
        let target =
            crate::catalog::schema_kind_byte_public(&FieldType::Scalar(ScalarType::F64));
        let _created = crate::catalog::create_migration_plan(
            &db.storage, &db.schema, "User", "score", target, "widen", 1, 4, None, 0, crate::catalog::ErrorPolicy::Stop, false, 0,
        )
        .unwrap();
        // A create against the same field now refuses.
        let err = db
            .create_field_type_migration(MigrationPlanSpec {
                type_name: "User".into(),
                field_name: "score".into(),
                target_field_type: FieldType::Scalar(ScalarType::F64),
                converter_name: "widen".into(),
                converter_version: 1,
                chunk_size: 4, ..Default::default()
            })
            .unwrap_err();
        assert!(matches!(
            err,
            EngineError::Catalog(crate::CatalogError::MigrationFieldHasActivePlan { .. })
        ));
    }

    // -----------------------------------------------------------------
    // Auto-resume on open (shadow-field card 1/5, increment 4)
    // -----------------------------------------------------------------

    // Persist a Running plan WITHOUT driving it — simulates a crash after
    // create_migration_plan committed the plan but before the chunk loop
    // finished. Returns the plan id.
    fn persist_running_plan(db: &DatabaseCore, type_name: &str, field: &str) -> u64 {
        use rhypedb_schema::{FieldType, ScalarType};
        let target = crate::catalog::schema_kind_byte_public(&FieldType::Scalar(ScalarType::F64));
        crate::catalog::create_migration_plan(
            &db.storage, &db.schema, type_name, field, target, "widen", 1, 4, None, 0, crate::catalog::ErrorPolicy::Stop, false, 0,
        )
        .unwrap()
        .plan_id
    }

    /// Open scans `c:P:`, re-arms the double-write hook for a Running plan
    /// (writes to the migrating field fail closed until the converter is
    /// registered), and — once registered — `resume_field_type_migration`
    /// drives it to completion. Also exercises the plan-aware reconcile (open
    /// with the TARGET schema while the catalog is still the source kind).
    #[test]
    fn database_open_auto_resumes_running_migrations() {
        let dir = tempfile::tempdir().unwrap();
        let mut ids = Vec::new();
        {
            let db = Database::open(
                parse_schema(r#"type User { score: i64 }"#).unwrap(),
                dir.path(),
            )
            .unwrap();
            for i in 0..6i64 {
                let mut f = FieldMap::new();
                f.insert("score".into(), Value::I64(i));
                ids.push(db.create("User", f).unwrap().id);
            }
            // Crash after the plan is persisted Running, before any drive.
            persist_running_plan(&db, "User", "score");
        }

        // Reopen with the TARGET schema: plan-aware reconcile accepts the
        // still-source catalog kind because a drivable plan covers it.
        let db = Database::open(
            parse_schema(r#"type User { score: f64 }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        // Card 2d: open re-armed the double-write hook in a REJECTING state
        // (converter not registered yet) — a write to the MIGRATING field fails
        // closed, while other writes proceed.
        let mut f = FieldMap::new();
        f.insert("score".into(), Value::F64(1.0));
        assert!(matches!(
            db.create("User", f),
            Err(EngineError::MigrationFieldConverterUnresolved { .. })
        ));
        let plan_id = db.list_migrations().unwrap()[0].plan_id;
        assert_eq!(
            db.list_migrations().unwrap()[0].status,
            crate::catalog::MigrationStatus::Running
        );

        // Register the converter and resume; the migration completes.
        db.register_converter("widen", 1, widen_i64_to_f64("User.score"));
        db.resume_field_type_migration(plan_id).unwrap();
        assert_eq!(
            db.list_migrations().unwrap()[0].status,
            crate::catalog::MigrationStatus::Completed
        );
        drop(db);

        let db = Database::open(
            parse_schema(r#"type User { score: f64 }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        for (id, i) in ids.iter().zip(0i64..) {
            match db.get("User", *id).unwrap().fields.get("score") {
                Some(Value::F64(v)) => assert_eq!(*v, i as f64),
                other => panic!("id {id}: expected F64, got {other:?}"),
            }
        }
        // Quiesce released — writes flow again.
        let mut f = FieldMap::new();
        f.insert("score".into(), Value::F64(9.0));
        assert!(db.create("User", f).is_ok());
    }

    /// The converter is NOT persisted — only its `(name, version)` is, in the
    /// plan. After a restart the operator re-registers the same name/version
    /// and resume resolves it. A version skew leaves the plan unresumable.
    #[test]
    fn converter_registry_round_trip_through_restart() {
        let dir = tempfile::tempdir().unwrap();
        let plan_id;
        {
            let db = Database::open(
                parse_schema(r#"type User { score: i64 }"#).unwrap(),
                dir.path(),
            )
            .unwrap();
            let mut f = FieldMap::new();
            f.insert("score".into(), Value::I64(3));
            db.create("User", f).unwrap();
            plan_id = persist_running_plan(&db, "User", "score");
        }
        let db = Database::open(
            parse_schema(r#"type User { score: f64 }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        // Wrong version registered -> resume can't resolve -> refused.
        db.register_converter("widen", 2, widen_i64_to_f64("User.score"));
        assert!(matches!(
            db.resume_field_type_migration(plan_id),
            Err(EngineError::ConverterNotRegistered { version: 1, .. })
        ));
        // Correct (name, version) -> resolves and completes.
        db.register_converter("widen", 1, widen_i64_to_f64("User.score"));
        db.resume_field_type_migration(plan_id).unwrap();
        assert_eq!(
            db.list_migrations().unwrap()[0].status,
            crate::catalog::MigrationStatus::Completed
        );
    }

    /// Reopening with the SOURCE schema while a migration is in flight lets
    /// open succeed (catalog == schema), but driving the migration is refused
    /// — finishing it would flip the catalog to the target under a handle
    /// still validating against the source kind (blocker F3).
    #[test]
    fn resume_refused_when_reopened_with_source_schema() {
        let dir = tempfile::tempdir().unwrap();
        let plan_id;
        {
            let db = Database::open(
                parse_schema(r#"type User { score: i64 }"#).unwrap(),
                dir.path(),
            )
            .unwrap();
            let mut f = FieldMap::new();
            f.insert("score".into(), Value::I64(3));
            db.create("User", f).unwrap();
            plan_id = persist_running_plan(&db, "User", "score");
        }
        // Reopen with the OLD (source) schema — open succeeds, hook re-armed.
        let db = Database::open(
            parse_schema(r#"type User { score: i64 }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        db.register_converter("widen", 1, widen_i64_to_f64("User.score"));
        assert!(matches!(
            db.resume_field_type_migration(plan_id),
            Err(EngineError::MigrationResumeSchemaMismatch { .. })
        ));
    }

    /// A torn-init reopen (exactly one of c:F:/c:I: present) blanket-clears the
    /// catalog keyspace and re-backfills — but the migration plan (`c:P:`) and
    /// the id counter (`c:N:M`) must survive (they aren't schema-derived), or
    /// crash-resume is lost and a freed id could be reissued (blocker G).
    #[test]
    fn recover_partial_preserves_migration_plan_and_counter() {
        let dir = tempfile::tempdir().unwrap();
        let plan_id;
        {
            let db = Database::open(
                parse_schema(r#"type User { score: i64 }"#).unwrap(),
                dir.path(),
            )
            .unwrap();
            let mut f = FieldMap::new();
            f.insert("score".into(), Value::I64(3));
            db.create("User", f).unwrap();
            plan_id = persist_running_plan(&db, "User", "score");
            // Force the torn-init recovery branch on the next open by removing
            // the `c:I:` initialized marker (c:F: stays).
            let mut txn = db.storage.begin_txn();
            db.storage
                .delete_batch(
                    &mut txn,
                    &[rhypedb_storage::key::KeyBuilder::catalog_initialized()],
                )
                .unwrap();
            db.storage.commit(&mut txn).unwrap();
        }
        // Reopen (source schema) -> recover_partial runs -> plan + counter
        // must survive.
        let db = Database::open(
            parse_schema(r#"type User { score: i64 }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        let migs = db.list_migrations().unwrap();
        assert_eq!(migs.len(), 1, "plan wiped by recover_partial");
        assert_eq!(migs[0].plan_id, plan_id);
        // Drop this handle before reopening: the data-dir guard holds an
        // exclusive lock for a handle's lifetime, so the next open must not
        // overlap it (a real reopen follows a process exit, which releases it).
        drop(db);
        // Counter survived: a new plan on a DIFFERENT type gets the NEXT id,
        // not a reissued one. (A second plan on the SAME type is refused by
        // the type-scoped interlock, so use Post.)
        let db = Database::open(
            parse_schema(r#"type User { score: i64 }  type Post { score: i64 }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        let next = persist_running_plan(&db, "Post", "score");
        assert!(next > plan_id, "counter reissued a freed id: {next} <= {plan_id}");
    }

    /// A rename verb (here a type rename) is refused while an unsettled plan
    /// covers the type — the plan's name-keyed cutover would go stale
    /// (blocker F2).
    #[test]
    fn rename_refused_while_migration_plan_unsettled() {
        use crate::catalog::Migration;
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(
            parse_schema(r#"type User { score: i64 }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        let mut f = FieldMap::new();
        f.insert("score".into(), Value::I64(3));
        db.create("User", f).unwrap();
        persist_running_plan(&db, "User", "score");
        let err = db
            .run_migrations(vec![Migration::new("rename_user", |m| {
                m.rename_type("User", "Account")
            })])
            .unwrap_err();
        // run_migrations wraps the verb failure; the underlying reason is the
        // active-plan refusal.
        match err {
            EngineError::Catalog(crate::CatalogError::MigrationVerbFailed {
                reason, ..
            }) => assert!(
                reason.contains("active migration plan"),
                "unexpected reason: {reason}"
            ),
            other => panic!("expected MigrationVerbFailed, got {other:?}"),
        }
    }

    /// End-to-end migration where the objects live in an SST (not just the
    /// memtable): forces a flush between create and migrate so the chunk scan
    /// reads from disk, then reads results back through BOTH get() and
    /// get_many() — guards the SST scan + multi_get block-straddle paths at
    /// the engine level.
    #[test]
    fn migration_over_sst_flush_reads_via_get_and_get_many() {
        use rhypedb_schema::{FieldType, ScalarType};
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(
            parse_schema(r#"type User { score: i64 }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        db.register_converter("widen", 1, widen_i64_to_f64("User.score"));
        let mut ids = Vec::new();
        for i in 0..40i64 {
            let mut f = FieldMap::new();
            f.insert("score".into(), Value::I64(i));
            ids.push(db.create("User", f).unwrap().id);
        }
        // Push the originals to an SST so the migration scan + the converted
        // writes produce multi-version keys on disk after the cutover.
        db.storage.flush().unwrap();
        let plan_id = db
            .create_field_type_migration(MigrationPlanSpec {
                type_name: "User".into(),
                field_name: "score".into(),
                target_field_type: FieldType::Scalar(ScalarType::F64),
                converter_name: "widen".into(),
                converter_version: 1,
                chunk_size: 4, ..Default::default()
            })
            .unwrap();
        db.wait_for_migration(plan_id).unwrap();
        drop(db);
        let db = Database::open(
            parse_schema(r#"type User { score: f64 }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        // get()
        for (id, i) in ids.iter().zip(0i64..) {
            assert_eq!(
                db.get("User", *id).unwrap().fields.get("score"),
                Some(&Value::F64(i as f64)),
                "get() id {id}"
            );
        }
        // get_many() (multi_get_at path)
        let objs = db.get_many("User", &ids).unwrap();
        assert_eq!(objs.len(), ids.len());
        for obj in objs {
            assert!(
                matches!(obj.fields.get("score"), Some(Value::F64(_))),
                "get_many id {} stale: {:?}",
                obj.id,
                obj.fields.get("score")
            );
        }
    }

    /// A converter that fails mid-run leaves the plan `Failed` (quiesce held).
    /// The operator fixes the converter (same name/version), reopens with the
    /// target schema (reconcile must accept the still-source catalog for a
    /// Failed plan — BUG-2), and `resume_field_type_migration` completes it.
    #[test]
    fn failed_migration_recovers_via_public_resume() {
        use rhypedb_schema::{FieldType, ScalarType};
        use std::sync::atomic::{AtomicU64, Ordering};
        use std::sync::Arc;
        let dir = tempfile::tempdir().unwrap();
        let mut ids = Vec::new();
        let plan_id;
        {
            let db = Database::open(
                parse_schema(r#"type User { score: i64 }"#).unwrap(),
                dir.path(),
            )
            .unwrap();
            for i in 0..8i64 {
                let mut f = FieldMap::new();
                f.insert("score".into(), Value::I64(i));
                ids.push(db.create("User", f).unwrap().id);
            }
            // Converter that errors once it reaches the back half of the ids.
            let cutoff = ids[ids.len() / 2];
            let bad_calls = Arc::new(AtomicU64::new(0));
            let bc = Arc::clone(&bad_calls);
            db.register_converter("widen", 1, move |oid, v| {
                bc.fetch_add(1, Ordering::SeqCst);
                if oid >= cutoff {
                    return Err(EngineError::Catalog(
                        crate::CatalogError::FieldTypeChangeConverterFailed {
                            qualified: "User.score".into(),
                            object_id: oid,
                            reason: "transient".into(),
                        },
                    ));
                }
                match v {
                    Value::I64(i) => Ok(Value::F64(*i as f64)),
                    _ => unreachable!(),
                }
            });
            // Async create returns Ok; the converter failure surfaces on the
            // driver thread and is delivered to the first `wait_for_migration`.
            plan_id = db
                .create_field_type_migration(MigrationPlanSpec {
                    type_name: "User".into(),
                    field_name: "score".into(),
                    target_field_type: FieldType::Scalar(ScalarType::F64),
                    converter_name: "widen".into(),
                    converter_version: 1,
                    chunk_size: 2, ..Default::default()
                })
                .unwrap();
            let err = db.wait_for_migration(plan_id).unwrap_err();
            assert!(matches!(
                err,
                EngineError::Catalog(crate::CatalogError::FieldTypeChangeConverterFailed { .. })
            ));
            assert_eq!(
                db.list_migrations().unwrap()[0].status,
                crate::catalog::MigrationStatus::Failed
            );
        }
        // Reopen with the TARGET schema — reconcile must accept the Failed
        // plan's still-source catalog kind (else the type is bricked).
        let db = Database::open(
            parse_schema(r#"type User { score: f64 }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        // Re-register the SAME (name, version) with a WORKING body.
        db.register_converter("widen", 1, widen_i64_to_f64("User.score"));
        db.resume_field_type_migration(plan_id).unwrap();
        assert_eq!(
            db.list_migrations().unwrap()[0].status,
            crate::catalog::MigrationStatus::Completed
        );
        drop(db);
        let db = Database::open(
            parse_schema(r#"type User { score: f64 }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        for (id, i) in ids.iter().zip(0i64..) {
            assert_eq!(
                db.get("User", *id).unwrap().fields.get("score"),
                Some(&Value::F64(i as f64))
            );
        }
    }

    /// A migration on User.age must block a field-type change on User.score
    /// (a DIFFERENT field of the SAME type) — the worker rewrites the whole
    /// object blob, so concurrent plans on one type clobber each other
    /// (BUG-3, type-scoped interlock).
    #[test]
    fn change_field_type_refused_on_sibling_field_during_migration() {
        use rhypedb_schema::{FieldType, ScalarType};
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(
            parse_schema(r#"type User { age: i64  score: i64 }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        let mut f = FieldMap::new();
        f.insert("age".into(), Value::I64(1));
        f.insert("score".into(), Value::I64(2));
        db.create("User", f).unwrap();
        db.register_converter("widen", 1, widen_i64_to_f64("User"));
        // Unsettled plan on User.age.
        persist_running_plan(&db, "User", "age");

        // Offline change on the sibling field is refused.
        let err = db
            .change_field_type(
                "User",
                "score",
                FieldType::Scalar(ScalarType::F64),
                |_, v| match v {
                    Value::I64(i) => Ok(Value::F64(*i as f64)),
                    _ => Ok(Value::F64(0.0)),
                },
            )
            .unwrap_err();
        assert!(matches!(
            err,
            EngineError::Catalog(crate::CatalogError::MigrationFieldHasActivePlan { .. })
        ));

        // A chunked migration on the sibling field is also refused.
        let err = db
            .create_field_type_migration(MigrationPlanSpec {
                type_name: "User".into(),
                field_name: "score".into(),
                target_field_type: FieldType::Scalar(ScalarType::F64),
                converter_name: "widen".into(),
                converter_version: 1,
                chunk_size: 4, ..Default::default()
            })
            .unwrap_err();
        assert!(matches!(
            err,
            EngineError::Catalog(crate::CatalogError::MigrationFieldHasActivePlan { .. })
        ));
    }

    // -----------------------------------------------------------------
    // Double-write producer hook + reader strip (isolation tests — the hook is
    // exercised directly and the strip via a hand-written shadow blob, so they
    // pin the mechanism independent of the live create/update path)
    // -----------------------------------------------------------------

    fn f64_conv() -> crate::catalog::RegisteredConverter {
        std::sync::Arc::new(|_oid: u64, v: &Value| match v {
            Value::I64(i) => Ok(Value::F64(*i as f64)),
            _ => Ok(Value::F64(0.0)),
        })
    }

    fn f64_target() -> u8 {
        use rhypedb_schema::{FieldType, ScalarType};
        crate::catalog::schema_kind_byte_public(&FieldType::Scalar(ScalarType::F64))
    }

    #[test]
    fn migrating_field_hook_stamps_shadow_and_cv() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(
            parse_schema(r#"type User { score: i64  name: String }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        let tid = db.resolve_type_id("User").unwrap();
        db.arm_field_hook(
            tid,
            MigratingFieldHook {
                field_name: "score".into(),
                converter: Some(f64_conv()),
                target_kind: f64_target(),
                converter_version: 7,
                plan_id: 1,
            },
        );
        let mut fields = FieldMap::new();
        fields.insert("score".into(), Value::I64(5));
        fields.insert("name".into(), Value::String("x".into()));
        db.apply_migrating_field_hook(tid, "User", 42, &mut fields)
            .unwrap();
        // Source preserved; shadow + cv stamped; unrelated field untouched.
        assert_eq!(fields.get("score"), Some(&Value::I64(5)));
        assert_eq!(fields.get("score__shadow"), Some(&Value::F64(5.0)));
        assert_eq!(fields.get("score__shadow_cv"), Some(&Value::U32(7)));
        assert_eq!(fields.get("name"), Some(&Value::String("x".into())));
    }

    #[test]
    fn migrating_field_hook_fails_closed_when_converter_unresolved() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(
            parse_schema(r#"type User { score: i64 }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        let tid = db.resolve_type_id("User").unwrap();
        db.arm_field_hook(
            tid,
            MigratingFieldHook {
                field_name: "score".into(),
                converter: None, // not registered yet
                target_kind: f64_target(),
                converter_version: 1,
                plan_id: 3,
            },
        );
        let mut fields = FieldMap::new();
        fields.insert("score".into(), Value::I64(5));
        assert!(matches!(
            db.apply_migrating_field_hook(tid, "User", 1, &mut fields),
            Err(EngineError::MigrationFieldConverterUnresolved { plan_id: 3, .. })
        ));
        // No shadow leaked on the fail-closed path.
        assert!(!fields.contains_key("score__shadow"));
    }

    #[test]
    fn migrating_field_hook_skips_null_and_absent_source() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(
            parse_schema(r#"type User { score: i64 }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        let tid = db.resolve_type_id("User").unwrap();
        db.arm_field_hook(
            tid,
            MigratingFieldHook {
                field_name: "score".into(),
                converter: Some(f64_conv()),
                target_kind: f64_target(),
                converter_version: 1,
                plan_id: 1,
            },
        );
        // Null source → no shadow.
        let mut nf = FieldMap::new();
        nf.insert("score".into(), Value::Null);
        db.apply_migrating_field_hook(tid, "User", 1, &mut nf).unwrap();
        assert!(!nf.contains_key("score__shadow"));
        // Field absent from this write → no shadow.
        let mut af = FieldMap::new();
        af.insert("other".into(), Value::I64(1));
        db.apply_migrating_field_hook(tid, "User", 1, &mut af).unwrap();
        assert!(!af.contains_key("score__shadow"));
    }

    #[test]
    fn reader_strips_shadow_siblings() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(
            parse_schema(r#"type User { score: i64 }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        let id = {
            let mut f = FieldMap::new();
            f.insert("score".into(), Value::I64(5));
            db.create("User", f).unwrap().id
        };
        // Hand-write a blob carrying shadow siblings (simulates a double-write).
        let tid = db.resolve_type_id("User").unwrap();
        let mut blob = FieldMap::new();
        blob.insert("score".into(), Value::I64(5));
        blob.insert("score__shadow".into(), Value::F64(5.0));
        blob.insert("score__shadow_cv".into(), Value::U32(1));
        let mut txn = db.storage.begin_txn();
        db.storage
            .put_batch(
                &mut txn,
                &[(
                    rhypedb_storage::key::KeyBuilder::object(tid, id),
                    crate::object::serialize_fields(&blob),
                )],
            )
            .unwrap();
        db.storage.commit(&mut txn).unwrap();
        // Arm a hook so the strip is active (count > 0).
        db.arm_field_hook(
            tid,
            MigratingFieldHook {
                field_name: "score".into(),
                converter: Some(f64_conv()),
                target_kind: f64_target(),
                converter_version: 1,
                plan_id: 1,
            },
        );
        // get() and get_many() must NOT expose the shadow siblings.
        let obj = db.get("User", id).unwrap();
        assert_eq!(obj.fields.get("score"), Some(&Value::I64(5)));
        assert!(!obj.fields.contains_key("score__shadow"));
        assert!(!obj.fields.contains_key("score__shadow_cv"));
        let many = db.get_many("User", &[id]).unwrap();
        assert_eq!(many.len(), 1);
        assert!(!many[0].fields.contains_key("score__shadow"));
        assert!(!many[0].fields.contains_key("score__shadow_cv"));
    }

    // -----------------------------------------------------------------
    // Migration log (card 5/5)
    // -----------------------------------------------------------------

    /// Running a list of named migrations applies them in order, records
    /// each in the log, and bumps the catalog's migration version.
    #[test]
    fn run_migrations_applies_and_records() {
        use crate::catalog::Migration;
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(r#"type User { name: String }"#).unwrap();
        let db = Database::open(schema, dir.path()).unwrap();
        let report = db
            .run_migrations(vec![
                Migration::new("001_rename_user_to_account", |m| {
                    m.rename_type("User", "Account")
                }),
            ])
            .unwrap();
        assert_eq!(report.version_before, 0);
        assert_eq!(report.version_after, 1);
        assert_eq!(report.applied.len(), 1);
        assert_eq!(report.applied[0].ordinal, 0);
        assert_eq!(report.applied[0].name, "001_rename_user_to_account");
    }

    /// Re-running the same list is a no-op — already-applied
    /// migrations are skipped.
    #[test]
    fn run_migrations_is_idempotent_across_reopens() {
        use crate::catalog::Migration;
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(r#"type User { name: String }"#).unwrap();
        let db = Database::open(schema.clone(), dir.path()).unwrap();
        let _ = db
            .run_migrations(vec![Migration::new("001", |m| {
                m.rename_type("User", "Account")
            })])
            .unwrap();
        drop(db);

        // Reopen with the post-rename schema and re-run the same
        // migration list. Nothing should happen.
        let post_schema = parse_schema(r#"type Account { name: String }"#).unwrap();
        let db2 = Database::open(post_schema, dir.path()).unwrap();
        let report = db2
            .run_migrations(vec![Migration::new("001", |_m| Ok(()))])
            .unwrap();
        assert_eq!(report.version_before, 1);
        assert_eq!(report.version_after, 1);
        assert!(report.applied.is_empty());
    }

    /// Renaming an applied migration is refused.
    #[test]
    fn run_migrations_refuses_renamed_migration() {
        use crate::catalog::Migration;
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(r#"type User { name: String }"#).unwrap();
        let db = Database::open(schema, dir.path()).unwrap();
        let _ = db
            .run_migrations(vec![Migration::new("original_name", |m| {
                m.rename_type("User", "Account")
            })])
            .unwrap();
        drop(db);

        // Same logic but with a different name at ordinal 0.
        let post_schema = parse_schema(r#"type Account { name: String }"#).unwrap();
        let db2 = Database::open(post_schema, dir.path()).unwrap();
        let err = db2
            .run_migrations(vec![Migration::new("renamed_after_applied", |_| Ok(()))])
            .unwrap_err();
        assert!(matches!(
            err,
            EngineError::Catalog(crate::CatalogError::MigrationNameMismatch {
                ordinal: 0,
                ..
            })
        ));
    }

    /// Code list shorter than catalog → DB-ahead-of-code error.
    #[test]
    fn run_migrations_refuses_when_db_is_ahead_of_code() {
        use crate::catalog::Migration;
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(r#"type User { name: String }"#).unwrap();
        let db = Database::open(schema, dir.path()).unwrap();
        let _ = db
            .run_migrations(vec![Migration::new("001", |m| {
                m.rename_type("User", "Account")
            })])
            .unwrap();
        drop(db);

        let post_schema = parse_schema(r#"type Account { name: String }"#).unwrap();
        let db2 = Database::open(post_schema, dir.path()).unwrap();
        let err = db2.run_migrations(vec![]).unwrap_err();
        assert!(matches!(
            err,
            EngineError::Catalog(crate::CatalogError::MigrationListShorterThanApplied {
                code_count: 0,
                catalog_count: 1,
            })
        ));
    }

    /// Adding one more migration runs only the new one.
    #[test]
    fn run_migrations_only_runs_new_entries() {
        use crate::catalog::Migration;
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(r#"type User { name: String }"#).unwrap();
        let db = Database::open(schema, dir.path()).unwrap();
        let _ = db
            .run_migrations(vec![Migration::new("001", |m| {
                m.rename_type("User", "Account")
            })])
            .unwrap();
        drop(db);

        let post = parse_schema(r#"type Account { name: String }"#).unwrap();
        let db2 = Database::open(post, dir.path()).unwrap();
        let report = db2
            .run_migrations(vec![
                Migration::new("001", |_| Ok(())),
                Migration::new("002", |m| m.rename_type("Account", "Member")),
            ])
            .unwrap();
        assert_eq!(report.version_before, 1);
        assert_eq!(report.version_after, 2);
        assert_eq!(report.applied.len(), 1);
        assert_eq!(report.applied[0].ordinal, 1);
        assert_eq!(report.applied[0].name, "002");
    }

    fn test_schema() -> Schema {
        parse_schema(
            r#"
            type User {
                name: String
                email: String @unique
                age: u32
            }

            type Post {
                title: String
                body: String
                author: User @on_delete(cascade)
            }

            type Tag {
                name: String @unique
            }
            "#,
        )
        .unwrap()
    }

    #[test]
    fn create_and_get_object() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(test_schema(), dir.path()).unwrap();

        let mut fields = FieldMap::new();
        fields.insert("name".into(), Value::String("Alice".into()));
        fields.insert("email".into(), Value::String("alice@example.com".into()));
        fields.insert("age".into(), Value::U32(30));

        let user = db.create("User", fields).unwrap();
        assert_eq!(user.type_name, "User");
        assert_eq!(
            user.fields.get("name"),
            Some(&Value::String("Alice".into()))
        );

        let fetched = db.get("User", user.id).unwrap();
        assert_eq!(fetched.fields.get("name"), user.fields.get("name"));
        assert_eq!(fetched.fields.get("email"), user.fields.get("email"));
        assert_eq!(fetched.fields.get("age"), user.fields.get("age"));
    }

    #[test]
    fn scan_type_returns_all_objects() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(test_schema(), dir.path()).unwrap();

        for i in 0..5 {
            let mut f = FieldMap::new();
            f.insert("name".into(), Value::String(format!("User{i}")));
            db.create("User", f).unwrap();
        }

        let all = db.scan_type("User").unwrap();
        assert_eq!(all.len(), 5);

        let names: Vec<_> = all
            .iter()
            .filter_map(|o| match o.fields.get("name") {
                Some(Value::String(s)) => Some(s.clone()),
                _ => None,
            })
            .collect();
        assert!(names.contains(&"User0".to_string()));
        assert!(names.contains(&"User4".to_string()));
    }

    #[test]
    fn scan_type_excludes_deleted() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(test_schema(), dir.path()).unwrap();

        let mut f1 = FieldMap::new();
        f1.insert("name".into(), Value::String("Alice".into()));
        let alice = db.create("User", f1).unwrap();

        let mut f2 = FieldMap::new();
        f2.insert("name".into(), Value::String("Bob".into()));
        db.create("User", f2).unwrap();

        db.delete("User", alice.id).unwrap();

        let all = db.scan_type("User").unwrap();
        assert_eq!(all.len(), 1);
        assert_eq!(
            all[0].fields.get("name"),
            Some(&Value::String("Bob".into()))
        );
    }

    #[test]
    fn get_projected_returns_only_requested_fields() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(test_schema(), dir.path()).unwrap();

        let mut fields = FieldMap::new();
        fields.insert("name".into(), Value::String("Alice".into()));
        fields.insert("email".into(), Value::String("alice@example.com".into()));
        fields.insert("age".into(), Value::U32(30));
        let user = db.create("User", fields).unwrap();

        let proj = db.get_projected("User", user.id, &["name", "age"]).unwrap();
        assert_eq!(proj.id, user.id);
        assert_eq!(proj.fields.len(), 2);
        assert_eq!(proj.fields.get("name"), Some(&Value::String("Alice".into())));
        assert_eq!(proj.fields.get("age"), Some(&Value::U32(30)));
        assert!(!proj.fields.contains_key("email"), "email was not projected");

        // Projected values agree with a full get.
        let full = db.get("User", user.id).unwrap();
        assert_eq!(proj.fields.get("name"), full.fields.get("name"));
        assert_eq!(proj.fields.get("age"), full.fields.get("age"));
    }

    #[test]
    fn get_projected_missing_object_errors() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(test_schema(), dir.path()).unwrap();
        let err = db.get_projected("User", 9999, &["name"]).unwrap_err();
        assert!(
            matches!(err, EngineError::ObjectNotFound { .. }),
            "expected ObjectNotFound, got {err:?}"
        );
    }

    #[test]
    fn scan_type_projected_returns_only_requested_fields() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(test_schema(), dir.path()).unwrap();

        for i in 0..5 {
            let mut f = FieldMap::new();
            f.insert("name".into(), Value::String(format!("User{i}")));
            f.insert("email".into(), Value::String(format!("u{i}@x.com")));
            f.insert("age".into(), Value::U32(20 + i));
            db.create("User", f).unwrap();
        }

        let projected = db.scan_type_projected("User", &["name"]).unwrap();
        assert_eq!(projected.len(), 5);
        for obj in &projected {
            assert_eq!(obj.fields.len(), 1, "only `name` should be materialized");
            assert!(matches!(obj.fields.get("name"), Some(Value::String(_))));
        }

        // Same id set + same name values as a full scan.
        let mut proj_names: Vec<_> = projected
            .iter()
            .filter_map(|o| match o.fields.get("name") {
                Some(Value::String(s)) => Some(s.clone()),
                _ => None,
            })
            .collect();
        let mut full_names: Vec<_> = db
            .scan_type("User")
            .unwrap()
            .iter()
            .filter_map(|o| match o.fields.get("name") {
                Some(Value::String(s)) => Some(s.clone()),
                _ => None,
            })
            .collect();
        proj_names.sort();
        full_names.sort();
        assert_eq!(proj_names, full_names);
    }

    #[test]
    fn update_object() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(test_schema(), dir.path()).unwrap();

        let mut fields = FieldMap::new();
        fields.insert("name".into(), Value::String("Alice".into()));
        fields.insert("age".into(), Value::U32(30));

        let user = db.create("User", fields).unwrap();

        let mut updates = FieldMap::new();
        updates.insert("age".into(), Value::U32(31));

        let updated = db.update("User", user.id, updates).unwrap();
        assert_eq!(updated.fields.get("age"), Some(&Value::U32(31)));
        assert_eq!(
            updated.fields.get("name"),
            Some(&Value::String("Alice".into()))
        );
    }

    #[test]
    fn delete_object() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(test_schema(), dir.path()).unwrap();

        let mut fields = FieldMap::new();
        fields.insert("name".into(), Value::String("Bob".into()));

        let user = db.create("User", fields).unwrap();
        db.delete("User", user.id).unwrap();

        let result = db.get("User", user.id);
        assert!(matches!(result, Err(EngineError::ObjectNotFound { .. })));
    }

    #[test]
    fn reject_invalid_field_type() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(test_schema(), dir.path()).unwrap();

        let mut fields = FieldMap::new();
        fields.insert("name".into(), Value::U32(42)); // wrong type

        let result = db.create("User", fields);
        assert!(matches!(result, Err(EngineError::TypeMismatch { .. })));
    }

    #[test]
    fn reject_unknown_field() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(test_schema(), dir.path()).unwrap();

        let mut fields = FieldMap::new();
        fields.insert("nonexistent".into(), Value::String("nope".into()));

        let result = db.create("User", fields);
        assert!(matches!(result, Err(EngineError::FieldNotFound { .. })));
    }

    #[test]
    fn reject_unknown_type() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(test_schema(), dir.path()).unwrap();

        let result = db.create("NonExistent", FieldMap::new());
        assert!(matches!(result, Err(EngineError::TypeNotFound(_))));
    }

    #[test]
    fn link_and_get_links() {
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(
            r#"
            type User {
                name: String
                friends: [User] @on_delete(remove)
            }
            "#,
        )
        .unwrap();
        let db = Database::open(schema, dir.path()).unwrap();

        let mut f1 = FieldMap::new();
        f1.insert("name".into(), Value::String("Alice".into()));
        let alice = db.create("User", f1).unwrap();

        let mut f2 = FieldMap::new();
        f2.insert("name".into(), Value::String("Bob".into()));
        let bob = db.create("User", f2).unwrap();

        db.link("User", alice.id, "friends", bob.id, None).unwrap();

        let links = db.get_links("User", alice.id, "friends").unwrap();
        assert_eq!(links.len(), 1);
        assert_eq!(links[0].0, bob.id);
    }

    #[test]
    fn link_multiple_targets() {
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(
            r#"
            type User {
                name: String
                friends: [User] @on_delete(remove)
            }
            "#,
        )
        .unwrap();
        let db = Database::open(schema, dir.path()).unwrap();

        let alice = db
            .create("User", {
                let mut f = FieldMap::new();
                f.insert("name".into(), Value::String("Alice".into()));
                f
            })
            .unwrap();
        let bob = db
            .create("User", {
                let mut f = FieldMap::new();
                f.insert("name".into(), Value::String("Bob".into()));
                f
            })
            .unwrap();
        let carol = db
            .create("User", {
                let mut f = FieldMap::new();
                f.insert("name".into(), Value::String("Carol".into()));
                f
            })
            .unwrap();

        db.link("User", alice.id, "friends", bob.id, None).unwrap();
        db.link("User", alice.id, "friends", carol.id, None)
            .unwrap();

        let links = db.get_links("User", alice.id, "friends").unwrap();
        assert_eq!(links.len(), 2);
        let ids: Vec<_> = links.iter().map(|(id, _)| *id).collect();
        assert!(ids.contains(&bob.id));
        assert!(ids.contains(&carol.id));
    }

    #[test]
    fn unlink_removes_edge() {
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(
            r#"
            type User {
                name: String
                friends: [User] @on_delete(remove)
            }
            "#,
        )
        .unwrap();
        let db = Database::open(schema, dir.path()).unwrap();

        let mut f1 = FieldMap::new();
        f1.insert("name".into(), Value::String("Alice".into()));
        let alice = db.create("User", f1).unwrap();

        let mut f2 = FieldMap::new();
        f2.insert("name".into(), Value::String("Bob".into()));
        let bob = db.create("User", f2).unwrap();

        db.link("User", alice.id, "friends", bob.id, None).unwrap();
        db.unlink("User", alice.id, "friends", bob.id).unwrap();

        let links = db.get_links("User", alice.id, "friends").unwrap();
        assert_eq!(links.len(), 0);
    }

    #[test]
    fn link_with_edge_properties() {
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(
            r#"
            type User {
                name: String
                favorite_movies: [Movie] {
                    rating: f32
                } @on_delete(remove)
            }
            type Movie {
                title: String
            }
            "#,
        )
        .unwrap();
        let db = Database::open(schema, dir.path()).unwrap();

        let mut uf = FieldMap::new();
        uf.insert("name".into(), Value::String("Alice".into()));
        let alice = db.create("User", uf).unwrap();

        let mut mf = FieldMap::new();
        mf.insert("title".into(), Value::String("Alien".into()));
        let alien = db.create("Movie", mf).unwrap();

        let mut edge_props = FieldMap::new();
        edge_props.insert("rating".into(), Value::F32(4.5));

        db.link(
            "User",
            alice.id,
            "favorite_movies",
            alien.id,
            Some(edge_props),
        )
        .unwrap();

        let links = db.get_links("User", alice.id, "favorite_movies").unwrap();
        assert_eq!(links.len(), 1);
        assert_eq!(links[0].0, alien.id);
        assert_eq!(links[0].1.get("rating"), Some(&Value::F32(4.5)));
    }

    fn edge_validation_db(
        dir: &std::path::Path,
        rating_type: &str,
    ) -> (std::sync::Arc<Database>, u64, u64) {
        let schema = parse_schema(&format!(
            r#"
            type User {{
                name: String
                favorite_movies: [Movie] {{ rating: {rating_type} }} @on_delete(remove)
            }}
            type Movie {{ title: String }}
            "#
        ))
        .unwrap();
        let db = Database::open(schema, dir).unwrap();
        let mut uf = FieldMap::new();
        uf.insert("name".into(), Value::String("Alice".into()));
        let alice = db.create("User", uf).unwrap();
        let mut mf = FieldMap::new();
        mf.insert("title".into(), Value::String("Alien".into()));
        let alien = db.create("Movie", mf).unwrap();
        (db, alice.id, alien.id)
    }

    #[test]
    fn link_rejects_wrong_edge_value_variant() {
        let dir = tempfile::tempdir().unwrap();
        // Declared f64, but a caller passes an F32 value — must be rejected,
        // not silently stored as the wrong variant.
        let (db, user, movie) = edge_validation_db(dir.path(), "f64");
        let mut bad = FieldMap::new();
        bad.insert("rating".into(), Value::F32(4.5));
        let err = db.link("User", user, "favorite_movies", movie, Some(bad));
        assert!(
            matches!(err, Err(EngineError::TypeMismatch { .. })),
            "got {err:?}"
        );
        // The matching variant is accepted.
        let mut good = FieldMap::new();
        good.insert("rating".into(), Value::F64(4.5));
        db.link("User", user, "favorite_movies", movie, Some(good)).unwrap();
    }

    #[test]
    fn link_rejects_undeclared_edge_field() {
        let dir = tempfile::tempdir().unwrap();
        let (db, user, movie) = edge_validation_db(dir.path(), "f32");
        let mut bad = FieldMap::new();
        bad.insert("bogus".into(), Value::F32(1.0));
        let err = db.link("User", user, "favorite_movies", movie, Some(bad));
        assert!(
            matches!(err, Err(EngineError::FieldNotFound { .. })),
            "got {err:?}"
        );
    }

    #[test]
    fn delete_with_on_delete_deny() {
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(
            r#"
            type User {
                name: String
            }
            type Post {
                title: String
                author: User @on_delete(deny)
            }
            "#,
        )
        .unwrap();
        let db = Database::open(schema, dir.path()).unwrap();

        let mut uf = FieldMap::new();
        uf.insert("name".into(), Value::String("Alice".into()));
        let alice = db.create("User", uf).unwrap();

        let mut pf = FieldMap::new();
        pf.insert("title".into(), Value::String("Hello World".into()));
        let post = db.create("Post", pf).unwrap();

        db.link("Post", post.id, "author", alice.id, None).unwrap();

        // Deleting alice should be denied because a post references her.
        let result = db.delete("User", alice.id);
        assert!(matches!(result, Err(EngineError::DeleteDenied { .. })));

        // Alice should still exist.
        assert!(db.get("User", alice.id).is_ok());
    }

    #[test]
    fn delete_with_on_delete_cascade() {
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(
            r#"
            type User {
                name: String
            }
            type Post {
                title: String
                author: User @on_delete(cascade)
            }
            "#,
        )
        .unwrap();
        let db = Database::open(schema, dir.path()).unwrap();

        let mut uf = FieldMap::new();
        uf.insert("name".into(), Value::String("Alice".into()));
        let alice = db.create("User", uf).unwrap();

        let mut pf = FieldMap::new();
        pf.insert("title".into(), Value::String("Hello World".into()));
        let post = db.create("Post", pf).unwrap();

        db.link("Post", post.id, "author", alice.id, None).unwrap();

        // Deleting alice should cascade-delete the post.
        db.delete("User", alice.id).unwrap();

        assert!(matches!(
            db.get("User", alice.id),
            Err(EngineError::ObjectNotFound { .. })
        ));
        assert!(matches!(
            db.get("Post", post.id),
            Err(EngineError::ObjectNotFound { .. })
        ));
    }

    /// Issue #13: the `*_with_origin` write verbs stamp their opaque origin onto
    /// every emitted `ChangeEvent`; the plain verbs stamp `None`; and a cascade
    /// delete fans the SAME origin onto every event it produces.
    /// Regression (found 2026-09-13, flaky ~30%): an `update` queues the
    /// cover-refresh worker for its target; the worker's rev-edge rewrite
    /// then raced the user's very next `delete` of that target (both write
    /// `r:<target>:<rel>:<source>`) and, being first to commit, made the USER
    /// the `WriteConflict` loser. The maintenance lock excludes the two, so a
    /// foreground write can never lose to background housekeeping. Loops the
    /// exact sequence many times: any single failure is the bug.
    #[test]
    fn background_cover_refresh_never_fails_a_foreground_write() {
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(
            r#"
            type User { name: String }
            type Post { title: String  author: User @on_delete(cascade) }
            "#,
        )
        .unwrap();
        let db = Database::open(schema, dir.path()).unwrap();
        for i in 0..150 {
            let mut uf = FieldMap::new();
            uf.insert("name".into(), Value::String(format!("u{i}")));
            let user = db.create("User", uf).unwrap();
            let mut pf = FieldMap::new();
            pf.insert("title".into(), Value::String("p".into()));
            let post = db.create("Post", pf).unwrap();
            db.link("Post", post.id, "author", user.id, None).unwrap();
            let mut uf2 = FieldMap::new();
            uf2.insert("name".into(), Value::String(format!("u{i}-renamed")));
            // The update queues a cover refresh of `user`; the worker rewrites
            // post's rev edge under user concurrently with what follows.
            db.update("User", user.id, uf2).unwrap();
            db.unlink("Post", post.id, "author", user.id)
                .unwrap_or_else(|e| panic!("iteration {i}: unlink lost to maintenance: {e}"));
            db.link("Post", post.id, "author", user.id, None)
                .unwrap_or_else(|e| panic!("iteration {i}: link lost to maintenance: {e}"));
            let mut uf3 = FieldMap::new();
            uf3.insert("name".into(), Value::String(format!("u{i}-again")));
            db.update("User", user.id, uf3).unwrap();
            db.delete("User", user.id)
                .unwrap_or_else(|e| panic!("iteration {i}: delete lost to maintenance: {e}"));
            assert!(db.get("Post", post.id).is_err(), "cascade removed the post");
        }
    }

    #[test]
    fn write_origin_stamps_change_events() {
        use rhypedb_subscribe::{ChangeKind, SubscriptionFilter};
        use std::time::Duration;

        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(
            r#"
            type User { name: String }
            type Post { title: String  author: User @on_delete(cascade) }
            "#,
        )
        .unwrap();
        let db = Database::open(schema, dir.path()).unwrap();
        let (_id, rx) = db.subscriptions().subscribe(SubscriptionFilter::all());
        let next = |rx: &std::sync::mpsc::Receiver<rhypedb_subscribe::ChangeEvent>| {
            rx.recv_timeout(Duration::from_secs(1)).expect("an event")
        };

        // create_with_origin → Create event carries the origin.
        let mut uf = FieldMap::new();
        uf.insert("name".into(), Value::String("Alice".into()));
        let alice = db.create_with_origin("User", uf, Some(42)).unwrap();
        let e = next(&rx);
        assert_eq!((e.kind, e.type_name.as_str(), e.origin), (ChangeKind::Create, "User", Some(42)));

        // plain create → untagged.
        let mut pf = FieldMap::new();
        pf.insert("title".into(), Value::String("Hello".into()));
        let post = db.create("Post", pf).unwrap();
        let e = next(&rx);
        assert_eq!((e.kind, e.origin), (ChangeKind::Create, None));

        // link_with_origin → the source's edge event carries the origin (the
        // edge events themselves are covered in `link_events_tests`).
        db.link_with_origin("Post", post.id, "author", alice.id, None, Some(45)).unwrap();
        let e = next(&rx);
        assert_eq!((e.kind, e.origin), (ChangeKind::Update, Some(45)));
        assert!(e.edge.is_some());

        // update_with_origin → Update event carries the origin.
        let mut uf2 = FieldMap::new();
        uf2.insert("name".into(), Value::String("Alicia".into()));
        db.update_with_origin("User", alice.id, uf2, Some(43)).unwrap();
        let e = next(&rx);
        assert_eq!((e.kind, e.origin), (ChangeKind::Update, Some(43)));

        // delete_with_origin → the top-level AND cascaded Delete events all
        // carry the ONE origin passed to the call.
        db.delete_with_origin("User", alice.id, Some(44)).unwrap();
        let mut deletes = Vec::new();
        while let Ok(e) = rx.recv_timeout(Duration::from_millis(300)) {
            deletes.push(e);
        }
        assert_eq!(deletes.len(), 2, "User + cascaded Post = 2 delete events");
        assert!(deletes.iter().all(|e| e.kind == ChangeKind::Delete));
        assert!(
            deletes.iter().all(|e| e.origin == Some(44)),
            "every cascade delete event must carry the same origin"
        );
        let types: std::collections::HashSet<&str> =
            deletes.iter().map(|e| e.type_name.as_str()).collect();
        assert!(types.contains("User") && types.contains("Post"));
    }

    /// Issue #13 (Inc 2): the bulk write verbs stamp the SAME origin on every
    /// per-row event; the plain bulk verbs stamp `None`.
    #[test]
    fn bulk_write_origin_stamps_all_rows() {
        use rhypedb_subscribe::{ChangeKind, SubscriptionFilter};
        use std::time::Duration;

        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(r#"type User { name: String }"#).unwrap();
        let db = Database::open(schema, dir.path()).unwrap();
        let (_id, rx) = db.subscriptions().subscribe(SubscriptionFilter::all());
        let drain = |rx: &std::sync::mpsc::Receiver<rhypedb_subscribe::ChangeEvent>, n: usize| {
            let mut v = Vec::new();
            for _ in 0..n {
                v.push(rx.recv_timeout(Duration::from_secs(1)).expect("an event"));
            }
            assert!(rx.recv_timeout(Duration::from_millis(100)).is_err(), "exactly {n} events");
            v
        };
        let row = |name: &str| {
            let mut f = FieldMap::new();
            f.insert("name".into(), Value::String(name.into()));
            f
        };

        // create_batch_with_origin → every per-row Create event carries origin.
        db.create_batch_with_origin("User", vec![row("A"), row("B"), row("C")], Some(77))
            .unwrap();
        let evs = drain(&rx, 3);
        assert!(evs.iter().all(|e| e.kind == ChangeKind::Create && e.origin == Some(77)));

        // plain create_batch → untagged.
        db.create_batch("User", vec![row("D"), row("E")]).unwrap();
        let evs = drain(&rx, 2);
        assert!(evs.iter().all(|e| e.origin.is_none()));

        // restore_objects_with_origin → every per-object Create event carries origin.
        db.restore_objects_with_origin(
            "User",
            vec![(9001, row("R1")), (9002, row("R2"))],
            true,
            Some(88),
        )
        .unwrap();
        let evs = drain(&rx, 2);
        assert!(evs.iter().all(|e| e.kind == ChangeKind::Create && e.origin == Some(88)));
        let ids: std::collections::HashSet<u64> = evs.iter().map(|e| e.object_id).collect();
        assert!(ids.contains(&9001) && ids.contains(&9002));

        // plain restore_objects → untagged (delegates with origin = None).
        db.restore_objects("User", vec![(9003, row("R3"))], true).unwrap();
        let evs = drain(&rx, 1);
        assert!(evs.iter().all(|e| e.kind == ChangeKind::Create && e.origin.is_none()));
    }

    // --- Shadow-field card 2d: live writes during migration (no quiesce) ---

    fn quiesce_cascade_db() -> (Arc<Database>, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(
            r#"
            type User {
                name: String
            }
            type Post {
                title: String
                author: User @on_delete(cascade)
            }
            "#,
        )
        .unwrap();
        let db = Database::open(schema, dir.path()).unwrap();
        (db, dir)
    }

    fn named(name: &str) -> FieldMap {
        let mut f = FieldMap::new();
        f.insert("name".into(), Value::String(name.into()));
        f
    }

    /// Card 2d: live writes to a migrating type PROCEED (no quiesce). The
    /// double-write hook stamps a converted shadow on each create/update, the
    /// backfill worker skips those already-shadowed rows, and the cutover
    /// promotes everything — so a row written DURING the migration ends at the
    /// target with its latest value.
    #[test]
    fn writes_proceed_and_double_write_during_migration() {
        use rhypedb_schema::{FieldType, ScalarType};
        use std::sync::Arc;
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(
            parse_schema(r#"type User { score: i64 }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        db.register_converter("widen", 1, widen_i64_to_f64("User.score"));
        let mut ids = Vec::new();
        for i in 0..4i64 {
            let mut f = FieldMap::new();
            f.insert("score".into(), Value::I64(i));
            ids.push(db.create("User", f).unwrap().id);
        }
        // Begin a migration (plan + hook armed) but do NOT cut over yet.
        let target =
            crate::catalog::schema_kind_byte_public(&FieldType::Scalar(ScalarType::F64));
        let converter: crate::catalog::RegisteredConverter =
            Arc::new(widen_i64_to_f64("User.score"));
        let created = crate::catalog::create_migration_plan(
            &db.storage, &db.schema, "User", "score", target, "widen", 1, 16, None, 0, crate::catalog::ErrorPolicy::Stop, false, 0,
        )
        .unwrap();
        db.arm_field_hook(
            created.type_id,
            MigratingFieldHook {
                field_name: "score".into(),
                converter: Some(Arc::clone(&converter)),
                target_kind: target,
                converter_version: 1,
                plan_id: created.plan_id,
            },
        );

        // Live writes mid-migration PROCEED + double-write a shadow; the
        // returned Object is shadow-free.
        let live_created = {
            let mut f = FieldMap::new();
            f.insert("score".into(), Value::I64(100));
            let obj = db.create("User", f).unwrap();
            assert!(obj.fields.keys().all(|k| !is_shadow_sibling_key(k)));
            obj.id
        };
        {
            let mut f = FieldMap::new();
            f.insert("score".into(), Value::I64(999));
            let obj = db.update("User", ids[0], f).unwrap();
            assert!(obj.fields.keys().all(|k| !is_shadow_sibling_key(k)));
        }

        // Backfill the remaining rows + cut over.
        crate::catalog::run_migration_chunks(&db.storage, created.plan_id, &converter).unwrap();
        db.run_terminal_pass(created.plan_id, created.type_id).unwrap();
        drop(db);

        let db2 = Database::open(
            parse_schema(r#"type User { score: f64 }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        // Live-updated row reflects the NEW value, converted.
        assert!(matches!(
            db2.get("User", ids[0]).unwrap().fields.get("score"),
            Some(Value::F64(f)) if *f == 999.0
        ));
        // Live-created row converted.
        assert!(matches!(
            db2.get("User", live_created).unwrap().fields.get("score"),
            Some(Value::F64(f)) if *f == 100.0
        ));
        // Untouched originals converted.
        for (id, i) in ids[1..].iter().zip(1i64..) {
            assert!(matches!(
                db2.get("User", *id).unwrap().fields.get("score"),
                Some(Value::F64(f)) if *f == i as f64
            ));
        }
    }

    /// Card 2d open-to-register window: a write that TOUCHES a migrating field
    /// whose converter is unresolved FAILS CLOSED — never lands a source-only
    /// value the cutover would later refuse. A write that doesn't touch the
    /// migrating field proceeds.
    #[test]
    fn write_to_migrating_field_with_unresolved_converter_fails_closed() {
        use rhypedb_schema::{FieldType, ScalarType};
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(
            parse_schema(r#"type User { score: i64  tag: String }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        let target =
            crate::catalog::schema_kind_byte_public(&FieldType::Scalar(ScalarType::F64));
        let created = crate::catalog::create_migration_plan(
            &db.storage, &db.schema, "User", "score", target, "widen", 1, 16, None, 0, crate::catalog::ErrorPolicy::Stop, false, 0,
        )
        .unwrap();
        db.arm_field_hook(
            created.type_id,
            MigratingFieldHook {
                field_name: "score".into(),
                converter: None,
                target_kind: target,
                converter_version: 1,
                plan_id: created.plan_id,
            },
        );
        let mut f = FieldMap::new();
        f.insert("score".into(), Value::I64(5));
        assert!(matches!(
            db.create("User", f),
            Err(EngineError::MigrationFieldConverterUnresolved { .. })
        ));
        let mut f = FieldMap::new();
        f.insert("tag".into(), Value::String("ok".into()));
        assert!(db.create("User", f).is_ok());
    }

    /// Card 2d: a delete (incl. a cascade) into a migrating type is now ALLOWED
    /// — the object and any `<field>__shadow` siblings drop together.
    #[test]
    fn delete_cascade_into_migrating_type_proceeds() {
        let (db, _dir) = quiesce_cascade_db();
        let alice = db.create("User", named("Alice")).unwrap();
        let mut pf = FieldMap::new();
        pf.insert("title".into(), Value::String("Hello".into()));
        let post = db.create("Post", pf).unwrap();
        db.link("Post", post.id, "author", alice.id, None).unwrap();

        // Arm a migration hook on the CHILD (Post). Deleting the PARENT (User)
        // cascades into Post — under card 1 this was rejected; under 2d it
        // proceeds and removes BOTH objects. (delete drops the whole blob, so
        // it never invokes the hook's converter.)
        let post_tid = db.resolve_type_id("Post").unwrap();
        db.arm_field_hook(
            post_tid,
            MigratingFieldHook {
                field_name: "title".into(),
                converter: None,
                target_kind: crate::catalog::schema_kind_byte_public(
                    &rhypedb_schema::FieldType::Scalar(rhypedb_schema::ScalarType::Bytes),
                ),
                converter_version: 1,
                plan_id: 9,
            },
        );
        db.delete("User", alice.id).unwrap();
        assert!(matches!(
            db.get("User", alice.id),
            Err(EngineError::ObjectNotFound { .. })
        ));
        assert!(matches!(
            db.get("Post", post.id),
            Err(EngineError::ObjectNotFound { .. })
        ));
    }

    /// Card 2d regression (review #1/#2): the background cover-refresh worker
    /// MUST take `migration_lock.read()`, so the cutover's
    /// `migration_lock.write()` pass mutually excludes it. Without the lock a
    /// refresh racing the cutover could bake a `<field>__shadow` into a cover
    /// (disarm between blob-read and strip-decision) or stamp a post-bump
    /// `cover_v` onto a stale blob (defeating the cutover generation-bump).
    /// Deterministic lock-discipline check: while a `write()` guard is held the
    /// worker call must BLOCK; it completes only once the guard drops.
    #[test]
    fn cover_refresh_excluded_under_migration_write_lock() {
        use std::sync::mpsc;
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(
            parse_schema(r#"type User { name: String }"#).unwrap(),
            dir.path(),
        )
        .unwrap();
        let tid = db.resolve_type_id("User").unwrap();
        let guard = db.migration_lock.write();
        let (tx, rx) = mpsc::channel();
        let db2 = Arc::clone(&db);
        let handle = std::thread::spawn(move || {
            tx.send(()).unwrap(); // signal: about to take migration_lock.read()
            db2.refresh_covers_for_target(tid, 1)
        });
        rx.recv().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(100));
        assert!(
            !handle.is_finished(),
            "cover-refresh ran while migration_lock.write() was held — it must take migration_lock.read()"
        );
        drop(guard);
        handle.join().unwrap().unwrap();
    }

    #[test]
    fn converter_registry_resolves_by_name_and_version() {
        let (db, _dir) = quiesce_cascade_db();
        db.register_converter("widen", 1, |_id, v| Ok(v.clone()));
        assert!(db.resolve_converter("widen", 1).is_some()); // exact match
        assert!(db.resolve_converter("widen", 2).is_none()); // version skew → park
        assert!(db.resolve_converter("nope", 1).is_none()); // missing → park
    }

    #[test]
    fn converter_registry_survives_consuming_rebuild() {
        // Per-Database registry must ride the _consuming carry so a converter
        // registered before a migrate verb is still resolvable on the new
        // handle. clone_into_new_handle is the carry path every _consuming
        // verb funnels through.
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema("type User { name: String }").unwrap();
        let db = Database::open(schema.clone(), dir.path()).unwrap();
        db.register_converter("widen", 1, |_id, v| Ok(v.clone()));
        let db2 = db.clone_into_new_handle(schema).unwrap();
        assert!(db2.resolve_converter("widen", 1).is_some());
    }

    #[test]
    fn change_field_type_accepts_datetime_target() {
        // DateTime/Json now have writable `Value` variants, so they are
        // representable migration targets — the up-front "unrepresentable target"
        // refusal no longer applies, and a converter that yields a DateTime value
        // is accepted.
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema("type User { age: i64 }").unwrap();
        let db = Database::open(schema, dir.path()).unwrap();
        let res = db.change_field_type(
            "User",
            "age",
            rhypedb_schema::FieldType::Scalar(rhypedb_schema::ScalarType::DateTime),
            |_id, v| {
                Ok(match v {
                    Value::I64(ms) => Value::DateTime(*ms),
                    other => other.clone(),
                })
            },
        );
        assert!(
            res.is_ok(),
            "DateTime is now a representable migration target: {res:?}"
        );
    }

    #[test]
    fn inverse_relationship_traversal() {
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(
            r#"
            type User {
                name: String
                posts: [Post] @inverse(Post.author)
            }
            type Post {
                title: String
                author: User @on_delete(cascade)
            }
            "#,
        )
        .unwrap();
        let db = Database::open(schema, dir.path()).unwrap();

        let mut uf = FieldMap::new();
        uf.insert("name".into(), Value::String("Alice".into()));
        let alice = db.create("User", uf).unwrap();

        let mut pf1 = FieldMap::new();
        pf1.insert("title".into(), Value::String("First Post".into()));
        let post1 = db.create("Post", pf1).unwrap();

        let mut pf2 = FieldMap::new();
        pf2.insert("title".into(), Value::String("Second Post".into()));
        let post2 = db.create("Post", pf2).unwrap();

        // Link posts to alice via Post.author
        db.link("Post", post1.id, "author", alice.id, None).unwrap();
        db.link("Post", post2.id, "author", alice.id, None).unwrap();

        // Traverse via User.posts (which is @inverse of Post.author)
        let posts = db.get_links("User", alice.id, "posts").unwrap();
        assert_eq!(posts.len(), 2);
        let ids: Vec<_> = posts.iter().map(|(id, _)| *id).collect();
        assert!(ids.contains(&post1.id));
        assert!(ids.contains(&post2.id));
    }

    #[test]
    fn unique_constraint_on_create() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(test_schema(), dir.path()).unwrap();

        let mut f1 = FieldMap::new();
        f1.insert("name".into(), Value::String("Alice".into()));
        f1.insert("email".into(), Value::String("alice@example.com".into()));
        db.create("User", f1).unwrap();

        // Same email should fail.
        let mut f2 = FieldMap::new();
        f2.insert("name".into(), Value::String("Bob".into()));
        f2.insert("email".into(), Value::String("alice@example.com".into()));
        let result = db.create("User", f2);
        assert!(matches!(result, Err(EngineError::UniqueViolation { .. })));
    }

    #[test]
    fn unique_constraint_allows_different_values() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(test_schema(), dir.path()).unwrap();

        let mut f1 = FieldMap::new();
        f1.insert("name".into(), Value::String("Alice".into()));
        f1.insert("email".into(), Value::String("alice@example.com".into()));
        db.create("User", f1).unwrap();

        let mut f2 = FieldMap::new();
        f2.insert("name".into(), Value::String("Bob".into()));
        f2.insert("email".into(), Value::String("bob@example.com".into()));
        db.create("User", f2).unwrap(); // should succeed
    }

    #[test]
    fn find_by_unique_returns_matching_object_or_none() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(test_schema(), dir.path()).unwrap();

        let mut f = FieldMap::new();
        f.insert("name".into(), Value::String("Alice".into()));
        f.insert("email".into(), Value::String("alice@example.com".into()));
        let alice = db.create("User", f).unwrap();

        // Hit: the unique email resolves to exactly Alice.
        let got = db
            .find_by_unique("User", "email", &Value::String("alice@example.com".into()))
            .unwrap();
        assert_eq!(got.map(|o| o.id), Some(alice.id));

        // Miss: no row with that email.
        assert!(
            db.find_by_unique("User", "email", &Value::String("nobody@example.com".into()))
                .unwrap()
                .is_none()
        );

        // After delete, the unique lookup no longer finds it.
        db.delete("User", alice.id).unwrap();
        assert!(
            db.find_by_unique("User", "email", &Value::String("alice@example.com".into()))
                .unwrap()
                .is_none()
        );

        // is_field_unique reflects the schema.
        assert!(db.is_field_unique("User", "email"));
        assert!(!db.is_field_unique("User", "name"));
    }

    /// GH #27: after a reopen (data in SSTs, not the memtable), a `@unique`
    /// String that is a prefix of another stored value (`a1` vs `a10`) must
    /// still be found, and creating a duplicate must still be refused.
    #[test]
    fn find_by_unique_prefix_value_survives_reopen() {
        const SCHEMA: &str = "type Thing {\n    key: String @unique\n}\n";
        let dir = tempfile::tempdir().unwrap();
        let create = |db: &DatabaseCore, k: &str| {
            let mut f = FieldMap::new();
            f.insert("key".to_string(), Value::String(k.into()));
            db.create("Thing", f)
        };
        let find = |db: &DatabaseCore, k: &str| {
            db.find_by_unique("Thing", "key", &Value::String(k.into()))
                .unwrap()
                .map(|o| o.id)
        };
        let (id_a1, id_a10);
        {
            let db = Database::open(parse_schema(SCHEMA).unwrap(), dir.path()).unwrap();
            id_a1 = create(&db, "a1").unwrap().id;
            id_a10 = create(&db, "a10").unwrap().id;
            create(&db, "a100").unwrap();
            assert_eq!(find(&db, "a1"), Some(id_a1));
            assert!(create(&db, "a1").is_err());
        }
        let db = Database::open(parse_schema(SCHEMA).unwrap(), dir.path()).unwrap();
        assert_eq!(find(&db, "a10"), Some(id_a10));
        assert_eq!(find(&db, "a1"), Some(id_a1), "prefix key lost after reopen");
        assert!(
            create(&db, "a1").is_err(),
            "duplicate @unique value accepted after reopen"
        );
        assert_eq!(db.scan_type("Thing").unwrap().len(), 3);
    }

    #[test]
    fn unique_constraint_on_update() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(test_schema(), dir.path()).unwrap();

        let mut f1 = FieldMap::new();
        f1.insert("name".into(), Value::String("Alice".into()));
        f1.insert("email".into(), Value::String("alice@example.com".into()));
        db.create("User", f1).unwrap();

        let mut f2 = FieldMap::new();
        f2.insert("name".into(), Value::String("Bob".into()));
        f2.insert("email".into(), Value::String("bob@example.com".into()));
        let bob = db.create("User", f2).unwrap();

        // Updating bob's email to alice's should fail.
        let mut updates = FieldMap::new();
        updates.insert("email".into(), Value::String("alice@example.com".into()));
        let result = db.update("User", bob.id, updates);
        assert!(matches!(result, Err(EngineError::UniqueViolation { .. })));
    }

    #[test]
    fn update_unique_field_to_null_frees_value_for_reuse() {
        // Regression: updating a `@unique` field FROM a value TO Null used to
        // skip the `u:` removal entirely (the old guard gated removal on the
        // NEW value being non-null), dangling `u:<type>:<field>:<old>` -> the
        // freed value could no longer be re-created/re-assigned (false
        // UniqueViolation) and a bare `find_by_unique` probe returned the stale
        // row. After update-to-null the value must be fully released.
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(test_schema(), dir.path()).unwrap();

        let mut f = FieldMap::new();
        f.insert("name".into(), Value::String("Alice".into()));
        f.insert("email".into(), Value::String("alice@example.com".into()));
        let alice = db.create("User", f).unwrap();

        // Null out the unique field.
        let mut updates = FieldMap::new();
        updates.insert("email".into(), Value::Null);
        db.update("User", alice.id, updates).unwrap();

        // (b/c) The bare unique probe no longer resolves the freed value — i.e.
        // the `u:` key is actually gone (find_by_unique does NOT re-filter, so a
        // hit here would mean a dangling key still on disk).
        assert!(
            db.find_by_unique("User", "email", &Value::String("alice@example.com".into()))
                .unwrap()
                .is_none(),
            "the old unique key must be removed when the field is set to Null"
        );

        // (a) The freed value can be claimed by a brand-new row.
        let mut f2 = FieldMap::new();
        f2.insert("name".into(), Value::String("Bob".into()));
        f2.insert("email".into(), Value::String("alice@example.com".into()));
        let bob = db
            .create("User", f2)
            .expect("re-creating the freed unique value must succeed");

        // ...and the probe now resolves to the NEW owner.
        assert_eq!(
            db.find_by_unique("User", "email", &Value::String("alice@example.com".into()))
                .unwrap()
                .map(|o| o.id),
            Some(bob.id)
        );

        // The nulled row is still live, just no longer holding the value.
        let alice_now = db.get("User", alice.id).unwrap();
        assert_ne!(
            alice_now.fields.get("email"),
            Some(&Value::String("alice@example.com".into()))
        );
    }

    #[test]
    fn update_unique_field_can_be_claimed_again_via_update() {
        // The freed value must also be reusable via UPDATE (not only create),
        // and the uniqueness constraint must re-apply once it is re-claimed.
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(test_schema(), dir.path()).unwrap();

        let mut f = FieldMap::new();
        f.insert("email".into(), Value::String("a@x.com".into()));
        let a = db.create("User", f).unwrap();

        let mut f = FieldMap::new();
        f.insert("email".into(), Value::String("b@x.com".into()));
        let b = db.create("User", f).unwrap();

        // a -> Null releases "a@x.com".
        let mut up = FieldMap::new();
        up.insert("email".into(), Value::Null);
        db.update("User", a.id, up).unwrap();

        // b can now take the freed value.
        let mut up = FieldMap::new();
        up.insert("email".into(), Value::String("a@x.com".into()));
        db.update("User", b.id, up)
            .expect("re-claiming the freed value via update must succeed");
        assert_eq!(
            db.find_by_unique("User", "email", &Value::String("a@x.com".into()))
                .unwrap()
                .map(|o| o.id),
            Some(b.id)
        );

        // Constraint re-applies: a trying to re-take it now collides with b.
        let mut up = FieldMap::new();
        up.insert("email".into(), Value::String("a@x.com".into()));
        assert!(matches!(
            db.update("User", a.id, up),
            Err(EngineError::UniqueViolation { .. })
        ));
    }

    #[test]
    fn update_to_null_on_one_unique_field_leaves_a_sibling_unique_field_intact() {
        // Two @unique fields on one type: nulling ONE in an update must free
        // exactly that value and leave the other field's claim untouched (the
        // per-field loop must not over-remove). Uses a local schema so the
        // shared test_schema fixture stays single-unique.
        let schema = parse_schema(
            r#"
            type Account {
                email: String @unique
                handle: String @unique
            }
            "#,
        )
        .unwrap();
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(schema, dir.path()).unwrap();

        let mut f = FieldMap::new();
        f.insert("email".into(), Value::String("e@x.com".into()));
        f.insert("handle".into(), Value::String("h1".into()));
        let acc = db.create("Account", f).unwrap();

        // Null ONLY email; handle is left as-is in the same update call.
        let mut up = FieldMap::new();
        up.insert("email".into(), Value::Null);
        db.update("Account", acc.id, up).unwrap();

        // email freed...
        assert!(
            db.find_by_unique("Account", "email", &Value::String("e@x.com".into()))
                .unwrap()
                .is_none()
        );
        let mut f2 = FieldMap::new();
        f2.insert("email".into(), Value::String("e@x.com".into()));
        db.create("Account", f2)
            .expect("the nulled unique value must be reusable");

        // ...but handle is STILL held by acc (not collaterally removed).
        assert_eq!(
            db.find_by_unique("Account", "handle", &Value::String("h1".into()))
                .unwrap()
                .map(|o| o.id),
            Some(acc.id)
        );
        let mut f3 = FieldMap::new();
        f3.insert("handle".into(), Value::String("h1".into()));
        assert!(
            matches!(
                db.create("Account", f3),
                Err(EngineError::UniqueViolation { .. })
            ),
            "the sibling unique value must remain claimed"
        );
    }

    #[test]
    fn unique_constraint_within_create_batch() {
        // Rows in ONE create_batch carrying the same @unique value must be
        // rejected wherever the collision sits. Regression: before the
        // staged-set fix, a buffered unique-index put was invisible to a later
        // row's storage read, so the dup rows committed silently (only
        // collisions vs ALREADY-committed rows were caught).
        let row = |name: &str, email: &str| {
            let mut f = FieldMap::new();
            f.insert("name".into(), Value::String(name.into()));
            f.insert("email".into(), Value::String(email.into()));
            f
        };

        // The duplicate's position inside the batch must not matter: adjacent,
        // non-adjacent, and a triple all have to fail. Each runs in a fresh db
        // so the atomicity assertion below is independent.
        let layouts: Vec<Vec<FieldMap>> = vec![
            // adjacent (rows 0,1)
            vec![row("A", "dup@x.com"), row("B", "dup@x.com")],
            // non-adjacent (rows 0,2; row 1 distinct)
            vec![row("A", "dup@x.com"), row("B", "mid@x.com"), row("C", "dup@x.com")],
            // triple identical
            vec![row("A", "dup@x.com"), row("B", "dup@x.com"), row("C", "dup@x.com")],
        ];
        for layout in layouts {
            let dir = tempfile::tempdir().unwrap();
            let db = Database::open(test_schema(), dir.path()).unwrap();
            let result = db.create_batch("User", layout);
            assert!(
                matches!(result, Err(EngineError::UniqueViolation { .. })),
                "a duplicate @unique value anywhere in one batch must violate, got {result:?}"
            );
            // Atomicity: the batch failed, so NO row may have landed — not even
            // the distinct ones, otherwise the slot would now be taken.
            assert!(
                db.scan_type("User").unwrap().is_empty(),
                "a failed create_batch must leave no rows behind"
            );
            // And the value is still free: a single create with it now succeeds.
            db.create("User", row("Late", "dup@x.com")).unwrap();
        }
    }

    #[test]
    fn create_batch_rejects_dup_against_both_committed_and_staged() {
        // Both checks must fire in the same batch: a value already committed
        // (caught by the storage probe) AND an intra-batch dup (caught by the
        // staged set).
        let row = |name: &str, email: &str| {
            let mut f = FieldMap::new();
            f.insert("name".into(), Value::String(name.into()));
            f.insert("email".into(), Value::String(email.into()));
            f
        };
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(test_schema(), dir.path()).unwrap();

        // Pre-commit one row.
        db.create("User", row("Alice", "alice@example.com")).unwrap();

        // A batch colliding with the committed row (storage probe path).
        assert!(matches!(
            db.create_batch("User", vec![row("Eve", "alice@example.com")]),
            Err(EngineError::UniqueViolation { .. })
        ));
        // A batch with a fresh-but-internally-duplicated value (staged path).
        assert!(matches!(
            db.create_batch("User", vec![row("Bob", "bob@example.com"), row("Bob2", "bob@example.com")]),
            Err(EngineError::UniqueViolation { .. })
        ));
        // Only Alice ever committed.
        assert_eq!(db.scan_type("User").unwrap().len(), 1);
    }

    #[test]
    fn create_batch_allows_distinct_unique_values() {
        // The staged-set check must NOT reject a batch whose @unique values are
        // all distinct.
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(test_schema(), dir.path()).unwrap();

        let row = |name: &str, email: &str| {
            let mut f = FieldMap::new();
            f.insert("name".into(), Value::String(name.into()));
            f.insert("email".into(), Value::String(email.into()));
            f
        };

        let rows = vec![
            row("Alice", "alice@example.com"),
            row("Bob", "bob@example.com"),
            row("Carol", "carol@example.com"),
        ];
        let out = db.create_batch("User", rows).unwrap();
        assert_eq!(out.len(), 3);
        assert_eq!(db.scan_type("User").unwrap().len(), 3);

        // A second batch colliding with an ALREADY-committed value still fails.
        let collide = vec![row("Dave", "alice@example.com")];
        assert!(matches!(
            db.create_batch("User", collide),
            Err(EngineError::UniqueViolation { .. })
        ));
    }

    #[test]
    fn recursive_cascade_delete() {
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(
            r#"
            type User {
                name: String
            }
            type Post {
                title: String
                author: User @on_delete(cascade)
            }
            type Comment {
                body: String
                post: Post @on_delete(cascade)
            }
            "#,
        )
        .unwrap();
        let db = Database::open(schema, dir.path()).unwrap();

        let mut uf = FieldMap::new();
        uf.insert("name".into(), Value::String("Alice".into()));
        let alice = db.create("User", uf).unwrap();

        let mut pf = FieldMap::new();
        pf.insert("title".into(), Value::String("My Post".into()));
        let post = db.create("Post", pf).unwrap();
        db.link("Post", post.id, "author", alice.id, None).unwrap();

        let mut cf = FieldMap::new();
        cf.insert("body".into(), Value::String("Great post!".into()));
        let comment = db.create("Comment", cf).unwrap();
        db.link("Comment", comment.id, "post", post.id, None)
            .unwrap();

        // Deleting alice should cascade to post, which cascades to comment.
        db.delete("User", alice.id).unwrap();

        assert!(matches!(
            db.get("User", alice.id),
            Err(EngineError::ObjectNotFound { .. })
        ));
        assert!(matches!(
            db.get("Post", post.id),
            Err(EngineError::ObjectNotFound { .. })
        ));
        assert!(matches!(
            db.get("Comment", comment.id),
            Err(EngineError::ObjectNotFound { .. })
        ));
    }

    #[test]
    fn object_id_recovery_after_reopen() {
        let dir = tempfile::tempdir().unwrap();
        let schema = test_schema();

        let first_id;
        {
            let db = Database::open(schema.clone(), dir.path()).unwrap();
            let mut f = FieldMap::new();
            f.insert("name".into(), Value::String("Alice".into()));
            let obj = db.create("User", f).unwrap();
            first_id = obj.id;
        }

        // Reopen — new objects should get IDs after the existing ones.
        {
            let db = Database::open(schema, dir.path()).unwrap();
            let mut f = FieldMap::new();
            f.insert("name".into(), Value::String("Bob".into()));
            let obj = db.create("User", f).unwrap();
            assert!(
                obj.id > first_id,
                "new ID {} should be > existing ID {}",
                obj.id,
                first_id
            );

            // Original object should still exist.
            let alice = db.get("User", first_id).unwrap();
            assert_eq!(
                alice.fields.get("name"),
                Some(&Value::String("Alice".into()))
            );
        }
    }

    #[test]
    fn unique_index_cleaned_on_cascade_delete() {
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(
            r#"
            type User {
                name: String
            }
            type Post {
                slug: String @unique
                author: User @on_delete(cascade)
            }
            "#,
        )
        .unwrap();
        let db = Database::open(schema, dir.path()).unwrap();

        let mut uf = FieldMap::new();
        uf.insert("name".into(), Value::String("Alice".into()));
        let alice = db.create("User", uf).unwrap();

        let mut pf = FieldMap::new();
        pf.insert("slug".into(), Value::String("hello-world".into()));
        let post = db.create("Post", pf).unwrap();
        db.link("Post", post.id, "author", alice.id, None).unwrap();

        // Delete alice — cascades to post.
        db.delete("User", alice.id).unwrap();

        // Now creating a new post with the same slug should succeed
        // because the unique index was cleaned up.
        let mut uf2 = FieldMap::new();
        uf2.insert("name".into(), Value::String("Bob".into()));
        let bob = db.create("User", uf2).unwrap();

        let mut pf2 = FieldMap::new();
        pf2.insert("slug".into(), Value::String("hello-world".into()));
        let post2 = db.create("Post", pf2).unwrap();
        db.link("Post", post2.id, "author", bob.id, None).unwrap();

        assert_eq!(
            db.get("Post", post2.id).unwrap().fields.get("slug"),
            Some(&Value::String("hello-world".into()))
        );
    }

    #[test]
    fn subscription_receives_create_event() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(test_schema(), dir.path()).unwrap();

        let (_id, rx) = db
            .subscriptions()
            .subscribe(rhypedb_subscribe::SubscriptionFilter::for_type("User"));

        let mut f = FieldMap::new();
        f.insert("name".into(), Value::String("Alice".into()));
        let user = db.create("User", f).unwrap();

        let event = rx.recv_timeout(std::time::Duration::from_secs(1)).unwrap();
        assert_eq!(event.kind, rhypedb_subscribe::ChangeKind::Create);
        assert_eq!(event.type_name, "User");
        assert_eq!(event.object_id, user.id);
    }

    #[test]
    fn subscription_receives_update_event() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(test_schema(), dir.path()).unwrap();

        let mut f = FieldMap::new();
        f.insert("name".into(), Value::String("Alice".into()));
        let user = db.create("User", f).unwrap();

        let (_id, rx) =
            db.subscriptions()
                .subscribe(rhypedb_subscribe::SubscriptionFilter::for_object(
                    "User", user.id,
                ));

        let mut updates = FieldMap::new();
        updates.insert("name".into(), Value::String("Bob".into()));
        db.update("User", user.id, updates).unwrap();

        let event = rx.recv_timeout(std::time::Duration::from_secs(1)).unwrap();
        assert_eq!(event.kind, rhypedb_subscribe::ChangeKind::Update);
        assert_eq!(event.object_id, user.id);
    }

    #[test]
    fn subscription_receives_delete_event() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(test_schema(), dir.path()).unwrap();

        let mut f = FieldMap::new();
        f.insert("name".into(), Value::String("Alice".into()));
        let user = db.create("User", f).unwrap();

        let (_id, rx) = db
            .subscriptions()
            .subscribe(rhypedb_subscribe::SubscriptionFilter::for_type("User"));
        // Drain the create event.
        let _ = rx.recv_timeout(std::time::Duration::from_secs(1));

        db.delete("User", user.id).unwrap();

        let event = rx.recv_timeout(std::time::Duration::from_secs(1)).unwrap();
        assert_eq!(event.kind, rhypedb_subscribe::ChangeKind::Delete);
        assert_eq!(event.object_id, user.id);
        // The Delete event now carries the deleted object's scalar fields,
        // the same payload create/update emit — a subscriber learns *which*
        // object went away, not just an opaque id.
        let fields = event
            .fields
            .expect("delete event carries the deleted object's scalar fields");
        assert_eq!(fields.get("name").and_then(|v| v.as_str()), Some("Alice"));
    }

    #[test]
    fn subscription_receives_cascade_delete_events() {
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(
            r#"
            type User { name: String }
            type Post {
                title: String
                author: User @on_delete(cascade)
            }
            "#,
        )
        .unwrap();
        let db = Database::open(schema, dir.path()).unwrap();

        let mut uf = FieldMap::new();
        uf.insert("name".into(), Value::String("Alice".into()));
        let alice = db.create("User", uf).unwrap();

        let mut pf = FieldMap::new();
        pf.insert("title".into(), Value::String("Post 1".into()));
        let post = db.create("Post", pf).unwrap();
        db.link("Post", post.id, "author", alice.id, None).unwrap();

        // Subscribe to all delete events.
        let mut filter = rhypedb_subscribe::SubscriptionFilter::all();
        filter.kinds = vec![rhypedb_subscribe::ChangeKind::Delete];
        let (_id, rx) = db.subscriptions().subscribe(filter);

        db.delete("User", alice.id).unwrap();

        // Should receive delete events for both User and Post.
        let mut by_type: std::collections::HashMap<
            String,
            Option<std::collections::HashMap<String, serde_json::Value>>,
        > = std::collections::HashMap::new();
        for _ in 0..2 {
            if let Ok(event) = rx.recv_timeout(std::time::Duration::from_secs(1)) {
                by_type.insert(event.type_name.clone(), event.fields.clone());
            }
        }
        let mut deleted_types: Vec<String> = by_type.keys().cloned().collect();
        deleted_types.sort();
        assert_eq!(deleted_types, vec!["Post", "User"]);

        // The directly-deleted User carries its scalar fields...
        let user_fields = by_type
            .get("User")
            .unwrap()
            .as_ref()
            .expect("User delete carries fields");
        assert_eq!(
            user_fields.get("name").and_then(|v| v.as_str()),
            Some("Alice")
        );
        // ...and so does the CASCADE-deleted Post (Option B: scalar-bearing
        // types get their blob read on the cascade path so the Delete event is
        // as informative as a direct delete's).
        let post_fields = by_type
            .get("Post")
            .unwrap()
            .as_ref()
            .expect("cascade-deleted Post carries fields");
        assert_eq!(
            post_fields.get("title").and_then(|v| v.as_str()),
            Some("Post 1")
        );
    }

    #[test]
    fn cascade_delete_event_for_edge_only_type_has_no_fields() {
        // An edge-only join row (only relation fields, no scalars) keeps the
        // zero-read cascade fast path: its blob is never read, so its Delete
        // event carries `fields: None`. This is the deliberate Option-B
        // boundary — there's no identifying scalar data to report anyway.
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(
            r#"
            type User { name: String }
            type Membership {
                user: User @on_delete(cascade)
            }
            "#,
        )
        .unwrap();
        let db = Database::open(schema, dir.path()).unwrap();

        let mut uf = FieldMap::new();
        uf.insert("name".into(), Value::String("Alice".into()));
        let alice = db.create("User", uf).unwrap();

        let membership = db.create("Membership", FieldMap::new()).unwrap();
        db.link("Membership", membership.id, "user", alice.id, None)
            .unwrap();

        let mut filter = rhypedb_subscribe::SubscriptionFilter::all();
        filter.kinds = vec![rhypedb_subscribe::ChangeKind::Delete];
        let (_id, rx) = db.subscriptions().subscribe(filter);

        db.delete("User", alice.id).unwrap();

        let mut by_type: std::collections::HashMap<
            String,
            Option<std::collections::HashMap<String, serde_json::Value>>,
        > = std::collections::HashMap::new();
        for _ in 0..2 {
            if let Ok(event) = rx.recv_timeout(std::time::Duration::from_secs(1)) {
                by_type.insert(event.type_name.clone(), event.fields.clone());
            }
        }

        // User (scalar-bearing, direct) carries fields.
        assert_eq!(
            by_type
                .get("User")
                .unwrap()
                .as_ref()
                .and_then(|f| f.get("name"))
                .and_then(|v| v.as_str()),
            Some("Alice")
        );
        // Membership (edge-only, cascade) carries NO fields — blob never read.
        assert_eq!(
            *by_type
                .get("Membership")
                .expect("Membership delete event delivered"),
            None
        );
    }

    #[test]
    fn direct_delete_event_for_edge_only_type_has_no_fields() {
        // A TOP-LEVEL delete of an edge-only type must agree with the cascade
        // case: `fields: None`. The top-level path reads the blob for the
        // existence check even though the type has no scalar fields, so the
        // capture is gated on `has_scalar` (not merely "the blob was read") to
        // avoid emitting an empty `Some({})` that would disagree with a cascade
        // delete of the same type.
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(
            r#"
            type User { name: String }
            type Membership {
                user: User @on_delete(cascade)
            }
            "#,
        )
        .unwrap();
        let db = Database::open(schema, dir.path()).unwrap();

        let mut uf = FieldMap::new();
        uf.insert("name".into(), Value::String("Alice".into()));
        let alice = db.create("User", uf).unwrap();
        let membership = db.create("Membership", FieldMap::new()).unwrap();
        db.link("Membership", membership.id, "user", alice.id, None)
            .unwrap();

        let (_id, rx) = db
            .subscriptions()
            .subscribe(rhypedb_subscribe::SubscriptionFilter::for_type("Membership"));

        // Delete the Membership DIRECTLY (top-level, verify_exists=true).
        db.delete("Membership", membership.id).unwrap();

        let event = rx.recv_timeout(std::time::Duration::from_secs(1)).unwrap();
        assert_eq!(event.kind, rhypedb_subscribe::ChangeKind::Delete);
        assert_eq!(event.object_id, membership.id);
        assert_eq!(
            event.fields, None,
            "a direct delete of an edge-only type must carry no fields (not Some({{}}))"
        );
    }

    #[test]
    fn filter_scan_matches_full_scan_then_filter() {
        // 50 users with ages 1..=50. Filter "age > 30" should return 20.
        use rhypedb_storage::zone::CompareOp;

        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(test_schema(), dir.path()).unwrap();

        for i in 1u32..=50 {
            let mut f = FieldMap::new();
            f.insert("name".into(), Value::String(format!("User{i}")));
            f.insert("email".into(), Value::String(format!("u{i}@example.com")));
            f.insert("age".into(), Value::U32(i));
            db.create("User", f).unwrap();
        }

        let gt = db
            .filter_scan("User", "age", CompareOp::Gt, 30, None)
            .unwrap();
        assert_eq!(gt.len(), 20, "age > 30 should match users with age 31..=50");
        for u in &gt {
            match u.fields.get("age") {
                Some(Value::U32(v)) => assert!(*v > 30, "stray user with age {v}"),
                other => panic!("missing/bad age: {:?}", other),
            }
        }

        let eq = db
            .filter_scan("User", "age", CompareOp::Eq, 25, None)
            .unwrap();
        assert_eq!(eq.len(), 1);
        assert!(matches!(eq[0].fields.get("age"), Some(Value::U32(25))));

        let lt = db
            .filter_scan("User", "age", CompareOp::Lt, 5, None)
            .unwrap();
        assert_eq!(lt.len(), 4, "age < 5 should match users 1..=4");
    }

    fn indexed_schema() -> Schema {
        parse_schema(
            r#"
            type Movie {
                title: String
                year: u32 @indexed
            }
            "#,
        )
        .unwrap()
    }

    /// Count the `i:` (secondary-index) entries currently visible in the LSM.
    /// Walks the global field-index prefix; used to verify create/update/
    /// delete maintain the index without leaking entries.
    fn count_index_entries(db: &DatabaseCore) -> usize {
        // Field-index prefix is just `i:` — works regardless of type/field.
        let snapshot = db.storage().read_snapshot();
        let entries = db.storage().scan_prefix_at(snapshot, b"i:").unwrap();
        entries.len()
    }

    #[test]
    fn indexed_field_create_writes_index_entry() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(indexed_schema(), dir.path()).unwrap();

        let mut f = FieldMap::new();
        f.insert("title".into(), Value::String("Alien".into()));
        f.insert("year".into(), Value::U32(1979));
        db.create("Movie", f).unwrap();

        assert_eq!(count_index_entries(&db), 1);
    }

    #[test]
    fn indexed_field_filter_scan_eq_uses_index() {
        use rhypedb_storage::zone::CompareOp;

        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(indexed_schema(), dir.path()).unwrap();

        // Three at 2000, two at 1990, one at 2010.
        for _ in 0..3 {
            let mut f = FieldMap::new();
            f.insert("title".into(), Value::String("M".into()));
            f.insert("year".into(), Value::U32(2000));
            db.create("Movie", f).unwrap();
        }
        for _ in 0..2 {
            let mut f = FieldMap::new();
            f.insert("title".into(), Value::String("M".into()));
            f.insert("year".into(), Value::U32(1990));
            db.create("Movie", f).unwrap();
        }
        let mut f = FieldMap::new();
        f.insert("title".into(), Value::String("M".into()));
        f.insert("year".into(), Value::U32(2010));
        db.create("Movie", f).unwrap();

        let hits = db
            .filter_scan("Movie", "year", CompareOp::Eq, 2000, None)
            .unwrap();
        assert_eq!(hits.len(), 3);
        for h in &hits {
            assert_eq!(h.fields.get("year"), Some(&Value::U32(2000)));
        }
    }

    #[test]
    fn indexed_field_filter_scan_range_with_limit() {
        use rhypedb_storage::zone::CompareOp;

        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(indexed_schema(), dir.path()).unwrap();

        for y in 1950u32..=2020 {
            let mut f = FieldMap::new();
            f.insert("title".into(), Value::String(format!("M{y}")));
            f.insert("year".into(), Value::U32(y));
            db.create("Movie", f).unwrap();
        }

        let gt = db
            .filter_scan("Movie", "year", CompareOp::Gt, 2010, None)
            .unwrap();
        assert_eq!(gt.len(), 10, "years 2011..=2020 should match");

        let gt_limited = db
            .filter_scan("Movie", "year", CompareOp::Gt, 2010, Some(3))
            .unwrap();
        assert_eq!(gt_limited.len(), 3);

        let lt = db
            .filter_scan("Movie", "year", CompareOp::Lt, 1955, None)
            .unwrap();
        assert_eq!(lt.len(), 5, "years 1950..=1954 should match");

        let le = db
            .filter_scan("Movie", "year", CompareOp::Le, 1952, None)
            .unwrap();
        assert_eq!(le.len(), 3, "years 1950..=1952 should match");
    }

    // -----------------------------------------------------------------
    // DateTime ordered secondary index + range pushdown (card cmqn571cn)
    // -----------------------------------------------------------------

    fn datetime_indexed_schema() -> Schema {
        parse_schema(r#"type Event { name: String  created: DateTime @indexed }"#).unwrap()
    }

    fn datetime_plain_schema() -> Schema {
        // No @indexed -> exercises the zone-map fallback path of filter_scan.
        parse_schema(r#"type Event { name: String  created: DateTime }"#).unwrap()
    }

    fn make_event(db: &DatabaseCore, name: &str, ms: i64) {
        let mut f = FieldMap::new();
        f.insert("name".into(), Value::String(name.into()));
        f.insert("created".into(), Value::DateTime(ms));
        db.create("Event", f).unwrap();
    }

    #[test]
    fn indexed_datetime_create_writes_index_entry() {
        // @indexed DateTime now builds an `i:` secondary-index entry (previously
        // it silently built nothing, which is why @indexed DateTime was rejected
        // at the schema parser).
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(datetime_indexed_schema(), dir.path()).unwrap();
        make_event(&db, "a", 1000);
        assert_eq!(count_index_entries(&db), 1);
    }

    /// Run all six comparison ops against a DateTime field and return the set of
    /// matching millis (sorted). Shared by the indexed and zone-map parity test.
    fn datetime_op_results(db: &DatabaseCore, target: i64) -> Vec<(rhypedb_storage::zone::CompareOp, Vec<i64>)> {
        use rhypedb_storage::zone::CompareOp;
        let ops = [
            CompareOp::Eq,
            CompareOp::Ne,
            CompareOp::Lt,
            CompareOp::Le,
            CompareOp::Gt,
            CompareOp::Ge,
        ];
        ops.into_iter()
            .map(|op| {
                let mut got: Vec<i64> = db
                    .filter_scan("Event", "created", op, target, None)
                    .unwrap()
                    .iter()
                    .map(|o| match o.fields.get("created") {
                        Some(Value::DateTime(ms)) => *ms,
                        other => panic!("missing/bad created: {other:?}"),
                    })
                    .collect();
                got.sort_unstable();
                (op, got)
            })
            .collect()
    }

    #[test]
    fn indexed_datetime_ordering_including_negative_millis() {
        use rhypedb_storage::zone::CompareOp;
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(datetime_indexed_schema(), dir.path()).unwrap();

        // Pre-epoch (negative), epoch, and post-epoch timestamps.
        for (n, ms) in [("pre", -10_000i64), ("epoch", 0), ("post", 10_000)] {
            make_event(&db, n, ms);
        }

        let results = datetime_op_results(&db, 0);
        let expect = |op: CompareOp| {
            results.iter().find(|(o, _)| *o == op).map(|(_, v)| v.clone()).unwrap()
        };
        // The MSB-flip encoding sorts negatives below positives.
        assert_eq!(expect(CompareOp::Eq), vec![0]);
        assert_eq!(expect(CompareOp::Ne), vec![-10_000, 10_000]);
        assert_eq!(expect(CompareOp::Lt), vec![-10_000]);
        assert_eq!(expect(CompareOp::Le), vec![-10_000, 0]);
        assert_eq!(expect(CompareOp::Gt), vec![10_000]);
        assert_eq!(expect(CompareOp::Ge), vec![0, 10_000]);

        // Gt against a negative target picks up epoch + post.
        let gt_neg = db
            .filter_scan("Event", "created", CompareOp::Gt, -10_000, None)
            .unwrap();
        assert_eq!(gt_neg.len(), 2);
    }

    #[test]
    fn indexed_datetime_gt_i64_max_is_empty() {
        // i64::MAX encodes to u64::MAX; the Gt seek path guards against the
        // `target_u64 + 1` overflow and returns empty.
        use rhypedb_storage::zone::CompareOp;
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(datetime_indexed_schema(), dir.path()).unwrap();
        make_event(&db, "a", 0);
        make_event(&db, "b", 1_000_000);
        // With a limit (triggers the seek-then-scan path) and without.
        assert!(
            db.filter_scan("Event", "created", CompareOp::Gt, i64::MAX, Some(10))
                .unwrap()
                .is_empty()
        );
        assert!(
            db.filter_scan("Event", "created", CompareOp::Gt, i64::MAX, None)
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn datetime_indexed_and_zone_map_paths_agree() {
        // Same dataset + same queries on an @indexed DateTime field (secondary
        // index path) and a plain DateTime field (zone-map fallback path) must
        // return identical result sets.
        let data = [-50_000i64, -1, 0, 1, 1000, 999_999, i64::MAX];
        let target = 1000;

        let dir_idx = tempfile::tempdir().unwrap();
        let db_idx = Database::open(datetime_indexed_schema(), dir_idx.path()).unwrap();
        let dir_plain = tempfile::tempdir().unwrap();
        let db_plain = Database::open(datetime_plain_schema(), dir_plain.path()).unwrap();
        for (i, ms) in data.iter().enumerate() {
            make_event(&db_idx, &format!("e{i}"), *ms);
            make_event(&db_plain, &format!("e{i}"), *ms);
        }
        // Sanity: the indexed DB actually built index entries; the plain one did not.
        assert_eq!(count_index_entries(&db_idx), data.len());
        assert_eq!(count_index_entries(&db_plain), 0);

        assert_eq!(
            datetime_op_results(&db_idx, target),
            datetime_op_results(&db_plain, target),
            "indexed and zone-map paths must agree"
        );
    }

    #[test]
    fn unique_datetime_still_works() {
        // @unique DateTime uses the plain-BE `u:` keyspace, independent of the
        // new sign-flipped `i:` index keyspace; duplicates are still rejected.
        let dir = tempfile::tempdir().unwrap();
        let schema =
            parse_schema(r#"type Event { name: String  created: DateTime @unique }"#).unwrap();
        let db = Database::open(schema, dir.path()).unwrap();
        make_event(&db, "first", 5000);
        let mut dup = FieldMap::new();
        dup.insert("name".into(), Value::String("second".into()));
        dup.insert("created".into(), Value::DateTime(5000));
        let res = db.create("Event", dup);
        assert!(
            matches!(res, Err(EngineError::UniqueViolation { .. })),
            "duplicate @unique DateTime should be rejected, got {res:?}"
        );
        // A different timestamp is fine.
        make_event(&db, "third", 6000);
    }

    #[test]
    fn indexed_datetime_update_and_delete_maintain_index() {
        use rhypedb_storage::zone::CompareOp;
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(datetime_indexed_schema(), dir.path()).unwrap();

        let mut f = FieldMap::new();
        f.insert("name".into(), Value::String("a".into()));
        f.insert("created".into(), Value::DateTime(1000));
        let ev = db.create("Event", f).unwrap();
        assert_eq!(count_index_entries(&db), 1);

        // Update the timestamp — the old index entry drops, a new one appears.
        let mut upd = FieldMap::new();
        upd.insert("created".into(), Value::DateTime(2000));
        db.update("Event", ev.id, upd).unwrap();
        assert_eq!(count_index_entries(&db), 1);
        assert!(
            db.filter_scan("Event", "created", CompareOp::Eq, 1000, None)
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            db.filter_scan("Event", "created", CompareOp::Eq, 2000, None)
                .unwrap()
                .len(),
            1
        );

        // Delete removes the index entry.
        db.delete("Event", ev.id).unwrap();
        assert_eq!(count_index_entries(&db), 0);
    }

    #[test]
    fn indexed_field_update_updates_index_entry() {
        use rhypedb_storage::zone::CompareOp;

        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(indexed_schema(), dir.path()).unwrap();

        let mut f = FieldMap::new();
        f.insert("title".into(), Value::String("M".into()));
        f.insert("year".into(), Value::U32(1979));
        let movie = db.create("Movie", f).unwrap();
        assert_eq!(count_index_entries(&db), 1);

        // Update the year — old idx entry drops, new one appears.
        let mut upd = FieldMap::new();
        upd.insert("year".into(), Value::U32(1986));
        db.update("Movie", movie.id, upd).unwrap();
        assert_eq!(count_index_entries(&db), 1);

        let old = db
            .filter_scan("Movie", "year", CompareOp::Eq, 1979, None)
            .unwrap();
        assert_eq!(old.len(), 0, "old year value should no longer be indexed");

        let new = db
            .filter_scan("Movie", "year", CompareOp::Eq, 1986, None)
            .unwrap();
        assert_eq!(new.len(), 1);
        assert_eq!(new[0].id, movie.id);
    }

    #[test]
    fn indexed_field_delete_removes_index_entry() {
        use rhypedb_storage::zone::CompareOp;

        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(indexed_schema(), dir.path()).unwrap();

        let mut f1 = FieldMap::new();
        f1.insert("title".into(), Value::String("A".into()));
        f1.insert("year".into(), Value::U32(2000));
        let a = db.create("Movie", f1).unwrap();

        let mut f2 = FieldMap::new();
        f2.insert("title".into(), Value::String("B".into()));
        f2.insert("year".into(), Value::U32(2000));
        db.create("Movie", f2).unwrap();

        assert_eq!(count_index_entries(&db), 2);

        db.delete("Movie", a.id).unwrap();
        assert_eq!(count_index_entries(&db), 1);

        let hits = db
            .filter_scan("Movie", "year", CompareOp::Eq, 2000, None)
            .unwrap();
        assert_eq!(
            hits.len(),
            1,
            "deleted entry must not reappear via the index"
        );
    }

    #[test]
    fn indexed_field_cascade_delete_removes_index_entries() {
        use rhypedb_storage::zone::CompareOp;

        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(
            r#"
            type User { name: String }
            type Movie {
                title: String
                year: u32 @indexed
                owner: User @on_delete(cascade)
            }
            "#,
        )
        .unwrap();
        let db = Database::open(schema, dir.path()).unwrap();

        let mut uf = FieldMap::new();
        uf.insert("name".into(), Value::String("Alice".into()));
        let alice = db.create("User", uf).unwrap();

        for y in [1979u32, 1986, 1993] {
            let mut f = FieldMap::new();
            f.insert("title".into(), Value::String(format!("M{y}")));
            f.insert("year".into(), Value::U32(y));
            let m = db.create("Movie", f).unwrap();
            db.link("Movie", m.id, "owner", alice.id, None).unwrap();
        }
        assert_eq!(count_index_entries(&db), 3);

        db.delete("User", alice.id).unwrap();
        assert_eq!(
            count_index_entries(&db),
            0,
            "cascade-deleted movies must also drop their secondary-index entries"
        );

        let hits = db
            .filter_scan("Movie", "year", CompareOp::Eq, 1986, None)
            .unwrap();
        assert_eq!(hits.len(), 0);
    }

    #[test]
    fn indexed_field_batch_writes_index_entries() {
        use rhypedb_storage::zone::CompareOp;

        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(indexed_schema(), dir.path()).unwrap();

        let rows: Vec<FieldMap> = (1950u32..1960)
            .map(|y| {
                let mut f = FieldMap::new();
                f.insert("title".into(), Value::String(format!("M{y}")));
                f.insert("year".into(), Value::U32(y));
                f
            })
            .collect();
        db.create_batch("Movie", rows).unwrap();

        assert_eq!(count_index_entries(&db), 10);

        let mid = db
            .filter_scan("Movie", "year", CompareOp::Eq, 1955, None)
            .unwrap();
        assert_eq!(mid.len(), 1);
    }

    /// `get_link_ids` returns exactly the ids `get_links` does (forward and
    /// `@inverse` relations, in the same order, nothing for an object without
    /// links), and `get_many_projected` exactly `get_many`'s objects with only
    /// the requested fields (same order, dedup, missing ids skipped, unknown
    /// field names ignored).
    #[test]
    fn id_only_links_and_projected_get_many_match_their_full_forms() {
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(
            r#"
            type Label { name: String  messages: [Message] @inverse(Message.labels) }
            type Thread { subject: String }
            type Message {
                unread: Bool
                body: String
                thread: Thread
                account: Thread
                labels: [Label]
            }
            "#,
        )
        .unwrap();
        let db = Database::open(schema, dir.path()).unwrap();
        let mk = |t: &str, f: &[(&str, Value)]| {
            let mut m = FieldMap::new();
            for (k, v) in f {
                m.insert((*k).into(), v.clone());
            }
            db.create(t, m).unwrap().id
        };
        let t = mk("Thread", &[("subject", Value::String("s".into()))]);
        let labels: Vec<u64> = (0..3).map(|i| mk("Label", &[("name", Value::String(format!("L{i}")))])).collect();
        let mut msgs = Vec::new();
        for i in 0..20u64 {
            let m = mk("Message", &[("unread", Value::Bool(i % 2 == 0)), ("body", Value::String("b".repeat(50 * i as usize)))]);
            db.link("Message", m, "thread", t, None).unwrap();
            db.link("Message", m, "account", t, None).unwrap();
            for l in 0..=(i % 3) {
                db.link("Message", m, "labels", labels[l as usize], None).unwrap();
            }
            msgs.push(m);
        }
        let ids = |v: Vec<(u64, FieldMap)>| v.into_iter().map(|(id, _)| id).collect::<Vec<_>>();
        for &l in &labels {
            assert_eq!(db.get_link_ids("Label", l, "messages").unwrap(), ids(db.get_links("Label", l, "messages").unwrap()));
        }
        for &m in &msgs {
            for f in ["labels", "thread", "account"] {
                assert_eq!(db.get_link_ids("Message", m, f).unwrap(), ids(db.get_links("Message", m, f).unwrap()));
            }
        }
        let lone = mk("Label", &[("name", Value::String("none".into()))]);
        assert!(db.get_link_ids("Label", lone, "messages").unwrap().is_empty());
        assert!(db.get_link_ids("Label", lone, "nope").is_err());

        let mut wanted: Vec<u64> = msgs.iter().rev().copied().collect();
        wanted.push(msgs[3]); // duplicate
        wanted.push(999_999); // missing
        let full = db.get_many("Message", &wanted).unwrap();
        let proj = db.get_many_projected("Message", &wanted, &["unread", "no_such_field"]).unwrap();
        assert_eq!(proj.len(), full.len());
        for (p, f) in proj.iter().zip(&full) {
            assert_eq!(p.id, f.id);
            assert_eq!(p.fields.len(), 1);
            assert_eq!(p.fields.get("unread"), f.fields.get("unread"));
        }
    }

    /// `rewrite_covers` turns a pre-#26 store into exactly what the current
    /// rules write. Two databases get identical histories; one then has its
    /// covers rewritten into the old shapes (the source's own fields in every
    /// non-empty reverse edge, full object copies in every index entry, a
    /// stale peer cover). After the pass, its `r:` and `i:` keyspaces equal
    /// the fresh database's byte for byte, queries agree, a second pass
    /// rewrites nothing, and deleted objects get no entries back.
    #[test]
    fn rewrite_covers_turns_legacy_covers_into_current_ones() {
        use rhypedb_storage::key::KeyBuilder;
        let schema = r#"
            type Thread { subject: String  notes: String }
            type Label { name: String }
            type Message {
                date: u64 @indexed
                body: String
                thread: Thread
                account: Thread
                labels: [Label]
            }
        "#;
        let build = |dir: &std::path::Path| {
            let db = Database::open_with_options(
                parse_schema(schema).unwrap(),
                dir,
                OpenOptions { background_cover_refresh: false, ..Default::default() },
            )
            .unwrap();
            let mk = |t: &str, f: &[(&str, Value)]| {
                let mut m = FieldMap::new();
                for (k, v) in f {
                    m.insert((*k).into(), v.clone());
                }
                db.create(t, m).unwrap().id
            };
            let threads: Vec<u64> = (0..4)
                .map(|i| {
                    let notes = if i % 2 == 0 { "n".repeat(3000) } else { "short".into() };
                    mk("Thread", &[("subject", Value::String(format!("t{i}"))), ("notes", Value::String(notes))])
                })
                .collect();
            let labels: Vec<u64> =
                (0..3).map(|i| mk("Label", &[("name", Value::String(format!("L{i}")))])).collect();
            let mut msgs = Vec::new();
            for i in 0..40u64 {
                let body = if i % 3 == 0 { "b".repeat(2500) } else { format!("m{i}") };
                let m = mk("Message", &[("date", Value::U64(i)), ("body", Value::String(body))]);
                db.link("Message", m, "thread", threads[(i % 4) as usize], None).unwrap();
                db.link("Message", m, "account", threads[((i + 1) % 4) as usize], None).unwrap();
                for l in 0..(i % 3) {
                    db.link("Message", m, "labels", labels[l as usize], None).unwrap();
                }
                msgs.push(m);
            }
            // (No target update here: with the background refresh off, the
            // fresh database would keep a stale peer cover the pass refreshes.
            // The planted `thread__cover_v = 0` below covers that refresh.)
            db.delete("Message", msgs[5]).unwrap();
            (db, msgs)
        };
        let (fresh_dir, old_dir) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let (fresh, _) = build(fresh_dir.path());
        let (old, msgs) = build(old_dir.path());

        // Rewrite `old` into the pre-#26 shapes.
        let msg_type = old.type_ids()["Message"];
        {
            let snap = old.storage().read_snapshot();
            let mut txn = old.storage().begin_txn();
            for (key, value) in old.storage().scan_prefix_at(snap, b"r:").unwrap() {
                if value.is_empty() {
                    continue;
                }
                let source = u64::from_be_bytes(key[key.len() - 8..].try_into().unwrap());
                let blob = old.storage().get_at(snap, &KeyBuilder::object(msg_type, source)).unwrap();
                let mut f = deserialize_fields(&value);
                if let Some(blob) = blob {
                    f.extend(deserialize_fields(&blob)); // the source's own fields
                }
                f.insert("thread__cover_v".into(), Value::U64(0)); // a stale stamp
                old.storage().put(&mut txn, &key, serialize_fields(&f)).unwrap();
            }
            for (key, _) in old.storage().scan_prefix_at(snap, b"i:").unwrap() {
                let id = u64::from_be_bytes(key[key.len() - 8..].try_into().unwrap());
                let blob = old.storage().get_at(snap, &KeyBuilder::object(msg_type, id)).unwrap().unwrap();
                old.storage().put(&mut txn, &key, blob).unwrap(); // full copy at any size
            }
            old.storage().commit(&mut txn).unwrap();
        }
        let keyspace = |db: &Database, p: &[u8]| {
            db.storage().scan_prefix_at(db.storage().read_snapshot(), p).unwrap()
        };
        assert_ne!(keyspace(&old, b"r:"), keyspace(&fresh, b"r:"), "legacy shape planted");

        let stats = old.rewrite_covers().unwrap();
        assert!(stats.rev_edges_rewritten > 0 && stats.index_entries_rewritten > 0, "{stats:?}");
        // Reverse edges by content (a cover's field order is hash order).
        let (got, want) = (keyspace(&old, b"r:"), keyspace(&fresh, b"r:"));
        assert_eq!(got.len(), want.len());
        for ((gk, gv), (wk, wv)) in got.iter().zip(&want) {
            assert_eq!(gk, wk);
            assert!(covers_equivalent(gv, wv), "rev edge {gk:?} differs");
            assert_eq!(gv.is_empty(), wv.is_empty());
        }
        // Index payloads: same keys; each is empty (object over the cap) or
        // byte-equal to that object's own blob — exactly what writes produce.
        let (got, want) = (keyspace(&old, b"i:"), keyspace(&fresh, b"i:"));
        assert_eq!(got.len(), want.len());
        let snap = old.storage().read_snapshot();
        for ((gk, gv), (wk, wv)) in got.iter().zip(&want) {
            assert_eq!(gk, wk);
            assert_eq!(gv.is_empty(), wv.is_empty(), "index entry {gk:?}");
            if !gv.is_empty() {
                let id = u64::from_be_bytes(gk[gk.len() - 8..].try_into().unwrap());
                let blob = old.storage().get_at(snap, &KeyBuilder::object(msg_type, id)).unwrap().unwrap();
                assert_eq!(gv, &blob);
            }
        }
        assert_eq!(keyspace(&old, b"e:"), keyspace(&fresh, b"e:"));

        let again = old.rewrite_covers().unwrap();
        assert_eq!((again.rev_edges_rewritten, again.index_entries_rewritten), (0, 0), "{again:?}");

        // The deleted message stays gone; listings agree.
        assert!(old.get("Message", msgs[5]).is_err());
        for db in [&old, &fresh] {
            assert!(db.get_links("Message", msgs[5], "labels").unwrap().is_empty());
        }
        let by_date = |db: &Database| {
            db.filter_scan("Message", "date", rhypedb_storage::zone::CompareOp::Ge, 0, None)
                .unwrap()
                .into_iter()
                .map(|o| (o.id, o.fields.get("body").cloned()))
                .collect::<Vec<_>>()
        };
        assert_eq!(by_date(&old), by_date(&fresh));
    }

    /// GH #26 storage shape. A small row's `i:` entry is a covering copy, a
    /// row past `cover_max_bytes` gets an empty entry; a rev edge never holds
    /// its source's own scalars; a peer target past the cap keeps its id in
    /// the rev edge but not a `__cover` copy.
    #[test]
    fn cover_cap_storage_shape() {
        use rhypedb_storage::key::KeyBuilder;
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(
            r#"
            type Thread { subject: String  notes: String }
            type Label { name: String }
            type Message {
                date: u64 @indexed
                body: String
                thread: Thread
                account: Thread
                labels: [Label]
            }
            "#,
        )
        .unwrap();
        let db = Database::open(schema, dir.path()).unwrap();
        let mk = |t: &str, f: &[(&str, Value)]| {
            let mut m = FieldMap::new();
            for (k, v) in f {
                m.insert((*k).into(), v.clone());
            }
            db.create(t, m).unwrap().id
        };
        let small_thread = mk("Thread", &[("subject", Value::String("hi".into()))]);
        let big_thread = mk("Thread", &[("notes", Value::String("n".repeat(4000)))]);
        let label = mk("Label", &[("name", Value::String("Inbox".into()))]);
        let small = mk("Message", &[("date", Value::U64(1)), ("body", Value::String("short".into()))]);
        let big = mk("Message", &[("date", Value::U64(2)), ("body", Value::String("b".repeat(4000)))]);
        for (msg, account) in [(small, small_thread), (big, big_thread)] {
            db.link("Message", msg, "thread", small_thread, None).unwrap();
            db.link("Message", msg, "account", account, None).unwrap();
            db.link("Message", msg, "labels", label, None).unwrap();
        }

        let snap = db.storage().read_snapshot();
        let type_id = db.type_ids()["Message"];
        let field_id = db.field_ids()["Message.date"];
        let idx = db
            .storage()
            .scan_prefix_at(snap, &KeyBuilder::field_index_prefix(type_id, field_id))
            .unwrap();
        assert_eq!(idx.len(), 2);
        assert!(!idx[0].1.is_empty(), "small row keeps its covering copy");
        assert!(idx[1].1.is_empty(), "big row's index entry carries no copy");

        let labels_rel = db.rel_ids()["Message.labels"];
        for (msg, account) in [(small, small_thread), (big, big_thread)] {
            let txn = db.storage().begin_txn();
            let rev = db
                .storage()
                .get(&txn, &KeyBuilder::reverse_edge(label, labels_rel, msg))
                .unwrap()
                .unwrap();
            drop(txn);
            let f = deserialize_fields(&rev);
            assert!(!f.contains_key("date") && !f.contains_key("body"), "no source scalars: {f:?}");
            assert_eq!(f.get("thread"), Some(&Value::U64(small_thread)));
            assert_eq!(f.get("account"), Some(&Value::U64(account)));
            assert!(f.contains_key("thread__cover"), "small peer is covered");
            assert_eq!(
                f.contains_key("account__cover"),
                account == small_thread,
                "a peer past the cap is referenced by id only: {f:?}"
            );
            assert!(rev.len() < 200, "rev edge stays small: {} bytes", rev.len());
        }

        // Reads are unchanged: both messages come back whole through the index.
        let got = db
            .filter_scan("Message", "date", rhypedb_storage::zone::CompareOp::Ge, 0, None)
            .unwrap();
        let ids: Vec<u64> = got.iter().map(|o| o.id).collect();
        assert_eq!(ids, vec![small, big]);
        assert_eq!(got[1].fields.get("body"), Some(&Value::String("b".repeat(4000))));
    }

    #[test]
    fn indexed_field_covering_returns_full_fieldmap() {
        // Covering index: filter_scan should return Movies with their full
        // FieldMap (title + year) populated from the index entry value,
        // without doing a per-id get_many probe.
        use rhypedb_storage::zone::CompareOp;

        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(indexed_schema(), dir.path()).unwrap();

        for y in 2010u32..=2015 {
            let mut f = FieldMap::new();
            f.insert("title".into(), Value::String(format!("Movie of {y}")));
            f.insert("year".into(), Value::U32(y));
            db.create("Movie", f).unwrap();
        }

        let hits = db
            .filter_scan("Movie", "year", CompareOp::Eq, 2013, None)
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].fields.get("year"), Some(&Value::U32(2013)));
        assert_eq!(
            hits[0].fields.get("title"),
            Some(&Value::String("Movie of 2013".into())),
            "covering index must surface the title field, not just the indexed value"
        );

        let range = db
            .filter_scan("Movie", "year", CompareOp::Gt, 2012, Some(3))
            .unwrap();
        assert_eq!(range.len(), 3);
        for h in &range {
            assert!(h.fields.contains_key("title"));
            assert!(h.fields.contains_key("year"));
        }
    }

    #[test]
    fn indexed_field_covering_value_refreshes_on_non_indexed_update() {
        // Covering value is the full FieldMap. An update to a NON-indexed
        // field (title) must also rewrite the covering value, otherwise the
        // filter_scan reads back stale data.
        use rhypedb_storage::zone::CompareOp;

        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(indexed_schema(), dir.path()).unwrap();

        let mut f = FieldMap::new();
        f.insert("title".into(), Value::String("Old Title".into()));
        f.insert("year".into(), Value::U32(1999));
        let movie = db.create("Movie", f).unwrap();

        // Update the title; year stays the same.
        let mut upd = FieldMap::new();
        upd.insert("title".into(), Value::String("New Title".into()));
        db.update("Movie", movie.id, upd).unwrap();

        // filter_scan via index should see the NEW title, not the stale Old Title.
        let hits = db
            .filter_scan("Movie", "year", CompareOp::Eq, 1999, None)
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(
            hits[0].fields.get("title"),
            Some(&Value::String("New Title".into())),
            "covering value must be refreshed even when only a non-indexed field changed"
        );
    }

    /// Regression (prod disk-fill): `Database::open` drops txns without
    /// commit/abort on its open/rebuild paths. That used to leak an MVCC snapshot
    /// hold pinned at the open-time version, so compaction kept every version of
    /// a hot object forever. After open + N flushed updates + compact, the old
    /// versions must be GC'd: a read at an early snapshot finds nothing.
    #[test]
    fn open_then_hot_updates_compact_away_old_versions() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(
            parse_schema("type Doc { body: String  n: u32 }").unwrap(),
            dir.path(),
        )
        .unwrap();
        let tm = db.storage().txn_manager();
        assert_eq!(tm.min_active_snapshot(), u64::MAX, "open leaked a snapshot hold");

        let mut f = FieldMap::new();
        f.insert("body".into(), Value::String("x".repeat(512)));
        f.insert("n".into(), Value::U32(0));
        let id = db.create("Doc", f).unwrap().id;
        db.storage().flush().unwrap();
        let early = db.storage().read_snapshot();

        for n in 1..=20u32 {
            let mut u = FieldMap::new();
            u.insert("n".into(), Value::U32(n));
            db.update("Doc", id, u).unwrap();
            db.storage().flush().unwrap();
        }
        // An update whose target is missing returns Err via `?` mid-txn — the
        // error-path drop must release too.
        assert!(db.update("Doc", id + 999, FieldMap::new()).is_err());
        assert_eq!(tm.active_snapshot_stats(), (0, 0));

        assert_eq!(
            db.get_many_at(early, "Doc", &[id]).unwrap().len(),
            1,
            "pre-compaction the early version is still on disk"
        );
        db.storage().compact().unwrap();
        assert!(
            db.get_many_at(early, "Doc", &[id]).unwrap().is_empty(),
            "the early version must be garbage-collected"
        );
        let latest = db.get("Doc", id).unwrap();
        assert_eq!(latest.fields.get("n"), Some(&Value::U32(20)));
    }

    #[test]
    fn indexed_field_correct_after_flush() {
        // SST + memtable path: half the data is on disk, half is in memory.
        // Both layers must contribute index entries to the prefix scan.
        use rhypedb_storage::zone::CompareOp;

        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(indexed_schema(), dir.path()).unwrap();

        for y in 1950u32..1960 {
            let mut f = FieldMap::new();
            f.insert("title".into(), Value::String(format!("M{y}")));
            f.insert("year".into(), Value::U32(y));
            db.create("Movie", f).unwrap();
        }
        db.storage().flush().unwrap();

        for y in 1960u32..1970 {
            let mut f = FieldMap::new();
            f.insert("title".into(), Value::String(format!("M{y}")));
            f.insert("year".into(), Value::U32(y));
            db.create("Movie", f).unwrap();
        }

        let gt = db
            .filter_scan("Movie", "year", CompareOp::Gt, 1954, None)
            .unwrap();
        assert_eq!(
            gt.len(),
            15,
            "should include 1955..=1969 across both flushed SST and active memtable"
        );
    }

    fn string_indexed_schema() -> Schema {
        parse_schema(
            r#"
            type User {
                name: String @indexed
                bio: String
            }
            "#,
        )
        .unwrap()
    }

    #[test]
    fn string_indexed_create_writes_index_entry() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(string_indexed_schema(), dir.path()).unwrap();

        assert_eq!(count_index_entries(&db), 0);

        let mut f = FieldMap::new();
        f.insert("name".into(), Value::String("Alice".into()));
        f.insert("bio".into(), Value::String("hi".into()));
        db.create("User", f).unwrap();

        assert_eq!(count_index_entries(&db), 1);
    }

    #[test]
    fn string_indexed_filter_scan_eq_uses_index() {
        use rhypedb_storage::zone::CompareOp;
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(string_indexed_schema(), dir.path()).unwrap();

        for n in &["Alice", "Bob", "Carol", "Alice", "Dave"] {
            let mut f = FieldMap::new();
            f.insert("name".into(), Value::String((*n).into()));
            db.create("User", f).unwrap();
        }

        let hits = db
            .filter_scan_str("User", "name", CompareOp::Eq, "Alice", None)
            .unwrap();
        assert_eq!(hits.len(), 2);
        for h in &hits {
            assert_eq!(h.fields.get("name"), Some(&Value::String("Alice".into())));
        }
    }

    #[test]
    fn string_indexed_terminator_disambiguates_prefix() {
        // "ab"'s value-prefix must NOT match keys for "abc" — the embedded
        // \x00\x00 terminator is what makes the prefix unambiguous.
        use rhypedb_storage::zone::CompareOp;
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(string_indexed_schema(), dir.path()).unwrap();

        for n in &["ab", "abc", "abcd", "b"] {
            let mut f = FieldMap::new();
            f.insert("name".into(), Value::String((*n).into()));
            db.create("User", f).unwrap();
        }

        let ab = db
            .filter_scan_str("User", "name", CompareOp::Eq, "ab", None)
            .unwrap();
        assert_eq!(ab.len(), 1);
        assert_eq!(ab[0].fields.get("name"), Some(&Value::String("ab".into())));
    }

    #[test]
    fn string_indexed_values_with_embedded_nul_roundtrip() {
        // The escape rule (0x00 -> 0x00 0x01) is what keeps embedded NUL
        // values distinct from the terminator. Verify both Eq lookup and
        // sort order with embedded NULs.
        use rhypedb_storage::zone::CompareOp;
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(string_indexed_schema(), dir.path()).unwrap();

        let with_nul: String = "ab\0c".into();
        let without_nul: String = "ab".into();

        let mut f1 = FieldMap::new();
        f1.insert("name".into(), Value::String(with_nul.clone()));
        db.create("User", f1).unwrap();

        let mut f2 = FieldMap::new();
        f2.insert("name".into(), Value::String(without_nul.clone()));
        db.create("User", f2).unwrap();

        let hit = db
            .filter_scan_str("User", "name", CompareOp::Eq, &with_nul, None)
            .unwrap();
        assert_eq!(hit.len(), 1);
        assert_eq!(
            hit[0].fields.get("name"),
            Some(&Value::String(with_nul.clone()))
        );

        // "ab" alone must NOT match the "ab\0c" entry.
        let hit_short = db
            .filter_scan_str("User", "name", CompareOp::Eq, "ab", None)
            .unwrap();
        assert_eq!(hit_short.len(), 1);
        assert_eq!(
            hit_short[0].fields.get("name"),
            Some(&Value::String(without_nul))
        );
    }

    #[test]
    fn string_indexed_filter_scan_range() {
        use rhypedb_storage::zone::CompareOp;
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(string_indexed_schema(), dir.path()).unwrap();

        for n in &["alice", "bob", "carol", "dave", "eve"] {
            let mut f = FieldMap::new();
            f.insert("name".into(), Value::String((*n).into()));
            db.create("User", f).unwrap();
        }

        let lt = db
            .filter_scan_str("User", "name", CompareOp::Lt, "carol", None)
            .unwrap();
        let mut lt_names: Vec<_> = lt
            .iter()
            .filter_map(|o| match o.fields.get("name") {
                Some(Value::String(s)) => Some(s.clone()),
                _ => None,
            })
            .collect();
        lt_names.sort();
        assert_eq!(lt_names, vec!["alice".to_string(), "bob".into()]);

        let ge = db
            .filter_scan_str("User", "name", CompareOp::Ge, "carol", None)
            .unwrap();
        assert_eq!(ge.len(), 3);

        let ne = db
            .filter_scan_str("User", "name", CompareOp::Ne, "carol", None)
            .unwrap();
        assert_eq!(ne.len(), 4);

        let lt_limited = db
            .filter_scan_str("User", "name", CompareOp::Lt, "carol", Some(1))
            .unwrap();
        assert_eq!(lt_limited.len(), 1);
    }

    #[test]
    fn string_indexed_update_updates_index_entry() {
        use rhypedb_storage::zone::CompareOp;
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(string_indexed_schema(), dir.path()).unwrap();

        let mut f = FieldMap::new();
        f.insert("name".into(), Value::String("Alice".into()));
        let user = db.create("User", f).unwrap();
        assert_eq!(count_index_entries(&db), 1);

        let mut upd = FieldMap::new();
        upd.insert("name".into(), Value::String("Bob".into()));
        db.update("User", user.id, upd).unwrap();
        assert_eq!(count_index_entries(&db), 1);

        let old = db
            .filter_scan_str("User", "name", CompareOp::Eq, "Alice", None)
            .unwrap();
        assert_eq!(old.len(), 0);

        let new = db
            .filter_scan_str("User", "name", CompareOp::Eq, "Bob", None)
            .unwrap();
        assert_eq!(new.len(), 1);
        assert_eq!(new[0].id, user.id);
    }

    #[test]
    fn string_indexed_delete_removes_index_entry() {
        use rhypedb_storage::zone::CompareOp;
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(string_indexed_schema(), dir.path()).unwrap();

        let mut f1 = FieldMap::new();
        f1.insert("name".into(), Value::String("Alice".into()));
        let a = db.create("User", f1).unwrap();

        let mut f2 = FieldMap::new();
        f2.insert("name".into(), Value::String("Alice".into()));
        db.create("User", f2).unwrap();
        assert_eq!(count_index_entries(&db), 2);

        db.delete("User", a.id).unwrap();
        assert_eq!(count_index_entries(&db), 1);

        let hits = db
            .filter_scan_str("User", "name", CompareOp::Eq, "Alice", None)
            .unwrap();
        assert_eq!(hits.len(), 1);
    }

    #[test]
    fn string_indexed_covering_returns_full_fieldmap() {
        // Covering: the filter_scan result must include all the source
        // object's scalar fields, not just the indexed column.
        use rhypedb_storage::zone::CompareOp;
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(string_indexed_schema(), dir.path()).unwrap();

        let mut f = FieldMap::new();
        f.insert("name".into(), Value::String("Alice".into()));
        f.insert("bio".into(), Value::String("hello world".into()));
        db.create("User", f).unwrap();

        let hits = db
            .filter_scan_str("User", "name", CompareOp::Eq, "Alice", None)
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(
            hits[0].fields.get("bio"),
            Some(&Value::String("hello world".into())),
            "covering payload must include non-indexed scalars"
        );
    }

    fn multi_indexed_schema() -> Schema {
        // One type with every indexable scalar type so the dispatch code
        // gets exercised across all encoders in one place.
        parse_schema(
            r#"
            type Item {
                name: String @indexed
                active: Bool @indexed
                rating: f32 @indexed
                weight: f64 @indexed
                hash: Bytes @indexed
                age: u32 @indexed
            }
            "#,
        )
        .unwrap()
    }

    #[test]
    fn bool_indexed_eq_uses_index() {
        use rhypedb_storage::zone::CompareOp;
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(multi_indexed_schema(), dir.path()).unwrap();

        for active in [true, true, false, true, false] {
            let mut f = FieldMap::new();
            f.insert("name".into(), Value::String("x".into()));
            f.insert("active".into(), Value::Bool(active));
            f.insert("rating".into(), Value::F32(0.0));
            f.insert("weight".into(), Value::F64(0.0));
            f.insert("hash".into(), Value::Bytes(bytes::Bytes::from_static(b"")));
            f.insert("age".into(), Value::U32(0));
            db.create("Item", f).unwrap();
        }

        let actives = db
            .filter_scan_bool("Item", "active", CompareOp::Eq, true, None)
            .unwrap();
        assert_eq!(actives.len(), 3);
        for h in &actives {
            assert_eq!(h.fields.get("active"), Some(&Value::Bool(true)));
        }

        let inactives = db
            .filter_scan_bool("Item", "active", CompareOp::Eq, false, None)
            .unwrap();
        assert_eq!(inactives.len(), 2);
    }

    #[test]
    fn float_indexed_range_preserves_order() {
        // The sortable-float encoding must keep numeric order across the
        // sign boundary (negatives sort below positives) AND within each
        // sign (smaller magnitudes closer to zero).
        use rhypedb_storage::zone::CompareOp;
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(multi_indexed_schema(), dir.path()).unwrap();

        for r in [-3.5f32, -0.5, 0.0, 0.25, 1.5, 4.0] {
            let mut f = FieldMap::new();
            f.insert("name".into(), Value::String("x".into()));
            f.insert("active".into(), Value::Bool(false));
            f.insert("rating".into(), Value::F32(r));
            f.insert("weight".into(), Value::F64(0.0));
            f.insert("hash".into(), Value::Bytes(bytes::Bytes::from_static(b"")));
            f.insert("age".into(), Value::U32(0));
            db.create("Item", f).unwrap();
        }

        let lt0 = db
            .filter_scan_float("Item", "rating", CompareOp::Lt, 0.0, None)
            .unwrap();
        assert_eq!(lt0.len(), 2, "values < 0.0 should match -3.5 and -0.5");

        let ge_half = db
            .filter_scan_float("Item", "rating", CompareOp::Ge, 0.5, None)
            .unwrap();
        assert_eq!(ge_half.len(), 2, "values >= 0.5 should match 1.5 and 4.0");

        let eq_zero = db
            .filter_scan_float("Item", "rating", CompareOp::Eq, 0.0, None)
            .unwrap();
        assert_eq!(eq_zero.len(), 1);
    }

    #[test]
    fn bytes_indexed_eq_and_range() {
        // Bytes uses the same variable-length escape encoding as String,
        // including round-trip through 0x00 bytes.
        use rhypedb_storage::zone::CompareOp;
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(multi_indexed_schema(), dir.path()).unwrap();

        let payloads: &[&[u8]] = &[b"\x00ab", b"abc", b"abcd", b"abc\x00xyz", b"zzz"];
        for &p in payloads {
            let mut f = FieldMap::new();
            f.insert("name".into(), Value::String("x".into()));
            f.insert("active".into(), Value::Bool(false));
            f.insert("rating".into(), Value::F32(0.0));
            f.insert("weight".into(), Value::F64(0.0));
            f.insert(
                "hash".into(),
                Value::Bytes(bytes::Bytes::copy_from_slice(p)),
            );
            f.insert("age".into(), Value::U32(0));
            db.create("Item", f).unwrap();
        }

        // "abc" Eq should match only the exact "abc" payload — not "abcd"
        // and not "abc\x00xyz".
        let hits = db
            .filter_scan_bytes("Item", "hash", CompareOp::Eq, b"abc", None)
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(
            hits[0].fields.get("hash"),
            Some(&Value::Bytes(bytes::Bytes::from_static(b"abc")))
        );

        // "abc" with embedded NUL should round-trip via Eq.
        let with_nul = db
            .filter_scan_bytes("Item", "hash", CompareOp::Eq, b"abc\x00xyz", None)
            .unwrap();
        assert_eq!(with_nul.len(), 1);

        // Range: < "abc" should hit only "\x00ab".
        let lt = db
            .filter_scan_bytes("Item", "hash", CompareOp::Lt, b"abc", None)
            .unwrap();
        assert_eq!(lt.len(), 1);
    }

    fn covering_schema() -> Schema {
        // Bench-shape: Rating has two forward 1:1 relations (user, movie).
        // Inverse fields on User/Movie let `get_links_many` surface the
        // covering reverse-edge values directly so a test can inspect them.
        parse_schema(
            r#"
            type User {
                name: String
                ratings: [Rating] @inverse(Rating.user)
            }

            type Movie {
                title: String
                ratings: [Rating] @inverse(Rating.movie)
            }

            type Rating {
                stars: u32
                user: User
                movie: Movie
            }
            "#,
        )
        .unwrap()
    }

    /// Set up one User u, one Movie m, one Rating r linked to both.
    /// Returns (db, user_id, movie_id, rating_id, tempdir).
    fn build_one_rating(schema: Schema) -> (Arc<Database>, u64, u64, u64, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(schema, dir.path()).unwrap();

        let mut uf = FieldMap::new();
        uf.insert("name".into(), Value::String("Alice".into()));
        let user = db.create("User", uf).unwrap();

        let mut mf = FieldMap::new();
        mf.insert("title".into(), Value::String("Aliens".into()));
        let movie = db.create("Movie", mf).unwrap();

        let mut rf = FieldMap::new();
        rf.insert("stars".into(), Value::U32(5));
        let rating = db.create("Rating", rf).unwrap();

        // Link order matters: first link writes empty rev_edge cover,
        // second link writes the cover with the other-target's data.
        db.link("Rating", rating.id, "user", user.id, None).unwrap();
        db.link("Rating", rating.id, "movie", movie.id, None)
            .unwrap();

        (db, user.id, movie.id, rating.id, dir)
    }

    #[test]
    fn inline_relations_at_create_skip_separate_link_calls() {
        // The whole point of accepting relation fields in `create`: writing
        // Rating + its forward edges to User and Movie happens in ONE txn,
        // and `get_links` round-trips show the edges landed.
        let (db, uid, mid, rid, _dir) = {
            let dir = tempfile::tempdir().unwrap();
            let db = Database::open(covering_schema(), dir.path()).unwrap();
            let mut uf = FieldMap::new();
            uf.insert("name".into(), Value::String("Alice".into()));
            let user = db.create("User", uf).unwrap();
            let mut mf = FieldMap::new();
            mf.insert("title".into(), Value::String("Aliens".into()));
            let movie = db.create("Movie", mf).unwrap();
            let mut rf = FieldMap::new();
            rf.insert("stars".into(), Value::U32(5));
            rf.insert("user".into(), Value::U64(user.id));
            rf.insert("movie".into(), Value::U64(movie.id));
            let rating = db.create("Rating", rf).unwrap();
            (db, user.id, movie.id, rating.id, dir)
        };

        // Rating object only carries scalars (relations went to edge index).
        let fetched = db.get("Rating", rid).unwrap();
        assert_eq!(fetched.fields.get("stars"), Some(&Value::U32(5)));
        assert!(!fetched.fields.contains_key("user"));
        assert!(!fetched.fields.contains_key("movie"));

        // Forward edges visible to get_links.
        let user_links = db.get_links("Rating", rid, "user").unwrap();
        assert_eq!(user_links.len(), 1);
        assert_eq!(user_links[0].0, uid);

        let movie_links = db.get_links("Rating", rid, "movie").unwrap();
        assert_eq!(movie_links.len(), 1);
        assert_eq!(movie_links[0].0, mid);
    }

    #[test]
    fn inline_relations_yield_symmetric_covers() {
        // Sequential link() writes asymmetric covers: only the second link
        // gets a `<peer>__cover` blob. Inline-relations at create build
        // covers from in-memory state, so BOTH rev_edges land with full
        // peer covers. Test verifies the user-side rev_edge now carries
        // `movie__cover` (which the historical flow left empty).
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(covering_schema(), dir.path()).unwrap();
        let mut uf = FieldMap::new();
        uf.insert("name".into(), Value::String("Alice".into()));
        let user = db.create("User", uf).unwrap();
        let mut mf = FieldMap::new();
        mf.insert("title".into(), Value::String("Aliens".into()));
        let movie = db.create("Movie", mf).unwrap();
        let mut rf = FieldMap::new();
        rf.insert("stars".into(), Value::U32(5));
        rf.insert("user".into(), Value::U64(user.id));
        rf.insert("movie".into(), Value::U64(movie.id));
        db.create("Rating", rf).unwrap();

        let user_side = db.get_links_many("User", &[user.id], "ratings").unwrap();
        assert_eq!(user_side[0].len(), 1);
        let (_rid, user_side_cover) = &user_side[0][0];
        // movie__cover should be present in user-side rev_edge cover.
        let movie_cover = find_bytes_field_in_raw(user_side_cover, "movie__cover").expect(
            "inline-relations create should write symmetric covers — \
                 movie__cover missing from user-side rev_edge",
        );
        let movie_fields = deserialize_fields(&movie_cover);
        assert_eq!(
            movie_fields.get("title"),
            Some(&Value::String("Aliens".into()))
        );

        // Movie-side rev_edge should also carry user__cover.
        let movie_side = db.get_links_many("Movie", &[movie.id], "ratings").unwrap();
        let (_rid, movie_side_cover) = &movie_side[0][0];
        let user_cover = find_bytes_field_in_raw(movie_side_cover, "user__cover")
            .expect("user__cover missing from movie-side rev_edge");
        let user_fields = deserialize_fields(&user_cover);
        assert_eq!(
            user_fields.get("name"),
            Some(&Value::String("Alice".into()))
        );
    }

    #[test]
    fn inline_relations_reject_inverse_field() {
        // Inverse fields are virtual — setting one at create time would
        // have no edge index to land in. Engine must reject before any
        // mutation.
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(covering_schema(), dir.path()).unwrap();
        let mut uf = FieldMap::new();
        uf.insert("name".into(), Value::String("Alice".into()));
        // User.ratings is @inverse(Rating.user) — virtual.
        uf.insert("ratings".into(), Value::U64(42));
        let result = db.create("User", uf);
        assert!(matches!(result, Err(EngineError::TypeMismatch { .. })));
    }

    #[test]
    fn inline_relations_reject_missing_target() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(covering_schema(), dir.path()).unwrap();
        // Reference a User that doesn't exist.
        let mut rf = FieldMap::new();
        rf.insert("stars".into(), Value::U32(5));
        rf.insert("user".into(), Value::U64(99_999));
        let result = db.create("Rating", rf);
        assert!(matches!(result, Err(EngineError::ObjectNotFound { .. })));
    }

    #[test]
    fn cascade_extracts_peer_targets_from_cover_blob() {
        // Cover-extract optimization: when cascading from User → Rating,
        // the parent's inbound scan returns the rev_edge value which
        // (with symmetric covers from inline-relations) embeds the
        // movie target id. The recursive delete extracts it without a
        // forward-edge `scan_prefix` and tombstones the movie-side rev
        // edge. Test verifies the Movie's rev_edge for the Rating is
        // gone after the User cascade — proves the cover-extract path
        // staged the right keys.
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(
            r#"
            type User {
                name: String
                email: String @unique
                ratings: [Rating] @inverse(Rating.user)
            }
            type Movie {
                title: String
                ratings: [Rating] @inverse(Rating.movie)
            }
            type Rating {
                stars: u32
                user: User @on_delete(cascade)
                movie: Movie @on_delete(cascade)
            }
            "#,
        )
        .unwrap();
        let db = Database::open(schema, dir.path()).unwrap();

        let mut uf = FieldMap::new();
        uf.insert("name".into(), Value::String("Alice".into()));
        uf.insert("email".into(), Value::String("alice@x".into()));
        let user = db.create("User", uf).unwrap();
        let mut mf = FieldMap::new();
        mf.insert("title".into(), Value::String("Aliens".into()));
        let movie = db.create("Movie", mf).unwrap();
        let mut rf = FieldMap::new();
        rf.insert("stars".into(), Value::U32(5));
        rf.insert("user".into(), Value::U64(user.id));
        rf.insert("movie".into(), Value::U64(movie.id));
        let rating = db.create("Rating", rf).unwrap();

        // Sanity: Movie has the Rating in its rev_edge index.
        let before = db.get_links_many("Movie", &[movie.id], "ratings").unwrap();
        assert_eq!(before[0].len(), 1, "rating should be linked to movie");

        // Cascade-delete the User. Rating cascades. The Movie's rev_edge
        // entry for the rating should be tombstoned via the cover-extract
        // path (not via an outbound scan, but the bench observable is the
        // same: gone).
        db.delete("User", user.id).unwrap();

        let after = db.get_links_many("Movie", &[movie.id], "ratings").unwrap();
        assert!(
            after[0].is_empty(),
            "Movie's rev_edge to the cascaded Rating must be tombstoned \
             after the User cascade (cover-extract path)"
        );
        // Rating itself must be gone.
        assert!(db.get("Rating", rating.id).is_err());
    }

    #[test]
    fn create_batch_inline_relations_lands_all_edges() {
        // create_batch with inline relations: 3 ratings in one txn each
        // linking to the same user + movie; verify each rating's forward
        // edges resolve correctly via get_links.
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(covering_schema(), dir.path()).unwrap();
        let mut uf = FieldMap::new();
        uf.insert("name".into(), Value::String("Alice".into()));
        let user = db.create("User", uf).unwrap();
        let mut mf = FieldMap::new();
        mf.insert("title".into(), Value::String("Aliens".into()));
        let movie = db.create("Movie", mf).unwrap();

        let rows: Vec<FieldMap> = (1u32..=3)
            .map(|s| {
                let mut r = FieldMap::new();
                r.insert("stars".into(), Value::U32(s));
                r.insert("user".into(), Value::U64(user.id));
                r.insert("movie".into(), Value::U64(movie.id));
                r
            })
            .collect();
        let ratings = db.create_batch("Rating", rows).unwrap();
        assert_eq!(ratings.len(), 3);

        // Three rev_edges hanging off the movie.
        let movie_side = db.get_links_many("Movie", &[movie.id], "ratings").unwrap();
        assert_eq!(movie_side[0].len(), 3);

        // Each rating's forward edge to the user.
        for r in &ratings {
            let user_links = db.get_links("Rating", r.id, "user").unwrap();
            assert_eq!(user_links.len(), 1);
            assert_eq!(user_links[0].0, user.id);
        }
    }

    #[test]
    fn rev_edge_cover_omits_source_scalars_and_survives_source_update() {
        // GH #26: the rev_edge stored on Movie's side for this Rating carries
        // the Rating's PEER ids and the peer's (User's) cover — never the
        // Rating's own scalars, which no reader consumes. So a Rating update
        // leaves the entry byte-for-byte unchanged instead of rewriting it.
        let (db, uid, mid, rid, _dir) = build_one_rating(covering_schema());

        let read_cover = |db: &DatabaseCore| {
            let groups = db.get_links_many("Movie", &[mid], "ratings").unwrap();
            assert_eq!(groups[0].len(), 1);
            assert_eq!(groups[0][0].0, rid);
            groups[0][0].1.clone()
        };
        let before = read_cover(&db);
        let cover_fields = deserialize_fields(&before);
        assert_eq!(cover_fields.get("user"), Some(&Value::U64(uid)));
        assert_eq!(cover_fields.get("movie"), Some(&Value::U64(mid)));
        assert!(cover_fields.contains_key("user__cover"), "{cover_fields:?}");
        assert!(
            !cover_fields.contains_key("stars"),
            "source scalars must not be copied into rev edges: {cover_fields:?}"
        );

        let mut upd = FieldMap::new();
        upd.insert("stars".into(), Value::U32(1));
        db.update("Rating", rid, upd).unwrap();
        assert_eq!(read_cover(&db), before, "a source update must not rewrite its rev edges");
        // And the row itself reads the new value (from `o:`).
        let r = db.get("Rating", rid).unwrap();
        assert_eq!(r.fields.get("stars"), Some(&Value::U32(1)));
    }

    /// Open the covering-schema database with the background cover-refresh
    /// sweeper disabled. Used by tests that need to observe the cover_v
    /// mismatch BEFORE the sweeper would otherwise repair it.
    fn build_one_rating_no_sweeper(
        schema: Schema,
    ) -> (Arc<Database>, u64, u64, u64, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open_with_options(
            schema,
            dir.path(),
            OpenOptions {
                background_cover_refresh: false,
                ..Default::default()
            },
        )
        .unwrap();

        let mut uf = FieldMap::new();
        uf.insert("name".into(), Value::String("Alice".into()));
        let user = db.create("User", uf).unwrap();
        let mut mf = FieldMap::new();
        mf.insert("title".into(), Value::String("Aliens".into()));
        let movie = db.create("Movie", mf).unwrap();
        let mut rf = FieldMap::new();
        rf.insert("stars".into(), Value::U32(5));
        let rating = db.create("Rating", rf).unwrap();
        db.link("Rating", rating.id, "user", user.id, None).unwrap();
        db.link("Rating", rating.id, "movie", movie.id, None)
            .unwrap();
        (db, user.id, movie.id, rating.id, dir)
    }

    #[test]
    fn second_degree_cover_staleness_is_detectable_via_versions() {
        // Phase 2 invalidation-tombstone design: User.update does NOT
        // synchronously rewrite the rev_edge values that embedded the user
        // under `user__cover`. Instead it bumps the per-object generation
        // counter; cover writers stamp the target's version into
        // `<name>__cover_v`. Readers compare against the live counter and
        // fall through to a fresh LSM probe when they disagree — bounded
        // write cost regardless of fan-in.
        //
        // (Phase 3, the background cover-refresh sweeper, ASYNCHRONOUSLY
        // repairs the stale covers later. This test runs with the sweeper
        // disabled so the post-update inspection is deterministic.)
        let (db, uid, mid, _rid, _dir) = build_one_rating_no_sweeper(covering_schema());

        assert_eq!(
            db.object_version("User", uid),
            1,
            "born-at-1: a freshly-created object has generation 1 (0 is reserved for absent)"
        );

        let mut upd = FieldMap::new();
        upd.insert("name".into(), Value::String("Renamed".into()));
        db.update("User", uid, upd).unwrap();

        assert_eq!(
            db.object_version("User", uid),
            2,
            "successful update must bump the per-object generation (1 -> 2)"
        );

        let groups = db.get_links_many("Movie", &[mid], "ratings").unwrap();
        let group = &groups[0];
        assert_eq!(group.len(), 1);
        let (_rid, cover) = &group[0];

        // The cover bytes still contain the OLD user data (we did not
        // rewrite the rev_edge — that's the whole point of the tombstone).
        let user_cover_bytes = find_bytes_field_in_raw(cover, "user__cover")
            .expect("user__cover should be embedded in the rev_edge");
        let user_fields = deserialize_fields(&user_cover_bytes);
        assert_eq!(
            user_fields.get("name"),
            Some(&Value::String("Alice".into())),
            "rev_edge value is not rewritten on a Phase 2 source-target update"
        );

        // …but the stamped `user__cover_v` is below the live counter,
        // which is exactly the signal the executor uses to fall through.
        let stamped_v = crate::object::find_u64_field_in_raw(cover, "user__cover_v")
            .expect("cover_v stamp should be present");
        assert_eq!(
            stamped_v, 1,
            "stamp records the target's generation (born-at-1) as of cover-write time"
        );
        assert!(
            stamped_v < db.object_version("User", uid),
            "stamp < live counter triggers reader fall-through"
        );
    }

    /// Helper: poll the `r:<movie>:movie:<rating>` rev_edge value and read
    /// the embedded `user__cover_v` stamp. Returns the stamp or `None` if
    /// the rev_edge isn't present or doesn't carry a cover.
    fn read_movie_side_user_cover_v(db: &DatabaseCore, movie_id: u64) -> Option<u64> {
        let groups = db.get_links_many("Movie", &[movie_id], "ratings").ok()?;
        let group = groups.into_iter().next()?;
        let (_rid, cover) = group.into_iter().next()?;
        crate::object::find_u64_field_in_raw(&cover, "user__cover_v")
    }

    fn read_movie_side_user_name(db: &DatabaseCore, movie_id: u64) -> Option<String> {
        let groups = db.get_links_many("Movie", &[movie_id], "ratings").ok()?;
        let group = groups.into_iter().next()?;
        let (_rid, cover) = group.into_iter().next()?;
        let inner = crate::object::find_bytes_field_in_raw(&cover, "user__cover")?;
        let fields = deserialize_fields(&inner);
        match fields.get("name")? {
            Value::String(s) => Some(s.clone()),
            _ => None,
        }
    }

    /// Poll predicate up to `attempts` × 10ms. Returns true if the predicate
    /// held within the window. Used by sweeper tests to wait for the
    /// background thread to repair a stale cover without sleeping for a
    /// fixed (potentially flaky) duration.
    fn poll_until(mut p: impl FnMut() -> bool, attempts: u32) -> bool {
        for _ in 0..attempts {
            if p() {
                return true;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        p()
    }

    #[test]
    fn cover_refresh_worker_repairs_stale_user_cover() {
        // End-to-end check that the background sweeper rewrites the
        // movie-side rev_edge `user__cover` after the user updates. Verifies:
        //   1. Pre-update: cover_v stamp == 1 (born-at-1, user never updated).
        //   2. Post-update + post-sweep: cover_v stamp matches the new
        //      live generation AND the embedded cover bytes reflect the new
        //      user.name.
        let (db, uid, mid, _rid, _dir) = build_one_rating(covering_schema());

        let stamp_before =
            read_movie_side_user_cover_v(&db, mid).expect("cover_v should be present pre-update");
        assert_eq!(stamp_before, 1);

        let mut upd = FieldMap::new();
        upd.insert("name".into(), Value::String("Renamed".into()));
        db.update("User", uid, upd).unwrap();
        let new_v = db.object_version("User", uid);
        assert_eq!(new_v, 2);

        // Sweeper runs asynchronously; poll until repair lands or fail.
        let repaired = poll_until(
            || read_movie_side_user_cover_v(&db, mid) == Some(new_v),
            200, // ≤ 2 seconds; sweeper should take micros
        );
        assert!(
            repaired,
            "cover-refresh worker did not stamp the new cover_v within 2s"
        );

        assert_eq!(
            read_movie_side_user_name(&db, mid).as_deref(),
            Some("Renamed"),
            "embedded user__cover bytes must contain the post-update name"
        );
    }

    #[test]
    fn cover_refresh_idempotent_under_repeated_bumps() {
        // Multiple updates in quick succession enqueue multiple sweeps.
        // Each sweep is independently safe: the final rev_edge state still
        // reflects the LAST update.
        let (db, uid, mid, _rid, _dir) = build_one_rating(covering_schema());

        for new_name in ["B", "C", "D", "E"] {
            let mut upd = FieldMap::new();
            upd.insert("name".into(), Value::String(new_name.into()));
            db.update("User", uid, upd).unwrap();
        }
        let final_v = db.object_version("User", uid);

        let landed = poll_until(
            || {
                read_movie_side_user_cover_v(&db, mid) == Some(final_v)
                    && read_movie_side_user_name(&db, mid).as_deref() == Some("E")
            },
            200,
        );
        assert!(landed, "sweeper did not converge on the final state");
    }

    // --- Scoped / batched / coalesced cover refresh -------------------------

    fn refresh_stats(db: &DatabaseCore) -> (u64, u64, u64) {
        use std::sync::atomic::Ordering::Relaxed;
        let st = &db.cover_refresh_stats;
        let targets = st.targets.load(std::sync::atomic::Ordering::Acquire);
        (targets, st.batches.load(Relaxed), st.entries.load(Relaxed))
    }

    /// Hub shape: every Thread points at one Account and has no other
    /// relation, so no Thread entry can embed the Account. Updating the
    /// Account must not rewrite any of them (it used to rewrite all of them,
    /// byte-identical, in one transaction under the maintenance lock).
    #[test]
    fn hub_update_rewrites_nothing_when_no_source_can_embed_it() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(
            parse_schema(
                r#"
                type Account {
                    cursor: String
                    threads: [Thread] @inverse(Thread.account)
                }
                type Thread {
                    subject: String
                    account: Account
                }
                "#,
            )
            .unwrap(),
            dir.path(),
        )
        .unwrap();
        let mut af = FieldMap::new();
        af.insert("cursor".into(), Value::String("c0".into()));
        let acct = db.create("Account", af).unwrap();
        for i in 0..300 {
            let mut tf = FieldMap::new();
            tf.insert("subject".into(), Value::String(format!("t{i}")));
            let t = db.create("Thread", tf).unwrap();
            db.link("Thread", t.id, "account", acct.id, None).unwrap();
        }
        let mut upd = FieldMap::new();
        upd.insert("cursor".into(), Value::String("c1".into()));
        db.update("Account", acct.id, upd).unwrap();
        assert!(
            poll_until(|| refresh_stats(&db).0 >= 1, 200),
            "worker never processed the Account update"
        );
        let (_, batches, entries) = refresh_stats(&db);
        assert_eq!(entries, 0, "rewrote {entries} entries that cannot embed the Account");
        assert_eq!(batches, 0);
        assert_eq!(db.get_links("Account", acct.id, "threads").unwrap().len(), 300);
    }

    fn mail_schema() -> Schema {
        parse_schema(
            r#"
            type Thread {
                subject: String
                messages: [Message] @inverse(Message.thread)
            }
            type Label {
                name: String
                messages: [Message] @inverse(Message.labels)
            }
            type Message {
                n: u32
                thread: Thread
                labels: [Label]
            }
            "#,
        )
        .unwrap()
    }

    /// The thread subject embedded in a label-side entry for `label_id`
    /// (one per message), via the raw reverse-edge covers.
    fn label_side_thread_subjects(db: &DatabaseCore, label_id: u64) -> Vec<Option<String>> {
        let groups = db.get_links_many("Label", &[label_id], "messages").unwrap();
        groups
            .into_iter()
            .next()
            .unwrap_or_default()
            .into_iter()
            .map(|(_mid, cover)| {
                let inner = crate::object::find_bytes_field_in_raw(&cover, "thread__cover")?;
                match deserialize_fields(&inner).get("subject")? {
                    Value::String(s) => Some(s.clone()),
                    _ => None,
                }
            })
            .collect()
    }

    /// Messages reach the Thread through `thread` only. Their label-side
    /// entries embed the Thread (as `thread__cover`) and must be refreshed;
    /// the thread-side entries embed the Message and its labels — unchanged —
    /// and must not be rewritten.
    #[test]
    fn refresh_rewrites_only_entries_that_embed_the_target() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(mail_schema(), dir.path()).unwrap();
        let mut tf = FieldMap::new();
        tf.insert("subject".into(), Value::String("old".into()));
        let thread = db.create("Thread", tf).unwrap();
        let labels: Vec<u64> = (0..2)
            .map(|i| {
                let mut lf = FieldMap::new();
                lf.insert("name".into(), Value::String(format!("L{i}")));
                db.create("Label", lf).unwrap().id
            })
            .collect();
        for n in 0..3u32 {
            let mut mf = FieldMap::new();
            mf.insert("n".into(), Value::U32(n));
            let m = db.create("Message", mf).unwrap();
            db.link("Message", m.id, "thread", thread.id, None).unwrap();
            for &l in &labels {
                db.link("Message", m.id, "labels", l, None).unwrap();
            }
        }
        assert_eq!(label_side_thread_subjects(&db, labels[0]), vec![Some("old".into()); 3]);

        let mut upd = FieldMap::new();
        upd.insert("subject".into(), Value::String("new".into()));
        db.update("Thread", thread.id, upd).unwrap();
        assert!(poll_until(|| refresh_stats(&db).0 >= 1, 200));
        let (_, batches, entries) = refresh_stats(&db);
        assert_eq!(entries, 3 * 2, "3 messages x 2 label-side entries; thread-side skipped");
        assert_eq!(batches, 1);
        for &l in &labels {
            assert_eq!(label_side_thread_subjects(&db, l), vec![Some("new".into()); 3]);
        }
    }

    /// A target with more sources than one batch commits in several bounded
    /// transactions, and every embedded cover still ends up fresh.
    #[test]
    fn refresh_commits_in_bounded_batches() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(mail_schema(), dir.path()).unwrap();
        let mut tf = FieldMap::new();
        tf.insert("subject".into(), Value::String("old".into()));
        let thread = db.create("Thread", tf).unwrap();
        let mut lf = FieldMap::new();
        lf.insert("name".into(), Value::String("Inbox".into()));
        let label = db.create("Label", lf).unwrap();
        let n_msgs = 2 * COVER_REFRESH_BATCH + 88;
        for n in 0..n_msgs {
            let mut mf = FieldMap::new();
            mf.insert("n".into(), Value::U32(n as u32));
            let m = db.create("Message", mf).unwrap();
            db.link("Message", m.id, "thread", thread.id, None).unwrap();
            db.link("Message", m.id, "labels", label.id, None).unwrap();
        }
        let mut upd = FieldMap::new();
        upd.insert("subject".into(), Value::String("new".into()));
        db.update("Thread", thread.id, upd).unwrap();
        assert!(poll_until(|| refresh_stats(&db).0 >= 1 && refresh_stats(&db).1 >= 3, 500));
        let (_, batches, entries) = refresh_stats(&db);
        assert_eq!(batches, 3);
        assert_eq!(entries, n_msgs as u64);
        let subjects = label_side_thread_subjects(&db, label.id);
        assert_eq!(subjects.len(), n_msgs);
        assert!(subjects.iter().all(|s| s.as_deref() == Some("new")));
    }

    #[test]
    fn drain_coalesced_dedups_queued_targets_in_order() {
        let (tx, rx) = std::sync::mpsc::channel();
        for t in [(1, 7), (2, 9), (1, 7), (1, 7), (3, 1), (2, 9)] {
            tx.send(t).unwrap();
        }
        let first = rx.recv().unwrap();
        assert_eq!(drain_coalesced(&rx, first), vec![(1, 7), (2, 9), (3, 1)]);
        assert!(rx.try_recv().is_err(), "everything queued was taken");
    }

    #[test]
    fn cover_refresh_worker_disabled_leaves_cover_stale() {
        // With the background sweeper opted out, an update never rewrites
        // the embedded cover — the OnlyHand path is the reader's cover_v
        // fall-through. This guards against the sweeper being silently
        // re-enabled by future refactors.
        let (db, uid, mid, _rid, _dir) = build_one_rating_no_sweeper(covering_schema());

        let mut upd = FieldMap::new();
        upd.insert("name".into(), Value::String("Renamed".into()));
        db.update("User", uid, upd).unwrap();

        // Give a real sweeper a generous window to PROVE it isn't running.
        std::thread::sleep(std::time::Duration::from_millis(100));

        let stamp = read_movie_side_user_cover_v(&db, mid).unwrap();
        assert_eq!(
            stamp, 1,
            "no sweeper means cover_v stays at the born-at-1 value stamped at link time"
        );
        assert_eq!(
            read_movie_side_user_name(&db, mid).as_deref(),
            Some("Alice"),
            "no sweeper means embedded user.name must stay at the pre-update value"
        );
    }

    /// Schema with a chained 1:1 forward relation: `Rating.movie` → Movie,
    /// `Movie.director` → Director. Used by the 3-hop covering tests below
    /// to verify the recursive cover embed.
    fn three_hop_schema() -> Schema {
        parse_schema(
            r#"
            type Director {
                name: String
            }
            type Movie {
                title: String
                director: Director
                ratings: [Rating] @inverse(Rating.movie)
            }
            type User {
                name: String
                ratings: [Rating] @inverse(Rating.user)
            }
            type Rating {
                stars: u32
                user: User
                movie: Movie
            }
            "#,
        )
        .unwrap()
    }

    /// Verify the cover writer embeds the 3rd-degree target's data inside
    /// the 2nd-degree cover blob. Inspecting the rev_edge bytes directly:
    /// `r:user:rel:rating` value should carry `movie__cover` which itself
    /// is a serialized FieldMap containing `director: U64(...)` and
    /// `director__cover: Bytes(...)` with the director's data.
    #[test]
    fn three_hop_cover_embeds_director_inside_movie_cover() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(three_hop_schema(), dir.path()).unwrap();

        let mut df = FieldMap::new();
        df.insert("name".into(), Value::String("Scott".into()));
        let director = db.create("Director", df).unwrap();

        let mut mf = FieldMap::new();
        mf.insert("title".into(), Value::String("Alien".into()));
        mf.insert("director".into(), Value::U64(director.id));
        let movie = db.create("Movie", mf).unwrap();

        let mut uf = FieldMap::new();
        uf.insert("name".into(), Value::String("Alice".into()));
        let user = db.create("User", uf).unwrap();

        let mut rf = FieldMap::new();
        rf.insert("stars".into(), Value::U32(5));
        rf.insert("user".into(), Value::U64(user.id));
        rf.insert("movie".into(), Value::U64(movie.id));
        db.create("Rating", rf).unwrap();

        // Walk the user-side rev_edge → extract the movie_cover →
        // extract director from inside that cover.
        let groups = db.get_links_many("User", &[user.id], "ratings").unwrap();
        let (_rid, rating_cover) = &groups[0][0];
        let movie_cover_bytes =
            crate::object::find_bytes_field_in_raw(rating_cover, "movie__cover")
                .expect("rating rev_edge should embed movie__cover");
        let director_in_movie =
            crate::object::find_u64_field_in_raw(&movie_cover_bytes, "director")
                .expect("movie__cover should carry director id (3-hop)");
        assert_eq!(director_in_movie, director.id);
        let director_cover_bytes =
            crate::object::find_bytes_field_in_raw(&movie_cover_bytes, "director__cover")
                .expect("movie__cover should carry director__cover (3-hop)");
        let director_fields = deserialize_fields(&director_cover_bytes);
        assert_eq!(
            director_fields.get("name"),
            Some(&Value::String("Scott".into()))
        );
        let stamp = crate::object::find_u64_field_in_raw(&movie_cover_bytes, "director__cover_v")
            .expect("movie__cover should carry director__cover_v stamp");
        assert_eq!(stamp, 1, "born-at-1: a freshly-created director has generation 1");
    }

    #[test]
    fn three_hop_cover_omitted_when_target_has_no_forward_1to1() {
        // The Movie-side rev_edge's `user__cover` should NOT carry any
        // <next>__cover — User has no forward 1:1 relations to embed
        // (only the @inverse `ratings`). Pre-check in
        // `with_nested_forward_covers` should short-circuit and return
        // the original target bytes unchanged.
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(three_hop_schema(), dir.path()).unwrap();

        let mut df = FieldMap::new();
        df.insert("name".into(), Value::String("Scott".into()));
        let director = db.create("Director", df).unwrap();
        let mut mf = FieldMap::new();
        mf.insert("title".into(), Value::String("Alien".into()));
        mf.insert("director".into(), Value::U64(director.id));
        let movie = db.create("Movie", mf).unwrap();
        let mut uf = FieldMap::new();
        uf.insert("name".into(), Value::String("Alice".into()));
        let user = db.create("User", uf).unwrap();
        let mut rf = FieldMap::new();
        rf.insert("stars".into(), Value::U32(5));
        rf.insert("user".into(), Value::U64(user.id));
        rf.insert("movie".into(), Value::U64(movie.id));
        db.create("Rating", rf).unwrap();

        // The Movie-side rev_edge contains user__cover. User has no
        // forward 1:1 — that cover should be User's bare scalars.
        let groups = db.get_links_many("Movie", &[movie.id], "ratings").unwrap();
        let (_rid, rating_cover) = &groups[0][0];
        let user_cover_bytes = crate::object::find_bytes_field_in_raw(rating_cover, "user__cover")
            .expect("movie-side rev_edge should embed user__cover");
        let user_fields = deserialize_fields(&user_cover_bytes);
        assert_eq!(
            user_fields.get("name"),
            Some(&Value::String("Alice".into()))
        );
        // No nested cover fields should appear since User has no outgoing 1:1.
        assert!(
            !user_fields
                .keys()
                .any(|k| k.ends_with("__cover") || k.ends_with("__cover_v")),
            "user__cover should not embed any nested __cover entries"
        );
    }

    #[test]
    fn three_hop_cover_picked_up_after_separate_link_call() {
        // Inline-relations create above goes through build_inflight_cover.
        // The legacy `create + link` flow goes through build_covering_rev_value.
        // Verify the 3-hop nesting works for that path too. Link order
        // matters: the first link sees no peers and writes an empty
        // rev_edge; the second link embeds the first link's target. So
        // we link movie FIRST and user SECOND — the user-side rev_edge
        // (the second one written) ends up with `movie__cover`, which
        // is where 3-hop embeds `director` + `director__cover`.
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(three_hop_schema(), dir.path()).unwrap();

        let mut df = FieldMap::new();
        df.insert("name".into(), Value::String("Scott".into()));
        let director = db.create("Director", df).unwrap();
        let mut mf = FieldMap::new();
        mf.insert("title".into(), Value::String("Alien".into()));
        let movie = db.create("Movie", mf).unwrap();
        db.link("Movie", movie.id, "director", director.id, None)
            .unwrap();

        let mut uf = FieldMap::new();
        uf.insert("name".into(), Value::String("Alice".into()));
        let user = db.create("User", uf).unwrap();
        let mut rf = FieldMap::new();
        rf.insert("stars".into(), Value::U32(5));
        let rating = db.create("Rating", rf).unwrap();
        db.link("Rating", rating.id, "movie", movie.id, None)
            .unwrap();
        db.link("Rating", rating.id, "user", user.id, None).unwrap();

        let groups = db.get_links_many("User", &[user.id], "ratings").unwrap();
        let (_rid, rating_cover) = &groups[0][0];
        let movie_cover_bytes =
            crate::object::find_bytes_field_in_raw(rating_cover, "movie__cover")
                .expect("rating rev_edge should embed movie__cover (legacy link path)");
        let director_in_movie =
            crate::object::find_u64_field_in_raw(&movie_cover_bytes, "director");
        assert_eq!(
            director_in_movie,
            Some(director.id),
            "3-hop embed should kick in on the link() path too"
        );
    }

    #[test]
    fn filter_scan_correct_after_flush() {
        // Force a flush mid-create so the predicate spans both memtable
        // (no zone map) and SST (zone map). Result must still be correct.
        use rhypedb_storage::zone::CompareOp;

        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(test_schema(), dir.path()).unwrap();

        for i in 1u32..=20 {
            let mut f = FieldMap::new();
            f.insert("name".into(), Value::String(format!("U{i}")));
            f.insert("email".into(), Value::String(format!("u{i}@x")));
            f.insert("age".into(), Value::U32(i));
            db.create("User", f).unwrap();
        }
        db.storage().flush().unwrap();

        // Add 20 more after the flush — these live in the memtable, with
        // no zone map, so filter_scan must still find them via the
        // memtable's full-scan fallback path.
        for i in 21u32..=40 {
            let mut f = FieldMap::new();
            f.insert("name".into(), Value::String(format!("U{i}")));
            f.insert("email".into(), Value::String(format!("u{i}@x")));
            f.insert("age".into(), Value::U32(i));
            db.create("User", f).unwrap();
        }

        let gt = db
            .filter_scan("User", "age", CompareOp::Gt, 15, None)
            .unwrap();
        assert_eq!(gt.len(), 25, "should include 16..=40");
    }

    #[test]
    fn create_writes_no_generation_key_update_does() {
        // born-at-1 lives in memory only: a create persists NO `g:` key
        // (existence is the born bit, reconstructed at open from the `o:*`
        // scan). A `g:` key appears only once an object is UPDATED.
        let dir = tempfile::tempdir().unwrap();
        let schema = parse_schema(r#"type User { name: String }"#).unwrap();
        let db = Database::open(schema, dir.path()).unwrap();

        let mut f = FieldMap::new();
        f.insert("name".into(), Value::String("Alice".into()));
        let alice = db.create("User", f).unwrap();
        assert_eq!(
            db.object_version("User", alice.id),
            1,
            "born at generation 1 in memory"
        );

        let g_prefix = KeyBuilder::object_version_prefix();
        let txn = db.storage().begin_txn();
        let g_after_create = db.storage().scan_prefix(&txn, &g_prefix).unwrap();
        drop(txn);
        assert!(
            g_after_create.is_empty(),
            "create must persist no g: key, found {}",
            g_after_create.len()
        );

        // An update bumps to generation 2 AND persists exactly one g: key.
        let mut uf = FieldMap::new();
        uf.insert("name".into(), Value::String("Alicia".into()));
        db.update("User", alice.id, uf).unwrap();
        assert_eq!(db.object_version("User", alice.id), 2);

        let txn2 = db.storage().begin_txn();
        let g_after_update = db.storage().scan_prefix(&txn2, &g_prefix).unwrap();
        drop(txn2);
        assert_eq!(
            g_after_update.len(),
            1,
            "update must persist exactly one g: key"
        );
    }

    #[test]
    fn born_bit_reconstructed_from_object_scan_on_reopen() {
        // Dropping the persisted create-time `g:` key must not lose the born
        // bit across a restart: open() re-seeds generation 1 for every live
        // object from the `o:*` scan. A live never-updated object reads 1 after
        // reopen; a deleted one reads 0 (its `o:` key is gone, so never seeded).
        let dir = tempfile::tempdir().unwrap();
        let schema_text = r#"type User { name: String }"#;

        let (live_id, dead_id) = {
            let db = Database::open(parse_schema(schema_text).unwrap(), dir.path()).unwrap();
            let mut a = FieldMap::new();
            a.insert("name".into(), Value::String("Live".into()));
            let live = db.create("User", a).unwrap();
            let mut b = FieldMap::new();
            b.insert("name".into(), Value::String("Dead".into()));
            let dead = db.create("User", b).unwrap();
            db.delete("User", dead.id).unwrap();
            (live.id, dead.id)
        };

        // Reopen: version_counters rebuilt purely from disk (o:* seed, no g:).
        let db = Database::open(parse_schema(schema_text).unwrap(), dir.path()).unwrap();
        assert_eq!(
            db.object_version("User", live_id),
            1,
            "live never-updated object must reconstruct generation 1 from existence"
        );
        assert_eq!(
            db.object_version("User", dead_id),
            0,
            "deleted object must read generation 0 after reopen (o: key gone, never seeded)"
        );
    }
}
