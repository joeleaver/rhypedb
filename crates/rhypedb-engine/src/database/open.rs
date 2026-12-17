//! Opening a database: `open`, `open_with_options` and `open_in_memory`,
//! the storage setup they share (`open_storage`), the [`OpenOptions`] they take,
//! and the `c:C:` cover-peers soundness marker checked at open.

use std::path::Path;
use std::sync::Arc;

use bytes::Bytes;
use rhypedb_schema::{FieldType, Schema};
use rhypedb_storage::key::KeyBuilder;
use rhypedb_storage::lsm::{LsmConfig, LsmTree};

use crate::error::{EngineError, EngineResult};

use super::Database;
use super::zone_fields::{ZoneFieldIdLookup, do_extract_zone_fields};

/// Current format of the `c:C:` cover-peer soundness marker.
const COVER_PEERS_FORMAT: u32 = 1;

/// Whether this store's reverse-edge covers carry trustworthy to-one peer ids
/// (see [`DatabaseCore::cover_peers_sound`](super::DatabaseCore::cover_peers_sound)). The `c:C:` marker answers it;
/// without one, a store with no reverse edges at all — a new database, or one
/// that never linked anything — is trivially sound, so the marker is written
/// now. Any other unmarked store was written by a rhypedb that let peer ids
/// go stale and stays distrusted until `rewrite_covers` repairs it.
pub(super) fn open_cover_peers_state(storage: &LsmTree, schema: &Schema) -> EngineResult<bool> {
    let key = KeyBuilder::catalog_cover_peers();
    let snapshot = storage.read_snapshot();
    if let Some(v) = storage.get_at(&snapshot, &key)? {
        return Ok(v.len() == 4 && u32::from_be_bytes(v[..4].try_into().unwrap()) >= COVER_PEERS_FORMAT);
    }
    // Readers only take peer ids of the CURRENT schema's to-one relations
    // out of a reverse edge of the same source's OTHER relations. A schema
    // with no type holding both has no peer a reader could trust wrongly —
    // whatever older covers hold — so its store is sound as is.
    let can_carry_peers = schema.types.values().any(|t| {
        let forward = t
            .fields
            .iter()
            .filter(|f| matches!(f.field_type, FieldType::Relation(_)) && f.inverse().is_none());
        let (count, to_one) = forward.fold((0usize, false), |(n, one), f| {
            (n + 1, one || matches!(&f.field_type, FieldType::Relation(r) if !r.is_many))
        });
        to_one && count >= 2
    });
    if !can_carry_peers {
        write_cover_peers_marker(storage)?;
        return Ok(true);
    }
    // Tombstone-correct existence probe: walk raw keys (tombstones included)
    // until one is live or the keyspace ends. `r:` keys are fixed-length, so
    // the prefix is prefix-free as `scan_chunk_raw` requires.
    let prefix = [rhypedb_storage::key::KeyPrefix::ReverseEdge as u8, rhypedb_storage::key::SEPARATOR];
    let mut start = prefix.to_vec();
    loop {
        let chunk = storage.scan_chunk_raw(&snapshot, &prefix, &start, 256)?;
        if !chunk.live.is_empty() {
            return Ok(false);
        }
        let (Some(hw), true) = (chunk.high_water, chunk.more) else {
            break;
        };
        start = hw.to_vec();
        start.push(0); // the smallest key strictly after `hw`
    }
    write_cover_peers_marker(storage)?;
    Ok(true)
}

pub(super) fn write_cover_peers_marker(storage: &LsmTree) -> EngineResult<()> {
    let mut txn = storage.begin_txn();
    storage.put(
        &mut txn,
        &KeyBuilder::catalog_cover_peers(),
        Bytes::copy_from_slice(&COVER_PEERS_FORMAT.to_be_bytes()),
    )?;
    storage.commit(&mut txn).map_err(|e| match e {
        rhypedb_storage::Error::WriteConflict => EngineError::WriteConflict,
        other => EngineError::Storage(other),
    })?;
    Ok(())
}

/// Operator-tunable knobs that don't depend on schema. Pass to
/// `Database::open_with_options` to override per-deployment behaviour.
#[derive(Debug, Clone)]
pub struct OpenOptions {
    /// `true` (default): every commit fsyncs the WAL — durable against
    /// power loss. `false`: skip the fsync syscall — the kernel still has
    /// the bytes, so a clean process crash is recoverable, but a hard
    /// power loss can drop the last N writes. Matches Postgres's
    /// `fsync=off + synchronous_commit=off` mode for benchmarking, and
    /// is useful for bulk imports that accept the risk.
    pub sync_on_commit: bool,
    /// `true` (default): spawn the cover-refresh worker thread. Every
    /// `update()` that bumps an object's generation queues the target;
    /// the worker scans for incoming 1:1 forward sources and rewrites
    /// their outbound rev_edges so embedded `<name>__cover` blobs stay
    /// current. Disable for benchmarks that don't want the background
    /// CPU or for tests that need deterministic stale-cover state.
    pub background_cover_refresh: bool,
    /// `true` (default): run the background full-text index builder — the
    /// backfill when `@fulltext` is added to (or reconfigured on) a populated
    /// type, and the sweep of stale index generations. Disable for tests that
    /// need the pre-backfill state to stay observable; the write paths still
    /// index every new write regardless, and the next open with the flag on
    /// resumes the work from the persisted marker.
    pub background_fulltext_build: bool,
    /// Reserved for the tombstone-migration phase (card 2/5). In phase
    /// 1 this flag is REJECTED at the schema-shrink gate regardless of
    /// its value: opening with a shrinking schema returns
    /// `CatalogError::SchemaShrink` (flag `false`) or
    /// `CatalogError::SchemaShrinkNotYetSupported` (flag `true`). The
    /// field exists so callers can wire the intent through their
    /// config today and the gate flips when phase 2 ships, without a
    /// breaking API change. Defaults to `false`.
    pub allow_schema_shrink: bool,
    /// Per-block compression for newly written SST files (flush + compaction).
    /// Defaults to `None` (v5 zero-copy layout). `Lz4` (v6) gives ~3.8x smaller
    /// files but a benchmark showed it costs ~3.7x on a 1M-row multi-hop graph
    /// traversal (each scattered cover-blob read decompresses a whole block for
    /// one entry), so it is opt-in: enable it where disk size / cold-cache
    /// density matters and reads are scan-heavy or rare. Both formats are always
    /// readable; compaction migrates files to whichever is set.
    pub block_compression: rhypedb_storage::SstCompression,
    /// Largest serialized object, in bytes, that is copied into a read-path
    /// cover. Defaults to [`DEFAULT_COVER_MAX_BYTES`] (1 KiB).
    ///
    /// Two caches copy objects so a read can skip the per-id lookup in `o:`:
    /// every `@indexed` field's index entry carries the object's scalars, and
    /// a reverse edge carries its source's OTHER to-one targets. Past this
    /// size the copy is not written; the index entry or edge is still written
    /// (queries find exactly the same rows) and the read fetches the object
    /// from `o:` instead — one point lookup per row, against a copy per index
    /// and per incoming edge. Applies to writes from now on; existing entries
    /// keep their copies until the object is next written. `usize::MAX`
    /// restores copy-everything; `0` disables the copies.
    pub cover_max_bytes: usize,
}

/// Default for [`OpenOptions::cover_max_bytes`]: small rows (ids, names,
/// dates, flags) keep their covers; text-heavy rows are looked up instead.
pub const DEFAULT_COVER_MAX_BYTES: usize = 1024;

impl Default for OpenOptions {
    fn default() -> Self {
        Self {
            sync_on_commit: true,
            background_cover_refresh: true,
            background_fulltext_build: true,
            allow_schema_shrink: false,
            block_compression: rhypedb_storage::SstCompression::None,
            cover_max_bytes: DEFAULT_COVER_MAX_BYTES,
        }
    }
}

impl Database {
    /// Open a database with the given schema and data directory.
    ///
    /// Returns an `Arc<Database>` because the engine owns a background
    /// cover-refresh worker thread that holds a `Weak<DatabaseCore>` reference
    /// — the Arc wrapper is required for the worker's lifetime to track
    /// the database's. All callers can treat the `Arc` like a `Database`
    /// directly thanks to deref.
    pub fn open(schema: Schema, data_dir: impl AsRef<Path>) -> EngineResult<Arc<Self>> {
        Self::open_with_options(schema, data_dir, OpenOptions::default())
    }

    /// Open with explicit options. The engine still owns the
    /// `zone_extractor` wiring (it needs schema-aware decoding); options
    /// carries the durability + throughput knobs that operators / bench
    /// harnesses tune from the outside.
    pub fn open_with_options(
        schema: Schema,
        data_dir: impl AsRef<Path>,
        options: OpenOptions,
    ) -> EngineResult<Arc<Self>> {
        Self::open_storage(schema, LsmConfig::new(data_dir), options, false)
    }

    /// Open an empty database that lives in memory only, for an index that is
    /// derived and rebuilt whenever it opens (and for targets with no
    /// filesystem and no threads, such as `wasm32-unknown-unknown` in a Web
    /// Worker). Storage is [`LsmTree::open_in_memory`]: no directory, WAL, lock
    /// file or file mapping, SSTs held as bytes in the on-disk format, and
    /// compaction inline on the writer that crosses its threshold.
    ///
    /// No thread is ever started. The work an on-disk database hands its
    /// background threads waits instead for
    /// [`run_deferred_work`](Self::run_deferred_work), which the caller drives
    /// on its own schedule: cover refreshes when `options.background_cover_refresh`, and
    /// full-text backfills and sweeps when `options.background_fulltext_build`
    /// (a fresh database has none; a schema change on a populated type
    /// queues one). Leaving that work undone never makes a read wrong: a stale
    /// cover is detected and read through, and every write indexes its own
    /// text. `options.sync_on_commit` has no effect (there is no WAL).
    /// Backups, snapshots and field-type migrations need files or threads and
    /// are refused.
    pub fn open_in_memory(schema: Schema, options: OpenOptions) -> EngineResult<Arc<Self>> {
        Self::open_storage(schema, LsmConfig::new(""), options, true)
    }

    fn open_storage(
        schema: Schema,
        mut config: LsmConfig,
        options: OpenOptions,
        in_memory: bool,
    ) -> EngineResult<Arc<Self>> {
        // Wire a zone-field extractor that pulls integer field values out of
        // object entries' FieldMap blobs at SST flush/compaction time. Lets
        // `filter_scan` skip blocks whose min/max bounds rule out the
        // predicate without per-entry decode + compare.
        //
        // Two-phase init: the extractor needs a `(type_id, field_name) ->
        // field_id` table that only exists after `catalog::load_or_initialize`
        // runs, but `LsmConfig::zone_extractor` must be installed BEFORE
        // `LsmTree::open`. Capture an empty `ArcSwap<HashMap>` here and swap
        // in the populated table after the catalog loads. No flush can fire
        // before population because nothing has been written yet.
        let zone_field_id_lookup: Arc<arc_swap::ArcSwap<ZoneFieldIdLookup>> = Arc::new(
            arc_swap::ArcSwap::from_pointee(ZoneFieldIdLookup::new()),
        );
        let extractor_lookup = Arc::clone(&zone_field_id_lookup);
        config.zone_extractor = Some(Arc::new(move |internal_key, value| {
            let snapshot = extractor_lookup.load();
            do_extract_zone_fields(&snapshot, internal_key, value)
        }));
        config.sync_on_commit = options.sync_on_commit;
        config.block_compression = options.block_compression;
        let storage = if in_memory {
            LsmTree::open_in_memory(config)?
        } else {
            LsmTree::open(config)?
        };
        Self::rebuild_with_arc_storage(
            storage,
            schema,
            options,
            zone_field_id_lookup,
            None,
        )
    }
}
