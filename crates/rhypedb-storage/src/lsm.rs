use std::path::{Path, PathBuf};
use std::sync::Arc;

use parking_lot::RwLock;

use crate::Result;
use crate::memtable::MemTable;
use crate::mvcc::TransactionManager;
use crate::sst::SstCompression;
use crate::wal::{RecordType, Wal};

mod bounded_scan;
mod commit;
mod compaction;
mod delete_range;
mod flush;
mod levels;
mod manifest;
mod merge;
mod pause;
mod range_scan;
mod read;
mod reclaim;
mod write;

use compaction::compaction_worker;
use levels::Levels;
use manifest::ManifestState;
use pause::{FailPoint, PausePoint};

pub use bounded_scan::ChunkScan;
pub use range_scan::{RangeScan, RangeScanOptions, ScanDirection};

const DEFAULT_MEMTABLE_FLUSH_SIZE: usize = 4 * 1024 * 1024; // 4MB
const DEFAULT_COMPACT_TRIGGER_SSTS: usize = 4;

/// Configuration for the LSM-tree storage engine.
pub struct LsmConfig {
    pub data_dir: PathBuf,
    pub memtable_flush_size: usize,
    /// Size-tiered compaction's minimum run: after a flush, merge a run of at
    /// least this many similarly-sized SSTs (see `pick_run`). New data
    /// is merged with data of similar size, never with the whole database, so
    /// a compaction's cost tracks the data merged rather than the database
    /// size. Reduces read amplification (fewer bloom checks, fewer
    /// cross-layer merges per scan); the SST count grows roughly with
    /// log2(database / memtable size). `LsmTree::compact` still merges
    /// everything on request.
    ///
    /// A flush also starts a compaction while any SST has range tombstones,
    /// so the rows they hide go soon after no reader can see them. `usize::MAX`
    /// turns automatic compaction off: `compact` and `compact_tiered` then run
    /// only when called.
    pub compact_trigger_ssts: usize,
    /// Optional closure that pulls zone-mapped integer field values out of
    /// each SST entry's value bytes. Set by the engine at construction time
    /// (it knows the schema and can decode FieldMaps). When `None`, SSTs are
    /// written with an empty zone map (v4 format, zero overhead). When set,
    /// every flushed SST captures per-block min/max bounds for opted-in
    /// integer fields, enabling `scan_prefix_filtered_at` to skip blocks.
    pub zone_extractor: Option<crate::zone::ZoneFieldExtractor>,
    /// `true` (default): every `LsmTree::commit` returns only once an
    /// `fsync(2)` of the WAL has covered it, guaranteeing the writes survive a
    /// power loss. Commits that arrive together share one. `false`: skip the
    /// fsync — the kernel still gets the bytes via `write(2)` so a clean
    /// process crash is recoverable from the WAL, but a power loss can
    /// silently drop the last N writes. Matches Postgres's `fsync=off`
    /// mode for apples-to-apples benchmarking (and is occasionally useful
    /// for bulk imports where the operator accepts the risk).
    pub sync_on_commit: bool,
    /// `true` (default): auto-triggered compaction (the threshold crossing
    /// inside `maybe_flush`) is signalled to a background worker thread,
    /// letting the writer that triggered the flush return immediately.
    /// `false`: compact inline on the writer that crossed the threshold,
    /// blocking the write until the merge completes — the legacy behavior.
    /// Explicit `LsmTree::compact()` calls are always synchronous either
    /// way (they serialize against the worker via the compaction mutex).
    pub background_compaction: bool,
    /// Per-block SST compression for newly written SSTs (flush + compaction).
    /// Defaults to `None` (v5 zero-copy layout). `Lz4` (v6) makes files ~3.8x
    /// smaller, but a benchmark showed it costs ~3.7x on a 1M-row multi-hop
    /// graph traversal — each scattered cover-blob read decompresses a whole
    /// 16-entry block for ONE entry — which flips a Postgres win into a loss on
    /// the read-heavy default. So compression is opt-in: enable `Lz4` where disk
    /// size / cold-cache density matters and reads are scan-heavy or rare. Both
    /// formats are always readable; compaction migrates files to whichever is set.
    pub block_compression: crate::sst::SstCompression,
}

impl LsmConfig {
    pub fn new(data_dir: impl AsRef<Path>) -> Self {
        Self {
            data_dir: data_dir.as_ref().to_path_buf(),
            memtable_flush_size: DEFAULT_MEMTABLE_FLUSH_SIZE,
            compact_trigger_ssts: DEFAULT_COMPACT_TRIGGER_SSTS,
            zone_extractor: None,
            sync_on_commit: true,
            background_compaction: true,
            block_compression: SstCompression::None,
        }
    }
}

/// Compaction worker coordination — shared between the LsmTree (which
/// signals new work) and the worker thread (which waits on the condvar
/// and runs `compact_inner`).
///
/// Three flags drive the worker:
/// * `pending` — `maybe_flush` set this when crossing the SST threshold;
///   worker clears it when it picks up the job.
/// * `running` — set while `compact_inner` is in flight; cleared after.
///   Lets `wait_for_compaction` block until idle.
/// * `shutdown` — set by `Drop`; tells the worker to exit its loop.
#[derive(Default)]
struct CompactionState {
    pending: bool,
    running: bool,
    shutdown: bool,
    /// Test-only gate: the worker, holding the core, waits here before
    /// merging — the moment a caller's drop used to race (GH #29).
    #[cfg(test)]
    hold: bool,
}

/// What [`LsmTree::snapshot_to`] captured: the SST file names linked/copied into
/// the snapshot dir, the max committed version across them, and the WAL byte size.
#[derive(Debug, Clone)]
pub struct SstSnapshotManifest {
    pub sst_names: Vec<String>,
    pub max_version: u64,
    pub wal_bytes: u64,
}

/// LSM-tree storage engine.
///
/// Provides versioned key-value storage with:
/// - Write-ahead log for durability
/// - In-memory skip-list memtable for writes
/// - Sorted string table (SST) files on disk
/// - MVCC transaction manager for snapshot isolation
/// - Optional background compaction worker (`background_compaction` config)
///
/// This is the handle callers hold (as `Arc<LsmTree>`); it derefs to the
/// [`LsmCore`] holding the state. The background worker holds only the core,
/// never a handle, so the handle's `Drop` always runs on a caller's thread
/// when the LAST caller lets go: it stops and joins the worker, then drops the
/// core, which releases the files and the data-dir lock — all before `drop`
/// returns. (When the worker could hold the last strong reference itself, a
/// caller's drop returned while the worker still held the lock, and an
/// immediate reopen of the directory could fail with `DataDirLocked` — GH #29.)
pub struct LsmTree {
    core: Arc<LsmCore>,
    /// Background-worker join handle. Taken on drop.
    compaction_handle: parking_lot::Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl std::ops::Deref for LsmTree {
    type Target = LsmCore;

    fn deref(&self) -> &LsmCore {
        &self.core
    }
}

/// The state behind an [`LsmTree`] handle (reached through it via `Deref`).
/// Shared with the background compaction worker.
pub struct LsmCore {
    /// Single-writer guard for `config.data_dir`: an OS file lock (held for
    /// this tree's lifetime, released when this field drops) plus an owner-fence
    /// token re-checked at destructive boundaries. The core drops only after
    /// `Drop for LsmTree` has joined the compaction worker (the worker's own
    /// reference is gone by then), so the lock is released only once nothing
    /// is still touching the files.
    /// `None` for an in-memory tree ([`LsmTree::open_in_memory`]): there is
    /// no directory to guard.
    dir_guard: Option<crate::lock::DataDirGuard>,
    config: LsmConfig,
    /// `true` for a tree opened with [`LsmTree::open_in_memory`]: no WAL, no
    /// files, SSTs held as bytes, compaction inline.
    in_memory: bool,
    /// Every source a read consults — active memtable, frozen memtables,
    /// SSTs — as one value replaced whole on each change, so a reader always
    /// sees a consistent set (see [`levels`]).
    levels: RwLock<Arc<Levels>>,
    /// `None` for an in-memory tree: nothing survives the process anyway.
    wal: Option<Arc<parking_lot::Mutex<Wal>>>,
    txn_manager: Arc<TransactionManager>,
    /// Coordinates concurrent writers against `flush()`. Every writer holds
    /// `.read()` across its `[WAL append + memtable write]` pair; `flush()`
    /// holds `.write()` across its `[rotate memtable + write SST + replace
    /// WAL]` pass. This makes a write's WAL record and memtable entry land in
    /// ONE flush generation: without it, a flush rotating the memtable between
    /// a concurrent writer's WAL append and its memtable write strands that
    /// write's row in the new (not-yet-flushed) memtable while its WAL record
    /// is discarded — silently losing committed data across a reopen. Writers
    /// still run concurrently with each other (shared read lock); only `flush`
    /// excludes them, for its duration. (Perf note: `flush` holds the write
    /// lock across its SST write I/O, a brief periodic write-stall; a future
    /// segmented-WAL change could move that I/O out of the lock.)
    flush_lock: parking_lot::RwLock<()>,
    /// Set while a flush pass is under way and left set when one fails, until
    /// a later pass completes; while it is set, writes retry the flush first
    /// and are refused if it fails (see [`flush`]). Also set when the WAL has
    /// to be replaced, which a flush does: by a commit that left it bad, and at
    /// open. A commit sets it under `flush_lock.read()` inside the commit
    /// critical section; otherwise it changes only under `flush_lock.write()`.
    flush_unfinished: std::sync::atomic::AtomicBool,
    /// Set when a commit panicked while it was being written and applied: the
    /// memtable may hold part of it, so nothing may be committed or flushed
    /// until the store is opened again (see [`commit`]).
    dead: std::sync::atomic::AtomicBool,
    /// The commits waiting to share an fsync (see [`commit`]).
    commit_queue: commit::CommitQueue,
    /// See [`wal_syncs`](Self::wal_syncs).
    wal_syncs: std::sync::atomic::AtomicU64,
    /// Whether an SST that releases without range deletes refuse is live, as
    /// one must be before a range delete reaches the WAL (see [`delete_range`]).
    /// Set under `flush_lock.write()`, never cleared.
    range_deletes_marked: std::sync::atomic::AtomicBool,
    next_sst_id: std::sync::atomic::AtomicU64,
    /// Serializes changes to the SST set with the manifest writes that record
    /// them, and holds the superseded SSTs not deleted yet (see [`manifest`]).
    manifest: parking_lot::Mutex<ManifestState>,
    /// Serializes simultaneous compaction attempts. The background worker
    /// AND any caller of public `compact()` both acquire this — guarantees
    /// at most one merge is reading SSTs / writing the temp SST / racing
    /// for the final swap of the SST list.
    compaction_mutex: parking_lot::Mutex<()>,
    /// The oldest range tombstone in an SST that a reader may still be too old
    /// for, as of the last compaction plan, or `reclaim::NONE` (see [`reclaim`]).
    pinned_tombstones: std::sync::atomic::AtomicU64,
    /// Worker coordination. Wrapped in `Arc` so the worker thread holds a
    /// clone independent of LsmTree's lifetime (it's the channel through
    /// which `Drop` signals shutdown).
    compaction_state: Arc<(parking_lot::Mutex<CompactionState>, parking_lot::Condvar)>,
    /// The test hook run at each [`PausePoint`] (see [`pause`]).
    #[cfg(test)]
    pause_hook: parking_lot::Mutex<Option<pause::PauseHook>>,
    /// The test hook run at each [`FailPoint`] (see [`pause`]).
    #[cfg(test)]
    fail_hook: parking_lot::Mutex<Option<pause::FailHook>>,
}

/// Best-effort unlink of the partial `<sst_path>.tmp` an [`SstWriter`](crate::sst::SstWriter) leaves
/// when its write fails (see `crate::sst::tmp_path_for`).
fn discard_sst_tmp(sst_path: &Path) {
    let _ = std::fs::remove_file(crate::sst::tmp_path_for(sst_path));
}

impl LsmTree {
    /// Open or create an LSM-tree at the given directory.
    ///
    /// Recovery procedure:
    /// 1. Open the SST files the manifest names (deleting superseded ones),
    ///    tracking max version
    /// 2. Replay WAL records into a fresh memtable, tracking max version
    /// 3. Initialize the transaction manager at the recovered max version
    /// 4. Spawn the compaction worker (unless `background_compaction` is
    ///    disabled) and hand it a `Weak<Self>`
    ///
    /// Returns `Arc<Self>` because the worker thread needs a weak handle
    /// back to the tree; callers can treat the `Arc` like an `LsmTree`
    /// thanks to deref.
    pub fn open(config: LsmConfig) -> Result<Arc<Self>> {
        std::fs::create_dir_all(&config.data_dir)?;
        std::fs::create_dir_all(config.data_dir.join("sst"))?;

        // Claim single-writer ownership BEFORE reading any state — fail fast if
        // another process already holds this data dir (see `crate::lock`).
        let dir_guard = crate::lock::DataDirGuard::acquire(&config.data_dir)?;

        // The live SSTs, per the manifest (see [`manifest`]); superseded files
        // left by an interrupted or refused delete are removed, never loaded.
        let live = manifest::open_live_set(
            &config.data_dir.join("sst"),
            dir_guard.continuity(),
            dir_guard.owner_id(),
        )?;
        // The manifest now carries `live.stamp`; when that starts a new chain,
        // the lock carries it too, so the next open of this version trusts
        // the manifest. (A crash between the two writes only makes that open
        // treat it as possibly stale, which keeps every unlisted file.)
        if dir_guard.continuity() != Some(live.stamp) {
            dir_guard.set_continuity(live.stamp)?;
        }
        let mut max_version = live.max_version;

        // Replay WAL into a memtable, tracking max version.
        let wal_path = config.data_dir.join("wal.log");
        // A pre-framing (legacy, un-magic'd) WAL is replayed with old per-record
        // semantics, then converted to framed below so no framed appends are ever
        // mixed into an un-magic'd file (which replay can't disambiguate from a
        // torn framed batch).
        let wal_was_legacy = Wal::file_is_legacy(&wal_path)?;
        let memtable = Arc::new(MemTable::new());
        let (records, valid_wal_len) = Wal::replay_with_valid_len(&wal_path)?;
        // Commits are about to be acknowledged behind what was just recovered,
        // so it must be durable first, whoever wrote it. The copy keeps only
        // what replay used (all of a legacy file, which the flush below
        // replaces). If it fails (a broken or full disk), the tree still opens
        // for reads, and the first write replaces the WAL.
        let settled = match wal_was_legacy {
            true => std::fs::metadata(&wal_path).map_err(Into::into).map(|m| m.len()),
            false => Ok(valid_wal_len),
        }
        .and_then(|len| Wal::settle(&wal_path, len));
        if let Err(e) = &settled {
            eprintln!(
                "rhypedb: the WAL in {} could not be made durable at open ({e}); the next \
                 write replaces it",
                config.data_dir.display()
            );
        }
        for record in &records {
            max_version = max_version.max(record.version);
            match record.record_type {
                RecordType::Put => {
                    memtable.put(&record.key, record.version, record.value.clone());
                }
                RecordType::Delete => {
                    memtable.delete(&record.key, record.version);
                }
                // `replay` resolves commit framing internally and never yields a
                // `Commit` footer — only the data records of completed txns.
                RecordType::Commit => {}
                RecordType::RangeDelete => {
                    let range = (record.key.clone(), record.value.clone());
                    memtable.delete_ranges(&[range], record.version);
                }
            }
        }

        // Initialize transaction manager at the recovered version.
        let txn_manager = Arc::new(TransactionManager::recover_at_version(max_version));
        // A store that has used range deletes is ready for the next one.
        let range_deletes_marked = live.readers.iter().any(|sst| sst.needs_range_deletes());
        if range_deletes_marked {
            txn_manager.start_key_log();
        }

        // Drop a torn (un-footered) trailing batch from the WAL FILE so
        // post-recovery appends stay correctly framed. Without this, the next
        // committed txn lands after the orphaned records and a later replay folds
        // them into its footer-count check — silently losing that committed txn
        // (and resurrecting the stale prior value) on a second crash. Legacy
        // files are converted wholesale by the flush below, so skip them here.
        if !wal_was_legacy && wal_path.exists() {
            let file_len = std::fs::metadata(&wal_path)?.len();
            if valid_wal_len < file_len {
                Wal::truncate_to(&wal_path, valid_wal_len)?;
            }
        }

        // A fresh WAL a flush wrote but never put in place (it failed, or the
        // process stopped, before the rename): nothing reads it, so drop it.
        match std::fs::remove_file(crate::wal::fresh_tmp_path(&wal_path)) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => return Err(e.into()),
            _ => {}
        }

        // Open WAL for new writes (append to existing — records are still
        // needed until the next flush persists them to SST).
        let wal = Wal::open(&wal_path)?;

        let background_compaction = config.background_compaction;
        let core = Arc::new(LsmCore {
            dir_guard: Some(dir_guard),
            config,
            in_memory: false,
            levels: RwLock::new(Arc::new(Levels::new(memtable, live.readers))),
            wal: Some(Arc::new(parking_lot::Mutex::new(wal))),
            txn_manager,
            flush_lock: parking_lot::RwLock::new(()),
            flush_unfinished: std::sync::atomic::AtomicBool::new(
                wal_was_legacy || settled.is_err(),
            ),
            dead: std::sync::atomic::AtomicBool::new(false),
            commit_queue: commit::CommitQueue::default(),
            wal_syncs: std::sync::atomic::AtomicU64::new(0),
            range_deletes_marked: std::sync::atomic::AtomicBool::new(range_deletes_marked),
            next_sst_id: std::sync::atomic::AtomicU64::new(live.max_sst_id + 1),
            manifest: parking_lot::Mutex::new(ManifestState::new(live.obsolete, live.stamp)),
            compaction_mutex: parking_lot::Mutex::new(()),
            pinned_tombstones: std::sync::atomic::AtomicU64::new(reclaim::NONE),
            compaction_state: Arc::new((
                parking_lot::Mutex::new(CompactionState::default()),
                parking_lot::Condvar::new(),
            )),
            #[cfg(test)]
            pause_hook: parking_lot::Mutex::new(None),
            #[cfg(test)]
            fail_hook: parking_lot::Mutex::new(None),
        });

        // One-time upgrade: persist the legacy-WAL records to an SST and
        // re-create the WAL with the framing magic (flush() replaces the WAL with
        // a fresh, framed one).
        // `flush_unfinished` is set, so it replaces the file even when no record
        // was recovered from it: the header of a new WAL, torn by a crash or a
        // full disk, looks like a legacy file too, and commits appended behind
        // it would be lost.
        if wal_was_legacy {
            core.flush()?;
        }

        core.note_tombstones_at_open();
        let mut compaction_handle = None;
        if background_compaction {
            let weak = Arc::downgrade(&core);
            let state = Arc::clone(&core.compaction_state);
            compaction_handle = Some(
                std::thread::Builder::new()
                    .name("rhypedb-compaction".into())
                    .spawn(move || compaction_worker(state, weak))?,
            );
        }

        Ok(Arc::new(LsmTree {
            core,
            compaction_handle: parking_lot::Mutex::new(compaction_handle),
        }))
    }

    /// Open an empty tree that lives in memory only: no directory, no WAL, no
    /// lock file, no file mappings and no threads. SSTs are written into
    /// buffers in the same format as on disk (so every read path, bloom, zone
    /// map and id summary is the one an on-disk tree uses), and compaction runs
    /// inline on the writer that crosses the threshold
    /// (`background_compaction` is ignored). Everything is gone when the last
    /// handle drops.
    ///
    /// For a derived, disposable index that is rebuilt when it opens, and for
    /// targets without a filesystem or threads (`wasm32-unknown-unknown`).
    /// `config.data_dir` is never touched; [`LsmCore::data_dir`] reports it.
    /// [`LsmCore::snapshot_to`] is refused.
    pub fn open_in_memory(mut config: LsmConfig) -> Result<Arc<Self>> {
        config.background_compaction = false;
        config.sync_on_commit = false;
        let core = Arc::new(LsmCore {
            dir_guard: None,
            config,
            in_memory: true,
            levels: RwLock::new(Arc::new(Levels::new(Arc::new(MemTable::new()), Vec::new()))),
            wal: None,
            txn_manager: Arc::new(TransactionManager::recover_at_version(0)),
            flush_lock: parking_lot::RwLock::new(()),
            flush_unfinished: std::sync::atomic::AtomicBool::new(false),
            dead: std::sync::atomic::AtomicBool::new(false),
            commit_queue: commit::CommitQueue::default(),
            wal_syncs: std::sync::atomic::AtomicU64::new(0),
            // No release will ever open it: nothing to mark.
            range_deletes_marked: std::sync::atomic::AtomicBool::new(true),
            next_sst_id: std::sync::atomic::AtomicU64::new(1),
            manifest: parking_lot::Mutex::new(ManifestState::new(Vec::new(), 0)),
            compaction_mutex: parking_lot::Mutex::new(()),
            pinned_tombstones: std::sync::atomic::AtomicU64::new(reclaim::NONE),
            compaction_state: Arc::new((
                parking_lot::Mutex::new(CompactionState::default()),
                parking_lot::Condvar::new(),
            )),
            #[cfg(test)]
            pause_hook: parking_lot::Mutex::new(None),
            #[cfg(test)]
            fail_hook: parking_lot::Mutex::new(None),
        });
        Ok(Arc::new(LsmTree {
            core,
            compaction_handle: parking_lot::Mutex::new(None),
        }))
    }
}

impl LsmCore {
    /// Returns a reference to the transaction manager.
    pub fn txn_manager(&self) -> &TransactionManager {
        &self.txn_manager
    }

    /// Number of SST files on disk.
    pub fn sst_count(&self) -> usize {
        self.levels().ssts.len()
    }

    pub fn data_dir(&self) -> &Path {
        &self.config.data_dir
    }

    /// Crash-fuzz teardown ONLY: model process death by giving up the
    /// deletions still owed, which dropping the tree would otherwise carry out.
    /// The caller then drops this `LsmTree` normally, which releases the
    /// data-dir lock and closes fds. Cold-reopen the data dir afterwards to
    /// exercise recovery. (The WAL holds nothing back in user space, so there
    /// is nothing of it to discard.)
    #[cfg(feature = "crash-fuzz")]
    pub fn discard_for_crash_recovery(&self) {
        self.manifest.lock().forget();
    }

    /// Whether this tree was opened with [`LsmTree::open_in_memory`] (no
    /// files: [`data_dir`](Self::data_dir) names nothing on disk).
    pub fn is_in_memory(&self) -> bool {
        self.in_memory
    }

    /// The path of the next SST to write.
    fn next_sst_path(&self) -> PathBuf {
        let id = self.next_sst_id.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        self.config.data_dir.join("sst").join(format!("{id:08}.sst"))
    }

    /// The data-dir ownership check at a destructive boundary; nothing to
    /// check for an in-memory tree.
    fn verify_owner(&self) -> Result<()> {
        match &self.dir_guard {
            Some(guard) => guard.verify_owner(),
            None => Ok(()),
        }
    }
}

impl Drop for LsmTree {
    /// Tell the compaction worker to exit and wait for it, then let the core
    /// (files, data-dir lock) drop. The shutdown flag + notify wakes it whether
    /// it's blocked on the condvar or between merges (it re-checks `shutdown`
    /// after each one); a merge already under way finishes first. The worker
    /// only ever holds the core, never this handle, so this always runs on a
    /// caller's thread and the join can't be a self-join.
    fn drop(&mut self) {
        {
            let mut guard = self.core.compaction_state.0.lock();
            guard.shutdown = true;
            self.core.compaction_state.1.notify_all();
        }
        if let Some(handle) = self.compaction_handle.lock().take() {
            let _ = handle.join();
        }
    }
}

#[cfg(test)]
mod tests;
