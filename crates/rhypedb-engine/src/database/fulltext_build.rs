//! Background full-text index builder (a child module of `database` so it can
//! reach the engine's private write-path helpers).
//!
//! Computed at every open / reload from the persisted build markers
//! (`crate::fulltext::build`): a list of [`FulltextTask`]s — backfills for
//! fields whose marker is `Building`, sweeps of stale generations after an
//! analyzer, positions or key-layout change, and full drops for markers whose field lost the
//! directive — run sequentially on one detached thread.
//!
//! ## Convergence with live writers
//!
//! The write paths maintain the CURRENT generation's rows for every object
//! they touch, always. The backfill visits objects in id order at ITS
//! TRANSACTION'S snapshot per chunk and indexes only those WITHOUT an `l:`
//! row, committing postings + `l:` rows + the advanced marker as ONE framed
//! transaction (all-or-nothing on replay; a torn tail redoes the chunk, which
//! is idempotent). Every foreground write to an object inside the chunk
//! window touches that object's `l:` key — a create/update puts it, and a
//! delete or set-to-null tombstones it EVEN WHEN it does not exist yet (that
//! is what makes the write sets intersect) — so the two commits conflict and
//! the loser retries: the backfill re-scans at a fresh snapshot (the object
//! is now indexed → skipped, or gone / null → not a document); a foreground
//! loser surfaces `WriteConflict` to its caller exactly like the field-type
//! migration's backfill does today. Nothing can be indexed twice with
//! different content, nothing is left un-indexed, nothing deleted lingers.
//! The backfill never gives up to foreground traffic: every conflict halves
//! its chunk (down to one object), and a one-object chunk can only conflict
//! with a write to that very object — which the retry then resolves — so
//! progress is guaranteed under any write load. On top of that, each chunk
//! holds `Database::maintenance_lock` (write) from begin to commit while
//! every foreground write holds it (read) across its own transaction, so in
//! practice the two never interleave at all and a user write can never lose
//! to the builder; the conflict retry is the belt to that suspenders.
//!
//! The thread holds only a `Weak<DatabaseCore>` between chunks (upgraded per
//! chunk, like the migration driver), so dropping the last external `Arc`
//! stops it at the next chunk boundary; `Database::drop` signals + joins.
//!
//! The work is split by step: [`plan`] (at open), [`run`] (the task loop and
//! the drop sweep), [`backfill`] (indexing one field) and [`handle`] (the
//! methods a `Database` exposes for it).

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize};

use bytes::Bytes;
use rhypedb_storage::ReadSnapshot;
use rhypedb_storage::key::KeyBuilder;
use rhypedb_storage::lsm::LsmTree;

use crate::error::{EngineError, EngineResult};
use crate::fulltext::build::BuildMarker;
use crate::fulltext::{FulltextField, FulltextStats};
use std::collections::HashMap;

mod backfill;
mod handle;
mod plan;
mod run;

pub(super) use plan::plan_fulltext_open;
#[cfg(test)]
pub(crate) use plan::test_layout;
pub(super) use run::run_fulltext_tasks;

/// Most objects visited per backfill chunk (one commit each).
pub(super) const FULLTEXT_BUILD_CHUNK: usize = 512;
/// Index-row bytes (keys + values) a backfill chunk stages before it commits
/// early. A chunk's transaction, WAL batch and memtable inserts all scale with
/// its rows — several hundred bytes of RAM per posting — so a fixed 512 long
/// documents could stage tens of MB in one transaction. With this, a chunk
/// commits once ~2 MiB of rows are staged (always at least one document) and
/// the next chunk resumes right after the last document it indexed.
pub(super) const FULLTEXT_BUILD_CHUNK_BYTES: usize = 2 * 1024 * 1024;
/// Rows deleted per drop-sweep commit.
const FULLTEXT_DROP_CHUNK: usize = 2048;
const WRITE_CONFLICT_RETRIES: u32 = 8;

/// One unit of background work.
#[derive(Debug, Clone)]
pub(super) enum FulltextTask {
    /// Backfill `field` of `type_name` from its marker's cursor.
    Build {
        type_name: String,
        type_id: u64,
        field: FulltextField,
    },
    /// Delete every posting and document row of `(type_id, field_id)`, in
    /// every key layout, except those of the generation `keep` (`None` =
    /// every row), then clear the marker's stale flag (`keep = Some`) or
    /// delete the marker (`keep = None`).
    Drop {
        type_id: u64,
        field_id: u64,
        keep: Option<KeptGeneration>,
    },
}

/// The one generation a stale sweep keeps: the field's current rows, named
/// by their key layout AND generation number (a row of another layout is
/// stale whatever its number).
pub(super) type KeptGeneration = (rhypedb_storage::key::FulltextLayout, u32);

/// The builder's per-chunk test seam (see `FulltextBuilder::chunk_hook`).
#[cfg(test)]
pub(crate) type ChunkHook = Box<dyn FnMut(u64) + Send>;

/// A drop task's live status (for `GET /status`: a field being swept shows
/// as `dropping` even though it is no longer in the schema).
#[derive(Debug)]
pub(super) struct DropEntry {
    pub(super) type_id: u64,
    pub(super) field_id: u64,
    pub(super) keep: Option<KeptGeneration>,
    pub(super) done: AtomicBool,
}

/// Shared handle between a `Database` and its builder thread.
pub(super) struct FulltextBuilder {
    pub(super) tasks: parking_lot::Mutex<Vec<FulltextTask>>,
    /// Tasks not yet completed (a stopped build stays pending for the next open).
    pub(super) pending: AtomicUsize,
    /// Tasks that ended in an error (their durable state is untouched; the
    /// next open retries them). `wait_for_fulltext_builds` stops waiting.
    pub(super) failed: AtomicUsize,
    pub(super) stop: AtomicBool,
    pub(super) handle: parking_lot::Mutex<Option<std::thread::JoinHandle<()>>>,
    pub(super) drops: Vec<DropEntry>,
    /// Test seam: called once per backfill chunk INSIDE the exclusion window
    /// (maintenance lock held, txn begun, objects read, nothing committed)
    /// with the chunk's cursor, so a test can start a foreground write on
    /// another thread and prove it waits for exactly that chunk. Must not
    /// take engine locks itself.
    #[cfg(test)]
    pub(crate) chunk_hook: parking_lot::Mutex<Option<ChunkHook>>,
}

impl FulltextBuilder {
    pub(super) fn new(tasks: Vec<FulltextTask>) -> Self {
        let drops = tasks
            .iter()
            .filter_map(|t| match t {
                FulltextTask::Drop {
                    type_id,
                    field_id,
                    keep,
                } => Some(DropEntry {
                    type_id: *type_id,
                    field_id: *field_id,
                    keep: *keep,
                    done: AtomicBool::new(false),
                }),
                _ => None,
            })
            .collect();
        Self {
            pending: AtomicUsize::new(tasks.len()),
            failed: AtomicUsize::new(0),
            tasks: parking_lot::Mutex::new(tasks),
            stop: AtomicBool::new(false),
            handle: parking_lot::Mutex::new(None),
            drops,
            #[cfg(test)]
            chunk_hook: parking_lot::Mutex::new(None),
        }
    }
}

/// What `plan_fulltext_open` hands back to `rebuild_with_arc_storage`.
pub(super) struct FulltextOpenPlan {
    pub(super) fields: HashMap<String, Vec<FulltextField>>,
    pub(super) stats: HashMap<(u64, u64), Arc<FulltextStats>>,
    pub(super) tasks: Vec<FulltextTask>,
}

fn read_marker(
    storage: &LsmTree,
    snapshot: &ReadSnapshot,
    type_id: u64,
    field_id: u64,
) -> EngineResult<Option<BuildMarker>> {
    Ok(storage
        .get_at(snapshot, &KeyBuilder::catalog_fulltext_marker(type_id, field_id))?
        .and_then(|v| BuildMarker::decode(&v)))
}

/// Commit `writes` in one txn, retrying a bounded number of `WriteConflict`s.
fn commit_writes(storage: &LsmTree, puts: &[(Bytes, Bytes)], deletes: &[Bytes]) -> EngineResult<()> {
    let mut attempts = 0;
    loop {
        let mut txn = storage.begin_txn();
        if !puts.is_empty() {
            storage.put_batch(&mut txn, puts)?;
        }
        if !deletes.is_empty() {
            storage.delete_batch(&mut txn, deletes)?;
        }
        match storage.commit(&mut txn) {
            Ok(_) => return Ok(()),
            Err(rhypedb_storage::Error::WriteConflict) if attempts < WRITE_CONFLICT_RETRIES => {
                storage.abort(&mut txn);
                attempts += 1;
            }
            Err(e) => {
                storage.abort(&mut txn);
                return Err(match e {
                    rhypedb_storage::Error::WriteConflict => EngineError::WriteConflict,
                    other => EngineError::Storage(other),
                });
            }
        }
    }
}
