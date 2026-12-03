//! Deferred cover refresh: when a target object changes, the covers embedded
//! in the edges pointing at it are refreshed off the write path by a background
//! worker (or inline by `run_deferred_work`).

use std::collections::HashMap;
use std::sync::atomic::Ordering;

use rhypedb_schema::FieldType;
use rhypedb_storage::key::KeyBuilder;

use crate::error::{EngineError, EngineResult};

use super::cover_build::build_covering_rev_value;
use super::{DatabaseCore, fulltext_build};

/// Cover-refresh worker counters (diagnostic; also what tests observe).
#[derive(Debug, Default)]
pub(crate) struct CoverRefreshStats {
    /// Targets whose refresh pass has FINISHED (after coalescing).
    pub(crate) targets: std::sync::atomic::AtomicU64,
    /// Refresh transactions committed (one per batch of sources).
    pub(crate) batches: std::sync::atomic::AtomicU64,
    /// Reverse-edge entries rewritten.
    pub(crate) entries: std::sync::atomic::AtomicU64,
}

/// Sources refreshed per transaction. Each source's rewrite is independent
/// (readers detect a stale cover by its `__cover_v` stamp), so a pass over a
/// hub with tens of thousands of linked sources commits in bounded batches
/// instead of buffering everything in one transaction — and releases
/// `maintenance_lock` between batches so foreground writes get in.
pub(super) const COVER_REFRESH_BATCH: usize = 256;

/// Most queued refresh targets the worker coalesces into one round.
const COVER_REFRESH_COALESCE_MAX: usize = 4096;

impl DatabaseCore {
    /// Run, on the calling thread, the work a database opened with
    /// [`Database::open_in_memory`](super::Database::open_in_memory) defers instead of handing to
    /// background threads: every queued cover refresh (coalesced per target)
    /// and every pending full-text backfill or sweep. Returns how many units
    /// ran (refreshed targets plus finished full-text tasks); `0` means there
    /// was nothing to do. A no-op for a database with background threads.
    ///
    /// Call it when the caller is idle (after a batch of writes, or on a
    /// timer). Never calling it costs only speed: stale covers are read
    /// through, and the queue grows by one entry per object update.
    pub fn run_deferred_work(&self) -> usize {
        let mut done = 0usize;
        let round: Vec<(u64, u64)> = {
            let rx = self.cover_refresh_deferred.lock();
            match rx.as_ref() {
                Some(rx) => {
                    let mut seen = std::collections::HashSet::new();
                    rx.try_iter().filter(|t| seen.insert(*t)).collect()
                }
                None => Vec::new(),
            }
        };
        for (type_id, object_id) in round {
            // Best-effort, as in the worker: the next update re-enqueues a
            // target whose refresh failed, and readers detect staleness.
            let _ = self.refresh_covers_for_target(type_id, object_id);
            done += 1;
        }
        if self.storage.is_in_memory() {
            let before = self.fulltext_builder.pending.load(Ordering::Acquire);
            if before > 0 {
                fulltext_build::run_fulltext_tasks(self.self_weak.lock().clone(), &self.fulltext_builder);
                let after = self.fulltext_builder.pending.load(Ordering::Acquire);
                done += before.saturating_sub(after);
            }
        }
        done
    }

    /// Hand `(type_id, object_id)` to the cover-refresh worker (after a
    /// committed generation bump). A closed channel (drop in progress) is
    /// fine: readers still detect the stale covers via `__cover_v`.
    pub(super) fn enqueue_cover_refresh(&self, type_id: u64, object_id: u64) {
        if let Some(tx) = self.cover_refresh_tx.lock().as_ref() {
            let _ = tx.send((type_id, object_id));
        }
    }

    /// Rewrite every outbound rev_edge whose source is `(type_name, object_id)`.
    /// For each forward (non-inverse) relation, walk every linked target in
    /// the edge index and `put` a freshly built `build_covering_rev_value`
    /// payload at `r:<target>:<rel>:<source>`. The cover-refresh worker calls
    /// this to repair stale peer covers in a source after one of its targets'
    /// data changes.
    ///
    /// `skip_field`: a relation whose entries need no rewrite (the worker
    /// passes the field through which the updated target is reached — that
    /// entry embeds the source and the source's OTHER targets, neither of
    /// which changed). Returns how many entries were written.
    fn refresh_outbound_rev_edges(
        &self,
        txn: &mut rhypedb_storage::mvcc::Transaction,
        type_name: &str,
        object_id: u64,
        skip_field: Option<&str>,
    ) -> EngineResult<usize> {
        let Some(type_def) = self.schema.get_type(type_name) else {
            return Ok(0);
        };
        let has_forward_1to1 = type_def.fields.iter().any(|f| {
            matches!(&f.field_type, FieldType::Relation(rel) if !rel.is_many)
                && f.inverse().is_none()
        });
        if !has_forward_1to1 {
            return Ok(0);
        }
        let mut written = 0usize;
        for field in &type_def.fields {
            if !matches!(field.field_type, FieldType::Relation(_)) {
                continue;
            }
            if field.inverse().is_some() {
                continue;
            }
            if skip_field == Some(field.name.as_str()) {
                continue;
            }
            let rel_key = format!("{type_name}.{}", field.name);
            let Some(&rel_id) = self.rel_ids.get(&rel_key) else {
                continue;
            };
            let prefix = KeyBuilder::edge_prefix(object_id, rel_id);
            let entries = self.scan_prefix(txn, &prefix)?;
            for (target_id, _edge_value) in entries {
                let rev_value = build_covering_rev_value(
                    self,
                    txn,
                    type_name,
                    object_id,
                    &field.name,
                    target_id,
                    &[],
                )?;
                let rev_key = KeyBuilder::reverse_edge(target_id, rel_id, object_id);
                self.storage.put(txn, &rev_key, rev_value)?;
                written += 1;
            }
        }
        Ok(written)
    }

    /// Refresh every stale embedded cover whose underlying target is
    /// `(target_type_id, target_id)`. Used by the cover-refresh worker after
    /// a target update has bumped its generation.
    ///
    /// Algorithm:
    ///   1. Scan the target's incoming 1:1 forward rev_edges —
    ///      `r:<target>:<rel>:*` — but only for relations whose source type
    ///      CAN embed the target (`IncomingRelation::embeds_target`): an
    ///      entry for relation X embeds the source's 1:1 targets other than
    ///      X, so a source with no other forward relation never carries the
    ///      target anywhere. (Updating an Account that 22k Threads point to,
    ///      when Thread has no other relation, used to rewrite all 22k
    ///      entries with identical bytes.)
    ///   2. For each source S, re-run Phase 1 — `refresh_outbound_rev_edges`
    ///      — skipping the entry stored under the target itself when S
    ///      reaches the target through just one relation (that entry embeds
    ///      S and S's other targets, none of which changed).
    ///
    /// Batched: sources are rewritten COVER_REFRESH_BATCH per transaction.
    /// Each source's rewrite is independent and readers detect a stale cover
    /// via `__cover_v`, so a pass interrupted between batches leaves only
    /// covers the reader already falls through on — while memory stays
    /// bounded and `maintenance_lock` is released between batches. A commit
    /// failure (write conflict) aborts that batch's transaction (GH #15) and
    /// is surfaced; the next bump re-enqueues the target.
    ///
    /// Card 2: takes `migration_lock.read()` for the whole pass. This worker
    /// runs on a background thread and writes rev-edge cover blobs that embed
    /// other objects' fields + a `<name>__cover_v` stamp from the LIVE
    /// generation counter — neither of which the MVCC write-set conflict check
    /// would order against an in-flight cutover (different keyspaces). Without
    /// the lock, a refresh racing `run_cutover` (which holds
    /// `migration_lock.write()`) could (a) bake a `<field>__shadow` into a cover
    /// if the migration disarms between the blob read and the strip decision, or
    /// (b) stamp `cover_v` = the post-bump generation onto a stale (pre-cutover)
    /// blob, defeating the cutover's generation-bump invalidation. The read
    /// guard makes the cutover's write pass mutually exclude this worker. Safe:
    /// only the worker calls this (the enqueue at `update()` is async), so the
    /// guard is never re-entrant.
    pub(super) fn refresh_covers_for_target(&self, target_type_id: u64, target_id: u64) -> EngineResult<()> {
        let result = self.refresh_covers_for_target_inner(target_type_id, target_id);
        // Counted once the pass is OVER (success or not), so an observer that
        // sees the count also sees every batch the pass committed.
        self.cover_refresh_stats
            .targets
            .fetch_add(1, std::sync::atomic::Ordering::Release);
        result
    }

    fn refresh_covers_for_target_inner(
        &self,
        target_type_id: u64,
        target_id: u64,
    ) -> EngineResult<()> {
        use std::sync::atomic::Ordering::Relaxed;
        let _migration_guard = self.migration_lock.read();
        let Some(incoming) = self.incoming_relations.get(&target_type_id) else {
            return Ok(());
        };

        // Phase A: read pass — find every (S_type_id, S_id) that embeds the
        // target, and through which field(s) it reaches it. Done in a
        // read-only scan outside the write txn so the prefix scan doesn't see
        // in-flight writes from this same worker pass.
        let read_txn = self.storage.begin_txn();
        // (source_type_id, source_id) -> the one field reaching the target,
        // or None once it is reached through two or more (then every entry
        // of S embeds the target via some other field, so none is skipped).
        let mut sources: Vec<((u64, u64), Option<&str>)> = Vec::new();
        let mut position: HashMap<(u64, u64), usize> = HashMap::new();
        for inc in incoming {
            if inc.is_many || !inc.embeds_target {
                continue;
            }
            let rev_prefix = KeyBuilder::reverse_edge_prefix(target_id, inc.rel_id);
            let entries = self.scan_prefix_raw(&read_txn, &rev_prefix)?;
            for (source_id, _value) in entries {
                let key = (inc.source_type_id, source_id);
                match position.get(&key) {
                    Some(&i) => sources[i].1 = None,
                    None => {
                        position.insert(key, sources.len());
                        sources.push((key, Some(inc.source_field.as_str())));
                    }
                }
            }
        }
        drop(read_txn);
        drop(position);

        // Phase B: write pass, in bounded batches. Each batch collects the
        // source bytes inside the same txn that does the put, so a concurrent
        // S-update doesn't get overwritten with stale cover content.
        for batch in sources.chunks(COVER_REFRESH_BATCH) {
            // Held from before `begin_txn` to after `commit`: no foreground
            // write can straddle this commit, so this maintenance pass can
            // never turn a user's `delete`/`unlink`/`link`/`update` into the
            // conflict loser.
            let _maintenance_guard = self.maintenance_lock.write();
            let mut txn = self.storage.begin_txn();
            let mut written = 0usize;
            let staged: EngineResult<()> = (|| {
                for &((s_type_id, s_id), skip_field) in batch {
                    let Some(s_type_name) = self.type_name_by_id.get(&s_type_id) else {
                        continue;
                    };
                    let obj_key = KeyBuilder::object(s_type_id, s_id);
                    // Existence check inside the write txn: a source deleted
                    // since Phase A must not get its rev edges resurrected.
                    if self.storage.get(&txn, &obj_key)?.is_none() {
                        continue;
                    }
                    let s_type_name = s_type_name.clone();
                    written += self.refresh_outbound_rev_edges(
                        &mut txn,
                        &s_type_name,
                        s_id,
                        skip_field,
                    )?;
                }
                Ok(())
            })();
            if let Err(e) = staged {
                self.storage.abort(&mut txn);
                return Err(e);
            }
            if written == 0 {
                // Nothing staged (every source vanished): no commit needed.
                self.storage.abort(&mut txn);
                continue;
            }
            if let Err(e) = self.storage.commit(&mut txn) {
                // GH #15: release the conflict loser explicitly instead of
                // leaving it to the drop-without-commit warning path.
                self.storage.abort(&mut txn);
                return Err(match e {
                    rhypedb_storage::Error::WriteConflict => EngineError::WriteConflict,
                    other => EngineError::Storage(other),
                });
            }
            self.cover_refresh_stats.batches.fetch_add(1, Relaxed);
            self.cover_refresh_stats.entries.fetch_add(written as u64, Relaxed);
        }
        Ok(())
    }
}

/// Cover-refresh worker. Loops on the per-database channel, popping each
/// target `(type_id, object_id)` that just had its generation bumped and
/// asking the database to repair every embedded cover for that target.
///
/// Holds a `Weak<DatabaseCore>` so the database's lifetime isn't extended by
/// this thread — when external `Arc<Database>` refs all drop, our upgrade
/// returns `None` and we exit. The channel-close signal from `Drop` covers
/// the case where the worker is blocked in `recv()` at that moment.
pub(super) fn cover_refresh_worker(
    rx: std::sync::mpsc::Receiver<(u64, u64)>,
    weak: std::sync::Weak<DatabaseCore>,
) {
    while let Ok(first) = rx.recv() {
        // Coalesce: N updates to one target queued since the last round need
        // ONE pass — a pass reads the target's and sources' CURRENT state, so
        // running it once after them all lands the same result.
        let round = drain_coalesced(&rx, first);
        let Some(db) = weak.upgrade() else { break };
        for (type_id, object_id) in round {
            // Best-effort: a refresh failure (write conflict, IO error) is
            // self-healing. The next update on the target re-enqueues it; the
            // reader fall-through continues to detect staleness via cover_v
            // in the meantime.
            let _ = db.refresh_covers_for_target(type_id, object_id);
        }
        // A round's batches staged and committed cover blobs that are freed
        // now; hand the pages back (throttled).
        rhypedb_storage::mem::maybe_release_free_memory();
    }
}

/// `first` plus everything already queued behind it (up to
/// `COVER_REFRESH_COALESCE_MAX`), de-duplicated, in first-seen order.
pub(super) fn drain_coalesced(
    rx: &std::sync::mpsc::Receiver<(u64, u64)>,
    first: (u64, u64),
) -> Vec<(u64, u64)> {
    let mut seen: std::collections::HashSet<(u64, u64)> = std::collections::HashSet::from([first]);
    let mut round = vec![first];
    while round.len() < COVER_REFRESH_COALESCE_MAX {
        let Ok(next) = rx.try_recv() else { break };
        if seen.insert(next) {
            round.push(next);
        }
    }
    round
}
