//! The parallel backfill driver ([`run_parallel_backfill`]), per-partition
//! progress, rolling counts up into the plan, and finalizing a dry run or a
//! cutover.

use std::sync::Arc;
use crate::error::{CatalogError, EngineError, EngineResult};
use bytes::Bytes;
use rhypedb_storage::key::KeyBuilder;
use rhypedb_storage::lsm::LsmTree;

use super::*;

/// Disposition of a parallel backfill pass (card 3b/2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BackfillDisposition {
    /// Every partition's `[lo,hi)` is converted (all `c:S:` `done` flags
    /// satisfied) — the caller proceeds to the single-threaded cutover.
    AllDone,
    /// A worker stopped at a chunk boundary on a PAUSE/CANCEL signal (or because
    /// `Database::drop` paused it). The plan stays Running/Converting, resumable.
    Paused,
}

/// Summed per-partition progress (card 3b/2 + card 4). Re-reads the DURABLE
/// `c:S:<plan><idx>` cursors — the authoritative source (not in-memory worker
/// outcomes), so a fresh run and a resume that spawned a subset of workers reach
/// the identical decision. Returns `(objects_converted, errors, all_done)`:
/// One partition's live progress, for `Database::query_migration_progress`
/// (card 5). `lo`/`hi` are the `[lo, hi)` id range the worker owns; the cursor
/// fields come from the durable `c:S:<plan><idx>` record (defaulted to zero /
/// `done = lo>=hi` when the worker has not yet committed a cursor).
pub(crate) struct PartitionProgressRow {
    pub idx: u8,
    pub lo: u64,
    pub hi: u64,
    pub cursor: u64,
    pub objects_converted: u64,
    pub errors: u64,
    pub done: bool,
}

/// Read every partition's `c:S:<plan><idx>` cursor into a per-partition
/// progress row (card 5 observability). Mirrors `sum_partition_counts`'s scan
/// but keeps the per-partition detail. An empty range (`lo>=hi`) or an
/// unwritten cursor is reported as zero-progress; `done` reflects the durable
/// flag OR an immediately-complete empty range.
pub(crate) fn read_partition_progress(
    storage: &LsmTree,
    plan_id: u64,
    parallel_degree: u8,
    id_upper_bound: u64,
) -> EngineResult<Vec<PartitionProgressRow>> {
    let n = parallel_degree.max(1);
    let txn = storage.begin_txn();
    let mut rows = Vec::with_capacity(n as usize);
    for idx in 0..n {
        let (lo, hi) = partition_range(n, id_upper_bound, idx);
        let key = KeyBuilder::catalog_partition_cursor(plan_id, idx);
        let (cursor, objects_converted, errors, done) = match storage.get(&txn, &key)? {
            Some(bytes) => {
                let pc = decode_partition_cursor(&debug_key(&key), &bytes)?;
                (pc.cursor, pc.objects_converted, pc.errors, pc.done || lo >= hi)
            }
            None => (0, 0, 0, lo >= hi),
        };
        rows.push(PartitionProgressRow {
            idx,
            lo,
            hi,
            cursor,
            objects_converted,
            errors,
            done,
        });
    }
    Ok(rows)
}

/// `all_done` is true iff every partition's cursor has `done==true` OR its
/// `partition_range` is empty (`lo>=hi`, immediately complete). The counts sum
/// over partitions regardless of `all_done` (so the cap-exceed/dry-run paths can
/// roll them up, and a resume can seed the soft cap counter from them).
fn sum_partition_counts(
    storage: &LsmTree,
    plan_id: u64,
    parallel_degree: u8,
    id_upper_bound: u64,
) -> EngineResult<(u64, u64, bool)> {
    let n = parallel_degree.max(1);
    let txn = storage.begin_txn();
    let mut converted: u64 = 0;
    let mut errors: u64 = 0;
    let mut all_done = true;
    for idx in 0..n {
        let (lo, hi) = partition_range(n, id_upper_bound, idx);
        if lo >= hi {
            continue; // empty partition — nothing to convert, treated as done
        }
        let key = KeyBuilder::catalog_partition_cursor(plan_id, idx);
        match storage.get(&txn, &key)? {
            Some(bytes) => {
                let pc = decode_partition_cursor(&debug_key(&key), &bytes)?;
                converted = converted.saturating_add(pc.objects_converted);
                errors = errors.saturating_add(pc.errors);
                if !pc.done {
                    all_done = false;
                }
            }
            None => all_done = false, // never written → not done
        }
    }
    Ok((converted, errors, all_done))
}

/// Fan out `parallel_degree` partition workers over `[1, id_upper_bound)` for a
/// plan's Converting phase and JOIN them all (card 3b/2). Worker idx 0 runs on
/// THIS thread; idx `1..N` run on scoped threads — so this returns only after
/// every partition has stopped (no detached worker survives into the caller's
/// cutover; the join barrier is airtight via `std::thread::scope`). Each worker
/// advances only its own `c:S:<plan><idx>` cursor + its `o:` blobs (disjoint
/// keys → no inter-worker conflict). The caller must have already confirmed the
/// plan is in the `Converting` phase and pass its fields.
///
/// Returns `AllDone` only when the AUTHORITATIVE gate (`all_partitions_done`,
/// re-reading the persisted `done` flags) is satisfied. On any worker error or
/// PANIC: parks the plan `Failed` KEEPING the `c:S:` cursors (the failing chunk
/// aborted before commit, so resume continues each partition idempotently) and
/// returns the error. On any PAUSE/CANCEL outcome: returns `Paused` (CANCEL is
/// folded into Paused for card 3b/2 — terminal cancel + rollback is card 5).
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_parallel_backfill(
    storage: &LsmTree,
    plan_id: u64,
    type_id: u64,
    parallel_degree: u8,
    id_upper_bound: u64,
    type_name: &str,
    field_name: &str,
    src_kind: u8,
    target_kind: u8,
    converter_version: u32,
    chunk_size: u64,
    converter: &RegisteredConverter,
    control: &std::sync::atomic::AtomicU8,
    // Card 4: the immutable failure policy, dry-run flag, cap, and the converter
    // name recorded into `c:Q:` rows.
    error_policy: ErrorPolicy,
    dry_run: bool,
    quarantine_cap: u64,
    converter_name: &str,
    // Card 5: per-plan live event sink (ChunkCompleted / PartitionDone). `None`
    // suppresses publishing (e.g. a unit test driving a worker directly). The
    // `&MigrationEventHub` is `Sync`, so it is shared across the scoped workers.
    events: Option<&crate::database::MigrationEventHub>,
) -> EngineResult<BackfillDisposition> {
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::atomic::AtomicU64;
    let n = parallel_degree.max(1);

    // Soft GLOBAL error counter shared across all partition workers — only a cap
    // tripwire, NEVER the source of plan.error_count (that is summed from the
    // durable c:S: errors). Seed it from the durable errors so a RESUMED run's
    // cap check accounts for errors already committed in a prior run.
    let (_seed_conv, seed_errors, _seed_done) =
        sum_partition_counts(storage, plan_id, n, id_upper_bound)?;
    let error_counter = AtomicU64::new(seed_errors);

    // catch_unwind each worker so a panic can't unwind past the scope join
    // (which would skip the driver's done-signal + deregister → wait-forever +
    // a wedged registry entry). The panicking worker's in-flight txn aborts
    // cleanly on drop (buffered-not-applied since Step B).
    type WorkerOut = Result<EngineResult<PartitionDriveOutcome>, ()>;
    let run_one = |idx: u8| -> WorkerOut {
        let (lo, hi) = partition_range(n, id_upper_bound, idx);
        catch_unwind(AssertUnwindSafe(|| {
            run_migration_partition(
                storage,
                plan_id,
                type_id,
                idx,
                lo,
                hi,
                type_name,
                field_name,
                src_kind,
                target_kind,
                converter_version,
                chunk_size,
                converter,
                control,
                error_policy,
                dry_run,
                &error_counter,
                quarantine_cap,
                converter_name,
                events,
            )
        }))
        .map_err(|_| ())
    };

    let outcomes: Vec<WorkerOut> = std::thread::scope(|scope| {
        let handles: Vec<_> = (1..n).map(|idx| scope.spawn(move || run_one(idx))).collect();
        let mut out = Vec::with_capacity(n as usize);
        out.push(run_one(0)); // worker 0 on this thread
        for h in handles {
            // The closure already catch_unwinds, so a scope join can itself only
            // panic if `run_one`'s own frame did — fold that to `Err(())` too.
            out.push(h.join().unwrap_or(Err(())));
        }
        out
    });

    let mut any_paused = false;
    let mut any_cap_exceeded = false;
    let mut first_err: Option<EngineError> = None;
    for o in outcomes {
        match o {
            Err(()) => {
                first_err.get_or_insert(EngineError::Catalog(
                    CatalogError::MigrationWorkerPanicked { plan_id },
                ));
            }
            Ok(Err(e)) => {
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
            Ok(Ok(PartitionDriveOutcome::Done)) => {}
            Ok(Ok(PartitionDriveOutcome::Paused)) | Ok(Ok(PartitionDriveOutcome::Cancelled)) => {
                any_paused = true;
            }
            Ok(Ok(PartitionDriveOutcome::CapExceeded)) => {
                any_cap_exceeded = true;
            }
        }
    }
    if let Some(e) = first_err {
        park_migration_failed_keep_cursors(storage, plan_id)?;
        return Err(e);
    }
    // Roll the DURABLE per-partition counts into the plan (authoritative
    // error_count), regardless of disposition — observability + the cutover gate.
    let (converted, errors, all_done) = sum_partition_counts(storage, plan_id, n, id_upper_bound)?;
    set_plan_counts(storage, plan_id, converted, errors)?;

    if any_cap_exceeded {
        // The cap tripwire fired — park Failed (hook stays armed, resumable for
        // triage). The cutover gate (unresolved c:Q: count) keeps it blocked until
        // the operator retries/clears or fixes the converter and resumes.
        park_migration_failed_keep_cursors(storage, plan_id)?;
        return Err(EngineError::MigrationQuarantineCapExceeded {
            plan_id,
            cap: quarantine_cap,
        });
    }
    if any_paused {
        return Ok(BackfillDisposition::Paused);
    }
    if all_done {
        Ok(BackfillDisposition::AllDone)
    } else {
        // Defensive: all workers reported Done yet a `c:S:` flag is unset — a
        // worker-contract violation. Park keeping cursors rather than cut over
        // a possibly-incomplete range; resume re-checks.
        park_migration_failed_keep_cursors(storage, plan_id)?;
        Err(EngineError::Catalog(
            CatalogError::MigrationPartitionGateInconsistent { plan_id },
        ))
    }
}

/// Roll the per-partition `c:S:` counts up into the plan record's observational
/// `objects_converted` + `error_count` (card 3b/2 + 4). Called once the backfill
/// stops; the plan record has no other concurrent `c:P:` writer at that point
/// (all workers joined, cutover not started).
fn set_plan_counts(
    storage: &LsmTree,
    plan_id: u64,
    objects_converted: u64,
    error_count: u64,
) -> EngineResult<()> {
    let mut txn = storage.begin_txn();
    let mut plan = match require_migration_plan(storage, &txn, plan_id) {
        Ok(p) => p,
        Err(e) => {
            storage.abort(&mut txn);
            return Err(e);
        }
    };
    plan.objects_converted = objects_converted;
    plan.error_count = error_count;
    let (key, value) = migration_plan_record(&plan);
    storage.put(&mut txn, &key, value)?;
    storage.commit(&mut txn)?;
    Ok(())
}

/// Finalize a DRY-RUN migration (card 4): delete the per-partition `c:S:`
/// cursors and mark the plan `DryRunCompleted` (settled + terminal, catalog kind
/// NOT flipped), in ONE commit. A dry-run never armed the double-write hook and
/// wrote no `o:`/`c:Q:`, so there is nothing else to clean and no hook to disarm
/// — this is storage-only (no `Database` needed). The plan record is KEPT so
/// `list_migrations` reports the preflight's `objects_converted`/`error_count`.
pub(crate) fn finalize_dry_run(storage: &LsmTree, plan_id: u64) -> EngineResult<()> {
    let mut txn = storage.begin_txn();
    let snap = txn.snapshot();
    let mut plan = match require_migration_plan(storage, &txn, plan_id) {
        Ok(p) => p,
        Err(e) => {
            storage.abort(&mut txn);
            return Err(e);
        }
    };
    // Delete every c:S:<plan> cursor (transient dry-run progress) in the same txn.
    let cursor_keys: Vec<Bytes> = storage
        .scan_prefix_at(snap, &KeyBuilder::catalog_partition_cursor_plan_prefix(plan_id))?
        .into_iter()
        .map(|(k, _)| k)
        .collect();
    if !cursor_keys.is_empty() {
        storage.delete_batch(&mut txn, &cursor_keys)?;
    }
    plan.status = MigrationStatus::DryRunCompleted;
    let (key, value) = migration_plan_record(&plan);
    storage.put(&mut txn, &key, value)?;
    storage.commit(&mut txn)?;
    Ok(())
}

/// Flip the catalog field kind to the plan's target and mark the plan
/// `Completed`, in ONE commit ordered `[field-entry flip FIRST, plan record
/// LAST]`. A torn tail thus drops only the plan-status advance (the flip
/// persists), so resume re-runs this idempotently. Idempotent: if the kind
/// is already the target (a prior finalize's plan record was torn off), it
/// skips the flip + history entry and just records `Completed`. Caller holds
/// `migration_lock.write()`; this takes `CATALOG_INIT_LOCK`. Returns the
/// plan's `objects_converted`.
pub(crate) fn finalize_migration_cutover(storage: &LsmTree, plan_id: u64) -> EngineResult<u64> {
    let _guard = CATALOG_INIT_LOCK.lock();
    let mut txn = storage.begin_txn();
    let snap = Arc::clone(txn.snapshot());

    let result = (|| -> EngineResult<u64> {
        let mut plan = require_migration_plan(storage, &txn, plan_id)?;
        let fv_raw = storage
            .get(&txn, &KeyBuilder::catalog_format())?
            .ok_or_else(|| {
                EngineError::Catalog(CatalogError::MissingRequiredKey {
                    key_debug: "c:F:".into(),
                })
            })?;
        let format_before = decode_format_version("c:F:", &fv_raw)?;
        let cat = load_existing(storage, &snap, format_before)?;
        let qual = format!("{}.{}", plan.type_name, plan.field_name);

        let mut puts: Vec<(Bytes, Bytes)> = Vec::new();

        // Idempotent flip — only if the catalog isn't already at the target
        // (a torn prior finalize, or auto-resume re-running the cutover).
        if let Some(field_entry) = cat.field_entries.get(&qual)
            && field_entry.kind != plan.target_kind
        {
            let now_ms = now_unix_millis();
            let from_kind = field_entry.kind;
            let mut new_entry = field_entry.clone();
            new_entry.kind = plan.target_kind;
            new_entry.type_change_history.insert(
                0,
                TypeChangeRecord {
                    from_kind,
                    to_kind: plan.target_kind,
                    wall_time_unix_ms: now_ms,
                },
            );
            new_entry.last_type_change_at_ms = Some(now_ms);
            // Field-entry flip FIRST in the batch.
            puts.push((
                KeyBuilder::catalog_field(&plan.type_name, &plan.field_name),
                encode_id_entry(&new_entry),
            ));
            // Leave c:D: stale — the next open recomputes the digest (kind
            // contributes), reconcile finds no drift, refreshes it.
        }

        // Bump the catalog format FLOOR to V4 — a completed field-type change
        // implies V4. INDEPENDENT of the flip guard above: if a torn prior
        // finalize persisted the flip but dropped this bump (and the plan
        // record), the idempotent re-run skips the flip yet must STILL restore
        // the floor, or the version-gate at open is permanently lost. Never
        // downgrades a V5+ catalog (`max(current, V4)`).
        if format_before < CATALOG_FORMAT_V4 {
            puts.push((
                KeyBuilder::catalog_format(),
                encode_format_version(CATALOG_FORMAT_V4),
            ));
        }

        plan.status = MigrationStatus::Completed;
        // Plan record LAST.
        puts.push((
            KeyBuilder::catalog_migration_plan(plan_id),
            encode_migration_plan(&plan),
        ));
        storage.put_batch(&mut txn, &puts)?;
        Ok(plan.objects_converted)
    })();

    match result {
        Ok(n) => {
            // Released first: committing may compact, which would keep
            // whatever a snapshot still held can see.
            drop(snap);
            storage.commit(&mut txn)?;
            Ok(n)
        }
        Err(e) => {
            storage.abort(&mut txn);
            Err(e)
        }
    }
}
