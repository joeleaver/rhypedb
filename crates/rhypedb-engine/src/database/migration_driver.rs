//! Running a migration's backfill: the background driver thread and the inline
//! driver, waiting for and pausing a migration, driving it to completion, and
//! routing the terminal pass to cutover or cancel.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use rhypedb_storage::lsm::LsmTree;

use crate::error::{CatalogError, EngineError, EngineResult};

use super::DatabaseCore;
use super::migration_types::{MigrationDriver, MigrationEvent, MigrationEventHub, MigrationSignal};

impl DatabaseCore {
    /// Register + spawn the detached async migration driver for `plan_id` (card
    /// 3/5), inserting the entry WITH its join handle atomically under the
    /// registry lock. The driver does NOT remove its own entry on exit — it
    /// `mark_done`s and returns, leaving the still-joinable handle for
    /// `wait_for_migration` / `Database::drop` to join (this is what makes a
    /// `wait; drop; reopen` race-free, AND ensures `Database::drop` always joins
    /// a live driver). Returns `MigrationAlreadyRunning` if an active driver
    /// already owns the plan, or a spawn IO error. Holding the registry lock
    /// across the spawn is deadlock-free: `migration_driver_main` never takes the
    /// registry lock (Design C — it never deregisters itself).
    pub(super) fn spawn_migration_driver(
        &self,
        plan_id: u64,
        type_id: u64,
        converter: crate::catalog::RegisteredConverter,
    ) -> EngineResult<()> {
        use std::sync::atomic::AtomicU8;
        // A driver is a thread; an in-memory database starts none.
        if self.storage.is_in_memory() {
            return Err(EngineError::Storage(rhypedb_storage::Error::Io(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                "field-type migrations need a database on disk",
            ))));
        }
        let weak = self.self_weak.lock().clone();
        let storage = Arc::clone(&self.storage);
        let events = Arc::clone(&self.migration_events);
        let mut reg = self.migration_drivers.lock();
        Self::gate_locked(&mut reg, plan_id)?;
        let control = Arc::new(AtomicU8::new(crate::catalog::migration_control::RUN));
        let signal = Arc::new(MigrationSignal::new());
        let handle = std::thread::Builder::new()
            .name("rhypedb-migration-driver".into())
            .spawn({
                let control = Arc::clone(&control);
                let signal = Arc::clone(&signal);
                move || {
                    migration_driver_main(
                        weak, storage, converter, control, signal, plan_id, type_id, events,
                    )
                }
            })
            .map_err(|e| EngineError::Storage(rhypedb_storage::Error::Io(e)))?;
        reg.insert(
            plan_id,
            MigrationDriver {
                control,
                signal,
                handle: Some(handle),
            },
        );
        Ok(())
    }

    /// Register an INLINE migration drive (resume / auto-resume) for `plan_id`
    /// (card 3/5). Same gate as the async spawn, but `handle` stays `None` (the
    /// drive runs on the calling thread). Returns the shared `(control, signal)`
    /// so the caller can thread the control into the workers and an
    /// `InlineDriveGuard` can signal/deregister on exit.
    pub(super) fn register_inline_driver(
        &self,
        plan_id: u64,
    ) -> EngineResult<(Arc<std::sync::atomic::AtomicU8>, Arc<MigrationSignal>)> {
        use std::sync::atomic::AtomicU8;
        let mut reg = self.migration_drivers.lock();
        Self::gate_locked(&mut reg, plan_id)?;
        let control = Arc::new(AtomicU8::new(crate::catalog::migration_control::RUN));
        let signal = Arc::new(MigrationSignal::new());
        reg.insert(
            plan_id,
            MigrationDriver {
                control: Arc::clone(&control),
                signal: Arc::clone(&signal),
                handle: None,
            },
        );
        Ok((control, signal))
    }

    /// Block until the migration driver for `plan_id` finishes — the async
    /// create driver reaches a terminal disposition (Completed/Failed) or stops
    /// (Paused), or an inline resume drive returns — then JOIN its thread so it
    /// has fully exited (released its storage `Arc`) before returning, making a
    /// following `drop(db)` + reopen race-free. Returns the async driver's
    /// terminal error to the FIRST waiter (later waiters / the durable plan
    /// status are the multi-waiter source of truth). Returns immediately if no
    /// driver is registered (already reaped, or never started). Card 3/5: tests +
    /// operators use this to bridge the now-ASYNC create contract.
    pub fn wait_for_migration(&self, plan_id: u64) -> EngineResult<()> {
        // Take the handle + signal under the registry lock. Taking the handle
        // means only the first waiter joins; a later waiter still blocks on the
        // signal but finds `handle == None`.
        let (handle, signal) = {
            let mut reg = self.migration_drivers.lock();
            match reg.get_mut(&plan_id) {
                Some(d) => (d.handle.take(), Arc::clone(&d.signal)),
                None => return Ok(()), // no driver → already finished / never ran
            }
        };
        let err = signal.wait_take_error();
        if let Some(h) = handle
            && h.thread().id() != std::thread::current().id()
        {
            let _ = h.join(); // the driver `mark_done`s then returns immediately
        }
        // Reap: a finished async entry is not self-removed, so drop it now that we
        // have joined (idempotent if the gate / Drop got there first).
        self.migration_drivers.lock().remove(&plan_id);
        match err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    /// Request a PAUSE of the in-flight driver for `plan_id` (card 3/5). Its
    /// partition workers stop at the next chunk boundary (AC6: within one chunk),
    /// leaving the plan resumable (Running/Converting). No-op success if no
    /// driver is registered. Resume via `resume_field_type_migration`.
    pub fn pause_migration(&self, plan_id: u64) -> EngineResult<()> {
        if let Some(d) = self.migration_drivers.lock().get(&plan_id) {
            d.control.store(
                crate::catalog::migration_control::PAUSE,
                Ordering::SeqCst,
            );
        }
        Ok(())
    }

    /// Drive a plan from its current phase to completion (shadow-field card 2).
    ///
    /// Phase `Converting`: backfill every `<field>__shadow` sibling WITHOUT
    /// holding `migration_lock` so writers to OTHER types proceed during the
    /// (potentially long) scan. Then transition to the cutover. Phase
    /// `CuttingOver` (a resumed plan): the converter is NOT re-run — only the
    /// rename pass resumes.
    ///
    /// The cutover (`run_cutover`) promotes the shadows to the source field,
    /// reconciles every cover/index, flips the catalog kind, and disarms the
    /// double-write hook — holding `migration_lock.write()` for the whole pass.
    /// On a converter / data / shadow error the plan is left `Failed` (the hook
    /// stays armed, so writes to the migrating field keep failing closed until
    /// it is resolved + resumed); the hook is disarmed only on a clean `Completed`.
    pub(super) fn drive_migration_to_completion(
        &self,
        plan_id: u64,
        type_id: u64,
        converter: Option<&crate::catalog::RegisteredConverter>,
    ) -> EngineResult<()> {
        let plan = {
            let txn = self.storage.begin_txn();
            crate::catalog::load_migration_plan(&self.storage, &txn, plan_id)?
        };
        // Card 5: a plan already flipped to RollingBack (an operator cancel, or a
        // crashed/auto-resumed rollback) skips the backfill entirely — the
        // terminal pass strips its shadows. No converter required (rollback never
        // converts).
        if plan.phase == crate::catalog::MigrationPhase::RollingBack {
            return self.run_terminal_pass(plan_id, type_id);
        }
        // The converter is needed ONLY to backfill shadows in the Converting
        // phase. A plan resumed in the CuttingOver phase (a crash mid-cutover)
        // is a pure rename pass — don't demand a converter the operator has no
        // reason to re-register.
        if plan.phase == crate::catalog::MigrationPhase::Converting {
            let converter = converter.ok_or_else(|| EngineError::ConverterNotRegistered {
                name: plan.converter_name.clone(),
                version: plan.converter_version,
            })?;
            match plan.parallel_degree {
                Some(n) => {
                    // Card 3: parallel backfill INLINE (on this thread — resume /
                    // auto-resume are synchronous). Register a control so a
                    // concurrent pause/cancel/wait works during the drive AND to
                    // gate a second driver on this plan. The `InlineDriveGuard`
                    // signals done + deregisters on EVERY exit path (incl. `?` and
                    // the cutover below). Boundaries recompute from the PINNED
                    // `(n, id_upper_bound)` so they match the persisted `c:S:`
                    // cursors exactly.
                    let (control, signal) = self.register_inline_driver(plan_id)?;
                    let _guard = InlineDriveGuard {
                        db: self,
                        plan_id,
                        signal,
                    };
                    // Capture the disposition WITHOUT `?` — a cancel that landed
                    // mid-backfill must roll back even if a worker errored first.
                    let disp_result = crate::catalog::run_parallel_backfill(
                        &self.storage,
                        plan_id,
                        type_id,
                        n.max(1),
                        plan.id_upper_bound,
                        &plan.type_name,
                        &plan.field_name,
                        plan.src_kind,
                        plan.target_kind,
                        plan.converter_version,
                        plan.chunk_size,
                        converter,
                        &control,
                        plan.error_policy,
                        plan.dry_run,
                        plan.quarantine_cap,
                        &plan.converter_name,
                        Some(&self.migration_events),
                    );
                    // B8 (card 5): re-load AFTER the backfill returns, BEFORE
                    // propagating any error. A `cancel_migration` that landed while
                    // the workers were stopping (or that raced the AllDone→cutover
                    // handoff, or that beat a Stop-policy worker error that parked
                    // the plan Failed) has durably flipped the plan to RollingBack
                    // under `migration_lock.write()`. Routing through the terminal
                    // pass means the cancel is never lost — the rollback completes
                    // and supersedes a backfill error (the partial state is being
                    // discarded anyway); cutover never runs on a cancelled plan.
                    let post = {
                        let txn = self.storage.begin_txn();
                        crate::catalog::load_migration_plan(&self.storage, &txn, plan_id)?
                    };
                    if post.phase == crate::catalog::MigrationPhase::RollingBack {
                        return self.run_terminal_pass(plan_id, type_id);
                    }
                    // No cancel → surface a genuine backfill error (already parked
                    // Failed) now.
                    let disp = disp_result?;
                    if matches!(disp, crate::catalog::BackfillDisposition::Paused) {
                        return Ok(()); // genuine pause — plan left resumable
                    }
                    // AllDone. A dry-run cleans up + marks DryRunCompleted (no
                    // cutover); a real plan cuts over (still under `_guard`, so a
                    // waiter wakes only after cutover finishes/fails).
                    if plan.dry_run {
                        crate::catalog::finalize_dry_run(&self.storage, plan_id)?;
                        self.migration_events.publish(MigrationEvent::StatusChanged {
                            plan_id,
                            status: crate::catalog::MigrationStatus::DryRunCompleted,
                        });
                        return Ok(());
                    }
                    return self.run_terminal_pass(plan_id, type_id);
                }
                None => {
                    // Legacy card-1/2 single-worker plan (no partitions): the
                    // pre-3b/2 path, only reached by resuming an old plan.
                    crate::catalog::run_migration_chunks(&self.storage, plan_id, converter)?;
                }
            }
        }
        self.run_terminal_pass(plan_id, type_id)
    }

    /// Run the terminal pass for a plan whose backfill is done (card 5). Takes
    /// `migration_lock.write()` ONCE, loads the plan UNDER the lock, and routes
    /// by phase: `RollingBack` → `run_cancel_rollback_locked` (strip shadows),
    /// else → `run_cutover_locked` (promote shadows). Routing under the single
    /// write-lock acquisition is what makes cutover-vs-cancel race-free:
    /// `cancel_migration` flips the plan to `RollingBack` under the SAME lock, so
    /// the loser of that lock observes the winner's durable decision and never
    /// runs the wrong pass on a half-decided plan.
    pub(super) fn run_terminal_pass(&self, plan_id: u64, type_id: u64) -> EngineResult<()> {
        let _guard = self.migration_lock.write();
        let plan = {
            let txn = self.storage.begin_txn();
            crate::catalog::load_migration_plan(&self.storage, &txn, plan_id)?
        };
        if plan.phase == crate::catalog::MigrationPhase::RollingBack {
            self.run_cancel_rollback_locked(plan, type_id)
        } else {
            self.run_cutover_locked(plan, type_id)
        }
    }
}

/// RAII cleanup for an INLINE migration drive (resume / auto-resume, card 3/5).
/// On drop — EVERY exit path of `drive_migration_to_completion`'s parallel
/// branch, including `?` propagation and a panic unwind — it wakes any
/// `wait_for_migration` waiter and removes the registry entry. (The async create
/// driver does this manually in `migration_driver_main`, since it holds only a
/// `Weak<DatabaseCore>`.) The inline drive runs under the operator's `Arc<Database>`,
/// so `Database::drop` cannot run until the drive returns and the guard fires —
/// no race against the registry drain.
struct InlineDriveGuard<'a> {
    db: &'a DatabaseCore,
    plan_id: u64,
    signal: Arc<MigrationSignal>,
}

impl Drop for InlineDriveGuard<'_> {
    fn drop(&mut self) {
        // Inline drive surfaces its error through the normal return path, so the
        // signal carries no error here — just mark finished + wake waiters, then
        // remove the entry. Both run on the calling thread, so there is no
        // separate thread to join.
        self.signal.mark_done(None);
        self.db.migration_drivers.lock().remove(&self.plan_id);
    }
}

/// Detached ASYNC migration driver entrypoint (shadow-field card 3/5). Owns the
/// `N` partition workers for one plan's Converting phase, then the
/// single-threaded cutover. Holds a `Weak<DatabaseCore>` (+ a storage `Arc`) — it
/// upgrades to a strong `Arc<Database>` ONLY transiently for the cutover, so it
/// never extends the database's lifetime: if external `Arc`s drop mid-backfill,
/// `Database::drop` stores PAUSE + joins this thread, the cutover upgrade returns
/// `None`, and the plan is left resumable for the next open's auto-resume.
///
/// Does NOT touch the registry (it never removes its own entry) — it just
/// `mark_done`s the signal and returns, leaving the still-joinable handle for
/// `wait_for_migration` / `Database::drop` to join. The whole drive runs under a
/// `catch_unwind` so a worker/cutover panic can't skip the `mark_done`
/// (parking_lot locks don't poison, so an unwound `run_cutover` releases
/// `migration_lock` cleanly).
#[allow(clippy::too_many_arguments)]
fn migration_driver_main(
    weak: std::sync::Weak<DatabaseCore>,
    storage: Arc<LsmTree>,
    converter: crate::catalog::RegisteredConverter,
    control: Arc<std::sync::atomic::AtomicU8>,
    signal: Arc<MigrationSignal>,
    plan_id: u64,
    type_id: u64,
    events: Arc<MigrationEventHub>,
) {
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        drive_async_migration(&weak, &storage, &converter, &control, plan_id, type_id, &events)
    }));
    // `Ok(Err(e))` = a parked Failed terminal (surfaced to the first waiter);
    // `Ok(Ok(()))` = completed or paused (both clean); `Err(_)` = a caught panic
    // (the durable plan status is the source of truth — no EngineError to carry).
    let error = match result {
        Ok(Err(e)) => Some(e),
        _ => None,
    };
    // Card 5: surface a terminal driver error on the event stream (unless the
    // plan itself could not be read, it was already parked Failed by
    // run_parallel_backfill / run_cutover).
    if let Some(e) = &error {
        events.publish(MigrationEvent::Failed {
            plan_id,
            message: e.to_string(),
        });
    }
    signal.mark_done(error);
}

/// The plan, or `None` if there is none (any more). A plan that could not be
/// read is an error: it is still there, with a migration to finish.
pub(super) fn plan_if_present(
    read: EngineResult<crate::catalog::MigrationPlan>,
) -> EngineResult<Option<crate::catalog::MigrationPlan>> {
    match read {
        Ok(plan) => Ok(Some(plan)),
        Err(EngineError::Catalog(CatalogError::MissingRequiredKey { .. })) => Ok(None),
        Err(e) => Err(e),
    }
}

/// The async driver's drive body: backfill (Converting) then cutover. Storage-
/// only for the backfill (never needs the `Database`); upgrades the `Weak` just
/// for the cutover. A plan that can't be read is an error too, and stays as it is for
/// the next open. Otherwise returns the terminal error (which `run_parallel_backfill` /
/// `run_cutover` have ALREADY parked the plan `Failed` for) so the driver can
/// surface it to a `wait_for_migration` waiter; a clean completion, a pause, or
/// a dropped-DB upgrade-`None` all return `Ok(())` (the plan is left for the next
/// open in the drop case).
pub(super) fn drive_async_migration(
    weak: &std::sync::Weak<DatabaseCore>,
    storage: &LsmTree,
    converter: &crate::catalog::RegisteredConverter,
    control: &std::sync::atomic::AtomicU8,
    plan_id: u64,
    type_id: u64,
    events: &MigrationEventHub,
) -> EngineResult<()> {
    let plan = {
        let txn = storage.begin_txn();
        match plan_if_present(crate::catalog::load_migration_plan(storage, &txn, plan_id))? {
            Some(p) => p,
            None => return Ok(()), // plan vanished — nothing to drive
        }
    };
    let mut disp_paused = false;
    let mut backfill_err: Option<EngineError> = None;
    if plan.phase == crate::catalog::MigrationPhase::Converting {
        let n = plan.parallel_degree.unwrap_or(1).max(1);
        // Capture the result WITHOUT `?` — a cancel that landed mid-backfill must
        // roll back even if a worker errored first (Stop policy / I/O).
        match crate::catalog::run_parallel_backfill(
            storage,
            plan_id,
            type_id,
            n,
            plan.id_upper_bound,
            &plan.type_name,
            &plan.field_name,
            plan.src_kind,
            plan.target_kind,
            plan.converter_version,
            plan.chunk_size,
            converter,
            control,
            plan.error_policy,
            plan.dry_run,
            plan.quarantine_cap,
            &plan.converter_name,
            Some(events),
        ) {
            Ok(crate::catalog::BackfillDisposition::AllDone) => {}
            Ok(crate::catalog::BackfillDisposition::Paused) => disp_paused = true,
            Err(e) => backfill_err = Some(e),
        }
    }
    // B8 (card 5): re-load AFTER the backfill, BEFORE propagating any error. A
    // `cancel_migration` that landed while the workers were stopping (or that
    // raced the AllDone→cutover handoff, or that beat a Stop-policy worker error
    // that parked the plan Failed) has durably flipped the plan to RollingBack.
    // The rollback completes and supersedes a backfill error (the partial state
    // is being discarded anyway); cutover never runs on a cancelled plan.
    let post = {
        let txn = storage.begin_txn();
        match plan_if_present(crate::catalog::load_migration_plan(storage, &txn, plan_id))? {
            Some(p) => p,
            None => return Ok(()),
        }
    };
    if post.phase == crate::catalog::MigrationPhase::RollingBack {
        // Needs the `Database` (cover/index maintenance). If it is dropping, the
        // next open's auto-resume finishes the rollback.
        if let Some(db) = weak.upgrade() {
            db.run_terminal_pass(plan_id, type_id)?;
        }
        return Ok(());
    }
    // No cancel → surface a genuine backfill error (already parked Failed) now.
    if let Some(e) = backfill_err {
        return Err(e);
    }
    if disp_paused {
        return Ok(()); // genuine pause — resumable
    }
    // A dry-run preflight cleans up + marks DryRunCompleted (storage-only — no
    // hook was armed, no cutover).
    if plan.dry_run {
        crate::catalog::finalize_dry_run(storage, plan_id)?;
        events.publish(MigrationEvent::StatusChanged {
            plan_id,
            status: crate::catalog::MigrationStatus::DryRunCompleted,
        });
        return Ok(());
    }
    // Single-threaded cutover — skip if the DB is dropping (the next open's
    // auto-resume finishes it).
    if let Some(db) = weak.upgrade() {
        db.run_terminal_pass(plan_id, type_id)?;
    }
    Ok(())
}

/// Build the serialized FieldMap that gets stored as the reverse-edge entry's
/// value. The map contains:
///   * the source object's explicit fields (deserialized from its blob), and
///   * `field_name → Value::U64(target_id)` for the link being written, and
///   * one entry per OTHER forward 1:1 field on the source type whose target
///     can be found in the current edge index — discovered via a per-field
///     prefix scan inside the same transaction.
///
/// The cost is a few extra (cheap) edge prefix scans per link() call. The
/// payoff is that an inverse traversal can now satisfy a subsequent
/// forward-1:1 hop without scanning the forward edge index at all.
/// Build a rev_edge covering value from in-memory state — used by the
/// inline-relations create path where every forward 1:1 target's data is
/// already on hand from the txn's existence checks. Mirrors what
/// `build_covering_rev_value` does at link() time, but skips the
/// `scan_prefix` for "other forward 1:1 targets" because the in-memory
/// `links` slice already enumerates the full peer set.
///
/// `this_idx` is the offset of THIS rev_edge's link in `links`; everything
/// else in the slice that's `is_1to1_forward` becomes a covered peer.
/// Returns `Bytes::new()` if there are no other 1:1 peers (matches the
/// existing convention so the SST doesn't carry empty cover blobs).
/// True when a field-type migration is in flight (the `<field>__shadow`
/// double-write is active). Gates the shadow-strip in the cover builders so a
/// non-migrating database pays one atomic load and no scan.
pub(super) fn migration_in_flight(db: &DatabaseCore) -> bool {
    // Acquire pairs with the SeqCst store in `arm_field_hook`/`disarm_field_hook`
    // so a cover builder running under `migration_lock.read()` (the background
    // cover-refresh worker is NOT serialized against a disarm that happens
    // outside the write-lock) can never observe a half-published count.
    db.migrating_field_count
        .load(std::sync::atomic::Ordering::Acquire)
        > 0
}
