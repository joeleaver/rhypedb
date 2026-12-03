//! Cancelling a migration: `cancel_migration` and the locked rollback pass
//! that strips the shadow siblings back off the objects.

use std::sync::atomic::Ordering;

use rhypedb_storage::key::KeyBuilder;

use crate::error::{EngineError, EngineResult};
use crate::object::{Value, deserialize_fields, serialize_fields};

use super::DatabaseCore;
use super::migration_types::MigrationEvent;
use super::version_stamps::PendingBumps;

impl DatabaseCore {
    /// TERMINAL cancel of a field-type migration (card 5). Rolls the plan back:
    /// stops any running workers, strips every partial `<field>__shadow` sibling
    /// back off the `o:` blobs (the source field is untouched in the Converting
    /// phase, so this restores the pre-migration shape losslessly), settles the
    /// plan `Cancelled`, and disarms the double-write hook.
    ///
    /// Refused once cutover has begun (`MigrationCannotCancelInCutover`) — the
    /// point of no return, since some source values have already been promoted to
    /// the converted value. Idempotent on an already-`Cancelled` plan; refused on
    /// a settled `Completed`/`DryRunCompleted` plan (`MigrationCannotCancelSettled`).
    ///
    /// Async-initiated when a driver is active: the durable `RollingBack` marker +
    /// the CANCEL control byte are set and the call returns; the winding-down
    /// driver runs the rollback (await via `wait_for_migration` / poll status).
    /// With no active driver (paused / crashed / `Failed` / never started) the
    /// rollback runs INLINE before returning.
    pub fn cancel_migration(&self, plan_id: u64) -> EngineResult<()> {
        // Decide + durably mark intent UNDER `migration_lock.write()` so this can
        // never race `run_cutover_locked` (which flips a plan to CuttingOver under
        // the SAME lock): the loser observes the winner's durable phase and never
        // acts on a half-decided plan.
        let inline = {
            let _guard = self.migration_lock.write();
            let plan = {
                let txn = self.storage.begin_txn();
                crate::catalog::load_migration_plan(&self.storage, &txn, plan_id)?
            };
            match plan.status {
                crate::catalog::MigrationStatus::Cancelled => return Ok(()), // idempotent
                crate::catalog::MigrationStatus::Completed
                | crate::catalog::MigrationStatus::DryRunCompleted => {
                    return Err(EngineError::MigrationCannotCancelSettled { plan_id });
                }
                _ => {}
            }
            if plan.phase == crate::catalog::MigrationPhase::CuttingOver {
                return Err(EngineError::MigrationCannotCancelInCutover { plan_id });
            }
            let type_id = *self.type_ids.get(&plan.type_name).ok_or_else(|| {
                EngineError::TypeNotFound(plan.type_name.clone())
            })?;
            // Durably mark RollingBack BEFORE signalling CANCEL: a winding-down
            // driver that observes the (later) CANCEL store then re-loads the plan
            // is guaranteed to see this committed phase (commit happens-before the
            // SeqCst store; the worker's CANCEL read happens-after it).
            crate::catalog::set_plan_phase_rolling_back(&self.storage, plan_id)?;
            match self.migration_drivers.lock().get(&plan_id) {
                Some(d) => {
                    d.control
                        .store(crate::catalog::migration_control::CANCEL, Ordering::SeqCst);
                    None // an active driver completes the rollback on winddown
                }
                None => Some(type_id), // no driver → we roll back inline below
            }
        };
        if let Some(type_id) = inline {
            // No active driver: drive the rollback inline (routes RollingBack →
            // run_cancel_rollback). `drive_migration_to_completion` registers an
            // inline driver (gated against a concurrent driver) + takes the write
            // lock inside the terminal pass, so the lock released above is re-taken
            // there — no self-deadlock.
            self.drive_migration_to_completion(plan_id, type_id, None)?;
        }
        Ok(())
    }

    /// Terminal-cancel rollback pass (card 5) — the INVERSE of
    /// `run_cutover_locked`. Strips every `<field>__shadow`/`<field>__shadow_cv`
    /// sibling back off the `o:` blobs (the source field is never mutated in the
    /// Converting phase, so this restores the pre-migration shape losslessly),
    /// reconciling covers/indexes via the shared
    /// `rewrite_object_and_maintain_covers` (the gen-bump invalidates any cover
    /// embedding the row so it re-fetches the now-shadow-free blob after the hook
    /// disarms). Then settles the plan `Cancelled` and disarms the hook.
    ///
    /// `_locked`: the caller (`run_terminal_pass`) HOLDS `migration_lock.write()`
    /// for the whole pass + loaded `plan` under it. Same crash-safe per-chunk
    /// order as cutover: `[cover-maint, stripped o: blob, plan(cutover_cursor)
    /// LAST]` — a torn tail drops only the cursor advance and resume re-strips the
    /// chunk idempotently (a row already shadow-free is skipped). Reuses
    /// `cutover_cursor` as the rollback cursor.
    ///
    /// Why the hook stays armed until the end: while armed,
    /// `migration_in_flight()` is true, so every cover builder strips shadows — no
    /// cover can bake one in. Disarming runs LAST (after every `o:` is
    /// shadow-free), so there is never a window where a shadow is on disk with the
    /// hook gone (the leak the deferral warned about).
    pub(super) fn run_cancel_rollback_locked(
        &self,
        mut plan: crate::catalog::MigrationPlan,
        type_id: u64,
    ) -> EngineResult<()> {
        const WRITE_CONFLICT_RETRIES: u32 = 8;
        let plan_id = plan.plan_id;
        let type_name = plan.type_name.clone();
        let field_name = plan.field_name.clone();
        let shadow_name = format!("{field_name}__shadow");
        let shadow_cv_name = format!("{field_name}__shadow_cv");

        // Establish the durable RollingBack marker if a direct call reached here
        // without `cancel_migration` having set it (idempotent otherwise).
        if plan.phase != crate::catalog::MigrationPhase::RollingBack {
            crate::catalog::set_plan_phase_rolling_back(&self.storage, plan_id)?;
            plan.phase = crate::catalog::MigrationPhase::RollingBack;
            plan.cutover_cursor = 0;
        }
        self.migration_events
            .publish(MigrationEvent::RollbackStarted { plan_id });

        let chunk_size = if plan.chunk_size == 0 {
            crate::catalog::DEFAULT_MIGRATION_CHUNK_SIZE
        } else {
            plan.chunk_size
        } as usize;
        let object_prefix = KeyBuilder::object_prefix(type_id);
        let mut cursor = plan.cutover_cursor;

        loop {
            let start = if cursor == 0 {
                object_prefix.clone()
            } else {
                match cursor.checked_add(1) {
                    Some(next) => KeyBuilder::object(type_id, next),
                    None => break,
                }
            };

            let mut attempts = 0u32;
            let committed: Option<(crate::catalog::MigrationPlan, bool)> = loop {
                let mut txn = self.storage.begin_txn();
                let snap = txn.snapshot();
                let chunk = self.storage.scan_chunk_raw(snap, &object_prefix, &start, chunk_size)?;
                let Some(high_water) = chunk.high_water.clone() else {
                    self.storage.abort(&mut txn);
                    break None;
                };
                let more = chunk.more;
                let next_cursor =
                    u64::from_be_bytes(high_water[high_water.len() - 8..].try_into().unwrap());

                let mut bumped = PendingBumps::new(self, type_id);
                for (key, blob) in &chunk.live {
                    let object_id =
                        u64::from_be_bytes(key[key.len() - 8..].try_into().unwrap());
                    let mut fields = deserialize_fields(blob);
                    // Skip a row with no shadow: either already rolled back, or it
                    // never carried one (the converter never reached it, or a Null
                    // source). The source field is left exactly as-is.
                    if !fields.contains_key(&shadow_name)
                        && !fields.contains_key(&shadow_cv_name)
                    {
                        continue;
                    }
                    // Snapshot indexed-field values BEFORE stripping (the migrating
                    // field is non-indexed, so the indexed siblings are unchanged —
                    // this drives the covering re-put / gen-bump).
                    let old_indexed_snapshot: Vec<Option<Value>> =
                        if let Some(idx_fields) = self.indexed_fields.get(&type_name) {
                            idx_fields
                                .iter()
                                .map(|ifd| fields.get(&ifd.name).cloned())
                                .collect()
                        } else {
                            Vec::new()
                        };
                    // Strip both shadow siblings; KEEP the source field.
                    fields.remove(&shadow_name);
                    fields.remove(&shadow_cv_name);
                    let serialized = serialize_fields(&fields);
                    // Cover/index maintenance FIRST, stripped o: blob LAST (the
                    // write that flips this row's "already stripped?" decision).
                    let generation = self.rewrite_object_and_maintain_covers(
                        &mut txn,
                        &type_name,
                        type_id,
                        object_id,
                        &fields,
                        &serialized,
                        &old_indexed_snapshot,
                        true,
                    )?;
                    bumped.push((object_id, generation));
                    self.storage.put(&mut txn, key, serialized.clone())?;
                }

                let mut plan_after = plan.clone();
                plan_after.cutover_cursor = next_cursor;
                let (k, v) = crate::catalog::migration_plan_record(&plan_after);
                self.storage.put(&mut txn, &k, v)?;
                match self.storage.commit(&mut txn) {
                    Ok(_) => {
                        bumped.committed();
                        break Some((plan_after, more));
                    }
                    Err(rhypedb_storage::Error::WriteConflict)
                        if attempts < WRITE_CONFLICT_RETRIES =>
                    {
                        self.storage.abort(&mut txn);
                        bumped.roll_back();
                        attempts += 1;
                        continue;
                    }
                    Err(e) => {
                        self.storage.abort(&mut txn);
                        bumped.roll_back();
                        return Err(match e {
                            rhypedb_storage::Error::WriteConflict => EngineError::WriteConflict,
                            other => EngineError::Storage(other),
                        });
                    }
                }
            };

            match committed {
                None => break,
                Some((plan_after, more)) => {
                    plan = plan_after;
                    cursor = plan.cutover_cursor;
                    if !more {
                        break;
                    }
                }
            }
        }

        // Settle Cancelled (delete c:S:/c:Q:, NO kind flip), then disarm the hook.
        // Already holding migration_lock.write(); the strip above completed first,
        // so once Cancelled is durable no shadow remains on disk.
        crate::catalog::finalize_migration_cancelled(&self.storage, plan_id)?;
        self.disarm_field_hook(type_id, plan_id);
        self.migration_events
            .publish(MigrationEvent::StatusChanged {
                plan_id,
                status: crate::catalog::MigrationStatus::Cancelled,
            });
        Ok(())
    }
}
