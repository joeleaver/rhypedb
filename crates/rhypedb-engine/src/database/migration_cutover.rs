//! Cutting a finished migration over: `cutover_migration` and the locked
//! cutover pass that promotes each shadow sibling to its source field,
//! reconciles covers and indexes, and flips the field's catalog kind.

use rhypedb_storage::key::KeyBuilder;

use crate::error::{EngineError, EngineResult};
use crate::object::{Value, deserialize_fields, serialize_fields};

use super::DatabaseCore;
use super::migration_types::MigrationEvent;
use super::version_stamps::PendingBumps;

impl DatabaseCore {
    /// Explicitly run a plan's cutover (card 5 — the `/admin/migrations/:id/cutover`
    /// surface). For an AllDone-but-parked plan (e.g. after clearing a quarantine
    /// block); the normal flow cuts over automatically at the end of the backfill.
    /// Refuses a cancelled / rolling-back plan with `MigrationCancelledCannotCutover`.
    pub fn cutover_migration(&self, plan_id: u64) -> EngineResult<()> {
        let _guard = self.migration_lock.write();
        let plan = {
            let txn = self.storage.begin_txn();
            crate::catalog::load_migration_plan(&self.storage, &txn, plan_id)?
        };
        if plan.status == crate::catalog::MigrationStatus::Cancelled
            || plan.phase == crate::catalog::MigrationPhase::RollingBack
        {
            return Err(EngineError::MigrationCancelledCannotCutover { plan_id });
        }
        let type_id = *self
            .type_ids
            .get(&plan.type_name)
            .ok_or_else(|| EngineError::TypeNotFound(plan.type_name.clone()))?;
        self.guard_resume_schema(&plan)?;
        self.run_cutover_locked(plan, type_id)
    }

    /// Cutover pass (shadow-field card 2): promote every `<field>__shadow`
    /// sibling to the source field, reconcile ALL covers/indexes via the shared
    /// `rewrite_object_and_maintain_covers`, then flip the catalog kind and
    /// disarm the double-write hook.
    ///
    /// `_locked`: the caller (`run_terminal_pass` / `cutover_migration`) HOLDS
    /// `migration_lock.write()` for the WHOLE pass and has loaded `plan` under
    /// it. The write-lock spans every commit, so once it is acquired no in-flight
    /// writer (card-2 inc 2d) AND no background cover-refresh pass (which also
    /// takes `migration_lock.read()`) can add a shadow or stamp a stale `cover_v`
    /// racing a rename, and a reader (which needs no lock) sees each row
    /// transition source→target atomically (each row's rename is one commit).
    /// Reads stay available throughout — only writes are drained.
    ///
    /// Per-chunk commit order mirrors the backfill worker: `[promoted o: blob,
    /// i:/r:/g: cover maintenance, plan record (cutover_cursor) LAST]`, so a
    /// torn tail drops only the cursor advance and resume re-does the chunk
    /// idempotently (a row already promoted — source at target kind, no shadow —
    /// is skipped). The bounded `WriteConflict` retry is belt-and-suspenders for
    /// any same-keyspace racer; the generation over-bump on a retry is harmless
    /// (monotonic staleness counter).
    pub(super) fn run_cutover_locked(
        &self,
        mut plan: crate::catalog::MigrationPlan,
        type_id: u64,
    ) -> EngineResult<()> {
        const WRITE_CONFLICT_RETRIES: u32 = 8;
        let plan_id = plan.plan_id;
        // Defense in depth (card 5): never cut over a cancelled / rolling-back
        // plan. `run_terminal_pass` routes a RollingBack plan to the rollback;
        // `cutover_migration` refuses earlier — this guards any direct path so a
        // promotion can never overwrite the source of a plan being abandoned.
        if plan.status == crate::catalog::MigrationStatus::Cancelled
            || plan.phase == crate::catalog::MigrationPhase::RollingBack
        {
            return Err(EngineError::MigrationCancelledCannotCutover { plan_id });
        }
        let type_name = plan.type_name.clone();
        let field_name = plan.field_name.clone();
        let target_kind = plan.target_kind;
        let converter_version = plan.converter_version;
        let error_policy = plan.error_policy;
        let shadow_name = format!("{field_name}__shadow");
        let shadow_cv_name = format!("{field_name}__shadow_cv");

        // Card 4 cutover gate: a Quarantine plan with UNRESOLVED quarantine rows
        // cannot cut over — the operator must `retry_quarantined` / `clear_quarantine`
        // first (the gate self-corrects against hook self-heals + reaps resolved
        // sidecars). Park `Failed` (hook armed, resumable) so the block is observable;
        // resume re-checks. (SkipAndLog/Stop → gate returns 0 and proceeds.)
        let unresolved = crate::catalog::cutover_quarantine_gate(&self.storage, &plan, type_id)?;
        if unresolved > 0 {
            crate::catalog::park_migration_failed_keep_cursors(&self.storage, plan_id)?;
            return Err(EngineError::MigrationCutoverHasErrors {
                plan_id,
                error_count: unresolved,
            });
        }

        // Durably mark CuttingOver BEFORE the first rename so a crash resumes the
        // rename pass, not the converter. Idempotent (already CuttingOver → skip).
        if plan.phase != crate::catalog::MigrationPhase::CuttingOver {
            plan.phase = crate::catalog::MigrationPhase::CuttingOver;
            let mut txn = self.storage.begin_txn();
            let (k, v) = crate::catalog::migration_plan_record(&plan);
            self.storage.put(&mut txn, &k, v)?;
            self.storage.commit(&mut txn)?;
        }
        self.migration_events
            .publish(MigrationEvent::CutoverStarted { plan_id });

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

                // Objects whose in-memory generation this attempt bumped (via
                // rewrite_object_and_maintain_covers). On any path that does NOT
                // commit — a refusal park, a WriteConflict retry, or a terminal
                // storage error — these must be rolled back, mirroring update()'s
                // commit-failure handling, so the live handle's generation
                // counters don't drift ahead of the durable `g:` keys.
                let mut bumped = PendingBumps::new(self, type_id);
                for (key, blob) in &chunk.live {
                    let object_id =
                        u64::from_be_bytes(key[key.len() - 8..].try_into().unwrap());
                    let mut fields = deserialize_fields(blob);
                    match fields.get(&shadow_name).cloned() {
                        None => {
                            // No shadow. Skip rows that are already cut over
                            // (source at target kind), absent, or Null (Null
                            // carries no shadow); refuse a source-at-src-kind
                            // row the converter never reached.
                            match fields.get(&field_name) {
                                None | Some(Value::Null) => continue,
                                Some(v)
                                    if crate::catalog::value_to_kind_byte_public(v)
                                        == target_kind =>
                                {
                                    continue;
                                }
                                // Card 4: under a non-Stop policy this is an
                                // ACCEPTED error row (SkipAndLog left it, or a
                                // Quarantine row the operator cleared) — the gate
                                // already confirmed no UNRESOLVED quarantine rows
                                // remain, so LEAVE it source-shape. Under Stop a
                                // missing shadow is a genuine torn/unreached row →
                                // refuse + rewind.
                                Some(_)
                                    if error_policy != crate::catalog::ErrorPolicy::Stop =>
                                {
                                    continue;
                                }
                                Some(_) => {
                                    self.storage.abort(&mut txn);
                                    bumped.roll_back();
                                    // Rewind to Converting so resume re-backfills
                                    // the missing shadow rather than re-refusing.
                                    crate::catalog::park_migration_failed_rewind(
                                        &self.storage,
                                        plan_id,
                                    )?;
                                    return Err(EngineError::MigrationCutoverShadowMissing {
                                        plan_id,
                                        object_id,
                                    });
                                }
                            }
                        }
                        Some(shadow_val) => {
                            // Refuse a shadow written by a stale converter.
                            let found_cv = match fields.get(&shadow_cv_name) {
                                Some(Value::U32(v)) => *v,
                                _ => 0,
                            };
                            if found_cv != converter_version {
                                self.storage.abort(&mut txn);
                                bumped.roll_back();
                                crate::catalog::park_migration_failed_rewind(
                                    &self.storage,
                                    plan_id,
                                )?;
                                return Err(EngineError::MigrationCutoverShadowStale {
                                    plan_id,
                                    object_id,
                                    found_cv,
                                    want_cv: converter_version,
                                });
                            }
                            // Snapshot indexed-field values BEFORE the rename
                            // (the migrating field is non-indexed, so siblings
                            // are unchanged — this drives the covering re-put).
                            let old_indexed_snapshot: Vec<Option<Value>> =
                                if let Some(idx_fields) = self.indexed_fields.get(&type_name) {
                                    idx_fields
                                        .iter()
                                        .map(|ifd| fields.get(&ifd.name).cloned())
                                        .collect()
                                } else {
                                    Vec::new()
                                };
                            // Promote: source := shadow value, drop both shadow
                            // siblings → shadow-free blob.
                            fields.insert(field_name.clone(), shadow_val);
                            fields.remove(&shadow_name);
                            fields.remove(&shadow_cv_name);
                            let serialized = serialize_fields(&fields);
                            // Cover/index maintenance FIRST, the promoted o: blob
                            // LAST: these are individual puts (not one atomic
                            // put_batch), so the `o:` write — the one that flips
                            // this row's "already cut?" decision — must be last.
                            // A torn tail that drops `o:` leaves the shadow in
                            // place, so resume re-promotes the row and redoes the
                            // (idempotent) cover maintenance; a torn tail that
                            // keeps `o:` necessarily kept every earlier write too.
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
                    }
                }

                let mut plan_after = plan.clone();
                plan_after.cutover_cursor = next_cursor;
                // phase stays CuttingOver, status stays Running.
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
                        // Release the conflicted txn's snapshot + undo this
                        // attempt's generation bumps before re-scanning.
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

        // Flip the catalog kind + mark Completed (idempotent), then disarm the
        // double-write hook. Already holding migration_lock.write().
        crate::catalog::finalize_migration_cutover(&self.storage, plan_id)?;
        self.disarm_field_hook(type_id, plan_id);
        self.migration_events
            .publish(MigrationEvent::CutoverDone { plan_id });
        self.migration_events
            .publish(MigrationEvent::StatusChanged {
                plan_id,
                status: crate::catalog::MigrationStatus::Completed,
            });
        Ok(())
    }
}
