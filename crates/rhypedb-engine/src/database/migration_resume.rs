//! Resuming migrations after a restart: the schema guard a resumed migration
//! must pass, the automatic resume at open, and `resume_field_type_migration`.

use crate::error::{EngineError, EngineResult};

use super::DatabaseCore;
use super::migration_types::MigratingFieldHook;

impl DatabaseCore {
    /// Refuse to DRIVE a plan unless the open schema declares the field at the
    /// plan's TARGET kind (shadow-field card 1, blocker F3). Driving flips the
    /// catalog to the target; if this handle still validates writes against
    /// the source kind (operator reopened with the OLD schema), finishing the
    /// migration would silently corrupt. The operator must reopen with the
    /// target schema first.
    pub(super) fn guard_resume_schema(&self, plan: &crate::catalog::MigrationPlan) -> EngineResult<()> {
        self.guard_resume_schema_for(plan, plan.target_kind)
    }

    /// Card 5: phase-aware variant of [`guard_resume_schema`]. A forward
    /// migration (Converting/CuttingOver) demands the TARGET kind; a RollingBack
    /// plan demands the SOURCE kind (the operator abandoned the migration, so
    /// their SDL reverted the field to `src_kind`). Driving the wrong direction
    /// against a mismatched schema would corrupt, so refuse.
    fn guard_resume_schema_for(
        &self,
        plan: &crate::catalog::MigrationPlan,
        want_kind: u8,
    ) -> EngineResult<()> {
        let want = self
            .schema
            .get_type(&plan.type_name)
            .and_then(|td| td.fields.iter().find(|f| f.name == plan.field_name))
            .map(|fd| crate::catalog::schema_kind_byte_public(&fd.field_type));
        if want != Some(want_kind) {
            return Err(EngineError::MigrationResumeSchemaMismatch {
                plan_id: plan.plan_id,
                expected: crate::catalog::kind_name_public(want_kind),
                found: want
                    .map(crate::catalog::kind_name_public)
                    .unwrap_or("<absent>"),
            });
        }
        Ok(())
    }

    /// Open-path hook (shadow-field card 2): re-establish the double-write hook
    /// from the persisted `c:P:` plans and resume any drivable migration that
    /// can proceed (a Converting plan whose converter is already registered, or
    /// any CuttingOver plan — a rename-only pass). Runs ONLY on a genuine open
    /// (not the `_consuming` rebuild — see `rebuild_with_arc_storage`).
    ///
    /// At a fresh open the per-`Database` converter registry is empty (the
    /// operator registers converters AFTER open), so a Converting plan is armed
    /// but NOT driven here — the operator calls `resume_field_type_migration`
    /// after registering. Every unsettled plan re-arms the field hook: writes to
    /// the migrating field whose converter is unresolved FAIL CLOSED
    /// (`MigrationFieldConverterUnresolved`) across the restart, while all other
    /// writes proceed (card 2d — no type-wide quiesce).
    pub(super) fn auto_resume_migrations(&self) -> EngineResult<()> {
        let plans = {
            let txn = self.storage.begin_txn();
            let snap = txn.snapshot();
            crate::catalog::scan_migration_plans(&self.storage, snap)?
        };
        for plan in plans {
            if !plan.status.quiesces() {
                continue; // Completed / Cancelled — settled, no hook needed
            }
            let Some(&type_id) = self.type_ids.get(&plan.type_name) else {
                continue; // type no longer exists — nothing to re-arm
            };
            // Card 4: a dry-run preflight NEVER arms the double-write hook (it
            // writes no shadows and never flips the catalog kind), so arming it on
            // reopen would brick live writes to the field with no recovery. Re-drive
            // the preflight to completion when its converter is available (settles it
            // `DryRunCompleted`); otherwise leave it Running for an explicit
            // `resume_field_type_migration` — it still does NOT brick writes (no hook).
            if plan.dry_run {
                let converter =
                    self.resolve_converter(&plan.converter_name, plan.converter_version);
                if plan.status.is_drivable() && converter.is_some() {
                    self.drive_migration_to_completion(plan.plan_id, type_id, converter.as_ref())?;
                }
                continue;
            }
            // Converter is empty at a fresh open (operator registers AFTER
            // open) → the hook arms in a REJECTING (converter: None) state, so a
            // live write to the migrating field fails closed until it resolves.
            let converter = self.resolve_converter(&plan.converter_name, plan.converter_version);
            {
                let _guard = self.migration_lock.write();
                // Rebuild the double-write hook from the plan.
                self.arm_field_hook(
                    type_id,
                    MigratingFieldHook {
                        field_name: plan.field_name.clone(),
                        converter: converter.clone(),
                        target_kind: plan.target_kind,
                        converter_version: plan.converter_version,
                        plan_id: plan.plan_id,
                    },
                );
            }
            // Drive a drivable plan when we can: a Converting plan needs its
            // converter registered (carried across a _consuming rebuild, or a
            // re-open where the operator registered before open); a CuttingOver
            // plan (crashed mid-cutover) is a pure rename pass; a RollingBack plan
            // (card 5 — a crashed terminal cancel) is a pure strip pass — both
            // resume with NO converter, so a reopen finishes them even though the
            // per-`Database` converter registry is empty after restart.
            let is_cutting = plan.phase == crate::catalog::MigrationPhase::CuttingOver;
            let is_rolling_back = plan.phase == crate::catalog::MigrationPhase::RollingBack;
            // A RollingBack plan MUST always complete its rollback — even if a
            // worker error parked it `Failed` before the cancel's strip ran (Failed
            // is not `is_drivable`, so it is gated separately here). Forward passes
            // (Converting/CuttingOver) still require a drivable status.
            let drive = is_rolling_back
                || (plan.status.is_drivable() && (converter.is_some() || is_cutting));
            if drive {
                // A RollingBack plan validates against the SOURCE kind (the
                // operator abandoned the migration); forward passes need TARGET.
                if is_rolling_back {
                    self.guard_resume_schema_for(&plan, plan.src_kind)?;
                } else {
                    self.guard_resume_schema(&plan)?;
                }
                self.drive_migration_to_completion(
                    plan.plan_id,
                    type_id,
                    converter.as_ref(),
                )?;
            }
        }
        Ok(())
    }

    /// Resume an in-flight chunked field-type migration after a restart (or
    /// after it parked waiting for its converter). Resolves the plan's pinned
    /// `(converter_name, converter_version)` from this `Database`'s registry —
    /// register it first — then drives the plan to completion and cuts over.
    /// No-op for an already-settled (`Completed`/`Cancelled`) plan.
    ///
    /// Like the other migrate verbs, on success this handle's in-memory schema
    /// is stale (the catalog kind flipped underneath it): reopen with the
    /// target schema before issuing further writes to the migrated type.
    pub fn resume_field_type_migration(&self, plan_id: u64) -> EngineResult<()> {
        self.check_not_migrated()?;
        let plan = {
            let txn = self.storage.begin_txn();
            let snap = txn.snapshot();
            crate::catalog::scan_migration_plans(&self.storage, snap)?
                .into_iter()
                .find(|p| p.plan_id == plan_id)
                .ok_or(EngineError::MigrationPlanNotFound { plan_id })?
        };
        if !plan.status.quiesces() {
            return Ok(()); // already settled
        }
        let type_id = *self.type_ids.get(&plan.type_name).ok_or_else(|| {
            EngineError::TypeNotFound(plan.type_name.clone())
        })?;
        // The converter is required ONLY to backfill in the Converting phase. A
        // plan that crashed mid-cutover (CuttingOver) resumes as a pure rename
        // pass and needs no converter — don't force the operator to re-register
        // one. (drive_migration_to_completion re-checks this for the Converting
        // branch, but failing here avoids arming for a plan we can't drive.)
        let converter = self.resolve_converter(&plan.converter_name, plan.converter_version);
        // Card 5: a RollingBack plan (a crashed terminal cancel) resumes as a
        // pure strip pass — no converter, validated against the SOURCE kind. Arm
        // the hook (a None converter is fine: the strip runs under the write lock
        // so no live write hits the rejecting hook), then drive → rollback.
        if plan.phase == crate::catalog::MigrationPhase::RollingBack {
            self.guard_resume_schema_for(&plan, plan.src_kind)?;
            {
                let _guard = self.migration_lock.write();
                self.arm_field_hook(
                    type_id,
                    MigratingFieldHook {
                        field_name: plan.field_name.clone(),
                        converter: converter.clone(),
                        target_kind: plan.target_kind,
                        converter_version: plan.converter_version,
                        plan_id,
                    },
                );
            }
            return self.drive_migration_to_completion(plan_id, type_id, converter.as_ref());
        }
        if plan.phase == crate::catalog::MigrationPhase::Converting && converter.is_none() {
            return Err(EngineError::ConverterNotRegistered {
                name: plan.converter_name.clone(),
                version: plan.converter_version,
            });
        }
        // Card 4: a dry-run preflight runs against (and stays on) the SOURCE
        // schema and never flips the catalog kind, so the F3 target-schema guard
        // doesn't apply; and it arms no hook. Just drive the preflight to
        // completion (→ DryRunCompleted) on this source-schema handle.
        if plan.dry_run {
            return self.drive_migration_to_completion(plan_id, type_id, converter.as_ref());
        }
        self.guard_resume_schema(&plan)?;
        {
            let _guard = self.migration_lock.write();
            // Re-arm the hook with the now-resolved converter (open may have
            // armed it REJECTING when the converter wasn't registered yet).
            self.arm_field_hook(
                type_id,
                MigratingFieldHook {
                    field_name: plan.field_name.clone(),
                    converter: converter.clone(),
                    target_kind: plan.target_kind,
                    converter_version: plan.converter_version,
                    plan_id,
                },
            );
        }
        self.drive_migration_to_completion(plan_id, type_id, converter.as_ref())
    }
}
