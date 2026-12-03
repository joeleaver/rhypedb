//! Observing migrations: listing them, their progress, the event stream, and
//! the quarantine of objects a migration could not convert.

use rhypedb_schema::FieldType;

use crate::error::{EngineError, EngineResult};

use super::DatabaseCore;
use super::migration_types::{
    MigrationEvent, MigrationFilter, MigrationProgress, MigrationSummary, PartitionProgress,
    QuarantineEntry,
};

impl DatabaseCore {
    /// Snapshot every persisted migration plan (`c:P:*`), newest semantics
    /// from the durable record. Cheap observability for tests and operators.
    pub fn list_migrations(&self) -> EngineResult<Vec<MigrationSummary>> {
        let _guard = self.migration_lock.read();
        let txn = self.storage.begin_txn();
        let snap = txn.snapshot();
        let plans = crate::catalog::scan_migration_plans(&self.storage, snap)?;
        Ok(plans
            .into_iter()
            .map(|p| MigrationSummary {
                plan_id: p.plan_id,
                type_name: p.type_name,
                field_name: p.field_name,
                target_field_type: crate::catalog::scalar_type_from_kind(p.target_kind)
                    .map(FieldType::Scalar),
                status: p.status,
                cursor: p.cursor,
                objects_converted: p.objects_converted,
                chunk_size: p.chunk_size,
                converter_name: p.converter_name,
                converter_version: p.converter_version,
                created_at_ms: p.created_at_ms,
                error_count: p.error_count,
                error_policy: p.error_policy,
                dry_run: p.dry_run,
            })
            .collect())
    }

    /// Like [`list_migrations`](Self::list_migrations) but filtered (card 5).
    /// `filter.status` / `filter.type_name` are ANDed; a `None` field matches
    /// everything. Cheap — filters the in-memory snapshot.
    pub fn list_migrations_filtered(
        &self,
        filter: &MigrationFilter,
    ) -> EngineResult<Vec<MigrationSummary>> {
        let all = self.list_migrations()?;
        Ok(all
            .into_iter()
            .filter(|s| {
                filter.status.is_none_or(|st| s.status == st)
                    && filter
                        .type_name
                        .as_ref()
                        .is_none_or(|t| &s.type_name == t)
            })
            .collect())
    }

    /// Live progress + ETA for one migration plan (card 5). Aggregates the
    /// durable per-partition `c:S:` cursors (parallel plans) or the plan's own
    /// cursor (legacy single-worker), and derives a rate-based ETA from
    /// `created_at_ms`. The ETA is `None` unless the plan is `Running` with at
    /// least one converted row (a settled / not-yet-started plan has no
    /// meaningful projection).
    pub fn query_migration_progress(&self, plan_id: u64) -> EngineResult<MigrationProgress> {
        let _guard = self.migration_lock.read();
        let plan = {
            let txn = self.storage.begin_txn();
            crate::catalog::load_migration_plan(&self.storage, &txn, plan_id)?
        };
        let total_objects = plan.id_upper_bound.saturating_sub(1);
        let (objects_converted, errors, partitions) = match plan.parallel_degree {
            Some(n) => {
                let rows = crate::catalog::read_partition_progress(
                    &self.storage,
                    plan_id,
                    n,
                    plan.id_upper_bound,
                )?;
                let mut converted = 0u64;
                let mut errs = 0u64;
                let parts: Vec<PartitionProgress> = rows
                    .into_iter()
                    .map(|r| {
                        converted = converted.saturating_add(r.objects_converted);
                        errs = errs.saturating_add(r.errors);
                        PartitionProgress {
                            idx: r.idx,
                            lo: r.lo,
                            hi: r.hi,
                            cursor: r.cursor,
                            objects_converted: r.objects_converted,
                            errors: r.errors,
                            done: r.done,
                        }
                    })
                    .collect();
                (converted, errs, parts)
            }
            None => {
                // Legacy card-1/2 single-worker plan: synthesize one partition
                // over the whole range from the plan's own cursor/counters.
                let done = !plan.status.quiesces();
                let part = PartitionProgress {
                    idx: 0,
                    lo: 1,
                    hi: plan.id_upper_bound.max(1),
                    cursor: plan.cursor,
                    objects_converted: plan.objects_converted,
                    errors: plan.error_count,
                    done,
                };
                (plan.objects_converted, plan.error_count, vec![part])
            }
        };
        let now_ms = crate::catalog::now_unix_millis();
        let elapsed_ms = now_ms.saturating_sub(plan.created_at_ms);
        let running = plan.status == crate::catalog::MigrationStatus::Running;
        let (objects_per_sec, eta_unix_ms) = if running && objects_converted > 0 && elapsed_ms > 0 {
            let rate = (objects_converted as f64) * 1000.0 / (elapsed_ms as f64);
            // eta = now + remaining/rate = now + remaining*elapsed/converted.
            // Computed in f64 then clamped: an integer `remaining*elapsed` can
            // overflow u64 at extreme scale, and `saturating_mul` would then cap
            // the product at u64::MAX and divide it down to an astronomically
            // wrong (but finite) estimate. f64 keeps the ratio meaningful.
            let remaining = total_objects.saturating_sub(objects_converted) as f64;
            let projected_ms = remaining * (elapsed_ms as f64) / (objects_converted as f64);
            let eta = now_ms.saturating_add(projected_ms.min(u64::MAX as f64) as u64);
            (Some(rate), Some(eta))
        } else {
            (None, None)
        };
        Ok(MigrationProgress {
            plan_id,
            type_name: plan.type_name,
            field_name: plan.field_name,
            status: plan.status,
            phase: plan.phase,
            dry_run: plan.dry_run,
            parallel_degree: plan.parallel_degree,
            total_objects,
            objects_converted,
            errors,
            created_at_ms: plan.created_at_ms,
            now_ms,
            objects_per_sec,
            eta_unix_ms,
            partitions,
        })
    }

    /// Subscribe to a migration's live event stream (card 5). Returns an
    /// `mpsc::Receiver` that yields [`MigrationEvent`]s for `plan_id` until the
    /// receiver is dropped (which lazily deregisters it on the next publish).
    /// Best-effort + non-replayed: subscribe BEFORE starting the migration to
    /// observe the full sequence; a late subscriber misses earlier events and
    /// should poll [`query_migration_progress`](Self::query_migration_progress).
    pub fn subscribe_migration_events(
        &self,
        plan_id: u64,
    ) -> std::sync::mpsc::Receiver<MigrationEvent> {
        self.migration_events.subscribe(plan_id).1
    }

    /// List a migration plan's quarantined rows (card 4) — rows whose converter
    /// failed under the `Quarantine` policy, for operator triage. NOTE: a row the
    /// double-write hook has since self-healed (a live write converted it) still
    /// appears until the cutover gate / `retry_quarantined` / `clear_quarantine`
    /// reaps its sidecar.
    pub fn list_quarantined(&self, plan_id: u64) -> EngineResult<Vec<QuarantineEntry>> {
        let _guard = self.migration_lock.read();
        let txn = self.storage.begin_txn();
        let snap = txn.snapshot();
        let prefix = rhypedb_storage::key::KeyBuilder::catalog_quarantine_plan_prefix(plan_id);
        let mut out = Vec::new();
        for (qkey, qval) in self.storage.scan_prefix_at(snap, &prefix)? {
            let object_id = u64::from_be_bytes(qkey[qkey.len() - 8..].try_into().unwrap());
            let rec = crate::catalog::decode_quarantine_record(
                &format!("c:Q:{plan_id}:{object_id}"),
                &qval,
            )?;
            out.push(QuarantineEntry {
                object_id,
                error_msg: rec.error_msg,
                errored_at_ms: rec.errored_at_ms,
                attempted_converter_name: rec.attempted_converter_name,
            });
        }
        Ok(out)
    }

    /// Re-run a (now-fixed) converter over the named quarantined rows (card 4),
    /// writing the shadow + deleting the `c:Q:` sidecar on success. `new_converter_name`
    /// must be registered at the plan's pinned converter version. Returns the count
    /// newly resolved. Does NOT auto-unblock cutover (resume re-checks the gate);
    /// does NOT change the historical `error_count`. Takes `migration_lock.write()`
    /// to serialize against the read-locked double-write hook + `run_cutover`.
    pub fn retry_quarantined(
        &self,
        plan_id: u64,
        ids: &[u64],
        new_converter_name: &str,
    ) -> EngineResult<u64> {
        self.check_not_migrated()?;
        let plan = {
            let txn = self.storage.begin_txn();
            crate::catalog::load_migration_plan(&self.storage, &txn, plan_id)?
        };
        let converter = self
            .resolve_converter(new_converter_name, plan.converter_version)
            .ok_or_else(|| EngineError::ConverterNotRegistered {
                name: new_converter_name.to_string(),
                version: plan.converter_version,
            })?;
        let type_id = *self.type_ids.get(&plan.type_name).ok_or_else(|| {
            EngineError::TypeNotFound(plan.type_name.clone())
        })?;
        let _guard = self.migration_lock.write();
        crate::catalog::retry_quarantined(&self.storage, &plan, type_id, ids, &converter)
    }

    /// Delete ALL of a plan's quarantine rows (card 4): the operator accepts the
    /// remaining quarantined rows stay source-shape, unblocking cutover (resume
    /// then leaves them source-shape). Returns the count cleared. Takes
    /// `migration_lock.write()`.
    pub fn clear_quarantine(&self, plan_id: u64) -> EngineResult<u64> {
        self.check_not_migrated()?;
        let _guard = self.migration_lock.write();
        crate::catalog::clear_quarantine(&self.storage, plan_id)
    }
}
