//! The migration-plan lifecycle: partition ranges, scanning and selecting
//! plans, creating a plan, and parking, rolling back or cancelling one.

use std::sync::Arc;
use crate::error::{CatalogError, EngineError, EngineResult};
use bytes::Bytes;
use rhypedb_schema::Schema;
use rhypedb_storage::ReadSnapshot;
use rhypedb_storage::key::KeyBuilder;
use rhypedb_storage::lsm::LsmTree;

use super::*;

/// Half-open object-id range `[lo, hi)` owned by partition `idx` when the domain
/// `[1, id_upper_bound)` is split into `n` contiguous spans (card 3/5).
/// Deterministic in `(n, id_upper_bound, idx)` so resume recomputes identical
/// boundaries (cursors stay sound). Contiguous so each worker does a pure
/// forward range scan (no read amplification). The union over `idx in 0..n` is
/// exactly `[1, id_upper_bound)` and the ranges are disjoint; a partition past
/// the populated tail (under id skew) is empty (`lo == hi`).
pub(crate) fn partition_range(n: u8, id_upper_bound: u64, idx: u8) -> (u64, u64) {
    let n = n.max(1) as u64;
    let idx = idx as u64;
    let width = id_upper_bound.saturating_sub(1); // count of ids in [1, U)
    if width == 0 {
        let end = id_upper_bound.max(1);
        return (end, end); // empty domain → every partition empty
    }
    let span = width.div_ceil(n).max(1);
    let lo = idx.saturating_mul(span).saturating_add(1).min(id_upper_bound);
    let hi = idx
        .saturating_add(1)
        .saturating_mul(span)
        .saturating_add(1)
        .min(id_upper_bound);
    (lo, hi)
}

/// Decode every `c:P:<id>` plan record visible at `snap`, ascending by id.
pub(crate) fn scan_migration_plans(
    storage: &LsmTree,
    snap: &ReadSnapshot,
) -> EngineResult<Vec<MigrationPlan>> {
    let prefix = KeyBuilder::catalog_migration_plan_prefix();
    let mut plans = Vec::new();
    for (key, value) in storage.scan_prefix_at(snap, &prefix)? {
        let id_bytes = &key[prefix.len()..];
        if id_bytes.len() != 8 {
            return Err(EngineError::Catalog(CatalogError::MalformedKey {
                key_debug: debug_key(&key),
            }));
        }
        let plan_id = u64::from_be_bytes(id_bytes.try_into().unwrap());
        let kd = debug_key(&key);
        plans.push(decode_migration_plan(plan_id, &kd, &value)?);
    }
    Ok(plans)
}

/// Allocate the next plan id, self-healing the persisted counter against
/// the highest plan id actually on disk (incl. terminal plans) so a torn
/// counter bump can never reissue a live id. Caller persists
/// `c:N:M = returned id` alongside the new plan in one commit.
pub(super) fn next_migration_id(counter: u64, plans: &[MigrationPlan]) -> u64 {
    let max_plan = plans.iter().map(|p| p.plan_id).max().unwrap_or(0);
    counter.max(max_plan).saturating_add(1)
}

/// `(qualified, plan_id)` of an *unsettled* (`status.quiesces()`) migration
/// on `type_name` — ANY field. Used by the offline-surface interlock and the
/// chunked-create interlock: a field-type change (offline OR chunked) and a
/// rename are refused while any unsettled plan covers the same TYPE.
///
/// TYPE-scoped, not field-scoped: the migration worker rewrites the WHOLE
/// object blob (deserialize all fields, convert one, re-serialize), so two
/// migrations on different fields of one type — or an offline change on field
/// B while a chunked plan drives field A with `migration_lock` dropped —
/// clobber each other's `o:<type>:*` writes. Settled plans (Completed /
/// Cancelled) don't block — the field is final.
pub(super) fn active_plan_for_type(plans: &[MigrationPlan], type_name: &str) -> Option<(String, u64)> {
    plans
        .iter()
        .find(|p| p.status.quiesces() && p.type_name == type_name)
        .map(|p| (format!("{}.{}", p.type_name, p.field_name), p.plan_id))
}

/// The plan id of an *unsettled* (`status.quiesces()`) migration on
/// `type_name.field_name` whose src/target kinds exactly match an observed
/// catalog→schema kind delta, if any. Used by reconcile PASS 2 to recognise
/// an in-flight field-type cutover and SKIP the `FieldKindChanged` hard error
/// instead of refusing to open. Licenses the mismatch for ANY resumable plan
/// (`Running`/`Pending`/`Failed`/`AwaitingConverter`) migrating exactly
/// `cat_kind → want_kind`: a `Failed`/`AwaitingConverter` plan still needs the
/// operator to reopen with the TARGET schema to resume it — refusing the open
/// outright would brick the type (it can't be opened with either schema).
pub(super) fn resumable_plan_for_kind_change(
    plans: &[MigrationPlan],
    type_name: &str,
    field_name: &str,
    cat_kind: u8,
    want_kind: u8,
) -> Option<u64> {
    plans
        .iter()
        .find(|p| {
            p.status.quiesces()
                && p.type_name == type_name
                && p.field_name == field_name
                && p.src_kind == cat_kind
                && p.target_kind == want_kind
        })
        .map(|p| p.plan_id)
}

// =====================================================================
// Chunked field-type migration worker (card 2/5)
//
// The synchronous run-to-completion path: create a durable plan, arm the
// double-write hook, backfill `<field>__shadow` siblings in crash-safe chunks,
// then cut over (promote shadow → source + flip the catalog kind). Writes stay
// ONLINE throughout via the hook. Async / cancel / pause are card 5.
// =====================================================================

/// Outcome of `create_migration_plan`: the durable plan id + its owning
/// type id, so the Database orchestrator can arm the double-write hook and
/// drive without re-loading the catalog.
pub(crate) struct CreatedMigration {
    pub plan_id: u64,
    pub type_id: u64,
}

/// Validate, allocate, and persist a new chunked field-type migration plan
/// in ONE commit (`c:P:<id>` + the `c:N:M` counter). Caller holds
/// `migration_lock.write()`. Refuses if an unsettled plan already covers the
/// field (same interlock the offline path uses). Status starts `Running`,
/// cursor `0`; the caller arms the double-write hook then drives.
// Each arg is an independent plan field with no natural grouping; a params
// struct would just move the noise to the single call site.
#[allow(clippy::too_many_arguments)]
pub(crate) fn create_migration_plan(
    storage: &LsmTree,
    schema: &Schema,
    type_name: &str,
    field_name: &str,
    target_kind: u8,
    converter_name: &str,
    converter_version: u32,
    chunk_size: u64,
    // Card 3: `Some(n)` makes this a parallel plan over `[1, id_upper_bound)`
    // (cursors in `c:S:`); `None` is a legacy single-worker plan (`cursor` field).
    parallel_degree: Option<u8>,
    id_upper_bound: u64,
    // Card 4: per-row failure policy (immutable), dry-run preflight flag, and the
    // quarantine cap (0 → DEFAULT_QUARANTINE_CAP).
    error_policy: ErrorPolicy,
    dry_run: bool,
    quarantine_cap: u64,
) -> EngineResult<CreatedMigration> {
    let _guard = CATALOG_INIT_LOCK.lock();
    let mut txn = storage.begin_txn();
    let snap = Arc::clone(txn.snapshot());

    let result = (|| -> EngineResult<CreatedMigration> {
        let fv_raw = storage
            .get(&txn, &KeyBuilder::catalog_format())?
            .ok_or_else(|| {
                EngineError::Catalog(CatalogError::MissingRequiredKey {
                    key_debug: "c:F:".into(),
                })
            })?;
        let format = decode_format_version("c:F:", &fv_raw)?;
        let cat = load_existing(storage, &snap, format)?;

        // Refuse a second migration on the same TYPE (any field) while one is
        // unsettled — the worker rewrites the whole object blob, so concurrent
        // plans on one type clobber each other (see active_plan_for_type).
        let plans = scan_migration_plans(storage, &snap)?;
        if let Some((qualified, plan_id)) = active_plan_for_type(&plans, type_name) {
            return Err(EngineError::Catalog(
                CatalogError::MigrationFieldHasActivePlan { qualified, plan_id },
            ));
        }

        let (field_entry, type_id) =
            validate_field_type_change(&cat, schema, type_name, field_name, target_kind)?;

        let counter = read_migration_counter(storage, &txn)?;
        let plan_id = next_migration_id(counter, &plans);
        let plan = MigrationPlan {
            plan_id,
            type_name: type_name.to_string(),
            field_name: field_name.to_string(),
            field_id: field_entry.id,
            src_kind: field_entry.kind,
            target_kind,
            status: MigrationStatus::Running,
            cursor: 0,
            chunk_size,
            created_at_ms: now_unix_millis(),
            converter_name: converter_name.to_string(),
            converter_version,
            objects_converted: 0,
            phase: MigrationPhase::Converting,
            cutover_cursor: 0,
            parallel_degree,
            id_upper_bound,
            error_policy,
            dry_run,
            error_count: 0,
            quarantine_cap: if quarantine_cap == 0 {
                DEFAULT_QUARANTINE_CAP
            } else {
                quarantine_cap
            },
            unknown_tlvs: Vec::new(),
        };
        let puts = vec![
            (
                KeyBuilder::catalog_migration_plan(plan_id),
                encode_migration_plan(&plan),
            ),
            (KeyBuilder::catalog_next_migration(), encode_counter(plan_id)),
        ];
        storage.put_batch(&mut txn, &puts)?;
        Ok(CreatedMigration { plan_id, type_id })
    })();

    match result {
        Ok(created) => {
            // Released first: committing may compact, which would keep
            // whatever a snapshot still held can see.
            drop(snap);
            storage.commit(&mut txn)?;
            Ok(created)
        }
        Err(e) => {
            storage.abort(&mut txn);
            Err(e)
        }
    }
}

/// Point-load a single plan record `c:P:<plan_id>` within `txn`.
pub(super) fn require_migration_plan(
    storage: &LsmTree,
    txn: &rhypedb_storage::mvcc::Transaction,
    plan_id: u64,
) -> EngineResult<MigrationPlan> {
    let key = KeyBuilder::catalog_migration_plan(plan_id);
    let bytes = storage.get(txn, &key)?.ok_or_else(|| {
        EngineError::Catalog(CatalogError::MissingRequiredKey {
            key_debug: debug_key(&key),
        })
    })?;
    decode_migration_plan(plan_id, &debug_key(&key), &bytes)
}

/// Point-load a single migration plan within `txn`. Public so the card-2
/// cutover (a `Database` method — it must reach the index/rev-edge cover
/// maintenance that lives on `Database`, not `LsmTree`) can read the plan
/// it drives.
pub(crate) fn load_migration_plan(
    storage: &LsmTree,
    txn: &rhypedb_storage::mvcc::Transaction,
    plan_id: u64,
) -> EngineResult<MigrationPlan> {
    require_migration_plan(storage, txn, plan_id)
}

/// The `(key, encoded-bytes)` pair for a plan record, so the card-2 cutover
/// loop can stage the plan-record advance (cutover cursor / phase) LAST in its
/// own per-chunk batch — the same crash-safe ordering `run_migration_chunks`
/// uses.
pub(crate) fn migration_plan_record(plan: &MigrationPlan) -> (Bytes, Bytes) {
    (
        KeyBuilder::catalog_migration_plan(plan.plan_id),
        encode_migration_plan(plan),
    )
}

/// Park a plan `Failed` AND rewind it to a clean `Converting` start, in its own
/// txn. Used by the CUTOVER refusal arms (missing / stale shadow): unlike the
/// backfill's plain `park_migration_failed` (which leaves `phase=Converting` +
/// a mid-range backfill cursor so resume continues the converter), a cutover
/// refusal must send resume BACK through the backfill so the missing/stale
/// shadow is re-stamped — otherwise `drive_migration_to_completion` (which only
/// runs the converter while `phase==Converting`) would skip straight back to the
/// cutover and re-refuse forever, holding quiesce. Resets `phase=Converting`,
/// `cursor=0` (re-scan the whole keyspace; already-current shadows are skipped
/// idempotently), and `cutover_cursor=0`.
pub(crate) fn park_migration_failed_rewind(storage: &LsmTree, plan_id: u64) -> EngineResult<()> {
    let mut txn = storage.begin_txn();
    let snap = txn.snapshot();
    let mut plan = match require_migration_plan(storage, &txn, plan_id) {
        Ok(p) => p,
        Err(e) => {
            storage.abort(&mut txn);
            return Err(e);
        }
    };
    plan.status = MigrationStatus::Failed;
    plan.phase = MigrationPhase::Converting;
    plan.cursor = 0;
    plan.cutover_cursor = 0;
    // Card 3 (load-bearing for parallel plans): the rewind sends resume BACK
    // through the backfill, but an N>1 plan's backfill is gated by the
    // per-partition `c:S:<plan><idx>` `done` flags — `run_migration_partition`
    // fast-returns `Done` the instant `done==true`. If the cursors survived the
    // rewind, the re-driven backfill would fast-return Done for every partition,
    // `all_partitions_done` would report the range covered, and cutover would
    // re-refuse the SAME missing/stale shadow forever. Deleting every `c:S:`
    // cursor forces a full re-backfill (already-current shadows are
    // idempotency-skipped). Done in the SAME txn as the plan rewrite, deletes
    // FIRST so a torn tail can only drop the plan-status advance. Safe vs
    // concurrent writers: the only caller is `run_cutover`, which holds
    // `migration_lock.write()`, so no live writer/worker can add a `c:S:` key
    // here. (The plain `park_migration_failed_keep_cursors` — used by a
    // CONVERTING-phase worker error — does NOT reset the cursors so resume
    // continues each partition from where it stopped.)
    let cursor_keys: Vec<Bytes> = storage
        .scan_prefix_at(snap, &KeyBuilder::catalog_partition_cursor_plan_prefix(plan_id))?
        .into_iter()
        .map(|(k, _)| k)
        .collect();
    if !cursor_keys.is_empty() {
        storage.delete_batch(&mut txn, &cursor_keys)?;
    }
    let (key, value) = migration_plan_record(&plan);
    storage.put(&mut txn, &key, value)?;
    storage.commit(&mut txn)?;
    Ok(())
}

/// Park a plan `Failed` WITHOUT resetting any cursor (card 3). Used by a
/// CONVERTING-phase backfill error (single-worker `run_migration_chunks` or a
/// parallel `run_migration_partition` worker): the failing chunk was aborted
/// before commit, so every `c:S:<plan><idx>` (and the legacy `cursor`) stays at
/// its last durable position — resume continues each partition from there and
/// re-converts idempotently. Distinct from `park_migration_failed_rewind`, which
/// a CUTOVER refusal uses to force a full re-backfill by deleting the cursors.
pub(crate) fn park_migration_failed_keep_cursors(
    storage: &LsmTree,
    plan_id: u64,
) -> EngineResult<()> {
    let mut txn = storage.begin_txn();
    let mut plan = match require_migration_plan(storage, &txn, plan_id) {
        Ok(p) => p,
        Err(e) => {
            storage.abort(&mut txn);
            return Err(e);
        }
    };
    plan.status = MigrationStatus::Failed;
    let (key, value) = migration_plan_record(&plan);
    storage.put(&mut txn, &key, value)?;
    storage.commit(&mut txn)?;
    Ok(())
}

/// Card 5: durably mark a plan `RollingBack` (a terminal cancel) in its own txn,
/// resetting `cutover_cursor=0` so the rollback strip starts from the top. The
/// status is LEFT as-is (Running/Pending/etc.) — it stays `quiesces()`+drivable
/// so a crash mid-rollback re-arms the hook and resumes the strip via
/// auto-resume. Idempotent (already RollingBack → no-op). The caller holds
/// `migration_lock.write()`, and partition workers never write `c:P:`, so this
/// can't race a concurrent backfill commit. MUST run BEFORE the in-memory CANCEL
/// control store so a winding-down driver's re-load observes it.
pub(crate) fn set_plan_phase_rolling_back(storage: &LsmTree, plan_id: u64) -> EngineResult<()> {
    let mut txn = storage.begin_txn();
    let mut plan = match require_migration_plan(storage, &txn, plan_id) {
        Ok(p) => p,
        Err(e) => {
            storage.abort(&mut txn);
            return Err(e);
        }
    };
    if plan.phase == MigrationPhase::RollingBack {
        storage.abort(&mut txn);
        return Ok(());
    }
    plan.phase = MigrationPhase::RollingBack;
    plan.cutover_cursor = 0; // reused as the rollback cursor — start from the top
    let (key, value) = migration_plan_record(&plan);
    storage.put(&mut txn, &key, value)?;
    storage.commit(&mut txn)?;
    Ok(())
}

/// Card 5: settle a rolled-back plan `Cancelled`. Deletes the plan's per-partition
/// cursors (`c:S:`) and quarantine sidecars (`c:Q:`) FIRST (they are exempt from
/// `recover_partial_into_txn`, so leaving them orphans them), then writes
/// `status=Cancelled` (plan record LAST), all in ONE txn. Does NOT flip the
/// catalog kind (the field stays at `src_kind`) and does NOT bump the format
/// floor. Idempotent.
///
/// Crash-safety: the caller (`run_cancel_rollback_locked`) has ALREADY stripped
/// every `<field>__shadow` from the `o:` blobs BEFORE this runs. Once this commit
/// lands, `status=Cancelled` does NOT `quiesces()`, so a reopen re-arms no hook —
/// but no shadow remains on disk, so there is no window where a shadow is present
/// while the hook is gone (the leak the deferral warned about). Disarm itself is
/// in-memory (the `migrating_fields` ArcSwap) and is done by the caller under the
/// still-held write lock, mirroring `finalize_migration_cutover`.
pub(crate) fn finalize_migration_cancelled(storage: &LsmTree, plan_id: u64) -> EngineResult<()> {
    let mut txn = storage.begin_txn();
    let snap = txn.snapshot();
    let mut plan = match require_migration_plan(storage, &txn, plan_id) {
        Ok(p) => p,
        Err(e) => {
            storage.abort(&mut txn);
            return Err(e);
        }
    };
    // Delete c:S: + c:Q: for this plan FIRST (dead state — the plan is settled).
    let mut dead: Vec<Bytes> = storage
        .scan_prefix_at(snap, &KeyBuilder::catalog_partition_cursor_plan_prefix(plan_id))?
        .into_iter()
        .map(|(k, _)| k)
        .collect();
    dead.extend(
        storage
            .scan_prefix_at(snap, &KeyBuilder::catalog_quarantine_plan_prefix(plan_id))?
            .into_iter()
            .map(|(k, _)| k),
    );
    if !dead.is_empty() {
        storage.delete_batch(&mut txn, &dead)?;
    }
    plan.status = MigrationStatus::Cancelled;
    let (key, value) = migration_plan_record(&plan);
    storage.put(&mut txn, &key, value)?;
    storage.commit(&mut txn)?;
    Ok(())
}
