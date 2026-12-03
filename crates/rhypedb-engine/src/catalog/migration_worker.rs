//! The chunked field-type migration worker: converting one row, the
//! single-worker backfill ([`run_migration_chunks`]), and one partition's
//! backfill ([`run_migration_partition`]) with its control byte and outcome.

use crate::error::{CatalogError, EngineError, EngineResult};
use bytes::Bytes;
use rhypedb_storage::key::KeyBuilder;
use rhypedb_storage::lsm::LsmTree;

use super::*;

/// The trailing 8 bytes of an object key are its `object_id` (BE).
pub(super) fn object_id_from_key(key: &[u8]) -> u64 {
    u64::from_be_bytes(key[key.len() - 8..].try_into().unwrap())
}

/// Backfill the `<field>__shadow` siblings for a plan's `Converting` phase
/// (shadow-field card 2). Loads the plan, resolves the type id once, then scans
/// the object keyspace in chunks. For each row it converts the SOURCE value and
/// writes a `<field>__shadow` + `<field>__shadow_cv` (= the converter version)
/// sibling into the blob, **leaving the source field intact** — reads continue
/// to serve the source until the separate cutover pass promotes the shadow.
///
/// Each chunk commits as `[shadowed object blobs..., updated plan record LAST]`,
/// so a torn WAL tail can only drop the cursor advance — never leave the cursor
/// AHEAD of its durable blobs. Combined with per-row idempotency (a row whose
/// `<field>__shadow` is already present AND stamped with the current converter
/// version is skipped), re-running from the last durable cursor after a crash is
/// correct. A `<field>__shadow` left by an OLD converter version is re-stamped.
///
/// The per-chunk commit is wrapped in a bounded `WriteConflict` retry that
/// re-snapshots and re-scans the chunk: this backfill runs WITHOUT
/// `migration_lock` (so writes to other types proceed), and a concurrent live
/// double-writer (card 2d) may have advanced a row's shadow on the same `o:`
/// key — the retry re-reads and the idempotency skip drops the now-current row.
///
/// Does NOT bump the object generation (the source is unchanged, so covers stay
/// correct during `Converting`) and does NOT flip the catalog kind — the caller
/// invokes the cutover after this returns `Ok`. On a converter error, a
/// converter that returns the wrong kind, or an on-disk row whose source kind is
/// neither source nor target, the plan is parked `Failed` (the double-write hook
/// stays armed so writes to the field keep failing closed) and the error is returned.
/// Convert one object's blob for a field-type migration backfill. Returns the
/// rewritten blob (source kept + `<field>__shadow`/`__shadow_cv` added) when the
/// row needs conversion, or `None` to skip (field absent / Null / source already
/// at target kind / shadow already current). A terminal `Err` (on-disk source
/// kind != catalog `src_kind`, converter failure, converter returned the wrong
/// kind) means the caller must abort the in-flight chunk and park the plan
/// `Failed`. Shared by the single-worker (`run_migration_chunks`) and
/// per-partition (`run_migration_partition`) backfills so the conversion
/// semantics — and thus the produced blobs (AC4 byte-for-byte) — are identical.
#[allow(clippy::too_many_arguments)]
pub(super) fn convert_row_for_backfill(
    object_id: u64,
    blob: &[u8],
    type_name: &str,
    field_name: &str,
    shadow_name: &str,
    shadow_cv_name: &str,
    src_kind: u8,
    target_kind: u8,
    converter_version: u32,
    converter: &RegisteredConverter,
    plan_id: u64,
) -> EngineResult<Option<Bytes>> {
    let mut fields = crate::object::deserialize_fields(blob);
    let Some(old_value) = fields.get(field_name).cloned() else {
        return Ok(None); // field absent on this row — nothing to convert
    };
    let src_got = value_to_kind_byte(&old_value);
    // Source already holds a target-kind value (anomalous / predates the source
    // schema) → cutover treats source==target+no-shadow as already-cut; or Null
    // → carries no shadow (mirrors the write hook). Either way: skip.
    if src_got == target_kind || src_got == kind_byte::UNSET {
        return Ok(None);
    }
    if src_got != src_kind {
        // On-disk source disagrees with the catalog — park Failed rather than guess.
        return Err(EngineError::Catalog(CatalogError::MigrationRowUnexpectedKind {
            plan_id,
            object_id,
            got_kind: kind_name(src_got),
            expected_kind: kind_name(src_kind),
        }));
    }
    // Idempotency: a `<field>__shadow` present AND stamped with the CURRENT
    // converter version is up to date — skip. A shadow from an OLD version (or
    // with no `_cv` stamp) is stale → fall through and re-convert.
    if fields.contains_key(shadow_name)
        && matches!(
            fields.get(shadow_cv_name),
            Some(crate::object::Value::U32(v)) if *v == converter_version
        )
    {
        return Ok(None);
    }
    let new_value = converter(object_id, &old_value).map_err(|e| {
        EngineError::Catalog(CatalogError::FieldTypeChangeConverterFailed {
            qualified: format!("{type_name}.{field_name}"),
            object_id,
            reason: e.to_string(),
        })
    })?;
    let out_kind = value_to_kind_byte(&new_value);
    if out_kind != target_kind {
        return Err(EngineError::Catalog(
            CatalogError::FieldTypeChangeConverterReturnedWrongKind {
                qualified: format!("{type_name}.{field_name}"),
                object_id,
                got_kind: kind_name(out_kind),
                want_kind: kind_name(target_kind),
            },
        ));
    }
    // Write the shadow sibling + its converter-version stamp, LEAVE the source.
    // No generation bump: the source is unchanged so every cover that embeds it
    // stays correct during Converting.
    fields.insert(shadow_name.to_string(), new_value);
    fields.insert(
        shadow_cv_name.to_string(),
        crate::object::Value::U32(converter_version),
    );
    Ok(Some(crate::object::serialize_fields(&fields)))
}

pub(crate) fn run_migration_chunks(
    storage: &LsmTree,
    plan_id: u64,
    converter: &RegisteredConverter,
) -> EngineResult<()> {
    // Load the plan + resolve the owning type id once (the per-chunk commits
    // touch only `o:` + `c:P:<id>`, never the catalog, so no further catalog
    // reads are needed inside the loop).
    let (mut plan, type_id) = {
        let txn = storage.begin_txn();
        let snap = txn.snapshot();
        let plan = require_migration_plan(storage, &txn, plan_id)?;
        let fv_raw = storage
            .get(&txn, &KeyBuilder::catalog_format())?
            .ok_or_else(|| {
                EngineError::Catalog(CatalogError::MissingRequiredKey {
                    key_debug: "c:F:".into(),
                })
            })?;
        let format = decode_format_version("c:F:", &fv_raw)?;
        let cat = load_existing(storage, snap, format)?;
        let type_id = *cat.type_ids.get(&plan.type_name).ok_or_else(|| {
            EngineError::Catalog(CatalogError::FieldTypeChangeSourceNotFound {
                qualified: format!("{}.{}", plan.type_name, plan.field_name),
            })
        })?;
        (plan, type_id)
    };

    // Card 4: the legacy single-worker path is STOP-only and resumes only
    // pre-card-4 plans. A card-4 plan (non-Stop policy or dry-run) is always
    // PARALLEL — refuse rather than silently downgrade its declared policy.
    if plan.error_policy != ErrorPolicy::Stop || plan.dry_run {
        return Err(EngineError::Catalog(CatalogError::MalformedMigrationPlan {
            row: format!("c:P:{plan_id}"),
            reason: "non-Stop / dry-run plan must run via the parallel backfill path, not run_migration_chunks",
        }));
    }

    // Bound on per-chunk WriteConflict retries before giving up (a hot key
    // under concurrent live writes in card-2 inc 2d). Dormant in inc 2c.
    const WRITE_CONFLICT_RETRIES: u32 = 8;

    let field_name = plan.field_name.clone();
    let shadow_name = format!("{field_name}__shadow");
    let shadow_cv_name = format!("{field_name}__shadow_cv");
    let src_kind = plan.src_kind;
    let target_kind = plan.target_kind;
    let converter_version = plan.converter_version;
    let chunk_size = if plan.chunk_size == 0 {
        DEFAULT_MIGRATION_CHUNK_SIZE
    } else {
        plan.chunk_size
    } as usize;
    let object_prefix = KeyBuilder::object_prefix(type_id);
    let mut cursor = plan.cursor;

    loop {
        // Resume strictly AFTER the cursor (idempotency makes re-including it
        // harmless, but skipping it is cheaper).
        let start = if cursor == 0 {
            object_prefix.clone()
        } else {
            match cursor.checked_add(1) {
                Some(next) => KeyBuilder::object(type_id, next),
                // Cursor at u64::MAX — no possible key past it. Exhausted.
                None => break,
            }
        };

        // Process one chunk, retrying its commit on a WriteConflict by
        // re-snapshotting + re-scanning (the idempotency skip drops rows a
        // racing writer already shadowed). `None` = data exhausted; `Some` =
        // committed (carries the advanced plan + whether more chunks remain).
        let mut attempts = 0u32;
        let committed: Option<(MigrationPlan, bool)> = loop {
            let mut txn = storage.begin_txn();
            let snap = txn.snapshot();
            let chunk = storage.scan_chunk_raw(snap, &object_prefix, &start, chunk_size)?;
            let Some(high_water) = chunk.high_water.clone() else {
                // No key — live or tombstoned — past the cursor: data done.
                storage.abort(&mut txn);
                break None;
            };
            let more = chunk.more;
            // Advance the cursor to the tombstone-inclusive high-water mark so
            // a tombstone run longer than the chunk can't strand live keys.
            let next_cursor = object_id_from_key(&high_water);

            let mut puts: Vec<(Bytes, Bytes)> = Vec::with_capacity(chunk.live.len() + 1);
            let mut converted_this_chunk: u64 = 0;
            for (key, blob) in &chunk.live {
                let object_id = object_id_from_key(key);
                match convert_row_for_backfill(
                    object_id,
                    blob,
                    &plan.type_name,
                    &field_name,
                    &shadow_name,
                    &shadow_cv_name,
                    src_kind,
                    target_kind,
                    converter_version,
                    converter,
                    plan_id,
                ) {
                    Ok(Some(new_blob)) => {
                        puts.push((key.clone(), new_blob));
                        converted_this_chunk += 1;
                    }
                    Ok(None) => {}
                    Err(e) => {
                        // Abort this chunk's uncommitted blobs (the cursor stays
                        // where the last committed chunk left it), park Failed
                        // keeping the cursor so resume continues converting.
                        storage.abort(&mut txn);
                        park_migration_failed_keep_cursors(storage, plan_id)?;
                        return Err(e);
                    }
                }
            }

            let mut plan_after = plan.clone();
            plan_after.cursor = next_cursor;
            plan_after.objects_converted =
                plan.objects_converted.saturating_add(converted_this_chunk);
            plan_after.status = MigrationStatus::Running;
            // Phase stays Converting throughout this loop.
            // CRASH-SAFE ORDER: object blobs FIRST, plan record LAST.
            puts.push((
                KeyBuilder::catalog_migration_plan(plan_id),
                encode_migration_plan(&plan_after),
            ));
            storage.put_batch(&mut txn, &puts)?;
            match storage.commit(&mut txn) {
                Ok(_) => break Some((plan_after, more)),
                Err(rhypedb_storage::Error::WriteConflict)
                    if attempts < WRITE_CONFLICT_RETRIES =>
                {
                    // Release the conflicted txn's snapshot before re-scanning,
                    // else each retry orphans a snapshot that pins the GC floor.
                    storage.abort(&mut txn);
                    attempts += 1;
                    continue; // re-snapshot + re-scan + re-skip already-shadowed
                }
                Err(e) => {
                    storage.abort(&mut txn);
                    return Err(EngineError::Storage(e));
                }
            }
        };

        match committed {
            None => break, // data exhausted
            Some((plan_after, more)) => {
                plan = plan_after;
                cursor = plan.cursor;
                // `!more` is the ONLY sound exhaustion signal (live.len() <
                // chunk cannot be — a tombstone run shrinks live below the cap).
                if !more {
                    break;
                }
            }
        }
    }

    Ok(())
}

/// Control byte for an in-flight parallel migration, shared (`Arc<AtomicU8>`)
/// across the driver + every partition worker; workers poll it BETWEEN chunks
/// (card 3/5).
pub(crate) mod migration_control {
    pub const RUN: u8 = 0;
    pub const PAUSE: u8 = 1;
    pub const CANCEL: u8 = 2;
}

/// Why a partition worker returned (card 3/5).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PartitionDriveOutcome {
    /// The partition's whole `[lo, hi)` range is converted (cursor `done`).
    Done,
    /// Stopped at a chunk boundary on a PAUSE signal — resumable from the cursor.
    Paused,
    /// Stopped at a chunk boundary on a CANCEL signal — resumable from the cursor.
    Cancelled,
    /// Card 4: the GLOBAL quarantine/error count crossed the cap — the worker
    /// committed its in-flight chunk (so the `c:Q:` rows + counts are durable)
    /// then stopped. The driver parks the plan `Failed` once.
    CapExceeded,
}

/// Back-fill `<field>__shadow` for ONE partition's contiguous object-id range
/// `[lo, hi)` (card 3/5). Mirrors `run_migration_chunks` but scans only its
/// range and advances its OWN `c:S:<plan><idx>` cursor — disjoint from every
/// other partition's keys AND from the `c:P:` plan record, so N workers never
/// WriteConflict with each other on the hot path (only with a live foreground
/// writer touching a row in this range). Resumes from the persisted partition
/// cursor; polls `control` between chunks (pause/cancel stop at a chunk
/// boundary, leaving the partition resumable). On a conversion/data error it
/// aborts the in-flight chunk and returns the error WITHOUT parking the plan —
/// the driver joins all partitions then parks `Failed` once. Per-chunk commit
/// order `[o: blobs FIRST, c:S:<plan><idx> LAST]`; a torn tail drops only the
/// cursor advance and resume re-converts idempotently.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_migration_partition(
    storage: &LsmTree,
    plan_id: u64,
    type_id: u64,
    partition_idx: u8,
    lo: u64,
    hi: u64,
    type_name: &str,
    field_name: &str,
    src_kind: u8,
    target_kind: u8,
    converter_version: u32,
    chunk_size: u64,
    converter: &RegisteredConverter,
    control: &std::sync::atomic::AtomicU8,
    // Card 4: per-row failure policy, dry-run (count-only), the GLOBAL error
    // counter shared across all partitions (soft cap tripwire), the cap, and the
    // converter name recorded in `c:Q:` rows.
    error_policy: ErrorPolicy,
    dry_run: bool,
    error_counter: &std::sync::atomic::AtomicU64,
    quarantine_cap: u64,
    attempted_converter_name: &str,
    // Card 5: live event sink (per-chunk ChunkCompleted + a PartitionDone when
    // this run exhausts the partition's range). `None` → no publishing.
    events: Option<&crate::database::MigrationEventHub>,
) -> EngineResult<PartitionDriveOutcome> {
    use std::sync::atomic::Ordering;
    const WRITE_CONFLICT_RETRIES: u32 = 8;
    let publish = |ev: crate::database::MigrationEvent| {
        if let Some(hub) = events {
            hub.publish(ev);
        }
    };
    enum ChunkResult {
        Exhausted,
        // (advanced cursor, errors committed in THIS chunk).
        Committed(PartitionCursor, u64),
    }

    let shadow_name = format!("{field_name}__shadow");
    let shadow_cv_name = format!("{field_name}__shadow_cv");
    let chunk_size = if chunk_size == 0 {
        DEFAULT_MIGRATION_CHUNK_SIZE
    } else {
        chunk_size
    } as usize;
    let object_prefix = KeyBuilder::object_prefix(type_id);
    let cursor_key = KeyBuilder::catalog_partition_cursor(plan_id, partition_idx);
    let cursor_dbg = debug_key(&cursor_key);

    // Load this partition's persisted cursor (absent → start at `lo`).
    let mut pc = {
        let txn = storage.begin_txn();
        match storage.get(&txn, &cursor_key)? {
            Some(bytes) => decode_partition_cursor(&cursor_dbg, &bytes)?,
            None => PartitionCursor {
                cursor: 0,
                objects_converted: 0,
                errors: 0,
                done: false,
            },
        }
    };
    if pc.done {
        return Ok(PartitionDriveOutcome::Done);
    }

    loop {
        match control.load(Ordering::Relaxed) {
            migration_control::PAUSE => return Ok(PartitionDriveOutcome::Paused),
            migration_control::CANCEL => return Ok(PartitionDriveOutcome::Cancelled),
            _ => {}
        }

        // Resume strictly after the cursor, but never before `lo` (a fresh
        // cursor of 0 starts the scan at `lo`).
        let start_id = pc.cursor.max(lo.saturating_sub(1)).saturating_add(1);
        if start_id >= hi {
            // The whole [lo, hi) range is covered (incl. an empty partition where
            // lo >= hi) — mark done idempotently.
            if !pc.done {
                pc.done = true;
                let mut txn = storage.begin_txn();
                storage.put(&mut txn, &cursor_key, encode_partition_cursor(&pc))?;
                storage.commit(&mut txn)?;
            }
            publish(crate::database::MigrationEvent::PartitionDone {
                plan_id,
                partition_idx,
            });
            return Ok(PartitionDriveOutcome::Done);
        }
        let start = KeyBuilder::object(type_id, start_id);

        let mut attempts = 0u32;
        let result = loop {
            let mut txn = storage.begin_txn();
            let snap = txn.snapshot();
            let chunk = storage.scan_chunk_raw(snap, &object_prefix, &start, chunk_size)?;
            let Some(high_water) = chunk.high_water.clone() else {
                // No key past `start` in the WHOLE type prefix → range exhausted.
                storage.abort(&mut txn);
                break ChunkResult::Exhausted;
            };
            let more = chunk.more;
            let high_water_id = object_id_from_key(&high_water);

            let mut puts: Vec<(Bytes, Bytes)> = Vec::with_capacity(chunk.live.len() + 1);
            let mut converted_this_chunk: u64 = 0;
            let mut errors_this_chunk: u64 = 0;
            for (key, blob) in &chunk.live {
                let object_id = object_id_from_key(key);
                if object_id >= hi {
                    continue; // belongs to the next partition — never write it here
                }
                match convert_row_for_backfill(
                    object_id,
                    blob,
                    type_name,
                    field_name,
                    &shadow_name,
                    &shadow_cv_name,
                    src_kind,
                    target_kind,
                    converter_version,
                    converter,
                    plan_id,
                ) {
                    Ok(Some(new_blob)) => {
                        // Dry-run counts the convert but writes NO `o:` blob.
                        if !dry_run {
                            puts.push((key.clone(), new_blob));
                        }
                        converted_this_chunk += 1;
                    }
                    Ok(None) => {}
                    Err(e) => {
                        // A STRUCTURAL error (kind mismatch / converter-contract
                        // violation) or the Stop policy halts regardless: abort the
                        // chunk, propagate (the driver parks Failed keeping cursors).
                        if error_policy == ErrorPolicy::Stop || !is_policy_governed_error(&e) {
                            storage.abort(&mut txn);
                            return Err(e);
                        }
                        // SkipAndLog / Quarantine: count + continue. The errored row
                        // keeps its source value (NO shadow written) so cutover can
                        // leave it source-shape (SkipAndLog) or the operator triages
                        // it (Quarantine).
                        errors_this_chunk += 1;
                        if error_policy == ErrorPolicy::Quarantine && !dry_run {
                            let source_value =
                                single_field_value_blob(blob, field_name).unwrap_or_default();
                            puts.push((
                                KeyBuilder::catalog_quarantine(plan_id, object_id),
                                encode_quarantine_record(
                                    &source_value,
                                    now_unix_millis(),
                                    &e.to_string(),
                                    attempted_converter_name,
                                ),
                            ));
                        }
                    }
                }
            }

            // Termination is decided AFTER the commit, not as a pre-loop guard:
            // done once the type is exhausted OR the scan reached/passed `hi`.
            // The cursor never advances past `hi - 1` (the next partition owns
            // ids >= hi), so resume can't re-scan into the neighbour's range.
            let done = !more || high_water_id >= hi;
            let next_cursor = high_water_id.min(hi - 1);
            let pc_after = PartitionCursor {
                cursor: next_cursor,
                objects_converted: pc.objects_converted.saturating_add(converted_this_chunk),
                // errors are committed atomically with the cursor (and the
                // `o:`/`c:Q:` puts) so a torn/conflicted chunk drops them too —
                // re-scan recomputes idempotently.
                errors: pc.errors.saturating_add(errors_this_chunk),
                done,
            };
            puts.push((cursor_key.clone(), encode_partition_cursor(&pc_after)));
            storage.put_batch(&mut txn, &puts)?;
            match storage.commit(&mut txn) {
                Ok(_) => break ChunkResult::Committed(pc_after, errors_this_chunk),
                Err(rhypedb_storage::Error::WriteConflict)
                    if attempts < WRITE_CONFLICT_RETRIES =>
                {
                    storage.abort(&mut txn);
                    attempts += 1;
                    continue;
                }
                Err(e) => {
                    storage.abort(&mut txn);
                    return Err(EngineError::Storage(e));
                }
            }
        };

        match result {
            ChunkResult::Exhausted => {
                pc.done = true;
                let mut txn = storage.begin_txn();
                storage.put(&mut txn, &cursor_key, encode_partition_cursor(&pc))?;
                storage.commit(&mut txn)?;
                publish(crate::database::MigrationEvent::PartitionDone {
                    plan_id,
                    partition_idx,
                });
                return Ok(PartitionDriveOutcome::Done);
            }
            ChunkResult::Committed(pc_after, errs) => {
                pc = pc_after;
                // Card 5: a chunk is durable — emit progress (cursor + count).
                publish(crate::database::MigrationEvent::ChunkCompleted {
                    plan_id,
                    partition_idx,
                    cursor: pc.cursor,
                    objects_converted: pc.objects_converted,
                });
                // Roll this chunk's (now durable) errors into the GLOBAL counter
                // AFTER the commit, so a WriteConflict re-scan never double-adds.
                if errs > 0 {
                    error_counter.fetch_add(errs, Ordering::SeqCst);
                }
                // Soft cap tripwire — stop (the in-flight chunk is already durable)
                // once the GLOBAL error count crosses the cap; the driver parks Failed.
                if error_policy != ErrorPolicy::Stop
                    && error_counter.load(Ordering::SeqCst) > quarantine_cap
                {
                    return Ok(PartitionDriveOutcome::CapExceeded);
                }
                if pc.done {
                    publish(crate::database::MigrationEvent::PartitionDone {
                        plan_id,
                        partition_idx,
                    });
                    return Ok(PartitionDriveOutcome::Done);
                }
            }
        }
    }
}
