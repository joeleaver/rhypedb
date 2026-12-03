//! Encoding and decoding the migration-plan record (`c:P:`), the migration-id
//! counter, and the per-partition migration cursor (`c:S:`).

use crate::error::{CatalogError, EngineError, EngineResult};
use bytes::Bytes;
use rhypedb_storage::key::KeyBuilder;
use rhypedb_storage::lsm::LsmTree;

use super::*;

// =====================================================================
// Shadow-field migration plan codec + id allocation (card 1/5)
// =====================================================================

pub(super) fn encode_migration_plan(plan: &MigrationPlan) -> Bytes {
    let mut body: Vec<u8> = Vec::with_capacity(128);
    write_tlv(&mut body, TLV_MP_TYPE_NAME, plan.type_name.as_bytes());
    write_tlv(&mut body, TLV_MP_FIELD_NAME, plan.field_name.as_bytes());
    write_tlv(&mut body, TLV_MP_FIELD_ID, &plan.field_id.to_be_bytes());
    write_tlv(&mut body, TLV_MP_SRC_KIND, &[plan.src_kind]);
    write_tlv(&mut body, TLV_MP_TARGET_KIND, &[plan.target_kind]);
    write_tlv(&mut body, TLV_MP_STATUS, &[plan.status.to_byte()]);
    write_tlv(&mut body, TLV_MP_CURSOR, &plan.cursor.to_be_bytes());
    write_tlv(&mut body, TLV_MP_CHUNK_SIZE, &plan.chunk_size.to_be_bytes());
    write_tlv(&mut body, TLV_MP_CREATED_AT_MS, &plan.created_at_ms.to_be_bytes());
    write_tlv(&mut body, TLV_MP_CONVERTER_NAME, plan.converter_name.as_bytes());
    write_tlv(
        &mut body,
        TLV_MP_CONVERTER_VERSION,
        &plan.converter_version.to_be_bytes(),
    );
    write_tlv(
        &mut body,
        TLV_MP_OBJECTS_CONVERTED,
        &plan.objects_converted.to_be_bytes(),
    );
    // Card 2: phase + cutover cursor.
    write_tlv(&mut body, TLV_MP_PHASE, &[plan.phase.to_byte()]);
    write_tlv(
        &mut body,
        TLV_MP_CUTOVER_CURSOR,
        &plan.cutover_cursor.to_be_bytes(),
    );
    // Card 3: parallel degree (only when parallel) + id upper bound.
    if let Some(n) = plan.parallel_degree {
        write_tlv(&mut body, TLV_MP_PARALLEL_DEGREE, &[n]);
        write_tlv(
            &mut body,
            TLV_MP_ID_UPPER_BOUND,
            &plan.id_upper_bound.to_be_bytes(),
        );
    }
    // Card 4: error policy / dry-run / error count / quarantine cap (always
    // written; absent on a card-1/2/3 row → decode to Stop/false/0/default).
    write_tlv(&mut body, TLV_MP_ERROR_POLICY, &[plan.error_policy.to_byte()]);
    write_tlv(&mut body, TLV_MP_DRY_RUN, &[plan.dry_run as u8]);
    write_tlv(&mut body, TLV_MP_ERROR_COUNT, &plan.error_count.to_be_bytes());
    write_tlv(
        &mut body,
        TLV_MP_QUARANTINE_CAP,
        &plan.quarantine_cap.to_be_bytes(),
    );
    // Preserve forward-compat tags verbatim.
    for (tag, value) in &plan.unknown_tlvs {
        write_tlv(&mut body, *tag, value);
    }
    debug_assert!(body.len() <= u16::MAX as usize);

    let mut out: Vec<u8> = Vec::with_capacity(4 + body.len());
    out.push(RECORD_FORMAT_V1);
    out.push(KIND_MIGRATION_PLAN);
    out.extend_from_slice(&(body.len() as u16).to_be_bytes());
    out.extend_from_slice(&body);
    Bytes::from(out)
}

pub(super) fn decode_migration_plan(plan_id: u64, key_debug: &str, bytes: &[u8]) -> EngineResult<MigrationPlan> {
    if bytes.len() < 4 {
        return Err(EngineError::Catalog(CatalogError::Truncated {
            key_debug: key_debug.into(),
            len: bytes.len(),
            min: 4,
        }));
    }
    if bytes[0] != RECORD_FORMAT_V1 {
        return Err(EngineError::Catalog(
            CatalogError::UnsupportedRecordFormat {
                row: key_debug.into(),
                got: bytes[0],
                max_supported: RECORD_FORMAT_V1,
            },
        ));
    }
    match bytes[1] {
        KIND_MIGRATION_PLAN => {}
        KIND_ID_ENTRY | KIND_COUNTER | KIND_MARKER => {
            return Err(EngineError::Catalog(CatalogError::WrongValueKind {
                key_debug: key_debug.into(),
                expected: "MigrationPlan",
                got_tag: bytes[1],
            }));
        }
        other => {
            return Err(EngineError::Catalog(CatalogError::UnknownValueKind {
                key_debug: key_debug.into(),
                tag: other,
            }));
        }
    }
    let body_len = u16::from_be_bytes([bytes[2], bytes[3]]) as usize;
    if bytes.len() < 4 + body_len {
        return Err(EngineError::Catalog(CatalogError::Truncated {
            key_debug: key_debug.into(),
            len: bytes.len(),
            min: 4 + body_len,
        }));
    }
    let body = &bytes[4..4 + body_len];

    let mut type_name: Option<String> = None;
    let mut field_name: Option<String> = None;
    let mut field_id: Option<u64> = None;
    let mut src_kind: Option<u8> = None;
    let mut target_kind: Option<u8> = None;
    let mut status: Option<MigrationStatus> = None;
    let mut cursor: Option<u64> = None;
    let mut chunk_size: Option<u64> = None;
    let mut created_at_ms: Option<u64> = None;
    let mut converter_name: Option<String> = None;
    let mut converter_version: Option<u32> = None;
    let mut objects_converted: Option<u64> = None;
    let mut phase: Option<MigrationPhase> = None;
    let mut cutover_cursor: Option<u64> = None;
    let mut parallel_degree: Option<u8> = None;
    let mut id_upper_bound: Option<u64> = None;
    let mut error_policy: Option<ErrorPolicy> = None;
    let mut dry_run: Option<bool> = None;
    let mut error_count: Option<u64> = None;
    let mut quarantine_cap: Option<u64> = None;
    let mut unknown_tlvs: Vec<(u8, Bytes)> = Vec::new();
    let mut seen_tags: u128 = 0;

    let read_u64 = |value: &[u8]| -> EngineResult<u64> {
        if value.len() != 8 {
            return Err(EngineError::Catalog(CatalogError::Truncated {
                key_debug: key_debug.into(),
                len: value.len(),
                min: 8,
            }));
        }
        Ok(u64::from_be_bytes(value.try_into().unwrap()))
    };
    let read_u8 = |value: &[u8]| -> EngineResult<u8> {
        if value.len() != 1 {
            return Err(EngineError::Catalog(CatalogError::Truncated {
                key_debug: key_debug.into(),
                len: value.len(),
                min: 1,
            }));
        }
        Ok(value[0])
    };
    let read_str = |value: &[u8]| -> EngineResult<String> {
        std::str::from_utf8(value)
            .map(|s| s.to_string())
            .map_err(|_| {
                EngineError::Catalog(CatalogError::MalformedMigrationPlan {
                    row: key_debug.into(),
                    reason: "non-utf8 string TLV",
                })
            })
    };

    let mut cur = 0;
    while cur < body.len() {
        if body.len() - cur < 3 {
            return Err(EngineError::Catalog(CatalogError::Truncated {
                key_debug: key_debug.into(),
                len: bytes.len(),
                min: 4 + cur + 3,
            }));
        }
        let tag = body[cur];
        let len = u16::from_be_bytes([body[cur + 1], body[cur + 2]]) as usize;
        cur += 3;
        if body.len() - cur < len {
            return Err(EngineError::Catalog(CatalogError::Truncated {
                key_debug: key_debug.into(),
                len: bytes.len(),
                min: 4 + cur + len,
            }));
        }
        let value = &body[cur..cur + len];
        cur += len;

        if tag < 128 {
            let bit = 1u128 << tag;
            if seen_tags & bit != 0 {
                return Err(EngineError::Catalog(CatalogError::DuplicateTlv {
                    key_debug: key_debug.into(),
                    tag,
                }));
            }
            seen_tags |= bit;
        }

        match tag {
            TLV_MP_TYPE_NAME => type_name = Some(read_str(value)?),
            TLV_MP_FIELD_NAME => field_name = Some(read_str(value)?),
            TLV_MP_FIELD_ID => field_id = Some(read_u64(value)?),
            TLV_MP_SRC_KIND => src_kind = Some(read_u8(value)?),
            TLV_MP_TARGET_KIND => target_kind = Some(read_u8(value)?),
            TLV_MP_STATUS => {
                let b = read_u8(value)?;
                status = Some(MigrationStatus::from_byte(b).ok_or_else(|| {
                    EngineError::Catalog(CatalogError::UnknownMigrationStatus {
                        row: key_debug.into(),
                        status: b,
                    })
                })?);
            }
            TLV_MP_CURSOR => cursor = Some(read_u64(value)?),
            TLV_MP_CHUNK_SIZE => chunk_size = Some(read_u64(value)?),
            TLV_MP_CREATED_AT_MS => created_at_ms = Some(read_u64(value)?),
            TLV_MP_CONVERTER_NAME => converter_name = Some(read_str(value)?),
            TLV_MP_CONVERTER_VERSION => {
                if value.len() != 4 {
                    return Err(EngineError::Catalog(CatalogError::Truncated {
                        key_debug: key_debug.into(),
                        len: value.len(),
                        min: 4,
                    }));
                }
                converter_version = Some(u32::from_be_bytes(value.try_into().unwrap()));
            }
            TLV_MP_OBJECTS_CONVERTED => objects_converted = Some(read_u64(value)?),
            TLV_MP_PHASE => {
                let b = read_u8(value)?;
                phase = Some(MigrationPhase::from_byte(b).ok_or_else(|| {
                    EngineError::Catalog(CatalogError::MalformedMigrationPlan {
                        row: key_debug.into(),
                        reason: "unknown migration phase byte",
                    })
                })?);
            }
            TLV_MP_CUTOVER_CURSOR => cutover_cursor = Some(read_u64(value)?),
            TLV_MP_PARALLEL_DEGREE => {
                let n = read_u8(value)?;
                // Reject out-of-range degrees rather than decode a plan whose
                // partition math can't be reconstructed (fail closed).
                if n == 0 || n > MAX_PARALLEL_DEGREE {
                    return Err(EngineError::Catalog(CatalogError::MalformedMigrationPlan {
                        row: key_debug.into(),
                        reason: "parallel_degree out of range (1..=64)",
                    }));
                }
                parallel_degree = Some(n);
            }
            TLV_MP_ID_UPPER_BOUND => id_upper_bound = Some(read_u64(value)?),
            TLV_MP_ERROR_POLICY => {
                let b = read_u8(value)?;
                error_policy = Some(ErrorPolicy::from_byte(b).ok_or_else(|| {
                    EngineError::Catalog(CatalogError::MalformedMigrationPlan {
                        row: key_debug.into(),
                        reason: "unknown error policy byte",
                    })
                })?);
            }
            TLV_MP_DRY_RUN => dry_run = Some(read_u8(value)? != 0),
            TLV_MP_ERROR_COUNT => error_count = Some(read_u64(value)?),
            TLV_MP_QUARANTINE_CAP => quarantine_cap = Some(read_u64(value)?),
            other => unknown_tlvs.push((other, Bytes::copy_from_slice(value))),
        }
    }

    let require_tag = |tag: u8| {
        EngineError::Catalog(CatalogError::MissingRequiredTlv {
            key_debug: key_debug.into(),
            tag,
        })
    };
    Ok(MigrationPlan {
        plan_id,
        type_name: type_name.ok_or_else(|| require_tag(TLV_MP_TYPE_NAME))?,
        field_name: field_name.ok_or_else(|| require_tag(TLV_MP_FIELD_NAME))?,
        field_id: field_id.ok_or_else(|| require_tag(TLV_MP_FIELD_ID))?,
        src_kind: src_kind.ok_or_else(|| require_tag(TLV_MP_SRC_KIND))?,
        target_kind: target_kind.ok_or_else(|| require_tag(TLV_MP_TARGET_KIND))?,
        status: status.ok_or_else(|| require_tag(TLV_MP_STATUS))?,
        cursor: cursor.ok_or_else(|| require_tag(TLV_MP_CURSOR))?,
        chunk_size: chunk_size.ok_or_else(|| require_tag(TLV_MP_CHUNK_SIZE))?,
        created_at_ms: created_at_ms.ok_or_else(|| require_tag(TLV_MP_CREATED_AT_MS))?,
        converter_name: converter_name.ok_or_else(|| require_tag(TLV_MP_CONVERTER_NAME))?,
        converter_version: converter_version.ok_or_else(|| require_tag(TLV_MP_CONVERTER_VERSION))?,
        objects_converted: objects_converted.ok_or_else(|| require_tag(TLV_MP_OBJECTS_CONVERTED))?,
        // Card-1 rows have no phase/cutover TLV → default to the pre-card-2
        // semantics (Converting, cutover not started).
        phase: phase.unwrap_or(MigrationPhase::Converting),
        cutover_cursor: cutover_cursor.unwrap_or(0),
        // Card 3: absent → legacy single-worker plan (parallel_degree None,
        // id_upper_bound 0). `parallel_degree` presence is the discriminator.
        parallel_degree,
        id_upper_bound: id_upper_bound.unwrap_or(0),
        // Card 4: absent on a card-1/2/3 row → Stop / not-dry-run / 0 errors /
        // default cap.
        error_policy: error_policy.unwrap_or(ErrorPolicy::Stop),
        dry_run: dry_run.unwrap_or(false),
        error_count: error_count.unwrap_or(0),
        quarantine_cap: quarantine_cap.unwrap_or(DEFAULT_QUARANTINE_CAP),
        unknown_tlvs,
    })
}

/// Read the `c:N:M` migration-id counter within `txn`; absent ⇒ 0.
pub(super) fn read_migration_counter(
    storage: &LsmTree,
    txn: &rhypedb_storage::mvcc::Transaction,
) -> EngineResult<u64> {
    match storage.get(txn, &KeyBuilder::catalog_next_migration())? {
        Some(bytes) => decode_counter("c:N:M", &bytes),
        None => Ok(0),
    }
}

// =====================================================================
// Per-partition migration cursor (`c:S:<plan><idx>`, card 3/5)
// =====================================================================

/// One parallel backfill partition's durable progress. A worker advances ONLY
/// its own partition's cursor (disjoint `c:S:` key → no inter-worker conflict);
/// the plan-level aggregate is summed over partitions at finalize.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PartitionCursor {
    /// Highest `object_id` in this partition whose shadow is durably committed.
    /// `0` = not started; the worker resumes from `max(cursor + 1, lo)`.
    pub cursor: u64,
    /// Objects this partition has converted (observability + skew surfacing).
    pub objects_converted: u64,
    /// Card 4: rows in this partition whose converter FAILED under a non-Stop
    /// policy (SkipAndLog/Quarantine). Committed atomically with the cursor
    /// advance (same chunk batch), so a torn/conflicted chunk drops the count
    /// alongside its converts — a re-scan recomputes it idempotently (the
    /// re-scan-proof analogue of `objects_converted`, NOT a free-running counter).
    pub errors: u64,
    /// True once this partition's whole `[lo, hi)` range is exhausted.
    pub done: bool,
}

/// Fixed framed layout: `[RECORD_FORMAT_V1][KIND_PARTITION_CURSOR][cursor u64 BE]
/// [objects_converted u64 BE][errors u64 BE][done u8]` (card-4 v2; the card-3
/// 19-byte v1 is unshipped on this branch so there is no compat to keep). A torn
/// write decode-FAILS cleanly (wrong length / kind / done byte) rather than
/// silently misparsing the cursor.
pub(super) const PARTITION_CURSOR_LEN: usize = 2 + 8 + 8 + 8 + 1;

pub(super) fn encode_partition_cursor(pc: &PartitionCursor) -> Bytes {
    let mut out = Vec::with_capacity(PARTITION_CURSOR_LEN);
    out.push(RECORD_FORMAT_V1);
    out.push(KIND_PARTITION_CURSOR);
    out.extend_from_slice(&pc.cursor.to_be_bytes());
    out.extend_from_slice(&pc.objects_converted.to_be_bytes());
    out.extend_from_slice(&pc.errors.to_be_bytes());
    out.push(pc.done as u8);
    Bytes::from(out)
}

pub(crate) fn decode_partition_cursor(
    key_debug: &str,
    bytes: &[u8],
) -> EngineResult<PartitionCursor> {
    if bytes.len() != PARTITION_CURSOR_LEN {
        return Err(EngineError::Catalog(CatalogError::Truncated {
            key_debug: key_debug.into(),
            len: bytes.len(),
            min: PARTITION_CURSOR_LEN,
        }));
    }
    if bytes[0] != RECORD_FORMAT_V1 {
        return Err(EngineError::Catalog(CatalogError::UnsupportedRecordFormat {
            row: key_debug.into(),
            got: bytes[0],
            max_supported: RECORD_FORMAT_V1,
        }));
    }
    if bytes[1] != KIND_PARTITION_CURSOR {
        return Err(EngineError::Catalog(CatalogError::WrongValueKind {
            key_debug: key_debug.into(),
            expected: "PartitionCursor",
            got_tag: bytes[1],
        }));
    }
    let cursor = u64::from_be_bytes(bytes[2..10].try_into().unwrap());
    let objects_converted = u64::from_be_bytes(bytes[10..18].try_into().unwrap());
    let errors = u64::from_be_bytes(bytes[18..26].try_into().unwrap());
    let done = match bytes[26] {
        0 => false,
        1 => true,
        _ => {
            return Err(EngineError::Catalog(CatalogError::MalformedMigrationPlan {
                row: key_debug.into(),
                reason: "partition cursor done byte not in {0,1}",
            }));
        }
    };
    Ok(PartitionCursor {
        cursor,
        objects_converted,
        errors,
        done,
    })
}
