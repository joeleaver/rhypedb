//! The quarantine sidecar (`c:Q:`): its record codec, quarantining rows a
//! converter can't convert under [`ErrorPolicy::Quarantine`], the cutover gate,
//! retrying and clearing quarantined rows.

use crate::error::{CatalogError, EngineError, EngineResult};
use bytes::Bytes;
use rhypedb_storage::key::KeyBuilder;
use rhypedb_storage::lsm::LsmTree;

use super::*;

// =====================================================================
// Quarantine sidecar (`c:Q:<plan><object_id>`, card 4/5)
// =====================================================================

/// Cap on the stored converter error message (bytes). Keeps a runaway error
/// string from bloating the sidecar; the operator gets the gist.
pub(super) const MAX_QUARANTINE_ERROR_MSG: usize = 1024;

/// A decoded quarantine record. `source_value` is the serialized 1-field
/// `FieldMap` `{field_name: <source value>}` (reuses the object codec) so a
/// retry can recover the exact value the converter choked on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct QuarantineRecord {
    pub source_value: Bytes,
    pub errored_at_ms: u64,
    pub error_msg: String,
    pub attempted_converter_name: String,
}

/// Framed layout: `[fmt][KIND_QUARANTINE][errored_at_ms u64 BE]
/// [source_value_len u32 BE][source_value][error_msg_len u16 BE][error_msg]
/// [converter_name_len u16 BE][converter_name]`. The error message is truncated
/// to `MAX_QUARANTINE_ERROR_MSG` bytes (on a char boundary).
pub(super) fn encode_quarantine_record(
    source_value: &[u8],
    errored_at_ms: u64,
    error_msg: &str,
    attempted_converter_name: &str,
) -> Bytes {
    let mut msg = error_msg;
    if msg.len() > MAX_QUARANTINE_ERROR_MSG {
        // Truncate on a UTF-8 char boundary at or below the cap.
        let mut end = MAX_QUARANTINE_ERROR_MSG;
        while end > 0 && !msg.is_char_boundary(end) {
            end -= 1;
        }
        msg = &msg[..end];
    }
    let cname = attempted_converter_name.as_bytes();
    let mut out =
        Vec::with_capacity(2 + 8 + 4 + source_value.len() + 2 + msg.len() + 2 + cname.len());
    out.push(RECORD_FORMAT_V1);
    out.push(KIND_QUARANTINE);
    out.extend_from_slice(&errored_at_ms.to_be_bytes());
    out.extend_from_slice(&(source_value.len() as u32).to_be_bytes());
    out.extend_from_slice(source_value);
    out.extend_from_slice(&(msg.len() as u16).to_be_bytes());
    out.extend_from_slice(msg.as_bytes());
    out.extend_from_slice(&(cname.len() as u16).to_be_bytes());
    out.extend_from_slice(cname);
    Bytes::from(out)
}

pub(crate) fn decode_quarantine_record(
    key_debug: &str,
    bytes: &[u8],
) -> EngineResult<QuarantineRecord> {
    let malformed = |reason: &'static str| {
        EngineError::Catalog(CatalogError::MalformedMigrationPlan {
            row: key_debug.into(),
            reason,
        })
    };
    if bytes.len() < 2 + 8 + 4 {
        return Err(malformed("quarantine record too short"));
    }
    if bytes[0] != RECORD_FORMAT_V1 {
        return Err(EngineError::Catalog(CatalogError::UnsupportedRecordFormat {
            row: key_debug.into(),
            got: bytes[0],
            max_supported: RECORD_FORMAT_V1,
        }));
    }
    if bytes[1] != KIND_QUARANTINE {
        return Err(EngineError::Catalog(CatalogError::WrongValueKind {
            key_debug: key_debug.into(),
            expected: "QuarantineRecord",
            got_tag: bytes[1],
        }));
    }
    let errored_at_ms = u64::from_be_bytes(bytes[2..10].try_into().unwrap());
    let mut cur = 10;
    let mut read_lp = |width: usize| -> EngineResult<&[u8]> {
        if bytes.len() - cur < width {
            return Err(malformed("quarantine length-prefix truncated"));
        }
        let n = match width {
            4 => u32::from_be_bytes(bytes[cur..cur + 4].try_into().unwrap()) as usize,
            2 => u16::from_be_bytes(bytes[cur..cur + 2].try_into().unwrap()) as usize,
            _ => unreachable!(),
        };
        cur += width;
        if bytes.len() - cur < n {
            return Err(malformed("quarantine field truncated"));
        }
        let s = &bytes[cur..cur + n];
        cur += n;
        Ok(s)
    };
    let source_value = Bytes::copy_from_slice(read_lp(4)?);
    let error_msg = std::str::from_utf8(read_lp(2)?)
        .map_err(|_| malformed("quarantine error_msg not utf-8"))?
        .to_string();
    let attempted_converter_name = std::str::from_utf8(read_lp(2)?)
        .map_err(|_| malformed("quarantine converter_name not utf-8"))?
        .to_string();
    Ok(QuarantineRecord {
        source_value,
        errored_at_ms,
        error_msg,
        attempted_converter_name,
    })
}

/// Serialize a single field's value as a 1-entry `FieldMap` blob (reusing the
/// object codec) so the quarantine sidecar can store + later recover the exact
/// source value the converter failed on. Returns `None` if the field is absent.
pub(super) fn single_field_value_blob(blob: &[u8], field_name: &str) -> Option<Bytes> {
    let fields = crate::object::deserialize_fields(blob);
    let value = fields.get(field_name)?.clone();
    let mut one = crate::object::FieldMap::new();
    one.insert(field_name.to_string(), value);
    Some(crate::object::serialize_fields(&one))
}

/// True for the ONE per-row error class governed by `ErrorPolicy` — a converter
/// that returned `Err` on an otherwise-valid row. A structural
/// `MigrationRowUnexpectedKind` (on-disk vs catalog kind disagreement) or
/// `FieldTypeChangeConverterReturnedWrongKind` (converter-contract violation)
/// signals a setup/programming defect, not a bad row, and ALWAYS halts.
pub(super) fn is_policy_governed_error(e: &EngineError) -> bool {
    matches!(
        e,
        EngineError::Catalog(CatalogError::FieldTypeChangeConverterFailed { .. })
    )
}

/// Would the cutover still treat this object's migrating field as an UNCONVERTED
/// source row (card 4)? True iff the source is present, at `src_kind`, AND has no
/// current-version `<field>__shadow`. A row whose field became Null/target-kind,
/// or which gained a current shadow (via the double-write hook self-healing it,
/// or `retry_quarantined`), is RESOLVED. Mirrors `run_cutover`'s own per-row
/// decision so the quarantine gate and the cutover agree.
fn quarantine_unresolved(
    blob: &[u8],
    field_name: &str,
    src_kind: u8,
    target_kind: u8,
    converter_version: u32,
) -> bool {
    let fields = crate::object::deserialize_fields(blob);
    let Some(value) = fields.get(field_name) else {
        return false; // field absent → cutover skips it
    };
    let got = value_to_kind_byte(value);
    if got == target_kind || got == kind_byte::UNSET {
        return false; // already target / Null → resolved
    }
    if got != src_kind {
        return false; // some other kind — not a clean src row (cutover handles separately)
    }
    // Source still at src_kind: resolved IFF a current-version shadow exists.
    let shadow_name = format!("{field_name}__shadow");
    let shadow_cv_name = format!("{field_name}__shadow_cv");
    let has_current_shadow = fields.contains_key(&shadow_name)
        && matches!(
            fields.get(&shadow_cv_name),
            Some(crate::object::Value::U32(v)) if *v == converter_version
        );
    !has_current_shadow
}

/// The cutover error gate (card 4): how many of a plan's quarantine rows are
/// still UNRESOLVED, after reaping the resolved ones? Returns `0` for any policy
/// other than `Quarantine` (Stop never reaches cutover with errors; SkipAndLog's
/// errored rows are accepted as source-shape). For `Quarantine` it scans
/// `c:Q:<plan>`, and for each row checks the LIVE object blob: a row whose object
/// gained a current shadow (the double-write hook self-healed it, or
/// `retry_quarantined` ran) is RESOLVED — DELETE its now-stale sidecar — and one
/// still source-at-src-no-shadow is UNRESOLVED. So the gate self-corrects against
/// hook self-heals instead of trusting a free-running counter. Caller holds
/// `migration_lock.write()` (no concurrent `c:Q:`/blob writer).
pub(crate) fn cutover_quarantine_gate(
    storage: &LsmTree,
    plan: &MigrationPlan,
    type_id: u64,
) -> EngineResult<u64> {
    if plan.error_policy != ErrorPolicy::Quarantine {
        return Ok(0);
    }
    let prefix = KeyBuilder::catalog_quarantine_plan_prefix(plan.plan_id);
    let mut txn = storage.begin_txn();
    let snap = txn.snapshot();
    let rows = storage.scan_prefix_at(snap, &prefix)?;
    let mut unresolved = 0u64;
    let mut resolved_keys: Vec<Bytes> = Vec::new();
    for (qkey, _) in rows {
        let object_id = object_id_from_key(&qkey);
        let obj_key = KeyBuilder::object(type_id, object_id);
        let is_unresolved = match storage.get_at(snap, &obj_key)? {
            None => false, // object deleted → nothing to convert → resolved
            Some(blob) => quarantine_unresolved(
                &blob,
                &plan.field_name,
                plan.src_kind,
                plan.target_kind,
                plan.converter_version,
            ),
        };
        if is_unresolved {
            unresolved += 1;
        } else {
            resolved_keys.push(qkey);
        }
    }
    if resolved_keys.is_empty() {
        storage.abort(&mut txn);
    } else {
        storage.delete_batch(&mut txn, &resolved_keys)?;
        storage.commit(&mut txn)?;
    }
    Ok(unresolved)
}

/// Re-run a (now-fixed) converter over the named quarantine rows (card 4).
/// For each `object_id`: if there is no `c:Q:` row it is already resolved
/// (skip, not counted); otherwise re-read the LIVE object blob and run
/// `new_converter` via the shared `convert_row_for_backfill` — which is
/// idempotent (a row the double-write hook already shadowed at the current
/// version yields `Ok(None)`, so the hook's write wins) — writing the shadow on
/// success and DELETING the `c:Q:` row. A row whose converter still fails keeps
/// its `c:Q:` row (not counted). Returns the count of rows newly resolved.
/// Caller holds `migration_lock.write()` so this serializes against the
/// read-locked hook + `run_cutover` (no last-write-wins blob clobber). Does NOT
/// change `plan.error_count` (a historical count; the cutover gate reads the live
/// `c:Q:` state instead).
pub(crate) fn retry_quarantined(
    storage: &LsmTree,
    plan: &MigrationPlan,
    type_id: u64,
    ids: &[u64],
    new_converter: &RegisteredConverter,
) -> EngineResult<u64> {
    const WRITE_CONFLICT_RETRIES: u32 = 8;
    let field_name = &plan.field_name;
    let shadow_name = format!("{field_name}__shadow");
    let shadow_cv_name = format!("{field_name}__shadow_cv");
    let mut retried = 0u64;
    for &object_id in ids {
        let qkey = KeyBuilder::catalog_quarantine(plan.plan_id, object_id);
        let obj_key = KeyBuilder::object(type_id, object_id);
        let mut attempts = 0u32;
        let resolved = loop {
            let mut txn = storage.begin_txn();
            if storage.get(&txn, &qkey)?.is_none() {
                storage.abort(&mut txn); // no quarantine row → already resolved
                break false;
            }
            // Decide the write from the LIVE blob (absent object → just drop the
            // stale sidecar; else re-run the converter, idempotent vs a current shadow).
            let new_blob = match storage.get(&txn, &obj_key)? {
                None => None, // object deleted → nothing to convert; clear the sidecar
                Some(blob) => match convert_row_for_backfill(
                    object_id,
                    &blob,
                    &plan.type_name,
                    field_name,
                    &shadow_name,
                    &shadow_cv_name,
                    plan.src_kind,
                    plan.target_kind,
                    plan.converter_version,
                    new_converter,
                    plan.plan_id,
                ) {
                    Ok(Some(nb)) => Some(nb),  // converted → write shadow + clear sidecar
                    Ok(None) => None,          // already current/Null/target → clear sidecar
                    Err(_) => {
                        storage.abort(&mut txn); // still failing → keep the sidecar
                        break false;
                    }
                },
            };
            if let Some(nb) = new_blob {
                storage.put(&mut txn, &obj_key, nb)?;
            }
            storage.delete(&mut txn, &qkey)?;
            match storage.commit(&mut txn) {
                Ok(_) => break true,
                Err(rhypedb_storage::Error::WriteConflict) if attempts < WRITE_CONFLICT_RETRIES => {
                    storage.abort(&mut txn);
                    attempts += 1;
                    continue;
                }
                Err(e) => return Err(EngineError::Storage(e)),
            }
        };
        if resolved {
            retried += 1;
        }
    }
    Ok(retried)
}

/// Delete ALL of a plan's `c:Q:` rows (card 4) — the operator accepts that the
/// remaining quarantined rows stay source-shape; cutover will then leave them.
/// Returns the count deleted. Caller holds `migration_lock.write()`.
pub(crate) fn clear_quarantine(storage: &LsmTree, plan_id: u64) -> EngineResult<u64> {
    let mut txn = storage.begin_txn();
    let snap = txn.snapshot();
    let keys: Vec<Bytes> = storage
        .scan_prefix_at(snap, &KeyBuilder::catalog_quarantine_plan_prefix(plan_id))?
        .into_iter()
        .map(|(k, _)| k)
        .collect();
    let n = keys.len() as u64;
    if keys.is_empty() {
        storage.abort(&mut txn);
    } else {
        storage.delete_batch(&mut txn, &keys)?;
        storage.commit(&mut txn)?;
    }
    Ok(n)
}
