//! Encoding and decoding catalog rows: id-entries with their TLV body,
//! counters, the initialized marker, the format version, and the rename and
//! type-change history chains.

use crate::error::{CatalogError, EngineError, EngineResult};
use bytes::Bytes;

use super::*;

// =====================================================================
// ENCODING / DECODING
// =====================================================================

pub(super) fn encode_id_entry(entry: &IdEntry) -> Bytes {
    let mut body: Vec<u8> = Vec::with_capacity(64);
    write_tlv(&mut body, TLV_ID, &entry.id.to_be_bytes());
    write_tlv(&mut body, TLV_ASSIGNED_AT, &entry.assigned_at.to_be_bytes());
    write_tlv(&mut body, TLV_ASSIGNED_BY, &[entry.assigned_by]);
    write_tlv(&mut body, TLV_KIND, &[entry.kind]);

    // Tombstone TLVs are only written when `status == Tombstoned`. A
    // live entry under v2 is byte-identical to a v1 entry, preserving
    // the digest fast-path for DBs that never shrink.
    if entry.status == TombstoneStatus::Tombstoned {
        write_tlv(&mut body, TLV_STATUS, &[STATUS_TOMBSTONED]);
        if let Some(ms) = entry.retired_at_ms {
            write_tlv(&mut body, TLV_RETIRED_AT_MS, &ms.to_be_bytes());
        }
        if let Some(reason) = entry.retired_reason {
            let reason_byte = match reason {
                RetireReason::ExplicitShrink => REASON_EXPLICIT_SHRINK,
                RetireReason::CascadeParentRetired => REASON_CASCADE_PARENT_RETIRED,
            };
            write_tlv(&mut body, TLV_RETIRED_REASON, &[reason_byte]);
        }
    }

    // Rename TLVs are only written when the row has a non-empty rename
    // chain. A never-renamed entry under v3 is byte-identical to a v2
    // entry, preserving the digest fast-path for DBs that never rename.
    if !entry.previous_names.is_empty() {
        let mut chain_buf: Vec<u8> = Vec::with_capacity(entry.previous_names.len() * 32);
        debug_assert!(entry.previous_names.len() <= MAX_RENAME_HISTORY);
        chain_buf.push(entry.previous_names.len() as u8);
        for r in &entry.previous_names {
            chain_buf.extend_from_slice(&(r.from.len() as u16).to_be_bytes());
            chain_buf.extend_from_slice(r.from.as_bytes());
            chain_buf.extend_from_slice(&(r.to.len() as u16).to_be_bytes());
            chain_buf.extend_from_slice(r.to.as_bytes());
            chain_buf.extend_from_slice(&r.wall_time_unix_ms.to_be_bytes());
        }
        write_tlv(&mut body, TLV_PREVIOUS_NAMES, &chain_buf);
        if let Some(ms) = entry.last_renamed_at_ms {
            write_tlv(&mut body, TLV_LAST_RENAMED_AT_MS, &ms.to_be_bytes());
        }
    }

    // Type-change TLVs only written when the row has a non-empty
    // type-change chain. A never-migrated field under v4 is byte-
    // identical to a v3 entry — the digest fast-path stays hot.
    if !entry.type_change_history.is_empty() {
        let mut chain_buf: Vec<u8> =
            Vec::with_capacity(1 + entry.type_change_history.len() * 10);
        debug_assert!(entry.type_change_history.len() <= MAX_TYPE_CHANGE_HISTORY);
        chain_buf.push(entry.type_change_history.len() as u8);
        for r in &entry.type_change_history {
            chain_buf.push(r.from_kind);
            chain_buf.push(r.to_kind);
            chain_buf.extend_from_slice(&r.wall_time_unix_ms.to_be_bytes());
        }
        write_tlv(&mut body, TLV_TYPE_CHANGE_HISTORY, &chain_buf);
        if let Some(ms) = entry.last_type_change_at_ms {
            write_tlv(&mut body, TLV_LAST_TYPE_CHANGE_AT_MS, &ms.to_be_bytes());
        }
    }

    for (tag, value) in &entry.unknown_tlvs {
        write_tlv(&mut body, *tag, value);
    }
    debug_assert!(body.len() <= u16::MAX as usize);

    let mut out: Vec<u8> = Vec::with_capacity(4 + body.len());
    out.push(RECORD_FORMAT_V1);
    out.push(KIND_ID_ENTRY);
    out.extend_from_slice(&(body.len() as u16).to_be_bytes());
    out.extend_from_slice(&body);
    Bytes::from(out)
}

pub(super) fn write_tlv(out: &mut Vec<u8>, tag: u8, value: &[u8]) {
    out.push(tag);
    out.extend_from_slice(&(value.len() as u16).to_be_bytes());
    out.extend_from_slice(value);
}

pub(super) fn decode_id_entry(key_debug: &str, bytes: &[u8]) -> EngineResult<IdEntry> {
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
        KIND_ID_ENTRY => {}
        KIND_COUNTER | KIND_MARKER | KIND_MIGRATION_PLAN => {
            return Err(EngineError::Catalog(CatalogError::WrongValueKind {
                key_debug: key_debug.into(),
                expected: "IdEntry",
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

    let mut id: Option<u64> = None;
    let mut assigned_at: Option<u64> = None;
    let mut assigned_by: Option<u8> = None;
    let mut kind: Option<u8> = None;
    let mut status: TombstoneStatus = TombstoneStatus::Live;
    let mut retired_at_ms: Option<u64> = None;
    let mut retired_reason: Option<RetireReason> = None;
    let mut previous_names: Vec<RenameRecord> = Vec::new();
    let mut last_renamed_at_ms: Option<u64> = None;
    let mut type_change_history: Vec<TypeChangeRecord> = Vec::new();
    let mut last_type_change_at_ms: Option<u64> = None;
    let mut unknown_tlvs: Vec<(u8, Bytes)> = Vec::new();
    let mut seen_tags: u128 = 0; // bitset for duplicate detection (tags are u8)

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
            TLV_ID => {
                if value.len() != 8 {
                    return Err(EngineError::Catalog(CatalogError::Truncated {
                        key_debug: key_debug.into(),
                        len: value.len(),
                        min: 8,
                    }));
                }
                id = Some(u64::from_be_bytes(value.try_into().unwrap()));
            }
            TLV_ASSIGNED_AT => {
                if value.len() != 8 {
                    return Err(EngineError::Catalog(CatalogError::Truncated {
                        key_debug: key_debug.into(),
                        len: value.len(),
                        min: 8,
                    }));
                }
                assigned_at = Some(u64::from_be_bytes(value.try_into().unwrap()));
            }
            TLV_ASSIGNED_BY => {
                if value.len() != 1 {
                    return Err(EngineError::Catalog(CatalogError::Truncated {
                        key_debug: key_debug.into(),
                        len: value.len(),
                        min: 1,
                    }));
                }
                assigned_by = Some(value[0]);
            }
            TLV_KIND => {
                if value.len() != 1 {
                    return Err(EngineError::Catalog(CatalogError::Truncated {
                        key_debug: key_debug.into(),
                        len: value.len(),
                        min: 1,
                    }));
                }
                kind = Some(value[0]);
            }
            TLV_STATUS => {
                if value.len() != 1 {
                    return Err(EngineError::Catalog(CatalogError::Truncated {
                        key_debug: key_debug.into(),
                        len: value.len(),
                        min: 1,
                    }));
                }
                status = match value[0] {
                    STATUS_LIVE => TombstoneStatus::Live,
                    STATUS_TOMBSTONED => TombstoneStatus::Tombstoned,
                    other => {
                        return Err(EngineError::Catalog(
                            CatalogError::UnknownTombstoneStatus {
                                row: key_debug.into(),
                                status: other,
                            },
                        ));
                    }
                };
            }
            TLV_RETIRED_AT_MS => {
                if value.len() != 8 {
                    return Err(EngineError::Catalog(CatalogError::Truncated {
                        key_debug: key_debug.into(),
                        len: value.len(),
                        min: 8,
                    }));
                }
                retired_at_ms = Some(u64::from_be_bytes(value.try_into().unwrap()));
            }
            TLV_RETIRED_REASON => {
                if value.len() != 1 {
                    return Err(EngineError::Catalog(CatalogError::Truncated {
                        key_debug: key_debug.into(),
                        len: value.len(),
                        min: 1,
                    }));
                }
                retired_reason = Some(match value[0] {
                    REASON_EXPLICIT_SHRINK => RetireReason::ExplicitShrink,
                    REASON_CASCADE_PARENT_RETIRED => RetireReason::CascadeParentRetired,
                    other => {
                        return Err(EngineError::Catalog(
                            CatalogError::UnknownRetireReason {
                                row: key_debug.into(),
                                reason: other,
                            },
                        ));
                    }
                });
            }
            TLV_PREVIOUS_NAMES => {
                previous_names = decode_rename_chain(key_debug, value)?;
            }
            TLV_LAST_RENAMED_AT_MS => {
                if value.len() != 8 {
                    return Err(EngineError::Catalog(CatalogError::Truncated {
                        key_debug: key_debug.into(),
                        len: value.len(),
                        min: 8,
                    }));
                }
                last_renamed_at_ms = Some(u64::from_be_bytes(value.try_into().unwrap()));
            }
            TLV_TYPE_CHANGE_HISTORY => {
                type_change_history = decode_type_change_chain(key_debug, value)?;
            }
            TLV_LAST_TYPE_CHANGE_AT_MS => {
                if value.len() != 8 {
                    return Err(EngineError::Catalog(CatalogError::Truncated {
                        key_debug: key_debug.into(),
                        len: value.len(),
                        min: 8,
                    }));
                }
                last_type_change_at_ms =
                    Some(u64::from_be_bytes(value.try_into().unwrap()));
            }
            other => {
                unknown_tlvs.push((other, Bytes::copy_from_slice(value)));
            }
        }
    }

    let id = id.ok_or_else(|| {
        EngineError::Catalog(CatalogError::MissingRequiredTlv {
            key_debug: key_debug.into(),
            tag: TLV_ID,
        })
    })?;
    let assigned_at = assigned_at.ok_or_else(|| {
        EngineError::Catalog(CatalogError::MissingRequiredTlv {
            key_debug: key_debug.into(),
            tag: TLV_ASSIGNED_AT,
        })
    })?;
    let assigned_by = assigned_by.ok_or_else(|| {
        EngineError::Catalog(CatalogError::MissingRequiredTlv {
            key_debug: key_debug.into(),
            tag: TLV_ASSIGNED_BY,
        })
    })?;
    let kind = kind.ok_or_else(|| {
        EngineError::Catalog(CatalogError::MissingRequiredTlv {
            key_debug: key_debug.into(),
            tag: TLV_KIND,
        })
    })?;

    // Internal-consistency check: a Tombstoned row MUST carry
    // retired_at_ms and retired_reason. Encoders only produce that
    // combination together; a missing one indicates either external
    // tampering or a torn write that landed the status but not the
    // payload. Refuse rather than guess.
    if status == TombstoneStatus::Tombstoned {
        if retired_at_ms.is_none() {
            return Err(EngineError::Catalog(CatalogError::MissingRequiredTlv {
                key_debug: key_debug.into(),
                tag: TLV_RETIRED_AT_MS,
            }));
        }
        if retired_reason.is_none() {
            return Err(EngineError::Catalog(CatalogError::MissingRequiredTlv {
                key_debug: key_debug.into(),
                tag: TLV_RETIRED_REASON,
            }));
        }
    }

    Ok(IdEntry {
        id,
        assigned_at,
        assigned_by,
        kind,
        status,
        retired_at_ms,
        retired_reason,
        previous_names,
        last_renamed_at_ms,
        type_change_history,
        last_type_change_at_ms,
        unknown_tlvs,
    })
}

pub(super) fn encode_counter(value: u64) -> Bytes {
    let mut out: Vec<u8> = Vec::with_capacity(10);
    out.push(RECORD_FORMAT_V1);
    out.push(KIND_COUNTER);
    out.extend_from_slice(&value.to_be_bytes());
    Bytes::from(out)
}

pub(super) fn decode_counter(key_debug: &str, bytes: &[u8]) -> EngineResult<u64> {
    if bytes.len() < 10 {
        return Err(EngineError::Catalog(CatalogError::Truncated {
            key_debug: key_debug.into(),
            len: bytes.len(),
            min: 10,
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
    if bytes[1] != KIND_COUNTER {
        return Err(EngineError::Catalog(CatalogError::WrongValueKind {
            key_debug: key_debug.into(),
            expected: "Counter",
            got_tag: bytes[1],
        }));
    }
    let mut buf = [0u8; 8];
    buf.copy_from_slice(&bytes[2..10]);
    Ok(u64::from_be_bytes(buf))
}

pub(super) fn encode_marker(now_ms: u64) -> Bytes {
    let mut out: Vec<u8> = Vec::with_capacity(10);
    out.push(RECORD_FORMAT_V1);
    out.push(KIND_MARKER);
    out.extend_from_slice(&now_ms.to_be_bytes());
    Bytes::from(out)
}

pub(super) fn encode_format_version(v: u64) -> Bytes {
    Bytes::copy_from_slice(&v.to_be_bytes())
}

pub(super) fn decode_format_version(key_debug: &str, bytes: &[u8]) -> EngineResult<u64> {
    if bytes.len() != 8 {
        return Err(EngineError::Catalog(CatalogError::Truncated {
            key_debug: key_debug.into(),
            len: bytes.len(),
            min: 8,
        }));
    }
    let mut buf = [0u8; 8];
    buf.copy_from_slice(bytes);
    Ok(u64::from_be_bytes(buf))
}

pub(super) fn decode_rename_chain(key_debug: &str, value: &[u8]) -> EngineResult<Vec<RenameRecord>> {
    if value.is_empty() {
        return Err(EngineError::Catalog(CatalogError::Truncated {
            key_debug: key_debug.into(),
            len: 0,
            min: 1,
        }));
    }
    let count = value[0] as usize;
    if count == 0 {
        return Err(EngineError::Catalog(CatalogError::EmptyRenameChain {
            row: key_debug.into(),
        }));
    }
    if count > MAX_RENAME_HISTORY {
        return Err(EngineError::Catalog(CatalogError::RenameChainOverCap {
            row: key_debug.into(),
            count,
            cap: MAX_RENAME_HISTORY,
        }));
    }
    let mut chain = Vec::with_capacity(count);
    let mut cur = 1;
    for _ in 0..count {
        if value.len() - cur < 2 {
            return Err(EngineError::Catalog(CatalogError::Truncated {
                key_debug: key_debug.into(),
                len: value.len(),
                min: cur + 2,
            }));
        }
        let from_len = u16::from_be_bytes([value[cur], value[cur + 1]]) as usize;
        cur += 2;
        if value.len() - cur < from_len {
            return Err(EngineError::Catalog(CatalogError::Truncated {
                key_debug: key_debug.into(),
                len: value.len(),
                min: cur + from_len,
            }));
        }
        let from = std::str::from_utf8(&value[cur..cur + from_len])
            .map_err(|_| {
                EngineError::Catalog(CatalogError::MalformedKey {
                    key_debug: key_debug.into(),
                })
            })?
            .to_string();
        cur += from_len;

        if value.len() - cur < 2 {
            return Err(EngineError::Catalog(CatalogError::Truncated {
                key_debug: key_debug.into(),
                len: value.len(),
                min: cur + 2,
            }));
        }
        let to_len = u16::from_be_bytes([value[cur], value[cur + 1]]) as usize;
        cur += 2;
        if value.len() - cur < to_len {
            return Err(EngineError::Catalog(CatalogError::Truncated {
                key_debug: key_debug.into(),
                len: value.len(),
                min: cur + to_len,
            }));
        }
        let to = std::str::from_utf8(&value[cur..cur + to_len])
            .map_err(|_| {
                EngineError::Catalog(CatalogError::MalformedKey {
                    key_debug: key_debug.into(),
                })
            })?
            .to_string();
        cur += to_len;

        if value.len() - cur < 8 {
            return Err(EngineError::Catalog(CatalogError::Truncated {
                key_debug: key_debug.into(),
                len: value.len(),
                min: cur + 8,
            }));
        }
        let wall_time_unix_ms =
            u64::from_be_bytes(value[cur..cur + 8].try_into().unwrap());
        cur += 8;

        chain.push(RenameRecord {
            from,
            to,
            wall_time_unix_ms,
        });
    }
    Ok(chain)
}

pub(super) fn decode_type_change_chain(
    key_debug: &str,
    value: &[u8],
) -> EngineResult<Vec<TypeChangeRecord>> {
    if value.is_empty() {
        return Err(EngineError::Catalog(CatalogError::Truncated {
            key_debug: key_debug.into(),
            len: 0,
            min: 1,
        }));
    }
    let count = value[0] as usize;
    if count == 0 {
        return Err(EngineError::Catalog(CatalogError::EmptyTypeChangeChain {
            row: key_debug.into(),
        }));
    }
    if count > MAX_TYPE_CHANGE_HISTORY {
        return Err(EngineError::Catalog(CatalogError::TypeChangeChainOverCap {
            row: key_debug.into(),
            count,
            cap: MAX_TYPE_CHANGE_HISTORY,
        }));
    }
    let needed = 1 + count * 10;
    if value.len() < needed {
        return Err(EngineError::Catalog(CatalogError::Truncated {
            key_debug: key_debug.into(),
            len: value.len(),
            min: needed,
        }));
    }
    let mut chain = Vec::with_capacity(count);
    let mut cur = 1;
    for _ in 0..count {
        let from_kind = value[cur];
        let to_kind = value[cur + 1];
        let wall_time_unix_ms =
            u64::from_be_bytes(value[cur + 2..cur + 10].try_into().unwrap());
        cur += 10;
        chain.push(TypeChangeRecord {
            from_kind,
            to_kind,
            wall_time_unix_ms,
        });
    }
    Ok(chain)
}
