//! Small shared helpers: kind-byte mappings, qualified-name splitting, counter
//! bumps, identifier checks, the clock and key formatting for errors.

use crate::error::{CatalogError, EngineError, EngineResult};
use bytes::Bytes;
use rhypedb_schema::{FieldType, ScalarType};
use crate::time::{SystemTime, UNIX_EPOCH};

use super::*;

// =====================================================================
// HELPERS
// =====================================================================

/// Public wrapper so `Database::change_field_type` can convert the
/// caller's `FieldType` to the on-disk kind discriminant.
pub(crate) fn schema_kind_byte_public(ft: &FieldType) -> u8 {
    schema_kind_byte(ft)
}

/// Public wrapper for the on-disk kind-byte → human name mapping, so
/// `Database` can build typed migration errors without duplicating the table.
pub(crate) fn kind_name_public(k: u8) -> &'static str {
    kind_name(k)
}

/// Public wrapper so the card-2 double-write hook (in `database.rs`) can
/// validate that a converter's output matches the migration's target kind.
pub(crate) fn value_to_kind_byte_public(v: &crate::object::Value) -> u8 {
    value_to_kind_byte(v)
}

pub(super) fn schema_kind_byte(ft: &FieldType) -> u8 {
    use kind_byte::*;
    match ft {
        FieldType::Scalar(s) => match s {
            ScalarType::String => SCALAR_STRING,
            ScalarType::U32 => SCALAR_U32,
            ScalarType::U64 => SCALAR_U64,
            ScalarType::I32 => SCALAR_I32,
            ScalarType::I64 => SCALAR_I64,
            ScalarType::F32 => SCALAR_F32,
            ScalarType::F64 => SCALAR_F64,
            ScalarType::Bool => SCALAR_BOOL,
            ScalarType::DateTime => SCALAR_DATETIME,
            ScalarType::Bytes => SCALAR_BYTES,
            ScalarType::Json => SCALAR_JSON,
        },
        FieldType::Vector(_) => VECTOR,
        FieldType::Relation(_) => RELATION,
    }
}

/// Inverse of the scalar arm of [`schema_kind_byte`]: map a persisted kind byte
/// back to its `ScalarType`, or `None` for a non-scalar / unset kind. Lets the
/// engine surface a migration plan's target field type (e.g. so the server can
/// build the post-cutover schema for an in-place hot-reload).
pub(crate) fn scalar_type_from_kind(k: u8) -> Option<ScalarType> {
    use kind_byte::*;
    Some(match k {
        SCALAR_STRING => ScalarType::String,
        SCALAR_U32 => ScalarType::U32,
        SCALAR_U64 => ScalarType::U64,
        SCALAR_I32 => ScalarType::I32,
        SCALAR_I64 => ScalarType::I64,
        SCALAR_F32 => ScalarType::F32,
        SCALAR_F64 => ScalarType::F64,
        SCALAR_BOOL => ScalarType::Bool,
        SCALAR_DATETIME => ScalarType::DateTime,
        SCALAR_BYTES => ScalarType::Bytes,
        SCALAR_JSON => ScalarType::Json,
        _ => return None,
    })
}

pub(super) fn kind_name(k: u8) -> &'static str {
    use kind_byte::*;
    match k {
        UNSET => "Unset",
        SCALAR_STRING => "Scalar(String)",
        SCALAR_U32 => "Scalar(U32)",
        SCALAR_U64 => "Scalar(U64)",
        SCALAR_I32 => "Scalar(I32)",
        SCALAR_I64 => "Scalar(I64)",
        SCALAR_F32 => "Scalar(F32)",
        SCALAR_F64 => "Scalar(F64)",
        SCALAR_BOOL => "Scalar(Bool)",
        SCALAR_DATETIME => "Scalar(DateTime)",
        SCALAR_BYTES => "Scalar(Bytes)",
        SCALAR_JSON => "Scalar(Json)",
        VECTOR => "Vector",
        RELATION => "Relation",
        _ => "Unknown",
    }
}

pub(super) fn split_qualified(qual: &str) -> (&str, &str) {
    // Qualified keys are constructed by load_existing via
    // `format!("{type}.{field}")` where both halves were already
    // validated by check_identifier() — neither contains `.`. So
    // splitting on the first `.` is unambiguous.
    let dot = qual.find('.').unwrap_or(qual.len());
    let (a, b) = qual.split_at(dot);
    (a, b.strip_prefix('.').unwrap_or(b))
}

pub(super) fn checked_bump(kind: &'static str, cur: u64) -> EngineResult<u64> {
    cur.checked_add(1)
        .ok_or(EngineError::Catalog(CatalogError::CounterOverflow { kind }))
}

pub(super) fn check_identifier(name: &str) -> EngineResult<()> {
    for &b in name.as_bytes() {
        if b == 0 || b == b':' || b == b'.' {
            return Err(EngineError::Catalog(
                CatalogError::ReservedByteInIdentifier {
                    name: name.into(),
                    byte: b,
                },
            ));
        }
    }
    // Reject the engine-internal sidecar namespace anywhere in the name.
    // Engine writes `<field>__cover`, `<field>__cover_v`, `<field>__shadow`
    // (suffix) and `__cover_<id>`, `__rel_<id>` (prefix). A user identifier
    // containing `__` at any position can collide with one of these
    // sidecar keys inside a serialized FieldMap (cover blobs in rev_edge
    // values, shadow fields during in-flight field-type migrations).
    if name.contains("__") {
        return Err(EngineError::Catalog(
            CatalogError::ReservedDoubleUnderscoreInIdentifier { name: name.into() },
        ));
    }
    Ok(())
}

pub(crate) fn now_unix_millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

pub(super) fn debug_key(key: &Bytes) -> String {
    let mut s = String::new();
    for &b in key.iter() {
        if (0x20..0x7f).contains(&b) {
            s.push(b as char);
        } else {
            s.push_str(&format!("\\x{:02x}", b));
        }
    }
    s
}
