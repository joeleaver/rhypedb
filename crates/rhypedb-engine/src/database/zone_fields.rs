//! Zone maps: which fields an SST records min/max bounds for, extracting their
//! values at flush/compaction time, and testing a predicate against a value.

use std::collections::HashMap;

use rhypedb_schema::{FieldType, ScalarType, Schema};

use crate::object::{Value, deserialize_fields};

use super::index_encoding::encode_int_for_zone;

/// `type_id` → list of `(field_name, field_id)` for every integer scalar
/// field on that type. The zone-extractor consults this at SST flush time
/// to translate a FieldMap's string-keyed entries into the `field_id` zone
/// columns expect (SST v5+); the predicate builder in `filter_scan` uses
/// the same table on the read path.
///
/// Rename-safety: `field_id` is the catalog's stable u64 truncated to u32
/// — invariant across `rename_field`. So an SST written before a rename is
/// still pruned correctly after, and the table is rebuilt without renumbering.
pub(crate) type ZoneFieldIdLookup = HashMap<u64, Vec<(String, u32)>>;

/// Build the zone-field lookup table from the loaded catalog. One entry per
/// type that has at least one zone-eligible scalar field (the integer scalars
/// plus `DateTime`); the engine never enrolls the others in zone maps
/// (`encode_int_for_zone` returns `None` for them).
pub(crate) fn build_zone_field_id_lookup(
    schema: &Schema,
    type_ids: &HashMap<String, u64>,
    field_ids: &HashMap<String, u64>,
) -> ZoneFieldIdLookup {
    let mut out: ZoneFieldIdLookup = HashMap::new();
    for (type_name, type_def) in &schema.types {
        let Some(&type_id) = type_ids.get(type_name) else {
            continue;
        };
        let mut entries: Vec<(String, u32)> = Vec::new();
        for field in &type_def.fields {
            if !field_is_zone_eligible(field) {
                continue;
            }
            let qual = format!("{type_name}.{}", field.name);
            let Some(&fid_u64) = field_ids.get(&qual) else {
                continue;
            };
            // Catalog IDs start at 1 and increment by 1 (see `c:N:E`); a
            // schema with >2^32 fields is unreachable in practice but the
            // debug_assert flags any future producer of larger IDs.
            debug_assert!(fid_u64 <= u32::MAX as u64);
            entries.push((field.name.clone(), fid_u64 as u32));
        }
        if !entries.is_empty() {
            out.insert(type_id, entries);
        }
    }
    out
}

/// Whether a field is eligible to be enrolled in an SST zone map. Mirrors
/// `encode_int_for_zone`'s match arms (the integer scalars plus `DateTime`,
/// which shares the I64 ordered encoding).
fn field_is_zone_eligible(field: &rhypedb_schema::FieldDef) -> bool {
    matches!(
        &field.field_type,
        FieldType::Scalar(
            ScalarType::U32
                | ScalarType::U64
                | ScalarType::I32
                | ScalarType::I64
                | ScalarType::DateTime
        )
    )
}

/// Zone-field extractor passed to `LsmConfig::zone_extractor`. Pulls integer
/// field values out of an object entry's serialized FieldMap so the SST
/// writer can record per-block min/max bounds.
///
/// Returns empty when the entry isn't an object key (edges, reverse edges,
/// unique-index entries, etc.) since their values aren't FieldMaps. Object
/// keys are `o:<type>:<id>` so the prefix check is a 2-byte compare;
/// `type_id` lives at bytes 2..10 (big-endian u64, per `KeyBuilder::object`).
pub(crate) fn do_extract_zone_fields(
    lookup: &ZoneFieldIdLookup,
    internal_key: &[u8],
    value: &[u8],
) -> Vec<(u32, [u8; 8])> {
    if internal_key.len() < 2 + 8 || internal_key[0] != b'o' || internal_key[1] != b':' {
        return Vec::new();
    }
    let type_id = u64::from_be_bytes(internal_key[2..10].try_into().unwrap());
    let Some(field_entries) = lookup.get(&type_id) else {
        return Vec::new();
    };
    let fields = deserialize_fields(value);
    let mut out: Vec<(u32, [u8; 8])> = Vec::with_capacity(field_entries.len());
    for (name, fid) in field_entries {
        if let Some(val) = fields.get(name.as_str())
            && let Some(encoded) = encode_int_for_zone(val)
        {
            out.push((*fid, encoded));
        }
    }
    out
}

/// Per-entry re-check for `filter_scan`'s zone-map path. The block-level zone
/// filter is coarse; entries that survived may still individually fail the
/// predicate. Takes the single predicate-field `Value` (extracted via
/// `extract_field` — no full deserialize) and re-applies the integer compare.
/// A non-integer / absent value never matches.
pub(crate) fn value_passes_int_predicate(
    value: &Value,
    op: rhypedb_storage::zone::CompareOp,
    target_u64: u64,
) -> bool {
    use rhypedb_storage::zone::CompareOp;

    let Some(bytes) = encode_int_for_zone(value) else {
        return false;
    };
    let entry = u64::from_be_bytes(bytes);
    match op {
        CompareOp::Eq => entry == target_u64,
        CompareOp::Ne => entry != target_u64,
        CompareOp::Lt => entry < target_u64,
        CompareOp::Le => entry <= target_u64,
        CompareOp::Gt => entry > target_u64,
        CompareOp::Ge => entry >= target_u64,
    }
}

/// Apply a `CompareOp` to any pair of `Ord` values. Used by the
/// non-indexed fallback for strings and bytes.
pub(super) fn compare_ord<T: Ord + ?Sized>(a: &T, op: rhypedb_storage::zone::CompareOp, b: &T) -> bool {
    use rhypedb_storage::zone::CompareOp;
    match op {
        CompareOp::Eq => a == b,
        CompareOp::Ne => a != b,
        CompareOp::Lt => a < b,
        CompareOp::Le => a <= b,
        CompareOp::Gt => a > b,
        CompareOp::Ge => a >= b,
    }
}

/// Apply a `CompareOp` to `PartialOrd` values (i.e. floats). NaN
/// comparisons return `false` for every op except `Ne`, matching IEEE 754
/// and SQL semantics.
pub(super) fn compare_partial<T: PartialOrd>(a: T, op: rhypedb_storage::zone::CompareOp, b: T) -> bool {
    use rhypedb_storage::zone::CompareOp;
    match op {
        CompareOp::Eq => a == b,
        CompareOp::Ne => a != b,
        CompareOp::Lt => a < b,
        CompareOp::Le => a <= b,
        CompareOp::Gt => a > b,
        CompareOp::Ge => a >= b,
    }
}

pub(super) fn compare_bool(a: bool, op: rhypedb_storage::zone::CompareOp, b: bool) -> bool {
    // false < true; defer to `compare_ord` via u8.
    compare_ord(&u8::from(a), op, &u8::from(b))
}
