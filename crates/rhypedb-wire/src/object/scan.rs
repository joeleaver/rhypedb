//! Reads of single fields or a projection straight out of serialized field
//! bytes, without decoding the whole map.

use std::collections::HashMap;

use bytes::Bytes;

use super::{FieldMap, Value};

/// Scan a serialized FieldMap (same format as `serialize_fields`) for a
/// single field by name, returning its raw `Bytes` payload (the Value::Bytes
/// inner slice) if present, or `None` if the field is absent / wrong type /
/// malformed. Caller-provided `data_owner` is used to slice into; pass the
/// same Bytes the lookup is happening on so the returned slice shares its
/// owner.
///
/// Hot path: 2-hop fusion reads the next-hop target's *covered object data*
/// from the source's reverse-edge value — emitting an Object directly
/// without an LSM probe at terminal materialize.
pub fn find_bytes_field_in_raw(data: &Bytes, field_name: &str) -> Option<Bytes> {
    if data.len() < 2 {
        return None;
    }
    let mut pos = 0;
    let count = u16::from_be_bytes(data[pos..pos + 2].try_into().ok()?) as usize;
    pos += 2;
    let needle = field_name.as_bytes();

    for _ in 0..count {
        if pos + 2 > data.len() {
            return None;
        }
        let name_len = u16::from_be_bytes(data[pos..pos + 2].try_into().ok()?) as usize;
        pos += 2;
        if pos + name_len + 1 > data.len() {
            return None;
        }
        let name_match = name_len == needle.len() && &data[pos..pos + name_len] == needle;
        pos += name_len;
        let tag = data[pos];
        pos += 1;

        let value_len = match tag {
            0 => 0,
            1 => {
                if pos + 4 > data.len() { return None; }
                let l = u32::from_be_bytes(data[pos..pos + 4].try_into().ok()?) as usize;
                pos += 4;
                l
            }
            2 => 4,
            3 => 8,
            4 => 4,
            5 => 8,
            6 => 4,
            7 => 8,
            8 => 1,
            9 => {
                if pos + 4 > data.len() { return None; }
                let l = u32::from_be_bytes(data[pos..pos + 4].try_into().ok()?) as usize;
                pos += 4;
                l
            }
            10 => 8, // DateTime
            11 => {
                // Json
                if pos + 4 > data.len() { return None; }
                let l = u32::from_be_bytes(data[pos..pos + 4].try_into().ok()?) as usize;
                pos += 4;
                l
            }
            _ => return None,
        };

        if name_match {
            if pos + value_len > data.len() {
                return None;
            }
            if tag == 9 {
                // Value::Bytes — zero-copy slice into the owning Bytes.
                return Some(data.slice(pos..pos + value_len));
            }
            return None;
        }
        pos += value_len;
    }
    None
}

/// Scan a serialized FieldMap (same format as `serialize_fields`) for a
/// single field by name, returning its U64 value if present and tagged as
/// U32 / U64 / I32 / I64 (each widened to u64). Returns `None` if the
/// field is absent, has a different type, or the data is malformed.
///
/// Avoids the full `deserialize_fields` allocation when the caller knows it
/// only needs one integer field — most notably the forward-1:1 fusion path
/// in 2-hop traversals, which extracts the next-hop target id from carried
/// covering reverse-edge values.
pub fn find_u64_field_in_raw(data: &[u8], field_name: &str) -> Option<u64> {
    if data.len() < 2 {
        return None;
    }
    let mut pos = 0;
    let count = u16::from_be_bytes(data[pos..pos + 2].try_into().ok()?) as usize;
    pos += 2;
    let needle = field_name.as_bytes();

    for _ in 0..count {
        if pos + 2 > data.len() {
            return None;
        }
        let name_len = u16::from_be_bytes(data[pos..pos + 2].try_into().ok()?) as usize;
        pos += 2;
        if pos + name_len + 1 > data.len() {
            return None;
        }
        let name_match = name_len == needle.len() && &data[pos..pos + name_len] == needle;
        pos += name_len;
        let tag = data[pos];
        pos += 1;

        let value_len = match tag {
            0 => 0,                                      // Null
            1 => {
                if pos + 4 > data.len() { return None; }
                let l = u32::from_be_bytes(data[pos..pos + 4].try_into().ok()?) as usize;
                pos += 4;
                l
            }
            2 => 4, // U32
            3 => 8, // U64
            4 => 4, // I32
            5 => 8, // I64
            6 => 4, // F32
            7 => 8, // F64
            8 => 1, // Bool
            9 => {
                if pos + 4 > data.len() { return None; }
                let l = u32::from_be_bytes(data[pos..pos + 4].try_into().ok()?) as usize;
                pos += 4;
                l
            }
            10 => 8, // DateTime
            11 => {
                // Json
                if pos + 4 > data.len() { return None; }
                let l = u32::from_be_bytes(data[pos..pos + 4].try_into().ok()?) as usize;
                pos += 4;
                l
            }
            _ => return None,
        };

        if name_match {
            // Decode if it's an integer tag the fusion path can use.
            if pos + value_len > data.len() {
                return None;
            }
            return match tag {
                2 => Some(u32::from_be_bytes(data[pos..pos + 4].try_into().ok()?) as u64),
                3 => Some(u64::from_be_bytes(data[pos..pos + 8].try_into().ok()?)),
                4 => Some(i32::from_be_bytes(data[pos..pos + 4].try_into().ok()?) as u64),
                5 => Some(i64::from_be_bytes(data[pos..pos + 8].try_into().ok()?) as u64),
                _ => None,
            };
        }
        pos += value_len;
    }
    None
}

/// Scan a serialized FieldMap (same format as `serialize_fields`) for a
/// single field by name, returning its typed `Value` if present, or `None`
/// if the field is absent or the data is malformed. The general form of
/// `find_u64_field_in_raw` / `find_bytes_field_in_raw`: it skips past every
/// non-matching field in O(1) (read the length, advance the cursor — no
/// copy) and only materializes the one `Value` the caller asked for.
///
/// This is the column-projection primitive for predicate pushdown: the
/// filter-scan loop reads just the predicate field per candidate row and
/// only pays the full `deserialize_fields` cost on rows that actually pass,
/// instead of building a whole `HashMap` of `Value`s per row just to read one.
///
/// `Value::Bytes` is sliced zero-copy from `data`; that's why this takes a
/// `&Bytes` rather than `&[u8]`.
pub fn extract_field(data: &Bytes, field_name: &str) -> Option<Value> {
    if data.len() < 2 {
        return None;
    }
    let mut pos = 0;
    let count = u16::from_be_bytes(data[pos..pos + 2].try_into().ok()?) as usize;
    pos += 2;
    let needle = field_name.as_bytes();

    for _ in 0..count {
        if pos + 2 > data.len() {
            return None;
        }
        let name_len = u16::from_be_bytes(data[pos..pos + 2].try_into().ok()?) as usize;
        pos += 2;
        if pos + name_len + 1 > data.len() {
            return None;
        }
        let name_match = name_len == needle.len() && &data[pos..pos + name_len] == needle;
        pos += name_len;
        let tag = data[pos];
        pos += 1;

        // Read the length prefix for variable-width values (advancing `pos`
        // past it), then compute the byte span of the value payload itself.
        let value_len = match tag {
            0 => 0,        // Null
            2 | 4 | 6 => 4, // U32 / I32 / F32
            3 | 5 | 7 | 10 => 8, // U64 / I64 / F64 / DateTime
            8 => 1,        // Bool
            1 | 9 | 11 => {
                // String / Bytes / Json
                if pos + 4 > data.len() {
                    return None;
                }
                let l = u32::from_be_bytes(data[pos..pos + 4].try_into().ok()?) as usize;
                pos += 4;
                l
            }
            _ => return None,
        };

        if name_match {
            if pos + value_len > data.len() {
                return None;
            }
            let val = match tag {
                0 => Value::Null,
                1 => Value::String(std::str::from_utf8(&data[pos..pos + value_len]).ok()?.to_string()),
                2 => Value::U32(u32::from_be_bytes(data[pos..pos + 4].try_into().ok()?)),
                3 => Value::U64(u64::from_be_bytes(data[pos..pos + 8].try_into().ok()?)),
                4 => Value::I32(i32::from_be_bytes(data[pos..pos + 4].try_into().ok()?)),
                5 => Value::I64(i64::from_be_bytes(data[pos..pos + 8].try_into().ok()?)),
                6 => Value::F32(f32::from_be_bytes(data[pos..pos + 4].try_into().ok()?)),
                7 => Value::F64(f64::from_be_bytes(data[pos..pos + 8].try_into().ok()?)),
                8 => Value::Bool(data[pos] != 0),
                9 => Value::Bytes(data.slice(pos..pos + value_len)),
                10 => Value::DateTime(i64::from_be_bytes(data[pos..pos + 8].try_into().ok()?)),
                11 => Value::Json(serde_json::from_slice(&data[pos..pos + value_len]).ok()?),
                _ => return None,
            };
            return Some(val);
        }
        pos += value_len;
    }
    None
}

/// Deserialize only the named fields from a serialized FieldMap, skipping the
/// rest. Same wire format as `deserialize_fields`, but a field whose name
/// isn't in `wanted` is walked past in O(1) without allocating its `String`
/// key or constructing its `Value` — the whole point of column projection.
/// The walk early-exits once every wanted field has been found.
///
/// Returned map contains only the wanted fields that were actually present;
/// missing names are simply absent (the caller treats them as `None`).
///
/// Takes `&Bytes` (not `&[u8]`) so a projected `Value::Bytes` is sliced
/// zero-copy from the source, matching `extract_field`.
pub fn deserialize_fields_projected(data: &Bytes, wanted: &[&str]) -> FieldMap {
    let mut fields = HashMap::with_capacity(wanted.len());
    if data.len() < 2 || wanted.is_empty() {
        return fields;
    }
    let mut pos = 0;
    let count = u16::from_be_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
    pos += 2;

    for _ in 0..count {
        if pos + 2 > data.len() {
            break;
        }
        let name_len = u16::from_be_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
        pos += 2;
        if pos + name_len + 1 > data.len() {
            break;
        }
        let name_bytes = &data[pos..pos + name_len];
        let want = wanted.iter().any(|w| w.as_bytes() == name_bytes);
        pos += name_len;
        let tag = data[pos];
        pos += 1;

        // Length prefix for variable-width values; `value_len` is the payload span.
        let value_len = match tag {
            0 => 0,
            2 | 4 | 6 => 4,
            3 | 5 | 7 | 10 => 8,
            8 => 1,
            1 | 9 | 11 => {
                if pos + 4 > data.len() {
                    break;
                }
                let l = u32::from_be_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
                pos += 4;
                l
            }
            _ => break,
        };
        if pos + value_len > data.len() {
            break;
        }

        if want {
            let name = match std::str::from_utf8(name_bytes) {
                Ok(s) => s.to_string(),
                Err(_) => {
                    pos += value_len;
                    continue;
                }
            };
            let value = match tag {
                0 => Value::Null,
                1 => Value::String(
                    std::str::from_utf8(&data[pos..pos + value_len])
                        .unwrap_or_default()
                        .to_string(),
                ),
                2 => Value::U32(u32::from_be_bytes(data[pos..pos + 4].try_into().unwrap())),
                3 => Value::U64(u64::from_be_bytes(data[pos..pos + 8].try_into().unwrap())),
                4 => Value::I32(i32::from_be_bytes(data[pos..pos + 4].try_into().unwrap())),
                5 => Value::I64(i64::from_be_bytes(data[pos..pos + 8].try_into().unwrap())),
                6 => Value::F32(f32::from_be_bytes(data[pos..pos + 4].try_into().unwrap())),
                7 => Value::F64(f64::from_be_bytes(data[pos..pos + 8].try_into().unwrap())),
                8 => Value::Bool(data[pos] != 0),
                9 => Value::Bytes(data.slice(pos..pos + value_len)),
                10 => Value::DateTime(i64::from_be_bytes(data[pos..pos + 8].try_into().unwrap())),
                11 => Value::Json(
                    serde_json::from_slice(&data[pos..pos + value_len])
                        .unwrap_or(serde_json::Value::Null),
                ),
                _ => Value::Null,
            };
            fields.insert(name, value);
            // Early-exit once we've collected every distinct wanted field.
            if fields.len() == wanted.len() {
                break;
            }
        }
        pos += value_len;
    }
    fields
}

/// One pass over a serialized FieldMap (the `serialize_fields` format): calls
/// `f(name, tag, payload)` for each field, where `payload` is the byte range
/// of its value inside `data` (past any length prefix). `f` returns `false`
/// to stop early. Stops silently at malformed data. For a reader that wants
/// several fields of one blob without walking it once per field.
pub fn for_each_raw_field(
    data: &[u8],
    mut f: impl FnMut(&[u8], u8, std::ops::Range<usize>) -> bool,
) {
    if data.len() < 2 {
        return;
    }
    let count = u16::from_be_bytes([data[0], data[1]]) as usize;
    let mut pos = 2;
    for _ in 0..count {
        if pos + 2 > data.len() {
            return;
        }
        let name_len = u16::from_be_bytes([data[pos], data[pos + 1]]) as usize;
        pos += 2;
        if pos + name_len + 1 > data.len() {
            return;
        }
        let name = &data[pos..pos + name_len];
        pos += name_len;
        let tag = data[pos];
        pos += 1;
        let value_len = match tag {
            0 => 0,
            2 | 4 | 6 => 4,
            3 | 5 | 7 | 10 => 8,
            8 => 1,
            1 | 9 | 11 => {
                if pos + 4 > data.len() {
                    return;
                }
                let l = u32::from_be_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
                pos += 4;
                l
            }
            _ => return,
        };
        if pos + value_len > data.len() {
            return;
        }
        if !f(name, tag, pos..pos + value_len) {
            return;
        }
        pos += value_len;
    }
}

/// An integer field's value as `find_u64_field_in_raw` reads it (U32 / U64 /
/// I32 / I64 widened to u64), from a tag and payload that
/// [`for_each_raw_field`] reported. `None` for any other type.
pub fn raw_u64(tag: u8, payload: &[u8]) -> Option<u64> {
    match (tag, payload.len()) {
        (2, 4) => Some(u32::from_be_bytes(payload.try_into().ok()?) as u64),
        (3, 8) => Some(u64::from_be_bytes(payload.try_into().ok()?)),
        (4, 4) => Some(i32::from_be_bytes(payload.try_into().ok()?) as u64),
        (5, 8) => Some(i64::from_be_bytes(payload.try_into().ok()?) as u64),
        _ => None,
    }
}

/// Append the values of `wanted` from a serialized FieldMap to `out`, in
/// `wanted` order: exactly `wanted.len()` entries, `None` for a field that is
/// absent or malformed. The positional form of
/// [`deserialize_fields_projected`]: no `HashMap`, no key `String`s, so a
/// batch read of many rows can lay every row's values out in one `Vec`.
/// `Value::Bytes` is sliced zero-copy from `data`. A name repeated in `wanted`
/// fills each of its slots.
pub fn extract_fields_into(data: &Bytes, wanted: &[&str], out: &mut Vec<Option<Value>>) {
    let base = out.len();
    out.resize(base + wanted.len(), None);
    if data.len() < 2 || wanted.is_empty() {
        return;
    }
    let mut found = 0usize;
    let mut pos = 0;
    let count = u16::from_be_bytes([data[0], data[1]]) as usize;
    pos += 2;
    for _ in 0..count {
        if pos + 2 > data.len() {
            return;
        }
        let name_len = u16::from_be_bytes([data[pos], data[pos + 1]]) as usize;
        pos += 2;
        if pos + name_len + 1 > data.len() {
            return;
        }
        let name_bytes = &data[pos..pos + name_len];
        let slot = wanted.iter().position(|w| w.as_bytes() == name_bytes);
        pos += name_len;
        let tag = data[pos];
        pos += 1;
        let value_len = match tag {
            0 => 0,
            2 | 4 | 6 => 4,
            3 | 5 | 7 | 10 => 8,
            8 => 1,
            1 | 9 | 11 => {
                if pos + 4 > data.len() {
                    return;
                }
                let l = u32::from_be_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
                pos += 4;
                l
            }
            _ => return,
        };
        if pos + value_len > data.len() {
            return;
        }
        if let Some(i) = slot
            && out[base + i].is_none()
        {
            let p = pos;
            let v = match tag {
                0 => Some(Value::Null),
                1 => std::str::from_utf8(&data[p..p + value_len])
                    .ok()
                    .map(|s| Value::String(s.to_string())),
                2 => Some(Value::U32(u32::from_be_bytes(data[p..p + 4].try_into().unwrap()))),
                3 => Some(Value::U64(u64::from_be_bytes(data[p..p + 8].try_into().unwrap()))),
                4 => Some(Value::I32(i32::from_be_bytes(data[p..p + 4].try_into().unwrap()))),
                5 => Some(Value::I64(i64::from_be_bytes(data[p..p + 8].try_into().unwrap()))),
                6 => Some(Value::F32(f32::from_be_bytes(data[p..p + 4].try_into().unwrap()))),
                7 => Some(Value::F64(f64::from_be_bytes(data[p..p + 8].try_into().unwrap()))),
                8 => Some(Value::Bool(data[p] != 0)),
                9 => Some(Value::Bytes(data.slice(p..p + value_len))),
                10 => Some(Value::DateTime(i64::from_be_bytes(data[p..p + 8].try_into().unwrap()))),
                11 => serde_json::from_slice(&data[p..p + value_len]).ok().map(Value::Json),
                _ => None,
            };
            if let Some(v) = v {
                // Every slot naming this field (a name may be repeated).
                for (j, w) in wanted.iter().enumerate().skip(i) {
                    if w.as_bytes() == name_bytes {
                        out[base + j] = Some(v.clone());
                        found += 1;
                    }
                }
                if found == wanted.len() {
                    return;
                }
            }
        }
        pos += value_len;
    }
}
