//! Field-map serialization: the binary encoding written to the wire and the LSM.

use bytes::{BufMut, Bytes, BytesMut};

use super::{FieldMap, Value, ValueTag};

/// Serialize a FieldMap to bytes for storage. Convenience wrapper around
/// `serialize_fields_into` that allocates a fresh `BytesMut` — callers that
/// can pre-size or reuse a buffer (TCP response encoder, batched writes)
/// should call the `_into` variant directly.
pub fn serialize_fields(fields: &FieldMap) -> Bytes {
    let mut buf = BytesMut::with_capacity(estimate_fields_size(fields));
    serialize_fields_into_bytesmut(fields, &mut buf);
    buf.freeze()
}

/// Serialize a FieldMap directly into a caller-provided `Vec<u8>`. Avoids
/// the intermediate `Bytes` allocation that callers on the hot encode path
/// would otherwise pay (TCP response, log emission, etc.).
pub fn serialize_fields_into(fields: &FieldMap, out: &mut Vec<u8>) {
    out.reserve(estimate_fields_size(fields));
    out.extend_from_slice(&(fields.len() as u16).to_be_bytes());
    for (name, value) in fields {
        out.extend_from_slice(&(name.len() as u16).to_be_bytes());
        out.extend_from_slice(name.as_bytes());
        write_value_into(value, out);
    }
}

fn serialize_fields_into_bytesmut(fields: &FieldMap, buf: &mut BytesMut) {
    buf.put_u16(fields.len() as u16);
    for (name, value) in fields {
        buf.put_u16(name.len() as u16);
        buf.put_slice(name.as_bytes());
        match value {
            Value::Null => buf.put_u8(ValueTag::Null as u8),
            Value::String(s) => {
                buf.put_u8(ValueTag::String as u8);
                buf.put_u32(s.len() as u32);
                buf.put_slice(s.as_bytes());
            }
            Value::U32(v) => {
                buf.put_u8(ValueTag::U32 as u8);
                buf.put_u32(*v);
            }
            Value::U64(v) => {
                buf.put_u8(ValueTag::U64 as u8);
                buf.put_u64(*v);
            }
            Value::I32(v) => {
                buf.put_u8(ValueTag::I32 as u8);
                buf.put_i32(*v);
            }
            Value::I64(v) => {
                buf.put_u8(ValueTag::I64 as u8);
                buf.put_i64(*v);
            }
            Value::F32(v) => {
                buf.put_u8(ValueTag::F32 as u8);
                buf.put_f32(*v);
            }
            Value::F64(v) => {
                buf.put_u8(ValueTag::F64 as u8);
                buf.put_f64(*v);
            }
            Value::Bool(v) => {
                buf.put_u8(ValueTag::Bool as u8);
                buf.put_u8(u8::from(*v));
            }
            Value::Bytes(b) => {
                buf.put_u8(ValueTag::Bytes as u8);
                buf.put_u32(b.len() as u32);
                buf.put_slice(b);
            }
            Value::DateTime(ms) => {
                buf.put_u8(ValueTag::DateTime as u8);
                buf.put_i64(*ms);
            }
            Value::Json(j) => {
                let bytes = serde_json::to_vec(j).unwrap_or_else(|_| b"null".to_vec());
                buf.put_u8(ValueTag::Json as u8);
                buf.put_u32(bytes.len() as u32);
                buf.put_slice(&bytes);
            }
        }
    }
}

fn write_value_into(value: &Value, out: &mut Vec<u8>) {
    match value {
        Value::Null => out.push(ValueTag::Null as u8),
        Value::String(s) => {
            out.push(ValueTag::String as u8);
            out.extend_from_slice(&(s.len() as u32).to_be_bytes());
            out.extend_from_slice(s.as_bytes());
        }
        Value::U32(v) => {
            out.push(ValueTag::U32 as u8);
            out.extend_from_slice(&v.to_be_bytes());
        }
        Value::U64(v) => {
            out.push(ValueTag::U64 as u8);
            out.extend_from_slice(&v.to_be_bytes());
        }
        Value::I32(v) => {
            out.push(ValueTag::I32 as u8);
            out.extend_from_slice(&v.to_be_bytes());
        }
        Value::I64(v) => {
            out.push(ValueTag::I64 as u8);
            out.extend_from_slice(&v.to_be_bytes());
        }
        Value::F32(v) => {
            out.push(ValueTag::F32 as u8);
            out.extend_from_slice(&v.to_be_bytes());
        }
        Value::F64(v) => {
            out.push(ValueTag::F64 as u8);
            out.extend_from_slice(&v.to_be_bytes());
        }
        Value::Bool(v) => {
            out.push(ValueTag::Bool as u8);
            out.push(u8::from(*v));
        }
        Value::Bytes(b) => {
            out.push(ValueTag::Bytes as u8);
            out.extend_from_slice(&(b.len() as u32).to_be_bytes());
            out.extend_from_slice(b);
        }
        Value::DateTime(ms) => {
            out.push(ValueTag::DateTime as u8);
            out.extend_from_slice(&ms.to_be_bytes());
        }
        Value::Json(j) => {
            let bytes = serde_json::to_vec(j).unwrap_or_else(|_| b"null".to_vec());
            out.push(ValueTag::Json as u8);
            out.extend_from_slice(&(bytes.len() as u32).to_be_bytes());
            out.extend_from_slice(&bytes);
        }
    }
}

/// Estimate the serialized size of a FieldMap for buffer pre-sizing. Rough
/// upper bound — over-estimates on Null/numeric fields, under-estimates on
/// huge string/bytes. Goal is to avoid the first few `Vec::reserve` doublings
/// on small-object payloads.
fn estimate_fields_size(fields: &FieldMap) -> usize {
    // 2 bytes count + per-field (name_len 2 + name + tag 1 + ~8 value bytes)
    let mut total = 2;
    for (name, value) in fields {
        total += 2 + name.len() + 1;
        total += match value {
            Value::String(s) => 4 + s.len(),
            Value::Bytes(b) => 4 + b.len(),
            Value::Json(_) => 4 + 16, // length prefix + a rough small-object guess
            Value::Null | Value::Bool(_) => 0,
            Value::U32(_) | Value::I32(_) | Value::F32(_) => 4,
            Value::U64(_) | Value::I64(_) | Value::F64(_) | Value::DateTime(_) => 8,
        };
    }
    total
}
