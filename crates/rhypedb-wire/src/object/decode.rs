//! Full field-map deserialization: the trusting decoder for stored data and
//! the validating one for untrusted input.

use std::collections::HashMap;

use bytes::Bytes;

use super::{FieldMap, Value};

/// Deserialize a FieldMap from stored bytes.
pub fn deserialize_fields(data: &[u8]) -> FieldMap {
    let mut fields = HashMap::new();
    let mut pos = 0;

    if data.len() < 2 {
        return fields;
    }

    let count = u16::from_be_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
    pos += 2;

    for _ in 0..count {
        let name_len = u16::from_be_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
        pos += 2;
        let name = std::str::from_utf8(&data[pos..pos + name_len])
            .unwrap()
            .to_string();
        pos += name_len;

        let tag = data[pos];
        pos += 1;

        let value = match tag {
            0 => Value::Null,
            1 => {
                let len = u32::from_be_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
                pos += 4;
                let s = std::str::from_utf8(&data[pos..pos + len])
                    .unwrap()
                    .to_string();
                pos += len;
                Value::String(s)
            }
            2 => {
                let v = u32::from_be_bytes(data[pos..pos + 4].try_into().unwrap());
                pos += 4;
                Value::U32(v)
            }
            3 => {
                let v = u64::from_be_bytes(data[pos..pos + 8].try_into().unwrap());
                pos += 8;
                Value::U64(v)
            }
            4 => {
                let v = i32::from_be_bytes(data[pos..pos + 4].try_into().unwrap());
                pos += 4;
                Value::I32(v)
            }
            5 => {
                let v = i64::from_be_bytes(data[pos..pos + 8].try_into().unwrap());
                pos += 8;
                Value::I64(v)
            }
            6 => {
                let v = f32::from_be_bytes(data[pos..pos + 4].try_into().unwrap());
                pos += 4;
                Value::F32(v)
            }
            7 => {
                let v = f64::from_be_bytes(data[pos..pos + 8].try_into().unwrap());
                pos += 8;
                Value::F64(v)
            }
            8 => {
                let v = data[pos] != 0;
                pos += 1;
                Value::Bool(v)
            }
            9 => {
                let len = u32::from_be_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
                pos += 4;
                let b = Bytes::copy_from_slice(&data[pos..pos + len]);
                pos += len;
                Value::Bytes(b)
            }
            10 => {
                let v = i64::from_be_bytes(data[pos..pos + 8].try_into().unwrap());
                pos += 8;
                Value::DateTime(v)
            }
            11 => {
                let len = u32::from_be_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
                pos += 4;
                let v = serde_json::from_slice(&data[pos..pos + len])
                    .unwrap_or(serde_json::Value::Null);
                pos += len;
                Value::Json(v)
            }
            _ => Value::Null,
        };

        fields.insert(name, value);
    }

    fields
}

/// Fallible field parser for **untrusted** bytes (the network decode path).
///
/// Mirrors [`deserialize_fields`] but bounds-checks every read and validates
/// UTF-8, returning `Err(InvalidData)` on any malformation instead of panicking
/// — so a malformed or stream-desynced wire object can never crash the reader.
/// Returns the parsed map and the offset one past the last field. The infallible
/// [`deserialize_fields`] is kept for the hot trusted on-disk LSM read path.
pub fn try_deserialize_fields(data: &[u8], start: usize) -> std::io::Result<(FieldMap, usize)> {
    use std::io::{Error, ErrorKind};
    let bad = |m: &str| Error::new(ErrorKind::InvalidData, m.to_string());
    // Bounds check with overflow safety (`pos + n` could wrap on a hostile len).
    let need = |pos: usize, n: usize| -> std::io::Result<()> {
        match pos.checked_add(n) {
            Some(end) if end <= data.len() => Ok(()),
            _ => Err(Error::new(ErrorKind::InvalidData, "fields truncated")),
        }
    };

    let mut fields = HashMap::new();
    let mut pos = start;

    need(pos, 2)?;
    let count = u16::from_be_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
    pos += 2;

    for _ in 0..count {
        need(pos, 2)?;
        let name_len = u16::from_be_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
        pos += 2;
        need(pos, name_len)?;
        let name = std::str::from_utf8(&data[pos..pos + name_len])
            .map_err(|_| bad("field name not utf-8"))?
            .to_string();
        pos += name_len;

        need(pos, 1)?;
        let tag = data[pos];
        pos += 1;

        macro_rules! fixed {
            ($n:expr, $ty:ty, $ctor:expr) => {{
                need(pos, $n)?;
                let v = <$ty>::from_be_bytes(data[pos..pos + $n].try_into().unwrap());
                pos += $n;
                $ctor(v)
            }};
        }

        let value = match tag {
            0 => Value::Null,
            1 => {
                need(pos, 4)?;
                let len = u32::from_be_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
                pos += 4;
                need(pos, len)?;
                let s = std::str::from_utf8(&data[pos..pos + len])
                    .map_err(|_| bad("string value not utf-8"))?
                    .to_string();
                pos += len;
                Value::String(s)
            }
            2 => fixed!(4, u32, Value::U32),
            3 => fixed!(8, u64, Value::U64),
            4 => fixed!(4, i32, Value::I32),
            5 => fixed!(8, i64, Value::I64),
            6 => fixed!(4, f32, Value::F32),
            7 => fixed!(8, f64, Value::F64),
            8 => {
                need(pos, 1)?;
                let v = data[pos] != 0;
                pos += 1;
                Value::Bool(v)
            }
            9 => {
                need(pos, 4)?;
                let len = u32::from_be_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
                pos += 4;
                need(pos, len)?;
                let b = Bytes::copy_from_slice(&data[pos..pos + len]);
                pos += len;
                Value::Bytes(b)
            }
            10 => fixed!(8, i64, Value::DateTime),
            11 => {
                need(pos, 4)?;
                let len = u32::from_be_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
                pos += 4;
                need(pos, len)?;
                let v: serde_json::Value = serde_json::from_slice(&data[pos..pos + len])
                    .map_err(|_| bad("invalid json value"))?;
                pos += len;
                Value::Json(v)
            }
            other => return Err(bad(&format!("unknown value tag {other}"))),
        };

        fields.insert(name, value);
    }

    Ok((fields, pos))
}
