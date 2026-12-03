//! Order-preserving byte encodings of field values, for index keys and zone
//! maps.

use crate::object::Value;

pub(super) fn value_to_index_bytes(value: &Value) -> Vec<u8> {
    match value {
        Value::String(s) => s.as_bytes().to_vec(),
        Value::U32(v) => v.to_be_bytes().to_vec(),
        Value::U64(v) => v.to_be_bytes().to_vec(),
        Value::I32(v) => v.to_be_bytes().to_vec(),
        Value::I64(v) => v.to_be_bytes().to_vec(),
        Value::F32(v) => v.to_be_bytes().to_vec(),
        Value::F64(v) => v.to_be_bytes().to_vec(),
        Value::Bool(v) => vec![u8::from(*v)],
        Value::Bytes(b) => b.to_vec(),
        // DateTime indexes by its i64 epoch-millis (big-endian, like I64).
        Value::DateTime(ms) => ms.to_be_bytes().to_vec(),
        // Json indexes by its compact serialized bytes (exact-match only).
        Value::Json(j) => serde_json::to_vec(j).unwrap_or_default(),
        Value::Null => vec![],
    }
}

/// Encode an integer-typed `Value` into 8 bytes whose lexicographic order
/// matches numeric order. Signed types flip the MSB so negatives sort below
/// positives; narrow types widen to 64 bits first. `DateTime` encodes like
/// `I64` (its i64 epoch-millis). Returns `None` for the value types with no
/// ordered fixed-width slot here (strings, floats, bools, nulls, bytes, json)
/// — those aren't zone-mapped.
/// Sort-preserving variable-length encoding for `String` and `Bytes`
/// secondary index entries.
///
/// Every byte is copied through with one escape rule — `0x00` becomes
/// `0x00 0x01` — and a terminator `0x00 0x00` is appended. Properties:
///
///   * Byte-wise lexicographic order on the encoded form matches byte-wise
///     order on the original. For UTF-8 strings this means code-point order
///     for ASCII and raw byte order otherwise, matching PG's default `text`
///     collation = `C`.
///   * The terminator `0x00 0x00` can never appear inside a valid encoded
///     value, because every embedded `0x00` is followed by `0x01`. So a
///     prefix scan keyed by `encoded || 0x00 0x00` matches exactly the keys
///     whose encoded value equals `encoded` — no false positives from
///     longer values that share the prefix.
///   * Empty values still produce two bytes (the terminator), so empties
///     sort before any non-empty value starting with `0x00 0x01` and after
///     every other value.
pub(crate) fn encode_bytes_for_index(b: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(b.len() + 2);
    for &x in b {
        if x == 0 {
            out.push(0);
            out.push(1);
        } else {
            out.push(x);
        }
    }
    out.push(0);
    out.push(0);
    out
}

pub(crate) fn encode_str_for_index(s: &str) -> Vec<u8> {
    encode_bytes_for_index(s.as_bytes())
}

/// Sort-preserving fixed-width encoding for IEEE-754 floats.
///
/// Both `f32` and `f64` widen to `f64` so they share one 8-byte slot in
/// `KeyBuilder::field_index`. The bit transformation is the standard
/// sortable-float trick:
///
///   * Positive (or +0): flip the sign bit. Positives now have a leading
///     `1`, so they sort above negatives.
///   * Negative (or -0): flip all bits. Negatives reverse their magnitude
///     ordering so larger-magnitude negatives sort first.
///
/// After the transformation, byte-wise lexicographic order matches numeric
/// order for every non-NaN value. NaN values map deterministically based on
/// their bit pattern and sort at one end — fine for our index (we don't
/// distinguish NaN from itself for Eq), but the exact NaN position isn't a
/// stable API guarantee.
pub(super) fn encode_f64_for_index(v: f64) -> [u8; 8] {
    let bits = v.to_bits();
    let xform = if bits & 0x8000_0000_0000_0000 != 0 {
        !bits
    } else {
        bits ^ 0x8000_0000_0000_0000
    };
    xform.to_be_bytes()
}

pub(super) fn encode_float_for_index(value: &Value) -> Option<[u8; 8]> {
    let v = match value {
        Value::F32(v) => *v as f64,
        Value::F64(v) => *v,
        _ => return None,
    };
    Some(encode_f64_for_index(v))
}

pub(super) fn encode_bool_for_index(value: &Value) -> Option<[u8; 8]> {
    let Value::Bool(b) = value else { return None };
    let mut out = [0u8; 8];
    out[7] = u8::from(*b);
    Some(out)
}

pub(crate) fn encode_int_for_zone(value: &Value) -> Option<[u8; 8]> {
    let bits: u64 = match value {
        Value::U32(v) => *v as u64,
        Value::U64(v) => *v,
        Value::I32(v) => {
            // Sign-extend to i64, bit-cast, flip MSB.
            let widened = *v as i64;
            (widened as u64) ^ 0x8000_0000_0000_0000
        }
        Value::I64(v) => (*v as u64) ^ 0x8000_0000_0000_0000,
        // DateTime is i64 epoch-millis — same MSB-flip ordered encoding as
        // I64, so an ordered secondary index / zone map sorts timestamps
        // (including pre-epoch negatives) correctly.
        Value::DateTime(v) => (*v as u64) ^ 0x8000_0000_0000_0000,
        _ => return None,
    };
    Some(bits.to_be_bytes())
}
