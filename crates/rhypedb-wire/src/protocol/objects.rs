//! Object-bearing response payloads: `Objects`, `Single`, `Scored` and
//! `Reranked`.

use std::io;

use crate::object::{serialize_fields_into, try_deserialize_fields, Object};

/// Encode a single Object to bytes (for inclusion in Objects / Single responses).
/// Writes directly into `out` — no intermediate Bytes allocation. If the
/// Object carries `raw_fields` (came straight from an LSM read via
/// `Object::from_raw`), the wire emits those bytes verbatim and skips the
/// `serialize_fields_into` pass — the on-disk format and the wire FieldMap
/// format are identical, so no transformation is needed.
pub fn encode_object(obj: &Object, out: &mut Vec<u8>) {
    let type_bytes = obj.type_name.as_bytes();
    out.extend_from_slice(&(type_bytes.len() as u16).to_be_bytes());
    out.extend_from_slice(type_bytes);
    out.extend_from_slice(&obj.id.to_be_bytes());
    if let Some(raw) = &obj.raw_fields {
        out.extend_from_slice(raw);
    } else {
        serialize_fields_into(&obj.fields, out);
    }
}

/// Decode a single Object starting at `pos`. Returns the decoded object and
/// the new position.
pub fn decode_object(data: &[u8], mut pos: usize) -> io::Result<(Object, usize)> {
    if pos + 2 > data.len() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "object header truncated"));
    }
    let type_len = u16::from_be_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
    pos += 2;

    if pos + type_len > data.len() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "object type_name truncated",
        ));
    }
    let type_name = std::str::from_utf8(&data[pos..pos + type_len])
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("type_name utf8: {e}")))?
        .to_string();
    pos += type_len;

    if pos + 8 > data.len() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "object id truncated"));
    }
    let id = u64::from_be_bytes(data[pos..pos + 8].try_into().unwrap());
    pos += 8;

    // The fields encoding is self-describing in length: count, then each field
    // with its own length-prefixed name and tagged value. `try_deserialize_fields`
    // walks it fallibly (bounds- + UTF-8-checked) — so malformed wire bytes
    // surface as `InvalidData`, never a panic — and returns the end offset.
    let (fields, end) = try_deserialize_fields(data, pos)?;
    pos = end;

    Ok((
        Object {
            type_name,
            id,
            fields,
            raw_fields: None,
        },
        pos,
    ))
}

/// Encode an Objects response payload into `out`. Caller can pre-size the
/// buffer or reuse it across responses to avoid per-query allocation.
pub fn encode_objects_payload_into(objects: &[Object], out: &mut Vec<u8>) {
    // Heuristic pre-size: ~64 bytes per object (typical small objects with
    // a few small fields). Saves the first 2-3 Vec::reserve doublings on
    // the hot 50-object response shape.
    out.reserve(4 + objects.len() * 64);
    out.extend_from_slice(&(objects.len() as u32).to_be_bytes());
    for obj in objects {
        encode_object(obj, out);
    }
}

/// Convenience wrapper. Hot callers should pre-allocate and call
/// `encode_objects_payload_into`.
pub fn encode_objects_payload(objects: &[Object]) -> Vec<u8> {
    let mut buf = Vec::new();
    encode_objects_payload_into(objects, &mut buf);
    buf
}

/// Decode an Objects response payload.
pub fn decode_objects_payload(data: &[u8]) -> io::Result<Vec<Object>> {
    if data.len() < 4 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "objects count missing"));
    }
    let count = u32::from_be_bytes(data[0..4].try_into().unwrap()) as usize;
    let mut pos = 4;
    // Don't pre-allocate to a hostile `count` (it's an unbounded u32, while the
    // payload is ≤ 16 MiB): cap the reservation and let the Vec grow. Each
    // decode_object validates, so a bogus count fails fast when bytes run out.
    let mut objects = Vec::with_capacity(count.min(4096));
    for _ in 0..count {
        let (obj, new_pos) = decode_object(data, pos)?;
        objects.push(obj);
        pos = new_pos;
    }
    Ok(objects)
}

/// Encode a `RESP_SCORED` payload into `out`: `[count]` then `[score f32 BE][object]` per row.
pub fn encode_scored_payload_into(rows: &[(Object, f32)], out: &mut Vec<u8>) {
    out.reserve(4 + rows.len() * 68);
    out.extend_from_slice(&(rows.len() as u32).to_be_bytes());
    for (obj, score) in rows {
        out.extend_from_slice(&score.to_be_bytes());
        encode_object(obj, out);
    }
}

/// Encode a `RESP_RERANKED` payload into `out`: `[count]` then
/// `[score f32 BE][rerank_score f32 BE (NaN = none)][object]` per row.
pub fn encode_reranked_payload_into(rows: &[(Object, f32, Option<f32>)], out: &mut Vec<u8>) {
    out.reserve(4 + rows.len() * 72);
    out.extend_from_slice(&(rows.len() as u32).to_be_bytes());
    for (obj, score, rerank) in rows {
        out.extend_from_slice(&score.to_be_bytes());
        out.extend_from_slice(&rerank.unwrap_or(f32::NAN).to_be_bytes());
        encode_object(obj, out);
    }
}

/// Convenience wrapper over [`encode_reranked_payload_into`].
pub fn encode_reranked_payload(rows: &[(Object, f32, Option<f32>)]) -> Vec<u8> {
    let mut buf = Vec::new();
    encode_reranked_payload_into(rows, &mut buf);
    buf
}

/// Decode a `RESP_RERANKED` payload into `(object, score, rerank_score)` rows
/// in rank order (`rerank_score` is `None` where the wire holds NaN).
pub fn decode_reranked_payload(data: &[u8]) -> io::Result<Vec<(Object, f32, Option<f32>)>> {
    if data.len() < 4 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "reranked count missing"));
    }
    let count = u32::from_be_bytes(data[0..4].try_into().unwrap()) as usize;
    let mut pos = 4;
    let mut rows = Vec::with_capacity(count.min(4096));
    for _ in 0..count {
        if pos + 8 > data.len() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "reranked row scores truncated"));
        }
        let score = f32::from_be_bytes(data[pos..pos + 4].try_into().unwrap());
        let rerank = f32::from_be_bytes(data[pos + 4..pos + 8].try_into().unwrap());
        pos += 8;
        let (obj, new_pos) = decode_object(data, pos)?;
        rows.push((obj, score, (!rerank.is_nan()).then_some(rerank)));
        pos = new_pos;
    }
    Ok(rows)
}

/// Convenience wrapper over [`encode_scored_payload_into`].
pub fn encode_scored_payload(rows: &[(Object, f32)]) -> Vec<u8> {
    let mut buf = Vec::new();
    encode_scored_payload_into(rows, &mut buf);
    buf
}

/// Decode a `RESP_SCORED` payload into `(object, score)` rows in rank order.
pub fn decode_scored_payload(data: &[u8]) -> io::Result<Vec<(Object, f32)>> {
    if data.len() < 4 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "scored count missing"));
    }
    let count = u32::from_be_bytes(data[0..4].try_into().unwrap()) as usize;
    let mut pos = 4;
    let mut rows = Vec::with_capacity(count.min(4096));
    for _ in 0..count {
        if pos + 4 > data.len() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "scored row score truncated"));
        }
        let score = f32::from_be_bytes(data[pos..pos + 4].try_into().unwrap());
        pos += 4;
        let (obj, new_pos) = decode_object(data, pos)?;
        rows.push((obj, score));
        pos = new_pos;
    }
    Ok(rows)
}

#[cfg(test)]
mod reranked_payload_tests {
    use super::*;
    use crate::object::FieldMap;

    fn obj(id: u64) -> Object {
        Object {
            type_name: "Post".into(),
            id,
            fields: FieldMap::new(),
            raw_fields: None,
        }
    }

    #[test]
    fn reranked_payload_round_trips_with_nan_meaning_none() {
        let rows = vec![(obj(1), 0.12f32, Some(4.5f32)), (obj(2), 0.08, None)];
        let bytes = encode_reranked_payload(&rows);
        let back = decode_reranked_payload(&bytes).unwrap();
        assert_eq!(back.len(), 2);
        assert_eq!((back[0].0.id, back[0].1, back[0].2), (1, 0.12, Some(4.5)));
        assert_eq!((back[1].0.id, back[1].1, back[1].2), (2, 0.08, None));
        // The wire holds NaN for the absent rerank score: row 0's second f32
        // is 4.5, row 1's is NaN.
        assert_eq!(f32::from_be_bytes(bytes[8..12].try_into().unwrap()), 4.5);
        let row1 = 4 + (bytes.len() - 4) / 2; // two rows of equal length (same-shape objects)
        let row1_rerank = f32::from_be_bytes(bytes[row1 + 4..row1 + 8].try_into().unwrap());
        assert!(row1_rerank.is_nan(), "{row1_rerank}");
        // Truncation inside the second f32 is an error, not a silent None.
        assert!(decode_reranked_payload(&bytes[..4 + 6]).is_err());
        assert!(decode_reranked_payload(&encode_reranked_payload(&[])).unwrap().is_empty());
    }
}

/// Encode a Single response payload.
pub fn encode_single_payload(object: &Object) -> Vec<u8> {
    let mut buf = Vec::new();
    encode_object(object, &mut buf);
    buf
}

/// Decode a Single response payload.
pub fn decode_single_payload(data: &[u8]) -> io::Result<Object> {
    let (obj, _) = decode_object(data, 0)?;
    Ok(obj)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::{FieldMap, Value};

    #[test]
    fn scored_payload_round_trips_and_rejects_truncation() {
        let mk = |id: u64| {
            let mut fields = FieldMap::new();
            fields.insert("name".into(), Value::String(format!("n{id}")));
            Object {
                type_name: "T".into(),
                id,
                fields,
                raw_fields: None,
            }
        };
        let rows = vec![(mk(1), 2.5f32), (mk(2), -0.25f32), (mk(3), 0.0f32)];
        let payload = encode_scored_payload(&rows);
        let back = decode_scored_payload(&payload).unwrap();
        assert_eq!(back.len(), 3);
        for ((o, sc), (bo, bsc)) in rows.iter().zip(&back) {
            assert_eq!(o.id, bo.id);
            assert_eq!(o.fields, bo.fields);
            assert_eq!(sc.to_bits(), bsc.to_bits(), "score is bit-exact");
        }
        // Empty list.
        assert!(decode_scored_payload(&encode_scored_payload(&[])).unwrap().is_empty());
        // Truncations: missing count, missing score, truncated object.
        assert!(decode_scored_payload(&payload[..2]).is_err());
        assert!(decode_scored_payload(&payload[..6]).is_err());
        assert!(decode_scored_payload(&payload[..payload.len() - 1]).is_err());
        // A count larger than the rows present fails rather than panics.
        let mut bad = payload.clone();
        bad[0..4].copy_from_slice(&9u32.to_be_bytes());
        assert!(decode_scored_payload(&bad).is_err());
    }

    fn sample_object() -> Object {
        let mut fields = FieldMap::new();
        fields.insert("name".into(), Value::String("Alice".into()));
        fields.insert("age".into(), Value::U32(30));
        fields.insert("happy".into(), Value::Bool(true));
        fields.insert("score".into(), Value::F32(99.5));
        Object {
            type_name: "User".into(),
            id: 42,
            fields,
            raw_fields: None,
        }
    }

    #[test]
    fn object_roundtrip() {
        let obj = sample_object();
        let mut buf = Vec::new();
        encode_object(&obj, &mut buf);
        let (decoded, end) = decode_object(&buf, 0).unwrap();
        assert_eq!(end, buf.len());
        assert_eq!(decoded.type_name, obj.type_name);
        assert_eq!(decoded.id, obj.id);
        assert_eq!(decoded.fields, obj.fields);
    }

    #[test]
    fn objects_payload_roundtrip() {
        let objs = vec![sample_object(), sample_object()];
        let payload = encode_objects_payload(&objs);
        let decoded = decode_objects_payload(&payload).unwrap();
        assert_eq!(decoded.len(), 2);
        for d in &decoded {
            assert_eq!(d.type_name, objs[0].type_name);
            assert_eq!(d.fields, objs[0].fields);
        }
    }

    #[test]
    fn empty_objects_payload() {
        let payload = encode_objects_payload(&[]);
        let decoded = decode_objects_payload(&payload).unwrap();
        assert!(decoded.is_empty());
    }
}
