//! The `VectorBatch` request payload.

use std::io;

/// Decode a Query request payload.
/// A decoded `REQ_VECTOR_BATCH` request: which Vector field to ingest into, and
/// the `(object_id, vector)` rows.
#[derive(Debug, Clone, PartialEq)]
pub struct VectorBatch {
    pub type_name: String,
    pub field_name: String,
    pub rows: Vec<(u64, Vec<f32>)>,
}

/// Decode a `REQ_VECTOR_BATCH` payload:
/// `[type_len:u16 BE][type utf8][field_len:u16 BE][field utf8][count:u32 BE]`
/// then `count` rows of `[object_id:u64 BE][dim:u32 BE][f32 x dim, little-endian]`.
pub fn decode_vector_batch_payload(data: &[u8]) -> io::Result<VectorBatch> {
    fn err(m: impl Into<String>) -> io::Error {
        io::Error::new(io::ErrorKind::InvalidData, m.into())
    }
    let mut pos = 0usize;

    let read_str = |data: &[u8], pos: &mut usize, what: &str| -> io::Result<String> {
        if data.len() < *pos + 2 {
            return Err(err(format!("vector-batch: {what} length missing")));
        }
        let n = u16::from_be_bytes(data[*pos..*pos + 2].try_into().unwrap()) as usize;
        *pos += 2;
        if data.len() < *pos + n {
            return Err(err(format!("vector-batch: {what} truncated")));
        }
        let s = std::str::from_utf8(&data[*pos..*pos + n])
            .map_err(|e| err(format!("vector-batch: {what} utf8: {e}")))?
            .to_string();
        *pos += n;
        Ok(s)
    };

    let type_name = read_str(data, &mut pos, "type")?;
    let field_name = read_str(data, &mut pos, "field")?;

    if data.len() < pos + 4 {
        return Err(err("vector-batch: count missing"));
    }
    let count = u32::from_be_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
    pos += 4;

    let mut rows = Vec::with_capacity(count.min(1 << 20));
    for _ in 0..count {
        if data.len() < pos + 12 {
            return Err(err("vector-batch: row header truncated"));
        }
        let object_id = u64::from_be_bytes(data[pos..pos + 8].try_into().unwrap());
        pos += 8;
        let dim = u32::from_be_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
        pos += 4;
        let byte_len = dim * 4;
        if data.len() < pos + byte_len {
            return Err(err("vector-batch: vector data truncated"));
        }
        let mut v = Vec::with_capacity(dim);
        for c in data[pos..pos + byte_len].as_chunks::<4>().0 {
            v.push(f32::from_le_bytes(*c));
        }
        pos += byte_len;
        rows.push((object_id, v));
    }
    Ok(VectorBatch {
        type_name,
        field_name,
        rows,
    })
}

/// Encode a `REQ_VECTOR_BATCH` payload — the exact inverse of
/// [`decode_vector_batch_payload`]:
/// `[type_len:u16 BE][type utf8][field_len:u16 BE][field utf8][count:u32 BE]`
/// then `count` rows of `[object_id:u64 BE][dim:u32 BE][f32 x dim, little-endian]`.
///
/// `rows` is generic over the per-row vector storage (`Vec<f32>`, `&[f32]`,
/// `[f32; N]`, …) so callers need not clone into owned `Vec`s. The byte layout is
/// identical regardless, so the server decodes any of them interchangeably.
///
/// Rows of differing dimensions still encode correctly (each row carries its own
/// `dim`); a caller that wants a uniform-dimension guarantee must check first.
pub fn encode_vector_batch_payload<V: AsRef<[f32]>>(
    type_name: &str,
    field_name: &str,
    rows: &[(u64, V)],
) -> Vec<u8> {
    let t = type_name.as_bytes();
    let f = field_name.as_bytes();
    // Capacity is a hint; use the first row's dim as the per-row estimate and
    // saturate so a pathological input can't overflow the size computation.
    let est_dim = rows.first().map(|(_, v)| v.as_ref().len()).unwrap_or(0);
    let per_row = 12usize.saturating_add(est_dim.saturating_mul(4));
    let cap = (2 + t.len() + 2 + f.len() + 4).saturating_add(rows.len().saturating_mul(per_row));
    let mut buf = Vec::with_capacity(cap);
    buf.extend_from_slice(&(t.len() as u16).to_be_bytes());
    buf.extend_from_slice(t);
    buf.extend_from_slice(&(f.len() as u16).to_be_bytes());
    buf.extend_from_slice(f);
    buf.extend_from_slice(&(rows.len() as u32).to_be_bytes());
    for (object_id, vector) in rows {
        let v = vector.as_ref();
        buf.extend_from_slice(&object_id.to_be_bytes());
        buf.extend_from_slice(&(v.len() as u32).to_be_bytes());
        for component in v {
            buf.extend_from_slice(&component.to_le_bytes());
        }
    }
    buf
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vector_batch_decode_roundtrip() {
        // Build a payload exactly as the Python client does and decode it.
        let type_name = "Doc";
        let field_name = "embedding";
        let rows: Vec<(u64, Vec<f32>)> =
            vec![(1, vec![0.5, -1.0, 2.0]), (7, vec![3.0, 4.0, 5.0])];

        let mut payload = Vec::new();
        payload.extend_from_slice(&(type_name.len() as u16).to_be_bytes());
        payload.extend_from_slice(type_name.as_bytes());
        payload.extend_from_slice(&(field_name.len() as u16).to_be_bytes());
        payload.extend_from_slice(field_name.as_bytes());
        payload.extend_from_slice(&(rows.len() as u32).to_be_bytes());
        for (id, vec) in &rows {
            payload.extend_from_slice(&id.to_be_bytes());
            payload.extend_from_slice(&(vec.len() as u32).to_be_bytes());
            for f in vec {
                payload.extend_from_slice(&f.to_le_bytes());
            }
        }

        let batch = decode_vector_batch_payload(&payload).unwrap();
        assert_eq!(batch.type_name, "Doc");
        assert_eq!(batch.field_name, "embedding");
        assert_eq!(batch.rows, rows);

        // The encoder must produce byte-identical output to the hand-built
        // payload above (and round-trip through the decoder).
        let encoded = encode_vector_batch_payload(type_name, field_name, &rows);
        assert_eq!(encoded, payload, "encoder must match the canonical layout");
        let back = decode_vector_batch_payload(&encoded).unwrap();
        assert_eq!(back, batch);

        // The encoder is generic over the vector storage: borrowed slices encode
        // identically to owned Vecs.
        let borrowed: Vec<(u64, &[f32])> =
            rows.iter().map(|(id, v)| (*id, v.as_slice())).collect();
        assert_eq!(
            encode_vector_batch_payload(type_name, field_name, &borrowed),
            payload
        );

        // An empty batch encodes a well-formed zero-count payload.
        let empty: Vec<(u64, Vec<f32>)> = Vec::new();
        let enc_empty = encode_vector_batch_payload("Doc", "embedding", &empty);
        let dec_empty = decode_vector_batch_payload(&enc_empty).unwrap();
        assert!(dec_empty.rows.is_empty());
        assert_eq!(dec_empty.type_name, "Doc");

        // Rows of DIFFERING dimensions round-trip (each row carries its own dim),
        // which is the documented guarantee and the one thing distinguishing this
        // from a flat fixed-stride layout.
        let mixed: Vec<(u64, Vec<f32>)> = vec![(1, vec![0.5, 1.0]), (2, vec![3.0, 4.0, 5.0])];
        let dec_mixed = decode_vector_batch_payload(&encode_vector_batch_payload(
            "Doc", "embedding", &mixed,
        ))
        .unwrap();
        assert_eq!(dec_mixed.rows, mixed);

        // Truncated payloads are rejected, not panicked on.
        assert!(decode_vector_batch_payload(&payload[..payload.len() - 1]).is_err());
        assert!(decode_vector_batch_payload(&[0, 1]).is_err());
    }
}
