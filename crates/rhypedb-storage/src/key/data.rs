//! Keys of the primary data: objects, edges, vectors, the vectorize queue,
//! per-object generations and their arena (`_into`) forms.

use bytes::{BufMut, Bytes, BytesMut};

use super::*;

impl KeyBuilder {
    /// Object key: `o:<type_id>:<object_id>`
    pub fn object(type_id: u64, object_id: u64) -> Bytes {
        let mut buf = BytesMut::with_capacity(1 + 1 + 8 + 1 + 8);
        buf.put_u8(KeyPrefix::Object as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u64(type_id);
        buf.put_u8(SEPARATOR);
        buf.put_u64(object_id);
        buf.freeze()
    }

    /// Edge key: `e:<source_id>:<rel_id>:<target_id>`
    pub fn edge(source_id: u64, rel_id: u64, target_id: u64) -> Bytes {
        let mut buf = BytesMut::with_capacity(1 + 1 + 8 + 1 + 8 + 1 + 8);
        buf.put_u8(KeyPrefix::Edge as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u64(source_id);
        buf.put_u8(SEPARATOR);
        buf.put_u64(rel_id);
        buf.put_u8(SEPARATOR);
        buf.put_u64(target_id);
        buf.freeze()
    }

    /// Reverse edge key: `r:<target_id>:<rel_id>:<source_id>`
    pub fn reverse_edge(target_id: u64, rel_id: u64, source_id: u64) -> Bytes {
        let mut buf = BytesMut::with_capacity(1 + 1 + 8 + 1 + 8 + 1 + 8);
        buf.put_u8(KeyPrefix::ReverseEdge as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u64(target_id);
        buf.put_u8(SEPARATOR);
        buf.put_u64(rel_id);
        buf.put_u8(SEPARATOR);
        buf.put_u64(source_id);
        buf.freeze()
    }

    /// Vector key: `v:<type_id>:<object_id>:<field_id>`
    pub fn vector(type_id: u64, object_id: u64, field_id: u64) -> Bytes {
        let mut buf = BytesMut::with_capacity(1 + 1 + 8 + 1 + 8 + 1 + 8);
        buf.put_u8(KeyPrefix::Vector as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u64(type_id);
        buf.put_u8(SEPARATOR);
        buf.put_u64(object_id);
        buf.put_u8(SEPARATOR);
        buf.put_u64(field_id);
        buf.freeze()
    }

    /// Prefix matching EVERY object key across all types: `o:`. Used for a
    /// count-only metering scan of the total live object population.
    pub fn all_objects_prefix() -> Bytes {
        Bytes::from_static(&[KeyPrefix::Object as u8, SEPARATOR])
    }

    /// Prefix matching EVERY forward edge across all relationships: `e:` (reverse
    /// edges live under `r:` and are NOT counted, so a link counts once). Used for
    /// a count-only metering scan.
    pub fn all_edges_prefix() -> Bytes {
        Bytes::from_static(&[KeyPrefix::Edge as u8, SEPARATOR])
    }

    /// Object prefix for scanning all objects of a type: `o:<type_id>:`
    pub fn object_prefix(type_id: u64) -> Bytes {
        let mut buf = BytesMut::with_capacity(1 + 1 + 8 + 1);
        buf.put_u8(KeyPrefix::Object as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u64(type_id);
        buf.put_u8(SEPARATOR);
        buf.freeze()
    }

    /// Edge prefix for scanning all edges from a source on a relationship: `e:<source_id>:<rel_id>:`
    pub fn edge_prefix(source_id: u64, rel_id: u64) -> Bytes {
        let mut buf = BytesMut::with_capacity(1 + 1 + 8 + 1 + 8 + 1);
        buf.put_u8(KeyPrefix::Edge as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u64(source_id);
        buf.put_u8(SEPARATOR);
        buf.put_u64(rel_id);
        buf.put_u8(SEPARATOR);
        buf.freeze()
    }

    /// Reverse edge prefix: `r:<target_id>:<rel_id>:`
    pub fn reverse_edge_prefix(target_id: u64, rel_id: u64) -> Bytes {
        let mut buf = BytesMut::with_capacity(1 + 1 + 8 + 1 + 8 + 1);
        buf.put_u8(KeyPrefix::ReverseEdge as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u64(target_id);
        buf.put_u8(SEPARATOR);
        buf.put_u64(rel_id);
        buf.put_u8(SEPARATOR);
        buf.freeze()
    }

    /// Vector prefix for scanning all vectors of a type: `v:<type_id>:`
    /// Returns all vectors across all fields for this type. The caller
    /// filters by field_id (encoded in the last 8 bytes of each key).
    pub fn vector_prefix(type_id: u64) -> Bytes {
        let mut buf = BytesMut::with_capacity(1 + 1 + 8 + 1);
        buf.put_u8(KeyPrefix::Vector as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u64(type_id);
        buf.put_u8(SEPARATOR);
        buf.freeze()
    }

    /// Vectorization queue entry: `q:<job_id>`
    /// Value contains the serialized job (type, object_id, source field, vector field, model).
    pub fn queue_entry(job_id: u64) -> Bytes {
        let mut buf = BytesMut::with_capacity(1 + 1 + 8);
        buf.put_u8(KeyPrefix::Queue as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u64(job_id);
        buf.freeze()
    }

    /// Queue prefix for scanning all pending jobs: `q:`
    pub fn queue_prefix() -> Bytes {
        let mut buf = BytesMut::with_capacity(2);
        buf.put_u8(KeyPrefix::Queue as u8);
        buf.put_u8(SEPARATOR);
        buf.freeze()
    }

    /// Prefix covering exactly the 256 queue entries whose job id lies in
    /// `[window * 256, window * 256 + 256)`: the queue prefix plus the top 7
    /// bytes of the big-endian id. Lets the vectorizer claim from a bounded,
    /// exact range instead of scanning the whole queue.
    pub fn queue_window_prefix(window: u64) -> Bytes {
        let mut buf = BytesMut::with_capacity(2 + 7);
        buf.put_u8(KeyPrefix::Queue as u8);
        buf.put_u8(SEPARATOR);
        buf.put_slice(&(window << 8).to_be_bytes()[..7]);
        buf.freeze()
    }

    /// Vector state key: `s:<type_id>:<object_id>:<field_id>`
    /// Value: state byte (0=pending, 1=indexed, 2=failed)
    pub fn vector_state(type_id: u64, object_id: u64, field_id: u64) -> Bytes {
        let mut buf = BytesMut::with_capacity(1 + 1 + 8 + 1 + 8 + 1 + 8);
        buf.put_u8(KeyPrefix::VectorState as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u64(type_id);
        buf.put_u8(SEPARATOR);
        buf.put_u64(object_id);
        buf.put_u8(SEPARATOR);
        buf.put_u64(field_id);
        buf.freeze()
    }

    /// Vector-state prefix for scanning all states of a type: `s:<type_id>:`
    /// Each full key trails `<object_id>:<field_id>` (two big-endian u64s), so a
    /// caller decodes `object_id` from bytes `[11..19]` and `field_id` from
    /// `[20..28]`.
    pub fn vector_state_type_prefix(type_id: u64) -> Bytes {
        let mut buf = BytesMut::with_capacity(1 + 1 + 8 + 1);
        buf.put_u8(KeyPrefix::VectorState as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u64(type_id);
        buf.put_u8(SEPARATOR);
        buf.freeze()
    }

    /// To-one peer-change guard key: `p:<type_id>:<object_id>` (see
    /// [`KeyPrefix::PeerGuard`]). Only ever tombstoned.
    pub fn peer_guard(type_id: u64, object_id: u64) -> Bytes {
        let mut buf = BytesMut::with_capacity(1 + 1 + 8 + 1 + 8);
        buf.put_u8(KeyPrefix::PeerGuard as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u64(type_id);
        buf.put_u8(SEPARATOR);
        buf.put_u64(object_id);
        buf.freeze()
    }

    /// Per-type generation epoch: `t:<type_id>` → u64 BE (see
    /// [`KeyPrefix::TypeEpoch`]).
    pub fn type_epoch(type_id: u64) -> Bytes {
        let mut buf = BytesMut::with_capacity(1 + 1 + 8);
        buf.put_u8(KeyPrefix::TypeEpoch as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u64(type_id);
        buf.freeze()
    }

    /// Prefix of every [`type_epoch`](Self::type_epoch) key.
    pub fn type_epoch_prefix() -> Bytes {
        Bytes::from_static(&[KeyPrefix::TypeEpoch as u8, SEPARATOR])
    }

    /// Per-object generation counter: `g:<type_id>:<object_id>` → u64 BE.
    pub fn object_version(type_id: u64, object_id: u64) -> Bytes {
        let mut buf = BytesMut::with_capacity(1 + 1 + 8 + 1 + 8);
        buf.put_u8(KeyPrefix::Generation as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u64(type_id);
        buf.put_u8(SEPARATOR);
        buf.put_u64(object_id);
        buf.freeze()
    }

    // ---------------------------------------------------------------
    // Arena-style key encoders for the cascade-delete hot path.
    //
    // Hot loops that produce ~500 tombstone keys per User-delete used to
    // do one `BytesMut::with_capacity` malloc per key. The `*_into`
    // variants append to a single caller-owned `Vec<u8>` and return the
    // (start, end) range of the bytes they wrote — the caller wraps the
    // buffer in `Bytes::from` once and `.slice(range)` each key (refcount
    // only, no further allocations). Drops ~500 small mallocs per
    // User-delete at K=100.
    // ---------------------------------------------------------------

    pub fn object_into(buf: &mut Vec<u8>, type_id: u64, object_id: u64) -> (u32, u32) {
        let start = buf.len() as u32;
        buf.push(KeyPrefix::Object as u8);
        buf.push(SEPARATOR);
        buf.extend_from_slice(&type_id.to_be_bytes());
        buf.push(SEPARATOR);
        buf.extend_from_slice(&object_id.to_be_bytes());
        (start, buf.len() as u32)
    }

    pub fn edge_into(buf: &mut Vec<u8>, source_id: u64, rel_id: u64, target_id: u64) -> (u32, u32) {
        let start = buf.len() as u32;
        buf.push(KeyPrefix::Edge as u8);
        buf.push(SEPARATOR);
        buf.extend_from_slice(&source_id.to_be_bytes());
        buf.push(SEPARATOR);
        buf.extend_from_slice(&rel_id.to_be_bytes());
        buf.push(SEPARATOR);
        buf.extend_from_slice(&target_id.to_be_bytes());
        (start, buf.len() as u32)
    }

    pub fn reverse_edge_into(
        buf: &mut Vec<u8>,
        target_id: u64,
        rel_id: u64,
        source_id: u64,
    ) -> (u32, u32) {
        let start = buf.len() as u32;
        buf.push(KeyPrefix::ReverseEdge as u8);
        buf.push(SEPARATOR);
        buf.extend_from_slice(&target_id.to_be_bytes());
        buf.push(SEPARATOR);
        buf.extend_from_slice(&rel_id.to_be_bytes());
        buf.push(SEPARATOR);
        buf.extend_from_slice(&source_id.to_be_bytes());
        (start, buf.len() as u32)
    }

    pub fn object_version_into(buf: &mut Vec<u8>, type_id: u64, object_id: u64) -> (u32, u32) {
        let start = buf.len() as u32;
        buf.push(KeyPrefix::Generation as u8);
        buf.push(SEPARATOR);
        buf.extend_from_slice(&type_id.to_be_bytes());
        buf.push(SEPARATOR);
        buf.extend_from_slice(&object_id.to_be_bytes());
        (start, buf.len() as u32)
    }

    /// Prefix for scanning every per-object generation counter: `g:`.
    /// Used at `Database::open` to repopulate the in-memory counter map.
    pub fn object_version_prefix() -> Bytes {
        let mut buf = BytesMut::with_capacity(2);
        buf.put_u8(KeyPrefix::Generation as u8);
        buf.put_u8(SEPARATOR);
        buf.freeze()
    }
}
