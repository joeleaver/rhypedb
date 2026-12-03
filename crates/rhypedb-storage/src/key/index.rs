//! Keys of the derived indexes: unique, secondary field, ordered and
//! full-text indexes, with their arena (`_into`) forms.

use bytes::{BufMut, Bytes, BytesMut};

use super::*;

impl KeyBuilder {
    /// Unique index key: `u:<type_id>:<field_id>:<value_bytes>`
    /// Maps to the object_id that holds this unique value.
    pub fn unique_index(type_id: u64, field_id: u64, value_bytes: &[u8]) -> Bytes {
        let mut buf = BytesMut::with_capacity(1 + 1 + 8 + 1 + 8 + 1 + value_bytes.len());
        buf.put_u8(KeyPrefix::Unique as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u64(type_id);
        buf.put_u8(SEPARATOR);
        buf.put_u64(field_id);
        buf.put_u8(SEPARATOR);
        buf.put_slice(value_bytes);
        buf.freeze()
    }

    /// Secondary field index key: `i:<type_id>:<field_id>:<encoded_value>:<object_id>`.
    /// `encoded_value` is the 8-byte byte-order-preserving encoding from the
    /// engine; `object_id` is big-endian u64. Empty value payload.
    pub fn field_index(
        type_id: u64,
        field_id: u64,
        encoded_value: &[u8; 8],
        object_id: u64,
    ) -> Bytes {
        let mut buf = BytesMut::with_capacity(1 + 1 + 8 + 1 + 8 + 1 + 8 + 1 + 8);
        buf.put_u8(KeyPrefix::FieldIndex as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u64(type_id);
        buf.put_u8(SEPARATOR);
        buf.put_u64(field_id);
        buf.put_u8(SEPARATOR);
        buf.put_slice(encoded_value);
        buf.put_u8(SEPARATOR);
        buf.put_u64(object_id);
        buf.freeze()
    }

    /// Prefix for scanning every entry of one type's indexed field, sorted
    /// ascending by encoded value: `i:<type_id>:<field_id>:`.
    pub fn field_index_prefix(type_id: u64, field_id: u64) -> Bytes {
        let mut buf = BytesMut::with_capacity(1 + 1 + 8 + 1 + 8 + 1);
        buf.put_u8(KeyPrefix::FieldIndex as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u64(type_id);
        buf.put_u8(SEPARATOR);
        buf.put_u64(field_id);
        buf.put_u8(SEPARATOR);
        buf.freeze()
    }

    /// Prefix for scanning every entry of one type's indexed field matching a
    /// specific value (equality lookup): `i:<type_id>:<field_id>:<encoded_value>:`.
    pub fn field_index_value_prefix(
        type_id: u64,
        field_id: u64,
        encoded_value: &[u8; 8],
    ) -> Bytes {
        let mut buf = BytesMut::with_capacity(1 + 1 + 8 + 1 + 8 + 1 + 8 + 1);
        buf.put_u8(KeyPrefix::FieldIndex as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u64(type_id);
        buf.put_u8(SEPARATOR);
        buf.put_u64(field_id);
        buf.put_u8(SEPARATOR);
        buf.put_slice(encoded_value);
        buf.put_u8(SEPARATOR);
        buf.freeze()
    }

    /// Secondary field index key for variable-length encoded values:
    /// `i:<type_id>:<field_id>:<encoded_value><object_id>`.
    ///
    /// `encoded_value` is the caller-supplied sort-preserving encoding which
    /// MUST embed its own end-of-value marker (e.g. the engine's string
    /// encoder appends `\x00\x00`). No `:` separator sits between the
    /// encoded value and the object_id — the embedded terminator already
    /// disambiguates the value's end. Empty value payload, same as the
    /// fixed-width variant; sorts ascending by encoded value then object_id.
    pub fn field_index_var(
        type_id: u64,
        field_id: u64,
        encoded_value: &[u8],
        object_id: u64,
    ) -> Bytes {
        let mut buf = BytesMut::with_capacity(1 + 1 + 8 + 1 + 8 + 1 + encoded_value.len() + 8);
        buf.put_u8(KeyPrefix::FieldIndex as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u64(type_id);
        buf.put_u8(SEPARATOR);
        buf.put_u64(field_id);
        buf.put_u8(SEPARATOR);
        buf.put_slice(encoded_value);
        buf.put_u64(object_id);
        buf.freeze()
    }

    /// Equality-prefix for the variable-length secondary index:
    /// `i:<type_id>:<field_id>:<encoded_value>`. Used for `Eq` lookups —
    /// matches every key whose encoded value equals the supplied bytes,
    /// regardless of object_id. Because `encoded_value` carries its own
    /// terminator, this prefix can't be confused with a longer value that
    /// shares the same starting bytes.
    pub fn field_index_var_value_prefix(
        type_id: u64,
        field_id: u64,
        encoded_value: &[u8],
    ) -> Bytes {
        let mut buf = BytesMut::with_capacity(1 + 1 + 8 + 1 + 8 + 1 + encoded_value.len());
        buf.put_u8(KeyPrefix::FieldIndex as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u64(type_id);
        buf.put_u8(SEPARATOR);
        buf.put_u64(field_id);
        buf.put_u8(SEPARATOR);
        buf.put_slice(encoded_value);
        buf.freeze()
    }

    pub fn unique_index_into(
        buf: &mut Vec<u8>,
        type_id: u64,
        field_id: u64,
        value_bytes: &[u8],
    ) -> (u32, u32) {
        let start = buf.len() as u32;
        buf.push(KeyPrefix::Unique as u8);
        buf.push(SEPARATOR);
        buf.extend_from_slice(&type_id.to_be_bytes());
        buf.push(SEPARATOR);
        buf.extend_from_slice(&field_id.to_be_bytes());
        buf.push(SEPARATOR);
        buf.extend_from_slice(value_bytes);
        (start, buf.len() as u32)
    }

    pub fn field_index_into(
        buf: &mut Vec<u8>,
        type_id: u64,
        field_id: u64,
        encoded_value: &[u8; 8],
        object_id: u64,
    ) -> (u32, u32) {
        let start = buf.len() as u32;
        buf.push(KeyPrefix::FieldIndex as u8);
        buf.push(SEPARATOR);
        buf.extend_from_slice(&type_id.to_be_bytes());
        buf.push(SEPARATOR);
        buf.extend_from_slice(&field_id.to_be_bytes());
        buf.push(SEPARATOR);
        buf.extend_from_slice(encoded_value);
        buf.push(SEPARATOR);
        buf.extend_from_slice(&object_id.to_be_bytes());
        (start, buf.len() as u32)
    }

    /// Arena-style variant of `field_index_var`. Layout matches the owned
    /// constructor exactly: `i:<type>:<field_id>:<encoded_value><object_id>`
    /// — no separator between the value and id (the caller-supplied
    /// terminator inside `encoded_value` already disambiguates the
    /// boundary).
    pub fn field_index_var_into(
        buf: &mut Vec<u8>,
        type_id: u64,
        field_id: u64,
        encoded_value: &[u8],
        object_id: u64,
    ) -> (u32, u32) {
        let start = buf.len() as u32;
        buf.push(KeyPrefix::FieldIndex as u8);
        buf.push(SEPARATOR);
        buf.extend_from_slice(&type_id.to_be_bytes());
        buf.push(SEPARATOR);
        buf.extend_from_slice(&field_id.to_be_bytes());
        buf.push(SEPARATOR);
        buf.extend_from_slice(encoded_value);
        buf.extend_from_slice(&object_id.to_be_bytes());
        (start, buf.len() as u32)
    }

    /// Every entry of one ordered index: `x:<type_id>:<index_id>:`.
    pub fn ordered_index_prefix(type_id: u64, index_id: u64) -> Bytes {
        let mut buf = BytesMut::with_capacity(ORDERED_INDEX_PREFIX_LEN);
        buf.put_u8(KeyPrefix::OrderedIndex as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u64(type_id);
        buf.put_u8(SEPARATOR);
        buf.put_u64(index_id);
        buf.put_u8(SEPARATOR);
        buf.freeze()
    }

    /// One ordered-index key: [`ordered_index_prefix`](Self::ordered_index_prefix)
    /// followed by `body`, the engine-encoded components and object id.
    pub fn ordered_index(type_id: u64, index_id: u64, body: &[u8]) -> Bytes {
        let mut buf = BytesMut::with_capacity(ORDERED_INDEX_PREFIX_LEN + body.len());
        buf.extend_from_slice(&Self::ordered_index_prefix(type_id, index_id));
        buf.extend_from_slice(body);
        buf.freeze()
    }

    /// An ordered index's build-state row: `y:<type_id>:<index_id>`.
    pub fn ordered_index_state(type_id: u64, index_id: u64) -> Bytes {
        let mut buf = BytesMut::with_capacity(1 + 1 + 8 + 1 + 8);
        buf.put_u8(KeyPrefix::OrderedIndexState as u8);
        buf.put_u8(SEPARATOR);
        buf.put_u64(type_id);
        buf.put_u8(SEPARATOR);
        buf.put_u64(index_id);
        buf.freeze()
    }

    /// Every ordered index's build-state row: `y:`.
    pub fn ordered_index_state_prefix() -> Bytes {
        Bytes::from_static(&[KeyPrefix::OrderedIndexState as u8, SEPARATOR])
    }

    /// `(type_id, index_id)` of a build-state row key, or `None` for a key of
    /// another shape.
    pub fn ordered_index_state_ids(key: &[u8]) -> Option<(u64, u64)> {
        if key.len() != 1 + 1 + 8 + 1 + 8 || key[0] != KeyPrefix::OrderedIndexState as u8 {
            return None;
        }
        Some((
            u64::from_be_bytes(key[2..10].try_into().ok()?),
            u64::from_be_bytes(key[11..19].try_into().ok()?),
        ))
    }
}

/// Byte length of `x:<type_id>:<index_id>:`.
pub const ORDERED_INDEX_PREFIX_LEN: usize = 1 + 1 + 8 + 1 + 8 + 1;
