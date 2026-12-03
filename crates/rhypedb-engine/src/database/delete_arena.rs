//! The tombstone-key arena a `delete` cascade walk fills: every key the walk
//! tombstones goes into one buffer, which is then sliced into `Bytes` keys for
//! the storage delete batch.

use bytes::Bytes;
use rhypedb_storage::key::KeyBuilder;

/// Arena for tombstone keys produced by a single `delete` cascade walk.
/// All key bytes go into ONE owned `Vec<u8>` and each push records the
/// `(start, end)` byte range. When the cascade walk is done, the caller
/// freezes the buffer into a `Bytes` and slices each range into a
/// refcount-only view to hand to `storage.delete_batch`.
///
/// Replaces the historical `Vec<Bytes>` accumulator where every key was
/// a separate small `BytesMut::with_capacity` allocation — at K=100
/// cascading ratings that's ~500 mallocs per User-delete swapped for a
/// single buffer allocation.
pub(super) struct TombstoneArena {
    buf: Vec<u8>,
    ranges: Vec<(u32, u32)>,
}

impl TombstoneArena {
    pub(super) fn new() -> Self {
        Self {
            buf: Vec::with_capacity(16 * 1024),
            ranges: Vec::with_capacity(512),
        }
    }

    pub(super) fn push_object(&mut self, type_id: u64, object_id: u64) {
        let r = KeyBuilder::object_into(&mut self.buf, type_id, object_id);
        self.ranges.push(r);
    }

    pub(super) fn push_edge(&mut self, source_id: u64, rel_id: u64, target_id: u64) {
        let r = KeyBuilder::edge_into(&mut self.buf, source_id, rel_id, target_id);
        self.ranges.push(r);
    }

    pub(super) fn push_reverse_edge(&mut self, target_id: u64, rel_id: u64, source_id: u64) {
        let r = KeyBuilder::reverse_edge_into(&mut self.buf, target_id, rel_id, source_id);
        self.ranges.push(r);
    }

    pub(super) fn push_object_version(&mut self, type_id: u64, object_id: u64) {
        let r = KeyBuilder::object_version_into(&mut self.buf, type_id, object_id);
        self.ranges.push(r);
    }

    pub(super) fn push_unique_index(&mut self, type_id: u64, field_id: u64, value_bytes: &[u8]) {
        let r = KeyBuilder::unique_index_into(&mut self.buf, type_id, field_id, value_bytes);
        self.ranges.push(r);
    }

    pub(super) fn push_field_index(
        &mut self,
        type_id: u64,
        field_id: u64,
        encoded_value: &[u8; 8],
        object_id: u64,
    ) {
        let r = KeyBuilder::field_index_into(
            &mut self.buf,
            type_id,
            field_id,
            encoded_value,
            object_id,
        );
        self.ranges.push(r);
    }

    pub(super) fn push_field_index_var(
        &mut self,
        type_id: u64,
        field_id: u64,
        encoded_value: &[u8],
        object_id: u64,
    ) {
        let r = KeyBuilder::field_index_var_into(
            &mut self.buf,
            type_id,
            field_id,
            encoded_value,
            object_id,
        );
        self.ranges.push(r);
    }

    /// An ordered-index entry's key (`x:`), built whole by its index.
    pub(super) fn push_ordered_index_entry(&mut self, key: &[u8]) {
        let start = self.buf.len() as u32;
        self.buf.extend_from_slice(key);
        self.ranges.push((start, self.buf.len() as u32));
    }

    pub(super) fn push_fulltext_posting(
        &mut self,
        type_id: u64,
        field_id: u64,
        generation: u32,
        encoded_term: &[u8],
        object_id: u64,
    ) {
        let r = KeyBuilder::fulltext_posting_into(
            &mut self.buf,
            type_id,
            field_id,
            generation,
            encoded_term,
            object_id,
        );
        self.ranges.push(r);
    }

    pub(super) fn push_fulltext_doc(&mut self, type_id: u64, field_id: u64, generation: u32, object_id: u64) {
        let r = KeyBuilder::fulltext_doc_into(&mut self.buf, type_id, field_id, generation, object_id);
        self.ranges.push(r);
    }

    pub(super) fn len(&self) -> usize {
        self.ranges.len()
    }

    /// Reserve capacity for `n` additional ranges. Used at points where
    /// we know the inbound scan size to avoid Vec doublings.
    pub(super) fn reserve(&mut self, n: usize) {
        self.ranges.reserve(n);
    }

    /// Roll back to a previous range count — used when a deny violation
    /// aborts mid-cascade and we need the parent's earlier-staged keys
    /// to remain but our own to disappear. Truncating the byte buffer to
    /// match keeps the arena tight even on the error path.
    pub(super) fn truncate(&mut self, ranges_len: usize) {
        let new_buf_len = if ranges_len == 0 {
            0
        } else {
            self.ranges[ranges_len - 1].1 as usize
        };
        self.ranges.truncate(ranges_len);
        self.buf.truncate(new_buf_len);
    }

    /// Consume the arena and produce one `Bytes` per recorded range.
    /// `Bytes::from(buf)` is O(1) (owns the Vec) and `.slice(range)` is
    /// refcount-only — no per-key heap allocation.
    pub(super) fn into_keys(self) -> Vec<Bytes> {
        let buf_bytes = Bytes::from(self.buf);
        self.ranges
            .iter()
            .map(|&(s, e)| buf_bytes.slice(s as usize..e as usize))
            .collect()
    }
}
