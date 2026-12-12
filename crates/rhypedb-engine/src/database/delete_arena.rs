//! The tombstone-key arena a `delete` cascade walk fills: every key the walk
//! tombstones goes into one buffer, which is then sliced into `Bytes` keys for
//! the storage delete batch.

use bytes::Bytes;
use rhypedb_storage::key::KeyBuilder;
use rhypedb_storage::mvcc::Transaction;

use super::conflict_tokens::{self, EdgeSet};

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
///
/// It also collects the conflict tokens the walk decides on (see
/// `conflict_tokens`): the edge sets of each deleted object, which it guards,
/// and each deleted object's removal, which it claims. They live in their own
/// buffer, so [`truncate`](Self::truncate) leaves them alone: it only runs on
/// a deny, which fails the whole delete, and a failed delete commits nothing.
pub(super) struct TombstoneArena {
    buf: Vec<u8>,
    ranges: Vec<(u32, u32)>,
    tokens: Vec<u8>,
    /// Ranges in `tokens` to record as read guards.
    guarded: Vec<(u32, u32)>,
    /// Ranges in `tokens` to record as claimed conflict tokens.
    claimed: Vec<(u32, u32)>,
}

impl TombstoneArena {
    pub(super) fn new() -> Self {
        Self {
            buf: Vec::with_capacity(16 * 1024),
            ranges: Vec::with_capacity(512),
            tokens: Vec::new(),
            guarded: Vec::new(),
            claimed: Vec::new(),
        }
    }

    /// Guard `object_id`'s set of `rel_id` edges in direction `set`: the
    /// delete walked it (or, for a to-one relation read from a cover, relies
    /// on it), so an edge added to or removed from it by a transaction that
    /// commits after the delete's snapshot must fail the delete.
    pub(super) fn guard_edge_set(&mut self, set: EdgeSet, object_id: u64, rel_id: u64) {
        let r = conflict_tokens::edge_set_token_into(&mut self.tokens, set, object_id, rel_id);
        self.guarded.push(r);
    }

    /// Claim the removal of `(type_id, object_id)`, so a transaction that
    /// linked to it on the strength of it existing fails if it commits after
    /// this delete.
    pub(super) fn claim_object_removal(&mut self, type_id: u64, object_id: u64) {
        let r = conflict_tokens::object_removal_token_into(&mut self.tokens, type_id, object_id);
        self.claimed.push(r);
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
        keys: &rhypedb_storage::key::FulltextKeys,
        encoded_term: &[u8],
        object_id: u64,
    ) {
        let r = keys.posting_into(&mut self.buf, encoded_term, object_id);
        self.ranges.push(r);
    }

    pub(super) fn push_fulltext_doc(&mut self, keys: &rhypedb_storage::key::FulltextKeys, object_id: u64) {
        let r = keys.doc_into(&mut self.buf, object_id);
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

    /// Record the collected conflict tokens in `txn` (guards as read guards,
    /// removals as claimed tokens), as refcount-only slices of one buffer.
    pub(super) fn record_conflict_tokens(&mut self, txn: &mut Transaction) {
        let tokens = Bytes::from(std::mem::take(&mut self.tokens));
        for (s, e) in self.guarded.drain(..) {
            txn.record_read_guard(tokens.slice(s as usize..e as usize));
        }
        for (s, e) in self.claimed.drain(..) {
            txn.record_conflict_token(tokens.slice(s as usize..e as usize));
        }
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
