use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use bytes::Bytes;
use crossbeam_skiplist::SkipMap;

use crate::key::{InternalKey, split_internal_key};
use crate::range_delete::{
    CoverCursor, CoveredRun, RangeTombstone, ReadAt, TOMBSTONE_OVERHEAD, TombstoneLog, TombstoneSet,
};

mod range;

/// Value stored in the memtable. `None` represents a tombstone (deletion).
pub type MemValue = Option<Bytes>;

/// Heap bytes each entry costs BEYOND its key and value bytes, counted into
/// [`MemTable::approximate_size`] so the flush threshold tracks real memory.
/// Measured with a counting allocator (`tests/memtable_memory.rs`): the skiplist
/// node — its `Bytes` key and `Option<Bytes>` value handles, the refcount/height
/// word and an average tower of next-pointers — is 88 bytes for every row size;
/// plus ~8 bytes of malloc chunk header on each of its three allocations (node,
/// key buffer, value buffer), which the counting allocator can't see but RSS
/// does. Without this a small-row memtable (index entries, postings) held
/// ~3x the configured flush size.
pub const ENTRY_OVERHEAD: usize = 88 + 3 * 8;

/// The version in an internal key (`user_key ‖ !version`).
fn entry_version(internal_key: &[u8]) -> u64 {
    split_internal_key(internal_key).1
}

/// In-memory sorted store backed by a lock-free skip list.
///
/// Supports concurrent reads and writes without locking. Entries are
/// keyed by `InternalKey` (user_key + inverted version) so that iterating
/// forward yields the newest version of each key first.
///
/// Range tombstones are kept apart from the entries and hide none of them by
/// themselves: a read asks with the tombstones of every source ([`ReadAt`]).
pub struct MemTable {
    map: SkipMap<Bytes, MemValue>,
    size_bytes: AtomicUsize,
    tombstones: TombstoneLog,
    /// Lowest and highest entry version (`u64::MAX` and 0 without entries).
    /// Widened before the entry goes in, so a reader that can see an entry
    /// finds its version inside them.
    min_version: AtomicU64,
    max_version: AtomicU64,
}

impl Default for MemTable {
    fn default() -> Self {
        Self::new()
    }
}

impl MemTable {
    pub fn new() -> Self {
        Self {
            map: SkipMap::new(),
            size_bytes: AtomicUsize::new(0),
            tombstones: TombstoneLog::default(),
            min_version: AtomicU64::new(u64::MAX),
            max_version: AtomicU64::new(0),
        }
    }

    fn note_version(&self, version: u64) {
        // Loads first: nearly every entry after a commit's first changes neither.
        if version > self.max_version.load(Ordering::Relaxed) {
            self.max_version.fetch_max(version, Ordering::Release);
        }
        if version < self.min_version.load(Ordering::Relaxed) {
            self.min_version.fetch_min(version, Ordering::Release);
        }
    }

    /// No entry visible to the caller has a higher version.
    pub(crate) fn max_entry_version(&self) -> u64 {
        self.max_version.load(Ordering::Acquire)
    }

    /// No entry visible to the caller has a lower version; `u64::MAX` without
    /// entries.
    pub(crate) fn min_entry_version(&self) -> u64 {
        self.min_version.load(Ordering::Acquire)
    }

    /// Record the range deletes of the transaction that committed at `version`.
    /// Calls are serialized by the commit lock.
    pub(crate) fn delete_ranges(&self, ranges: &[(Bytes, Bytes)], version: u64) {
        let added: usize =
            ranges.iter().map(|(f, t)| f.len() + t.len() + TOMBSTONE_OVERHEAD).sum();
        self.tombstones.append(
            ranges
                .iter()
                .map(|(from, to)| RangeTombstone { from: from.clone(), to: to.clone(), version })
                .collect(),
        );
        self.size_bytes.fetch_add(added, Ordering::Relaxed);
    }

    /// The range tombstones, as the sets a read uses.
    pub(crate) fn tombstone_sets(&self) -> Vec<Arc<TombstoneSet>> {
        self.tombstones.sets()
    }

    /// Every range tombstone, in no particular order.
    pub(crate) fn tombstones(&self) -> Vec<RangeTombstone> {
        self.tombstones.tombstones()
    }

    /// Insert a versioned key-value pair. `InternalKey::into_bytes` hands
    /// off the owned `Bytes` to the skiplist so the insert is one
    /// allocation instead of two (the previous code did
    /// `Bytes::copy_from_slice(ik.as_bytes())` which copied the buffer
    /// we'd just built).
    pub fn put(&self, user_key: &[u8], version: u64, value: Bytes) {
        let ik = InternalKey::new(user_key, version);
        let key_bytes = ik.into_bytes();
        let added = key_bytes.len() + value.len() + ENTRY_OVERHEAD;
        self.note_version(version);
        self.map.insert(key_bytes, Some(value));
        self.size_bytes.fetch_add(added, Ordering::Relaxed);
    }

    /// Insert a tombstone for a versioned key. See `put` for the
    /// `into_bytes` allocation-reuse note.
    pub fn delete(&self, user_key: &[u8], version: u64) {
        let ik = InternalKey::new(user_key, version);
        let key_bytes = ik.into_bytes();
        let added = key_bytes.len() + ENTRY_OVERHEAD;
        self.note_version(version);
        self.map.insert(key_bytes, None);
        self.size_bytes.fetch_add(added, Ordering::Relaxed);
    }

    /// Get the latest value for a user key that is visible at `version`.
    ///
    /// Returns `Some(Some(value))` if found, `Some(None)` if deleted (tombstone),
    /// or `None` if no entry exists for this key at or before `version`.
    pub fn get(&self, user_key: &[u8], version: u64) -> Option<MemValue> {
        self.get_under(user_key, version, &mut CoverCursor::none())
    }

    /// [`get`](Self::get) that finds nothing where a range tombstone of `cover`
    /// hides what this memtable holds for the key.
    pub(crate) fn get_under(
        &self,
        user_key: &[u8],
        version: u64,
        cover: &mut CoverCursor<'_>,
    ) -> Option<MemValue> {
        // Keys are raw internal-key bytes, `user_key ‖ !version`, so the visible
        // entries of `user_key` lie in `[user_key ‖ !version, user_key ‖ FF×8]`.
        // Everything in that range starts with `user_key`; it is one of
        // `user_key`'s OWN entries exactly when it is `user_key.len() + 8` bytes
        // long. Keys that extend `user_key` with 0xFF bytes can sort between its
        // versions, so they are skipped rather than ending the search (GH #27;
        // the same rule as `SstReader::point_lookup_from`).
        let lo = InternalKey::new(user_key, version).into_bytes();
        let hi = InternalKey::new(user_key, 0).into_bytes();
        let own_len = user_key.len() + 8;
        self.map
            .range(lo..=hi)
            .find(|entry| entry.key().len() == own_len)
            .filter(|entry| cover.hiding(user_key, entry_version(entry.key())).is_none())
            .map(|entry| entry.value().clone())
    }

    /// Batch point lookup. Returns one entry per input in the same order:
    /// `None` for misses, `Some(value)` (where value is the put/tombstone) for hits.
    /// Naive loop over `get` — skiplist seeks are cheap and the memtable is
    /// bounded by the flush size, so per-key amortization isn't worth a cursor
    /// implementation yet.
    pub fn multi_get<'a>(
        &self,
        user_keys: &[&[u8]],
        at: impl Into<ReadAt<'a>>,
    ) -> Vec<Option<MemValue>> {
        let at = at.into();
        let mut cover = at.cursor();
        user_keys.iter().map(|k| self.get_under(k, at.version, &mut cover)).collect()
    }

    /// Batch prefix scan. One inner Vec per input prefix, in input order.
    /// Naive loop over `scan_prefix` — same rationale as `multi_get`.
    pub fn multi_scan_prefix<'a>(
        &self,
        prefixes: &[&[u8]],
        at: impl Into<ReadAt<'a>>,
    ) -> Vec<Vec<(Bytes, MemValue)>> {
        let at = at.into();
        prefixes.iter().map(|p| self.scan_prefix(p, at)).collect()
    }

    /// Approximate heap bytes held by this memtable: every entry's key and
    /// value bytes plus [`ENTRY_OVERHEAD`], and every range tombstone's bounds
    /// plus a fixed cost.
    pub fn approximate_size(&self) -> usize {
        self.size_bytes.load(Ordering::Relaxed)
    }

    /// Number of entries (every version of every key, tombstones included) —
    /// an upper bound on distinct user keys, e.g. to size a flush's bloom.
    pub fn len(&self) -> usize {
        self.map.len()
    }

    /// Returns true if the memtable has neither entries nor range tombstones.
    pub fn is_empty(&self) -> bool {
        self.map.is_empty() && self.tombstones.is_empty()
    }

    /// Iterate all entries in sorted order. Used for flushing to SST.
    pub fn iter(&self) -> impl Iterator<Item = (Bytes, MemValue)> + '_ {
        self.map.iter().map(|e| (e.key().clone(), e.value().clone()))
    }

    /// The first `max_distinct` user keys under `prefix` at or after
    /// `start_user_key`, each with its newest version visible at `version`, in
    /// internal-key order. Powers seek-then-scan range queries on a secondary
    /// index: skip everything below the predicate's lower bound, then take the
    /// next N matches.
    ///
    /// `start_user_key` must itself begin with `prefix`; if it doesn't the
    /// scan returns nothing. A bounded scan (`max_distinct` below
    /// `usize::MAX`) needs a prefix-free keyspace under `prefix` (see
    /// [`crate::key::debug_assert_prefix_free`]); an unbounded one takes any.
    ///
    /// A key a range tombstone hides comes back as a deleted one, and a run of
    /// them is seeked past; see `SstReader::scan_from_max`.
    pub fn scan_from_max<'a>(
        &self,
        prefix: &[u8],
        start_user_key: &[u8],
        at: impl Into<ReadAt<'a>>,
        max_distinct: usize,
    ) -> Vec<(Bytes, MemValue)> {
        if max_distinct == 0 || !start_user_key.starts_with(prefix) {
            return Vec::new();
        }
        let at = at.into();
        let mut cover = at.cursor();
        let mut skip = CoveredRun::default();
        let mut start_user_key = start_user_key;
        // Version u64::MAX gives a key's lowest sort position.
        let seek = |key: &[u8]| self.map.range(InternalKey::new(key, u64::MAX).into_bytes()..);

        let mut results: Vec<(Bytes, MemValue)> = Vec::new();
        let mut taken = crate::key::TakenKeys::default();

        let mut entries = seek(start_user_key);
        while let Some(entry) = entries.next() {
            let key = entry.key();
            let Some(user_key_len) = key.len().checked_sub(8) else {
                continue;
            };
            let user_key = &key[..user_key_len];

            // Internal keys are `user_key ‖ inverted version`, so a SHORTER key
            // that is a prefix of `start_user_key` sorts among the keys that
            // extend `start_user_key`: `k`'s entries (`k‖FF…`) lie among those
            // under `k\xff`. Such a key is below the range, not past it, and the
            // walk goes on. Only a key above the range is past it: every entry
            // after one is above the range too. Same rule as
            // `SstReader::scan_from_max`.
            if user_key < start_user_key {
                continue;
            }
            if !user_key.starts_with(prefix) {
                break;
            }

            let entry_version = entry_version(key);
            if entry_version > at.version {
                continue;
            }
            if taken.is_taken(&results, key) {
                continue;
            }
            if max_distinct != usize::MAX {
                let last = results.last().map(|(k, _)| k.as_ref());
                crate::key::debug_assert_prefix_free(last, user_key);
            }
            let hiding = cover.hiding(user_key, entry_version);
            let value = if hiding.is_some() { None } else { entry.value().clone() };
            // Zero-copy: the user key is a slice of the skiplist's own key.
            results.push((key.slice(..user_key_len), value));
            if results.len() >= max_distinct {
                break;
            }
            if let Some(to) = skip.after(hiding, self.max_entry_version()) {
                start_user_key = to;
                entries = seek(to);
            }
        }

        results
    }

    /// The object ids in this memtable by the kind of their newest entry
    /// visible at `at` (see [`crate::idsum`]); one a range tombstone hides
    /// counts as deleted. Walks only the object keyspace and copies no keys.
    pub fn object_id_summary<'a>(
        &self,
        at: impl Into<ReadAt<'a>>,
    ) -> crate::idsum::ObjectIdSummary {
        let at = at.into();
        let mut cover = at.cursor();
        let prefix = [crate::key::KeyPrefix::Object as u8, crate::key::SEPARATOR];
        let scan_start = InternalKey::new(&prefix, u64::MAX);
        let scan_bytes = Bytes::copy_from_slice(scan_start.as_bytes());
        let mut summary = crate::idsum::ObjectIdSummary::default();
        for entry in self.map.range(scan_bytes..) {
            let key = entry.key();
            if key.len() < 8 {
                continue;
            }
            let user_key = &key[..key.len() - 8];
            if !user_key.starts_with(&prefix) {
                break;
            }
            let entry_version = entry_version(key);
            if entry_version > at.version {
                continue;
            }
            // Versions of a key come newest first; `record` keeps the first.
            if let Some((type_id, object_id)) = crate::idsum::object_key_ids(user_key) {
                let hidden = cover.hiding(user_key, entry_version).is_some();
                summary.record(type_id, object_id, entry.value().is_some() && !hidden);
            }
        }
        summary
    }

    /// Scan for all entries whose user key starts with `prefix`, visible at
    /// `at`. Returns (user_key, value) pairs, one per key at its latest
    /// visible version, in internal-key order. Rows a range tombstone hides
    /// are left out (where [`scan_from_max`](Self::scan_from_max) returns
    /// them as deleted).
    pub fn scan_prefix<'a>(
        &self,
        prefix: &[u8],
        at: impl Into<ReadAt<'a>>,
    ) -> Vec<(Bytes, MemValue)> {
        let at = at.into();
        let mut cover = at.cursor();
        if cover.hides_prefix(prefix, self.max_entry_version()) {
            return Vec::new();
        }
        // Build the scan start: prefix with version u64::MAX (lowest sort position for prefix).
        let scan_start = InternalKey::new(prefix, u64::MAX);
        let scan_bytes = Bytes::copy_from_slice(scan_start.as_bytes());

        let mut results: Vec<(Bytes, MemValue)> = Vec::new();
        let mut taken = crate::key::TakenKeys::default();

        for entry in self.map.range(scan_bytes..) {
            let key = entry.key();
            if key.len() < 8 {
                continue;
            }
            let user_key_len = key.len() - 8;
            let user_key = &key[..user_key_len];

            // A shorter key that `prefix` extends with FF bytes sorts among the
            // prefix's keys (`k`'s entries, `k‖FF…`, lie among those under
            // `k\xff`): it is below the range, and the walk goes on. Only a key
            // above the range is past it (see `scan_from_max`).
            if user_key < prefix {
                continue;
            }
            if !user_key.starts_with(prefix) {
                break;
            }

            // Skip if not visible at requested version.
            let entry_version = entry_version(key);
            if entry_version > at.version {
                continue;
            }

            // A row a range tombstone hides is left out. Then only the first
            // (latest) visible version per user key is taken: newest first,
            // but a key's versions can have its extensions between them (see
            // `TakenKeys`). Asked last: it takes the key for the row pushed.
            if cover.hiding(user_key, entry_version).is_some() || taken.is_taken(&results, key) {
                continue;
            }

            // Zero-copy: the user key is a slice of the skiplist's own key.
            results.push((key.slice(..user_key_len), entry.value().clone()));
        }

        results
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn put_and_get() {
        let mt = MemTable::new();
        let key = b"o:test";
        mt.put(key, 1, Bytes::from("hello"));

        let val = mt.get(key, 1);
        assert_eq!(val, Some(Some(Bytes::from("hello"))));
    }

    #[test]
    fn get_returns_none_for_missing_key() {
        let mt = MemTable::new();
        assert_eq!(mt.get(b"missing", 1), None);
    }

    #[test]
    fn get_respects_version_visibility() {
        let mt = MemTable::new();
        let key = b"o:versioned";

        mt.put(key, 1, Bytes::from("v1"));
        mt.put(key, 5, Bytes::from("v5"));
        mt.put(key, 10, Bytes::from("v10"));

        // Reading at version 1 should see v1
        assert_eq!(mt.get(key, 1), Some(Some(Bytes::from("v1"))));

        // Reading at version 7 should see v5 (latest <= 7)
        assert_eq!(mt.get(key, 7), Some(Some(Bytes::from("v5"))));

        // Reading at version 10 should see v10
        assert_eq!(mt.get(key, 10), Some(Some(Bytes::from("v10"))));

        // Reading at version 0 should see nothing
        assert_eq!(mt.get(key, 0), None);
    }

    #[test]
    fn delete_returns_tombstone() {
        let mt = MemTable::new();
        let key = b"o:deleted";

        mt.put(key, 1, Bytes::from("alive"));
        mt.delete(key, 5);

        assert_eq!(mt.get(key, 1), Some(Some(Bytes::from("alive"))));
        assert_eq!(mt.get(key, 5), Some(None)); // tombstone
        assert_eq!(mt.get(key, 10), Some(None)); // still deleted
    }

    #[test]
    fn iter_is_sorted() {
        let mt = MemTable::new();
        mt.put(b"c", 1, Bytes::from("3"));
        mt.put(b"a", 1, Bytes::from("1"));
        mt.put(b"b", 1, Bytes::from("2"));

        let keys: Vec<_> = mt.iter().map(|(k, _)| k).collect();
        let mut sorted = keys.clone();
        sorted.sort();
        assert_eq!(keys, sorted);
    }

    #[test]
    fn approximate_size_grows() {
        let mt = MemTable::new();
        assert_eq!(mt.approximate_size(), 0);

        mt.put(b"key", 1, Bytes::from("value"));
        assert!(mt.approximate_size() > 0);
    }
}
