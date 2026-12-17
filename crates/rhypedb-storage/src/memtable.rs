use bytes::Bytes;
use crossbeam_skiplist::SkipMap;

use crate::key::InternalKey;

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

/// In-memory sorted store backed by a lock-free skip list.
///
/// Supports concurrent reads and writes without locking. Entries are
/// keyed by `InternalKey` (user_key + inverted version) so that iterating
/// forward yields the newest version of each key first.
pub struct MemTable {
    map: SkipMap<Bytes, MemValue>,
    size_bytes: std::sync::atomic::AtomicUsize,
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
            size_bytes: std::sync::atomic::AtomicUsize::new(0),
        }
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
        self.map.insert(key_bytes, Some(value));
        self.size_bytes
            .fetch_add(added, std::sync::atomic::Ordering::Relaxed);
    }

    /// Insert a tombstone for a versioned key. See `put` for the
    /// `into_bytes` allocation-reuse note.
    pub fn delete(&self, user_key: &[u8], version: u64) {
        let ik = InternalKey::new(user_key, version);
        let key_bytes = ik.into_bytes();
        let added = key_bytes.len() + ENTRY_OVERHEAD;
        self.map.insert(key_bytes, None);
        self.size_bytes
            .fetch_add(added, std::sync::atomic::Ordering::Relaxed);
    }

    /// Get the latest value for a user key that is visible at `version`.
    ///
    /// Returns `Some(Some(value))` if found, `Some(None)` if deleted (tombstone),
    /// or `None` if no entry exists for this key at or before `version`.
    pub fn get(&self, user_key: &[u8], version: u64) -> Option<MemValue> {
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
            .map(|entry| entry.value().clone())
    }

    /// Batch point lookup. Returns one entry per input in the same order:
    /// `None` for misses, `Some(value)` (where value is the put/tombstone) for hits.
    /// Naive loop over `get` — skiplist seeks are cheap and the memtable is
    /// bounded by the flush size, so per-key amortization isn't worth a cursor
    /// implementation yet.
    pub fn multi_get(&self, user_keys: &[&[u8]], version: u64) -> Vec<Option<MemValue>> {
        user_keys.iter().map(|k| self.get(k, version)).collect()
    }

    /// Batch prefix scan. One inner Vec per input prefix, in input order.
    /// Naive loop over `scan_prefix` — same rationale as `multi_get`.
    pub fn multi_scan_prefix(
        &self,
        prefixes: &[&[u8]],
        version: u64,
    ) -> Vec<Vec<(Bytes, MemValue)>> {
        prefixes
            .iter()
            .map(|p| self.scan_prefix(p, version))
            .collect()
    }

    /// Approximate heap bytes held by this memtable: every entry's key and
    /// value bytes plus [`ENTRY_OVERHEAD`].
    pub fn approximate_size(&self) -> usize {
        self.size_bytes.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Number of entries (every version of every key, tombstones included) —
    /// an upper bound on distinct user keys, e.g. to size a flush's bloom.
    pub fn len(&self) -> usize {
        self.map.len()
    }

    /// Returns true if the memtable has no entries.
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }

    /// Iterate all entries in sorted order. Used for flushing to SST.
    pub fn iter(&self) -> impl Iterator<Item = (Bytes, MemValue)> + '_ {
        self.map
            .iter()
            .map(|e| (e.key().clone(), e.value().clone()))
    }

    /// Like `scan_prefix_max`, but begins emitting at the first user_key
    /// `>= start_user_key` (within the `prefix` range) instead of at the
    /// prefix's natural start. Powers seek-then-scan range queries on a
    /// secondary index: skip everything below the predicate's lower bound,
    /// then take the next N matches.
    ///
    /// `start_user_key` must itself begin with `prefix`; if it doesn't the
    /// scan returns nothing.
    pub fn scan_from_max(
        &self,
        prefix: &[u8],
        start_user_key: &[u8],
        version: u64,
        max_distinct: usize,
    ) -> Vec<(Bytes, MemValue)> {
        if max_distinct == 0 || !start_user_key.starts_with(prefix) {
            return Vec::new();
        }
        // Same skip-list seek trick as scan_prefix_max — version u64::MAX
        // gives the lowest sort position for `start_user_key`.
        let scan_start = InternalKey::new(start_user_key, u64::MAX);
        let scan_bytes = Bytes::copy_from_slice(scan_start.as_bytes());

        let mut results = Vec::new();
        let mut last_user_key: Option<Vec<u8>> = None;

        for entry in self.map.range(scan_bytes..) {
            let key = entry.key();
            if key.len() < 8 {
                continue;
            }
            let user_key = &key[..key.len() - 8];

            // Internal keys are `user_key ‖ inverted version`, so a SHORTER user key
            // that is a prefix of `start_user_key` can sort after the seek point: a
            // resumed scan starting at `hw\0` would otherwise re-read `hw` itself (the
            // previous chunk's high-water key). Same guard as `SstReader::scan_from_max`.
            if user_key < start_user_key {
                continue;
            }
            if !user_key.starts_with(prefix) {
                break;
            }

            let ver_bytes: [u8; 8] = key[key.len() - 8..].try_into().unwrap();
            let entry_version = !u64::from_be_bytes(ver_bytes);
            if entry_version > version {
                continue;
            }

            let same_key = last_user_key
                .as_ref()
                .is_some_and(|prev| prev.as_slice() == user_key);
            if same_key {
                continue;
            }

            if max_distinct != usize::MAX {
                crate::key::debug_assert_prefix_free(last_user_key.as_deref(), user_key);
            }
            last_user_key = Some(user_key.to_vec());
            results.push((Bytes::copy_from_slice(user_key), entry.value().clone()));
            if results.len() >= max_distinct {
                break;
            }
        }

        results
    }

    /// Same as `scan_prefix` but stops after collecting `max_distinct` user
    /// keys. Used by bounded range scans for `LIMIT N` push-down — capping
    /// per-layer emission turns an O(prefix_size) walk into O(N) without
    /// breaking layer-merge correctness when the caller can tolerate
    /// occasional shadow effects (e.g. secondary-index workloads where
    /// updates are rare relative to the prefix size).
    pub fn scan_prefix_max(
        &self,
        prefix: &[u8],
        version: u64,
        max_distinct: usize,
    ) -> Vec<(Bytes, MemValue)> {
        if max_distinct == 0 {
            return Vec::new();
        }
        let scan_start = InternalKey::new(prefix, u64::MAX);
        let scan_bytes = Bytes::copy_from_slice(scan_start.as_bytes());

        let mut results = Vec::new();
        let mut last_user_key: Option<Vec<u8>> = None;

        for entry in self.map.range(scan_bytes..) {
            let key = entry.key();
            if key.len() < 8 {
                continue;
            }
            let user_key = &key[..key.len() - 8];

            if !user_key.starts_with(prefix) {
                break;
            }

            let ver_bytes: [u8; 8] = key[key.len() - 8..].try_into().unwrap();
            let entry_version = !u64::from_be_bytes(ver_bytes);
            if entry_version > version {
                continue;
            }

            let same_key = last_user_key
                .as_ref()
                .is_some_and(|prev| prev.as_slice() == user_key);
            if same_key {
                continue;
            }

            if max_distinct != usize::MAX {
                crate::key::debug_assert_prefix_free(last_user_key.as_deref(), user_key);
            }
            last_user_key = Some(user_key.to_vec());
            results.push((Bytes::copy_from_slice(user_key), entry.value().clone()));
            if results.len() >= max_distinct {
                break;
            }
        }

        results
    }

    /// The object ids in this memtable by the kind of their newest entry
    /// visible at `version` (see [`crate::idsum`]). Walks only the object
    /// keyspace and copies no keys.
    pub fn object_id_summary(&self, version: u64) -> crate::idsum::ObjectIdSummary {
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
            let entry_version = !u64::from_be_bytes(key[key.len() - 8..].try_into().unwrap());
            if entry_version > version {
                continue;
            }
            // Versions of a key come newest first; `record` keeps the first.
            if let Some((type_id, object_id)) = crate::idsum::object_key_ids(user_key) {
                summary.record(type_id, object_id, entry.value().is_some());
            }
        }
        summary
    }

    /// Scan for all entries whose user key starts with `prefix`, visible at `version`.
    /// Returns (user_key, value) pairs, deduplicated to the latest visible version per key.
    pub fn scan_prefix(&self, prefix: &[u8], version: u64) -> Vec<(Bytes, MemValue)> {
        // Build the scan start: prefix with version u64::MAX (lowest sort position for prefix).
        let scan_start = InternalKey::new(prefix, u64::MAX);
        let scan_bytes = Bytes::copy_from_slice(scan_start.as_bytes());

        let mut results: Vec<(Bytes, MemValue)> = Vec::new();

        for entry in self.map.range(scan_bytes..) {
            let key = entry.key();
            if key.len() < 8 {
                continue;
            }
            let user_key_len = key.len() - 8;
            let user_key = &key[..user_key_len];

            // Stop if past the prefix range.
            if !user_key.starts_with(prefix) {
                break;
            }

            // Decode version.
            let ver_bytes: [u8; 8] = key[user_key_len..].try_into().unwrap();
            let entry_version = !u64::from_be_bytes(ver_bytes);

            // Skip if not visible at requested version.
            if entry_version > version {
                continue;
            }

            // Deduplicate: only take the first (latest) visible version per
            // user key. Versions of a key are adjacent and newest first, so
            // the last emitted key is the only one an entry can repeat.
            if results
                .last()
                .is_some_and(|(prev, _)| prev.as_ref() == user_key)
            {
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
