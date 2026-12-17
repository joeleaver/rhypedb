use bytes::Bytes;

use crate::Result;
use crate::memtable::MemValue;

use super::SstReader;
use super::block::version_of;

/// One user key of a scan's result, with its newest visible version's value
/// (`None` for a tombstone).
type Row = (Bytes, MemValue);

impl SstReader {
    /// Like `scan_prefix`, but additionally accepts a `FieldPredicate` whose
    /// per-block satisfiability is checked against the v4 zone map. Blocks
    /// whose `min..=max` bounds for the predicate field rule out a match are
    /// skipped wholesale — no entry decode, no value compare.
    ///
    /// Caller is still responsible for re-evaluating the predicate on the
    /// returned `(user_key, value)` pairs: zone maps are a coarse-grained
    /// filter and don't guarantee every entry in a candidate block matches.
    ///
    /// For SSTs without a zone map (legacy v1-v4 files), falls back to the
    /// standard `scan_prefix` path.
    pub fn scan_prefix_filtered(
        &self,
        prefix: &[u8],
        version: u64,
        predicate: &crate::zone::FieldPredicate,
    ) -> Result<Vec<Row>> {
        let Some(zone_map) = &self.zone_map else {
            return self.scan_prefix(prefix, version);
        };

        let mut results: Vec<Row> = Vec::new();
        // The last key emitted, unless a block was skipped since.
        let mut last_user_key: Option<Bytes> = None;
        let start = self.seek_block(prefix, 0);

        'blocks: for index in start..self.index.len() {
            // The zone check is per block, not per entry, and a ruled-out block
            // is skipped without reading (or decompressing) it.
            let ruled_out = !zone_map.block_could_match(
                index,
                predicate.field_id,
                predicate.op,
                predicate.target,
            );
            if ruled_out {
                last_user_key = None;
                // Except the first: only its index key says that the rows
                // sought don't start in the block before it, so check that key.
                if index == start {
                    self.walk_block(index)?.next()?;
                }
                continue;
            }

            let mut block = self.walk_block(index)?;
            while let Some(entry) = block.next()? {
                let user_key = block.user_key(&entry);
                if user_key < prefix {
                    continue;
                }
                if !user_key.starts_with(prefix) {
                    block.check_rest()?;
                    break 'blocks;
                }
                if block.version(&entry) > version || last_user_key.as_deref() == Some(user_key) {
                    continue;
                }
                let user_key = block.user_key_bytes(&entry);
                last_user_key = Some(user_key.clone());
                results.push((user_key, block.value(&entry)));
            }
        }

        Ok(results)
    }

    /// Scan for entries whose user key starts with `prefix`, returning the latest
    /// visible version per user key at the given snapshot version.
    ///
    /// Uses the sparse index to jump directly to the relevant block instead of
    /// scanning from the start of the file. Like every scan here, a damaged
    /// block it meets is `Err(SstCorrupted)`, never a result with rows missing.
    pub fn scan_prefix(&self, prefix: &[u8], version: u64) -> Result<Vec<Row>> {
        self.scan_prefix_impl(prefix, version, usize::MAX)
    }

    /// Seek-then-scan variant of `scan_prefix_max`: skip entries whose
    /// user_key is less than `start_user_key`, then emit at most
    /// `max_distinct` distinct user keys within the `prefix` range. Powers
    /// `Gt` / `Ge` range queries on a secondary index, where the lower
    /// bound is the predicate's target value (not the field prefix itself).
    pub fn scan_from_max(
        &self,
        prefix: &[u8],
        start_user_key: &[u8],
        version: u64,
        max_distinct: usize,
    ) -> Result<Vec<Row>> {
        if max_distinct == 0 || !start_user_key.starts_with(prefix) {
            return Ok(Vec::new());
        }

        let mut results = Vec::new();
        let mut last_user_key: Option<Vec<u8>> = None;

        let mut entries = self.entry_cursor_from(self.seek_block(start_user_key, 0));
        while let Some(entry) = entries.next() {
            let (key, value) = entry?;
            let user_key = &key[..key.len() - 8];

            if user_key < start_user_key {
                continue;
            }
            if !user_key.starts_with(prefix) {
                entries.check_rest_of_block()?;
                break;
            }

            if version_of(&key) > version {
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
            let user_key_len = key.len() - 8;
            results.push((key.slice(..user_key_len), value));
            if results.len() >= max_distinct {
                break;
            }
        }

        Ok(results)
    }

    /// Bounded variant: stop after collecting `max_distinct` user keys. Used
    /// by the LSM bounded range-scan primitive that powers secondary-index
    /// `LIMIT N` push-down — cuts an O(prefix_size) per-SST walk down to
    /// O(N).
    pub fn scan_prefix_max(
        &self,
        prefix: &[u8],
        version: u64,
        max_distinct: usize,
    ) -> Result<Vec<Row>> {
        self.scan_prefix_impl(prefix, version, max_distinct)
    }

    fn scan_prefix_impl(
        &self,
        prefix: &[u8],
        version: u64,
        max_distinct: usize,
    ) -> Result<Vec<Row>> {
        if max_distinct == 0 {
            return Ok(Vec::new());
        }
        let mut results: Vec<Row> = Vec::new();

        let mut entries = self.entry_cursor_from(self.seek_block(prefix, 0));
        while let Some(entry) = entries.next() {
            let (key, value) = entry?;
            let user_key = &key[..key.len() - 8];

            // Skip entries before the prefix range.
            if user_key < prefix {
                continue;
            }

            // Stop past the prefix range.
            if !user_key.starts_with(prefix) {
                entries.check_rest_of_block()?;
                break;
            }

            if version_of(&key) > version {
                continue;
            }

            // Versions of a key are adjacent and newest first: only the last
            // emitted key can repeat (no per-key copy to remember it).
            let last = results.last().map(|(k, _)| k.as_ref());
            if last == Some(user_key) {
                continue;
            }

            if max_distinct != usize::MAX {
                crate::key::debug_assert_prefix_free(last, user_key);
            }
            // Zero-copy slice into the iterator's key Bytes (which already
            // shares the SstReader's data refcount).
            let user_key_len = key.len() - 8;
            results.push((key.slice(..user_key_len), value));
            if results.len() >= max_distinct {
                break;
            }
        }

        Ok(results)
    }

    /// The block, at or after `from`, where a walk for user keys that are, or
    /// start with, `user_key` begins: the last one whose first key is at or
    /// below all of them (`from` itself if none is).
    pub(super) fn seek_block(&self, user_key: &[u8], from: usize) -> usize {
        // The smallest internal key of those has the inverted version zero
        // (version = u64::MAX).
        let mut search_key = Vec::with_capacity(user_key.len() + 8);
        search_key.extend_from_slice(user_key);
        search_key.extend_from_slice(&[0u8; 8]);
        from + match self.index.binary_search_from(from, &search_key) {
            Ok(i) => i,
            Err(i) => i.saturating_sub(1),
        }
    }

    /// File offset of the block a scan of `prefix` starts in.
    #[cfg(test)]
    pub(in crate::sst) fn prefix_start_offset(&self, prefix: &[u8]) -> usize {
        self.index.offset(self.seek_block(prefix, 0)) as usize
    }
}
