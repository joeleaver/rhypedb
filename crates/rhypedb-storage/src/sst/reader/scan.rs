use bytes::Bytes;

use crate::Result;
use crate::memtable::MemValue;
use crate::range_delete::{CoveredRun, ReadAt};

use super::SstReader;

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
    /// standard `scan_prefix` path. Rows a range tombstone hides are left out,
    /// as there.
    pub fn scan_prefix_filtered<'a>(
        &self,
        prefix: &[u8],
        at: impl Into<ReadAt<'a>>,
        predicate: &crate::zone::FieldPredicate,
    ) -> Result<Vec<Row>> {
        let at = at.into();
        let Some(zone_map) = &self.zone_map else {
            return self.scan_prefix(prefix, at);
        };
        let mut cover = at.cursor();
        if cover.hides_prefix(prefix, self.max_entry_version()) {
            return Ok(Vec::new());
        }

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
                let version = block.version(&entry);
                if version > at.version
                    || last_user_key.as_deref() == Some(user_key)
                    || cover.hiding(user_key, version).is_some()
                {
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
    ///
    /// Rows a range tombstone hides are left out. It never seeks past a run of
    /// them, since a stored key that prefixes another could be missed (see
    /// [`crate::range_delete`]), but skips the file when they cover the prefix.
    pub fn scan_prefix<'a>(&self, prefix: &[u8], at: impl Into<ReadAt<'a>>) -> Result<Vec<Row>> {
        let at = at.into();
        let mut cover = at.cursor();
        let mut results: Vec<Row> = Vec::new();
        if cover.hides_prefix(prefix, self.max_entry_version()) {
            return Ok(results);
        }

        for index in self.seek_block(prefix, 0)..self.index.len() {
            let mut block = self.walk_block(index)?;
            while let Some(entry) = block.next()? {
                let user_key = block.user_key(&entry);
                if user_key < prefix {
                    continue;
                }
                if !user_key.starts_with(prefix) {
                    block.check_rest()?;
                    return Ok(results);
                }
                let version = block.version(&entry);
                if version > at.version {
                    continue;
                }
                // Versions of a key are adjacent and newest first: only the last
                // emitted key can repeat (no per-key copy to remember it).
                let last = results.last().map(|(k, _)| k.as_ref());
                if last == Some(user_key) || cover.hiding(user_key, version).is_some() {
                    continue;
                }
                results.push((block.user_key_bytes(&entry), block.value(&entry)));
            }
        }

        Ok(results)
    }

    /// Seek-then-scan variant of `scan_prefix_max`: skip entries whose
    /// user_key is less than `start_user_key`, then emit at most
    /// `max_distinct` distinct user keys within the `prefix` range. Powers
    /// `Gt` / `Ge` range queries on a secondary index, where the lower
    /// bound is the predicate's target value (not the field prefix itself).
    ///
    /// A key a range tombstone hides comes back as a deleted one. When that
    /// tombstone hides everything this file holds in its range, the rest of the
    /// range is seeked past, so a long deleted run costs two rows.
    pub fn scan_from_max<'a>(
        &self,
        prefix: &[u8],
        start_user_key: &[u8],
        at: impl Into<ReadAt<'a>>,
        max_distinct: usize,
    ) -> Result<Vec<Row>> {
        if max_distinct == 0 || !start_user_key.starts_with(prefix) {
            return Ok(Vec::new());
        }
        let at = at.into();
        let mut cover = at.cursor();
        let mut skip = CoveredRun::default();
        let mut start_user_key = start_user_key;
        let mut results: Vec<Row> = Vec::new();

        let mut index = self.seek_block(start_user_key, 0);
        'blocks: while index < self.index.len() {
            let mut block = self.walk_block(index)?;
            index += 1;
            while let Some(entry) = block.next()? {
                let user_key = block.user_key(&entry);
                if user_key < start_user_key {
                    continue;
                }
                if !user_key.starts_with(prefix) {
                    block.check_rest()?;
                    return Ok(results);
                }
                let version = block.version(&entry);
                if version > at.version {
                    continue;
                }
                // Versions of a key are adjacent and newest first: only the last
                // emitted key can repeat (no per-key copy to remember it).
                let last = results.last().map(|(k, _)| k.as_ref());
                if last == Some(user_key) {
                    continue;
                }
                let hiding = cover.hiding(user_key, version);
                if cfg!(debug_assertions)
                    && max_distinct != usize::MAX
                    && crate::key::follows_its_extension(last, user_key)
                {
                    // A damaged key is an error. If it isn't one, the caller
                    // broke the rule, and the walk ends here either way.
                    let user_key = user_key.to_vec();
                    block.check_rest()?;
                    crate::key::debug_assert_prefix_free(last, &user_key);
                }
                let value = block.value(&entry).filter(|_| hiding.is_none());
                results.push((block.user_key_bytes(&entry), value));
                if results.len() >= max_distinct {
                    block.check_next()?;
                    return Ok(results);
                }
                if let Some(to) = skip.after(hiding, self.max_entry_version()) {
                    // Every row before `to` is hidden: go on from there, in
                    // this block if it holds `to`'s rows, else in the one that
                    // does.
                    start_user_key = to;
                    let next = self.seek_block(to, index - 1);
                    if next >= index {
                        index = next;
                        continue 'blocks;
                    }
                }
            }
        }

        Ok(results)
    }

    /// Bounded variant: stop after collecting `max_distinct` user keys. Used
    /// by the LSM bounded range-scan primitive that powers secondary-index
    /// `LIMIT N` push-down — cuts an O(prefix_size) per-SST walk down to
    /// O(N).
    pub fn scan_prefix_max<'a>(
        &self,
        prefix: &[u8],
        at: impl Into<ReadAt<'a>>,
        max_distinct: usize,
    ) -> Result<Vec<Row>> {
        self.scan_from_max(prefix, prefix, at, max_distinct)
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
