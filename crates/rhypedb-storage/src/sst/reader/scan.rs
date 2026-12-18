use bytes::Bytes;

use crate::Result;
use crate::memtable::MemValue;

use super::SstReader;

/// One user key of a scan's result, with its newest visible version's value
/// (`None` for a tombstone).
type Row = (Bytes, MemValue);

/// What [`SstReader::scan_prefix_filtered`] found: the rows of the blocks it
/// read, and the blocks its zone map let it skip.
#[derive(Debug, PartialEq)]
pub struct FilteredScan {
    /// The file's newest visible version of each key the scan read, in scan
    /// order (`None` for a tombstone, or a key a skipped block decides).
    pub rows: Vec<Row>,
    /// The blocks skipped, ascending. Every row in them fails the predicate,
    /// but they still hold versions: a key whose newest visible version in
    /// this file lies in one is decided by this file (as a row that doesn't
    /// match), and no older source may supply it. See
    /// [`SstReader::in_skipped_blocks`].
    pub skipped: Vec<usize>,
}

impl SstReader {
    /// Like `scan_prefix`, but additionally accepts a `FieldPredicate` whose
    /// per-block satisfiability is checked against the v4 zone map. Blocks
    /// whose `min..=max` bounds for the predicate field rule out a match are
    /// skipped wholesale — no entry decode, no value compare — and listed in
    /// [`FilteredScan::skipped`].
    ///
    /// A skipped block proves that none of its rows match, not that it holds
    /// no newer version of a key: a row is never an older version that a
    /// skipped block's newer one shadows. When a key's versions straddle a
    /// skipped block and the next, and the skipped one holds its newest
    /// visible version, the key comes back as a tombstone: this file decides
    /// it, as no match. The caller is still responsible for re-evaluating the
    /// predicate on the rows (zone maps don't guarantee every entry in a read
    /// block matches), and for keeping older sources from supplying keys the
    /// skipped blocks hold (GH #144).
    ///
    /// For SSTs without a zone map (legacy v1-v4 files), falls back to the
    /// standard `scan_prefix` path.
    pub fn scan_prefix_filtered(
        &self,
        prefix: &[u8],
        version: u64,
        predicate: &crate::zone::FieldPredicate,
    ) -> Result<FilteredScan> {
        let Some(zone_map) = &self.zone_map else {
            return Ok(FilteredScan { rows: self.scan_prefix(prefix, version)?, skipped: Vec::new() });
        };

        let mut rows: Vec<Row> = Vec::new();
        let mut skipped: Vec<usize> = Vec::new();
        // The last key emitted. A skipped block between doesn't change it: the
        // key's versions there are older than the one emitted.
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
                skipped.push(index);
                // Except the first: only its index key says that the rows
                // sought don't start in the block before it, so check that key.
                if index == start {
                    self.walk_block(index)?.next()?;
                }
                continue;
            }

            // Only a block's first key can have versions in the block before
            // it. If that block was skipped, it may hold the key's newest
            // version; then the entry read here is an older one.
            let first_may_straddle = skipped.last() == Some(&(index.wrapping_sub(1)));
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
                // The skipped block decides the key when it holds a visible
                // version: its newest, which doesn't match. Its older
                // versions here must not stand in for it, and neither must an
                // older source's, so the key is a tombstone for this scan.
                let shadowed = first_may_straddle
                    && user_key == self.block_first_user_key(index)
                    && self.block_holds_visible(index - 1, user_key, version)?;
                let value = if shadowed { None } else { block.value(&entry) };
                let user_key = block.user_key_bytes(&entry);
                last_user_key = Some(user_key.clone());
                rows.push((user_key, value));
            }
        }

        Ok(FilteredScan { rows, skipped })
    }

    /// Whether block `index` holds a version of `user_key` visible at
    /// `version`.
    fn block_holds_visible(&self, index: usize, user_key: &[u8], version: u64) -> Result<bool> {
        let mut block = self.walk_block(index)?;
        while let Some(entry) = block.next()? {
            if block.user_key(&entry) == user_key && block.version(&entry) <= version {
                block.check_rest()?;
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Those of `keys` (sorted ascending, no repeats), in the same order, that
    /// may have a version in one of the blocks `skipped` (ascending, as
    /// [`scan_prefix_filtered`](Self::scan_prefix_filtered) lists them).
    /// Reads only the sparse index: one forward sweep of the keys over the
    /// spans of internal keys the skipped blocks cover.
    pub fn in_skipped_blocks<'k>(&self, keys: &[&'k Bytes], skipped: &[usize]) -> Vec<&'k Bytes> {
        if skipped.is_empty() || keys.is_empty() {
            return Vec::new();
        }
        // Each run of consecutive skipped blocks covers the internal keys from
        // its first block's first key up to the next block's first key (that
        // one too: a file written before 0.2 may repeat an entry across the
        // boundary), or to the end of the file.
        let mut spans: Vec<(&[u8], Option<&[u8]>)> = Vec::new();
        let mut run_start = 0;
        for (i, &block) in skipped.iter().enumerate() {
            if skipped.get(i + 1) == Some(&(block + 1)) {
                continue;
            }
            let after = block + 1;
            let end = (after < self.index.len()).then(|| self.index.key(after));
            spans.push((self.index.key(skipped[run_start]), end));
            run_start = i + 1;
        }

        // A key's versions lie between `key ‖ 00×8` (its newest) and
        // `key ‖ FF×8` (its oldest). The newest sort as the keys do, even when
        // one key extends another (`a ‖ 00×8` < `a\0 ‖ 00×8`), so a span that
        // ends before one key's newest version ends before every later key's.
        let mut out = Vec::new();
        let mut spans = spans.into_iter().peekable();
        for &key in keys {
            while spans.next_if(|(_, end)| end.is_some_and(|end| extended_cmp(key, 0, end).is_gt())).is_some() {}
            let Some((start, _)) = spans.peek() else {
                break;
            };
            if extended_cmp(key, 0xFF, start).is_ge() {
                out.push(key);
            }
        }
        out
    }

    /// Scan for entries whose user key starts with `prefix`, returning the latest
    /// visible version per user key at the given snapshot version.
    ///
    /// Uses the sparse index to jump directly to the relevant block instead of
    /// scanning from the start of the file. Like every scan here, a damaged
    /// block it meets is `Err(SstCorrupted)`, never a result with rows missing.
    pub fn scan_prefix(&self, prefix: &[u8], version: u64) -> Result<Vec<Row>> {
        self.scan_from_max(prefix, prefix, version, usize::MAX)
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
        let mut results: Vec<Row> = Vec::new();
        let mut taken = crate::key::TakenKeys::default();

        for index in self.seek_block(start_user_key, 0)..self.index.len() {
            let mut block = self.walk_block(index)?;
            while let Some(entry) = block.next()? {
                let user_key = block.user_key(&entry);
                if user_key < start_user_key {
                    continue;
                }
                if !user_key.starts_with(prefix) {
                    block.check_rest()?;
                    return Ok(results);
                }
                if block.version(&entry) > version {
                    continue;
                }
                // Newest first, but a key's versions can have its extensions
                // between them (see `TakenKeys`).
                if taken.is_taken(&results, block.key(&entry)) {
                    continue;
                }
                let last = results.last().map(|(k, _)| k.as_ref());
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
                results.push((block.user_key_bytes(&entry), block.value(&entry)));
                if results.len() >= max_distinct {
                    block.check_next()?;
                    return Ok(results);
                }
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
        self.scan_from_max(prefix, prefix, version, max_distinct)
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

    /// The user key of block `index`'s first entry, as the sparse index has it.
    fn block_first_user_key(&self, index: usize) -> &[u8] {
        let key = self.index.key(index);
        &key[..key.len().saturating_sub(crate::sst::format::INTERNAL_KEY_SUFFIX)]
    }

    /// File offset of the block a scan of `prefix` starts in.
    #[cfg(test)]
    pub(in crate::sst) fn prefix_start_offset(&self, prefix: &[u8]) -> usize {
        self.index.offset(self.seek_block(prefix, 0)) as usize
    }
}

/// Compare `user_key ‖ [fill; 8]`, an internal key of `user_key`, with the
/// internal key `other`, without building it.
fn extended_cmp(user_key: &[u8], fill: u8, other: &[u8]) -> std::cmp::Ordering {
    let shared = user_key.len().min(other.len());
    match user_key[..shared].cmp(&other[..shared]) {
        std::cmp::Ordering::Equal if other.len() <= user_key.len() => std::cmp::Ordering::Greater,
        std::cmp::Ordering::Equal => [fill; 8][..].cmp(&other[user_key.len()..]),
        unequal => unequal,
    }
}

#[cfg(test)]
mod tests {
    use super::extended_cmp;

    #[test]
    fn extended_cmp_orders_as_the_built_key_does() {
        let parts: [&[u8]; 9] = [b"", b"a", b"a1", b"a10", b"a1\xff", b"b", b"\x00", b"\xff", b"a1\xff\xff\xff\xff\xff\xff\xff\xff\x00"];
        for user_key in parts {
            for fill in [0x00, 0x7F, 0xFF] {
                let built = [user_key, &[fill; 8]].concat();
                for other in parts {
                    for tail in [&b""[..], &[0x00], &[0xFF; 8], &[0xFF; 9], &[0x00; 8]] {
                        let other = [other, tail].concat();
                        assert_eq!(extended_cmp(user_key, fill, &other), built.as_slice().cmp(&other), "{user_key:?} {fill} {other:?}");
                    }
                }
            }
        }
    }
}
