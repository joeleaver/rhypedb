use bytes::Bytes;

use crate::range_delete::{CoveredRun, ReadAt};
use crate::sst::format::{SST_MAGIC, TOMBSTONE_MARKER};

use super::SstReader;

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
    /// For SSTs without a zone map (legacy v1-v3 files, or v4 files written
    /// with no extractor), falls back to the standard `scan_prefix` path.
    pub fn scan_prefix_filtered<'a>(
        &self,
        prefix: &[u8],
        at: impl Into<ReadAt<'a>>,
        predicate: &crate::zone::FieldPredicate,
    ) -> Vec<(Bytes, Option<Bytes>)> {
        let at = at.into();
        let version = at.version;
        let mut cover = at.cursor();
        if cover.hides_prefix(prefix, self.max_entry_version()) {
            return Vec::new();
        }
        // v6 walks block-by-block (the absolute-offset cursor below has no
        // compressed-file analogue). The block-aware path additionally skips
        // decompressing any zone-pruned block.
        if self.compressed() {
            return self.scan_prefix_filtered_v6(prefix, at, predicate);
        }

        let Some(zone_map) = &self.zone_map else {
            return self.scan_prefix(prefix, at);
        };

        let mut results = Vec::new();
        let mut last_user_key: Option<Vec<u8>> = None;
        let start = self.prefix_start_offset(prefix);

        // We walk the same entry stream as `scan_prefix`, but track the
        // current sparse-index block so we can consult the zone map. The
        // zone check fires ONCE per block (when first entering it), not per
        // entry — checking per entry was a real ~10 ms-per-query regression
        // on the 100 K filter bench because the HashMap lookup ran 25 K
        // times instead of 6 K times per SST.
        let mut block_idx = self.block_idx_for_offset(start);
        let mut pos = start;
        let data_end = self.data_end;
        let mut current_block_passed = usize::MAX;

        while pos < data_end {
            // First-touch zone check for this block. Cached so subsequent
            // entries in the same block skip the HashMap lookup.
            if block_idx != current_block_passed {
                if !zone_map.block_could_match(
                    block_idx,
                    predicate.field_id,
                    predicate.op,
                    predicate.target,
                ) {
                    // Jump to the start of the next block (or end-of-data).
                    pos = self.block_end_offset(block_idx);
                    block_idx += 1;
                    last_user_key = None;
                    continue;
                }
                current_block_passed = block_idx;
            }

            // Decode entry. If we cross a block boundary mid-scan, advance
            // block_idx so the next iteration sees up-to-date zone bounds.
            let key_len =
                u32::from_be_bytes(self.data[pos..pos + 4].try_into().unwrap()) as usize;
            let value_len_raw =
                u32::from_be_bytes(self.data[pos + 4..pos + 8].try_into().unwrap());
            let key_start = pos + 8;
            let key_end = key_start + key_len;
            let is_tomb = value_len_raw == TOMBSTONE_MARKER;
            let val_len = if is_tomb { 0 } else { value_len_raw as usize };
            let val_end = key_end + val_len;
            if key_len < 8 {
                pos = val_end;
                continue;
            }

            let user_key = &self.data[key_start..key_end - 8];
            if user_key < prefix {
                pos = val_end;
                while block_idx + 1 < self.index.len()
                    && pos >= self.index.offset(block_idx + 1) as usize
                {
                    block_idx += 1;
                }
                continue;
            }
            if !user_key.starts_with(prefix) {
                break;
            }

            let ver_bytes: [u8; 8] = self.data[key_end - 8..key_end].try_into().unwrap();
            let entry_version = !u64::from_be_bytes(ver_bytes);
            if entry_version > version {
                pos = val_end;
                while block_idx + 1 < self.index.len()
                    && pos >= self.index.offset(block_idx + 1) as usize
                {
                    block_idx += 1;
                }
                continue;
            }

            let same_key = last_user_key
                .as_ref()
                .is_some_and(|prev| prev.as_slice() == user_key);
            if !same_key && cover.hiding(user_key, entry_version).is_none() {
                last_user_key = Some(user_key.to_vec());
                let value = if is_tomb {
                    None
                } else {
                    Some(self.data.slice(key_start + key_len..val_end))
                };
                results.push((self.data.slice(key_start..key_end - 8), value));
            }
            pos = val_end;
            while block_idx + 1 < self.index.len()
                && pos >= self.index.offset(block_idx + 1) as usize
            {
                block_idx += 1;
            }
        }

        results
    }

    /// v6 (per-block-compressed) implementation of `scan_prefix_filtered`. Walks
    /// whole sparse-index blocks: the zone check is per-block, so a pruned block
    /// is skipped WITHOUT decompressing it. Semantics match the v5 path exactly
    /// — including resetting the cross-block dedup key when a block is skipped —
    /// so a v5 SST and a v6 SST of the same data return identical results.
    fn scan_prefix_filtered_v6(
        &self,
        prefix: &[u8],
        at: ReadAt<'_>,
        predicate: &crate::zone::FieldPredicate,
    ) -> Vec<(Bytes, Option<Bytes>)> {
        let Some(zone_map) = &self.zone_map else {
            return self.scan_prefix(prefix, at);
        };

        let version = at.version;
        let mut cover = at.cursor();
        let mut results = Vec::new();
        let mut last_user_key: Option<Vec<u8>> = None;
        let start_block = self.block_idx_for_offset(self.prefix_start_offset(prefix));

        let mut bi = start_block;
        'blocks: while bi < self.index.len() {
            // Per-block zone check. A pruned block is skipped without a
            // decompress; matching v5, the dedup key resets across a skip.
            if !zone_map.block_could_match(
                bi,
                predicate.field_id,
                predicate.op,
                predicate.target,
            ) {
                bi += 1;
                last_user_key = None;
                continue;
            }

            let blk = match self.block(bi) {
                Ok(b) => b,
                Err(_) => break, // corrupt block: stop cleanly (scans can't error)
            };
            let mut pos = 0usize;
            while pos + 8 <= blk.len() {
                let key_len = u32::from_be_bytes(blk[pos..pos + 4].try_into().unwrap()) as usize;
                let value_len_raw =
                    u32::from_be_bytes(blk[pos + 4..pos + 8].try_into().unwrap());
                let key_start = pos + 8;
                let key_end = key_start + key_len;
                if key_end > blk.len() {
                    break;
                }
                let is_tomb = value_len_raw == TOMBSTONE_MARKER;
                let val_len = if is_tomb { 0 } else { value_len_raw as usize };
                let val_end = key_end + val_len;
                if val_end > blk.len() {
                    break;
                }
                if key_len < 8 {
                    pos = val_end;
                    continue;
                }

                let user_key = &blk[key_start..key_end - 8];
                if user_key < prefix {
                    pos = val_end;
                    continue;
                }
                if !user_key.starts_with(prefix) {
                    break 'blocks; // past the prefix range — done entirely
                }

                let ver_bytes: [u8; 8] = blk[key_end - 8..key_end].try_into().unwrap();
                let entry_version = !u64::from_be_bytes(ver_bytes);
                if entry_version > version {
                    pos = val_end;
                    continue;
                }

                let same_key = last_user_key
                    .as_ref()
                    .is_some_and(|prev| prev.as_slice() == user_key);
                if !same_key && cover.hiding(user_key, entry_version).is_none() {
                    last_user_key = Some(user_key.to_vec());
                    let value = if is_tomb {
                        None
                    } else {
                        Some(blk.slice(key_end..val_end))
                    };
                    results.push((blk.slice(key_start..key_end - 8), value));
                }
                pos = val_end;
            }
            bi += 1;
        }

        results
    }

    /// Scan for entries whose user key starts with `prefix`, returning the latest
    /// visible version per user key at the given snapshot version.
    ///
    /// Uses the sparse index to jump directly to the relevant byte range
    /// instead of scanning from the start of the file.
    ///
    /// Rows a range tombstone hides are left out. It never seeks past a run of
    /// them, since a stored key that prefixes another could be missed (see
    /// [`crate::range_delete`]), but skips the file when they cover the prefix.
    pub fn scan_prefix<'a>(
        &self,
        prefix: &[u8],
        at: impl Into<ReadAt<'a>>,
    ) -> Vec<(Bytes, Option<Bytes>)> {
        let at = at.into();
        let mut cover = at.cursor();
        let mut results: Vec<(Bytes, Option<Bytes>)> = Vec::new();
        if cover.hides_prefix(prefix, self.max_entry_version()) {
            return results;
        }

        let start = self.prefix_start_offset(prefix);

        for (key, value) in self.iter_from(start) {
            if key.len() < 8 {
                continue;
            }
            let user_key = &key[..key.len() - 8];

            // Skip entries before the prefix range.
            if user_key < prefix {
                continue;
            }

            // Stop past the prefix range.
            if !user_key.starts_with(prefix) {
                break;
            }

            let ver_bytes: [u8; 8] = key[key.len() - 8..].try_into().unwrap();
            let entry_version = !u64::from_be_bytes(ver_bytes);

            if entry_version > at.version {
                continue;
            }

            // Versions of a key are adjacent and newest first: only the last
            // emitted key can repeat (no per-key copy to remember it).
            let last = results.last().map(|(k, _)| k.as_ref());
            if last == Some(user_key) || cover.hiding(user_key, entry_version).is_some() {
                continue;
            }

            // Zero-copy slice into the iterator's key Bytes (which already
            // shares the SstReader's data refcount).
            let user_key_len = key.len() - 8;
            results.push((key.slice(..user_key_len), value));
        }

        results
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
    ) -> Vec<(Bytes, Option<Bytes>)> {
        if max_distinct == 0 || !start_user_key.starts_with(prefix) {
            return Vec::new();
        }

        let at = at.into();
        let mut cover = at.cursor();
        let mut skip = CoveredRun::default();
        let mut start_user_key = start_user_key;
        let mut results = Vec::new();
        let mut last_user_key: Option<Vec<u8>> = None;

        // The sparse-index binary search uses the lowest-version-tagged
        // internal-key form of the seek point — same trick as
        // `prefix_start_offset`.
        let mut entries = self.iter_from(self.user_key_start_offset(start_user_key));

        while let Some((key, value)) = entries.next() {
            if key.len() < 8 {
                continue;
            }
            let user_key = &key[..key.len() - 8];

            if user_key < start_user_key {
                continue;
            }
            if !user_key.starts_with(prefix) {
                break;
            }

            let ver_bytes: [u8; 8] = key[key.len() - 8..].try_into().unwrap();
            let entry_version = !u64::from_be_bytes(ver_bytes);
            if entry_version > at.version {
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
            let hiding = cover.hiding(user_key, entry_version);
            let user_key_len = key.len() - 8;
            results.push((key.slice(..user_key_len), value.filter(|_| hiding.is_none())));
            if results.len() >= max_distinct {
                break;
            }
            if let Some(to) = skip.after(hiding, self.max_entry_version()) {
                start_user_key = to;
                entries = self.iter_from(self.user_key_start_offset(to));
            }
        }

        results
    }

    /// Binary-search the sparse index for the byte offset of the block that
    /// could contain `start_user_key`. Sibling of `prefix_start_offset` for
    /// the case where the caller has a full user key (not just a prefix).
    pub(super) fn user_key_start_offset(&self, start_user_key: &[u8]) -> usize {
        let header_size = SST_MAGIC.len() + 4;
        if self.index.is_empty() {
            return header_size;
        }
        let mut search_key = Vec::with_capacity(start_user_key.len() + 8);
        search_key.extend_from_slice(start_user_key);
        search_key.extend_from_slice(&[0u8; 8]);
        let block_idx = match self
            .index
            .binary_search_from(0, &search_key)
        {
            Ok(i) => i,
            Err(0) => 0,
            Err(i) => i - 1,
        };
        self.index.offset(block_idx) as usize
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
    ) -> Vec<(Bytes, Option<Bytes>)> {
        self.scan_from_max(prefix, prefix, at, max_distinct)
    }

    /// Find the byte offset where scanning should start for entries whose
    /// user key begins with `prefix`. Uses the sparse index for an O(log N)
    /// jump instead of scanning from the start of the file.
    pub(in crate::sst) fn prefix_start_offset(&self, prefix: &[u8]) -> usize {
        let header_size = SST_MAGIC.len() + 4;
        if self.index.is_empty() {
            return header_size;
        }

        // The smallest InternalKey whose user key starts with `prefix` has
        // the version inverted to all zeros (version = u64::MAX).
        let mut search_key = Vec::with_capacity(prefix.len() + 8);
        search_key.extend_from_slice(prefix);
        search_key.extend_from_slice(&[0u8; 8]);

        let block_idx = match self
            .index
            .binary_search_from(0, &search_key)
        {
            Ok(i) => i,
            Err(0) => 0,
            Err(i) => i - 1,
        };

        self.index.offset(block_idx) as usize
    }
}
