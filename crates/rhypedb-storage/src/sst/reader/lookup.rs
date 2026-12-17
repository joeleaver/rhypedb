use bytes::Bytes;

use crate::Result;
use crate::key::InternalKey;
use crate::memtable::MemValue;
use crate::range_delete::{CoverCursor, ReadAt};
use crate::sst::format::TOMBSTONE_MARKER;

use super::SstReader;

impl SstReader {
    /// Quick batched bounds check: returns `false` when no key in
    /// `sorted_user_keys` could possibly be in this SST (entirely below the
    /// first or entirely above the last). Lets `LsmTree::multi_get_at` skip
    /// the whole SST — and therefore N bloom calls + the cursor walk —
    /// without per-key work.
    ///
    /// `sorted_user_keys` MUST be sorted ascending. Returns `true` for empty
    /// SSTs only when the input is non-empty (treated as "unknown" — caller
    /// will fall through to the existing path, which handles empty SST).
    pub fn range_overlaps_sorted(&self, sorted_user_keys: &[&[u8]]) -> bool {
        if sorted_user_keys.is_empty() {
            return false;
        }
        let (first, last) = match (&self.first_user_key, &self.last_user_key) {
            (Some(f), Some(l)) => (f.as_ref(), l.as_ref()),
            _ => return false, // empty SST — nothing to overlap with
        };
        // Smallest needle > our last entry → all needles are above our range.
        if sorted_user_keys[0] > last {
            return false;
        }
        // Largest needle < our first entry → all needles are below our range.
        if *sorted_user_keys.last().unwrap() < first {
            return false;
        }
        true
    }

    /// Prefix-batched bounds check: skip the SST when no entry's user key
    /// could possibly start with any of `sorted_prefixes`. Two safe-skip
    /// conditions:
    ///
    /// - **Smallest prefix sorts strictly above `last_user_key`**: every
    ///   prefix is bigger than every entry; no entry can start with one.
    /// - **Largest prefix is `< first_user_key` AND `first_user_key` does NOT
    ///   start with that prefix**: even the largest prefix can't reach any
    ///   entry — any key starting with `largest` would be `< first_user_key`
    ///   (since their differing byte is smaller), so it can't be in the SST.
    ///
    /// Other cases keep the SST in play (conservative — never skip an SST
    /// that could have a match).
    pub fn prefix_range_overlaps_sorted(&self, sorted_prefixes: &[&[u8]]) -> bool {
        if sorted_prefixes.is_empty() {
            return false;
        }
        let (first, last) = match (&self.first_user_key, &self.last_user_key) {
            (Some(f), Some(l)) => (f.as_ref(), l.as_ref()),
            _ => return false,
        };
        if sorted_prefixes[0] > last {
            return false;
        }
        let largest = *sorted_prefixes.last().unwrap();
        if largest < first && !first.starts_with(largest) {
            return false;
        }
        true
    }

    /// Check whether the SST might contain the given user key.
    /// Returns `false` for "definitely not present", `true` for "might be present".
    /// v1 files without a bloom filter always return `true`.
    pub fn might_contain(&self, user_key: &[u8]) -> bool {
        match &self.bloom {
            Some(filter) => filter.contains(user_key),
            None => true,
        }
    }

    /// Look up a specific internal key. Returns `Some(Some(value))` for a put,
    /// `Some(None)` for a tombstone, or `None` if the key isn't in this SST.
    pub fn get(&self, target_key: &[u8]) -> Result<Option<MemValue>> {
        // Bloom filter check: if the bloom filter says the user key is
        // definitely not in this SST, skip the read entirely.
        if target_key.len() >= 8 {
            let user_key = &target_key[..target_key.len() - 8];
            if !self.might_contain(user_key) {
                return Ok(None);
            }
        }

        // Binary search the sparse index to find the block to scan.
        let block_idx = match self.index.binary_search_from(0, target_key) {
            Ok(i) => i,
            Err(0) => return Ok(None), // target is before all entries
            Err(i) => i - 1,
        };

        // Decode the (possibly decompressed) block and scan it. The target key
        // lives entirely within one sparse-index block.
        let blk = self.block(block_idx)?;
        let mut pos = 0usize;
        while pos + 8 <= blk.len() {
            let key_len = u32::from_be_bytes(blk[pos..pos + 4].try_into().unwrap()) as usize;
            let value_len_raw = u32::from_be_bytes(blk[pos + 4..pos + 8].try_into().unwrap());
            let key_start = pos + 8;
            let key_end = key_start + key_len;
            if key_end > blk.len() {
                break;
            }
            let key = &blk[key_start..key_end];

            let is_tombstone = value_len_raw == TOMBSTONE_MARKER;
            let value_len = if is_tombstone { 0 } else { value_len_raw as usize };
            let value_start = key_end;
            let value_end = value_start + value_len;
            if value_end > blk.len() {
                break;
            }

            if key == target_key {
                return if is_tombstone {
                    Ok(Some(None))
                } else {
                    Ok(Some(Some(blk.slice(value_start..value_end))))
                };
            }
            if key > target_key {
                return Ok(None);
            }
            pos = value_end;
        }

        Ok(None)
    }

    /// Batch point lookup: the latest visible version of each user key at the
    /// given snapshot. Needles are probed in on-disk (seek-key) order so each
    /// sparse-index binary search only covers the blocks past the previous
    /// needle's. Any input order is correct; the name records that `LsmTree`
    /// passes them sorted by user key.
    ///
    /// Returns one entry per input in the same order:
    /// - `None` — needle is not in this SST, or a range tombstone hides it here
    ///   (look in older layers).
    /// - `Some(None)` — tombstone is the latest visible version.
    /// - `Some(Some(bytes))` — put is the latest visible version.
    pub fn multi_get_versioned<'a>(
        &self,
        sorted_user_keys: &[&[u8]],
        at: impl Into<ReadAt<'a>>,
    ) -> Result<Vec<Option<MemValue>>> {
        let at = at.into();
        let version = at.version;
        let mut cover = at.cursor();
        let max_entry_version = self.max_entry_version();
        let n = sorted_user_keys.len();
        let mut out: Vec<Option<MemValue>> = vec![None; n];
        if n == 0 || self.index.is_empty() {
            return Ok(out);
        }

        // Probe the needles in the order their entries appear ON DISK, which is
        // internal-key order (`user_key ‖ !version`, raw bytes) — NOT the caller's
        // user-key order. The two disagree whenever one needle is a prefix of
        // another: `a10‖…` sorts before `a1‖ff…` (GH #27). In seek-key order the
        // block each needle starts in never moves backwards, so each sparse-index
        // binary search only covers the suffix past the previous needle's block.
        // All needles share the same 8-byte suffix, so comparing `a ‖ suffix`
        // with `b ‖ suffix` orders them exactly like their seek keys.
        let suffix = (!version).to_be_bytes();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_unstable_by(|&a, &b| {
            sorted_user_keys[a]
                .iter()
                .chain(suffix.iter())
                .cmp(sorted_user_keys[b].iter().chain(suffix.iter()))
        });
        let mut block_floor = 0usize;
        for i in order {
            let needle = sorted_user_keys[i];
            if cover.hiding(needle, max_entry_version).is_some() || !self.might_contain(needle) {
                continue;
            }
            let (found, block_idx) = self.point_lookup_from(needle, version, block_floor)?;
            out[i] = found
                .filter(|(v, _)| cover.hiding(needle, *v).is_none())
                .map(|(_, value)| value);
            block_floor = block_idx;
        }
        Ok(out)
    }

    /// Sparse-index sibling of `locate_block_from` for prefix scans: returns
    /// the latest block whose first key is <= the smallest internal key whose
    /// user key starts with `prefix` (version=u64::MAX, inverted bytes = 0).
    fn prefix_start_block_from(&self, prefix: &[u8], start: usize) -> usize {
        let mut search_key = Vec::with_capacity(prefix.len() + 8);
        search_key.extend_from_slice(prefix);
        search_key.extend_from_slice(&[0u8; 8]);

        let rel = match self.index.binary_search_from(start, &search_key) {
            Ok(i) => i,
            Err(0) => 0,
            Err(i) => i - 1,
        };
        start + rel
    }

    /// Batch prefix scan: walk the SST ONCE for a pre-sorted list of disjoint
    /// prefixes and return matches per prefix at the given snapshot. Same
    /// idea as `multi_get_versioned` (cursor + threshold gallop) but emitting
    /// many entries per prefix.
    ///
    /// `sorted_prefixes` MUST be sorted ascending by byte order AND must
    /// represent disjoint ranges (no prefix may be a true prefix of another).
    /// For edge prefixes (`e:<src_be>:<rel_be>:`) this is trivially true.
    ///
    /// Per-prefix semantics match `scan_prefix`: deduped to one entry per
    /// user key (the newest visible version), tombstones preserved as
    /// `Some(None)` in the returned vector so layer merging can suppress
    /// older puts.
    pub fn multi_scan_prefix_versioned<'a>(
        &self,
        sorted_prefixes: &[&[u8]],
        at: impl Into<ReadAt<'a>>,
    ) -> Vec<Vec<(Bytes, MemValue)>> {
        let at = at.into();
        let n = sorted_prefixes.len();
        let mut out: Vec<Vec<(Bytes, MemValue)>> = (0..n).map(|_| Vec::new()).collect();
        if n == 0 || self.index.is_empty() {
            return out;
        }

        // v6: same reasoning as `multi_get_versioned` — the absolute-offset
        // single-walk doesn't apply to a compressed file. `scan_prefix` is
        // block-aware (it drives the block-walking iterator), and the prefixes
        // are disjoint, so a per-prefix scan returns identical results.
        if self.compressed() {
            for (i, prefix) in sorted_prefixes.iter().enumerate() {
                out[i] = self.scan_prefix(prefix, at);
            }
            return out;
        }

        let mut cover = at.cursor();
        let max_entry_version = self.max_entry_version();
        // The prefix last tested for being hidden as a whole.
        let mut tested = usize::MAX;
        let data_end = self.data_end;
        let mut i = 0usize;
        let mut pos = 0usize;
        let mut block_idx = 0usize;
        let mut seeded = false;
        let mut last_user_key: Option<Vec<u8>> = None;

        while i < n {
            let prefix = sorted_prefixes[i];
            if tested != i {
                tested = i;
                if cover.hides_prefix(prefix, max_entry_version) {
                    i += 1;
                    last_user_key = None;
                    continue;
                }
            }

            // Seed cursor at the first prefix's starting block.
            if !seeded {
                block_idx = self.prefix_start_block_from(prefix, 0);
                pos = self.index.offset(block_idx) as usize;
                seeded = true;
                last_user_key = None;
            }

            if pos >= data_end {
                // Past end-of-data: remaining prefixes contribute nothing.
                i += 1;
                last_user_key = None;
                continue;
            }

            // Decode entry at pos.
            let key_len =
                u32::from_be_bytes(self.data[pos..pos + 4].try_into().unwrap()) as usize;
            let value_len_raw =
                u32::from_be_bytes(self.data[pos + 4..pos + 8].try_into().unwrap());
            let key_start = pos + 8;
            let key_end = key_start + key_len;
            let is_tomb = value_len_raw == TOMBSTONE_MARKER;
            let val_len = if is_tomb { 0 } else { value_len_raw as usize };
            let val_start = key_end;
            let val_end = val_start + val_len;

            if key_len < 8 {
                pos = val_end;
                continue;
            }

            let entry_user = &self.data[key_start..key_end - 8];

            if entry_user < prefix {
                // Before the active prefix's range — advance entry cursor.
                pos = val_end;
                // Threshold gallop: re-seek for the active prefix on block crossing.
                if block_idx + 1 < self.index.len()
                    && pos >= self.index.offset(block_idx + 1) as usize
                {
                    block_idx = self.prefix_start_block_from(prefix, block_idx + 1);
                    pos = self.index.offset(block_idx) as usize;
                }
            } else if entry_user.starts_with(prefix) {
                // In range — match per scan_prefix's rules.
                let entry_ver = !u64::from_be_bytes(
                    self.data[key_end - 8..key_end].try_into().unwrap(),
                );
                if entry_ver <= at.version {
                    let same_key = last_user_key
                        .as_ref()
                        .is_some_and(|prev| prev.as_slice() == entry_user);
                    if !same_key && cover.hiding(entry_user, entry_ver).is_none() {
                        last_user_key = Some(entry_user.to_vec());
                        let value = if is_tomb {
                            None
                        } else {
                            Some(self.data.slice(val_start..val_end))
                        };
                        // Zero-copy user_key clone: the underlying memory is
                        // already in self.data, so .slice() is a refcount bump.
                        out[i].push((self.data.slice(key_start..key_end - 8), value));
                    }
                }
                pos = val_end;
                while block_idx + 1 < self.index.len()
                    && pos >= self.index.offset(block_idx + 1) as usize
                {
                    block_idx += 1;
                }
            } else {
                // entry_user > prefix and doesn't start with it — done with this
                // prefix. Advance to the next prefix without moving pos so the
                // same entry can be re-evaluated against it.
                i += 1;
                last_user_key = None;
            }
        }

        out
    }

    /// Find the latest visible version of a user key at the given snapshot version.
    /// Scans through versioned entries to find the newest version <= snapshot.
    pub fn get_versioned(&self, user_key: &[u8], version: u64) -> Result<Option<MemValue>> {
        self.get_under(user_key, version, &mut CoverCursor::none())
    }

    /// [`get_versioned`](Self::get_versioned) that finds nothing where a range
    /// tombstone of `cover` hides what the file holds for the key.
    pub(crate) fn get_under(
        &self,
        user_key: &[u8],
        version: u64,
        cover: &mut CoverCursor<'_>,
    ) -> Result<Option<MemValue>> {
        if self.index.is_empty() || cover.hiding(user_key, self.max_entry_version()).is_some() {
            return Ok(None);
        }

        // Bloom filter check: skip the read entirely if the user key is
        // definitely not in this SST.
        if !self.might_contain(user_key) {
            return Ok(None);
        }
        let (found, _) = self.point_lookup_from(user_key, version, 0)?;
        Ok(found.filter(|(v, _)| cover.hiding(user_key, *v).is_none()).map(|(_, value)| value))
    }

    /// The newest entry of `user_key` with version `<= version`, as its version
    /// and value, searching
    /// sparse-index blocks from `block_floor` on. Also returns the block the
    /// search started in, so a batch caller probing needles in seek-key order
    /// can pass it as the next needle's floor.
    ///
    /// Entries are ordered by raw internal-key bytes, `user_key ‖ !version`.
    /// The visible entries of `user_key` therefore lie in the closed range
    /// `[user_key ‖ !version, user_key ‖ FF×8]`: every internal key in that
    /// range starts with `user_key`, and it is one of `user_key`'s OWN
    /// entries exactly when it is `user_key.len() + 8` bytes long. Keys that
    /// EXTEND `user_key` also fall in this range — `a10` lands before `a1`'s
    /// entries, and a key continuing with 0xFF bytes can even sort between
    /// two of `a1`'s versions — so they are skipped, never taken as "past the
    /// key" (GH #27: that early exit made `a1` invisible once `a10` existed).
    ///
    /// Seeking to `user_key ‖ !version` (not `‖ !u64::MAX`) lands at or before
    /// the first visible entry even when `user_key`'s versions straddle a
    /// sparse-index block boundary, and never wades through the extending
    /// keys that sit before `user_key`'s versions.
    fn point_lookup_from(
        &self,
        user_key: &[u8],
        version: u64,
        block_floor: usize,
    ) -> Result<(Option<(u64, MemValue)>, usize)> {
        let lo = InternalKey::new(user_key, version);
        let lo = lo.as_bytes();
        let hi = InternalKey::new(user_key, 0); // !0 = FF×8: user_key's largest internal key
        let hi = hi.as_bytes();
        let own_len = user_key.len() + 8;

        let block_idx = block_floor
            + match self.index.binary_search_from(block_floor, lo) {
                Ok(i) => i,
                Err(0) => 0,
                Err(i) => i - 1,
            };

        // Walk block-by-block via `block()` (decompressing on demand for v6).
        // A corrupt block PROPAGATES as `SstCorrupted` (matching `get`) rather
        // than silently ending, since this is a `Result`-returning point read.
        let mut bi = block_idx;
        while bi < self.index.len() {
            let blk = self.block(bi)?;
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
                let is_tombstone = value_len_raw == TOMBSTONE_MARKER;
                let value_len = if is_tombstone { 0 } else { value_len_raw as usize };
                let value_start = key_end;
                let value_end = value_start + value_len;
                if value_end > blk.len() {
                    break;
                }
                pos = value_end;

                let key = &blk[key_start..key_end];
                if key < lo {
                    continue;
                }
                if key > hi {
                    return Ok((None, block_idx));
                }
                if key_len == own_len {
                    // In range and exactly user_key's length: one of its own
                    // entries, and the newest with version <= `version`.
                    let suffix = key[own_len - 8..].try_into().expect("8 bytes");
                    let found = !u64::from_be_bytes(suffix);
                    let value = (!is_tombstone).then(|| blk.slice(value_start..value_end));
                    return Ok((Some((found, value)), block_idx));
                }
            }
            bi += 1;
        }

        Ok((None, block_idx))
    }
}
