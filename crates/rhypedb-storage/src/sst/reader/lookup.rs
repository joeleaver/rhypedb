use bytes::Bytes;

use crate::Result;
use crate::memtable::MemValue;
use crate::range_delete::{CoverCursor, ReadAt};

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
        let Some(last) = &self.last_user_key else {
            return false; // empty SST — nothing to overlap with
        };
        // Smallest needle > our last entry → all needles are above our range.
        if sorted_user_keys[0] > last.as_ref() {
            return false;
        }
        // Largest needle < our first entry → all needles are below our range.
        // A first entry that couldn't be read rules nothing out.
        if let Some(first) = &self.first_user_key
            && *sorted_user_keys.last().unwrap() < first.as_ref()
        {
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
        let Some(last) = &self.last_user_key else {
            return false; // empty SST
        };
        if sorted_prefixes[0] > last.as_ref() {
            return false;
        }
        let largest = *sorted_prefixes.last().unwrap();
        // As above, a first entry that couldn't be read rules nothing out.
        if let Some(first) = &self.first_user_key
            && largest < first.as_ref()
            && !first.starts_with(largest)
        {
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

        if self.index.is_empty() {
            return Ok(None);
        }

        // The target key lives entirely within one sparse-index block: the last
        // one starting at or before it. If none does, the index alone says so;
        // reading the first block checks that.
        let block_idx = match self.index.binary_search_from(0, target_key) {
            Ok(i) => i,
            Err(i) => i.saturating_sub(1),
        };
        let mut block = self.walk_block(block_idx)?;
        while let Some(entry) = block.next()? {
            let key = block.key(&entry);
            if key == target_key {
                block.check_next()?;
                return Ok(Some(block.into_value(&entry)));
            }
            if key > target_key {
                block.check_rest()?;
                return Ok(None);
            }
        }
        // All of the block is before the target, so it would have to be the
        // next block's first key, which only the index rules out.
        if block_idx + 1 < self.index.len() {
            self.walk_block(block_idx + 1)?.next()?;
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
    ) -> Result<Vec<Vec<(Bytes, MemValue)>>> {
        let at = at.into();
        let version = at.version;
        let n = sorted_prefixes.len();
        let mut out: Vec<Vec<(Bytes, MemValue)>> = (0..n).map(|_| Vec::new()).collect();
        if n == 0 || self.index.is_empty() {
            return Ok(out);
        }

        // A compressed file gets one scan per prefix. The prefixes are
        // disjoint, so the results are the same.
        if self.compressed() {
            for (i, prefix) in sorted_prefixes.iter().enumerate() {
                out[i] = self.scan_prefix(prefix, at)?;
            }
            return Ok(out);
        }

        let mut cover = at.cursor();
        let max_entry_version = self.max_entry_version();
        // The prefix last tested for being hidden as a whole.
        let mut tested = usize::MAX;
        let mut i = 0usize;
        let mut last_user_key: Option<Bytes> = None;
        // Whether the walk has come to the active prefix's rows.
        let mut in_range = false;
        // Start at the first prefix's block.
        let mut block = self.walk_block(self.seek_block(sorted_prefixes[0], 0))?;
        let mut current = block.next()?;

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
            let Some(entry) = &current else {
                // The block is done. Threshold gallop: while still before the
                // active prefix, re-seek over the blocks that end before it.
                let next = block.index() + 1;
                if next == self.index.len() {
                    break; // the remaining prefixes have nothing here
                }
                let next = if in_range { next } else { self.seek_block(prefix, next) };
                block = self.walk_block(next)?;
                current = block.next()?;
                continue;
            };

            let user_key = block.user_key(entry);
            in_range = user_key >= prefix;
            if in_range && !user_key.starts_with(prefix) {
                // Done with this prefix. The same entry is looked at again for
                // the next one.
                i += 1;
                last_user_key = None;
                continue;
            }
            // In range: match per scan_prefix's rules. A row a range tombstone
            // hides is left out, and an older version of its key is looked at.
            if in_range
                && block.version(entry) <= version
                && last_user_key.as_deref() != Some(user_key)
                && cover.hiding(user_key, block.version(entry)).is_none()
            {
                let user_key = block.user_key_bytes(entry);
                last_user_key = Some(user_key.clone());
                out[i].push((user_key, block.value(entry)));
            }
            current = block.next()?;
        }
        block.check_rest()?;

        Ok(out)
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
        let lo = [user_key, &(!version).to_be_bytes()].concat();
        let lo = lo.as_slice();
        // Whether `key` is past `user_key ‖ FF×8`, user_key's largest internal key.
        let is_past = |key: &[u8]| match key.split_at_checked(user_key.len()) {
            Some((head, rest)) if head == user_key => rest > &[0xFF; 8][..],
            _ => key > user_key,
        };
        let own_len = user_key.len() + 8;

        let start = block_floor
            + match self.index.binary_search_from(block_floor, lo) {
                Ok(i) => i,
                Err(i) => i.saturating_sub(1),
            };

        for index in start..self.index.len() {
            let mut block = self.walk_block(index)?;
            while let Some(entry) = block.next()? {
                let key = block.key(&entry);
                if key < lo {
                    continue;
                }
                if is_past(key) {
                    block.check_rest()?;
                    return Ok((None, start));
                }
                if key.len() == own_len {
                    // In range and exactly user_key's length: one of its own
                    // entries, and the newest with version <= `version`.
                    let found = block.version(&entry);
                    block.check_next()?;
                    return Ok((Some((found, block.into_value(&entry))), start));
                }
            }
        }

        Ok((None, start))
    }
}
