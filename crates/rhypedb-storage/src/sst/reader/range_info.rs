//! What a file says about range deletes: its tombstones, and the versions of
//! its entries, which decide whether a tombstone can hide any of them.

use std::sync::Arc;

use crate::range_delete::TombstoneSet;
use crate::sst::format::INTERNAL_KEY_SUFFIX;

use super::SstReader;

impl SstReader {
    /// Whether this is a v9/v10 file, which earlier releases refuse to open.
    pub(crate) fn needs_range_deletes(&self) -> bool {
        self.ranges.is_some()
    }

    /// The file's range tombstones, if it has any.
    pub(crate) fn tombstones(&self) -> Option<&Arc<TombstoneSet>> {
        self.ranges.as_ref()?.tombstones.as_ref()
    }

    /// No entry of this file has a higher version. (`u64::MAX` for a file
    /// written before versions were recorded.)
    pub(crate) fn max_entry_version(&self) -> u64 {
        match (&self.ranges, self.file_meta) {
            (Some(r), _) => r.max_entry_version,
            (None, Some(m)) => m.max_version,
            (None, None) => u64::MAX,
        }
    }

    /// No entry of this file has a lower version. (0 for a file written before
    /// versions were recorded, `u64::MAX` for one without entries.)
    pub(crate) fn min_entry_version(&self) -> u64 {
        match self.file_meta {
            _ if self.index.is_empty() => u64::MAX,
            Some(m) => m.min_version,
            None => 0,
        }
    }

    /// Roughly how much of the file's size is due to keys in `[from, to)`: their
    /// share of the data, to the block, and as much of its index and filter.
    pub(crate) fn size_between(&self, from: &[u8], to: &[u8]) -> u64 {
        if self.index.is_empty() {
            return 0;
        }
        let offset = |key| self.index.offset(self.seek_block(key, 0)) as usize;
        let start = offset(from);
        // The file ends before `to` when its last internal key sorts before
        // `to ‖ 00×8`, the least internal key of `to` or any key after it.
        let past_end = self.last_key.as_ref().is_none_or(|last| {
            last.as_ref() < [to, &[0x00; INTERNAL_KEY_SUFFIX]].concat().as_slice()
        });
        let end = if past_end { self.data_end } else { offset(to) };
        let share = end.saturating_sub(start) as u128;
        (self.file_size() as u128 * share / self.data_end.max(1) as u128) as u64
    }
}
