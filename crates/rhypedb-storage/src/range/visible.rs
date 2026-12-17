//! One source's contribution to a range scan: for each user key in range, in
//! scan order, its newest entry at or below the snapshot.

use std::ops::Bound;

use bytes::Bytes;

use crate::Result;
use crate::memtable::MemValue;

use super::{InternalCursor, KeyRange, RawEntry, ScanDirection, split_internal, uncounted};

/// A user key's deciding entry in one source.
pub(crate) struct VisibleEntry {
    pub(crate) key: Bytes,
    pub(crate) version: u64,
    /// `None` = a tombstone.
    pub(crate) value: MemValue,
}

impl VisibleEntry {
    fn from_raw((key, value): RawEntry) -> Result<Self> {
        let (key, version) = split_internal(&key)?;
        Ok(Self { key, version, value })
    }
}

/// Walks one memtable or SST, resolving versions. Holds at most two entries
/// whatever the number of versions it walks past.
pub(crate) struct VisibleCursor<C> {
    entries: C,
    snapshot: u64,
    direction: ScanDirection,
    started: bool,
    /// Forward: the last key returned, whose older versions are still to be
    /// skipped.
    returned: Option<Bytes>,
    /// Reverse: the entry that ended the previous key, read but not used yet.
    read_ahead: Option<VisibleEntry>,
}

impl<C: InternalCursor> VisibleCursor<C> {
    pub(crate) fn new(entries: C, snapshot: u64, direction: ScanDirection) -> Self {
        Self {
            entries,
            snapshot,
            direction,
            started: false,
            returned: None,
            read_ahead: None,
        }
    }

    /// The next user key's deciding entry, or `None` at the end of the range
    /// (do not call again after that, or after an error).
    pub(crate) fn next(&mut self, range: &KeyRange) -> Result<Option<VisibleEntry>> {
        match self.direction {
            ScanDirection::Forward => self.next_forward(range),
            ScanDirection::Reverse => self.next_reverse(range),
        }
    }

    fn read(&mut self, range: &KeyRange) -> Result<Option<VisibleEntry>> {
        let raw = if self.started {
            self.entries.step()?
        } else {
            self.started = true;
            match self.direction {
                ScanDirection::Forward => self.seek_lower(range)?,
                ScanDirection::Reverse => self.seek_upper(range)?,
            }
        };
        raw.map(VisibleEntry::from_raw).transpose()
    }

    /// The first entry that can be in range. The bound itself is the seek
    /// target, inclusive even for an excluded bound: the entries of keys that
    /// extend it start right there. What the seek point may hold from below the
    /// range (the bound's own entries, or those of a key it extends) comes
    /// first, and `next_forward` skips it.
    fn seek_lower(&mut self, range: &KeyRange) -> Result<Option<RawEntry>> {
        let from = match &range.lower {
            Bound::Included(b) | Bound::Excluded(b) => Bound::Included(b.as_ref()),
            Bound::Unbounded => Bound::Unbounded,
        };
        self.entries.seek(from, ScanDirection::Forward)
    }

    /// The last entry in range. Everything before the bound (as a raw position)
    /// is at or below it; a key in range may ALSO sit after it: the bound
    /// itself when included, or a key it extends. If there is one it is the
    /// first entry at the seek point, and the walk starts at its last version
    /// instead.
    fn seek_upper(&mut self, range: &KeyRange) -> Result<Option<RawEntry>> {
        let bound = match &range.upper {
            Bound::Included(b) | Bound::Excluded(b) => b.as_ref(),
            Bound::Unbounded => {
                return self.entries.seek(Bound::Unbounded, ScanDirection::Reverse);
            }
        };
        let at_bound = self
            .entries
            .seek(Bound::Included(bound), ScanDirection::Forward)?;
        if let Some((key, _)) = at_bound {
            let (user_key, _) = split_internal(&key)?;
            if !range.is_above(&user_key) {
                // Version 0, the oldest, has the greatest internal key.
                let oldest = crate::key::InternalKey::new(&user_key, 0).into_bytes();
                return self
                    .entries
                    .seek(Bound::Included(&oldest), ScanDirection::Reverse);
            }
            uncounted(|| self.debug_assert_no_prefix_in_range(&user_key, range));
        }
        self.entries
            .seek(Bound::Excluded(bound), ScanDirection::Reverse)
    }

    /// Versions come newest first: the first visible one decides.
    fn next_forward(&mut self, range: &KeyRange) -> Result<Option<VisibleEntry>> {
        while let Some(entry) = self.read(range)? {
            if range.is_above(&entry.key) {
                uncounted(|| self.debug_assert_no_prefix_in_range(&entry.key, range));
                return Ok(None);
            }
            if entry.version > self.snapshot
                || self.returned.as_ref() == Some(&entry.key)
                || range.is_below(&entry.key)
            {
                continue;
            }
            self.returned = Some(entry.key.clone());
            return Ok(Some(entry));
        }
        Ok(None)
    }

    /// Versions come oldest first: the last visible one decides, known only
    /// once the walk reaches a newer, invisible version or another key.
    fn next_reverse(&mut self, range: &KeyRange) -> Result<Option<VisibleEntry>> {
        let mut newest: Option<VisibleEntry> = None;
        loop {
            let entry = match self.read_ahead.take() {
                Some(entry) => entry,
                None => match self.read(range)? {
                    Some(entry) => entry,
                    None => return Ok(newest),
                },
            };
            if newest.as_ref().is_some_and(|n| n.key != entry.key) {
                self.read_ahead = Some(entry);
                return Ok(newest);
            }
            if range.is_below(&entry.key) {
                uncounted(|| self.debug_assert_no_extension_behind(&entry.key));
                return Ok(None);
            }
            if entry.version <= self.snapshot {
                newest = Some(entry);
            }
        }
    }

    /// `above`, a stored key above the range, is where this source's part of
    /// the range was taken to end. A key in the range that prefixes `above`
    /// sorts behind it and would be lost: panic in debug builds, as the
    /// prefix-free rule (see [`super`]) is broken. Moves the cursor.
    fn debug_assert_no_prefix_in_range(&mut self, above: &[u8], range: &KeyRange) {
        if !cfg!(debug_assertions) {
            return;
        }
        for prefix in (0..above.len()).map(|len| &above[..len]) {
            if range.is_below(prefix) || range.is_above(prefix) {
                continue;
            }
            let newest = crate::key::InternalKey::new(prefix, self.snapshot).into_bytes();
            if let Ok(Some((found, _))) =
                self.entries.seek(Bound::Included(&newest), ScanDirection::Forward)
                && let Ok((found, _)) = split_internal(&found)
            {
                assert_ne!(
                    found, prefix,
                    "range scan over a keyspace that is not prefix-free: {prefix:?} is in the \
                     range and a prefix of the stored key {above:?}",
                );
            }
        }
    }

    /// The same for a walk back that ended at `below`, a stored key below the
    /// range: keys that extend it sort in front of it, and may be in the range.
    fn debug_assert_no_extension_behind(&mut self, below: &[u8]) {
        if !cfg!(debug_assertions) {
            return;
        }
        while let Ok(Some((key, _))) = self.entries.step() {
            let Ok((key, _)) = split_internal(&key) else { return };
            if key != below {
                assert!(
                    !key.starts_with(below),
                    "range scan over a keyspace that is not prefix-free: {below:?} is a prefix \
                     of the stored key {key:?}",
                );
                return;
            }
        }
    }
}
