//! One source's contribution to a range scan: for each user key in range, in
//! scan order, its newest entry at or below the snapshot.

use std::ops::Bound;

use bytes::Bytes;

use crate::Result;
use crate::key::InternalKey;
use crate::memtable::MemValue;
use crate::range_delete::RangeTombstone;

use super::{InternalCursor, KeyRange, RawEntry, ScanDirection, guard, split_internal};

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
    /// No entry the snapshot sees in this source has a higher version.
    max_entry_version: u64,
    /// What is left to walk: the scan's range, cut short by every
    /// [`pass`](Self::pass) that skips.
    range: KeyRange,
    direction: ScanDirection,
    started: bool,
    /// The last entry returned, as its key and version. Forward, the key's older
    /// versions are still to be skipped. In reverse only the debug checks want
    /// it, and release builds leave it empty.
    returned: Option<(Bytes, u64)>,
    /// The range tombstone that hid it, if one did.
    hidden_by: Option<RangeTombstone>,
    /// Reverse: the entry that ended the previous key, read but not used yet.
    read_ahead: Option<VisibleEntry>,
}

impl<C: InternalCursor + Clone> VisibleCursor<C> {
    pub(crate) fn new(
        entries: C,
        snapshot: u64,
        max_entry_version: u64,
        range: KeyRange,
        direction: ScanDirection,
    ) -> Self {
        Self {
            entries,
            snapshot,
            max_entry_version,
            range,
            direction,
            started: false,
            returned: None,
            hidden_by: None,
            read_ahead: None,
        }
    }

    /// The next user key's deciding entry, or `None` at the end of the range
    /// (do not call again after that, or after an error).
    pub(crate) fn next(&mut self) -> Result<Option<VisibleEntry>> {
        if !self.started && self.range.is_empty() {
            return Ok(None);
        }
        let next = match self.direction {
            ScanDirection::Forward => self.next_forward(),
            ScanDirection::Reverse => self.next_reverse(),
        }?;
        if self.direction == ScanDirection::Forward || cfg!(debug_assertions) {
            self.returned = next.as_ref().map(|entry| (entry.key.clone(), entry.version));
        }
        Ok(next)
    }

    /// Note that the key last returned is decided, and that `hidden_by` hides
    /// it, if a range tombstone does. From the second key in a row that the same
    /// tombstone hides, go on at its far end instead of reading the rest of its
    /// rows one by one, unless the source may hold newer entries, which it does
    /// not hide. (From the second, so that a tombstone over a single row costs
    /// no seek.)
    pub(crate) fn pass(&mut self, hidden_by: Option<&RangeTombstone>) {
        let previous = std::mem::replace(&mut self.hidden_by, hidden_by.cloned());
        if let Some(t) = hidden_by
            && previous.as_ref() == Some(t)
            && self.max_entry_version < t.version
        {
            self.skip(t);
        }
    }

    /// Move the near end of the range to the far end of `t`, and seek there.
    ///
    /// The new bound is like any other: a stored key may be a prefix of it and
    /// so sort on its other side. The seeks allow for that in both directions.
    /// The range only ever gets smaller, so a scan ends even over keys that
    /// break the prefix-free rule.
    fn skip(&mut self, t: &RangeTombstone) {
        match self.direction {
            ScanDirection::Forward => {
                if cfg!(debug_assertions)
                    && let Some((at, version)) = &self.returned
                {
                    let here = InternalKey::new(at, *version).into_bytes();
                    let before = KeyRange {
                        lower: self.range.lower.clone(),
                        upper: Bound::Excluded(at.clone()),
                    };
                    guard::assert_none_behind(self.entries.clone(), self.snapshot, &here, &before);
                }
                self.range.lower = Bound::Included(t.to.clone());
            }
            ScanDirection::Reverse => {
                self.range.upper = Bound::Excluded(t.from.clone());
                // The walk is at the next key's oldest entry already, or at the
                // end of the source.
                let Some(next) = &self.read_ahead else {
                    return;
                };
                if cfg!(debug_assertions) {
                    let at = self.returned.as_ref().map(|(key, _)| key.as_ref());
                    guard::assert_prefix_free_step(at, &next.key);
                }
                if next.key < t.from {
                    return;
                }
                self.read_ahead = None;
            }
        }
        self.started = false;
    }

    fn read(&mut self) -> Result<Option<VisibleEntry>> {
        let raw = if self.started {
            self.entries.step()?
        } else {
            self.started = true;
            match self.direction {
                ScanDirection::Forward => self.seek_lower()?,
                ScanDirection::Reverse => self.seek_upper()?,
            }
        };
        raw.map(VisibleEntry::from_raw).transpose()
    }

    /// The first entry that can be in range. The bound itself is the seek
    /// target, inclusive even for an excluded bound: the entries of keys that
    /// extend it start right there. What the seek point may hold from below the
    /// range (the bound's own entries, or those of a key it extends) comes
    /// first, and `next_forward` skips it.
    fn seek_lower(&mut self) -> Result<Option<RawEntry>> {
        let from = match &self.range.lower {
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
    fn seek_upper(&mut self) -> Result<Option<RawEntry>> {
        let bound = match &self.range.upper {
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
            let in_range = !self.range.is_above(&user_key);
            // Version 0, the oldest, has the greatest internal key.
            let end = if in_range { InternalKey::new(&user_key, 0).into_bytes() } else { key };
            if cfg!(debug_assertions) {
                guard::assert_none_behind(self.entries.clone(), self.snapshot, &end, &self.range);
            }
            if in_range {
                return self.entries.seek(Bound::Included(&end), ScanDirection::Reverse);
            }
        }
        self.entries
            .seek(Bound::Excluded(bound), ScanDirection::Reverse)
    }

    /// Versions come newest first: the first visible one decides.
    fn next_forward(&mut self) -> Result<Option<VisibleEntry>> {
        while let Some(entry) = self.read()? {
            if self.range.is_above(&entry.key) {
                if cfg!(debug_assertions) {
                    let end = InternalKey::new(&entry.key, entry.version).into_bytes();
                    guard::assert_none_behind(self.entries.clone(), self.snapshot, &end, &self.range);
                }
                return Ok(None);
            }
            if entry.version > self.snapshot
                || self.returned.as_ref().is_some_and(|(key, _)| *key == entry.key)
                || self.range.is_below(&entry.key)
            {
                continue;
            }
            return Ok(Some(entry));
        }
        Ok(None)
    }

    /// Versions come oldest first: the last visible one decides, known only
    /// once the walk reaches a newer, invisible version or another key.
    fn next_reverse(&mut self) -> Result<Option<VisibleEntry>> {
        let mut newest: Option<VisibleEntry> = None;
        loop {
            let entry = match self.read_ahead.take() {
                Some(entry) => entry,
                None => match self.read()? {
                    Some(entry) => entry,
                    None => return Ok(newest),
                },
            };
            if newest.as_ref().is_some_and(|n| n.key != entry.key) {
                self.read_ahead = Some(entry);
                return Ok(newest);
            }
            if self.range.is_below(&entry.key) {
                if cfg!(debug_assertions) {
                    guard::assert_none_in_front(self.entries.clone(), &entry.key, &self.range);
                }
                return Ok(None);
            }
            if cfg!(debug_assertions) {
                guard::assert_not_above(&entry.key, &self.range);
            }
            if self.range.is_above(&entry.key) {
                // Only if the keys break the prefix-free rule.
                continue;
            }
            if entry.version <= self.snapshot {
                newest = Some(entry);
            }
        }
    }
}
