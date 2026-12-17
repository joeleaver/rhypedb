//! A bidirectional, owned cursor over one SST, for the range scan.
//!
//! It decodes one block at a time, whole, and checks it before handing out any
//! of its entries. Corruption is therefore an error, never a short or misplaced
//! result: an entry that overruns the block, bytes left over at its end, keys
//! out of order, or a block that does not start with the key the sparse index
//! gives for it.

use std::ops::Bound;
use std::sync::Arc;

use bytes::Bytes;

use crate::range::{
    InternalCursor, KeyRange, RawEntry, ReadCount, ScanDirection, internal_user_key, note_read,
};
use crate::sst::format::TOMBSTONE_MARKER;
use crate::{Error, Result};

use super::{SparseIndex, SstReader};

impl SparseIndex {
    /// How many blocks, from the first, have a first key satisfying `pred`
    /// (true for a prefix of the blocks).
    fn partition_point(&self, pred: impl Fn(&[u8]) -> bool) -> usize {
        let (mut lo, mut hi) = (0, self.len());
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if pred(self.key(mid)) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }
}

/// Where one entry lies in its decoded block.
struct EntrySpan {
    key_start: usize,
    /// End of the key and start of the value.
    key_end: usize,
    /// End of the value; `None` for a tombstone.
    value_end: Option<usize>,
}

/// A decoded, checked block. Never empty.
struct Block {
    index: usize,
    data: Bytes,
    entries: Vec<EntrySpan>,
}

impl Block {
    fn key(&self, i: usize) -> &[u8] {
        let e = &self.entries[i];
        &self.data[e.key_start..e.key_end]
    }

    fn entry(&self, i: usize) -> RawEntry {
        let e = &self.entries[i];
        (
            self.data.slice(e.key_start..e.key_end),
            e.value_end.map(|end| self.data.slice(e.key_end..end)),
        )
    }
}

impl SstReader {
    fn checked_block(&self, index: usize) -> Result<Block> {
        let corrupt = |what: &str| Error::SstCorrupted(format!("block {index}: {what}"));
        note_read(ReadCount { blocks: 1, ..ReadCount::default() });
        let data = self.block(index)?;
        let end_of = |start: usize, len: u32| {
            start
                .checked_add(len as usize)
                .filter(|&end| end <= data.len())
                .ok_or_else(|| corrupt("entry extends past its end"))
        };
        let u32_at = |at: usize| u32::from_be_bytes(data[at..at + 4].try_into().expect("4 bytes"));
        let mut entries: Vec<EntrySpan> = Vec::new();
        let mut pos = 0;
        while pos < data.len() {
            let key_start = end_of(pos, 8)?;
            let key_end = end_of(key_start, u32_at(pos))?;
            let value_end = match u32_at(pos + 4) {
                TOMBSTONE_MARKER => None,
                len => Some(end_of(key_end, len)?),
            };
            pos = value_end.unwrap_or(key_end);
            entries.push(EntrySpan { key_start, key_end, value_end });
        }
        let block = Block { index, data, entries };
        if block.entries.is_empty() {
            return Err(corrupt("holds no entry"));
        }
        if block.key(0) != self.index.key(index) {
            return Err(corrupt("first key differs from the index"));
        }
        let last = block.entries.len() - 1;
        if (0..last).any(|i| block.key(i) > block.key(i + 1))
            || (index + 1 < self.index.len() && block.key(last) > self.index.key(index + 1))
        {
            return Err(corrupt("keys out of order"));
        }
        Ok(block)
    }
}

/// See the [module docs](self).
pub(crate) struct SstRangeCursor {
    reader: Arc<SstReader>,
    direction: ScanDirection,
    /// The block last read. Kept across a seek, which often lands in it again.
    block: Option<Block>,
    /// The current entry's place in `block`; `None` before a seek and at the
    /// end.
    at: Option<usize>,
}

impl SstRangeCursor {
    pub(crate) fn new(reader: Arc<SstReader>) -> Self {
        Self {
            reader,
            direction: ScanDirection::Forward,
            block: None,
            at: None,
        }
    }

    fn load(&mut self, index: usize) -> Result<&Block> {
        let block = match self.block.take() {
            Some(block) if block.index == index => block,
            _ => self.reader.checked_block(index)?,
        };
        Ok(self.block.insert(block))
    }

    fn entry_at(&mut self, at: usize) -> Option<RawEntry> {
        self.at = Some(at);
        self.block.as_ref().map(|b| b.entry(at))
    }

    /// The first entry of block `index`, unless there is no such block or it
    /// starts above the range. (Its first key is in the index, so that is known
    /// without reading it; and once one entry is above the range, so is every
    /// later one.)
    fn enter_forward(&mut self, index: usize, range: &KeyRange) -> Result<Option<RawEntry>> {
        self.at = None;
        if index >= self.reader.index.len()
            || range.is_above(internal_user_key(self.reader.index.key(index))?)
        {
            return Ok(None);
        }
        self.load(index)?;
        Ok(self.entry_at(0))
    }
}

impl InternalCursor for SstRangeCursor {
    fn seek(
        &mut self,
        from: Bound<&[u8]>,
        direction: ScanDirection,
        range: &KeyRange,
    ) -> Result<Option<RawEntry>> {
        self.direction = direction;
        self.at = None;
        // Entries in front of the position sought: before its first entry
        // walking forward, up to and including its last walking back.
        let in_front = |key: &[u8]| match (direction, from) {
            (ScanDirection::Forward, Bound::Included(t)) => key < t,
            (ScanDirection::Forward, Bound::Excluded(t)) => key <= t,
            (ScanDirection::Forward, Bound::Unbounded) => false,
            (ScanDirection::Reverse, Bound::Included(t)) => key <= t,
            (ScanDirection::Reverse, Bound::Excluded(t)) => key < t,
            (ScanDirection::Reverse, Bound::Unbounded) => true,
        };
        // The last block starting in front of the position is the only one it
        // can fall inside; the blocks before it are wholly in front.
        let blocks = self.reader.index.partition_point(in_front);
        let Some(index) = blocks.checked_sub(1) else {
            return match direction {
                ScanDirection::Forward => self.enter_forward(0, range),
                ScanDirection::Reverse => Ok(None),
            };
        };
        let block = self.load(index)?;
        let count = block.entries.len();
        let before = (0..count).take_while(|&i| in_front(block.key(i))).count();
        match direction {
            ScanDirection::Forward if before == count => self.enter_forward(index + 1, range),
            ScanDirection::Forward => Ok(self.entry_at(before)),
            // The block's first key is in front, so `before` is at least 1.
            ScanDirection::Reverse => Ok(self.entry_at(before - 1)),
        }
    }

    fn step(&mut self, range: &KeyRange) -> Result<Option<RawEntry>> {
        let (Some(at), Some(block)) = (self.at, &self.block) else {
            return Ok(None);
        };
        let (index, count) = (block.index, block.entries.len());
        match self.direction {
            ScanDirection::Forward if at + 1 < count => Ok(self.entry_at(at + 1)),
            ScanDirection::Forward => self.enter_forward(index + 1, range),
            ScanDirection::Reverse if at > 0 => Ok(self.entry_at(at - 1)),
            ScanDirection::Reverse => {
                self.at = None;
                let Some(previous) = index.checked_sub(1) else {
                    return Ok(None);
                };
                let last = self.load(previous)?.entries.len() - 1;
                Ok(self.entry_at(last))
            }
        }
    }
}
