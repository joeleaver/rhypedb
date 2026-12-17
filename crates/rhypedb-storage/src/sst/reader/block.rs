//! Reading one block's entries, checked.
//!
//! Every read of a data block goes through [`BlockWalk`], so there is one
//! answer to "is this block damaged?". An entry that overruns the block, bytes
//! left over at its end, a key too short to be one, keys out of order, or a
//! block that does not start with the key the sparse index gives for it is
//! `SstCorrupted`.
//!
//! The entries are checked as they are read. A reader that finds what it looks
//! for may stop there. One that stops because the rest can't matter (it is past
//! the keys it wants) must call [`BlockWalk::check_rest`] first: a damaged key
//! can look as if it were past them. With that, no read skips or ends on the
//! word of the index alone either: the block it lands in is checked against the
//! index key that sent it there.
//!
//! The file format has no checksums, so damage that leaves a block well formed
//! and in order (a changed value byte, say) can't be seen here.

use std::ops::Range;

use bytes::Bytes;

use crate::memtable::MemValue;
use crate::sst::format::{INTERNAL_KEY_SUFFIX, TOMBSTONE_MARKER};
use crate::{Error, Result};

use super::SstReader;

/// Where one entry lies in its decoded block.
#[derive(Clone)]
pub(super) struct EntrySpan {
    pub(super) key_start: usize,
    /// End of the key and start of the value.
    pub(super) key_end: usize,
    /// End of the value; `None` for a tombstone.
    pub(super) value_end: Option<usize>,
}

/// A walk over the entries of one decoded block. See the [module docs](self).
pub(super) struct BlockWalk<'a> {
    reader: &'a SstReader,
    index: usize,
    data: Bytes,
    pos: usize,
    /// The key last read. `None` before the first.
    previous: Option<Range<usize>>,
}

impl SstReader {
    /// Decode block `index` to walk its entries.
    pub(super) fn walk_block(&self, index: usize) -> Result<BlockWalk<'_>> {
        Ok(BlockWalk {
            reader: self,
            index,
            data: self.block(index)?,
            pos: 0,
            previous: None,
        })
    }
}

impl BlockWalk<'_> {
    /// The next entry, or `None` at the end of the block.
    #[inline]
    pub(super) fn next(&mut self) -> Result<Option<EntrySpan>> {
        let data: &[u8] = &self.data;
        let left = data.len() - self.pos;
        if left == 0 {
            return self.check_end().map(|()| None);
        }
        if left < 8 {
            return Err(self.corrupt("bytes left over after its last entry"));
        }
        let u32_at = |at: usize| u32::from_be_bytes(data[at..at + 4].try_into().expect("4 bytes"));
        let key_len = u32_at(self.pos) as usize;
        let value_len = u32_at(self.pos + 4);
        let key_start = self.pos + 8;
        if key_len > data.len() - key_start {
            return Err(self.corrupt("entry key extends past its end"));
        }
        if key_len < INTERNAL_KEY_SUFFIX {
            return Err(self.corrupt("entry key too short"));
        }
        let key_end = key_start + key_len;
        let value_end = if value_len == TOMBSTONE_MARKER {
            None
        } else if value_len as usize > data.len() - key_end {
            return Err(self.corrupt("entry value extends past its end"));
        } else {
            Some(key_end + value_len as usize)
        };
        let key = &data[key_start..key_end];
        match &self.previous {
            Some(previous) if data[previous.clone()] > *key => {
                return Err(self.corrupt("keys out of order"));
            }
            None if self.reader.index.key(self.index) != key => {
                return Err(self.corrupt("first key differs from the index"));
            }
            _ => {}
        }
        self.previous = Some(key_start..key_end);
        self.pos = value_end.unwrap_or(key_end);
        Ok(Some(EntrySpan { key_start, key_end, value_end }))
    }

    /// Read the entries that are left, only to check them.
    pub(super) fn check_rest(&mut self) -> Result<()> {
        while self.next()?.is_some() {}
        Ok(())
    }

    fn check_end(&self) -> Result<()> {
        let Some(last) = &self.previous else {
            return Err(self.corrupt("holds no entry"));
        };
        let next = self.index + 1;
        if next < self.reader.index.len() && self.data[last.clone()] > *self.reader.index.key(next) {
            return Err(self.corrupt("keys out of order with the next block"));
        }
        Ok(())
    }

    #[cold]
    fn corrupt(&self, what: &str) -> Error {
        Error::SstCorrupted(format!("block {}: {what}", self.index))
    }

    pub(super) fn index(&self) -> usize {
        self.index
    }

    pub(super) fn into_data(self) -> Bytes {
        self.data
    }

    /// The entry's internal key.
    #[inline]
    pub(super) fn key(&self, entry: &EntrySpan) -> &[u8] {
        &self.data[entry.key_start..entry.key_end]
    }

    /// The entry's user key: its internal key without the version.
    #[inline]
    pub(super) fn user_key(&self, entry: &EntrySpan) -> &[u8] {
        &self.data[entry.key_start..entry.key_end - INTERNAL_KEY_SUFFIX]
    }

    /// The version the entry was written at.
    #[inline]
    pub(super) fn version(&self, entry: &EntrySpan) -> u64 {
        version_of(self.key(entry))
    }

    /// [`key`](Self::key), without copying it.
    #[inline]
    pub(super) fn key_bytes(&self, entry: &EntrySpan) -> Bytes {
        self.data.slice(entry.key_start..entry.key_end)
    }

    /// [`user_key`](Self::user_key), without copying it.
    #[inline]
    pub(super) fn user_key_bytes(&self, entry: &EntrySpan) -> Bytes {
        self.data.slice(entry.key_start..entry.key_end - INTERNAL_KEY_SUFFIX)
    }

    /// The entry's value (`None` for a tombstone), without copying it.
    #[inline]
    pub(super) fn value(&self, entry: &EntrySpan) -> MemValue {
        entry.value_end.map(|end| self.data.slice(entry.key_end..end))
    }
}

/// The version in an internal key read from a block.
#[inline]
pub(super) fn version_of(key: &[u8]) -> u64 {
    let suffix = &key[key.len() - INTERNAL_KEY_SUFFIX..];
    !u64::from_be_bytes(suffix.try_into().expect("8 bytes"))
}
