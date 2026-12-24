//! Reading one block's entries, checked.
//!
//! Every read of a data block goes through [`BlockWalk`], so there is one
//! answer to "is this block damaged?". An entry that overruns the block, bytes
//! left over at its end, a key too short to be one, keys out of order, the wrong
//! number of entries, or a block that does not start with the key the sparse
//! index gives for it is `SstCorrupted`.
//!
//! The entries are checked as they are read. A reader that has found all it
//! looks for may stop there, after [`BlockWalk::check_next`]: where the last
//! entry's value ends is only known to be right if another entry, or the
//! block's end, follows. One that stops because the rest can't matter (it is
//! past the keys it wants) must call [`BlockWalk::check_rest`] first: a damaged
//! key can look as if it were past them. With that, no read skips or ends on the
//! word of the index alone either: the block it lands in is checked against the
//! index key that sent it there.
//!
//! A reader may also leave a block for a later one because a range tombstone
//! hides every row in between (`SstReader::scan_from_max`). It reads none of
//! those rows, so their damage can't change what it returns, and the block it
//! goes on in is checked against its index key as above.
//!
//! The file format has no checksums, so damage that leaves a block well formed
//! and in order (a changed value byte, say) can't be seen here.

use std::ops::Range;

use bytes::{Buf, Bytes};

use crate::memtable::MemValue;
use crate::sst::format::{ENTRIES_PER_BLOCK, INTERNAL_KEY_SUFFIX, TOMBSTONE_MARKER};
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
    /// The key last read. Means nothing before the first.
    last_key: Range<usize>,
    /// Entries read.
    count: usize,
}

impl SstReader {
    /// Decode block `index` to walk its entries.
    pub(super) fn walk_block(&self, index: usize) -> Result<BlockWalk<'_>> {
        Ok(BlockWalk {
            reader: self,
            index,
            data: self.block(index).map_err(|e| match e {
                Error::SstCorrupted(what) => block_corrupt(self, index, &what),
                other => other,
            })?,
            pos: 0,
            last_key: 0..0,
            count: 0,
        })
    }

    /// Whether block `index` may hold `count` entries. Every block but the last
    /// is full; what the last holds is only known from the meta block.
    fn block_may_hold(&self, index: usize, count: usize) -> bool {
        if index + 1 < self.index.len() {
            return count == ENTRIES_PER_BLOCK;
        }
        match &self.file_meta {
            Some(meta) => meta.entry_count == (index * ENTRIES_PER_BLOCK + count) as u64,
            None => (1..=ENTRIES_PER_BLOCK).contains(&count),
        }
    }
}

impl BlockWalk<'_> {
    /// The next entry, or `None` at the end of the block.
    #[inline(always)]
    pub(super) fn next(&mut self) -> Result<Option<EntrySpan>> {
        let data: &[u8] = &self.data;
        let Some((header, rest)) = data.get(self.pos..).and_then(|left| left.split_first_chunk::<8>()) else {
            return self.end().map(|()| None);
        };
        // Both lengths in one read: `[key_len u32][value_len u32]`.
        let header = u64::from_be_bytes(*header);
        let key_len = (header >> 32) as usize;
        let value_len = header as u32;
        let tombstone = value_len == TOMBSTONE_MARKER;
        let stored = key_len + if tombstone { 0 } else { value_len as usize };
        if key_len < INTERNAL_KEY_SUFFIX || stored > rest.len() {
            return Err(self.bad_lengths());
        }
        let key = &rest[..key_len];
        if self.count == 0 {
            if self.reader.index.key(self.index) != key {
                return Err(self.corrupt("first key differs from the index"));
            }
        } else if is_after(&data[self.last_key.clone()], key) {
            // Equal keys are fine: before 0.2, merging files that a crash had
            // left with the same entry in two of them wrote it twice.
            return Err(self.corrupt("keys out of order"));
        }
        let key_start = self.pos + 8;
        let key_end = key_start + key_len;
        self.last_key = key_start..key_end;
        self.pos = key_start + stored;
        self.count += 1;
        Ok(Some(EntrySpan {
            key_start,
            key_end,
            value_end: if tombstone { None } else { Some(self.pos) },
        }))
    }

    /// Check that the entry last read is followed by another, or by the end of
    /// the block, and stay where the walk is.
    pub(super) fn check_next(&mut self) -> Result<()> {
        let (pos, last_key, count) = (self.pos, self.last_key.clone(), self.count);
        self.next()?;
        (self.pos, self.last_key, self.count) = (pos, last_key, count);
        Ok(())
    }

    /// Read the entries that are left, only to check them.
    pub(super) fn check_rest(&mut self) -> Result<()> {
        while self.next()?.is_some() {}
        Ok(())
    }

    /// Too few bytes are left for another entry: check that this is the end.
    fn end(&self) -> Result<()> {
        if self.pos != self.data.len() {
            return Err(self.corrupt("bytes left over after its last entry"));
        }
        // A value's length that takes in whole entries behind it leaves a block
        // that reads well, but has fewer.
        if !self.reader.block_may_hold(self.index, self.count) {
            return Err(self.corrupt("wrong number of entries"));
        }
        let next = self.index + 1;
        if next < self.reader.index.len() && is_after(&self.data[self.last_key.clone()], self.reader.index.key(next)) {
            return Err(self.corrupt("keys out of order with the next block"));
        }
        Ok(())
    }

    #[cold]
    fn bad_lengths(&self) -> Error {
        self.corrupt("an entry's key is too short, or the entry extends past the end")
    }

    #[cold]
    fn corrupt(&self, what: &str) -> Error {
        block_corrupt(self.reader, self.index, what)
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

    /// [`value`](Self::value), for the last entry wanted: the block's own
    /// reference becomes the value's.
    #[inline]
    pub(super) fn into_value(mut self, entry: &EntrySpan) -> MemValue {
        self.data.truncate(entry.value_end?);
        self.data.advance(entry.key_end);
        Some(self.data)
    }

    /// The entry's value (`None` for a tombstone), without copying it.
    #[inline]
    pub(super) fn value(&self, entry: &EntrySpan) -> MemValue {
        entry.value_end.map(|end| self.data.slice(entry.key_end..end))
    }
}

/// Damage to block `index` of `reader`'s file: the error names both, the
/// file by its name alone. The error can reach clients (`/status`, a query's
/// error), and the data directory's path may say whose data it is.
#[cold]
fn block_corrupt(reader: &SstReader, index: usize, what: &str) -> Error {
    let file = reader.path().file_name().unwrap_or_default().to_string_lossy();
    Error::SstCorrupted(format!("{file}, block {index}: {what}"))
}

/// `a > b`, for neighboring keys: it runs for every entry read. Those share
/// most of their bytes, and comparing them by eights beats a call to `memcmp`.
#[inline(always)]
fn is_after(mut a: &[u8], mut b: &[u8]) -> bool {
    while let (Some((x, a_rest)), Some((y, b_rest))) = (a.split_first_chunk::<8>(), b.split_first_chunk::<8>()) {
        if x != y {
            return u64::from_be_bytes(*x) > u64::from_be_bytes(*y);
        }
        (a, b) = (a_rest, b_rest);
    }
    a.iter().gt(b.iter())
}

/// The version in an internal key read from a block.
#[inline]
pub(super) fn version_of(key: &[u8]) -> u64 {
    let suffix = &key[key.len() - INTERNAL_KEY_SUFFIX..];
    !u64::from_be_bytes(suffix.try_into().expect("8 bytes"))
}

#[cfg(test)]
mod tests {
    use super::is_after;

    #[test]
    fn is_after_orders_keys_as_slices_do() {
        let mut keys: Vec<Vec<u8>> = Vec::new();
        for len in 0..20 {
            for at in 0..len {
                for byte in [0, 1, 0x7F, 0x80, 0xFF] {
                    let mut key = vec![0x7F; len];
                    key[at] = byte;
                    keys.push(key);
                }
            }
            keys.push(vec![0x7F; len]);
        }
        for a in &keys {
            for b in &keys {
                assert_eq!(is_after(a, b), a > b, "{a:?} {b:?}");
            }
        }
    }
}
