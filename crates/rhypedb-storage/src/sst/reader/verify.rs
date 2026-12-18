//! What opening a file checks, so that damage to its footer, index, filter,
//! zone map or meta block is an error rather than a file that reads as if rows
//! were missing.
//!
//! The format has no checksums, so some damage can't be told from a healthy
//! file: a few bits flipped in the filter, or a changed bound in the zone map.

use std::ops::Range;

use bytes::Bytes;

use crate::sst::format::{ENTRIES_PER_BLOCK, INTERNAL_KEY_SUFFIX, SST_MAGIC};
use crate::{Error, Result};

use super::{SparseIndex, SstReader};

/// Bytes of an index entry besides its key: the key's length and the block's
/// offset.
const INDEX_ENTRY_FIXED: usize = 4 + 8;

fn corrupt(what: impl Into<String>) -> Error {
    Error::SstCorrupted(what.into())
}

/// The offset stored at `field`, which must lie between the header and `limit`.
pub(super) fn section_start(data: &[u8], field: usize, limit: usize, what: &str) -> Result<usize> {
    let offset = u64::from_be_bytes(data[field..field + 8].try_into().expect("8 bytes"));
    usize::try_from(offset)
        .ok()
        .filter(|offset| (SST_MAGIC.len() + 4..=limit).contains(offset))
        .ok_or_else(|| corrupt(format!("{what} out of range")))
}

/// The byte range stored at `field` as `[offset u64][size u32]`, which must end
/// at or before `limit`.
pub(super) fn section(data: &[u8], field: usize, limit: usize, what: &str) -> Result<Range<usize>> {
    let start = section_start(data, field, limit, what)?;
    let size = u32::from_be_bytes(data[field + 8..field + 12].try_into().expect("4 bytes")) as usize;
    if size > limit - start {
        return Err(corrupt(format!("{what} extends past its limit")));
    }
    Ok(start..start + size)
}

impl SparseIndex {
    /// Find the `count` entries of the index at `offset`. `end` is where it
    /// must end, for a file that says.
    pub(super) fn locate(data: &Bytes, offset: usize, count: usize, end: Option<usize>) -> Result<Self> {
        let limit = end.unwrap_or(data.len());
        let left_at = |pos: usize| limit.checked_sub(pos).ok_or_else(|| corrupt("index truncated"));
        // A damaged count must not size the allocation.
        if count > left_at(offset)? / INDEX_ENTRY_FIXED {
            return Err(corrupt("index truncated"));
        }
        let mut positions = Vec::with_capacity(count);
        let mut pos = offset;
        for _ in 0..count {
            let left = left_at(pos)?;
            if left < INDEX_ENTRY_FIXED {
                return Err(corrupt("index truncated"));
            }
            let key_len = u32::from_be_bytes(data[pos..pos + 4].try_into().expect("4 bytes")) as usize;
            if key_len > left - INDEX_ENTRY_FIXED {
                return Err(corrupt("index truncated"));
            }
            positions.push(pos as u64);
            pos += key_len + INDEX_ENTRY_FIXED;
        }
        if end.is_some_and(|end| end != pos) {
            return Err(corrupt("index does not end where the zone map starts"));
        }
        Ok(Self { data: data.clone(), pos: positions })
    }
}

impl SstReader {
    /// Check the parts of the file against each other, and read the first and
    /// last internal keys.
    pub(super) fn verify(&mut self) -> Result<()> {
        let blocks = self.index.len();
        if blocks == 0 && self.data_end != SST_MAGIC.len() + 4 {
            return Err(corrupt("data without an index"));
        }
        if let Some(meta) = &self.file_meta {
            if meta.entry_count.div_ceil(ENTRIES_PER_BLOCK as u64) != blocks as u64 {
                return Err(corrupt("meta block's entry count does not match the index"));
            }
            if meta.min_version > meta.max_version {
                return Err(corrupt("meta block's versions out of order"));
            }
        }
        if self.zone_map.as_ref().is_some_and(|zones| zones.num_blocks() > blocks) {
            return Err(corrupt("zone map covers more blocks than the index"));
        }

        if blocks > 0 {
            self.first_key = self.read_first_key();
            self.last_key = Some(self.read_last_key()?);
        }
        // A filter that misses a key the file has would hide others too. Both
        // keys passed a block walk, which checks they hold a version.
        for key in [&self.first_key, &self.last_key].into_iter().flatten() {
            if !self.might_contain(&key[..key.len() - INTERNAL_KEY_SUFFIX]) {
                return Err(corrupt("bloom filter does not know a key of the file"));
            }
        }
        Ok(())
    }

    /// The first block's first internal key, or `None` if the block can't be
    /// read or the index gives another key for it. That is not an error yet:
    /// the rest of the file can be read, and a read that needs the block gets
    /// one.
    fn read_first_key(&self) -> Option<Bytes> {
        let mut block = self.walk_block(0).ok()?;
        block.next().ok()??;
        // The walk checked that the index has the same key, and the index needs
        // no block kept in memory for it.
        Some(self.index.key_bytes(0))
    }

    /// The last internal key, from a walk of the final block: the sparse index
    /// only records each block's first key. Copied, so that a compressed
    /// file's decompressed block isn't kept alive for it.
    fn read_last_key(&self) -> Result<Bytes> {
        let mut block = self.walk_block(self.index.len() - 1)?;
        let mut last = None;
        while let Some(entry) = block.next()? {
            last = Some(entry);
        }
        last.map(|entry| Bytes::copy_from_slice(block.key(&entry)))
            .ok_or_else(|| corrupt("last block holds no entry"))
    }
}
