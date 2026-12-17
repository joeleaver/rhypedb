use bytes::Bytes;

use crate::memtable::MemValue;
use crate::sst::format::{SST_MAGIC, TOMBSTONE_MARKER};
use crate::{Error, Result};

use super::SstReader;

/// See [`SstReader::entry_cursor`].
pub struct SstEntryCursor<'a> {
    reader: &'a SstReader,
    next_block: usize,
    blk: Bytes,
    pos: usize,
    failed: bool,
    /// Release the file pages the walk has moved past (see
    /// [`SstReader::entry_cursor_releasing`]).
    release_behind: bool,
    /// File offset up to which pages have been released.
    released_to: usize,
}

/// A releasing cursor hands pages back in steps of at least this many bytes,
/// so the `madvise` calls stay rare (one per 8 MiB walked).
const RELEASE_STEP: usize = 8 << 20;

impl Iterator for SstEntryCursor<'_> {
    type Item = Result<(Bytes, MemValue)>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.failed {
            return None;
        }
        loop {
            if self.pos + 8 <= self.blk.len() {
                let blk = &self.blk;
                let pos = self.pos;
                let key_len = u32::from_be_bytes(blk[pos..pos + 4].try_into().unwrap()) as usize;
                let value_len_raw = u32::from_be_bytes(blk[pos + 4..pos + 8].try_into().unwrap());
                let key_start = pos + 8;
                let key_end = key_start + key_len;
                if key_end > blk.len() {
                    self.failed = true;
                    return Some(Err(Error::SstCorrupted(
                        "entry key extends past block end".into(),
                    )));
                }
                let is_tomb = value_len_raw == TOMBSTONE_MARKER;
                let value_len = if is_tomb { 0 } else { value_len_raw as usize };
                let val_end = key_end + value_len;
                if val_end > blk.len() {
                    self.failed = true;
                    return Some(Err(Error::SstCorrupted(
                        "entry value extends past block end".into(),
                    )));
                }
                let key = blk.slice(key_start..key_end);
                let value = if is_tomb {
                    None
                } else {
                    Some(blk.slice(key_end..val_end))
                };
                self.pos = val_end;
                return Some(Ok((key, value)));
            }
            if self.next_block >= self.reader.index.len() {
                // Release the last block's buffer as soon as the walk ends.
                self.blk = Bytes::new();
                if self.release_behind {
                    self.reader
                        .release_pages(self.released_to, self.reader.data_end);
                    self.released_to = self.reader.data_end;
                }
                return None;
            }
            if self.release_behind {
                // Everything before this block's start has been consumed.
                let start = self.reader.index.offset(self.next_block) as usize;
                if start >= self.released_to + RELEASE_STEP {
                    self.reader.release_pages(self.released_to, start);
                    self.released_to = start;
                }
            }
            match self.reader.block(self.next_block) {
                Ok(b) => {
                    self.blk = b;
                    self.pos = 0;
                    self.next_block += 1;
                }
                Err(e) => {
                    self.failed = true;
                    return Some(Err(e));
                }
            }
        }
    }
}

impl SstReader {
    /// Walk EVERY entry in sorted order, calling `f`. Unlike [`SstReader::iter`],
    /// a corrupt block (v6 decompress failure, or an in-block length
    /// inconsistency) surfaces as `Err(SstCorrupted)` instead of silently ending
    /// the walk. Use this on correctness-sensitive paths — compaction (which
    /// deletes its inputs) and version-counter recovery — where a silent
    /// truncation would lose data or restore a too-low version. The scan APIs
    /// keep the infallible iterator (a `Vec`-returning method can't propagate).
    pub fn try_for_each_entry<F: FnMut(Bytes, MemValue)>(&self, mut f: F) -> Result<()> {
        for entry in self.entry_cursor() {
            let (key, value) = entry?;
            f(key, value);
        }
        Ok(())
    }

    /// A fallible, pull-based walk over every entry in sorted (internal-key)
    /// order, holding ONE block at a time: a zero-copy slice for v5, one
    /// decompressed block for v6. Corruption semantics match
    /// [`try_for_each_entry`](Self::try_for_each_entry): an inconsistent block
    /// yields `Err(SstCorrupted)` (then the cursor ends), never a silent stop.
    /// Built for streaming merges (compaction), where materializing a file's
    /// entries would cost memory proportional to the file.
    pub fn entry_cursor(&self) -> SstEntryCursor<'_> {
        SstEntryCursor {
            reader: self,
            next_block: 0,
            blk: Bytes::new(),
            pos: 0,
            failed: false,
            release_behind: false,
            released_to: 0,
        }
    }

    /// [`entry_cursor`](Self::entry_cursor) that also hands the file pages it
    /// has walked past back to the kernel (`MADV_DONTNEED`), so a full pass —
    /// a compaction reading a multi-GB input — doesn't leave the whole file
    /// mapped into this process's RSS. Only this process's mapping of those
    /// pages is dropped: the data stays in the file, and any reader touching
    /// them again (a concurrent query, or a slice this walk handed out) just
    /// faults them back in. Results are identical to `entry_cursor`.
    pub fn entry_cursor_releasing(&self) -> SstEntryCursor<'_> {
        SstEntryCursor {
            release_behind: true,
            ..self.entry_cursor()
        }
    }

    /// Find the maximum version stored in this SST file.
    /// Used during recovery to restore the transaction version counter.
    /// Fallible: a corrupt block must NOT silently undercount the version (which
    /// would let later commits reuse versions) — it surfaces as `SstCorrupted`.
    ///
    /// v7/v8 files answer from their meta block without reading any data;
    /// older files fall back to the walk (until compaction rewrites them).
    pub fn max_version(&self) -> Result<u64> {
        if let Some(meta) = self.file_meta {
            return Ok(meta.max_version);
        }
        let mut max_ver = 0u64;
        self.try_for_each_entry(|key, _| {
            if key.len() >= 8 {
                let ver_bytes: [u8; 8] = key[key.len() - 8..].try_into().unwrap();
                max_ver = max_ver.max(!u64::from_be_bytes(ver_bytes));
            }
        })?;
        Ok(max_ver)
    }

    /// Iterate all entries in the SST in sorted order.
    pub fn iter(&self) -> SstIterator<'_> {
        let header_size = SST_MAGIC.len() + 4;
        self.iter_from(header_size)
    }

    /// Iterate entries starting at the given byte offset. The offset MUST point
    /// at a sparse-index block boundary (every caller passes one — the header
    /// position for `iter()`, or a `prefix_start_offset` / `user_key_start_offset`
    /// result). Block-aware: it decodes the block containing `start` and steps to
    /// the next block when the current one is exhausted, decompressing on demand
    /// for v6. For v1-v5 each block is a zero-copy slice, so emitted keys/values
    /// stay zero-copy exactly as before.
    pub fn iter_from(&self, start: usize) -> SstIterator<'_> {
        if self.index.is_empty() || start >= self.data_end {
            return SstIterator {
                reader: self,
                block_idx: self.index.len(),
                block: Bytes::new(),
                pos: 0,
                done: true,
            };
        }
        let block_idx = self.block_idx_for_offset(start);
        let block_start = self.index.offset(block_idx) as usize;
        match self.block(block_idx) {
            Ok(block) => SstIterator {
                reader: self,
                block_idx,
                // `start` is a block boundary for every caller, so this is 0;
                // computed defensively (only meaningful for v1-v5 contiguous data).
                pos: start.saturating_sub(block_start),
                block,
                done: false,
            },
            // A corrupt first block yields an empty iterator (scans can't return
            // a Result; point reads use the Result-returning paths instead).
            Err(_) => SstIterator {
                reader: self,
                block_idx: self.index.len(),
                block: Bytes::new(),
                pos: 0,
                done: true,
            },
        }
    }
}

/// Iterator over SST entries in sorted order. Walks block-by-block via
/// [`SstReader::block`], so each emitted key/value is a zero-copy `block.slice`
/// — into the mmap for v1-v5, or into the transient decompressed block for v6
/// (where the single decompress is amortized across the whole block's entries).
pub struct SstIterator<'a> {
    reader: &'a SstReader,
    /// Sparse-index block currently being decoded.
    block_idx: usize,
    /// Decompressed bytes of `block_idx` (zero-copy slice for v1-v5).
    block: Bytes,
    /// Position within `block`.
    pos: usize,
    done: bool,
}

impl<'a> Iterator for SstIterator<'a> {
    type Item = (Bytes, MemValue);

    fn next(&mut self) -> Option<Self::Item> {
        if self.done {
            return None;
        }

        // Advance to the next non-empty block once the current one is consumed.
        while self.pos >= self.block.len() {
            self.block_idx += 1;
            if self.block_idx >= self.reader.index.len() {
                self.done = true;
                return None;
            }
            match self.reader.block(self.block_idx) {
                Ok(b) => {
                    self.block = b;
                    self.pos = 0;
                }
                // Corrupt block mid-scan: stop cleanly rather than panic.
                Err(_) => {
                    self.done = true;
                    return None;
                }
            }
        }

        // Decode the entry at `pos` within the current block. Any inconsistency
        // ends iteration without panicking.
        if self.pos + 8 > self.block.len() {
            self.done = true;
            return None;
        }
        let key_len =
            u32::from_be_bytes(self.block[self.pos..self.pos + 4].try_into().unwrap()) as usize;
        let value_len_raw =
            u32::from_be_bytes(self.block[self.pos + 4..self.pos + 8].try_into().unwrap());
        let key_start = self.pos + 8;
        let key_end = key_start + key_len;
        if key_end > self.block.len() {
            self.done = true;
            return None;
        }
        let key = self.block.slice(key_start..key_end);

        let is_tombstone = value_len_raw == TOMBSTONE_MARKER;
        let value_len = if is_tombstone {
            0
        } else {
            value_len_raw as usize
        };
        let val_end = key_end + value_len;
        if val_end > self.block.len() {
            self.done = true;
            return None;
        }
        let value = if is_tombstone {
            None
        } else {
            Some(self.block.slice(key_end..val_end))
        };
        self.pos = val_end;

        Some((key, value))
    }
}
