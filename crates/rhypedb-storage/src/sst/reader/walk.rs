use bytes::Bytes;

use crate::Result;
use crate::memtable::MemValue;

use super::SstReader;
use super::block::{BlockWalk, version_of};

/// See [`SstReader::entry_cursor`].
pub struct SstEntryCursor<'a> {
    reader: &'a SstReader,
    next_block: usize,
    /// The block being read; `None` between blocks.
    block: Option<BlockWalk<'a>>,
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

impl SstEntryCursor<'_> {
    fn next_entry(&mut self) -> Result<Option<(Bytes, MemValue)>> {
        loop {
            if let Some(block) = &mut self.block {
                if let Some(entry) = block.next()? {
                    return Ok(Some((block.key_bytes(&entry), block.value(&entry))));
                }
                // Release the block's buffer as soon as it has been read.
                self.block = None;
            }
            if self.next_block >= self.reader.index.len() {
                if self.release_behind {
                    self.reader.release_pages(self.released_to, self.reader.data_end);
                    self.released_to = self.reader.data_end;
                }
                return Ok(None);
            }
            if self.release_behind {
                // Everything before this block's start has been consumed.
                let start = self.reader.index.offset(self.next_block) as usize;
                if start >= self.released_to + RELEASE_STEP {
                    self.reader.release_pages(self.released_to, start);
                    self.released_to = start;
                }
            }
            self.block = Some(self.reader.walk_block(self.next_block)?);
            self.next_block += 1;
        }
    }

    /// Check what is left of the block the last entry came from. A caller that
    /// stops early because of where that entry's key lies (past the range it
    /// wants) needs this: if the key is a damaged one, the entries it still
    /// wants are behind it.
    pub(super) fn check_rest_of_block(&mut self) -> Result<()> {
        match &mut self.block {
            Some(block) => block.check_rest(),
            None => Ok(()),
        }
    }
}

impl Iterator for SstEntryCursor<'_> {
    type Item = Result<(Bytes, MemValue)>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.failed {
            return None;
        }
        let entry = self.next_entry();
        self.failed = entry.is_err();
        entry.transpose()
    }
}

impl SstReader {
    /// Walk EVERY entry in sorted order, calling `f`. A damaged block is an
    /// `Err(SstCorrupted)`, never a quiet end of the walk: a compaction that
    /// missed rows would delete them with its inputs, and version recovery
    /// would restore a version that is too low.
    pub fn try_for_each_entry<F: FnMut(Bytes, MemValue)>(&self, mut f: F) -> Result<()> {
        for entry in self.entry_cursor() {
            let (key, value) = entry?;
            f(key, value);
        }
        Ok(())
    }

    /// A pull-based walk over every entry in sorted (internal-key) order,
    /// holding ONE block at a time: a zero-copy slice of an uncompressed file,
    /// one decompressed block otherwise. A damaged block yields
    /// `Err(SstCorrupted)`, then the cursor ends; it never ends quietly.
    /// Built for streaming merges (compaction), where materializing a file's
    /// entries would cost memory proportional to the file.
    pub fn entry_cursor(&self) -> SstEntryCursor<'_> {
        self.entry_cursor_from(0)
    }

    /// [`entry_cursor`](Self::entry_cursor), starting at the first entry of
    /// `block` (see [`seek_block`](Self::seek_block)).
    pub(super) fn entry_cursor_from(&self, block: usize) -> SstEntryCursor<'_> {
        SstEntryCursor {
            reader: self,
            next_block: block,
            block: None,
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
        SstEntryCursor { release_behind: true, ..self.entry_cursor() }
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
        self.try_for_each_entry(|key, _| max_ver = max_ver.max(version_of(&key)))?;
        Ok(max_ver)
    }
}
