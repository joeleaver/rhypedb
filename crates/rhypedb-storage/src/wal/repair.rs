//! What becomes of the WAL after a write to it fails, and when a process
//! takes over one it did not write.
//!
//! Nothing may ever be appended after the bytes of a failed write: a torn
//! batch ends replay, so whatever follows it is lost, and a whole one would
//! replay as if it had committed. The moment a write or an fsync fails the
//! WAL is *bad* and refuses appends. [`Wal::cut_back`] then takes the failed
//! bytes off the end of the file.
//!
//! That is the whole repair after a failed write. It is not after a failed
//! fsync: the kernel may have dropped the pages it could not write and will
//! report the next fsync as a success all the same, so no later fsync of this
//! file proves that anything written to it before is durable. Such a WAL stays
//! bad until the tree has replaced it with a fresh file (see
//! [`FreshWal`]), which it does by flushing: every row
//! acknowledged since the last flush is in the memtables.

use std::io::{Seek, SeekFrom};
use std::path::Path;

use super::faults::{self, Step};
use super::{FreshWal, WAL_MAGIC, Wal};
use crate::{Error, Result};

/// What is known of the bytes of a failed write.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FailedBytes {
    /// They are off the file, durably: no reopen can replay them.
    Gone,
    /// They may still be in the file, or come back after a power failure. Only
    /// replacing the WAL settles it.
    Unknown,
}

impl Wal {
    /// Where the next batch goes: the file's length while the WAL is good.
    /// A commit notes it before its first append, to pass to
    /// [`cut_back`](Self::cut_back) should anything fail.
    pub(crate) fn end(&self) -> u64 {
        self.end
    }

    /// Whether the WAL refuses appends until [`cut_back`](Self::cut_back)
    /// repairs it or the tree replaces it.
    pub(crate) fn is_bad(&self) -> bool {
        self.bad
    }

    pub(super) fn refuse_if_bad(&self) -> Result<()> {
        if self.bad {
            return Err(Error::Io(std::io::Error::other(
                "an earlier write to the WAL failed and it has not been repaired yet",
            )));
        }
        Ok(())
    }

    /// Cut everything from offset `to` on off the file, durably, after an
    /// append or fsync failed. `to` is the [`end`](Self::end) from before the
    /// first append that is to be undone, however many there were.
    ///
    /// The WAL is good again if this succeeds and no fsync of the file has
    /// ever failed; otherwise it stays bad (see the module docs). Call it
    /// before letting go of the locks that keep other commits out.
    pub(crate) fn cut_back(&mut self, to: u64) -> FailedBytes {
        debug_assert!(to <= self.end);
        self.bad = true;
        self.uncut = Some(to);
        // The cursor is past the failed bytes, and a write there would leave a
        // hole of zeros.
        let cut = faults::set_len(&self.file, &self.path, Step::Cut, to)
            .and_then(|()| self.file.seek(SeekFrom::Start(to)));
        if cut.is_err() {
            return FailedBytes::Unknown;
        }
        self.end = to;
        // No test can tell whether this fsync ran: a missing one shows only
        // after a power cut, which the tests do not simulate here.
        if faults::sync(&self.file, &self.path, Step::CutSync).is_err() {
            self.fsync_failed = true;
            return FailedBytes::Unknown;
        }
        self.uncut = None;
        self.bad = self.fsync_failed;
        FailedBytes::Gone
    }

    /// Try again a cut that failed, if one did. The WAL is about to be
    /// replaced; this takes the failed bytes off it sooner, and at all if the
    /// replacement fails.
    pub(crate) fn retry_cut(&mut self) {
        if let Some(to) = self.uncut {
            self.cut_back(to);
        }
    }

    /// Make the WAL a tree has just recovered from durable, before anything
    /// is appended to it, keeping its first `len` bytes: those replay used.
    ///
    /// The process that wrote it may have died between a write and its fsync,
    /// or after the fsync failed. What it wrote then reads back from the page
    /// cache, is replayed, and looks no different from the rest; but the kernel
    /// may never write it out, and an fsync now would not say so. A power
    /// failure would leave a hole there, in front of every commit acknowledged
    /// since. So the WAL is copied, a buffer at a time, to a new file, which is
    /// synced and renamed over it. At any point before the rename the old WAL
    /// is whole and in place. A header-only WAL, as a flush leaves it, has
    /// nothing to lose.
    ///
    /// If this fails, the WAL that has the name still holds everything, but
    /// must be replaced before anything is appended to it.
    pub(crate) fn settle(path: &Path, len: u64) -> Result<()> {
        if len <= WAL_MAGIC.len() as u64 {
            return Ok(());
        }
        let contents = std::fs::File::open(path)?;
        FreshWal::write(path, contents, len, [Step::SettleWrite, Step::SettleSync])?.install_with(
            |from, to| {
                faults::check(path, Step::SettleRename)?;
                Ok(std::fs::rename(from, to)?)
            },
        )?;
        faults::check(path, Step::SettleSyncDir)?;
        FreshWal::sync_dir(path)
    }
}
