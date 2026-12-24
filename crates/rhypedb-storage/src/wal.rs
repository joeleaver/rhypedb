use std::fs::{File, OpenOptions};
use std::io::{BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};

use bytes::Bytes;

use crate::crash_inject::{self, Site};
use crate::{Error, Result};

pub(crate) mod faults;
mod fresh;
mod repair;

use faults::Step;
pub use fresh::{FreshWal, fresh_tmp_path};
pub(crate) use repair::FailedBytes;

/// Record type tags for the WAL.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum RecordType {
    Put = 1,
    Delete = 2,
    /// Commit FOOTER, written after a transaction's data records by
    /// `append_txn`. Carries the committing version and the data-record count
    /// (in its value). It marks the batch boundary so replay applies a
    /// transaction all-or-nothing: a crash mid-write loses the footer, so the
    /// unterminated trailing batch is discarded rather than applied as a
    /// partial transaction. Never carried into the rebuilt memtable.
    Commit = 3,
    /// A range delete: the key holds the range's inclusive start, the value its
    /// exclusive end. Releases that don't know this type take it for a torn
    /// tail and truncate the WAL at it, so a store writes one only once it is
    /// marked as unreadable for them (see [`crate::range_delete`]).
    RangeDelete = 4,
}

impl TryFrom<u8> for RecordType {
    type Error = Error;
    fn try_from(v: u8) -> Result<Self> {
        match v {
            1 => Ok(Self::Put),
            2 => Ok(Self::Delete),
            3 => Ok(Self::Commit),
            4 => Ok(Self::RangeDelete),
            _ => Err(Error::UnsupportedWal(format!("unknown record type {v}"))),
        }
    }
}

/// A single WAL record.
#[derive(Debug, Clone)]
pub struct WalRecord {
    pub record_type: RecordType,
    pub key: Bytes,
    pub value: Bytes,
    pub version: u64,
}

/// WAL record on-disk format:
///
/// ```text
/// [crc32: 4 bytes]
/// [version: 8 bytes]
/// [record_type: 1 byte]
/// [key_len: 4 bytes]
/// [value_len: 4 bytes]
/// [key: key_len bytes]
/// [value: value_len bytes]
/// ```
const HEADER_SIZE: usize = 4 + 8 + 1 + 4 + 4; // 21 bytes

/// Encode one on-disk record into `buf` (CRC over everything after the CRC
/// field). Shared by `WalRecord::encode_into` and the batch/txn writers so the
/// wire format has a single definition.
fn encode_record_into(
    buf: &mut Vec<u8>,
    record_type: RecordType,
    version: u64,
    key: &[u8],
    value: &[u8],
) {
    let start = buf.len();
    // Placeholder for CRC — filled after encoding the rest.
    buf.extend_from_slice(&0u32.to_be_bytes());
    buf.extend_from_slice(&version.to_be_bytes());
    buf.push(record_type as u8);
    buf.extend_from_slice(&(key.len() as u32).to_be_bytes());
    buf.extend_from_slice(&(value.len() as u32).to_be_bytes());
    buf.extend_from_slice(key);
    buf.extend_from_slice(value);

    let crc = crc32fast::hash(&buf[start + 4..]);
    buf[start..start + 4].copy_from_slice(&crc.to_be_bytes());
}

impl WalRecord {
    // Write side of an individual record — production writes go through
    // `encode_record_into` via `Wal::append_txn`; these remain for tests that
    // construct raw records (round-trip, legacy-file simulation).
    #[cfg(test)]
    fn encode(&self) -> Bytes {
        let mut buf = Vec::with_capacity(HEADER_SIZE + self.key.len() + self.value.len());
        self.encode_into(&mut buf);
        Bytes::from(buf)
    }

    #[cfg(test)]
    pub(crate) fn encode_into(&self, buf: &mut Vec<u8>) {
        encode_record_into(buf, self.record_type, self.version, &self.key, &self.value);
    }

    fn decode(data: &[u8]) -> Result<(Self, usize)> {
        if data.len() < HEADER_SIZE {
            return Err(Error::WalCorrupted("record too short".into()));
        }

        let stored_crc = u32::from_be_bytes(data[0..4].try_into().unwrap());
        let version = u64::from_be_bytes(data[4..12].try_into().unwrap());
        let key_len = u32::from_be_bytes(data[13..17].try_into().unwrap()) as usize;
        let value_len = u32::from_be_bytes(data[17..21].try_into().unwrap()) as usize;

        let total = HEADER_SIZE + key_len + value_len;
        if data.len() < total {
            return Err(Error::WalCorrupted("record truncated".into()));
        }

        let computed_crc = crc32fast::hash(&data[4..total]);
        if stored_crc != computed_crc {
            return Err(Error::WalCorrupted(format!(
                "CRC mismatch: stored={stored_crc:#x}, computed={computed_crc:#x}"
            )));
        }

        // Only now: a type this release doesn't know in a record whose CRC is
        // right was written by a newer release and is an error, while garbage
        // in a torn tail must stay a torn tail.
        let record_type = RecordType::try_from(data[12])?;

        let key = Bytes::copy_from_slice(&data[HEADER_SIZE..HEADER_SIZE + key_len]);
        let value =
            Bytes::copy_from_slice(&data[HEADER_SIZE + key_len..HEADER_SIZE + key_len + value_len]);

        Ok((
            Self {
                record_type,
                key,
                value,
                version,
            },
            total,
        ))
    }
}

/// A commit to append to the WAL.
#[derive(Clone, Copy)]
pub(crate) struct LoggedCommit<'a> {
    pub(crate) version: u64,
    /// `None` = a tombstone.
    pub(crate) writes: &'a [(Bytes, Option<Bytes>)],
    /// The `[from, to)` ranges it deletes. Their records go first, and count in
    /// the footer like any other.
    pub(crate) ranges: &'a [(Bytes, Bytes)],
}

impl LoggedCommit<'_> {
    /// The bytes it takes in the WAL.
    pub(crate) fn encoded_len(&self) -> usize {
        if self.writes.is_empty() && self.ranges.is_empty() {
            return 0;
        }
        let writes = self.writes.iter().map(|(k, v)| k.len() + v.as_ref().map_or(0, Bytes::len));
        let ranges = self.ranges.iter().map(|(from, to)| from.len() + to.len());
        writes.chain(ranges).map(|data| HEADER_SIZE + data).sum::<usize>() + HEADER_SIZE + 8
    }

    fn encode_into(&self, buf: &mut Vec<u8>) {
        if self.writes.is_empty() && self.ranges.is_empty() {
            return;
        }
        for (from, to) in self.ranges {
            encode_record_into(buf, RecordType::RangeDelete, self.version, from, to);
        }
        for (key, value) in self.writes {
            let (record_type, val): (RecordType, &[u8]) = match value {
                Some(v) => (RecordType::Put, v),
                None => (RecordType::Delete, &[]),
            };
            encode_record_into(buf, record_type, self.version, key, val);
        }
        // Footer LAST: version = the commit's, empty key, value = data count.
        let count = ((self.writes.len() + self.ranges.len()) as u64).to_be_bytes();
        encode_record_into(buf, RecordType::Commit, self.version, &[], &count);
    }
}

/// Magic + format byte written at the START of every WAL file created by this
/// binary. Its PRESENCE is what tells `replay` the file is commit-framed (so a
/// trailing un-footered batch is a torn transaction to DISCARD, not a legacy
/// per-record prefix to apply). A pre-framing (legacy) WAL has no magic and is
/// replayed with old per-record semantics. The trailing byte is a format
/// version for future evolution.
const WAL_MAGIC: &[u8; 8] = b"RHYPWAL\x01";

/// Refuse a file whose header is the magic with a format byte this release
/// doesn't know: a newer release wrote it. (Without this it would pass for a
/// legacy file, replay as empty and be replaced.)
fn check_format(head: &[u8]) -> Result<()> {
    let (name, version) = WAL_MAGIC.split_at(WAL_MAGIC.len() - 1);
    if head.len() >= WAL_MAGIC.len() && head.starts_with(name) && head[name.len()] != version[0] {
        return Err(Error::UnsupportedWal(format!("unknown format {}", head[name.len()])));
    }
    Ok(())
}

/// Append-only write-ahead log.
///
/// Batches are written straight to the file, never held back in a user-space
/// buffer: one left there by a failed write would reach the file with the next
/// batch, or when the WAL is dropped.
pub struct Wal {
    path: PathBuf,
    /// Writable at any offset, not append-only: Windows cannot truncate
    /// through an append-only handle. Its cursor is at `end`.
    file: File,
    /// The end of the last batch written whole, where the next one goes.
    end: u64,
    /// A write or fsync failed and the WAL has been neither repaired nor
    /// replaced since: nothing may be appended (see [`repair`]).
    bad: bool,
    /// An fsync of this file failed, so it has to be replaced.
    fsync_failed: bool,
    /// The offset a cut that has not succeeded yet was to cut back to.
    uncut: Option<u64>,
}

impl Wal {
    /// Open the WAL for appending. A freshly-created (empty) file gets the
    /// framing magic header written immediately, so every WAL this binary
    /// originates is self-describing as framed. A non-empty file is left as-is
    /// (it already carries a magic, or is a legacy file that `LsmTree::open`
    /// converts after recovery).
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let mut file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(false)
            .open(&path)?;
        let mut end = file.seek(SeekFrom::End(0))?;
        if end == 0 {
            // Durable before the first commit relies on it, name and all.
            file.write_all(WAL_MAGIC)?;
            file.sync_all()?;
            FreshWal::sync_dir(&path)?;
            end = WAL_MAGIC.len() as u64;
        }
        Ok(Self::at(path, file, end))
    }

    /// A good WAL over `file`, whose cursor is at its end, `end`.
    fn at(path: PathBuf, file: File, end: u64) -> Self {
        Self {
            path,
            file,
            end,
            bad: false,
            fsync_failed: false,
            uncut: None,
        }
    }

    /// True if `path` is a pre-framing (legacy) WAL: it exists, is non-empty,
    /// and does NOT start with the framing magic. `LsmTree::open` uses this to
    /// decide whether to convert the WAL to framed (flush + recreate) after
    /// recovery, so no un-magic'd file ever receives framed appends.
    pub fn file_is_legacy(path: impl AsRef<Path>) -> Result<bool> {
        let path = path.as_ref();
        if !path.exists() {
            return Ok(false);
        }
        let mut f = File::open(path)?;
        let mut head = [0u8; 8];
        match f.read_exact(&mut head) {
            Ok(()) => {
                check_format(&head)?;
                Ok(&head != WAL_MAGIC)
            }
            // Fewer than 8 bytes: empty or a torn header — empty is not legacy,
            // and a sub-8-byte non-empty file can't be a valid magic, so treat a
            // non-empty short file as legacy (it predates framing).
            Err(_) => Ok(std::fs::metadata(path)?.len() > 0),
        }
    }

    /// Append a whole transaction's writes as ONE framed batch, as
    /// [`append_commits`](Self::append_commits) does for several.
    pub fn append_txn(
        &mut self,
        writes: &[(Bytes, Option<Bytes>)],
        commit_version: u64,
    ) -> Result<()> {
        self.append_commits([LoggedCommit { version: commit_version, writes, ranges: &[] }])
    }

    /// Append commits, in version order, each as ONE framed batch: a
    /// `RangeDelete` record per range, a `Put` or `Delete` per write, all
    /// stamped with the commit's version, and a `Commit` FOOTER record. One
    /// `write_all` for all of them.
    ///
    /// Replay applies a batch all-or-nothing (see [`Wal::replay`]): the footer
    /// is written LAST, so a crash mid-`write_all` necessarily loses (or tears)
    /// the footer, and replay then discards the whole unterminated batch instead
    /// of resurrecting a partial transaction (primary row without its
    /// secondary-index/cover rows, etc.). The batches before it, whole already,
    /// are applied.
    ///
    /// On an error any part of the bytes may be in the file. The WAL is then
    /// bad, and refuses appends, until it is repaired (see [`repair`]).
    pub(crate) fn append_commits<'a>(
        &mut self,
        commits: impl IntoIterator<Item = LoggedCommit<'a>, IntoIter: Clone>,
    ) -> Result<()> {
        self.refuse_if_bad()?;
        let commits = commits.into_iter();
        let mut buf = Vec::with_capacity(commits.clone().map(|c| c.encoded_len()).sum());
        for commit in commits {
            commit.encode_into(&mut buf);
        }
        if buf.is_empty() {
            return Ok(());
        }

        // CRASH BOUNDARY: nothing of the batches has left this process, so a
        // crash here loses every one of them.
        crash_inject::hit(Site::WalBeforeWrite);
        if crash_inject::fires_next(Site::WalMidWrite) {
            self.file.write_all(&buf[..buf.len() / 2])?;
        }
        // CRASH BOUNDARY: a torn write (the half above is there only for this).
        crash_inject::hit(Site::WalMidWrite);
        if let Err(e) = faults::write_all(&mut self.file, &self.path, Step::Append, &buf) {
            // The tree always calls `cut_back` next, which marks the WAL bad
            // too; this keeps any other caller, and one that skips the cut
            // (it may not own the directory any more), from appending behind
            // the failed bytes.
            self.bad = true;
            return Err(e.into());
        }
        self.end += buf.len() as u64;
        Ok(())
    }

    /// Make every batch appended so far durable.
    ///
    /// If this fails, do not call it again hoping for better: the kernel may
    /// have dropped what it could not write, and the next fsync would succeed
    /// without it. The WAL is bad from then on, and further calls are refused,
    /// until the tree has replaced it (see [`repair`]).
    pub fn sync(&mut self) -> Result<()> {
        self.refuse_if_bad()?;
        // CRASH BOUNDARY: bytes in the OS page cache but not fsync'd —
        // survive an in-process kill, lost only on a real power loss.
        crash_inject::hit(Site::WalAfterFlushBeforeFsync);
        if let Err(e) = faults::sync(&self.file, &self.path, Step::Sync) {
            self.bad = true;
            self.fsync_failed = true;
            return Err(e.into());
        }
        // CRASH BOUNDARY: the txn's WAL records are fully durable on the platter.
        crash_inject::hit(Site::WalAfterFsync);
        Ok(())
    }

    /// Make everything appended so far durable, for a flush about to publish
    /// SSTs holding the same rows: with `sync_on_commit` off, a power failure
    /// could otherwise keep such an SST but only an older part of the WAL,
    /// whose rows would replay into a source newer than the SST. (No crash
    /// points of its own: to a crash of the process this changes nothing.)
    ///
    /// A bad WAL, or one whose fsync fails here, cannot be made durable by any
    /// later call (see [`sync`](Self::sync)): the flush goes on regardless,
    /// since replacing the WAL is the only repair, and the failure is kept in
    /// the WAL's state, not returned.
    pub(crate) fn sync_before_flush(&mut self) {
        if self.bad {
            return;
        }
        if let Err(e) = faults::sync(&self.file, &self.path, Step::Sync) {
            self.bad = true;
            self.fsync_failed = true;
            eprintln!("rhypedb: a WAL fsync before a flush failed, so the flush replaces the WAL: {e}");
        }
    }

    /// Replay all committed records from the WAL file. Used for crash recovery.
    ///
    /// Transactions are framed: `append_txn` writes N data records then a
    /// `Commit` footer. Replay buffers data records into a `pending` batch and
    /// commits them when their footer is decoded.
    ///
    /// Whether a trailing un-footered `pending` batch is APPLIED or DISCARDED is
    /// decided by the file's framing magic, NOT by whether a footer was seen:
    ///   * Framed file (starts with [`WAL_MAGIC`]): a trailing un-footered batch
    ///     is a torn (crash-mid-write) transaction — DISCARD it whole, so a
    ///     partial transaction is never resurrected. This holds even for the
    ///     FIRST/only transaction in the file (e.g. the first commit after a
    ///     flush re-created the WAL), which a "have I seen a footer?" heuristic
    ///     would mishandle.
    ///   * Legacy file (no magic, pre-framing): records were committed per-record,
    ///     so the valid prefix is applied (old semantics). `LsmTree::open`
    ///     converts such a file to framed after recovery, so framed appends are
    ///     never mixed into an un-magic'd file.
    pub fn replay(path: impl AsRef<Path>) -> Result<Vec<WalRecord>> {
        Ok(Self::replay_with_valid_len(path)?.0)
    }

    /// Like [`Wal::replay`], but also returns the byte length of the VALID prefix
    /// of the file — the offset just past the last fully-footered batch (or, for
    /// a legacy file, past the last applied per-record prefix; `0` for a missing
    /// file). [`crate::lsm::LsmTree::open`] truncates the WAL to this length so a
    /// torn (un-footered) trailing batch is removed from the FILE, not merely
    /// skipped in memory. Otherwise the next post-recovery append lands AFTER the
    /// orphaned records and a later replay folds them into that transaction's
    /// footer-count check, silently dropping a committed transaction (and
    /// resurrecting the stale prior value).
    pub fn replay_with_valid_len(path: impl AsRef<Path>) -> Result<(Vec<WalRecord>, u64)> {
        let path = path.as_ref();
        if !path.exists() {
            return Ok((Vec::new(), 0));
        }

        let file = File::open(path)?;
        let mut reader = BufReader::new(file);
        let mut data = Vec::new();
        reader.read_to_end(&mut data)?;

        check_format(&data)?;
        // Detect framing from the magic header; skip it before decoding records.
        let framed = data.len() >= WAL_MAGIC.len() && &data[..WAL_MAGIC.len()] == WAL_MAGIC;
        let mut offset = if framed { WAL_MAGIC.len() } else { 0 };
        // Bytes proven to belong to fully-recovered records. For a framed file
        // this starts just after the magic, so an all-torn file (no good footer)
        // truncates back to a header-only WAL.
        let mut valid_len = offset;

        let mut records = Vec::new();
        let mut pending: Vec<WalRecord> = Vec::new();

        while offset < data.len() {
            match WalRecord::decode(&data[offset..]) {
                Ok((record, size)) => {
                    offset += size;
                    if record.record_type == RecordType::Commit {
                        // Footer terminates the current batch. The footer value
                        // carries the data-record count; a mismatch means the
                        // batch is corrupt → drop it and stop (defense in depth).
                        let count = if record.value.len() == 8 {
                            u64::from_be_bytes(record.value[..8].try_into().unwrap()) as usize
                        } else {
                            usize::MAX
                        };
                        if count != pending.len() {
                            pending.clear();
                            break;
                        }
                        records.append(&mut pending);
                        // Everything up to and including this footer is durable.
                        valid_len = offset;
                    } else {
                        pending.push(record);
                    }
                }
                Err(Error::WalCorrupted(_)) => {
                    // Truncated/corrupted tail — stop. Expected after a crash
                    // mid-write. The unterminated `pending` batch is handled below.
                    break;
                }
                Err(e) => return Err(e),
            }
        }

        if !pending.is_empty() && !framed {
            // Legacy file only: apply the valid per-record prefix, which extends
            // the valid length to the last decoded record. In a framed file an
            // unterminated trailing batch is a torn txn — discarded.
            records.append(&mut pending);
            valid_len = offset;
        }

        Ok((records, valid_len as u64))
    }

    /// Truncate the WAL file to `len` bytes and fsync. Used by recovery to drop a
    /// torn (un-footered) trailing batch (see [`Wal::replay_with_valid_len`]) so
    /// subsequent appends stay correctly framed; the fsync makes the cleanup
    /// durable against a re-crash.
    pub fn truncate_to(path: impl AsRef<Path>, len: u64) -> Result<()> {
        let file = OpenOptions::new().write(true).open(path)?;
        file.set_len(len)?;
        file.sync_all()?;
        Ok(())
    }

    /// Create a fresh empty WAL, truncating any existing file in place. Writes
    /// the framing magic header so the new file is self-describing as framed.
    /// A flush does not use this: it replaces the WAL through [`FreshWal`],
    /// which cannot leave a truncated, headerless WAL behind when a write
    /// fails part-way.
    pub fn create_fresh(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        let mut file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&path)?;
        file.write_all(WAL_MAGIC)?;
        Ok(Self::at(path, file, WAL_MAGIC.len() as u64))
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

#[cfg(test)]
mod tests;
