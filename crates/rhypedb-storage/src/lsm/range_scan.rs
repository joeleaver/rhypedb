//! Ordered range scans, ascending and descending, over every source of the
//! tree at once: see [`LsmCore::scan_range`].
//!
//! Each source (a transaction's finished statements, the memtables, the SSTs)
//! gets a cursor that yields, per user key, that source's newest visible entry.
//! A heap merges the cursors; [`RangeScan::resolve`] then decides each key.

use std::cmp::Ordering;
use std::collections::BinaryHeap;
use std::ops::Bound;
use std::sync::Arc;

use bytes::Bytes;

use crate::memtable::MemTable;
use crate::mvcc::Transaction;
use crate::mvcc::range::StatementWrites;
use crate::range::{KeyRange, guard};
use crate::range::visible::{VisibleCursor, VisibleEntry};
use crate::range::window::WindowCursor;
use crate::range_delete::{OwnedCoverCursor, RangeTombstone, RangeUnion};
use crate::snapshot::ReadSnapshot;
use crate::sst::SstRangeCursor;
use crate::{Error, Result};

use super::LsmCore;

pub use crate::range::ScanDirection;

/// The version a transaction's own statement writes are merged at: they have
/// none until commit, and are newer than anything its snapshot sees. So are its
/// range deletes, which never hide its own writes: those still buffered came
/// after them.
const UNCOMMITTED: u64 = u64::MAX;

/// How [`LsmCore::scan_range`] walks. The default is forward, with values.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RangeScanOptions {
    pub direction: ScanDirection,
    /// Yield an empty value with every key, and each key in a buffer of its
    /// own.
    ///
    /// This saves MEMORY for a caller that keeps the keys, not time. A row of
    /// an ordinary scan shares the buffer it was read from: from a compressed
    /// SST, a kept key holds its whole decompressed block, values included.
    /// With `keys_only` a kept key holds its own bytes only. The scan still
    /// reads the same blocks (a block stores keys and values together, and is
    /// decompressed whole), so it runs at about the same speed.
    pub keys_only: bool,
}

impl LsmCore {
    /// Scan the user keys between `lower` and `upper`, in ascending or
    /// descending order, as `txn` sees them: its snapshot, with the writes of
    /// its finished statements on top (see [`Transaction::end_statement`]).
    /// Yields each live key once, with its value.
    ///
    /// # Cost
    ///
    /// The scan streams. It seeks each source to the starting bound and reads
    /// on only as rows are asked for, so "the newest row of a huge range" costs
    /// a seek per source. It keeps at most a block or two per SST and a small
    /// window of entries per memtable, however long the range is and however
    /// many versions a key has. Dropping it early costs nothing. Deleted keys
    /// and superseded versions that compaction has not removed yet are read and
    /// passed over, so a long run of them takes time, though no memory. A range
    /// deleted with [`delete_range`](Self::delete_range) is skipped with a seek
    /// in every source that holds nothing newer than the deletion.
    ///
    /// # What an open scan holds
    ///
    /// The scan owns everything it needs: it stays valid, and keeps showing the
    /// same state, after `txn` commits, aborts or is dropped, and across
    /// flushes and compactions. Statements that `txn` finishes after this call
    /// do not show in it. In return, while it is open it holds:
    /// - a share in the transaction's hold on its snapshot: compaction keeps every
    ///   version that snapshot or a newer one sees, so files shrink less;
    /// - the memtables it still reads from, so their memory is not freed when
    ///   they are flushed;
    /// - the SSTs it still reads from: a file that a compaction has replaced
    ///   keeps its disk space until the scan lets go of it;
    /// - the commit conflict log since its snapshot, as an open transaction
    ///   does, up to that log's size limits, and the keys of those commits if
    ///   the process has used [`delete_range`](Self::delete_range).
    ///
    /// And if `txn` finishes another statement while the scan is open, its
    /// finished writes are copied once, so ending a statement per row scanned
    /// costs time quadratic in the number of writes.
    ///
    /// Each source is released when the scan has read it to the end of the
    /// range, and all of it when the scan ends, fails or is dropped. Don't park
    /// an open scan; drop it and start another from the last key. A row's
    /// `Bytes` also share the buffer they were read from (a memtable entry, a
    /// decompressed block, the mapped SST file): copy what you keep for long.
    ///
    /// # Bounds and the prefix-free rule
    ///
    /// The bounds may be any bytes; they need not be stored keys. An empty or
    /// inverted range yields nothing. To resume after a key, pass it as
    /// `Bound::Excluded`.
    ///
    /// The STORED keys must be prefix-free: no stored key a strict prefix of
    /// another, as with fixed-length keys or terminated variable parts. Versions
    /// are stored as a key suffix, so a key that prefixes another sorts after it
    /// on disk, and a streaming scan would return the two out of order, or MISS
    /// ROWS. One of the pair being outside the range does not help: with `a`,
    /// `a1` and `a2` stored, walking back over `a1..a3` meets `a` first and ends
    /// there, with nothing. Deleted keys count until compaction removes them.
    /// So don't store `m:1` beside `m:1:…`.
    ///
    /// Release builds do not check this. In debug builds, a scan read to its end
    /// panics if such a pair would make it return wrong rows, or if it has both
    /// keys in its range and its snapshot sees both (deleted or not). It does not
    /// notice:
    /// - a pair that does this scan no harm, with a key outside the range or not
    ///   seen by the snapshot. The same pair can harm another scan, or this one
    ///   once the two keys have been flushed or compacted into one file;
    /// - what it had not come to yet when it was dropped. That includes a walk in
    ///   pages: each page is a scan of its own, and a key that sorts behind its
    ///   extensions can fall between two pages;
    /// - a pair in a damaged SST block that only the check would have read.
    ///
    /// # Errors
    ///
    /// [`Error::TransactionAborted`] if `txn` has already committed or aborted:
    /// its snapshot is no longer protected from compaction. While iterating, an
    /// SST block that can't be decoded, is out of order or doesn't match the
    /// file's index yields an `Err` in place of the rows it would have decided,
    /// and the scan ends there; it never ends early without one. SST files have
    /// no checksums, though: damage that leaves a block well formed and in order,
    /// such as a changed byte in a value, goes unnoticed, as it does in every
    /// other read. (If it makes a key a prefix of another, a debug build panics
    /// as for a pair stored that way.)
    pub fn scan_range(
        &self,
        txn: &Transaction,
        lower: Bound<&[u8]>,
        upper: Bound<&[u8]>,
        opts: RangeScanOptions,
    ) -> Result<RangeScan> {
        // Taken before the sources, so nothing the snapshot sees can be compacted
        // away in between. Sharing the transaction's hold leaves no moment at which
        // the snapshot is held by neither.
        let hold = Arc::clone(txn.live_snapshot().ok_or(Error::TransactionAborted)?);
        let range = KeyRange::new(lower, upper);
        let mut sources = Vec::new();
        let mut cover = None;
        if !range.is_empty() {
            let snapshot = hold.version();
            let view = self.read_view();
            cover = view.read_cover(snapshot).map(OwnedCoverCursor::new);
            // Oldest source first: a source's place is its age.
            sources.extend(view.ssts.iter().map(|sst| {
                let entries = SstRangeCursor::new(Arc::clone(sst));
                let newest = sst.max_entry_version();
                let range = range.clone();
                Source::Sst(VisibleCursor::new(entries, snapshot, newest, range, opts.direction))
            }));
            sources.extend(view.immutables.iter().chain([&view.active]).map(|memtable| {
                let entries = WindowCursor::new(Arc::clone(memtable));
                // As of now: what is committed later, the snapshot doesn't see.
                let newest = memtable.max_entry_version();
                let range = range.clone();
                let direction = opts.direction;
                Source::MemTable(VisibleCursor::new(entries, snapshot, newest, range, direction))
            }));
            sources.extend(txn.statement_writes().map(|writes| Source::Statements {
                writes: WindowCursor::new(writes),
                started: false,
            }));
        }
        Ok(RangeScan {
            range,
            opts,
            heads: BinaryHeap::with_capacity(sources.len()),
            to_advance: (0..sources.len()).collect(),
            sources: sources.into_iter().map(Some).collect(),
            cover,
            deleted: txn.finished_ranges().cloned(),
            hidden_by: None,
            last_key: None,
            hold: Some(hold),
        })
    }
}

/// One source of a [`RangeScan`].
enum Source {
    Sst(VisibleCursor<SstRangeCursor>),
    MemTable(VisibleCursor<WindowCursor<Arc<MemTable>>>),
    /// The transaction's finished statements: one entry per USER key, so the
    /// bounds apply to it directly.
    Statements {
        writes: WindowCursor<Arc<StatementWrites>>,
        started: bool,
    },
}

impl Source {
    fn next(&mut self, range: &KeyRange, direction: ScanDirection) -> Result<Option<VisibleEntry>> {
        let (writes, started) = match self {
            Source::Sst(cursor) => return cursor.next(),
            Source::MemTable(cursor) => return cursor.next(),
            Source::Statements { writes, started } => (writes, started),
        };
        let next = if std::mem::replace(started, true) {
            writes.step_window()
        } else {
            let from = match direction {
                ScanDirection::Forward => &range.lower,
                ScanDirection::Reverse => &range.upper,
            };
            writes.seek_window(from.as_ref().map(|b| b.as_ref()), direction)
        };
        Ok(next
            .filter(|(key, _)| !range.is_below(key) && !range.is_above(key))
            .map(|(key, value)| VisibleEntry { key, version: UNCOMMITTED, value }))
    }
}

impl Source {
    /// The key this source returned last is decided: see [`VisibleCursor::pass`].
    fn pass(&mut self, hidden_by: Option<&RangeTombstone>) {
        match self {
            Source::Sst(cursor) => cursor.pass(hidden_by),
            Source::MemTable(cursor) => cursor.pass(hidden_by),
            // Nothing hides the transaction's own writes.
            Source::Statements { .. } => {}
        }
    }
}

/// A source's current entry, waiting in the heap.
struct Head {
    entry: VisibleEntry,
    /// The source's place in `RangeScan::sources`: higher is newer.
    source: usize,
    direction: ScanDirection,
}

impl Ord for Head {
    /// The greatest head is the next to decide a key: first in scan order, then
    /// the newest version, then (two copies of one write) the newer source.
    fn cmp(&self, other: &Self) -> Ordering {
        let by_key = self.entry.key.cmp(&other.entry.key);
        let by_key = match self.direction {
            ScanDirection::Forward => by_key.reverse(),
            ScanDirection::Reverse => by_key,
        };
        by_key
            .then(self.entry.version.cmp(&other.entry.version))
            .then(self.source.cmp(&other.source))
    }
}

impl PartialOrd for Head {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Head {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for Head {}

/// An open range scan: an iterator over `(user_key, value)`, returned by
/// [`LsmCore::scan_range`], which documents what it holds while open. It is
/// owned (`'static`) and `Send`.
///
/// After yielding an `Err`, or the end, it yields `None` for good.
pub struct RangeScan {
    range: KeyRange,
    opts: RangeScanOptions,
    /// Oldest first; `None` once read to the end of the range.
    sources: Vec<Option<Source>>,
    /// The current entry of every source not in `to_advance`.
    heads: BinaryHeap<Head>,
    /// Sources whose entry has been used (or that have not started). They move
    /// on only when the next row is asked for, so a caller that stops never
    /// pays for a row it did not want.
    to_advance: Vec<usize>,
    /// The range tombstones the snapshot sees; `None` when there are none.
    cover: Option<OwnedCoverCursor>,
    /// The ranges the transaction's finished statements deleted.
    deleted: Option<Arc<RangeUnion>>,
    /// What hides the last key decided, for the sources in `to_advance`.
    hidden_by: Option<RangeTombstone>,
    /// The last key decided, for the prefix-free guard in debug builds.
    last_key: Option<Bytes>,
    /// Keeps the snapshot's versions from being compacted away. `None` once
    /// the scan has ended.
    hold: Option<Arc<ReadSnapshot>>,
}

impl RangeScan {
    /// Whether any range delete could hide a row of this scan. Without one, as
    /// in most stores, a row costs no more than this test.
    fn has_range_deletes(&self) -> bool {
        self.cover.is_some() || self.deleted.is_some()
    }

    /// The newest entry of the next user key, across all sources.
    fn next_key(&mut self) -> Result<Option<VisibleEntry>> {
        let deletes = self.has_range_deletes();
        let hidden_by = if deletes { self.hidden_by.take() } else { None };
        while let Some(i) = self.to_advance.pop() {
            let Some(source) = &mut self.sources[i] else {
                continue;
            };
            if deletes {
                source.pass(hidden_by.as_ref());
            }
            match source.next(&self.range, self.opts.direction)? {
                Some(entry) => self.heads.push(Head {
                    entry,
                    source: i,
                    direction: self.opts.direction,
                }),
                None => self.sources[i] = None,
            }
        }
        let Some(Head { entry, source, .. }) = self.heads.pop() else {
            return Ok(None);
        };
        self.to_advance.push(source);
        // The other sources' entries for the key are superseded by this one.
        while let Some(head) = self.heads.peek()
            && head.entry.key == entry.key
        {
            self.to_advance.push(head.source);
            self.heads.pop();
        }
        if cfg!(debug_assertions) {
            guard::assert_prefix_free_step(self.last_key.as_deref(), &entry.key);
            self.last_key = Some(entry.key.clone());
        }
        Ok(Some(entry))
    }

    /// Decide one key, given its newest visible entry across all sources: the
    /// row to yield, or `None` if the key is deleted. The one place a key's fate
    /// is settled.
    fn resolve(&mut self, entry: VisibleEntry) -> Option<(Bytes, Bytes)> {
        let VisibleEntry { key, version, value } = entry;
        if self.has_range_deletes() {
            self.hidden_by = self.hiding(&key, version);
            if self.hidden_by.is_some() {
                return None;
            }
        }
        let value = value?;
        Some(if self.opts.keys_only {
            (Bytes::copy_from_slice(&key), Bytes::new())
        } else {
            (key, value)
        })
    }

    /// The range delete that hides the entry of `key` at `version`, if one does:
    /// the transaction's own, or the newest the snapshot sees. Older entries of
    /// the key are then hidden too.
    fn hiding(&mut self, key: &[u8], version: u64) -> Option<RangeTombstone> {
        if version == UNCOMMITTED {
            return None;
        }
        if let Some((from, to)) = self.deleted.as_ref().and_then(|d| d.find(key)) {
            let (from, to) = (from.clone(), to.clone());
            return Some(RangeTombstone { from, to, version: UNCOMMITTED });
        }
        self.cover.as_mut()?.newest(key).filter(|t| version < t.version).cloned()
    }

    /// End the scan and let go of everything it holds.
    fn finish(&mut self) {
        self.sources = Vec::new();
        self.heads = BinaryHeap::new();
        self.to_advance = Vec::new();
        self.cover = None;
        self.deleted = None;
        self.hidden_by = None;
        self.last_key = None;
        self.hold = None;
    }
}

impl Iterator for RangeScan {
    type Item = Result<(Bytes, Bytes)>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            match self.next_key() {
                Ok(Some(entry)) => {
                    if let Some(row) = self.resolve(entry) {
                        return Some(Ok(row));
                    }
                }
                Ok(None) => {
                    self.finish();
                    return None;
                }
                Err(e) => {
                    self.finish();
                    return Some(Err(e));
                }
            }
        }
    }
}

impl std::iter::FusedIterator for RangeScan {}

impl std::fmt::Debug for RangeScan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RangeScan")
            .field("range", &self.range)
            .field("opts", &self.opts)
            .field("open_sources", &self.sources.iter().flatten().count())
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests;
