//! The parts of an ordered range scan that every source shares: the bounds,
//! the direction, and the cursor interface the memtables and SSTs implement.
//! The scan itself, and its public API, is [`crate::lsm::RangeScan`].
//!
//! # Two orders
//!
//! Bounds are USER keys, but a source is sorted by INTERNAL key, `user_key ‖
//! !version` compared as raw bytes. The two orders agree on the stored keys as
//! long as those are prefix-free (no stored key a strict prefix of another, see
//! [`crate::key::debug_assert_prefix_free`]), and then every key's versions are
//! adjacent, newest first. That must hold for EVERY stored key, also those
//! outside a scan's range: the walk ends at the first key past the range, which
//! proves nothing if a key inside it can sort further on.
//!
//! The orders do NOT agree between a stored key and a bound, because a bound may
//! extend a stored key: with `p` stored and the bound `b = p‖00`, `p` is below
//! `b`, yet `p‖!version` sorts after it.
//!
//! What still holds, for a bound `b` used as a raw seek target:
//! - every entry of a user key `>= b` is at or after `b`;
//! - an entry at or after `b` whose user key is below `b` belongs to a strict
//!   prefix of `b`. At most one such key is stored, and its entries come before
//!   those of every key above `b`. So it is always the FIRST thing found at
//!   the seek point, never hidden behind it.
//!
//! [`visible::VisibleCursor`] relies on exactly these two facts. In debug builds
//! [`guard`] panics if stored keys that are not prefix-free make a scan that is
//! read to its end return wrong rows.

use std::ops::Bound;

use bytes::Bytes;

use crate::memtable::MemValue;
use crate::{Error, Result};

pub(crate) mod guard;
pub(crate) mod visible;
pub(crate) mod window;

/// Which way a range scan walks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ScanDirection {
    /// Ascending user keys, from the lower bound.
    #[default]
    Forward,
    /// Descending user keys, from the upper bound.
    Reverse,
}

/// A range of user keys.
#[derive(Debug, Clone)]
pub(crate) struct KeyRange {
    pub(crate) lower: Bound<Bytes>,
    pub(crate) upper: Bound<Bytes>,
}

impl KeyRange {
    pub(crate) fn new(lower: Bound<&[u8]>, upper: Bound<&[u8]>) -> Self {
        Self {
            lower: lower.map(Bytes::copy_from_slice),
            upper: upper.map(Bytes::copy_from_slice),
        }
    }

    /// Whether no key at all can be in the range: inverted bounds, or equal
    /// ones that are not both inclusive.
    pub(crate) fn is_empty(&self) -> bool {
        match (&self.lower, &self.upper) {
            (Bound::Included(l), Bound::Included(u)) => l > u,
            (Bound::Included(l) | Bound::Excluded(l), Bound::Included(u) | Bound::Excluded(u)) => {
                l >= u
            }
            _ => false,
        }
    }

    /// Whether `user_key` is before the range.
    pub(crate) fn is_below(&self, user_key: &[u8]) -> bool {
        match &self.lower {
            Bound::Included(l) => user_key < l.as_ref(),
            Bound::Excluded(l) => user_key <= l.as_ref(),
            Bound::Unbounded => false,
        }
    }

    /// Whether `user_key` is after the range.
    pub(crate) fn is_above(&self, user_key: &[u8]) -> bool {
        match &self.upper {
            Bound::Included(u) => user_key > u.as_ref(),
            Bound::Excluded(u) => user_key >= u.as_ref(),
            Bound::Unbounded => false,
        }
    }
}

/// One stored entry as a source holds it: its key and value (`None` = a
/// tombstone). The key is an internal key for the tree's own sources and a
/// user key for a transaction's statement writes.
pub(crate) type RawEntry = (Bytes, MemValue);

/// A cursor over one source's entries in internal-key order, owning what it
/// reads from.
pub(crate) trait InternalCursor {
    /// Move to an end of the source's entries and return the entry there:
    /// walking [`Forward`](ScanDirection::Forward), the first entry inside the
    /// lower bound `from`; walking [`Reverse`](ScanDirection::Reverse), the
    /// last entry inside the upper bound `from`. `from` is an INTERNAL-key
    /// position.
    fn seek(&mut self, from: Bound<&[u8]>, direction: ScanDirection) -> Result<Option<RawEntry>>;

    /// The next entry in the direction of the last seek (`None` at the end, and
    /// from then on).
    fn step(&mut self) -> Result<Option<RawEntry>>;
}

/// Split an internal key into its user key and version.
pub(crate) fn split_internal(key: &Bytes) -> Result<(Bytes, u64)> {
    let user_key_len = internal_user_key(key)?.len();
    let version = u64::from_be_bytes(key[user_key_len..].try_into().expect("8 bytes"));
    Ok((key.slice(..user_key_len), !version))
}

/// The user key inside an internal key.
pub(crate) fn internal_user_key(key: &[u8]) -> Result<&[u8]> {
    match key.len().checked_sub(8) {
        Some(len) => Ok(&key[..len]),
        None => Err(Error::SstCorrupted(
            "entry key shorter than its version suffix".into(),
        )),
    }
}

/// Test-only count of what range scans read on this thread, so a test can
/// prove that a scan stopped early. Nothing at all outside `cfg(test)`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ReadCount {
    /// SST blocks decoded.
    pub(crate) blocks: usize,
    /// Entries copied out of memtables and statement writes.
    pub(crate) entries: usize,
}

#[cfg(test)]
thread_local! {
    static READ_COUNT: std::cell::Cell<ReadCount> = const {
        std::cell::Cell::new(ReadCount { blocks: 0, entries: 0 })
    };
}

#[inline(always)]
pub(crate) fn note_read(read: ReadCount) {
    #[cfg(test)]
    READ_COUNT.with(|c| {
        let so_far = c.get();
        c.set(ReadCount {
            blocks: so_far.blocks + read.blocks,
            entries: so_far.entries + read.entries,
        });
    });
    #[cfg(not(test))]
    let _ = read;
}

/// Run `f`, a debug-build check, without counting what it reads.
pub(crate) fn uncounted<T>(f: impl FnOnce() -> T) -> T {
    #[cfg(test)]
    let before = READ_COUNT.with(|c| c.get());
    let out = f();
    #[cfg(test)]
    READ_COUNT.with(|c| c.set(before));
    out
}

/// Run `f` and report what range scans read on this thread meanwhile.
#[cfg(test)]
pub(crate) fn count_reads<T>(f: impl FnOnce() -> T) -> (T, ReadCount) {
    READ_COUNT.with(|c| c.set(ReadCount::default()));
    let out = f();
    (out, READ_COUNT.with(|c| c.get()))
}
