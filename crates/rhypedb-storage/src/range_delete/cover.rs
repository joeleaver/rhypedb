//! What a read sees of the range tombstones: [`ReadCover`], the sets of every
//! source in its view; [`CoverCursor`], which makes asking about neighbouring
//! keys cheap; and [`ReadAt`], how the source walkers are told both.

use std::sync::Arc;

use bytes::Bytes;

use super::{RangeTombstone, TombstoneSet, prefix_end};

/// How many tombstones [`CoverCursor::hides_prefix`] follows before giving up.
const MAX_HOPS: usize = 64;

/// The range tombstones a read at one snapshot must honour, from every source
/// of its view.
#[derive(Debug)]
pub(crate) struct ReadCover {
    snapshot: u64,
    sets: Vec<Arc<TombstoneSet>>,
}

impl ReadCover {
    /// `None` when no set holds a tombstone `snapshot` can see.
    pub(crate) fn new(
        snapshot: u64,
        sets: impl IntoIterator<Item = Arc<TombstoneSet>>,
    ) -> Option<Self> {
        let sets: Vec<_> = sets
            .into_iter()
            .filter(|s| s.tombstones().first().is_some_and(|t| t.version <= snapshot))
            .collect();
        (!sets.is_empty()).then_some(Self { snapshot, sets })
    }

    pub(crate) fn cursor(&self) -> CoverCursor<'_> {
        CoverCursor { cover: Some(self), around: None, newest: None }
    }

    /// Whether a visible tombstone above version `above` reaches into
    /// `[first, last]`. Linear in the tombstones.
    pub(crate) fn reaches(&self, first: &[u8], last: &[u8], above: u64) -> bool {
        self.sets.iter().flat_map(|s| s.tombstones()).any(|t| {
            t.version <= self.snapshot
                && t.version > above
                && t.from.as_ref() <= last
                && t.to.as_ref() > first
        })
    }

    /// Every bound of every set, sorted, each once.
    pub(super) fn bounds(&self) -> Vec<&Bytes> {
        let mut bounds: Vec<&Bytes> = self.sets.iter().flat_map(|s| s.bounds()).collect();
        bounds.sort_unstable();
        bounds.dedup();
        bounds
    }
}

/// Asks a [`ReadCover`] about one key after another, remembering the answer up
/// to the nearest bounds around the last key: a scan inside one interval pays
/// two comparisons a row. Keys may come in any order.
#[derive(Debug, Clone)]
pub(crate) struct CoverCursor<'a> {
    cover: Option<&'a ReadCover>,
    /// The bounds `newest` holds between (`None` inside: unbounded).
    around: Option<(Option<&'a Bytes>, Option<&'a Bytes>)>,
    newest: Option<&'a RangeTombstone>,
}

impl<'a> CoverCursor<'a> {
    /// A cursor under which nothing is hidden.
    pub(crate) fn none() -> Self {
        ReadAt::from(0).cursor()
    }

    /// The newest tombstone holding `key`.
    pub(crate) fn newest(&mut self, key: &[u8]) -> Option<&'a RangeTombstone> {
        let cover = self.cover?;
        if let Some((lo, hi)) = self.around
            && lo.is_none_or(|lo| lo.as_ref() <= key)
            && hi.is_none_or(|hi| key < hi.as_ref())
        {
            return self.newest;
        }
        let (mut lo, mut hi): (Option<&Bytes>, Option<&Bytes>) = (None, None);
        self.newest = None;
        for set in &cover.sets {
            let stab = set.stab(key, cover.snapshot);
            lo = lo.max(stab.lo); // `None` is below every bound.
            hi = match (hi, stab.hi) {
                (Some(a), Some(b)) => Some(a.min(b)),
                (a, b) => a.or(b),
            };
            if let Some(t) = stab.newest
                && self.newest.is_none_or(|n| n.version < t.version)
            {
                self.newest = Some(t);
            }
        }
        self.around = Some((lo, hi));
        self.newest
    }

    /// The tombstone that hides the entry of `key` at `version`, if one does.
    #[inline]
    pub(crate) fn hiding(&mut self, key: &[u8], version: u64) -> Option<&'a RangeTombstone> {
        self.cover?;
        self.newest(key).filter(|t| version < t.version)
    }

    /// Whether every key that starts with `prefix` is hidden in a source whose
    /// entries all have versions at or below `max_entry_version`. May say no
    /// when a long chain of small tombstones would add up to a yes.
    pub(crate) fn hides_prefix(&mut self, prefix: &[u8], max_entry_version: u64) -> bool {
        if self.cover.is_none() {
            return false;
        }
        let Some(end) = prefix_end(prefix) else {
            return false;
        };
        let mut at: &[u8] = prefix;
        for _ in 0..MAX_HOPS {
            match self.hiding(at, max_entry_version) {
                // All of `[at, t.to)` is hidden by `t`.
                Some(t) => at = &t.to,
                None => return false,
            }
            if at >= end.as_slice() {
                return true;
            }
        }
        false
    }
}

/// Tells a scan when to seek past the rest of a range tombstone instead of
/// reading its rows one by one: from the second row in a row that it hides, so
/// that a tombstone over a single row costs no seek.
#[derive(Debug, Default)]
pub(crate) struct CoveredRun<'a> {
    previous: Option<&'a RangeTombstone>,
}

impl<'a> CoveredRun<'a> {
    /// Note that `hiding` hides the row just read, or that nothing does, in a
    /// source whose entries all have versions at or below `max_entry_version`.
    /// Returns the key to go on from when every row before it can be skipped.
    pub(crate) fn after(
        &mut self,
        hiding: Option<&'a RangeTombstone>,
        max_entry_version: u64,
    ) -> Option<&'a [u8]> {
        let previous = std::mem::replace(&mut self.previous, hiding)?;
        hiding
            .filter(|t| std::ptr::eq(previous, *t) && max_entry_version < t.version)
            .map(|t| t.to.as_ref())
    }
}

/// The snapshot a source is read at, with the range tombstones that apply. A
/// bare version converts into one with no tombstones, which reads the source's
/// own entries only.
#[derive(Debug, Clone, Copy)]
pub struct ReadAt<'a> {
    pub(crate) version: u64,
    cover: Option<&'a ReadCover>,
}

impl<'a> ReadAt<'a> {
    pub(crate) fn new(version: u64, cover: Option<&'a ReadCover>) -> Self {
        Self { version, cover }
    }

    pub(crate) fn cursor(&self) -> CoverCursor<'a> {
        CoverCursor { cover: self.cover, around: None, newest: None }
    }
}

impl From<u64> for ReadAt<'_> {
    fn from(version: u64) -> Self {
        Self { version, cover: None }
    }
}
