//! [`RangeUnion`]: the keys a transaction's range deletes hold.

use std::collections::BTreeMap;
use std::ops::Bound;

use bytes::Bytes;

/// A union of `[from, to)` ranges, kept as disjoint ranges that don't touch.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct RangeUnion {
    /// `from` → `to`.
    ranges: BTreeMap<Bytes, Bytes>,
}

impl RangeUnion {
    pub(crate) fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }

    /// Add `[from, to)`, joining it with every range it overlaps or touches.
    pub(crate) fn insert(&mut self, mut from: Bytes, mut to: Bytes) {
        if from >= to {
            return;
        }
        // Walk down from the last range that starts at or before `to`.
        while let Some((f, t)) = self
            .ranges
            .range::<[u8], _>((Bound::Unbounded, Bound::Included(to.as_ref())))
            .next_back()
        {
            if *t < from {
                break;
            }
            let (f, t) = (f.clone(), t.clone());
            self.ranges.remove(&f);
            from = from.min(f);
            to = to.max(t);
        }
        self.ranges.insert(from, to);
    }

    /// The range holding `key`.
    pub(crate) fn find(&self, key: &[u8]) -> Option<(&Bytes, &Bytes)> {
        self.ranges
            .range::<[u8], _>((Bound::Unbounded, Bound::Included(key)))
            .next_back()
            .filter(|(_, to)| key < to.as_ref())
    }

    pub(crate) fn contains(&self, key: &[u8]) -> bool {
        self.find(key).is_some()
    }

    pub(crate) fn contains_prefix(&self, prefix: &[u8]) -> bool {
        // Disjoint ranges that don't touch: only one can hold all of it.
        match (self.find(prefix), super::prefix_end(prefix)) {
            (Some((_, to)), Some(end)) => end.as_slice() <= to.as_ref(),
            _ => false,
        }
    }

    pub(crate) fn overlaps(&self, other: &RangeUnion) -> bool {
        let (few, many) = if self.ranges.len() <= other.ranges.len() {
            (self, other)
        } else {
            (other, self)
        };
        few.iter().any(|(from, to)| {
            // The last range starting below `to` reaches furthest.
            many.ranges
                .range::<[u8], _>((Bound::Unbounded, Bound::Excluded(to.as_ref())))
                .next_back()
                .is_some_and(|(_, t)| t > from)
        })
    }

    /// The ranges, ascending.
    pub(crate) fn iter(&self) -> impl Iterator<Item = (&Bytes, &Bytes)> {
        self.ranges.iter()
    }

    /// Heap bytes of the bounds, plus a fixed cost per range.
    pub(crate) fn heap_bytes(&self) -> usize {
        self.iter().map(|(f, t)| f.len() + t.len() + 2 * std::mem::size_of::<Bytes>()).sum()
    }
}
