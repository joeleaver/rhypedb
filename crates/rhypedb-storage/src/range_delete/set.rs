//! [`TombstoneSet`]: the range tombstones of one source, indexed by key.

use bytes::Bytes;

use super::RangeTombstone;

/// An immutable set of range tombstones that finds the newest one holding a key
/// in `O(log² n)`, with `O(n log n)` memory however the ranges overlap.
///
/// The sorted bounds cut the key space into elementary intervals, inside each of
/// which the same tombstones apply. A segment tree over the intervals stores
/// each tombstone at the `O(log n)` nodes that make up its range; the ones
/// holding a key are those on the path from its interval's leaf to the root.
#[derive(Debug)]
pub(crate) struct TombstoneSet {
    /// By version, ascending.
    tombstones: Box<[RangeTombstone]>,
    /// Every `from` and `to`, sorted, each once.
    bounds: Box<[Bytes]>,
    /// The tree's node `i` holds `node_items[node_starts[i]..node_starts[i + 1]]`:
    /// indexes into `tombstones`, ascending, hence by version. Node 1 is the
    /// root, node `i`'s children are `2i` and `2i + 1`, and interval `j`'s leaf
    /// is `leaves + j`.
    node_starts: Box<[u32]>,
    node_items: Box<[u32]>,
}

/// What a set knows about one key: the elementary interval around it, and the
/// newest tombstone there.
pub(super) struct Stab<'a> {
    /// The interval's bounds; `None` is unbounded.
    pub(super) lo: Option<&'a Bytes>,
    pub(super) hi: Option<&'a Bytes>,
    pub(super) newest: Option<&'a RangeTombstone>,
}

impl TombstoneSet {
    /// Index `tombstones` (any order; empty or inverted ranges must not occur).
    pub(crate) fn new(mut tombstones: Vec<RangeTombstone>) -> Self {
        debug_assert!(tombstones.iter().all(|t| t.from < t.to));
        tombstones.sort_by_key(|t| t.version);
        let mut bounds: Vec<Bytes> = tombstones
            .iter()
            .flat_map(|t| [t.from.clone(), t.to.clone()])
            .collect();
        bounds.sort_unstable();
        bounds.dedup();

        let leaves = bounds.len().saturating_sub(1);
        // Visit the nodes that make up `t`'s range of intervals.
        let for_nodes = |t: &RangeTombstone, f: &mut dyn FnMut(usize)| {
            let index = |b: &Bytes| bounds.binary_search(b).expect("every bound is listed");
            let (mut l, mut r) = (index(&t.from) + leaves, index(&t.to) + leaves);
            while l < r {
                if l & 1 == 1 {
                    f(l);
                    l += 1;
                }
                if r & 1 == 1 {
                    r -= 1;
                    f(r);
                }
                l >>= 1;
                r >>= 1;
            }
        };
        let mut node_starts = vec![0u32; 2 * leaves + 1];
        for t in &tombstones {
            for_nodes(t, &mut |node| node_starts[node + 1] += 1);
        }
        for i in 1..node_starts.len() {
            node_starts[i] += node_starts[i - 1];
        }
        let mut next = node_starts.clone();
        let mut node_items = vec![0u32; *node_starts.last().expect("never empty") as usize];
        for (i, t) in tombstones.iter().enumerate() {
            for_nodes(t, &mut |node| {
                node_items[next[node] as usize] = i as u32;
                next[node] += 1;
            });
        }
        Self {
            tombstones: tombstones.into_boxed_slice(),
            bounds: bounds.into_boxed_slice(),
            node_starts: node_starts.into_boxed_slice(),
            node_items: node_items.into_boxed_slice(),
        }
    }

    /// Every tombstone, by version, ascending.
    pub(crate) fn tombstones(&self) -> &[RangeTombstone] {
        &self.tombstones
    }

    pub(super) fn bounds(&self) -> &[Bytes] {
        &self.bounds
    }

    /// The elementary interval holding `key`, and the newest tombstone at or
    /// below `snapshot` that covers it.
    pub(super) fn stab(&self, key: &[u8], snapshot: u64) -> Stab<'_> {
        let above = self.bounds.partition_point(|b| b.as_ref() <= key);
        let mut stab = Stab {
            lo: above.checked_sub(1).map(|i| &self.bounds[i]),
            hi: self.bounds.get(above),
            newest: None,
        };
        if stab.lo.is_none() || stab.hi.is_none() {
            return stab;
        }
        let leaves = self.bounds.len() - 1;
        let mut newest: Option<u32> = None;
        let mut node = leaves + above - 1;
        while node >= 1 {
            let items = &self.node_items
                [self.node_starts[node] as usize..self.node_starts[node + 1] as usize];
            let visible =
                items.partition_point(|&i| self.tombstones[i as usize].version <= snapshot);
            if let Some(&i) = visible.checked_sub(1).map(|v| &items[v]) {
                // A higher index is an equal or higher version.
                newest = newest.max(Some(i));
            }
            node >>= 1;
        }
        stab.newest = newest.map(|i| &self.tombstones[i as usize]);
        stab
    }
}
