//! Merging per-source scan runs into one newest-wins result.

use bytes::Bytes;

/// One source's prefix-scan output: `(user_key, value)`, `None` = tombstone.
pub(super) type Run = Vec<(Bytes, Option<Bytes>)>;

/// Merge per-source sorted runs into one live, key-ordered result. `layers`
/// is ordered OLDEST source first; each run holds at most one entry per key
/// (each source's own newest visible version), in the source's scan order. For a key in
/// several runs the newest source wins, and a winning tombstone (`None`) drops
/// the key.
///
/// A k-way heap merge: `O(total · log k)` comparisons, one output Vec sized
/// up front, no per-entry node allocation (the `BTreeMap` it replaced paid an
/// insert-and-rebalance per entry, the top of the profile for a 55k-link
/// scan, GH #52). A single non-empty run is returned as is.
pub(super) fn merge_layers_newest_wins(mut layers: Vec<Run>) -> Vec<(Bytes, Bytes)> {
    use std::cmp::Ordering;
    use std::collections::BinaryHeap;

    layers.retain(|l| !l.is_empty());
    // A source emits in INTERNAL-key order (`user_key ‖ inverted version`),
    // which is user-key order except around prefix-related keys (`a` sorts
    // after `a1` once the version bytes follow it). Re-sort such a run; the
    // check is one linear pass and almost always passes.
    for layer in &mut layers {
        if !layer.is_sorted_by(|a, b| a.0 < b.0) {
            layer.sort_by(|a, b| a.0.cmp(&b.0));
        }
    }
    if layers.len() <= 1 {
        return layers
            .pop()
            .unwrap_or_default()
            .into_iter()
            .filter_map(|(k, v)| v.map(|v| (k, v)))
            .collect();
    }

    // Heap order: smallest key first; for equal keys the NEWEST source
    // (highest rank) first, so it is the one emitted.
    struct Head {
        key: Bytes,
        value: Option<Bytes>,
        rank: usize,
    }
    impl PartialEq for Head {
        fn eq(&self, other: &Self) -> bool {
            self.cmp(other) == Ordering::Equal
        }
    }
    impl Eq for Head {}
    impl PartialOrd for Head {
        fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
            Some(self.cmp(other))
        }
    }
    impl Ord for Head {
        fn cmp(&self, other: &Self) -> Ordering {
            // BinaryHeap is a max-heap: invert the key order, keep rank order.
            other.key.cmp(&self.key).then(self.rank.cmp(&other.rank))
        }
    }

    let total: usize = layers.iter().map(Vec::len).sum();
    let mut runs: Vec<std::vec::IntoIter<(Bytes, Option<Bytes>)>> =
        layers.into_iter().map(Vec::into_iter).collect();
    let mut heap = BinaryHeap::with_capacity(runs.len());
    for (rank, run) in runs.iter_mut().enumerate() {
        if let Some((key, value)) = run.next() {
            heap.push(Head { key, value, rank });
        }
    }

    let mut out: Vec<(Bytes, Bytes)> = Vec::with_capacity(total);
    // The last key decided: the last output entry's, or a winning tombstone's
    // (kept aside so no key handle is cloned per entry).
    let mut tombstone: Option<Bytes> = None;
    let mut emit = |key: Bytes, value: Option<Bytes>| {
        let decided = match &tombstone {
            Some(t) => t.as_ref(),
            None => out.last().map_or(&[][..], |(k, _)| k.as_ref()),
        };
        // An older source's copy of a key already decided by a newer one.
        if (tombstone.is_some() || !out.is_empty()) && decided == key.as_ref() {
            return;
        }
        match value {
            Some(v) => {
                tombstone = None;
                out.push((key, v));
            }
            None => tombstone = Some(key),
        }
    };
    while let Some(Head { key, value, rank }) = heap.pop() {
        emit(key, value);
        // Keep draining this run while it still holds the smallest key: runs
        // that barely interleave (SSTs flushed over a growing id range) cost
        // one comparison per entry instead of a heap push and pop.
        for (k, v) in runs[rank].by_ref() {
            let next = Head {
                key: k,
                value: v,
                rank,
            };
            if heap.peek().is_some_and(|top| *top > next) {
                heap.push(next);
                break;
            }
            emit(next.key, next.value);
        }
    }
    out
}
