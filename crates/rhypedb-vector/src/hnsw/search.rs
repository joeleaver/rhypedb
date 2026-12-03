//! HNSW traversal: k-NN search, the greedy and beam layer searches it is
//! built from, and their neighbor-copy helper.

use std::collections::{BinaryHeap, HashSet};
use std::cmp::Reverse;
use std::sync::atomic::Ordering;

use super::{lockcheck, DistanceProvider, HnswIndex};

impl<D: DistanceProvider> HnswIndex<D> {
    /// Search for the k nearest neighbors of the query vector.
    pub fn search(&self, query: &[f32], k: usize, ef: usize) -> Vec<(u64, f32)> {
        lockcheck::assert_no_node_lock();
        let (ep, max_layer) = match *self.entry.read() {
            Some(st) => (st.node, st.max_layer),
            None => return Vec::new(),
        };

        let prepared = self.distance.prepare(query);
        let mut scratch: Vec<u32> = Vec::with_capacity(self.config.m_max0);

        let mut current_ep = ep;
        for layer in (1..=max_layer).rev() {
            current_ep = self.greedy_closest(&prepared, current_ep, layer, &mut scratch);
        }

        let search_ef = ef.max(k);
        let candidates = self.search_layer(&prepared, current_ep, search_ef, 0, &mut scratch);

        // Filter deletes (routing-only nodes) at the result stage, then take k.
        candidates
            .into_iter()
            .filter_map(|(dist, idx)| {
                let n = self.nodes.get(idx)?;
                if n.deleted.load(Ordering::Acquire) {
                    None
                } else {
                    Some((n.id, dist))
                }
            })
            .take(k)
            .collect()
    }

    /// Copy node `idx`'s layer-`layer` neighbor indices into `out` under a brief
    /// per-node read lock, then RELEASE — so distance computation against those
    /// neighbors happens lock-free (immutable `stored`) and never holds two node
    /// locks. `out` is cleared first. No-op if the node is absent (in-flight) or
    /// doesn't reach `layer`.
    #[inline]
    fn copy_neighbors(&self, idx: usize, layer: usize, out: &mut Vec<u32>) {
        out.clear();
        if let Some(node) = self.nodes.get(idx) {
            node.with_links_read(|l| {
                if layer < l.num_layers() {
                    out.extend_from_slice(l.neighbors(layer));
                }
            });
        }
    }

    pub(super) fn greedy_closest(
        &self,
        query: &D::Query,
        start: usize,
        layer: usize,
        scratch: &mut Vec<u32>,
    ) -> usize {
        let mut current = start;
        let mut current_dist = match self.nodes.get(current) {
            Some(n) => self.distance.distance(query, &n.stored),
            None => return current,
        };

        loop {
            self.copy_neighbors(current, layer, scratch);
            let mut changed = false;
            // Distances are computed AFTER the lock is released (immutable stored).
            for &nbr_u in scratch.iter() {
                let nbr = nbr_u as usize;
                let n = match self.nodes.get(nbr) {
                    Some(n) => n,
                    None => continue, // in-flight; skip
                };
                if !n.ready.load(Ordering::Acquire) {
                    continue; // mid-construction; not a safe routing target yet
                }
                let dist = self.distance.distance(query, &n.stored);
                if dist < current_dist {
                    current = nbr;
                    current_dist = dist;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        current
    }

    pub(super) fn search_layer(
        &self,
        query: &D::Query,
        entry_point: usize,
        ef: usize,
        layer: usize,
        scratch: &mut Vec<u32>,
    ) -> Vec<(f32, usize)> {
        let entry_dist = match self.nodes.get(entry_point) {
            Some(n) => self.distance.distance(query, &n.stored),
            None => return Vec::new(),
        };

        let mut visited = HashSet::new();
        visited.insert(entry_point);

        let mut candidates: BinaryHeap<Reverse<(OrderedFloat, usize)>> = BinaryHeap::new();
        candidates.push(Reverse((OrderedFloat(entry_dist), entry_point)));

        let mut results: BinaryHeap<(OrderedFloat, usize)> = BinaryHeap::new();
        results.push((OrderedFloat(entry_dist), entry_point));

        while let Some(Reverse((OrderedFloat(c_dist), c_idx))) = candidates.pop() {
            let worst_dist = results.peek().map(|(OrderedFloat(d), _)| *d).unwrap_or(f32::MAX);
            if c_dist > worst_dist && results.len() >= ef {
                break;
            }

            // Snapshot c_idx's neighbors under a brief read lock, then score them
            // lock-free.
            self.copy_neighbors(c_idx, layer, scratch);
            for &nbr_u in scratch.iter() {
                let nbr = nbr_u as usize;
                if !visited.insert(nbr) {
                    continue;
                }
                let n = match self.nodes.get(nbr) {
                    Some(n) => n,
                    None => continue, // in-flight; skip
                };
                if !n.ready.load(Ordering::Acquire) {
                    continue; // mid-construction; not a safe routing target yet
                }
                let dist = self.distance.distance(query, &n.stored);
                let worst_dist = results
                    .peek()
                    .map(|(OrderedFloat(d), _)| *d)
                    .unwrap_or(f32::MAX);
                if dist < worst_dist || results.len() < ef {
                    candidates.push(Reverse((OrderedFloat(dist), nbr)));
                    results.push((OrderedFloat(dist), nbr));
                    if results.len() > ef {
                        results.pop();
                    }
                }
            }
        }

        let mut result_vec: Vec<(f32, usize)> = results
            .into_iter()
            .map(|(OrderedFloat(d), idx)| (d, idx))
            .collect();
        result_vec.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        result_vec
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
struct OrderedFloat(f32);

impl Eq for OrderedFloat {}

impl PartialOrd for OrderedFloat {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for OrderedFloat {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0
            .partial_cmp(&other.0)
            .unwrap_or(std::cmp::Ordering::Equal)
    }
}
