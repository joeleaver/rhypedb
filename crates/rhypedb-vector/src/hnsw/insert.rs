//! HNSW construction: single and parallel insert, plus level sampling.

use std::sync::atomic::{AtomicBool, Ordering};

use parking_lot::RwLock;
use rand::Rng;

use super::{lockcheck, DistanceProvider, EntryState, HnswIndex, Node, NodeLinks};

impl<D: DistanceProvider> HnswIndex<D> {
    /// Insert a vector with the given ID. Safe to call concurrently from many
    /// threads (see [`Self::insert_parallel`]): the graph has no global lock — each
    /// node carries its own `links` lock, taken ONE AT A TIME, and the entry point
    /// is updated atomically under a single leaf lock. A node is only published as
    /// reachable (`ready`) after it is fully linked at all its layers.
    ///
    /// Re-inserting an existing ID (an "update", whether serial or a concurrent
    /// same-ID race) creates a new node and tombstones the prior one: the new
    /// vector wins (matching the LSM `v:` last-writer semantics) and search never
    /// returns a duplicate ID. The tombstoned node lingers as a routing-only graph
    /// member until the next rebuild reclaims it. Distinct IDs (the bulk-build case)
    /// never hit this path.
    pub fn insert(&self, id: u64, vector: &[f32]) {
        let level = self.random_level();
        let num_layers = level + 1;
        let m_max0 = self.config.m_max0;

        let stored = self.distance.store(vector);
        let node = Node {
            id,
            stored,
            links: RwLock::new(NodeLinks::new(num_layers, m_max0)),
            deleted: AtomicBool::new(false),
            ready: AtomicBool::new(false),
        };
        // Lock-free append; returns a stable, never-reused index.
        let node_idx = self.nodes.push(node);
        // u32 internal-index invariant (2^32 nodes ≈ 860 GB of codes — structural,
        // never a real limit, but assert to rule out a wrapped index).
        assert!(
            node_idx <= u32::MAX as usize,
            "HNSW index exceeds u32 node capacity ({node_idx} nodes)"
        );

        lockcheck::assert_no_node_lock();
        // Claim the id atomically (the RwLock serializes concurrent same-id inserts).
        // If it was already indexed (a re-insert/update, or a same-id race), tombstone
        // the prior node so search won't return a duplicate id — the new node wins.
        if let Some(prev) = self.id_to_idx.write().insert(id, node_idx)
            && let Some(old) = self.nodes.get(prev)
        {
            old.deleted.store(true, Ordering::Release);
        }

        // Atomic empty-init: if the index is still empty, become the entry point and
        // finish (the first node has no edges but is where every search starts). Two
        // concurrent inserts into an empty index can't both early-return: one wins
        // the `entry` write lock, the other observes it and links normally.
        lockcheck::assert_no_node_lock();
        let (ep, current_max_layer) = {
            let mut entry = self.entry.write();
            match *entry {
                None => {
                    self.own_node(node_idx).ready.store(true, Ordering::Release);
                    *entry = Some(EntryState {
                        node: node_idx,
                        max_layer: level,
                    });
                    return;
                }
                Some(st) => (st.node, st.max_layer),
            }
        };

        let prepared = self.distance.prepare(vector);
        let mut scratch: Vec<u32> = Vec::with_capacity(m_max0);

        // Phase 1: greedy descent from the top down to the node's insertion level.
        let mut current_ep = ep;
        for layer in (num_layers..=current_max_layer).rev() {
            current_ep = self.greedy_closest(&prepared, current_ep, layer, &mut scratch);
        }

        // Reusable projected-query buffer for the prune step (one scratch query
        // refilled per full-slot neighbor instead of allocating each time).
        let mut prune_q: Option<D::Query> = None;

        // Phase 2: at each layer from insertion level to 0, find + link neighbors.
        for layer in (0..num_layers).rev() {
            let candidates =
                self.search_layer(&prepared, current_ep, self.config.ef_construction, layer, &mut scratch);
            let max_neighbors = if layer == 0 { m_max0 } else { self.config.m };

            // Our forward edges = closest candidates (skip self + dedup defensively).
            let mut neighbors: Vec<u32> = Vec::with_capacity(max_neighbors);
            for &(_, idx) in &candidates {
                if idx == node_idx {
                    continue;
                }
                let u = idx as u32;
                if !neighbors.contains(&u) {
                    neighbors.push(u);
                    if neighbors.len() >= max_neighbors {
                        break;
                    }
                }
            }

            // Write our OWN edges (lock self only, then release).
            self.own_node(node_idx)
                .with_links_write(|l| l.set(layer, &neighbors));

            // Back-edges: lock ONE neighbor at a time across its FULL read-modify-
            // write (re-read its list, prune, write back) — releasing between the
            // read and write-back would let a concurrent insert clobber our edge and
            // progressively disconnect the graph. Hoist only the neighbor's own
            // (immutable) projection out of the lock.
            for &nbr_u in &neighbors {
                let nbr = nbr_u as usize;
                let nbr_node = match self.nodes.get(nbr) {
                    Some(n) => n,
                    None => continue, // in-flight; can't yet be a useful graph member
                };
                match prune_q.as_mut() {
                    Some(buf) => self.distance.prepare_stored_into(&nbr_node.stored, buf),
                    None => prune_q = Some(self.distance.prepare_stored(&nbr_node.stored)),
                }
                let prepared_nbr = prune_q.as_ref().unwrap();
                nbr_node.with_links_write(|l| {
                    if layer >= l.num_layers() {
                        return; // neighbor doesn't participate at this layer
                    }
                    let already = l.neighbors(layer).contains(&(node_idx as u32));
                    if already {
                        return;
                    }
                    if l.neighbor_len(layer) < max_neighbors {
                        l.push(layer, node_idx as u32);
                        return;
                    }
                    // Slot full: score current members + the new node against the
                    // neighbor (distances read immutable `stored` lock-free — no
                    // second links lock), keep the closest `max_neighbors`.
                    let mut scored: Vec<(f32, u32)> = l
                        .neighbors(layer)
                        .iter()
                        .map(|&c| {
                            let d = self
                                .nodes
                                .get(c as usize)
                                .map(|n| self.distance.distance(prepared_nbr, &n.stored))
                                .unwrap_or(f32::MAX);
                            (d, c)
                        })
                        .collect();
                    let d_new = self
                        .distance
                        .distance(prepared_nbr, &self.own_node(node_idx).stored);
                    scored.push((d_new, node_idx as u32));
                    scored.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
                    scored.truncate(max_neighbors);
                    let kept: Vec<u32> = scored.into_iter().map(|(_, c)| c).collect();
                    l.set(layer, &kept);
                });
            }

            if !candidates.is_empty() {
                current_ep = candidates[0].1;
            }
        }

        // Publish: fully linked at all layers, now safe for others to traverse to.
        self.own_node(node_idx).ready.store(true, Ordering::Release);

        // Raise the entry point if this node is taller than the current max — under
        // the single `entry` lock, re-checking in case a concurrent insert already
        // raised it past our level.
        if level > current_max_layer {
            lockcheck::assert_no_node_lock();
            let mut entry = self.entry.write();
            match *entry {
                Some(st) if level <= st.max_layer => {}
                _ => {
                    *entry = Some(EntryState {
                        node: node_idx,
                        max_layer: level,
                    })
                }
            }
        }
    }

    /// Insert a batch of vectors, fanning the work across a scoped thread pool.
    /// `insert` is concurrency-safe (per-node locks, no global graph lock), so this
    /// runs chunks on separate threads. The resulting graph is topologically
    /// equivalent to a serial build (insertion order is nondeterministic either way,
    /// like HNSW's random levels), so recall is preserved within run-to-run variance.
    pub fn insert_parallel(&self, items: &[(u64, Vec<f32>)]) {
        if items.is_empty() {
            return;
        }
        let cores = std::env::var("RHYPE_BUILD_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(1)
            });
        const MIN_PARALLEL: usize = 256;
        if cores <= 1 || items.len() < MIN_PARALLEL {
            for (id, v) in items {
                self.insert(*id, v);
            }
            return;
        }
        // Seed the entry point with one insert before fanning out, so workers build
        // against a non-empty graph (not required for correctness — empty-init is
        // atomic — just avoids every thread racing to initialize at once).
        let start = if self.entry.read().is_none() {
            self.insert(items[0].0, &items[0].1);
            1
        } else {
            0
        };
        let rest = &items[start..];
        if rest.is_empty() {
            return;
        }
        let n_threads = cores.min(rest.len());
        let chunk = rest.len().div_ceil(n_threads);
        std::thread::scope(|s| {
            for c in rest.chunks(chunk) {
                s.spawn(move || {
                    for (id, v) in c {
                        self.insert(*id, v);
                    }
                });
            }
        });
    }

    fn random_level(&self) -> usize {
        let mut rng = rand::rng();
        let r: f64 = rng.random();
        (-r.ln() * self.ml).floor() as usize
    }
}
