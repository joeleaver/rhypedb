use std::io;
use std::sync::atomic::Ordering;

use parking_lot::RwLock;

use crate::distance::{compute_distance, Metric};

const HNSW_MAGIC: &[u8; 4] = b"RHNS";
// v2: neighbor lists store internal node indices (u32) instead of external IDs
// (u64). v1 snapshots are rejected on load; the engine then rebuilds the index
// from the f32 vectors in the LSM `v:` keyspace (the source of truth), so the
// format change is safe across upgrades and rollbacks.
const HNSW_VERSION: u32 = 2;

use crate::serial::{read_f32_vec, read_u32, write_f32_slice, write_u32};

/// Configuration for HNSW index construction.
#[derive(Debug, Clone)]
pub struct HnswConfig {
    pub m: usize,               // max neighbors per node per layer
    pub m_max0: usize,          // max neighbors at layer 0 (typically 2*m)
    pub ef_construction: usize, // search width during construction
    pub metric: Metric,
}

impl Default for HnswConfig {
    fn default() -> Self {
        Self {
            m: 16,
            m_max0: 32,
            ef_construction: 200,
            metric: Metric::Cosine,
        }
    }
}

/// Trait for computing distances between a query and stored representations.
/// This is what makes HNSW work with both full-precision and compressed vectors.
pub trait DistanceProvider: Send + Sync {
    /// The stored representation of a vector (f32 slice, compressed, etc.)
    type Stored: Send + Sync;

    /// A query prepared once for repeated distance computations against many
    /// stored vectors (e.g. precomputed projections). Built via [`Self::prepare`].
    type Query: Send + Sync;

    /// Prepare a full-precision query for repeated distance computations.
    fn prepare(&self, query: &[f32]) -> Self::Query;

    /// Compute distance between a prepared query and a stored vector.
    fn distance(&self, query: &Self::Query, stored: &Self::Stored) -> f32;

    /// Compute distance between two stored vectors (for neighbor pruning).
    fn distance_stored(&self, a: &Self::Stored, b: &Self::Stored) -> f32;

    /// Prepare a *stored* vector as a query, so pruning can score many candidates
    /// against one fixed stored vector with the projection matvecs hoisted out of
    /// the loop. Equivalent to preparing its reconstruction.
    fn prepare_stored(&self, stored: &Self::Stored) -> Self::Query;

    /// Like [`Self::prepare_stored`] but reuses `buf` instead of allocating a
    /// fresh query. The build-time prune loop prepares up to ~2·m stored vectors
    /// per insert; reusing one scratch query removes those allocations. The
    /// default just overwrites via `prepare_stored`; providers with reusable
    /// internal buffers (e.g. projection vectors) should override it.
    fn prepare_stored_into(&self, stored: &Self::Stored, buf: &mut Self::Query) {
        *buf = self.prepare_stored(stored);
    }

    /// Convert a full-precision vector into the stored representation.
    fn store(&self, vector: &[f32]) -> Self::Stored;

    /// Serialize a stored vector to a writer.
    fn write_stored(&self, stored: &Self::Stored, w: &mut dyn io::Write) -> io::Result<()>;

    /// Deserialize a stored vector from a reader.
    fn read_stored(&self, r: &mut dyn io::Read) -> io::Result<Self::Stored>;

    /// Resident byte size of one stored vector, including its heap allocations,
    /// for memory accounting. (Used by [`HnswIndex::memory_bytes`].)
    fn stored_bytes(stored: &Self::Stored) -> usize;
}

/// Breakdown of an HNSW index's in-memory footprint. `stored_bytes` is the
/// vector data (compressed codes or raw f32); `graph_bytes` the neighbor lists;
/// the rest is per-node structs and the id→index map. This is the RAM the index
/// needs to *serve* queries — it excludes any durability/LSM layer above it.
#[derive(Debug, Clone, Copy)]
pub struct IndexMemory {
    pub nodes: usize,
    pub stored_bytes: usize,
    pub graph_bytes: usize,
    pub node_overhead: usize,
    pub id_map_bytes: usize,
}

impl IndexMemory {
    pub fn total(&self) -> usize {
        self.stored_bytes + self.graph_bytes + self.node_overhead + self.id_map_bytes
    }
}

/// Default distance provider using full-precision f32 vectors.
pub struct ExactDistance {
    pub metric: Metric,
}

impl DistanceProvider for ExactDistance {
    type Stored = Vec<f32>;
    type Query = Vec<f32>;

    fn prepare(&self, query: &[f32]) -> Vec<f32> {
        query.to_vec()
    }

    fn distance(&self, query: &Vec<f32>, stored: &Vec<f32>) -> f32 {
        compute_distance(self.metric, query, stored)
    }

    fn distance_stored(&self, a: &Vec<f32>, b: &Vec<f32>) -> f32 {
        compute_distance(self.metric, a, b)
    }

    fn prepare_stored(&self, stored: &Vec<f32>) -> Vec<f32> {
        stored.clone()
    }

    fn store(&self, vector: &[f32]) -> Vec<f32> {
        vector.to_vec()
    }

    fn write_stored(&self, stored: &Vec<f32>, w: &mut dyn io::Write) -> io::Result<()> {
        write_u32(w, stored.len() as u32)?;
        write_f32_slice(w, stored)
    }

    fn read_stored(&self, r: &mut dyn io::Read) -> io::Result<Vec<f32>> {
        let len = read_u32(r)? as usize;
        read_f32_vec(r, len)
    }

    fn stored_bytes(stored: &Vec<f32>) -> usize {
        // Heap only — the inline Vec header is counted in node_overhead.
        stored.capacity() * std::mem::size_of::<f32>()
    }
}

/// Debug-only enforcement of the lock discipline that keeps the per-node-locked
/// graph deadlock-free: at most ONE node `links` lock is held at a time, and the
/// leaf locks (`entry`, `id_to_idx`) are never taken while a node lock is held.
/// Compiled to nothing in release builds.
#[cfg(debug_assertions)]
mod lockcheck {
    use std::cell::Cell;
    thread_local! {
        static NODE_LOCKS: Cell<u32> = const { Cell::new(0) };
    }
    /// RAII scope marking one node `links` lock held; asserts none was already held
    /// (taking a second would risk an A-locks-B / B-locks-A deadlock).
    pub(super) struct NodeLockScope;
    impl NodeLockScope {
        pub(super) fn enter() -> Self {
            NODE_LOCKS.with(|c| {
                assert_eq!(c.get(), 0, "two node `links` locks held at once — deadlock risk");
                c.set(1);
            });
            NodeLockScope
        }
    }
    impl Drop for NodeLockScope {
        fn drop(&mut self) {
            NODE_LOCKS.with(|c| c.set(c.get() - 1));
        }
    }
    /// Assert no node lock is held — call before taking a leaf lock (`entry`,
    /// `id_to_idx`) so the leaf/node lock order can never form a cycle.
    pub(super) fn assert_no_node_lock() {
        NODE_LOCKS.with(|c| {
            assert_eq!(c.get(), 0, "leaf lock taken while holding a node `links` lock — lock-order violation");
        });
    }
}
#[cfg(not(debug_assertions))]
mod lockcheck {
    pub(super) struct NodeLockScope;
    impl NodeLockScope {
        #[inline(always)]
        pub(super) fn enter() -> Self {
            NodeLockScope
        }
    }
    #[inline(always)]
    pub(super) fn assert_no_node_lock() {}
}

/// The graph's entry point and its layer, kept as ONE value behind a single lock
/// so concurrent inserts always observe a consistent `(node, max_layer)` pair and
/// update it atomically. `None` = empty index.
#[derive(Debug, Clone, Copy)]
struct EntryState {
    node: usize,
    max_layer: usize,
}

/// A node in the HNSW graph. `stored` (the compressed/raw vector) is IMMUTABLE
/// after construction, so distance computations read it LOCK-FREE via the stable
/// address `boxcar::Vec` guarantees. Only the neighbor lists are mutable, behind
/// the per-node `links` lock. `ready` is set (Release) once the node is fully
/// linked at all layers; concurrent traversals skip a node until then, so they
/// never route through a half-built node.
struct Node<S> {
    id: u64,
    stored: S,
    links: RwLock<NodeLinks>,
    deleted: std::sync::atomic::AtomicBool,
    ready: std::sync::atomic::AtomicBool,
}

impl<S> Node<S> {
    /// Run `f` with a brief read lock on the neighbor lists. The closure must NOT
    /// lock another node's `links` (the scope's debug assert enforces it); copy the
    /// indices out and release before any further graph traversal.
    #[inline]
    fn with_links_read<R>(&self, f: impl FnOnce(&NodeLinks) -> R) -> R {
        let _scope = lockcheck::NodeLockScope::enter();
        let g = self.links.read();
        f(&g)
    }

    /// Run `f` with a write lock on the neighbor lists — used for the atomic
    /// read-modify-write of a back-edge prune. Same one-lock-at-a-time rule.
    #[inline]
    fn with_links_write<R>(&self, f: impl FnOnce(&mut NodeLinks) -> R) -> R {
        let _scope = lockcheck::NodeLockScope::enter();
        let mut g = self.links.write();
        f(&mut g)
    }
}

/// A node's mutable neighbor lists (guarded by [`Node::links`]). Layer 0 is a
/// fixed-capacity `Box<[u32]>` of length `m_max0` with an inline count — one small
/// allocation per node, no `Vec` header/growth slack, recovering most of the old
/// shared arena's compactness while being trivially safe under per-node locking.
/// Higher layers (rare: ~6% of nodes at m=16) are small `Vec`s.
struct NodeLinks {
    layer0: Box<[u32]>, // length == m_max0; first `len0` entries are the neighbors
    len0: u32,
    upper: Vec<Vec<u32>>, // upper[l-1] = layer l neighbors; empty for single-layer nodes
}

impl NodeLinks {
    fn new(num_layers: usize, m_max0: usize) -> Self {
        Self {
            layer0: vec![0u32; m_max0].into_boxed_slice(),
            len0: 0,
            upper: vec![Vec::new(); num_layers - 1],
        }
    }

    fn num_layers(&self) -> usize {
        1 + self.upper.len()
    }

    fn neighbors(&self, layer: usize) -> &[u32] {
        if layer == 0 {
            &self.layer0[..self.len0 as usize]
        } else {
            &self.upper[layer - 1]
        }
    }

    fn neighbor_len(&self, layer: usize) -> usize {
        if layer == 0 {
            self.len0 as usize
        } else {
            self.upper[layer - 1].len()
        }
    }

    fn set(&mut self, layer: usize, list: &[u32]) {
        if layer == 0 {
            debug_assert!(list.len() <= self.layer0.len());
            self.layer0[..list.len()].copy_from_slice(list);
            self.len0 = list.len() as u32;
        } else {
            let v = &mut self.upper[layer - 1];
            v.clear();
            v.extend_from_slice(list);
        }
    }

    fn push(&mut self, layer: usize, n: u32) {
        if layer == 0 {
            let len = self.len0 as usize;
            debug_assert!(len < self.layer0.len());
            self.layer0[len] = n;
            self.len0 += 1;
        } else {
            self.upper[layer - 1].push(n);
        }
    }
}

/// HNSW index for approximate nearest neighbor search, generic over
/// the distance computation and storage strategy.
pub struct HnswIndex<D: DistanceProvider = ExactDistance> {
    config: HnswConfig,
    distance: D,
    /// Append-only, never-reallocating node store. Gives STABLE element addresses
    /// (so `&node.stored` is read lock-free) and lock-free concurrent `push`/`get`.
    /// Each node carries its own `links` lock; there is no global graph lock.
    nodes: boxcar::Vec<Node<D::Stored>>,
    id_to_idx: RwLock<std::collections::HashMap<u64, usize>>,
    entry: RwLock<Option<EntryState>>,
    ml: f64,
}

impl HnswIndex<ExactDistance> {
    /// Create an HNSW index with exact full-precision distance computation.
    pub fn new(config: HnswConfig) -> Self {
        let distance = ExactDistance {
            metric: config.metric,
        };
        Self::with_distance(config, distance)
    }
}

impl<D: DistanceProvider> HnswIndex<D> {
    /// Create an HNSW index with a custom distance provider.
    pub fn with_distance(config: HnswConfig, distance: D) -> Self {
        // m_max0 is the fixed capacity of each node's layer-0 list; must be >= 1.
        assert!(config.m_max0 >= 1, "HnswConfig.m_max0 must be >= 1");
        let ml = 1.0 / (config.m as f64).ln();
        Self {
            config,
            distance,
            nodes: boxcar::Vec::new(),
            id_to_idx: RwLock::new(std::collections::HashMap::new()),
            entry: RwLock::new(None),
            ml,
        }
    }

    /// Look up node `idx` that we KNOW is published (our own freshly-pushed node,
    /// or an index from a synchronized edge). Panics on a fabricated/in-flight
    /// index — callers traversing neighbor lists must use `self.nodes.get` + skip
    /// `None` instead (the boxcar in-flight window).
    #[inline]
    fn own_node(&self, idx: usize) -> &Node<D::Stored> {
        self.nodes
            .get(idx)
            .expect("node index must be published before use")
    }

    pub fn delete(&self, id: u64) -> bool {
        lockcheck::assert_no_node_lock();
        let idx = match self.id_to_idx.read().get(&id).copied() {
            Some(idx) => idx,
            None => return false,
        };
        match self.nodes.get(idx) {
            Some(n) => {
                n.deleted.store(true, Ordering::Release);
                true
            }
            None => false,
        }
    }

    pub fn len(&self) -> usize {
        self.nodes.count()
    }

    pub fn is_empty(&self) -> bool {
        self.nodes.count() == 0
    }

    pub fn active_count(&self) -> usize {
        // boxcar's iterator only yields published elements (never the in-flight
        // window), so this is safe to call concurrently with insert.
        self.nodes
            .iter()
            .filter(|(_, n)| !n.deleted.load(Ordering::Acquire))
            .count()
    }

    /// Precise in-memory footprint of the index (codes + graph + overhead),
    /// computed by walking the structure — not via process RSS. This is the RAM
    /// needed to serve k-NN; it excludes any durability layer (e.g. the LSM the
    /// server persists the vectors into for restart). Intended for quiescent use.
    pub fn memory_bytes(&self) -> IndexMemory {
        let node_struct = std::mem::size_of::<Node<D::Stored>>();
        let vec_hdr = std::mem::size_of::<Vec<u32>>();
        let u32_sz = std::mem::size_of::<u32>();
        let mut stored_bytes = 0usize;
        let mut graph_bytes = 0usize;
        let mut n = 0usize;
        for (_, node) in self.nodes.iter() {
            n += 1;
            stored_bytes += D::stored_bytes(&node.stored);
            node.with_links_read(|l| {
                // Layer-0 fixed Box<[u32]> (m_max0 entries) + higher-layer Vecs.
                graph_bytes += l.layer0.len() * u32_sz;
                graph_bytes += l.upper.capacity() * vec_hdr;
                for layer in &l.upper {
                    graph_bytes += layer.capacity() * u32_sz;
                }
            });
        }
        // HashMap<u64, usize>: a bucket per slot at current capacity, ~1 control
        // byte + the (key, value) pair; a reasonable resident estimate.
        let entry = std::mem::size_of::<u64>() + std::mem::size_of::<usize>() + 1;
        let id_map_bytes = self.id_to_idx.read().capacity() * entry;
        IndexMemory {
            nodes: n,
            stored_bytes,
            graph_bytes,
            node_overhead: n * node_struct,
            id_map_bytes,
        }
    }

    pub fn contains_id(&self, id: u64) -> bool {
        lockcheck::assert_no_node_lock();
        self.id_to_idx.read().contains_key(&id)
    }

    pub fn distance(&self) -> &D {
        &self.distance
    }

    /// The construction config (m / m_max0 / ef_construction / metric) this
    /// index was built — or loaded from a snapshot — with. Used to detect when
    /// a persisted index disagrees with the schema's `@index` directive.
    pub fn config(&self) -> &HnswConfig {
        &self.config
    }
}

mod insert;
mod persist;
mod search;

#[cfg(test)]
mod tests;
