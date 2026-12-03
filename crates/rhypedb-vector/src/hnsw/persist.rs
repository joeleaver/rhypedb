//! HNSW snapshot format: `save` and validating `load`.

use std::io;
use std::sync::atomic::{AtomicBool, Ordering};

use parking_lot::RwLock;

use crate::distance::Metric;
use crate::serial::{
    read_i64, read_u32, read_u64, read_u8, write_i64, write_u32, write_u64, write_u8,
};

use super::{DistanceProvider, EntryState, HnswConfig, HnswIndex, Node, NodeLinks, HNSW_MAGIC, HNSW_VERSION};

impl<D: DistanceProvider> HnswIndex<D> {
    pub fn save(&self, w: &mut dyn io::Write) -> io::Result<()> {
        w.write_all(HNSW_MAGIC)?;
        write_u32(w, HNSW_VERSION)?;

        write_u32(w, self.config.m as u32)?;
        write_u32(w, self.config.m_max0 as u32)?;
        write_u32(w, self.config.ef_construction as u32)?;
        write_u8(w, self.config.metric.to_u8())?;

        let entry = *self.entry.read();

        // On-disk layout unchanged: node count, entry-point index (-1 if empty),
        // max_layer, then per-node per-layer neighbor lists. boxcar's iterator
        // yields nodes in index order (0..n), which is what neighbor indices
        // reference. Intended for quiescent (non-concurrent-insert) save.
        write_u64(w, self.nodes.count() as u64)?;
        write_i64(w, entry.map_or(-1, |st| st.node as i64))?;
        write_u32(w, entry.map_or(0, |st| st.max_layer) as u32)?;

        for (_, node) in self.nodes.iter() {
            write_u64(w, node.id)?;
            write_u8(w, u8::from(node.deleted.load(Ordering::Acquire)))?;
            // Snapshot the neighbor lists under the per-node lock, then write outside.
            let layers: Vec<Vec<u32>> =
                node.with_links_read(|l| (0..l.num_layers()).map(|ly| l.neighbors(ly).to_vec()).collect());
            write_u32(w, layers.len() as u32)?;
            for nbrs in &layers {
                write_u32(w, nbrs.len() as u32)?;
                for &nidx in nbrs {
                    write_u32(w, nidx)?;
                }
            }
            self.distance.write_stored(&node.stored, w)?;
        }

        Ok(())
    }

    pub fn load(r: &mut dyn io::Read, distance: D) -> io::Result<Self> {
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic)?;
        if magic != *HNSW_MAGIC {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid HNSW snapshot magic",
            ));
        }
        let version = read_u32(r)?;
        if version != HNSW_VERSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("unsupported HNSW snapshot version {version}"),
            ));
        }

        let m = read_u32(r)? as usize;
        let m_max0 = read_u32(r)? as usize;
        let ef_construction = read_u32(r)? as usize;
        let metric = Metric::from_u8(read_u8(r)?).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "unknown metric byte")
        })?;
        let config = HnswConfig {
            m,
            m_max0,
            ef_construction,
            metric,
        };
        let ml = 1.0 / (m as f64).ln();

        // Bound m_max0: it sizes a per-node `Box<[u32]>`, so a corrupt huge value
        // would OOM before the body could fail. Real configs are m_max0 = 2*m,
        // well under 2^16. 0 is invalid (every node needs a layer-0 slot).
        if m_max0 == 0 || m_max0 > (1 << 16) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "HNSW m_max0 out of range",
            ));
        }

        let num_nodes = read_u64(r)? as usize;
        let ep_val = read_i64(r)?;
        let entry_node = if ep_val < 0 { None } else { Some(ep_val as usize) };
        // A corrupt/partially-written snapshot (no checksum) could carry an entry
        // point or neighbor index that doesn't address a real node. Reject any
        // out-of-range index with InvalidData so the engine routes to its LSM
        // rebuild fallback instead of panicking on the first traversal.
        if let Some(ep) = entry_node
            && ep >= num_nodes
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "HNSW entry point out of range",
            ));
        }
        let max_layer = read_u32(r)? as usize;
        // Bound max_layer: it drives the top-down descent loops in search()/insert()
        // (`for layer in (1..=max_layer).rev()`), so a corrupt huge value would hang
        // the process rather than fail fast. Real max_layer is ~log_m(N), well under
        // 64 (same bound as per-node num_layers).
        if max_layer > 64 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "HNSW max_layer out of range",
            ));
        }

        let nodes: boxcar::Vec<Node<D::Stored>> = boxcar::Vec::new();
        // Cap the id-map reserve: `num_nodes` is unchecked, so a corrupt count must
        // not pre-allocate a giant map. A valid larger snapshot just grows it.
        let mut id_to_idx = std::collections::HashMap::with_capacity(num_nodes.min(4096));

        for idx in 0..num_nodes {
            let id = read_u64(r)?;
            let deleted = read_u8(r)? != 0;
            let num_layers = read_u32(r)? as usize;
            // Real max_layer is ~log_m(N) (well under 64); bound it so a corrupt
            // count can't allocate a huge `upper` vec.
            if num_layers == 0 || num_layers > 64 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "HNSW node layer count out of range",
                ));
            }
            // Layer 0 -> this node's fixed Box<[u32]> slot.
            let l0_count = read_u32(r)? as usize;
            if l0_count > m_max0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "HNSW layer-0 neighbor count exceeds m_max0",
                ));
            }
            let mut layer0 = vec![0u32; m_max0].into_boxed_slice();
            for slot in layer0.iter_mut().take(l0_count) {
                let nidx = read_u32(r)?;
                if nidx as usize >= num_nodes {
                    return Err(io::Error::new(
                        io::ErrorKind::InvalidData,
                        "HNSW neighbor index out of range",
                    ));
                }
                *slot = nidx;
            }
            let len0 = l0_count as u32;
            // Higher layers -> per-node Vecs. Do NOT pre-reserve from the unchecked
            // count; push and let a truncated stream fail fast on read_u32.
            let mut upper = Vec::with_capacity(num_layers - 1);
            for _ in 1..num_layers {
                let count = read_u32(r)? as usize;
                let mut layer_neighbors = Vec::new();
                for _ in 0..count {
                    let nidx = read_u32(r)?;
                    if nidx as usize >= num_nodes {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "HNSW neighbor index out of range",
                        ));
                    }
                    layer_neighbors.push(nidx);
                }
                upper.push(layer_neighbors);
            }
            let stored = distance.read_stored(r)?;

            id_to_idx.insert(id, idx);
            let pushed = nodes.push(Node {
                id,
                stored,
                links: RwLock::new(NodeLinks { layer0, len0, upper }),
                deleted: AtomicBool::new(deleted),
                ready: AtomicBool::new(true), // loaded nodes are fully linked
            });
            debug_assert_eq!(pushed, idx);
        }

        Ok(Self {
            config,
            distance,
            nodes,
            id_to_idx: RwLock::new(id_to_idx),
            entry: RwLock::new(entry_node.map(|node| EntryState { node, max_layer })),
            ml,
        })
    }
}
