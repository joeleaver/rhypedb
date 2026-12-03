use std::collections::HashSet;

use rand::Rng;

use super::*;
use crate::serial::{write_i64, write_u64, write_u8};

fn random_vectors(count: usize, dims: usize) -> Vec<(u64, Vec<f32>)> {
    let mut rng = rand::rng();
    (0..count)
        .map(|i| {
            let vec: Vec<f32> = (0..dims).map(|_| rng.random_range(-1.0..1.0)).collect();
            (i as u64, vec)
        })
        .collect()
}

#[test]
fn insert_and_search_basic() {
    let config = HnswConfig {
        m: 8,
        m_max0: 16,
        ef_construction: 50,
        metric: Metric::L2,
    };
    let index = HnswIndex::new(config);

    let vectors = random_vectors(100, 32);
    for (id, vec) in &vectors {
        index.insert(*id, vec);
    }

    assert_eq!(index.len(), 100);

    let query = &vectors[0].1;
    let results = index.search(query, 5, 50);
    assert_eq!(results.len(), 5);
    assert_eq!(results[0].0, 0);
    assert!(results[0].1 < 1e-6);
}

#[test]
fn search_returns_correct_k() {
    let config = HnswConfig::default();
    let index = HnswIndex::new(config);

    let vectors = random_vectors(50, 16);
    for (id, vec) in &vectors {
        index.insert(*id, vec);
    }

    let results = index.search(&vectors[0].1, 10, 50);
    assert_eq!(results.len(), 10);

    let results = index.search(&vectors[0].1, 3, 50);
    assert_eq!(results.len(), 3);
}

#[test]
fn search_results_sorted_by_distance() {
    let config = HnswConfig {
        metric: Metric::L2,
        ..Default::default()
    };
    let index = HnswIndex::new(config);

    let vectors = random_vectors(200, 32);
    for (id, vec) in &vectors {
        index.insert(*id, vec);
    }

    let results = index.search(&vectors[0].1, 20, 100);
    for window in results.windows(2) {
        assert!(window[0].1 <= window[1].1, "results not sorted by distance");
    }
}

#[test]
fn recall_is_reasonable() {
    let dims = 32;
    let n = 500;
    let k = 10;

    let config = HnswConfig {
        m: 16,
        m_max0: 32,
        ef_construction: 100,
        metric: Metric::L2,
    };
    let index = HnswIndex::new(config);

    let vectors = random_vectors(n, dims);
    for (id, vec) in &vectors {
        index.insert(*id, vec);
    }

    let query = &vectors[0].1;

    let mut exact: Vec<(f32, u64)> = vectors
        .iter()
        .map(|(id, vec)| (crate::distance::l2_squared(query, vec), *id))
        .collect();
    exact.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let truth: HashSet<u64> = exact.iter().take(k).map(|(_, id)| *id).collect();

    let results = index.search(query, k, 100);
    let found: HashSet<u64> = results.iter().map(|(id, _)| *id).collect();

    let recall = truth.intersection(&found).count() as f32 / k as f32;
    assert!(
        recall >= 0.7,
        "recall {recall} too low (found {found:?} vs truth {truth:?})"
    );
}

/// A parallel build must produce a complete, well-connected index whose recall
/// is on par with a serial build (topologically equivalent up to the
/// nondeterministic insertion order). Run in DEBUG too, so the lock-discipline
/// guard (one node lock at a time, leaf-lock ordering) is actively checked.
#[test]
fn parallel_build_matches_serial_recall() {
    let dims = 32;
    let n = 3000;
    let k = 10;
    let cfg = HnswConfig {
        m: 16,
        m_max0: 32,
        ef_construction: 100,
        metric: Metric::L2,
    };
    let vectors = random_vectors(n, dims);

    let serial = HnswIndex::new(cfg.clone());
    for (id, v) in &vectors {
        serial.insert(*id, v);
    }

    let parallel = HnswIndex::new(cfg.clone());
    parallel.insert_parallel(&vectors);

    assert_eq!(parallel.len(), n);
    assert_eq!(parallel.active_count(), n);
    for (id, _) in &vectors {
        assert!(parallel.contains_id(*id), "missing id {id} after parallel build");
    }

    let recall = |idx: &HnswIndex<ExactDistance>| -> f32 {
        let nq = 40;
        let mut total = 0.0f32;
        for qi in 0..nq {
            let query = &vectors[qi * 13 % n].1;
            let mut exact: Vec<(f32, u64)> = vectors
                .iter()
                .map(|(id, v)| (crate::distance::l2_squared(query, v), *id))
                .collect();
            exact.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
            let truth: HashSet<u64> = exact.iter().take(k).map(|(_, id)| *id).collect();
            let found: HashSet<u64> =
                idx.search(query, k, 100).iter().map(|(id, _)| *id).collect();
            total += truth.intersection(&found).count() as f32 / k as f32;
        }
        total / nq as f32
    };
    let serial_recall = recall(&serial);
    let parallel_recall = recall(&parallel);
    assert!(
        parallel_recall >= serial_recall - 0.1,
        "parallel recall {parallel_recall} too far below serial {serial_recall}"
    );
}

/// Stress the concurrent-insert paths directly: many threads calling `insert`
/// on a FRESH index (hammering the atomic empty-init), then on a shared one.
/// Asserts completeness + connectivity; the in-debug lock-discipline guard
/// turns any nested/mis-ordered lock into a panic here. A `save`/`load`
/// round-trip confirms the concurrently-built graph serializes correctly.
#[test]
fn concurrent_insert_stress() {
    let cfg = HnswConfig {
        m: 16,
        m_max0: 32,
        ef_construction: 100,
        metric: Metric::L2,
    };
    let index = HnswIndex::new(cfg.clone());
    let vectors = random_vectors(800, 16);

    std::thread::scope(|s| {
        for chunk in vectors.chunks(25) {
            let index = &index;
            s.spawn(move || {
                for (id, v) in chunk {
                    index.insert(*id, v);
                }
            });
        }
    });

    assert_eq!(index.len(), 800);
    assert_eq!(index.active_count(), 800);
    for (id, _) in &vectors {
        assert!(index.contains_id(*id), "missing id {id} after concurrent build");
    }
    // Connectivity: a search should reach a large fraction of the graph.
    let results = index.search(&vectors[0].1, 50, 200);
    assert!(
        results.len() >= 45,
        "concurrent build left the graph poorly connected: search returned {}",
        results.len()
    );

    // save/load round-trip of the concurrently-built graph.
    let mut buf = Vec::new();
    index.save(&mut buf).unwrap();
    let loaded = HnswIndex::load(&mut &buf[..], ExactDistance { metric: Metric::L2 }).unwrap();
    assert_eq!(loaded.len(), 800);
    assert_eq!(loaded.search(&vectors[0].1, 50, 200).len(), results.len());
}

/// Re-inserting an existing id (an update, incl. a concurrent same-id race)
/// must tombstone the prior node so search returns the id at most once with the
/// NEW vector — not a stale/duplicate result.
#[test]
fn reinsert_same_id_tombstones_old() {
    let cfg = HnswConfig {
        m: 16,
        m_max0: 32,
        ef_construction: 100,
        metric: Metric::L2,
    };
    let index = HnswIndex::new(cfg);
    let vectors = random_vectors(200, 16);
    for (id, v) in &vectors {
        index.insert(*id, v);
    }
    // Update id 5 to sit right next to id 7 (so it stays well-connected and
    // findable — the point here is the tombstone, not recall on an outlier).
    let new5 = vectors[7].1.clone();
    index.insert(5, &new5);

    assert!(index.contains_id(5));
    assert_eq!(index.len(), 201, "re-insert pushes a new node");
    assert_eq!(index.active_count(), 200, "the prior id-5 node is tombstoned");

    // The updated id 5 is found (co-located with id 7) and appears AT MOST once
    // — the old node is tombstoned, so no duplicate / stale id 5.
    let res = index.search(&new5, 10, 100);
    let count5 = res.iter().filter(|(id, _)| *id == 5).count();
    assert!(count5 <= 1, "id 5 duplicated in results (tombstone failed): {count5}");
    assert!(
        res.iter().any(|(id, _)| *id == 5),
        "updated id 5 (now co-located with id 7) should be found"
    );
}

/// A corrupt snapshot with an implausible `max_layer` must be rejected (it drives
/// the descent loops; a huge value would hang rather than fail fast).
#[test]
fn load_rejects_huge_max_layer() {
    let mut buf = Vec::new();
    buf.extend_from_slice(HNSW_MAGIC);
    write_u32(&mut buf, 2).unwrap(); // version 2
    write_u32(&mut buf, 8).unwrap(); // m
    write_u32(&mut buf, 16).unwrap(); // m_max0
    write_u32(&mut buf, 50).unwrap(); // ef_construction
    write_u8(&mut buf, Metric::L2.to_u8()).unwrap();
    write_u64(&mut buf, 1).unwrap(); // num_nodes
    write_i64(&mut buf, 0).unwrap(); // entry_point = 0
    write_u32(&mut buf, 1000).unwrap(); // max_layer = 1000 (>> 64): invalid
    let distance = ExactDistance { metric: Metric::L2 };
    assert!(
        HnswIndex::load(&mut &buf[..], distance).is_err(),
        "snapshot with out-of-range max_layer must be rejected"
    );
}

#[test]
fn delete_excludes_from_results() {
    let config = HnswConfig {
        metric: Metric::L2,
        ..Default::default()
    };
    let index = HnswIndex::new(config);

    let vectors = random_vectors(50, 16);
    for (id, vec) in &vectors {
        index.insert(*id, vec);
    }

    let deleted_id = 5u64;
    assert!(index.delete(deleted_id));
    assert_eq!(index.active_count(), 49);

    let results = index.search(&vectors[0].1, 50, 100);
    assert!(!results.iter().any(|(id, _)| *id == deleted_id));
}

#[test]
fn empty_index_search() {
    let index = HnswIndex::new(HnswConfig::default());
    let query = vec![1.0, 2.0, 3.0];
    let results = index.search(&query, 5, 50);
    assert!(results.is_empty());
}

#[test]
fn single_vector() {
    let config = HnswConfig {
        metric: Metric::L2,
        ..Default::default()
    };
    let index = HnswIndex::new(config);
    index.insert(0, &[1.0, 2.0, 3.0]);

    let results = index.search(&[1.0, 2.0, 3.0], 1, 10);
    assert_eq!(results.len(), 1);
    assert_eq!(results[0].0, 0);
}

#[test]
fn cosine_metric_works() {
    let config = HnswConfig {
        metric: Metric::Cosine,
        ..Default::default()
    };
    let index = HnswIndex::new(config);

    index.insert(0, &[1.0, 0.0]);
    index.insert(1, &[0.9, 0.1]);
    index.insert(2, &[0.0, 1.0]);

    let results = index.search(&[1.0, 0.0], 3, 10);
    assert_eq!(results[0].0, 0);
    assert_eq!(results[1].0, 1);
    assert_eq!(results[2].0, 2);
}

#[test]
fn save_load_roundtrip() {
    let config = HnswConfig {
        m: 8,
        m_max0: 16,
        ef_construction: 50,
        metric: Metric::L2,
    };
    let index = HnswIndex::new(config);

    let vectors = random_vectors(200, 32);
    for (id, vec) in &vectors {
        index.insert(*id, vec);
    }

    let query = &vectors[0].1;
    let original_results = index.search(query, 10, 50);

    let mut buf = Vec::new();
    index.save(&mut buf).unwrap();

    let distance = ExactDistance { metric: Metric::L2 };
    let loaded = HnswIndex::load(&mut &buf[..], distance).unwrap();

    assert_eq!(loaded.len(), 200);
    let loaded_results = loaded.search(query, 10, 50);
    assert_eq!(original_results.len(), loaded_results.len());
    for (orig, load) in original_results.iter().zip(loaded_results.iter()) {
        assert_eq!(orig.0, load.0);
        assert!((orig.1 - load.1).abs() < 1e-6);
    }
}

#[test]
fn save_load_preserves_deletes() {
    let config = HnswConfig {
        m: 8,
        m_max0: 16,
        ef_construction: 50,
        metric: Metric::L2,
    };
    let index = HnswIndex::new(config);

    let vectors = random_vectors(50, 16);
    for (id, vec) in &vectors {
        index.insert(*id, vec);
    }
    index.delete(5);

    let mut buf = Vec::new();
    index.save(&mut buf).unwrap();

    let distance = ExactDistance { metric: Metric::L2 };
    let loaded = HnswIndex::load(&mut &buf[..], distance).unwrap();

    assert_eq!(loaded.len(), 50);
    assert_eq!(loaded.active_count(), 49);
    let results = loaded.search(&vectors[0].1, 50, 100);
    assert!(!results.iter().any(|(id, _)| *id == 5));
}

#[test]
fn save_load_empty_index() {
    let config = HnswConfig::default();
    let index = HnswIndex::new(config);

    let mut buf = Vec::new();
    index.save(&mut buf).unwrap();

    let distance = ExactDistance {
        metric: Metric::Cosine,
    };
    let loaded = HnswIndex::load(&mut &buf[..], distance).unwrap();
    assert_eq!(loaded.len(), 0);
    assert!(loaded.search(&[1.0, 2.0, 3.0], 5, 50).is_empty());
}

#[test]
fn load_rejects_bad_magic() {
    let buf = b"BAD_MAGIC_AND_SOME_PADDING";
    let distance = ExactDistance { metric: Metric::L2 };
    let result = HnswIndex::load(&mut &buf[..], distance);
    assert!(result.is_err());
}

#[test]
fn load_rejects_v1_snapshot() {
    // v1 stored neighbor lists as u64 external IDs; v2 stores u32 internal
    // indices. A v1 snapshot must be rejected (the version check fires before
    // any node bytes are read) so the engine rebuilds the index from the LSM's
    // f32 vectors rather than misinterpreting the on-disk layout.
    let mut buf = Vec::new();
    buf.extend_from_slice(HNSW_MAGIC);
    write_u32(&mut buf, 1).unwrap();
    let distance = ExactDistance { metric: Metric::L2 };
    let result = HnswIndex::load(&mut &buf[..], distance);
    assert!(result.is_err(), "v1 HNSW snapshot must be rejected");
}

#[test]
fn load_rejects_neighbor_index_out_of_range() {
    // A structurally well-formed v2 snapshot whose stored neighbor index is
    // >= num_nodes (a partial write / bit-flip — snapshots have no checksum)
    // must be rejected with an error, NOT loaded so it panics on the first
    // traversal. load() returning Err routes the engine to its LSM rebuild
    // fallback (vectorizer::rebuild_indexes).
    let mut buf = Vec::new();
    buf.extend_from_slice(HNSW_MAGIC);
    write_u32(&mut buf, 2).unwrap(); // version 2
    write_u32(&mut buf, 8).unwrap(); // m
    write_u32(&mut buf, 16).unwrap(); // m_max0
    write_u32(&mut buf, 50).unwrap(); // ef_construction
    write_u8(&mut buf, Metric::L2.to_u8()).unwrap();
    write_u64(&mut buf, 1).unwrap(); // num_nodes = 1
    write_i64(&mut buf, 0).unwrap(); // entry_point = 0 (in range)
    write_u32(&mut buf, 0).unwrap(); // max_layer
    // node 0
    write_u64(&mut buf, 42).unwrap(); // id
    write_u8(&mut buf, 0).unwrap(); // not deleted
    write_u32(&mut buf, 1).unwrap(); // 1 layer
    write_u32(&mut buf, 1).unwrap(); // layer 0: 1 neighbor
    write_u32(&mut buf, 5).unwrap(); // neighbor index 5 >= num_nodes(1): invalid
    write_u32(&mut buf, 2).unwrap(); // stored: len 2
    write_f32_slice(&mut buf, &[1.0, 2.0]).unwrap();

    let distance = ExactDistance { metric: Metric::L2 };
    let result = HnswIndex::load(&mut &buf[..], distance);
    assert!(
        result.is_err(),
        "v2 snapshot with an out-of-range neighbor index must be rejected"
    );
}

#[test]
fn save_load_insert_after_load() {
    let config = HnswConfig {
        m: 8,
        m_max0: 16,
        ef_construction: 50,
        metric: Metric::L2,
    };
    let index = HnswIndex::new(config);

    let vectors = random_vectors(50, 16);
    for (id, vec) in &vectors {
        index.insert(*id, vec);
    }

    let mut buf = Vec::new();
    index.save(&mut buf).unwrap();

    let distance = ExactDistance { metric: Metric::L2 };
    let loaded = HnswIndex::load(&mut &buf[..], distance).unwrap();

    // Insert more vectors after loading.
    let mut rng = rand::rng();
    for id in 50..60 {
        let vec: Vec<f32> = (0..16).map(|_| rng.random_range(-1.0..1.0)).collect();
        loaded.insert(id, &vec);
    }

    assert_eq!(loaded.len(), 60);
    let results = loaded.search(&vectors[0].1, 5, 50);
    assert_eq!(results.len(), 5);
}
