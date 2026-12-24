//! `@index` configuration and filtered (exact) search.

use super::*;

/// `Doc { embedding: Vector<16> ... }` with a caller-supplied `@index`.
fn index_setup(
    dir: &std::path::Path,
    schema_str: &str,
) -> (Arc<LsmTree>, Schema, HashMap<String, u64>, HashMap<String, u64>) {
    let schema = parse_schema(schema_str).unwrap();
    let storage = LsmTree::open(LsmConfig::new(dir)).unwrap();
    let mut type_ids = HashMap::new();
    type_ids.insert("Doc".into(), 1u64);
    let mut field_ids = HashMap::new();
    field_ids.insert("Doc.embedding".into(), 1u64);
    (storage, schema, type_ids, field_ids)
}

fn quant_bits_of(v: &Vectorizer, key: &str) -> u8 {
    v.indexes.read().get(key).unwrap().quant_bits()
}

#[test]
fn resolve_index_config_defaults_to_legacy() {
    // Absent @index MUST resolve to exactly the legacy hardcoded config, or
    // every deployed index would mismatch its snapshot and rebuild on upgrade.
    let (hnsw, quant) = resolve_index_config(384, None);
    assert_eq!(quant.bits, LEGACY_QUANT_BITS);
    assert_eq!(quant.dimensions, 384);
    assert_eq!(hnsw.m, LEGACY_HNSW_M);
    assert_eq!(hnsw.m_max0, LEGACY_HNSW_M * 2);
    assert_eq!(hnsw.ef_construction, LEGACY_HNSW_EF_CONSTRUCTION);
    assert_eq!(hnsw.metric, LEGACY_METRIC);
}

#[test]
fn index_directive_sets_quant_bits() {
    for (q, want) in [
        ("turboquant_2bit", 2u8),
        ("turboquant_3bit", 3),
        ("turboquant_4bit", 4),
    ] {
        let dir = tempfile::tempdir().unwrap();
        let schema =
            format!("type Doc {{ embedding: Vector<16> @index(hnsw, quantization: {q}) }}");
        let (storage, schema, type_ids, field_ids) = index_setup(dir.path(), &schema);
        let v = Vectorizer::new(storage, schema, type_ids, field_ids).unwrap();
        assert_eq!(quant_bits_of(&v, "Doc.embedding"), want, "quantization {q}");
    }
}

#[test]
fn index_directive_sets_metric_and_hnsw_params() {
    let dir = tempfile::tempdir().unwrap();
    let (storage, schema, type_ids, field_ids) = index_setup(
        dir.path(),
        "type Doc { embedding: Vector<16> @index(hnsw, metric: l2, m: 8, ef_construction: 64) }",
    );
    let v = Vectorizer::new(storage, schema, type_ids, field_ids).unwrap();
    let idx = v.indexes.read().get("Doc.embedding").unwrap().clone();
    assert_eq!(idx.metric(), Metric::L2);
    assert_eq!(idx.hnsw_m(), 8);
    assert_eq!(idx.hnsw_ef_construction(), 64);
    // bits omitted → legacy default
    assert_eq!(idx.quant_bits(), LEGACY_QUANT_BITS);
}

#[test]
fn index_config_mismatch_detects_difference() {
    // Two indexes built from the same (default) config never mismatch.
    let (h1, q1) = resolve_index_config(16, None);
    let (h2, q2) = resolve_index_config(16, None);
    let a = QuantizedIndex::new(h1, q1);
    let b = QuantizedIndex::new(h2, q2);
    assert!(index_config_mismatch(&a, &b).is_none());

    // A different bit-width is detected as a mismatch.
    let c = QuantizedIndex::new(
        HnswConfig { m: 16, m_max0: 32, ef_construction: 100, metric: Metric::Cosine },
        TurboQuantConfig::new(16, 2),
    );
    assert!(index_config_mismatch(&a, &c).is_some());

    // So is a different metric.
    let d = QuantizedIndex::new(
        HnswConfig { m: 16, m_max0: 32, ef_construction: 100, metric: Metric::L2 },
        TurboQuantConfig::new(16, 4),
    );
    assert!(index_config_mismatch(&a, &d).is_some());
}

#[test]
fn config_change_rebuilds_index_from_lsm() {
    let dir = tempfile::tempdir().unwrap();
    let rows: Vec<(u64, Vec<f32>)> = (1..=20u64).map(|i| (i, synth_vec(i as f32))).collect();

    // First run: default (4-bit) index, ingest 20 vectors, save the snapshot.
    {
        let (storage, schema, type_ids, field_ids) =
            index_setup(dir.path(), "type Doc { embedding: Vector<16> }");
        let v = Vectorizer::new(storage, schema, type_ids, field_ids).unwrap();
        assert_eq!(quant_bits_of(&v, "Doc.embedding"), 4);
        v.ingest_vectors("Doc", "embedding", &rows).unwrap();
        v.save_snapshots();
    }

    // Second run: the SDL now asks for 2-bit. The 4-bit snapshot mismatches
    // the schema, so the index must be dropped and rebuilt from the LSM f32
    // at 2-bit — without losing any vectors.
    {
        let (storage, schema, type_ids, field_ids) = index_setup(
            dir.path(),
            "type Doc { embedding: Vector<16> @index(hnsw, quantization: turboquant_2bit) }",
        );
        let v = Vectorizer::new(storage, schema, type_ids, field_ids).unwrap();
        assert_eq!(
            quant_bits_of(&v, "Doc.embedding"),
            2,
            "index should have been rebuilt at the new 2-bit width"
        );
        let stat = v
            .status()
            .unwrap()
            .index_stats
            .into_iter()
            .find(|s| s.name == "Doc.embedding")
            .unwrap();
        assert_eq!(stat.vectors, 20, "all vectors must survive the rebuild");
        // The rebuilt index is functional. A 2-bit graph over 20 vectors is
        // not deterministic under parallel build, so ask for half the index
        // with an exact rescore and require the self-match to be TOP-1 of
        // the rescored pool — recall@10 of 20 is saturated at 2-bit, and
        // the rescore makes the rank exact. (`k: 3` without rescore failed
        // once under full-workspace load.)
        let hits = v
            .search_vector("Doc", "embedding", &synth_vec(5.0), 10, 64, true, None)
            .unwrap();
        assert_eq!(hits.first().map(|h| h.object_id), Some(5), "got {hits:?}");
    }
}

// --- Exact small-set brute-force for filtered .similar() (Knob B) ---

#[test]
fn filtered_search_is_exact_within_restrict_set() {
    let dir = tempfile::tempdir().unwrap();
    let (storage, schema, type_ids, field_ids) = rerank_setup(dir.path());
    let v = Vectorizer::new(storage, schema, type_ids, field_ids).unwrap();

    let rows: Vec<(u64, Vec<f32>)> = (1..=30u64).map(|i| (i, synth_vec(i as f32))).collect();
    v.ingest_vectors("Doc", "embedding", &rows).unwrap();

    let query = synth_vec(3.5);
    let restrict: HashSet<u64> = [8, 17, 26].into_iter().collect();

    // Independently compute the exact order over the restrict set.
    let mut expected: Vec<(u64, f32)> = restrict
        .iter()
        .map(|&id| (id, compute_distance(Metric::Cosine, &query, &synth_vec(id as f32))))
        .collect();
    expected.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

    let got = v
        .search_vector("Doc", "embedding", &query, 2, 64, false, Some(&restrict))
        .unwrap();

    let got_ids: Vec<u64> = got.iter().map(|h| h.object_id).collect();
    let exp_ids: Vec<u64> = expected.iter().map(|(id, _)| *id).collect();
    assert_eq!(
        got_ids, exp_ids,
        "filtered brute-force order must equal the exact order"
    );
}

#[test]
fn filtered_search_does_not_underfill_when_global_topk_misses_the_set() {
    let dir = tempfile::tempdir().unwrap();
    let (storage, schema, type_ids, field_ids) = rerank_setup(dir.path());
    let v = Vectorizer::new(storage, schema, type_ids, field_ids).unwrap();

    let rows: Vec<(u64, Vec<f32>)> = (1..=30u64).map(|i| (i, synth_vec(i as f32))).collect();
    v.ingest_vectors("Doc", "embedding", &rows).unwrap();

    let query = synth_vec(3.5);
    // synth_vec is periodic in seed (period ~8.98); {8,17,26} are ~anti-phase
    // to 3.5 → the farthest vectors, so a global ANN search never surfaces
    // them. This is exactly the selective filter that the old over-fetch +
    // post-filter path under-fills on.
    let restrict: HashSet<u64> = [8, 17, 26].into_iter().collect();

    let global = v
        .search_vector("Doc", "embedding", &query, 8, 64, false, None)
        .unwrap();
    let global_ids: HashSet<u64> = global.iter().map(|h| h.object_id).collect();
    assert!(
        restrict.is_disjoint(&global_ids),
        "precondition: restrict set must lie outside the global top-8, got {global_ids:?}"
    );

    // The exact small-set path still returns every member of the set (the
    // caller, run_similar, then trims to the final k). No under-fill.
    let got = v
        .search_vector("Doc", "embedding", &query, 2, 64, false, Some(&restrict))
        .unwrap();
    let got_ids: HashSet<u64> = got.iter().map(|h| h.object_id).collect();
    assert_eq!(
        got_ids, restrict,
        "filtered search must return the set's members, not under-fill to the global top-k"
    );
}

#[test]
fn filtered_search_keeps_missing_vector_member_as_infinity() {
    let dir = tempfile::tempdir().unwrap();
    let (storage, schema, type_ids, field_ids) = rerank_setup(dir.path());
    let v = Vectorizer::new(storage, schema, type_ids, field_ids).unwrap();

    // Ingest 1..=5; the restrict set also names id 99, which has no vector.
    let rows: Vec<(u64, Vec<f32>)> = (1..=5u64).map(|i| (i, synth_vec(i as f32))).collect();
    v.ingest_vectors("Doc", "embedding", &rows).unwrap();

    let query = synth_vec(2.0);
    let restrict: HashSet<u64> = [2, 4, 99].into_iter().collect();
    let got = v
        .search_vector("Doc", "embedding", &query, 3, 64, false, Some(&restrict))
        .unwrap();

    // All three present (never dropped); id 99 (no vector) scores INFINITY
    // and sorts last — parity with rerank's never-under-fill rule. id 2 is
    // the exact self-match to the query.
    assert_eq!(got.len(), 3);
    assert_eq!(got[0].object_id, 2, "self-match is nearest");
    assert_eq!(got.last().unwrap().object_id, 99, "missing-vector member sorts last");
    assert!(got.last().unwrap().distance.is_infinite());
}

#[test]
fn filtered_search_is_deterministic_on_ties() {
    let dir = tempfile::tempdir().unwrap();
    let (storage, schema, type_ids, field_ids) = rerank_setup(dir.path());
    let v = Vectorizer::new(storage, schema, type_ids, field_ids).unwrap();

    // ids 10 and 20 share the SAME vector → identical distance to any query.
    let shared = synth_vec(7.0);
    let mut rows: Vec<(u64, Vec<f32>)> = (1..=5u64).map(|i| (i, synth_vec(i as f32))).collect();
    rows.push((10, shared.clone()));
    rows.push((20, shared.clone()));
    v.ingest_vectors("Doc", "embedding", &rows).unwrap();

    let restrict: HashSet<u64> = [10, 20].into_iter().collect();
    // The (distance, id) tie-break must order id 10 before id 20 every run,
    // despite the unordered HashSet source and the exact distance tie.
    for _ in 0..8 {
        let got = v
            .search_vector("Doc", "embedding", &shared, 2, 64, false, Some(&restrict))
            .unwrap();
        let ids: Vec<u64> = got.iter().map(|h| h.object_id).collect();
        assert_eq!(ids, vec![10, 20], "tie-break by id must be deterministic");
    }
}

/// Latency of the exact small-set path at 384-d (the bible-app dimension)
/// across restrict-set sizes, to justify `EXACT_FILTER_MAX`. Not a CI gate.
/// Run: `cargo test -p rhypedb-engine --release bench_brute_force_restricted_latency -- --ignored --nocapture`
#[test]
#[ignore = "latency benchmark; run in --release with --ignored --nocapture"]
fn bench_brute_force_restricted_latency() {
    use std::time::Instant;
    let dir = tempfile::tempdir().unwrap();
    let (storage, schema, type_ids, field_ids) =
        index_setup(dir.path(), "type Doc { embedding: Vector<384> }");
    let v = Vectorizer::new(storage, schema, type_ids, field_ids).unwrap();

    let dim = 384usize;
    let vec_at = |seed: u64| -> Vec<f32> {
        (0..dim).map(|j| ((seed as f32) * 0.7 + j as f32 * 1.3).sin()).collect()
    };
    let n = 10_000u64;
    let rows: Vec<(u64, Vec<f32>)> = (1..=n).map(|i| (i, vec_at(i))).collect();
    v.ingest_vectors("Doc", "embedding", &rows).unwrap();

    let query = vec_at(424_242);
    for &size in &[100usize, 1_000, 10_000] {
        let restrict: HashSet<u64> = (1..=size as u64).collect();
        let _ = v
            .search_vector("Doc", "embedding", &query, 10, 64, false, Some(&restrict))
            .unwrap(); // warm
        let iters = 20;
        let t = Instant::now();
        for _ in 0..iters {
            let _ = v
                .search_vector("Doc", "embedding", &query, 10, 64, false, Some(&restrict))
                .unwrap();
        }
        let per_ms = t.elapsed().as_secs_f64() * 1e3 / iters as f64;
        println!("brute restrict={size:>6} dim={dim}: {per_ms:.3} ms/query");
    }
}
