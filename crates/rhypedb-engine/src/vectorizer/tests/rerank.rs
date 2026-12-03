//! Exact rescoring and cross-encoder reranking.

use super::*;

#[test]
fn rerank_reproduces_exact_cosine_order() {
    let dir = tempfile::tempdir().unwrap();
    let (storage, schema, type_ids, field_ids) = rerank_setup(dir.path());
    let v = Vectorizer::new(storage, schema, type_ids, field_ids).unwrap();

    let n = 40u64;
    let rows: Vec<(u64, Vec<f32>)> = (1..=n).map(|i| (i, synth_vec(i as f32))).collect();
    v.ingest_vectors("Doc", "embedding", &rows).unwrap();

    let query = synth_vec(3.5);

    // Ground truth: exact cosine distance over ALL vectors (the index metric
    // is hardcoded Cosine — see Vectorizer::new). This is precisely what
    // rerank must reproduce.
    let mut exact: Vec<(u64, f32)> = rows
        .iter()
        .map(|(id, vec)| (*id, compute_distance(Metric::Cosine, &query, vec)))
        .collect();
    exact.sort_by(|a, b| a.1.total_cmp(&b.1));

    // Retrieve a pool covering every vector (k=n, large ef) and rerank it.
    // With the pool >= n the reranked order IS the exact sort, so the whole
    // distance sequence must match the brute-force ground truth. Comparing
    // distances (not ids) is immune to ambiguous ordering at exact ties.
    let reranked = v
        .search_vector("Doc", "embedding", &query, n as usize, 256, true, None)
        .unwrap();
    assert_eq!(reranked.len(), n as usize, "rerank must keep the full pool");
    for (r, e) in reranked.iter().zip(exact.iter()) {
        assert!(
            (r.distance - e.1).abs() < 1e-6,
            "reranked distance {} != exact {}",
            r.distance,
            e.1
        );
    }
    assert_eq!(reranked[0].object_id, exact[0].0, "top-1 id must match the exact NN");
}

// Reproduces the benchmark conditions in-process: a higher-dim index, a
// candidate pool SMALLER than the index, and recall measured against an
// in-test brute-force ground truth. Rerank over a pool must NEVER score
// below the plain ANN top-k drawn from the same exploration width.
#[test]
fn rerank_recall_beats_or_matches_ann_on_subset_pool() {
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema("type Doc {\n embedding: Vector<64>\n}").unwrap();
    let storage = LsmTree::open(LsmConfig::new(dir.path())).unwrap();
    let mut type_ids = HashMap::new();
    type_ids.insert("Doc".into(), 1u64);
    let mut field_ids = HashMap::new();
    field_ids.insert("Doc.embedding".into(), 1u64);
    let v = Vectorizer::new(storage, schema, type_ids, field_ids).unwrap();

    // 2000 deterministic unit vectors in 64-d (a few loose clusters).
    let dims = 64usize;
    let n = 2000u64;
    let unit = |seed: f32| -> Vec<f32> {
        let raw: Vec<f32> = (0..dims)
            .map(|j| (seed * 0.13 + j as f32 * 0.37).sin() + (seed * 0.05).cos())
            .collect();
        let norm = raw.iter().map(|x| x * x).sum::<f32>().sqrt();
        raw.iter().map(|x| x / norm).collect()
    };
    let rows: Vec<(u64, Vec<f32>)> = (1..=n).map(|i| (i, unit(i as f32))).collect();
    v.ingest_vectors("Doc", "embedding", &rows).unwrap();

    let k = 10usize;
    let pool = 200usize; // candidate pool << n, like the bench
    let mut q_seed = 0.5f32;
    let (mut ann_hits, mut rr_hits, mut total) = (0usize, 0usize, 0usize);
    for _ in 0..40 {
        q_seed += 1.7;
        let query = unit(q_seed);

        // Brute-force cosine ground truth over ALL vectors.
        let mut gt: Vec<(u64, f32)> = rows
            .iter()
            .map(|(id, vec)| (*id, compute_distance(Metric::Cosine, &query, vec)))
            .collect();
        gt.sort_by(|a, b| a.1.total_cmp(&b.1));
        let gt_set: std::collections::HashSet<u64> =
            gt.iter().take(k).map(|(id, _)| *id).collect();

        // Plain ANN top-k vs rerank over a `pool`-sized candidate set, both
        // at the SAME exploration width (ef = pool).
        let ann = v
            .search_vector("Doc", "embedding", &query, k, pool, false, None)
            .unwrap();
        let rr = v
            .search_vector("Doc", "embedding", &query, pool, pool, true, None)
            .unwrap();
        ann_hits += ann.iter().take(k).filter(|h| gt_set.contains(&h.object_id)).count();
        rr_hits += rr.iter().take(k).filter(|h| gt_set.contains(&h.object_id)).count();
        total += k;
    }
    let ann_recall = ann_hits as f32 / total as f32;
    let rr_recall = rr_hits as f32 / total as f32;
    eprintln!("subset-pool recall: ann={ann_recall:.4} rerank={rr_recall:.4}");
    assert!(
        rr_recall >= ann_recall - 1e-6,
        "rerank recall {rr_recall} must not drop below plain ANN {ann_recall}"
    );
}

#[test]
fn rerank_never_underfills_when_pool_exceeds_index() {
    let dir = tempfile::tempdir().unwrap();
    let (storage, schema, type_ids, field_ids) = rerank_setup(dir.path());
    let v = Vectorizer::new(storage, schema, type_ids, field_ids).unwrap();

    let rows: Vec<(u64, Vec<f32>)> = (1..=5u64).map(|i| (i, synth_vec(i as f32))).collect();
    v.ingest_vectors("Doc", "embedding", &rows).unwrap();

    // Ask for a far larger pool than the index holds: rerank must return all
    // 5 (no panic, no drops), sorted by exact distance. The query equals
    // id 2's vector, so id 2 (cosine distance 0) must rank first.
    let reranked = v
        .search_vector("Doc", "embedding", &synth_vec(2.0), 100, 200, true, None)
        .unwrap();
    assert_eq!(reranked.len(), 5);
    assert_eq!(reranked[0].object_id, 2, "exact nearest to query(seed=2) is id 2");
}

// --- @index SDL directive → per-index config (Knob A) ---

/// Config used by tests that exercise the cross-encoder path: `On` plus a
/// `MockEmbedder`/`MockReranker` pre-injected via `inject_mocks` (which
/// bypasses the loaders entirely), so the `model` name here is never
/// actually looked up against `DEFAULT_RERANKER_MODEL`.
fn cross_encoder_on_config() -> VectorizerConfig {
    VectorizerConfig {
        cross_encoder: CrossEncoder::On { model: "mock".into() },
        ..VectorizerConfig::default()
    }
}

#[test]
fn filtered_text_search_keeps_textless_candidate_via_append() {
    let dir = tempfile::tempdir().unwrap();
    let (storage, schema, type_ids, field_ids) = vectorize_setup(dir.path());
    let v = Vectorizer::with_config(
        Arc::clone(&storage),
        schema,
        type_ids,
        field_ids,
        cross_encoder_on_config(),
    )
    .unwrap();

    // ids 1,2,3 all get vectors; only 1 and 2 get source text. id 3 has a
    // vector but NO body → invisible to the cross-encoder.
    let rows = vec![
        (1u64, vec![1.0f32, 0.0, 0.0, 0.0]),
        (2, vec![0.0, 1.0, 0.0, 0.0]),
        (3, vec![0.0, 0.0, 1.0, 0.0]),
    ];
    v.ingest_vectors("Doc", "embedding", &rows).unwrap();
    store_object(&storage, 1, 1, "first doc");
    store_object(&storage, 1, 2, "second doc");
    // id 3: intentionally no object/body.

    inject_mocks(&v, vec![1.0, 0.0, 0.0, 0.0]);

    let restrict: HashSet<u64> = [1, 2, 3].into_iter().collect();
    let got = v
        .search_text("Doc", "embedding", "q", 3, 64, false, Some(&restrict))
        .unwrap();

    let ids: HashSet<u64> = got.iter().map(|h| h.object_id).collect();
    // Without the append-fill, the cross-encoder would drop id 3 (no text)
    // and return only {1,2}. The result must still contain the textless
    // member, so a reranked result never under-fills.
    assert_eq!(
        ids, restrict,
        "textless candidate (id 3) must be appended, not dropped"
    );
}

#[test]
fn filtered_text_search_runs_cross_encoder_over_brute_candidates() {
    let dir = tempfile::tempdir().unwrap();
    let (storage, schema, type_ids, field_ids) = vectorize_setup(dir.path());
    let v = Vectorizer::with_config(
        Arc::clone(&storage),
        schema,
        type_ids,
        field_ids,
        cross_encoder_on_config(),
    )
    .unwrap();

    let rows = vec![
        (1u64, vec![1.0f32, 0.0, 0.0, 0.0]),
        (2, vec![0.0, 1.0, 0.0, 0.0]),
        (3, vec![0.0, 0.0, 1.0, 0.0]),
        (4, vec![0.0, 0.0, 0.0, 1.0]),
    ];
    v.ingest_vectors("Doc", "embedding", &rows).unwrap();
    for (id, _) in &rows {
        store_object(&storage, 1, *id, &format!("doc {id}"));
    }
    inject_mocks(&v, vec![1.0, 0.0, 0.0, 0.0]);

    // Restrict to a selective subset; the cross-encoder ranks exactly those.
    let restrict: HashSet<u64> = [2, 4].into_iter().collect();
    let got = v
        .search_text("Doc", "embedding", "q", 5, 64, false, Some(&restrict))
        .unwrap();
    let ids: HashSet<u64> = got.iter().map(|h| h.object_id).collect();
    assert_eq!(ids, restrict, "filtered text search returns the filter's members");
}

/// Regression test for the bug this config was added to fix: with the
/// default `CrossEncoder::Off`, `search_text` must never attempt to load
/// or run the cross-encoder — previously it ran unconditionally (gated
/// only by an env var), so `search_text(..., exact_rescore: false, ...)`
/// still downloaded and ran the ~280MB reranker model.
#[test]
fn cross_encoder_off_by_default_never_loads_reranker() {
    let dir = tempfile::tempdir().unwrap();
    let (storage, schema, type_ids, field_ids) = vectorize_setup(dir.path());
    let v = Vectorizer::new(Arc::clone(&storage), schema, type_ids, field_ids).unwrap();
    assert_eq!(v.config().cross_encoder, CrossEncoder::Off, "Off must be the default");

    let rows = vec![(1u64, vec![1.0f32, 0.0, 0.0, 0.0]), (2, vec![0.0, 1.0, 0.0, 0.0])];
    v.ingest_vectors("Doc", "embedding", &rows).unwrap();
    for (id, _) in &rows {
        store_object(&storage, 1, *id, &format!("doc {id}"));
    }
    // Only the embedder is injected, not the reranker — if search_text
    // tried the cross-encoder path it would fall through to the REAL
    // (network) loader, which this test would rather fail loudly on
    // than silently succeed via a mock.
    v.embedders
        .lock()
        .insert("mock".into(), Box::new(MockEmbedder { vec: vec![1.0, 0.0, 0.0, 0.0] }));

    let got = v
        .search_text("Doc", "embedding", "q", 2, 64, false, None)
        .unwrap();
    assert!(
        got.iter().all(|h| h.rerank_score.is_none()),
        "CrossEncoder::Off must never attach a rerank score: {got:?}"
    );
    assert!(
        !v.reranker_loaded(),
        "the reranker must never be loaded while cross_encoder is Off"
    );
}

/// A reranked `search_text` result is a DIFFERENT ordering than plain
/// vector distance (`MockReranker` ranks by candidate order, i.e. the
/// reverse of the synthetic vectors' distance-from-query order below),
/// and every hit must carry a `rerank_score`, sorted strictly descending.
#[test]
fn cross_encoder_reranked_results_are_ordered_by_rerank_score_descending() {
    let dir = tempfile::tempdir().unwrap();
    let (storage, schema, type_ids, field_ids) = vectorize_setup(dir.path());
    let v = Vectorizer::with_config(
        Arc::clone(&storage),
        schema,
        type_ids,
        field_ids,
        cross_encoder_on_config(),
    )
    .unwrap();

    let rows = vec![
        (1u64, vec![1.0f32, 0.0, 0.0, 0.0]),
        (2, vec![0.0, 1.0, 0.0, 0.0]),
        (3, vec![0.0, 0.0, 1.0, 0.0]),
        (4, vec![0.0, 0.0, 0.0, 1.0]),
    ];
    v.ingest_vectors("Doc", "embedding", &rows).unwrap();
    for (id, _) in &rows {
        store_object(&storage, 1, *id, &format!("doc {id}"));
    }
    inject_mocks(&v, vec![1.0, 0.0, 0.0, 0.0]);

    let got = v
        .search_text("Doc", "embedding", "q", 4, 64, false, None)
        .unwrap();

    assert_eq!(got.len(), 4, "every candidate has source text, so all 4 are ranked");
    assert!(
        got.iter().all(|h| h.rerank_score.is_some()),
        "the cross-encoder ran, so every hit must carry a rerank score: {got:?}"
    );
    let scores: Vec<f32> = got.iter().map(|h| h.rerank_score.unwrap()).collect();
    let mut sorted_desc = scores.clone();
    sorted_desc.sort_by(|a, b| b.total_cmp(a));
    assert_eq!(
        scores, sorted_desc,
        "a cross-encoder-reranked result must be ordered by rerank_score descending: {got:?}"
    );
}

// --- Vectorizer hardening (issue #18): config knobs + fail-soft model load ---
//
// `embedder_loader` is a private, test-visible seam (same pattern as
// `embedders`/`reranker` above): production always resolves it to
// `default_embedder_loader()` (real `FastEmbedder::with_options`); these
// tests substitute a closure that fails a chosen number of times before
// "recovering", so the fail-soft retry logic is exercised deterministically
// and without touching the network.
