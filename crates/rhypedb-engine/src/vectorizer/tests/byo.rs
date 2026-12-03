//! Bring-your-own vectors: ingest, validation and rebuild.

use super::*;

fn byo_setup(
    dir: &std::path::Path,
) -> (Arc<LsmTree>, Schema, HashMap<String, u64>, HashMap<String, u64>) {
    // A BARE Vector field — no @vectorize, so no embedder is involved.
    let schema = parse_schema(
        r#"
        type Doc {
            embedding: Vector<4>
        }
        "#,
    )
    .unwrap();
    let storage = LsmTree::open(LsmConfig::new(dir)).unwrap();
    let mut type_ids = HashMap::new();
    type_ids.insert("Doc".into(), 1u64);
    let mut field_ids = HashMap::new();
    field_ids.insert("Doc.embedding".into(), 1u64);
    (storage, schema, type_ids, field_ids)
}

#[test]
fn byo_ingest_and_search_bare_vector_field() {
    let dir = tempfile::tempdir().unwrap();
    let (storage, schema, type_ids, field_ids) = byo_setup(dir.path());
    let v = Vectorizer::new(storage, schema, type_ids, field_ids).unwrap();

    // A bare Vector field gets an HNSW index even without @vectorize.
    v.ingest_vectors(
        "Doc",
        "embedding",
        &[
            (1, vec![1.0, 0.0, 0.0, 0.0]),
            (2, vec![0.0, 1.0, 0.0, 0.0]),
            (3, vec![0.0, 0.0, 1.0, 0.0]),
        ],
    )
    .unwrap();

    let results = v
        .search_vector("Doc", "embedding", &[0.9, 0.1, 0.0, 0.0], 1, 16, false, None)
        .unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!(
        results[0].object_id, 1,
        "nearest to [0.9,0.1,0,0] must be id 1, got {results:?}"
    );
    assert_eq!(
        v.get_state("Doc", 1, "embedding").unwrap(),
        VectorState::Indexed
    );
}

#[test]
fn byo_ingest_rebuilds_index_on_restart() {
    let dir = tempfile::tempdir().unwrap();
    let (storage, schema, type_ids, field_ids) = byo_setup(dir.path());
    {
        let v = Vectorizer::new(
            Arc::clone(&storage),
            schema.clone(),
            type_ids.clone(),
            field_ids.clone(),
        )
        .unwrap();
        v.ingest_vectors(
            "Doc",
            "embedding",
            &[(1, vec![1.0, 0.0, 0.0, 0.0]), (2, vec![0.0, 1.0, 0.0, 0.0])],
        )
        .unwrap();
    }
    // New vectorizer over the same storage: rebuild_indexes must restore the
    // index from the `v:` keys — no @vectorize, no embedder, no re-ingest.
    let v2 = Vectorizer::new(Arc::clone(&storage), schema, type_ids, field_ids).unwrap();
    let results = v2
        .search_vector("Doc", "embedding", &[0.1, 0.9, 0.0, 0.0], 1, 16, false, None)
        .unwrap();
    assert_eq!(
        results[0].object_id, 2,
        "after restart, nearest to [0.1,0.9,0,0] must be id 2, got {results:?}"
    );
}

#[test]
fn byo_ingest_rejects_dim_mismatch() {
    let dir = tempfile::tempdir().unwrap();
    let (storage, schema, type_ids, field_ids) = byo_setup(dir.path());
    let v = Vectorizer::new(storage, schema, type_ids, field_ids).unwrap();
    // Field is Vector<4>; a 3-dim vector must be rejected.
    assert!(
        v.ingest_vector("Doc", 1, "embedding", &[1.0, 0.0, 0.0]).is_err(),
        "3-dim vector into a Vector<4> field must error"
    );
}

#[test]
fn byo_batch_validates_all_dims_before_applying() {
    let dir = tempfile::tempdir().unwrap();
    let (storage, schema, type_ids, field_ids) = byo_setup(dir.path());
    let v = Vectorizer::new(storage, schema, type_ids, field_ids).unwrap();
    // Second row has the wrong dim — the whole batch is rejected up front,
    // with nothing partially applied.
    assert!(
        v.ingest_vectors(
            "Doc",
            "embedding",
            &[(1, vec![1.0, 0.0, 0.0, 0.0]), (2, vec![0.0, 1.0, 0.0])],
        )
        .is_err(),
        "batch with a bad-dim row must error"
    );
    let results = v
        .search_vector("Doc", "embedding", &[1.0, 0.0, 0.0, 0.0], 1, 16, false, None)
        .unwrap();
    assert!(
        results.is_empty(),
        "no rows should have been applied, got {results:?}"
    );
}

#[test]
fn byo_ingest_rejects_non_finite() {
    let dir = tempfile::tempdir().unwrap();
    let (storage, schema, type_ids, field_ids) = byo_setup(dir.path());
    let v = Vectorizer::new(storage, schema, type_ids, field_ids).unwrap();

    // Untrusted callers can supply NaN/inf — these must be rejected before
    // reaching the quantizer (inf would panic it; NaN would silently store
    // an all-zero vector), with nothing applied.
    assert!(
        v.ingest_vector("Doc", 1, "embedding", &[f32::INFINITY, 0.0, 0.0, 0.0])
            .is_err(),
        "an +inf component must be rejected"
    );
    assert!(
        v.ingest_vector("Doc", 2, "embedding", &[0.0, f32::NAN, 0.0, 0.0])
            .is_err(),
        "a NaN component must be rejected"
    );
    // Batch: one bad row rejects the whole batch, nothing applied.
    assert!(
        v.ingest_vectors(
            "Doc",
            "embedding",
            &[
                (1, vec![1.0, 0.0, 0.0, 0.0]),
                (2, vec![0.0, f32::NEG_INFINITY, 0.0, 0.0]),
            ],
        )
        .is_err(),
        "a batch containing a non-finite row must be rejected"
    );
    let results = v
        .search_vector("Doc", "embedding", &[1.0, 0.0, 0.0, 0.0], 1, 16, false, None)
        .unwrap();
    assert!(
        results.is_empty(),
        "no rows should have been applied after rejection, got {results:?}"
    );
}

// --- Full-precision rerank ---
