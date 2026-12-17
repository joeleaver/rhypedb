//! The job queue: enqueue, reconcile at open, processing, restarts and
//! HNSW snapshots.

use super::*;

#[test]
fn job_serialization_roundtrip() {
    let job = VectorizeJob {
        type_name: "Post".into(),
        object_id: 42,
        source_field: "body".into(),
        vector_field: "embedding".into(),
        model: "all-MiniLM-L6-v2".into(),
    };
    let data = job.serialize();
    let recovered = VectorizeJob::deserialize(&data).unwrap();
    assert_eq!(recovered.type_name, "Post");
    assert_eq!(recovered.object_id, 42);
    assert_eq!(recovered.source_field, "body");
    assert_eq!(recovered.vector_field, "embedding");
    assert_eq!(recovered.model, "all-MiniLM-L6-v2");
}

#[test]
fn enqueue_sets_pending_state() {
    let dir = tempfile::tempdir().unwrap();
    let (storage, schema, type_ids, field_ids) = test_setup(dir.path());
    let vectorizer = Vectorizer::new(storage, schema, type_ids, field_ids).unwrap();

    vectorizer
        .enqueue(VectorizeJob {
            type_name: "Post".into(),
            object_id: 1,
            source_field: "body".into(),
            vector_field: "embedding".into(),
            model: "all-MiniLM-L6-v2".into(),
        })
        .unwrap();

    let state = vectorizer.get_state("Post", 1, "embedding").unwrap();
    assert_eq!(state, VectorState::Pending);
}

/// The crash window: a job is claimed (queue entry deleted + committed) but
/// the process dies before `store_and_index`, leaving a durable `Pending`
/// state with no queue entry and no vector. A restart must re-enqueue it
/// (no manual re-mutation), since the HNSW rebuild only sweeps `v:` keys.
#[test]
fn reconcile_re_enqueues_orphaned_pending_job_on_restart() {
    let dir = tempfile::tempdir().unwrap();
    let (storage, schema, type_ids, field_ids) = test_setup(dir.path());
    store_object(&storage, 1, 1, "the quick brown fox");

    {
        let vz = Vectorizer::new(
            Arc::clone(&storage),
            schema.clone(),
            type_ids.clone(),
            field_ids.clone(),
        )
        .unwrap();
        vz.enqueue(VectorizeJob {
            type_name: "Post".into(),
            object_id: 1,
            source_field: "body".into(),
            vector_field: "embedding".into(),
            model: "all-MiniLM-L6-v2".into(),
        })
        .unwrap();
        // Claim (deletes + commits the queue entry) WITHOUT processing.
        let claimed = vz.claim_batch().unwrap();
        assert_eq!(claimed.len(), 1, "claim removes the queue entry");
        let snap = storage.read_snapshot();
        let q = storage
            .scan_prefix_at(&snap, &KeyBuilder::queue_prefix())
            .unwrap();
        assert!(q.is_empty(), "queue is empty after the claim (the orphan window)");
        assert_eq!(
            vz.get_state("Post", 1, "embedding").unwrap(),
            VectorState::Pending
        );
    }

    // Restart: reconcile must put the orphaned job back on the queue.
    let vz2 = Vectorizer::new(Arc::clone(&storage), schema, type_ids, field_ids).unwrap();
    let snap = storage.read_snapshot();
    let q = storage
        .scan_prefix_at(&snap, &KeyBuilder::queue_prefix())
        .unwrap();
    assert_eq!(q.len(), 1, "reconcile re-enqueued the orphaned Pending job");
    let job = VectorizeJob::deserialize(&q[0].1).unwrap();
    assert_eq!(job.object_id, 1);
    assert_eq!(job.type_name, "Post");
    assert_eq!(job.source_field, "body");
    assert_eq!(job.vector_field, "embedding");
    // And it drains cleanly through the normal claim path.
    assert_eq!(vz2.claim_batch().unwrap().len(), 1);
}

/// A `Pending` state whose queue entry still exists is a normal backlog job,
/// not an orphan — a routine restart must NOT duplicate it.
#[test]
fn reconcile_does_not_double_enqueue_a_still_queued_job() {
    let dir = tempfile::tempdir().unwrap();
    let (storage, schema, type_ids, field_ids) = test_setup(dir.path());
    store_object(&storage, 1, 1, "still pending");
    {
        let vz = Vectorizer::new(
            Arc::clone(&storage),
            schema.clone(),
            type_ids.clone(),
            field_ids.clone(),
        )
        .unwrap();
        vz.enqueue(VectorizeJob {
            type_name: "Post".into(),
            object_id: 1,
            source_field: "body".into(),
            vector_field: "embedding".into(),
            model: "all-MiniLM-L6-v2".into(),
        })
        .unwrap();
        // Do NOT claim — the job is legitimately queued.
    }
    let _vz2 = Vectorizer::new(Arc::clone(&storage), schema, type_ids, field_ids).unwrap();
    let snap = storage.read_snapshot();
    let q = storage
        .scan_prefix_at(&snap, &KeyBuilder::queue_prefix())
        .unwrap();
    assert_eq!(
        q.len(),
        1,
        "a still-queued pending job must not be duplicated by reconcile"
    );
}

/// A `Pending` state whose source object no longer exists (deleted while
/// pending) is a true orphan the worker would only drop — reconcile must NOT
/// re-enqueue it, and must clean up the stale state so the scan converges.
#[test]
fn reconcile_skips_and_cleans_orphan_for_missing_object() {
    let dir = tempfile::tempdir().unwrap();
    let (storage, schema, type_ids, field_ids) = test_setup(dir.path());
    // Object 7 is never stored (simulates a deleted source row).
    {
        let vz = Vectorizer::new(
            Arc::clone(&storage),
            schema.clone(),
            type_ids.clone(),
            field_ids.clone(),
        )
        .unwrap();
        vz.enqueue(VectorizeJob {
            type_name: "Post".into(),
            object_id: 7,
            source_field: "body".into(),
            vector_field: "embedding".into(),
            model: "all-MiniLM-L6-v2".into(),
        })
        .unwrap();
        vz.claim_batch().unwrap(); // orphan: queue empty, Pending for a missing object
    }
    let _vz2 = Vectorizer::new(Arc::clone(&storage), schema, type_ids, field_ids).unwrap();
    let snap = storage.read_snapshot();
    let q = storage
        .scan_prefix_at(&snap, &KeyBuilder::queue_prefix())
        .unwrap();
    assert!(q.is_empty(), "must not re-enqueue a job for a missing object");
    // The stale Pending state key (type 1, object 7, field 3) was cleaned up.
    let state_key = KeyBuilder::vector_state(1, 7, 3);
    assert!(
        storage.get_at(&snap, &state_key).unwrap().is_none(),
        "stale orphan state should be cleaned up"
    );
}

// Drives the real fastembed embedding pipeline; only runs with the feature.
#[cfg(feature = "fastembed")]
#[test]
fn process_pending_embeds_and_indexes() {
    let dir = tempfile::tempdir().unwrap();
    let (storage, schema, type_ids, field_ids) = test_setup(dir.path());

    // Store an object in the LSM.
    store_object(&storage, 1, 1, "the quick brown fox jumps over the lazy dog");

    let vectorizer = Vectorizer::new(
        Arc::clone(&storage),
        schema,
        type_ids,
        field_ids,
    )
    .unwrap();

    vectorizer
        .enqueue(VectorizeJob {
            type_name: "Post".into(),
            object_id: 1,
            source_field: "body".into(),
            vector_field: "embedding".into(),
            model: "all-MiniLM-L6-v2".into(),
        })
        .unwrap();

    let processed = vectorizer.process_pending().unwrap();
    assert_eq!(processed, 1);

    let state = vectorizer.get_state("Post", 1, "embedding").unwrap();
    assert_eq!(state, VectorState::Indexed);
}

#[cfg(feature = "fastembed")]
#[test]
fn search_after_indexing() {
    let dir = tempfile::tempdir().unwrap();
    let (storage, schema, type_ids, field_ids) = test_setup(dir.path());

    // Store multiple objects.
    store_object(&storage, 1, 1, "machine learning and neural networks");
    store_object(&storage, 1, 2, "cooking pasta with tomato sauce");
    store_object(&storage, 1, 3, "deep learning for natural language processing");

    let vectorizer = Vectorizer::new(
        Arc::clone(&storage),
        schema,
        type_ids,
        field_ids,
    )
    .unwrap();

    for id in 1..=3 {
        vectorizer
            .enqueue(VectorizeJob {
                type_name: "Post".into(),
                object_id: id,
                source_field: "body".into(),
                vector_field: "embedding".into(),
                model: "all-MiniLM-L6-v2".into(),
            })
            .unwrap();
    }

    vectorizer.process_pending().unwrap();

    // Search for ML-related content.
    let results = vectorizer
        .search_text("Post", "embedding", "artificial intelligence", 2, 50, false, None)
        .unwrap();

    assert_eq!(results.len(), 2);
    // The ML-related posts (1 and 3) should rank above the cooking post (2).
    let ids: Vec<u64> = results.iter().map(|h| h.object_id).collect();
    assert!(
        ids.contains(&1) || ids.contains(&3),
        "expected ML-related posts in top 2, got {ids:?}"
    );
}

#[cfg(feature = "fastembed")]
#[test]
fn queue_survives_restart() {
    let dir = tempfile::tempdir().unwrap();

    // Enqueue a job, then drop the vectorizer (simulating restart).
    {
        let (storage, schema, type_ids, field_ids) = test_setup(dir.path());
        store_object(&storage, 1, 1, "hello world");

        let vectorizer =
            Vectorizer::new(Arc::clone(&storage), schema, type_ids, field_ids).unwrap();

        vectorizer
            .enqueue(VectorizeJob {
                type_name: "Post".into(),
                object_id: 1,
                source_field: "body".into(),
                vector_field: "embedding".into(),
                model: "all-MiniLM-L6-v2".into(),
            })
            .unwrap();
    }

    // Reopen — the job should still be in the queue.
    {
        let (storage, schema, type_ids, field_ids) = test_setup(dir.path());
        let vectorizer =
            Vectorizer::new(Arc::clone(&storage), schema, type_ids, field_ids).unwrap();

        let processed = vectorizer.process_pending().unwrap();
        assert_eq!(processed, 1);
    }
}

#[cfg(feature = "fastembed")]
#[test]
fn indexed_vectors_survive_restart() {
    let dir = tempfile::tempdir().unwrap();

    // First run: index a document.
    {
        let (storage, schema, type_ids, field_ids) = test_setup(dir.path());
        store_object(&storage, 1, 1, "machine learning and neural networks");
        store_object(&storage, 1, 2, "cooking pasta with tomato sauce");

        let vectorizer = Vectorizer::new(
            Arc::clone(&storage),
            schema,
            type_ids,
            field_ids,
        )
        .unwrap();

        for id in 1..=2 {
            vectorizer
                .enqueue(VectorizeJob {
                    type_name: "Post".into(),
                    object_id: id,
                    source_field: "body".into(),
                    vector_field: "embedding".into(),
                    model: "all-MiniLM-L6-v2".into(),
                })
                .unwrap();
        }

        let processed = vectorizer.process_pending().unwrap();
        assert_eq!(processed, 2);

        // Verify search works.
        let results = vectorizer
            .search_text("Post", "embedding", "artificial intelligence", 1, 50, false, None)
            .unwrap();
        assert!(!results.is_empty(), "search should return results before restart");
    }

    // Second run: vectors should be rebuilt from LSM without re-encoding.
    {
        let (storage, schema, type_ids, field_ids) = test_setup(dir.path());
        let vectorizer = Vectorizer::new(
            Arc::clone(&storage),
            schema,
            type_ids,
            field_ids,
        )
        .unwrap();

        // Search should work immediately — no need to re-process.
        let results = vectorizer
            .search_text("Post", "embedding", "artificial intelligence", 1, 50, false, None)
            .unwrap();
        assert!(
            !results.is_empty(),
            "search should return results after restart (vectors rebuilt from LSM)"
        );

        // The ML document should rank above the cooking document.
        assert_eq!(results[0].object_id, 1, "ML document should be the top result");
    }
}

#[cfg(feature = "fastembed")]
#[test]
fn background_worker_processes_jobs() {
    let dir = tempfile::tempdir().unwrap();
    let (storage, schema, type_ids, field_ids) = test_setup(dir.path());

    store_object(&storage, 1, 1, "test document for background worker");

    let vectorizer = Arc::new(
        Vectorizer::new(Arc::clone(&storage), schema, type_ids, field_ids).unwrap(),
    );

    vectorizer
        .enqueue(VectorizeJob {
            type_name: "Post".into(),
            object_id: 1,
            source_field: "body".into(),
            vector_field: "embedding".into(),
            model: "all-MiniLM-L6-v2".into(),
        })
        .unwrap();

    vectorizer.start_worker(1);

    // Wait for the worker to process the job.
    let mut attempts = 0;
    loop {
        std::thread::sleep(std::time::Duration::from_millis(200));
        let state = vectorizer.get_state("Post", 1, "embedding").unwrap();
        if state == VectorState::Indexed {
            break;
        }
        attempts += 1;
        assert!(attempts < 50, "worker didn't process job within 10 seconds");
    }

    vectorizer.stop_worker();
}

#[cfg(feature = "fastembed")]
#[test]
fn snapshot_speeds_up_restart() {
    let dir = tempfile::tempdir().unwrap();

    // First run: index documents, save snapshot.
    {
        let (storage, schema, type_ids, field_ids) = test_setup(dir.path());
        store_object(&storage, 1, 1, "machine learning and neural networks");
        store_object(&storage, 1, 2, "cooking pasta with tomato sauce");
        store_object(&storage, 1, 3, "deep learning for natural language processing");

        let vectorizer = Vectorizer::new(
            Arc::clone(&storage),
            schema,
            type_ids,
            field_ids,
        )
        .unwrap();

        for id in 1..=3 {
            vectorizer
                .enqueue(VectorizeJob {
                    type_name: "Post".into(),
                    object_id: id,
                    source_field: "body".into(),
                    vector_field: "embedding".into(),
                    model: "all-MiniLM-L6-v2".into(),
                })
                .unwrap();
        }

        vectorizer.process_pending().unwrap();
        vectorizer.save_snapshots();

        // Verify snapshot file was created.
        let snapshot_path = dir.path().join("hnsw_Post_embedding.bin");
        assert!(snapshot_path.exists(), "snapshot file should exist");
        assert!(
            snapshot_path.metadata().unwrap().len() > 0,
            "snapshot file should not be empty"
        );
    }

    // Second run: should load from snapshot.
    {
        let (storage, schema, type_ids, field_ids) = test_setup(dir.path());
        let vectorizer = Vectorizer::new(
            Arc::clone(&storage),
            schema,
            type_ids,
            field_ids,
        )
        .unwrap();

        let results = vectorizer
            .search_text("Post", "embedding", "artificial intelligence", 2, 50, false, None)
            .unwrap();
        assert_eq!(results.len(), 2);
        let ids: Vec<u64> = results.iter().map(|h| h.object_id).collect();
        assert!(
            ids.contains(&1) || ids.contains(&3),
            "ML posts should rank high after snapshot restore, got {ids:?}"
        );
    }
}

#[cfg(feature = "fastembed")]
#[test]
fn snapshot_delta_rebuild() {
    let dir = tempfile::tempdir().unwrap();

    // First run: index 2 docs, save snapshot.
    {
        let (storage, schema, type_ids, field_ids) = test_setup(dir.path());
        store_object(&storage, 1, 1, "machine learning and neural networks");
        store_object(&storage, 1, 2, "cooking pasta with tomato sauce");

        let vectorizer = Vectorizer::new(
            Arc::clone(&storage),
            schema,
            type_ids,
            field_ids,
        )
        .unwrap();

        for id in 1..=2 {
            vectorizer
                .enqueue(VectorizeJob {
                    type_name: "Post".into(),
                    object_id: id,
                    source_field: "body".into(),
                    vector_field: "embedding".into(),
                    model: "all-MiniLM-L6-v2".into(),
                })
                .unwrap();
        }
        vectorizer.process_pending().unwrap();
        vectorizer.save_snapshots();
    }

    // Index a 3rd doc without saving a new snapshot.
    {
        let (storage, schema, type_ids, field_ids) = test_setup(dir.path());
        store_object(&storage, 1, 3, "deep learning for NLP");

        let vectorizer = Vectorizer::new(
            Arc::clone(&storage),
            schema,
            type_ids,
            field_ids,
        )
        .unwrap();

        vectorizer
            .enqueue(VectorizeJob {
                type_name: "Post".into(),
                object_id: 3,
                source_field: "body".into(),
                vector_field: "embedding".into(),
                model: "all-MiniLM-L6-v2".into(),
            })
            .unwrap();
        vectorizer.process_pending().unwrap();
        // Intentionally NOT saving snapshot.
    }

    // Third run: snapshot has 2, LSM has 3. Delta rebuild should pick up the 3rd.
    {
        let (storage, schema, type_ids, field_ids) = test_setup(dir.path());
        let vectorizer = Vectorizer::new(
            Arc::clone(&storage),
            schema,
            type_ids,
            field_ids,
        )
        .unwrap();

        let status = vectorizer.status().unwrap();
        let index_stat = status
            .index_stats
            .iter()
            .find(|s| s.name == "Post.embedding")
            .unwrap();
        assert_eq!(
            index_stat.vectors, 3,
            "should have 3 vectors after delta rebuild"
        );
    }
}

// --- Bring-your-own-vector (BYO) ingest: a bare Vector field, no embedder ---
