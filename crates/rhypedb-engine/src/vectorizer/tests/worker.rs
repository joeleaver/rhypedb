//! Model-load failures and retry backoff, and the claim cursor.

use super::*;

/// A config whose model-load backoff never delays, for tests that want
/// the very next load attempt to be permitted immediately.
fn no_backoff_config() -> VectorizerConfig {
    VectorizerConfig {
        model_retry_initial: Duration::ZERO,
        model_retry_max: Duration::ZERO,
        ..VectorizerConfig::default()
    }
}

/// A `FailingLoader`: fails the first `fail_times` calls with
/// `EmbedError::Unavailable`, then returns a `MockEmbedder` on every call
/// after that.
fn failing_then_ok_loader(fail_times: usize, vec: Vec<f32>) -> Box<EmbedderLoader> {
    let calls = std::sync::atomic::AtomicUsize::new(0);
    Box::new(move |_model_name: &str, _options: &rhypedb_embed::EmbedOptions| {
        let call = calls.fetch_add(1, Ordering::SeqCst);
        if call < fail_times {
            Err(rhypedb_embed::EmbedError::Unavailable(format!(
                "simulated model load failure {}/{fail_times}",
                call + 1
            )))
        } else {
            Ok(Box::new(MockEmbedder { vec: vec.clone() }) as Box<dyn Embedder>)
        }
    })
}

/// A `FailingLoader` that never recovers.
fn always_failing_loader() -> Box<EmbedderLoader> {
    Box::new(|_model_name: &str, _options: &rhypedb_embed::EmbedOptions| {
        Err(rhypedb_embed::EmbedError::Unavailable(
            "simulated: this model can never load".into(),
        ))
    })
}

#[test]
fn model_load_failure_reenqueues_jobs_and_recovers_on_retry() {
    let dir = tempfile::tempdir().unwrap();
    let (storage, schema, type_ids, field_ids) = vectorize_setup(dir.path());
    let v = Vectorizer::with_config(
        Arc::clone(&storage),
        schema,
        type_ids,
        field_ids,
        no_backoff_config(),
    )
    .unwrap();

    store_object(&storage, 1, 1, "doc one");
    v.enqueue(VectorizeJob {
        type_name: "Doc".into(),
        object_id: 1,
        source_field: "body".into(),
        vector_field: "embedding".into(),
        model: "mock".into(),
    })
    .unwrap();

    // Fail the first load attempt only.
    *v.embedder_loader.lock() = failing_then_ok_loader(1, vec![1.0, 0.0, 0.0, 0.0]);

    // First attempt: the load fails. The job must be re-enqueued (left
    // Pending), NOT marked Failed — the model is at fault, not the input.
    // And the caller is TOLD (not handed an `Ok(0)` indistinguishable from
    // an empty queue).
    let err = v.process_pending().unwrap_err();
    assert!(
        matches!(err, crate::EngineError::ModelUnavailable(_)),
        "nothing embeds while the model is unavailable, and the caller must \
         be able to tell: {err:?}"
    );
    assert!(v.model_error().is_some(), "a load failure must set model_error");
    assert!(!v.model_loaded(), "no model has loaded successfully yet");
    assert_eq!(
        v.get_state("Doc", 1, "embedding").unwrap(),
        VectorState::Pending,
        "a model-load failure must leave the job Pending, not Failed"
    );
    assert_eq!(
        v.status().unwrap().pending,
        1,
        "the re-enqueued job must still be visible on the queue"
    );

    // Second attempt: the loader "recovers" — the re-enqueued job embeds,
    // and model_error clears.
    let processed = v.process_pending().unwrap();
    assert_eq!(processed, 1);
    assert!(v.model_error().is_none(), "a later success must clear model_error");
    assert!(v.model_loaded());
    assert_eq!(v.get_state("Doc", 1, "embedding").unwrap(), VectorState::Indexed);
}

#[test]
fn claim_batch_honours_configured_batch_size() {
    let dir = tempfile::tempdir().unwrap();
    let (storage, schema, type_ids, field_ids) = vectorize_setup(dir.path());
    // A NON-default size, so this proves the configured value is what
    // `claim_batch` uses (32 is the default and would pass vacuously).
    let config = VectorizerConfig {
        batch_size: 7,
        ..VectorizerConfig::default()
    };
    assert_ne!(config.batch_size, VectorizerConfig::default().batch_size);
    let v = Vectorizer::with_config(Arc::clone(&storage), schema, type_ids, field_ids, config)
        .unwrap();
    assert_eq!(v.config().batch_size, 7);
    inject_mocks(&v, vec![1.0, 0.0, 0.0, 0.0]);

    for id in 1..=100u64 {
        store_object(&storage, 1, id, &format!("doc {id}"));
        v.enqueue(VectorizeJob {
            type_name: "Doc".into(),
            object_id: id,
            source_field: "body".into(),
            vector_field: "embedding".into(),
            model: "mock".into(),
        })
        .unwrap();
    }
    assert_eq!(v.status().unwrap().pending, 100);

    let processed = v.process_pending().unwrap();
    assert_eq!(processed, 7, "claim_batch must claim exactly config.batch_size jobs");
    assert_eq!(v.status().unwrap().pending, 93, "the rest stay queued for the next claim");
}

/// The worker's backoff is keyed on whether THIS batch hit a model-load
/// failure, not on the aggregate `model_error` flag. Here `model_error`
/// is in effect (a failed query-path load) but the batch's model is
/// already cached, so the batch embeds normally and must NOT report a
/// load failure — otherwise a healthy model's backfill would sleep up to
/// `model_retry_max` after every batch.
#[test]
fn cached_embedder_batch_does_not_report_load_failure_while_model_error_set() {
    let dir = tempfile::tempdir().unwrap();
    let (storage, schema, type_ids, field_ids) = vectorize_setup(dir.path());
    let v = Vectorizer::new(Arc::clone(&storage), schema, type_ids, field_ids).unwrap();

    // "mock" is cached; any OTHER model can never load.
    inject_mocks(&v, vec![1.0, 0.0, 0.0, 0.0]);
    *v.embedder_loader.lock() = always_failing_loader();
    let mut scratch = HashMap::new();
    assert!(v.get_or_load_embedder(&mut scratch, "other-model").is_err());
    assert!(v.model_error().is_some(), "precondition: aggregate flag is set");

    store_object(&storage, 1, 1, "doc one");
    v.enqueue(VectorizeJob {
        type_name: "Doc".into(),
        object_id: 1,
        source_field: "body".into(),
        vector_field: "embedding".into(),
        model: "mock".into(),
    })
    .unwrap();

    let batch = v.claim_batch().unwrap();
    let outcome = v.process_batch(batch).unwrap();
    assert_eq!(outcome.processed, 1);
    assert!(
        !outcome.model_load_failed,
        "a batch served from the cached embedder must not trigger the backoff"
    );
    assert_eq!(v.get_state("Doc", 1, "embedding").unwrap(), VectorState::Indexed);

    // And the converse: a batch whose model genuinely can't load reports it.
    store_object(&storage, 1, 2, "doc two");
    v.enqueue(VectorizeJob {
        type_name: "Doc".into(),
        object_id: 2,
        source_field: "body".into(),
        vector_field: "embedding".into(),
        model: "other-model".into(),
    })
    .unwrap();
    let batch = v.claim_batch().unwrap();
    let outcome = v.process_batch(batch).unwrap();
    assert_eq!(outcome.processed, 0);
    assert!(outcome.model_load_failed);
    assert_eq!(v.get_state("Doc", 2, "embedding").unwrap(), VectorState::Pending);
}

/// After a load failure, the next attempt is refused WITHOUT calling the
/// loader until the backoff elapses — on the query path too, so a
/// `.similar` while the model is known-bad doesn't re-run a download
/// under the shared embedders lock on every call.
#[test]
fn model_load_retry_is_gated_by_backoff_on_query_path() {
    let dir = tempfile::tempdir().unwrap();
    let (storage, schema, type_ids, field_ids) = vectorize_setup(dir.path());
    let config = VectorizerConfig {
        model_retry_initial: Duration::from_secs(60),
        model_retry_max: Duration::from_secs(60),
        ..VectorizerConfig::default()
    };
    let v = Vectorizer::with_config(Arc::clone(&storage), schema, type_ids, field_ids, config)
        .unwrap();

    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let counted = Arc::clone(&calls);
    *v.embedder_loader.lock() =
        Box::new(move |_m: &str, _o: &rhypedb_embed::EmbedOptions| {
            counted.fetch_add(1, Ordering::SeqCst);
            Err(rhypedb_embed::EmbedError::Unavailable("simulated".into()))
        });

    for _ in 0..3 {
        let err = v
            .search_text("Doc", "embedding", "q", 5, 64, false, None)
            .unwrap_err();
        assert!(matches!(err, crate::EngineError::ModelUnavailable(_)), "{err:?}");
    }
    assert_eq!(
        calls.load(Ordering::SeqCst),
        1,
        "only the FIRST query may attempt the load; the rest are refused by the backoff gate"
    );
    assert!(v.time_until_next_retry() > Duration::ZERO);
    let msg = v.model_error().unwrap();
    assert!(msg.contains("simulated"), "gate keeps the original failure message: {msg}");
}

/// `claim_batch` seeks from a cursor past already-claimed (tombstoned)
/// entries. Draining a queue in small batches must yield every job exactly
/// once, in id order — including across a reopen, where the cursor
/// restarts at 0 above a run of tombstones (the full-scan fallback).
#[test]
fn claim_batch_drains_in_order_across_tombstones_and_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let (storage, schema, type_ids, field_ids) = vectorize_setup(dir.path());
    let config = VectorizerConfig { batch_size: 7, ..VectorizerConfig::default() };
    let v = Vectorizer::with_config(
        Arc::clone(&storage),
        schema.clone(),
        type_ids.clone(),
        field_ids.clone(),
        config.clone(),
    )
    .unwrap();
    for id in 1..=50u64 {
        v.enqueue(VectorizeJob {
            type_name: "Doc".into(),
            object_id: id,
            source_field: "body".into(),
            vector_field: "embedding".into(),
            model: "mock".into(),
        })
        .unwrap();
    }

    let mut claimed: Vec<u64> = Vec::new();
    // Claim 3 batches (21 jobs) on the first instance...
    for _ in 0..3 {
        let b = v.claim_batch().unwrap();
        assert_eq!(b.len(), 7);
        claimed.extend(b.iter().map(|(_, oid)| *oid));
    }
    drop(v);

    // ...then reopen: the new instance's cursor starts at 0, below 21
    // tombstones, and must still find the remaining 29 live entries.
    let v2 = Vectorizer::with_config(Arc::clone(&storage), schema, type_ids, field_ids, config)
        .unwrap();
    loop {
        let b = v2.claim_batch().unwrap();
        if b.is_empty() {
            break;
        }
        claimed.extend(b.iter().map(|(_, oid)| *oid));
    }
    assert_eq!(claimed, (1..=50u64).collect::<Vec<_>>(), "every job once, in order");
    assert!(v2.claim_batch().unwrap().is_empty());
}

/// An enqueue that has allocated ids but not committed must hold the
/// claim cursor back: otherwise a claim whose snapshot predates that
/// commit would scan the window empty and skip it for good.
#[test]
fn claim_batch_never_passes_an_inflight_enqueue() {
    let dir = tempfile::tempdir().unwrap();
    let (storage, schema, type_ids, field_ids) = vectorize_setup(dir.path());
    let v = Vectorizer::new(Arc::clone(&storage), schema, type_ids, field_ids).unwrap();
    let job = |id: u64| VectorizeJob {
        type_name: "Doc".into(),
        object_id: id,
        source_field: "body".into(),
        vector_field: "embedding".into(),
        model: "mock".into(),
    };
    v.enqueue(job(1)).unwrap();
    v.enqueue(job(2)).unwrap();

    // Simulate a foreground enqueue that allocated id 3 but has not yet
    // committed, then more enqueues that DID commit after it.
    let inflight_id = {
        let mut inflight = v.inflight_enqueues.lock();
        let id = v.next_job_id.fetch_add(1, Ordering::SeqCst);
        inflight.insert(id);
        id
    };
    v.enqueue(job(4)).unwrap();
    v.enqueue(job(5)).unwrap();

    // The claim sees 1 and 2 (committed, below the in-flight id)...
    let got: Vec<u64> = v.claim_batch().unwrap().iter().map(|(_, o)| *o).collect();
    assert_eq!(got, vec![1, 2]);
    // ...and must not have advanced past the in-flight id, even though 4
    // and 5 are committed beyond it.
    assert!(
        v.claim_cursor.load(Ordering::SeqCst) <= inflight_id,
        "cursor {} passed in-flight id {inflight_id}",
        v.claim_cursor.load(Ordering::SeqCst)
    );
    let got: Vec<u64> = v.claim_batch().unwrap().iter().map(|(_, o)| *o).collect();
    assert!(got.is_empty(), "nothing claimable yet: {got:?}");

    // The in-flight enqueue lands (out of id order w.r.t. 4 and 5).
    let mut txn = storage.begin_txn();
    storage.put(&mut txn, &KeyBuilder::queue_entry(inflight_id), job(3).serialize()).unwrap();
    storage.commit(&mut txn).unwrap();
    v.inflight_enqueues.lock().remove(&inflight_id);

    let got: Vec<u64> = v.claim_batch().unwrap().iter().map(|(_, o)| *o).collect();
    assert_eq!(got, vec![3, 4, 5], "late commit is claimed, in id order, nothing lost");
}

/// A claimed job whose object was deleted in the meantime must not stay
/// `Pending` (invisible, no queue row) until the next open: the batch
/// clears its state, and the surviving jobs in the same batch are
/// embedded with THEIR OWN text (no misalignment).
#[test]
fn deleted_object_mid_batch_clears_pending_state_and_keeps_neighbours_aligned() {
    let dir = tempfile::tempdir().unwrap();
    let (storage, schema, type_ids, field_ids) = vectorize_setup(dir.path());
    let v = Vectorizer::new(Arc::clone(&storage), schema, type_ids, field_ids).unwrap();
    let job = |id: u64| VectorizeJob {
        type_name: "Doc".into(),
        object_id: id,
        source_field: "body".into(),
        vector_field: "embedding".into(),
        model: "mock".into(),
    };
    for id in 1..=3u64 {
        store_object(&storage, 1, id, &format!("doc {id}"));
        v.enqueue(job(id)).unwrap();
    }
    // Object 2 disappears after enqueue, before the claim.
    let mut txn = storage.begin_txn();
    storage.delete(&mut txn, &KeyBuilder::object(1, 2)).unwrap();
    storage.commit(&mut txn).unwrap();

    // The embedder returns a vector that encodes which TEXT it saw, so a
    // shifted pairing would be visible in the stored vectors.
    struct TextEchoEmbedder;
    impl Embedder for TextEchoEmbedder {
        fn embed(&mut self, texts: &[&str]) -> rhypedb_embed::EmbedResult<Vec<Vec<f32>>> {
            // One-hot on the document number: distinct DIRECTIONS, so the
            // cosine index can tell them apart (scaled copies of one axis
            // would all be cosine-distance 0 from each other).
            Ok(texts
                .iter()
                .map(|t| {
                    let n: usize = t.trim_start_matches("doc ").parse().unwrap();
                    let mut v = vec![0.0; 4];
                    v[n - 1] = 1.0;
                    v
                })
                .collect())
        }
        fn dimensions(&self) -> usize {
            4
        }
        fn model_name(&self) -> &str {
            "mock"
        }
    }
    v.embedders.lock().insert("mock".into(), Box::new(TextEchoEmbedder));

    assert_eq!(v.process_pending().unwrap(), 2);
    assert_eq!(v.get_state("Doc", 1, "embedding").unwrap(), VectorState::Indexed);
    assert_eq!(v.get_state("Doc", 3, "embedding").unwrap(), VectorState::Indexed);
    // `get_state` reads a MISSING row as Pending, so check the row itself.
    let field_id = v.field_ids["Doc.embedding"];
    let row = storage
        .get_at(&storage.read_snapshot(), &KeyBuilder::vector_state(1, 2, field_id))
        .unwrap();
    assert!(row.is_none(), "the deleted object's Pending state must be cleared in-batch");
    // Neighbour alignment: object 3 holds the vector for "doc 3" (axis 2),
    // not "doc 2" (axis 1), and object 1 holds axis 0.
    for (axis, expect_id) in [(2usize, 3u64), (0, 1)] {
        let mut q = vec![0.0f32; 4];
        q[axis] = 1.0;
        let hits = v
            .search_vector("Doc", "embedding", &q, 1, 16, true, None)
            .unwrap();
        assert_eq!(hits[0].object_id, expect_id, "axis {axis}: {hits:?}");
        assert!(hits[0].distance.abs() < 1e-6, "exact self-match expected: {hits:?}");
    }
    assert_eq!(v.status().unwrap().pending, 0);
}

/// With several workers, only the FIRST to hit a failure pays a real load
/// attempt (and escalates the backoff once); the others are refused by
/// the gate without escalating — so N workers do not multiply the delay.
#[test]
fn gated_attempts_do_not_escalate_the_shared_backoff() {
    let dir = tempfile::tempdir().unwrap();
    let (storage, schema, type_ids, field_ids) = vectorize_setup(dir.path());
    let config = VectorizerConfig {
        model_retry_initial: Duration::from_secs(2),
        model_retry_max: Duration::from_secs(60),
        ..VectorizerConfig::default()
    };
    let v = Vectorizer::with_config(Arc::clone(&storage), schema, type_ids, field_ids, config)
        .unwrap();
    *v.embedder_loader.lock() = always_failing_loader();

    let mut scratch = HashMap::new();
    assert!(v.get_or_load_embedder(&mut scratch, "mock").is_err()); // real attempt
    assert_eq!(*v.next_retry_delay.lock(), Duration::from_secs(4), "escalated once");
    for _ in 0..4 {
        assert!(v.get_or_load_embedder(&mut scratch, "mock").is_err()); // gated
    }
    assert_eq!(
        *v.next_retry_delay.lock(),
        Duration::from_secs(4),
        "gated attempts (other workers / queries) must not escalate the shared backoff"
    );
}

#[test]
fn search_text_with_unloadable_model_returns_model_unavailable_not_panic() {
    let dir = tempfile::tempdir().unwrap();
    let (storage, schema, type_ids, field_ids) = vectorize_setup(dir.path());
    let v = Vectorizer::new(Arc::clone(&storage), schema, type_ids, field_ids).unwrap();

    // No embedder pre-injected, and the loader can never succeed.
    *v.embedder_loader.lock() = always_failing_loader();

    let err = v
        .search_text("Doc", "embedding", "q", 5, 64, false, None)
        .unwrap_err();
    assert!(
        matches!(err, crate::EngineError::ModelUnavailable(_)),
        "expected ModelUnavailable, got {err:?}"
    );
    assert!(v.model_error().is_some());
}
