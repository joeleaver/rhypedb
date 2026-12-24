//! The embedding worker: claiming queued jobs, embedding them, and the
//! background threads that drive it.

use super::*;

impl Vectorizer {
    /// Process pending jobs using the shared embedder (for single-threaded use / tests).
    /// Claim and embed one batch. Returns the number of jobs settled: objects
    /// indexed, plus jobs dropped because a newer job for the same object
    /// supersedes them (so a batch of only superseded jobs is not mistaken
    /// for an empty queue) — `Ok(0)` means the queue was empty. If the
    /// batch's model could not be loaded and NOTHING was indexed, returns `Err(ModelUnavailable)` (the
    /// jobs were re-enqueued, not lost) rather than an `Ok(0)` a host
    /// looping "until 0" could not tell apart from an empty queue — an
    /// embedded caller should back off (see `VectorizerConfig::model_retry_*`
    /// and [`Self::model_error`]) and try again later.
    pub fn process_pending(&self) -> EngineResult<usize> {
        let batch = self.claim_batch()?;
        if batch.is_empty() {
            return Ok(0);
        }
        let outcome = self.process_batch(batch)?;
        if outcome.model_load_failed && outcome.processed == 0 {
            return Err(crate::EngineError::ModelUnavailable(
                self.model_error().unwrap_or_else(|| "model failed to load".into()),
            ));
        }
        Ok(outcome.processed)
    }

    /// The smallest job id that might still be uncommitted: the lowest
    /// in-flight reservation (an `enqueue`, or a write staging its jobs),
    /// else `next_job_id`. Every id
    /// below the returned value is already durably committed (or was
    /// claimed), so a snapshot taken AFTER this call sees all of them.
    pub(super) fn claim_bound(&self) -> u64 {
        let inflight = self.inflight_enqueues.lock();
        let next = self.next_job_id.load(Ordering::SeqCst);
        inflight.iter().next().copied().unwrap_or(next).min(next)
    }

    /// Claim the next `config.batch_size` jobs (lowest ids first), as
    /// `(job, job_id)` pairs.
    ///
    /// The queue is scanned in fixed windows of [`CLAIM_WINDOW`] job ids
    /// starting at `claim_cursor`, each window an EXACT prefix scan (the key
    /// is `q:` + big-endian `u64`, so a 7-byte id prefix is a 256-id range),
    /// rather than materializing the whole `q:` prefix per claim — which made
    /// a backfill of N jobs O(N²/batch) and, worse, walked every tombstone of
    /// every prior claim each time. Windows are exact merges across layers
    /// (no per-layer cap), so a live entry can never be skipped; a window
    /// that yields nothing live is finished for good (ids only grow, and
    /// entries are only ever deleted by this method, lowest-first), so the
    /// cursor moves past it. The walk stops at [`Self::claim_bound`]: nothing
    /// COMMITTED can exist at or beyond it, and an enqueue still in flight
    /// below `next_job_id` holds the bound back so its window is re-scanned
    /// next time. After a reopen the cursor restarts at 0 and walks the old
    /// tombstones once.
    pub(super) fn claim_batch(&self) -> EngineResult<Vec<(VectorizeJob, u64)>> {
        let _lock = self.claim_mutex.lock();

        // Read the bound BEFORE taking the snapshot: every id below it was
        // committed before now (hence visible in the snapshot) — see
        // `claim_bound`. Reading it after `begin_txn` would let an enqueue
        // commit between the snapshot and the read, invisible yet below the
        // bound, and the cursor would walk past it.
        let bound = self.claim_bound();
        let mut txn = self.storage.begin_txn();
        let mut jobs: Vec<(Bytes, VectorizeJob)> = Vec::new();
        let mut cursor = self.claim_cursor.load(Ordering::SeqCst);
        while cursor < bound && jobs.len() < self.config.batch_size {
            let window = cursor / CLAIM_WINDOW;
            let entries = self
                .storage
                .scan_prefix(&txn, &KeyBuilder::queue_window_prefix(window))?;
            let mut last_live: Option<u64> = None;
            for (key, value) in entries {
                let id = queue_entry_id(&key);
                if id < cursor {
                    continue;
                }
                if id >= bound || jobs.len() >= self.config.batch_size {
                    // At/after the bound an in-flight enqueue may still land
                    // below this id; leave everything from here for the next
                    // claim so the cursor never passes it.
                    break;
                }
                if let Some(job) = VectorizeJob::deserialize(&value) {
                    jobs.push((key, job));
                    last_live = Some(id);
                }
            }
            cursor = match last_live {
                // Claimed through `last_live`; anything after it in this
                // window (or later windows) is still live for the next claim.
                Some(id) if jobs.len() >= self.config.batch_size => id + 1,
                // Took everything live in this window; move to the next.
                _ => (window + 1) * CLAIM_WINDOW,
            };
        }
        // A window walk that found nothing may still have advanced the
        // cursor past dead windows — persist that even on an empty claim.
        self.claim_cursor.store(cursor.min(bound), Ordering::SeqCst);

        if jobs.is_empty() {
            return Ok(Vec::new());
        }

        // Delete queue entries to claim them.
        for (key, _) in &jobs {
            self.storage.delete(&mut txn, key)?;
        }
        self.storage.commit(&mut txn).map_err(|e| match e {
            rhypedb_storage::Error::WriteConflict => crate::EngineError::WriteConflict,
            other => crate::EngineError::Storage(other),
        })?;

        // The queue entries are now durably deleted but no `v:`/`Indexed` exists
        // yet — the orphan window the crash-fuzz harness recovers from.
        crash_inject::hit(crash_inject::Site::VectorizeAfterClaimCommit);

        Ok(jobs
            .into_iter()
            .map(|(key, job)| (job, queue_entry_id(&key)))
            .collect())
    }

    /// Process a claimed batch of `(job, job_id)` pairs. Embedding uses the
    /// shared `self.embedders` (one model instance across the worker and
    /// query paths, ~124MB rather than one copy each), locked only for the
    /// embed call so it doesn't block query-path embeds during the
    /// insert/commit phase.
    ///
    /// Every claimed job is settled here, one way or another: stored,
    /// superseded by a newer job, marked `Failed`, cleared (its object is
    /// gone), re-enqueued (its model is unavailable), or deferred to the next
    /// open. A storage error stops the batch; the jobs it had not settled
    /// keep their durable `Pending` state and are counted in
    /// [`IndexingStatus::awaiting_reopen`].
    pub(super) fn process_batch(&self, jobs: Vec<(VectorizeJob, u64)>) -> EngineResult<BatchOutcome> {
        let total = jobs.len();
        let mut settled = 0;
        let result = self.process_claimed(jobs, &mut settled);
        if result.is_err() && settled < total {
            self.awaiting_reopen
                .fetch_add((total - settled) as u64, Ordering::Relaxed);
        }
        result
    }

    /// Whether this vectorizer's schema has the job's type, vector field and
    /// index. A job staged from a database whose schema was reloaded since
    /// this vectorizer was built may name one it does not.
    pub(super) fn can_serve(&self, job: &VectorizeJob) -> bool {
        let index_key = format!("{}.{}", job.type_name, job.vector_field);
        self.type_ids.contains_key(&job.type_name)
            && self.field_ids.contains_key(&index_key)
            && self.indexes.read().contains_key(&index_key)
    }

    /// Leave jobs this vectorizer cannot serve (see [`Self::can_serve`]) to
    /// the next open: their state stays `Pending` with no queue entry, which
    /// the open-time reconcile of a vectorizer built from the current schema
    /// re-enqueues. Counted, and reported once per vector field.
    pub(super) fn defer_jobs(&self, jobs: &[(VectorizeJob, u64)]) {
        self.awaiting_reopen
            .fetch_add(jobs.len() as u64, Ordering::Relaxed);
        let mut reported = self.deferred_fields.lock();
        for (job, _) in jobs {
            let key = format!("{}.{}", job.type_name, job.vector_field);
            if reported.insert(key.clone()) {
                eprintln!(
                    "vectorizer: deferring embedding jobs for {key}: this vectorizer's \
                     schema has no such @vectorize field (a schema reload added or \
                     renamed it). The objects stay Pending and are embedded once a \
                     vectorizer is opened with the current schema (restart the server)."
                );
            }
        }
    }

    pub(super) fn process_claimed(
        &self,
        jobs: Vec<(VectorizeJob, u64)>,
        settled: &mut usize,
    ) -> EngineResult<BatchOutcome> {
        let (jobs, unservable): (Vec<_>, Vec<_>) =
            jobs.into_iter().partition(|(job, _)| self.can_serve(job));
        if !unservable.is_empty() {
            self.defer_jobs(&unservable);
            *settled += unservable.len();
        }

        // Group by model.
        let mut jobs_by_model: HashMap<String, Vec<(VectorizeJob, u64)>> = HashMap::new();
        for claimed in jobs {
            jobs_by_model
                .entry(claimed.0.model.clone())
                .or_default()
                .push(claimed);
        }

        let mut processed = 0;
        let mut model_load_failed = false;

        for (model_name, batch_jobs) in &jobs_by_model {
            // Pair each job with its source text, DROPPING jobs that have none
            // (object gone, source not a string). Everything
            // below iterates these pairs, never `batch_jobs`, so a dropped
            // job can't shift its neighbours' embeddings onto the wrong
            // objects. A storage error is not "gone": it stops the batch, and
            // every job not settled yet keeps its `Pending` state.
            let snapshot = self.storage.read_snapshot();
            let mut with_text: Vec<((VectorizeJob, u64), String)> = Vec::new();
            let mut textless: Vec<(VectorizeJob, u64)> = Vec::new();
            for claimed in batch_jobs {
                let job = &claimed.0;
                let data = match self.type_ids.get(&job.type_name) {
                    Some(type_id) => self
                        .storage
                        .get_at(&snapshot, &KeyBuilder::object(*type_id, job.object_id))?,
                    None => None,
                };
                match data.and_then(|data| deserialize_fields(&data).remove(&job.source_field)) {
                    Some(Value::String(text)) => with_text.push((claimed.clone(), text)),
                    _ => textless.push(claimed.clone()),
                }
            }
            // Embedding can take long, and reads nothing more here.
            drop(snapshot);

            // Jobs dropped above are orphans NOW (object deleted, or source
            // cleared / no longer a string — a job is staged in its object's
            // own transaction, so "absent at claim time" can only mean "gone
            // since"). Clear their `Pending` state here rather than leaving
            // them invisible until the next open's reconcile.
            if !textless.is_empty() {
                self.clear_orphaned_states(&textless);
                *settled += textless.len();
            }

            if with_text.is_empty() {
                continue;
            }

            let text_refs: Vec<&str> = with_text.iter().map(|(_, s)| s.as_str()).collect();
            let claimed: Vec<(VectorizeJob, u64)> =
                with_text.iter().map(|(c, _)| c.clone()).collect();

            // Lock the shared embedder only for the embed; release before the
            // insert/commit phase so concurrent query-path embeds don't block.
            // Loading and embedding are distinguished: a LOAD failure means the
            // model, not these jobs, is at fault — re-enqueue below rather than
            // marking them Failed. An embed-call failure on an already-loaded
            // model (e.g. unexpected input) is the pre-existing Failed path.
            let mut embedders = self.embedders.lock();
            let embed_result = match self.get_or_load_embedder(&mut embedders, model_name) {
                Ok(embedder) => embedder.embed(&text_refs).map_err(BatchFailure::Embed),
                Err(e) => Err(BatchFailure::ModelLoad(e)),
            };
            drop(embedders);
            let embeddings = match embed_result {
                Ok(e) => e,
                Err(BatchFailure::ModelLoad(e)) => {
                    eprintln!(
                        "vectorizer: model '{model_name}' unavailable, re-enqueuing \
                         {} job(s): {e}",
                        claimed.len()
                    );
                    // One txn for the whole group. On a hard storage error do
                    // NOT `?` out: that would strand every group not yet
                    // iterated as well. Count and log it, and let the
                    // open-time reconcile repair this group's `Pending` states
                    // — the other groups still get their turn.
                    let jobs: Vec<VectorizeJob> = claimed.iter().map(|(j, _)| j.clone()).collect();
                    if let Err(e) = self.enqueue_many(&jobs) {
                        self.awaiting_reopen
                            .fetch_add(jobs.len() as u64, Ordering::Relaxed);
                        eprintln!(
                            "vectorizer: failed to re-enqueue {} job(s) for model \
                             '{model_name}' (they will be recovered at next open): {e}",
                            jobs.len()
                        );
                    }
                    *settled += claimed.len();
                    model_load_failed = true;
                    continue;
                }
                Err(BatchFailure::Embed(e)) => {
                    eprintln!("vectorizer: embedding {} job(s) failed: {e}", claimed.len());
                    self.mark_batch_failed(&claimed)?;
                    *settled += claimed.len();
                    continue;
                }
            };

            if embeddings.len() != claimed.len() {
                // An embedder must return exactly one vector per input; a
                // short/long answer would otherwise pair vectors with the
                // wrong objects. Treat it as a batch-level embed failure.
                eprintln!(
                    "vectorizer: embedder returned {} vector(s) for {} text(s)",
                    embeddings.len(),
                    claimed.len()
                );
                self.mark_batch_failed(&claimed)?;
                *settled += claimed.len();
                continue;
            }

            for ((job, job_id), embedding) in claimed.iter().zip(embeddings.iter()) {
                // A superseded job is finished too: the newer job that
                // superseded it settles the object.
                self.store_and_index(
                    &job.type_name,
                    job.object_id,
                    &job.vector_field,
                    embedding,
                    Some(*job_id),
                )?;
                processed += 1;
                *settled += 1;
            }
        }

        if processed > 0 {
            self.snapshots_dirty.store(true, Ordering::SeqCst);
        }
        Ok(BatchOutcome { processed, model_load_failed })
    }

    /// Start background worker threads for vectorization. Workers share one
    /// lazily-loaded embedder per model name (`embedders`), so extra workers
    /// add parallel claim/commit work, not extra model copies.
    pub fn start_worker(self: &Arc<Self>, num_workers: usize) {
        if self.running.swap(true, Ordering::SeqCst) {
            return;
        }

        let mut handles = self.worker_handles.lock();
        for worker_id in 0..num_workers {
            let vectorizer = Arc::clone(self);
            let handle = std::thread::Builder::new()
                .name(format!("rhypedb-vectorize-{worker_id}"))
                .spawn(move || {
                    while vectorizer.running.load(Ordering::SeqCst) {
                        let batch = match vectorizer.claim_batch() {
                            Ok(b) => b,
                            Err(e) => {
                                eprintln!("vectorizer worker {worker_id} claim error: {e}");
                                let delay = Duration::from_millis(500);
                                interruptible_sleep(&vectorizer.running, delay);
                                continue;
                            }
                        };

                        if batch.is_empty() {
                            // Queue drained: persist whatever the last batches
                            // indexed, then idle.
                            vectorizer.save_snapshots_if_due(true);
                            interruptible_sleep(&vectorizer.running, Duration::from_millis(100));
                            continue;
                        }

                        match vectorizer.process_batch(batch) {
                            Ok(outcome) => {
                                vectorizer.save_snapshots_if_due(false);
                                // A model failed to load in THIS batch; its jobs
                                // were re-enqueued (not lost). Sleep until the
                                // next load attempt is permitted so a persistently
                                // unavailable model doesn't spin the worker hot.
                                // (See `BatchOutcome` for why this is not keyed on
                                // `model_error()`.)
                                if outcome.model_load_failed {
                                    let err = vectorizer.model_error().unwrap_or_default();
                                    let delay = vectorizer.time_until_next_retry();
                                    eprintln!(
                                        "vectorizer worker {worker_id}: model unavailable \
                                         ({err}); retrying in {delay:.1?}"
                                    );
                                    interruptible_sleep(&vectorizer.running, delay);
                                }
                            }
                            Err(e) => {
                                eprintln!("vectorizer worker {worker_id} error: {e}");
                                let delay = Duration::from_millis(500);
                                interruptible_sleep(&vectorizer.running, delay);
                            }
                        }
                    }
                })
                .expect("failed to spawn vectorizer worker thread");
            handles.push(handle);
        }
    }

    /// Stop all background worker threads and save index snapshots.
    pub fn stop_worker(&self) {
        self.running.store(false, Ordering::SeqCst);
        let handles: Vec<_> = self.worker_handles.lock().drain(..).collect();
        for handle in handles {
            let _ = handle.join();
        }
        self.save_snapshots();
    }
}
