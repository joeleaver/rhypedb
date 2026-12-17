//! Vector state and indexing status, and loading the embedding and
//! reranking models (with the shared retry backoff).

use super::*;

impl Vectorizer {
    /// Get the vectorization state of a specific vector field on an object.
    pub fn get_state(
        &self,
        type_name: &str,
        object_id: u64,
        vector_field: &str,
    ) -> EngineResult<VectorState> {
        let type_id = self.type_ids[type_name];
        let field_key = format!("{type_name}.{vector_field}");
        let field_id = self.field_ids[&field_key];
        let state_key = KeyBuilder::vector_state(type_id, object_id, field_id);

        let snapshot = self.storage.read_snapshot();
        match self.storage.get_at(&snapshot, &state_key)? {
            Some(data) if !data.is_empty() => Ok(VectorState::from(data[0])),
            _ => Ok(VectorState::Pending),
        }
    }

    /// Get aggregate indexing status: pending queue depth, indexed count, and
    /// vectors loaded in each HNSW index.
    pub fn status(&self) -> IndexingStatus {
        // Count pending jobs in the queue.
        let snapshot = self.storage.read_snapshot();
        let prefix = KeyBuilder::queue_prefix();
        let pending = self
            .storage
            .scan_prefix_at(&snapshot, &prefix)
            .map(|e| e.len())
            .unwrap_or(0);

        // Count vectors in each HNSW index.
        let indexes = self.indexes.read();
        let mut index_stats = Vec::new();
        for (name, index) in indexes.iter() {
            index_stats.push(IndexStat {
                name: name.clone(),
                vectors: index.len(),
            });
        }

        IndexingStatus {
            pending,
            index_stats,
            model_error: self.model_error(),
            model_loaded: self.model_loaded(),
            reranker_error: self.reranker_error(),
            reranker_loaded: self.reranker_loaded(),
            awaiting_reopen: self.awaiting_reopen.load(Ordering::Relaxed),
        }
    }

    /// The most recent embedding-model load failure, if one is currently in
    /// effect. Cleared as soon as any model loads successfully afterward
    /// (including a DIFFERENT model than the one that failed — this is an
    /// aggregate signal, not per-model). `None` if no load has ever failed,
    /// or the last failure has since been superseded by a success.
    pub fn model_error(&self) -> Option<String> {
        self.model_error.lock().clone()
    }

    /// Whether at least one embedding model has loaded successfully since
    /// this `Vectorizer` was created. Once true, stays true — a LATER load
    /// failure (see `model_error`) means the model is unavailable again
    /// right now, not that it never worked.
    pub fn model_loaded(&self) -> bool {
        self.model_loaded.load(Ordering::SeqCst)
    }

    pub(super) fn record_model_load_success(&self) {
        *self.model_error.lock() = None;
        self.model_loaded.store(true, Ordering::SeqCst);
        *self.next_retry_delay.lock() = self.config.model_retry_initial;
        *self.next_retry_at.lock() = None;
    }

    /// Record a load failure: remember the message, schedule the next
    /// permitted attempt `next_retry_delay` from now, and double that delay
    /// (capped at `config.model_retry_max`) so consecutive failures back off
    /// exponentially. Reset by [`Self::record_model_load_success`].
    pub(super) fn record_model_load_failure(&self, message: &str) {
        *self.model_error.lock() = Some(message.to_string());
        let mut delay = self.next_retry_delay.lock();
        *self.next_retry_at.lock() = Some(Instant::now() + *delay);
        *delay = (*delay * 2).min(self.config.model_retry_max);
    }

    /// How long until the next model-load attempt is permitted (zero if one
    /// is permitted now). The worker sleeps this long after a batch that hit
    /// a load failure, so it wakes exactly when a retry is allowed.
    pub(super) fn time_until_next_retry(&self) -> Duration {
        match *self.next_retry_at.lock() {
            Some(at) => at.saturating_duration_since(Instant::now()),
            None => Duration::ZERO,
        }
    }

    /// Get the embedder for `model_name` from the shared cache, lazily
    /// constructing it via `embedder_loader` if absent (in production,
    /// `FastEmbedder::with_options`; see [`default_embedder_loader`] and the
    /// `tests` module's `FailingLoader`-style seam). On success, records
    /// `model_loaded`/clears `model_error` and resets the retry backoff. On
    /// failure, nothing is inserted — so the NEXT call from any caller
    /// retries the load — and `model_error` is recorded; the caller decides
    /// what to do with any in-flight work (the worker re-enqueues its claimed
    /// jobs rather than marking them `Failed`, since the model — not the
    /// input — is at fault).
    pub(super) fn get_or_load_embedder<'a>(
        &self,
        embedders: &'a mut HashMap<String, Box<dyn Embedder>>,
        model_name: &str,
    ) -> Result<&'a mut Box<dyn Embedder>, rhypedb_embed::EmbedError> {
        if !embedders.contains_key(model_name) {
            // Backoff gate: a failure is in effect and its retry time hasn't
            // come — refuse without touching the loader (which may be a
            // network-bound download held under the embedders lock). Not a
            // new failure, so the backoff is NOT escalated here.
            let wait = self.time_until_next_retry();
            if wait > Duration::ZERO {
                let last = self.model_error().unwrap_or_default();
                return Err(rhypedb_embed::EmbedError::Unavailable(format!(
                    "{last} (next load attempt in {wait:.1?})"
                )));
            }
            let loader = self.embedder_loader.lock();
            match (loader)(model_name, &self.config.embed) {
                Ok(embedder) => {
                    embedders.insert(model_name.to_string(), embedder);
                    drop(loader);
                    self.record_model_load_success();
                }
                Err(e) => {
                    drop(loader);
                    self.record_model_load_failure(&e.to_string());
                    return Err(e);
                }
            }
        }
        Ok(embedders.get_mut(model_name).unwrap())
    }

    /// The most recent cross-encoder reranker load failure, if one is
    /// currently in effect. `None` if `cross_encoder` is `Off`, no load has
    /// ever failed, or a later load succeeded. See [`Self::model_error`] for
    /// the analogous embedder signal.
    pub fn reranker_error(&self) -> Option<String> {
        self.reranker_error.lock().clone()
    }

    /// Whether the cross-encoder reranker has loaded successfully at least
    /// once. Always `false` while `cross_encoder` is `Off`.
    pub fn reranker_loaded(&self) -> bool {
        self.reranker_loaded.load(Ordering::SeqCst)
    }

    /// Get the cross-encoder reranker, lazily constructing it via
    /// `reranker_loader` if absent (in production, `FastReranker::new()`
    /// after validating the configured model name; tests substitute a
    /// `FailingLoader`-style closure — see `default_reranker_loader` and the
    /// `tests` module). Mirrors [`Self::get_or_load_embedder`]'s fail-soft
    /// contract exactly: on success, records `reranker_loaded`/clears
    /// `reranker_error`; on failure nothing is cached, so the NEXT call (the
    /// next `.similar` text query) retries, and `reranker_error` is recorded.
    /// Callers must check `config.cross_encoder` themselves — this method
    /// always attempts a load and never panics.
    pub(super) fn get_or_load_reranker(&self, model: &str) -> Result<(), rhypedb_embed::EmbedError> {
        let mut reranker = self.reranker.lock();
        if reranker.is_some() {
            return Ok(());
        }
        let loader = self.reranker_loader.lock();
        match (loader)(model, &self.config.reranker) {
            Ok(r) => {
                *reranker = Some(r);
                drop(loader);
                *self.reranker_error.lock() = None;
                self.reranker_loaded.store(true, Ordering::SeqCst);
                Ok(())
            }
            Err(e) => {
                drop(loader);
                *self.reranker_error.lock() = Some(e.to_string());
                Err(e)
            }
        }
    }
}
