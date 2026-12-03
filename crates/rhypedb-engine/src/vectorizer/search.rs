//! Similarity search: text and vector queries, filtered (exact) search and
//! cross-encoder reranking.

use super::*;

impl Vectorizer {
    /// Search a vector index with a text query (encodes text first).
    ///
    /// `exact_rescore` re-scores the ANN candidates against the exact `f32`
    /// vectors before returning (see [`Self::rerank_candidates`]) — cheap,
    /// always available. This is UNRELATED to the cross-encoder ([`CrossEncoder`]),
    /// which text search additionally runs, over the query TEXT, whenever
    /// `config.cross_encoder` is `On` and this field has readable source
    /// text — regardless of `exact_rescore`. See [`SimilarHit`] for how the
    /// two combine in the result.
    #[allow(clippy::too_many_arguments)]
    pub fn search_text(
        &self,
        type_name: &str,
        vector_field: &str,
        query_text: &str,
        k: usize,
        ef: usize,
        exact_rescore: bool,
        restrict: Option<&HashSet<u64>>,
    ) -> EngineResult<Vec<SimilarHit>> {
        let index_key = format!("{type_name}.{vector_field}");
        let index = self
            .indexes
            .read()
            .get(&index_key)
            .cloned()
            .ok_or_else(|| crate::EngineError::FieldNotFound {
                type_name: type_name.into(),
                field: vector_field.into(),
            })?;

        // Find the model for this field.
        let model = self
            .schema
            .get_type(type_name)
            .and_then(|td| td.get_field(vector_field))
            .and_then(|fd| fd.vectorize())
            .map(|v| v.model.clone())
            .ok_or_else(|| crate::EngineError::FieldNotFound {
                type_name: type_name.into(),
                field: vector_field.into(),
            })?;

        let query_vec = {
            let mut embedders = self.embedders.lock();
            let embedder = self
                .get_or_load_embedder(&mut embedders, &model)
                .map_err(|e| crate::EngineError::ModelUnavailable(e.to_string()))?;
            embedder
                .embed(&[query_text])
                .map_err(|e| crate::EngineError::ModelUnavailable(e.to_string()))?
        };

        if query_vec.is_empty() {
            return Ok(Vec::new());
        }

        // Whether the cross-encoder runs at all: an explicit opt-in
        // (`config.cross_encoder = On { model }`), never an implicit default —
        // `Off` (the default) never loads the reranker model, so a plain
        // deployment pays no cross-encoder cost at all.
        let cross_encoder_model = match &self.config.cross_encoder {
            CrossEncoder::On { model } => Some(model.clone()),
            CrossEncoder::Off => None,
        };

        // How many HNSW candidates to retrieve. With the cross-encoder off we
        // only need the top k. With it on we over-retrieve a *bounded* pool to
        // feed the cross-encoder — it runs one forward pass per candidate, so
        // this is the dominant query cost. Capped (`config.rerank_candidates`,
        // legacy env `RHYPEDB_RERANK_CANDIDATES`) rather than an uncapped
        // `k * 10`, which reranked ~120 candidates for a 12-result query.
        let retrieval_k = if cross_encoder_model.is_none() {
            k
        } else {
            self.config
                .rerank_candidates
                .or_else(|| {
                    std::env::var("RHYPEDB_RERANK_CANDIDATES")
                        .ok()
                        .and_then(|v| v.parse::<usize>().ok())
                })
                .unwrap_or((k * 3).min(48))
                .max(k)
        };
        // Exact small-set path: a selective filter restricts retrieval to a
        // bounded set — score it exactly (over the LSM f32) instead of via HNSW,
        // which under-fills for selective filters. The cross-encoder rerank below
        // then runs over these candidates, truncated to the SAME bounded
        // `retrieval_k` pool the global path uses (the cross-encoder is one
        // forward pass per candidate, so the pool is deliberately capped). So a
        // very large filter only sends its top-`retrieval_k` by exact vector
        // distance to the cross-encoder. `restrict = None` (a global search,
        // incl. every deployed bible-app query) takes the untouched HNSW path.
        let use_brute = restrict.is_some_and(|s| s.len() <= EXACT_FILTER_MAX);
        let mut candidates = if use_brute {
            let set = restrict.unwrap();
            if std::env::var_os("RHYPEDB_DEBUG_RERANK").is_some() {
                eprintln!(
                    "[brute] key={index_key} restrict={} retrieval_k={retrieval_k} (exact small-set path)",
                    set.len()
                );
            }
            let mut c = self.brute_force_restricted(&index_key, &index, &query_vec[0], set);
            c.truncate(retrieval_k);
            c
        } else {
            index.search(&query_vec[0], retrieval_k, ef.max(retrieval_k))
        };

        // Full-precision rescore: replace the TurboQuant estimates with exact
        // distances against the f32 vectors in the LSM. When the cross-encoder
        // also runs below it re-sorts by relevance score (so this only changes
        // each hit's `distance`, not the final order); when it does not, this
        // exact order IS what we return. Skipped on the brute path (already
        // exact).
        if exact_rescore && !use_brute {
            candidates = self.rerank_candidates(&index_key, &index, &query_vec[0], candidates);
        }

        // Cross-encoder rerank: only when explicitly enabled AND we can read
        // the field's source text.
        if let Some(model) = cross_encoder_model {
            let source_field = self
                .schema
                .get_type(type_name)
                .and_then(|td| td.get_field(vector_field))
                .and_then(|fd| fd.vectorize())
                .map(|v| v.source_field.clone());

            if let Some(source_field) = source_field {
                let type_id = self.type_ids.get(type_name).copied();

                // Fetch original text for each candidate, all under ONE snapshot.
                let mut candidate_texts: Vec<(u64, String)> = Vec::new();
                if let Some(type_id) = type_id {
                    let snapshot = self.storage.read_snapshot();
                    for (obj_id, _dist) in &candidates {
                        let obj_key = KeyBuilder::object(type_id, *obj_id);
                        if let Ok(Some(data)) = self.storage.get_at(snapshot, &obj_key) {
                            let fields = deserialize_fields(&data);
                            if let Some(Value::String(text)) = fields.get(&source_field) {
                                candidate_texts.push((*obj_id, text.clone()));
                            }
                        }
                    }
                }

                // Lazily load the reranker (fail-soft: on load failure, fall
                // through to the plain distance-ordered result below rather
                // than erroring the query — matches the embedder's philosophy
                // of "rerank is best-effort", but here the query itself is
                // never blocked on it).
                if !candidate_texts.is_empty() && self.get_or_load_reranker(&model).is_ok() {
                    let mut reranker = self.reranker.lock();
                    if let Some(ref mut ranker) = *reranker {
                        let doc_refs: Vec<&str> =
                            candidate_texts.iter().map(|(_, t)| t.as_str()).collect();

                        if let Ok(reranked) = ranker.rerank(query_text, &doc_refs, k) {
                            // Distance lookup by object id, for both the
                            // ranked hits and the appended tail below.
                            let distance_by_id: HashMap<u64, f32> =
                                candidates.iter().copied().collect();

                            let mut out: Vec<SimilarHit> = reranked
                                .into_iter()
                                .map(|r| {
                                    let object_id = candidate_texts[r.index].0;
                                    SimilarHit {
                                        object_id,
                                        distance: distance_by_id
                                            .get(&object_id)
                                            .copied()
                                            .unwrap_or(f32::INFINITY),
                                        rerank_score: Some(r.score),
                                    }
                                })
                                .collect();
                            // The cross-encoder can only rank candidates whose source
                            // text was readable; a candidate with missing/non-string
                            // text is invisible to it. Don't silently drop those —
                            // append any not already chosen (in candidate order, i.e.
                            // exact-distance order on the brute path) up to k, so a
                            // reranked result never under-fills relative to the
                            // no-reranker fallback. No-op when every candidate has
                            // text (the normal @vectorize case), so global searches
                            // are unaffected. Appended hits carry NO rerank score —
                            // the cross-encoder never saw them.
                            if out.len() < k {
                                let chosen: HashSet<u64> =
                                    out.iter().map(|h| h.object_id).collect();
                                for (id, dist) in &candidates {
                                    if out.len() >= k {
                                        break;
                                    }
                                    if !chosen.contains(id) {
                                        out.push(SimilarHit::by_distance(*id, *dist));
                                    }
                                }
                            }
                            return Ok(out);
                        }
                    }
                }
                // Reranker unavailable (load failed, or no fastembed feature),
                // or it had no candidate text, or the `ranker.rerank(...)` call
                // itself failed — fall through to the plain distance-ordered
                // result below.
            }
        }

        // Fallback: distance-ordered results, no cross-encoder.
        Ok(candidates
            .into_iter()
            .take(k)
            .map(|(id, dist)| SimilarHit::by_distance(id, dist))
            .collect())
    }

    /// Search a vector index with a raw vector.
    ///
    /// When `exact_rescore` is set, the `k` ANN candidates are re-scored
    /// against the full-precision f32 vectors in the LSM and returned sorted
    /// by exact distance (see [`Self::rerank_candidates`]). The caller is
    /// expected to have sized `k` to the desired rescore pool and to trim to
    /// the final top-k itself. There is no cross-encoder path here — a
    /// raw-vector query has no query TEXT to rank source text against (see
    /// [`Self::search_text`], [`CrossEncoder`]) — every hit's `rerank_score`
    /// is `None`.
    ///
    /// A non-empty `restrict` of at most [`EXACT_FILTER_MAX`] ids takes the exact
    /// brute-force path over that set (see [`Self::brute_force_restricted`]),
    /// ignoring `ef`/`exact_rescore` (the result is already exact); `restrict =
    /// None` leaves the global HNSW path unchanged.
    #[allow(clippy::too_many_arguments)]
    pub fn search_vector(
        &self,
        type_name: &str,
        vector_field: &str,
        query_vec: &[f32],
        k: usize,
        ef: usize,
        exact_rescore: bool,
        restrict: Option<&HashSet<u64>>,
    ) -> EngineResult<Vec<SimilarHit>> {
        let index_key = format!("{type_name}.{vector_field}");
        let index = self
            .indexes
            .read()
            .get(&index_key)
            .cloned()
            .ok_or_else(|| crate::EngineError::FieldNotFound {
                type_name: type_name.into(),
                field: vector_field.into(),
            })?;

        // Exact small-set path: a selective filter restricts the search to a
        // bounded set — brute-force exact distances over just those vectors.
        // Exact recall, never under-fills, and (for a small set) cheaper than
        // the graph. `ef`/`exact_rescore` are moot here (already exact).
        if let Some(set) = restrict
            && set.len() <= EXACT_FILTER_MAX
        {
            if std::env::var_os("RHYPEDB_DEBUG_RERANK").is_some() {
                eprintln!("[brute] key={index_key} restrict={} (exact small-set path)", set.len());
            }
            return Ok(self
                .brute_force_restricted(&index_key, &index, query_vec, set)
                .into_iter()
                .map(|(id, dist)| SimilarHit::by_distance(id, dist))
                .collect());
        }

        let results = index.search(query_vec, k, ef);
        let results = if exact_rescore {
            self.rerank_candidates(&index_key, &index, query_vec, results)
        } else {
            results
        };
        Ok(results
            .into_iter()
            .map(|(id, dist)| SimilarHit::by_distance(id, dist))
            .collect())
    }

    /// Re-score ANN candidates against the full-precision f32 vectors stored in
    /// the LSM `v:` keyspace and return them sorted ascending by EXACT distance.
    ///
    /// The TurboQuant estimator reconstructs original-scale distances from each
    /// vector's stored norm (see `quantize.rs` `distance_estimate_prepared`), so
    /// the exact `compute_distance(index.metric(), query, f32)` computed here is
    /// the same quantity the ANN approximates — and is exactly what
    /// `brute_force_knn` (the recall ground truth) uses. Reranking therefore
    /// only ever moves results toward the exact top-k.
    ///
    /// Robustness: candidates whose f32 is missing, corrupt, or a mismatched
    /// dimension are scored `f32::INFINITY` so they sort last — they are never
    /// dropped, so a rerank can never under-fill relative to the ANN result. A
    /// single consistent snapshot is used for the whole batch. On a storage
    /// error the ANN order is returned unchanged (rerank is a best-effort recall
    /// boost, not a hard guarantee — failing the query would be worse).
    /// Score a set of object ids against `query_vec` using the index `metric`
    /// and the FULL-PRECISION f32 in the LSM `v:` keyspace. Missing / corrupt /
    /// dimension-mismatched vectors score `f32::INFINITY` (kept, sorted last —
    /// never dropped, so a caller can never under-fill relative to its input).
    /// Sorted ascending by `(distance, id)`: the id tie-break keeps the order
    /// deterministic across f32 ties (common at low bit-widths) and unordered id
    /// sources (a filter's `HashSet`). One consistent LSM snapshot covers the
    /// whole batch. Returns `None` ONLY on a storage error, so the caller can
    /// pick its own fallback (the ANN order, for rerank). Shared by
    /// [`Self::rerank_candidates`] and [`Self::brute_force_restricted`].
    pub(super) fn exact_rescore(
        &self,
        type_id: u64,
        field_id: u64,
        metric: Metric,
        query_vec: &[f32],
        ids: &[u64],
    ) -> Option<Vec<(u64, f32)>> {
        let snapshot = self.storage.read_snapshot();
        let keys: Vec<Bytes> = ids
            .iter()
            .map(|id| KeyBuilder::vector(type_id, *id, field_id))
            .collect();
        let key_refs: Vec<&[u8]> = keys.iter().map(|b| b.as_ref()).collect();
        let vals = self.storage.multi_get_at(snapshot, &key_refs).ok()?;

        let mut scored: Vec<(u64, f32)> = ids
            .iter()
            .zip(vals)
            .map(|(&id, val)| {
                let dist = val
                    .as_deref()
                    .and_then(deserialize_f32_vec)
                    .filter(|v| v.len() == query_vec.len())
                    .map(|v| compute_distance(metric, query_vec, &v))
                    .unwrap_or(f32::INFINITY);
                (id, dist)
            })
            .collect();
        // `total_cmp` is a total order (finite ascending, `INFINITY` last); the
        // `id` tie-break makes the result deterministic.
        scored.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        Some(scored)
    }

    /// Exact brute-force k-NN over a *restricted* id set (a selective filter).
    /// HNSW post-filtering under-fills when few graph hits fall inside the set;
    /// for a small set it is both exact and cheaper to score every member
    /// directly. Reuses [`Self::exact_rescore`] (same missing→INFINITY +
    /// `(distance, id)` order as rerank), so a `.filter().similar()` over a small
    /// set returns the TRUE top-k within the filter. Returns the full sorted set
    /// — the caller trims to k. On a storage error returns the ids unscored, in
    /// id order (best-effort; never fails the query).
    pub(super) fn brute_force_restricted(
        &self,
        index_key: &str,
        index: &QuantizedIndex,
        query_vec: &[f32],
        restrict: &HashSet<u64>,
    ) -> Vec<(u64, f32)> {
        let (type_id, field_id) = match self.resolve_index_ids(index_key) {
            Some(ids) => ids,
            None => return Vec::new(),
        };
        let ids: Vec<u64> = restrict.iter().copied().collect();
        self.exact_rescore(type_id, field_id, index.metric(), query_vec, &ids)
            .unwrap_or_else(|| {
                let mut v: Vec<(u64, f32)> =
                    ids.into_iter().map(|id| (id, f32::INFINITY)).collect();
                v.sort_by_key(|(id, _)| *id);
                v
            })
    }

    pub(super) fn rerank_candidates(
        &self,
        index_key: &str,
        index: &QuantizedIndex,
        query_vec: &[f32],
        candidates: Vec<(u64, f32)>,
    ) -> Vec<(u64, f32)> {
        if candidates.is_empty() {
            return candidates;
        }
        let (type_id, field_id) = match self.resolve_index_ids(index_key) {
            Some(ids) => ids,
            None => return candidates,
        };
        let ids: Vec<u64> = candidates.iter().map(|(id, _)| *id).collect();
        // On a storage error keep the ANN order (best-effort — failing the query
        // would be worse than returning the approximate distances).
        let scored = match self.exact_rescore(type_id, field_id, index.metric(), query_vec, &ids) {
            Some(s) => s,
            None => return candidates,
        };
        if std::env::var_os("RHYPEDB_DEBUG_RERANK").is_some() {
            let missing = scored.iter().filter(|(_, d)| d.is_infinite()).count();
            let finite: Vec<f32> = scored
                .iter()
                .map(|(_, d)| *d)
                .filter(|d| d.is_finite())
                .collect();
            let (min, max) = (
                finite.first().copied().unwrap_or(f32::NAN),
                finite.last().copied().unwrap_or(f32::NAN),
            );
            eprintln!(
                "[rerank] key={index_key} qdim={} n={} missing={missing} dist_min={min:.5} dist_max={max:.5} top3={:?}",
                query_vec.len(),
                scored.len(),
                &scored[..scored.len().min(3)]
            );
        }
        scored
    }

    /// Expected dimension of a Vector field, or an error if the field isn't a
    /// Vector field on a known type.
    pub(super) fn vector_field_dim(&self, type_name: &str, vector_field: &str) -> EngineResult<usize> {
        self.schema
            .get_type(type_name)
            .and_then(|td| td.get_field(vector_field))
            .and_then(|fd| match &fd.field_type {
                FieldType::Vector(vt) => Some(vt.dimensions as usize),
                _ => None,
            })
            .ok_or_else(|| crate::EngineError::FieldNotFound {
                type_name: type_name.into(),
                field: vector_field.into(),
            })
    }
}
