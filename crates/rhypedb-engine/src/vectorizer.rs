use std::collections::{HashMap, HashSet};
use std::io::BufWriter;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use crate::time::Instant;

use bytes::{BufMut, Bytes, BytesMut};

use rhypedb_embed::{Embedder, Reranker};
#[cfg(feature = "fastembed")]
use rhypedb_embed::{FastEmbedder, FastReranker};
use rhypedb_schema::{DistanceMetric, FieldType, IndexDef, QuantizationType, Schema, VectorizeDef};
use rhypedb_storage::crash_inject;
use rhypedb_storage::key::KeyBuilder;
use rhypedb_storage::lsm::LsmTree;
use rhypedb_vector::distance::{compute_distance, Metric};
use rhypedb_vector::index::QuantizedIndex;
use rhypedb_vector::quantize::TurboQuantConfig;
use rhypedb_vector::hnsw::HnswConfig;

use crate::object::{deserialize_fields, Value};
use crate::EngineResult;

/// Aggregate indexing status.
#[derive(Debug, Clone)]
pub struct IndexingStatus {
    pub pending: usize,
    pub index_stats: Vec<IndexStat>,
    /// The most recent embedding-model load failure, if any is currently in
    /// effect (cleared as soon as a load succeeds). See
    /// [`Vectorizer::model_error`].
    pub model_error: Option<String>,
    /// Whether at least one embedding model has been loaded successfully
    /// since this `Vectorizer` was created. See [`Vectorizer::model_loaded`].
    pub model_loaded: bool,
    /// The most recent cross-encoder reranker load failure, if any is
    /// currently in effect. Always `None` while `cross_encoder` is `Off`.
    /// See [`Vectorizer::reranker_error`].
    pub reranker_error: Option<String>,
    /// Whether the cross-encoder reranker has loaded successfully at least
    /// once. See [`Vectorizer::reranker_loaded`].
    pub reranker_loaded: bool,
    /// Embedding jobs this vectorizer took off the queue but could not
    /// finish, since it was created. Each is left as a durable `Pending`
    /// vector state, which the next open of a vectorizer re-enqueues; until
    /// then those objects have no (current) vector. Counted when the job's
    /// type or vector field is unknown to this vectorizer's schema (a schema
    /// reload added or renamed it), when a model-unavailable re-enqueue
    /// fails, and when a storage error aborts a batch.
    pub awaiting_reopen: u64,
}

#[derive(Debug, Clone)]
pub struct IndexStat {
    pub name: String,
    pub vectors: usize,
}

/// One ranked hit from [`Vectorizer::search_text`]/[`Vectorizer::search_vector`].
///
/// `distance` is the index metric's distance between the query and this
/// object — the full-precision exact distance when `exact_rescore` ran (or
/// the brute-force exact path was used), otherwise the ANN's TurboQuant
/// estimate. LOWER is closer, in both cases.
///
/// `rerank_score` is `Some` only when the cross-encoder ran for this hit (see
/// [`CrossEncoder`]) — a text-relevance score on a DIFFERENT, unrelated scale
/// from `distance`, where HIGHER is more relevant. `search_vector` never sets
/// it (there is no query text to rank against).
///
/// A result `Vec` is ordered by `rerank_score` descending where present
/// (i.e. cross-encoder-ranked hits sort first, among themselves by score),
/// then by `distance` ascending for the rest.
#[derive(Debug, Clone, PartialEq)]
pub struct SimilarHit {
    pub object_id: u64,
    pub distance: f32,
    pub rerank_score: Option<f32>,
}

impl SimilarHit {
    fn by_distance(object_id: u64, distance: f32) -> Self {
        Self { object_id, distance, rerank_score: None }
    }
}

/// State of a vector field on an object.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum VectorState {
    Pending = 0,
    Indexed = 1,
    Failed = 2,
}

impl From<u8> for VectorState {
    fn from(v: u8) -> Self {
        match v {
            1 => Self::Indexed,
            2 => Self::Failed,
            _ => Self::Pending,
        }
    }
}

/// A vectorization job stored in the persistent queue.
#[derive(Debug, Clone)]
pub struct VectorizeJob {
    pub type_name: String,
    pub object_id: u64,
    pub source_field: String,
    pub vector_field: String,
    pub model: String,
}

impl VectorizeJob {
    fn serialize(&self) -> Bytes {
        let mut buf = BytesMut::new();
        put_string(&mut buf, &self.type_name);
        buf.put_u64(self.object_id);
        put_string(&mut buf, &self.source_field);
        put_string(&mut buf, &self.vector_field);
        put_string(&mut buf, &self.model);
        buf.freeze()
    }

    fn deserialize(data: &[u8]) -> Option<Self> {
        let mut pos = 0;
        let type_name = read_string(data, &mut pos)?;
        if pos + 8 > data.len() {
            return None;
        }
        let object_id = u64::from_be_bytes(data[pos..pos + 8].try_into().ok()?);
        pos += 8;
        let source_field = read_string(data, &mut pos)?;
        let vector_field = read_string(data, &mut pos)?;
        let model = read_string(data, &mut pos)?;
        Some(Self {
            type_name,
            object_id,
            source_field,
            vector_field,
            model,
        })
    }
}

fn put_string(buf: &mut BytesMut, s: &str) {
    buf.put_u16(s.len() as u16);
    buf.put_slice(s.as_bytes());
}

fn read_string(data: &[u8], pos: &mut usize) -> Option<String> {
    if *pos + 2 > data.len() {
        return None;
    }
    let len = u16::from_be_bytes(data[*pos..*pos + 2].try_into().ok()?) as usize;
    *pos += 2;
    if *pos + len > data.len() {
        return None;
    }
    let s = std::str::from_utf8(&data[*pos..*pos + len]).ok()?.to_string();
    *pos += len;
    Some(s)
}

pub use config::{CrossEncoder, VectorizerConfig, DEFAULT_RERANKER_MODEL};
use config::*;

/// Manages vector indexes and the async vectorization pipeline.
pub struct Vectorizer {
    storage: Arc<LsmTree>,
    schema: Schema,
    type_ids: HashMap<String, u64>,
    field_ids: HashMap<String, u64>,
    indexes: parking_lot::RwLock<HashMap<String, Arc<QuantizedIndex>>>,
    embedders: parking_lot::Mutex<HashMap<String, Box<dyn Embedder>>>,
    reranker: parking_lot::Mutex<Option<Box<dyn Reranker>>>,
    next_job_id: AtomicU64,
    running: Arc<AtomicBool>,
    worker_handles: parking_lot::Mutex<Vec<std::thread::JoinHandle<()>>>,
    claim_mutex: parking_lot::Mutex<()>,
    config: VectorizerConfig,
    /// Factory for lazily-created embedders. A `parking_lot::Mutex` (not a
    /// plain field) so tests can swap it after construction — production code
    /// never re-assigns it once `new`/`with_config` returns.
    pub(crate) embedder_loader: parking_lot::Mutex<Box<EmbedderLoader>>,
    /// The most recent model-load failure message, or `None` once a load has
    /// succeeded (or none has ever failed). See [`Self::model_error`].
    model_error: parking_lot::Mutex<Option<String>>,
    /// Whether ANY embedding model has ever loaded successfully. See
    /// [`Self::model_loaded`].
    model_loaded: AtomicBool,
    /// Backoff for the NEXT model-load retry; doubles (capped at
    /// `config.model_retry_max`) on each consecutive failure and resets to
    /// `config.model_retry_initial` on success. See
    /// [`Self::record_model_load_failure`].
    next_retry_delay: parking_lot::Mutex<Duration>,
    /// Earliest instant at which another model LOAD may be attempted, set on
    /// every load failure. Both the worker and the query path honour it
    /// (see [`Self::get_or_load_embedder`]): while it is in the future a
    /// load is refused up front with `Unavailable`, so a `.similar` text
    /// query never re-runs a (network-bound) download under the shared
    /// embedders lock on every call while the model is known-bad. `None` =
    /// no failure in effect.
    next_retry_at: parking_lot::Mutex<Option<Instant>>,
    /// Set by `process_batch` when it indexed something; cleared by
    /// [`Self::save_snapshots`]. Drives the worker's snapshot cadence.
    snapshots_dirty: AtomicBool,
    /// When [`Self::save_snapshots`] last ran. See [`SNAPSHOT_INTERVAL`].
    last_snapshot_save: parking_lot::Mutex<Instant>,
    /// Queue position: the smallest job id that might still be live. Every
    /// queue entry below it has been claimed (deleted), so `claim_batch` can
    /// seek past the tombstones instead of materializing the whole prefix.
    /// See [`Self::claim_batch`] for the invariant that makes this sound.
    claim_cursor: AtomicU64,
    /// First job id of every transaction (an `enqueue`, or a database write
    /// staging its jobs) that has allocated its ids but not yet committed
    /// (or aborted). `claim_batch` never moves its cursor past the smallest
    /// of these: such an entry may commit AFTER the claim's snapshot, so a
    /// window scan that found it empty proves nothing. Ids are allocated and
    /// registered under this lock, and the claim reads `next_job_id` under it
    /// too, so no allocation can slip between the two reads. See [`Self::claim_bound`].
    inflight_enqueues: Arc<parking_lot::Mutex<std::collections::BTreeSet<u64>>>,
    /// Serializes settling jobs (see `jobs::Vectorizer::settle_job`), so the
    /// in-memory index sees stores in commit order.
    store_lock: parking_lot::Mutex<()>,
    /// Jobs this vectorizer took off the queue but could not settle, left as
    /// durable `Pending` states for the next open's reconcile. See
    /// [`IndexingStatus::awaiting_reopen`].
    awaiting_reopen: AtomicU64,
    /// `Type.vector_field` keys this vectorizer has deferred jobs for because
    /// its schema does not know them; each is reported on stderr once.
    deferred_fields: parking_lot::Mutex<HashSet<String>>,
    /// Factory for the lazily-created cross-encoder reranker. Only ever
    /// consulted when `config.cross_encoder` is `On`; see
    /// [`Self::get_or_load_reranker`].
    reranker_loader: parking_lot::Mutex<Box<RerankerLoader>>,
    /// The most recent reranker-load failure message, or `None` once a load
    /// has succeeded (or none has ever failed, or `cross_encoder` is `Off`).
    /// See [`Self::reranker_error`].
    reranker_error: parking_lot::Mutex<Option<String>>,
    /// Whether the cross-encoder reranker has ever loaded successfully. See
    /// [`Self::reranker_loaded`].
    reranker_loaded: AtomicBool,
    /// Per-type `@vectorize` fields, from this vectorizer's schema: what
    /// [`Self::jobs_for_write`] builds a committed write's jobs from.
    pub(crate) write_templates: crate::auto_vectorize::WriteTemplates,
}

/// Effective index config for a Vector field with no (or a partial) `@index`
/// directive. These MUST equal what deployed indexes were built with: a Vector
/// field that omits a parameter resolves to exactly this, so an existing
/// snapshot does not spuriously mismatch and trigger a rebuild on upgrade.
/// Changing any of these is a breaking migration — it rebuilds every index that
/// relied on the default. (Note: `HnswConfig::default()` uses ef_construction
/// 200, which is NOT our legacy value — resolve against these constants, never
/// `Default::default()`.)
const LEGACY_QUANT_BITS: u8 = 4;
const LEGACY_HNSW_M: usize = 16;
const LEGACY_HNSW_EF_CONSTRUCTION: usize = 100;
const LEGACY_METRIC: Metric = Metric::Cosine;

/// Restrict-set size at or below which a filtered `.similar()` is answered by
/// EXACT brute-force over the set instead of HNSW + post-filter. HNSW
/// post-filtering under-fills when a selective filter's matches mostly fall
/// outside the global top-k; brute-forcing a small set is both exact (recall
/// 1.0 within the filter) and, at this size, cheaper than the graph. Above this
/// the filter is non-selective enough that the over-fetch path suffices. The
/// brute path reads each member's f32 from the LSM `v:` keyspace, so its cost
/// scales with the set size, not the corpus. Measured at 384-d
/// (`bench_brute_force_restricted_latency`): restrict 100 -> 0.13 ms, 1k -> 1.3
/// ms, 10k -> 15 ms per query (~linear). 15 ms is the worst case (a filter
/// selecting ~10k) and buys exactness over the cheaper-but-lossy HNSW
/// post-filter — the point of the knob; typical selective filters (10s-1000s)
/// stay sub-2 ms.
const EXACT_FILTER_MAX: usize = 10_000;

/// Resolve a Vector field's effective `(HnswConfig, TurboQuantConfig)` from its
/// `@index` directive, filling any omitted parameter from the legacy defaults.
/// `m_max0` is always derived as `2*m` (not a user knob). The schema is already
/// validated (`validate_schema` rejects `quantization: none`, `m`/`ef_construction`
/// of 0, and `@index` on non-Vector fields), so this mapping is total; the
/// residual `None`-enum arm defaults to 4-bit defensively for an unvalidated
/// (e.g. programmatically built) schema rather than panicking.
fn resolve_index_config(dimensions: u32, index: Option<&IndexDef>) -> (HnswConfig, TurboQuantConfig) {
    let bits = match index.and_then(|i| i.quantization.as_ref()) {
        Some(QuantizationType::TurboQuant2Bit) => 2,
        Some(QuantizationType::TurboQuant3Bit) => 3,
        Some(QuantizationType::TurboQuant4Bit) => 4,
        Some(QuantizationType::None) | None => LEGACY_QUANT_BITS,
    };
    let metric = match index.and_then(|i| i.metric.as_ref()) {
        Some(DistanceMetric::Cosine) => Metric::Cosine,
        Some(DistanceMetric::L2) => Metric::L2,
        Some(DistanceMetric::DotProduct) => Metric::DotProduct,
        None => LEGACY_METRIC,
    };
    let m = index.and_then(|i| i.m).map_or(LEGACY_HNSW_M, |m| m as usize);
    let ef_construction = index
        .and_then(|i| i.ef_construction)
        .map_or(LEGACY_HNSW_EF_CONSTRUCTION, |e| e as usize);
    let hnsw_config = HnswConfig {
        m,
        // HNSW convention: layer-0 capacity is 2*m. Derived, not a user knob.
        m_max0: m * 2,
        ef_construction,
        metric,
    };
    (hnsw_config, TurboQuantConfig::new(dimensions, bits))
}

/// Compare a freshly-constructed `target` index (carrying the config the schema's
/// `@index` directive resolves to) against a `loaded` snapshot. Returns
/// `Some(human-readable reason)` for the first parameter that differs, or `None`
/// if every parameter matches. Any difference means the snapshot must be rebuilt
/// from the LSM to honor the schema (see [`Vectorizer::rebuild_indexes`]). All
/// four parameters are persisted in the snapshot, so this comparison is exact;
/// `m_max0` is omitted because it is always `2*m` (a difference in `m` covers it).
fn index_config_mismatch(target: &QuantizedIndex, loaded: &QuantizedIndex) -> Option<String> {
    if loaded.quant_bits() != target.quant_bits() {
        Some(format!(
            "quantization bits {} -> {}",
            loaded.quant_bits(),
            target.quant_bits()
        ))
    } else if loaded.metric() != target.metric() {
        Some(format!(
            "metric {:?} -> {:?}",
            loaded.metric(),
            target.metric()
        ))
    } else if loaded.hnsw_m() != target.hnsw_m() {
        Some(format!("m {} -> {}", loaded.hnsw_m(), target.hnsw_m()))
    } else if loaded.hnsw_ef_construction() != target.hnsw_ef_construction() {
        Some(format!(
            "ef_construction {} -> {}",
            loaded.hnsw_ef_construction(),
            target.hnsw_ef_construction()
        ))
    } else {
        None
    }
}

/// Distinguishes, in `process_batch`, why an embed attempt for a model group
/// failed: loading the model itself (fault of the model, not the jobs — they
/// get re-enqueued) vs. the embed call on an already-loaded model (fault of
/// this batch's input — the existing `mark_batch_failed` path).
enum BatchFailure {
    ModelLoad(rhypedb_embed::EmbedError),
    Embed(rhypedb_embed::EmbedError),
}

/// What one `process_batch` call did. `model_load_failed` is true when at
/// least one model group in THIS batch could not load its embedder (those
/// jobs were re-enqueued) — the worker loop backs off on this, and only on
/// this, rather than on the aggregate `model_error` flag: that flag is also
/// set by a failed query-path load and is not cleared by a batch that embeds
/// with an already-cached embedder, so keying the backoff on it would throttle
/// a healthy model's backfill (up to `model_retry_max` per batch) whenever a
/// DIFFERENT model is unavailable.
struct BatchOutcome {
    /// Jobs whose embedding was stored, or that a newer job superseded.
    processed: usize,
    model_load_failed: bool,
}

/// Job ids per `claim_batch` scan window. See [`Vectorizer::claim_batch`].
const CLAIM_WINDOW: u64 = 256;

/// The job id encoded in a queue-entry key (`q:` + big-endian `u64`).
fn queue_entry_id(key: &[u8]) -> u64 {
    let start = key.len() - 8;
    u64::from_be_bytes(key[start..].try_into().expect("queue key ends in a u64"))
}

/// How often the worker persists HNSW snapshots while a backfill is in
/// progress. A snapshot is a cold-start accelerator only (the index is
/// rebuilt from the `v:` keyspace without one — see `rebuild_indexes` and the
/// crash-fuzz harness), but writing one serializes the ENTIRE index to a temp
/// file + rename, so doing it after every batch — 8× more often now that the
/// default batch is 32, not 256 — would rewrite a large index continuously.
/// The worker saves when this much time has passed since the last save AND
/// something was indexed since, and always when the queue drains or the
/// worker stops.
const SNAPSHOT_INTERVAL: Duration = Duration::from_secs(30);

impl Vectorizer {
    pub fn new(
        storage: Arc<LsmTree>,
        schema: Schema,
        type_ids: HashMap<String, u64>,
        field_ids: HashMap<String, u64>,
    ) -> EngineResult<Self> {
        Self::with_config(storage, schema, type_ids, field_ids, VectorizerConfig::default())
    }

    pub fn with_config(
        storage: Arc<LsmTree>,
        schema: Schema,
        type_ids: HashMap<String, u64>,
        field_ids: HashMap<String, u64>,
        config: VectorizerConfig,
    ) -> EngineResult<Self> {
        // Create HNSW indexes for each @vectorize field.
        let mut indexes = HashMap::new();

        // Build an HNSW index for EVERY Vector field. A `@vectorize` field is a
        // Vector field whose values come from auto-embedding a source text; a
        // bare Vector field (no `@vectorize`) holds caller-supplied vectors via
        // `ingest_vector` (bring-your-own-embeddings). Both share one index +
        // the `v:` keyspace, so both rebuild from the LSM on restart.
        for type_def in schema.types.values() {
            for field in &type_def.fields {
                if let FieldType::Vector(vt) = &field.field_type {
                    let index_key = format!("{}.{}", type_def.name, field.name);
                    // Effective config comes from the field's `@index` directive,
                    // defaulting to the legacy hardcoded values for any omitted
                    // parameter (so existing indexes are unchanged).
                    let (hnsw_config, quant_config) =
                        resolve_index_config(vt.dimensions, field.index());
                    let index = QuantizedIndex::new(hnsw_config, quant_config);
                    indexes.insert(index_key, Arc::new(index));
                }
            }
        }

        // Recover next_job_id by scanning existing queue entries.
        let mut max_job_id = 0u64;
        let snapshot = storage.read_snapshot();
        let prefix = KeyBuilder::queue_prefix();
        if let Ok(entries) = storage.scan_prefix_at(snapshot, &prefix) {
            for (key, _) in &entries {
                if key.len() >= 10 {
                    let id_bytes: [u8; 8] = key[2..10].try_into().unwrap();
                    let job_id = u64::from_be_bytes(id_bytes);
                    max_job_id = max_job_id.max(job_id);
                }
            }
        }

        let next_retry_delay = config.model_retry_initial;
        let write_templates =
            crate::auto_vectorize::write_templates(&schema, &type_ids, &field_ids);
        let vectorizer = Self {
            storage,
            schema,
            type_ids,
            field_ids,
            indexes: parking_lot::RwLock::new(indexes),
            embedders: parking_lot::Mutex::new(HashMap::new()),
            reranker: parking_lot::Mutex::new(None),
            next_job_id: AtomicU64::new(max_job_id + 1),
            running: Arc::new(AtomicBool::new(false)),
            worker_handles: parking_lot::Mutex::new(Vec::new()),
            claim_mutex: parking_lot::Mutex::new(()),
            embedder_loader: parking_lot::Mutex::new(default_embedder_loader()),
            model_error: parking_lot::Mutex::new(None),
            model_loaded: AtomicBool::new(false),
            next_retry_delay: parking_lot::Mutex::new(next_retry_delay),
            next_retry_at: parking_lot::Mutex::new(None),
            snapshots_dirty: AtomicBool::new(false),
            last_snapshot_save: parking_lot::Mutex::new(Instant::now()),
            claim_cursor: AtomicU64::new(0),
            inflight_enqueues: Arc::new(parking_lot::Mutex::new(std::collections::BTreeSet::new())),
            store_lock: parking_lot::Mutex::new(()),
            awaiting_reopen: AtomicU64::new(0),
            deferred_fields: parking_lot::Mutex::new(HashSet::new()),
            reranker_loader: parking_lot::Mutex::new(default_reranker_loader()),
            reranker_error: parking_lot::Mutex::new(None),
            reranker_loaded: AtomicBool::new(false),
            write_templates,
            config,
        };

        vectorizer.rebuild_indexes()?;
        vectorizer.reconcile_pending_jobs()?;

        Ok(vectorizer)
    }

    /// The effective configuration this `Vectorizer` was built with.
    pub fn config(&self) -> &VectorizerConfig {
        &self.config
    }

    /// Check which types/fields have @vectorize configured.
    pub fn vectorize_fields(&self) -> Vec<(String, String, VectorizeDef)> {
        let mut result = Vec::new();
        for type_def in self.schema.types.values() {
            for field in &type_def.fields {
                if let Some(vec_def) = field.vectorize() {
                    result.push((
                        type_def.name.clone(),
                        field.name.clone(),
                        vec_def.clone(),
                    ));
                }
            }
        }
        result
    }
}

impl Drop for Vectorizer {
    fn drop(&mut self) {
        self.stop_worker();
    }
}

/// Validate a caller-supplied vector before ingest: correct dimension and all
/// components finite (no NaN/inf). Rejecting non-finite values up front keeps
/// them out of the quantizer/HNSW — a NaN would be silently coerced to an
/// all-zero vector, and an inf would become a NaN inside the quantizer.
fn validate_vector(vector_field: &str, vector: &[f32], expected: usize) -> EngineResult<()> {
    if vector.len() != expected {
        return Err(crate::EngineError::TypeMismatch {
            field: vector_field.into(),
            expected: format!("vector of dimension {expected}"),
            got: format!("vector of dimension {}", vector.len()),
        });
    }
    if !vector.iter().all(|x| x.is_finite()) {
        return Err(crate::EngineError::TypeMismatch {
            field: vector_field.into(),
            expected: "vector with all-finite components".into(),
            got: "vector containing NaN or infinity".into(),
        });
    }
    Ok(())
}

/// Sleep for `duration`, but in short slices so a worker loop notices
/// `running` flipping to `false` (via `stop_worker`) well before the full
/// duration elapses — matters here because a model-load backoff can be up to
/// `model_retry_max` (default 60s), and shutdown shouldn't have to wait that
/// long.
fn interruptible_sleep(running: &AtomicBool, duration: Duration) {
    const STEP: Duration = Duration::from_millis(100);
    let mut remaining = duration;
    while remaining > Duration::ZERO && running.load(Ordering::SeqCst) {
        let this_step = remaining.min(STEP);
        std::thread::sleep(this_step);
        remaining -= this_step;
    }
}

fn serialize_f32_vec(vec: &[f32]) -> Bytes {
    let mut buf = BytesMut::with_capacity(vec.len() * 4);
    for &v in vec {
        buf.put_f32(v);
    }
    buf.freeze()
}

pub(crate) fn deserialize_f32_vec(data: &[u8]) -> Option<Vec<f32>> {
    if !data.len().is_multiple_of(4) {
        return None;
    }
    let mut vec = Vec::with_capacity(data.len() / 4);
    for chunk in data.as_chunks::<4>().0 {
        vec.push(f32::from_be_bytes(*chunk));
    }
    Some(vec)
}

#[cfg(test)]
mod tests;

// Crash-recovery fuzz harness for the vectorize queue + HNSW rebuild. It is a
// submodule of `vectorizer` (so it reaches the module-private key/serialization
// helpers and the `embedders` field directly — no public surface widening) and
// only compiles with both `cfg(test)` and the `crash-fuzz` feature, which makes
// the four `Vectorize*` injection sites live and `catch_crash`/`arm` available.
#[cfg(all(test, feature = "crash-fuzz"))]
#[path = "vectorizer_crash_fuzz.rs"]
mod vectorizer_crash_fuzz;

// The `Vectorizer`'s methods, split by responsibility.
mod config;
mod ingest;
pub(crate) mod jobs;
mod models;
mod recovery;
mod search;
mod worker;

pub(crate) use jobs::{state_value, StagedJob, UNASSIGNED_JOB};
