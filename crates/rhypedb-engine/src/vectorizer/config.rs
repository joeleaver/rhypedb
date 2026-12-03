//! Vectorizer settings and the model loaders.

use super::*;

/// Background embedding pipeline knobs — batch size, the embedder's own
/// build-time options, and the model-load retry backoff. All fields have
/// defaults chosen for an application that embeds in the background next to a
/// UI (see each field's doc comment).
#[derive(Debug, Clone)]
pub struct VectorizerConfig {
    /// Jobs claimed per embed call. Default 32. Was a hard-coded 256, which
    /// at 512 tokens/text took a desktop process to 15 GB resident during a
    /// large backfill; 32 keeps peak memory bounded at a modest throughput
    /// cost (more, smaller batches).
    pub batch_size: usize,
    /// Passed to `FastEmbedder::with_options` for every lazily created
    /// embedder (cache dir, max token length, ONNX intra-op threads,
    /// int8-quantized model preference).
    pub embed: rhypedb_embed::EmbedOptions,
    /// Delay before the FIRST retry after a model load failure. Default 2s.
    pub model_retry_initial: Duration,
    /// Retries double this delay each consecutive failure, capped here.
    /// Default 60s.
    pub model_retry_max: Duration,
    /// How many ANN candidates the cross-encoder scores per text query
    /// (one forward pass each — the dominant query cost when it is on).
    /// `None` = `min(k * 3, 48)`, or the legacy `RHYPEDB_RERANK_CANDIDATES`
    /// env var if set; always at least `k`. Ignored while `cross_encoder`
    /// is `Off`.
    pub rerank_candidates: Option<usize>,
    /// How the cross-encoder model is located/built when `cross_encoder` is
    /// `On` (local directory, fp32 vs int8, cache dir). Each field falls back
    /// to its legacy env var; see [`rhypedb_embed::RerankOptions`].
    pub reranker: rhypedb_embed::RerankOptions,
    /// Whether `.similar` text search also runs a cross-encoder rerank pass
    /// over the ANN candidates' source text. Default `Off`. This is separate
    /// from — and used ALONGSIDE — the per-query full-precision
    /// `exact_rescore` (`.similar(..., rerank: N)` in the query language):
    /// `exact_rescore` re-scores candidates against the exact `f32` vectors
    /// (cheap, always available); the cross-encoder additionally re-scores
    /// them against the query TEXT with a second model (a ~280MB download,
    /// one forward pass per candidate — expensive enough that it must be an
    /// explicit opt-in, never an implicit default).
    pub cross_encoder: CrossEncoder,
}

/// Whether and how `.similar` text search cross-encoder-reranks its ANN
/// candidates. See [`VectorizerConfig::cross_encoder`].
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum CrossEncoder {
    /// No cross-encoder. `.similar` text search returns ANN order (optionally
    /// full-precision-rescored by `exact_rescore`) only. No reranker model is
    /// ever downloaded or loaded.
    #[default]
    Off,
    /// Cross-encoder-rerank every text `.similar` query whose field has a
    /// readable source text. `model` names the reranker model; today exactly
    /// one is supported (see [`DEFAULT_RERANKER_MODEL`]) and any other value
    /// fails the (lazy, fail-soft) load with `UnsupportedModel` — the field
    /// exists so a future rhypedb-embed release can add more without an API
    /// change here.
    On { model: String },
}

/// The only reranker model this build knows how to load. `CrossEncoder::On`'s
/// `model` must equal this (today); see [`CrossEncoder::On`].
pub const DEFAULT_RERANKER_MODEL: &str = "bge-reranker-base";

impl Default for VectorizerConfig {
    fn default() -> Self {
        Self {
            batch_size: 32,
            embed: rhypedb_embed::EmbedOptions::default(),
            model_retry_initial: Duration::from_secs(2),
            model_retry_max: Duration::from_secs(60),
            rerank_candidates: None,
            reranker: rhypedb_embed::RerankOptions::default(),
            cross_encoder: CrossEncoder::default(),
        }
    }
}

// Hand-rolled rather than `#[derive(PartialEq)]`: `rhypedb_embed::EmbedOptions`
// doesn't implement `PartialEq` (its `cache_dir`/`max_length`/`intra_threads`/
// `quantized`/`cpu_arena` fields all do, so compare those directly instead). Lets a
// consumer's own config struct (e.g. `rhypedb-server`'s `ServerConfig`) derive
// `PartialEq` while embedding a `VectorizerConfig`.
impl PartialEq for VectorizerConfig {
    fn eq(&self, other: &Self) -> bool {
        self.batch_size == other.batch_size
            && self.model_retry_initial == other.model_retry_initial
            && self.model_retry_max == other.model_retry_max
            && self.cross_encoder == other.cross_encoder
            && self.rerank_candidates == other.rerank_candidates
            && self.reranker == other.reranker
            && self.embed.cache_dir == other.embed.cache_dir
            && self.embed.max_length == other.embed.max_length
            && self.embed.intra_threads == other.embed.intra_threads
            && self.embed.quantized == other.embed.quantized
            && self.embed.cpu_arena == other.embed.cpu_arena
    }
}

/// How a fresh [`Embedder`] is constructed for a model name. In production
/// this calls `FastEmbedder::with_options` (behind the `fastembed` feature);
/// tests substitute a `FailingLoader`-style closure to exercise the fail-soft
/// model-load retry logic deterministically, without touching the network.
/// See `Vectorizer::get_or_load_embedder` and the `tests` module below.
pub(super) type LoadedEmbedder = Result<Box<dyn Embedder>, rhypedb_embed::EmbedError>;
pub(super) type EmbedderLoader = dyn Fn(&str, &rhypedb_embed::EmbedOptions) -> LoadedEmbedder + Send + Sync;

#[cfg(feature = "fastembed")]
pub(super) fn default_embedder_loader() -> Box<EmbedderLoader> {
    Box::new(|model_name: &str, options: &rhypedb_embed::EmbedOptions| {
        FastEmbedder::with_options(model_name, options)
            .map(|e| Box::new(e) as Box<dyn Embedder>)
    })
}

#[cfg(not(feature = "fastembed"))]
pub(super) fn default_embedder_loader() -> Box<EmbedderLoader> {
    Box::new(|_model_name: &str, _options: &rhypedb_embed::EmbedOptions| {
        Err(rhypedb_embed::EmbedError::Unavailable(
            "no embedder available (built without the `fastembed` feature)".into(),
        ))
    })
}

/// How a fresh cross-encoder [`Reranker`] is constructed for
/// `CrossEncoder::On`'s `model` name. Mirrors [`EmbedderLoader`]: production
/// resolves to `default_reranker_loader()` (real `FastReranker::new()`, after
/// checking `model` against [`DEFAULT_RERANKER_MODEL`]); tests substitute a
/// `FailingLoader`-style closure. See `Vectorizer::get_or_load_reranker`.
pub(super) type LoadedReranker = Result<Box<dyn Reranker>, rhypedb_embed::EmbedError>;
pub(super) type RerankerLoader =
    dyn Fn(&str, &rhypedb_embed::RerankOptions) -> LoadedReranker + Send + Sync;

#[cfg(feature = "fastembed")]
pub(super) fn default_reranker_loader() -> Box<RerankerLoader> {
    Box::new(|model_name: &str, options: &rhypedb_embed::RerankOptions| {
        if model_name != DEFAULT_RERANKER_MODEL {
            return Err(rhypedb_embed::EmbedError::UnsupportedModel(model_name.into()));
        }
        FastReranker::with_options(options).map(|r| Box::new(r) as Box<dyn Reranker>)
    })
}

#[cfg(not(feature = "fastembed"))]
pub(super) fn default_reranker_loader() -> Box<RerankerLoader> {
    Box::new(|_model_name: &str, _options: &rhypedb_embed::RerankOptions| {
        Err(rhypedb_embed::EmbedError::Unavailable(
            "no reranker available (built without the `fastembed` feature)".into(),
        ))
    })
}
