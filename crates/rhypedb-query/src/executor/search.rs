//! Ranked search steps: `.similar` (vector search, with its server-side
//! defaults and clamps) and `.matches` (full-text search).

use std::collections::HashSet;

use rhypedb_engine::object::Object;

use super::{ExecContext, QueryOutput, RowScore};
use crate::ast::SimilarQuery;
use crate::error::{QueryError, QueryResult};

/// Upper bound on the HNSW search width (`ef`) and the candidate pool a single
/// `.similar()` query may request. Caps the cost of a hostile or fat-fingered
/// `ef:`/`rerank:` so one query can't exhaust a small (1–4 core) deployment VM.
pub(super) const MAX_VECTOR_SEARCH_POOL: usize = 10_000;

/// Fill in the server-wide `ef`/`rerank` defaults for a `.similar` step, but
/// only where the query OMITTED the parameter. An explicit per-query value —
/// including `rerank: 0` (rerank off) — always takes priority over the default,
/// matching the "overridable per query" contract documented for `RHYPEDB_EF` /
/// `RHYPEDB_RERANK`.
pub(super) fn resolve_similar_defaults(
    ef: Option<usize>,
    rerank: Option<usize>,
    default_ef: Option<usize>,
    default_rerank: Option<usize>,
) -> (Option<usize>, Option<usize>) {
    (ef.or(default_ef), rerank.or(default_rerank))
}

/// The HNSW search parameters resolved for one `.similar` step: the candidate
/// pool to retrieve (`search_k`), the HNSW search width (`ef`), and whether to
/// run a full-precision rescore (`Vectorizer::search_text`/`search_vector`'s
/// `exact_rescore` — the query language's `rerank:` argument means exactly
/// this, and is unrelated to the vectorizer-config-level cross-encoder).
#[derive(Debug, PartialEq, Eq)]
pub(super) struct ResolvedSearch {
    pub(super) search_k: usize,
    pub(super) ef: usize,
    pub(super) exact_rescore: bool,
}

/// Resolve the effective HNSW search parameters from a `.similar` step plus the
/// server-wide defaults. First fills in the `RHYPEDB_EF`/`RHYPEDB_RERANK`
/// defaults where the query OMITTED the parameter (an explicit per-query value —
/// including `rerank: 0` = off — always wins), then applies the same over-fetch
/// heuristic and safety clamps regardless of whether the value came from the
/// query or a default. So a configured default behaves exactly as if the caller
/// had written it into the query. `restricted` = an upstream filter narrowed the
/// candidate set (changes the over-fetch and the `ef` heuristic).
///
/// Pure and side-effect-free so the default-flow + clamp behaviour is unit-tested
/// deterministically, without the (non-deterministic) HNSW/quantizer path.
pub(super) fn resolve_search(
    ef: Option<usize>,
    rerank: Option<usize>,
    default_ef: Option<usize>,
    default_rerank: Option<usize>,
    k: usize,
    restricted: bool,
) -> ResolvedSearch {
    // Server-wide defaults fill in only where the query omitted ef/rerank.
    let (ef, rerank) = resolve_similar_defaults(ef, rerank, default_ef, default_rerank);

    // `rerank: 0` (and the absent case) means "no full-precision rerank".
    let rerank = rerank.filter(|&r| r > 0);

    // Over-fetch only when restricting (post-filtering discards some hits); a
    // global search needs just k. For a SELECTIVE filter (a small restrict set)
    // the vectorizer takes an exact brute-force path that ignores this over-fetch
    // and `ef` entirely (it scores the whole set, so it never under-fills); the
    // over-fetch below only matters for the HNSW post-filter path used when the
    // restrict set is large (> EXACT_FILTER_MAX), where heavy filtering can still
    // yield < k (a documented residual). `rerank: N` raises the retrieved pool to
    // at least N so the full-precision re-score has N candidates to work over.
    let base_k = if restricted {
        k.saturating_mul(4).max(k)
    } else {
        k
    };
    let search_k = rerank
        .map_or(base_k, |r| r.max(base_k))
        .min(MAX_VECTOR_SEARCH_POOL);

    // User-supplied (or defaulted) `ef` overrides the heuristic. Floor it to
    // `search_k` (HNSW can't surface more than `ef` candidates) and cap it for
    // safety so a hostile/fat-fingered value can't exhaust a small VM.
    let heuristic_ef = if restricted {
        search_k.saturating_mul(2).max(64)
    } else {
        k.max(50)
    };
    let ef = ef
        .unwrap_or(heuristic_ef)
        .max(search_k)
        .min(MAX_VECTOR_SEARCH_POOL);

    ResolvedSearch {
        search_k,
        ef,
        exact_rescore: rerank.is_some(),
    }
}

/// Run a vector similarity search over `type_name.field_name`.
///
/// `restrict = None` searches the whole type (a bare `Type.similar(...)`), so
/// no candidate set is materialized and `k` results are fetched directly.
/// `Some(set)` restricts results to the incoming pipeline ids (a preceding
/// `.filter()`/`.traverse()`), over-fetching to compensate for post-filtering.
/// An empty restriction short-circuits to no results — which also avoids
/// calling the vectorizer with a possibly-wrong type when an upstream step
/// emptied the pipeline after a traversal.
#[allow(clippy::too_many_arguments)]
pub(super) fn run_similar(
    ctx: &ExecContext<'_>,
    type_name: &str,
    field_name: &str,
    query: &SimilarQuery,
    k: usize,
    restrict: Option<&HashSet<u64>>,
    ef: Option<usize>,
    rerank: Option<usize>,
) -> QueryResult<QueryOutput> {
    // An empty candidate set can never match — return early before touching the
    // vectorizer, so a pipeline that emptied after a traversal doesn't trigger a
    // wrong-type index lookup (and doesn't even require a vectorizer).
    if matches!(restrict, Some(set) if set.is_empty()) {
        return Ok(QueryOutput::Scored(Vec::new()));
    }

    // Governor: clamp `k` to `max_limit`. The retrieval pool is already bounded by
    // `MAX_VECTOR_SEARCH_POOL`, but an explicit `k` cap makes the returned-row
    // bound a stated invariant rather than an emergent one, and re-checks the
    // deadline before the (potentially heavy) HNSW search.
    let k = ctx.governor.clamp_limit(k);
    ctx.governor.check_deadline()?;

    let vectorizer = ctx.vectorizer.ok_or_else(|| {
        QueryError::Type("vector similarity search requires a vectorizer".into())
    })?;

    // Resolve the effective search width / pool / rerank from the query's
    // ef:/rerank: PLUS the server-wide RHYPEDB_EF / RHYPEDB_RERANK defaults (an
    // explicit per-query value always wins). See `resolve_search`.
    let ResolvedSearch {
        search_k,
        ef,
        exact_rescore,
    } = resolve_search(
        ef,
        rerank,
        ctx.default_ef,
        ctx.default_rerank,
        k,
        restrict.is_some(),
    );

    let results = match query {
        SimilarQuery::Text(text) => vectorizer.search_text(
            type_name,
            field_name,
            text,
            search_k,
            ef,
            exact_rescore,
            restrict,
        )?,
        SimilarQuery::Vector(vec) => vectorizer.search_vector(
            type_name,
            field_name,
            vec,
            search_k,
            ef,
            exact_rescore,
            restrict,
        )?,
    };

    // `score` is ALWAYS the index distance (lower is closer) — a stable scale
    // a client can threshold on — and the cross-encoder's relevance, when it
    // ran for that hit (see `SimilarHit`), rides along separately as
    // `rerank_score`. Rank order is the vectorizer's (rerank order where the
    // cross-encoder ran). See "Ranked results" in the docs.
    let rows: Vec<(Object, RowScore)> = results
        .iter()
        .filter(|hit| restrict.is_none_or(|set| set.contains(&hit.object_id)))
        .take(k)
        .filter_map(|hit| {
            ctx.db.get(type_name, hit.object_id).ok().map(|o| {
                (
                    o,
                    RowScore {
                        score: hit.distance,
                        rerank_score: hit.rerank_score,
                    },
                )
            })
        })
        .collect();

    Ok(QueryOutput::Scored(rows))
}

/// Run a full-text search over `type_name.field_name` (a `@fulltext` field).
///
/// `restrict = None` is a bare `Type.matches(...)`; `Some(set)` limits the
/// candidates to the pipeline's ids — applied by the engine BEFORE its top-k
/// cut, so `k` rows come from within the set (no over-fetch needed, unlike
/// `.similar`). The rows carry their BM25 score. Every posting row the
/// engine examined, and every clause's walk over them, is charged against the
/// governor's row budget; the scan honours the governor's deadline.
///
/// Under rules the ranking runs over READABLE candidates only
/// (`FulltextCandidates::score_visible`): each candidate is checked against
/// the read rule first, and `df`, the corpus statistics, the prefix cap and
/// the top-`k` cut see nothing else — so a score, a row count or an error is
/// never an oracle for text the principal cannot read.
pub(super) fn run_matches(
    ctx: &ExecContext<'_>,
    type_name: &str,
    field_name: &str,
    query_text: &str,
    k: usize,
    restrict: Option<&HashSet<u64>>,
) -> QueryResult<QueryOutput> {
    if matches!(restrict, Some(set) if set.is_empty()) {
        return Ok(QueryOutput::Scored(Vec::new()));
    }
    let k = ctx.governor.clamp_limit(k);
    ctx.governor.check_deadline()?;
    let limits = rhypedb_engine::fulltext::FulltextLimits {
        // The engine refuses (before decoding a single posting) a search that
        // would examine more rows than the governor's remaining budget.
        max_postings: ctx.governor.remaining_scan_budget(),
        deadline: ctx.governor.deadline(),
        defer_prefix_cap: ctx.rules.is_some(),
    };
    let candidates = ctx
        .db
        .fulltext_candidates(type_name, field_name, query_text, limits)
        .map_err(|e| fulltext_error(ctx, e))?;
    ctx.governor.charge(candidates.postings_scanned)?;
    ctx.governor.charge(candidates.scoring_work())?;

    let deadline = ctx.governor.deadline();
    let hits = if ctx.rules.is_some() {
        let mut ids = candidates.candidate_ids();
        if let Some(set) = restrict {
            ids.retain(|id| set.contains(id));
        }
        let visible = crate::authz::readable_ids(ctx, type_name, &ids)?;
        ctx.governor.check_exhausted()?;
        candidates.score_visible(&visible, k, deadline)
    } else {
        candidates.score(restrict, k, deadline)
    }
    .map_err(|e| fulltext_error(ctx, e))?;

    // Only the `k` hits are loaded (a plain `get`: retired fields stripped).
    let rows: Vec<(Object, RowScore)> = hits
        .iter()
        .filter_map(|hit| {
            ctx.db
                .get(type_name, hit.object_id)
                .ok()
                .map(|o| (o, RowScore::plain(hit.score)))
        })
        .collect();
    Ok(QueryOutput::Scored(rows))
}

/// Map a full-text engine error to the query layer. Budget and deadline refusals become the
/// governor's own errors (naming the configured cap, not the remaining budget). Under rules an
/// index-still-building error drops its progress counts, which cover documents the principal may
/// not be able to read.
pub(super) fn fulltext_error(ctx: &ExecContext<'_>, e: rhypedb_engine::EngineError) -> QueryError {
    use rhypedb_engine::EngineError;
    match e {
        EngineError::FulltextScanBudgetExceeded { .. } => match ctx.governor.rows_exceeded_error() {
            QueryError::ResourceLimitExceeded(m) => QueryError::ResourceLimitExceeded(format!(
                "{m} (a full-text search: use rarer terms or `+` required terms)"
            )),
            other => other,
        },
        EngineError::FulltextDeadlineExceeded { .. } => ctx.governor.deadline_error(),
        EngineError::FulltextIndexBuilding { type_name, field, .. } if ctx.rules.is_some() => {
            QueryError::Unavailable(format!(
                "full-text index for '{type_name}.{field}' is still building; retry shortly"
            ))
        }
        other => QueryError::Engine(other),
    }
}
