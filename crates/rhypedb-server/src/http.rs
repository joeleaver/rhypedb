//! The open data-plane HTTP surface (no admin token): `POST /query`,
//! `GET /status` and `GET /health`, and the router that mounts them beside
//! `GET /schema` and `GET /head`.

use std::collections::HashMap;
use std::sync::atomic::Ordering;
use std::sync::Arc;

use axum::extract::State;
use axum::http::StatusCode;
use axum::routing::{get, post};
use axum::{Json, Router};
use rhypedb_engine::object::{Object, Value};
use rhypedb_query::executor::QueryOutput;
use serde::{Deserialize, Serialize};

use crate::exec::run_query;
use crate::introspection::handle_schema;
use crate::state::{AppState, METERING_CACHE_TTL};
use crate::{head, write_origin};

/// Extract an `Authorization: Bearer <token>` value from request headers (P4). The auth-scheme is
/// matched **case-insensitively** per RFC 6750/7235 (so `bearer`/`BEARER` are accepted); a non-ASCII
/// header, a different scheme, or an empty token → `None`.
pub(crate) fn bearer_from_headers(headers: &axum::http::HeaderMap) -> Option<String> {
    let raw = headers
        .get(axum::http::header::AUTHORIZATION)?
        .to_str()
        .ok()?;
    let (scheme, token) = raw.split_once(' ')?;
    if !scheme.eq_ignore_ascii_case("bearer") {
        return None;
    }
    let token = token.trim();
    (!token.is_empty()).then(|| token.to_string())
}

/// `POST /query`'s body: a statement as `query` text (a query or a
/// `transaction { ... }` block), or a `transaction` op list in the JSON form of
/// [`crate::protocol::TxnOp`]. Exactly one of the two.
#[derive(Deserialize)]
pub(crate) struct QueryRequest {
    #[serde(default)]
    pub(crate) query: Option<String>,
    /// Decoded by the handler, not the extractor, so a malformed op list is a
    /// 400 with a JSON `error` like any other bad request.
    #[serde(default)]
    pub(crate) transaction: Option<serde_json::Value>,
    /// Optional write origin, as a decimal string (see [`write_origin`]).
    #[serde(default)]
    pub(crate) origin: Option<serde_json::Value>,
}

#[cfg(test)]
impl QueryRequest {
    /// A request for the statement `query`, with no origin.
    pub(crate) fn text(query: impl Into<String>) -> Self {
        Self {
            query: Some(query.into()),
            transaction: None,
            origin: None,
        }
    }
}

#[derive(Serialize, Default)]
pub(crate) struct QueryResponse {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) objects: Option<Vec<ObjectJson>>,
    /// Present only on a page of an ordered query (`.order_by`) that more
    /// rows follow: pass it to `.after("...")` to read the next page.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) next_cursor: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) object: Option<ObjectJson>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) ok: Option<bool>,
    /// A committed transaction's version and per-operation results.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) transaction: Option<crate::txn::TxnJson>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) error: Option<String>,
}

impl QueryResponse {
    fn error(status: StatusCode, msg: String) -> (StatusCode, Json<Self>) {
        (
            status,
            Json(Self {
                error: Some(msg),
                ..Self::default()
            }),
        )
    }
}

/// The statement a `POST /query` body asks for.
fn request_statement(
    state: &AppState,
    req: QueryRequest,
) -> Result<Arc<rhypedb_query::ast::Statement>, String> {
    match (req.query, req.transaction) {
        (Some(text), None) => state
            .query_cache
            .get_or_parse(&text)
            .map_err(|e| format!("parse error: {e}")),
        (None, Some(ops)) => {
            let ops: Vec<crate::protocol::TxnOp> =
                serde_json::from_value(ops).map_err(|e| format!("transaction: {e}"))?;
            crate::txn::transaction_from_wire(ops)
                .map(Arc::new)
                .map_err(|e| e.to_string())
        }
        (Some(_), Some(_)) => Err("give `query` or `transaction`, not both".into()),
        (None, None) => Err("missing `query` (or `transaction`)".into()),
    }
}

#[derive(Serialize)]
pub(crate) struct ObjectJson {
    #[serde(rename = "type")]
    pub(crate) type_name: String,
    pub(crate) id: u64,
    pub(crate) fields: HashMap<String, serde_json::Value>,
    /// Present only on a RANKED result (`.matches` → BM25, higher is better;
    /// `.similar` → the index distance under the field's metric, lower is
    /// closer — always, even when reranked). Rows are in rank order.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) score: Option<f32>,
    /// Present only on a `.similar` row the cross-encoder scored (higher is
    /// more relevant). See `RowScore`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) rerank_score: Option<f32>,
}

impl From<Object> for ObjectJson {
    fn from(mut obj: Object) -> Self {
        // HTTP/JSON response needs the decoded FieldMap; honor the lazy-
        // deserialize shortcut populated by `Database::get_many`.
        obj.ensure_fields_deserialized();
        let fields = obj
            .fields
            .into_iter()
            .map(|(k, v)| (k, value_to_json(v)))
            .collect();
        ObjectJson {
            type_name: obj.type_name,
            id: obj.id,
            fields,
            score: None,
            rerank_score: None,
        }
    }
}

impl ObjectJson {
    fn scored(obj: Object, score: rhypedb_query::executor::RowScore) -> Self {
        let mut json = Self::from(obj);
        json.score = Some(score.score);
        json.rerank_score = score.rerank_score;
        json
    }
}

fn value_to_json(v: Value) -> serde_json::Value {
    // Faithful, round-trippable read form (DateTime → RFC 3339, Bytes → base64,
    // Json → inline); shared with the engine's change-event renderer.
    rhypedb_engine::object::value_to_query_json(&v)
}

pub(crate) async fn handle_query(
    State(state): State<Arc<AppState>>,
    headers: axum::http::HeaderMap,
    Json(req): Json<QueryRequest>,
) -> (StatusCode, Json<QueryResponse>) {
    // P4: resolve the end-user principal from the Authorization header (anonymous when authz is off
    // or the token is absent/invalid). Cheap when no verifier is configured.
    let principal = state.principal(bearer_from_headers(&headers).as_deref());
    let origin = match write_origin::parse(req.origin.as_ref()) {
        Ok(origin) => origin,
        Err(e) => return QueryResponse::error(StatusCode::BAD_REQUEST, e),
    };
    let statement = match request_statement(&state, req) {
        Ok(statement) => statement,
        Err(e) => return QueryResponse::error(StatusCode::BAD_REQUEST, e),
    };

    // Executed on the blocking pool under the schema-epoch read guard (see `run_query`);
    // `execute_parsed` counts it for `/status`.
    let result = run_query(&state, statement, principal, origin).await;

    let response = match result {
        Ok(QueryOutput::Objects(objs)) => QueryResponse {
            objects: Some(objs.into_iter().map(ObjectJson::from).collect()),
            ..QueryResponse::default()
        },
        Ok(QueryOutput::Scored(rows)) => QueryResponse {
            objects: Some(
                rows.into_iter()
                    .map(|(obj, score)| ObjectJson::scored(obj, score))
                    .collect(),
            ),
            ..QueryResponse::default()
        },
        // `@vectorize` embedding jobs are enqueued by the engine on commit
        // (`Database::attach_vectorizer`), for every write path and output shape.
        Ok(QueryOutput::Single(obj)) => QueryResponse {
            object: Some(ObjectJson::from(obj)),
            ..QueryResponse::default()
        },
        Ok(QueryOutput::Done) => QueryResponse {
            ok: Some(true),
            ..QueryResponse::default()
        },
        Ok(QueryOutput::Page { objects, next_cursor }) => QueryResponse {
            objects: Some(objects.into_iter().map(ObjectJson::from).collect()),
            next_cursor,
            ..QueryResponse::default()
        },
        Ok(QueryOutput::Transaction(out)) => QueryResponse {
            transaction: Some(out.into()),
            ..QueryResponse::default()
        },
        // IdSet is an internal traversal carrier; the executor materializes it
        // before returning. Reaching this arm would be a bug in execute().
        Ok(QueryOutput::IdSet { .. }) | Ok(QueryOutput::IdSetWithFields { .. }) => unreachable!(
            "QueryOutput::IdSet variants should be materialized to Objects before leaving execute()"
        ),
        Err(e) => {
            // Client-caused errors are 4xx and only server faults are 5xx: see
            // `error_status` for the classification.
            let status = crate::error_status::classify_run(&e).query_status();
            return QueryResponse::error(status, format!("{e}"));
        }
    };
    (StatusCode::OK, Json(response))
}

pub(crate) async fn handle_health(
    State(state): State<Arc<AppState>>,
) -> String {
    format!(
        "ok (subscriptions: {})",
        state.db().subscriptions().subscription_count()
    )
}

pub(crate) async fn handle_status(
    State(state): State<Arc<AppState>>,
) -> Json<serde_json::Value> {
    let db = state.db();
    // Per-instance metering counters. The logical object/edge population lives
    // behind the engine — the host cannot dir-walk it — so RhypeDB exports it here.
    // The object/edge counts are O(n) count-only keyspace scans, cached behind a
    // short TTL so a burst of polls against this open (loopback-only) endpoint
    // triggers at most one scan per window (self-amplification bound). When a
    // scan fails, the numbers it would give are `null` and `storage_error` says
    // why: a 0 would read as an empty database.
    let counts = {
        let mut cache = state.metering_cache.lock().unwrap_or_else(|e| e.into_inner());
        match &*cache {
            Some((as_of, counts)) if as_of.elapsed() < METERING_CACHE_TTL => counts.clone(),
            _ => {
                let counts = db
                    .count_objects()
                    .and_then(|objects| Ok((objects, db.count_edges()?)))
                    .map_err(|e| e.to_string());
                *cache = Some((std::time::Instant::now(), counts.clone()));
                counts
            }
        }
    };
    let (objects, edges) = counts.as_ref().copied().ok().unzip();
    let mut storage_error = counts.err();

    let mut result = serde_json::json!({
        "subscriptions": db.subscriptions().subscription_count(),
        "network_subscriptions": state.network_subs.load(Ordering::Relaxed),
        "events_dropped": state.events_dropped.load(Ordering::Relaxed),
        "queries": state.queries_total.load(Ordering::Relaxed),
        "objects": objects,
        "edges": edges,
    });

    // MVCC snapshot pinning. Compaction keeps every version newer than the
    // oldest registered snapshot, so a non-zero `active_snapshots` paired with an
    // ever-growing `oldest_snapshot_lag` (versions behind head) means a
    // transaction or a read (an export to a slow client, say) is pinning GC and
    // disk use will grow on hot keys. Healthy idle: 0 / 0.
    {
        let tm = db.storage().txn_manager();
        let (distinct, holds) = tm.active_snapshot_stats();
        let min = tm.min_active_snapshot();
        let lag = if min == u64::MAX {
            0
        } else {
            tm.current_version().saturating_sub(min)
        };
        result["active_snapshots"] = serde_json::json!(distinct);
        result["active_snapshot_holds"] = serde_json::json!(holds);
        result["oldest_snapshot_lag"] = serde_json::json!(lag);
    }

    // Resident memory (Linux /proc/self/statm) when available — a live RSS signal
    // for memory metering. Omitted where unreadable (non-Linux / restricted CI).
    if let Some(rss) = process_rss_bytes() {
        result["rss_bytes"] = serde_json::json!(rss);
    }

    // Full-text index build state per @fulltext field (omitted when the schema
    // has none): `building` counts fields whose backfill is still running;
    // `.matches` refuses those with the same progress until they are `built`.
    let fulltext = db.fulltext_status();
    if !fulltext.is_empty() {
        let building = fulltext
            .iter()
            .filter(|s| s.state != rhypedb_engine::fulltext::BuildState::Built)
            .count();
        let indexes: Vec<serde_json::Value> = fulltext
            .iter()
            .map(|s| {
                serde_json::json!({
                    "name": s.name,
                    "state": s.state.as_str(),
                    "generation": s.generation,
                    "documents": s.documents,
                    "indexed": s.indexed,
                    "total": s.total,
                })
            })
            .collect();
        result["fulltext"] = serde_json::json!({
            "building": building,
            "failed": db.fulltext_tasks_failed(),
            "indexes": indexes,
        });
    }

    // False for a store an older rhypedb wrote with links in it, until
    // `POST /admin/rewrite-covers` repairs it: to-one hops then read the edge
    // index instead of the reverse entries' stored target ids (correct, slower).
    result["cover_peers_sound"] = serde_json::json!(db.cover_peers_sound());

    if let Some(vectorizer) = &state.vectorizer {
        match vectorizer.status() {
            Ok(status) => {
                let vectors_total: u64 = status.index_stats.iter().map(|s| s.vectors as u64).sum();
                let indexes: Vec<serde_json::Value> = status
                    .index_stats
                    .iter()
                    .map(|s| serde_json::json!({ "name": s.name, "vectors": s.vectors }))
                    .collect();
                result["vectors"] = serde_json::json!(vectors_total);
                result["vectorizer"] = serde_json::json!({
                    "pending": status.pending,
                    "indexes": indexes,
                    // Issue #18: the embedding model's fail-soft load state. `model_loaded`
                    // is true once ANY model has loaded successfully; `model_error` is the
                    // most recent load failure, if one is currently in effect (cleared as
                    // soon as a load succeeds). See `Vectorizer::model_loaded`/`model_error`.
                    "model_loaded": status.model_loaded,
                    "model_error": status.model_error,
                    // The cross-encoder reranker's own (separate) fail-soft load
                    // state — only ever non-default when `[vectorizer] cross_encoder`
                    // names a reranker model (it is `"off"` by default). See `Vectorizer::reranker_loaded`/`reranker_error`.
                    "reranker_loaded": status.reranker_loaded,
                    "reranker_error": status.reranker_error,
                });
            }
            Err(e) => {
                // Only the queue's length needs the storage: the models' state
                // is still known.
                result["vectors"] = serde_json::Value::Null;
                result["vectorizer"] = serde_json::json!({
                    "pending": null,
                    "indexes": null,
                    "model_loaded": vectorizer.model_loaded(),
                    "model_error": vectorizer.model_error(),
                    "reranker_loaded": vectorizer.reranker_loaded(),
                    "reranker_error": vectorizer.reranker_error(),
                });
                storage_error.get_or_insert(e.to_string());
            }
        }
    } else {
        // No `@vectorize` fields → no vector index → zero indexed vectors.
        result["vectors"] = serde_json::json!(0);
    }

    if let Some(e) = storage_error {
        result["storage_error"] = serde_json::json!(e);
    }

    Json(result)
}

/// Best-effort resident-set size of THIS process in bytes, from Linux
/// `/proc/self/statm` (field 2 = resident pages × page size). `None` off Linux or
/// if the file can't be read/parsed — the caller then omits `rss_bytes`. The
/// managed DB runs in an x86_64 Linux guest (4 KiB pages).
fn process_rss_bytes() -> Option<u64> {
    // statm fields (all in pages): size resident shared text lib data dt.
    let statm = std::fs::read_to_string("/proc/self/statm").ok()?;
    let resident_pages: u64 = statm.split_whitespace().nth(1)?.parse().ok()?;
    Some(resident_pages.saturating_mul(4096))
}

/// The open data-plane HTTP routes (no admin token): `POST /query`,
/// `GET /status`, `GET /health`, `GET /schema` and `GET /head`.
pub(crate) fn data_plane_router() -> Router<Arc<AppState>> {
    Router::new()
        .route("/query", post(handle_query))
        .route("/status", get(handle_status))
        .route("/health", get(handle_health))
        .route("/schema", get(handle_schema))
        .route("/head", get(head::handle_http))
}
