//! Field-type migration endpoints: start, list, detail, pause/resume/cancel,
//! cutover, quarantine + retry, and the SSE event stream.

use std::sync::Arc;
use std::time::Duration;

use axum::extract::{Path, Query, State};
use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value as JsonValue};
use tokio_stream::wrappers::ReceiverStream;
use tokio_stream::StreamExt;

use rhypedb_engine::database::{MigrationEvent, MigrationFilter, MigrationPlanSpec};
use rhypedb_engine::ErrorPolicy;

use crate::AppState;

use super::reload::ensure_reload_watcher;
use super::render::{
    bad_request, err_response, event_json, event_name, field_type_from_str, policy_from_str,
    progress_json, quarantine_json, str_to_status, summary_json,
};
use super::{spawn_blocking_engine, verb};

// ---------------------------------------------------------------------------
// Request body for POST /admin/migrations
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
pub(super) struct CreateMigrationRequest {
    #[serde(rename = "type")]
    type_name: String,
    field: String,
    /// Target scalar kind name, SDL spelling (e.g. "f64", "i64", "String").
    to: String,
    converter: String,
    #[serde(default)]
    converter_version: u32,
    #[serde(default)]
    chunk: u64,
    #[serde(default)]
    parallel: Option<u8>,
    #[serde(default)]
    policy: Option<String>,
    #[serde(default)]
    dry_run: bool,
    #[serde(default)]
    quarantine_cap: u64,
}

// ---------------------------------------------------------------------------
// Handlers
// ---------------------------------------------------------------------------

pub(super) async fn start(
    State(state): State<Arc<AppState>>,
    Json(req): Json<CreateMigrationRequest>,
) -> Response {
    let Some(target) = field_type_from_str(&req.to) else {
        return bad_request(&format!("unknown target type {:?}", req.to));
    };
    let policy = match req.policy.as_deref().map(policy_from_str) {
        None => ErrorPolicy::Stop,
        Some(Some(p)) => p,
        Some(None) => return bad_request("policy must be one of stop|skip|quarantine"),
    };
    let spec = MigrationPlanSpec {
        type_name: req.type_name,
        field_name: req.field,
        target_field_type: target,
        converter_name: req.converter,
        converter_version: req.converter_version,
        chunk_size: req.chunk,
        error_policy: policy,
        dry_run: req.dry_run,
        quarantine_cap: req.quarantine_cap,
        parallel_degree: req.parallel,
    };
    // Hold the schema-epoch read guard across the arm so a hot-reload (write
    // guard) can't swap the handle between create and the hook being armed.
    let _epoch = state.reload_lock.read().await;
    let db = state.db();
    match spawn_blocking_engine(move || db.start_field_type_migration_async(spec)).await {
        Ok(handle) => {
            // Register the completion watcher so the live handle hot-reloads to
            // the post-cutover schema when this plan finishes — no restart.
            ensure_reload_watcher(&state, handle.plan_id);
            (
                StatusCode::OK,
                Json(json!({
                    "migration_id": handle.plan_id,
                    "created_at_ms": handle.created_at_ms,
                })),
            )
                .into_response()
        }
        Err(e) => err_response(e),
    }
}

#[derive(Deserialize)]
pub(super) struct ListQuery {
    status: Option<String>,
    #[serde(rename = "type")]
    type_name: Option<String>,
}

pub(super) async fn list(State(state): State<Arc<AppState>>, Query(q): Query<ListQuery>) -> Response {
    let status = match q.status.as_deref().map(str_to_status) {
        None => None,
        Some(Some(s)) => Some(s),
        Some(None) => return bad_request("unknown status filter"),
    };
    let filter = MigrationFilter {
        status,
        type_name: q.type_name,
    };
    let db = state.db();
    match spawn_blocking_engine(move || db.list_migrations_filtered(&filter)).await {
        Ok(rows) => {
            let arr: Vec<JsonValue> = rows.iter().map(summary_json).collect();
            (StatusCode::OK, Json(json!({ "migrations": arr }))).into_response()
        }
        Err(e) => err_response(e),
    }
}

pub(super) async fn detail(State(state): State<Arc<AppState>>, Path(id): Path<u64>) -> Response {
    let db = state.db();
    match spawn_blocking_engine(move || db.query_migration_progress(id)).await {
        Ok(p) => (StatusCode::OK, Json(progress_json(&p))).into_response(),
        Err(e) => err_response(e),
    }
}

pub(super) async fn pause(State(state): State<Arc<AppState>>, Path(id): Path<u64>) -> Response {
    verb(state, move |db| db.pause_migration(id)).await
}

pub(super) async fn resume(State(state): State<Arc<AppState>>, Path(id): Path<u64>) -> Response {
    // Hold the schema-epoch read guard across the resume so a hot-reload (write
    // guard) can't swap the handle while resume arms the hook on it — the same
    // arm-vs-swap fence `start` uses. (`resume_field_type_migration` drives the
    // plan inline to completion, so this also serializes the whole resume vs a
    // reload; a concurrent reload waits, then sees the settled plan.)
    let _epoch = state.reload_lock.read().await;
    let db = state.db();
    match spawn_blocking_engine(move || db.resume_field_type_migration(id)).await {
        Ok(()) => {
            // A resumed plan may now be Completed (it drives inline) — arm a
            // watcher whose subscribe-then-recheck reloads the live handle even
            // though completion already happened. Idempotent (stash consumed once).
            ensure_reload_watcher(&state, id);
            (StatusCode::OK, Json(json!({ "ok": true }))).into_response()
        }
        Err(e) => err_response(e),
    }
}

pub(super) async fn cancel(State(state): State<Arc<AppState>>, Path(id): Path<u64>) -> Response {
    verb(state, move |db| db.cancel_migration(id)).await
}

pub(super) async fn cutover(State(state): State<Arc<AppState>>, Path(id): Path<u64>) -> Response {
    verb(state, move |db| db.cutover_migration(id)).await
}

pub(super) async fn quarantine(State(state): State<Arc<AppState>>, Path(id): Path<u64>) -> Response {
    let db = state.db();
    match spawn_blocking_engine(move || db.list_quarantined(id)).await {
        Ok(rows) => {
            let arr: Vec<JsonValue> = rows.iter().map(quarantine_json).collect();
            (StatusCode::OK, Json(json!({ "quarantined": arr }))).into_response()
        }
        Err(e) => err_response(e),
    }
}

#[derive(Deserialize)]
pub(super) struct RetryQuarantineRequest {
    new_converter: String,
    /// Specific object ids to retry; empty / omitted → every quarantined row.
    #[serde(default)]
    ids: Vec<u64>,
}

pub(super) async fn retry_quarantine(
    State(state): State<Arc<AppState>>,
    Path(id): Path<u64>,
    Json(req): Json<RetryQuarantineRequest>,
) -> Response {
    let db = state.db();
    let resolved = spawn_blocking_engine(move || {
        // Empty ids → retry the whole current quarantine set.
        let ids = if req.ids.is_empty() {
            db.list_quarantined(id)?
                .into_iter()
                .map(|q| q.object_id)
                .collect::<Vec<_>>()
        } else {
            req.ids
        };
        db.retry_quarantined(id, &ids, &req.new_converter)
    })
    .await;
    match resolved {
        Ok(n) => (StatusCode::OK, Json(json!({ "resolved": n }))).into_response(),
        Err(e) => err_response(e),
    }
}

/// SSE stream of `MigrationEvent`s for one plan. Bridges the engine's blocking
/// `std::sync::mpsc` channel to an async stream: a `spawn_blocking` forwarder
/// drains `recv_timeout(2s)` into a bounded tokio channel and exits on a
/// terminal event, on the client disconnecting (tokio sender closed), or on the
/// hub dropping the engine sender — so it never parks a thread forever.
pub(super) async fn events(State(state): State<Arc<AppState>>, Path(id): Path<u64>) -> Response {
    let engine_rx = state.db().subscribe_migration_events(id);
    let (tx, rx) = tokio::sync::mpsc::channel::<MigrationEvent>(64);
    tokio::task::spawn_blocking(move || loop {
        match engine_rx.recv_timeout(Duration::from_secs(2)) {
            Ok(ev) => {
                // A terminal event ENDS the stream (CutoverDone is NOT terminal —
                // a StatusChanged(Completed) always follows it). Mirrors the
                // engine's MigrationEvent::is_terminal.
                let terminal = ev.is_terminal();
                // try_send (never block): a slow/hung-but-connected client must
                // not park this blocking-pool thread on a full channel. Events are
                // a best-effort, non-replayed live stream, so a dropped frame under
                // backpressure is acceptable; only a CLOSED receiver (client gone)
                // ends the forwarder.
                match tx.try_send(ev) {
                    Ok(()) => {}
                    Err(tokio::sync::mpsc::error::TrySendError::Full(_)) => {}
                    Err(tokio::sync::mpsc::error::TrySendError::Closed(_)) => break,
                }
                if terminal {
                    break;
                }
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                if tx.is_closed() {
                    break; // client gone; stop parking on recv
                }
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
        }
    });
    let stream = ReceiverStream::new(rx).map(|ev| {
        Ok::<Event, std::convert::Infallible>(
            Event::default()
                .event(event_name(&ev))
                .json_data(event_json(&ev))
                .unwrap_or_else(|_| Event::default().data("{}")),
        )
    });
    Sse::new(stream).keep_alive(KeepAlive::default()).into_response()
}
