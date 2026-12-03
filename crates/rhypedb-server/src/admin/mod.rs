//! Card 5: HTTP admin surface for field-type migrations.
//!
//! Routes live under `/admin/*` (migrations, `/admin/reload`, `/admin/compact`)
//! and are gated by a single static token (`RHYPEDB_ADMIN_TOKEN`, read once at
//! startup): unset → 403, mismatch → 401. A quick safety net; real RBAC is a
//! separate epic. Engine calls are blocking, so each handler hops onto
//! `spawn_blocking` (the established pattern from `handle_admin_compact`).
//! Responses are built with `serde_json::json!` over the engine's public structs
//! so the engine stays serde-free.

mod backup;
mod export;
mod import;
mod migrations;
mod reload;
mod render;
#[cfg(test)]
mod tests;

use std::sync::Arc;

use axum::extract::{Request, State};
use axum::http::{header, StatusCode};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde_json::json;

use rhypedb_engine::EngineError;

use crate::AppState;

use backup::{backup, backup_stream};
use export::{export, export_stream};
use import::import_stream;
use migrations::{
    cancel, cutover, detail, events, list, pause, quarantine, resume, retry_quarantine, start,
};
use reload::reload;
use render::err_response;

pub(crate) use backup::reap_backup_temp_dirs;
pub(crate) use reload::resume_reload_watchers;

pub(crate) fn admin_router(state: Arc<AppState>) -> Router<Arc<AppState>> {
    Router::new()
        .route("/admin/migrations", post(start).get(list))
        .route("/admin/migrations/{id}", get(detail))
        .route("/admin/migrations/{id}/pause", post(pause))
        .route("/admin/migrations/{id}/resume", post(resume))
        .route("/admin/migrations/{id}/cancel", post(cancel))
        .route("/admin/migrations/{id}/cutover", post(cutover))
        .route("/admin/migrations/{id}/quarantine", get(quarantine))
        .route("/admin/migrations/{id}/quarantine/retry", post(retry_quarantine))
        .route("/admin/migrations/{id}/events", get(events))
        // In-place schema hot-reload (post-cutover stale handle, or general SDL
        // drift). Body = the updated SDL; refused while a migration is in flight.
        .route("/admin/reload", post(reload))
        // Force-flush + compact. Mutating + expensive, so gated like the rest of
        // the admin surface. The handler lives in lib.rs next to /query.
        .route("/admin/compact", post(crate::maintenance::handle_admin_compact))
        // Rewrite stored covers to the current rules and repair their to-one
        // target ids (an older rhypedb let them drift). Then compact.
        .route("/admin/rewrite-covers", post(crate::maintenance::handle_admin_rewrite_covers))
        // Physical backup: snapshot the live data dir. `POST /admin/backup`
        // writes a snapshot dir to a server path; `GET /admin/backup/stream`
        // streams the snapshot back as a tar.
        .route("/admin/backup", post(backup))
        .route("/admin/backup/stream", get(backup_stream))
        // Logical export: portable, version-independent NDJSON dump.
        // `POST /admin/export` writes it to a server path; `GET
        // /admin/export/stream` streams it back.
        .route("/admin/export", post(export))
        .route("/admin/export/stream", get(export_stream))
        // Logical import: apply a portable NDJSON dump to the LIVE database
        // (additive, non-atomic, upsert-by-id). Streamed body; refused with 409
        // while a field-type migration is in flight.
        .route("/admin/import/stream", post(import_stream))
        // Auth applies to these routes only (NOT /query, /status, /health).
        .route_layer(middleware::from_fn_with_state(state, admin_auth))
}

/// Gate every admin request on `RHYPEDB_ADMIN_TOKEN`. Unset → 403 (admin
/// disabled); present but the `Authorization: Bearer <token>` header is missing
/// or wrong → 401.
async fn admin_auth(State(state): State<Arc<AppState>>, req: Request, next: Next) -> Response {
    let Some(token) = state.admin_token.as_deref() else {
        return (
            StatusCode::FORBIDDEN,
            "admin endpoints disabled: set RHYPEDB_ADMIN_TOKEN\n",
        )
            .into_response();
    };
    let presented = req
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.strip_prefix("Bearer "));
    if presented != Some(token) {
        return (
            StatusCode::UNAUTHORIZED,
            "missing or invalid admin token\n",
        )
            .into_response();
    }
    next.run(req).await
}

// ---------------------------------------------------------------------------
// Shared helpers
// ---------------------------------------------------------------------------

/// Run a unit-returning engine verb on a blocking thread, mapping the result to
/// `{"ok": true}` / an error response.
pub(super) async fn verb<F>(state: Arc<AppState>, f: F) -> Response
where
    F: FnOnce(&rhypedb_engine::database::Database) -> Result<(), EngineError> + Send + 'static,
{
    let db = state.db();
    match spawn_blocking_engine(move || f(&db)).await {
        Ok(()) => (StatusCode::OK, Json(json!({ "ok": true }))).into_response(),
        Err(e) => err_response(e),
    }
}

/// Run a blocking engine closure on the blocking pool, flattening a join panic
/// into a generic storage error.
pub(super) async fn spawn_blocking_engine<T, F>(f: F) -> Result<T, EngineError>
where
    T: Send + 'static,
    F: FnOnce() -> Result<T, EngineError> + Send + 'static,
{
    match tokio::task::spawn_blocking(f).await {
        Ok(r) => r,
        Err(join) => Err(EngineError::Storage(rhypedb_storage::Error::Io(
            std::io::Error::other(format!("admin task panicked: {join}")),
        ))),
    }
}
