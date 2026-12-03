//! Logical import: apply a streamed NDJSON dump to the live database.

use std::sync::Arc;

use axum::extract::{Query, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use serde_json::json;

use crate::AppState;

use super::render::bad_request;

#[derive(Deserialize)]
pub(super) struct ImportQuery {
    vectors: Option<String>,
}

/// Per-process monotonic counter making each online-import temp file unique even
/// when two imports read the clock in the same instant.
static IMPORT_NONCE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Removes a temp file on drop unless disarmed — so a cancelled handler (client
/// disconnect) does not leak the streamed file into the data dir.
struct TempFileGuard(std::path::PathBuf);
impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn server_error(msg: &str) -> Response {
    (StatusCode::INTERNAL_SERVER_ERROR, Json(json!({ "error": msg }))).into_response()
}

/// `POST /admin/import/stream` — apply a logical NDJSON dump to the LIVE
/// database (additive, insert-only, refuses id collisions; see
/// `run_online_import`). The body is streamed to a temp file (OOM-safe) before
/// being applied on the blocking pool. Refused with 409 while a field-type
/// migration is in flight; a concurrent hot-reload is fenced for the apply.
pub(super) async fn import_stream(
    State(state): State<Arc<AppState>>,
    Query(q): Query<ImportQuery>,
    body: axum::body::Body,
) -> Response {
    let vectors = match q.vectors.as_deref() {
        None | Some("raw") => crate::import::VectorImportMode::Raw,
        Some("none") => crate::import::VectorImportMode::None,
        Some("reembed") => crate::import::VectorImportMode::Reembed,
        Some(other) => {
            return bad_request(&format!(
                "unknown vectors mode '{other}' (expected raw|none|reembed)"
            ));
        }
    };

    // Unique temp path (pid + monotonic nonce + clock) so concurrent imports
    // never collide on the file. The guard removes it on EVERY exit, including
    // handler cancellation.
    let nonce = IMPORT_NONCE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp = state.data_dir.join(format!(
        ".rhypedb-online-import-{}-{nonce}-{nanos}.ndjson",
        std::process::id()
    ));
    let _tmp_guard = TempFileGuard(tmp.clone());

    // Stream the body to the temp file FIRST — no locks held during the
    // (potentially large) upload. A write failure here is a server-side IO error.
    if let Err(m) = stream_body_to_file(body, &tmp).await {
        return server_error(&m);
    }

    // Fence a concurrent hot-reload (like /query) and refuse a migration in
    // flight, then apply on the blocking pool. (The fence is held for the whole
    // apply — a long import blocks a reload for its duration, which is intended:
    // the import needs a stable schema.)
    let _epoch = state.reload_lock.read().await;
    let db = state.db();
    let migrating = db.migrating_fields();
    if migrating > 0 {
        return (
            StatusCode::CONFLICT,
            Json(json!({
                "error": format!(
                    "cannot import while a field-type migration is in progress ({migrating} field(s))"
                )
            })),
        )
            .into_response();
    }

    let vectorizer = state.vectorizer.clone();
    let apply_path = tmp.clone();
    let result = tokio::task::spawn_blocking(move || {
        crate::import::run_online_import(&apply_path, &db, vectors, vectorizer.as_deref())
    })
    .await;

    match result {
        Ok(Ok(report)) => (
            StatusCode::OK,
            Json(json!({
                "ok": true,
                "types": report.types,
                "objects": report.objects,
                "edges": report.edges,
                "vectors": report.vectors,
                "reembed_enqueued": report.reembed_enqueued,
            })),
        )
            .into_response(),
        // Import errors are dump/schema/collision issues (client-facing).
        Ok(Err(msg)) => bad_request(&msg),
        Err(join) => server_error(&format!("import task failed: {join}")),
    }
}

/// Stream a request body to `path`, bounded memory (one chunk at a time).
async fn stream_body_to_file(
    body: axum::body::Body,
    path: &std::path::Path,
) -> Result<(), String> {
    use tokio::io::AsyncWriteExt;
    use tokio_stream::StreamExt;
    let mut file = tokio::fs::File::create(path)
        .await
        .map_err(|e| format!("create temp import file: {e}"))?;
    let mut stream = body.into_data_stream();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk.map_err(|e| format!("read request body: {e}"))?;
        file.write_all(&chunk)
            .await
            .map_err(|e| format!("write temp import file: {e}"))?;
    }
    file.flush()
        .await
        .map_err(|e| format!("flush temp import file: {e}"))?;
    Ok(())
}
