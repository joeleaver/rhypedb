//! Storage maintenance endpoints, mounted on the token-gated admin router:
//! `POST /admin/compact` and `POST /admin/rewrite-covers`.

use std::sync::Arc;

use axum::extract::State;
use axum::Json;

use crate::state::AppState;

/// Force-flush the active memtable + compact all SST files into one.
/// Operational (mutating + expensive), so gated by `RHYPEDB_ADMIN_TOKEN`
/// alongside the migration admin routes — the route is registered inside
/// `admin::admin_router`, not on the open router. For benchmarking and manual
/// triggering; auto-compaction is the proper long-term answer.
pub(crate) async fn handle_admin_compact(
    State(state): State<Arc<AppState>>,
) -> Json<serde_json::Value> {
    let storage = state.db().storage().clone();
    let t0 = std::time::Instant::now();
    let flush_result = tokio::task::spawn_blocking({
        let storage = storage.clone();
        move || storage.flush()
    })
    .await;
    let flush_ms = t0.elapsed().as_millis();

    let t1 = std::time::Instant::now();
    let compact_result = tokio::task::spawn_blocking({
        let storage = storage.clone();
        move || storage.compact()
    })
    .await;
    let compact_ms = t1.elapsed().as_millis();

    let flush_ok = matches!(&flush_result, Ok(Ok(_)));
    let compact_ok = matches!(&compact_result, Ok(Ok(_)));
    let flush_err = match &flush_result {
        Ok(Err(e)) => Some(e.to_string()),
        Err(e) => Some(e.to_string()),
        Ok(Ok(_)) => None,
    };
    let compact_err = match &compact_result {
        Ok(Err(e)) => Some(e.to_string()),
        Err(e) => Some(e.to_string()),
        Ok(Ok(_)) => None,
    };

    Json(serde_json::json!({
        "flush_ok": flush_ok,
        "flush_ms": flush_ms,
        "flush_error": flush_err,
        "compact_ok": compact_ok,
        "compact_ms": compact_ms,
        "compact_error": compact_err,
    }))
}

/// Bring every stored cover up to the current rules (`Database::rewrite_covers`):
/// shrinks covers an older rhypedb wrote and repairs their to-one target ids,
/// after which `/status` reports `cover_peers_sound: true`. Runs in batches
/// alongside normal traffic; safe to interrupt and rerun. Compact afterwards
/// (`/admin/compact`) to reclaim the space it frees. Gated with the rest of
/// the admin surface.
pub(crate) async fn handle_admin_rewrite_covers(
    State(state): State<Arc<AppState>>,
) -> Json<serde_json::Value> {
    let db = state.db();
    let t0 = std::time::Instant::now();
    let result = tokio::task::spawn_blocking({
        let db = db.clone();
        move || db.rewrite_covers()
    })
    .await;
    let ms = t0.elapsed().as_millis();
    match result {
        Ok(Ok(stats)) => Json(serde_json::json!({
            "ok": true,
            "ms": ms,
            "objects": stats.objects,
            "rev_edges_rewritten": stats.rev_edges_rewritten,
            "index_entries_rewritten": stats.index_entries_rewritten,
            "cover_peers_sound": db.cover_peers_sound(),
        })),
        Ok(Err(e)) => Json(serde_json::json!({ "ok": false, "ms": ms, "error": e.to_string() })),
        Err(e) => Json(serde_json::json!({ "ok": false, "ms": ms, "error": e.to_string() })),
    }
}
