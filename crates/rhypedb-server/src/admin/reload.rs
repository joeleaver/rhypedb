//! In-place schema hot-reload (`POST /admin/reload`) and the watchers that
//! auto-reload the live handle when a migration completes.

use std::sync::Arc;
use std::time::Duration;

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Value as JsonValue};

use rhypedb_engine::database::{Database, MigrationEvent, MigrationSummary};
use rhypedb_engine::{EngineError, MigrationStatus};
use rhypedb_schema::parser::parse_schema;
use rhypedb_schema::Schema;

use crate::AppState;

use super::render::{bad_request, err_response};
use super::spawn_blocking_engine;

// ---------------------------------------------------------------------------
// In-place schema hot-reload
// ---------------------------------------------------------------------------

/// `POST /admin/reload` — body is the updated SDL. Hot-reloads the live handle in
/// place so the operator never has to restart the server to pick up a schema
/// change (e.g. after a `change_field_type` migration cuts over). `400` on a
/// parse error; `409` if a migration is still in flight; on a rebuild error the
/// old handle stays live and serving.
///
/// The reload runs the same catalog reconcile as a reopen, with its limits: a
/// field-kind change with no settled plan is refused (`FieldKindChanged`) and a
/// type/field drop needs the shrink opt-in. NOTE: like a reopen, NEWLY adding
/// `@indexed`/`@unique` to an already-populated field does NOT backfill the
/// secondary index for existing rows — only rows written after the reload are
/// indexed. (`@fulltext` IS different: adding, reconfiguring or removing it
/// starts a background backfill / rebuild / drop, reported under `fulltext` on
/// `GET /status`; `.matches` refuses with progress until the build is done.)
/// The intended use is picking up a post-cutover field-kind flip, not arbitrary
/// index/constraint changes on populated data.
pub(super) async fn reload(State(state): State<Arc<AppState>>, body: String) -> Response {
    let schema = match parse_schema(&body) {
        Ok(s) => s,
        Err(e) => return bad_request(&format!("schema parse error: {e}")),
    };
    match do_reload(&state, schema).await {
        Ok(new) => {
            let types: Vec<JsonValue> = new
                .schema()
                .types
                .iter()
                .map(|(name, td)| json!({ "type": name, "fields": td.fields.len() }))
                .collect();
            (StatusCode::OK, Json(json!({ "ok": true, "schema": types }))).into_response()
        }
        Err(e) => err_response(e),
    }
}

/// Swap the live `Database` handle for a fresh one built on the SAME storage
/// under `target_schema`. The schema-epoch WRITE guard drains in-flight
/// schema-driven ops (query execute, migration `start`) and blocks new ones for
/// the swap, so nothing straddles it. The engine refuses
/// (`ReloadBlockedByActiveMigration` → 409) if any migration hook is still
/// armed; a failed rebuild leaves the old handle untouched (no brick). Returns
/// the new handle.
async fn do_reload(state: &Arc<AppState>, target_schema: Schema) -> Result<Arc<Database>, EngineError> {
    let _epoch = state.reload_lock.write().await;
    let db = state.db();
    let new = spawn_blocking_engine(move || db.reload_handle(target_schema)).await?;
    state.db.store(new.clone());
    Ok(new)
}

/// Look up `plan_id` and, if the live handle is stale w.r.t. it, arm a reload
/// watcher. Used by `start` / `resume` after a verb returns.
pub(super) fn ensure_reload_watcher(state: &Arc<AppState>, plan_id: u64) {
    let db = state.db();
    match db.list_migrations() {
        Ok(all) => {
            if let Some(s) = all.iter().find(|s| s.plan_id == plan_id) {
                arm_reload_watcher(state, s);
            }
        }
        Err(e) => eprintln!("reload watcher: could not read plan {plan_id}: {e}"),
    }
}

/// If the live handle is STALE w.r.t. this plan's target kind, stash the target
/// schema and spawn a completion watcher. No-op when:
/// - the plan can never flip the catalog (dry-run / Cancelled / DryRunCompleted),
/// - the target kind is non-scalar (`change_field_type` never produces this), or
/// - the live handle ALREADY declares the target kind (opened with the target
///   SDL, or already reloaded — keeps this idempotent and skips the common
///   already-correct case).
///
/// Otherwise the watcher (see [`spawn_reload_watcher`]) hot-reloads on completion
/// — covering the still-Running, the just-`Completed` (e.g. a synchronous
/// `resume`), and the post-restart cases uniformly.
fn arm_reload_watcher(state: &Arc<AppState>, s: &MigrationSummary) {
    if s.dry_run
        || matches!(
            s.status,
            MigrationStatus::Cancelled | MigrationStatus::DryRunCompleted
        )
    {
        return;
    }
    let Some(target) = s.target_field_type.clone() else {
        eprintln!(
            "reload watcher: plan {} has a non-scalar target; skipping auto-reload",
            s.plan_id
        );
        return;
    };
    let db = state.db();
    let already_target = db
        .schema()
        .get_type(&s.type_name)
        .and_then(|t| t.get_field(&s.field_name))
        .map(|f| f.field_type == target)
        .unwrap_or(false);
    if already_target {
        return;
    }
    let Some(schema) = db.schema().with_field_type(&s.type_name, &s.field_name, target) else {
        return;
    };
    state
        .pending_reload_schemas
        .lock()
        .unwrap()
        .insert(s.plan_id, schema);
    spawn_reload_watcher(state.clone(), s.plan_id);
}

/// Watch one plan and hot-reload the live handle to the stashed target schema
/// when it reaches `Completed`. The engine event hub is **non-replayed** (a
/// subscriber attached after an event was published never sees it), and the
/// driver runs concurrently with — or, on the `resume`/startup paths, BEFORE —
/// this call. So after subscribing we RE-CHECK the plan's status: if it already
/// `Completed`, reload directly. This subscribe-then-recheck closes the race
/// where a fast/empty migration (or a synchronous resume) settles before we
/// subscribe. Otherwise we wait for the live `Completed` event.
fn spawn_reload_watcher(state: Arc<AppState>, plan_id: u64) {
    // Subscribe FIRST, so any event published from here on is delivered; the
    // recheck below then covers anything published just before the subscribe.
    let engine_rx = state.db().subscribe_migration_events(plan_id);
    let (tx, mut rx) = tokio::sync::mpsc::channel::<MigrationEvent>(16);
    tokio::task::spawn_blocking(move || loop {
        match engine_rx.recv_timeout(Duration::from_secs(2)) {
            Ok(ev) => {
                let terminal = ev.is_terminal();
                if tx.blocking_send(ev).is_err() {
                    break; // consumer gone
                }
                if terminal {
                    break;
                }
            }
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
                if tx.is_closed() {
                    break;
                }
            }
            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => break,
        }
    });
    tokio::spawn(async move {
        // Recheck: catch a completion that landed before we subscribed.
        if migration_completed(&state, plan_id).await {
            try_reload_from_stash(&state, plan_id).await;
            state.pending_reload_schemas.lock().unwrap().remove(&plan_id);
            return;
        }
        while let Some(ev) = rx.recv().await {
            if matches!(
                ev,
                MigrationEvent::StatusChanged {
                    status: MigrationStatus::Completed,
                    ..
                }
            ) {
                try_reload_from_stash(&state, plan_id).await;
            }
            if ev.is_terminal() {
                // Cancelled / Failed (or an already-handled Completed): clear any
                // remaining stash and stop watching.
                state.pending_reload_schemas.lock().unwrap().remove(&plan_id);
                break;
            }
        }
    });
}

/// Consume the stashed target schema for `plan_id` (removing it, so the reload
/// fires at most once even with a duplicate watcher) and hot-reload to it.
async fn try_reload_from_stash(state: &Arc<AppState>, plan_id: u64) {
    let schema = state.pending_reload_schemas.lock().unwrap().remove(&plan_id);
    if let Some(schema) = schema
        && let Err(e) = do_reload(state, schema).await
    {
        eprintln!("auto-reload after migration {plan_id} completed failed: {e}");
    }
}

/// Current status of `plan_id` is `Completed` (best-effort; `false` on any error).
async fn migration_completed(state: &Arc<AppState>, plan_id: u64) -> bool {
    let db = state.db();
    matches!(
        spawn_blocking_engine(move || db.query_migration_progress(plan_id)).await,
        Ok(p) if p.status == MigrationStatus::Completed
    )
}

/// Re-arm reload watchers at startup for every migration plan a prior run left
/// behind. `arm_reload_watcher` self-filters: it arms only plans whose target
/// kind the live handle does not yet declare (i.e. the handle is stale), so a
/// plan that finished its backfill post-restart — including one that completes in
/// the `resume_inflight` window between open and here — still hot-reloads, while
/// already-correct plans are skipped.
pub(crate) fn resume_reload_watchers(state: &Arc<AppState>) {
    let db = state.db();
    match db.list_migrations() {
        Ok(plans) => {
            for s in &plans {
                arm_reload_watcher(state, s);
            }
        }
        Err(e) => eprintln!("reload watchers: could not list plans at startup: {e}"),
    }
}
