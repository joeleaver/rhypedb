//! Admin HTTP surface tests and their shared server harness.

mod auth;
mod backup;
mod export;
mod import;
mod migrations;
mod reload;

use super::*;
use crate::query_cache::QueryCache;
use rhypedb_engine::database::Database;
use rhypedb_engine::object::{FieldMap, Value};
use rhypedb_schema::parser::parse_schema;
use rhypedb_schema::{FieldType, ScalarType};

/// Build the admin app over a fresh temp DB with `n` User rows, serve it on an
/// ephemeral port, and return the base URL. The temp dir + server task are
/// leaked for the lifetime of the test process (fine for a unit test).
async fn spawn(token: Option<&str>, rows: i64) -> String {
    spawn_app(token, rows).await.0
}

/// Like [`spawn`] but also returns the `Arc<AppState>` so a test can inspect
/// the live handle directly (e.g. assert it hot-reloaded). The temp dir +
/// server task are leaked for the test process lifetime.
async fn spawn_app(token: Option<&str>, rows: i64) -> (String, Arc<AppState>) {
    let dir = tempfile::tempdir().unwrap();
    let sdl = r#"type User { score: i64 }"#;
    let schema_path = dir.path().join("schema.rhype");
    std::fs::write(&schema_path, sdl).unwrap();
    let db = Database::open(parse_schema(sdl).unwrap(), dir.path()).unwrap();
    crate::converters::register_builtins(&db);
    for i in 0..rows {
        let mut f = FieldMap::new();
        f.insert("score".into(), Value::I64(i));
        db.create("User", f).unwrap();
    }
    let data_dir = dir.path().to_path_buf();
    std::mem::forget(dir); // keep the data dir alive
    let state = Arc::new(AppState {
        db: arc_swap::ArcSwap::from(db),
        vectorizer: None,
        query_cache: QueryCache::new(16),
        admin_token: token.map(|s| s.to_string()),
        reload_lock: tokio::sync::RwLock::new(()),
    query_slots: std::sync::Arc::new(tokio::sync::Semaphore::new(4)),
        pending_reload_schemas: std::sync::Mutex::new(std::collections::HashMap::new()),
        data_dir,
        schema_path,
        default_ef: None,
        default_rerank: None,
        graceful_drain: std::time::Duration::from_secs(20),
        worker_quiesce_budget: std::time::Duration::from_secs(10),
        network_subs: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        events_dropped: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
        query_governor: None,
        queries_total: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0)),
        metering_cache: std::sync::Mutex::new(None),
        rules: None,
        principal_source: None,
    });
    let app = Router::new()
        .merge(admin_router(state.clone()))
        .with_state(state.clone());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (format!("http://{addr}"), state)
}

/// The live handle's declared type for `Type.field`.
fn field_kind(state: &Arc<AppState>, ty: &str, field: &str) -> FieldType {
    state
        .db()
        .schema()
        .get_type(ty)
        .unwrap()
        .get_field(field)
        .unwrap()
        .field_type
        .clone()
}
