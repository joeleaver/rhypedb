//! Server tests over an in-process [`AppState`]: the HTTP data plane, the
//! binary protocol, graceful shutdown, schema introspection and subscriptions.
//! This module holds their shared fixtures.

mod error_status_table;
mod http;
mod http_status;
mod introspection;
mod serve;
mod subscriptions;
mod heartbeats;
mod tcp;

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

use arc_swap::ArcSwap;
use axum::extract::State;
use axum::http::StatusCode;
use axum::routing::get;
use axum::{Json, Router};
use rhypedb_engine::database::Database;
use rhypedb_engine::object::Value;
use rhypedb_schema::parser::parse_schema;
use rhypedb_subscribe::ChangeEvent;
use tokio::io::duplex;
use tokio::net::TcpListener;

use crate::exec::{execute_query, query_slot_count};
use crate::http::{bearer_from_headers, handle_health, handle_query, handle_status, QueryRequest};
use crate::introspection::{handle_schema, schema_introspection};
use crate::query_cache::{self, QueryCache};
use crate::serve::serve;
use crate::state::AppState;
use crate::tcp::handle_connection_stream;
use crate::tcp::subscriptions::{write_event_push, EVENT_CHANNEL_CAP};
use crate::protocol;

fn test_state() -> Arc<AppState> {
    // Governor off in the shared test fixture so existing server tests stay
    // unbounded; the governor's behaviour is covered in rhypedb-query.
    test_state_with_governor(None)
}

fn test_state_with_governor(
    query_governor: Option<rhypedb_query::GovernorLimits>,
) -> Arc<AppState> {
    test_state_full(
        r#"
            type User {
                name: String
                age: u32
            }
            "#,
        query_governor,
    )
}

/// An `AppState` over an arbitrary schema (`sdl`), governor optional.
fn test_state_full(
    sdl: &str,
    query_governor: Option<rhypedb_query::GovernorLimits>,
) -> Arc<AppState> {
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(sdl).unwrap();
    let db = Database::open(schema, dir.path()).unwrap();
    let data_dir = dir.path().to_path_buf();
    // Leak the tempdir — it will live for the test process lifetime.
    std::mem::forget(dir);
    let schema_path = data_dir.join("schema.rhype");
    Arc::new(AppState {
        db: ArcSwap::from(db),
        vectorizer: None,
        query_cache: QueryCache::new(query_cache::DEFAULT_CACHE_SIZE),
        admin_token: None,
        reload_lock: tokio::sync::RwLock::new(()),
    query_slots: Arc::new(tokio::sync::Semaphore::new(query_slot_count())),
        pending_reload_schemas: std::sync::Mutex::new(HashMap::new()),
        data_dir,
        schema_path,
        default_ef: None,
        default_rerank: None,
        graceful_drain: std::time::Duration::from_secs(20),
        worker_quiesce_budget: std::time::Duration::from_secs(10),
        network_subs: Arc::new(AtomicUsize::new(0)),
        events_dropped: Arc::new(AtomicU64::new(0)),
        query_governor,
        queries_total: Arc::new(AtomicU64::new(0)),
        metering_cache: std::sync::Mutex::new(None),
        rules: None,
        principal_source: None,
    })
}

/// A rules-ON `AppState` (schema `User { name, age }`) for the P4 authz-path tests: compiles
/// `rules_src` against the live schema and installs a `JwtSource` over `signer`'s public key.
fn test_state_with_rules(
    rules_src: &str,
    signer: &rhypedb_authz::jose::test_support::SigningKeypair,
) -> Arc<AppState> {
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema("type User { name: String  age: u32 }").unwrap();
    let db = Database::open(schema, dir.path()).unwrap();
    let data_dir = dir.path().to_path_buf();
    std::mem::forget(dir);
    let schema_path = data_dir.join("schema.rhype");
    let rules = Some(Arc::new(
        rhypedb_authz::RulesProgram::compile(rules_src, db.schema()).unwrap(),
    ));
    let jwks = rhypedb_authz::Jwks::new(vec![signer.jwk()]);
    let principal_source = Some(Arc::new(rhypedb_authz::JwtSource::new(jwks)));
    Arc::new(AppState {
        db: ArcSwap::from(db),
        vectorizer: None,
        query_cache: QueryCache::new(query_cache::DEFAULT_CACHE_SIZE),
        admin_token: None,
        reload_lock: tokio::sync::RwLock::new(()),
    query_slots: Arc::new(tokio::sync::Semaphore::new(query_slot_count())),
        pending_reload_schemas: std::sync::Mutex::new(HashMap::new()),
        data_dir,
        schema_path,
        default_ef: None,
        default_rerank: None,
        graceful_drain: std::time::Duration::from_secs(20),
        worker_quiesce_budget: std::time::Duration::from_secs(10),
        network_subs: Arc::new(AtomicUsize::new(0)),
        events_dropped: Arc::new(AtomicU64::new(0)),
        query_governor: None,
        queries_total: Arc::new(AtomicU64::new(0)),
        metering_cache: std::sync::Mutex::new(None),
        rules,
        principal_source,
    })
}

fn now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs()
}

fn mint(signer: &rhypedb_authz::jose::test_support::SigningKeypair, sub: &str) -> String {
    let now = now_secs();
    signer.sign(&rhypedb_authz::Claims {
        iss: "iss".into(),
        sub: sub.into(),
        aud: "aud".into(),
        iat: now,
        exp: now + 3600,
        jti: "j".into(),
        claims: None,
    })
}
