//! Query execution shared by the HTTP and binary-protocol paths: a parsed query
//! runs on the blocking pool, under a concurrency slot and the schema-epoch
//! read guard.

use std::sync::atomic::Ordering;
use std::sync::Arc;

use rhypedb_query::executor::{ExecContext, QueryOutput};

use crate::state::AppState;

/// Parse and execute a query, returning either the result or an error message. `principal` is the
/// connection's verified identity (P4) — anonymous until a `REQ_AUTH` frame set it. `origin` is the
/// request's write origin, stamped on every change event the query's writes produce.
/// Execute `query` off the async runtime: a query is CPU-bound and can run for the governor's
/// whole deadline, so running it on a runtime worker starves every other connection on a small
/// (1-2 vCPU) deployment — including health checks. The schema-epoch read guard is taken on the
/// blocking thread, and `query_slots` bounds how many run at once.
pub(crate) async fn run_query(
    state: &Arc<AppState>,
    query: Arc<rhypedb_query::ast::Query>,
    principal: rhypedb_authz::Principal,
    origin: Option<u64>,
) -> Result<QueryOutput, rhypedb_query::QueryError> {
    use rhypedb_query::QueryError;
    let permit = Arc::clone(&state.query_slots)
        .acquire_owned()
        .await
        .map_err(|_| QueryError::Type("server shutting down".into()))?;
    let st = Arc::clone(state);
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let _epoch = st.reload_lock.blocking_read();
        execute_parsed(&st, &query, &principal, origin)
    })
    .await
    .unwrap_or_else(|e| Err(QueryError::Type(format!("query task failed: {e}"))))
}

/// How many queries may execute at once on the blocking pool: the machine's core count
/// (at least 2, so a 1-vCPU VM still overlaps a slow query with a quick one), capped so a
/// large host doesn't turn every core over to query threads.
pub(crate) fn query_slot_count() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2)
        .clamp(2, 64)
}

#[cfg(test)]
pub(crate) fn execute_query(
    state: &AppState,
    query_text: &str,
    principal: &rhypedb_authz::Principal,
) -> Result<QueryOutput, String> {
    let query = state
        .query_cache
        .get_or_parse(query_text)
        .map_err(|e| format!("parse error: {e}"))?;
    execute_parsed(state, &query, principal, None).map_err(|e| format!("{e}"))
}

/// Execute an already-parsed query (the shared tail of `execute_query` and the
/// binary protocol's prepared-statement `Execute` path).
fn execute_parsed(
    state: &AppState,
    query: &rhypedb_query::ast::Query,
    principal: &rhypedb_authz::Principal,
    origin: Option<u64>,
) -> Result<QueryOutput, rhypedb_query::QueryError> {
    // Metering: the one choke point for every executed query (HTTP + binary).
    state.queries_total.fetch_add(1, Ordering::Relaxed);
    let db = state.db();
    let ctx = ExecContext {
        db: &db,
        vectorizer: state.vectorizer.as_deref(),
        default_ef: state.default_ef,
        default_rerank: state.default_rerank,
        governor: state.governor(),
        principal: principal.clone(),
        rules: state.rules.clone(),
        origin,
    };
    rhypedb_query::executor::execute(&ctx, query)
}
