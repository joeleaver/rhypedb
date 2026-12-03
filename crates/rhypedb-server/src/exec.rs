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
    query: Arc<rhypedb_query::ast::Statement>,
    principal: rhypedb_authz::Principal,
    origin: Option<u64>,
) -> Result<QueryOutput, RunQueryError> {
    let permit = Arc::clone(&state.query_slots)
        .acquire_owned()
        .await
        .map_err(|_| RunQueryError::ShuttingDown)?;
    let st = Arc::clone(state);
    match tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let _epoch = st.reload_lock.blocking_read();
        execute_parsed(&st, &query, &principal, origin)
    })
    .await
    {
        Ok(result) => result.map_err(RunQueryError::Query),
        Err(join) => Err(RunQueryError::TaskFailed(join.to_string())),
    }
}

/// Why [`run_query`] produced no output. The server's own failures are kept apart
/// from the query's, so that neither is reported as the other: a shutdown is not a
/// type error in the query, and a panicked executor is not the caller's fault.
#[derive(Debug, thiserror::Error)]
pub(crate) enum RunQueryError {
    /// The query ran and failed.
    #[error(transparent)]
    Query(#[from] rhypedb_query::QueryError),
    /// The server is shutting down: the query slots are closed, so it never ran.
    #[error("server shutting down")]
    ShuttingDown,
    /// The blocking task executing the query panicked or was cancelled.
    #[error("query task failed: {0}")]
    TaskFailed(String),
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

/// Execute an already-parsed statement (the shared tail of `execute_query` and the
/// binary protocol's prepared-statement `Execute` path).
fn execute_parsed(
    state: &AppState,
    query: &rhypedb_query::ast::Statement,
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
    rhypedb_query::executor::execute_statement(&ctx, query)
}
