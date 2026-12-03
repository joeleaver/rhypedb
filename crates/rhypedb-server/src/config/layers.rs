//! The env-var and CLI-flag layers, and the resolved [`ServerConfig`].

use rhypedb_query::GovernorLimits;
use std::path::PathBuf;
use std::time::Duration;

#[cfg(doc)]
use super::resolve;

/// A snapshot of the relevant env vars (raw, unparsed). Built once via
/// [`EnvLayer::from_env`]; `resolve` interprets these so it never reads env itself.
#[derive(Debug, Default)]
pub struct EnvLayer {
    pub admin_token: Option<String>,
    pub ef: Option<String>,
    pub rerank: Option<String>,
    // PathBuf via var_os (not var) so a non-UTF-8 restore path is preserved, as
    // the original run() did.
    pub restore_from: Option<PathBuf>,
    pub restore_from_force: Option<String>,
    pub block_compression: Option<String>,
    /// Query-governor tuning (raw env strings; parsed in [`resolve`]). See
    /// [`rhypedb_query::GovernorLimits`]. `RHYPEDB_QUERY_GOVERNOR` set to a falsey
    /// value disables the governor entirely; each `RHYPEDB_MAX_QUERY_*` overrides
    /// one dimension (a `0` turns that dimension off).
    pub query_governor: Option<String>,
    pub max_query_rows: Option<String>,
    pub max_query_limit: Option<String>,
    pub max_query_depth: Option<String>,
    pub max_query_result_rows: Option<String>,
    pub max_query_ms: Option<String>,
    // P4 authz (paths via var_os so a non-UTF-8 path survives; iss/aud are plain strings).
    pub rules: Option<PathBuf>,
    pub auth_jwks: Option<PathBuf>,
    pub auth_iss: Option<String>,
    pub auth_aud: Option<String>,
}

impl EnvLayer {
    pub fn from_env() -> Self {
        Self {
            admin_token: std::env::var("RHYPEDB_ADMIN_TOKEN").ok(),
            ef: std::env::var("RHYPEDB_EF").ok(),
            rerank: std::env::var("RHYPEDB_RERANK").ok(),
            restore_from: std::env::var_os("RHYPEDB_RESTORE_FROM").map(PathBuf::from),
            restore_from_force: std::env::var("RHYPEDB_RESTORE_FROM_FORCE").ok(),
            block_compression: std::env::var("RHYPEDB_BLOCK_COMPRESSION").ok(),
            query_governor: std::env::var("RHYPEDB_QUERY_GOVERNOR").ok(),
            max_query_rows: std::env::var("RHYPEDB_MAX_QUERY_ROWS").ok(),
            max_query_limit: std::env::var("RHYPEDB_MAX_QUERY_LIMIT").ok(),
            max_query_depth: std::env::var("RHYPEDB_MAX_QUERY_DEPTH").ok(),
            max_query_result_rows: std::env::var("RHYPEDB_MAX_QUERY_RESULT_ROWS").ok(),
            max_query_ms: std::env::var("RHYPEDB_MAX_QUERY_MS").ok(),
            rules: std::env::var_os("RHYPEDB_RULES").map(PathBuf::from),
            auth_jwks: std::env::var_os("RHYPEDB_AUTH_JWKS").map(PathBuf::from),
            auth_iss: std::env::var("RHYPEDB_AUTH_ISS").ok().filter(|s| !s.is_empty()),
            auth_aud: std::env::var("RHYPEDB_AUTH_AUD").ok().filter(|s| !s.is_empty()),
        }
    }
}

/// The CLI flag layer. For flags WITH a clap default (`data_dir`/`listen`/
/// `tcp_listen`) the field is `Some` ONLY when the user actually typed the flag
/// (decided via `ArgMatches::value_source`), so an unspecified flag's default
/// does not shadow env/file. Bool flags are plain bools (store_true can only push
/// toward `true`).
#[derive(Debug, Default)]
pub struct CliLayer {
    pub schema: Option<PathBuf>,
    pub data_dir: Option<PathBuf>,
    pub listen: Option<String>,
    pub tcp_listen: Option<String>,
    pub no_sync: bool,
    pub restore_from: Option<PathBuf>,
    pub restore_force: bool,
    pub block_compression: Option<String>,
}

/// The effective, resolved configuration the server runs with.
#[derive(Debug, Clone, PartialEq)]
pub struct ServerConfig {
    pub schema: Option<PathBuf>,
    pub data_dir: PathBuf,
    pub listen: String,
    pub tcp_listen: String,
    pub no_sync: bool,
    pub admin_token: Option<String>,
    pub default_ef: Option<usize>,
    pub default_rerank: Option<usize>,
    pub restore_from: Option<PathBuf>,
    pub restore_force: bool,
    pub cache_max_entries: usize,
    pub graceful_drain: Duration,
    pub worker_quiesce_budget: Duration,
    /// Per-block SST compression for newly written files (flush + compaction).
    pub block_compression: rhypedb_storage::SstCompression,
    /// Per-query resource governor limits (`Some` = on, the default with generous
    /// caps; `None` = disabled via `RHYPEDB_QUERY_GOVERNOR`). Threaded into every
    /// query's `ExecContext`. See [`rhypedb_query::GovernorLimits`].
    pub query_governor: Option<GovernorLimits>,
    /// P4 data-plane authz (resolved paths/strings; the caller reads + compiles them at startup,
    /// fail-closed). `rules` absent ⇒ authz off; `auth_jwks` required when `rules` is set.
    pub rules: Option<PathBuf>,
    pub auth_jwks: Option<PathBuf>,
    pub auth_iss: Option<String>,
    pub auth_aud: Option<String>,
    /// Background embedding pipeline knobs (issue #18), resolved from the
    /// `[vectorizer]` config-file table (no CLI/env layer, like the query
    /// governor). Threaded into `Vectorizer::with_config` at startup.
    pub vectorizer: rhypedb_engine::vectorizer::VectorizerConfig,
}
