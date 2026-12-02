//! Server configuration.
//!
//! A `rhypedb.toml` config file is an OPTIONAL fallback layer beneath the CLI
//! flags and env vars that already exist. Precedence, most-specific wins:
//!
//! ```text
//! CLI flag  >  env var  >  config file  >  built-in default
//! ```
//!
//! With no `--config` / `RHYPEDB_CONFIG`, behaviour is exactly as before — the
//! file is purely additive. The file is loaded only from an explicit path (no
//! auto-discovery). Unknown keys are rejected so a typo fails loud.
//!
//! [`resolve`] takes the three layers and returns the effective [`ServerConfig`].
//! It does not read env, touch the filesystem, or exit (the caller owns I/O +
//! `process::exit`) — it only emits stderr WARNINGs for out-of-range tuning values.
//! That keeps the precedence logic exhaustively unit-testable on the return value.

use rhypedb_query::GovernorLimits;
use std::path::PathBuf;
use std::time::Duration;

mod file;
mod knobs;
mod layers;
mod vectorizer;

pub use file::{FileConfig, load_config_file};
pub use layers::{CliLayer, EnvLayer, ServerConfig};

use knobs::{
    env_int, env_truthy, finalize_ef, finalize_rerank, governor_knob, parse_compression,
    positive_or_default,
};
use vectorizer::resolve_vectorizer_config;

// Defaults. These are the SINGLE source of truth for the effective values; the
// clap `default_value`s on the flags are kept only so `--help` shows them and
// MUST equal these.
pub const DEFAULT_DATA_DIR: &str = "./rhypedb-data";
pub const DEFAULT_LISTEN: &str = "127.0.0.1:4200";
pub const DEFAULT_TCP_LISTEN: &str = "127.0.0.1:4201";
pub const DEFAULT_CACHE_MAX_ENTRIES: usize = crate::query_cache::DEFAULT_CACHE_SIZE;
pub const DEFAULT_GRACEFUL_DRAIN_SECS: u64 = 20;
pub const DEFAULT_WORKER_QUIESCE_SECS: u64 = 10;

/// Resolve the effective config from the three layers. No env / fs / exit (the
/// caller owns those); only emits stderr WARNINGs for out-of-range tuning knobs,
/// which fall back to the lower layer / default. The return value is fully
/// determined by the inputs, so the precedence matrix is unit-tested on it.
pub fn resolve(
    cli: &CliLayer,
    env: &EnvLayer,
    file: Option<&FileConfig>,
) -> ServerConfig {
    let f_schema = file.and_then(|f| f.schema.clone());
    let f_data_dir = file.and_then(|f| f.data_dir.clone());
    let f_listen = file.and_then(|f| f.listen.clone());
    let f_tcp = file.and_then(|f| f.tcp_listen.clone());
    let f_no_sync = file.and_then(|f| f.no_sync);
    let f_restore_from = file.and_then(|f| f.restore_from.clone());
    let f_restore_force = file.and_then(|f| f.restore_from_force);
    let f_admin = file.and_then(|f| f.admin_token.clone());
    let f_ef = file.and_then(|f| f.ef);
    let f_rerank = file.and_then(|f| f.rerank);
    let f_cache = file.and_then(|f| f.cache_max_entries);
    let f_drain = file.and_then(|f| f.graceful_drain_secs);
    let f_quiesce = file.and_then(|f| f.worker_quiesce_budget_secs);

    // Block compression: cli > env > file > default (None). Each layer parses to
    // an enum; an invalid value warns and falls through to the next layer.
    let block_compression = parse_compression("--block-compression", cli.block_compression.as_deref())
        .or_else(|| parse_compression("RHYPEDB_BLOCK_COMPRESSION", env.block_compression.as_deref()))
        .or_else(|| {
            parse_compression(
                "block_compression (config file)",
                file.and_then(|f| f.block_compression.as_deref()),
            )
        })
        .unwrap_or(rhypedb_storage::SstCompression::None);

    // ef / rerank: cli (none today) > env (parsed string) > file, validated ONCE
    // on the resolved value. A valid env value wins over the file.
    let ef_raw = env_int("RHYPEDB_EF", env.ef.as_deref()).or(f_ef);
    let rerank_raw = env_int("RHYPEDB_RERANK", env.rerank.as_deref()).or(f_rerank);

    // Query governor: ON by default with generous caps. Only an EXPLICIT falsey
    // `RHYPEDB_QUERY_GOVERNOR` (off/0/false/no) disables it wholesale; a DoS gate
    // must FAIL CLOSED on misconfiguration, so ANY other non-empty value — a typo,
    // or an affirmative like "enabled" — leaves it ON (with a warning), never
    // silently vanishes. Each dimension then starts from `GovernorLimits::DEFAULT`
    // and is overridable by its own `RHYPEDB_MAX_QUERY_*` (a `0` turns that one
    // dimension off). Env-only (operational per-deployment caps set by the orchestrator).
    let query_governor = {
        let governor_off = match env.query_governor.as_deref().map(str::trim) {
            None | Some("") => false,
            Some(v) => match v.to_ascii_lowercase().as_str() {
                "off" | "0" | "false" | "no" => true,
                "on" | "1" | "true" | "yes" => false,
                other => {
                    eprintln!(
                        "WARNING: RHYPEDB_QUERY_GOVERNOR=\"{other}\" is not recognized; the query \
                         governor stays ON (use off/0/false/no to disable)."
                    );
                    false
                }
            },
        };
        if governor_off {
            None
        } else {
            let d = GovernorLimits::DEFAULT;
            Some(GovernorLimits {
                max_limit: governor_knob(
                    "RHYPEDB_MAX_QUERY_LIMIT",
                    env.max_query_limit.as_deref(),
                    d.max_limit,
                ),
                max_rows_scanned: governor_knob(
                    "RHYPEDB_MAX_QUERY_ROWS",
                    env.max_query_rows.as_deref(),
                    d.max_rows_scanned,
                ),
                max_depth: governor_knob(
                    "RHYPEDB_MAX_QUERY_DEPTH",
                    env.max_query_depth.as_deref(),
                    d.max_depth,
                ),
                max_result_rows: governor_knob(
                    "RHYPEDB_MAX_QUERY_RESULT_ROWS",
                    env.max_query_result_rows.as_deref(),
                    d.max_result_rows,
                ),
                max_duration: Duration::from_millis(governor_knob(
                    "RHYPEDB_MAX_QUERY_MS",
                    env.max_query_ms.as_deref(),
                    d.max_duration.as_millis() as usize,
                ) as u64),
            })
        }
    };

    ServerConfig {
        schema: cli.schema.clone().or(f_schema),
        data_dir: cli
            .data_dir
            .clone()
            .or(f_data_dir)
            .unwrap_or_else(|| PathBuf::from(DEFAULT_DATA_DIR)),
        listen: cli
            .listen
            .clone()
            .or(f_listen)
            .unwrap_or_else(|| DEFAULT_LISTEN.to_string()),
        tcp_listen: cli
            .tcp_listen
            .clone()
            .or(f_tcp)
            .unwrap_or_else(|| DEFAULT_TCP_LISTEN.to_string()),
        // Bool Model A: a store_true flag can only force `true`; otherwise fall to
        // env (truthy string) then file then default-false. OR is exactly this.
        no_sync: cli.no_sync || f_no_sync.unwrap_or(false),
        // An empty env token is treated as "unset" so it falls through to the file
        // rather than shadowing a real file token; an empty file token is also None.
        admin_token: env
            .admin_token
            .clone()
            .filter(|t| !t.is_empty())
            .or(f_admin)
            .filter(|t| !t.is_empty()),
        default_ef: finalize_ef(ef_raw),
        default_rerank: finalize_rerank(rerank_raw),
        restore_from: cli
            .restore_from
            .clone()
            .or_else(|| env.restore_from.clone())
            .or(f_restore_from),
        restore_force: cli.restore_force
            || env.restore_from_force.as_deref().map(env_truthy).unwrap_or(false)
            || f_restore_force.unwrap_or(false),
        cache_max_entries: positive_or_default(
            "cache_max_entries",
            f_cache,
            DEFAULT_CACHE_MAX_ENTRIES as u64,
        ) as usize,
        graceful_drain: Duration::from_secs(positive_or_default(
            "graceful_drain_secs",
            f_drain,
            DEFAULT_GRACEFUL_DRAIN_SECS,
        )),
        worker_quiesce_budget: Duration::from_secs(positive_or_default(
            "worker_quiesce_budget_secs",
            f_quiesce,
            DEFAULT_WORKER_QUIESCE_SECS,
        )),
        block_compression,
        query_governor,
        // P4 authz knobs: env > file (no CLI flag, like the governor). Empty iss/aud → None.
        rules: env.rules.clone().or_else(|| file.and_then(|f| f.rules.clone())),
        auth_jwks: env
            .auth_jwks
            .clone()
            .or_else(|| file.and_then(|f| f.auth_jwks.clone())),
        auth_iss: env
            .auth_iss
            .clone()
            .or_else(|| file.and_then(|f| f.auth_iss.clone()))
            .filter(|s| !s.is_empty()),
        auth_aud: env
            .auth_aud
            .clone()
            .or_else(|| file.and_then(|f| f.auth_aud.clone()))
            .filter(|s| !s.is_empty()),
        vectorizer: resolve_vectorizer_config(file),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    pub(super) fn file(toml_src: &str) -> FileConfig {
        toml::from_str(toml_src).unwrap()
    }

    #[test]
    fn no_file_no_env_yields_defaults() {
        let c = resolve(&CliLayer::default(), &EnvLayer::default(), None);
        assert_eq!(c.data_dir, PathBuf::from(DEFAULT_DATA_DIR));
        assert_eq!(c.listen, DEFAULT_LISTEN);
        assert_eq!(c.tcp_listen, DEFAULT_TCP_LISTEN);
        assert!(!c.no_sync);
        assert_eq!(c.admin_token, None);
        assert_eq!(c.default_ef, None);
        assert_eq!(c.default_rerank, None);
        assert_eq!(c.restore_from, None);
        assert!(!c.restore_force);
        assert_eq!(c.cache_max_entries, DEFAULT_CACHE_MAX_ENTRIES);
        assert_eq!(c.graceful_drain, Duration::from_secs(DEFAULT_GRACEFUL_DRAIN_SECS));
        assert_eq!(c.schema, None);
        // SST compression is OFF by default (the v6 LZ4 default was flipped back
        // to None after a benchmark showed it cost ~3.7x on multi-hop traversal).
        assert_eq!(c.block_compression, rhypedb_storage::SstCompression::None);
        // The query governor is ON by default with the generous DoS caps.
        assert_eq!(c.query_governor, Some(GovernorLimits::DEFAULT));
    }

    #[test]
    fn query_governor_env_resolution() {
        // Off switch (falsey, non-empty) disables the governor entirely.
        for off in ["off", "0", "false", "no"] {
            let env = EnvLayer { query_governor: Some(off.into()), ..Default::default() };
            assert_eq!(
                resolve(&CliLayer::default(), &env, None).query_governor,
                None,
                "RHYPEDB_QUERY_GOVERNOR={off} must disable the governor"
            );
        }
        // An empty value is treated as unset -> default ON.
        let env = EnvLayer { query_governor: Some("".into()), ..Default::default() };
        assert_eq!(
            resolve(&CliLayer::default(), &env, None).query_governor,
            Some(GovernorLimits::DEFAULT)
        );
        // FAIL CLOSED: a garbage value or an affirmative typo must NOT disable the
        // gate — the governor stays ON. (Recognized truthy values also stay ON.)
        for on in ["enabled", "enable", "y", "yep", "strict", "on", "true", "garbage"] {
            let env = EnvLayer { query_governor: Some(on.into()), ..Default::default() };
            assert_eq!(
                resolve(&CliLayer::default(), &env, None).query_governor,
                Some(GovernorLimits::DEFAULT),
                "RHYPEDB_QUERY_GOVERNOR={on} must keep the governor ON (fail closed)"
            );
        }
        // Per-dimension overrides; `0` turns that one dimension off, the rest keep
        // their defaults.
        let env = EnvLayer {
            max_query_rows: Some("5000".into()),
            max_query_ms: Some("2500".into()),
            max_query_depth: Some("0".into()),
            ..Default::default()
        };
        let g = resolve(&CliLayer::default(), &env, None).query_governor.unwrap();
        assert_eq!(g.max_rows_scanned, 5000);
        assert_eq!(g.max_duration, Duration::from_millis(2500));
        assert_eq!(g.max_depth, 0, "0 disables the depth dimension");
        assert_eq!(g.max_limit, GovernorLimits::DEFAULT.max_limit, "unset knob keeps default");
        // A negative value warns and falls back to the default for that knob.
        let env = EnvLayer { max_query_rows: Some("-1".into()), ..Default::default() };
        let g = resolve(&CliLayer::default(), &env, None).query_governor.unwrap();
        assert_eq!(g.max_rows_scanned, GovernorLimits::DEFAULT.max_rows_scanned);
    }

    #[test]
    fn block_compression_precedence() {
        // File sets lz4; nothing above overrides -> lz4.
        let f = file(r#"block_compression = "lz4""#);
        assert_eq!(
            resolve(&CliLayer::default(), &EnvLayer::default(), Some(&f)).block_compression,
            rhypedb_storage::SstCompression::Lz4
        );
        // Env "none" wins over a file "lz4".
        let env = EnvLayer { block_compression: Some("none".into()), ..Default::default() };
        assert_eq!(
            resolve(&CliLayer::default(), &env, Some(&f)).block_compression,
            rhypedb_storage::SstCompression::None
        );
        // CLI wins over both.
        let cli = CliLayer { block_compression: Some("lz4".into()), ..Default::default() };
        let env_none = EnvLayer { block_compression: Some("none".into()), ..Default::default() };
        assert_eq!(
            resolve(&cli, &env_none, Some(&f)).block_compression,
            rhypedb_storage::SstCompression::Lz4
        );
        // An invalid value falls through to the default (None).
        let bad = file(r#"block_compression = "zstd""#);
        assert_eq!(
            resolve(&CliLayer::default(), &EnvLayer::default(), Some(&bad)).block_compression,
            rhypedb_storage::SstCompression::None
        );
    }

    #[test]
    fn file_overrides_default() {
        let f = file(
            r#"
            data_dir = "/var/lib/rhypedb"
            listen = "0.0.0.0:9000"
            no_sync = true
            ef = 200
            cache_max_entries = 1024
            graceful_drain_secs = 45
        "#,
        );
        let c = resolve(&CliLayer::default(), &EnvLayer::default(), Some(&f));
        assert_eq!(c.data_dir, PathBuf::from("/var/lib/rhypedb"));
        assert_eq!(c.listen, "0.0.0.0:9000");
        assert!(c.no_sync);
        assert_eq!(c.default_ef, Some(200));
        assert_eq!(c.cache_max_entries, 1024);
        assert_eq!(c.graceful_drain, Duration::from_secs(45));
    }

    #[test]
    fn env_wins_over_file() {
        let f = file(r#"ef = 200
            rerank = 5
            admin_token = "file-token""#);
        let env = EnvLayer {
            ef: Some("100".into()),
            admin_token: Some("env-token".into()),
            ..Default::default()
        };
        let c = resolve(&CliLayer::default(), &env, Some(&f));
        assert_eq!(c.default_ef, Some(100), "env ef wins over file");
        assert_eq!(c.default_rerank, Some(5), "file rerank used when env absent");
        assert_eq!(c.admin_token, Some("env-token".into()));
    }

    #[test]
    fn flag_wins_over_env_and_file() {
        let f = file(r#"data_dir = "/from/file"
            listen = "1.1.1.1:1""#);
        let env = EnvLayer {
            restore_from: Some("/from/env".into()),
            ..Default::default()
        };
        let cli = CliLayer {
            data_dir: Some(PathBuf::from("/from/flag")),
            restore_from: Some(PathBuf::from("/from/flag-restore")),
            ..Default::default()
        };
        let c = resolve(&cli, &env, Some(&f));
        assert_eq!(c.data_dir, PathBuf::from("/from/flag"));
        assert_eq!(c.listen, "1.1.1.1:1", "file used when no flag");
        assert_eq!(c.restore_from, Some(PathBuf::from("/from/flag-restore")));
    }

    #[test]
    fn bool_model_a_or_across_layers() {
        // Only flag.
        let cli = CliLayer { no_sync: true, restore_force: true, ..Default::default() };
        let c = resolve(&cli, &EnvLayer::default(), None);
        assert!(c.no_sync && c.restore_force);

        // Only env (restore_from_force truthy string).
        let env = EnvLayer { restore_from_force: Some("yes".into()), ..Default::default() };
        let c = resolve(&CliLayer::default(), &env, None);
        assert!(c.restore_force);
        let env = EnvLayer { restore_from_force: Some("0".into()), ..Default::default() };
        let c = resolve(&CliLayer::default(), &env, None);
        assert!(!c.restore_force, "env '0' is falsey");

        // Only file.
        let f = file("no_sync = true\nrestore_from_force = true");
        let c = resolve(&CliLayer::default(), &EnvLayer::default(), Some(&f));
        assert!(c.no_sync && c.restore_force);

        // None.
        let c = resolve(&CliLayer::default(), &EnvLayer::default(), None);
        assert!(!c.no_sync && !c.restore_force);
    }

    #[test]
    fn ef_rerank_range_validation_warns_and_drops() {
        // ef < 1 and negative -> None (heuristic); rerank 0 -> off.
        let f = file("ef = 0\nrerank = 0");
        let c = resolve(&CliLayer::default(), &EnvLayer::default(), Some(&f));
        assert_eq!(c.default_ef, None);
        assert_eq!(c.default_rerank, None);

        let f = file("ef = -5");
        let c = resolve(&CliLayer::default(), &EnvLayer::default(), Some(&f));
        assert_eq!(c.default_ef, None);

        // A bad env string is ignored, falling through to the file value.
        let f = file("ef = 64");
        let env = EnvLayer { ef: Some("abc".into()), ..Default::default() };
        let c = resolve(&CliLayer::default(), &env, Some(&f));
        assert_eq!(c.default_ef, Some(64));
    }

    #[test]
    fn cache_and_drain_below_one_fall_back_to_default() {
        let f = file("cache_max_entries = 0\ngraceful_drain_secs = 0");
        let c = resolve(&CliLayer::default(), &EnvLayer::default(), Some(&f));
        assert_eq!(c.cache_max_entries, DEFAULT_CACHE_MAX_ENTRIES);
        assert_eq!(c.graceful_drain, Duration::from_secs(DEFAULT_GRACEFUL_DRAIN_SECS));
    }

    #[test]
    fn empty_admin_token_is_none() {
        let f = file(r#"admin_token = """#);
        let c = resolve(&CliLayer::default(), &EnvLayer::default(), Some(&f));
        assert_eq!(c.admin_token, None);
    }

    #[test]
    fn schema_from_file_satisfies_resolution() {
        let f = file(r#"schema = "/etc/rhypedb/schema.rhype""#);
        let c = resolve(&CliLayer::default(), &EnvLayer::default(), Some(&f));
        assert_eq!(c.schema, Some(PathBuf::from("/etc/rhypedb/schema.rhype")));
    }

    #[test]
    fn negative_drain_warns_and_defaults() {
        let f = file("graceful_drain_secs = -3\nworker_quiesce_budget_secs = -1");
        let c = resolve(&CliLayer::default(), &EnvLayer::default(), Some(&f));
        assert_eq!(c.graceful_drain, Duration::from_secs(DEFAULT_GRACEFUL_DRAIN_SECS));
        assert_eq!(c.worker_quiesce_budget, Duration::from_secs(DEFAULT_WORKER_QUIESCE_SECS));
    }

    #[test]
    fn empty_env_admin_token_falls_through_to_file() {
        let f = file(r#"admin_token = "file-tok""#);
        let env = EnvLayer { admin_token: Some(String::new()), ..Default::default() };
        let c = resolve(&CliLayer::default(), &env, Some(&f));
        assert_eq!(c.admin_token, Some("file-tok".into()), "empty env must not shadow the file");
    }

    #[test]
    fn authz_knobs_resolution() {
        // Absent everywhere → all None (authz off).
        let c = resolve(&CliLayer::default(), &EnvLayer::default(), None);
        assert_eq!(c.rules, None);
        assert_eq!(c.auth_jwks, None);
        assert_eq!(c.auth_iss, None);
        assert_eq!(c.auth_aud, None);
        // File provides them.
        let f = file(
            r#"
            rules = "/etc/rhypedb/rules.rhype"
            auth_jwks = "/etc/rhypedb/jwks.json"
            auth_iss = "https://auth.jkbase.app/v1/projects/p"
            auth_aud = "p"
        "#,
        );
        let c = resolve(&CliLayer::default(), &EnvLayer::default(), Some(&f));
        assert_eq!(c.rules, Some(PathBuf::from("/etc/rhypedb/rules.rhype")));
        assert_eq!(c.auth_jwks, Some(PathBuf::from("/etc/rhypedb/jwks.json")));
        assert_eq!(c.auth_aud, Some("p".into()));
        // Env wins over file for the paths; an empty iss/aud env resolves to None.
        let env = EnvLayer {
            rules: Some(PathBuf::from("/env/rules.rhype")),
            auth_aud: Some(String::new()),
            ..Default::default()
        };
        let c = resolve(&CliLayer::default(), &env, Some(&f));
        assert_eq!(c.rules, Some(PathBuf::from("/env/rules.rhype")), "env path wins");
        assert_eq!(c.auth_jwks, Some(PathBuf::from("/etc/rhypedb/jwks.json")), "file used when env absent");
        assert_eq!(c.auth_aud, None, "empty env aud → None");
    }

    #[test]
    fn env_restore_from_is_used() {
        let env = EnvLayer {
            restore_from: Some(PathBuf::from("/snap/from/env")),
            ..Default::default()
        };
        let c = resolve(&CliLayer::default(), &env, None);
        assert_eq!(c.restore_from, Some(PathBuf::from("/snap/from/env")));
    }
}
