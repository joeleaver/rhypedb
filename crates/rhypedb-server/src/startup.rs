//! Process startup: CLI parsing, config resolution, optional snapshot restore,
//! opening the database and vectorizer, loading authz, and handing the built
//! state to [`serve`].

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, AtomicUsize};
use std::sync::Arc;

use arc_swap::ArcSwap;
use clap::{CommandFactory, FromArgMatches, Parser};
use rhypedb_engine::database::Database;
use rhypedb_engine::vectorizer::Vectorizer;
use rhypedb_schema::parser::parse_schema;
use rhypedb_schema::Schema;
use tokio::net::TcpListener;

use crate::exec::query_slot_count;
use crate::http::data_plane_router;
use crate::query_cache::QueryCache;
use crate::serve::{serve, shutdown_signal};
use crate::state::AppState;
use crate::{admin, config, converters, restore};

#[derive(Parser)]
#[command(name = "rhypedb", about = "rhypedb database server")]
struct Cli {
    /// Path to a TOML config file (also `RHYPEDB_CONFIG`). Optional; explicit path
    /// only (no auto-discovery). CLI flags and env vars override file values;
    /// see `rhypedb.toml` docs.
    #[arg(long)]
    config: Option<PathBuf>,

    /// Path to the SDL schema file. Required, EXCEPT with `--restore-from` (a
    /// restored data dir carries its own authoritative `schema.rhype`) or when set
    /// via the config file. If given with `--restore-from`, must match the snapshot.
    #[arg(short, long)]
    schema: Option<PathBuf>,

    /// Data directory for storage.
    #[arg(short, long, default_value = "./rhypedb-data")]
    data_dir: PathBuf,

    /// Restore a physical backup snapshot into `--data-dir` BEFORE serving, then
    /// open it. The snapshot's `schema.rhype` becomes authoritative. Idempotent:
    /// a restart with the same snapshot already in place is a no-op (so this can
    /// stay set across restarts). Also settable via `RHYPEDB_RESTORE_FROM`.
    #[arg(long)]
    restore_from: Option<PathBuf>,

    /// Allow `--restore-from` to overwrite an existing, different database in
    /// `--data-dir`. Not needed to re-apply the same snapshot (that's a no-op) or
    /// to clear a stale LOCK. Also settable via `RHYPEDB_RESTORE_FROM_FORCE=1`.
    #[arg(long)]
    restore_force: bool,

    /// HTTP listen address.
    #[arg(long, default_value = "127.0.0.1:4200")]
    listen: String,

    /// Binary TCP listen address.
    #[arg(long, default_value = "127.0.0.1:4201")]
    tcp_listen: String,

    /// Skip the WAL fsync at commit time — kernel still has the bytes via
    /// write_all, so clean process crashes are recoverable, but a power
    /// loss can drop the last N writes. Matches Postgres's
    /// `fsync=off + synchronous_commit=off` mode (used by the bench
    /// harness). Off by default for safety.
    #[arg(long)]
    no_sync: bool,

    /// Per-block SST compression for newly written files: `none` (default) or
    /// `lz4`. `lz4` (v6) makes SSTs ~3.8x smaller but costs ~3.7x on multi-hop
    /// graph traversals at scale (scattered cover-blob reads each decompress a
    /// whole block), so it is opt-in — turn it on where disk size / cold-cache
    /// density matters and reads are scan-heavy or rare. `none` keeps the v5
    /// zero-copy layout. Both formats are always readable; compaction migrates
    /// files to the chosen format over time.
    #[arg(long)]
    block_compression: Option<String>,
}

/// Load the P4 data-plane authz config, **fail-closed**: any misconfiguration aborts startup rather
/// than starting the DB open. Returns `(rules, principal_source)`, both `None` when authz is off.
///
/// Rules are compiled against the live `schema` here (unknown type/field ⇒ startup error). A rules
/// program REQUIRES a JWKS to verify end-user tokens against — without it every request would be
/// anonymous and default-deny would lock the DB, so that combination is rejected loudly instead.
fn load_authz(
    cfg: &config::ServerConfig,
    schema: &Schema,
) -> (
    Option<Arc<rhypedb_authz::RulesProgram>>,
    Option<Arc<rhypedb_authz::JwtSource>>,
) {
    let fatal = |msg: String| -> ! {
        eprintln!("{msg}");
        std::process::exit(1);
    };

    // JWKS → JwtSource (verifier). May be set without rules (verify-but-don't-enforce is harmless).
    let principal_source = cfg.auth_jwks.as_ref().map(|path| {
        let raw = std::fs::read(path)
            .unwrap_or_else(|e| fatal(format!("failed to read RHYPEDB_AUTH_JWKS {}: {e}", path.display())));
        let jwks = rhypedb_authz::Jwks::from_json(&raw)
            .unwrap_or_else(|e| fatal(format!("invalid JWKS in {}: {e}", path.display())));
        if jwks.is_empty() {
            fatal(format!("JWKS in {} contains no keys", path.display()));
        }
        let mut src = rhypedb_authz::JwtSource::new(jwks);
        if let Some(iss) = &cfg.auth_iss {
            src = src.expect_iss(iss.clone());
        }
        if let Some(aud) = &cfg.auth_aud {
            src = src.expect_aud(aud.clone());
        }
        Arc::new(src)
    });

    // Rules → compiled program (schema-validated, fail-closed).
    let rules = cfg.rules.as_ref().map(|path| {
        let src = std::fs::read_to_string(path)
            .unwrap_or_else(|e| fatal(format!("failed to read RHYPEDB_RULES {}: {e}", path.display())));
        let program = rhypedb_authz::RulesProgram::compile(&src, schema)
            .unwrap_or_else(|e| fatal(format!("invalid security rules in {}: {e}", path.display())));
        Arc::new(program)
    });

    if rules.is_some() && principal_source.is_none() {
        fatal(
            "RHYPEDB_RULES is set but RHYPEDB_AUTH_JWKS is not — security rules can't verify \
             end-user tokens without a JWKS (every request would be anonymous and default-deny \
             would lock the database). Set RHYPEDB_AUTH_JWKS to the project's public keys."
                .to_string(),
        );
    }

    (rules, principal_source)
}

/// Build the CLI layer for config resolution. Flags WITH a clap default
/// (`data_dir`/`listen`/`tcp_listen`) contribute ONLY when the user actually typed
/// them (`ValueSource::CommandLine`), so a default never shadows env/file.
fn cli_layer(cli: &Cli, matches: &clap::ArgMatches) -> config::CliLayer {
    let typed =
        |id: &str| matches.value_source(id) == Some(clap::parser::ValueSource::CommandLine);
    config::CliLayer {
        schema: cli.schema.clone(),
        data_dir: typed("data_dir").then(|| cli.data_dir.clone()),
        listen: typed("listen").then(|| cli.listen.clone()),
        tcp_listen: typed("tcp_listen").then(|| cli.tcp_listen.clone()),
        no_sync: cli.no_sync,
        restore_from: cli.restore_from.clone(),
        restore_force: cli.restore_force,
        block_compression: cli.block_compression.clone(),
    }
}

/// Log the effective resolved config at startup. NEVER prints the admin token —
/// only whether admin is enabled. Fields are printed explicitly (no `{:?}` of the
/// whole struct) so a secret can't leak through a derived Debug.
fn log_effective_config(cfg: &config::ServerConfig, schema_path: &std::path::Path) {
    println!("effective config:");
    println!("  schema         = {}", schema_path.display());
    println!("  data_dir       = {}", cfg.data_dir.display());
    println!("  listen         = {}", cfg.listen);
    println!("  tcp_listen     = {}", cfg.tcp_listen);
    println!("  no_sync        = {}", cfg.no_sync);
    println!(
        "  admin          = {}",
        if cfg.admin_token.is_some() { "enabled" } else { "disabled" }
    );
    println!(
        "  ef default     = {}",
        cfg.default_ef.map_or_else(|| "heuristic".to_string(), |n| n.to_string())
    );
    println!(
        "  rerank default = {}",
        cfg.default_rerank.map_or_else(|| "off".to_string(), |n| n.to_string())
    );
    println!("  cache_max      = {}", cfg.cache_max_entries);
    println!("  graceful_drain = {:?}", cfg.graceful_drain);
    println!("  worker_quiesce = {:?}", cfg.worker_quiesce_budget);
    println!(
        "  sst_compress   = {}",
        match cfg.block_compression {
            rhypedb_storage::SstCompression::Lz4 => "lz4",
            rhypedb_storage::SstCompression::None => "none",
        }
    );
}

/// Read + parse an SDL schema file, exiting the process with a legible message on
/// any error (the only sensible behaviour at startup).
fn read_and_parse_schema(path: &std::path::Path) -> Schema {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| {
        eprintln!("failed to read schema file {path:?}: {e}");
        std::process::exit(1);
    });
    parse_schema(&text).unwrap_or_else(|e| {
        eprintln!("schema error: {e}");
        std::process::exit(1);
    })
}

/// Parse the CLI, open the database, and serve until shutdown. Callers provide
/// the async runtime (this crate's `main` uses `#[tokio::main]`).
pub async fn run() {
    // Parse via ArgMatches so the config layer can tell an explicitly-typed flag
    // from a clap default (value_source) — a defaulted value must not shadow env/file.
    let matches = Cli::command().get_matches();
    let cli = Cli::from_arg_matches(&matches).unwrap_or_else(|e| e.exit());

    // Optional TOML config file: explicit `--config` / `RHYPEDB_CONFIG` only.
    let config_path = cli
        .config
        .clone()
        .or_else(|| std::env::var_os("RHYPEDB_CONFIG").map(PathBuf::from));
    let file_config = match &config_path {
        Some(p) => match config::load_config_file(p) {
            Ok(f) => Some(f),
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1);
            }
        },
        None => None,
    };

    // Resolve the effective config: CLI flag > env var > config file > default.
    let cfg = config::resolve(
        &cli_layer(&cli, &matches),
        &config::EnvLayer::from_env(),
        file_config.as_ref(),
    );

    // If asked, restore a snapshot into the data dir BEFORE opening it, and take
    // the schema from the restored dir (the snapshot's schema.rhype is
    // authoritative — opening restored SSTs under a different schema would
    // reconcile/mutate the on-disk catalog).
    let schema_path: PathBuf = if let Some(snapshot) = &cfg.restore_from {
        let report = match restore::restore_from_snapshot(snapshot, &cfg.data_dir, cfg.restore_force) {
            Ok(report) => report,
            Err(e) => {
                eprintln!("restore failed: {e}");
                std::process::exit(1);
            }
        };
        let restored_schema = cfg.data_dir.join("schema.rhype");
        if report.skipped {
            // Already restored: the data dir is a normal, possibly-evolved live DB
            // (a post-restore migration mutates the catalog but not the frozen
            // schema.rhype). Prefer the operator's schema (kept current) if given;
            // otherwise fall back to the data-dir copy, like a plain reopen.
            println!(
                "restore: {} already holds this snapshot ({}) — serving existing data",
                cfg.data_dir.display(),
                snapshot.display()
            );
            cfg.schema.clone().unwrap_or(restored_schema)
        } else {
            println!(
                "restored {} SSTs + WAL + {} HNSW snapshot(s) from {} into {}",
                report.sst_count,
                report.hnsw_count,
                snapshot.display(),
                cfg.data_dir.display()
            );
            for (plan_id, converter) in &report.in_flight {
                eprintln!(
                    "WARNING: restored backup was MID-MIGRATION (plan {plan_id}, converter \
                     {converter}); register that converter before serving."
                );
            }
            // The snapshot's schema is authoritative. If a schema was ALSO given
            // and differs, WARN (the snapshot still wins) rather than refuse — a
            // benign reorder shouldn't brick an unattended wake.
            if let Some(explicit) = &cfg.schema
                && read_and_parse_schema(&restored_schema) != read_and_parse_schema(explicit)
            {
                eprintln!(
                    "WARNING: schema {explicit:?} differs from the restored snapshot's \
                     schema; using the snapshot's schema ({restored_schema:?}), which is \
                     authoritative for the restored data."
                );
            }
            restored_schema
        }
    } else {
        cfg.schema.clone().unwrap_or_else(|| {
            eprintln!("a schema is required (set --schema, RHYPEDB schema in the config file, or use --restore-from)");
            std::process::exit(1);
        })
    };

    let schema = read_and_parse_schema(&schema_path);

    log_effective_config(&cfg, &schema_path);

    let db = Database::open_with_options(
        schema.clone(),
        &cfg.data_dir,
        rhypedb_engine::database::OpenOptions {
            sync_on_commit: !cfg.no_sync,
            block_compression: cfg.block_compression,
            ..Default::default()
        },
    )
    .unwrap_or_else(|e| {
        eprintln!("failed to open database: {e}");
        std::process::exit(1);
    });
    if cfg.no_sync {
        eprintln!(
            "WARNING: --no-sync is on. WAL writes will not fsync; power loss can drop \
             the last N records. Equivalent to Postgres fsync=off."
        );
    }

    // Card 5: register the built-in named converters so operators can start
    // migrations by name over HTTP/CLI, then resume any in-flight migration left
    // by a prior run (open() armed its hook + completed rollbacks/cutovers that
    // need no converter; a Converting plan needs its converter, now registered).
    converters::register_builtins(&db);
    converters::resume_inflight(&db);

    let has_vectorize = schema
        .types
        .values()
        .any(|td| td.fields.iter().any(|f| f.vectorize().is_some()));
    // Build the vectorizer if the schema has ANY Vector field — bare Vector
    // fields (no @vectorize) hold caller-supplied vectors via the binary
    // vector-batch op and still need their HNSW index. The embed worker only
    // runs when there are @vectorize fields to auto-embed.
    let has_vector_field = schema
        .types
        .values()
        .any(|td| td.vector_fields().next().is_some());

    // The cross-encoder used to run by default (opt-OUT via
    // RHYPEDB_DISABLE_RERANK); since issue #18 it is opt-IN via
    // `[vectorizer] cross_encoder`. Say so at startup for anyone still
    // carrying the old env vars, rather than letting a redeploy silently lose
    // (or fail to disable) reranking.
    if has_vector_field {
        use rhypedb_engine::vectorizer::{CrossEncoder, DEFAULT_RERANKER_MODEL};
        if std::env::var_os("RHYPEDB_DISABLE_RERANK").is_some() {
            eprintln!(
                "WARNING: RHYPEDB_DISABLE_RERANK is no longer honoured: the cross-encoder \
                 is OFF unless `[vectorizer] cross_encoder` is set in rhypedb.toml; \
                 the variable can be dropped."
            );
        }
        if cfg.vectorizer.cross_encoder == CrossEncoder::Off
            && std::env::var_os("RHYPEDB_RERANKER_DIR").is_some()
        {
            eprintln!(
                "WARNING: RHYPEDB_RERANKER_DIR is set but the cross-encoder is OFF \
                 (it is opt-in since #18): `.similar` text search will NOT be reranked. \
                 Set `[vectorizer] cross_encoder = \"{DEFAULT_RERANKER_MODEL}\"` in \
                 rhypedb.toml (--config / RHYPEDB_CONFIG) to turn it back on \
                 (`reranker_dir` there replaces the env var)."
            );
        }
    }

    let vectorizer = if has_vector_field {
        let vectorizer = match Vectorizer::with_config(
            Arc::clone(db.storage()),
            schema.clone(),
            db.type_ids().clone(),
            db.field_ids().clone(),
            cfg.vectorizer.clone(),
        ) {
            Ok(v) => v,
            // A misconfigured vector index (e.g. an invalid `@index` directive)
            // should fail startup with a legible message, not a panic backtrace.
            Err(e) => {
                eprintln!("failed to initialize vector indexes: {e}");
                std::process::exit(1);
            }
        };
        let v = Arc::new(vectorizer);
        // Every committed write that sets a `@vectorize` source field now
        // enqueues its embedding job in the engine — HTTP or TCP, single,
        // batch or multi-object. The attachment carries across schema reloads.
        db.attach_vectorizer(Arc::clone(&v));
        if has_vectorize {
            v.start_worker(1);
        }
        Some(v)
    } else {
        None
    };

    // All of these are now resolved from CLI > env > config-file > default (see
    // `config::resolve`). Admin disabled (token None) → admin endpoints return 403.
    let admin_enabled = cfg.admin_token.is_some();

    // P4 data-plane authz: compile the security rules against the live schema + build the JWT
    // verifier from the project JWKS. Fail-closed — a malformed rules file/JWKS, or rules with no
    // JWKS to verify tokens against, aborts startup rather than opening the DB unprotected.
    let (rules, principal_source) = load_authz(&cfg, &schema);

    let state = Arc::new(AppState {
        db: ArcSwap::from(db),
        vectorizer,
        query_cache: QueryCache::new(cfg.cache_max_entries),
        admin_token: cfg.admin_token.clone(),
        reload_lock: tokio::sync::RwLock::new(()),
        query_slots: Arc::new(tokio::sync::Semaphore::new(query_slot_count())),
        pending_reload_schemas: std::sync::Mutex::new(HashMap::new()),
        data_dir: cfg.data_dir.clone(),
        schema_path: schema_path.clone(),
        default_ef: cfg.default_ef,
        default_rerank: cfg.default_rerank,
        graceful_drain: cfg.graceful_drain,
        worker_quiesce_budget: cfg.worker_quiesce_budget,
        network_subs: Arc::new(AtomicUsize::new(0)),
        events_dropped: Arc::new(AtomicU64::new(0)),
        query_governor: cfg.query_governor,
        queries_total: Arc::new(AtomicU64::new(0)),
        metering_cache: std::sync::Mutex::new(None),
        rules,
        principal_source,
    });

    // Re-register completion watchers for any migration left in flight by a prior
    // run, so a plan that finishes its backfill post-restart still hot-reloads the
    // live handle to the target schema instead of waiting for an operator.
    admin::resume_reload_watchers(&state);

    // Sweep orphaned `.rhypedb-backup-stream-*` temp dirs from a previously
    // hard-killed run (their TempDirGuard never ran) so leaked hard-linked SST
    // inodes don't accumulate on the volume.
    admin::reap_backup_temp_dirs(&cfg.data_dir);

    let app = data_plane_router()
        // All admin/operational routes (/admin/compact, /admin/reload,
        // /admin/migrations*) are gated by RHYPEDB_ADMIN_TOKEN inside admin_router.
        .merge(admin::admin_router(state.clone()))
        .with_state(state.clone());

    let listener = tokio::net::TcpListener::bind(&cfg.listen)
        .await
        .unwrap_or_else(|e| {
            eprintln!("failed to bind {}: {e}", cfg.listen);
            std::process::exit(1);
        });

    let tcp_listener = TcpListener::bind(&cfg.tcp_listen)
        .await
        .unwrap_or_else(|e| {
            eprintln!("failed to bind {}: {e}", cfg.tcp_listen);
            std::process::exit(1);
        });

    println!("rhypedb HTTP listening on {}", cfg.listen);
    println!("rhypedb binary TCP listening on {}", cfg.tcp_listen);
    println!("       (query/prepare/execute/vector-batch + subscribe/unsubscribe → change-event push)");
    println!("  POST /query     — execute queries");
    println!("  GET  /health    — health check");
    println!("  GET  /schema    — schema introspection (JSON + SDL)");
    println!("  GET  /head      — latest committed version (change-event `version`)");
    if admin_enabled {
        println!("  *    /admin/* (compact, reload, migrations*) — admin (token configured)");
        println!(
            "       built-in converters: {}",
            converters::BUILTIN_CONVERTER_NAMES.join(", ")
        );
    } else {
        println!("  *    /admin/* (compact, reload, migrations*) — DISABLED (set RHYPEDB_ADMIN_TOKEN or admin_token in the config file to enable; returns 403)");
    }

    // Serve both listeners until a shutdown signal (the platform's SIGTERM on
    // scale-to-zero, or Ctrl-C), then drain in-flight requests and flush the
    // memtable so the next cold-start replays an empty WAL.
    serve(state, app, listener, tcp_listener, shutdown_signal()).await;
}
