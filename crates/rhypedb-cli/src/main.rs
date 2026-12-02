use std::path::PathBuf;

use clap::{Parser, Subcommand};
use serde::{Deserialize, Serialize};

mod backup;
mod export;
mod migrate;

use backup::{run_backup, run_restore, run_verify};
use export::{run_export, run_verify_export};
use migrate::run_migrate;

#[derive(Parser)]
#[command(name = "rhypedb-cli", about = "rhypedb interactive client")]
struct Cli {
    /// Server URL.
    #[arg(short = 'H', long, default_value = "http://127.0.0.1:4200")]
    host: String,

    /// Execute a single query and exit.
    #[arg(short, long)]
    execute: Option<String>,

    /// Admin token for `migrate` subcommands (sent as `Authorization: Bearer`).
    #[arg(long, env = "RHYPEDB_ADMIN_TOKEN")]
    admin_token: Option<String>,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Subcommand)]
enum Commands {
    /// Field-type migration admin (talks to the server's /admin/migrations API).
    Migrate {
        #[command(subcommand)]
        action: MigrateAction,
    },
    /// Physical backup of the live database (talks to /admin/backup).
    Backup {
        /// Write the snapshot to this path ON THE SERVER's filesystem.
        #[arg(long, conflicts_with = "download")]
        dest: Option<String>,
        /// Stream the backup and unpack it into this LOCAL directory.
        #[arg(long, conflicts_with = "dest")]
        download: Option<PathBuf>,
        /// Optional label folded into the server-side snapshot dir name (--dest).
        #[arg(long, requires = "dest")]
        label: Option<String>,
    },
    /// Restore a snapshot directory into a fresh data dir (server must be STOPPED).
    Restore {
        /// A snapshot directory (downloaded via `backup --download`, or copied
        /// from a server `backup --dest`).
        src: PathBuf,
        /// The data dir to materialize (must be empty unless --force).
        data_dir: PathBuf,
        /// Overwrite even if the data dir is non-empty.
        #[arg(long)]
        force: bool,
    },
    /// Verify a local snapshot directory (MANIFEST + listed files present).
    Verify {
        /// The snapshot directory to check.
        dir: PathBuf,
    },
    /// Generate a typed client from the server's LIVE schema (`GET <host>/schema`)
    /// or a local SDL file — Rust structs + query builder, or TypeScript.
    Codegen {
        /// Target language: `rust` (default) or `ts` (`typescript`).
        #[arg(short, long, default_value = "rust")]
        lang: String,
        /// Output file. Defaults to stdout.
        #[arg(short, long)]
        out: Option<PathBuf>,
        /// Generate from a local SDL file instead of the live server.
        #[arg(long)]
        schema: Option<PathBuf>,
    },
    /// Logical export — a portable, version-independent NDJSON dump
    /// (talks to /admin/export).
    Export {
        /// Write the export to this path ON THE SERVER's filesystem.
        #[arg(long, conflicts_with = "download")]
        dest: Option<String>,
        /// Stream the export into this LOCAL file (.ndjson).
        #[arg(long, conflicts_with = "dest")]
        download: Option<PathBuf>,
        /// Optional label folded into the server-side export dir name (--dest).
        #[arg(long, requires = "dest")]
        label: Option<String>,
        /// Comma-separated type names to export (default: every type).
        #[arg(long)]
        types: Option<String>,
        /// Vector handling: raw (default) | none | reembed (omit @vectorize
        /// vectors; the importer regenerates them from source text).
        #[arg(long)]
        vectors: Option<String>,
    },
    /// Verify a local logical export file (header + trailer + per-type counts).
    VerifyExport {
        /// The .ndjson export file to check.
        file: PathBuf,
    },
}

#[derive(Subcommand)]
enum MigrateAction {
    /// Start a migration.
    Start {
        #[arg(long = "type")]
        type_name: String,
        #[arg(long)]
        field: String,
        /// Target scalar kind (e.g. f64, i64, String).
        #[arg(long)]
        to: String,
        /// Built-in converter name (e.g. widen_int_to_f64).
        #[arg(long)]
        converter: String,
        #[arg(long, default_value_t = 1)]
        converter_version: u32,
        #[arg(long, default_value_t = 0)]
        chunk: u64,
        #[arg(long)]
        parallel: Option<u8>,
        /// Per-row failure policy: stop | skip | quarantine.
        #[arg(long)]
        policy: Option<String>,
        /// Quarantine/error cap (0 = engine default 100K); exceeding it auto-stops.
        #[arg(long, default_value_t = 0)]
        quarantine_cap: u64,
        #[arg(long)]
        dry_run: bool,
    },
    /// Show a tabular list of migrations, or detail for one id.
    Status { id: Option<u64> },
    /// Pause a running migration (resumable).
    Pause { id: u64 },
    /// Resume a paused / parked migration.
    Resume { id: u64 },
    /// Terminally cancel a migration (rolls back partial shadows).
    Cancel { id: u64 },
    /// Explicitly run the cutover for a backfilled migration.
    Cutover { id: u64 },
    /// Quarantine triage.
    Quarantine {
        #[command(subcommand)]
        action: QuarantineAction,
    },
    /// Stream the live event feed (SSE) until the migration settles.
    Events { id: u64 },
}

#[derive(Subcommand)]
enum QuarantineAction {
    /// List a plan's quarantined rows.
    List { id: u64 },
    /// Re-run a fixed converter over the quarantined rows.
    Retry {
        id: u64,
        #[arg(long)]
        new_converter: String,
    },
}

#[derive(Serialize)]
struct QueryRequest {
    query: String,
}

#[derive(Deserialize)]
struct QueryResponse {
    objects: Option<Vec<ObjectJson>>,
    object: Option<ObjectJson>,
    ok: Option<bool>,
    error: Option<String>,
}

#[derive(Deserialize)]
struct ObjectJson {
    #[serde(rename = "type")]
    type_name: String,
    id: u64,
    fields: std::collections::HashMap<String, serde_json::Value>,
    /// Ranked results (`.matches` / `.similar`) carry a per-row score.
    #[serde(default)]
    score: Option<f64>,
}

fn send_query(host: &str, query: &str) -> Result<QueryResponse, String> {
    let url = format!("{host}/query");
    let req_body = QueryRequest {
        query: query.to_string(),
    };

    let mut response = ureq::post(&url)
        .send_json(&req_body)
        .map_err(|e| format!("connection error: {e}"))?;

    let text = response
        .body_mut()
        .read_to_string()
        .map_err(|e| format!("read error: {e}"))?;

    serde_json::from_str(&text).map_err(|e| format!("parse error: {e}"))
}

fn print_response(resp: &QueryResponse) {
    if let Some(error) = &resp.error {
        eprintln!("ERROR: {error}");
        return;
    }

    if let Some(objects) = &resp.objects {
        if objects.is_empty() {
            println!("(no results)");
            return;
        }
        for obj in objects {
            print_object(obj);
        }
        println!(
            "({} object{})",
            objects.len(),
            if objects.len() == 1 { "" } else { "s" }
        );
    } else if let Some(obj) = &resp.object {
        print_object(obj);
    } else if resp.ok == Some(true) {
        println!("OK");
    }
}

fn print_object(obj: &ObjectJson) {
    match obj.score {
        Some(score) => println!("{}:{}  (score: {score})", obj.type_name, obj.id),
        None => println!("{}:{}", obj.type_name, obj.id),
    }
    let mut keys: Vec<_> = obj.fields.keys().collect();
    keys.sort();
    for key in keys {
        let val = &obj.fields[key];
        let formatted = match val {
            serde_json::Value::String(s) => format!("\"{s}\""),
            other => other.to_string(),
        };
        println!("  {key}: {formatted}");
    }
}

// ---------------------------------------------------------------------------
// Migration admin client (card 5)
// ---------------------------------------------------------------------------

/// GET a JSON admin endpoint, returning `(status, body)`. HTTP status is not
/// treated as an error so a 4xx body (the server's `{"error": ...}`) is readable.
fn admin_get(cli: &Cli, path: &str) -> Result<(u16, serde_json::Value), String> {
    let url = format!("{}{path}", cli.host);
    let mut req = ureq::get(&url)
        .config()
        .http_status_as_error(false)
        .timeout_global(Some(std::time::Duration::from_secs(30)))
        .build();
    if let Some(t) = &cli.admin_token {
        req = req.header("Authorization", format!("Bearer {t}"));
    }
    let mut resp = req.call().map_err(|e| format!("connection error: {e}"))?;
    let status = resp.status().as_u16();
    let text = resp
        .body_mut()
        .read_to_string()
        .map_err(|e| format!("read error: {e}"))?;
    let json = serde_json::from_str(&text).unwrap_or(serde_json::Value::String(text));
    Ok((status, json))
}

/// POST a JSON body to an admin endpoint, returning `(status, body)`.
fn admin_post(
    cli: &Cli,
    path: &str,
    body: serde_json::Value,
) -> Result<(u16, serde_json::Value), String> {
    let url = format!("{}{path}", cli.host);
    let mut req = ureq::post(&url)
        .config()
        .http_status_as_error(false)
        .timeout_global(Some(std::time::Duration::from_secs(30)))
        .build();
    if let Some(t) = &cli.admin_token {
        req = req.header("Authorization", format!("Bearer {t}"));
    }
    let mut resp = req
        .send_json(&body)
        .map_err(|e| format!("connection error: {e}"))?;
    let status = resp.status().as_u16();
    let text = resp
        .body_mut()
        .read_to_string()
        .map_err(|e| format!("read error: {e}"))?;
    let json = serde_json::from_str(&text).unwrap_or(serde_json::Value::String(text));
    Ok((status, json))
}

/// Render a non-2xx response as an error string: the server's JSON `error`
/// field, or a plain-text body (the auth 401/403 responses aren't JSON), else
/// the bare status.
fn http_error(status: u16, body: &serde_json::Value) -> String {
    let msg = body
        .get("error")
        .and_then(|e| e.as_str())
        .or_else(|| body.as_str().map(str::trim).filter(|s| !s.is_empty()))
        .unwrap_or("(no detail)");
    format!("server returned {status}: {msg}")
}

// ---------------------------------------------------------------------------
// Codegen — typed client from the live schema or a local SDL file
// ---------------------------------------------------------------------------

/// Fetch the canonical SDL from a running server's open `GET /schema` endpoint.
fn fetch_sdl(host: &str) -> Result<String, String> {
    let url = format!("{}/schema", host.trim_end_matches('/'));
    let mut resp = ureq::get(&url)
        .call()
        .map_err(|e| format!("GET {url}: {e}"))?;
    let text = resp
        .body_mut()
        .read_to_string()
        .map_err(|e| format!("read {url}: {e}"))?;
    let json: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("parse {url} response: {e}"))?;
    json.get("sdl")
        .and_then(|v| v.as_str())
        .map(str::to_string)
        .ok_or_else(|| format!("{url}: response has no 'sdl' field — is this a rhypedb server?"))
}

fn run_codegen(
    cli: &Cli,
    lang: &str,
    out: &Option<PathBuf>,
    schema_file: &Option<PathBuf>,
) -> Result<(), String> {
    // SDL source: a local file (offline), else the live server's `GET /schema`.
    let sdl = match schema_file {
        Some(path) => {
            std::fs::read_to_string(path).map_err(|e| format!("read schema {path:?}: {e}"))?
        }
        None => fetch_sdl(&cli.host)?,
    };
    let schema =
        rhypedb_schema::parser::parse_schema(&sdl).map_err(|e| format!("schema error: {e}"))?;
    let code = match lang {
        "rust" => rhypedb_codegen::generate_rust(&schema),
        "ts" | "typescript" => rhypedb_codegen::generate_typescript(&schema),
        other => {
            return Err(format!(
                "unsupported --lang '{other}': expected 'rust' or 'ts'"
            ));
        }
    };
    match out {
        Some(path) => {
            std::fs::write(path, &code).map_err(|e| format!("write {path:?}: {e}"))?;
            eprintln!("wrote {} type(s) to {path:?}", schema.types.len());
        }
        None => print!("{code}"),
    }
    Ok(())
}

fn main() {
    let cli = Cli::parse();

    if let Some(Commands::Migrate { action }) = &cli.command {
        if let Err(e) = run_migrate(&cli, action) {
            eprintln!("ERROR: {e}");
            std::process::exit(1);
        }
        return;
    }

    if let Some(cmd) = &cli.command {
        let result = match cmd {
            Commands::Backup {
                dest,
                download,
                label,
            } => run_backup(&cli, dest, download, label),
            Commands::Restore {
                src,
                data_dir,
                force,
            } => run_restore(src, data_dir, *force),
            Commands::Verify { dir } => run_verify(dir),
            Commands::Export {
                dest,
                download,
                label,
                types,
                vectors,
            } => run_export(&cli, dest, download, label, types, vectors),
            Commands::VerifyExport { file } => run_verify_export(file),
            Commands::Codegen { lang, out, schema } => run_codegen(&cli, lang, out, schema),
            Commands::Migrate { .. } => unreachable!("handled above"),
        };
        if let Err(e) = result {
            eprintln!("ERROR: {e}");
            std::process::exit(1);
        }
        return;
    }

    if let Some(query) = &cli.execute {
        match send_query(&cli.host, query) {
            Ok(resp) => print_response(&resp),
            Err(e) => {
                eprintln!("{e}");
                std::process::exit(1);
            }
        }
        return;
    }

    // REPL mode.
    println!("rhypedb client connected to {}", cli.host);
    println!("Type queries, or 'quit' to exit.\n");

    let mut rl = rustyline::DefaultEditor::new().unwrap();

    loop {
        let line = match rl.readline("rhypedb> ") {
            Ok(line) => line,
            Err(
                rustyline::error::ReadlineError::Interrupted | rustyline::error::ReadlineError::Eof,
            ) => {
                println!("bye");
                break;
            }
            Err(e) => {
                eprintln!("readline error: {e}");
                break;
            }
        };

        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed == "quit" || trimmed == "exit" {
            break;
        }

        let _ = rl.add_history_entry(trimmed);

        match send_query(&cli.host, trimmed) {
            Ok(resp) => print_response(&resp),
            Err(e) => eprintln!("{e}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_cli() -> Cli {
        Cli {
            host: "http://127.0.0.1:0".into(),
            execute: None,
            admin_token: None,
            command: None,
        }
    }

    #[test]
    fn codegen_file_mode_generates_rust_and_ts() {
        let dir = tempfile::tempdir().unwrap();
        let schema = dir.path().join("s.rhype");
        std::fs::write(&schema, "type User {\n  name: String\n  age: u32\n}\n").unwrap();

        let rs = dir.path().join("client.rs");
        run_codegen(
            &test_cli(),
            "rust",
            &Some(rs.clone()),
            &Some(schema.clone()),
        )
        .unwrap();
        assert!(
            std::fs::read_to_string(&rs)
                .unwrap()
                .contains("pub struct User")
        );

        let ts = dir.path().join("client.ts");
        run_codegen(&test_cli(), "ts", &Some(ts.clone()), &Some(schema)).unwrap();
        assert!(
            std::fs::read_to_string(&ts)
                .unwrap()
                .contains("interface User")
        );
    }

    #[test]
    fn codegen_rejects_unknown_lang() {
        let dir = tempfile::tempdir().unwrap();
        let schema = dir.path().join("s.rhype");
        std::fs::write(&schema, "type User { name: String }\n").unwrap();
        let err = run_codegen(&test_cli(), "cobol", &None, &Some(schema)).unwrap_err();
        assert!(err.contains("unsupported"), "{err}");
    }

    #[test]
    fn codegen_reports_a_bad_schema_file() {
        let err = run_codegen(
            &test_cli(),
            "rust",
            &None,
            &Some(PathBuf::from("/no/such/schema.rhype")),
        )
        .unwrap_err();
        assert!(err.contains("read schema"), "{err}");
    }
}
