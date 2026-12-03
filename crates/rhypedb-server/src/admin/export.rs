//! Logical export: portable NDJSON dump, streamed or written to a server-side dir.

use std::sync::Arc;

use axum::extract::{Query, State};
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value as JsonValue};
use tokio_stream::wrappers::ReceiverStream;

use rhypedb_engine::database::Database;
use rhypedb_engine::logical::{LogicalExportOptions, VectorMode};
use rhypedb_engine::EngineError;

use crate::AppState;

use super::backup::{fsync_path, io_err, sanitize_label, ChannelWriter};
use super::render::{bad_request, err_response};
use super::spawn_blocking_engine;

// ===================================================================
// Logical export (Overboard cmqikqug4).
// ===================================================================

#[derive(Deserialize)]
pub(super) struct ExportQuery {
    /// Comma-separated type names; empty/absent = every type.
    types: Option<String>,
    /// Vector handling: "raw" (default) | "none".
    vectors: Option<String>,
}

/// Build [`LogicalExportOptions`] from query/body inputs. Errors on an unknown
/// vectors mode; the type set itself is validated by the engine (unknown type
/// → 404).
fn build_export_opts(
    types_csv: Option<&str>,
    types_list: Option<Vec<String>>,
    vectors: Option<&str>,
) -> Result<LogicalExportOptions, String> {
    let types = match (types_csv, types_list) {
        (_, Some(list)) => {
            let v: Vec<String> = list
                .into_iter()
                .map(|t| t.trim().to_string())
                .filter(|t| !t.is_empty())
                .collect();
            (!v.is_empty()).then_some(v)
        }
        (Some(csv), None) => {
            let v: Vec<String> = csv
                .split(',')
                .map(|t| t.trim().to_string())
                .filter(|t| !t.is_empty())
                .collect();
            (!v.is_empty()).then_some(v)
        }
        (None, None) => None,
    };
    let vectors = match vectors {
        None | Some("raw") => VectorMode::Raw,
        Some("none") => VectorMode::None,
        Some("reembed") => VectorMode::Reembed,
        Some(other) => {
            return Err(format!(
                "unknown vectors mode '{other}' (expected raw|none|reembed)"
            ));
        }
    };
    Ok(LogicalExportOptions { types, vectors })
}

fn export_vectors_tag(opts: &LogicalExportOptions) -> &'static str {
    match opts.vectors {
        VectorMode::Raw => "raw",
        VectorMode::None => "none",
        VectorMode::Reembed => "reembed",
    }
}

/// `GET /admin/export/stream` — stream a logical NDJSON dump (chunked, never
/// buffered — OOM-safe). A pre-flight refuses mid field-type migration with a
/// clean 409. A failure AFTER the 200 begins can only truncate the body, so
/// clients MUST validate the trailer line before trusting the download (the
/// CLI's `verify-export` / post-download check does).
pub(super) async fn export_stream(
    State(state): State<Arc<AppState>>,
    Query(q): Query<ExportQuery>,
) -> Response {
    let opts = match build_export_opts(q.types.as_deref(), None, q.vectors.as_deref()) {
        Ok(o) => o,
        Err(m) => return bad_request(&m),
    };
    let db = state.db();
    // Pre-flight before committing to a 200 stream: an unknown type is a clean
    // 404 and an in-flight field-type migration a clean 409, rather than a
    // truncated body the client only discovers via the missing trailer.
    if let Some(types) = &opts.types {
        let schema = db.schema();
        for t in types {
            if schema.get_type(t).is_none() {
                return err_response(EngineError::TypeNotFound(t.clone()));
            }
        }
    }
    let migrating = db.migrating_fields();
    if migrating > 0 {
        return err_response(EngineError::ExportWhileMigrating {
            migrating_fields: migrating,
        });
    }

    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Vec<u8>, std::io::Error>>(16);
    tokio::task::spawn_blocking(move || {
        let mut writer = ChannelWriter { tx: tx.clone() };
        if let Err(e) = db.logical_export_stream(&mut writer, &opts) {
            let _ = tx.blocking_send(Err(std::io::Error::other(e.to_string())));
        }
    });

    let body = axum::body::Body::from_stream(ReceiverStream::new(rx));
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/x-ndjson")
        .header(
            header::CONTENT_DISPOSITION,
            "attachment; filename=\"rhypedb-export.ndjson\"",
        )
        .body(body)
        .expect("valid export-stream response")
}

#[derive(Deserialize)]
pub(super) struct ExportReq {
    /// Directory on the SERVER's filesystem to place the export under. A
    /// timestamped `rhypedb-export-<ms>[-<label>]/` subdir is created in it.
    dest: String,
    label: Option<String>,
    types: Option<Vec<String>>,
    vectors: Option<String>,
}

/// `POST /admin/export` — write a logical export to a path on the server.
pub(super) async fn export(State(state): State<Arc<AppState>>, Json(req): Json<ExportReq>) -> Response {
    let opts = match build_export_opts(None, req.types, req.vectors.as_deref()) {
        Ok(o) => o,
        Err(m) => return bad_request(&m),
    };
    let db = state.db();
    let dest = std::path::PathBuf::from(req.dest);
    let label = req.label;
    match spawn_blocking_engine(move || {
        let dir = dest.join(export_dir_name(label.as_deref()));
        std::fs::create_dir_all(&dir).map_err(io_err)?;
        match export_into_dir(&db, &dir, &opts) {
            Ok(manifest_json) => Ok(json!({
                "ok": true,
                "path": dir.to_string_lossy(),
                "manifest": manifest_json,
            })),
            Err(e) => {
                // Don't leave a partial (manifest-less) dir behind on failure.
                let _ = std::fs::remove_dir_all(&dir);
                Err(e)
            }
        }
    })
    .await
    {
        Ok(v) => (StatusCode::OK, Json(v)).into_response(),
        Err(e) => err_response(e),
    }
}

/// Write a logical export into `dir` (fresh): `export.ndjson` (whose own
/// trailer is its completeness sentinel) plus a `MANIFEST.json` written LAST.
/// Crash-durability: fsync the data file, then write + fsync the manifest, then
/// fsync the dir — so a durable MANIFEST.json implies a durable, complete data
/// file.
fn export_into_dir(
    db: &Database,
    dir: &std::path::Path,
    opts: &LogicalExportOptions,
) -> Result<JsonValue, EngineError> {
    let data_path = dir.join("export.ndjson");
    let mut file = std::fs::File::create(&data_path).map_err(io_err)?;
    let summary = db.logical_export_stream(&mut file, opts)?;
    file.sync_all().map_err(io_err)?;

    let mut counts = serde_json::Map::new();
    for (t, c) in &summary.counts {
        counts.insert(
            t.clone(),
            json!({
                "objects": c.objects,
                "edges": c.edges,
                "vectors": c.vectors,
                "dangling_edges_skipped": c.dangling_edges_skipped,
            }),
        );
    }
    let created_at_ms = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    let manifest_json = json!({
        "format": "rhypedb-logical-export-v1",
        "created_at_ms": created_at_ms,
        "data_file": "export.ndjson",
        "vectors": export_vectors_tag(opts),
        "counts": JsonValue::Object(counts),
        "complete": true,
    });
    let bytes = serde_json::to_vec_pretty(&manifest_json)
        .map_err(|e| io_err(std::io::Error::other(e.to_string())))?;
    std::fs::write(dir.join("MANIFEST.json"), bytes).map_err(io_err)?;
    fsync_path(&dir.join("MANIFEST.json")).map_err(io_err)?;
    fsync_path(dir).map_err(io_err)?;
    Ok(manifest_json)
}

fn export_dir_name(label: Option<&str>) -> String {
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    match label {
        Some(l) if !l.is_empty() => format!("rhypedb-export-{ts}-{}", sanitize_label(l)),
        _ => format!("rhypedb-export-{ts}"),
    }
}
