//! Physical backup: snapshot into a server-side dir or stream as a tar, plus
//! the fsync helpers and temp-dir guards.

use std::sync::Arc;

use axum::extract::State;
use axum::http::{header, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value as JsonValue};

use rhypedb_engine::database::Database;
use rhypedb_engine::EngineError;

use crate::AppState;

use super::render::err_response;
use super::spawn_blocking_engine;

// ===================================================================
// Physical backup (Overboard cmqiioa2y).
// ===================================================================

pub(super) fn io_err(e: std::io::Error) -> EngineError {
    EngineError::Storage(rhypedb_storage::Error::Io(e))
}

/// fsync a file's contents OR a directory's entries (a read-only fd is fine for
/// fsync). Used to make a backup crash-durable.
pub(super) fn fsync_path(p: &std::path::Path) -> std::io::Result<()> {
    std::fs::File::open(p)?.sync_all()
}

/// Sync the CONTENTS of every snapshot data file, then the directories holding
/// them (so the dir entries — hard links + copies — persist). Hard-linked SSTs
/// already have durable inode data; the sync_all is then a cheap no-op fsync.
fn sync_backup_data(dir: &std::path::Path) -> std::io::Result<()> {
    let sst_dir = dir.join("sst");
    if let Ok(rd) = std::fs::read_dir(&sst_dir) {
        for e in rd.flatten() {
            fsync_path(&e.path())?;
        }
    }
    for name in ["wal.log", "schema.rhype"] {
        let p = dir.join(name);
        if p.is_file() {
            fsync_path(&p)?;
        }
    }
    if let Ok(rd) = std::fs::read_dir(dir) {
        for e in rd.flatten() {
            let n = e.file_name();
            let n = n.to_string_lossy();
            if n.starts_with("hnsw_") && n.ends_with(".bin") {
                fsync_path(&e.path())?;
            }
        }
    }
    fsync_path(&sst_dir)?;
    fsync_path(dir)?;
    Ok(())
}

/// Remove orphaned `.rhypedb-backup-stream-*` temp dirs left in `data_dir` by a
/// previous process that was HARD-killed mid-stream (TempDirGuard never ran).
/// They hard-link SSTs, so leaving them pins old inodes and leaks disk. Called
/// once at startup; the pid in each name belongs to a dead process.
pub(crate) fn reap_backup_temp_dirs(data_dir: &std::path::Path) {
    if let Ok(rd) = std::fs::read_dir(data_dir) {
        for e in rd.flatten() {
            if e.file_name()
                .to_string_lossy()
                .starts_with(".rhypedb-backup-stream-")
            {
                let _ = std::fs::remove_dir_all(e.path());
            }
        }
    }
}

/// Freeze a complete physical backup into `dir` (which must be fresh): the LSM
/// SSTs + WAL + `hnsw_*.bin` (via
/// [`Database::backup_to`](rhypedb_engine::database::DatabaseCore::backup_to)),
/// the SDL schema copied in (it is NOT in the data dir but is required to open the restore), and a
/// `MANIFEST.json` written LAST — a reader treats its presence as "complete".
/// Returns the manifest as JSON. NOTE: backup does NOT hold `reload_lock` — a hot
/// reload swaps the handle to a fresh one on the SAME `Arc<LsmTree>`, and the
/// captured `db` keeps working on that shared storage; `flush_lock` (on the
/// storage) already serializes the snapshot vs writers.
fn backup_into_dir(
    db: &Database,
    schema_path: &std::path::Path,
    dir: &std::path::Path,
) -> Result<JsonValue, EngineError> {
    let manifest = db.backup_to(dir)?;
    // The schema is mandatory — a data-dir-only backup will not open.
    std::fs::copy(schema_path, dir.join("schema.rhype")).map_err(io_err)?;
    let in_flight: Vec<JsonValue> = manifest
        .in_flight_migrations
        .iter()
        .map(|(id, conv)| json!({ "plan_id": id, "converter": conv }))
        .collect();
    let manifest_json = json!({
        "format": "rhypedb-physical-backup-v1",
        "created_at_ms": manifest.created_at_ms,
        "max_version": manifest.max_version,
        "wal_bytes": manifest.wal_bytes,
        "ssts": manifest.sst_names,
        "hnsw_files": manifest.hnsw_files,
        "schema_file": "schema.rhype",
        "in_flight_migrations": in_flight,
    });
    let bytes = serde_json::to_vec_pretty(&manifest_json)
        .map_err(|e| io_err(std::io::Error::other(e.to_string())))?;
    // Crash-durability: sync every data file's CONTENTS + the dirs, THEN write +
    // sync the manifest, THEN fsync the dir LAST — so a durable "MANIFEST.json
    // present" implies every file it vouches for is durable too (the backup is
    // reached for precisely after a crash).
    sync_backup_data(dir).map_err(io_err)?;
    std::fs::write(dir.join("MANIFEST.json"), bytes).map_err(io_err)?;
    fsync_path(&dir.join("MANIFEST.json")).map_err(io_err)?;
    fsync_path(dir).map_err(io_err)?;
    Ok(manifest_json)
}

pub(super) fn sanitize_label(l: &str) -> String {
    l.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect()
}

fn backup_dir_name(label: Option<&str>) -> String {
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    match label {
        Some(l) if !l.is_empty() => format!("rhypedb-backup-{ts}-{}", sanitize_label(l)),
        _ => format!("rhypedb-backup-{ts}"),
    }
}

#[derive(Deserialize)]
pub(super) struct BackupReq {
    /// Directory on the SERVER's filesystem to place the snapshot under. A
    /// timestamped `rhypedb-backup-<ms>[-<label>]/` subdir is created in it.
    dest: String,
    label: Option<String>,
}

/// `POST /admin/backup` — write a physical snapshot to a path on the server.
pub(super) async fn backup(State(state): State<Arc<AppState>>, Json(req): Json<BackupReq>) -> Response {
    let db = state.db();
    let schema_path = state.schema_path.clone();
    let dest = std::path::PathBuf::from(req.dest);
    let label = req.label;
    match spawn_blocking_engine(move || {
        let dir = dest.join(backup_dir_name(label.as_deref()));
        std::fs::create_dir_all(&dir).map_err(io_err)?;
        match backup_into_dir(&db, &schema_path, &dir) {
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

/// Removes its directory on drop (best-effort temp cleanup).
struct TempDirGuard(std::path::PathBuf);
impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// `std::io::Write` that forwards each chunk to an async mpsc channel so a
/// blocking tar build can stream out a response body without buffering.
pub(super) struct ChannelWriter {
    pub(super) tx: tokio::sync::mpsc::Sender<Result<Vec<u8>, std::io::Error>>,
}
impl std::io::Write for ChannelWriter {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.tx
            .blocking_send(Ok(buf.to_vec()))
            .map_err(|_| {
                std::io::Error::new(std::io::ErrorKind::BrokenPipe, "client disconnected")
            })?;
        Ok(buf.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

fn unique_suffix() -> String {
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    format!("{}-{}", std::process::id(), nanos)
}

/// `GET /admin/backup/stream` — freeze a snapshot into a temp dir on the data
/// dir's filesystem (so SSTs hard-link), then stream it back as a `tar` archive
/// (chunked, never buffered — OOM-safe). The temp dir is removed afterward.
///
/// A failure AFTER the 200 response begins (e.g. a snapshot/tar error mid-stream)
/// can only truncate the body, so clients MUST validate the tar's end-of-archive
/// marker before trusting a download (the CLI's `tar::Archive::unpack` does).
pub(super) async fn backup_stream(State(state): State<Arc<AppState>>) -> Response {
    let db = state.db();
    let schema_path = state.schema_path.clone();
    let data_dir = state.data_dir.clone();
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Vec<u8>, std::io::Error>>(16);

    tokio::task::spawn_blocking(move || {
        // Temp snapshot dir INSIDE the data dir → guaranteed same filesystem, so
        // the SST hard-links work. Removed on drop (incl. the error path).
        let tmp = data_dir.join(format!(".rhypedb-backup-stream-{}", unique_suffix()));
        let _guard = TempDirGuard(tmp.clone());
        let build = (|| -> Result<(), std::io::Error> {
            std::fs::create_dir_all(&tmp)?;
            backup_into_dir(&db, &schema_path, &tmp)
                .map_err(|e| std::io::Error::other(e.to_string()))?;
            let mut builder = tar::Builder::new(ChannelWriter { tx: tx.clone() });
            builder.append_dir_all(".", &tmp)?;
            builder.finish()?;
            Ok(())
        })();
        if let Err(e) = build {
            let _ = tx.blocking_send(Err(e));
        }
    });

    let body =
        axum::body::Body::from_stream(tokio_stream::wrappers::ReceiverStream::new(rx));
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "application/x-tar")
        .header(
            header::CONTENT_DISPOSITION,
            "attachment; filename=\"rhypedb-backup.tar\"",
        )
        .body(body)
        .expect("valid backup-stream response")
}
