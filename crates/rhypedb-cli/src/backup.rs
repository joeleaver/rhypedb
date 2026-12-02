//! `backup`, `restore` and `verify`: physical backups of a data directory.

use std::path::{Path, PathBuf};

use crate::{Cli, admin_post, http_error};

// ---------------------------------------------------------------------------
// Backup / restore (Overboard cmqiioa2y)
// ---------------------------------------------------------------------------

pub(crate) fn run_backup(
    cli: &Cli,
    dest: &Option<String>,
    download: &Option<PathBuf>,
    label: &Option<String>,
) -> Result<(), String> {
    match (dest, download) {
        (Some(d), _) => {
            let mut body = serde_json::json!({ "dest": d });
            if let Some(l) = label {
                body["label"] = serde_json::Value::String(l.clone());
            }
            let (status, resp) = admin_post(cli, "/admin/backup", body)?;
            if !(200..300).contains(&status) {
                return Err(http_error(status, &resp));
            }
            let path = resp.get("path").and_then(|p| p.as_str()).unwrap_or("?");
            println!("backup written on server: {path}");
            if let Some(m) = resp.get("manifest") {
                println!(
                    "  ssts: {}  max_version: {}",
                    m.get("ssts")
                        .and_then(|s| s.as_array())
                        .map_or(0, |a| a.len()),
                    m.get("max_version").and_then(|v| v.as_u64()).unwrap_or(0),
                );
            }
            Ok(())
        }
        (None, Some(dir)) => {
            download_backup(cli, dir)?;
            println!("backup downloaded + unpacked to {}", dir.display());
            println!(
                "restore with: rhypedb-cli restore {} <new-data-dir>",
                dir.display()
            );
            Ok(())
        }
        (None, None) => Err("specify --dest <server-path> or --download <local-dir>".into()),
    }
}

/// Stream `GET /admin/backup/stream` and unpack the tar into `into`.
fn download_backup(cli: &Cli, into: &Path) -> Result<(), String> {
    let url = format!("{}/admin/backup/stream", cli.host);
    let mut req = ureq::get(&url).config().http_status_as_error(false).build();
    if let Some(t) = &cli.admin_token {
        req = req.header("Authorization", format!("Bearer {t}"));
    }
    let mut resp = req.call().map_err(|e| format!("connection error: {e}"))?;
    let status = resp.status().as_u16();
    if !(200..300).contains(&status) {
        let text = resp.body_mut().read_to_string().unwrap_or_default();
        return Err(format!("server returned {status}: {}", text.trim()));
    }
    let existed = into.exists();
    std::fs::create_dir_all(into).map_err(|e| format!("create {}: {e}", into.display()))?;
    let reader = resp.body_mut().as_reader();
    if let Err(e) = tar::Archive::new(reader).unpack(into) {
        // A truncated stream leaves a half-unpacked dir — remove what WE created.
        if !existed {
            let _ = std::fs::remove_dir_all(into);
        }
        return Err(format!("unpack tar (incomplete download): {e}"));
    }
    Ok(())
}

/// Files a complete snapshot must contain per its manifest. Empty = complete.
fn backup_missing_files(dir: &Path, manifest: &serde_json::Value) -> Vec<String> {
    let mut missing = Vec::new();
    if let Some(ssts) = manifest.get("ssts").and_then(|v| v.as_array()) {
        for s in ssts.iter().filter_map(|s| s.as_str()) {
            if !dir.join("sst").join(s).is_file() {
                missing.push(format!("sst/{s}"));
            }
        }
    }
    if !dir.join("wal.log").is_file() {
        missing.push("wal.log".to_string());
    }
    if let Some(sf) = manifest.get("schema_file").and_then(|v| v.as_str())
        && !dir.join(sf).is_file()
    {
        missing.push(sf.to_string());
    }
    missing
}

pub(crate) fn run_restore(src: &Path, data_dir: &Path, force: bool) -> Result<(), String> {
    // A complete backup has a MANIFEST.json (written last by the server).
    let manifest_text = std::fs::read_to_string(src.join("MANIFEST.json")).map_err(|_| {
        format!(
            "not a valid backup: {}/MANIFEST.json missing",
            src.display()
        )
    })?;
    let manifest: serde_json::Value =
        serde_json::from_str(&manifest_text).map_err(|e| format!("invalid MANIFEST.json: {e}"))?;

    // Refuse an INCOMPLETE source — else the restored DB silently loses data
    // (the restored directory has no SST manifest, so LsmTree::open loads
    // whatever SSTs are present).
    let missing = backup_missing_files(src, &manifest);
    if !missing.is_empty() {
        return Err(format!(
            "source backup is INCOMPLETE — missing: {}",
            missing.join(", ")
        ));
    }

    if data_dir.exists() {
        // A read_dir failure means we CAN'T confirm it's empty → require --force.
        let non_empty = std::fs::read_dir(data_dir)
            .map(|mut d| d.next().is_some())
            .unwrap_or(true);
        if non_empty && !force {
            return Err(format!(
                "{} exists and is not empty (use --force to overwrite)",
                data_dir.display()
            ));
        }
    }

    // Clear any stale data first so a --force restore over a DIFFERENT database
    // can't mix the two, and fail if sst/ can't be cleared: a leftover SST
    // would corrupt the restore, and a leftover sst/MANIFEST would make
    // LsmTree::open delete the restored SSTs as unlisted. With sst/ empty the
    // restored directory has no manifest, so open takes every copied SST as
    // live and writes one. The backup's own sst/MANIFEST is not copied: it
    // names exactly the SSTs copied below, which MANIFEST.json lists.
    match std::fs::remove_dir_all(data_dir.join("sst")) {
        Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
            return Err(format!("clear {}: {e}", data_dir.join("sst").display()));
        }
        _ => {}
    }
    let _ = std::fs::remove_file(data_dir.join("wal.log"));
    if let Ok(rd) = std::fs::read_dir(data_dir) {
        for entry in rd.flatten() {
            let n = entry.file_name();
            let n = n.to_string_lossy();
            if n.starts_with("hnsw_") && n.ends_with(".bin") {
                let _ = std::fs::remove_file(entry.path());
            }
        }
    }
    std::fs::create_dir_all(data_dir.join("sst")).map_err(|e| format!("create data dir: {e}"))?;

    // COPY (not link) so the restored dir is independent of the snapshot.
    let mut sst_count = 0u64;
    for entry in std::fs::read_dir(src.join("sst")).map_err(|e| format!("read src/sst: {e}"))? {
        let entry = entry.map_err(|e| e.to_string())?;
        if entry.path().extension().and_then(|e| e.to_str()) == Some("sst") {
            std::fs::copy(entry.path(), data_dir.join("sst").join(entry.file_name()))
                .map_err(|e| e.to_string())?;
            sst_count += 1;
        }
    }
    std::fs::copy(src.join("wal.log"), data_dir.join("wal.log"))
        .map_err(|e| format!("copy wal.log: {e}"))?;
    // hnsw_*.bin + the schema, so the data dir is self-contained + startable.
    for entry in std::fs::read_dir(src).map_err(|e| e.to_string())? {
        let entry = entry.map_err(|e| e.to_string())?;
        let name = entry.file_name();
        let n = name.to_string_lossy();
        if (n.starts_with("hnsw_") && n.ends_with(".bin")) || n == "schema.rhype" {
            std::fs::copy(entry.path(), data_dir.join(&*n)).map_err(|e| e.to_string())?;
        }
    }

    println!("restored {sst_count} SSTs + WAL to {}", data_dir.display());
    if let Some(arr) = manifest
        .get("in_flight_migrations")
        .and_then(|v| v.as_array())
        .filter(|a| !a.is_empty())
    {
        println!(
            "NOTE: this backup is MID-MIGRATION ({} plan(s)); register these converters before starting:",
            arr.len()
        );
        for m in arr {
            println!(
                "  plan {} converter {}",
                m.get("plan_id").and_then(|v| v.as_u64()).unwrap_or(0),
                m.get("converter").and_then(|v| v.as_str()).unwrap_or("?"),
            );
        }
    }
    println!("start the server with:");
    println!(
        "  rhypedb-server --schema {} --data-dir {}",
        data_dir.join("schema.rhype").display(),
        data_dir.display()
    );
    Ok(())
}

pub(crate) fn run_verify(dir: &Path) -> Result<(), String> {
    let manifest_text = std::fs::read_to_string(dir.join("MANIFEST.json"))
        .map_err(|_| "not a valid backup: MANIFEST.json missing".to_string())?;
    let manifest: serde_json::Value =
        serde_json::from_str(&manifest_text).map_err(|e| format!("invalid MANIFEST.json: {e}"))?;

    let missing = backup_missing_files(dir, &manifest);
    if !missing.is_empty() {
        return Err(format!(
            "backup INCOMPLETE — missing: {}",
            missing.join(", ")
        ));
    }
    println!(
        "backup OK: {} SSTs, max_version {}, created_at_ms {}",
        manifest
            .get("ssts")
            .and_then(|v| v.as_array())
            .map_or(0, |a| a.len()),
        manifest
            .get("max_version")
            .and_then(|v| v.as_u64())
            .unwrap_or(0),
        manifest
            .get("created_at_ms")
            .and_then(|v| v.as_u64())
            .unwrap_or(0),
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_fake_backup(dir: &Path) {
        std::fs::create_dir_all(dir.join("sst")).unwrap();
        std::fs::write(dir.join("sst").join("00000001.sst"), b"dummy-sst").unwrap();
        std::fs::write(dir.join("wal.log"), b"dummy-wal").unwrap();
        std::fs::write(dir.join("schema.rhype"), b"type T { x: i64 }").unwrap();
        let manifest = serde_json::json!({
            "format": "rhypedb-physical-backup-v1",
            "max_version": 7,
            "created_at_ms": 123,
            "ssts": ["00000001.sst"],
            "hnsw_files": [],
            "schema_file": "schema.rhype",
            "in_flight_migrations": [],
        });
        std::fs::write(
            dir.join("MANIFEST.json"),
            serde_json::to_vec(&manifest).unwrap(),
        )
        .unwrap();
    }

    #[test]
    fn verify_accepts_complete_and_rejects_missing_sst() {
        let dir = tempfile::tempdir().unwrap();
        write_fake_backup(dir.path());
        assert!(run_verify(dir.path()).is_ok());
        std::fs::remove_file(dir.path().join("sst").join("00000001.sst")).unwrap();
        let err = run_verify(dir.path()).unwrap_err();
        assert!(err.contains("INCOMPLETE"), "got: {err}");
    }

    #[test]
    fn restore_copies_into_fresh_dir_and_guards_nonempty() {
        let src = tempfile::tempdir().unwrap();
        write_fake_backup(src.path());
        let out = tempfile::tempdir().unwrap();
        let data_dir = out.path().join("restored");
        run_restore(src.path(), &data_dir, false).unwrap();
        assert!(data_dir.join("sst").join("00000001.sst").is_file());
        assert!(data_dir.join("wal.log").is_file());
        assert!(data_dir.join("schema.rhype").is_file());
        // Re-restoring into the now-non-empty dir is refused without --force.
        let err = run_restore(src.path(), &data_dir, false).unwrap_err();
        assert!(err.contains("not empty"), "got: {err}");
        // --force overrides.
        run_restore(src.path(), &data_dir, true).unwrap();
    }

    #[test]
    fn restore_rejects_dir_without_manifest() {
        let src = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(src.path().join("sst")).unwrap();
        let out = tempfile::tempdir().unwrap();
        let err = run_restore(src.path(), &out.path().join("x"), false).unwrap_err();
        assert!(err.contains("not a valid backup"), "got: {err}");
    }

    #[test]
    fn restore_force_clears_stale_ssts() {
        let src = tempfile::tempdir().unwrap();
        write_fake_backup(src.path()); // sst/00000001.sst
        let out = tempfile::tempdir().unwrap();
        let data_dir = out.path().join("restored");
        // Pre-populate the target with a STALE foreign SST + wal.
        std::fs::create_dir_all(data_dir.join("sst")).unwrap();
        std::fs::write(data_dir.join("sst").join("99999999.sst"), b"foreign").unwrap();
        std::fs::write(data_dir.join("wal.log"), b"old").unwrap();

        run_restore(src.path(), &data_dir, true).unwrap();
        assert!(data_dir.join("sst").join("00000001.sst").is_file());
        assert!(
            !data_dir.join("sst").join("99999999.sst").exists(),
            "a --force restore must clear the stale foreign SST (else open() mixes both DBs)"
        );
    }

    #[test]
    fn restore_refuses_incomplete_source() {
        let src = tempfile::tempdir().unwrap();
        write_fake_backup(src.path());
        // Remove the SST the manifest lists → the source is incomplete.
        std::fs::remove_file(src.path().join("sst").join("00000001.sst")).unwrap();
        let out = tempfile::tempdir().unwrap();
        let err = run_restore(src.path(), &out.path().join("x"), false).unwrap_err();
        assert!(err.contains("INCOMPLETE"), "got: {err}");
    }
}
