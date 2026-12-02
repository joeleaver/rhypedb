//! Physical backup tests (temp-dir reaping, auth gate, dir + stream snapshots).

use super::*;

#[test]
fn reap_removes_orphaned_stream_temp_dirs_only() {
    let dir = tempfile::tempdir().unwrap();
    // An orphaned streaming-backup temp dir + real data alongside it.
    std::fs::create_dir_all(dir.path().join(".rhypedb-backup-stream-123-456").join("sst"))
        .unwrap();
    std::fs::create_dir_all(dir.path().join("sst")).unwrap();
    std::fs::write(dir.path().join("sst").join("00000001.sst"), b"x").unwrap();
    std::fs::write(dir.path().join("wal.log"), b"x").unwrap();

    reap_backup_temp_dirs(dir.path());

    assert!(
        !dir.path().join(".rhypedb-backup-stream-123-456").exists(),
        "orphaned temp dir must be reaped"
    );
    assert!(
        dir.path().join("sst").join("00000001.sst").exists(),
        "real data must be untouched"
    );
    assert!(dir.path().join("wal.log").exists());
}

/// `/admin/backup` is gated like the rest of the admin surface.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn backup_endpoints_are_auth_gated() {
    let base_403 = spawn(None, 0).await;
    let code = tokio::task::spawn_blocking(move || {
        ureq::post(&format!("{base_403}/admin/backup"))
            .send_json(serde_json::json!({ "dest": "/tmp/nope" }))
            .err()
            .and_then(|e| match e {
                ureq::Error::StatusCode(c) => Some(c),
                _ => None,
            })
    })
    .await
    .unwrap();
    assert_eq!(code, Some(403), "backup with no server token must be 403");

    let base_401 = spawn(Some("s3cret"), 0).await;
    let code = tokio::task::spawn_blocking(move || {
        ureq::post(&format!("{base_401}/admin/backup"))
            .header("Authorization", "Bearer wrong")
            .send_json(serde_json::json!({ "dest": "/tmp/nope" }))
            .err()
            .and_then(|e| match e {
                ureq::Error::StatusCode(c) => Some(c),
                _ => None,
            })
    })
    .await
    .unwrap();
    assert_eq!(code, Some(401), "backup with wrong token must be 401");
}

/// `POST /admin/backup` writes a complete, openable snapshot dir.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn backup_path_writes_openable_snapshot() {
    let (base, _state) = spawn_app(Some("tok"), 3).await;
    let dest = tempfile::tempdir().unwrap();
    let dest_str = dest.path().to_string_lossy().to_string();
    let b2 = base.clone();
    let resp: serde_json::Value = tokio::task::spawn_blocking(move || {
        ureq::post(&format!("{b2}/admin/backup"))
            .header("Authorization", "Bearer tok")
            .send_json(serde_json::json!({ "dest": dest_str, "label": "nightly" }))
            .unwrap()
            .body_mut()
            .read_json()
            .unwrap()
    })
    .await
    .unwrap();
    assert_eq!(resp["ok"], true);
    assert_eq!(resp["manifest"]["schema_file"], "schema.rhype");
    assert!(
        !resp["manifest"]["ssts"].as_array().unwrap().is_empty(),
        "manifest lists at least one SST"
    );
    let path = std::path::PathBuf::from(resp["path"].as_str().unwrap());
    assert!(path.join("MANIFEST.json").is_file());
    assert!(path.join("schema.rhype").is_file());
    assert!(path.join("sst").is_dir());
    // The snapshot opens as an independent database with the 3 rows.
    let db = Database::open(
        parse_schema(r#"type User { score: i64 }"#).unwrap(),
        &path,
    )
    .unwrap();
    assert_eq!(
        db.get("User", 1).unwrap().fields.get("score"),
        Some(&Value::I64(0))
    );
    std::mem::forget(dest);
}

/// `GET /admin/backup/stream` streams a tar that unpacks to an openable dir.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn backup_stream_returns_openable_tar() {
    let (base, _state) = spawn_app(Some("tok"), 2).await;
    let b2 = base.clone();
    let bytes: Vec<u8> = tokio::task::spawn_blocking(move || {
        use std::io::Read;
        let mut resp = ureq::get(&format!("{b2}/admin/backup/stream"))
            .header("Authorization", "Bearer tok")
            .call()
            .unwrap();
        let mut buf = Vec::new();
        resp.body_mut().as_reader().read_to_end(&mut buf).unwrap();
        buf
    })
    .await
    .unwrap();
    assert!(!bytes.is_empty(), "tar stream is non-empty");

    let out = tempfile::tempdir().unwrap();
    tar::Archive::new(&bytes[..]).unpack(out.path()).unwrap();
    assert!(out.path().join("MANIFEST.json").is_file());
    assert!(out.path().join("schema.rhype").is_file());
    assert!(out.path().join("sst").is_dir());
    let db = Database::open(
        parse_schema(r#"type User { score: i64 }"#).unwrap(),
        out.path(),
    )
    .unwrap();
    assert_eq!(
        db.get("User", 1).unwrap().fields.get("score"),
        Some(&Value::I64(0))
    );
}
