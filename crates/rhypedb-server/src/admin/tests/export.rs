//! Logical export tests (stream, dir, auth gate, parameter validation).

use super::*;

/// `GET /admin/export/stream` returns a complete, well-ordered NDJSON dump.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn export_stream_returns_complete_ndjson() {
    let (base, _state) = spawn_app(Some("tok"), 3).await;
    let b2 = base.clone();
    let text: String = tokio::task::spawn_blocking(move || {
        ureq::get(&format!("{b2}/admin/export/stream"))
            .header("Authorization", "Bearer tok")
            .call()
            .unwrap()
            .body_mut()
            .read_to_string()
            .unwrap()
    })
    .await
    .unwrap();

    let lines: Vec<serde_json::Value> = text
        .lines()
        .filter(|l| !l.is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines[0]["kind"], "header");
    assert_eq!(lines[0]["format"], "rhypedb-logical-export-v1");
    assert_eq!(lines[0]["vectors"], "raw");
    assert_eq!(lines[1]["kind"], "schema");
    assert!(parse_schema(lines[1]["sdl"].as_str().unwrap()).is_ok());
    let objects = lines.iter().filter(|l| l["kind"] == "object").count();
    assert_eq!(objects, 3, "3 User rows exported");
    let trailer = lines.last().unwrap();
    assert_eq!(trailer["kind"], "trailer");
    assert_eq!(trailer["complete"], true);
    assert_eq!(trailer["counts"]["User"]["objects"], 3);
}

/// Both export endpoints are behind the admin-token gate (GET + POST).
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn export_endpoints_are_auth_gated() {
    let status_of = |url: String, header: Option<&'static str>| async move {
        tokio::task::spawn_blocking(move || {
            let mut req = ureq::get(&url);
            if let Some(h) = header {
                req = req.header("Authorization", h);
            }
            req.call().err().and_then(|e| match e {
                ureq::Error::StatusCode(c) => Some(c),
                _ => None,
            })
        })
        .await
        .unwrap()
    };

    let base_403 = spawn(None, 0).await;
    assert_eq!(
        status_of(format!("{base_403}/admin/export/stream"), None).await,
        Some(403),
        "GET stream with no server token must be 403"
    );
    let base_401 = spawn(Some("s3cret"), 0).await;
    assert_eq!(
        status_of(format!("{base_401}/admin/export/stream"), Some("Bearer wrong")).await,
        Some(401),
        "GET stream with wrong token must be 401"
    );

    let base_403p = spawn(None, 0).await;
    let code = tokio::task::spawn_blocking(move || {
        ureq::post(&format!("{base_403p}/admin/export"))
            .send_json(serde_json::json!({ "dest": "/tmp/nope" }))
            .err()
            .and_then(|e| match e {
                ureq::Error::StatusCode(c) => Some(c),
                _ => None,
            })
    })
    .await
    .unwrap();
    assert_eq!(code, Some(403), "POST export with no server token must be 403");
}

/// `POST /admin/export` writes a complete, verifiable export file.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn export_path_writes_verifiable_file() {
    let (base, _state) = spawn_app(Some("tok"), 2).await;
    let dest = tempfile::tempdir().unwrap();
    let dest_str = dest.path().to_string_lossy().to_string();
    let b2 = base.clone();
    let resp: serde_json::Value = tokio::task::spawn_blocking(move || {
        ureq::post(&format!("{b2}/admin/export"))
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
    assert_eq!(resp["manifest"]["complete"], true);
    assert_eq!(resp["manifest"]["counts"]["User"]["objects"], 2);
    let path = std::path::PathBuf::from(resp["path"].as_str().unwrap());
    assert!(path.join("MANIFEST.json").is_file());
    assert!(path.join("export.ndjson").is_file());
    std::mem::forget(dest);
}

/// An unknown vectors mode is a clean 400; an unknown type a clean 404 —
/// both BEFORE the streaming 200 commits.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn export_stream_rejects_bad_params_before_streaming() {
    let base = spawn(Some("tok"), 0).await;
    let b2 = base.clone();
    let bad_vectors = tokio::task::spawn_blocking(move || {
        ureq::get(&format!("{b2}/admin/export/stream?vectors=bogus"))
            .header("Authorization", "Bearer tok")
            .call()
            .err()
            .and_then(|e| match e {
                ureq::Error::StatusCode(c) => Some(c),
                _ => None,
            })
    })
    .await
    .unwrap();
    assert_eq!(bad_vectors, Some(400), "unknown vectors mode → 400");

    let unknown_type = tokio::task::spawn_blocking(move || {
        ureq::get(&format!("{base}/admin/export/stream?types=Nope"))
            .header("Authorization", "Bearer tok")
            .call()
            .err()
            .and_then(|e| match e {
                ureq::Error::StatusCode(c) => Some(c),
                _ => None,
            })
    })
    .await
    .unwrap();
    assert_eq!(unknown_type, Some(404), "unknown type → 404");
}
