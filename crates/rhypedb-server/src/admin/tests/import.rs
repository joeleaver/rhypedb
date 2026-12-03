//! Online logical import tests.

use super::*;

/// `POST /admin/import/stream` applies a streamed dump to the LIVE database.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn online_import_via_http_lands_data() {
    let (base, state) = spawn_app(Some("tok"), 0).await; // empty live server
    // Build an export of 3 User rows from a source DB (same schema).
    let src_dir = tempfile::tempdir().unwrap();
    let src = Database::open(
        parse_schema(r#"type User { score: i64 }"#).unwrap(),
        src_dir.path(),
    )
    .unwrap();
    let mut ids = Vec::new();
    for i in 0..3i64 {
        let mut f = FieldMap::new();
        f.insert("score".into(), Value::I64(100 + i));
        ids.push(src.create("User", f).unwrap().id);
    }
    let mut buf = Vec::new();
    src.logical_export_stream(
        &mut buf,
        &rhypedb_engine::logical::LogicalExportOptions::default(),
    )
    .unwrap();
    drop(src);

    let url = format!("{base}/admin/import/stream");
    let resp: serde_json::Value = tokio::task::spawn_blocking(move || {
        ureq::post(&url)
            .header("Authorization", "Bearer tok")
            .header("Content-Type", "application/x-ndjson")
            .send(&buf[..])
            .unwrap()
            .body_mut()
            .read_json()
            .unwrap()
    })
    .await
    .unwrap();
    assert_eq!(resp["ok"], true);
    assert_eq!(resp["objects"].as_u64(), Some(3));

    // The 3 imported users are now in the LIVE database.
    for id in ids {
        let obj = state.db().get("User", id).unwrap();
        assert!(matches!(obj.fields.get("score"), Some(Value::I64(_))));
    }
}
