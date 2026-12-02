//! Migration start/detail HTTP round-trip tests.

use super::*;

/// HTTP round-trip: start a migration, then read its detail — exercises the
/// auth-passing path + the start/detail handlers + JSON shapes end-to-end.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn admin_start_and_detail_round_trip() {
    let base = spawn(Some("tok"), 20).await;
    let body = tokio::task::spawn_blocking(move || {
        // start
        let start: serde_json::Value = ureq::post(&format!("{base}/admin/migrations"))
            .header("Authorization", "Bearer tok")
            .send_json(serde_json::json!({
                "type": "User", "field": "score", "to": "f64",
                "converter": "widen_int_to_f64", "converter_version": 1, "chunk": 4
            }))
            .unwrap()
            .body_mut()
            .read_json()
            .unwrap();
        let id = start["migration_id"].as_u64().unwrap();
        // detail (poll until terminal-ish or a few tries)
        let mut last = serde_json::Value::Null;
        for _ in 0..50 {
            last = ureq::get(&format!("{base}/admin/migrations/{id}"))
                .header("Authorization", "Bearer tok")
                .call()
                .unwrap()
                .body_mut()
                .read_json()
                .unwrap();
            if last["status"] == "Completed" {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        last
    })
    .await
    .unwrap();
    assert_eq!(body["type"], "User");
    assert_eq!(body["field"], "score");
    assert_eq!(body["status"], "Completed");
    assert_eq!(body["total_objects"].as_u64().unwrap(), 20);
}
