//! Schema hot-reload tests (auto-reload after cutover, manual reload).

use super::*;

/// The headline feature: after an online migration completes, the live server
/// handle hot-reloads to the post-cutover schema WITHOUT a restart. Drives a
/// real i64→f64 migration over the admin HTTP API, then asserts the in-memory
/// schema kind flipped on its own.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn hotreload_auto_swaps_handle_after_migration_completes() {
    let (base, state) = spawn_app(Some("tok"), 12).await;
    assert_eq!(
        field_kind(&state, "User", "score"),
        FieldType::Scalar(ScalarType::I64),
        "live handle starts at the source kind"
    );

    let b2 = base.clone();
    tokio::task::spawn_blocking(move || {
        let start: serde_json::Value = ureq::post(&format!("{b2}/admin/migrations"))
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
        for _ in 0..100 {
            let last: serde_json::Value = ureq::get(&format!("{b2}/admin/migrations/{id}"))
                .header("Authorization", "Bearer tok")
                .call()
                .unwrap()
                .body_mut()
                .read_json()
                .unwrap();
            if last["status"] == "Completed" {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        panic!("migration did not complete");
    })
    .await
    .unwrap();

    // The completion watcher hot-reloads the live handle to f64. It fires
    // asynchronously after the Completed event, so poll for it.
    let mut reloaded = false;
    for _ in 0..150 {
        if field_kind(&state, "User", "score") == FieldType::Scalar(ScalarType::F64) {
            reloaded = true;
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    assert!(reloaded, "live handle should hot-reload to f64 with no restart");
    assert!(
        state.pending_reload_schemas.lock().unwrap().is_empty(),
        "the per-plan target schema is consumed once the reload lands"
    );
}

/// Regression for the subscribe-after-complete race: with an EMPTY table the
/// migration settles almost instantly — likely BEFORE the watcher subscribes.
/// The subscribe-then-recheck path must still hot-reload the live handle (a
/// pure event-driven watcher would silently miss it and leave the handle
/// stale forever).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn hotreload_auto_fires_when_migration_completes_before_subscribe() {
    let (base, state) = spawn_app(Some("tok"), 0).await; // empty table
    assert_eq!(
        field_kind(&state, "User", "score"),
        FieldType::Scalar(ScalarType::I64)
    );

    let b2 = base.clone();
    tokio::task::spawn_blocking(move || {
        let start: serde_json::Value = ureq::post(&format!("{b2}/admin/migrations"))
            .header("Authorization", "Bearer tok")
            .send_json(serde_json::json!({
                "type": "User", "field": "score", "to": "f64",
                "converter": "widen_int_to_f64", "converter_version": 1
            }))
            .unwrap()
            .body_mut()
            .read_json()
            .unwrap();
        let id = start["migration_id"].as_u64().unwrap();
        for _ in 0..100 {
            let last: serde_json::Value = ureq::get(&format!("{b2}/admin/migrations/{id}"))
                .header("Authorization", "Bearer tok")
                .call()
                .unwrap()
                .body_mut()
                .read_json()
                .unwrap();
            if last["status"] == "Completed" {
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        panic!("migration did not complete");
    })
    .await
    .unwrap();

    let mut reloaded = false;
    for _ in 0..150 {
        if field_kind(&state, "User", "score") == FieldType::Scalar(ScalarType::F64) {
            reloaded = true;
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    assert!(
        reloaded,
        "empty-table migration must still hot-reload via subscribe-then-recheck"
    );
}

/// `POST /admin/reload` with an unparseable SDL → 400, and the server keeps
/// serving on the untouched handle (no brick). A subsequent valid reload to
/// the same schema succeeds.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn reload_rejects_bad_sdl_and_stays_live() {
    let (base, state) = spawn_app(Some("tok"), 3).await;

    let b2 = base.clone();
    let code = tokio::task::spawn_blocking(move || {
        ureq::post(&format!("{b2}/admin/reload"))
            .header("Authorization", "Bearer tok")
            .send("type User { this is not valid")
            .err()
            .and_then(|e| match e {
                ureq::Error::StatusCode(c) => Some(c),
                _ => None,
            })
    })
    .await
    .unwrap();
    assert_eq!(code, Some(400));
    // Untouched + live.
    assert_eq!(
        field_kind(&state, "User", "score"),
        FieldType::Scalar(ScalarType::I64)
    );

    let b3 = base.clone();
    let ok = tokio::task::spawn_blocking(move || {
        ureq::post(&format!("{b3}/admin/reload"))
            .header("Authorization", "Bearer tok")
            .send("type User { score: i64 }")
            .is_ok()
    })
    .await
    .unwrap();
    assert!(ok, "a valid reload with no migration in flight succeeds");
}

/// `POST /admin/reload` is refused with 409 while a migration is in flight —
/// reloading then would silently disarm the double-write hook (data loss). A
/// converter that blocks on the first row holds the plan provably armed.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn reload_returns_409_while_migration_in_flight() {
    use rhypedb_engine::object::Value as EngineValue;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc;

    let (base, state) = spawn_app(Some("tok"), 3).await;
    let (entered_tx, entered_rx) = mpsc::channel::<()>();
    let (release_tx, release_rx) = mpsc::channel::<()>();
    let entered_tx = std::sync::Mutex::new(entered_tx);
    let release_rx = std::sync::Mutex::new(release_rx);
    let blocked = AtomicBool::new(false);
    state.db().register_converter("blocker", 1, move |_oid, v| {
        if !blocked.swap(true, Ordering::SeqCst) {
            entered_tx.lock().unwrap().send(()).unwrap();
            release_rx.lock().unwrap().recv().unwrap();
        }
        match v {
            EngineValue::I64(i) => Ok(EngineValue::F64(*i as f64)),
            _ => unreachable!(),
        }
    });

    let b2 = base.clone();
    tokio::task::spawn_blocking(move || {
        ureq::post(&format!("{b2}/admin/migrations"))
            .header("Authorization", "Bearer tok")
            .send_json(serde_json::json!({
                "type": "User", "field": "score", "to": "f64",
                "converter": "blocker", "converter_version": 1, "chunk": 1, "parallel": 1
            }))
            .unwrap()
            .body_mut()
            .read_json::<serde_json::Value>()
            .unwrap();
    })
    .await
    .unwrap();
    // Wait until a worker is inside the converter → the plan is armed.
    tokio::task::spawn_blocking(move || entered_rx.recv().unwrap())
        .await
        .unwrap();

    let b3 = base.clone();
    let code = tokio::task::spawn_blocking(move || {
        ureq::post(&format!("{b3}/admin/reload"))
            .header("Authorization", "Bearer tok")
            .send("type User { score: f64 }")
            .err()
            .and_then(|e| match e {
                ureq::Error::StatusCode(c) => Some(c),
                _ => None,
            })
    })
    .await
    .unwrap();
    assert_eq!(code, Some(409), "reload must be refused mid-migration");

    // Unblock so the migration (and its background driver) can finish.
    release_tx.send(()).unwrap();
}
