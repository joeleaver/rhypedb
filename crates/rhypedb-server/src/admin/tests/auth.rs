//! Token-gate tests for the admin router and `/admin/compact`.

use super::*;

/// AC `admin_endpoints_return_403_when_token_unset`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn admin_endpoints_return_403_when_token_unset() {
    let base = spawn(None, 0).await;
    let code = tokio::task::spawn_blocking(move || {
        ureq::get(&format!("{base}/admin/migrations"))
            .call()
            .err()
            .and_then(|e| match e {
                ureq::Error::StatusCode(c) => Some(c),
                _ => None,
            })
    })
    .await
    .unwrap();
    assert_eq!(code, Some(403));
}

/// AC `admin_endpoints_return_401_on_token_mismatch`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn admin_endpoints_return_401_on_token_mismatch() {
    let base = spawn(Some("s3cret"), 0).await;
    let code = tokio::task::spawn_blocking(move || {
        ureq::get(&format!("{base}/admin/migrations"))
            .header("Authorization", "Bearer wrong")
            .call()
            .err()
            .and_then(|e| match e {
                ureq::Error::StatusCode(c) => Some(c),
                _ => None,
            })
    })
    .await
    .unwrap();
    assert_eq!(code, Some(401));
}

/// Auth also gates the POST routes (not just GET): unset token → 403, wrong
/// token → 401 on POST /admin/migrations/:id/cancel.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn admin_post_routes_are_auth_gated() {
    let base_403 = spawn(None, 0).await;
    let code = tokio::task::spawn_blocking(move || {
        ureq::post(&format!("{base_403}/admin/migrations/1/cancel"))
            .send_empty()
            .err()
            .and_then(|e| match e {
                ureq::Error::StatusCode(c) => Some(c),
                _ => None,
            })
    })
    .await
    .unwrap();
    assert_eq!(code, Some(403), "POST with no server token must be 403");

    let base_401 = spawn(Some("s3cret"), 0).await;
    let code = tokio::task::spawn_blocking(move || {
        ureq::post(&format!("{base_401}/admin/migrations/1/cancel"))
            .header("Authorization", "Bearer wrong")
            .send_empty()
            .err()
            .and_then(|e| match e {
                ureq::Error::StatusCode(c) => Some(c),
                _ => None,
            })
    })
    .await
    .unwrap();
    assert_eq!(code, Some(401), "POST with wrong token must be 401");
}

/// `/admin/compact` is operational (mutating + expensive: force-flush +
/// full compaction) and must be gated like the migration routes — it was
/// previously mounted on the OPEN router, so anyone could trigger a
/// compaction unauthenticated. Unset token → 403, wrong token → 401, correct
/// token → 200 with the handler actually running.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn admin_compact_is_auth_gated() {
    // No server token → admin disabled → 403.
    let base_403 = spawn(None, 0).await;
    let code = tokio::task::spawn_blocking(move || {
        ureq::post(&format!("{base_403}/admin/compact"))
            .send_empty()
            .err()
            .and_then(|e| match e {
                ureq::Error::StatusCode(c) => Some(c),
                _ => None,
            })
    })
    .await
    .unwrap();
    assert_eq!(code, Some(403), "compact with no server token must be 403");

    // Wrong token → 401.
    let base_401 = spawn(Some("s3cret"), 0).await;
    let code = tokio::task::spawn_blocking(move || {
        ureq::post(&format!("{base_401}/admin/compact"))
            .header("Authorization", "Bearer wrong")
            .send_empty()
            .err()
            .and_then(|e| match e {
                ureq::Error::StatusCode(c) => Some(c),
                _ => None,
            })
    })
    .await
    .unwrap();
    assert_eq!(code, Some(401), "compact with wrong token must be 401");

    // Correct token → 200, and the handler runs end-to-end (flush + compact)
    // — proves moving the route into admin_router didn't break it.
    let base_ok = spawn(Some("tok"), 4).await;
    let body = tokio::task::spawn_blocking(move || {
        ureq::post(&format!("{base_ok}/admin/compact"))
            .header("Authorization", "Bearer tok")
            .send_empty()
            .unwrap()
            .body_mut()
            .read_json::<serde_json::Value>()
            .unwrap()
    })
    .await
    .unwrap();
    assert_eq!(body["flush_ok"], true, "compact must run with a valid token");
    assert_eq!(body["compact_ok"], true);
}
