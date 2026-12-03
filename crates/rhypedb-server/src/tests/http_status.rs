//! `POST /query` status codes: client-caused errors are 4xx, only server faults
//! are 5xx. One request per error class, end to end through `handle_query`.
//! (The classification table itself is unit-tested in `error_status_table`.)

use super::*;

/// Runs `query` over HTTP as an anonymous caller; returns the status and the
/// error message (empty on success).
async fn status_of(state: &Arc<AppState>, query: &str) -> (StatusCode, String) {
    let (status, Json(resp)) = handle_query(
        State(Arc::clone(state)),
        axum::http::HeaderMap::new(),
        Json(QueryRequest { query: query.into(), origin: None }),
    )
    .await;
    (status, resp.error.unwrap_or_default())
}

fn anon() -> rhypedb_authz::Principal {
    rhypedb_authz::Principal::anonymous()
}

#[tokio::test]
async fn malformed_queries_are_400() {
    let state = test_state_full(
        "type User { name: String  age: u32 }\ntype Post { title: String @fulltext }",
        None,
    );
    for (query, needle) in [
        // QueryError::Parse (caught before execution).
        ("User.filter(", "parse error"),
        // QueryError::UnknownFunction.
        ("User.frobnicate()", "frobnicate"),
        // EngineError::TypeNotFound.
        ("Nope", "Nope"),
        // EngineError::FieldNotFound.
        (r#"User.filter(.nope == "x")"#, "nope"),
        // QueryError::Type: a wrongly typed value.
        (r#"User.create({ name: "a", age: "old" })"#, "type error"),
        // EngineError::FulltextNotEnabled.
        (r#"User.matches(.name, "ann", k: 5)"#, "@fulltext"),
        // EngineError::FulltextQuery: a one-letter prefix.
        (r#"Post.matches(.title, "c*", k: 5)"#, "too short"),
    ] {
        let (status, error) = status_of(&state, query).await;
        assert_eq!(status, StatusCode::BAD_REQUEST, "{query}: {error}");
        assert!(error.contains(needle), "{query}: {error:?} should mention {needle:?}");
    }
}

/// The full-text prefix-expansion cap answers like the governor: the query is
/// valid but too expensive, so `400` and a message asking for a longer prefix.
#[tokio::test]
async fn prefix_expansion_cap_has_the_governors_status() {
    let state = test_state_full("type Post { title: String @fulltext }", None);
    for i in 0..=64 {
        execute_query(&state, &format!(r#"Post.create({{ title: "tx{i:03}" }})"#), &anon()).unwrap();
    }
    let (status, error) = status_of(&state, r#"Post.matches(.title, "tx*", k: 10)"#).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert!(error.contains("\"tx*\"") && error.contains("longer prefix"), "{error}");

    let governed = test_state_with_governor(Some(rhypedb_query::GovernorLimits {
        max_rows_scanned: 1,
        ..rhypedb_query::GovernorLimits::UNLIMITED
    }));
    for i in 0..3 {
        execute_query(&governed, &format!(r#"User.create({{ name: "u{i}", age: {i} }})"#), &anon()).unwrap();
    }
    let (status, error) = status_of(&governed, "User").await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{error}");
    assert!(error.contains("resource limit exceeded"), "{error}");
}

#[tokio::test]
async fn constraint_violations_are_409() {
    let state = test_state_full("type Account { email: String @unique }", None);
    let create = r#"Account.create({ email: "a@example.com" })"#;
    assert_eq!(status_of(&state, create).await.0, StatusCode::OK);
    let (status, error) = status_of(&state, create).await;
    assert_eq!(status, StatusCode::CONFLICT, "{error}");
    assert!(error.contains("unique"), "{error}");
}

#[tokio::test]
async fn a_rule_denial_is_403() {
    let signer = rhypedb_authz::jose::test_support::SigningKeypair::from_seed("p.1", [7u8; 32]);
    // Reads are open; writes are default-denied.
    let state = test_state_with_rules("match User { allow read: if true; }", &signer);
    let (status, error) = status_of(&state, r#"User.create({ name: "a", age: 1 })"#).await;
    assert_eq!(status, StatusCode::FORBIDDEN, "{error}");
    assert!(error.contains("permission denied"), "{error}");
}

/// A query that arrives while the server shuts down never runs: `503`, and the
/// message says why instead of blaming the query.
#[tokio::test]
async fn a_query_during_shutdown_is_503() {
    let state = test_state();
    state.query_slots.close();
    let (status, error) = status_of(&state, "User").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE, "{error}");
    assert_eq!(error, "server shutting down");
}

#[tokio::test]
async fn a_successful_query_is_still_200() {
    let state = test_state();
    let (status, error) = status_of(&state, r#"User.create({ name: "a", age: 1 })"#).await;
    assert_eq!(status, StatusCode::OK, "{error}");
}
