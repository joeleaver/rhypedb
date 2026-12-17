//! The open HTTP data plane: `/query` (including rules and the governor), `/status`.

use super::*;

#[test]
fn bearer_from_headers_parses_only_valid_bearer() {
    use axum::http::{header::AUTHORIZATION, HeaderMap, HeaderValue};
    let mut h = HeaderMap::new();
    assert_eq!(bearer_from_headers(&h), None, "no header → None");
    h.insert(AUTHORIZATION, HeaderValue::from_static("Bearer abc.def.ghi"));
    assert_eq!(bearer_from_headers(&h).as_deref(), Some("abc.def.ghi"));
    // RFC 6750: the scheme is case-insensitive.
    h.insert(AUTHORIZATION, HeaderValue::from_static("bearer abc.def.ghi"));
    assert_eq!(bearer_from_headers(&h).as_deref(), Some("abc.def.ghi"), "lowercase scheme accepted");
    h.insert(AUTHORIZATION, HeaderValue::from_static("BEARER tok"));
    assert_eq!(bearer_from_headers(&h).as_deref(), Some("tok"));
    h.insert(AUTHORIZATION, HeaderValue::from_static("Basic zzz"));
    assert_eq!(bearer_from_headers(&h), None, "non-Bearer scheme → None");
    h.insert(AUTHORIZATION, HeaderValue::from_static("Bearer   "));
    assert_eq!(bearer_from_headers(&h), None, "empty token → None");
}

#[tokio::test]
async fn http_query_enforces_rules_via_authorization_header() {
    // Read requires an authenticated principal. Seed rows directly through the engine (bypassing
    // query authz), then prove the HTTP path filters by the header-derived principal.
    let signer = rhypedb_authz::jose::test_support::SigningKeypair::from_seed("p.1", [5u8; 32]);
    let state = test_state_with_rules("match User { allow read: if request.auth != null; }", &signer);
    {
        let db = state.db();
        for name in ["a", "b"] {
            let mut f = rhypedb_engine::object::FieldMap::new();
            f.insert("name".into(), rhypedb_engine::object::Value::String(name.into()));
            f.insert("age".into(), rhypedb_engine::object::Value::U32(1));
            db.create("User", f).unwrap();
        }
    }
    let ask = |st: Arc<AppState>, hdrs: axum::http::HeaderMap| async move {
        let (_status, axum::Json(body)) =
            handle_query(State(st), hdrs, Json(QueryRequest::text("User"))).await;
        body.objects.map(|o| o.len()).unwrap_or(0)
    };
    // Anonymous → the read rule denies → every row filtered out.
    assert_eq!(ask(state.clone(), axum::http::HeaderMap::new()).await, 0, "anon sees nothing");
    // Valid Bearer token → authenticated principal → rows returned.
    let mut h = axum::http::HeaderMap::new();
    h.insert(
        axum::http::header::AUTHORIZATION,
        format!("Bearer {}", mint(&signer, "u1")).parse().unwrap(),
    );
    assert_eq!(ask(state.clone(), h).await, 2, "authenticated sees rows");
    // A garbage token → anonymous → nothing (fail-closed, never fail-open).
    let mut bad = axum::http::HeaderMap::new();
    bad.insert(axum::http::header::AUTHORIZATION, "Bearer not.a.jwt".parse().unwrap());
    assert_eq!(ask(state, bad).await, 0, "invalid token → anonymous → denied");
}

#[test]
fn governor_wired_into_query_path() {
    // The server threads `state.query_governor` into every query's ExecContext
    // (both the HTTP and binary paths go through `execute_parsed`). Arm a tight
    // governor and prove a real query fails closed through that path.
    let limits = rhypedb_query::GovernorLimits {
        max_rows_scanned: 3,
        ..rhypedb_query::GovernorLimits::UNLIMITED
    };
    let state = test_state_with_governor(Some(limits));
    for i in 0..5 {
        execute_query(&state, &format!(r#"User.create({{ name: "u{i}", age: {i} }})"#), &rhypedb_authz::Principal::anonymous())
            .expect("create");
    }
    // A type of 5 rows exceeds the 3-row budget -> fail closed through the
    // server's execute path (the count-gate refuses it, no silent truncation).
    let err = execute_query(&state, "User", &rhypedb_authz::Principal::anonymous()).unwrap_err();
    assert!(err.contains("resource limit exceeded"), "got: {err}");
    // And with the governor OFF, the same listing succeeds unbounded.
    let open = test_state_with_governor(None);
    for i in 0..5 {
        execute_query(&open, &format!(r#"User.create({{ name: "u{i}", age: {i} }})"#), &rhypedb_authz::Principal::anonymous())
            .expect("create");
    }
    assert!(execute_query(&open, "User", &rhypedb_authz::Principal::anonymous()).is_ok());
}

/// A ranked query (`.matches`) reaches the HTTP path as `"score"` on each
/// object (absent on plain queries) and the TCP path as a `RESP_SCORED`
/// frame, rows in rank order on both.
#[tokio::test]
async fn ranked_query_renders_score_on_json_and_scored_frame_on_tcp() {
    let state = test_state_full("type Post { title: String @fulltext }", None);
    let anon = rhypedb_authz::Principal::anonymous();
    execute_query(&state, r#"Post.create({ title: "invoice invoice run" })"#, &anon).unwrap();
    execute_query(&state, r#"Post.create({ title: "one invoice" })"#, &anon).unwrap();
    execute_query(&state, r#"Post.create({ title: "unrelated" })"#, &anon).unwrap();

    // HTTP/JSON.
    let (status, Json(resp)) = handle_query(
        State(Arc::clone(&state)),
        axum::http::HeaderMap::new(),
        Json(QueryRequest::text(r#"Post.matches(.title, "invoice", k: 5)"#)),
    )
    .await;
    assert_eq!(status, StatusCode::OK, "{:?}", resp.error);
    let objs = resp.objects.as_ref().unwrap();
    assert_eq!(objs.len(), 2);
    assert_eq!(objs[0].id, 1);
    assert_eq!(objs[1].id, 2);
    let (s0, s1) = (objs[0].score.unwrap(), objs[1].score.unwrap());
    assert!(s0 > s1 && s1 > 0.0, "{s0} {s1}");
    let text = serde_json::to_string(&resp).unwrap();
    assert!(text.contains("\"score\":"), "{text}");
    // A plain query has no score member at all.
    let (_, Json(plain)) = handle_query(
        State(Arc::clone(&state)),
        axum::http::HeaderMap::new(),
        Json(QueryRequest::text("Post")),
    )
    .await;
    assert!(plain.objects.as_ref().unwrap().iter().all(|o| o.score.is_none()));
    assert!(!serde_json::to_string(&plain).unwrap().contains("score"));

    // Binary TCP.
    let (mut client, server) = duplex(4096);
    let st = Arc::clone(&state);
    let handler = tokio::spawn(async move {
        let (_shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
        let (read, write) = tokio::io::split(server);
        let mut reader = tokio::io::BufReader::new(read);
        let mut writer = tokio::io::BufWriter::new(write);
        handle_connection_stream(&mut reader, &mut writer, st, shutdown_rx).await;
    });
    let payload = protocol::encode_query_payload(r#"Post.matches(.title, "invoice", k: 5)"#);
    protocol::write_frame(&mut client, 7, protocol::REQ_QUERY, &payload).await.unwrap();
    let resp = protocol::read_frame(&mut client).await.unwrap();
    assert_eq!(resp.req_id, 7);
    assert_eq!(resp.kind, protocol::RESP_SCORED);
    let rows = protocol::decode_scored_payload(&resp.payload).unwrap();
    assert_eq!(rows.iter().map(|(o, _)| o.id).collect::<Vec<_>>(), vec![1, 2]);
    assert_eq!(rows[0].1, s0);
    assert_eq!(rows[1].1, s1);
    assert_eq!(
        rows[0].0.fields.get("title"),
        Some(&Value::String("invoice invoice run".into()))
    );
    drop(client);
    let _ = handler.await;
}

/// `/status` reports each @fulltext field's build state; a fresh (empty)
/// type is `built` at open and stays searchable.
#[tokio::test]
async fn status_reports_fulltext_index_state() {
    let state = test_state_full("type Post { title: String @fulltext  body: String @fulltext(positions: false) }", None);
    let anon = rhypedb_authz::Principal::anonymous();
    execute_query(&state, r#"Post.create({ title: "invoice", body: "x" })"#, &anon).unwrap();
    let app = Router::new()
        .route("/status", get(handle_status))
        .with_state(state.clone());
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let text = tokio::task::spawn_blocking(move || {
        ureq::get(&format!("http://{addr}/status"))
            .call()
            .unwrap()
            .body_mut()
            .read_to_string()
            .unwrap()
    })
    .await
    .unwrap();
    let body: serde_json::Value = serde_json::from_str(&text).unwrap();
    let ft = &body["fulltext"];
    assert_eq!(ft["building"].as_u64().unwrap(), 0, "{body}");
    assert_eq!(ft["failed"].as_u64().unwrap(), 0, "{body}");
    let indexes = ft["indexes"].as_array().unwrap();
    assert_eq!(indexes.len(), 2);
    assert_eq!(indexes[0]["name"], "Post.body");
    assert_eq!(indexes[0]["state"], "built");
    assert_eq!(indexes[0]["documents"].as_u64().unwrap(), 1);
    assert_eq!(indexes[1]["name"], "Post.title");
    assert_eq!(indexes[1]["generation"].as_u64().unwrap(), 0);
}


#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn status_reports_metering_counters() {
    let state = test_state();
    // Seed data + run queries; each execute_query goes through the metered
    // `execute_parsed` choke point.
    for i in 0..3 {
        execute_query(&state, &format!(r#"User.create({{ name: "u{i}", age: {i} }})"#), &rhypedb_authz::Principal::anonymous())
            .expect("create");
    }
    execute_query(&state, "User", &rhypedb_authz::Principal::anonymous()).expect("read"); // 4th query
    let app = Router::new()
        .route("/status", get(handle_status))
        .with_state(state.clone());
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let text = tokio::task::spawn_blocking(move || {
        ureq::get(&format!("http://{addr}/status"))
            .call()
            .unwrap()
            .body_mut()
            .read_to_string()
            .unwrap()
    })
    .await
    .unwrap();
    let body: serde_json::Value = serde_json::from_str(&text).unwrap();
    assert_eq!(body["objects"].as_u64().unwrap(), 3, "3 users created: {body}");
    assert_eq!(body["edges"].as_u64().unwrap(), 0, "schema has no relations");
    assert_eq!(body["vectors"].as_u64().unwrap(), 0, "no @vectorize fields");
    assert!(body.get("fulltext").is_none(), "no @fulltext fields → block omitted: {body}");
    assert!(
        body["queries"].as_u64().unwrap() >= 4,
        "3 creates + 1 read = 4 queries: {body}"
    );
    // Nothing is in flight: open-time + per-query txns all released, so no
    // snapshot pins compaction GC (the prod disk-fill regression).
    assert_eq!(body["active_snapshots"].as_u64(), Some(0), "{body}");
    assert_eq!(body["active_snapshot_holds"].as_u64(), Some(0), "{body}");
    assert_eq!(body["oldest_snapshot_lag"].as_u64(), Some(0), "{body}");
    // rss_bytes is present on Linux (dev + CI); if present it must be positive.
    // Tolerate absence so the test isn't tied to a readable /proc.
    if let Some(rss) = body.get("rss_bytes").and_then(|v| v.as_u64()) {
        assert!(rss > 0, "rss_bytes should be positive: {body}");
    }
}

/// An ordered page reaches HTTP as `objects` plus `next_cursor` (absent on
/// the last page) and TCP as a `RESP_PAGE` frame carrying the same cursor.
#[tokio::test]
async fn ordered_page_carries_next_cursor_on_json_and_page_frame_on_tcp() {
    let state = test_state_full("type Msg @index(place, at desc) { place: String at: i64 }", None);
    let anon = rhypedb_authz::Principal::anonymous();
    for at in 0..5 {
        execute_query(&state, &format!(r#"Msg.create({{ place: "p", at: {at} }})"#), &anon).unwrap();
    }
    let ask = |query: String| {
        let st = Arc::clone(&state);
        async move {
            handle_query(State(st), axum::http::HeaderMap::new(), Json(QueryRequest::text(query)))
                .await
        }
    };
    let base = r#"Msg.filter(.place == "p").order_by(.at, desc)"#;

    // HTTP/JSON.
    let (status, Json(first)) = ask(format!("{base}.limit(2)")).await;
    assert_eq!(status, StatusCode::OK, "{:?}", first.error);
    let ids: Vec<u64> = first.objects.as_ref().unwrap().iter().map(|o| o.id).collect();
    assert_eq!(ids, vec![5, 4]);
    let cursor = first.next_cursor.clone().expect("more rows follow");
    let (_, Json(rest)) = ask(format!("{base}.after(\"{cursor}\")")).await;
    let ids: Vec<u64> = rest.objects.as_ref().unwrap().iter().map(|o| o.id).collect();
    assert_eq!(ids, vec![3, 2, 1]);
    assert!(rest.next_cursor.is_none());
    assert!(!serde_json::to_string(&rest).unwrap().contains("next_cursor"));
    // A bad cursor is the caller's error.
    let (status, Json(bad)) = ask(format!("{base}.after(\"nope\")")).await;
    assert_eq!(status, StatusCode::BAD_REQUEST, "{:?}", bad.error);

    // Binary TCP.
    let (mut client, server) = duplex(4096);
    let st = Arc::clone(&state);
    let handler = tokio::spawn(async move {
        let (_shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
        let (read, write) = tokio::io::split(server);
        let mut reader = tokio::io::BufReader::new(read);
        let mut writer = tokio::io::BufWriter::new(write);
        handle_connection_stream(&mut reader, &mut writer, st, shutdown_rx).await;
    });
    let payload = protocol::encode_query_payload(&format!("{base}.limit(2)"));
    protocol::write_frame(&mut client, 9, protocol::REQ_QUERY, &payload).await.unwrap();
    let resp = protocol::read_frame(&mut client).await.unwrap();
    assert_eq!((resp.req_id, resp.kind), (9, protocol::RESP_PAGE));
    let (objects, next) = protocol::decode_page_payload(&resp.payload).unwrap();
    assert_eq!(objects.iter().map(|o| o.id).collect::<Vec<_>>(), vec![5, 4]);
    assert_eq!(next.as_deref(), Some(cursor.as_str()));
    drop(client);
    let _ = handler.await;
}

/// A count that can't be taken is `null`, with the reason, never 0.
#[tokio::test]
async fn status_reports_a_damaged_file() {
    const SDL: &str = "type User { name: String }";
    let state = test_state_full(SDL, None);
    let Json(healthy) = handle_status(State(Arc::clone(&state))).await;
    assert_eq!(healthy["objects"], 0);
    assert!(healthy.get("storage_error").is_none(), "{healthy}");

    let dir = tempfile::tempdir().unwrap();
    let open = || Database::open(parse_schema(SDL).unwrap(), dir.path()).unwrap();
    let db = open();
    let ids: Vec<u64> = (0..60)
        .map(|_| {
            let name = ("name".to_string(), Value::String("ann".into()));
            db.create("User", std::iter::once(name).collect()).unwrap().id
        })
        .collect();
    db.storage().flush().unwrap();
    let row = rhypedb_storage::key::KeyBuilder::object(db.type_ids()["User"], ids[30]);
    drop(db);
    rhypedb_engine::test_support::damage_row(dir.path(), &row);

    let state = test_state_full(SDL, None);
    state.db.store(open());
    // The error reaches clients without a token, and the data directory's
    // path can say whose data it is: it names the file alone.
    let names_the_file_alone = |error: &str| {
        let dir = dir.path().to_str().unwrap();
        assert!(error.contains("corrupt"), "{error}");
        assert!(error.contains(".sst, block "), "{error}");
        assert!(!error.contains(dir) && !error.contains("sst/") && !error.contains("sst\\"), "{error}");
    };
    // The second answer comes from the cache.
    for _ in 0..2 {
        let Json(status) = handle_status(State(Arc::clone(&state))).await;
        assert!(status["objects"].is_null() && status["edges"].is_null(), "{status}");
        names_the_file_alone(status["storage_error"].as_str().unwrap());
    }
    let (code, Json(resp)) =
        handle_query(State(Arc::clone(&state)), axum::http::HeaderMap::new(), Json(QueryRequest::text("User"))).await;
    assert_ne!(code, StatusCode::OK);
    names_the_file_alone(resp.error.as_deref().unwrap());
}

/// When the vectorizer's counts can't be read, they are `null`, and the
/// models' load state, which needs no storage, is still given.
#[test]
fn status_keeps_the_model_state_when_vector_counts_fail() {
    use rhypedb_engine::vectorizer::{IndexStat, IndexingStatus, Vectorizer};
    const SDL: &str = r#"type Doc { body: String  embedding: Vector<4> @vectorize(source: "body", model: "mock") }"#;
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(SDL).unwrap();
    let db = Database::open(schema.clone(), dir.path()).unwrap();
    let vectorizer =
        Vectorizer::new(Arc::clone(db.storage()), schema, db.type_ids().clone(), db.field_ids().clone()).unwrap();

    let healthy = IndexingStatus {
        pending: 2,
        index_stats: vec![IndexStat { name: "Doc.embedding".into(), vectors: 5 }],
        model_error: None,
        model_loaded: false,
        reranker_error: None,
        reranker_loaded: false,
        awaiting_reopen: 0,
    };
    let (vectors, block, error) = crate::http::vectorizer_status(&vectorizer, Ok(healthy));
    assert_eq!(vectors, 5);
    assert_eq!(block["pending"], 2);
    assert_eq!(block["indexes"][0]["vectors"], 5);
    assert!(error.is_none());

    let damaged = rhypedb_engine::EngineError::Storage(rhypedb_storage::Error::SstCorrupted("00000001.sst, block 2: x".into()));
    let (vectors, block, error) = crate::http::vectorizer_status(&vectorizer, Err(damaged));
    assert!(vectors.is_null() && block["pending"].is_null() && block["indexes"].is_null(), "{block}");
    assert_eq!(block["model_loaded"], false, "{block}");
    assert!(block["model_error"].is_null() && block["reranker_error"].is_null(), "{block}");
    assert_eq!(block["reranker_loaded"], false, "{block}");
    assert!(error.unwrap().contains("00000001.sst"));
}
