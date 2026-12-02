//! Network write origins end to end: a client tags a statement with an origin
//! (`QueryWithOrigin` / `ExecuteWithOrigin`, or the HTTP `origin` member) and
//! every change event the statement's writes produce carries it to network
//! subscribers, links and unlinks included. A subscriber filtering that origin
//! out skips them while an unfiltered one sees them; untagged writes still
//! carry `None`.

use super::*;
use rhypedb_client::{AsyncSubscription, EdgeOp, Subscription};
use serde::Deserialize;

/// 2^53 + 1: survives the wire only as an integer / decimal string.
const ORIGIN: u64 = 9_007_199_254_740_993;

const SDL: &str = r#"type User {
  name: String @unique
  age: u32
}
type Tag {
  label: String
}
type Post {
  title: String
  author: User @on_delete(cascade)
  tags: [Tag]
}
"#;

#[derive(Debug, Deserialize)]
struct U {
    name: Option<String>,
}

/// The next change from `sub`, as `(kind, type, id, origin)`.
fn next_change(sub: &mut Subscription) -> (ChangeKind, String, u64, Option<u64>) {
    let c = next_notification(sub);
    (c.kind, c.type_name, c.id, c.origin)
}

/// The next change from `sub`, whole.
fn next_notification(sub: &mut Subscription) -> rhypedb_client::ChangeNotification {
    match sub.next_event().unwrap() {
        Notification::Change(c) => c,
        Notification::Lagged => panic!("unexpected lag"),
    }
}

async fn next_change_async(sub: &mut AsyncSubscription) -> (ChangeKind, String, u64, Option<u64>) {
    match sub.next_event().await.unwrap() {
        Notification::Change(c) => (c.kind, c.type_name, c.id, c.origin),
        Notification::Lagged => panic!("unexpected lag"),
    }
}

fn object_id(result: QueryResult) -> u64 {
    match result {
        QueryResult::Single(o) => o.id,
        other => panic!("expected one object, got {other:?}"),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn sync_client_tags_every_write_kind() {
    let (addr, accept_task) = start_server(build_state_for(SDL)).await;

    tokio::task::spawn_blocking(move || {
        let client = Client::connect(addr).unwrap();
        let mut all = client.subscribe(SubscriptionFilter::all()).unwrap();
        let mut others = client
            .subscribe(SubscriptionFilter::all().excluding_origin(ORIGIN))
            .unwrap();

        // Tagged create (typed helper), batch create, update, link, unlink, and a
        // delete that cascades to the post.
        let ada = client
            .create_with_origin(
                &Query::<U>::raw(r#"User.create({ name: "ada", age: 1 })"#),
                Some(ORIGIN),
            )
            .unwrap();
        assert_eq!(ada.data.name.as_deref(), Some("ada"));
        let tags = client
            .query_with_origin(r#"Tag.create_batch([{ label: "a" }, { label: "b" }])"#, Some(ORIGIN))
            .unwrap()
            .into_objects();
        assert_eq!(tags.len(), 2);
        let post = object_id(
            client
                .query_with_origin(
                    &format!(r#"Post.create({{ title: "p", author: {} }})"#, ada.id),
                    Some(ORIGIN),
                )
                .unwrap(),
        );
        let updated = client
            .fetch_with_origin(
                &Query::<U>::raw(r#"User.filter(.age == 1).update({ age: 2 })"#),
                Some(ORIGIN),
            )
            .unwrap();
        assert_eq!(updated.len(), 1, "the guarded update applied");
        let (t0, t1) = (tags[0].id, tags[1].id);
        client
            .execute_with_origin(&Query::<U>::raw(format!("Post.get({post}).link(Tag.get({t0}))")), Some(ORIGIN))
            .unwrap();
        client
            .execute_with_origin(&Query::<U>::raw(format!("Post.get({post}).link(Tag.get({t1}))")), Some(ORIGIN))
            .unwrap();
        client
            .execute_with_origin(&Query::<U>::raw(format!("Post.get({post}).unlink(Tag.get({t0}))")), Some(ORIGIN))
            .unwrap();
        let linked = client.query(&format!("Post.get({post}).tags")).unwrap().into_objects();
        assert_eq!(linked.iter().map(|o| o.id).collect::<Vec<_>>(), [t1], "link/unlink applied");
        client
            .execute_with_origin(&Query::<U>::raw(format!("User.get({}).delete()", ada.id)), Some(ORIGIN))
            .unwrap();

        // An untagged write after them all: the sentinel.
        let bob = object_id(client.query(r#"User.create({ name: "bob" })"#).unwrap());

        // The unfiltered subscriber sees every tagged event, then the sentinel.
        // Link and unlink each publish one edge event for the post (`Tag`
        // declares no inverse of `Post.tags`, so the tags get none).
        let mut tagged = Vec::new();
        let mut edges = Vec::new();
        for _ in 0..10 {
            let c = next_notification(&mut all);
            if let Some(e) = &c.edge {
                edges.push((c.id, e.op, e.field.clone(), e.peer_id));
            }
            tagged.push((c.kind, c.type_name, c.id, c.origin));
        }
        assert!(tagged.iter().all(|(_, _, _, o)| *o == Some(ORIGIN)), "{tagged:?}");
        let shape: Vec<(ChangeKind, &str)> =
            tagged.iter().map(|(k, t, _, _)| (*k, t.as_str())).collect();
        assert_eq!(
            &shape[..5],
            [
                (ChangeKind::Create, "User"),
                (ChangeKind::Create, "Tag"),
                (ChangeKind::Create, "Tag"),
                (ChangeKind::Create, "Post"),
                (ChangeKind::Update, "User"),
            ]
        );
        assert_eq!(&shape[5..8], [(ChangeKind::Update, "Post"); 3]);
        assert_eq!(
            edges,
            [
                (post, EdgeOp::Link, "tags".to_string(), t0),
                (post, EdgeOp::Link, "tags".to_string(), t1),
                (post, EdgeOp::Unlink, "tags".to_string(), t0),
            ]
        );
        let mut deleted: Vec<(ChangeKind, &str, u64)> =
            tagged[8..].iter().map(|(k, t, id, _)| (*k, t.as_str(), *id)).collect();
        deleted.sort_by_key(|d| d.1);
        assert_eq!(
            deleted,
            [(ChangeKind::Delete, "Post", post), (ChangeKind::Delete, "User", ada.id)],
            "the delete and its cascade"
        );
        assert_eq!(next_change(&mut all), (ChangeKind::Create, "User".into(), bob, None));

        // The origin-excluding subscriber skipped every tagged event: the first
        // thing it sees is the untagged sentinel.
        assert_eq!(next_change(&mut others), (ChangeKind::Create, "User".into(), bob, None));

        all.unsubscribe().unwrap();
        others.unsubscribe().unwrap();
    })
    .await
    .expect("client flow thread panicked");

    accept_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn prepared_statements_take_an_origin_per_execute() {
    let (addr, accept_task) = start_server(build_state_for(SDL)).await;

    tokio::task::spawn_blocking(move || {
        let client = Client::connect(addr).unwrap();
        let id = object_id(client.query(r#"User.create({ name: "ann", age: 0 })"#).unwrap());
        let mut all = client.subscribe(SubscriptionFilter::for_type("User")).unwrap();

        // One prepared statement, run tagged, untagged, and tagged differently.
        let stmt = client
            .prepare(&Query::<U>::raw(format!("User.get({id}).update({{ name: \"ann\" }})")))
            .unwrap();
        client.execute_prepared_with_origin(&stmt, Some(ORIGIN)).unwrap();
        client.execute_prepared(&stmt).unwrap();
        let row = client.create_prepared_with_origin(&stmt, Some(5)).unwrap();
        assert_eq!(row.id, id);
        let rows = client.fetch_prepared_with_origin(&stmt, None).unwrap();
        assert_eq!(rows.len(), 1);

        let origins: Vec<Option<u64>> = (0..4).map(|_| next_change(&mut all).3).collect();
        assert_eq!(origins, [Some(ORIGIN), None, Some(5), None]);
        all.unsubscribe().unwrap();
    })
    .await
    .expect("client flow thread panicked");

    accept_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn async_client_tags_writes() {
    let (addr, accept_task) = start_server(build_state_for(SDL)).await;
    let client = AsyncClient::connect(addr).await.unwrap();
    let mut all = client.subscribe(SubscriptionFilter::for_type("User")).await.unwrap();
    let mut others = client
        .subscribe(SubscriptionFilter::for_type("User").excluding_origin(ORIGIN))
        .await
        .unwrap();

    let ann = client
        .create_with_origin(&Query::<U>::raw(r#"User.create({ name: "ann", age: 1 })"#), Some(ORIGIN))
        .await
        .unwrap();
    let rows = client
        .fetch_with_origin(&Query::<U>::raw(r#"User.filter(.age == 1).update({ age: 2 })"#), Some(ORIGIN))
        .await
        .unwrap();
    assert_eq!(rows.len(), 1);
    let stmt = client
        .prepare(&Query::<U>::raw(format!("User.get({}).update({{ age: 3 }})", ann.id)))
        .await
        .unwrap();
    client.execute_prepared_with_origin(&stmt, Some(ORIGIN)).await.unwrap();
    let again = client.create_prepared_with_origin(&stmt, Some(ORIGIN)).await.unwrap();
    assert_eq!(again.id, ann.id);
    assert_eq!(client.fetch_prepared_with_origin(&stmt, Some(ORIGIN)).await.unwrap().len(), 1);
    client
        .execute_with_origin(&Query::<U>::raw(format!("User.get({}).delete()", ann.id)), Some(ORIGIN))
        .await
        .unwrap();
    let bob = object_id(
        client
            .query_with_origin(r#"User.create({ name: "bob" })"#, None)
            .await
            .unwrap(),
    );

    let expected = [
        ChangeKind::Create,
        ChangeKind::Update,
        ChangeKind::Update,
        ChangeKind::Update,
        ChangeKind::Update,
        ChangeKind::Delete,
    ];
    for kind in expected {
        let (k, _, id, origin) = next_change_async(&mut all).await;
        assert_eq!((k, id, origin), (kind, ann.id, Some(ORIGIN)));
    }
    assert_eq!(
        next_change_async(&mut all).await,
        (ChangeKind::Create, "User".into(), bob, None)
    );
    assert_eq!(
        next_change_async(&mut others).await,
        (ChangeKind::Create, "User".into(), bob, None),
        "the excluding subscriber skipped every tagged event"
    );

    accept_task.abort();
}

/// Raw frames: a malformed `QueryWithOrigin` is a decode `Error`, and a
/// subscription connection refuses both new kinds like the plain ones.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn raw_frames_are_validated_and_refused_on_subscription_connections() {
    let (addr, accept_task) = start_server(build_state_for(SDL)).await;
    let mut conn = tokio::net::TcpStream::connect(addr).await.unwrap();

    // Truncated: an origin but no query length.
    protocol::write_frame(&mut conn, 1, protocol::REQ_QUERY_WITH_ORIGIN, &ORIGIN.to_be_bytes())
        .await
        .unwrap();
    let reply = protocol::read_frame(&mut conn).await.unwrap();
    assert_eq!((reply.req_id, reply.kind), (1, protocol::RESP_ERROR));
    assert!(protocol::decode_error_payload(&reply.payload).unwrap().starts_with("decode:"));

    // A well-formed one runs.
    let payload = protocol::encode_query_with_origin_payload(ORIGIN, r#"User.create({ name: "x" })"#);
    protocol::write_frame(&mut conn, 2, protocol::REQ_QUERY_WITH_ORIGIN, &payload).await.unwrap();
    let reply = protocol::read_frame(&mut conn).await.unwrap();
    assert_eq!((reply.req_id, reply.kind), (2, protocol::RESP_SINGLE));

    // Turn the connection into a subscription connection: both kinds are refused.
    let filter = protocol::encode_subscribe_filter(&SubscriptionFilter::all());
    protocol::write_frame(&mut conn, 3, protocol::REQ_SUBSCRIBE, &filter).await.unwrap();
    let reply = protocol::read_frame(&mut conn).await.unwrap();
    assert_eq!((reply.req_id, reply.kind), (3, protocol::RESP_SUBSCRIBED));
    let exec = protocol::encode_execute_with_origin_payload(ORIGIN, 1);
    for (req_id, kind, payload) in [
        (4, protocol::REQ_QUERY_WITH_ORIGIN, payload.as_slice()),
        (5, protocol::REQ_EXECUTE_WITH_ORIGIN, exec.as_slice()),
    ] {
        protocol::write_frame(&mut conn, req_id, kind, payload).await.unwrap();
        let reply = protocol::read_frame(&mut conn).await.unwrap();
        assert_eq!((reply.req_id, reply.kind), (req_id, protocol::RESP_ERROR));
        let msg = protocol::decode_error_payload(&reply.payload).unwrap();
        assert!(msg.contains("active subscriptions"), "{msg}");
    }

    accept_task.abort();
}

/// `POST /query` with `origin` as a decimal string tags the writes; a bad
/// origin is a 400 that runs nothing.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn http_query_accepts_a_decimal_string_origin() {
    let state = build_state_for(SDL);
    let (_sub, events) = state.db().subscriptions().subscribe(SubscriptionFilter::all());
    let app = axum::Router::new()
        .route("/query", axum::routing::post(handle_query))
        .with_state(Arc::clone(&state));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let post = move |body: serde_json::Value| {
        let mut resp = ureq::post(&format!("http://{addr}/query"))
            .config()
            .http_status_as_error(false)
            .build()
            .send_json(&body)
            .unwrap();
        let status = resp.status().as_u16();
        let text = resp.body_mut().read_to_string().unwrap();
        (status, serde_json::from_str::<serde_json::Value>(&text).unwrap())
    };
    let next_origin = || {
        events
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("a change event")
            .origin
    };

    let responses = tokio::task::spawn_blocking(move || {
        vec![
            post(serde_json::json!({ "query": r#"User.create({ name: "a" })"#, "origin": ORIGIN.to_string() })),
            post(serde_json::json!({ "query": r#"User.create({ name: "b" })"# })),
            post(serde_json::json!({ "query": r#"User.create({ name: "c" })"#, "origin": null })),
            post(serde_json::json!({ "query": r#"User.create({ name: "d" })"#, "origin": 7 })),
            post(serde_json::json!({ "query": r#"User.create({ name: "e" })"#, "origin": "-7" })),
        ]
    })
    .await
    .unwrap();

    for (status, body) in &responses[..3] {
        assert_eq!(*status, 200, "{body}");
    }
    for (status, body) in &responses[3..] {
        assert_eq!(*status, 400, "{body}");
        assert!(body["error"].as_str().unwrap().contains("decimal string"), "{body}");
    }
    assert_eq!(next_origin(), Some(ORIGIN));
    assert_eq!(next_origin(), None);
    assert_eq!(next_origin(), None);
    assert!(
        events.recv_timeout(std::time::Duration::from_millis(300)).is_err(),
        "a refused origin runs nothing"
    );

    server.abort();
}
