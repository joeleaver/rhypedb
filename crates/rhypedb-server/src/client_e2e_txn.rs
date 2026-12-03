//! Write transactions over the network (GH #87), end to end against a real
//! in-process server: the `Transaction` frame through the sync and async
//! clients and raw, a `transaction { ... }` block sent as a query, and
//! `POST /query` with `{"transaction": [...]}`. Each pins what a remote
//! caller relies on: placeholders resolve, a failing operation applies
//! nothing, a rules denial is `PermissionDenied`, limits are enforced, and the
//! commit publishes one coalesced event per object at the commit's version.

use std::time::Duration;

use super::*;
use rhypedb_client::{Error, Transaction, TxnOpResult};
use serde_json::json;

const SDL: &str = r#"type Label {
  name: String @unique
  messages: [Message] @inverse(Message.labels)
}
type Message {
  subject: String
  step: u64
  labels: [Label]
}
type MessageContent {
  body: String
  message: Message @on_delete(cascade)
}
"#;

fn count(client: &Client, ty: &str) -> usize {
    client.query(ty).unwrap().into_objects().len()
}

/// A message, its content (pointing at it), a new label linked to it, and an
/// update of the message, all through placeholders.
fn message_write(tx: &mut Transaction, subject: &str, label: &str) -> rhypedb_client::Placeholder {
    let m = tx.create("Message", json!({ "subject": subject, "step": 1 })).unwrap().placeholder();
    tx.create("MessageContent", json!({ "body": "b" })).unwrap().set_ref("message", &m);
    let l = tx.create("Label", json!({ "name": label })).unwrap().placeholder();
    tx.link("Message", &m, "Label", &l);
    tx.update("Message", &m, json!({ "step": 2 })).unwrap().only_if(".step == 1");
    m
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn sync_client_commits_atomically_and_resolves_placeholders() {
    let state = build_state_for(SDL);
    let (addr, accept_task) = start_server(Arc::clone(&state)).await;
    tokio::task::spawn_blocking(move || {
        let client = Client::connect(addr).unwrap();
        let mut tx = Transaction::new();
        let m = message_write(&mut tx, "hi", "inbox");
        let done = client.transaction(&tx).unwrap();
        let id = done.created_id(&m).unwrap();
        assert!(matches!(done.results[3], TxnOpResult::Linked));
        let message = done.created(&m).unwrap();
        assert_eq!(message.fields.get("subject"), Some(&Value::String("hi".into())));
        assert!(done.version <= client.head_version().unwrap());
        let TxnOpResult::Updated { id: updated, object: Some(after) } = &done.results[4] else {
            panic!("{:?}", done.results[4]);
        };
        assert_eq!((*updated, after.fields.get("step")), (id, Some(&Value::U64(2))));
        let linked = client.query(&format!("Message.get({id}).labels")).unwrap().into_objects();
        assert_eq!(linked.len(), 1);

        // A unique violation in the last op: nothing of the transaction lands.
        let before = (count(&client, "Message"), count(&client, "MessageContent"), count(&client, "Label"));
        let mut tx = Transaction::new();
        message_write(&mut tx, "again", "other");
        tx.create("Label", json!({ "name": "inbox" })).unwrap();
        let err = client.transaction(&tx).unwrap_err();
        assert!(matches!(&err, Error::Server(m) if m.contains("name")), "{err}");
        let after = (count(&client, "Message"), count(&client, "MessageContent"), count(&client, "Label"));
        assert_eq!(before, after, "a failed transaction applies nothing");

        // A guard that does not hold aborts everything too.
        let mut tx = Transaction::new();
        tx.create("Label", json!({ "name": "guarded" })).unwrap();
        tx.delete("Message", id).only_if(".step == 1");
        assert!(client.transaction(&tx).is_err());
        assert_eq!(count(&client, "Label"), after.2);

        // A missing object fails the transaction and leaves the connection usable.
        let mut tx = Transaction::new();
        tx.delete("Message", 999_999);
        assert!(matches!(client.transaction(&tx), Err(Error::Server(_))));
        client.ping().unwrap();
    })
    .await
    .unwrap();
    accept_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn placeholders_must_name_an_earlier_create() {
    let (addr, accept_task) = start_server(build_state_for(SDL)).await;
    let mut conn = tokio::net::TcpStream::connect(addr).await.unwrap();
    let cases = [
        (json!([{"op":"delete","type":"Message","id":{"ref":"nope"}}]), "no create binds"),
        (
            json!([
                {"op":"update","type":"Message","id":{"ref":"m"},"fields":{"step":2}},
                {"op":"create","type":"Message","as":"m"}
            ]),
            "creates later",
        ),
        (
            json!([{"op":"create","type":"Message","as":"m"},{"op":"create","type":"Message","as":"m"}]),
            "bound twice",
        ),
        (json!([{"op":"create","type":"MessageContent","refs":{"message":"me"},"as":"me"}]), "creates later"),
        (json!([{"op":"delete","type":"Message","id":1,"where":".step =="}]), "transaction op 0"),
        (json!([{"op":"merge","type":"Message"}]), "decode"),
    ];
    for (i, (ops, want)) in cases.iter().enumerate() {
        let mut payload = vec![0];
        payload.extend_from_slice(ops.to_string().as_bytes());
        let req_id = i as u32 + 1;
        protocol::write_frame(&mut conn, req_id, protocol::REQ_TRANSACTION, &payload).await.unwrap();
        let reply = protocol::read_frame(&mut conn).await.unwrap();
        assert_eq!((reply.req_id, reply.kind), (req_id, protocol::RESP_ERROR), "{ops}");
        let msg = protocol::decode_error_payload(&reply.payload).unwrap();
        assert!(msg.contains(want), "{ops}: {msg}");
    }
    accept_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn op_count_and_frame_size_are_capped() {
    let state = build_state_for(SDL);
    let (addr, accept_task) = start_server(Arc::clone(&state)).await;
    tokio::task::spawn_blocking(move || {
        let client = Client::connect(addr).unwrap();
        let mut tx = Transaction::new();
        for _ in 0..=rhypedb_query::ast::MAX_TXN_OPS {
            tx.delete("Message", 1);
        }
        let err = client.transaction(&tx).unwrap_err();
        assert!(matches!(&err, Error::Server(m) if m.contains("resource limit")), "{err}");

        let mut tx = Transaction::new();
        let big = "x".repeat(1 << 20);
        for _ in 0..17 {
            tx.create("Message", json!({ "subject": big })).unwrap();
        }
        assert!(matches!(client.transaction(&tx), Err(Error::TransactionTooLarge { .. })));
        client.ping().unwrap();
        assert_eq!(count(&client, "Message"), 0);
    })
    .await
    .unwrap();
    accept_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn async_client_and_query_blocks_publish_coalesced_events() {
    const ORIGIN: u64 = 9_007_199_254_740_993;
    let state = build_state_for(SDL);
    let (_sub, events) = state.db().subscriptions().subscribe(SubscriptionFilter::all());
    let (addr, accept_task) = start_server(Arc::clone(&state)).await;
    let client = AsyncClient::connect(addr).await.unwrap();

    let mut tx = Transaction::new();
    let m = tx.create("Message", json!({ "subject": "a", "step": 1 })).unwrap().placeholder();
    tx.update("Message", &m, json!({ "step": 5 })).unwrap();
    let done = client.transaction_with_origin(&tx, Some(ORIGIN)).await.unwrap();
    let id = done.created_id(&m).unwrap();
    let event = events.recv_timeout(Duration::from_secs(5)).expect("one event");
    assert_eq!((event.kind, event.object_id, event.origin, event.version), (ChangeKind::Create, id, Some(ORIGIN), done.version));
    assert_eq!(event.fields.as_ref().and_then(|f| f.get("step")), Some(&json!(5)));
    assert!(events.recv_timeout(Duration::from_millis(300)).is_err(), "create + update coalesce");

    // The same block as query text: same reply, decoded as a transaction.
    let text = format!(r#"transaction {{ Message.get({id}).update({{ step: 6 }}); let $l = Label.create({{ name: "x" }}); }}"#);
    let QueryResult::Transaction(done) = client.query(&text).await.unwrap() else {
        panic!("expected a transaction result");
    };
    assert_eq!(done.results.len(), 2);
    assert!(matches!(done.results[0], TxnOpResult::Updated { id: u, .. } if u == id));
    let mut kinds: Vec<_> = (0..2)
        .map(|_| events.recv_timeout(Duration::from_secs(5)).expect("an event"))
        .map(|e| (e.kind, e.version))
        .collect();
    kinds.sort_by_key(|(k, _)| format!("{k:?}"));
    assert_eq!(kinds, vec![(ChangeKind::Create, done.version), (ChangeKind::Update, done.version)]);

    // Prepared, then executed twice: a block is a statement like any other.
    let stmt = client
        .prepare(&rhypedb_client::Query::<serde_json::Value>::raw(r#"transaction { Message.create({ subject: "p" }) }"#))
        .await
        .unwrap();
    for _ in 0..2 {
        assert!(matches!(client.execute_prepared(&stmt).await.unwrap(), QueryResult::Transaction(_)));
    }
    accept_task.abort();
}

/// A rules denial anywhere in the transaction is `PermissionDenied` and
/// applies nothing; a subscription connection refuses the frame.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn rules_denials_and_subscription_connections() {
    const RULES: &str = "
match Label {
  allow create: if true;
  allow read: if true;
  allow subscribe: if true;
}
match Message {
  allow read: if true;
  allow subscribe: if true;
  allow update: if request.auth != null;
}
";
    let signer = rhypedb_authz::jose::test_support::SigningKeypair::from_seed("k", [7; 32]);
    let state = build_state_with_rules(SDL, Some((RULES, &signer)));
    let id = state
        .db()
        .create("Message", [("step".to_string(), Value::U64(1))].into())
        .unwrap()
        .id;
    let (addr, accept_task) = start_server(Arc::clone(&state)).await;
    let client = AsyncClient::connect(addr).await.unwrap();

    let mut tx = Transaction::new();
    tx.create("Label", json!({ "name": "allowed" })).unwrap();
    tx.update("Message", id, json!({ "step": 2 })).unwrap();
    let err = client.transaction(&tx).await.unwrap_err();
    assert!(matches!(&err, Error::Server(m) if m.starts_with("permission denied")), "{err}");
    assert_eq!(client.query("Label").await.unwrap().into_objects().len(), 0);

    let mut tx = Transaction::new();
    tx.create("Label", json!({ "name": "allowed" })).unwrap();
    assert!(client.transaction(&tx).await.is_ok(), "the allowed part alone commits");

    let mut sub_conn = tokio::net::TcpStream::connect(addr).await.unwrap();
    let filter = protocol::encode_subscribe_filter(&SubscriptionFilter::for_type("Label"));
    protocol::write_frame(&mut sub_conn, 1, protocol::REQ_SUBSCRIBE, &filter).await.unwrap();
    let reply = protocol::read_frame(&mut sub_conn).await.unwrap();
    assert_eq!(reply.kind, protocol::RESP_SUBSCRIBED, "{:?}", protocol::decode_error_payload(&reply.payload));
    let payload = protocol::encode_transaction_request(tx.ops(), None);
    protocol::write_frame(&mut sub_conn, 2, protocol::REQ_TRANSACTION, &payload).await.unwrap();
    let reply = protocol::read_frame(&mut sub_conn).await.unwrap();
    assert_eq!((reply.req_id, reply.kind), (2, protocol::RESP_ERROR));
    assert!(protocol::decode_error_payload(&reply.payload).unwrap().contains("active subscriptions"));
    accept_task.abort();
}

/// `POST /query` with `{"transaction": [...]}`: the result, the error
/// statuses, and the request-body limit.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn http_transactions() {
    let state = build_state_for(SDL);
    let app = data_plane_router().with_state(Arc::clone(&state));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    // Served as production serves it: the 413 below is sent before the body is
    // read, and only the lingering close lets the client read it (GH #108).
    let server = tokio::spawn(async move { crate::http_conn::serve_http(listener, app).await.unwrap() });
    let post = move |body: serde_json::Value| {
        let mut resp = ureq::post(&format!("http://{addr}/query"))
            .config()
            .http_status_as_error(false)
            .build()
            .send_json(&body)
            .unwrap();
        let status = resp.status().as_u16();
        let text = resp.body_mut().read_to_string().unwrap();
        (status, serde_json::from_str::<serde_json::Value>(&text).unwrap_or(json!(text)))
    };

    let replies = tokio::task::spawn_blocking(move || {
        let big = "x".repeat(3 << 20);
        vec![
            post(json!({ "transaction": [
                {"op":"create","type":"Message","fields":{"subject":"h","step":1},"as":"m"},
                {"op":"create","type":"MessageContent","fields":{"body":"b"},"refs":{"message":"m"}},
                {"op":"create","type":"Label","fields":{"name":"l"},"as":"l"},
                {"op":"link","type":"Message","id":{"ref":"m"},"target_type":"Label","target":{"ref":"l"}},
                {"op":"unlink","type":"Message","id":{"ref":"m"},"target_type":"Label","target":{"ref":"l"}}
            ], "origin": "5" })),
            post(json!({ "transaction": [{"op":"create","type":"Label","fields":{"name":"l"}}] })),
            post(json!({ "transaction": [{"op":"create","type":"Label"}], "query": "Label" })),
            post(json!({ "transaction": {"op":"create"} })),
            post(json!({ "transaction": [{"op":"create","type":"Message","fields":{"subject": big}}] })),
            post(json!({ "query": r#"transaction { Label.create({ name: "q" }) }"# })),
        ]
    })
    .await
    .unwrap();

    let (status, body) = &replies[0];
    assert_eq!(*status, 200, "{body}");
    let results = body["transaction"]["results"].as_array().unwrap();
    let ops: Vec<_> = results.iter().map(|r| r["op"].as_str().unwrap()).collect();
    assert_eq!(ops, ["create", "create", "create", "link", "unlink"]);
    assert_eq!(results[0]["object"]["fields"]["subject"], "h");
    // The content's relation (an edge, not a field) leads to the message.
    let content = results[1]["id"].as_u64().unwrap();
    let anon = rhypedb_authz::Principal::anonymous();
    let target = crate::exec::execute_query(&state, &format!("MessageContent.get({content}).message"), &anon)
        .unwrap();
    let target: Vec<u64> = match target {
        rhypedb_query::executor::QueryOutput::Objects(objs) => objs.iter().map(|o| o.id).collect(),
        rhypedb_query::executor::QueryOutput::Single(o) => vec![o.id],
        other => panic!("{other:?}"),
    };
    assert_eq!(target, vec![results[0]["id"].as_u64().unwrap()]);
    assert_eq!(results[4]["existed"], true);
    let version: u64 = body["transaction"]["version"].as_str().unwrap().parse().unwrap();
    assert!(version <= state.db().head_version());

    assert_eq!(replies[1].0, 409, "a unique violation is a conflict: {}", replies[1].1);
    assert_eq!(replies[2].0, 400, "{}", replies[2].1);
    assert_eq!(replies[3].0, 400, "{}", replies[3].1);
    assert_eq!(replies[4].0, 413, "the request-body limit applies: {}", replies[4].1);
    assert_eq!(replies[5].0, 200, "{}", replies[5].1);
    assert_eq!(replies[5].1["transaction"]["results"][0]["op"], "create");
    server.abort();
}
