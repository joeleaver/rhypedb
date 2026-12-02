//! The head version over the network: the `HeadVersion` frame (raw, and via
//! the sync and async clients) and `GET /head`, against a real in-process
//! server. Each test pins the guarantees a change-feed consumer relies on: an
//! acknowledged write is at or below a head read sent after it, the head never
//! goes back, and a read sent after a head read of `h` observes every commit
//! `<= h` — so "subscribe, read the head, read state, apply events above the
//! head" reconstructs exactly the database's state.

use std::collections::HashSet;
use std::time::Duration;

use super::*;
use rhypedb_client::AsyncSubscription;

const SDL: &str = "type Item { name: String @unique }";

fn ids(result: QueryResult) -> HashSet<u64> {
    result.into_objects().into_iter().map(|o| o.id).collect()
}

/// The next change from `sub`, as `(version, id)`.
async fn next_change(sub: &mut AsyncSubscription) -> (u64, u64) {
    let note = tokio::time::timeout(Duration::from_secs(10), sub.next_event())
        .await
        .expect("a change event within 10s")
        .unwrap();
    match note {
        Notification::Change(c) => (c.version, c.id),
        Notification::Lagged => panic!("unexpected lag"),
    }
}

/// The raw frame: an empty request answers `HeadVersion(head)`; a payload is an
/// `Error` that leaves the connection usable; a subscription connection refuses it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn raw_head_version_frame() {
    let state = build_state_for(SDL);
    let (addr, accept_task) = start_server(Arc::clone(&state)).await;
    let mut conn = tokio::net::TcpStream::connect(addr).await.unwrap();

    protocol::write_frame(&mut conn, 1, protocol::REQ_HEAD_VERSION, &[]).await.unwrap();
    let reply = protocol::read_frame(&mut conn).await.unwrap();
    assert_eq!((reply.req_id, reply.kind), (1, protocol::RESP_HEAD_VERSION));
    let head = protocol::decode_head_version_payload(&reply.payload).unwrap();
    assert_eq!(head, state.db().head_version());

    protocol::write_frame(&mut conn, 2, protocol::REQ_HEAD_VERSION, &[0]).await.unwrap();
    let reply = protocol::read_frame(&mut conn).await.unwrap();
    assert_eq!((reply.req_id, reply.kind), (2, protocol::RESP_ERROR));
    let msg = protocol::decode_error_payload(&reply.payload).unwrap();
    assert!(msg.contains("payload must be empty"), "{msg}");

    state.db().create("Item", [("name".to_string(), Value::String("a".into()))].into()).unwrap();
    protocol::write_frame(&mut conn, 3, protocol::REQ_HEAD_VERSION, &[]).await.unwrap();
    let reply = protocol::read_frame(&mut conn).await.unwrap();
    assert_eq!((reply.req_id, reply.kind), (3, protocol::RESP_HEAD_VERSION));
    let after = protocol::decode_head_version_payload(&reply.payload).unwrap();
    assert!(after > head, "a commit advances the head: {head} -> {after}");

    let mut sub_conn = tokio::net::TcpStream::connect(addr).await.unwrap();
    let filter = protocol::encode_subscribe_filter(&SubscriptionFilter::all());
    protocol::write_frame(&mut sub_conn, 7, protocol::REQ_SUBSCRIBE, &filter).await.unwrap();
    assert_eq!(protocol::read_frame(&mut sub_conn).await.unwrap().kind, protocol::RESP_SUBSCRIBED);
    protocol::write_frame(&mut sub_conn, 8, protocol::REQ_HEAD_VERSION, &[]).await.unwrap();
    let reply = protocol::read_frame(&mut sub_conn).await.unwrap();
    assert_eq!((reply.req_id, reply.kind), (8, protocol::RESP_ERROR));
    let msg = protocol::decode_error_payload(&reply.payload).unwrap();
    assert!(msg.contains("active subscriptions"), "{msg}");

    accept_task.abort();
}

/// The sync client: after each acknowledged create, update and delete, a head
/// read is at or above the version its change event carries, and a query sent
/// after the head read sees the write.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn sync_client_head_covers_every_acknowledged_write() {
    let state = build_state_for(SDL);
    let (addr, accept_task) = start_server(Arc::clone(&state)).await;

    tokio::task::spawn_blocking(move || {
        let client = Client::connect(addr).unwrap();
        let mut feed = client.subscribe(SubscriptionFilter::all()).unwrap();
        let mut next_version = || match feed.next_event().unwrap() {
            Notification::Change(c) => c.version,
            Notification::Lagged => panic!("unexpected lag"),
        };

        let mut last = client.head_version().unwrap();
        assert_eq!(last, state.db().head_version(), "the client reads the engine's head");

        let created = client.query(r#"Item.create({ name: "a" })"#).unwrap().into_objects();
        let id = created[0].id;
        let v = next_version();
        assert!(v > last, "a commit takes a version above the previous head");
        let head = client.head_version().unwrap();
        assert!(head >= v, "head {head} below the acknowledged create at {v}");
        assert_eq!(ids(client.query("Item").unwrap()), HashSet::from([id]));
        last = head;

        client.query(&format!(r#"Item.get({id}).update({{ name: "b" }})"#)).unwrap();
        let v = next_version();
        assert!(v > last);
        let head = client.head_version().unwrap();
        assert!(head >= v, "head {head} below the acknowledged update at {v}");
        let name = client.query(&format!("Item.get({id})")).unwrap().into_objects()[0]
            .fields
            .get("name")
            .cloned();
        assert_eq!(name, Some(Value::String("b".into())));
        last = head;

        client.query(&format!("Item.get({id}).delete()")).unwrap();
        let v = next_version();
        assert!(v > last);
        let head = client.head_version().unwrap();
        assert!(head >= v, "head {head} below the acknowledged delete at {v}");
        assert!(ids(client.query("Item").unwrap()).is_empty());
    })
    .await
    .unwrap();

    accept_task.abort();
}

/// The use case end to end, with the async client: while several clients
/// write, consumers repeatedly subscribe, read the head `h`, and read every
/// Item. Every create at or below `h` is already in that read, and the read
/// plus the events above `h` is exactly the full set of creates. Head reads
/// never go back.
#[tokio::test(flavor = "multi_thread", worker_threads = 6)]
async fn async_subscribe_then_head_then_read_misses_nothing() {
    const WRITERS: usize = 3;
    const PER_WRITER: usize = 60;
    const TOTAL: usize = WRITERS * PER_WRITER;
    // Each consumer holds a subscription connection until the end: stay well
    // under the server's subscription cap, and each feed's 256-event buffer
    // holds every create, so a consumer never lags.
    const MAX_CONSUMERS: usize = 32;

    let state = build_state_for(SDL);
    let (addr, accept_task) = start_server(state).await;
    let start = Arc::new(tokio::sync::Barrier::new(WRITERS + 1));

    let writers: Vec<_> = (0..WRITERS)
        .map(|w| {
            let start = Arc::clone(&start);
            tokio::spawn(async move {
                let client = AsyncClient::connect(addr).await.unwrap();
                start.wait().await;
                for i in 0..PER_WRITER {
                    client.query(&format!(r#"Item.create({{ name: "w{w}-{i}" }})"#)).await.unwrap();
                }
            })
        })
        .collect();

    let reader = AsyncClient::connect(addr).await.unwrap();
    let mut consumers = Vec::new();
    let mut last_head = 0;
    start.wait().await;
    while consumers.is_empty()
        || (consumers.len() < MAX_CONSUMERS && !writers.iter().all(|w| w.is_finished()))
    {
        let feed = reader.subscribe(SubscriptionFilter::for_type("Item")).await.unwrap();
        let head = reader.head_version().await.unwrap();
        assert!(head >= last_head, "head went back: {last_head} -> {head}");
        last_head = head;
        let read = ids(reader.query("Item").await.unwrap());
        consumers.push((feed, head, read));
    }
    for w in writers {
        w.await.unwrap();
    }

    let final_ids = ids(reader.query("Item").await.unwrap());
    assert_eq!(final_ids.len(), TOTAL);

    for (mut feed, head, read) in consumers {
        // Rebuild the set from the read plus the events above `head`, draining
        // the feed until it is complete (a missing create times out).
        let mut rebuilt = read.clone();
        while rebuilt != final_ids {
            let (version, id) = next_change(&mut feed).await;
            if version <= head {
                assert!(read.contains(&id), "create {id} at {version} <= head {head} missing from the read after it");
            } else {
                rebuilt.insert(id);
            }
        }
        assert!(read.is_subset(&final_ids));
        feed.unsubscribe().await.unwrap();
    }

    accept_task.abort();
}

/// `GET /head` (through the server's real data-plane router) is a decimal
/// string equal to the engine's head, at or above every write already
/// acknowledged over HTTP.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn http_head_is_a_decimal_string_covering_acknowledged_writes() {
    let state = build_state_for(SDL);
    let (_sub, events) = state.db().subscriptions().subscribe(SubscriptionFilter::all());
    let app = data_plane_router().with_state(Arc::clone(&state));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

    let db_state = Arc::clone(&state);
    tokio::task::spawn_blocking(move || {
        let get_head = || {
            let mut resp = ureq::get(&format!("http://{addr}/head")).call().unwrap();
            assert_eq!(resp.status().as_u16(), 200);
            let body: serde_json::Value =
                serde_json::from_str(&resp.body_mut().read_to_string().unwrap()).unwrap();
            let s = body["version"].as_str().unwrap_or_else(|| panic!("version is a string: {body}"));
            s.parse::<u64>().unwrap()
        };

        let mut last = get_head();
        assert_eq!(last, db_state.db().head_version());
        for name in ["a", "b", "c"] {
            ureq::post(&format!("http://{addr}/query"))
                .send_json(serde_json::json!({ "query": format!(r#"Item.create({{ name: "{name}" }})"#) }))
                .unwrap();
            let v = events.recv_timeout(Duration::from_secs(5)).unwrap().version;
            let head = get_head();
            assert!(head >= v, "head {head} below the acknowledged create at {v}");
            assert!(head > last, "each create advances the head");
            last = head;
        }
        assert_eq!(last, db_state.db().head_version());
    })
    .await
    .unwrap();

    server.abort();
}
