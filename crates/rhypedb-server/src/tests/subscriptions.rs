//! Subscription transport: SUBSCRIBE/UNSUBSCRIBE, event push, lag and cleanup.

use super::*;

// ----------------------------------------------------------------------
// Subscription transport
// ----------------------------------------------------------------------

use rhypedb_subscribe::{ChangeKind, SubscriptionFilter};

/// Spawn a connection handler bound to `state` over an in-memory duplex of
/// `buf` bytes; returns the client end + a (kept-alive) shutdown sender + the
/// handler join handle.
pub(super) fn spawn_conn(
    state: Arc<AppState>,
    buf: usize,
) -> (
    tokio::io::DuplexStream,
    tokio::sync::watch::Sender<bool>,
    tokio::task::JoinHandle<()>,
) {
    let (client, server) = duplex(buf);
    let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
    let handle = tokio::spawn(async move {
        let (read, write) = tokio::io::split(server);
        let mut reader = tokio::io::BufReader::new(read);
        let mut writer = tokio::io::BufWriter::new(write);
        handle_connection_stream(&mut reader, &mut writer, state, shutdown_rx).await;
    });
    (client, shutdown_tx, handle)
}

async fn send_subscribe(
    client: &mut tokio::io::DuplexStream,
    handle: u32,
    filter: &SubscriptionFilter,
) {
    let payload = protocol::encode_subscribe_filter(filter);
    protocol::write_frame(client, handle, protocol::REQ_SUBSCRIBE, &payload)
        .await
        .unwrap();
    let resp = protocol::read_frame(client).await.unwrap();
    assert_eq!(resp.kind, protocol::RESP_SUBSCRIBED, "expected Subscribed ack");
    assert_eq!(resp.req_id, handle);
}

/// Create a `User` over `client` (a non-subscription connection) and return id.
pub(super) async fn create_user(client: &mut tokio::io::DuplexStream, req_id: u32, name: &str, age: u32) -> u64 {
    let q = format!(r#"User.create({{ name: "{name}", age: {age} }})"#);
    let payload = protocol::encode_query_payload(&q);
    protocol::write_frame(client, req_id, protocol::REQ_QUERY, &payload)
        .await
        .unwrap();
    let resp = protocol::read_frame(client).await.unwrap();
    assert_eq!(resp.kind, protocol::RESP_SINGLE, "create should return Single");
    protocol::decode_single_payload(&resp.payload).unwrap().id
}

/// Read the next frame within `ms` (so a missing/absent push fails fast).
pub(super) async fn read_frame_timeout(
    client: &mut tokio::io::DuplexStream,
    ms: u64,
) -> Option<protocol::Frame> {
    tokio::time::timeout(
        std::time::Duration::from_millis(ms),
        protocol::read_frame(client),
    )
    .await
    .ok()
    .and_then(|r| r.ok())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn subscribe_receives_create_and_update_events() {
    let state = test_state();
    let (mut sub, _s, sub_h) = spawn_conn(state.clone(), 64 * 1024);
    let (mut w, _w, w_h) = spawn_conn(state.clone(), 8 * 1024);

    send_subscribe(&mut sub, 100, &SubscriptionFilter::all()).await;
    let id = create_user(&mut w, 1, "Alice", 30).await;

    let f = read_frame_timeout(&mut sub, 2000).await.expect("create event");
    assert_eq!(f.kind, protocol::RESP_EVENT);
    assert_eq!(f.req_id, 100, "event tagged with the subscription handle");
    let ev = protocol::decode_event_payload(&f.payload).unwrap();
    assert_eq!(ev.v, protocol::EVENT_FORMAT_TAG);
    assert_eq!(ev.kind, "create");
    assert_eq!(ev.type_name, "User");
    assert_eq!(ev.id, id.to_string());

    // An update yields an update event.
    let upd = protocol::encode_query_payload(&format!("User.get({id}).update({{ age: 31 }})"));
    protocol::write_frame(&mut w, 2, protocol::REQ_QUERY, &upd).await.unwrap();
    let _ = protocol::read_frame(&mut w).await.unwrap();
    let f = read_frame_timeout(&mut sub, 2000).await.expect("update event");
    let ev = protocol::decode_event_payload(&f.payload).unwrap();
    assert_eq!(ev.kind, "update");

    drop(sub);
    drop(w);
    let _ = sub_h.await;
    let _ = w_h.await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn subscribe_kind_filter_only_delete_carries_fields() {
    let state = test_state();
    let (mut sub, _s, _sh) = spawn_conn(state.clone(), 64 * 1024);
    let (mut w, _w, _wh) = spawn_conn(state.clone(), 8 * 1024);

    let mut filter = SubscriptionFilter::for_type("User");
    filter.kinds = vec![ChangeKind::Delete];
    send_subscribe(&mut sub, 1, &filter).await;

    let id = create_user(&mut w, 1, "Doomed", 1).await; // create filtered out
    let del = protocol::encode_query_payload(&format!("User.get({id}).delete()"));
    protocol::write_frame(&mut w, 2, protocol::REQ_QUERY, &del).await.unwrap();
    let _ = protocol::read_frame(&mut w).await.unwrap();

    // The FIRST event is the delete (proving the create was filtered out).
    let f = read_frame_timeout(&mut sub, 2000).await.expect("delete event");
    assert_eq!(f.kind, protocol::RESP_EVENT);
    let ev = protocol::decode_event_payload(&f.payload).unwrap();
    assert_eq!(ev.kind, "delete");
    assert_eq!(ev.id, id.to_string());
    // The delete event carries the deleted object's scalar fields, exactly
    // like create/update — a subscriber learns *which* User went away.
    let fields = ev.fields.expect("delete carries the deleted object's fields");
    assert_eq!(fields.get("name").and_then(|v| v.as_str()), Some("Doomed"));
    assert_eq!(fields.get("age").and_then(|v| v.as_u64()), Some(1));
    // Nothing else.
    assert!(read_frame_timeout(&mut sub, 200).await.is_none());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unsubscribe_stops_delivery_and_cleans_hub() {
    let state = test_state();
    let (mut sub, _s, _sh) = spawn_conn(state.clone(), 64 * 1024);
    let (mut w, _w, _wh) = spawn_conn(state.clone(), 8 * 1024);

    send_subscribe(&mut sub, 5, &SubscriptionFilter::all()).await;
    assert_eq!(state.network_subs.load(Ordering::SeqCst), 1);

    // Unsubscribe handle 5 (the unsubscribe frame carries its own req_id 99).
    let payload = protocol::encode_unsubscribe_payload(5);
    protocol::write_frame(&mut sub, 99, protocol::REQ_UNSUBSCRIBE, &payload).await.unwrap();
    let resp = read_frame_timeout(&mut sub, 2000).await.expect("unsubscribe ack");
    assert_eq!(resp.kind, protocol::RESP_DONE);
    assert_eq!(resp.req_id, 99);
    assert_eq!(state.network_subs.load(Ordering::SeqCst), 0);

    // A subsequent create produces no event.
    let _ = create_user(&mut w, 1, "Nobody", 1).await;
    assert!(read_frame_timeout(&mut sub, 300).await.is_none());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn subscription_mode_rejects_queries() {
    let state = test_state();
    let (mut sub, _s, _sh) = spawn_conn(state.clone(), 64 * 1024);
    send_subscribe(&mut sub, 100, &SubscriptionFilter::all()).await;

    // A normal query on a subscription connection is refused.
    let q = protocol::encode_query_payload("User.all()");
    protocol::write_frame(&mut sub, 5, protocol::REQ_QUERY, &q).await.unwrap();
    let resp = read_frame_timeout(&mut sub, 2000).await.expect("error reply");
    assert_eq!(resp.kind, protocol::RESP_ERROR);
    assert_eq!(resp.req_id, 5);
    let msg = protocol::decode_error_payload(&resp.payload).unwrap();
    assert!(msg.contains("separate connection"), "{msg}");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn disconnect_unregisters_subscriptions() {
    let state = test_state();
    let (mut sub, _s, sub_h) = spawn_conn(state.clone(), 64 * 1024);
    send_subscribe(&mut sub, 1, &SubscriptionFilter::all()).await;
    assert_eq!(state.db().subscriptions().subscription_count(), 1);
    assert_eq!(state.network_subs.load(Ordering::SeqCst), 1);

    // Drop the client → handler hits EOF → RAII guard unregisters everything.
    drop(sub);
    let _ = sub_h.await;
    assert_eq!(state.db().subscriptions().subscription_count(), 0);
    assert_eq!(state.network_subs.load(Ordering::SeqCst), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn two_subscriptions_demux_by_handle() {
    let state = test_state();
    let (mut sub, _s, _sh) = spawn_conn(state.clone(), 64 * 1024);
    let (mut w, _w, _wh) = spawn_conn(state.clone(), 8 * 1024);

    send_subscribe(&mut sub, 100, &SubscriptionFilter::all()).await;
    send_subscribe(&mut sub, 200, &SubscriptionFilter::for_type("User")).await;

    let _ = create_user(&mut w, 1, "Alice", 30).await;

    // One create matches both subs → two events, one per handle.
    let mut handles = std::collections::HashSet::new();
    for _ in 0..2 {
        let f = read_frame_timeout(&mut sub, 2000).await.expect("event");
        assert_eq!(f.kind, protocol::RESP_EVENT);
        handles.insert(f.req_id);
    }
    assert_eq!(handles, [100, 200].into_iter().collect());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn slow_consumer_drops_events_and_signals_lag() {
    let state = test_state();
    // Tiny duplex so server writes back up almost immediately once the client
    // stops reading — forcing the bounded channel to overflow.
    let (mut sub, _s, _sh) = spawn_conn(state.clone(), 256);
    let (mut w, _w, _wh) = spawn_conn(state.clone(), 8 * 1024);

    send_subscribe(&mut sub, 7, &SubscriptionFilter::all()).await;

    // Commit far more than EVENT_CHANNEL_CAP events without reading `sub`.
    let n = (EVENT_CHANNEL_CAP + 200) as u32;
    for i in 0..n {
        let _ = create_user(&mut w, i + 1, "U", i).await;
    }
    // deliver() bumps the drop counter synchronously, so it is already set.
    assert!(
        state.events_dropped.load(Ordering::Relaxed) > 0,
        "expected dropped events under backpressure"
    );

    // Draining `sub` must surface at least one SubLagged.
    let mut saw_lagged = false;
    for _ in 0..(n as usize + 16) {
        match read_frame_timeout(&mut sub, 1000).await {
            Some(f) if f.kind == protocol::RESP_SUBLAGGED => {
                saw_lagged = true;
                break;
            }
            Some(_) => continue,
            None => break,
        }
    }
    assert!(saw_lagged, "expected a SubLagged notice for the slow consumer");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unsubscribe_race_no_event_after_done_no_panic() {
    let state = test_state();
    let (mut sub, _s, sub_h) = spawn_conn(state.clone(), 8 * 1024);
    let (mut w, _w, _wh) = spawn_conn(state.clone(), 8 * 1024);

    send_subscribe(&mut sub, 9, &SubscriptionFilter::all()).await;

    // Queue a burst of matching events, then immediately unsubscribe. Buffered
    // pushes for the now-removed handle must be dropped, never panic, and no
    // Event may follow the unsubscribe Done.
    for i in 0..50u32 {
        let _ = create_user(&mut w, i + 1, "U", i).await;
    }
    let payload = protocol::encode_unsubscribe_payload(9);
    protocol::write_frame(&mut sub, 1000, protocol::REQ_UNSUBSCRIBE, &payload).await.unwrap();

    // Read until the unsubscribe Done; everything before may be Event/SubLagged.
    let mut saw_done = false;
    for _ in 0..200 {
        let f = read_frame_timeout(&mut sub, 2000).await.expect("a frame before Done");
        if f.kind == protocol::RESP_DONE && f.req_id == 1000 {
            saw_done = true;
            break;
        }
        assert!(
            matches!(f.kind, protocol::RESP_EVENT | protocol::RESP_SUBLAGGED),
            "unexpected pre-Done frame kind 0x{:02x}",
            f.kind
        );
    }
    assert!(saw_done, "expected the unsubscribe Done");

    // After Done, no further Event (the handle was removed → pushes dropped).
    while let Some(f) = read_frame_timeout(&mut sub, 200).await {
        assert_ne!(f.kind, protocol::RESP_EVENT, "no Event may follow unsubscribe Done");
    }
    assert_eq!(state.network_subs.load(Ordering::SeqCst), 0);

    drop(sub);
    let _ = sub_h.await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn oversized_event_downgrades_to_sublagged() {
    // An Event whose JSON would exceed the 16 MiB frame cap can't be shipped
    // (the peer's read_frame rejects "frame too large" and tears the
    // connection). It must downgrade to a SubLagged instead.
    let (mut client, mut server) = duplex(64 * 1024);
    let big = "x".repeat(protocol::MAX_FRAME_PAYLOAD); // 16 MiB → event JSON exceeds the cap
    let mut fields = std::collections::HashMap::new();
    fields.insert("name".to_string(), serde_json::Value::String(big));
    let ev = ChangeEvent {
        version: 1,
        kind: ChangeKind::Create,
        type_name: "User".into(),
        object_id: 1,
        fields: Some(fields),
        origin: None,
        edge: None,
        peer_fields: None,
    };
    let dropped = Arc::new(AtomicU64::new(0));
    let d2 = Arc::clone(&dropped);
    let writer = tokio::spawn(async move {
        let mut buf = Vec::new();
        write_event_push(&mut server, &mut buf, 5, &ev, &d2).await.unwrap();
    });

    let f = read_frame_timeout(&mut client, 5000).await.expect("a downgraded frame");
    assert_eq!(f.kind, protocol::RESP_SUBLAGGED, "oversized event must become SubLagged");
    assert_eq!(f.req_id, 5);
    let _ = writer.await;
    assert_eq!(dropped.load(Ordering::Relaxed), 1);
}
