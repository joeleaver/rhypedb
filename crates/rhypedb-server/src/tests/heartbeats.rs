//! Subscription heartbeats on the server side (GH #71): the grant in the
//! `Subscribed` ack, the `Heartbeat` pushes on an idle subscription, and that a
//! connection which did not ask for heartbeats never sees one.

use super::subscriptions::{create_user, read_frame_timeout, spawn_conn};
use super::*;

use rhypedb_subscribe::SubscriptionFilter;

/// Subscribe over `client`, asking for `heartbeat_ms`; returns the ack's
/// granted interval.
async fn subscribe_with_heartbeat(
    client: &mut tokio::io::DuplexStream,
    handle: u32,
    heartbeat_ms: Option<u32>,
) -> Option<u32> {
    let payload = protocol::encode_subscribe_request(&SubscriptionFilter::all(), heartbeat_ms);
    protocol::write_frame(client, handle, protocol::REQ_SUBSCRIBE, &payload)
        .await
        .unwrap();
    let resp = protocol::read_frame(client).await.unwrap();
    assert_eq!((resp.req_id, resp.kind), (handle, protocol::RESP_SUBSCRIBED));
    protocol::decode_subscribed_payload(&resp.payload).unwrap()
}

/// Read frames for `ms`, returning them all.
async fn frames_for(client: &mut tokio::io::DuplexStream, ms: u64) -> Vec<protocol::Frame> {
    let until = tokio::time::Instant::now() + std::time::Duration::from_millis(ms);
    let mut out = Vec::new();
    loop {
        let left = until.saturating_duration_since(tokio::time::Instant::now());
        if left.is_zero() {
            return out;
        }
        match tokio::time::timeout(left, protocol::read_frame(client)).await {
            Ok(Ok(f)) => out.push(f),
            Ok(Err(e)) => panic!("connection failed: {e}"),
            Err(_elapsed) => return out,
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn idle_subscription_receives_heartbeats_at_the_granted_interval() {
    let state = test_state();
    let (mut sub, _s, sub_h) = spawn_conn(state.clone(), 64 * 1024);

    // 1 ms is below the floor: the server grants its minimum.
    let granted = subscribe_with_heartbeat(&mut sub, 5, Some(1)).await;
    assert_eq!(granted, Some(protocol::HEARTBEAT_MIN_MS));

    // 100 ms interval over ~550 ms ⇒ about five heartbeats (allow scheduling slack).
    let frames = frames_for(&mut sub, 550).await;
    assert!(frames.len() >= 3, "expected several heartbeats, got {}", frames.len());
    for f in &frames {
        assert_eq!((f.kind, f.req_id), (protocol::RESP_HEARTBEAT, 0), "{f:?}");
        assert!(f.payload.is_empty());
    }

    drop(sub);
    sub_h.await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn heartbeats_interleave_with_events() {
    let state = test_state();
    let (mut sub, _s, sub_h) = spawn_conn(state.clone(), 64 * 1024);
    let (mut w, _w, w_h) = spawn_conn(state.clone(), 8 * 1024);

    assert_eq!(subscribe_with_heartbeat(&mut sub, 9, Some(100)).await, Some(100));
    let id = create_user(&mut w, 1, "Alice", 30).await;

    let frames = frames_for(&mut sub, 350).await;
    let events: Vec<_> = frames.iter().filter(|f| f.kind == protocol::RESP_EVENT).collect();
    assert_eq!(events.len(), 1, "exactly the one change: {frames:?}");
    assert_eq!(events[0].req_id, 9);
    let ev = protocol::decode_event_payload(&events[0].payload).unwrap();
    assert_eq!(ev.id, id.to_string());
    assert!(
        frames.iter().any(|f| f.kind == protocol::RESP_HEARTBEAT),
        "heartbeats keep flowing alongside events"
    );

    drop(w);
    drop(sub);
    w_h.await.unwrap();
    sub_h.await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_shorter_request_shortens_the_connections_interval() {
    let state = test_state();
    let (mut sub, _s, sub_h) = spawn_conn(state.clone(), 64 * 1024);

    assert_eq!(subscribe_with_heartbeat(&mut sub, 1, Some(60_000)).await, Some(60_000));
    // The second subscription asks for less: the connection now heartbeats at
    // 150 ms, and the ack says so.
    assert_eq!(subscribe_with_heartbeat(&mut sub, 2, Some(150)).await, Some(150));
    // A longer request later does not lengthen it again.
    assert_eq!(subscribe_with_heartbeat(&mut sub, 3, Some(10_000)).await, Some(150));

    let hb = read_frame_timeout(&mut sub, 1_000).await.expect("a heartbeat within 1 s");
    assert_eq!(hb.kind, protocol::RESP_HEARTBEAT);

    drop(sub);
    sub_h.await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn no_heartbeats_unless_asked() {
    let state = test_state();
    let (mut sub, _s, sub_h) = spawn_conn(state.clone(), 64 * 1024);

    // The legacy subscribe: an empty ack (what an old client expects) and no
    // unsolicited frames afterwards.
    assert_eq!(subscribe_with_heartbeat(&mut sub, 4, None).await, None);
    assert!(read_frame_timeout(&mut sub, 400).await.is_none(), "no push expected");

    drop(sub);
    sub_h.await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn heartbeats_stop_when_the_last_subscription_goes() {
    let state = test_state();
    let (mut sub, _s, sub_h) = spawn_conn(state.clone(), 64 * 1024);

    assert_eq!(subscribe_with_heartbeat(&mut sub, 7, Some(100)).await, Some(100));
    protocol::write_frame(
        &mut sub,
        8,
        protocol::REQ_UNSUBSCRIBE,
        &protocol::encode_unsubscribe_payload(7),
    )
    .await
    .unwrap();
    // Heartbeats sent before the server processed the UNSUBSCRIBE may precede
    // its DONE; skip them.
    loop {
        let f = read_frame_timeout(&mut sub, 1_000).await.expect("DONE");
        match f.kind {
            protocol::RESP_HEARTBEAT => continue,
            protocol::RESP_DONE => break,
            other => panic!("unexpected frame 0x{other:02x}"),
        }
    }
    assert!(read_frame_timeout(&mut sub, 400).await.is_none(), "no heartbeat after the last unsubscribe");

    drop(sub);
    sub_h.await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_zero_interval_request_is_refused() {
    let state = test_state();
    let (mut sub, _s, sub_h) = spawn_conn(state.clone(), 64 * 1024);

    // Hand-built: flags = HEARTBEAT (0x04), kinds = 0, interval = 0.
    protocol::write_frame(&mut sub, 3, protocol::REQ_SUBSCRIBE, &[0x04, 0, 0, 0, 0, 0])
        .await
        .unwrap();
    let resp = protocol::read_frame(&mut sub).await.unwrap();
    assert_eq!((resp.req_id, resp.kind), (3, protocol::RESP_ERROR));
    let msg = protocol::decode_error_payload(&resp.payload).unwrap();
    assert!(msg.contains("heartbeat interval is zero"), "{msg}");

    drop(sub);
    sub_h.await.unwrap();
}
