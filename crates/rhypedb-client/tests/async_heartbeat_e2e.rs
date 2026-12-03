//! Subscription heartbeat tests for the async client (GH #71), over real TCP
//! sockets against a sync mock server: heartbeats keep a quiet subscription
//! alive, a silent peer surfaces as [`Error::HeartbeatTimeout`] from both
//! `next_event` and the `Stream`, the old-server fallback, the handshake's read
//! timeout, and heartbeats during an unsubscribe drain.
//! Run with `cargo test -p rhypedb-client --features async`.
#![cfg(feature = "async")]

use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::mpsc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use rhypedb_client::{AsyncClient, ClientConfig, Error, Notification, SubscriptionFilter};
use rhypedb_wire::protocol::{self, sync as wire_sync, WireEvent};
use tokio_stream::StreamExt;

fn spawn_sub_server<F>(script: F) -> (SocketAddr, JoinHandle<()>)
where
    F: FnOnce(TcpStream) + Send + 'static,
{
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = thread::spawn(move || {
        let (query_conn, _) = listener.accept().unwrap();
        let (sub, _) = listener.accept().unwrap();
        script(sub);
        drop(query_conn);
    });
    (addr, handle)
}

fn read_subscribe(stream: &mut TcpStream) -> (u32, Option<u32>) {
    let frame = wire_sync::read_frame(stream).unwrap();
    assert_eq!(frame.kind, protocol::REQ_SUBSCRIBE);
    let req = protocol::decode_subscribe_request(&frame.payload).unwrap();
    (frame.req_id, req.heartbeat_ms)
}

fn ack(stream: &mut TcpStream, handle: u32, granted_ms: Option<u32>) {
    let payload = protocol::encode_subscribed_payload(granted_ms);
    wire_sync::write_frame(stream, handle, protocol::RESP_SUBSCRIBED, &payload).unwrap();
}

fn heartbeat(stream: &mut TcpStream) {
    wire_sync::write_frame(stream, 0, protocol::RESP_HEARTBEAT, &[]).unwrap();
}

fn event_payload(id: u64) -> Vec<u8> {
    let we = WireEvent {
        v: protocol::EVENT_FORMAT_TAG.to_string(),
        kind: "create".to_string(),
        type_name: "User".to_string(),
        id: id.to_string(),
        version: "1".to_string(),
        fields: None,
        origin: None,
        edge: None,
    };
    serde_json::to_vec(&we).unwrap()
}

fn config_with_heartbeat(ms: u64) -> ClientConfig {
    ClientConfig {
        subscription_heartbeat: Some(Duration::from_millis(ms)),
        ..ClientConfig::default()
    }
}

/// A mock that acks with a 100 ms grant and then stays silent with the socket
/// open (a half-open connection, as the client sees it) until told to stop.
fn spawn_silent_server() -> (SocketAddr, JoinHandle<()>, mpsc::Sender<()>) {
    let (stop_tx, stop_rx) = mpsc::channel::<()>();
    let (addr, handle) = spawn_sub_server(move |mut sub| {
        let (h, _) = read_subscribe(&mut sub);
        ack(&mut sub, h, Some(100));
        let _ = stop_rx.recv_timeout(Duration::from_secs(10));
    });
    (addr, handle, stop_tx)
}

#[tokio::test]
async fn heartbeats_keep_a_quiet_subscription_alive() {
    let (addr, handle) = spawn_sub_server(|mut sub| {
        let (h, asked) = read_subscribe(&mut sub);
        assert_eq!(asked, Some(100));
        ack(&mut sub, h, Some(100));
        for _ in 0..10 {
            thread::sleep(Duration::from_millis(80));
            heartbeat(&mut sub);
        }
        wire_sync::write_frame(&mut sub, h, protocol::RESP_EVENT, &event_payload(7)).unwrap();
        thread::sleep(Duration::from_millis(50));
    });
    let client = AsyncClient::connect_with(addr, &config_with_heartbeat(100)).await.unwrap();
    let mut sub = client.subscribe(SubscriptionFilter::all()).await.unwrap();
    assert_eq!(sub.heartbeat_interval(), Some(Duration::from_millis(100)));
    match sub.next().await.unwrap().unwrap() {
        Notification::Change(c) => assert_eq!(c.id, 7),
        other => panic!("expected the event, got {other:?}"),
    }
    handle.join().unwrap();
}

#[tokio::test]
async fn a_silent_peer_fails_next_event_within_the_deadline() {
    let (addr, handle, stop) = spawn_silent_server();
    let client = AsyncClient::connect_with(addr, &config_with_heartbeat(100)).await.unwrap();
    let mut sub = client.subscribe(SubscriptionFilter::all()).await.unwrap();
    let started = Instant::now();
    let err = sub.next_event().await.unwrap_err();
    let waited = started.elapsed();
    assert!(matches!(err, Error::HeartbeatTimeout(d) if d == Duration::from_millis(300)), "{err:?}");
    assert!(waited >= Duration::from_millis(250), "gave up too early: {waited:?}");
    assert!(waited < Duration::from_secs(3), "gave up too late: {waited:?}");
    assert!(matches!(sub.next_event().await, Err(Error::Closed)));
    stop.send(()).unwrap();
    handle.join().unwrap();
}

#[tokio::test]
async fn a_silent_peer_ends_the_stream_once() {
    let (addr, handle, stop) = spawn_silent_server();
    let client = AsyncClient::connect_with(addr, &config_with_heartbeat(100)).await.unwrap();
    let mut sub = client.subscribe(SubscriptionFilter::all()).await.unwrap();
    let err = tokio::time::timeout(Duration::from_secs(3), sub.next())
        .await
        .expect("the stream must not hang on a silent peer")
        .expect("the timeout surfaces as an item")
        .unwrap_err();
    assert!(matches!(err, Error::HeartbeatTimeout(_)), "{err:?}");
    assert!(sub.next().await.is_none(), "terminal: the stream is done");
    stop.send(()).unwrap();
    handle.join().unwrap();
}

#[tokio::test]
async fn an_old_server_rejects_the_flag_and_the_client_falls_back() {
    let (addr, handle) = spawn_sub_server(|mut sub| {
        let first = wire_sync::read_frame(&mut sub).unwrap();
        assert!(protocol::decode_subscribe_request(&first.payload).unwrap().heartbeat_ms.is_some());
        let msg = protocol::encode_error_payload("decode: subscribe: reserved flag bits set");
        wire_sync::write_frame(&mut sub, first.req_id, protocol::RESP_ERROR, &msg).unwrap();
        let (h, asked) = read_subscribe(&mut sub);
        assert_eq!(asked, None, "the retry must be a plain subscribe");
        ack(&mut sub, h, None);
        wire_sync::write_frame(&mut sub, h, protocol::RESP_EVENT, &event_payload(9)).unwrap();
    });
    let client = AsyncClient::connect(addr).await.unwrap();
    let mut sub = client.subscribe(SubscriptionFilter::all()).await.unwrap();
    assert_eq!(sub.heartbeat_interval(), None);
    assert!(matches!(sub.next_event().await.unwrap(), Notification::Change(c) if c.id == 9));
    handle.join().unwrap();
}

#[tokio::test]
async fn the_subscribe_ack_read_honours_read_timeout() {
    let (stop_tx, stop_rx) = mpsc::channel::<()>();
    let (addr, handle) = spawn_sub_server(move |mut sub| {
        let _ = read_subscribe(&mut sub);
        let _ = stop_rx.recv_timeout(Duration::from_secs(10));
    });
    let config = ClientConfig {
        read_timeout: Some(Duration::from_millis(200)),
        ..ClientConfig::default()
    };
    let client = AsyncClient::connect_with(addr, &config).await.unwrap();
    let started = Instant::now();
    let err = client.subscribe(SubscriptionFilter::all()).await.unwrap_err();
    assert!(matches!(err, Error::Io(_)), "{err:?}");
    assert!(started.elapsed() < Duration::from_secs(3), "ack read was unbounded");
    stop_tx.send(()).unwrap();
    handle.join().unwrap();
}

#[tokio::test]
async fn unsubscribe_skips_heartbeats_while_draining() {
    let (addr, handle) = spawn_sub_server(|mut sub| {
        let (h, _) = read_subscribe(&mut sub);
        ack(&mut sub, h, Some(100));
        let unsub = wire_sync::read_frame(&mut sub).unwrap();
        assert_eq!(unsub.kind, protocol::REQ_UNSUBSCRIBE);
        heartbeat(&mut sub);
        wire_sync::write_frame(&mut sub, unsub.req_id, protocol::RESP_DONE, &[]).unwrap();
    });
    let client = AsyncClient::connect_with(addr, &config_with_heartbeat(100)).await.unwrap();
    let sub = client.subscribe(SubscriptionFilter::all()).await.unwrap();
    sub.unsubscribe().await.unwrap();
    handle.join().unwrap();
}
