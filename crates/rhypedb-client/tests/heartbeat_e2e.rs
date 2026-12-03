//! Subscription heartbeat tests for the sync client (GH #71), over real TCP
//! sockets against a mock server that speaks the binary protocol via the shared
//! `rhypedb-wire` codecs: the heartbeat request and grant, heartbeats keeping a
//! quiet subscription alive, a silent peer surfacing as
//! [`Error::HeartbeatTimeout`], the old-server fallback, and the handshake's
//! read timeout.

use std::net::{SocketAddr, TcpListener, TcpStream};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use rhypedb_client::{Client, ClientConfig, Error, Notification, SubscriptionFilter};
use rhypedb_wire::protocol::{self, sync as wire_sync, WireEvent};

/// Spawn a mock that accepts the client's (idle) query connection, then the
/// subscription connection, and hands the latter to `script`.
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

/// Read a SUBSCRIBE and return its handle and the heartbeat it asked for.
fn read_subscribe(stream: &mut TcpStream) -> (u32, Option<u32>) {
    let frame = wire_sync::read_frame(stream).unwrap();
    assert_eq!(frame.kind, protocol::REQ_SUBSCRIBE);
    let req = protocol::decode_subscribe_request(&frame.payload).unwrap();
    (frame.req_id, req.heartbeat_ms)
}

/// Ack a subscribe, granting `granted_ms` (or no heartbeat).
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

#[test]
fn default_config_asks_for_the_default_heartbeat() {
    let (addr, handle) = spawn_sub_server(|mut sub| {
        let (h, asked) = read_subscribe(&mut sub);
        assert_eq!(asked, Some(30_000), "default request is 30 s");
        ack(&mut sub, h, asked);
    });
    let client = Client::connect(addr).unwrap();
    let sub = client.subscribe(SubscriptionFilter::all()).unwrap();
    assert_eq!(sub.heartbeat_interval(), Some(Duration::from_secs(30)));
    drop(sub);
    handle.join().unwrap();
}

#[test]
fn heartbeats_keep_a_quiet_subscription_alive_and_are_not_surfaced() {
    // Granted 100 ms ⇒ the client gives up after 300 ms of silence. Heartbeat
    // for well past that, then deliver one event: it must arrive as the FIRST
    // notification (no heartbeat surfaced, no timeout).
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
    let client = Client::connect_with(addr, &config_with_heartbeat(100)).unwrap();
    let mut sub = client.subscribe(SubscriptionFilter::all()).unwrap();
    assert_eq!(sub.heartbeat_interval(), Some(Duration::from_millis(100)));
    match sub.next_event().unwrap() {
        Notification::Change(c) => assert_eq!(c.id, 7),
        other => panic!("expected the event, got {other:?}"),
    }
    handle.join().unwrap();
}

#[test]
fn a_silent_peer_fails_next_event_within_the_deadline() {
    // The mock acks, then goes silent while keeping the socket open — a
    // half-open connection from the client's point of view.
    let (stop_tx, stop_rx) = std::sync::mpsc::channel::<()>();
    let (addr, handle) = spawn_sub_server(move |mut sub| {
        let (h, _) = read_subscribe(&mut sub);
        ack(&mut sub, h, Some(100));
        let _ = stop_rx.recv_timeout(Duration::from_secs(10));
    });
    let client = Client::connect_with(addr, &config_with_heartbeat(100)).unwrap();
    let mut sub = client.subscribe(SubscriptionFilter::all()).unwrap();

    let started = Instant::now();
    let err = sub.next_event().unwrap_err();
    let waited = started.elapsed();
    match err {
        Error::HeartbeatTimeout(d) => assert_eq!(d, Duration::from_millis(300)),
        other => panic!("expected HeartbeatTimeout, got {other:?}"),
    }
    assert!(waited >= Duration::from_millis(250), "gave up too early: {waited:?}");
    assert!(waited < Duration::from_secs(3), "gave up too late: {waited:?}");
    // The timeout is terminal: the iterator is done and next_event is Closed.
    assert!(matches!(sub.next_event(), Err(Error::Closed)));
    assert!(sub.next().is_none());

    stop_tx.send(()).unwrap();
    handle.join().unwrap();
}

#[test]
fn an_old_server_rejects_the_flag_and_the_client_falls_back() {
    // A server that predates heartbeats rejects the flag bit with its strict
    // decoder's error; the client resends a plain subscribe on the same socket.
    let (addr, handle) = spawn_sub_server(|mut sub| {
        let first = wire_sync::read_frame(&mut sub).unwrap();
        let req = protocol::decode_subscribe_request(&first.payload).unwrap();
        assert!(req.heartbeat_ms.is_some(), "first attempt asks for heartbeats");
        let msg = protocol::encode_error_payload("decode: subscribe: reserved flag bits set");
        wire_sync::write_frame(&mut sub, first.req_id, protocol::RESP_ERROR, &msg).unwrap();

        let (h, asked) = read_subscribe(&mut sub);
        assert_eq!(asked, None, "the retry must be a plain subscribe");
        assert_eq!(h, first.req_id, "same handle");
        ack(&mut sub, h, None);
        wire_sync::write_frame(&mut sub, h, protocol::RESP_EVENT, &event_payload(9)).unwrap();
    });
    let client = Client::connect(addr).unwrap();
    let mut sub = client.subscribe(SubscriptionFilter::all()).unwrap();
    assert_eq!(sub.heartbeat_interval(), None);
    assert!(matches!(sub.next_event().unwrap(), Notification::Change(c) if c.id == 9));
    handle.join().unwrap();
}

#[test]
fn a_real_refusal_is_not_retried() {
    let (addr, handle) = spawn_sub_server(|mut sub| {
        let (h, _) = read_subscribe(&mut sub);
        let msg = protocol::encode_error_payload("subscribe denied by security rules");
        wire_sync::write_frame(&mut sub, h, protocol::RESP_ERROR, &msg).unwrap();
        // No second SUBSCRIBE may follow: the client closes instead.
        assert!(wire_sync::read_frame(&mut sub).is_err(), "client must not retry");
    });
    let client = Client::connect(addr).unwrap();
    match client.subscribe(SubscriptionFilter::all()) {
        Err(Error::Server(m)) => assert!(m.contains("denied"), "{m}"),
        other => panic!("expected the server error, got {other:?}"),
    }
    handle.join().unwrap();
}

#[test]
fn no_heartbeat_requested_means_a_plain_subscribe() {
    let (addr, handle) = spawn_sub_server(|mut sub| {
        let frame = wire_sync::read_frame(&mut sub).unwrap();
        // Byte-identical to what an old client sends.
        assert_eq!(frame.payload, protocol::encode_subscribe_filter(&SubscriptionFilter::all()));
        ack(&mut sub, frame.req_id, None);
    });
    let config = ClientConfig {
        subscription_heartbeat: None,
        ..ClientConfig::default()
    };
    let client = Client::connect_with(addr, &config).unwrap();
    let sub = client.subscribe(SubscriptionFilter::all()).unwrap();
    assert_eq!(sub.heartbeat_interval(), None);
    drop(sub);
    handle.join().unwrap();
}

#[test]
fn unsubscribe_skips_heartbeats_while_draining() {
    let (addr, handle) = spawn_sub_server(|mut sub| {
        let (h, _) = read_subscribe(&mut sub);
        ack(&mut sub, h, Some(100));
        let unsub = wire_sync::read_frame(&mut sub).unwrap();
        assert_eq!(unsub.kind, protocol::REQ_UNSUBSCRIBE);
        heartbeat(&mut sub);
        wire_sync::write_frame(&mut sub, unsub.req_id, protocol::RESP_DONE, &[]).unwrap();
    });
    let client = Client::connect_with(addr, &config_with_heartbeat(100)).unwrap();
    let sub = client.subscribe(SubscriptionFilter::all()).unwrap();
    sub.unsubscribe().unwrap();
    handle.join().unwrap();
}

#[test]
fn the_subscribe_ack_read_honours_read_timeout() {
    // The mock reads the SUBSCRIBE and never answers.
    let (stop_tx, stop_rx) = std::sync::mpsc::channel::<()>();
    let (addr, handle) = spawn_sub_server(move |mut sub| {
        let _ = read_subscribe(&mut sub);
        let _ = stop_rx.recv_timeout(Duration::from_secs(10));
    });
    let config = ClientConfig {
        read_timeout: Some(Duration::from_millis(200)),
        ..ClientConfig::default()
    };
    let client = Client::connect_with(addr, &config).unwrap();
    let started = Instant::now();
    let err = client.subscribe(SubscriptionFilter::all()).unwrap_err();
    assert!(matches!(err, Error::Io(_)), "{err:?}");
    assert!(started.elapsed() < Duration::from_secs(3), "ack read was unbounded");
    stop_tx.send(()).unwrap();
    handle.join().unwrap();
}
