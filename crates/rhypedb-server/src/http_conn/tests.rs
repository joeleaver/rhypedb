//! The lingering close (GH #108): a client that is still writing its body
//! when the server answers reads that answer, and the linger stays bounded.

use std::io::{Read, Write};
use std::time::{Duration, Instant};

use axum::Json;
use axum::http::StatusCode;
use axum::routing::post;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

use super::*;

/// Past axum's default 2 MiB body limit, so `Json` answers 413.
const OVERSIZED: usize = 3 << 20;

/// A router with a handler that reads its body (`/json`, under axum's default
/// limit) and one that rejects from the headers alone (`/reject`).
fn router() -> Router {
    Router::new()
        .route("/json", post(|Json(v): Json<serde_json::Value>| async move { Json(v) }))
        .route("/reject", post(|| async { StatusCode::UNAUTHORIZED }))
}

async fn spawn_server(bounds: LingerBounds) -> SocketAddr {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let listener = LingeringListener::with_bounds(listener, bounds);
    tokio::spawn(async move { serve_lingering(listener, router()).await.unwrap() });
    addr
}

/// One HTTP/1.1 response, read off a blocking stream.
struct Reply {
    status: u16,
    /// Header lines, lowercased.
    headers: Vec<String>,
    body: Vec<u8>,
}

impl Reply {
    fn closes(&self) -> bool {
        self.headers.iter().any(|h| h == "connection: close")
    }
}

/// Read one response with a `content-length` body.
fn read_reply(stream: &mut std::net::TcpStream) -> Reply {
    let mut head = Vec::new();
    let mut byte = [0u8; 1];
    while !head.ends_with(b"\r\n\r\n") {
        stream.read_exact(&mut byte).expect("reading the response head");
        head.push(byte[0]);
    }
    let head = String::from_utf8(head).unwrap().to_ascii_lowercase();
    let mut lines = head.split("\r\n").filter(|l| !l.is_empty());
    let status = lines.next().unwrap().split(' ').nth(1).unwrap().parse().unwrap();
    let headers: Vec<String> = lines.map(str::to_owned).collect();
    let len: usize = headers
        .iter()
        .find_map(|h| h.strip_prefix("content-length: "))
        .map_or(0, |n| n.parse().unwrap());
    let mut body = vec![0u8; len];
    stream.read_exact(&mut body).expect("reading the response body");
    Reply { status, headers, body }
}

/// POST `len` bytes to `path`, the way a client that writes its whole body
/// before reading does, but pausing after `first` bytes so the server has
/// answered and shut its side down before the rest is sent. Without the
/// lingering close, that rest meets a reset socket. Then read the reply and
/// check that the server closed cleanly after it.
fn post_with_pause(addr: SocketAddr, path: &str, len: usize, first: usize) -> Reply {
    let mut stream = std::net::TcpStream::connect(addr).unwrap();
    stream.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
    let head = format!(
        "POST {path} HTTP/1.1\r\nhost: test\r\ncontent-type: application/json\r\ncontent-length: {len}\r\n\r\n"
    );
    stream.write_all(head.as_bytes()).unwrap();
    let body = vec![b' '; len];
    stream.write_all(&body[..first]).unwrap();
    std::thread::sleep(Duration::from_millis(300));
    stream.write_all(&body[first..]).expect("the server drains the rest of the body");
    let reply = read_reply(&mut stream);
    let mut rest = Vec::new();
    let n = stream.read_to_end(&mut rest).expect("the server closes with a FIN, not a reset");
    assert_eq!(n, 0, "nothing follows the reply");
    reply
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn oversized_body_reads_its_413() {
    let addr = spawn_server(LingerBounds::default()).await;
    let reply = tokio::task::spawn_blocking(move || {
        post_with_pause(addr, "/json", OVERSIZED, (2 << 20) + (64 << 10))
    })
    .await
    .unwrap();
    assert_eq!(reply.status, 413, "{}", String::from_utf8_lossy(&reply.body));
    assert!(reply.closes(), "{:?}", reply.headers);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rejection_before_reading_reads_its_status() {
    let addr = spawn_server(LingerBounds::default()).await;
    let reply =
        tokio::task::spawn_blocking(move || post_with_pause(addr, "/reject", 1 << 20, 64 << 10))
            .await
            .unwrap();
    assert_eq!(reply.status, 401);
    assert!(reply.closes(), "{:?}", reply.headers);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn read_body_keeps_the_connection_alive() {
    let addr = spawn_server(LingerBounds::default()).await;
    tokio::task::spawn_blocking(move || {
        let mut stream = std::net::TcpStream::connect(addr).unwrap();
        stream.set_read_timeout(Some(Duration::from_secs(20))).unwrap();
        for n in 0..2 {
            let body = format!("[{n}]");
            let req = format!(
                "POST /json HTTP/1.1\r\nhost: test\r\ncontent-type: application/json\r\ncontent-length: {}\r\n\r\n{body}",
                body.len()
            );
            stream.write_all(req.as_bytes()).unwrap();
            let reply = read_reply(&mut stream);
            assert_eq!(reply.status, 200);
            assert_eq!(reply.body, body.as_bytes());
            assert!(!reply.closes(), "a request read to its end keeps the connection: {:?}", reply.headers);
        }
    })
    .await
    .unwrap();
}

/// A connected pair: the server side as a [`LingeringStream`], and the client.
async fn stream_pair(bounds: LingerBounds) -> (LingeringStream, tokio::net::TcpStream) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let client = tokio::net::TcpStream::connect(listener.local_addr().unwrap()).await.unwrap();
    let (server, _) = listener.accept().await.unwrap();
    (LingeringStream::new(server, bounds), client)
}

/// Time `stream`'s shutdown, failing if it takes `limit` or longer.
async fn time_shutdown(stream: &mut LingeringStream, limit: Duration) -> Duration {
    let start = Instant::now();
    tokio::time::timeout(limit, stream.shutdown())
        .await
        .expect("the shutdown is bounded")
        .unwrap();
    start.elapsed()
}

#[tokio::test]
async fn unflagged_shutdown_does_not_linger() {
    let bounds = LingerBounds { timeout: Duration::from_secs(60), max_bytes: usize::MAX };
    let (mut server, mut client) = stream_pair(bounds).await;
    time_shutdown(&mut server, Duration::from_secs(5)).await;
    let mut buf = [0u8; 1];
    assert_eq!(client.read(&mut buf).await.unwrap(), 0, "the client sees the FIN");
}

#[tokio::test]
async fn linger_ends_when_the_client_closes() {
    let bounds = LingerBounds { timeout: Duration::from_secs(60), max_bytes: usize::MAX };
    let (mut server, mut client) = stream_pair(bounds).await;
    server.linger_handle().request();
    let client_task = tokio::spawn(async move {
        let mut buf = [0u8; 1];
        // The server's FIN arrives first; then the client finishes and closes.
        assert_eq!(client.read(&mut buf).await.unwrap(), 0);
        client.write_all(&[7u8; 100_000]).await.unwrap();
        client.shutdown().await.unwrap();
    });
    time_shutdown(&mut server, Duration::from_secs(10)).await;
    client_task.await.unwrap();
}

#[tokio::test]
async fn linger_stops_at_its_timeout() {
    let timeout = Duration::from_millis(200);
    let (mut server, _idle_client) =
        stream_pair(LingerBounds { timeout, max_bytes: usize::MAX }).await;
    server.linger_handle().request();
    let took = time_shutdown(&mut server, Duration::from_secs(10)).await;
    assert!(took >= timeout, "lingered only {took:?}");
}

#[tokio::test]
async fn linger_stops_at_its_byte_cap() {
    let max_bytes = 256 << 10;
    let bounds = LingerBounds { timeout: Duration::from_secs(60), max_bytes };
    let (mut server, mut client) = stream_pair(bounds).await;
    server.linger_handle().request();
    // A client that never stops sending: the cap, not the client, ends the linger.
    let flood = tokio::spawn(async move {
        let chunk = vec![7u8; 64 << 10];
        while client.write_all(&chunk).await.is_ok() {}
    });
    time_shutdown(&mut server, Duration::from_secs(10)).await;
    drop(server);
    tokio::time::timeout(Duration::from_secs(10), flood)
        .await
        .expect("the client's writes fail once the server has closed")
        .unwrap();
}
