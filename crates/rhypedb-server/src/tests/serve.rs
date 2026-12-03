//! Graceful shutdown: the memtable flush and closing idle connections.

use super::*;

fn count_ssts(dir: &std::path::Path) -> usize {
    std::fs::read_dir(dir)
        .map(|rd| {
            rd.filter_map(|e| e.ok())
                .filter(|e| e.path().extension().is_some_and(|x| x == "sst"))
                .count()
        })
        .unwrap_or(0)
}

/// A shutdown signal must drain and then flush the active memtable to an SST,
/// so the next cold-start replays an empty WAL instead of being SIGKILLed
/// mid-request with the memtable un-persisted.
#[tokio::test]
async fn graceful_shutdown_flushes_memtable() {
    use std::time::Duration;

    let state = test_state();
    let sst_dir = state.data_dir.join("sst");
    let before = count_ssts(&sst_dir);

    // Write a row so the active memtable is non-empty — flush is a no-op on an
    // empty memtable, so without this the test would prove nothing.
    execute_query(&state, r#"User.create({ name: "Persist", age: 7 })"#, &rhypedb_authz::Principal::anonymous()).unwrap();

    // Ephemeral ports so the test never collides with a fixed bind.
    let http_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let tcp_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let app = Router::new()
        .route("/health", get(handle_health))
        .with_state(state.clone());

    // Drive shutdown with our own oneshot instead of a real SIGTERM.
    let (tx, rx) = tokio::sync::oneshot::channel::<()>();
    let serve_task = tokio::spawn(serve(
        state.clone(),
        app,
        http_listener,
        tcp_listener,
        async move {
            let _ = rx.await;
        },
    ));

    // Trigger graceful shutdown; serve() should drain, flush, and return.
    tx.send(()).unwrap();
    tokio::time::timeout(Duration::from_secs(10), serve_task)
        .await
        .expect("serve did not shut down within 10s")
        .expect("serve task panicked");

    let after = count_ssts(&sst_dir);
    assert!(
        after > before,
        "graceful shutdown should flush the memtable to a new SST (before={before}, after={after})"
    );
}

/// An idle binary-protocol connection (the common pooled/keep-alive case) must
/// close promptly when shutdown fires, rather than blocking on `read_frame`
/// and holding the drain open for the full timeout.
#[tokio::test]
async fn idle_tcp_connection_closes_on_shutdown() {
    use std::time::Duration;

    let state = test_state();
    let (mut client, server) = duplex(4096);
    let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);

    let handler = tokio::spawn(async move {
        let (read, write) = tokio::io::split(server);
        let mut reader = tokio::io::BufReader::new(read);
        let mut writer = tokio::io::BufWriter::new(write);
        handle_connection_stream(&mut reader, &mut writer, state, shutdown_rx).await;
    });

    // Prove the connection is live, then leave it idle (send no more frames).
    protocol::write_frame(&mut client, 1, protocol::REQ_PING, &[]).await.unwrap();
    let resp = protocol::read_frame(&mut client).await.unwrap();
    assert_eq!(resp.kind, protocol::RESP_PONG);

    // Shutdown must close the idle connection without waiting on a next frame.
    shutdown_tx.send(true).unwrap();
    tokio::time::timeout(Duration::from_secs(5), handler)
        .await
        .expect("idle connection did not close promptly on shutdown")
        .expect("connection handler panicked");

    drop(client);
}
