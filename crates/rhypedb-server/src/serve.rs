//! Serving the HTTP and binary-TCP listeners, and graceful shutdown.

use std::sync::Arc;

use axum::Router;
use tokio::net::TcpListener;

use crate::state::AppState;
use crate::tcp::handle_tcp_connection;

/// Resolve on the first shutdown signal: SIGTERM (the platform's graceful stop)
/// or SIGINT / Ctrl-C. On non-unix only Ctrl-C is wired. A SIGTERM-handler install
/// failure on unix is fatal: the managed-service stop contract IS SIGTERM, so
/// silently degrading to Ctrl-C-only would kill graceful shutdown on exactly the
/// platform that depends on it — better to fail loud at startup.
pub(crate) async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };

    #[cfg(unix)]
    let terminate = async {
        match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
            Ok(mut sig) => {
                sig.recv().await;
            }
            Err(e) => {
                eprintln!("FATAL: could not install SIGTERM handler: {e}");
                std::process::exit(1);
            }
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {}
        _ = terminate => {}
    }
}

/// Serve the HTTP and binary-TCP listeners until `shutdown` resolves, then stop
/// accepting, drain in-flight requests (bounded by `state.graceful_drain`), and
/// flush the active memtable to an SST so the next cold-start replays an empty WAL.
/// Factored out of [`run`](crate::run) so a test can drive shutdown with its own future
/// instead of a real signal.
///
/// Without this the process is SIGKILLed mid-request on scale-to-zero: committed
/// data is still WAL-durable (no loss), but every restart pays a full WAL replay
/// and the LSM compaction worker never gets to join.
pub(crate) async fn serve(
    state: Arc<AppState>,
    app: Router,
    http_listener: TcpListener,
    tcp_listener: TcpListener,
    shutdown: impl std::future::Future<Output = ()> + Send + 'static,
) {
    // Shutdown timing knobs, resolved from config (Copy, so spawns capture freely).
    let graceful_drain = state.graceful_drain;
    let worker_quiesce_budget = state.worker_quiesce_budget;

    // A single signal flips this watch; both listeners observe it. `watch` retains
    // the latest value, so a receiver that subscribes after the flip still sees it.
    let (shutdown_tx, _) = tokio::sync::watch::channel(false);
    {
        let shutdown_tx = shutdown_tx.clone();
        tokio::spawn(async move {
            shutdown.await;
            eprintln!("shutdown signal received — draining (up to {graceful_drain:?})");
            let _ = shutdown_tx.send(true);
        });
    }

    // HTTP: axum's own graceful shutdown stops accepting and waits for in-flight
    // handlers to finish before the future resolves. A fatal serve error flips the
    // shutdown watch so the whole server drains + flushes + exits (the platform
    // then restarts it) rather than silently running with a dead HTTP listener —
    // the old code `.unwrap()`'d here, crashing the process on the same error.
    // `serve_http` is `axum::serve` plus the lingering close that lets a client
    // read a response sent before its request body was read (GH #108).
    let http_task = {
        let mut rx = shutdown_tx.subscribe();
        let err_tx = shutdown_tx.clone();
        tokio::spawn(async move {
            let signalled = async move {
                let _ = rx.wait_for(|flagged| *flagged).await;
            };
            if let Err(e) = crate::http_conn::serve_http(http_listener, app)
                .with_graceful_shutdown(signalled)
                .await
            {
                eprintln!("http serve error: {e} — initiating shutdown");
                let _ = err_tx.send(true);
            }
        })
    };

    // Binary TCP: select the accept loop against the shutdown watch. On shutdown
    // stop accepting and let in-flight connections finish (bounded by the outer
    // drain timeout below). `conns.join_next()` reaps finished connections so the
    // set can't grow unbounded while accepting.
    let tcp_state = state.clone();
    let mut tcp_shutdown = shutdown_tx.subscribe();
    let tcp_task = tokio::spawn(async move {
        let mut conns = tokio::task::JoinSet::new();
        loop {
            tokio::select! {
                accepted = tcp_listener.accept() => match accepted {
                    Ok((socket, _addr)) => {
                        let conn_state = tcp_state.clone();
                        let conn_shutdown = tcp_shutdown.clone();
                        conns.spawn(async move {
                            handle_tcp_connection(socket, conn_state, conn_shutdown).await;
                        });
                    }
                    Err(e) => {
                        eprintln!("tcp accept error: {e}");
                        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
                    }
                },
                Some(_) = conns.join_next() => {}
                _ = tcp_shutdown.changed() => break,
            }
        }
        // Stop accepting new connections; drain the in-flight ones.
        drop(tcp_listener);
        while conns.join_next().await.is_some() {}
    });

    // Serve until the shutdown signal arrives.
    let _ = shutdown_tx.subscribe().wait_for(|flagged| *flagged).await;

    // Bound the drain so the flush always lands before the platform's SIGKILL.
    let drain = async {
        let _ = http_task.await;
        let _ = tcp_task.await;
    };
    if tokio::time::timeout(graceful_drain, drain).await.is_err() {
        eprintln!("in-flight drain exceeded {graceful_drain:?} — flushing and exiting anyway");
    }

    // Quiesce the vectorizer embed worker BEFORE flushing: stop_worker joins the
    // worker thread, so any in-flight embed batch finishes its store-and-index
    // commit first — closing the claim→store window that would otherwise orphan
    // an embedding on exit — and it saves the HNSW snapshots for a faster
    // cold-start. Those vector commits then land in the flush below. (Engine-
    // internal workers — migration backfill, cover refresh — aren't owned by the
    // server; any in-flight commits of theirs are WAL-durable and replay on
    // restart, so the empty-WAL cold-start is guaranteed for request-path +
    // vectorizer writes and best-effort otherwise.)
    if let Some(vectorizer) = state.vectorizer.clone() {
        let stop = tokio::task::spawn_blocking(move || vectorizer.stop_worker());
        if tokio::time::timeout(worker_quiesce_budget, stop).await.is_err() {
            eprintln!(
                "vectorizer worker did not stop within {worker_quiesce_budget:?}; flushing anyway"
            );
        }
    }

    // Flush the active memtable to an SST. Mirrors /admin/compact: flush() is
    // blocking, so run it on a blocking thread. A flush failure is non-fatal —
    // committed data is WAL-durable and replays on restart.
    let storage = state.db().storage().clone();
    match tokio::task::spawn_blocking(move || storage.flush()).await {
        Ok(Ok(())) => eprintln!("flushed memtable on shutdown; exiting cleanly"),
        Ok(Err(e)) => {
            eprintln!("shutdown flush failed: {e} (data is WAL-durable; restart will replay)")
        }
        Err(e) => eprintln!("shutdown flush task panicked: {e}"),
    }
}
