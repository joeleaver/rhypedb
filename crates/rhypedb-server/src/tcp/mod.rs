//! The binary-protocol TCP transport: one task per connection reads frames,
//! dispatches each request kind, and multiplexes server-pushed change events
//! for the connection's subscriptions onto the same writer.

mod reply;
pub(crate) mod subscriptions;

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use crate::exec::run_query;
use crate::state::AppState;
use crate::{head, protocol};
use reply::write_query_result;
use subscriptions::{
    write_event_push, write_sublagged, ConnEventSink, ConnSubscriptions, ServerPush, SubEntry,
    EVENT_CHANNEL_CAP, MAX_SUBSCRIPTIONS_PER_CONN, MAX_SUBSCRIPTIONS_TOTAL,
};

pub(crate) async fn handle_tcp_connection(
    socket: tokio::net::TcpStream,
    state: Arc<AppState>,
    shutdown: tokio::sync::watch::Receiver<bool>,
) {
    let (read, write) = socket.into_split();
    let mut reader = tokio::io::BufReader::new(read);
    let mut writer = tokio::io::BufWriter::new(write);
    handle_connection_stream(&mut reader, &mut writer, state, shutdown).await;
}

pub(crate) async fn handle_connection_stream<R, W>(
    reader: &mut R,
    writer: &mut W,
    state: Arc<AppState>,
    mut shutdown: tokio::sync::watch::Receiver<bool>,
) where
    R: tokio::io::AsyncRead + Unpin,
    W: tokio::io::AsyncWrite + Unpin,
{
    // Per-connection response buffer. Holds the entire wire frame (header +
    // payload) and gets cleared between responses. Eliminates the per-query
    // `Vec::new()` for the response payload and lets the encode + write
    // collapse to one `write_all` instead of four.
    let mut response_buf: Vec<u8> = Vec::with_capacity(4 * 1024);

    // Cancel-safe inbound framing. The loop's `select!` cancels an in-flight read
    // whenever a push/lag arm wins (they `continue`), so the read MUST survive a
    // dropped future — `FrameReader` keeps partially-read bytes in a task-owned
    // buffer (a plain `read_frame` built on `read_exact` would desync the stream).
    let mut frame_reader = protocol::FrameReader::new();

    // Per-connection prepared statements (Postgres-style session scope): a parsed
    // query pinned by id for this connection, freed when it closes. Lock-free —
    // this task owns the map.
    let mut prepared: HashMap<u64, Arc<rhypedb_query::ast::Query>> = HashMap::new();
    let mut prepared_bytes: usize = 0;
    let mut next_stmt_id: u64 = 1;

    // Subscription state. The hub `Arc` is captured ONCE here: it is preserved
    // across a hot-reload, so subscriptions keep delivering post-reload commits.
    // `event_tx` is the producer side handed (cloned) to each subscription's
    // bounded sink; we retain the original so `event_rx.recv()` never observes a
    // closed channel for the connection's lifetime. `lag_signal` lets a sink wake
    // the writer to emit a `SubLagged` even when no further event arrives.
    let hub = state.db().subscriptions_arc();
    let (event_tx, mut event_rx) = tokio::sync::mpsc::channel::<ServerPush>(EVENT_CHANNEL_CAP);
    let lag_signal = Arc::new(tokio::sync::Notify::new());
    let mut conn_subs = ConnSubscriptions {
        hub: Arc::clone(&hub),
        network_subs: Arc::clone(&state.network_subs),
        subs: HashMap::new(),
    };
    // Once a connection issues a SUBSCRIBE it becomes a "subscription connection"
    // (sticky): the server may PUSH frames at any time, so the simple synchronous
    // request/response arms (query/prepare/execute/vector-batch) are refused to
    // protect a client that does not demultiplex. Run queries on another socket.
    let mut subscription_mode = false;

    // Per-connection verified identity (P4). Anonymous until a REQ_AUTH frame sets it; consulted by
    // every query/subscribe on this connection when a rules program is configured (otherwise unused).
    let mut principal = rhypedb_authz::Principal::anonymous();

    loop {
        // Multiplex three sources on this one task (so whole frames never
        // interleave — only one branch's write runs to completion at a time):
        //   • an inbound client frame,
        //   • a server-pushed change event for one of this connection's subs,
        //   • a lag wake-up (a sub overflowed and must emit `SubLagged`).
        // The push/lag arms `continue`, which CANCELS the in-flight inbound read;
        // `frame_reader` makes that safe by retaining partial bytes across the
        // cancellation. Shutdown is checked at this boundary only: an in-flight
        // request runs to its write before the next loop, so a graceful stop never
        // truncates a response — it stops reading new frames and closes promptly
        // (matching axum's HTTP graceful-shutdown semantics).
        let frame = tokio::select! {
            read = frame_reader.next_frame(reader) => match read {
                Ok(f) => f,
                Err(e) => {
                    if e.kind() != std::io::ErrorKind::UnexpectedEof {
                        eprintln!("tcp read_frame error: {e}");
                    }
                    return;
                }
            },
            maybe_push = event_rx.recv() => {
                if let Some(push) = maybe_push {
                    // Look the handle up fallibly: a push for a just-unsubscribed
                    // handle can still be buffered — drop it silently.
                    if let Some(entry) = conn_subs.subs.get(&push.req_id) {
                        if entry.lagged.swap(false, Ordering::SeqCst)
                            && let Err(e) = write_sublagged(writer, &mut response_buf, push.req_id).await
                        {
                            eprintln!("tcp sublagged write error: {e}");
                            return;
                        }
                        // P4 per-event read authz (P0-DBA-5): a subscription is a standing read, so
                        // only deliver an event whose delivered SNAPSHOT this connection's principal
                        // may READ — else drop it silently (a sub must never leak rows the read rule
                        // denies). Authorizes against the event's own fields (what's delivered), not
                        // a live re-fetch, so authorize-and-deliver stay self-consistent; an edge
                        // event also needs the edge's peer readable (it names it). Runs off the
                        // commit hot path (here at dequeue), not in the sink.
                        if let Some(rules) = &state.rules
                            && !rhypedb_query::authz::change_event_read_allowed(
                                rules,
                                &principal,
                                &push.event,
                            )
                        {
                            continue;
                        }
                        if let Err(e) = write_event_push(
                            writer,
                            &mut response_buf,
                            push.req_id,
                            &push.event,
                            &state.events_dropped,
                        )
                        .await
                        {
                            eprintln!("tcp event write error: {e}");
                            return;
                        }
                    }
                }
                continue;
            }
            _ = lag_signal.notified() => {
                // Flush a SubLagged for every subscription currently flagged —
                // delivered eagerly, NOT piggybacked on a future matching event
                // (which may never come for a deleted/terminal object).
                for (handle, entry) in conn_subs.subs.iter() {
                    if entry.lagged.swap(false, Ordering::SeqCst)
                        && let Err(e) = write_sublagged(writer, &mut response_buf, *handle).await
                    {
                        eprintln!("tcp sublagged write error: {e}");
                        return;
                    }
                }
                continue;
            }
            _ = shutdown.changed() => {
                // Best-effort: tell each live subscriber to reconcile on reconnect
                // (a deploy/scale-to-zero is the most likely time to miss events),
                // then stop. The guard unregisters the subs on return.
                for handle in conn_subs.subs.keys() {
                    let _ = write_sublagged(writer, &mut response_buf, *handle).await;
                }
                return;
            }
        };

        // A subscription connection serves only subscribe/unsubscribe/ping; reject
        // the synchronous request/response kinds so a non-demuxing client never
        // races a push against an expected reply (see the protocol module docs).
        if subscription_mode
            && matches!(
                frame.kind,
                protocol::REQ_QUERY
                    | protocol::REQ_QUERY_WITH_ORIGIN
                    | protocol::REQ_PREPARE
                    | protocol::REQ_EXECUTE
                    | protocol::REQ_EXECUTE_WITH_ORIGIN
                    | protocol::REQ_VECTOR_BATCH
                    | protocol::REQ_HEAD_VERSION
            )
        {
            let msg = "this connection has active subscriptions; open a separate \
                       connection for queries"
                .to_string();
            if let Err(e) = protocol::write_frame_buffered(
                writer,
                &mut response_buf,
                frame.req_id,
                protocol::RESP_ERROR,
                |buf| protocol::encode_error_payload_into(&msg, buf),
            )
            .await
            {
                eprintln!("tcp error write error: {e}");
                return;
            }
            continue;
        }

        match frame.kind {
            protocol::REQ_HEAD_VERSION => {
                if let Err(e) = head::write_tcp_reply(
                    writer,
                    &mut response_buf,
                    frame.req_id,
                    &frame.payload,
                    &state,
                )
                .await
                {
                    eprintln!("tcp head version write error: {e}");
                    return;
                }
            }
            protocol::REQ_PING => {
                if let Err(e) = protocol::write_frame_buffered(
                    writer,
                    &mut response_buf,
                    frame.req_id,
                    protocol::RESP_PONG,
                    |_| {},
                )
                .await
                {
                    eprintln!("tcp pong write error: {e}");
                    return;
                }
            }
            protocol::REQ_AUTH => {
                // P4: authenticate the connection. Payload = the raw UTF-8 JWT. Verify it into a
                // principal (anonymous on ANY failure — bad UTF-8, invalid/expired token, or no
                // verifier configured). A failure resets the connection to anonymous and replies
                // Error; success replies Done. The connection is NEVER closed (the client may retry).
                let token = std::str::from_utf8(&frame.payload)
                    .ok()
                    .map(str::trim)
                    .filter(|t| !t.is_empty());
                principal = state.principal(token);
                let write = if principal.is_authenticated() {
                    protocol::write_frame_buffered(
                        writer,
                        &mut response_buf,
                        frame.req_id,
                        protocol::RESP_DONE,
                        |_| {},
                    )
                    .await
                } else {
                    let msg = "authentication failed";
                    protocol::write_frame_buffered(
                        writer,
                        &mut response_buf,
                        frame.req_id,
                        protocol::RESP_ERROR,
                        |buf| protocol::encode_error_payload_into(msg, buf),
                    )
                    .await
                };
                if let Err(e) = write {
                    eprintln!("tcp auth reply write error: {e}");
                    return;
                }
            }
            protocol::REQ_QUERY | protocol::REQ_QUERY_WITH_ORIGIN => {
                // `QueryWithOrigin` differs only in tagging the statement's writes.
                let (query_text, origin) = match protocol::decode_query_request(frame.kind, &frame.payload) {
                    Ok(decoded) => decoded,
                    Err(e) => {
                        let msg = format!("decode: {e}");
                        let _ = protocol::write_frame_buffered(
                            writer,
                            &mut response_buf,
                            frame.req_id,
                            protocol::RESP_ERROR,
                            |buf| protocol::encode_error_payload_into(&msg, buf),
                        )
                        .await;
                        continue;
                    }
                };

                // Schema-epoch read guard around execute only (see handle_query);
                // released before the frame write, which touches no handle state.
                let response = match state.query_cache.get_or_parse(&query_text) {
                    Ok(query) => run_query(&state, query, principal.clone(), origin)
                        .await
                        .map_err(|e| format!("{e}")),
                    Err(e) => Err(format!("parse error: {e}")),
                };
                if let Err(e) =
                    write_query_result(writer, &mut response_buf, frame.req_id, response).await
                {
                    eprintln!("tcp write_frame error: {e}");
                    return;
                }
            }
            protocol::REQ_PREPARE => {
                let query_text = match protocol::decode_query_payload(&frame.payload) {
                    Ok(q) => q,
                    Err(e) => {
                        let msg = format!("decode: {e}");
                        let _ = protocol::write_frame_buffered(
                            writer,
                            &mut response_buf,
                            frame.req_id,
                            protocol::RESP_ERROR,
                            |buf| protocol::encode_error_payload_into(&msg, buf),
                        )
                        .await;
                        continue;
                    }
                };
                // Parse + cache (reuses the global parsed-query cache), pin under a
                // per-connection id. Bound the registry BOTH by count (map entries)
                // AND by aggregate pinned query-text bytes — the pins are
                // eviction-proof and live until the connection closes, so a count
                // alone (with a 16 MiB max frame) would let a client pin many GiB.
                let cap_error = if prepared.len() >= MAX_PREPARED_PER_CONN {
                    Some(format!(
                        "too many prepared statements on this connection (max {MAX_PREPARED_PER_CONN})"
                    ))
                } else if prepared_bytes.saturating_add(query_text.len()) > MAX_PREPARED_BYTES {
                    Some(format!(
                        "prepared-statement memory limit reached on this connection (max {MAX_PREPARED_BYTES} bytes)"
                    ))
                } else {
                    None
                };
                let write_result = if let Some(msg) = cap_error {
                    protocol::write_frame_buffered(
                        writer,
                        &mut response_buf,
                        frame.req_id,
                        protocol::RESP_ERROR,
                        |buf| protocol::encode_error_payload_into(&msg, buf),
                    )
                    .await
                } else {
                    match state.query_cache.get_or_parse(&query_text) {
                        Ok(query) => {
                            let id = next_stmt_id;
                            next_stmt_id += 1;
                            prepared_bytes += query_text.len();
                            prepared.insert(id, query);
                            protocol::write_frame_buffered(
                                writer,
                                &mut response_buf,
                                frame.req_id,
                                protocol::RESP_PREPARED,
                                |buf| protocol::encode_prepared_payload_into(id, buf),
                            )
                            .await
                        }
                        Err(e) => {
                            let msg = format!("parse error: {e}");
                            protocol::write_frame_buffered(
                                writer,
                                &mut response_buf,
                                frame.req_id,
                                protocol::RESP_ERROR,
                                |buf| protocol::encode_error_payload_into(&msg, buf),
                            )
                            .await
                        }
                    }
                };
                if let Err(e) = write_result {
                    eprintln!("tcp prepare write error: {e}");
                    return;
                }
            }
            protocol::REQ_EXECUTE | protocol::REQ_EXECUTE_WITH_ORIGIN => {
                // The origin is per request: one prepared statement may run tagged and untagged.
                let (stmt_id, origin) = match protocol::decode_execute_request(frame.kind, &frame.payload) {
                    Ok(decoded) => decoded,
                    Err(e) => {
                        let msg = format!("decode: {e}");
                        let _ = protocol::write_frame_buffered(
                            writer,
                            &mut response_buf,
                            frame.req_id,
                            protocol::RESP_ERROR,
                            |buf| protocol::encode_error_payload_into(&msg, buf),
                        )
                        .await;
                        continue;
                    }
                };
                // Clone the Arc so we don't hold the map borrow across the await.
                let response = match prepared.get(&stmt_id).cloned() {
                    Some(query) => run_query(&state, query, principal.clone(), origin)
                        .await
                        .map_err(|e| format!("{e}")),
                    None => Err(format!(
                        "unknown statement id {stmt_id} — prepare it on this connection first"
                    )),
                };
                if let Err(e) =
                    write_query_result(writer, &mut response_buf, frame.req_id, response).await
                {
                    eprintln!("tcp execute write error: {e}");
                    return;
                }
            }
            protocol::REQ_VECTOR_BATCH => {
                // P4: vector-batch ingest is a bulk write of embeddings for arbitrary object ids that
                // does NOT flow through the rules-gated executor and isn't expressible in the rules
                // language — so under a security-rules program it would be an ungated write bypass
                // (a review finding). Refuse it fail-closed when rules are active; the trusted-backend
                // path (rules off) keeps the fast bulk-ingest op.
                let result = if state.rules.is_some() {
                    Err(
                        "vector batch ingest is not permitted while security rules are active \
                         (use the trusted-backend path)"
                            .to_string(),
                    )
                } else {
                    match protocol::decode_vector_batch_payload(&frame.payload) {
                        Ok(batch) => match &state.vectorizer {
                            Some(v) => v
                                .ingest_vectors(&batch.type_name, &batch.field_name, &batch.rows)
                                .map_err(|e| format!("{e}")),
                            None => Err(
                                "server has no vector index (schema declares no Vector field)"
                                    .to_string(),
                            ),
                        },
                        Err(e) => Err(format!("decode: {e}")),
                    }
                };
                let write_result = match result {
                    Ok(_n) => {
                        protocol::write_frame_buffered(
                            writer,
                            &mut response_buf,
                            frame.req_id,
                            protocol::RESP_DONE,
                            |_| {},
                        )
                        .await
                    }
                    Err(msg) => {
                        protocol::write_frame_buffered(
                            writer,
                            &mut response_buf,
                            frame.req_id,
                            protocol::RESP_ERROR,
                            |buf| protocol::encode_error_payload_into(&msg, buf),
                        )
                        .await
                    }
                };
                if let Err(e) = write_result {
                    eprintln!("tcp vector-batch write error: {e}");
                    return;
                }
            }
            protocol::REQ_SUBSCRIBE => {
                // The subscribe frame's req_id is the subscription HANDLE: it tags
                // every pushed Event/SubLagged for this stream and is the target of
                // a later Unsubscribe.
                let handle = frame.req_id;
                let outcome: Result<(), String> = (|| {
                    let filter = protocol::decode_subscribe_filter(&frame.payload)
                        .map_err(|e| format!("decode: {e}"))?;
                    // P4 subscribe authz: gate the `subscribe` op for the target type (P0-DBA-5).
                    // A wildcard (no type) subscription can't be authorized under rules → deny. The
                    // per-event READ filter (at dequeue) still gates every delivered event.
                    if let Some(rules) = &state.rules {
                        let allowed = match filter.type_name.as_deref() {
                            Some(t) => rules
                                .evaluate(
                                    rhypedb_authz::Op::Subscribe,
                                    t,
                                    &principal,
                                    &rhypedb_authz::EmptyResource,
                                )
                                .is_allow(),
                            None => false,
                        };
                        if !allowed {
                            return Err("subscribe denied by security rules".to_string());
                        }
                    }
                    if conn_subs.subs.len() >= MAX_SUBSCRIPTIONS_PER_CONN {
                        return Err(format!(
                            "too many subscriptions on this connection (max {MAX_SUBSCRIPTIONS_PER_CONN})"
                        ));
                    }
                    if conn_subs.subs.contains_key(&handle) {
                        return Err(format!(
                            "subscription handle {handle} already in use on this connection"
                        ));
                    }
                    // Reserve a process-wide slot with a CAS loop so the counter
                    // never exceeds the cap even transiently (a fetch_add-then-back-out
                    // would let `/status` momentarily report a value above the
                    // documented ceiling). Race-safe across connections.
                    let mut cur = state.network_subs.load(Ordering::Acquire);
                    loop {
                        if cur >= MAX_SUBSCRIPTIONS_TOTAL {
                            return Err(format!(
                                "server subscription limit reached (max {MAX_SUBSCRIPTIONS_TOTAL})"
                            ));
                        }
                        match state.network_subs.compare_exchange_weak(
                            cur,
                            cur + 1,
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        ) {
                            Ok(_) => break,
                            Err(actual) => cur = actual,
                        }
                    }
                    let lagged = Arc::new(AtomicBool::new(false));
                    let sink = ConnEventSink {
                        tx: event_tx.clone(),
                        req_id: handle,
                        lagged: Arc::clone(&lagged),
                        lag_signal: Arc::clone(&lag_signal),
                        events_dropped: Arc::clone(&state.events_dropped),
                    };
                    let sub_id = hub.subscribe_sink(filter, Box::new(sink));
                    conn_subs.subs.insert(handle, SubEntry { sub_id, lagged });
                    Ok(())
                })();

                let write_result = match outcome {
                    Ok(()) => {
                        subscription_mode = true;
                        protocol::write_frame_buffered(
                            writer,
                            &mut response_buf,
                            handle,
                            protocol::RESP_SUBSCRIBED,
                            |_| {},
                        )
                        .await
                    }
                    Err(msg) => {
                        protocol::write_frame_buffered(
                            writer,
                            &mut response_buf,
                            handle,
                            protocol::RESP_ERROR,
                            |buf| protocol::encode_error_payload_into(&msg, buf),
                        )
                        .await
                    }
                };
                if let Err(e) = write_result {
                    eprintln!("tcp subscribe write error: {e}");
                    return;
                }
            }
            protocol::REQ_UNSUBSCRIBE => {
                let write_result = match protocol::decode_unsubscribe_payload(&frame.payload) {
                    Ok(target) if conn_subs.remove(target) => {
                        protocol::write_frame_buffered(
                            writer,
                            &mut response_buf,
                            frame.req_id,
                            protocol::RESP_DONE,
                            |_| {},
                        )
                        .await
                    }
                    Ok(target) => {
                        let msg = format!("no active subscription with handle {target}");
                        protocol::write_frame_buffered(
                            writer,
                            &mut response_buf,
                            frame.req_id,
                            protocol::RESP_ERROR,
                            |buf| protocol::encode_error_payload_into(&msg, buf),
                        )
                        .await
                    }
                    Err(e) => {
                        let msg = format!("decode: {e}");
                        protocol::write_frame_buffered(
                            writer,
                            &mut response_buf,
                            frame.req_id,
                            protocol::RESP_ERROR,
                            |buf| protocol::encode_error_payload_into(&msg, buf),
                        )
                        .await
                    }
                };
                if let Err(e) = write_result {
                    eprintln!("tcp unsubscribe write error: {e}");
                    return;
                }
            }
            other => {
                let msg = format!("unknown request type 0x{other:02x}");
                let _ = protocol::write_frame_buffered(
                    writer,
                    &mut response_buf,
                    frame.req_id,
                    protocol::RESP_ERROR,
                    |buf| protocol::encode_error_payload_into(&msg, buf),
                )
                .await;
            }
        }
    }
}

/// Max prepared statements per connection (map-entry count) — generous for the
/// "hot, repeated queries" workload; a connection close frees them all.
const MAX_PREPARED_PER_CONN: usize = 1024;

/// Max aggregate pinned query-TEXT bytes per connection. The honest memory bound:
/// prepared ASTs are eviction-proof and live for the connection, and a single
/// frame can be up to `MAX_FRAME_PAYLOAD` (16 MiB), so the count cap alone would
/// let a client pin many GiB. 1 MiB of query text is far beyond any real working
/// set of hot statements.
const MAX_PREPARED_BYTES: usize = 1024 * 1024;
