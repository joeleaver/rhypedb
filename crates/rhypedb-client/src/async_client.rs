//! The native-async client ([`AsyncClient`]) and its subscription stream
//! ([`AsyncSubscription`]), behind the `async` cargo feature.
//!
//! This is a thin async parallel to the synchronous [`Client`](crate::Client):
//! it shares the wire codecs, the typed [`Query`]/[`Row`] surface, the
//! [`QueryResult`] decode, the [`Prepared`] branding, and the [`Notification`]
//! model — only the I/O plumbing (a tokio [`TcpStream`] behind a tokio
//! [`Mutex`](tokio::sync::Mutex), and a [`Stream`] subscription) is distinct. The
//! request/response semantics (one persistent connection; latch-dead on a
//! mid-flight I/O error; per-connection statement ids; one frame per vector
//! batch; a dedicated connection per subscription) are identical to the sync
//! client; see its docs for the rationale.

use std::future::Future;
use std::io;
use std::marker::PhantomData;
use std::net::SocketAddr;
use std::sync::atomic::Ordering;
use std::time::Duration;

use rhypedb_subscribe::SubscriptionFilter;
use rhypedb_wire::protocol;
use serde::de::DeserializeOwned;
use tokio::net::{TcpStream, ToSocketAddrs};
use tokio::sync::Mutex;

use crate::async_subscription::AsyncSubscription;
use crate::config::configure_socket;
use crate::{
    decode_query_frame, server_error, ClientConfig, Error, Page, Prepared, Query, QueryResult,
    Result, Row, NEXT_CLIENT_ID,
};

/// Run `fut`, failing with a `TimedOut` I/O error if `dur` elapses first. `None`
/// means no deadline (await to completion). On timeout the caller treats it like
/// any other I/O error — i.e. it latches the connection dead (a partial
/// read/write may have desynced framing).
pub(crate) async fn with_timeout<F, T>(dur: Option<Duration>, fut: F) -> io::Result<T>
where
    F: Future<Output = io::Result<T>>,
{
    match dur {
        Some(d) => match tokio::time::timeout(d, fut).await {
            Ok(r) => r,
            Err(_elapsed) => Err(io::Error::new(
                io::ErrorKind::TimedOut,
                "operation timed out",
            )),
        },
        None => fut.await,
    }
}

/// Connect a tokio [`TcpStream`], honoring the connect deadline, and apply the
/// socket options every client connection shares (`TCP_NODELAY`, keepalive).
pub(crate) async fn dial<A: ToSocketAddrs>(addr: A, config: &ClientConfig) -> Result<TcpStream> {
    let connect = TcpStream::connect(addr);
    let stream = match config.connect_timeout {
        Some(d) => tokio::time::timeout(d, connect)
            .await
            .map_err(|_elapsed| {
                Error::Connect(io::Error::new(
                    io::ErrorKind::TimedOut,
                    "connect timed out",
                ))
            })?
            .map_err(Error::Connect)?,
        None => connect.await.map_err(Error::Connect)?,
    };
    configure_socket(&stream, config)?;
    Ok(stream)
}

/// One persistent async connection plus its request-id counter. Guarded by the
/// client's tokio mutex; the binary protocol is strictly request/response on a
/// non-subscription connection, so the frame read after a write IS the reply.
struct AsyncConnection {
    stream: TcpStream,
    next_req_id: u32,
    /// Latches once an I/O error interrupts a round-trip (a partial/unread reply
    /// may have desynced framing) so the connection fails fast instead of
    /// risking a mis-correlated reply. Mirrors the sync client.
    dead: bool,
}

impl AsyncConnection {
    /// Send one request frame and read the one reply frame. On any I/O failure
    /// (including a timeout) the connection is marked dead.
    ///
    /// The dead-latch is **pessimistic across the await**: we set `dead` *before*
    /// the round-trip future and clear it only on a fully-completed success. This
    /// is what makes the latch hold under *cancellation* — an async caller can
    /// drop this future mid-flight (`tokio::time::timeout`, `select!`, an aborted
    /// task), and a dropped read is not cancel-safe (it may have consumed part of
    /// the reply from the socket). If we latched only on the `Err` path, a dropped
    /// future would leave `dead == false` with an unread reply tail buffered in
    /// the socket, and the next request would silently mis-correlate that stale
    /// reply (the protocol does not echo a checkable request id). Assuming the
    /// worst across the await closes that hole: a cancelled call leaves the
    /// connection `Closed`, so the next call fails fast — reconnect. (The
    /// synchronous `Client` cannot be cancelled mid-call, so it has no such hole.)
    async fn round_trip(
        &mut self,
        kind: u8,
        payload: &[u8],
        read_timeout: Option<Duration>,
        write_timeout: Option<Duration>,
    ) -> Result<protocol::Frame> {
        if self.dead {
            return Err(Error::Closed);
        }
        let req_id = self.next_req_id;
        self.next_req_id = self.next_req_id.wrapping_add(1);
        // Arm the latch before the await; a dropped/cancelled future then leaves
        // the connection dead. Only a clean, fully-read reply disarms it.
        self.dead = true;
        let result = self
            .do_round_trip(req_id, kind, payload, read_timeout, write_timeout)
            .await;
        if result.is_ok() {
            self.dead = false;
        }
        result
    }

    async fn do_round_trip(
        &mut self,
        req_id: u32,
        kind: u8,
        payload: &[u8],
        read_timeout: Option<Duration>,
        write_timeout: Option<Duration>,
    ) -> Result<protocol::Frame> {
        // Build the whole frame in one buffer → a single write_all (matches the
        // sync client's contiguous `sync::write_frame`).
        let mut buf = Vec::with_capacity(9 + payload.len());
        with_timeout(
            write_timeout,
            protocol::write_frame_buffered(&mut self.stream, &mut buf, req_id, kind, |b| {
                b.extend_from_slice(payload)
            }),
        )
        .await
        .map_err(Error::Io)?;
        with_timeout(read_timeout, protocol::read_frame(&mut self.stream))
            .await
            .map_err(Error::Io)
    }
}

/// A connected async rhypedb client. `Send + Sync` — share it behind an `Arc`;
/// calls serialize on the single underlying connection (held across the await by
/// a tokio mutex). The async parallel to [`Client`](crate::Client) with the same
/// surface; see the module docs.
pub struct AsyncClient {
    conn: Mutex<AsyncConnection>,
    /// This client's brand, stamped into every [`Prepared`] it issues. Drawn from
    /// the same process-global counter as the sync client, so brands never alias.
    client_id: u64,
    /// The resolved server address, so [`subscribe`](Self::subscribe) can dial a
    /// fresh dedicated connection.
    peer_addr: SocketAddr,
    /// The options this client was built with, reused for its subscription
    /// connections.
    config: ClientConfig,
}

impl AsyncClient {
    /// Connect to a rhypedb server's binary TCP port with default options.
    pub async fn connect<A: ToSocketAddrs>(addr: A) -> Result<Self> {
        Self::connect_with(addr, &ClientConfig::default()).await
    }

    /// Connect with explicit [`ClientConfig`] options. (The async client applies
    /// `read_timeout`/`write_timeout` per round-trip via [`tokio::time::timeout`]
    /// rather than as socket options.)
    pub async fn connect_with<A: ToSocketAddrs>(addr: A, config: &ClientConfig) -> Result<Self> {
        let stream = dial(addr, config).await?;
        let peer_addr = stream.peer_addr().map_err(Error::Connect)?;
        Ok(AsyncClient {
            conn: Mutex::new(AsyncConnection {
                stream,
                next_req_id: 1,
                dead: false,
            }),
            client_id: NEXT_CLIENT_ID.fetch_add(1, Ordering::Relaxed),
            peer_addr,
            config: config.clone(),
        })
    }

    /// Liveness check: `PING` → `PONG`.
    pub async fn ping(&self) -> Result<()> {
        let frame = self.round_trip(protocol::REQ_PING, &[]).await?;
        match frame.kind {
            protocol::RESP_PONG => Ok(()),
            protocol::RESP_ERROR => Err(server_error(&frame.payload)),
            other => Err(Error::UnexpectedResponse(other)),
        }
    }

    /// Run a raw query string, returning the untyped [`QueryResult`].
    pub async fn query(&self, query: &str) -> Result<QueryResult> {
        self.run_query(query, None).await
    }

    /// Run a typed [`Query`] and materialize every row into `T`.
    pub async fn fetch<T: DeserializeOwned>(&self, query: &Query<T>) -> Result<Vec<Row<T>>> {
        self.query(query.as_str()).await?.into_typed_rows()
    }

    /// Run a typed [`Query`] and return the first row, if any.
    pub async fn fetch_one<T: DeserializeOwned>(&self, query: &Query<T>) -> Result<Option<Row<T>>> {
        Ok(self.fetch(query).await?.into_iter().next())
    }

    /// Run an ordered [`Query`] and return one page of it with the next
    /// page's cursor. See the sync [`Client::fetch_page`](crate::Client::fetch_page).
    pub async fn fetch_page<T: DeserializeOwned>(&self, query: &Query<T>) -> Result<Page<T>> {
        self.query(query.as_str()).await?.into_typed_page()
    }

    /// Run a typed write that returns the affected object (`create` / `update`,
    /// or a `transaction { ... }` block whose creates and updates return exactly
    /// one object), materializing it into `T`.
    pub async fn create<T: DeserializeOwned>(&self, query: &Query<T>) -> Result<Row<T>> {
        self.query(query.as_str()).await?.into_typed_single()
    }

    /// Run a query for its effect, discarding the result shape (`delete`, `link`,
    /// `unlink`, or a write whose returned object you don't need).
    pub async fn execute<T>(&self, query: &Query<T>) -> Result<QueryResult> {
        self.query(query.as_str()).await
    }

    /// Prepare a typed [`Query`] for repeated execution on this connection (server
    /// parses + caches it, returns a [`Prepared`] handle). See the sync
    /// [`Client::prepare`](crate::Client::prepare) for the semantics — the handle
    /// is branded with this client and valid until it is dropped.
    pub async fn prepare<T>(&self, query: &Query<T>) -> Result<Prepared<T>> {
        let frame = self
            .round_trip(
                protocol::REQ_PREPARE,
                &protocol::encode_prepare_payload(query.as_str()),
            )
            .await?;
        match frame.kind {
            protocol::RESP_PREPARED => {
                let stmt_id =
                    protocol::decode_prepared_payload(&frame.payload).map_err(Error::Io)?;
                Ok(Prepared {
                    stmt_id,
                    client_id: self.client_id,
                    _row: PhantomData,
                })
            }
            protocol::RESP_ERROR => Err(server_error(&frame.payload)),
            other => Err(Error::UnexpectedResponse(other)),
        }
    }

    /// Run a [`Prepared`] statement, returning the untyped [`QueryResult`].
    pub async fn execute_prepared<T>(&self, stmt: &Prepared<T>) -> Result<QueryResult> {
        self.run_prepared(stmt, None).await
    }

    /// Run a [`Prepared`] statement and materialize every row into `T`.
    pub async fn fetch_prepared<T: DeserializeOwned>(
        &self,
        stmt: &Prepared<T>,
    ) -> Result<Vec<Row<T>>> {
        self.execute_prepared(stmt).await?.into_typed_rows()
    }

    /// Run a [`Prepared`] statement and return the first row, if any.
    pub async fn fetch_one_prepared<T: DeserializeOwned>(
        &self,
        stmt: &Prepared<T>,
    ) -> Result<Option<Row<T>>> {
        Ok(self.fetch_prepared(stmt).await?.into_iter().next())
    }

    /// Run a [`Prepared`] write that returns the affected object, materializing it
    /// into `T`.
    pub async fn create_prepared<T: DeserializeOwned>(&self, stmt: &Prepared<T>) -> Result<Row<T>> {
        self.execute_prepared(stmt).await?.into_typed_single()
    }

    /// Bulk-load precomputed vectors into one `Vector` field (one atomic batch per
    /// call, one frame). See the sync
    /// [`Client::ingest_vectors`](crate::Client::ingest_vectors) — returns
    /// [`Error::BatchTooLarge`] (before any write) if the encoded batch would
    /// exceed the protocol frame cap.
    pub async fn ingest_vectors<V: AsRef<[f32]>>(
        &self,
        type_name: &str,
        field_name: &str,
        rows: &[(u64, V)],
    ) -> Result<usize> {
        let payload = protocol::encode_vector_batch_payload(type_name, field_name, rows);
        if payload.len() > protocol::MAX_FRAME_PAYLOAD {
            return Err(Error::BatchTooLarge {
                rows: rows.len(),
                bytes: payload.len(),
            });
        }
        let frame = self.round_trip(protocol::REQ_VECTOR_BATCH, &payload).await?;
        match frame.kind {
            protocol::RESP_DONE => Ok(rows.len()),
            protocol::RESP_ERROR => Err(server_error(&frame.payload)),
            other => Err(Error::UnexpectedResponse(other)),
        }
    }

    /// Open a change-event [`AsyncSubscription`] on a **dedicated** connection to
    /// the same server (independent of this client's query connection — the server
    /// makes a subscribed connection refuse queries). It is a `Stream` of
    /// [`Notification`](crate::Notification)s; reconcile a
    /// [`Notification::Lagged`](crate::Notification::Lagged) by re-querying.
    ///
    /// The subscription connection is dialed to the address this client resolved
    /// to and uses this client's [`ClientConfig`]: the `connect_timeout`, the
    /// `keepalive`, the `write_timeout` for its sends, and the `read_timeout` for
    /// the `SUBSCRIBE` handshake only. Event reads wait for sparse pushes instead,
    /// bounded by the negotiated heartbeat (see
    /// [`ClientConfig::subscription_heartbeat`]). To stop it, stop polling / drop
    /// the stream (drop closes the connection, which the server treats as an
    /// implicit unsubscribe) or call [`AsyncSubscription::unsubscribe`].
    pub async fn subscribe(&self, filter: SubscriptionFilter) -> Result<AsyncSubscription> {
        AsyncSubscription::open(self.peer_addr, &self.config, &filter).await
    }

    /// Round-trip a query, tagged with `origin` when there is one (a plain
    /// `Query` frame when there is not; see the crate's `origin` module).
    pub(crate) async fn run_query(&self, query: &str, origin: Option<u64>) -> Result<QueryResult> {
        let (kind, payload) = protocol::encode_query_request(query, origin);
        decode_query_frame(&self.round_trip(kind, &payload).await?)
    }

    /// Verify a [`Prepared`] belongs to this client (statement ids are
    /// per-connection), then round-trip an `Execute`, tagged with `origin` when
    /// there is one. Branding is checked before any I/O, so a foreign handle
    /// never touches the wire.
    pub(crate) async fn run_prepared<T>(
        &self,
        stmt: &Prepared<T>,
        origin: Option<u64>,
    ) -> Result<QueryResult> {
        if stmt.client_id != self.client_id {
            return Err(Error::ForeignStatement);
        }
        let (kind, payload) = protocol::encode_execute_request(stmt.stmt_id, origin);
        decode_query_frame(&self.round_trip(kind, &payload).await?)
    }

    pub(crate) async fn round_trip(&self, kind: u8, payload: &[u8]) -> Result<protocol::Frame> {
        let mut conn = self.conn.lock().await;
        conn.round_trip(kind, payload, self.config.read_timeout, self.config.write_timeout)
            .await
    }
}
