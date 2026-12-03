#![allow(dead_code)]
//! Binary TCP wire protocol for rhypedb.
//!
//! # Frame format
//!
//! ```text
//! [len: u32 BE]       bytes that follow (req_id + type + payload)
//! [req_id: u32 BE]    request ID (echoed in response)
//! [type: u8]          message type
//! [payload: len-5 bytes]
//! ```
//!
//! # Client request types
//!
//! | byte | name        | payload                                  |
//! |------|-------------|------------------------------------------|
//! | 0x01 | Query       | `[q_len: u32 BE][utf8 query]`            |
//! | 0x02 | Ping        | empty                                    |
//! | 0x03 | VectorBatch | see `decode_vector_batch_payload`        |
//! | 0x04 | Prepare     | `[q_len: u32 BE][utf8 query]` (same as Query) |
//! | 0x05 | Execute     | `[stmt_id: u64 BE]`                      |
//! | 0x06 | Subscribe   | filter (see `decode_subscribe_request`)  |
//! | 0x07 | Unsubscribe | `[sub_req_id: u32 BE]`                    |
//! | 0x08 | Auth        | raw UTF-8 JWT (the whole payload)        |
//! | 0x09 | QueryWithOrigin   | `[origin: u64 BE]` + a Query payload |
//! | 0x0A | ExecuteWithOrigin | `[origin: u64 BE][stmt_id: u64 BE]`  |
//! | 0x0B | HeadVersion       | empty                                |
//! | 0x0C | Transaction       | `[flags: u8][origin?]` + JSON op list (see the [`txn`] module) |
//!
//! `QueryWithOrigin`/`ExecuteWithOrigin` run like `Query`/`Execute` and stamp
//! every change event the statement's writes produce with `origin`, a
//! per-request loop-breaker tag (see the [`origin`] module).
//!
//! `HeadVersion` reads the latest committed version — the number change events
//! carry as `version` — so a subscriber can tell which events its reads already
//! reflect (see the [`head`] module for the ordering guarantees).
//!
//! A `Prepare` parses + caches the query for the LIFETIME OF THE CONNECTION and
//! returns a `Prepared(stmt_id)`; subsequent `Execute(stmt_id)` re-run it with no
//! re-parse and no re-sent query string. Statement IDs are per-connection (like a
//! Postgres session) and are dropped when the connection closes.
//!
//! # Server response types
//!
//! | byte | name      | payload                                            |
//! |------|-----------|----------------------------------------------------|
//! | 0x80 | Objects   | `[count: u32 BE]` then `count` encoded objects     |
//! | 0x81 | Single    | one encoded object                                 |
//! | 0x82 | Done      | empty                                              |
//! | 0x83 | Error     | `[msg_len: u32 BE][utf8 msg]`                      |
//! | 0x84 | Pong      | empty                                              |
//! | 0x85 | Prepared  | `[stmt_id: u64 BE]`                                |
//! | 0x86 | Subscribed| empty, or `[granted_ms: u32 BE]` if a heartbeat was asked for |
//! | 0x87 | Event     | UTF-8 JSON of a `WireEvent` (server-PUSHED)        |
//! | 0x88 | SubLagged | empty (server-PUSHED; see Subscriptions)           |
//! | 0x89 | Scored    | ranked list (see `RESP_SCORED`)                    |
//! | 0x8A | Reranked  | ranked list with rerank scores (see `RESP_RERANKED`) |
//! | 0x8B | HeadVersion | `[version: u64 BE]` (reply to HeadVersion)       |
//! | 0x8C | Heartbeat | empty, `req_id = 0` (server-PUSHED; see the [`heartbeat`] module) |
//! | 0x8D | Transaction | `[version: u64 BE]` + per-op results (see the [`txn`] module) |
//! | 0x8E | Page        | one page of an ordered query and its next cursor (see the [`page`] module) |
//!
//! # Subscriptions (server-initiated pushes)
//!
//! A `Subscribe(req_id=R, filter)` registers a change-event stream on this
//! connection and is acked with `Subscribed` echoing `R`. Thereafter the server
//! PUSHES `Event` / `SubLagged` frames tagged with `req_id=R` — these are
//! **unsolicited**: they may arrive at any time, interleaved with request acks.
//!
//! Therefore a client on a subscribed connection MUST demultiplex frames by
//! **kind first**, never assume "the next frame answers my last request", and
//! route `Event`/`SubLagged` (0x87/0x88) by `req_id` to the originating
//! subscription. To keep the simple synchronous clients safe, a connection that
//! has issued a `Subscribe` becomes a **subscription connection**: it serves
//! only `Subscribe`/`Unsubscribe`/`Ping`, and rejects `Query`/`Prepare`/
//! `Execute` (with or without an origin)/`VectorBatch`/`HeadVersion` with an
//! `Error`. Run queries on a separate connection.
//! A connection that never subscribes NEVER receives a push, so existing
//! request/response clients are unaffected. An old server replies `Error` to a
//! `Subscribe` (unknown kind) — a new client treats that as "subscriptions
//! unsupported".
//!
//! `Unsubscribe(target=R)` removes the subscription whose handle is `R`; it is
//! acked with `Done`. `SubLagged(R)` means the bounded per-connection buffer
//! overflowed and ≥1 event for `R` was dropped — the client must reconcile by
//! re-querying. The server also pushes a best-effort `SubLagged(R)` to each live
//! subscription on graceful shutdown, so a backend reconciles across a deploy.
//!
//! A subscriber may ask for **heartbeats** in its `Subscribe` (an opt-in flag
//! old servers reject, so a client can fall back): the server then pushes a
//! `Heartbeat` (0x8C, `req_id = 0`) every granted interval, and a client that
//! hears nothing for [`HEARTBEAT_MISSES`] intervals knows the connection is
//! dead rather than quiet. See the [`heartbeat`] module.
//!
//! `Event` payload is a format-tagged JSON `WireEvent` (`object_id`/`version` as
//! decimal strings so 64-bit ids survive a JS `JSON.parse`). Its `fields` are
//! **best-effort / a notification**: large 64-bit scalar field values may lose
//! precision in a JS `JSON.parse` — re-query for authoritative state. `Create`,
//! `Update`, AND `Delete` events all carry the object's scalar fields (a `Delete`
//! reports the deleted object's last-known values, so a subscriber learns *which*
//! object — by slug/identifier — went away). The one exception: a cascade-deleted
//! pure edge-only join row (a type with no scalar fields) carries no `fields`.
//! (`Bytes` fields arrive as base64, `DateTime` as RFC 3339, `Json` inline,
//! matching the `/query` read form.)
//! # Object encoding
//!
//! ```text
//! [type_name_len: u16 BE][type_name: utf8]
//! [id: u64 BE]
//! [fields: same format as engine::serialize_fields]
//! ```

use std::io;

#[cfg(feature = "tokio")]
use std::pin::Pin;
#[cfg(feature = "tokio")]
use std::task::{Context, Poll};
#[cfg(feature = "tokio")]
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt, ReadBuf};

pub mod event;
pub use event::{decode_event_payload, encode_event_payload_into, WireEdge, WireEvent};
pub mod objects;
pub use objects::{
    decode_object, decode_objects_payload, decode_reranked_payload, decode_scored_payload,
    decode_single_payload, encode_object, encode_objects_payload, encode_objects_payload_into,
    encode_reranked_payload, encode_reranked_payload_into, encode_scored_payload,
    encode_scored_payload_into, encode_single_payload,
};
pub mod subscribe;
pub use subscribe::{
    decode_subscribe_filter, decode_subscribe_request, decode_unsubscribe_payload,
    encode_subscribe_filter, encode_subscribe_request, encode_unsubscribe_payload,
    SubscribeRequest,
};
pub mod heartbeat;
pub use heartbeat::{
    clamp_heartbeat_ms, decode_subscribed_payload, encode_subscribed_payload,
    is_legacy_heartbeat_rejection, HEARTBEAT_MAX_MS, HEARTBEAT_MIN_MS, HEARTBEAT_MISSES,
    RESP_HEARTBEAT,
};
pub mod vector_batch;
pub use vector_batch::{decode_vector_batch_payload, encode_vector_batch_payload, VectorBatch};
pub mod head;
pub use head::{
    decode_head_version_payload, decode_head_version_request, encode_head_version_payload,
    encode_head_version_payload_into, REQ_HEAD_VERSION, RESP_HEAD_VERSION,
};
pub mod txn;
pub use txn::{
    decode_transaction_request, decode_transaction_result, encode_transaction_request,
    encode_transaction_result_into, is_legacy_transaction_rejection, TxnId, TxnOp, TxnOpResult,
    TxnResult, REQ_TRANSACTION, RESP_TRANSACTION,
};
pub mod page;
pub use page::{decode_page_payload, encode_page_payload_into, RESP_PAGE};
pub mod origin;
pub use origin::{
    decode_execute_request, decode_execute_with_origin_payload, decode_query_request,
    decode_query_with_origin_payload, encode_execute_request, encode_execute_with_origin_payload,
    encode_query_request, encode_query_with_origin_payload, REQ_EXECUTE_WITH_ORIGIN,
    REQ_QUERY_WITH_ORIGIN,
};

/// Maximum payload size per frame (16 MB). Defensive limit to prevent
/// runaway allocations from malformed clients.
pub const MAX_FRAME_PAYLOAD: usize = 16 * 1024 * 1024;

// Request types
pub const REQ_QUERY: u8 = 0x01;
pub const REQ_PING: u8 = 0x02;
/// Bulk ingest of caller-supplied (precomputed) vectors for one Vector field.
pub const REQ_VECTOR_BATCH: u8 = 0x03;
/// Parse + cache a query for the connection's lifetime; replies `Prepared(id)`.
pub const REQ_PREPARE: u8 = 0x04;
/// Run a previously-prepared statement by id; replies like `Query`.
pub const REQ_EXECUTE: u8 = 0x05;
/// Open a change-event subscription on this connection (payload = filter).
/// The frame's `req_id` becomes the subscription handle; replies `Subscribed`.
pub const REQ_SUBSCRIBE: u8 = 0x06;
/// Close a subscription (payload = `[sub_req_id: u32 BE]`); replies `Done`.
pub const REQ_UNSUBSCRIBE: u8 = 0x07;
/// Authenticate this connection (P4). Payload = the raw UTF-8 end-user JWT (the whole payload, no
/// inner length). Sets the connection's verified principal; replies `Done` on success, `Error` on an
/// absent/invalid token (the connection stays open, principal reset to anonymous). Back-compat is
/// free: an old server has no arm for `0x08` and returns the unknown-request-type `Error`, so a new
/// client can detect "auth unsupported"; an old client never sends it and stays anonymous.
pub const REQ_AUTH: u8 = 0x08;

// Response types
pub const RESP_OBJECTS: u8 = 0x80;
pub const RESP_SINGLE: u8 = 0x81;
pub const RESP_DONE: u8 = 0x82;
pub const RESP_ERROR: u8 = 0x83;
pub const RESP_PONG: u8 = 0x84;
/// Reply to `Prepare`: the assigned per-connection statement id.
pub const RESP_PREPARED: u8 = 0x85;
/// Reply to `Subscribe`: ack (empty payload; correlated by the subscribe req_id).
pub const RESP_SUBSCRIBED: u8 = 0x86;
/// Server-PUSHED change event: `req_id` = the subscription handle; payload =
/// UTF-8 JSON of a [`WireEvent`].
pub const RESP_EVENT: u8 = 0x87;
/// Server-PUSHED lag notice: `req_id` = the subscription handle; empty payload.
/// At least one event for that subscription was dropped — reconcile by re-query.
pub const RESP_SUBLAGGED: u8 = 0x88;
/// A RANKED list result (`.matches` / `.similar`): `[count: u32 BE]` then, per
/// row, `[score: f32 BE]` followed by one encoded object. Rows are in rank
/// order. The score's meaning is the step's: BM25 (higher = better) for
/// `.matches`, the index distance under the field's metric (lower = closer)
/// for `.similar`. Back-compat: an old client has no arm for `0x89` and
/// surfaces an unexpected-response error rather than mis-decoding.
pub const RESP_SCORED: u8 = 0x89;
/// A ranked result where at least one row also carries a cross-encoder
/// relevance score: `[count]` then `[score f32 BE][rerank_score f32 BE][object]`
/// per row, `rerank_score` = NaN for a row the cross-encoder did not score.
/// Emitted instead of `RESP_SCORED` only when some row has a rerank score,
/// so a client that predates it keeps decoding every result of a deployment
/// without the cross-encoder.
pub const RESP_RERANKED: u8 = 0x8A;

/// Format tag stamped into every [`WireEvent`] so a consumer can detect the
/// envelope version (mirrors the logical-export `FORMAT_TAG` convention).
pub const EVENT_FORMAT_TAG: &str = "rhypedb-event-v1";

/// A parsed inbound frame.
#[derive(Debug, Clone, PartialEq)]
pub struct Frame {
    pub req_id: u32,
    pub kind: u8,
    pub payload: Vec<u8>,
}

/// Read one frame from an async reader. Returns Err on connection close or
/// malformed framing.
#[cfg(feature = "tokio")]
pub async fn read_frame<R: AsyncReadExt + Unpin>(reader: &mut R) -> io::Result<Frame> {
    let mut len_buf = [0u8; 4];
    reader.read_exact(&mut len_buf).await?;
    let len = u32::from_be_bytes(len_buf) as usize;

    if len < 5 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("frame too small: {len} bytes"),
        ));
    }
    if len > MAX_FRAME_PAYLOAD + 5 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("frame too large: {len} bytes"),
        ));
    }

    let mut body = vec![0u8; len];
    reader.read_exact(&mut body).await?;

    let req_id = u32::from_be_bytes(body[0..4].try_into().unwrap());
    let kind = body[4];
    let payload = body[5..].to_vec();

    Ok(Frame {
        req_id,
        kind,
        payload,
    })
}

/// A **cancellation-safe** inbound frame reader.
///
/// [`read_frame`] is built on `read_exact`, which is NOT cancel-safe: if its
/// future is dropped after it has copied some bytes out of the underlying reader
/// but before completing, those bytes are lost and the stream desyncs. That is
/// fine when the only competing `select!` arm closes the connection, but the
/// subscription connection loop also races server pushes and lag wake-ups that
/// `continue` the loop — so a partially-read inbound control frame must survive a
/// cancelled read.
///
/// `FrameReader` owns a reusable accumulation buffer and parses whole frames out
/// of it. Each await is a single [`AsyncReadExt::read_buf`] (which IS cancel-safe
/// — a dropped poll leaves the buffer untouched), and the bytes read so far live
/// in the task-owned buffer, so dropping a [`FrameReader::next_frame`] future
/// mid-frame loses nothing; the next call resumes. It also tolerates a read that
/// returns more than one frame's worth of bytes (TCP coalescing / read-ahead).
#[cfg(feature = "tokio")]
#[derive(Debug, Default)]
pub struct FrameReader {
    buf: Vec<u8>,
    /// Parse cursor into `buf`; bytes before it are already-returned frames.
    start: usize,
    /// Total bytes ever read from the peer. Lets a caller notice that bytes
    /// arrived even when they did not complete a frame (a liveness deadline
    /// should reset on any traffic, not only on whole frames).
    received: u64,
}

#[cfg(feature = "tokio")]
impl FrameReader {
    pub fn new() -> Self {
        Self {
            buf: Vec::with_capacity(8 * 1024),
            start: 0,
            received: 0,
        }
    }

    /// Total bytes read from the peer so far, whole frames or not.
    pub fn bytes_received(&self) -> u64 {
        self.received
    }

    /// Try to parse one complete frame out of the already-buffered bytes, without
    /// any I/O. Returns `Ok(None)` when more bytes are needed; `Err` on a framing
    /// violation (length out of bounds). Advances the parse cursor on success and
    /// resets the buffer once fully drained. Shared by the async [`next_frame`]
    /// and the poll-based [`poll_next_frame`] so the bounds-checked frame parser
    /// is single-sourced.
    fn try_parse(&mut self) -> io::Result<Option<Frame>> {
        let avail = self.buf.len() - self.start;
        if avail < 4 {
            return Ok(None);
        }
        let off = self.start;
        let len = u32::from_be_bytes(self.buf[off..off + 4].try_into().unwrap()) as usize;
        if len < 5 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("frame too small: {len} bytes"),
            ));
        }
        if len > MAX_FRAME_PAYLOAD + 5 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("frame too large: {len} bytes"),
            ));
        }
        if avail < 4 + len {
            return Ok(None);
        }
        let body = off + 4;
        let req_id = u32::from_be_bytes(self.buf[body..body + 4].try_into().unwrap());
        let kind = self.buf[body + 4];
        let payload = self.buf[body + 5..off + 4 + len].to_vec();
        self.start += 4 + len;
        // Fully drained → reset to keep the buffer from growing.
        if self.start == self.buf.len() {
            self.buf.clear();
            self.start = 0;
        }
        Ok(Some(Frame {
            req_id,
            kind,
            payload,
        }))
    }

    /// Compact the already-consumed prefix so the buffer stays bounded by at most
    /// one in-flight frame (+ any read-ahead) before reading more bytes.
    fn compact(&mut self) {
        if self.start > 0 {
            self.buf.drain(0..self.start);
            self.start = 0;
        }
    }

    /// Read the next complete frame. Cancel-safe across `select!` iterations.
    pub async fn next_frame<R: AsyncReadExt + Unpin>(&mut self, reader: &mut R) -> io::Result<Frame> {
        loop {
            if let Some(frame) = self.try_parse()? {
                return Ok(frame);
            }
            self.compact();
            // Cancel-safe append: a dropped future leaves `buf` untouched.
            let n = reader.read_buf(&mut self.buf).await?;
            self.received += n as u64;
            if n == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "connection closed mid-frame",
                ));
            }
        }
    }

    /// Poll-based counterpart to [`next_frame`], for hand-rolled [`Stream`] /
    /// `poll_*` implementations (e.g. the async client's subscription stream).
    ///
    /// Cancel-safe by construction: buffered bytes live in `self`, and each read
    /// goes through a stack scratch buffer that is only appended to `self.buf`
    /// once `poll_read` reports `Ready(Ok)`, so a `Pending`/dropped poll loses
    /// nothing. EOF mid-frame surfaces as [`io::ErrorKind::UnexpectedEof`].
    ///
    /// [`Stream`]: https://docs.rs/futures-core/latest/futures_core/stream/trait.Stream.html
    pub fn poll_next_frame<R: AsyncRead + Unpin>(
        &mut self,
        cx: &mut Context<'_>,
        reader: &mut R,
    ) -> Poll<io::Result<Frame>> {
        loop {
            match self.try_parse() {
                Ok(Some(frame)) => return Poll::Ready(Ok(frame)),
                Ok(None) => {}
                Err(e) => return Poll::Ready(Err(e)),
            }
            self.compact();
            // Read into a stack scratch buffer; only commit to `self.buf` once the
            // read actually yields bytes, keeping the poll cancel-safe.
            let mut scratch = [0u8; 16 * 1024];
            let mut read_buf = ReadBuf::new(&mut scratch);
            match Pin::new(&mut *reader).poll_read(cx, &mut read_buf) {
                Poll::Ready(Ok(())) => {
                    let filled = read_buf.filled();
                    if filled.is_empty() {
                        return Poll::Ready(Err(io::Error::new(
                            io::ErrorKind::UnexpectedEof,
                            "connection closed mid-frame",
                        )));
                    }
                    self.buf.extend_from_slice(filled);
                    self.received += filled.len() as u64;
                }
                Poll::Ready(Err(e)) => return Poll::Ready(Err(e)),
                Poll::Pending => return Poll::Pending,
            }
        }
    }
}

/// Write one frame to an async writer. Issues 4 successive `write_all` calls
/// which the underlying BufWriter coalesces before flushing.
///
/// Hot callers should prefer `write_frame_buffered` so the entire frame —
/// header + payload — is built in one contiguous buffer and shipped with a
/// single `write_all`, sidestepping the BufWriter's intermediate state
/// machine.
#[cfg(feature = "tokio")]
pub async fn write_frame<W: AsyncWriteExt + Unpin>(
    writer: &mut W,
    req_id: u32,
    kind: u8,
    payload: &[u8],
) -> io::Result<()> {
    let len = (5 + payload.len()) as u32;
    writer.write_all(&len.to_be_bytes()).await?;
    writer.write_all(&req_id.to_be_bytes()).await?;
    writer.write_all(&[kind]).await?;
    writer.write_all(payload).await?;
    writer.flush().await?;
    Ok(())
}

/// Build a complete frame (header + payload) in the provided buffer and ship
/// it with one `write_all` + `flush`. The buffer is reused across responses
/// — caller is responsible for clearing it before the next call. Avoids
/// per-response allocation AND turns the 4-write-all-then-flush sequence
/// into a single syscall path through the BufWriter.
///
/// `payload_builder` writes the response payload (the bytes after the 5-byte
/// header) into the buffer. The header is prepended by this function.
#[cfg(feature = "tokio")]
pub async fn write_frame_buffered<W, F>(
    writer: &mut W,
    buf: &mut Vec<u8>,
    req_id: u32,
    kind: u8,
    payload_builder: F,
) -> io::Result<()>
where
    W: AsyncWriteExt + Unpin,
    F: FnOnce(&mut Vec<u8>),
{
    buf.clear();
    // Frame layout on the wire: [len:4][req_id:4][kind:1][payload].
    // We reserve the 9-byte header up front; once the payload is built we
    // backfill `len` (= 5 + payload_len, matching the existing protocol
    // where the length excludes itself).
    buf.extend_from_slice(&[0u8; 9]);
    payload_builder(buf);

    let payload_len = buf.len() - 9;
    let total_len = (5 + payload_len) as u32;
    buf[0..4].copy_from_slice(&total_len.to_be_bytes());
    buf[4..8].copy_from_slice(&req_id.to_be_bytes());
    buf[8] = kind;

    writer.write_all(buf).await?;
    writer.flush().await?;
    Ok(())
}

/// Blocking frame I/O over `std::io::Read`/`Write`, for the synchronous client.
///
/// Mirrors the async [`read_frame`]/[`write_frame`] byte-for-byte (same
/// `[len:u32][req_id:u32][kind:u8][payload]` layout, same length bounds), but
/// requires no async runtime — a sync client links zero of tokio. Cancellation
/// safety is irrelevant here (a blocking call is never raced by a `select!`), so
/// no sync `FrameReader` is needed.
pub mod sync {
    use super::{Frame, MAX_FRAME_PAYLOAD};
    use std::io::{self, Read, Write};

    /// Read one frame from a blocking reader. Errs on EOF or malformed framing.
    pub fn read_frame<R: Read>(reader: &mut R) -> io::Result<Frame> {
        let mut len_buf = [0u8; 4];
        reader.read_exact(&mut len_buf)?;
        let len = u32::from_be_bytes(len_buf) as usize;

        if len < 5 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("frame too small: {len} bytes"),
            ));
        }
        if len > MAX_FRAME_PAYLOAD + 5 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("frame too large: {len} bytes"),
            ));
        }

        let mut body = vec![0u8; len];
        reader.read_exact(&mut body)?;
        let req_id = u32::from_be_bytes(body[0..4].try_into().unwrap());
        let kind = body[4];
        let payload = body[5..].to_vec();
        Ok(Frame {
            req_id,
            kind,
            payload,
        })
    }

    /// Write one frame to a blocking writer as a single contiguous buffer, then
    /// flush. (Caller should wrap the socket in a `BufWriter` if batching.)
    pub fn write_frame<W: Write>(
        writer: &mut W,
        req_id: u32,
        kind: u8,
        payload: &[u8],
    ) -> io::Result<()> {
        let total_len = (5 + payload.len()) as u32;
        let mut buf = Vec::with_capacity(4 + 5 + payload.len());
        buf.extend_from_slice(&total_len.to_be_bytes());
        buf.extend_from_slice(&req_id.to_be_bytes());
        buf.push(kind);
        buf.extend_from_slice(payload);
        writer.write_all(&buf)?;
        writer.flush()
    }
}

/// Encode a Query request payload: length-prefixed UTF-8.
pub fn encode_query_payload(query: &str) -> Vec<u8> {
    let q_bytes = query.as_bytes();
    let mut buf = Vec::with_capacity(4 + q_bytes.len());
    buf.extend_from_slice(&(q_bytes.len() as u32).to_be_bytes());
    buf.extend_from_slice(q_bytes);
    buf
}

pub fn decode_query_payload(data: &[u8]) -> io::Result<String> {
    if data.len() < 4 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "query length missing"));
    }
    let len = u32::from_be_bytes(data[0..4].try_into().unwrap()) as usize;
    if data.len() < 4 + len {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "query body truncated"));
    }
    std::str::from_utf8(&data[4..4 + len])
        .map(|s| s.to_string())
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("query utf8: {e}")))
}

/// Encode a `Prepare` request payload — identical to a `Query` payload.
pub fn encode_prepare_payload(query: &str) -> Vec<u8> {
    encode_query_payload(query)
}

/// Encode an `Execute` request payload: `[stmt_id: u64 BE]`.
pub fn encode_execute_payload(stmt_id: u64) -> Vec<u8> {
    stmt_id.to_be_bytes().to_vec()
}

/// Decode an `Execute` request payload into the statement id.
pub fn decode_execute_payload(data: &[u8]) -> io::Result<u64> {
    if data.len() < 8 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "execute: statement id missing",
        ));
    }
    Ok(u64::from_be_bytes(data[0..8].try_into().unwrap()))
}

/// Encode a `Prepared` response into a caller-provided buffer: `[stmt_id: u64 BE]`.
pub fn encode_prepared_payload_into(stmt_id: u64, out: &mut Vec<u8>) {
    out.extend_from_slice(&stmt_id.to_be_bytes());
}

/// Encode a `Prepared` response payload: `[stmt_id: u64 BE]`.
pub fn encode_prepared_payload(stmt_id: u64) -> Vec<u8> {
    stmt_id.to_be_bytes().to_vec()
}

/// Decode a `Prepared` response payload into the statement id.
pub fn decode_prepared_payload(data: &[u8]) -> io::Result<u64> {
    if data.len() < 8 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "prepared: statement id missing",
        ));
    }
    Ok(u64::from_be_bytes(data[0..8].try_into().unwrap()))
}

/// Encode an Error response payload: length-prefixed UTF-8 message.
pub fn encode_error_payload(msg: &str) -> Vec<u8> {
    let mut buf = Vec::with_capacity(4 + msg.len());
    encode_error_payload_into(msg, &mut buf);
    buf
}

/// Encode an Error response into a caller-provided buffer.
pub fn encode_error_payload_into(msg: &str, out: &mut Vec<u8>) {
    let bytes = msg.as_bytes();
    out.reserve(4 + bytes.len());
    out.extend_from_slice(&(bytes.len() as u32).to_be_bytes());
    out.extend_from_slice(bytes);
}

/// Decode an Error response payload.
pub fn decode_error_payload(data: &[u8]) -> io::Result<String> {
    if data.len() < 4 {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "error length missing"));
    }
    let len = u32::from_be_bytes(data[0..4].try_into().unwrap()) as usize;
    if data.len() < 4 + len {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "error body truncated"));
    }
    std::str::from_utf8(&data[4..4 + len])
        .map(|s| s.to_string())
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("error utf8: {e}")))
}

#[cfg(test)]
mod tests;
