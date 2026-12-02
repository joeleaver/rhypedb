//! Write-origin request frames: `QueryWithOrigin` (`0x09`) and
//! `ExecuteWithOrigin` (`0x0A`).
//!
//! A write origin is an opaque, caller-chosen `u64` that the server stamps on
//! every change event a statement's writes produce — exactly what the engine's
//! `create_with_origin` / `update_with_origin` / `delete_with_origin` verbs do
//! in process. A subscriber that also writes in reaction to the feed tags its
//! own writes with an origin and drops events carrying it
//! (`SubscriptionFilter::excluding_origin`), so it never reacts to itself.
//!
//! The origin is a **loop-breaker tag, not an identity**: any client may send
//! any value, so it must never be used for authorization or auditing.
//!
//! The tag is carried **per request**, not per connection, so one connection
//! can serve tagged and untagged writers alike. The frames are new request
//! kinds rather than a change to `Query`/`Execute`, so old clients and old
//! frames are untouched; an old server answers them with its
//! unknown-request-type `Error`. The `encode_*_request` helpers therefore send
//! the plain `Query`/`Execute` frame when there is no origin, so an untagged
//! request works against any server.
//!
//! ```text
//! QueryWithOrigin   [origin: u64 BE][q_len: u32 BE][utf8 query]
//! ExecuteWithOrigin [origin: u64 BE][stmt_id: u64 BE]
//! ```
//!
//! Both decoders are strict: truncation and trailing bytes are errors.

use std::io;

use super::{
    decode_execute_payload, decode_query_payload, encode_execute_payload, encode_query_payload,
    REQ_EXECUTE, REQ_QUERY,
};

/// Run a query whose writes are tagged with a write origin. Payload =
/// `[origin: u64 BE][q_len: u32 BE][utf8 query]`; replies exactly like `Query`.
pub const REQ_QUERY_WITH_ORIGIN: u8 = 0x09;
/// Run a prepared statement whose writes are tagged with a write origin.
/// Payload = `[origin: u64 BE][stmt_id: u64 BE]`; replies exactly like `Execute`.
pub const REQ_EXECUTE_WITH_ORIGIN: u8 = 0x0A;

fn invalid(msg: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

/// Split the leading `[origin: u64 BE]` off a with-origin payload.
fn split_origin<'a>(data: &'a [u8], what: &str) -> io::Result<(u64, &'a [u8])> {
    let Some((origin, rest)) = data.split_first_chunk::<8>() else {
        return Err(invalid(format!("{what}: origin missing")));
    };
    Ok((u64::from_be_bytes(*origin), rest))
}

/// Encode a `QueryWithOrigin` payload: `[origin: u64 BE][q_len: u32 BE][utf8 query]`.
pub fn encode_query_with_origin_payload(origin: u64, query: &str) -> Vec<u8> {
    let q = query.as_bytes();
    let mut buf = Vec::with_capacity(8 + 4 + q.len());
    buf.extend_from_slice(&origin.to_be_bytes());
    buf.extend_from_slice(&(q.len() as u32).to_be_bytes());
    buf.extend_from_slice(q);
    buf
}

/// Decode a `QueryWithOrigin` payload into `(origin, query)`.
pub fn decode_query_with_origin_payload(data: &[u8]) -> io::Result<(u64, String)> {
    let (origin, rest) = split_origin(data, "query with origin")?;
    let query = decode_query_payload(rest)?;
    if rest.len() != 4 + query.len() {
        return Err(invalid("query with origin: trailing bytes".into()));
    }
    Ok((origin, query))
}

/// Encode an `ExecuteWithOrigin` payload: `[origin: u64 BE][stmt_id: u64 BE]`.
pub fn encode_execute_with_origin_payload(origin: u64, stmt_id: u64) -> Vec<u8> {
    let mut buf = Vec::with_capacity(16);
    buf.extend_from_slice(&origin.to_be_bytes());
    buf.extend_from_slice(&stmt_id.to_be_bytes());
    buf
}

/// Decode an `ExecuteWithOrigin` payload into `(origin, stmt_id)`.
pub fn decode_execute_with_origin_payload(data: &[u8]) -> io::Result<(u64, u64)> {
    let (origin, rest) = split_origin(data, "execute with origin")?;
    let stmt_id = decode_execute_payload(rest)?;
    if rest.len() != 8 {
        return Err(invalid("execute with origin: trailing bytes".into()));
    }
    Ok((origin, stmt_id))
}

/// The request frame `(kind, payload)` that runs `query` with an optional
/// origin: a plain `Query` when `origin` is `None` (so an untagged request
/// works against a server that predates origins), else `QueryWithOrigin`.
pub fn encode_query_request(query: &str, origin: Option<u64>) -> (u8, Vec<u8>) {
    match origin {
        None => (REQ_QUERY, encode_query_payload(query)),
        Some(o) => (REQ_QUERY_WITH_ORIGIN, encode_query_with_origin_payload(o, query)),
    }
}

/// The request frame `(kind, payload)` that runs prepared statement `stmt_id`
/// with an optional origin: a plain `Execute` when `origin` is `None`, else
/// `ExecuteWithOrigin`.
pub fn encode_execute_request(stmt_id: u64, origin: Option<u64>) -> (u8, Vec<u8>) {
    match origin {
        None => (REQ_EXECUTE, encode_execute_payload(stmt_id)),
        Some(o) => (REQ_EXECUTE_WITH_ORIGIN, encode_execute_with_origin_payload(o, stmt_id)),
    }
}

/// Decode the payload of a query-bearing request — `Query` or
/// `QueryWithOrigin` — into `(query, origin)`; `origin` is `None` for a plain
/// `Query`. Any other `kind` is an error.
pub fn decode_query_request(kind: u8, payload: &[u8]) -> io::Result<(String, Option<u64>)> {
    match kind {
        REQ_QUERY => Ok((decode_query_payload(payload)?, None)),
        REQ_QUERY_WITH_ORIGIN => {
            let (origin, query) = decode_query_with_origin_payload(payload)?;
            Ok((query, Some(origin)))
        }
        other => Err(invalid(format!("request type 0x{other:02x} carries no query"))),
    }
}

/// Decode the payload of an execute request — `Execute` or
/// `ExecuteWithOrigin` — into `(stmt_id, origin)`; `origin` is `None` for a
/// plain `Execute`. Any other `kind` is an error.
pub fn decode_execute_request(kind: u8, payload: &[u8]) -> io::Result<(u64, Option<u64>)> {
    match kind {
        REQ_EXECUTE => Ok((decode_execute_payload(payload)?, None)),
        REQ_EXECUTE_WITH_ORIGIN => {
            let (origin, stmt_id) = decode_execute_with_origin_payload(payload)?;
            Ok((stmt_id, Some(origin)))
        }
        other => Err(invalid(format!("request type 0x{other:02x} executes no statement"))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 2^53 + 1: an origin a JS double could not carry.
    const BIG: u64 = 9_007_199_254_740_993;

    #[test]
    fn query_with_origin_round_trips() {
        for (origin, query) in [(0u64, ""), (1, "User.get(1)"), (BIG, "Ünïcode.get(2)"), (u64::MAX, "T")] {
            let payload = encode_query_with_origin_payload(origin, query);
            assert_eq!(&payload[..8], &origin.to_be_bytes(), "origin leads, big-endian");
            assert_eq!(&payload[8..], &encode_query_payload(query)[..], "then a Query payload");
            let back = decode_query_with_origin_payload(&payload).unwrap();
            assert_eq!(back, (origin, query.to_string()));
        }
    }

    #[test]
    fn execute_with_origin_round_trips() {
        for (origin, stmt) in [(0u64, 0u64), (BIG, 1), (u64::MAX, u64::MAX), (7, 42)] {
            let payload = encode_execute_with_origin_payload(origin, stmt);
            assert_eq!(payload.len(), 16);
            assert_eq!(decode_execute_with_origin_payload(&payload).unwrap(), (origin, stmt));
        }
    }

    #[test]
    fn decoders_reject_truncation_and_trailing_bytes() {
        let q = encode_query_with_origin_payload(5, "User.get(1)");
        for cut in [0, 7, 8, 11, q.len() - 1] {
            assert!(decode_query_with_origin_payload(&q[..cut]).is_err(), "cut at {cut}");
        }
        let mut long = q.clone();
        long.push(0);
        assert!(decode_query_with_origin_payload(&long).is_err(), "trailing byte");
        let mut bad_utf8 = encode_query_with_origin_payload(5, "ab");
        let n = bad_utf8.len();
        bad_utf8[n - 1] = 0xFF;
        assert!(decode_query_with_origin_payload(&bad_utf8).is_err(), "invalid utf-8");

        let e = encode_execute_with_origin_payload(5, 6);
        for cut in [0, 7, 8, 15] {
            assert!(decode_execute_with_origin_payload(&e[..cut]).is_err(), "cut at {cut}");
        }
        let mut long = e.clone();
        long.push(0);
        assert!(decode_execute_with_origin_payload(&long).is_err(), "trailing byte");
    }

    #[test]
    fn request_helpers_pick_the_plain_frame_without_an_origin() {
        let (kind, payload) = encode_query_request("User", None);
        assert_eq!((kind, payload), (REQ_QUERY, encode_query_payload("User")));
        let (kind, payload) = encode_query_request("User", Some(BIG));
        assert_eq!(kind, REQ_QUERY_WITH_ORIGIN);
        assert_eq!(decode_query_request(kind, &payload).unwrap(), ("User".into(), Some(BIG)));
        assert_eq!(
            decode_query_request(REQ_QUERY, &encode_query_payload("User")).unwrap(),
            ("User".into(), None)
        );

        let (kind, payload) = encode_execute_request(3, None);
        assert_eq!((kind, payload), (REQ_EXECUTE, encode_execute_payload(3)));
        let (kind, payload) = encode_execute_request(3, Some(BIG));
        assert_eq!(kind, REQ_EXECUTE_WITH_ORIGIN);
        assert_eq!(decode_execute_request(kind, &payload).unwrap(), (3, Some(BIG)));
        assert_eq!(
            decode_execute_request(REQ_EXECUTE, &encode_execute_payload(3)).unwrap(),
            (3, None)
        );
    }

    #[test]
    fn request_decoders_refuse_other_kinds() {
        assert!(decode_query_request(REQ_EXECUTE, &encode_execute_payload(1)).is_err());
        assert!(decode_execute_request(REQ_QUERY, &encode_query_payload("T")).is_err());
    }

    #[test]
    fn new_kinds_do_not_collide_with_existing_ones() {
        use super::super::*;
        let all = [
            REQ_QUERY,
            REQ_PING,
            REQ_VECTOR_BATCH,
            REQ_PREPARE,
            REQ_EXECUTE,
            REQ_SUBSCRIBE,
            REQ_UNSUBSCRIBE,
            REQ_AUTH,
            REQ_QUERY_WITH_ORIGIN,
            REQ_EXECUTE_WITH_ORIGIN,
        ];
        let mut sorted = all.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), all.len(), "request kinds must be distinct");
        assert!(all.iter().all(|k| *k < RESP_OBJECTS), "request kinds stay below 0x80");
    }
}
