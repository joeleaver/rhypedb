//! The head-version frames: `HeadVersion` (`0x0B`) and its reply
//! `HeadVersion` (`0x8B`).
//!
//! The head version is the database's latest **committed** version: the
//! number the change feed puts in every event's `version` (`ChangeEvent::version`),
//! and what an embedded caller reads with `Database::head_version()`. Version
//! `0` means nothing has been committed yet; every commit takes a larger one.
//!
//! It lets a network consumer line up the change feed with its own reads:
//!
//! 1. **Subscribe** and wait for the `Subscribed` ack.
//! 2. **Read the head**, `h`.
//! 3. **Read** whatever state it needs (on a query connection).
//!
//! Every commit at or below `h` is already reflected in those reads, so the
//! consumer skips events whose `version` is `<= h`. Every change the feed
//! reports that commits above `h` reaches the subscription as an event, or
//! else a `SubLagged` tells it to re-read. (The head also moves past commits
//! that publish no event, such as background derived writes.) Events from
//! concurrent commits can arrive out of version order, so a consumer orders
//! by `version` per object rather than by arrival.
//!
//! What the server guarantees:
//!
//! - **An acknowledged write is at or below the head.** Once the reply to a
//!   write has arrived, a head read sent afterwards returns at least that
//!   write's commit version.
//! - **The head is monotonic.** A later head read never returns a smaller
//!   value.
//! - **Reads issued after a head read see everything up to it.** A query sent
//!   after the reply to a head read of `h` reads every commit `<= h` through
//!   the objects and their scalar, unique and relation indexes. The full-text
//!   index (`.matches`) and vector embeddings (`.similar`) are derived after
//!   the commit becomes visible, so for a commit that was still in flight when
//!   the head was read, those two can briefly trail it.
//!
//! ```text
//! HeadVersion request  (0x0B)  empty payload
//! HeadVersion reply    (0x8B)  [version: u64 BE]
//! ```
//!
//! A new request kind, so old clients and frames are untouched; a server that
//! predates it answers with its unknown-request-type `Error`. Like a query, it
//! is refused on a subscription connection. Both decoders are strict: a
//! non-empty request payload, and a reply that is not exactly eight bytes, are
//! errors.

use std::io;

/// Read the latest committed version. Empty payload; replies `HeadVersion`.
pub const REQ_HEAD_VERSION: u8 = 0x0B;
/// Reply to `HeadVersion`: `[version: u64 BE]`.
pub const RESP_HEAD_VERSION: u8 = 0x8B;

fn invalid(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.to_string())
}

/// Check a `HeadVersion` request payload, which must be empty.
pub fn decode_head_version_request(payload: &[u8]) -> io::Result<()> {
    if payload.is_empty() {
        Ok(())
    } else {
        Err(invalid("head version request: payload must be empty"))
    }
}

/// Append a `HeadVersion` reply payload, `[version: u64 BE]`, to `out`.
pub fn encode_head_version_payload_into(version: u64, out: &mut Vec<u8>) {
    out.extend_from_slice(&version.to_be_bytes());
}

/// Encode a `HeadVersion` reply payload: `[version: u64 BE]`.
pub fn encode_head_version_payload(version: u64) -> Vec<u8> {
    version.to_be_bytes().to_vec()
}

/// Decode a `HeadVersion` reply payload into the version.
pub fn decode_head_version_payload(data: &[u8]) -> io::Result<u64> {
    let bytes: [u8; 8] = data
        .try_into()
        .map_err(|_| invalid("head version reply: expected exactly 8 bytes"))?;
    Ok(u64::from_be_bytes(bytes))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reply_round_trips_big_endian() {
        for v in [0u64, 1, 9_007_199_254_740_993, u64::MAX] {
            let payload = encode_head_version_payload(v);
            assert_eq!(payload, v.to_be_bytes());
            let mut into = vec![0xAA];
            encode_head_version_payload_into(v, &mut into);
            assert_eq!(&into[1..], &payload[..], "appends after existing bytes");
            assert_eq!(decode_head_version_payload(&payload).unwrap(), v);
        }
    }

    #[test]
    fn reply_decoder_rejects_truncation_and_trailing_bytes() {
        let payload = encode_head_version_payload(7);
        for cut in 0..8 {
            assert!(decode_head_version_payload(&payload[..cut]).is_err(), "cut at {cut}");
        }
        let mut long = payload.clone();
        long.push(0);
        assert!(decode_head_version_payload(&long).is_err(), "trailing byte");
    }

    #[test]
    fn request_payload_must_be_empty() {
        assert!(decode_head_version_request(&[]).is_ok());
        assert!(decode_head_version_request(&[0]).is_err());
    }

    #[test]
    fn kinds_do_not_collide_with_existing_frames() {
        use super::super::*;
        let requests = [
            REQ_QUERY, REQ_PING, REQ_VECTOR_BATCH, REQ_PREPARE, REQ_EXECUTE, REQ_SUBSCRIBE,
            REQ_UNSUBSCRIBE, REQ_AUTH, REQ_QUERY_WITH_ORIGIN, REQ_EXECUTE_WITH_ORIGIN,
        ];
        assert!(!requests.contains(&REQ_HEAD_VERSION));
        let responses = [
            RESP_OBJECTS, RESP_SINGLE, RESP_DONE, RESP_ERROR, RESP_PONG, RESP_PREPARED,
            RESP_SUBSCRIBED, RESP_EVENT, RESP_SUBLAGGED, RESP_SCORED, RESP_RERANKED,
        ];
        assert!(!responses.contains(&RESP_HEAD_VERSION));
        assert!(!responses.contains(&RESP_HEARTBEAT));
        assert_ne!(RESP_HEARTBEAT, RESP_HEAD_VERSION);
    }
}
