//! Subscription heartbeats: how a subscriber tells a quiet subscription from a
//! dead one.
//!
//! A subscription is silent while no change matches its filter, so without
//! heartbeats nothing on the wire separates a healthy, idle feed from a
//! half-open connection (a NAT or firewall dropped the flow, or the peer
//! vanished without a FIN or RST).
//!
//! # Negotiation (opt-in, so old peers see nothing new)
//!
//! - The client sets the `HEARTBEAT` flag (`0x04`) in the `Subscribe` filter and
//!   appends `[heartbeat_ms: u32 BE]`, the interval it asks for (see
//!   [`encode_subscribe_request`](super::encode_subscribe_request)).
//! - The server clamps the request to
//!   [`HEARTBEAT_MIN_MS`]`..=`[`HEARTBEAT_MAX_MS`]. The connection's interval
//!   becomes the smallest one any of its subscriptions asked for, and the
//!   `Subscribed` ack carries it as `[granted_ms: u32 BE]`
//!   ([`encode_subscribed_payload`]). Without the flag the ack stays empty.
//! - While the connection has a live subscription, the server pushes a
//!   [`RESP_HEARTBEAT`] frame (`req_id = 0`, empty payload) every granted
//!   interval, whatever other traffic flows.
//! - The client treats [`HEARTBEAT_MISSES`] intervals with no bytes received as
//!   a dead connection.
//!
//! Back-compat:
//! - An **old client** never sets the flag, so it gets the empty ack and no
//!   heartbeat frames.
//! - An **old server**'s strict filter decoder rejects the unknown flag bit with
//!   an `Error` ([`is_legacy_heartbeat_rejection`]). Nothing was registered, so
//!   the client resends a plain `Subscribe` on the same connection and runs
//!   without heartbeats.

use std::io;

/// Server-PUSHED liveness frame on a subscription connection: `req_id = 0`
/// (it belongs to the connection, not one subscription), empty payload. Only a
/// connection whose client asked for heartbeats ever receives one.
pub const RESP_HEARTBEAT: u8 = 0x8C;

/// The shortest heartbeat interval a server grants, in milliseconds.
pub const HEARTBEAT_MIN_MS: u32 = 100;

/// The longest heartbeat interval a server grants, in milliseconds (10 min).
pub const HEARTBEAT_MAX_MS: u32 = 600_000;

/// How many granted intervals may pass with no bytes received before a client
/// declares the subscription connection dead.
pub const HEARTBEAT_MISSES: u32 = 3;

/// The text an old server's strict filter decoder puts in its `Error` reply when
/// it meets the heartbeat flag. Old servers are frozen, so this text is a fixed
/// fact about them; a server that knows the flag never produces it for bit
/// `0x04`.
const LEGACY_REJECTION: &str = "reserved flag bits set";

/// Clamp a requested interval to what a server grants.
pub fn clamp_heartbeat_ms(requested_ms: u32) -> u32 {
    requested_ms.clamp(HEARTBEAT_MIN_MS, HEARTBEAT_MAX_MS)
}

/// Encode the `Subscribed` ack payload: `[granted_ms: u32 BE]` when the
/// connection heartbeats, empty otherwise.
pub fn encode_subscribed_payload(granted_ms: Option<u32>) -> Vec<u8> {
    granted_ms.map(|ms| ms.to_be_bytes().to_vec()).unwrap_or_default()
}

/// Decode a `Subscribed` ack payload into the granted heartbeat interval in
/// milliseconds. Empty (an old server, or no heartbeat asked for) is `None`.
pub fn decode_subscribed_payload(data: &[u8]) -> io::Result<Option<u32>> {
    match data.len() {
        0 => Ok(None),
        4 => {
            let ms = u32::from_be_bytes(data.try_into().unwrap());
            if ms == 0 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "subscribed: granted heartbeat interval is zero",
                ));
            }
            Ok(Some(ms))
        }
        n => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("subscribed: ack payload is {n} bytes (expected 0 or 4)"),
        )),
    }
}

/// Whether a server's `Error` reply to a heartbeat-flagged `Subscribe` means
/// "this server predates heartbeats" (so the client should resend the
/// subscribe without the flag) rather than a real refusal.
pub fn is_legacy_heartbeat_rejection(error_message: &str) -> bool {
    error_message.contains(LEGACY_REJECTION)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subscribed_payload_roundtrip() {
        assert_eq!(decode_subscribed_payload(&encode_subscribed_payload(None)).unwrap(), None);
        for ms in [1, HEARTBEAT_MIN_MS, 30_000, HEARTBEAT_MAX_MS, u32::MAX] {
            let back = decode_subscribed_payload(&encode_subscribed_payload(Some(ms))).unwrap();
            assert_eq!(back, Some(ms));
        }
    }

    #[test]
    fn subscribed_payload_rejects_bad_shapes() {
        assert!(decode_subscribed_payload(&[0, 0, 0, 0]).is_err(), "zero interval");
        assert!(decode_subscribed_payload(&[0, 1]).is_err(), "short");
        assert!(decode_subscribed_payload(&[0, 0, 0, 1, 0]).is_err(), "long");
    }

    #[test]
    fn clamp_bounds() {
        assert_eq!(clamp_heartbeat_ms(1), HEARTBEAT_MIN_MS);
        assert_eq!(clamp_heartbeat_ms(5_000), 5_000);
        assert_eq!(clamp_heartbeat_ms(u32::MAX), HEARTBEAT_MAX_MS);
    }

    #[test]
    fn legacy_rejection_matches_the_old_decoder_text() {
        // The old server wraps its decoder error as `decode: <msg>`; the decoder's
        // own text for an unknown flag bit is what we match on.
        assert!(is_legacy_heartbeat_rejection("decode: subscribe: reserved flag bits set"));
        assert!(!is_legacy_heartbeat_rejection("subscribe denied by security rules"));
    }
}
