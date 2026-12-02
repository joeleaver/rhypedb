//! The head version: [`Client::head_version`] and `AsyncClient::head_version`.
//!
//! See [`Client::head_version`] for what the version means and the ordering
//! guarantees a change-feed consumer relies on.

use rhypedb_wire::protocol;

use crate::{Client, Error, Result, server_error};

/// Turn the reply to a `HeadVersion` request into the version.
fn head_from_reply(frame: &protocol::Frame) -> Result<u64> {
    match frame.kind {
        protocol::RESP_HEAD_VERSION => {
            protocol::decode_head_version_payload(&frame.payload).map_err(Error::Io)
        }
        protocol::RESP_ERROR => Err(server_error(&frame.payload)),
        other => Err(Error::UnexpectedResponse(other)),
    }
}

impl Client {
    /// The database's latest committed version (the "head"): the number every
    /// change event carries as [`ChangeNotification::version`](crate::ChangeNotification::version).
    /// A consumer uses it to line the change feed up with its own reads:
    ///
    /// ```no_run
    /// use rhypedb_client::{Client, Notification, SubscriptionFilter};
    /// let client = Client::connect("127.0.0.1:4201")?;
    /// // 1. Subscribe; `subscribe` returns once the server has acked it.
    /// let feed = client.subscribe(SubscriptionFilter::for_type("User"))?;
    /// // 2. Read the head.
    /// let head = client.head_version()?;
    /// // 3. Read state: it reflects every commit at or below `head`.
    /// let users = client.query("User")?;
    /// // 4. Apply only the events above it; the rest are already in `users`.
    /// for note in feed {
    ///     match note? {
    ///         Notification::Change(c) if c.version <= head => continue,
    ///         Notification::Change(c) => { /* apply c */ }
    ///         Notification::Lagged => { /* events were dropped: re-read */ }
    ///     }
    /// }
    /// # Ok::<(), rhypedb_client::Error>(())
    /// ```
    ///
    /// The server guarantees that a write whose reply has arrived is at or below
    /// any head read sent afterwards, that the head never goes back, and that a
    /// query sent after a head read of `h` observes every commit `<= h` (the
    /// full-text index and vector embeddings, derived after a commit becomes
    /// visible, can briefly trail a commit that was still in flight). Every change
    /// the feed reports that commits above `h` reaches a subscription acked
    /// before the head read, unless a `Lagged` notice says events were dropped.
    /// Events from concurrent commits can arrive out of version order: keep the
    /// highest `version` applied per object rather than trusting arrival order.
    ///
    /// The request is the `HeadVersion` frame (`0x0B`); a server that predates it
    /// answers with an "unknown request type" [`Error::Server`](crate::Error::Server).
    pub fn head_version(&self) -> Result<u64> {
        head_from_reply(&self.round_trip(protocol::REQ_HEAD_VERSION, &[])?)
    }
}

#[cfg(feature = "async")]
impl crate::AsyncClient {
    /// The database's latest committed version. See [`Client::head_version`].
    pub async fn head_version(&self) -> Result<u64> {
        head_from_reply(&self.round_trip(protocol::REQ_HEAD_VERSION, &[]).await?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(kind: u8, payload: Vec<u8>) -> protocol::Frame {
        protocol::Frame { req_id: 1, kind, payload }
    }

    #[test]
    fn reply_decodes_the_version() {
        let reply = frame(protocol::RESP_HEAD_VERSION, protocol::encode_head_version_payload(u64::MAX));
        assert_eq!(head_from_reply(&reply).unwrap(), u64::MAX);
    }

    #[test]
    fn malformed_error_and_unexpected_replies_are_errors() {
        let short = frame(protocol::RESP_HEAD_VERSION, vec![0; 7]);
        assert!(matches!(head_from_reply(&short), Err(Error::Io(_))));
        let err = frame(protocol::RESP_ERROR, protocol::encode_error_payload("unknown request type"));
        assert!(matches!(head_from_reply(&err), Err(Error::Server(m)) if m == "unknown request type"));
        let pong = frame(protocol::RESP_PONG, Vec::new());
        assert!(matches!(head_from_reply(&pong), Err(Error::UnexpectedResponse(k)) if k == protocol::RESP_PONG));
    }
}
