//! Change-event subscriptions over a dedicated connection.
//!
//! A subscription runs on its **own** TCP connection, separate from the
//! [`Client`](crate::Client)'s request/response connection: the server turns a
//! connection that issues `SUBSCRIBE` into a *subscription connection* that
//! rejects queries, so pushed events can never race a query reply. Open one with
//! [`Client::subscribe`](crate::Client::subscribe); it returns a [`Subscription`],
//! a **blocking iterator** of [`Notification`]s.
//!
//! Events are NOTIFICATIONS, not authoritative state: `fields` are best-effort
//! (the `/query` read form — `Bytes` as base64, `DateTime` as RFC 3339, `Json`
//! inline) and a `Delete` carries the deleted object's last-known scalars (only a
//! cascade-deleted edge-only row omits them). A [`Notification::Lagged`] means the
//! server's bounded buffer overflowed (or it is shutting down) and ≥1 event was
//! dropped — reconcile by re-querying current state with the [`Client`](crate::Client).
//!
//! A quiet subscription and a dead one look the same on the wire unless the
//! server heartbeats. So a subscription asks for heartbeats (see
//! [`ClientConfig::subscription_heartbeat`](crate::ClientConfig::subscription_heartbeat)),
//! and when the server grants them, hearing nothing for
//! [`HEARTBEAT_MISSES`](protocol::HEARTBEAT_MISSES) intervals ends the
//! subscription with [`Error::HeartbeatTimeout`].

use std::collections::HashMap;
use std::io;
use std::net::{Shutdown, SocketAddr, TcpStream};
use std::time::Duration;

use rhypedb_wire::protocol::{self, sync as wire_sync, WireEvent};
use rhypedb_subscribe::{ChangeKind, EdgeChange, EdgeOp, SubscriptionFilter};

use crate::config::{self, ClientConfig};
use crate::{server_error, Error, Result};

/// The subscribe frame's `req_id`, which becomes the subscription HANDLE. One
/// subscription per connection, so a fixed handle of 1 is sufficient.
pub(crate) const HANDLE: u32 = 1;

/// What a reply to a `SUBSCRIBE` means.
#[derive(Debug, PartialEq)]
pub(crate) enum Ack {
    /// Subscribed; with the granted heartbeat interval, if the server heartbeats.
    Subscribed(Option<Duration>),
    /// The server predates heartbeats and refused the heartbeat flag; nothing
    /// was registered. Resend the subscribe without asking for heartbeats.
    RetryWithoutHeartbeat,
}

/// Classify the reply to a `SUBSCRIBE` that did (`asked_heartbeat`) or did not
/// ask for heartbeats. Shared by the sync and async handshakes.
pub(crate) fn classify_ack(frame: &protocol::Frame, asked_heartbeat: bool) -> Result<Ack> {
    match frame.kind {
        protocol::RESP_SUBSCRIBED => {
            let granted = protocol::decode_subscribed_payload(&frame.payload)
                .map_err(|e| Error::Deserialize(e.to_string()))?;
            Ok(Ack::Subscribed(
                granted.map(|ms| Duration::from_millis(u64::from(ms))),
            ))
        }
        // An old server replies ERROR to an unknown SUBSCRIBE kind ⇒
        // "subscriptions unsupported"; cap/validation failures land here too.
        // One that knows subscriptions but not heartbeats rejects the flag.
        protocol::RESP_ERROR => match server_error(&frame.payload) {
            Error::Server(msg) if asked_heartbeat && protocol::is_legacy_heartbeat_rejection(&msg) => {
                Ok(Ack::RetryWithoutHeartbeat)
            }
            e => Err(e),
        },
        other => Err(Error::UnexpectedResponse(other)),
    }
}

/// How long a subscription granted `heartbeat` may hear nothing before it
/// declares the connection dead.
pub(crate) fn silence_deadline(heartbeat: Duration) -> Duration {
    heartbeat * protocol::HEARTBEAT_MISSES
}

/// One message delivered over a [`Subscription`].
#[derive(Debug, Clone, PartialEq)]
pub enum Notification {
    /// A change event (create / update / delete).
    Change(ChangeNotification),
    /// The server's bounded per-subscription buffer overflowed and at least one
    /// event was dropped (or the server is shutting down). The subscription is
    /// still live; reconcile by re-querying current state.
    Lagged,
}

/// A single change event. Scalar `fields` are best-effort (see the module docs);
/// re-query via the [`Client`](crate::Client) for authoritative typed state.
#[derive(Debug, Clone, PartialEq)]
pub struct ChangeNotification {
    /// Whether the object was created, updated, or deleted.
    pub kind: ChangeKind,
    /// The object's type name.
    pub type_name: String,
    /// The object id (decoded from the wire's lossless decimal-string form).
    pub id: u64,
    /// The commit version (decoded from the wire's lossless decimal-string form).
    pub version: u64,
    /// The write origin (decoded from the wire's lossless decimal-string form),
    /// or `None` for an untagged write. Observational: use it to recognise a
    /// change this process caused via another (writing) connection.
    pub origin: Option<u64>,
    /// Best-effort scalar fields in the `/query` read form, or `None` for a
    /// cascade-deleted edge-only join row. Large 64-bit values may have lost
    /// precision in transit — re-query for exact values.
    pub fields: Option<HashMap<String, serde_json::Value>>,
    /// The relationship change this event reports — a committed `link` or
    /// `unlink`, delivered as an [`Update`](ChangeKind::Update) whose `fields`
    /// are the object's as of that commit — or `None` for any other event. The
    /// source of the link gets one with its forward field; the target gets one
    /// per `@inverse` field its type declares over the relation. A kind of
    /// relationship change this client does not know (an `op` a newer server
    /// sends) also decodes to `None`: the event is then a plain update, as a
    /// client from before edges sees every edge event.
    pub edge: Option<EdgeChange>,
}

impl ChangeNotification {
    /// Decode a wire event envelope into a typed notification. Shared by the sync
    /// [`Subscription`] and the async subscription (crate-internal).
    pub(crate) fn from_wire(w: WireEvent) -> Result<Self> {
        // Reject an unknown event-envelope version loudly rather than risk
        // misinterpreting a future, differently-shaped format (the `v` tag exists
        // precisely so a consumer can detect the format — see protocol docs).
        if w.v != protocol::EVENT_FORMAT_TAG {
            return Err(Error::Deserialize(format!(
                "unsupported event format tag {:?} (expected {:?}) — upgrade the client",
                w.v,
                protocol::EVENT_FORMAT_TAG
            )));
        }
        let kind = match w.kind.as_str() {
            "create" => ChangeKind::Create,
            "update" => ChangeKind::Update,
            "delete" => ChangeKind::Delete,
            other => return Err(Error::Deserialize(format!("unknown event kind {other:?}"))),
        };
        let id = w
            .id
            .parse::<u64>()
            .map_err(|_| Error::Deserialize(format!("invalid event id {:?}", w.id)))?;
        let version = w
            .version
            .parse::<u64>()
            .map_err(|_| Error::Deserialize(format!("invalid event version {:?}", w.version)))?;
        // Origin is absent for an untagged write; present ⇒ a lossless decimal
        // string, parsed like id/version (a malformed one is a protocol error).
        let origin = match w.origin {
            Some(ref s) => Some(
                s.parse::<u64>()
                    .map_err(|_| Error::Deserialize(format!("invalid event origin {s:?}")))?,
            ),
            None => None,
        };
        let edge = match w.edge {
            Some(e) => edge_from_wire(e)?,
            None => None,
        };
        Ok(ChangeNotification {
            kind,
            type_name: w.type_name,
            id,
            version,
            origin,
            fields: w.fields,
            edge,
        })
    }
}

/// Decode a wire edge descriptor. An `op` this client does not know is
/// `None`, not an error: the envelope's `kind` is still one it knows, so the
/// event stays a usable update (an unknown event kind, by contrast, leaves
/// nothing to deliver). A malformed `peer_id` on a known op is a protocol
/// error.
fn edge_from_wire(e: protocol::WireEdge) -> Result<Option<EdgeChange>> {
    let op = match e.op.as_str() {
        "link" => EdgeOp::Link,
        "unlink" => EdgeOp::Unlink,
        _ => return Ok(None),
    };
    let peer_id = e
        .peer_id
        .parse::<u64>()
        .map_err(|_| Error::Deserialize(format!("invalid edge peer id {:?}", e.peer_id)))?;
    Ok(Some(EdgeChange {
        op,
        field: e.field,
        peer_type: e.peer_type,
        peer_id,
    }))
}

/// A live change-event subscription on a dedicated connection.
///
/// Iterate it (it is an [`Iterator`] of `Result<Notification>`) or call
/// [`next_event`](Self::next_event) directly; both **block** until the next event
/// arrives. The first stream error or end-of-stream surfaces once as a
/// `Some(Err(..))` (then the iterator yields `None`); a malformed *event payload*
/// surfaces as an error but does NOT end the subscription (the framing is intact).
///
/// `Subscription` is `Send`, so move it onto a worker thread. To stop a
/// subscription whose thread is blocked in [`next_event`](Self::next_event),
/// obtain a [`SubscriptionStopper`] first (it can close the connection from
/// another thread).
///
/// Dropping a `Subscription` closes its connection, which the server treats as an
/// implicit unsubscribe — **with one caveat**: a [`SubscriptionStopper`] holds a
/// duplicated socket handle, so if one is still alive the OS keeps the connection
/// open until it too is dropped. For deterministic teardown while a stopper
/// exists, call [`SubscriptionStopper::stop`] (it actively shuts the connection
/// down) or [`unsubscribe`](Self::unsubscribe).
///
/// With a granted heartbeat (see [`heartbeat_interval`](Self::heartbeat_interval)),
/// a connection that stays silent for
/// [`HEARTBEAT_MISSES`](protocol::HEARTBEAT_MISSES) intervals ends the
/// subscription with [`Error::HeartbeatTimeout`]: the connection is presumed
/// dead, so resubscribe and reconcile.
#[derive(Debug)]
pub struct Subscription {
    stream: TcpStream,
    /// The granted heartbeat interval, or `None` when the server does not
    /// heartbeat (none asked for, or a server that predates heartbeats).
    heartbeat: Option<Duration>,
    /// The subscription handle (the `SUBSCRIBE` frame's `req_id`); the server
    /// tags every pushed frame with it and it is the `UNSUBSCRIBE` target.
    handle: u32,
    /// The filter's `exclude_origin`, applied CLIENT-SIDE: the wire subscribe
    /// filter cannot carry it, so `next_event` drops `Change` events whose
    /// `origin` matches, making [`SubscriptionFilter::excluding_origin`] work over
    /// the network too (the server still sends them; they're dropped here).
    exclude_origin: Option<u64>,
    /// Latches once the stream ends (EOF or a terminal error) so the iterator
    /// stops after surfacing the cause exactly once.
    ended: bool,
}

impl Subscription {
    /// Dial a fresh connection, run the `SUBSCRIBE` handshake, and return the
    /// live subscription. (Crate-internal; reached via
    /// [`Client::subscribe`](crate::Client::subscribe).)
    ///
    /// The connection uses `config`'s `connect_timeout`, `keepalive` and
    /// `write_timeout`. Its `read_timeout` bounds only the handshake: afterwards
    /// a read waits for sparse server pushes, bounded by the heartbeat deadline
    /// when the server heartbeats and otherwise not at all (cancel a blocked read
    /// with a [`SubscriptionStopper`]).
    pub(crate) fn open(
        addr: SocketAddr,
        config: &ClientConfig,
        filter: &SubscriptionFilter,
    ) -> Result<Self> {
        let mut stream = config::dial(addr, config)?;
        stream
            .set_write_timeout(config.write_timeout)
            .map_err(Error::Connect)?;
        stream
            .set_read_timeout(config.read_timeout)
            .map_err(Error::Connect)?;
        let heartbeat = handshake(&mut stream, filter, config.heartbeat_request_ms())?;
        // From here on a read is bounded only by the heartbeat deadline. The
        // socket timeout fires when NO bytes arrive for that long, which is the
        // liveness signal we want (any traffic proves the peer alive).
        stream
            .set_read_timeout(heartbeat.map(silence_deadline))
            .map_err(Error::Io)?;
        Ok(Subscription {
            stream,
            heartbeat,
            handle: HANDLE,
            exclude_origin: filter.exclude_origin,
            ended: false,
        })
    }

    /// The heartbeat interval the server granted, or `None` when it does not
    /// heartbeat this subscription (none was asked for, or the server predates
    /// heartbeats, in which case a half-open connection is not detected unless
    /// [`ClientConfig::keepalive`] catches it).
    pub fn heartbeat_interval(&self) -> Option<Duration> {
        self.heartbeat
    }

    /// Map a read error: with heartbeats, a socket read timeout means the
    /// connection went silent past the deadline.
    fn read_error(&self, e: io::Error) -> Error {
        match self.heartbeat {
            Some(hb) if matches!(e.kind(), io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut) => {
                Error::HeartbeatTimeout(silence_deadline(hb))
            }
            _ => Error::Io(e),
        }
    }

    /// Block until the next [`Notification`] arrives.
    ///
    /// This blocks until a server push arrives. With a granted heartbeat it fails
    /// with [`Error::HeartbeatTimeout`] once the connection has been silent for
    /// [`HEARTBEAT_MISSES`](protocol::HEARTBEAT_MISSES) intervals; without one it
    /// can block **indefinitely**. To interrupt a blocked call from another
    /// thread, use a [`SubscriptionStopper`]. Returns [`Error::Io`] on
    /// end-of-stream or a socket error (and latches the subscription ended, as a
    /// heartbeat timeout does); a malformed event payload also returns an error
    /// but leaves the subscription live (framing intact). After the subscription
    /// has ended, returns [`Error::Closed`]. Heartbeat frames are consumed here
    /// and never surface as notifications.
    ///
    /// If the filter set [`excluding_origin`](SubscriptionFilter::excluding_origin),
    /// events whose `origin` matches are dropped here (the server still sends them)
    /// and this blocks until the next non-excluded event.
    pub fn next_event(&mut self) -> Result<Notification> {
        if self.ended {
            return Err(Error::Closed);
        }
        loop {
            let frame = match wire_sync::read_frame(&mut self.stream) {
                Ok(f) => f,
                Err(e) => {
                    self.ended = true;
                    return Err(self.read_error(e));
                }
            };
            match frame.kind {
                protocol::RESP_HEARTBEAT => continue,
                protocol::RESP_EVENT => {
                    // Payload-decode failure (framing intact) → surface but stay live.
                    let wire = protocol::decode_event_payload(&frame.payload).map_err(Error::Io)?;
                    let change = ChangeNotification::from_wire(wire)?;
                    // Client-side loop-breaker: skip our OWN-origin events. The wire
                    // subscribe filter can't carry exclude_origin, so it's applied
                    // here — the server sent the event, we drop it and read the next.
                    if let Some(ex) = self.exclude_origin
                        && change.origin == Some(ex)
                    {
                        continue;
                    }
                    return Ok(Notification::Change(change));
                }
                protocol::RESP_SUBLAGGED => return Ok(Notification::Lagged),
                // Neither is part of the post-subscribe push protocol; treat as terminal.
                protocol::RESP_ERROR => {
                    self.ended = true;
                    return Err(server_error(&frame.payload));
                }
                other => {
                    self.ended = true;
                    return Err(Error::UnexpectedResponse(other));
                }
            }
        }
    }

    /// Get a handle that can stop this subscription from another thread by
    /// closing its connection — unblocking a thread parked in
    /// [`next_event`](Self::next_event) (a closed read ends the iterator) and
    /// prompting the server to unregister the subscription.
    pub fn stopper(&self) -> Result<SubscriptionStopper> {
        Ok(SubscriptionStopper {
            stream: self.stream.try_clone().map_err(Error::Io)?,
        })
    }

    /// Cleanly close the subscription: send `UNSUBSCRIBE`, drain any events the
    /// server had already pushed ahead of the ack, and wait for the `DONE`
    /// acknowledgement. (Dropping the `Subscription` instead just closes the
    /// connection, which the server also treats as an unsubscribe — but without
    /// the explicit ack.)
    ///
    /// Like [`next_event`](Self::next_event), the drain reads block until the
    /// server responds or closes the connection, bounded by the heartbeat
    /// deadline when there is one; on a hung server without heartbeats it blocks
    /// until a [`SubscriptionStopper`] (obtained beforehand) closes the socket.
    pub fn unsubscribe(mut self) -> Result<()> {
        wire_sync::write_frame(
            &mut self.stream,
            self.handle,
            protocol::REQ_UNSUBSCRIBE,
            &protocol::encode_unsubscribe_payload(self.handle),
        )
        .map_err(Error::Io)?;
        // Events queued before the server processed the UNSUBSCRIBE arrive ahead
        // of the DONE ack — discard them until the ack (or an error).
        loop {
            let frame = wire_sync::read_frame(&mut self.stream).map_err(|e| self.read_error(e))?;
            match frame.kind {
                protocol::RESP_DONE => return Ok(()),
                protocol::RESP_EVENT | protocol::RESP_SUBLAGGED | protocol::RESP_HEARTBEAT => continue,
                protocol::RESP_ERROR => return Err(server_error(&frame.payload)),
                other => return Err(Error::UnexpectedResponse(other)),
            }
        }
    }
}

/// Run the `SUBSCRIBE` handshake on a fresh blocking connection, asking for
/// `heartbeat_ms` if set, and return the granted heartbeat. Against a server
/// that predates heartbeats, resend the subscribe without the request (the
/// rejected one registered nothing) and return `None`.
///
/// The ack is guaranteed to precede any event: the server registers the sink
/// and writes `RESP_SUBSCRIBED` within one inbound-frame handler, before it
/// ever drains the event channel.
fn handshake(
    stream: &mut TcpStream,
    filter: &SubscriptionFilter,
    heartbeat_ms: Option<u32>,
) -> Result<Option<Duration>> {
    let mut request = heartbeat_ms;
    loop {
        let payload = protocol::encode_subscribe_request(filter, request);
        wire_sync::write_frame(stream, HANDLE, protocol::REQ_SUBSCRIBE, &payload)
            .map_err(Error::Io)?;
        let frame = wire_sync::read_frame(stream).map_err(Error::Io)?;
        match classify_ack(&frame, request.is_some())? {
            Ack::Subscribed(granted) => return Ok(granted),
            // Only reachable while still asking, so this loops at most twice.
            Ack::RetryWithoutHeartbeat => request = None,
        }
    }
}

impl Iterator for Subscription {
    type Item = Result<Notification>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.ended {
            return None;
        }
        // A terminal result sets `ended`, so the NEXT call returns None; a
        // non-terminal error (bad event payload) leaves `ended` false and the
        // iterator keeps going.
        Some(self.next_event())
    }
}

/// A handle to stop a [`Subscription`] from another thread (see
/// [`Subscription::stopper`]). Closing it shuts down the subscription's
/// connection, so a blocked [`next_event`](Subscription::next_event) returns and
/// the server unregisters the subscription.
#[derive(Debug)]
pub struct SubscriptionStopper {
    stream: TcpStream,
}

impl SubscriptionStopper {
    /// Stop the subscription by closing its connection. Idempotent enough for a
    /// shutdown path: a second call (or a call after the peer already closed)
    /// returns an [`Error::Io`].
    pub fn stop(&self) -> Result<()> {
        self.stream.shutdown(Shutdown::Both).map_err(Error::Io)
    }
}
