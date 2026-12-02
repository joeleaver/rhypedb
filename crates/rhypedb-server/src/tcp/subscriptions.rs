//! Subscription transport (binary-protocol SUBSCRIBE/UNSUBSCRIBE + server
//! push): the per-connection bounded event sink, the subscription registry and
//! its cleanup guard, and the push-frame writers.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

use rhypedb_subscribe::{ChangeEvent, SubscriptionHub};

use crate::protocol;

/// Per-connection bounded event buffer. A merely-slow consumer absorbs bursts up
/// to this many events; on overflow the connection DROPS events and sends a
/// `SubLagged` notice (so there is never unbounded buffering). The buffer is
/// shared across all of a connection's subscriptions, so a single high-volume
/// subscription can cause spurious lag on the connection's other subscriptions —
/// acceptable for the trusted-backend model; put a firehose on its own connection.
pub(crate) const EVENT_CHANNEL_CAP: usize = 256;

/// Max live subscriptions on one connection.
pub(super) const MAX_SUBSCRIPTIONS_PER_CONN: usize = 64;

/// Process-wide cap on concurrent network subscriptions. Bounds BOTH the
/// per-commit `publish()` fan-out cost and the worst-case buffered memory
/// (≤ `MAX_SUBSCRIPTIONS_TOTAL` connections × `EVENT_CHANNEL_CAP` events). The
/// SUBSCRIBE path is open like `/query`; this cap is the DoS backstop
/// (network-level access control is the deployment's responsibility, as it is
/// for `/query`).
pub(crate) const MAX_SUBSCRIPTIONS_TOTAL: usize = 512;

/// One server-pushed change event destined for a connection's writer.
pub(super) struct ServerPush {
    /// The subscription handle = the originating `Subscribe` frame's `req_id`.
    pub(super) req_id: u32,
    pub(super) event: ChangeEvent,
}

/// A bounded [`rhypedb_subscribe::EventSink`] bridging the hub to one
/// connection's writer task. `deliver` runs in the engine's SYNCHRONOUS commit
/// context and never blocks: it `try_send`s into the per-connection channel and,
/// on a full buffer, drops the event, flags the lag, bumps the dropped counter,
/// and wakes the writer so it emits a `SubLagged` promptly (even if no further
/// event for that subscription ever arrives).
pub(super) struct ConnEventSink {
    pub(super) tx: tokio::sync::mpsc::Sender<ServerPush>,
    pub(super) req_id: u32,
    pub(super) lagged: Arc<AtomicBool>,
    pub(super) lag_signal: Arc<tokio::sync::Notify>,
    pub(super) events_dropped: Arc<AtomicU64>,
}

impl rhypedb_subscribe::EventSink for ConnEventSink {
    fn deliver(&self, event: &ChangeEvent) -> rhypedb_subscribe::Delivery {
        use rhypedb_subscribe::Delivery;
        use tokio::sync::mpsc::error::TrySendError;
        match self.tx.try_send(ServerPush {
            req_id: self.req_id,
            event: event.clone(),
        }) {
            Ok(()) => Delivery::Delivered,
            // Bounded buffer full: drop the event, flag the gap, wake the writer.
            // Keep the subscription registered — the client gets a SubLagged.
            Err(TrySendError::Full(_)) => {
                self.lagged.store(true, Ordering::SeqCst);
                self.events_dropped.fetch_add(1, Ordering::Relaxed);
                self.lag_signal.notify_one();
                Delivery::Delivered
            }
            // Receiver gone (connection closed): the hub drops the subscription.
            Err(TrySendError::Closed(_)) => Delivery::Disconnected,
        }
    }
}

/// One connection's live subscription, keyed by its handle (the subscribe req_id).
pub(super) struct SubEntry {
    /// The hub-assigned id (to `unsubscribe`).
    pub(super) sub_id: u64,
    /// Set by the sink when an event for this subscription was dropped; the
    /// writer clears it when it emits the `SubLagged`.
    pub(super) lagged: Arc<AtomicBool>,
}

/// Owns a connection's subscriptions and guarantees cleanup. The handler returns
/// from many points (read/write errors, shutdown); a `Drop` guard — not trailing
/// code — is the only way to be sure every subscription is unregistered from the
/// hub and the process-wide counter is decremented on every exit path.
pub(super) struct ConnSubscriptions {
    pub(super) hub: Arc<SubscriptionHub>,
    pub(super) network_subs: Arc<AtomicUsize>,
    pub(super) subs: HashMap<u32, SubEntry>,
}

impl ConnSubscriptions {
    /// Remove one subscription by handle; returns whether it existed.
    pub(super) fn remove(&mut self, handle: u32) -> bool {
        if let Some(entry) = self.subs.remove(&handle) {
            self.hub.unsubscribe(entry.sub_id);
            self.network_subs.fetch_sub(1, Ordering::SeqCst);
            true
        } else {
            false
        }
    }
}

impl Drop for ConnSubscriptions {
    fn drop(&mut self) {
        for (_handle, entry) in self.subs.drain() {
            self.hub.unsubscribe(entry.sub_id);
            self.network_subs.fetch_sub(1, Ordering::SeqCst);
        }
    }
}

/// Write a `SubLagged` push (empty payload, tagged with the subscription handle).
pub(super) async fn write_sublagged<W>(writer: &mut W, buf: &mut Vec<u8>, handle: u32) -> std::io::Result<()>
where
    W: tokio::io::AsyncWrite + Unpin,
{
    protocol::write_frame_buffered(writer, buf, handle, protocol::RESP_SUBLAGGED, |_| {}).await
}

/// Write an `Event` push (JSON `WireEvent`, tagged with the subscription handle).
///
/// An `Event` whose JSON would exceed the frame cap (e.g. a multi-MiB string
/// field) is NOT shippable — the peer's `read_frame` would reject "frame too
/// large" and tear the connection. In that case we downgrade to a `SubLagged`
/// (the documented "reconcile by re-query" path) and count it as a drop.
pub(crate) async fn write_event_push<W>(
    writer: &mut W,
    buf: &mut Vec<u8>,
    handle: u32,
    event: &ChangeEvent,
    events_dropped: &AtomicU64,
) -> std::io::Result<()>
where
    W: tokio::io::AsyncWrite + Unpin,
{
    // Encode separately so we can size-check before committing the frame.
    let mut payload = Vec::new();
    protocol::encode_event_payload_into(event, &mut payload);
    if payload.len() > protocol::MAX_FRAME_PAYLOAD {
        events_dropped.fetch_add(1, Ordering::Relaxed);
        return write_sublagged(writer, buf, handle).await;
    }
    protocol::write_frame_buffered(writer, buf, handle, protocol::RESP_EVENT, |b| {
        b.extend_from_slice(&payload)
    })
    .await
}
