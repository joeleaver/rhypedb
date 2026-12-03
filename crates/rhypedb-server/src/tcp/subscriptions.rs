//! Subscription transport (binary-protocol SUBSCRIBE/UNSUBSCRIBE + server
//! push): the per-connection bounded event sink, the subscription registry and
//! its cleanup guard, the SUBSCRIBE/UNSUBSCRIBE handlers, the heartbeat ticker,
//! and the push-frame writers.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use rhypedb_subscribe::{ChangeEvent, SubscriptionHub};

use crate::protocol;
use crate::state::AppState;

/// Per-connection bounded event buffer. A merely-slow consumer absorbs bursts up
/// to this many events; on overflow the connection DROPS events and sends a
/// `SubLagged` notice (so there is never unbounded buffering). The buffer is
/// shared across all of a connection's subscriptions, so a single high-volume
/// subscription can cause spurious lag on the connection's other subscriptions —
/// acceptable for the trusted-backend model; put a firehose on its own connection.
pub(crate) const EVENT_CHANNEL_CAP: usize = 256;

/// Max live subscriptions on one connection.
const MAX_SUBSCRIPTIONS_PER_CONN: usize = 64;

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
    /// Captured ONCE per connection: the hub is preserved across a hot-reload,
    /// so subscriptions keep delivering post-reload commits.
    pub(super) hub: Arc<SubscriptionHub>,
    pub(super) network_subs: Arc<AtomicUsize>,
    pub(super) subs: HashMap<u32, SubEntry>,
    /// The producer side handed (cloned) to each subscription's bounded sink.
    /// Retained here so the connection's `event_rx.recv()` never observes a
    /// closed channel while the connection lives.
    pub(super) event_tx: tokio::sync::mpsc::Sender<ServerPush>,
    /// Lets a sink wake the writer to emit a `SubLagged` even when no further
    /// event arrives.
    pub(super) lag_signal: Arc<tokio::sync::Notify>,
    /// The connection's heartbeat schedule (idle until a subscriber asks).
    pub(super) heartbeat: Heartbeat,
}

impl ConnSubscriptions {
    /// Empty subscription state for a new connection, plus the receiving end of
    /// its push channel.
    pub(super) fn new(state: &AppState) -> (Self, tokio::sync::mpsc::Receiver<ServerPush>) {
        let (event_tx, event_rx) = tokio::sync::mpsc::channel::<ServerPush>(EVENT_CHANNEL_CAP);
        let subs = ConnSubscriptions {
            hub: state.db().subscriptions_arc(),
            network_subs: Arc::clone(&state.network_subs),
            subs: HashMap::new(),
            event_tx,
            lag_signal: Arc::new(tokio::sync::Notify::new()),
            heartbeat: Heartbeat::default(),
        };
        (subs, event_rx)
    }

    /// Validate, authorize and register one SUBSCRIBE. Returns the requested
    /// heartbeat interval (ms), if the client asked for one, or the refusal
    /// message for an `Error` reply. A refused subscribe registers nothing.
    fn register(
        &mut self,
        state: &AppState,
        principal: &rhypedb_authz::Principal,
        handle: u32,
        payload: &[u8],
    ) -> Result<Option<u32>, String> {
        let request = protocol::decode_subscribe_request(payload).map_err(|e| format!("decode: {e}"))?;
        let filter = request.filter;
        // P4 subscribe authz: gate the `subscribe` op for the target type (P0-DBA-5).
        // A wildcard (no type) subscription can't be authorized under rules → deny. The
        // per-event READ filter (at dequeue) still gates every delivered event.
        if let Some(rules) = &state.rules {
            let allowed = match filter.type_name.as_deref() {
                Some(t) => rules
                    .evaluate(
                        rhypedb_authz::Op::Subscribe,
                        t,
                        principal,
                        &rhypedb_authz::EmptyResource,
                    )
                    .is_allow(),
                None => false,
            };
            if !allowed {
                return Err("subscribe denied by security rules".to_string());
            }
        }
        if self.subs.len() >= MAX_SUBSCRIPTIONS_PER_CONN {
            return Err(format!(
                "too many subscriptions on this connection (max {MAX_SUBSCRIPTIONS_PER_CONN})"
            ));
        }
        if self.subs.contains_key(&handle) {
            return Err(format!(
                "subscription handle {handle} already in use on this connection"
            ));
        }
        // Reserve a process-wide slot with a CAS loop so the counter never
        // exceeds the cap even transiently (a fetch_add-then-back-out would let
        // `/status` momentarily report a value above the documented ceiling).
        // Race-safe across connections.
        let mut cur = self.network_subs.load(Ordering::Acquire);
        loop {
            if cur >= MAX_SUBSCRIPTIONS_TOTAL {
                return Err(format!(
                    "server subscription limit reached (max {MAX_SUBSCRIPTIONS_TOTAL})"
                ));
            }
            match self.network_subs.compare_exchange_weak(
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
            tx: self.event_tx.clone(),
            req_id: handle,
            lagged: Arc::clone(&lagged),
            lag_signal: Arc::clone(&self.lag_signal),
            events_dropped: Arc::clone(&state.events_dropped),
        };
        let sub_id = self.hub.subscribe_sink(filter, Box::new(sink));
        self.subs.insert(handle, SubEntry { sub_id, lagged });
        Ok(request.heartbeat_ms)
    }

    /// Handle a SUBSCRIBE frame end to end: register it and write the
    /// `Subscribed` ack (carrying the connection's granted heartbeat interval
    /// when the client asked for one) or the `Error`. The frame's `req_id` is
    /// the subscription HANDLE: it tags every pushed Event/SubLagged for this
    /// stream and is the target of a later Unsubscribe. Returns whether the
    /// subscription was registered (the connection then turns into a
    /// subscription connection).
    pub(super) async fn handle_subscribe<W>(
        &mut self,
        writer: &mut W,
        buf: &mut Vec<u8>,
        state: &AppState,
        principal: &rhypedb_authz::Principal,
        frame: &protocol::Frame,
    ) -> std::io::Result<bool>
    where
        W: tokio::io::AsyncWrite + Unpin,
    {
        let handle = frame.req_id;
        match self.register(state, principal, handle, &frame.payload) {
            Ok(requested_ms) => {
                let granted = requested_ms.map(|ms| self.heartbeat.grant(ms));
                let payload = protocol::encode_subscribed_payload(granted);
                protocol::write_frame_buffered(writer, buf, handle, protocol::RESP_SUBSCRIBED, |b| {
                    b.extend_from_slice(&payload)
                })
                .await?;
                Ok(true)
            }
            Err(msg) => {
                write_error(writer, buf, handle, &msg).await?;
                Ok(false)
            }
        }
    }

    /// Remove one subscription by handle; returns whether it existed.
    fn remove(&mut self, handle: u32) -> bool {
        if let Some(entry) = self.subs.remove(&handle) {
            self.hub.unsubscribe(entry.sub_id);
            self.network_subs.fetch_sub(1, Ordering::SeqCst);
            true
        } else {
            false
        }
    }

    /// Handle an UNSUBSCRIBE frame: remove the target subscription and ack with
    /// `Done`, or reply `Error` for an unknown handle or a malformed payload.
    pub(super) async fn handle_unsubscribe<W>(
        &mut self,
        writer: &mut W,
        buf: &mut Vec<u8>,
        frame: &protocol::Frame,
    ) -> std::io::Result<()>
    where
        W: tokio::io::AsyncWrite + Unpin,
    {
        match protocol::decode_unsubscribe_payload(&frame.payload) {
            Ok(target) if self.remove(target) => {
                protocol::write_frame_buffered(writer, buf, frame.req_id, protocol::RESP_DONE, |_| {})
                    .await
            }
            Ok(target) => {
                let msg = format!("no active subscription with handle {target}");
                write_error(writer, buf, frame.req_id, &msg).await
            }
            Err(e) => write_error(writer, buf, frame.req_id, &format!("decode: {e}")).await,
        }
    }

    /// Wait for the next heartbeat due on this connection. Pending forever while
    /// no subscriber asked for heartbeats or no subscription is live, so it is
    /// safe to race in the connection's `select!` (cancel-safe: it only waits on
    /// a tokio `Interval` tick).
    pub(super) async fn heartbeat_due(&mut self) {
        if self.subs.is_empty() {
            return std::future::pending().await;
        }
        self.heartbeat.tick().await
    }
}

/// A connection's heartbeat schedule. Idle until a subscriber asks for
/// heartbeats; then it ticks every granted interval. The connection keeps the
/// smallest interval any of its subscribers asked for, so every subscriber
/// hears at least as often as it was promised.
#[derive(Default)]
pub(super) struct Heartbeat {
    granted_ms: Option<u32>,
    ticker: Option<tokio::time::Interval>,
}

impl Heartbeat {
    /// Fold in one subscriber's request; returns the connection's (possibly
    /// shortened) granted interval in milliseconds.
    fn grant(&mut self, requested_ms: u32) -> u32 {
        let asked = protocol::clamp_heartbeat_ms(requested_ms);
        let granted = self.granted_ms.map_or(asked, |cur| cur.min(asked));
        if self.granted_ms != Some(granted) {
            let period = Duration::from_millis(u64::from(granted));
            // The first tick is one period out (a plain `interval` fires at once).
            let mut ticker = tokio::time::interval_at(tokio::time::Instant::now() + period, period);
            // After a stall (a slow write), resume the cadence from now rather
            // than bursting the missed ticks.
            ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
            self.ticker = Some(ticker);
            self.granted_ms = Some(granted);
        }
        granted
    }

    async fn tick(&mut self) {
        match self.ticker.as_mut() {
            Some(t) => {
                t.tick().await;
            }
            None => std::future::pending().await,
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

/// Write an `Error` reply with `msg`, tagged with `req_id`.
async fn write_error<W>(writer: &mut W, buf: &mut Vec<u8>, req_id: u32, msg: &str) -> std::io::Result<()>
where
    W: tokio::io::AsyncWrite + Unpin,
{
    protocol::write_frame_buffered(writer, buf, req_id, protocol::RESP_ERROR, |b| {
        protocol::encode_error_payload_into(msg, b)
    })
    .await
}

/// Write a `Heartbeat` push (empty payload, `req_id = 0`: it belongs to the
/// connection, not one subscription).
pub(super) async fn write_heartbeat<W>(writer: &mut W, buf: &mut Vec<u8>) -> std::io::Result<()>
where
    W: tokio::io::AsyncWrite + Unpin,
{
    protocol::write_frame_buffered(writer, buf, 0, protocol::RESP_HEARTBEAT, |_| {}).await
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
