use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use parking_lot::RwLock;
use serde::Serialize;

/// A change event emitted when an object is created, updated, or deleted, or
/// when one of its relationships is linked or unlinked (an [`Update`] carrying
/// an [`edge`](ChangeEvent::edge)).
///
/// [`Update`]: ChangeKind::Update
#[derive(Debug, Clone, Serialize)]
pub struct ChangeEvent {
    /// The commit version of the write that produced this event. Versions
    /// increase with every commit; the engine's `Database::head_version()`
    /// (the network `HeadVersion` request) returns the latest one, so a
    /// subscriber can tell which events a read made after it already reflects.
    ///
    /// Events of writes that committed at the same time may arrive in either
    /// order, so the last version received does not mean that every event
    /// before it has been.
    pub version: u64,
    pub kind: ChangeKind,
    pub type_name: String,
    pub object_id: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fields: Option<HashMap<String, serde_json::Value>>,
    /// An opaque caller-supplied write origin, threaded from the mutating verb
    /// (`create_with_origin` / `update_with_origin` / `delete_with_origin`) onto
    /// every event that write produces. `None` for an untagged write. Its meaning
    /// is the embedder's: it exists so a subscriber that also *writes in reaction*
    /// to the feed can deterministically skip its OWN changes (via
    /// [`SubscriptionFilter::exclude_origin`]) and not loop. A batch/cascade write
    /// stamps the SAME origin on all of its events.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub origin: Option<u64>,
    /// Set when this event reports a relationship change rather than a field
    /// write: a `link` or `unlink` that committed. Such an event has kind
    /// [`Update`](ChangeKind::Update) (the relationship is part of the object's
    /// state, and a subscriber filtering on `Update` must hear of it) and, like
    /// any update, the object's `fields` as of the commit (unchanged by the
    /// edge write itself, but what a read rule authorizes against). `None` for
    /// every other event.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub edge: Option<EdgeChange>,
    /// On an edge event, the scalar fields of the edge's PEER as of the
    /// commit, so a server with read rules can check the subscriber may read
    /// the peer too: a query never reveals a linked object the reader may not
    /// read, so neither may an event. An authorization input only: never
    /// serialized, never sent on the wire. `None` on every other event, and
    /// when the peer could not be read.
    #[serde(skip)]
    pub peer_fields: Option<HashMap<String, serde_json::Value>>,
}

/// What [`SubscriptionHub::publish_edge_with`] builds for an edge event that a
/// subscription matched.
#[derive(Debug, Clone)]
pub struct EdgeEvent {
    pub edge: EdgeChange,
    /// The event object's fields as of the commit ([`ChangeEvent::fields`]).
    pub fields: Option<HashMap<String, serde_json::Value>>,
    /// The peer's fields as of the commit ([`ChangeEvent::peer_fields`]).
    pub peer_fields: Option<HashMap<String, serde_json::Value>>,
}

/// Whether a relationship was added or removed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum EdgeOp {
    Link,
    Unlink,
}

/// The relationship change an edge event reports, from the point of view of
/// the event's object.
///
/// A `link`/`unlink` of `source.field -> target` publishes one event for the
/// SOURCE (`field` is the forward relation field, the peer is the target) and,
/// for every `@inverse` field the target's type declares over that relation,
/// one event for the TARGET (`field` is the inverse field, the peer is the
/// source) — the target's readable state changed too.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct EdgeChange {
    pub op: EdgeOp,
    /// The relation field, on the event's object, whose value changed.
    pub field: String,
    /// The type of the object at the other end of the edge.
    pub peer_type: String,
    /// The id of the object at the other end of the edge.
    pub peer_id: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum ChangeKind {
    Create,
    Update,
    Delete,
}

/// A subscription filter that determines which changes a subscriber cares about.
#[derive(Debug, Clone)]
pub struct SubscriptionFilter {
    /// Only match events for this type (None = all types).
    pub type_name: Option<String>,
    /// Only match events for this specific object ID (None = all objects of the type).
    pub object_id: Option<u64>,
    /// Only match these change kinds (empty = all kinds).
    pub kinds: Vec<ChangeKind>,
    /// Drop events carrying this write [`origin`](ChangeEvent::origin)
    /// (None = no origin filter). This is the loop-breaker for a subscriber that
    /// also writes in reaction to the feed: tag your writes with an origin via
    /// the engine's `*_with_origin` verbs, set this to the same value, and the
    /// hub filters out your OWN events before they reach you.
    ///
    /// The local [`SubscriptionHub`] applies this predicate directly. It is NOT
    /// carried on the binary subscribe protocol (the wire filter can't express
    /// it), so over the network the official clients apply it CLIENT-SIDE after
    /// decoding each event — the server still sends the event; the client drops
    /// it. Either way, `exclude_origin` breaks the write → react → write loop.
    pub exclude_origin: Option<u64>,
}

impl SubscriptionFilter {
    pub fn all() -> Self {
        Self {
            type_name: None,
            object_id: None,
            kinds: Vec::new(),
            exclude_origin: None,
        }
    }

    pub fn for_type(type_name: impl Into<String>) -> Self {
        Self {
            type_name: Some(type_name.into()),
            object_id: None,
            kinds: Vec::new(),
            exclude_origin: None,
        }
    }

    pub fn for_object(type_name: impl Into<String>, object_id: u64) -> Self {
        Self {
            type_name: Some(type_name.into()),
            object_id: Some(object_id),
            kinds: Vec::new(),
            exclude_origin: None,
        }
    }

    /// Chainable setter for [`exclude_origin`](Self::exclude_origin):
    /// `SubscriptionFilter::for_type("Post").excluding_origin(my_origin)`.
    pub fn excluding_origin(mut self, origin: u64) -> Self {
        self.exclude_origin = Some(origin);
        self
    }

    fn matches(&self, event: &ChangeEvent) -> bool {
        self.matches_header(&event.type_name, event.object_id, event.kind, event.origin)
    }

    /// Filters never look at an event's fields, only at its header, so the
    /// hub can decide whether ANYONE wants an event before it is built.
    fn matches_header(
        &self,
        type_name: &str,
        object_id: u64,
        kind: ChangeKind,
        origin: Option<u64>,
    ) -> bool {
        if let Some(ref tn) = self.type_name
            && tn != type_name {
                return false;
            }
        if let Some(oid) = self.object_id
            && oid != object_id {
                return false;
            }
        if !self.kinds.is_empty() && !self.kinds.contains(&kind) {
            return false;
        }
        // Loop-breaker: drop an event whose origin matches the excluded one. An
        // untagged event (origin = None) is never excluded.
        if let Some(ex) = self.exclude_origin
            && origin == Some(ex) {
                return false;
            }
        true
    }
}

/// The outcome of offering an event to a subscriber's [`EventSink`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Delivery {
    /// The sink accepted the event, OR a bounded sink intentionally dropped it
    /// (e.g. after flagging a lag) but wants to stay registered. Keep the sub.
    Delivered,
    /// The consumer is permanently gone (channel closed / receiver dropped).
    /// The hub removes the subscription.
    Disconnected,
}

/// A transport-agnostic delivery target for change events. The hub invokes
/// [`EventSink::deliver`] for every matching subscription on every published
/// event — from the engine's SYNCHRONOUS commit context — so an implementation
/// MUST NOT block or await. A bounded network sink applies its own
/// slow-consumer policy here (drop + flag) and returns [`Delivery::Delivered`]
/// so the subscription survives; it returns [`Delivery::Disconnected`] only when
/// the consumer is truly gone.
pub trait EventSink: Send + Sync {
    fn deliver(&self, event: &ChangeEvent) -> Delivery;
}

/// The built-in unbounded sink backing [`SubscriptionHub::subscribe`]: a plain
/// `std::sync::mpsc::Sender`. Never reports `Full` (the channel is unbounded);
/// reports `Disconnected` once the receiver is dropped.
struct ChannelSink {
    sender: std::sync::mpsc::Sender<ChangeEvent>,
}

impl EventSink for ChannelSink {
    fn deliver(&self, event: &ChangeEvent) -> Delivery {
        match self.sender.send(event.clone()) {
            Ok(()) => Delivery::Delivered,
            Err(_) => Delivery::Disconnected,
        }
    }
}

/// A registered subscription with its delivery sink.
struct Subscription {
    id: u64,
    filter: SubscriptionFilter,
    sink: Box<dyn EventSink>,
}

/// The subscription hub — manages subscriptions and dispatches change events.
///
/// The engine calls `publish()` on every committed mutation. The hub evaluates
/// each event against all active subscriptions and sends matching events to
/// their channels.
pub struct SubscriptionHub {
    subscriptions: RwLock<Vec<Subscription>>,
    next_id: AtomicU64,
    /// Live subscription count, readable without the lock: the engine's
    /// "is anyone listening at all?" check on every write.
    count: std::sync::atomic::AtomicUsize,
}

impl Default for SubscriptionHub {
    fn default() -> Self {
        Self::new()
    }
}

impl SubscriptionHub {
    pub fn new() -> Self {
        Self {
            subscriptions: RwLock::new(Vec::new()),
            next_id: AtomicU64::new(1),
            count: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    /// Register a new subscription. Returns a subscription ID and a receiver
    /// channel for change events. The channel is UNBOUNDED — suitable for
    /// in-process consumers that drain promptly; a network transport should use
    /// [`SubscriptionHub::subscribe_sink`] with a bounded sink instead.
    pub fn subscribe(
        &self,
        filter: SubscriptionFilter,
    ) -> (u64, std::sync::mpsc::Receiver<ChangeEvent>) {
        let (sender, receiver) = std::sync::mpsc::channel();
        let id = self.subscribe_sink(filter, Box::new(ChannelSink { sender }));
        (id, receiver)
    }

    /// Register a subscription backed by a caller-supplied [`EventSink`].
    /// Returns the subscription ID (pass it to [`SubscriptionHub::unsubscribe`]).
    /// This is the transport-agnostic entry point: the network layer supplies a
    /// BOUNDED sink that enforces its own slow-consumer policy, keeping the hub
    /// itself free of any buffering or transport concern.
    pub fn subscribe_sink(&self, filter: SubscriptionFilter, sink: Box<dyn EventSink>) -> u64 {
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let mut subs = self.subscriptions.write();
        subs.push(Subscription {
            id,
            filter,
            sink,
        });
        self.count.store(subs.len(), Ordering::Release);
        id
    }

    /// Unsubscribe by ID. Returns true if the subscription was found and removed.
    pub fn unsubscribe(&self, id: u64) -> bool {
        let mut subs = self.subscriptions.write();
        let len_before = subs.len();
        subs.retain(|s| s.id != id);
        self.count.store(subs.len(), Ordering::Release);
        subs.len() < len_before
    }

    /// Publish a change event to all matching subscriptions.
    /// Called by the engine on every committed mutation.
    pub fn publish(&self, event: ChangeEvent) {
        let subs = self.subscriptions.read();
        // Collect dead subscriptions (sink reported the consumer is gone).
        let mut dead_ids = Vec::new();

        for sub in subs.iter() {
            if sub.filter.matches(&event)
                && sub.sink.deliver(&event) == Delivery::Disconnected
            {
                dead_ids.push(sub.id);
            }
        }

        drop(subs);

        // Clean up dead subscriptions.
        if !dead_ids.is_empty() {
            let mut subs = self.subscriptions.write();
            subs.retain(|s| !dead_ids.contains(&s.id));
            self.count.store(subs.len(), Ordering::Release);
        }
    }

    /// Whether any subscription exists. Lock-free; lets a writer skip
    /// gathering event payloads entirely when nobody is listening.
    pub fn has_subscribers(&self) -> bool {
        self.count.load(Ordering::Acquire) != 0
    }

    /// Whether some subscription's filter matches this event header. Lock-free
    /// `false` when nobody is subscribed at all.
    fn wants(&self, type_name: &str, object_id: u64, kind: ChangeKind, origin: Option<u64>) -> bool {
        self.has_subscribers()
            && self
                .subscriptions
                .read()
                .iter()
                .any(|s| s.filter.matches_header(type_name, object_id, kind, origin))
    }

    /// [`publish`](Self::publish) for an event whose `fields` payload is
    /// expensive to build: `fields` runs only if some subscription's filter
    /// matches the header (filters never inspect fields), and then exactly
    /// once. With no matching subscriber nothing is allocated at all.
    pub fn publish_with(
        &self,
        version: u64,
        kind: ChangeKind,
        type_name: &str,
        object_id: u64,
        origin: Option<u64>,
        fields: impl FnOnce() -> Option<HashMap<String, serde_json::Value>>,
    ) {
        if !self.wants(type_name, object_id, kind, origin) {
            return;
        }
        self.publish(ChangeEvent {
            version,
            kind,
            type_name: type_name.to_string(),
            object_id,
            fields: fields(),
            origin,
            edge: None,
            peer_fields: None,
        });
    }

    /// Publish a relationship change on `(type_name, object_id)`: an
    /// [`Update`](ChangeKind::Update) carrying the [`EdgeEvent`] that `build`
    /// makes. As with [`publish_with`](Self::publish_with), `build` runs only
    /// if a subscription's filter matches the header.
    pub fn publish_edge_with(
        &self,
        version: u64,
        type_name: &str,
        object_id: u64,
        origin: Option<u64>,
        build: impl FnOnce() -> EdgeEvent,
    ) {
        let kind = ChangeKind::Update;
        if !self.wants(type_name, object_id, kind, origin) {
            return;
        }
        let EdgeEvent {
            edge,
            fields,
            peer_fields,
        } = build();
        self.publish(ChangeEvent {
            version,
            kind,
            type_name: type_name.to_string(),
            object_id,
            fields,
            origin,
            edge: Some(edge),
            peer_fields,
        });
    }

    /// Number of active subscriptions.
    pub fn subscription_count(&self) -> usize {
        self.count.load(Ordering::Acquire)
    }
}

#[cfg(test)]
mod tests;
