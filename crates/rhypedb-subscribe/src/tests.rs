//! Unit tests for the subscription hub.

use super::*;
use std::time::Duration;

#[test]
fn publish_with_builds_fields_only_for_a_matching_subscriber() {
    let hub = SubscriptionHub::new();
    let built = std::cell::Cell::new(0);
    let fields = || {
        built.set(built.get() + 1);
        Some(HashMap::from([("k".to_string(), serde_json::json!(1))]))
    };

    // Nobody subscribed: the payload is never built.
    assert!(!hub.has_subscribers());
    hub.publish_with(1, ChangeKind::Create, "Post", 1, None, fields);
    assert_eq!(built.get(), 0);

    // A subscriber for another type: still never built.
    let (_other, other_rx) = hub.subscribe(SubscriptionFilter::for_type("User"));
    hub.publish_with(2, ChangeKind::Create, "Post", 1, None, fields);
    assert_eq!(built.get(), 0);
    assert!(other_rx.try_recv().is_err());

    // An excluded origin doesn't count as wanting it either.
    let (_mine, mine_rx) =
        hub.subscribe(SubscriptionFilter::for_type("Post").excluding_origin(7));
    hub.publish_with(3, ChangeKind::Create, "Post", 1, Some(7), fields);
    assert_eq!(built.get(), 0);
    assert!(mine_rx.try_recv().is_err());

    // A matching one: built exactly once, delivered with the payload.
    hub.publish_with(4, ChangeKind::Update, "Post", 1, None, fields);
    assert_eq!(built.get(), 1);
    let ev = mine_rx.try_recv().unwrap();
    assert_eq!(ev.version, 4);
    assert_eq!(ev.fields.unwrap()["k"], serde_json::json!(1));
}

#[test]
fn publish_edge_with_is_an_update_with_an_edge_and_both_snapshots() {
    let hub = SubscriptionHub::new();
    let built = std::cell::Cell::new(0);
    let snapshot = |title: &str| Some(HashMap::from([("title".to_string(), serde_json::json!(title))]));
    let edge = || {
        built.set(built.get() + 1);
        EdgeEvent {
            edge: EdgeChange {
                op: EdgeOp::Link,
                field: "parent".into(),
                peer_type: "Page".into(),
                peer_id: 2,
            },
            fields: snapshot("child"),
            peer_fields: snapshot("peer-title"),
        }
    };

    // A Create-only subscriber does not want it: never built.
    let mut creates = SubscriptionFilter::for_type("Page");
    creates.kinds = vec![ChangeKind::Create];
    let (_c, creates_rx) = hub.subscribe(creates);
    hub.publish_edge_with(1, "Page", 1, None, edge);
    assert_eq!(built.get(), 0);
    assert!(creates_rx.try_recv().is_err());

    // An Update subscriber on the object does, with the origin carried.
    let mut updates = SubscriptionFilter::for_object("Page", 1);
    updates.kinds = vec![ChangeKind::Update];
    let (_u, updates_rx) = hub.subscribe(updates);
    hub.publish_edge_with(2, "Page", 1, Some(9), edge);
    assert_eq!(built.get(), 1);
    let ev = updates_rx.try_recv().unwrap();
    assert_eq!((ev.version, ev.kind, ev.origin), (2, ChangeKind::Update, Some(9)));
    assert_eq!(ev.fields, snapshot("child"));
    assert_eq!(ev.peer_fields, snapshot("peer-title"));
    // The peer's snapshot is an authorization input, never serialized.
    let json = serde_json::to_string(&ev).unwrap();
    assert!(json.contains("child") && !json.contains("peer-title"), "{json}");
    assert_eq!(ev.edge.unwrap().peer_id, 2);

    let json = serde_json::to_string(&make_event(ChangeKind::Update, "Page", 1)).unwrap();
    assert!(!json.contains("edge"), "a non-edge event omits `edge`: {json}");
}

#[test]
fn subscriber_count_tracks_subscribe_unsubscribe_and_disconnect() {
    let hub = SubscriptionHub::new();
    let (a, _rx_a) = hub.subscribe(SubscriptionFilter::all());
    let (_b, rx_b) = hub.subscribe(SubscriptionFilter::all());
    assert_eq!(hub.subscription_count(), 2);
    assert!(hub.unsubscribe(a));
    assert_eq!(hub.subscription_count(), 1);
    drop(rx_b); // consumer gone: reaped on the next publish
    hub.publish(make_event(ChangeKind::Create, "T", 1));
    assert_eq!(hub.subscription_count(), 0);
    assert!(!hub.has_subscribers());
}

fn make_event(kind: ChangeKind, type_name: &str, object_id: u64) -> ChangeEvent {
    ChangeEvent {
        version: 1,
        kind,
        type_name: type_name.into(),
        object_id,
        fields: None,
        origin: None,
        edge: None,
        peer_fields: None,
    }
}

#[test]
fn subscribe_and_receive() {
    let hub = SubscriptionHub::new();
    let (_id, rx) = hub.subscribe(SubscriptionFilter::for_type("User"));

    hub.publish(make_event(ChangeKind::Create, "User", 1));

    let event = rx.recv_timeout(Duration::from_secs(1)).unwrap();
    assert_eq!(event.type_name, "User");
    assert_eq!(event.object_id, 1);
    assert_eq!(event.kind, ChangeKind::Create);
}

#[test]
fn filter_by_type() {
    let hub = SubscriptionHub::new();
    let (_id, rx) = hub.subscribe(SubscriptionFilter::for_type("User"));

    hub.publish(make_event(ChangeKind::Create, "Post", 1));
    hub.publish(make_event(ChangeKind::Create, "User", 2));

    let event = rx.recv_timeout(Duration::from_secs(1)).unwrap();
    assert_eq!(event.type_name, "User");
    assert_eq!(event.object_id, 2);

    // No more events (Post was filtered out).
    assert!(rx.recv_timeout(Duration::from_millis(100)).is_err());
}

#[test]
fn filter_by_object() {
    let hub = SubscriptionHub::new();
    let (_id, rx) = hub.subscribe(SubscriptionFilter::for_object("User", 5));

    hub.publish(make_event(ChangeKind::Update, "User", 3));
    hub.publish(make_event(ChangeKind::Update, "User", 5));

    let event = rx.recv_timeout(Duration::from_secs(1)).unwrap();
    assert_eq!(event.object_id, 5);

    assert!(rx.recv_timeout(Duration::from_millis(100)).is_err());
}

#[test]
fn filter_by_kind() {
    let hub = SubscriptionHub::new();
    let mut filter = SubscriptionFilter::for_type("User");
    filter.kinds = vec![ChangeKind::Delete];
    let (_id, rx) = hub.subscribe(filter);

    hub.publish(make_event(ChangeKind::Create, "User", 1));
    hub.publish(make_event(ChangeKind::Update, "User", 1));
    hub.publish(make_event(ChangeKind::Delete, "User", 1));

    let event = rx.recv_timeout(Duration::from_secs(1)).unwrap();
    assert_eq!(event.kind, ChangeKind::Delete);

    assert!(rx.recv_timeout(Duration::from_millis(100)).is_err());
}

#[test]
fn filter_exclude_origin() {
    let hub = SubscriptionHub::new();
    let (_id, rx) = hub.subscribe(SubscriptionFilter::all().excluding_origin(42));

    // Tagged with the excluded origin → dropped.
    hub.publish(ChangeEvent { origin: Some(42), ..make_event(ChangeKind::Create, "User", 1) });
    // A different origin → delivered.
    hub.publish(ChangeEvent { origin: Some(7), ..make_event(ChangeKind::Update, "User", 2) });
    // Untagged (origin = None) → delivered; None is never excluded.
    hub.publish(make_event(ChangeKind::Delete, "User", 3));

    let e1 = rx.recv_timeout(Duration::from_secs(1)).unwrap();
    assert_eq!((e1.object_id, e1.origin), (2, Some(7)));
    let e2 = rx.recv_timeout(Duration::from_secs(1)).unwrap();
    assert_eq!((e2.object_id, e2.origin), (3, None));
    assert!(rx.recv_timeout(Duration::from_millis(100)).is_err());
}

#[test]
fn subscribe_all() {
    let hub = SubscriptionHub::new();
    let (_id, rx) = hub.subscribe(SubscriptionFilter::all());

    hub.publish(make_event(ChangeKind::Create, "User", 1));
    hub.publish(make_event(ChangeKind::Update, "Post", 2));
    hub.publish(make_event(ChangeKind::Delete, "Tag", 3));

    assert!(rx.recv_timeout(Duration::from_secs(1)).is_ok());
    assert!(rx.recv_timeout(Duration::from_secs(1)).is_ok());
    assert!(rx.recv_timeout(Duration::from_secs(1)).is_ok());
    assert!(rx.recv_timeout(Duration::from_millis(100)).is_err());
}

#[test]
fn multiple_subscribers() {
    let hub = SubscriptionHub::new();
    let (_id1, rx1) = hub.subscribe(SubscriptionFilter::for_type("User"));
    let (_id2, rx2) = hub.subscribe(SubscriptionFilter::for_type("User"));

    hub.publish(make_event(ChangeKind::Create, "User", 1));

    assert!(rx1.recv_timeout(Duration::from_secs(1)).is_ok());
    assert!(rx2.recv_timeout(Duration::from_secs(1)).is_ok());
}

#[test]
fn unsubscribe() {
    let hub = SubscriptionHub::new();
    let (id, rx) = hub.subscribe(SubscriptionFilter::for_type("User"));

    assert_eq!(hub.subscription_count(), 1);
    assert!(hub.unsubscribe(id));
    assert_eq!(hub.subscription_count(), 0);

    hub.publish(make_event(ChangeKind::Create, "User", 1));
    assert!(rx.recv_timeout(Duration::from_millis(100)).is_err());
}

#[test]
fn dead_subscription_auto_cleaned() {
    let hub = SubscriptionHub::new();
    let (_id, rx) = hub.subscribe(SubscriptionFilter::all());

    // Drop the receiver — simulates client disconnect.
    drop(rx);

    hub.publish(make_event(ChangeKind::Create, "User", 1));

    // The dead subscription should have been cleaned up.
    assert_eq!(hub.subscription_count(), 0);
}

#[test]
fn custom_sink_delivered_keeps_disconnected_removes() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    // A sink that records deliveries and reports Disconnected once a shared
    // flag is set — exercising both Delivery outcomes through publish().
    struct CountingSink {
        count: Arc<AtomicUsize>,
        dead: Arc<std::sync::atomic::AtomicBool>,
    }
    impl EventSink for CountingSink {
        fn deliver(&self, _event: &ChangeEvent) -> Delivery {
            self.count.fetch_add(1, Ordering::SeqCst);
            if self.dead.load(Ordering::SeqCst) {
                Delivery::Disconnected
            } else {
                Delivery::Delivered
            }
        }
    }

    let hub = SubscriptionHub::new();
    let count = Arc::new(AtomicUsize::new(0));
    let dead = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let _id = hub.subscribe_sink(
        SubscriptionFilter::for_type("User"),
        Box::new(CountingSink {
            count: count.clone(),
            dead: dead.clone(),
        }),
    );

    // Non-matching event: sink not called.
    hub.publish(make_event(ChangeKind::Create, "Post", 1));
    assert_eq!(count.load(Ordering::SeqCst), 0);
    assert_eq!(hub.subscription_count(), 1);

    // Matching event while Delivered: kept.
    hub.publish(make_event(ChangeKind::Create, "User", 2));
    assert_eq!(count.load(Ordering::SeqCst), 1);
    assert_eq!(hub.subscription_count(), 1);

    // Now report Disconnected: the next matching publish removes the sub.
    dead.store(true, Ordering::SeqCst);
    hub.publish(make_event(ChangeKind::Update, "User", 2));
    assert_eq!(count.load(Ordering::SeqCst), 2);
    assert_eq!(hub.subscription_count(), 0);
}

#[test]
fn serialization() {
    let event = ChangeEvent {
        version: 42,
        kind: ChangeKind::Create,
        type_name: "User".into(),
        object_id: 1,
        fields: Some({
            let mut m = HashMap::new();
            m.insert("name".into(), serde_json::json!("Alice"));
            m
        }),
        origin: Some(7),
        edge: None,
        peer_fields: None,
    };

    let json = serde_json::to_string(&event).unwrap();
    assert!(json.contains("\"kind\":\"create\""));
    assert!(json.contains("\"version\":42"));
    assert!(json.contains("\"Alice\""));
    // NB: this guards ChangeEvent's IN-CRATE serde contract, where origin is a
    // bare number (`"origin":7`). It is NOT proof of what crosses the network —
    // the wire form is `WireEvent` with a decimal-STRING origin (`"origin":"7"`),
    // covered by rhypedb-wire's `wire_event_roundtrip_and_lossless_ids`.
    assert!(json.contains("\"origin\":7"));

    // An untagged event omits `origin` entirely (skip_serializing_if).
    let untagged = ChangeEvent {
        origin: None,
        ..event
    };
    let json = serde_json::to_string(&untagged).unwrap();
    assert!(!json.contains("origin"), "untagged event must omit origin: {json}");
}
