//! Subscription heartbeats between the real clients and a real in-process
//! server (GH #71): both clients negotiate the heartbeat, and a subscription
//! that stays idle for well past the client's silence deadline (3 granted
//! intervals) stays alive, because the server's heartbeats keep it so, then
//! still delivers the next change.

use std::time::Duration;

use super::*;
use rhypedb_client::ClientConfig;

const SDL: &str = "type Item { name: String @unique }";

/// A 100 ms heartbeat: the client declares the connection dead after 300 ms of
/// silence, so idling for 900 ms proves the heartbeats arrive.
fn fast_heartbeat() -> ClientConfig {
    ClientConfig {
        subscription_heartbeat: Some(Duration::from_millis(100)),
        ..ClientConfig::default()
    }
}

const IDLE: Duration = Duration::from_millis(900);

fn create_item(state: &AppState, name: &str) -> u64 {
    state
        .db()
        .create("Item", [("name".to_string(), Value::String(name.into()))].into())
        .unwrap()
        .id
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn async_subscription_survives_idleness_on_heartbeats() {
    let state = build_state_for(SDL);
    let (addr, accept_task) = start_server(Arc::clone(&state)).await;
    let client = AsyncClient::connect_with(addr, &fast_heartbeat()).await.unwrap();
    let mut sub = client.subscribe(SubscriptionFilter::for_type("Item")).await.unwrap();
    assert_eq!(sub.heartbeat_interval(), Some(Duration::from_millis(100)));

    // Nothing to deliver: the read must neither return an event nor fail.
    // (`next_event` is cancel-safe, so timing it out loses nothing.)
    assert!(
        tokio::time::timeout(IDLE, sub.next_event()).await.is_err(),
        "an idle, healthy subscription must stay quiet"
    );

    let id = create_item(&state, "a");
    let note = tokio::time::timeout(Duration::from_secs(10), sub.next_event())
        .await
        .expect("the change within 10 s")
        .unwrap();
    assert!(matches!(note, Notification::Change(c) if c.id == id));

    drop(sub);
    accept_task.abort();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn sync_subscription_survives_idleness_on_heartbeats() {
    let state = build_state_for(SDL);
    let (addr, accept_task) = start_server(Arc::clone(&state)).await;

    // The blocking read runs across the idle stretch: without heartbeats it
    // would fail with HeartbeatTimeout after 300 ms.
    let reader = tokio::task::spawn_blocking(move || {
        let client = Client::connect_with(addr, &fast_heartbeat()).unwrap();
        let mut sub = client.subscribe(SubscriptionFilter::for_type("Item")).unwrap();
        assert_eq!(sub.heartbeat_interval(), Some(Duration::from_millis(100)));
        sub.next_event()
    });
    tokio::time::sleep(IDLE).await;
    let id = create_item(&state, "b");

    let note = tokio::time::timeout(Duration::from_secs(10), reader)
        .await
        .expect("the change within 10 s")
        .unwrap()
        .unwrap();
    assert!(matches!(note, Notification::Change(c) if c.id == id));
    accept_task.abort();
}
