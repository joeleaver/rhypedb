//! Subscription delivery under read rules, end to end over TCP: an edge event
//! (a committed `link` / `unlink`) carries its object's fields as of the
//! commit, so a resource-dependent read rule can admit it, and it reaches a
//! subscriber only if that subscriber may read both the event's object and the
//! object at the edge's other end, as a query would show them.
//!
//! The edges a create makes inline and a cascade delete removes publish
//! the same events, under the same rules (GH #80).

use super::*;
use rhypedb_authz::jose::test_support::SigningKeypair;
use rhypedb_engine::object::FieldMap;

const SDL: &str = r#"type Tag {
  owner: String
  pages: [Page] @inverse(Page.tags)
}
type Page {
  ownerUid: String
  tags: [Tag]
}
"#;

/// Every object is readable by the principal its owner field names; any
/// signed-in principal may subscribe.
const RULES: &str = "
match Page {
  allow subscribe: if request.auth != null;
  allow read: if request.auth.uid == resource.ownerUid;
}
match Tag {
  allow subscribe: if request.auth != null;
  allow read: if request.auth.uid == resource.owner;
}
";

/// A token for `sub` that the server's verifier (trusting `signer`) accepts.
fn token(signer: &SigningKeypair, sub: &str) -> String {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_secs();
    signer.sign(&rhypedb_authz::Claims {
        iss: "iss".into(),
        sub: sub.into(),
        aud: "aud".into(),
        iat: now,
        exp: now + 3600,
        jti: "j".into(),
        claims: None,
    })
}

fn create(db: &Database, type_name: &str, owner_field: &str, uid: &str) -> u64 {
    let fields = FieldMap::from([(owner_field.to_string(), Value::String(uid.into()))]);
    db.create(type_name, fields).unwrap().id
}

/// The next event pushed to `conn`, within a few seconds.
async fn next_event(conn: &mut tokio::net::TcpStream) -> protocol::WireEvent {
    let frame = tokio::time::timeout(std::time::Duration::from_secs(5), protocol::read_frame(conn))
        .await
        .expect("an event within 5s")
        .unwrap();
    assert_eq!(frame.kind, protocol::RESP_EVENT);
    protocol::decode_event_payload(&frame.payload).unwrap()
}

/// `(type, id, op, field, peer id)` of an edge event.
fn edge_of(ev: &protocol::WireEvent) -> (String, String, String, String, String) {
    let edge = ev.edge.as_ref().expect("an edge event");
    (
        ev.type_name.clone(),
        ev.id.clone(),
        edge.op.clone(),
        edge.field.clone(),
        edge.peer_id.clone(),
    )
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn edge_events_reach_a_subscriber_that_may_read_both_ends() {
    let signer = SigningKeypair::from_seed("k.1", [7u8; 32]);
    let state = build_state_with_rules(SDL, Some((RULES, &signer)));
    let db = state.db();
    let page = create(&db, "Page", "ownerUid", "u1");
    let my_tag = create(&db, "Tag", "owner", "u1");
    let their_tag = create(&db, "Tag", "owner", "u2");
    let (addr, accept_task) = start_server(Arc::clone(&state)).await;

    // Subscribe to both types as u1 (rules refuse a wildcard subscription).
    // One connection: its events arrive in commit order.
    let mut conn = tokio::net::TcpStream::connect(addr).await.unwrap();
    protocol::write_frame(&mut conn, 1, protocol::REQ_AUTH, token(&signer, "u1").as_bytes())
        .await
        .unwrap();
    let reply = protocol::read_frame(&mut conn).await.unwrap();
    assert_eq!((reply.req_id, reply.kind), (1, protocol::RESP_DONE));
    for (req_id, type_name) in [(2, "Page"), (3, "Tag")] {
        let filter = protocol::encode_subscribe_filter(&SubscriptionFilter::for_type(type_name));
        protocol::write_frame(&mut conn, req_id, protocol::REQ_SUBSCRIBE, &filter).await.unwrap();
        let reply = protocol::read_frame(&mut conn).await.unwrap();
        assert_eq!((reply.req_id, reply.kind), (req_id, protocol::RESP_SUBSCRIBED));
    }

    // Linking u1's page to u2's tag: the page's event names a tag u1 may not
    // read, and the tag's own event is about it. Neither is delivered.
    db.link("Page", page, "tags", their_tag, None).unwrap();
    // Linking it to u1's own tag: both ends readable, both events delivered,
    // each with its object's fields. Events arrive in commit order, so the
    // first one being this link's proves the earlier two were dropped.
    db.link("Page", page, "tags", my_tag, None).unwrap();
    let (p, t) = (page.to_string(), my_tag.to_string());
    let ev = next_event(&mut conn).await;
    assert_eq!(edge_of(&ev), ("Page".into(), p.clone(), "link".into(), "tags".into(), t.clone()));
    assert_eq!(ev.kind, "update");
    assert_eq!(ev.fields.unwrap()["ownerUid"], serde_json::json!("u1"));
    let ev = next_event(&mut conn).await;
    assert_eq!(edge_of(&ev), ("Tag".into(), t.clone(), "link".into(), "pages".into(), p.clone()));
    assert_eq!(ev.fields.unwrap()["owner"], serde_json::json!("u1"));

    // Unlinking them is delivered the same way.
    db.unlink("Page", page, "tags", their_tag).unwrap();
    db.unlink("Page", page, "tags", my_tag).unwrap();
    let ev = next_event(&mut conn).await;
    assert_eq!(edge_of(&ev), ("Page".into(), p.clone(), "unlink".into(), "tags".into(), t.clone()));
    let ev = next_event(&mut conn).await;
    assert_eq!(edge_of(&ev), ("Tag".into(), t, "unlink".into(), "pages".into(), p));

    accept_task.abort();
}

/// A create that links inline and a delete that cascades publish edge events
/// to the ends that remain (GH #80), filtered by the same rules: delivered only
/// if the subscriber may read both the event's object and its peer, the peer of
/// a cascade's `unlink` judged on its fields as they were before the delete.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn create_and_cascade_edge_events_are_filtered_by_read_rules() {
    let signer = SigningKeypair::from_seed("k.1", [7u8; 32]);
    let state = build_state_with_rules(SDL, Some((RULES, &signer)));
    let db = state.db();
    let my_tag = create(&db, "Tag", "owner", "u1");
    let their_tag = create(&db, "Tag", "owner", "u2");
    let (addr, accept_task) = start_server(Arc::clone(&state)).await;

    let mut conn = tokio::net::TcpStream::connect(addr).await.unwrap();
    protocol::write_frame(&mut conn, 1, protocol::REQ_AUTH, token(&signer, "u1").as_bytes())
        .await
        .unwrap();
    let reply = protocol::read_frame(&mut conn).await.unwrap();
    assert_eq!((reply.req_id, reply.kind), (1, protocol::RESP_DONE));
    for (req_id, type_name) in [(2, "Page"), (3, "Tag")] {
        let filter = protocol::encode_subscribe_filter(&SubscriptionFilter::for_type(type_name));
        protocol::write_frame(&mut conn, req_id, protocol::REQ_SUBSCRIBE, &filter).await.unwrap();
        let reply = protocol::read_frame(&mut conn).await.unwrap();
        assert_eq!((reply.req_id, reply.kind), (req_id, protocol::RESP_SUBSCRIBED));
    }
    let page_linked_to = |uid: &str, tag: u64| {
        let fields = FieldMap::from([
            ("ownerUid".to_string(), Value::String(uid.into())),
            ("tags".to_string(), Value::U64(tag)),
        ]);
        db.create("Page", fields).unwrap().id
    };

    // u2's page on u1's tag: u1 may read neither the page's create nor the
    // tag's link, which names that page.
    let their_page = page_linked_to("u2", my_tag);
    // u1's page on u2's tag: the create is delivered, the tag's link is not.
    let mixed_page = page_linked_to("u1", their_tag);
    // u1's page on u1's tag: both delivered, the create first. Events arrive
    // in commit order, so each delivered event proves the ones before it that
    // were not delivered were dropped.
    let my_page = page_linked_to("u1", my_tag);
    let (t, m, p) = (my_tag.to_string(), mixed_page.to_string(), my_page.to_string());
    let ev = next_event(&mut conn).await;
    assert_eq!((ev.kind.as_str(), ev.id.as_str(), ev.edge.is_none()), ("create", m.as_str(), true));
    let ev = next_event(&mut conn).await;
    assert_eq!((ev.kind.as_str(), ev.id.as_str(), ev.edge.is_none()), ("create", p.as_str(), true));
    let ev = next_event(&mut conn).await;
    assert_eq!(edge_of(&ev), ("Tag".into(), t.clone(), "link".into(), "pages".into(), p.clone()));
    assert_eq!(ev.kind, "update");
    assert_eq!(ev.fields.unwrap()["owner"], serde_json::json!("u1"));

    // Deleting u2's page: the delete and the tag's unlink both name it, so
    // neither is delivered. Deleting u1's page: the tag's unlink names a page
    // that is gone, judged as it was (u1's), so it is delivered after the
    // delete.
    db.delete("Page", their_page).unwrap();
    db.delete("Page", my_page).unwrap();
    let ev = next_event(&mut conn).await;
    assert_eq!((ev.kind.as_str(), ev.id.as_str()), ("delete", p.as_str()));
    let ev = next_event(&mut conn).await;
    assert_eq!(edge_of(&ev), ("Tag".into(), t, "unlink".into(), "pages".into(), p));
    assert_eq!(ev.fields.unwrap()["owner"], serde_json::json!("u1"));

    accept_task.abort();
}
