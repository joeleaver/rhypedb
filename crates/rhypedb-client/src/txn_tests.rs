//! The transaction builder and its reply mapping.

use serde_json::json;

use super::*;

fn frame(kind: u8, payload: Vec<u8>) -> protocol::Frame {
    protocol::Frame { req_id: 1, kind, payload }
}

#[test]
fn builder_records_the_wire_ops() {
    let mut tx = Transaction::new();
    let m = tx.create("Message", json!({ "subject": "hi" })).unwrap().placeholder();
    tx.create("Body", json!({ "text": "b" })).unwrap().set_ref("message", &m);
    tx.update("Thread", 9, json!({ "rev": 4 }))
        .unwrap()
        .set_ref("last", &m)
        .only_if(".rev == 3")
        .only_if(".open == true");
    tx.link("Message", &m, "Label", 7).field("labels").edge_fields(json!({ "w": 0.5 })).unwrap();
    tx.unlink("Message", 3, "Label", &m).only_if(".n > 0");
    tx.delete("Draft", 12);
    assert_eq!(tx.len(), 6);
    let p0 = format!("t{}p0", tx.tag);
    let wire = serde_json::to_value(tx.ops()).unwrap();
    let wire = serde_json::from_str::<serde_json::Value>(&wire.to_string().replace(&p0, "p0")).unwrap();
    assert_eq!(
        wire,
        json!([
            {"op":"create","type":"Message","fields":{"subject":"hi"},"as":"p0"},
            {"op":"create","type":"Body","fields":{"text":"b"},"refs":{"message":"p0"}},
            {"op":"update","type":"Thread","id":9,"fields":{"rev":4},"refs":{"last":"p0"},
             "where":"(.rev == 3) && (.open == true)"},
            {"op":"link","type":"Message","id":{"ref":"p0"},"field":"labels","target_type":"Label",
             "target":7,"edge_fields":{"w":0.5}},
            {"op":"unlink","type":"Message","id":3,"target_type":"Label","target":{"ref":"p0"},
             "where":".n > 0"},
            {"op":"delete","type":"Draft","id":12}
        ])
    );
}

#[test]
fn fields_must_be_a_json_object() {
    let mut tx = Transaction::new();
    assert!(matches!(tx.create("A", json!([1])), Err(Error::InvalidTransaction(_))));
    assert!(matches!(tx.update("A", 1, 5), Err(Error::InvalidTransaction(_))));
    assert!(tx.is_empty(), "a refused op is not recorded");
}

#[test]
fn results_are_found_by_placeholder() {
    let mut tx = Transaction::new();
    let a = tx.create("A", json!({})).unwrap().placeholder();
    tx.delete("A", 1);
    let b = tx.create("A", json!({})).unwrap().placeholder();
    let wire = protocol::TxnResult {
        version: 7,
        results: vec![
            TxnOpResult::Created { id: 10, object: None },
            TxnOpResult::Deleted,
            TxnOpResult::Created { id: 11, object: None },
        ],
    };
    let mut payload = Vec::new();
    protocol::encode_transaction_result_into(&wire, &mut payload);
    let done = result_from_reply(&frame(protocol::RESP_TRANSACTION, payload), &tx).unwrap();
    assert_eq!(done.version, 7);
    assert_eq!(done.created_id(&a), Some(10));
    assert_eq!(done.created_id(&b), Some(11));
    assert!(done.created(&a).is_none(), "hidden or not returned");

    // A placeholder of another transaction finds nothing here, and names no
    // create in this one's ops (the server refuses it rather than resolve it).
    let mut other = Transaction::new();
    let foreign = other.create("A", json!({})).unwrap().placeholder();
    assert_eq!(done.created_id(&foreign), None);
    let mut mixed = Transaction::new();
    mixed.create("A", json!({})).unwrap().placeholder();
    mixed.delete("A", &foreign);
    let names = serde_json::to_string(mixed.ops()).unwrap();
    assert_eq!(names.matches(&format!("\"t{}p0\"", mixed.tag)).count(), 1, "{names}");
}

#[test]
fn error_replies_map_to_errors() {
    let legacy = frame(protocol::RESP_ERROR, protocol::encode_error_payload("unknown request type 0x0c"));
    assert!(matches!(result_from_reply(&legacy, &Transaction::new()), Err(Error::TransactionsUnsupported)));
    let denied = frame(protocol::RESP_ERROR, protocol::encode_error_payload("permission denied: x"));
    assert!(matches!(result_from_reply(&denied, &Transaction::new()), Err(Error::Server(m)) if m.starts_with("permission")));
    let pong = frame(protocol::RESP_PONG, Vec::new());
    assert!(matches!(result_from_reply(&pong, &Transaction::new()), Err(Error::UnexpectedResponse(k)) if k == protocol::RESP_PONG));
    let short = frame(protocol::RESP_TRANSACTION, vec![0; 5]);
    assert!(matches!(result_from_reply(&short, &Transaction::new()), Err(Error::Io(_))));
}

#[test]
fn an_oversized_transaction_is_refused_before_io() {
    let mut tx = Transaction::new();
    let big = "x".repeat(1024 * 1024);
    for _ in 0..17 {
        tx.create("A", json!({ "blob": big })).unwrap();
    }
    assert!(matches!(
        encode_request(&tx, None),
        Err(Error::TransactionTooLarge { ops: 17, .. })
    ));
}
