//! The `Transaction` frames' codecs.

use super::*;
use crate::object::{FieldMap, Value};

fn obj(id: u64) -> Object {
    let mut fields = FieldMap::new();
    fields.insert("name".into(), Value::String("ann".into()));
    Object {
        type_name: "User".into(),
        id,
        fields,
        raw_fields: None,
    }
}

#[test]
fn request_round_trips_with_and_without_origin() {
    let ops: Vec<TxnOp> = serde_json::from_str(
        r#"[
            {"op":"create","type":"Message","fields":{"subject":"hi"},"as":"m"},
            {"op":"create","type":"Body","fields":{"text":"b"},"refs":{"message":"m"}},
            {"op":"update","type":"Thread","id":"18446744073709551615","fields":{"rev":4},"where":".rev == 3"},
            {"op":"link","type":"Message","id":{"ref":"m"},"field":"labels","target_type":"Label","target":7,"edge_fields":{"w":0.5}},
            {"op":"unlink","type":"Message","id":3,"target_type":"Label","target":{"ref":"m"}},
            {"op":"delete","type":"Draft","id":12}
        ]"#,
    )
    .unwrap();
    assert_eq!(
        ops[2],
        TxnOp::Update {
            type_name: "Thread".into(),
            id: TxnId::Id(u64::MAX),
            fields: serde_json::from_str(r#"{"rev":4}"#).unwrap(),
            refs: BTreeMap::new(),
            guard: Some(".rev == 3".into()),
        }
    );
    for origin in [None, Some(42)] {
        let payload = encode_transaction_request(&ops, origin);
        assert_eq!(decode_transaction_request(&payload).unwrap(), (ops.clone(), origin));
    }
}

#[test]
fn malformed_requests_are_refused() {
    let ok = encode_transaction_request(&[], None);
    assert_eq!(decode_transaction_request(&ok).unwrap().0, vec![]);
    for bad in [
        &b""[..],
        b"\x02[]",                  // a reserved flag bit
        b"\x01\x00\x00[]",          // truncated origin
        b"\x00{}",                  // not an array
        b"\x00[{\"op\":\"merge\"}]", // unknown op
    ] {
        assert!(decode_transaction_request(bad).is_err(), "{bad:?}");
    }
    for bad in [
        r#"[{"op":"delete","type":"A","id":-1}]"#,
        r#"[{"op":"delete","type":"A","id":"x1"}]"#,
        r#"[{"op":"delete","type":"A","id":{"ref":"a","extra":1}}]"#,
        r#"[{"op":"delete","type":"A","id":1,"fields":{}}]"#,
        r#"[{"op":"create","type":"A","bogus":1}]"#,
    ] {
        let mut payload = vec![0];
        payload.extend_from_slice(bad.as_bytes());
        assert!(decode_transaction_request(&payload).is_err(), "{bad}");
    }
}

#[test]
fn ids_serialize_as_numbers_or_refs() {
    let op = TxnOp::Link {
        type_name: "A".into(),
        id: TxnId::Id(5),
        field: None,
        target_type: "B".into(),
        target: TxnId::Ref("b".into()),
        edge_fields: Default::default(),
        guard: None,
    };
    assert_eq!(
        serde_json::to_string(&op).unwrap(),
        r#"{"op":"link","type":"A","id":5,"target_type":"B","target":{"ref":"b"}}"#
    );
}

#[test]
fn result_round_trips() {
    let result = TxnResult {
        version: 99,
        results: vec![
            TxnOpResult::Created { id: 1, object: Some(obj(1)) },
            TxnOpResult::Updated { id: 2, object: None },
            TxnOpResult::Deleted,
            TxnOpResult::Linked,
            TxnOpResult::Unlinked { existed: true },
            TxnOpResult::Unlinked { existed: false },
        ],
    };
    let mut payload = Vec::new();
    encode_transaction_result_into(&result, &mut payload);
    let back = decode_transaction_result(&payload).unwrap();
    assert_eq!(back.version, 99);
    assert_eq!(back.results.len(), 6);
    match &back.results[0] {
        TxnOpResult::Created { id: 1, object: Some(o) } => {
            assert_eq!((o.id, o.type_name.as_str()), (1, "User"));
            assert_eq!(o.fields.get("name"), Some(&Value::String("ann".into())));
        }
        other => panic!("{other:?}"),
    }
    assert!(matches!(back.results[1], TxnOpResult::Updated { id: 2, object: None }));
    assert!(matches!(back.results[2], TxnOpResult::Deleted));
    assert!(matches!(back.results[3], TxnOpResult::Linked));
    assert!(matches!(back.results[4], TxnOpResult::Unlinked { existed: true }));
    assert!(matches!(back.results[5], TxnOpResult::Unlinked { existed: false }));

    // Strict: every truncation, trailing bytes, an unknown tag, a bad flag.
    for cut in 0..payload.len() {
        assert!(decode_transaction_result(&payload[..cut]).is_err(), "cut at {cut}");
    }
    let mut trailing = payload.clone();
    trailing.push(0);
    assert!(decode_transaction_result(&trailing).is_err());
    let one = |tail: &[u8]| {
        let mut p = 1u64.to_be_bytes().to_vec();
        p.extend_from_slice(&1u32.to_be_bytes());
        p.extend_from_slice(tail);
        p
    };
    assert!(decode_transaction_result(&one(&[0x06])).is_err());
    assert!(decode_transaction_result(&one(&[TAG_UNLINKED, 2])).is_err());
    // A huge count over a short payload fails without a huge allocation.
    let mut lying = 1u64.to_be_bytes().to_vec();
    lying.extend_from_slice(&u32::MAX.to_be_bytes());
    assert!(decode_transaction_result(&lying).is_err());
}

#[test]
fn legacy_rejection_is_recognised() {
    assert!(is_legacy_transaction_rejection("unknown request type 0x0c"));
    assert!(!is_legacy_transaction_rejection("unknown request type 0x0d"));
    assert!(!is_legacy_transaction_rejection("permission denied"));
}
