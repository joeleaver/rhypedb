//! The `RESP_EVENT` payload: the JSON envelope a subscription connection
//! receives for each change event.

use std::collections::HashMap;
use std::io;

use rhypedb_subscribe::{ChangeEvent, ChangeKind, EdgeChange, EdgeOp};
use serde::{Deserialize, Serialize};

use super::EVENT_FORMAT_TAG;

/// The wire form of a [`ChangeEvent`] (the `RESP_EVENT` JSON payload).
///
/// It is a NOTIFICATION envelope, not a faithful state snapshot:
/// - `id`/`version` are decimal STRINGS so 64-bit values survive a JS
///   `JSON.parse` (which would coerce a bare number to an f64 and lose
///   precision past 2^53) — `id` is the key you re-query by, so it must be exact.
/// - `fields` are BEST-EFFORT: they use the `/query` read form (`Bytes` as
///   base64, `DateTime` as RFC 3339, `Json` inline), but large 64-bit scalar
///   values may lose precision in a JS `JSON.parse`. `Delete` events carry the
///   deleted object's last-known scalar fields (same shape as create/update);
///   only a cascade-deleted pure edge-only join row (no scalar fields) omits
///   them. For authoritative values, re-query.
/// - `edge` is present only on a relationship change (a committed `link` or
///   `unlink`): an `"update"` whose `fields` are the object's as of that
///   commit (see [`WireEdge`]).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WireEvent {
    /// Format tag, [`EVENT_FORMAT_TAG`].
    pub v: String,
    /// `"create"` | `"update"` | `"delete"`.
    pub kind: String,
    #[serde(rename = "type")]
    pub type_name: String,
    /// The object id, as a decimal string.
    pub id: String,
    /// The commit version, as a decimal string.
    pub version: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fields: Option<HashMap<String, serde_json::Value>>,
    /// The write [`origin`](ChangeEvent::origin) as a decimal STRING (lossless
    /// past 2^53 in a JS `JSON.parse`), or absent for an untagged write. Purely
    /// OBSERVATIONAL: a network subscriber reads it to recognise writes it caused
    /// via another connection. Additive and back-compatible — an older payload
    /// with no `origin` key decodes to `None` (no [`EVENT_FORMAT_TAG`] bump).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub origin: Option<String>,
    /// The relationship change this event reports, or absent for any other
    /// event. Additive like `origin` (no [`EVENT_FORMAT_TAG`] bump): an older
    /// client ignores the key and sees a plain `"update"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edge: Option<WireEdge>,
}

/// The wire form of an [`EdgeChange`]: a relationship of the event's object
/// that a `link` (`op: "link"`) or `unlink` (`op: "unlink"`) changed.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct WireEdge {
    /// `"link"` | `"unlink"`.
    pub op: String,
    /// The relation field on the event's object: the forward field on the
    /// link's source, or an `@inverse` field on its target.
    pub field: String,
    /// The type of the object at the other end of the edge.
    pub peer_type: String,
    /// The id of the object at the other end, as a decimal string (lossless
    /// past 2^53, like `id`).
    pub peer_id: String,
}

impl WireEdge {
    pub fn from_edge_change(e: &EdgeChange) -> Self {
        let op = match e.op {
            EdgeOp::Link => "link",
            EdgeOp::Unlink => "unlink",
        };
        WireEdge {
            op: op.to_string(),
            field: e.field.clone(),
            peer_type: e.peer_type.clone(),
            peer_id: e.peer_id.to_string(),
        }
    }
}

impl WireEvent {
    pub fn from_change_event(ev: &ChangeEvent) -> Self {
        let kind = match ev.kind {
            ChangeKind::Create => "create",
            ChangeKind::Update => "update",
            ChangeKind::Delete => "delete",
        };
        WireEvent {
            v: EVENT_FORMAT_TAG.to_string(),
            kind: kind.to_string(),
            type_name: ev.type_name.clone(),
            id: ev.object_id.to_string(),
            version: ev.version.to_string(),
            fields: ev.fields.clone(),
            origin: ev.origin.map(|o| o.to_string()),
            edge: ev.edge.as_ref().map(WireEdge::from_edge_change),
        }
    }
}

/// Encode a `RESP_EVENT` payload (JSON of a [`WireEvent`]) into `out`.
pub fn encode_event_payload_into(ev: &ChangeEvent, out: &mut Vec<u8>) {
    // Serialization of a well-formed WireEvent cannot fail (all fields are
    // plain JSON-representable); fall back to an empty object defensively.
    match serde_json::to_vec(&WireEvent::from_change_event(ev)) {
        Ok(bytes) => out.extend_from_slice(&bytes),
        Err(_) => out.extend_from_slice(b"{}"),
    }
}

/// Decode a `RESP_EVENT` payload.
pub fn decode_event_payload(data: &[u8]) -> io::Result<WireEvent> {
    serde_json::from_slice(data)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("event json: {e}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_event_roundtrip_and_lossless_ids() {
        let mut fields = HashMap::new();
        fields.insert("name".to_string(), serde_json::json!("Alice"));
        let ev = ChangeEvent {
            version: 9_007_199_254_740_993, // 2^53 + 1: would lose precision as a JS number
            kind: ChangeKind::Update,
            type_name: "User".into(),
            object_id: 18_446_744_073_709_551_615, // u64::MAX
            fields: Some(fields),
            origin: Some(9_007_199_254_740_993), // 2^53 + 1: also lossless as a decimal string
            edge: None,
            peer_fields: None,
        };
        let mut buf = Vec::new();
        encode_event_payload_into(&ev, &mut buf);
        let wire = decode_event_payload(&buf).unwrap();
        assert_eq!(wire.v, EVENT_FORMAT_TAG);
        assert_eq!(wire.kind, "update");
        assert_eq!(wire.type_name, "User");
        // Ids are decimal strings, exact even past 2^53.
        assert_eq!(wire.id, "18446744073709551615");
        assert_eq!(wire.version, "9007199254740993");
        // Origin is a decimal string too, lossless past 2^53.
        assert_eq!(wire.origin.as_deref(), Some("9007199254740993"));
        assert_eq!(
            wire.fields.unwrap().get("name"),
            Some(&serde_json::json!("Alice"))
        );

        // An event with no captured fields (e.g. a cascade-deleted edge-only
        // join row) omits the `fields` key entirely (`skip_serializing_if`).
        let del_no_fields = ChangeEvent {
            version: 7,
            kind: ChangeKind::Delete,
            type_name: "User".into(),
            object_id: 5,
            fields: None,
            origin: None,
            edge: None,
            peer_fields: None,
        };
        let mut dbuf = Vec::new();
        encode_event_payload_into(&del_no_fields, &mut dbuf);
        let json = String::from_utf8(dbuf.clone()).unwrap();
        assert!(!json.contains("fields"), "fields-less event must omit fields: {json}");
        assert!(!json.contains("origin"), "untagged event must omit origin: {json}");
        assert!(!json.contains("edge"), "a non-edge event must omit edge: {json}");
        let decoded = decode_event_payload(&dbuf).unwrap();
        assert_eq!(decoded.kind, "delete");
        assert_eq!(decoded.origin, None, "absent origin key decodes to None");

        // A delete event WITH captured scalar fields carries them on the wire,
        // exactly like create/update — a subscriber learns which object went.
        let del_with_fields = ChangeEvent {
            version: 8,
            kind: ChangeKind::Delete,
            type_name: "User".into(),
            object_id: 5,
            fields: Some({
                let mut m = HashMap::new();
                m.insert("name".into(), serde_json::json!("Alice"));
                m
            }),
            origin: None,
            edge: None,
            peer_fields: None,
        };
        let mut dbuf2 = Vec::new();
        encode_event_payload_into(&del_with_fields, &mut dbuf2);
        let decoded = decode_event_payload(&dbuf2).unwrap();
        assert_eq!(decoded.kind, "delete");
        assert_eq!(
            decoded.fields.unwrap().get("name"),
            Some(&serde_json::json!("Alice"))
        );
    }

    #[test]
    fn edge_event_carries_a_lossless_edge_and_old_payloads_decode() {
        let ev = ChangeEvent {
            version: 12,
            kind: ChangeKind::Update,
            type_name: "Page".into(),
            object_id: 1,
            fields: Some(HashMap::from([("title".to_string(), serde_json::json!("child"))])),
            origin: Some(3),
            edge: Some(EdgeChange {
                op: EdgeOp::Unlink,
                field: "parent".into(),
                peer_type: "Page".into(),
                peer_id: 9_007_199_254_740_993, // 2^53 + 1: lossless as a decimal string
            }),
            peer_fields: Some(HashMap::from([(
                "title".to_string(),
                serde_json::json!("peer-only"),
            )])),
        };
        let mut buf = Vec::new();
        encode_event_payload_into(&ev, &mut buf);
        let json = String::from_utf8(buf.clone()).unwrap();
        // The peer's snapshot is the server's authorization input, never sent.
        assert!(!json.contains("peer-only"), "{json}");
        let wire = decode_event_payload(&buf).unwrap();
        assert_eq!(wire.kind, "update");
        assert_eq!(wire.fields.as_ref().unwrap()["title"], serde_json::json!("child"));
        assert_eq!(wire.origin.as_deref(), Some("3"));
        assert_eq!(
            wire.edge,
            Some(WireEdge {
                op: "unlink".into(),
                field: "parent".into(),
                peer_type: "Page".into(),
                peer_id: "9007199254740993".into(),
            })
        );

        // A payload from before `edge` existed decodes with `edge: None`.
        let old = br#"{"v":"rhypedb-event-v1","kind":"update","type":"Page","id":"1","version":"2"}"#;
        assert_eq!(decode_event_payload(old).unwrap().edge, None);

        // A decoder from before `edge` existed (serde ignores unknown keys by
        // default) still decodes an edge event.
        #[derive(serde::Deserialize)]
        struct OldWireEvent {
            kind: String,
            id: String,
            #[serde(default)]
            fields: Option<HashMap<String, serde_json::Value>>,
        }
        let old_view: OldWireEvent = serde_json::from_slice(&buf).unwrap();
        assert_eq!((old_view.kind.as_str(), old_view.id.as_str()), ("update", "1"));
        assert!(old_view.fields.is_some_and(|f| f["title"] == "child"));
    }
}
