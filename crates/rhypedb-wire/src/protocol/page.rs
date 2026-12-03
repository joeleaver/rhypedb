//! The `Page` response (`0x8E`): one page of an ordered query
//! (`.order_by(...)`), with the cursor of the next page.
//!
//! ```text
//! [cursor_len: u32 BE][cursor: utf8]   cursor_len 0 = no next page
//! [count: u32 BE] then count encoded objects (the Objects payload)
//! ```
//!
//! The cursor is the opaque string the query passes to `.after("...")` to
//! read the next page. It carries the last row's order-field value, so a
//! page ordered by a long string has a long cursor; the length is 32 bits
//! for that reason. A new response kind, sent only for queries that use
//! `.order_by`, which no client that predates it sends.

use std::io;

use super::objects::{decode_objects_payload, encode_objects_payload_into};
use crate::object::Object;

/// A page of an ordered query: the rows, then the next page's cursor.
pub const RESP_PAGE: u8 = 0x8E;

/// Encode a `Page` payload into `out`.
///
/// A cursor is at most a field value plus a few dozen bytes, far below
/// `u32::MAX`, as is every frame.
pub fn encode_page_payload_into(objects: &[Object], next_cursor: Option<&str>, out: &mut Vec<u8>) {
    let cursor = next_cursor.unwrap_or("");
    let len = u32::try_from(cursor.len()).expect("a page cursor is shorter than a frame");
    out.extend_from_slice(&len.to_be_bytes());
    out.extend_from_slice(cursor.as_bytes());
    encode_objects_payload_into(objects, out);
}

/// Decode a `Page` payload: the rows and the next page's cursor, if any.
pub fn decode_page_payload(data: &[u8]) -> io::Result<(Vec<Object>, Option<String>)> {
    let invalid = |msg: &str| io::Error::new(io::ErrorKind::InvalidData, msg.to_string());
    let len_bytes: [u8; 4] = data
        .get(..4)
        .ok_or_else(|| invalid("page cursor length missing"))?
        .try_into()
        .unwrap();
    let len = u32::from_be_bytes(len_bytes) as usize;
    let end = 4usize.checked_add(len).ok_or_else(|| invalid("page cursor truncated"))?;
    let cursor = data.get(4..end).ok_or_else(|| invalid("page cursor truncated"))?;
    let cursor = std::str::from_utf8(cursor).map_err(|_| invalid("page cursor is not UTF-8"))?;
    let objects = decode_objects_payload(&data[end..])?;
    Ok((objects, (!cursor.is_empty()).then(|| cursor.to_string())))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::{FieldMap, Value};

    fn object(id: u64) -> Object {
        let mut fields = FieldMap::new();
        fields.insert("n".into(), Value::U64(id));
        Object { type_name: "Msg".into(), id, fields, raw_fields: None }
    }

    #[test]
    fn page_payload_round_trips_with_and_without_a_cursor() {
        for cursor in [None, Some("AQID_-x")] {
            let objects = vec![object(1), object(2)];
            let mut buf = Vec::new();
            encode_page_payload_into(&objects, cursor, &mut buf);
            let (back, next) = decode_page_payload(&buf).unwrap();
            assert_eq!(back.iter().map(|o| o.id).collect::<Vec<_>>(), vec![1, 2]);
            assert_eq!(back[1].fields.get("n"), Some(&Value::U64(2)));
            assert_eq!(next.as_deref(), cursor);
        }
    }

    #[test]
    fn a_cursor_past_64_kib_round_trips() {
        // Ordering by a long string field puts the whole value in the cursor.
        let cursor = "x".repeat(200_000);
        let mut buf = Vec::new();
        encode_page_payload_into(&[object(1)], Some(&cursor), &mut buf);
        let (back, next) = decode_page_payload(&buf).unwrap();
        assert_eq!(back.len(), 1);
        assert_eq!(next.as_deref(), Some(cursor.as_str()));
    }

    #[test]
    fn truncated_page_payloads_are_errors() {
        let mut buf = Vec::new();
        encode_page_payload_into(&[object(1)], Some("abc"), &mut buf);
        for cut in [0, 1, 3, 5, 6, buf.len() - 1] {
            assert!(decode_page_payload(&buf[..cut]).is_err(), "cut at {cut}");
        }
    }
}
