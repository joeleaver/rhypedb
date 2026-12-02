//! Subscription request payloads: the `Subscribe` filter and `Unsubscribe`.

use std::io;

use rhypedb_subscribe::{ChangeKind, SubscriptionFilter};

// ---------------------------------------------------------------------------
// Subscriptions
// ---------------------------------------------------------------------------

const FILTER_FLAG_TYPE: u8 = 0x01;
const FILTER_FLAG_OBJECT: u8 = 0x02;
/// Bits beyond the two defined flags must be zero (forward-compat fail-closed).
const FILTER_FLAG_RESERVED: u8 = !(FILTER_FLAG_TYPE | FILTER_FLAG_OBJECT);

const KIND_BIT_CREATE: u8 = 0x01;
const KIND_BIT_UPDATE: u8 = 0x02;
const KIND_BIT_DELETE: u8 = 0x04;
const KIND_BITS_RESERVED: u8 = !(KIND_BIT_CREATE | KIND_BIT_UPDATE | KIND_BIT_DELETE);

fn kind_bit(kind: ChangeKind) -> u8 {
    match kind {
        ChangeKind::Create => KIND_BIT_CREATE,
        ChangeKind::Update => KIND_BIT_UPDATE,
        ChangeKind::Delete => KIND_BIT_DELETE,
    }
}

/// Encode a `Subscribe` filter payload:
/// `[flags:u8 bit0=has_type bit1=has_object_id]`
/// `[if has_type: type_len:u16 BE, type utf8]`
/// `[if has_object_id: object_id:u64 BE]`
/// `[kinds:u8 bitmask bit0=Create bit1=Update bit2=Delete; 0 = all kinds]`.
///
/// Two "match-all" encodings to keep distinct: clearing `has_type` matches all
/// types (vs. an empty type name, which is rejected on decode); a `0` kinds
/// bitmask matches all kinds (vs. naming specific bits).
pub fn encode_subscribe_filter(filter: &SubscriptionFilter) -> Vec<u8> {
    let mut out = Vec::new();
    // Treat an empty type name as "no type filter": the decoder rejects a
    // zero-length name (the only "match-all" encoding clears the flag), so
    // emitting one here would produce a payload our own decoder refuses. This
    // keeps encode→decode a faithful round-trip.
    let type_name = filter.type_name.as_deref().filter(|s| !s.is_empty());
    let mut flags = 0u8;
    if type_name.is_some() {
        flags |= FILTER_FLAG_TYPE;
    }
    if filter.object_id.is_some() {
        flags |= FILTER_FLAG_OBJECT;
    }
    out.push(flags);
    if let Some(tn) = type_name {
        let b = tn.as_bytes();
        out.extend_from_slice(&(b.len() as u16).to_be_bytes());
        out.extend_from_slice(b);
    }
    if let Some(oid) = filter.object_id {
        out.extend_from_slice(&oid.to_be_bytes());
    }
    let mut kinds = 0u8;
    for k in &filter.kinds {
        kinds |= kind_bit(*k);
    }
    out.push(kinds);
    out
}

/// Decode a `Subscribe` filter payload. STRICT: rejects reserved flag/kind bits,
/// a `has_type` flag with a zero-length name, truncation, and trailing bytes —
/// so a malformed or forward-incompatible filter fails loud rather than silently
/// subscribing to the wrong (or empty) stream.
pub fn decode_subscribe_filter(data: &[u8]) -> io::Result<SubscriptionFilter> {
    fn err(m: impl Into<String>) -> io::Error {
        io::Error::new(io::ErrorKind::InvalidData, m.into())
    }
    let mut pos = 0usize;
    if data.is_empty() {
        return Err(err("subscribe: flags byte missing"));
    }
    let flags = data[pos];
    pos += 1;
    if flags & FILTER_FLAG_RESERVED != 0 {
        return Err(err("subscribe: reserved flag bits set"));
    }

    let type_name = if flags & FILTER_FLAG_TYPE != 0 {
        if pos + 2 > data.len() {
            return Err(err("subscribe: type length missing"));
        }
        let n = u16::from_be_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
        pos += 2;
        if n == 0 {
            return Err(err("subscribe: has_type set but type name is empty"));
        }
        if pos + n > data.len() {
            return Err(err("subscribe: type name truncated"));
        }
        let s = std::str::from_utf8(&data[pos..pos + n])
            .map_err(|e| err(format!("subscribe: type utf8: {e}")))?
            .to_string();
        pos += n;
        Some(s)
    } else {
        None
    };

    let object_id = if flags & FILTER_FLAG_OBJECT != 0 {
        if pos + 8 > data.len() {
            return Err(err("subscribe: object_id missing"));
        }
        let oid = u64::from_be_bytes(data[pos..pos + 8].try_into().unwrap());
        pos += 8;
        Some(oid)
    } else {
        None
    };

    if pos + 1 > data.len() {
        return Err(err("subscribe: kinds byte missing"));
    }
    let kinds_byte = data[pos];
    pos += 1;
    if kinds_byte & KIND_BITS_RESERVED != 0 {
        return Err(err("subscribe: reserved kind bits set"));
    }
    let mut kinds = Vec::new();
    if kinds_byte & KIND_BIT_CREATE != 0 {
        kinds.push(ChangeKind::Create);
    }
    if kinds_byte & KIND_BIT_UPDATE != 0 {
        kinds.push(ChangeKind::Update);
    }
    if kinds_byte & KIND_BIT_DELETE != 0 {
        kinds.push(ChangeKind::Delete);
    }

    if pos != data.len() {
        return Err(err("subscribe: trailing bytes after filter"));
    }

    Ok(SubscriptionFilter {
        type_name,
        object_id,
        kinds,
        // `exclude_origin` is an in-process-only predicate; it is not part of the
        // wire subscribe filter, so a network subscription never carries it.
        exclude_origin: None,
    })
}

/// Encode an `Unsubscribe` request payload: `[sub_req_id: u32 BE]`.
pub fn encode_unsubscribe_payload(sub_req_id: u32) -> Vec<u8> {
    sub_req_id.to_be_bytes().to_vec()
}

/// Decode an `Unsubscribe` request payload into the target subscription handle.
pub fn decode_unsubscribe_payload(data: &[u8]) -> io::Result<u32> {
    if data.len() < 4 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "unsubscribe: subscription handle missing",
        ));
    }
    Ok(u32::from_be_bytes(data[0..4].try_into().unwrap()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subscribe_filter_roundtrip_all_shapes() {
        let cases = vec![
            SubscriptionFilter::all(),
            SubscriptionFilter::for_type("User"),
            SubscriptionFilter::for_object("Post", 12345678901234567u64),
            SubscriptionFilter {
                type_name: Some("User".into()),
                object_id: None,
                kinds: vec![ChangeKind::Create, ChangeKind::Delete],
                exclude_origin: None,
            },
            SubscriptionFilter {
                type_name: None,
                object_id: None,
                kinds: vec![ChangeKind::Update],
                exclude_origin: None,
            },
        ];
        for f in cases {
            let bytes = encode_subscribe_filter(&f);
            let back = decode_subscribe_filter(&bytes).unwrap();
            assert_eq!(back.type_name, f.type_name);
            assert_eq!(back.object_id, f.object_id);
            assert_eq!(back.kinds, f.kinds);
        }
    }

    #[test]
    fn subscribe_filter_strict_rejections() {
        // has_type set but zero-length name.
        assert!(decode_subscribe_filter(&[FILTER_FLAG_TYPE, 0, 0, 0]).is_err());
        // reserved flag bit set.
        assert!(decode_subscribe_filter(&[0x80, 0]).is_err());
        // reserved kind bit set (bit3 = 0x08).
        assert!(decode_subscribe_filter(&[0x00, 0x08]).is_err());
        // empty payload.
        assert!(decode_subscribe_filter(&[]).is_err());
        // missing kinds byte (flags only).
        assert!(decode_subscribe_filter(&[0x00]).is_err());
        // truncated type.
        assert!(decode_subscribe_filter(&[FILTER_FLAG_TYPE, 0, 4, b'U', b's']).is_err());
        // trailing bytes after a valid all-filter.
        assert!(decode_subscribe_filter(&[0x00, 0x00, 0xFF]).is_err());
    }

    #[test]
    fn encode_filter_normalises_empty_type_name() {
        // Some("") must not emit a zero-length name the strict decoder rejects;
        // the encoder normalises it to "no type filter".
        let f = SubscriptionFilter {
            type_name: Some(String::new()),
            object_id: None,
            kinds: vec![],
            exclude_origin: None,
        };
        let bytes = encode_subscribe_filter(&f);
        let back = decode_subscribe_filter(&bytes).expect("must round-trip");
        assert_eq!(back.type_name, None);
    }

    #[test]
    fn exclude_origin_not_carried_on_wire() {
        // `exclude_origin` is an in-process-only predicate; the binary subscribe
        // filter must NOT carry it, so a network subscription always decodes it
        // as None (and filters on origin client-side instead).
        let f = SubscriptionFilter::for_type("Post").excluding_origin(99);
        let back = decode_subscribe_filter(&encode_subscribe_filter(&f)).unwrap();
        assert_eq!(back.type_name.as_deref(), Some("Post"));
        assert_eq!(back.exclude_origin, None, "origin-exclude must not cross the wire");
    }

    #[test]
    fn unsubscribe_payload_roundtrip() {
        for id in [0u32, 1, 42, u32::MAX] {
            assert_eq!(
                decode_unsubscribe_payload(&encode_unsubscribe_payload(id)).unwrap(),
                id
            );
        }
        assert!(decode_unsubscribe_payload(&[0u8; 3]).is_err());
    }
}
