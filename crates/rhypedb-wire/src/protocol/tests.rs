//! Tests of the frame codecs and the request payloads that live in
//! `protocol.rs` itself.

use super::*;

#[test]
fn execute_and_prepared_payload_roundtrip() {
    for id in [0u64, 1, 42, u64::MAX] {
        assert_eq!(
            decode_execute_payload(&encode_execute_payload(id)).unwrap(),
            id
        );
        assert_eq!(
            decode_prepared_payload(&encode_prepared_payload(id)).unwrap(),
            id
        );
    }
    // `encode_prepare_payload` is a Query payload — round-trips via the query decoder.
    assert_eq!(
        decode_query_payload(&encode_prepare_payload("User.get(1)")).unwrap(),
        "User.get(1)"
    );
}

#[test]
fn execute_and_prepared_reject_short_buffers() {
    assert!(decode_execute_payload(&[0u8; 7]).is_err());
    assert!(decode_prepared_payload(&[0u8; 4]).is_err());
    assert!(decode_execute_payload(&[]).is_err());
}

#[test]
fn query_payload_roundtrip() {
    let q = "User.get(1)";
    let payload = encode_query_payload(q);
    let decoded = decode_query_payload(&payload).unwrap();
    assert_eq!(decoded, q);
}

#[test]
fn error_payload_roundtrip() {
    let msg = "parse error at position 5";
    let payload = encode_error_payload(msg);
    let decoded = decode_error_payload(&payload).unwrap();
    assert_eq!(decoded, msg);
}

#[test]
fn sync_frame_roundtrip_and_bounds() {
    use std::io::Cursor;
    // write_frame then read_frame round-trips req_id / kind / payload — this
    // is the synchronous client's actual frame path (no tokio feature).
    let payload = encode_query_payload("User.get(7)");
    let mut wire = Vec::new();
    sync::write_frame(&mut wire, 99, REQ_QUERY, &payload).unwrap();
    let frame = sync::read_frame(&mut Cursor::new(wire)).unwrap();
    assert_eq!(frame.req_id, 99);
    assert_eq!(frame.kind, REQ_QUERY);
    assert_eq!(decode_query_payload(&frame.payload).unwrap(), "User.get(7)");

    // An empty-payload frame (Ping-like) round-trips.
    let mut wire = Vec::new();
    sync::write_frame(&mut wire, 1, REQ_PING, &[]).unwrap();
    let f = sync::read_frame(&mut Cursor::new(wire)).unwrap();
    assert_eq!((f.req_id, f.kind, f.payload.len()), (1, REQ_PING, 0));

    // A declared length below the 5-byte header minimum is rejected.
    assert!(sync::read_frame(&mut Cursor::new(3u32.to_be_bytes().to_vec())).is_err());
    // An oversized declared length is rejected before allocating the body.
    let too_big = (MAX_FRAME_PAYLOAD as u32 + 6).to_be_bytes().to_vec();
    assert!(sync::read_frame(&mut Cursor::new(too_big)).is_err());
    // A truncated body (header promises more than is present) errs, no panic.
    let mut short = 9u32.to_be_bytes().to_vec(); // len=9 → 4 payload bytes expected
    short.extend_from_slice(&[0, 0, 0, 1, REQ_PING]); // req_id+kind, zero payload
    assert!(sync::read_frame(&mut Cursor::new(short)).is_err());
}

#[cfg(feature = "tokio")]
#[tokio::test]
async fn frame_reader_handles_segmentation_and_coalescing() {
    use tokio::io::duplex;
    let (mut client, mut server) = duplex(64 * 1024);

    // Build three frames.
    let f1 = encode_query_payload("User.get(1)");
    let f2 = encode_query_payload("User.get(2)");
    let mut two = Vec::new();
    // Frame 3 carries an empty payload (Ping-like).
    let mk = |req: u32, kind: u8, p: &[u8]| {
        let mut v = Vec::new();
        v.extend_from_slice(&((5 + p.len()) as u32).to_be_bytes());
        v.extend_from_slice(&req.to_be_bytes());
        v.push(kind);
        v.extend_from_slice(p);
        v
    };
    let frame1 = mk(1, REQ_QUERY, &f1);
    let frame2 = mk(2, REQ_QUERY, &f2);
    let frame3 = mk(3, REQ_PING, &[]);

    let mut reader = FrameReader::new();
    let reader_task = tokio::spawn(async move {
        let a = reader.next_frame(&mut server).await.unwrap();
        let b = reader.next_frame(&mut server).await.unwrap();
        let c = reader.next_frame(&mut server).await.unwrap();
        (a, b, c)
    });

    // Frame 1: write it ONE BYTE AT A TIME (worst-case segmentation).
    for byte in &frame1 {
        tokio::io::AsyncWriteExt::write_all(&mut client, &[*byte]).await.unwrap();
        tokio::io::AsyncWriteExt::flush(&mut client).await.unwrap();
    }
    // Frames 2 and 3 in a SINGLE write (coalesced / read-ahead).
    two.extend_from_slice(&frame2);
    two.extend_from_slice(&frame3);
    tokio::io::AsyncWriteExt::write_all(&mut client, &two).await.unwrap();
    tokio::io::AsyncWriteExt::flush(&mut client).await.unwrap();

    let (a, b, c) = reader_task.await.unwrap();
    assert_eq!((a.req_id, a.kind), (1, REQ_QUERY));
    assert_eq!(decode_query_payload(&a.payload).unwrap(), "User.get(1)");
    assert_eq!((b.req_id, b.kind), (2, REQ_QUERY));
    assert_eq!(decode_query_payload(&b.payload).unwrap(), "User.get(2)");
    assert_eq!((c.req_id, c.kind, c.payload.len()), (3, REQ_PING, 0));
}

#[cfg(feature = "tokio")]
#[tokio::test]
async fn frame_reader_survives_cancellation_mid_frame() {
    use tokio::io::duplex;
    let (mut client, mut server) = duplex(64 * 1024);
    let payload = encode_query_payload("User.get(7)");
    let mut frame = Vec::new();
    frame.extend_from_slice(&((5 + payload.len()) as u32).to_be_bytes());
    frame.extend_from_slice(&9u32.to_be_bytes());
    frame.push(REQ_QUERY);
    frame.extend_from_slice(&payload);

    let mut reader = FrameReader::new();
    // Write the first half, then repeatedly CANCEL next_frame (drop the
    // future via select! with an immediately-ready branch) — a cancel-unsafe
    // reader would lose the buffered half and desync.
    let half = frame.len() / 2;
    tokio::io::AsyncWriteExt::write_all(&mut client, &frame[..half]).await.unwrap();
    tokio::io::AsyncWriteExt::flush(&mut client).await.unwrap();
    for _ in 0..5 {
        tokio::select! {
            biased;
            _ = std::future::ready(()) => {} // always wins → cancels next_frame
            _ = reader.next_frame(&mut server) => panic!("frame not complete yet"),
        }
    }
    // Now write the rest; the frame must still parse intact.
    tokio::io::AsyncWriteExt::write_all(&mut client, &frame[half..]).await.unwrap();
    tokio::io::AsyncWriteExt::flush(&mut client).await.unwrap();
    let f = reader.next_frame(&mut server).await.unwrap();
    assert_eq!((f.req_id, f.kind), (9, REQ_QUERY));
    assert_eq!(decode_query_payload(&f.payload).unwrap(), "User.get(7)");
}

#[cfg(feature = "tokio")]
#[tokio::test]
async fn frame_roundtrip_async() {
    use tokio::io::duplex;
    let (mut a, mut b) = duplex(4096);

    let payload = encode_query_payload("User.limit(10)");
    write_frame(&mut a, 42, REQ_QUERY, &payload).await.unwrap();

    let frame = read_frame(&mut b).await.unwrap();
    assert_eq!(frame.req_id, 42);
    assert_eq!(frame.kind, REQ_QUERY);
    let query = decode_query_payload(&frame.payload).unwrap();
    assert_eq!(query, "User.limit(10)");
}

#[cfg(feature = "tokio")]
#[tokio::test]
async fn rejects_oversize_frame() {
    use tokio::io::duplex;
    let (mut a, mut b) = duplex(8);
    // Write a frame header claiming 32 MB.
    let bogus_len: u32 = 32 * 1024 * 1024;
    tokio::io::AsyncWriteExt::write_all(&mut a, &bogus_len.to_be_bytes())
        .await
        .unwrap();
    // Reader should reject before allocating.
    let result = read_frame(&mut b).await;
    assert!(result.is_err());
}
