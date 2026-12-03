//! The binary protocol's request/response path: ping, queries, prepared statements, errors.

use super::*;

#[tokio::test]
async fn ping_pong() {
    let state = test_state();
    let (mut client, server) = duplex(4096);

    let handler = tokio::spawn(async move {
        let (_shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
        let (read, write) = tokio::io::split(server);
        let mut reader = tokio::io::BufReader::new(read);
        let mut writer = tokio::io::BufWriter::new(write);
        handle_connection_stream(&mut reader, &mut writer, state, shutdown_rx).await;
    });

    protocol::write_frame(&mut client, 1, protocol::REQ_PING, &[]).await.unwrap();
    let resp = protocol::read_frame(&mut client).await.unwrap();
    assert_eq!(resp.req_id, 1);
    assert_eq!(resp.kind, protocol::RESP_PONG);
    assert!(resp.payload.is_empty());

    drop(client);
    let _ = handler.await;
}

#[tokio::test]
async fn create_and_get_via_tcp() {
    let state = test_state();
    let (mut client, server) = duplex(8192);

    let handler = tokio::spawn(async move {
        let (_shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
        let (read, write) = tokio::io::split(server);
        let mut reader = tokio::io::BufReader::new(read);
        let mut writer = tokio::io::BufWriter::new(write);
        handle_connection_stream(&mut reader, &mut writer, state, shutdown_rx).await;
    });

    // Create a user via the binary protocol.
    let create_payload = protocol::encode_query_payload(
        r#"User.create({ name: "Alice", age: 30 })"#,
    );
    protocol::write_frame(&mut client, 1, protocol::REQ_QUERY, &create_payload)
        .await
        .unwrap();
    let resp = protocol::read_frame(&mut client).await.unwrap();
    assert_eq!(resp.req_id, 1);
    assert_eq!(resp.kind, protocol::RESP_SINGLE);
    let created = protocol::decode_single_payload(&resp.payload).unwrap();
    assert_eq!(created.type_name, "User");
    let user_id = created.id;

    // Now fetch it back — User.get returns Objects (list of 1).
    let get_payload =
        protocol::encode_query_payload(&format!("User.get({user_id})"));
    protocol::write_frame(&mut client, 2, protocol::REQ_QUERY, &get_payload)
        .await
        .unwrap();
    let resp = protocol::read_frame(&mut client).await.unwrap();
    assert_eq!(resp.req_id, 2);
    assert_eq!(resp.kind, protocol::RESP_OBJECTS);
    let objs = protocol::decode_objects_payload(&resp.payload).unwrap();
    assert_eq!(objs.len(), 1);
    let fetched = &objs[0];
    assert_eq!(fetched.id, user_id);
    assert_eq!(
        fetched.fields.get("name"),
        Some(&Value::String("Alice".into()))
    );
    assert_eq!(fetched.fields.get("age"), Some(&Value::U32(30)));

    drop(client);
    let _ = handler.await;
}

#[tokio::test]
async fn prepare_execute_via_tcp() {
    let state = test_state();
    let (mut client, server) = duplex(8192);

    let handler = tokio::spawn(async move {
        let (_shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
        let (read, write) = tokio::io::split(server);
        let mut reader = tokio::io::BufReader::new(read);
        let mut writer = tokio::io::BufWriter::new(write);
        handle_connection_stream(&mut reader, &mut writer, state, shutdown_rx).await;
    });

    // Prepare + execute a create.
    let prep = protocol::encode_prepare_payload(r#"User.create({ name: "Zed", age: 9 })"#);
    protocol::write_frame(&mut client, 1, protocol::REQ_PREPARE, &prep).await.unwrap();
    let resp = protocol::read_frame(&mut client).await.unwrap();
    assert_eq!(resp.req_id, 1);
    assert_eq!(resp.kind, protocol::RESP_PREPARED);
    let create_stmt = protocol::decode_prepared_payload(&resp.payload).unwrap();

    let exec = protocol::encode_execute_payload(create_stmt);
    protocol::write_frame(&mut client, 2, protocol::REQ_EXECUTE, &exec).await.unwrap();
    let resp = protocol::read_frame(&mut client).await.unwrap();
    assert_eq!(resp.kind, protocol::RESP_SINGLE);
    let uid = protocol::decode_single_payload(&resp.payload).unwrap().id;

    // Prepare a get, then EXECUTE IT TWICE by id — the point of statement ids
    // (no re-parse, no re-sent query string; each run reflects current data).
    let prep_get = protocol::encode_prepare_payload(&format!("User.get({uid})"));
    protocol::write_frame(&mut client, 3, protocol::REQ_PREPARE, &prep_get).await.unwrap();
    let get_stmt =
        protocol::decode_prepared_payload(&protocol::read_frame(&mut client).await.unwrap().payload)
            .unwrap();
    assert_ne!(get_stmt, create_stmt, "ids are distinct per prepare");

    let exec_get = protocol::encode_execute_payload(get_stmt);
    for req in [4u32, 5u32] {
        protocol::write_frame(&mut client, req, protocol::REQ_EXECUTE, &exec_get).await.unwrap();
        let resp = protocol::read_frame(&mut client).await.unwrap();
        assert_eq!(resp.req_id, req);
        assert_eq!(resp.kind, protocol::RESP_OBJECTS);
        let objs = protocol::decode_objects_payload(&resp.payload).unwrap();
        assert_eq!(objs.len(), 1);
        assert_eq!(objs[0].id, uid);
        assert_eq!(objs[0].fields.get("name"), Some(&Value::String("Zed".into())));
    }

    // Executing an unknown id is a clean error, not a crash.
    let bad = protocol::encode_execute_payload(9999);
    protocol::write_frame(&mut client, 6, protocol::REQ_EXECUTE, &bad).await.unwrap();
    let resp = protocol::read_frame(&mut client).await.unwrap();
    assert_eq!(resp.kind, protocol::RESP_ERROR);
    assert!(protocol::decode_error_payload(&resp.payload)
        .unwrap()
        .contains("unknown statement id"));

    // Preparing a bad query errors at PREPARE time (before any execute).
    let badprep = protocol::encode_prepare_payload("NOT A VALID QUERY @#$");
    protocol::write_frame(&mut client, 7, protocol::REQ_PREPARE, &badprep).await.unwrap();
    let resp = protocol::read_frame(&mut client).await.unwrap();
    assert_eq!(resp.kind, protocol::RESP_ERROR);

    drop(client);
    let _ = handler.await;
}

#[tokio::test]
async fn prepare_refuses_past_the_byte_cap() {
    let state = test_state();
    let (mut client, server) = duplex(64 * 1024);

    let handler = tokio::spawn(async move {
        let (_shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
        let (read, write) = tokio::io::split(server);
        let mut reader = tokio::io::BufReader::new(read);
        let mut writer = tokio::io::BufWriter::new(write);
        handle_connection_stream(&mut reader, &mut writer, state, shutdown_rx).await;
    });

    // Each statement pins ~600 KiB of query text; the second pushes the
    // aggregate over the 1 MiB per-connection cap and must be refused.
    let big = "x".repeat(600 * 1024);
    let payload =
        protocol::encode_prepare_payload(&format!(r#"User.create({{ name: "{big}", age: 1 }})"#));

    protocol::write_frame(&mut client, 1, protocol::REQ_PREPARE, &payload).await.unwrap();
    let resp = protocol::read_frame(&mut client).await.unwrap();
    assert_eq!(resp.kind, protocol::RESP_PREPARED, "first big statement fits");

    protocol::write_frame(&mut client, 2, protocol::REQ_PREPARE, &payload).await.unwrap();
    let resp = protocol::read_frame(&mut client).await.unwrap();
    assert_eq!(resp.kind, protocol::RESP_ERROR, "second exceeds the byte cap");
    assert!(protocol::decode_error_payload(&resp.payload)
        .unwrap()
        .contains("memory limit"));

    drop(client);
    let _ = handler.await;
}

#[tokio::test]
async fn error_on_parse_failure() {
    let state = test_state();
    let (mut client, server) = duplex(4096);

    let handler = tokio::spawn(async move {
        let (_shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
        let (read, write) = tokio::io::split(server);
        let mut reader = tokio::io::BufReader::new(read);
        let mut writer = tokio::io::BufWriter::new(write);
        handle_connection_stream(&mut reader, &mut writer, state, shutdown_rx).await;
    });

    let bad_query = protocol::encode_query_payload("THIS IS NOT VALID");
    protocol::write_frame(&mut client, 7, protocol::REQ_QUERY, &bad_query)
        .await
        .unwrap();
    let resp = protocol::read_frame(&mut client).await.unwrap();
    assert_eq!(resp.req_id, 7);
    assert_eq!(resp.kind, protocol::RESP_ERROR);
    let msg = protocol::decode_error_payload(&resp.payload).unwrap();
    assert!(msg.contains("parse error"), "expected parse error, got {msg}");

    drop(client);
    let _ = handler.await;
}

#[tokio::test]
async fn many_queries_on_one_connection() {
    let state = test_state();
    let (mut client, server) = duplex(16384);

    let handler = tokio::spawn(async move {
        let (_shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
        let (read, write) = tokio::io::split(server);
        let mut reader = tokio::io::BufReader::new(read);
        let mut writer = tokio::io::BufWriter::new(write);
        handle_connection_stream(&mut reader, &mut writer, state, shutdown_rx).await;
    });

    // Send 10 creates in sequence.
    for i in 0..10u32 {
        let payload = protocol::encode_query_payload(&format!(
            r#"User.create({{ name: "User{i}", age: {} }})"#,
            20 + i
        ));
        protocol::write_frame(&mut client, i, protocol::REQ_QUERY, &payload)
            .await
            .unwrap();
        let resp = protocol::read_frame(&mut client).await.unwrap();
        assert_eq!(resp.req_id, i);
        assert_eq!(resp.kind, protocol::RESP_SINGLE);
    }

    drop(client);
    let _ = handler.await;
}
