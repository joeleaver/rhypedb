//! The head version over the network: the `HeadVersion` frame (`0x0B`) and
//! `GET /head`.
//!
//! Both answer the engine's [`head_version`](rhypedb_engine::database::DatabaseCore::head_version):
//! the latest committed version, the number change events carry as `version`.
//! The ordering guarantees (an acknowledged write is at or below the head; the
//! head never goes back; a read sent after a head read of `h` observes every
//! commit `<= h`) are documented on `rhypedb_wire::protocol::head`. They hold
//! across connections and transports because the head is read from the one
//! engine-wide published version, which a commit advances before its write is
//! acknowledged.

use std::sync::Arc;

use axum::Json;
use axum::extract::State;
use tokio::io::AsyncWriteExt;

use crate::AppState;
use crate::protocol;

/// `GET /head`: `{ "version": "<decimal>" }`. A decimal string, as in the
/// change-event payload, so the full 64-bit range survives a JavaScript
/// `JSON.parse`.
pub(crate) async fn handle_http(State(state): State<Arc<AppState>>) -> Json<serde_json::Value> {
    Json(serde_json::json!({ "version": state.db().head_version().to_string() }))
}

/// Answer one `HeadVersion` request frame: `HeadVersion(version)`, or an
/// `Error` for a malformed (non-empty) payload.
pub(crate) async fn write_tcp_reply<W>(
    writer: &mut W,
    buf: &mut Vec<u8>,
    req_id: u32,
    payload: &[u8],
    state: &AppState,
) -> std::io::Result<()>
where
    W: AsyncWriteExt + Unpin,
{
    match protocol::decode_head_version_request(payload) {
        Ok(()) => {
            let version = state.db().head_version();
            protocol::write_frame_buffered(writer, buf, req_id, protocol::RESP_HEAD_VERSION, |out| {
                protocol::encode_head_version_payload_into(version, out)
            })
            .await
        }
        Err(e) => {
            let msg = format!("decode: {e}");
            protocol::write_frame_buffered(writer, buf, req_id, protocol::RESP_ERROR, |out| {
                protocol::encode_error_payload_into(&msg, out)
            })
            .await
        }
    }
}
