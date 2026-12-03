//! Encoding a query result as its binary-protocol response frame.

use rhypedb_engine::object::Object;
use rhypedb_query::executor::QueryOutput;

use crate::protocol;

/// Write a `QueryOutput`/error as the appropriate response frame. Shared by the
/// `Query` and prepared-`Execute` paths so they stay byte-identical.
pub(super) async fn write_query_result<W>(
    writer: &mut W,
    response_buf: &mut Vec<u8>,
    req_id: u32,
    result: Result<QueryOutput, String>,
) -> std::io::Result<()>
where
    W: tokio::io::AsyncWrite + Unpin,
{
    match result {
        Ok(QueryOutput::Objects(objs)) => {
            protocol::write_frame_buffered(writer, response_buf, req_id, protocol::RESP_OBJECTS, |buf| {
                protocol::encode_objects_payload_into(&objs, buf)
            })
            .await
        }
        Ok(QueryOutput::Scored(rows)) => {
            // `RESP_SCORED` unless some row carries a cross-encoder score —
            // then `RESP_RERANKED`, which adds the second f32 per row.
            if rows.iter().any(|(_, s)| s.rerank_score.is_some()) {
                let rows: Vec<(Object, f32, Option<f32>)> = rows
                    .into_iter()
                    .map(|(o, s)| (o, s.score, s.rerank_score))
                    .collect();
                protocol::write_frame_buffered(writer, response_buf, req_id, protocol::RESP_RERANKED, |buf| {
                    protocol::encode_reranked_payload_into(&rows, buf)
                })
                .await
            } else {
                let rows: Vec<(Object, f32)> = rows.into_iter().map(|(o, s)| (o, s.score)).collect();
                protocol::write_frame_buffered(writer, response_buf, req_id, protocol::RESP_SCORED, |buf| {
                    protocol::encode_scored_payload_into(&rows, buf)
                })
                .await
            }
        }
        Ok(QueryOutput::Page { objects, next_cursor }) => {
            protocol::write_frame_buffered(writer, response_buf, req_id, protocol::RESP_PAGE, |buf| {
                protocol::encode_page_payload_into(&objects, next_cursor.as_deref(), buf)
            })
            .await
        }
        Ok(QueryOutput::Single(obj)) => {
            protocol::write_frame_buffered(writer, response_buf, req_id, protocol::RESP_SINGLE, |buf| {
                protocol::encode_object(&obj, buf)
            })
            .await
        }
        Ok(QueryOutput::Done) => {
            protocol::write_frame_buffered(writer, response_buf, req_id, protocol::RESP_DONE, |_| {}).await
        }
        Ok(QueryOutput::Transaction(out)) => {
            let result = crate::txn::result_to_wire(out);
            protocol::write_frame_buffered(writer, response_buf, req_id, protocol::RESP_TRANSACTION, |buf| {
                protocol::encode_transaction_result_into(&result, buf)
            })
            .await
        }
        Ok(QueryOutput::IdSet { .. }) | Ok(QueryOutput::IdSetWithFields { .. }) => unreachable!(
            "QueryOutput::IdSet variants should be materialized to Objects before leaving execute()"
        ),
        Err(msg) => {
            protocol::write_frame_buffered(writer, response_buf, req_id, protocol::RESP_ERROR, |buf| {
                protocol::encode_error_payload_into(&msg, buf)
            })
            .await
        }
    }
}
