//! Restoring raw vector values (`restore_vectors`): a `Vector` field's `v:`
//! keys written under their original object ids, as a logical import ships
//! them.

use bytes::Bytes;
use rhypedb_schema::FieldType;
use rhypedb_storage::key::KeyBuilder;

use crate::error::{EngineError, EngineResult};

use super::DatabaseCore;

impl DatabaseCore {
    /// Bulk-write raw vector values for a `Vector` field, preserving object ids.
    /// Each `bytes` is the verbatim `v:` payload (big-endian f32, exactly what
    /// the export shipped), so this is a lossless restore.
    ///
    /// It writes ONLY the `v:<type_id>:<object_id>:<field_id>` source-of-truth
    /// keys — NOT the HNSW graph. The graph is rebuilt from these keys on the
    /// next open ONLY when the `.bin` snapshot is absent or its config mismatches
    /// (a full `rebuild_index_from_lsm`); against a warm dir whose snapshot
    /// already holds these ids the open takes the delta path and SKIPS ids
    /// already in the graph, so an OVERWRITE would not reach the graph. Callers
    /// overwriting vectors must therefore clear `hnsw_*.bin` first — the offline
    /// import does (it stages into a fresh dir). So a logical import reconstructs
    /// vector search with no vectorizer/embedder at import time; search comes
    /// back recall-equivalent after the rebuild.
    ///
    /// Each payload's length must be `dims * 4` for the field's declared
    /// `Vector<dims>`. All-or-nothing per call (one txn / commit).
    pub fn restore_vectors(
        &self,
        type_name: &str,
        field_name: &str,
        rows: &[(u64, Bytes)],
    ) -> EngineResult<()> {
        if rows.is_empty() {
            return Ok(());
        }
        let _migration_guard = self.migration_lock.read();
        let _maintenance_guard = self.maintenance_lock.read();
        let (type_id, field_id) = self.resolve_field_id(type_name, field_name)?;

        let type_def = self
            .schema
            .get_type(type_name)
            .ok_or_else(|| EngineError::TypeNotFound(type_name.into()))?;
        let field_def = type_def
            .get_field(field_name)
            .ok_or_else(|| EngineError::FieldNotFound {
                type_name: type_name.into(),
                field: field_name.into(),
            })?;
        let expected_len = match &field_def.field_type {
            FieldType::Vector(v) => v.dimensions as usize * 4,
            _ => {
                return Err(EngineError::TypeMismatch {
                    field: field_name.into(),
                    expected: "Vector field".into(),
                    got: "non-vector field".into(),
                });
            }
        };

        let mut txn = self.storage.begin_txn();
        let mut puts: Vec<(Bytes, Bytes)> = Vec::with_capacity(rows.len());
        for (object_id, bytes) in rows {
            if bytes.len() != expected_len {
                return Err(EngineError::TypeMismatch {
                    field: field_name.into(),
                    expected: format!("{expected_len} bytes (dims*4)"),
                    got: format!("{} bytes", bytes.len()),
                });
            }
            puts.push((KeyBuilder::vector(type_id, *object_id, field_id), bytes.clone()));
        }
        self.storage
            .put_batch(&mut txn, &puts)
            .map_err(EngineError::Storage)?;
        self.storage.commit(&mut txn).map_err(|e| match e {
            rhypedb_storage::Error::WriteConflict => EngineError::WriteConflict,
            other => EngineError::Storage(other),
        })?;
        Ok(())
    }
}
