//! Bring-your-own vectors: storing caller-supplied vectors directly.

use super::*;

impl Vectorizer {
    /// Ingest a caller-supplied (precomputed) vector for an object's Vector
    /// field — bring-your-own-embeddings, no embedding step. Validates the
    /// dimension against the schema, then stores + indexes it synchronously.
    pub fn ingest_vector(
        &self,
        type_name: &str,
        object_id: u64,
        vector_field: &str,
        vector: &[f32],
    ) -> EngineResult<()> {
        let expected = self.vector_field_dim(type_name, vector_field)?;
        validate_vector(vector_field, vector, expected)?;
        self.store_and_index(type_name, object_id, vector_field, vector, None)
            .map(|_| ())
    }

    /// Batch form of [`ingest_vector`](Self::ingest_vector): validate every row's dimension up front
    /// (so a bad row leaves nothing partially applied), then index all rows and
    /// persist their `v:`/state keys in a SINGLE transaction. Returns the count
    /// ingested. Callers chunk large loads across calls to bound txn size.
    pub fn ingest_vectors(
        &self,
        type_name: &str,
        vector_field: &str,
        rows: &[(u64, Vec<f32>)],
    ) -> EngineResult<usize> {
        if rows.is_empty() {
            return Ok(0);
        }
        let index_key = format!("{type_name}.{vector_field}");
        let expected = self.vector_field_dim(type_name, vector_field)?;
        // Validate EVERY row (dimension + finiteness) before any mutation, so a
        // bad row leaves nothing partially applied. Finiteness matters: a NaN/inf
        // component would otherwise reach the quantizer (NaN silently coerced to
        // an all-zero vector; inf -> NaN -> a panic backstopped in quantize.rs).
        for (_object_id, vector) in rows {
            validate_vector(vector_field, vector, expected)?;
        }
        let index = self
            .indexes
            .read()
            .get(&index_key)
            .cloned()
            .ok_or_else(|| crate::EngineError::FieldNotFound {
                type_name: type_name.into(),
                field: vector_field.into(),
            })?;
        let type_id = self.type_ids[type_name];
        let field_id = self.field_ids[&index_key];

        // Build the HNSW edges for the whole batch in parallel across cores
        // (inserts are concurrency-safe), then persist outside the index.
        index.insert_parallel(rows);
        let mut txn = self.storage.begin_txn();
        for (object_id, vector) in rows {
            self.storage.put(
                &mut txn,
                &KeyBuilder::vector(type_id, *object_id, field_id),
                serialize_f32_vec(vector),
            )?;
            self.storage.put(
                &mut txn,
                &KeyBuilder::vector_state(type_id, *object_id, field_id),
                Bytes::from(vec![VectorState::Indexed as u8]),
            )?;
        }
        self.storage.commit(&mut txn).map_err(|e| match e {
            rhypedb_storage::Error::WriteConflict => crate::EngineError::WriteConflict,
            other => crate::EngineError::Storage(other),
        })?;
        Ok(rows.len())
    }
}
