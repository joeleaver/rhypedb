//! The index rows a deleted object's stored fields produced: the part of
//! `delete_inner`'s walk that reads the object's blob and stages a tombstone
//! for every unique, secondary, ordered and full-text index row of it.

use super::delete_arena::TombstoneArena;
use super::*;

impl DatabaseCore {
    /// Stage into `arena` a tombstone for every index row `fields` (the
    /// object's stored fields, read in `txn`) produced for `(type_id,
    /// object_id)`, and the full-text stats change into `ft_delta`.
    pub(super) fn stage_index_row_tombstones(
        &self,
        txn: &rhypedb_storage::mvcc::Transaction,
        meta: &CascadeMeta,
        (type_id, object_id): (u64, u64),
        fields: &FieldMap,
        arena: &mut TombstoneArena,
        ft_delta: &mut StatsDelta,
    ) -> EngineResult<()> {
        self.stage_ordered_index_delete(&meta.type_name, type_id, fields, object_id, arena);
        if meta.has_unique
            && let Some(type_def) = self.schema.get_type(&meta.type_name)
        {
            for field_def in &type_def.fields {
                if field_def.is_unique()
                    && let Some(value) = fields.get(&field_def.name)
                    && !matches!(value, Value::Null)
                {
                    let field_key = format!("{}.{}", meta.type_name, field_def.name);
                    let field_id = self.field_ids[&field_key];
                    let value_bytes = value_to_index_bytes(value);
                    arena.push_unique_index(type_id, field_id, &value_bytes);
                }
            }
        }
        if let Some(idx_fields) = self.indexed_fields.get(&meta.type_name) {
            for ifd in idx_fields {
                let Some(value) = fields.get(&ifd.name) else {
                    continue;
                };
                if matches!(value, Value::Null) {
                    continue;
                }
                match ifd.kind {
                    IndexedKind::Integer => {
                        if let Some(encoded) = encode_int_for_zone(value) {
                            arena.push_field_index(type_id, ifd.field_id, &encoded, object_id);
                        }
                    }
                    IndexedKind::Bool => {
                        if let Some(encoded) = encode_bool_for_index(value) {
                            arena.push_field_index(type_id, ifd.field_id, &encoded, object_id);
                        }
                    }
                    IndexedKind::Float => {
                        if let Some(encoded) = encode_float_for_index(value) {
                            arena.push_field_index(type_id, ifd.field_id, &encoded, object_id);
                        }
                    }
                    IndexedKind::String => {
                        if let Value::String(s) = value {
                            let encoded = encode_str_for_index(s);
                            arena.push_field_index_var(type_id, ifd.field_id, &encoded, object_id);
                        }
                    }
                    IndexedKind::Bytes => {
                        if let Value::Bytes(b) = value {
                            let encoded = encode_bytes_for_index(b);
                            arena.push_field_index_var(type_id, ifd.field_id, &encoded, object_id);
                        }
                    }
                }
            }
        }

        // Full-text rows: every posting of every term in the value,
        // plus the `l:` doc row. Re-tokenizing the stored value is
        // the only way to enumerate the postings (the index is keyed
        // term-first), and it is exactly what the write path did.
        if let Some(ft_fields) = self.fulltext_fields.get(&meta.type_name) {
            for ff in ft_fields {
                if let Some(Value::String(text)) = fields.get(&ff.name) {
                    // The `l:` row is ALWAYS tombstoned when the value was a
                    // String — even for an object written before `@fulltext`
                    // was added (no rows yet): the tombstone puts the key in
                    // this txn's write set, so a backfill chunk that is
                    // indexing this very object right now conflicts with us
                    // instead of resurrecting a deleted document. The
                    // posting tombstones and the stats delta, though, are
                    // gated on the row's presence (the witness that the
                    // object was indexed and counted).
                    let doc_key = ff.keys.doc(object_id);
                    let was_indexed = self.storage.get(txn, &doc_key)?.is_some();
                    if !was_indexed {
                        arena.push_fulltext_doc(&ff.keys, object_id);
                        continue;
                    }
                    let doc = tokenize_for_index(ff, text);
                    arena.reserve(doc.terms.len() + 1);
                    for (term, _) in &doc.terms {
                        arena.push_fulltext_posting(&ff.keys, &encode_term(term), object_id);
                    }
                    arena.push_fulltext_doc(&ff.keys, object_id);
                    ft_delta.add(type_id, ff.field_id, -1, -(doc.doc_len as i64));
                }
            }
        }
        Ok(())
    }
}
