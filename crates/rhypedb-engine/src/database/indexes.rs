//! Secondary indexes: which fields are indexed or unique, unique lookups,
//! maintaining the field and unique index entries, and materialising index hits
//! (with their covered payload) into objects.

use std::collections::HashMap;

use bytes::Bytes;
use rhypedb_storage::key::KeyBuilder;

use crate::error::{EngineError, EngineResult};
use crate::object::{Object, Value, deserialize_fields};

use super::index_encoding::{
    encode_bool_for_index, encode_bytes_for_index, encode_float_for_index, encode_int_for_zone,
    encode_str_for_index, value_to_index_bytes,
};
use super::{DatabaseCore, IndexedField, IndexedKind};

impl DatabaseCore {
    /// True if `type_name.field_name` has a secondary (`@indexed`) index — i.e.
    /// a `filter_scan` on it takes the real index fast path (`filter_scan_via_index`)
    /// rather than the zone-map-pruned full prefix scan. This reads the same
    /// `indexed_fields` map `filter_scan` consults, so it is authoritative.
    ///
    /// The query planner uses it to decide whether pushing a predicate conjunct
    /// down yields a genuinely sublinear scan (worth doing) versus a full scan
    /// in disguise (better left to the in-memory residual filter).
    pub fn is_field_indexed(&self, type_name: &str, field_name: &str) -> bool {
        self.indexed_fields
            .get(type_name)
            .is_some_and(|fields| fields.iter().any(|f| f.name == field_name))
    }

    /// True if `type_name.field_name` carries a `@unique` constraint — i.e. an
    /// exact `field == value` lookup can be served by [`find_by_unique`](Self::find_by_unique)
    /// (a single `u:` point read yielding ≤1 object) rather than an index/zone
    /// scan. Reads the schema, the same source the `u:` writer consults.
    pub fn is_field_unique(&self, type_name: &str, field_name: &str) -> bool {
        self.schema
            .get_type(type_name)
            .and_then(|td| td.get_field(field_name))
            .is_some_and(|fd| fd.is_unique())
    }

    /// Exact lookup of the one object whose `@unique` `field_name` equals
    /// `value`, or `None` when no row has that value (or the field isn't unique
    /// / doesn't exist). See [`find_by_unique_at`](Self::find_by_unique_at).
    pub fn find_by_unique(
        &self,
        type_name: &str,
        field_name: &str,
        value: &Value,
    ) -> EngineResult<Option<Object>> {
        self.find_by_unique_at(self.storage.read_snapshot(), type_name, field_name, value)
    }

    /// [`find_by_unique`](Self::find_by_unique) at a CALLER-supplied snapshot, so
    /// a planner OR-union mixing a unique probe with index scans reads them all
    /// at one point-in-time. Reads the `u:<type>:<field>:<value>` entry for the
    /// object id, then the object — both under the SAME snapshot. Shadow/retired
    /// fields are stripped as on any other read.
    ///
    /// The query planner uses this as its most selective access path: an
    /// equality on a unique field yields at most one candidate.
    pub fn find_by_unique_at(
        &self,
        snapshot: u64,
        type_name: &str,
        field_name: &str,
        value: &Value,
    ) -> EngineResult<Option<Object>> {
        let type_id = self.resolve_type_id(type_name)?;
        let field_key = format!("{type_name}.{field_name}");
        let Some(&field_id) = self.field_ids.get(&field_key) else {
            return Ok(None);
        };
        let value_bytes = value_to_index_bytes(value);
        let unique_key = KeyBuilder::unique_index(type_id, field_id, &value_bytes);
        let Some(id_bytes) = self.storage.get_at(snapshot, &unique_key)? else {
            return Ok(None);
        };
        if id_bytes.len() < 8 {
            return Ok(None);
        }
        let object_id = u64::from_be_bytes(id_bytes[..8].try_into().unwrap());
        let obj_key = KeyBuilder::object(type_id, object_id);
        let Some(data) = self.storage.get_at(snapshot, &obj_key)? else {
            // Dangling `u:` entry (object gone) — can't happen within one
            // snapshot since both are written atomically, but stay defensive.
            return Ok(None);
        };
        let mut fields = deserialize_fields(&data);
        self.strip_tombstoned_fields(type_name, &mut fields);
        Ok(Some(Object {
            type_name: type_name.into(),
            id: object_id,
            fields,
            raw_fields: None,
        }))
    }

    /// Check that a unique value doesn't already exist, and insert the index entry.
    ///
    /// `staged` records every unique key this transaction has already claimed.
    /// It is required because a buffered `put` is invisible to `storage.get`
    /// (reads resolve at the txn snapshot; the write buffer is write-only), so
    /// without it a second row in the SAME `create_batch` carrying a duplicate
    /// `@unique` value would slip past the committed-data check and both rows
    /// would commit. Callers driving a single object pass a throwaway map.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn check_unique_and_insert(
        &self,
        txn: &mut rhypedb_storage::mvcc::Transaction,
        type_name: &str,
        type_id: u64,
        field_name: &str,
        value: &Value,
        object_id: u64,
        staged: &mut HashMap<Bytes, u64>,
    ) -> EngineResult<()> {
        let field_key = format!("{type_name}.{field_name}");
        let field_id = self.field_ids[&field_key];
        let value_bytes = value_to_index_bytes(value);
        let unique_key = KeyBuilder::unique_index(type_id, field_id, &value_bytes);

        let violation = || EngineError::UniqueViolation {
            type_name: type_name.into(),
            field: field_name.into(),
            value: value.to_string(),
        };

        // Intra-txn check FIRST: catch a duplicate value staged by an earlier
        // row in this same transaction, which the committed-data probe below
        // cannot see (the txn write buffer is write-only).
        if let Some(&staged_id) = staged.get(&unique_key)
            && staged_id != object_id
        {
            return Err(violation());
        }

        if let Some(existing) = self.storage.get(txn, &unique_key)? {
            let existing_id = u64::from_be_bytes(existing[..8].try_into().unwrap());
            if existing_id != object_id {
                return Err(violation());
            }
        }

        let mut id_buf = bytes::BytesMut::with_capacity(8);
        bytes::BufMut::put_u64(&mut id_buf, object_id);
        self.storage.put(txn, &unique_key, id_buf.freeze())?;
        staged.insert(unique_key, object_id);

        Ok(())
    }

    /// Insert a non-unique secondary index entry. The on-disk shape depends
    /// on `kind`:
    ///
    ///   * `Integer` → fixed-width `i:<type>:<field>:<8-byte encoded>:<id>`.
    ///   * `String`  → variable-length `i:<type>:<field>:<escaped>\x00\x00<id>`.
    ///
    /// `covering` is the source object's serialized FieldMap; the entry
    /// stores it (see [`index_cover_payload`](Self::index_cover_payload)) so
    /// `filter_scan_via_index` can reconstruct Objects without an extra
    /// `get_many` probe per match.
    ///
    /// Caller must hold a write txn. Silently no-ops on value-kind mismatches
    /// (e.g. null, or wrong scalar type) — there's nothing to index.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn insert_field_index(
        &self,
        txn: &mut rhypedb_storage::mvcc::Transaction,
        type_id: u64,
        field: &IndexedField,
        value: &Value,
        object_id: u64,
        covering: &Bytes,
    ) -> EngineResult<()> {
        if let Some(key) = build_field_index_key(type_id, field.field_id, field.kind, value, object_id) {
            self.storage.put(txn, &key, self.index_cover_payload(field, covering))?;
        }
        Ok(())
    }

    /// Turn index hits `(object_id, i: value)` — in INDEX order — into
    /// Objects, keeping that order. A covering value builds the row in place;
    /// an empty one (an object over `cover_max_bytes`, or a legacy entry) is
    /// fetched from `o:` at the same snapshot in one batched `get_many_at`
    /// and spliced back into its slot. (Appending the fetched rows at the end,
    /// as this used to, put uncovered rows after covered ones and in id order
    /// — fine while empty values were rare legacy leftovers, wrong once the
    /// size cap makes mixed covered/uncovered results normal.)
    pub(super) fn materialize_index_hits(
        &self,
        snapshot: u64,
        type_name: &str,
        hits: Vec<(u64, Bytes)>,
    ) -> EngineResult<Vec<Object>> {
        let probe_ids: Vec<u64> = hits
            .iter()
            .filter(|(_, v)| v.is_empty())
            .map(|(id, _)| *id)
            .collect();
        let mut probed: HashMap<u64, Object> = if probe_ids.is_empty() {
            HashMap::new()
        } else {
            self.get_many_at(snapshot, type_name, &probe_ids)?
                .into_iter()
                .map(|o| (o.id, o))
                .collect()
        };
        let mut out = Vec::with_capacity(hits.len());
        for (object_id, value) in hits {
            if value.is_empty() {
                // Absent only if the object is gone at this snapshot, which
                // a consistent index never shows — skip rather than invent.
                if let Some(obj) = probed.remove(&object_id) {
                    out.push(obj);
                }
            } else {
                let mut fields = deserialize_fields(&value);
                self.strip_tombstoned_fields(type_name, &mut fields);
                out.push(Object {
                    type_name: type_name.into(),
                    id: object_id,
                    fields,
                    raw_fields: None,
                });
            }
        }
        Ok(out)
    }

    /// The value stored in `field`'s `i:` entry for an object serialized as
    /// `serialized`: the object itself (a covering index — the read builds
    /// the row straight from the entry), or nothing when the field is
    /// `@indexed(cover: false)` or the object is larger than
    /// [`OpenOptions::cover_max_bytes`](super::OpenOptions::cover_max_bytes). An empty value is the
    /// long-standing "not covering" form every index reader already handles
    /// by fetching the row from `o:` (GH #26, GH #98).
    pub(super) fn index_cover_payload(&self, field: &IndexedField, serialized: &Bytes) -> Bytes {
        if !field.cover || serialized.len() > self.opts.cover_max_bytes {
            Bytes::new()
        } else {
            serialized.clone()
        }
    }

    /// Remove a secondary index entry. Same dispatch as `insert_field_index`.
    pub(super) fn remove_field_index(
        &self,
        txn: &mut rhypedb_storage::mvcc::Transaction,
        type_id: u64,
        field_id: u64,
        kind: IndexedKind,
        value: &Value,
        object_id: u64,
    ) -> EngineResult<()> {
        if let Some(key) = build_field_index_key(type_id, field_id, kind, value, object_id) {
            self.storage.delete(txn, &key)?;
        }
        Ok(())
    }

    /// Remove a unique index entry.
    pub(super) fn remove_unique_index(
        &self,
        txn: &mut rhypedb_storage::mvcc::Transaction,
        type_name: &str,
        type_id: u64,
        field_name: &str,
        value: &Value,
    ) -> EngineResult<()> {
        let field_key = format!("{type_name}.{field_name}");
        let field_id = self.field_ids[&field_key];
        let value_bytes = value_to_index_bytes(value);
        let unique_key = KeyBuilder::unique_index(type_id, field_id, &value_bytes);
        self.storage.delete(txn, &unique_key)?;
        Ok(())
    }
}

/// Build the secondary-index key for one `(type_id, field_id, value, object_id)`
/// tuple, picking the encoder + key layout that matches the indexed field's
/// `kind`. Returns `None` when the value isn't representable in the chosen
/// encoder (null, mismatched scalar type) — caller treats that as "nothing
/// to index" and skips the write/delete.
pub(super) fn build_field_index_key(
    type_id: u64,
    field_id: u64,
    kind: IndexedKind,
    value: &Value,
    object_id: u64,
) -> Option<Bytes> {
    match kind {
        IndexedKind::Integer => {
            let encoded = encode_int_for_zone(value)?;
            Some(KeyBuilder::field_index(
                type_id, field_id, &encoded, object_id,
            ))
        }
        IndexedKind::Bool => {
            let encoded = encode_bool_for_index(value)?;
            Some(KeyBuilder::field_index(
                type_id, field_id, &encoded, object_id,
            ))
        }
        IndexedKind::Float => {
            let encoded = encode_float_for_index(value)?;
            Some(KeyBuilder::field_index(
                type_id, field_id, &encoded, object_id,
            ))
        }
        IndexedKind::String => {
            let Value::String(s) = value else { return None };
            let encoded = encode_str_for_index(s);
            Some(KeyBuilder::field_index_var(
                type_id, field_id, &encoded, object_id,
            ))
        }
        IndexedKind::Bytes => {
            let Value::Bytes(b) = value else { return None };
            let encoded = encode_bytes_for_index(b);
            Some(KeyBuilder::field_index_var(
                type_id, field_id, &encoded, object_id,
            ))
        }
    }
}
