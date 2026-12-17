//! Point reads: `get` and the `get_many` family (decoded, projected, columnar,
//! lazy, at a snapshot), and decoding a raw object blob.

use bytes::Bytes;
use rhypedb_storage::ReadSnapshot;
use rhypedb_storage::key::KeyBuilder;

use crate::error::{EngineError, EngineResult};
use crate::object::{FieldMap, Object, Value, deserialize_fields, deserialize_fields_projected};

use super::DatabaseCore;
use super::link_peers::ObjectKeys;

impl DatabaseCore {
    /// Get an object by type and ID.
    pub fn get(&self, type_name: &str, object_id: u64) -> EngineResult<Object> {
        let type_id = self.resolve_type_id(type_name)?;

        let key = KeyBuilder::object(type_id, object_id);
        let snapshot = self.storage.read_snapshot();
        let data =
            self.storage
                .get_at(&snapshot, &key)?
                .ok_or_else(|| EngineError::ObjectNotFound {
                    type_name: type_name.into(),
                    object_id,
                })?;

        let mut fields = deserialize_fields(&data);
        self.strip_tombstoned_fields(type_name, &mut fields);
        Ok(Object {
            type_name: type_name.into(),
            id: object_id,
            fields,
            raw_fields: None,
        })
    }

    /// Batch point lookup for N objects of one type. Acquires the storage
    /// memtable/SST locks ONCE for the whole batch (via `multi_get_at`), and
    /// probes IDs in sorted order so SST sparse-index entries are touched
    /// monotonically (better cache locality).
    ///
    /// Skips IDs that don't exist instead of erroring — at the terminal hop
    /// of a traversal, a missing target is "the edge pointed to a deleted
    /// object" and should drop silently, not abort the whole query.
    pub fn get_many(&self, type_name: &str, ids: &[u64]) -> EngineResult<Vec<Object>> {
        self.get_many_at(&self.storage.read_snapshot(), type_name, ids)
    }

    /// [`get_many`](Self::get_many) reading at a CALLER-supplied snapshot. Used
    /// by the `filter_scan_*_at` legacy non-covering fallback so the per-id
    /// materialization shares the scan's snapshot — keeping a planner
    /// intersection / union a single point-in-time view even on pre-covering
    /// index data.
    pub fn get_many_at(
        &self,
        snapshot: &ReadSnapshot,
        type_name: &str,
        ids: &[u64],
    ) -> EngineResult<Vec<Object>> {
        self.get_many_decoded(snapshot, type_name, ids, |data| deserialize_fields(data))
    }

    /// [`get_many`](Self::get_many) decoding only `fields` of each object —
    /// the batch form of [`get_projected`](Self::get_projected). Same id
    /// handling (sorted, deduplicated, missing ids skipped); each returned
    /// Object's `fields` holds exactly the requested-and-present columns. For
    /// reading one or two fields across many objects (counting unread
    /// messages, say), where a full decode would build every field of every
    /// object only to drop them.
    pub fn get_many_projected(
        &self,
        type_name: &str,
        ids: &[u64],
        fields: &[&str],
    ) -> EngineResult<Vec<Object>> {
        self.get_many_decoded(&self.storage.read_snapshot(), type_name, ids, |data| {
            deserialize_fields_projected(data, fields)
        })
    }

    /// The positional form of [`get_many_projected`](Self::get_many_projected)
    /// for large batches: the `fields` of every existing object among `ids`
    /// (sorted, deduplicated, missing ids skipped), laid out row-major in one
    /// [`Columns`] — no `HashMap` and no type-name `String` per row. Each
    /// `fields` name must be a live field of `type_name`.
    pub fn get_many_columns(
        &self,
        type_name: &str,
        ids: &[u64],
        fields: &[&str],
    ) -> EngineResult<Columns> {
        let type_id = self.resolve_type_id(type_name)?;
        for f in fields {
            self.live_field(type_name, f)?;
        }
        let mut sorted = ids.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        let blobs = self.multi_get_objects_at(&self.storage.read_snapshot(), type_id, &sorted)?;
        let mut out = Columns {
            width: fields.len(),
            ids: Vec::with_capacity(sorted.len()),
            values: Vec::with_capacity(sorted.len() * fields.len()),
        };
        for (id, blob) in sorted.into_iter().zip(blobs) {
            if let Some(blob) = blob {
                out.ids.push(id);
                crate::object::extract_fields_into(&blob, fields, &mut out.values);
            }
        }
        Ok(out)
    }

    fn get_many_decoded(
        &self,
        snapshot: &ReadSnapshot,
        type_name: &str,
        ids: &[u64],
        decode: impl Fn(&Bytes) -> FieldMap,
    ) -> EngineResult<Vec<Object>> {
        let type_id = self.resolve_type_id(type_name)?;

        // Sort + dedup. Streaming traversal already dedups across hops;
        // this is the belt-and-suspenders pass for direct external callers.
        let mut sorted = ids.to_vec();
        sorted.sort_unstable();
        sorted.dedup();

        let values = self.multi_get_objects_at(snapshot, type_id, &sorted)?;

        // Public API: return Objects with `fields` populated. Callers that
        // accept the lazy shortcut should use `get_many_lazy` instead.
        let mut out = Vec::with_capacity(sorted.len());
        for (id, value) in sorted.into_iter().zip(values) {
            if let Some(data) = value {
                let mut fields = decode(&data);
                self.strip_tombstoned_fields(type_name, &mut fields);
                out.push(Object {
                    type_name: type_name.into(),
                    id,
                    fields,
                    raw_fields: None,
                });
            }
        }
        Ok(out)
    }

    /// Lazy variant of `get_many`: returns Objects with `raw_fields = Some(bytes)`
    /// and `fields` empty. The wire encoder (`encode_object`) can ship the
    /// stored payload directly — no `deserialize_fields` + HashMap + drop
    /// cycle. Consumers that read `obj.fields` (predicates, vectorize hook,
    /// HTTP/JSON path) must call `ensure_fields_deserialized` first.
    ///
    /// Used by the executor's terminal materialize, where Objects flow
    /// straight from the LSM to the TCP response without intermediate
    /// inspection. Saves ~50% of per-object materialize cost at 50+ objects
    /// per query (2-hop traversal terminal, filter scan covering path).
    pub fn get_many_lazy(&self, type_name: &str, ids: &[u64]) -> EngineResult<Vec<Object>> {
        let type_id = self.resolve_type_id(type_name)?;

        let mut sorted = ids.to_vec();
        sorted.sort_unstable();
        sorted.dedup();

        let snapshot = self.storage.read_snapshot();
        let values = self.multi_get_objects_at(&snapshot, type_id, &sorted)?;

        // While a field-type migration is in flight, the `o:` blob carries
        // `<field>__shadow` siblings the wire path must never ship. The lazy
        // path ships `raw_fields` verbatim (protocol.rs `encode_object`), so it
        // can't rely on the eager `strip_tombstoned_fields` chokepoint —
        // deserialize + strip + fall back to an eager Object here. Paid only
        // during a migration; the zero-copy fast path is untouched otherwise.
        let migrating = self
            .migrating_field_count
            .load(std::sync::atomic::Ordering::Relaxed)
            > 0;
        // Same for a type with RETIRED fields (a schema shrink): their values stay in the
        // stored blob until rewritten, and shipping `raw_fields` verbatim would return data
        // the schema no longer has.
        let has_retired = self
            .retired_field_names_by_type
            .get(type_name)
            .is_some_and(|names| !names.is_empty());

        let mut out = Vec::with_capacity(sorted.len());
        for (id, value) in sorted.into_iter().zip(values) {
            if let Some(data) = value {
                if migrating || has_retired {
                    let mut fields = deserialize_fields(&data);
                    self.strip_tombstoned_fields(type_name, &mut fields);
                    out.push(Object {
                        type_name: type_name.into(),
                        id,
                        fields,
                        raw_fields: None,
                    });
                } else {
                    out.push(Object::from_raw(type_name.into(), id, data));
                }
            }
        }
        Ok(out)
    }

    /// Decode a raw object blob (from [`for_each_raw_object`](Self::for_each_raw_object))
    /// into an [`Object`], with retired fields stripped as on every read.
    pub fn decode_object(&self, type_name: &str, object_id: u64, data: &Bytes) -> Object {
        let mut fields = deserialize_fields(data);
        self.strip_tombstoned_fields(type_name, &mut fields);
        Object { type_name: type_name.into(), id: object_id, fields, raw_fields: None }
    }

    /// [`decode_object`](Self::decode_object), decoding only `fields`.
    pub fn decode_object_projected(
        &self,
        type_name: &str,
        object_id: u64,
        data: &Bytes,
        fields: &[&str],
    ) -> Object {
        let mut projected = deserialize_fields_projected(data, fields);
        self.strip_tombstoned_fields(type_name, &mut projected);
        Object { type_name: type_name.into(), id: object_id, fields: projected, raw_fields: None }
    }

    /// Column-projected point lookup: like [`get`](Self::get) but deserializes
    /// only `fields` instead of the whole object, skipping the `String`-key +
    /// `Value` allocations for every other field. The returned Object's
    /// `fields` holds exactly the requested-and-present columns.
    ///
    /// A building block for predicate pushdown and intermediate-hop projection;
    /// callers that need the full object should use `get`.
    pub fn get_projected(
        &self,
        type_name: &str,
        object_id: u64,
        fields: &[&str],
    ) -> EngineResult<Object> {
        let type_id = self.resolve_type_id(type_name)?;

        let key = KeyBuilder::object(type_id, object_id);
        let snapshot = self.storage.read_snapshot();
        let data =
            self.storage
                .get_at(&snapshot, &key)?
                .ok_or_else(|| EngineError::ObjectNotFound {
                    type_name: type_name.into(),
                    object_id,
                })?;

        let mut projected = deserialize_fields_projected(&data, fields);
        self.strip_tombstoned_fields(type_name, &mut projected);
        Ok(Object {
            type_name: type_name.into(),
            id: object_id,
            fields: projected,
            raw_fields: None,
        })
    }

    /// The stored blobs of `ids` (sorted, deduplicated) of one type at
    /// `snapshot`, `None` for a missing object. The keys are built into one
    /// buffer instead of one allocation per id.
    pub(super) fn multi_get_objects_at(
        &self,
        snapshot: &ReadSnapshot,
        type_id: u64,
        ids: &[u64],
    ) -> EngineResult<Vec<Option<Bytes>>> {
        let keys = ObjectKeys::new(type_id, ids);
        Ok(self.storage.multi_get_at(snapshot, &keys.refs())?)
    }
}

/// Rows from [`DatabaseCore::get_many_columns`]: `ids[i]`'s values are
/// `row(i)`, one per requested field in request order (`None` where the
/// object has no value for it).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Columns {
    width: usize,
    /// The objects found, ascending.
    pub ids: Vec<u64>,
    values: Vec<Option<Value>>,
}

impl Columns {
    /// Number of rows.
    pub fn len(&self) -> usize {
        self.ids.len()
    }

    /// Whether no object was found.
    pub fn is_empty(&self) -> bool {
        self.ids.is_empty()
    }

    /// Row `i`'s values, in requested-field order.
    pub fn row(&self, i: usize) -> &[Option<Value>] {
        &self.values[i * self.width..(i + 1) * self.width]
    }

    /// `(id, values)` per row, ascending by id.
    pub fn rows(&self) -> impl Iterator<Item = (u64, &[Option<Value>])> {
        self.ids.iter().enumerate().map(|(i, id)| (*id, self.row(i)))
    }
}
