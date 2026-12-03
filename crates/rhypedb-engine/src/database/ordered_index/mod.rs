//! Ordered (composite) indexes: the type-level `@index(eq..., order [desc])`.
//!
//! The use case is a feed page, such as "the 50 newest messages whose `place`
//! is P, ordered by `created`, then the next 50", read without decoding the
//! thousands of other messages in that place.
//!
//! ## Layout
//!
//! Every object of the type has exactly one entry per declared index:
//!
//! ```text
//! x:<type_id>:<index_id>:<eq component>...<order component><object id>
//! ```
//!
//! The components are described in [`encode`]. The order component and the
//! id are complemented for a `desc` index, so one forward scan of an
//! equality group yields its rows in the index's order, ties broken by id in
//! the same direction. The LSM has no reverse iterator; the direction lives
//! in the key instead. Entries carry no value: a page fetches its N objects
//! from `o:` by id, which keeps writes small and leaves no copy that could
//! go stale.
//!
//! `index_id` is a hash of the definition (field ids, direction), so it
//! survives field and type renames and changes when the definition changes.
//!
//! ## Maintenance
//!
//! Create, update and delete stage the entry changes in the object's own
//! transaction (see [`DatabaseCore::stage_ordered_index_create`] and its
//! siblings), so an index is never stale and survives a crash exactly as the
//! object does. When an index is first declared on a populated type, it is
//! built at open or reload, and an index whose declaration was removed is
//! swept ([`build`]).
//!
//! ## Reading
//!
//! [`page`] holds the engine API: [`DatabaseCore::ordered_page`] reads one
//! page through an index. [`DatabaseCore::order_objects`] sorts an
//! already-materialized set by the same rule, for orderings no index serves.

mod build;
mod encode;
mod page;

#[cfg(test)]
mod tests;

use std::collections::HashMap;

use bytes::Bytes;
use rhypedb_schema::{OrderedIndexDef, Schema};
use rhypedb_storage::key::KeyBuilder;
use sha2::{Digest, Sha256};

pub use encode::PageCursor;
pub use page::{OrderedPage, OrderedPageRequest};

use super::{DatabaseCore, TombstoneArena};
use crate::error::{EngineError, EngineResult};
use crate::object::{FieldMap, Value};

/// One declared ordered index, resolved to stable ids.
#[derive(Debug, Clone)]
pub(crate) struct OrderedIndex {
    pub(crate) def: OrderedIndexDef,
    pub(crate) index_id: u64,
    /// Catalog field ids of `def.eq_fields`, in order.
    pub(crate) eq_field_ids: Vec<u64>,
    pub(crate) order_field_id: u64,
}

/// type name → its declared ordered indexes, in declaration order.
pub(crate) type OrderedIndexes = HashMap<String, Vec<OrderedIndex>>;

impl OrderedIndex {
    fn new(type_name: &str, def: &OrderedIndexDef, field_ids: &HashMap<String, u64>) -> Self {
        let id_of = |field: &str| field_ids[&format!("{type_name}.{field}")];
        let eq_field_ids: Vec<u64> = def.eq_fields.iter().map(|f| id_of(f)).collect();
        let order_field_id = id_of(&def.order_field);
        Self {
            index_id: index_id(&eq_field_ids, order_field_id, def.descending),
            def: def.clone(),
            eq_field_ids,
            order_field_id,
        }
    }

    /// The definition as the build-state row records it: field count, the
    /// field ids (equality fields, then the order field), the direction.
    fn definition_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(1 + 8 * (self.eq_field_ids.len() + 1) + 1);
        out.push((self.eq_field_ids.len() + 1) as u8);
        for id in self.eq_field_ids.iter().chain(std::iter::once(&self.order_field_id)) {
            out.extend_from_slice(&id.to_be_bytes());
        }
        out.push(u8::from(self.def.descending));
        out
    }

    /// The key of the group of entries whose equality fields hold `eq`
    /// (component bytes, in `def.eq_fields` order).
    fn group_prefix(&self, type_id: u64, eq_components: &[Vec<u8>]) -> Bytes {
        let body: Vec<u8> = eq_components.concat();
        KeyBuilder::ordered_index(type_id, self.index_id, &body)
    }

    /// This index's key for an object holding `fields`.
    pub(crate) fn key(&self, type_id: u64, fields: &FieldMap, object_id: u64) -> Bytes {
        let mut body = Vec::with_capacity(64);
        for field in &self.def.eq_fields {
            encode::push_component(&mut body, fields.get(field));
        }
        let order = encode::component(fields.get(&self.def.order_field));
        body.extend_from_slice(&encode::sort_position(&order, object_id, self.def.descending));
        KeyBuilder::ordered_index(type_id, self.index_id, &body)
    }

    /// The object id at the end of one of this index's keys.
    fn object_id_of(&self, key: &[u8]) -> Option<u64> {
        let tail: [u8; 8] = key.get(key.len().checked_sub(8)?..)?.try_into().ok()?;
        let raw = u64::from_be_bytes(tail);
        Some(if self.def.descending { !raw } else { raw })
    }
}

/// A stable 64-bit id for an index definition. The same fields and
/// direction always give the same id, so an index outlives renames; any
/// change to them gives a new id, so the old entries are swept, not reused.
fn index_id(eq_field_ids: &[u64], order_field_id: u64, descending: bool) -> u64 {
    let mut hasher = Sha256::new();
    hasher.update(b"rhypedb.ordered_index.v1");
    hasher.update((eq_field_ids.len() as u32).to_be_bytes());
    for id in eq_field_ids {
        hasher.update(id.to_be_bytes());
    }
    hasher.update(order_field_id.to_be_bytes());
    hasher.update([u8::from(descending)]);
    u64::from_be_bytes(hasher.finalize()[..8].try_into().unwrap())
}

/// Resolve every type's `@index(...)` declarations against the catalog's
/// field ids. Two declarations hashing to one id would share keys; that is a
/// 64-bit collision, refused rather than assumed away.
pub(crate) fn resolve_ordered_indexes(
    schema: &Schema,
    field_ids: &HashMap<String, u64>,
) -> EngineResult<OrderedIndexes> {
    let mut out = OrderedIndexes::new();
    for (type_name, type_def) in &schema.types {
        if type_def.indexes.is_empty() {
            continue;
        }
        let list: Vec<OrderedIndex> = type_def
            .indexes
            .iter()
            .map(|def| OrderedIndex::new(type_name, def, field_ids))
            .collect();
        for (i, a) in list.iter().enumerate() {
            if list[..i].iter().any(|b| b.index_id == a.index_id) {
                return Err(EngineError::OrderedIndexCorrupt {
                    type_name: type_name.clone(),
                    detail: "two @index declarations hash to the same index id".into(),
                });
            }
        }
        out.insert(type_name.clone(), list);
    }
    Ok(out)
}

impl DatabaseCore {
    fn ordered_indexes_of(&self, type_name: &str) -> &[OrderedIndex] {
        self.ordered_indexes.get(type_name).map_or(&[], Vec::as_slice)
    }

    /// Stage a new object's entries into a create's `puts`.
    pub(super) fn stage_ordered_index_create(
        &self,
        type_name: &str,
        type_id: u64,
        fields: &FieldMap,
        object_id: u64,
        puts: &mut Vec<(Bytes, Bytes)>,
    ) {
        for index in self.ordered_indexes_of(type_name) {
            puts.push((index.key(type_id, fields, object_id), Bytes::new()));
        }
    }

    /// The keys an object holding `fields` has, one per declared index of its
    /// type. An update takes them before merging its changes and hands them
    /// to [`stage_ordered_index_update`](Self::stage_ordered_index_update).
    pub(super) fn ordered_index_keys(
        &self,
        type_name: &str,
        type_id: u64,
        fields: &FieldMap,
        object_id: u64,
    ) -> Vec<Bytes> {
        self.ordered_indexes_of(type_name)
            .iter()
            .map(|index| index.key(type_id, fields, object_id))
            .collect()
    }

    /// Move each entry whose key changed: tombstone the old key, put the
    /// new. An entry whose key is unchanged is left alone, so an update that
    /// touches no indexed field writes nothing here.
    pub(super) fn stage_ordered_index_update(
        &self,
        txn: &mut rhypedb_storage::mvcc::Transaction,
        type_name: &str,
        type_id: u64,
        new_fields: &FieldMap,
        object_id: u64,
        old_keys: &[Bytes],
    ) -> EngineResult<()> {
        for (index, old_key) in self.ordered_indexes_of(type_name).iter().zip(old_keys) {
            let new_key = index.key(type_id, new_fields, object_id);
            if new_key != *old_key {
                self.storage.delete(txn, old_key)?;
                self.storage.put(txn, &new_key, Bytes::new())?;
            }
        }
        Ok(())
    }

    /// Queue a deleted object's entries for tombstoning.
    pub(super) fn stage_ordered_index_delete(
        &self,
        type_name: &str,
        type_id: u64,
        fields: &FieldMap,
        object_id: u64,
        arena: &mut TombstoneArena,
    ) {
        for index in self.ordered_indexes_of(type_name) {
            arena.push_raw(&index.key(type_id, fields, object_id));
        }
    }
}

impl TombstoneArena {
    fn push_raw(&mut self, key: &[u8]) {
        let start = self.buf.len() as u32;
        self.buf.extend_from_slice(key);
        self.ranges.push((start, self.buf.len() as u32));
    }
}

/// Whether `value` may be compared against `field`'s index components: the
/// value's kind is the field's declared kind (as a write would require), or
/// `Null`.
fn check_eq_value(
    type_def: &rhypedb_schema::TypeDef,
    field: &str,
    value: &Value,
) -> EngineResult<()> {
    let field_def = type_def.get_field(field).ok_or_else(|| EngineError::FieldNotFound {
        type_name: type_def.name.clone(),
        field: field.to_string(),
    })?;
    super::validate_value(field_def, value)
}
