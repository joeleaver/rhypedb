//! Traversals: `get_links`, `get_link_ids` and `get_links_many`, and the
//! edge-index scans and to-one peer lookups they share.

use bytes::Bytes;
use rhypedb_schema::FieldType;
use rhypedb_storage::ReadSnapshot;
use rhypedb_storage::key::KeyBuilder;

use crate::error::{EngineError, EngineResult};
use crate::object::{FieldMap, deserialize_fields};

use super::DatabaseCore;

impl DatabaseCore {
    /// Get all targets of a relationship from a source object.
    /// Returns (target_id, edge_fields) pairs.
    ///
    /// If the field has an @inverse directive, this transparently uses the
    /// reverse edge index of the referenced relationship.
    pub fn get_links(
        &self,
        source_type: &str,
        source_id: u64,
        field_name: &str,
    ) -> EngineResult<Vec<(u64, FieldMap)>> {
        let _ = self.resolve_type_id(source_type)?;
        let type_def = self
            .schema
            .get_type(source_type)
            .ok_or_else(|| EngineError::TypeNotFound(source_type.into()))?;

        let field = type_def.get_field(field_name).ok_or_else(|| {
            self.field_retired_error(source_type, field_name)
                .unwrap_or_else(|| EngineError::FieldNotFound {
                    type_name: source_type.into(),
                    field: field_name.into(),
                })
        })?;

        let snapshot = self.storage.read_snapshot();

        // If this field has @inverse, traverse via the reverse edge index
        // of the referenced relationship.
        if let Some(inv) = field.inverse() {
            let inv_rel_key = format!("{}.{}", inv.type_name, inv.field_name);
            let inv_rel_id =
                *self
                    .rel_ids
                    .get(&inv_rel_key)
                    .ok_or_else(|| EngineError::FieldNotFound {
                        type_name: inv.type_name.clone(),
                        field: inv.field_name.clone(),
                    })?;

            let prefix = KeyBuilder::reverse_edge_prefix(source_id, inv_rel_id);
            return self.scan_prefix_at(&snapshot, &prefix);
        }

        // Direct forward edge scan.
        let rel_key = format!("{source_type}.{field_name}");
        let rel_id = *self
            .rel_ids
            .get(&rel_key)
            .ok_or_else(|| EngineError::FieldNotFound {
                type_name: source_type.into(),
                field: field_name.into(),
            })?;

        let prefix = KeyBuilder::edge_prefix(source_id, rel_id);
        self.scan_prefix_at(&snapshot, &prefix)
    }

    /// The ids [`get_links`](Self::get_links) would return, without decoding
    /// each link's stored value. Through an `@inverse` field that value is the
    /// reverse edge's cover (peer ids and peer copies), which `get_links`
    /// decodes into a FieldMap per link; a caller that only wants the linked
    /// ids — listing a label's messages, say — pays nothing for it here.
    pub fn get_link_ids(
        &self,
        source_type: &str,
        source_id: u64,
        field_name: &str,
    ) -> EngineResult<Vec<u64>> {
        let _ = self.resolve_type_id(source_type)?;
        let type_def = self
            .schema
            .get_type(source_type)
            .ok_or_else(|| EngineError::TypeNotFound(source_type.into()))?;
        let field = type_def.get_field(field_name).ok_or_else(|| {
            self.field_retired_error(source_type, field_name)
                .unwrap_or_else(|| EngineError::FieldNotFound {
                    type_name: source_type.into(),
                    field: field_name.into(),
                })
        })?;
        let prefix = if let Some(inv) = field.inverse() {
            let inv_rel_key = format!("{}.{}", inv.type_name, inv.field_name);
            let inv_rel_id = *self.rel_ids.get(&inv_rel_key).ok_or_else(|| {
                EngineError::FieldNotFound {
                    type_name: inv.type_name.clone(),
                    field: inv.field_name.clone(),
                }
            })?;
            KeyBuilder::reverse_edge_prefix(source_id, inv_rel_id)
        } else {
            let rel_key = format!("{source_type}.{field_name}");
            let rel_id = *self.rel_ids.get(&rel_key).ok_or_else(|| EngineError::FieldNotFound {
                type_name: source_type.into(),
                field: field_name.into(),
            })?;
            KeyBuilder::edge_prefix(source_id, rel_id)
        };
        let snapshot = self.storage.read_snapshot();
        let entries = self.storage.scan_prefix_at(&snapshot, &prefix)?;
        Ok(entries
            .iter()
            .filter(|(k, _)| k.len() >= 8)
            .map(|(k, _)| u64::from_be_bytes(k[k.len() - 8..].try_into().unwrap()))
            .collect())
    }

    /// Batched variant of `get_links`: walk the relation for N source IDs
    /// against ONE memtable/SST lock acquisition. Returns one inner Vec per
    /// input source id (same order), each holding the `(target_id,
    /// edge_fields)` pairs.
    ///
    /// At a single traversal hop this collapses N independent prefix-scan
    /// stacks into one — the per-source iteration still happens, but the
    /// surrounding lock dance and per-call schema/relation lookups are paid
    /// exactly once.
    pub fn get_links_many(
        &self,
        source_type: &str,
        source_ids: &[u64],
        field_name: &str,
    ) -> EngineResult<Vec<Vec<(u64, Bytes)>>> {
        if source_ids.is_empty() {
            return Ok(Vec::new());
        }

        let type_def = self
            .schema
            .get_type(source_type)
            .ok_or_else(|| EngineError::TypeNotFound(source_type.into()))?;

        let field = type_def
            .get_field(field_name)
            .ok_or_else(|| EngineError::FieldNotFound {
                type_name: source_type.into(),
                field: field_name.into(),
            })?;

        // Resolve the relation ID once (forward or inverse) — outside the
        // per-source loop the original get_links was paying.
        let (rel_id, use_inverse) = if let Some(inv) = field.inverse() {
            let inv_rel_key = format!("{}.{}", inv.type_name, inv.field_name);
            let id = *self
                .rel_ids
                .get(&inv_rel_key)
                .ok_or_else(|| EngineError::FieldNotFound {
                    type_name: inv.type_name.clone(),
                    field: inv.field_name.clone(),
                })?;
            (id, true)
        } else {
            let rel_key = format!("{source_type}.{field_name}");
            let id = *self
                .rel_ids
                .get(&rel_key)
                .ok_or_else(|| EngineError::FieldNotFound {
                    type_name: source_type.into(),
                    field: field_name.into(),
                })?;
            (id, false)
        };

        // Build prefixes for the batch. Bytes::clone is cheap (Arc), but the
        // multi_scan API takes `&[u8]` so we keep owned buffers alive
        // alongside the slice views.
        let prefix_bufs: Vec<_> = source_ids
            .iter()
            .map(|sid| {
                if use_inverse {
                    KeyBuilder::reverse_edge_prefix(*sid, rel_id)
                } else {
                    KeyBuilder::edge_prefix(*sid, rel_id)
                }
            })
            .collect();
        let prefix_refs: Vec<&[u8]> = prefix_bufs.iter().map(|p| p.as_ref()).collect();

        let snapshot = self.storage.read_snapshot();
        let raw = self.storage.multi_scan_prefix_at(&snapshot, &prefix_refs)?;

        // Return raw (id, value-bytes) pairs — no FieldMap construction. The
        // executor either hands the bytes to the fusion path's
        // `find_u64_field_in_raw` (forward-1:1 next hop) or to
        // `deserialize_fields` lazily (Filter / terminal materialize). For
        // 2-hop at 1M ratings this avoids ~1000 FieldMap allocations per
        // query.
        Ok(raw
            .into_iter()
            .map(|entries| {
                let mut out = Vec::with_capacity(entries.len());
                for (key, value) in entries {
                    if key.len() < 8 {
                        continue;
                    }
                    let id_bytes: [u8; 8] = key[key.len() - 8..].try_into().unwrap();
                    out.push((u64::from_be_bytes(id_bytes), value));
                }
                out
            })
            .collect())
    }

    /// Where the links of `source_type.field_name` live: the `e:` prefix of
    /// its own relation, or for an `@inverse` field the `r:` prefix of the
    /// relation it inverts.
    pub(super) fn link_scan(&self, source_type: &str, field_name: &str) -> EngineResult<LinkScan> {
        let _ = self.resolve_type_id(source_type)?;
        let type_def = self
            .schema
            .get_type(source_type)
            .ok_or_else(|| EngineError::TypeNotFound(source_type.into()))?;
        let field = type_def.get_field(field_name).ok_or_else(|| {
            self.field_retired_error(source_type, field_name)
                .unwrap_or_else(|| EngineError::FieldNotFound {
                    type_name: source_type.into(),
                    field: field_name.into(),
                })
        })?;
        let FieldType::Relation(rel) = &field.field_type else {
            return Err(EngineError::TypeMismatch {
                field: format!("{source_type}.{field_name}"),
                expected: "a relation".into(),
                got: format!("{:?}", field.field_type),
            });
        };
        let (rel_key, inverse) = match field.inverse() {
            Some(inv) => (format!("{}.{}", inv.type_name, inv.field_name), true),
            None => (format!("{source_type}.{field_name}"), false),
        };
        let rel_id = *self.rel_ids.get(&rel_key).ok_or_else(|| EngineError::FieldNotFound {
            type_name: source_type.into(),
            field: field_name.into(),
        })?;
        Ok(LinkScan {
            rel_id,
            inverse,
            target_type: rel.target_type.clone(),
        })
    }

    /// `type_name.peer` as a forward to-one relation: its relation id and
    /// target type. Anything else is a `TypeMismatch`.
    pub(super) fn to_one_peer(&self, type_name: &str, peer: &str) -> EngineResult<PeerRelation> {
        let type_def = self
            .schema
            .get_type(type_name)
            .ok_or_else(|| EngineError::TypeNotFound(type_name.into()))?;
        let field = type_def.get_field(peer).ok_or_else(|| {
            self.field_retired_error(type_name, peer)
                .unwrap_or_else(|| EngineError::FieldNotFound {
                    type_name: type_name.into(),
                    field: peer.into(),
                })
        })?;
        let rel = match &field.field_type {
            FieldType::Relation(rel) if !rel.is_many && field.inverse().is_none() => rel,
            other => {
                return Err(EngineError::TypeMismatch {
                    field: format!("{type_name}.{peer}"),
                    expected: "a forward to-one relation".into(),
                    got: format!("{other:?}"),
                });
            }
        };
        let rel_id = *self
            .rel_ids
            .get(&format!("{type_name}.{peer}"))
            .ok_or_else(|| EngineError::FieldNotFound {
                type_name: type_name.into(),
                field: peer.into(),
            })?;
        Ok(PeerRelation {
            rel_id,
            target_type: rel.target_type.clone(),
        })
    }

    /// Err unless `type_name.field` is a live (not retired) stored field — not
    /// a relation, whose ids live in the edge index (a relation name would read
    /// as absent from an object but as an id from a copy in a reverse edge).
    pub(super) fn live_field(&self, type_name: &str, field: &str) -> EngineResult<()> {
        let type_def = self
            .schema
            .get_type(type_name)
            .ok_or_else(|| EngineError::TypeNotFound(type_name.into()))?;
        if let Some(def) = type_def.get_field(field) {
            if let FieldType::Relation(_) = def.field_type {
                return Err(EngineError::TypeMismatch {
                    field: format!("{type_name}.{field}"),
                    expected: "a stored field, not a relation".into(),
                    got: format!("{:?}", def.field_type),
                });
            }
            return Ok(());
        }
        Err(self
            .field_retired_error(type_name, field)
            .unwrap_or_else(|| EngineError::FieldNotFound {
                type_name: type_name.into(),
                field: field.into(),
            }))
    }

    /// The target of to-one relation `rel_id` for each of `source_ids` (same
    /// order), read from the forward edge index at `snapshot` in one batched
    /// scan. `None` where a source has no edge.
    pub(super) fn to_one_targets_at(
        &self,
        snapshot: &ReadSnapshot,
        rel_id: u64,
        source_ids: &[u64],
    ) -> EngineResult<Vec<Option<u64>>> {
        let prefixes: Vec<Bytes> = source_ids
            .iter()
            .map(|id| KeyBuilder::edge_prefix(*id, rel_id))
            .collect();
        let refs: Vec<&[u8]> = prefixes.iter().map(|p| p.as_ref()).collect();
        Ok(self
            .storage
            .multi_scan_prefix_at(snapshot, &refs)?
            .into_iter()
            .map(|entries| entries.first().and_then(|(k, _)| trailing_id(k)))
            .collect())
    }

    /// Decode (user_key, value) pairs into (extracted_id, edge_fields).
    /// The ID is the last 8 bytes of the user key.
    pub(super) fn decode_edge_entries(entries: Vec<(Bytes, Bytes)>) -> Vec<(u64, FieldMap)> {
        let mut results = Vec::new();
        for (key, value) in entries {
            if key.len() < 8 {
                continue;
            }
            let id_bytes: [u8; 8] = key[key.len() - 8..].try_into().unwrap();
            let id = u64::from_be_bytes(id_bytes);

            let edge_fields = if value.is_empty() {
                FieldMap::new()
            } else {
                deserialize_fields(&value)
            };

            results.push((id, edge_fields));
        }
        results
    }
}

/// See [`DatabaseCore::link_scan`].
pub(super) struct LinkScan {
    rel_id: u64,
    pub(super) inverse: bool,
    pub(super) target_type: String,
}

impl LinkScan {
    pub(super) fn prefix(&self, source_id: u64) -> Bytes {
        if self.inverse {
            KeyBuilder::reverse_edge_prefix(source_id, self.rel_id)
        } else {
            KeyBuilder::edge_prefix(source_id, self.rel_id)
        }
    }
}

/// See [`DatabaseCore::to_one_peer`].
pub(super) struct PeerRelation {
    pub(super) rel_id: u64,
    pub(super) target_type: String,
}

/// The id at the end of an edge key (`e:`/`r:`, the linked object's id).
pub(super) fn trailing_id(key: &[u8]) -> Option<u64> {
    let tail = key.len().checked_sub(8).map(|start| &key[start..])?;
    Some(u64::from_be_bytes(tail.try_into().ok()?))
}
