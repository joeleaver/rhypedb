//! The relation-rename verb.

use crate::error::{CatalogError, EngineError, EngineResult};
use bytes::Bytes;
use rhypedb_schema::Schema;
use rhypedb_storage::ReadSnapshot;
use rhypedb_storage::key::KeyBuilder;
use rhypedb_storage::lsm::LsmTree;

use super::*;

/// rename_field verb for a RELATION field (phase 3). Relation fields live in
/// the `rel_entries` catalog namespace (not `field_entries`) and — unlike
/// scalar fields — are NOT stored in object payloads. They live in the edge
/// index: forward edges `e:<src>:<rel_id>:<tgt>` and reverse edges
/// `r:<tgt>:<rel_id>:<src>`, both keyed by the STABLE `rel_id`. So a relation
/// rename rewrites no object blobs and no edge KEYS. What DOES embed the
/// relation field NAME is:
///   * the catalog row `c:R:<type>\x00<name>` (re-keyed, `field_id` preserved,
///     `RenameRecord` appended), and
///   * reverse-edge COVER blobs — `<name>: U64(target)` for the linked relation
///     and, for every OTHER forward-1:1 relation of the source, the peer
///     sidecars `<name>__cover` / `<name>__cover_v`.
///
/// Both are rewritten here in one atomic batch. In-memory name-keyed caches
/// (`incoming_relations`, `cascade_meta`) are rebuilt on the mandatory
/// post-rename reopen, so cascade-delete then resolves the new name correctly.
#[allow(clippy::too_many_arguments)]
pub(super) fn apply_relation_rename_verb(
    storage: &LsmTree,
    _schema: &Schema,
    snap: &ReadSnapshot,
    overlay: &WriteOverlay,
    cat: &mut Catalog,
    type_name: &str,
    old: &str,
    new: &str,
    now_ms: u64,
    puts: &mut Vec<(Bytes, Bytes)>,
    deletes: &mut Vec<Bytes>,
    report: &mut MigrationReport,
) -> EngineResult<()> {
    // No-op rejection.
    if old == new {
        return Err(EngineError::Catalog(CatalogError::RenameNoOp {
            kind: "field",
            name: format!("{type_name}.{old}"),
        }));
    }
    check_identifier(new)?;

    // Parent type must exist and be live.
    let type_entry = cat
        .type_entries
        .get(type_name)
        .ok_or_else(|| {
            EngineError::Catalog(CatalogError::RenameSourceNotFound {
                kind: "type",
                name: type_name.into(),
            })
        })?
        .clone();
    if type_entry.status == TombstoneStatus::Tombstoned {
        return Err(EngineError::Catalog(CatalogError::RenameSourceRetired {
            kind: "type",
            name: type_name.into(),
            retired_id: type_entry.id,
            retired_at_ms: type_entry.retired_at_ms.unwrap_or(0),
        }));
    }

    let old_qual = format!("{type_name}.{old}");
    let new_qual = format!("{type_name}.{new}");

    // Source relation must exist and be live.
    let rel_entry = cat
        .rel_entries
        .get(&old_qual)
        .ok_or_else(|| {
            EngineError::Catalog(CatalogError::RenameSourceNotFound {
                kind: "field",
                name: old_qual.clone(),
            })
        })?
        .clone();
    if rel_entry.status == TombstoneStatus::Tombstoned {
        return Err(EngineError::Catalog(CatalogError::RenameSourceRetired {
            kind: "field",
            name: old_qual.clone(),
            retired_id: rel_entry.id,
            retired_at_ms: rel_entry.retired_at_ms.unwrap_or(0),
        }));
    }

    // Target name must not collide with a live/retired field OR relation.
    if let Some(existing) = cat.field_entries.get(&new_qual) {
        if existing.status == TombstoneStatus::Tombstoned {
            return Err(EngineError::Catalog(CatalogError::RenameTargetIsRetired {
                kind: "field",
                name: new_qual.clone(),
                retired_id: existing.id,
            }));
        }
        return Err(EngineError::Catalog(CatalogError::RenameTargetCollision {
            kind: "field",
            name: new_qual.clone(),
            existing_id: existing.id,
        }));
    }
    if let Some(existing) = cat.rel_entries.get(&new_qual) {
        if existing.status == TombstoneStatus::Tombstoned {
            return Err(EngineError::Catalog(CatalogError::RenameTargetIsRetired {
                kind: "field",
                name: new_qual.clone(),
                retired_id: existing.id,
            }));
        }
        return Err(EngineError::Catalog(CatalogError::RenameTargetCollision {
            kind: "field",
            name: new_qual.clone(),
            existing_id: existing.id,
        }));
    }
    if cat.tombstoned_field_quals.contains(&new_qual)
        || cat.tombstoned_rel_quals.contains(&new_qual)
    {
        return Err(EngineError::Catalog(CatalogError::RenameTargetIsRetired {
            kind: "field",
            name: new_qual.clone(),
            retired_id: 0,
        }));
    }

    // History-cap check.
    if rel_entry.previous_names.len() + 1 > MAX_RENAME_HISTORY {
        return Err(EngineError::Catalog(
            CatalogError::RenameHistoryCapExceeded {
                kind: "field",
                name: old_qual.clone(),
                cap: MAX_RENAME_HISTORY,
            },
        ));
    }

    // ---- Reverse-edge cover rewrite -------------------------------
    // The relation NAME appears inside reverse-edge cover blobs in two roles:
    //   (a) the renamed relation's OWN rev_edges carry `<old>: U64(target)`;
    //   (b) every OTHER forward-1:1 relation's rev_edge cover carries the peer
    //       sidecars `<old>`, `<old>__cover`, `<old>__cover_v`.
    // Scan every live relation of this type from the CATALOG (schema-shape
    // independent — robust whether the caller passed a pre- or post-rename
    // schema), walk each source object's forward edges, and rewrite the
    // matching keys in each target's rev_edge value. Inverse relations have no
    // forward edges (the scan finds nothing); many-relations have empty covers
    // (skipped). Bounded by O(edges out of this type's objects).
    let type_id = *cat.type_ids.get(type_name).ok_or_else(|| {
        EngineError::Catalog(CatalogError::RenameSourceNotFound {
            kind: "type",
            name: type_name.into(),
        })
    })?;
    let mut rel_ids: Vec<u64> = Vec::new();
    for (qual, &rid) in &cat.rel_ids {
        let (t, _) = split_qualified(qual);
        if t == type_name {
            rel_ids.push(rid);
        }
    }
    let obj_prefix = KeyBuilder::object_prefix(type_id);
    let obj_entries = overlay.scan_prefix_at(storage, snap, &obj_prefix)?;
    let mut source_ids: Vec<u64> = Vec::with_capacity(obj_entries.len());
    for (key, _) in &obj_entries {
        if key.len() >= 8 {
            let id_bytes: [u8; 8] = key[key.len() - 8..].try_into().unwrap();
            source_ids.push(u64::from_be_bytes(id_bytes));
        }
    }

    let old_cover = format!("{old}__cover");
    let old_cover_v = format!("{old}__cover_v");
    let new_cover = format!("{new}__cover");
    let new_cover_v = format!("{new}__cover_v");

    let mut covers_rewritten: u64 = 0;
    for src_id in &source_ids {
        for &rel_id in &rel_ids {
            let edge_prefix = KeyBuilder::edge_prefix(*src_id, rel_id);
            let edges = overlay.scan_prefix_at(storage, snap, &edge_prefix)?;
            for (edge_key, _) in edges {
                if edge_key.len() < 8 {
                    continue;
                }
                let tgt_bytes: [u8; 8] = edge_key[edge_key.len() - 8..].try_into().unwrap();
                let tgt_id = u64::from_be_bytes(tgt_bytes);
                let rev_key = KeyBuilder::reverse_edge(tgt_id, rel_id, *src_id);
                let Some(rev_bytes) = overlay.get_at(storage, snap, &rev_key)? else {
                    continue;
                };
                if rev_bytes.is_empty() {
                    continue;
                }
                let mut cover_fields = crate::object::deserialize_fields(&rev_bytes);
                let mut changed = false;
                if let Some(v) = cover_fields.remove(old) {
                    cover_fields.insert(new.into(), v);
                    changed = true;
                }
                if let Some(v) = cover_fields.remove(&old_cover) {
                    cover_fields.insert(new_cover.clone(), v);
                    changed = true;
                }
                if let Some(v) = cover_fields.remove(&old_cover_v) {
                    cover_fields.insert(new_cover_v.clone(), v);
                    changed = true;
                }
                if changed {
                    let new_blob = crate::object::serialize_fields(&cover_fields);
                    puts.push((rev_key, new_blob));
                    covers_rewritten += 1;
                }
            }
        }
    }

    // ---- Catalog row mutation -------------------------------------
    // A relation field has TWO catalog rows: the generic field row (`c:E:`,
    // tracked in field_entries/field_ids/field_kinds) AND the relation row
    // (`c:R:`, tracked in rel_entries/rel_ids). Re-key BOTH, each preserving its
    // own id and appending a RenameRecord. The Tombstoned-quals sets are NOT
    // touched: a rename leaves the old name free for reuse.
    let preserved_field_id = if let Some(field_entry) = cat.field_entries.get(&old_qual).cloned() {
        let mut new_field_entry = field_entry;
        let id = new_field_entry.id;
        new_field_entry.previous_names.insert(
            0,
            RenameRecord {
                from: old.into(),
                to: new.into(),
                wall_time_unix_ms: now_ms,
            },
        );
        new_field_entry.last_renamed_at_ms = Some(now_ms);
        puts.push((
            KeyBuilder::catalog_field(type_name, new),
            encode_id_entry(&new_field_entry),
        ));
        deletes.push(KeyBuilder::catalog_field(type_name, old));
        cat.field_ids.remove(&old_qual);
        cat.field_ids.insert(new_qual.clone(), id);
        if let Some(kind) = cat.field_kinds.remove(&old_qual) {
            cat.field_kinds.insert(new_qual.clone(), kind);
        }
        cat.field_entries.remove(&old_qual);
        cat.field_entries.insert(new_qual.clone(), new_field_entry);
        id
    } else {
        // A relation with no generic field row should not happen, but report
        // the rel_id rather than panic.
        rel_entry.id
    };

    let mut new_rel_entry = rel_entry.clone();
    let preserved_rel_id = new_rel_entry.id;
    new_rel_entry.previous_names.insert(
        0,
        RenameRecord {
            from: old.into(),
            to: new.into(),
            wall_time_unix_ms: now_ms,
        },
    );
    new_rel_entry.last_renamed_at_ms = Some(now_ms);
    puts.push((
        KeyBuilder::catalog_rel(type_name, new),
        encode_id_entry(&new_rel_entry),
    ));
    deletes.push(KeyBuilder::catalog_rel(type_name, old));
    cat.rel_ids.remove(&old_qual);
    cat.rel_ids.insert(new_qual.clone(), preserved_rel_id);
    cat.rel_entries.remove(&old_qual);
    cat.rel_entries.insert(new_qual.clone(), new_rel_entry);

    report.renamed_fields.push(FieldRenamePair {
        type_name: type_name.into(),
        from: old.into(),
        to: new.into(),
        field_id: preserved_field_id,
        objects_rewritten: 0,
        covers_rewritten,
    });
    Ok(())
}
