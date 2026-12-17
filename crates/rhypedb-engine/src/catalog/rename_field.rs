//! The field-rename verb.

use crate::error::{CatalogError, EngineError, EngineResult};
use bytes::Bytes;
use rhypedb_schema::Schema;
use rhypedb_storage::ReadSnapshot;
use rhypedb_storage::key::KeyBuilder;
use rhypedb_storage::lsm::LsmTree;

use super::*;

/// rename_field verb (card 3/5 phase 2). Mirrors `apply_type_rename_verb`
/// for catalog mutation, then additionally rewrites every object's
/// serialized FieldMap so the field appears under the new name.
///
/// **Scope of rewrite (all in one atomic batch):**
/// * Every `o:<type_id>:*` object — required for correctness because
///   FieldMap entries are keyed by field name natively (see
///   `crates/rhypedb-engine/src/object.rs:130 serialize_fields_into`).
/// * Every `r:<target>:<rel>:<source>` reverse-edge value whose source
///   is an object of this type — the embedded source-side FieldMap is
///   rewritten with the new field name. Without this the executor's
///   cover-fusion fast path returns Objects with the OLD field name
///   (the `cover_v` stamp matches because rename doesn't bump it, so
///   the existing staleness fall-through never fires). Bounded by
///   O(edges from source type via forward relations).
/// * Catalog row `c:E:<type>\x00<old>` → `c:E:<type>\x00<new>`,
///   preserving `field_id` and appending a `RenameRecord`.
///
/// **Atomicity:** the entire rewrite + catalog mutation lands in one
/// LSM batch under `CATALOG_INIT_LOCK`. A 1 M-object rename produces one
/// fsync — fine for planned maintenance, not for hot online use. The
/// resumable-cursor shadow-field design (Epic #3) is the right answer
/// for the latter.
///
/// **Directives (phase 3):** a field carrying `@indexed` / `@unique` /
/// `@vectorize` is supported. `u:`/`i:`/`v:`/`s:` keys are `field_id`-keyed
/// (stable), so only the `@indexed` covering VALUES (full FieldMaps embedding
/// names) are refreshed — via the `cover` maintainer, in the same batch.
/// `@unique` and `@vectorize` need no on-disk rewrite. Relation-field renames
/// go through `apply_relation_rename_verb` instead (separate catalog namespace).
#[allow(clippy::too_many_arguments)]
pub(super) fn apply_field_rename_verb(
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
    cover: Option<&dyn FieldCoverMaintainer>,
) -> EngineResult<()> {
    // No-op rejection.
    if old == new {
        return Err(EngineError::Catalog(CatalogError::RenameNoOp {
            kind: "field",
            name: format!("{type_name}.{old}"),
        }));
    }
    // Identifier safety on the new name (reuses the same validator that
    // gates schema-side identifier names — rejects `\x00`, `:`, `__`,
    // empty, etc.).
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

    // Source field must exist and be live.
    let field_entry = cat
        .field_entries
        .get(&old_qual)
        .ok_or_else(|| EngineError::Catalog(CatalogError::RenameSourceNotFound {
            kind: "field",
            name: old_qual.clone(),
        }))?
        .clone();
    if field_entry.status == TombstoneStatus::Tombstoned {
        return Err(EngineError::Catalog(CatalogError::RenameSourceRetired {
            kind: "field",
            name: old_qual.clone(),
            retired_id: field_entry.id,
            retired_at_ms: field_entry.retired_at_ms.unwrap_or(0),
        }));
    }

    // Target field must not exist (live or tombstoned within this type).
    // We also check the rel_entries side so e.g. `User.movie` (relation
    // field) doesn't clash with a `User.movie` scalar field that gets
    // renamed in.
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
    if cat.tombstoned_field_quals.contains(&new_qual) {
        return Err(EngineError::Catalog(CatalogError::RenameTargetIsRetired {
            kind: "field",
            name: new_qual.clone(),
            retired_id: 0,
        }));
    }

    // History-cap check.
    if field_entry.previous_names.len() + 1 > MAX_RENAME_HISTORY {
        return Err(EngineError::Catalog(
            CatalogError::RenameHistoryCapExceeded {
                kind: "field",
                name: old_qual.clone(),
                cap: MAX_RENAME_HISTORY,
            },
        ));
    }

    // This verb handles scalar/vector fields. Relation fields are routed to
    // `apply_relation_rename_verb` by the dispatch in `apply_migration_with_cover`
    // (they live in `rel_entries`, a different catalog namespace). `@indexed` /
    // `@unique` / `@vectorize` are supported here (phase 3): their keys are
    // field_id-keyed, so only the `@indexed` covers (refreshed below via `cover`)
    // need rewriting.

    // ---- Object FieldMap rewrite ----------------------------------
    // Every existing object of this type encodes the old field name in
    // its serialized FieldMap. Rewrite each one to use the new name
    // before catalog commit, all in the same atomic batch. Skipping
    // this would make reads of the renamed field return None for every
    // pre-rename object.
    let type_id = *cat.type_ids.get(type_name).ok_or_else(|| {
        EngineError::Catalog(CatalogError::RenameSourceNotFound {
            kind: "type",
            name: type_name.into(),
        })
    })?;

    // Map each of this type's fields to its CURRENT bare name keyed by STABLE
    // field_id, for the @indexed cover refresh below. `cat.field_ids` already
    // reflects EARLIER verbs' renames; THIS verb's rename (old→new) is applied as
    // an override because `cat` isn't re-keyed for it until after the object loop
    // (the rewritten object blob already carries `new`). A single old→new remap
    // can't resolve a field that an earlier verb in the same plan renamed, which
    // is why the maintainer takes this map instead.
    let mut current_field_name: std::collections::HashMap<u64, String> =
        std::collections::HashMap::new();
    for (qual, &fid) in &cat.field_ids {
        let (t, f) = split_qualified(qual);
        if t == type_name {
            current_field_name.insert(fid, f.to_string());
        }
    }
    current_field_name.insert(field_entry.id, new.to_string());

    let prefix = KeyBuilder::object_prefix(type_id);
    let entries = overlay.scan_prefix_at(storage, snap, &prefix)?;
    let mut objects_rewritten: u64 = 0;
    // Collect source object IDs for the rev_edge cover rewrite pass
    // below — every rev_edge whose source is one of these objects
    // carries a copy of the source's FieldMap and must be rewritten in
    // the same atomic batch.
    let mut source_object_ids: Vec<u64> = Vec::with_capacity(entries.len());
    for (key, data) in entries {
        // Object key tail is the u64 BE object_id.
        let object_id = if key.len() >= 8 {
            let id_bytes: [u8; 8] = key[key.len() - 8..].try_into().unwrap();
            let id = u64::from_be_bytes(id_bytes);
            source_object_ids.push(id);
            Some(id)
        } else {
            None
        };
        let mut fields = crate::object::deserialize_fields(&data);
        // Only rewrite when the field is present — an object may have
        // been written before the field existed in the schema (legacy
        // path) and just lacks the entry, in which case there's nothing
        // to rename.
        if let Some(value) = fields.remove(old) {
            fields.insert(new.into(), value);
            let new_blob = crate::object::serialize_fields(&fields);
            // Refresh this type's @indexed covering payloads with the renamed
            // blob. A cover is a full copy of the object FieldMap (field names
            // embedded), so a rename stales every i: entry on the type — the
            // renamed field's own AND any sibling's — and a covered
            // `filter_scan_via_index` would otherwise return the old name.
            // field_id is stable, so each rebuilt key overwrites in place. Same
            // atomic batch; no-op without a maintainer or @indexed fields.
            if let (Some(cover), Some(object_id)) = (cover, object_id) {
                puts.extend(cover.rename_index_cover_puts(
                    type_name,
                    object_id,
                    &fields,
                    &new_blob,
                    &current_field_name,
                ));
            }
            puts.push((key.clone(), new_blob));
            objects_rewritten += 1;
        }
    }

    // ---- Reverse-edge cover blob rewrite --------------------------
    // Every rev_edge `r:<target>:<rel>:<source>` whose source is an
    // object of `type_name` carries a copy of the source's FieldMap as
    // its value (the "cover blob" the executor reads on path traversal
    // fast paths). The renamed field lives inside that FieldMap by
    // name, so unless we rewrite the cover in this same atomic batch
    // the executor returns Objects with the OLD field name post-rename
    // (the cover_v stamp matches because rename doesn't bump it, so
    // the existing staleness fall-through never fires).
    //
    // Bounded work: O(edges where source = type_name's objects via a
    // forward relation). Scans `e:<obj_id>:<rel_id>:` to enumerate
    // targets, then reads + rewrites each `r:<tgt>:<rel>:<obj_id>` in
    // place. This verb only ever renames a scalar/vector field (relation
    // fields are routed to `apply_relation_rename_verb`), so the renamed
    // name appears in the cover as the bare `<old>` key only — no
    // `<old>__cover` / `<old>__cover_v` sidecars to touch (those belong to
    // relation fields).
    // Which forward relations' rev-edge covers carry this type's object payloads:
    // derive from the catalog by STABLE rel_id (split each rel qual's type), NOT
    // from the immutable plan `schema`'s field NAMES. In a multi-verb plan an
    // earlier relation rename re-keys `cat.rel_ids`, so a name-based lookup would
    // miss and skip those covers, leaving this scalar field's name stale in them.
    // Mirrors `apply_relation_rename_verb`; inverse relations have no forward edges
    // so the `e:` scan below finds nothing for them (same covers as before).
    let mut forward_rel_ids: Vec<u64> = Vec::new();
    for (qual, &rel_id) in &cat.rel_ids {
        let (t, _) = split_qualified(qual);
        if t == type_name {
            forward_rel_ids.push(rel_id);
        }
    }

    let mut covers_rewritten: u64 = 0;
    for src_id in &source_object_ids {
        for &rel_id in &forward_rel_ids {
            let edge_prefix = KeyBuilder::edge_prefix(*src_id, rel_id);
            let edges = overlay.scan_prefix_at(storage, snap, &edge_prefix)?;
            for (edge_key, _) in edges {
                // Edge key layout: `e:<src 8 BE>:<rel 8 BE>:<tgt 8 BE>`.
                // The last 8 bytes are the target_id.
                if edge_key.len() < 8 {
                    continue;
                }
                let tgt_bytes: [u8; 8] =
                    edge_key[edge_key.len() - 8..].try_into().unwrap();
                let tgt_id = u64::from_be_bytes(tgt_bytes);
                let rev_key = KeyBuilder::reverse_edge(tgt_id, rel_id, *src_id);
                let Some(rev_bytes) = overlay.get_at(storage, snap, &rev_key)? else {
                    continue;
                };
                // Empty cover means "use fall-through" — nothing to rewrite.
                if rev_bytes.is_empty() {
                    continue;
                }
                let mut cover_fields = crate::object::deserialize_fields(&rev_bytes);
                if let Some(v) = cover_fields.remove(old) {
                    cover_fields.insert(new.into(), v);
                    let new_cover = crate::object::serialize_fields(&cover_fields);
                    puts.push((rev_key, new_cover));
                    covers_rewritten += 1;
                }
            }
        }
    }

    // ---- Catalog row mutation -------------------------------------
    let mut new_entry = field_entry.clone();
    let preserved_id = new_entry.id;
    new_entry.previous_names.insert(
        0,
        RenameRecord {
            from: old.into(),
            to: new.into(),
            wall_time_unix_ms: now_ms,
        },
    );
    new_entry.last_renamed_at_ms = Some(now_ms);

    puts.push((
        KeyBuilder::catalog_field(type_name, new),
        encode_id_entry(&new_entry),
    ));
    deletes.push(KeyBuilder::catalog_field(type_name, old));

    // Re-key in-memory catalog maps so subsequent verbs in this same
    // plan observe the new name. Tombstoned-quals set is NOT touched:
    // a rename leaves the old name free for reuse (the field wasn't
    // retired, it was renamed).
    cat.field_ids.remove(&old_qual);
    cat.field_ids.insert(new_qual.clone(), preserved_id);
    if let Some(kind) = cat.field_kinds.remove(&old_qual) {
        cat.field_kinds.insert(new_qual.clone(), kind);
    }
    cat.field_entries.remove(&old_qual);
    cat.field_entries
        .insert(new_qual.clone(), new_entry);

    report.renamed_fields.push(FieldRenamePair {
        type_name: type_name.into(),
        from: old.into(),
        to: new.into(),
        field_id: preserved_id,
        objects_rewritten,
        covers_rewritten,
    });
    Ok(())
}
