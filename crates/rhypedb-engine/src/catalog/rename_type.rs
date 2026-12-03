//! The type-rename verb.

use crate::error::{CatalogError, EngineError, EngineResult};
use bytes::Bytes;
use rhypedb_storage::key::KeyBuilder;

use super::*;

pub(super) fn apply_type_rename_verb(
    cat: &mut Catalog,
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
            kind: "type",
            name: old.into(),
        }));
    }
    // Identifier safety on the new name.
    check_identifier(new)?;

    // Source must exist and be live.
    let entry = cat
        .type_entries
        .get(old)
        .ok_or_else(|| EngineError::Catalog(CatalogError::RenameSourceNotFound {
            kind: "type",
            name: old.into(),
        }))?;
    if entry.status == TombstoneStatus::Tombstoned {
        return Err(EngineError::Catalog(CatalogError::RenameSourceRetired {
            kind: "type",
            name: old.into(),
            retired_id: entry.id,
            retired_at_ms: entry.retired_at_ms.unwrap_or(0),
        }));
    }

    // Target must not exist (live or tombstoned).
    if let Some(existing) = cat.type_entries.get(new) {
        if existing.status == TombstoneStatus::Tombstoned {
            return Err(EngineError::Catalog(
                CatalogError::RenameTargetIsRetired {
                    kind: "type",
                    name: new.into(),
                    retired_id: existing.id,
                },
            ));
        }
        return Err(EngineError::Catalog(CatalogError::RenameTargetCollision {
            kind: "type",
            name: new.into(),
            existing_id: existing.id,
        }));
    }
    if cat.tombstoned_type_names.contains(new) {
        // Tombstoned but absent from type_entries — would only happen
        // if the row was deleted out-of-band; treat as retired.
        return Err(EngineError::Catalog(CatalogError::RenameTargetIsRetired {
            kind: "type",
            name: new.into(),
            retired_id: 0,
        }));
    }

    // History-cap check.
    if entry.previous_names.len() + 1 > MAX_RENAME_HISTORY {
        return Err(EngineError::Catalog(
            CatalogError::RenameHistoryCapExceeded {
                kind: "type",
                name: old.into(),
                cap: MAX_RENAME_HISTORY,
            },
        ));
    }

    // Mutate: rewrite the type entry's key from `old` to `new`,
    // preserving every existing field (including unknown TLVs) and
    // appending one RenameRecord.
    let mut new_entry = entry.clone();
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

    // Stage catalog row mutation: put the new key, delete the old.
    puts.push((
        KeyBuilder::catalog_type(new),
        encode_id_entry(&new_entry),
    ));
    deletes.push(KeyBuilder::catalog_type(old));

    // Cascade: rewrite every c:E:<old>\x00field and c:R:<old>\x00field
    // row to use the new type name. The TLV body is preserved verbatim,
    // including tombstoned children's retirement metadata and any
    // unknown TLVs from a future binary.
    let mut child_field_quals: Vec<String> = Vec::new();
    for qual in cat.field_entries.keys() {
        let (t, _) = split_qualified(qual);
        if t == old {
            child_field_quals.push(qual.clone());
        }
    }
    for qual in &child_field_quals {
        let (_, f) = split_qualified(qual);
        let f_owned = f.to_string();
        if let Some(field_entry) = cat.field_entries.get(qual).cloned() {
            puts.push((
                KeyBuilder::catalog_field(new, &f_owned),
                encode_id_entry(&field_entry),
            ));
            deletes.push(KeyBuilder::catalog_field(old, &f_owned));
            // Re-key in-memory maps.
            let new_qual = format!("{}.{}", new, f_owned);
            if let Some(id) = cat.field_ids.remove(qual) {
                cat.field_ids.insert(new_qual.clone(), id);
            }
            if let Some(kind) = cat.field_kinds.remove(qual) {
                cat.field_kinds.insert(new_qual.clone(), kind);
            }
            cat.field_entries.remove(qual);
            cat.field_entries.insert(new_qual.clone(), field_entry);
            // Re-key tombstoned name set if applicable.
            if cat.tombstoned_field_quals.remove(qual) {
                cat.tombstoned_field_quals.insert(new_qual);
            }
        }
    }

    let mut child_rel_quals: Vec<String> = Vec::new();
    for qual in cat.rel_entries.keys() {
        let (t, _) = split_qualified(qual);
        if t == old {
            child_rel_quals.push(qual.clone());
        }
    }
    for qual in &child_rel_quals {
        let (_, f) = split_qualified(qual);
        let f_owned = f.to_string();
        if let Some(rel_entry) = cat.rel_entries.get(qual).cloned() {
            puts.push((
                KeyBuilder::catalog_rel(new, &f_owned),
                encode_id_entry(&rel_entry),
            ));
            deletes.push(KeyBuilder::catalog_rel(old, &f_owned));
            let new_qual = format!("{}.{}", new, f_owned);
            if let Some(id) = cat.rel_ids.remove(qual) {
                cat.rel_ids.insert(new_qual.clone(), id);
            }
            cat.rel_entries.remove(qual);
            cat.rel_entries.insert(new_qual.clone(), rel_entry);
            if cat.tombstoned_rel_quals.remove(qual) {
                cat.tombstoned_rel_quals.insert(new_qual);
            }
        }
    }

    // Re-key the type maps. Tombstoned name set is NOT touched: the
    // old name is now FREE to be reused (the type wasn't retired, it
    // was renamed). The new name is alive at the same numeric id.
    cat.type_ids.remove(old);
    cat.type_ids.insert(new.into(), preserved_id);
    cat.type_entries.remove(old);
    cat.type_entries.insert(new.into(), new_entry);

    report.renamed_types.push(RenamePair {
        from: old.into(),
        to: new.into(),
        id: preserved_id,
    });
    Ok(())
}
