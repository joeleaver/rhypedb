//! Reconciling an initialized catalog against the schema (drops, kind
//! changes, additive allocation) and the schema digest that lets an unchanged
//! schema skip it.

use crate::error::{CatalogError, EngineError, EngineResult};
use bytes::Bytes;
use rhypedb_schema::{FieldType, Schema};
use rhypedb_storage::key::KeyBuilder;
use rhypedb_storage::lsm::LsmTree;
use sha2::{Digest, Sha256};
use std::collections::HashSet;

use super::*;

// =====================================================================
// RECONCILE — schema diff against existing catalog
// =====================================================================

pub(super) fn reconcile_into_txn(
    storage: &LsmTree,
    schema: &Schema,
    cat: &mut Catalog,
    allow_schema_shrink: bool,
    new_digest: &[u8; 32],
    txn: &mut rhypedb_storage::mvcc::Transaction,
) -> EngineResult<()> {
    let now_ms = now_unix_millis();

    // PASS 1 — detect drops. Drops are catalog entries the new schema
    // doesn't name. Already-tombstoned entries are excluded; they're
    // not "drops" — they're already retired.
    let mut dropped_types: Vec<String> = cat
        .type_ids
        .keys()
        .filter(|t| !schema.types.contains_key(t.as_str()))
        .filter(|t| !cat.tombstoned_type_names.contains(t.as_str()))
        .cloned()
        .collect();
    dropped_types.sort();

    let mut dropped_fields: Vec<String> = Vec::new();
    let mut dropped_rels: Vec<String> = Vec::new();
    for qual in cat.field_ids.keys() {
        if cat.tombstoned_field_quals.contains(qual.as_str()) {
            continue;
        }
        let (t, f) = split_qualified(qual);
        match schema.types.get(t) {
            None => {} // already captured as a type drop
            Some(td) if td.fields.iter().all(|fd| fd.name != f) => {
                dropped_fields.push(qual.clone());
            }
            _ => {}
        }
    }
    for qual in cat.rel_ids.keys() {
        if cat.tombstoned_rel_quals.contains(qual.as_str()) {
            continue;
        }
        let (t, f) = split_qualified(qual);
        match schema.types.get(t) {
            None => {}
            Some(td) => {
                match td.fields.iter().find(|x| x.name == f) {
                    None => dropped_rels.push(qual.clone()),
                    Some(fd) if !matches!(fd.field_type, FieldType::Relation(_)) => {
                        // Relation became a scalar. The catalog drop
                        // surfaces here; the accompanying kind change
                        // on the matching field also fires in PASS 2.
                        dropped_rels.push(qual.clone());
                    }
                    _ => {}
                }
            }
        }
    }
    dropped_fields.sort();
    dropped_rels.sort();

    let has_drops =
        !dropped_types.is_empty() || !dropped_fields.is_empty() || !dropped_rels.is_empty();

    if has_drops && !allow_schema_shrink {
        return Err(EngineError::Catalog(CatalogError::SchemaShrinkRequiresOptIn {
            dropped_types,
            dropped_fields,
            dropped_rels,
        }));
    }

    // PASS 1a — refuse re-binding a retired name. If the schema names
    // a type/field/relation that the catalog has tombstoned, using it
    // would either silently resurrect the retired numeric ID's data
    // (if we used the old ID) or — worse — allocate a fresh ID and
    // strand the retired data. Refuse loudly. Runs UNCONDITIONAL of
    // `allow_schema_shrink` because the shrink flag governs DROPS,
    // not REBINDS — even a non-shrinking reopen must not rebind a
    // retired name.
    for schema_type in schema.types.keys() {
        if cat.tombstoned_type_names.contains(schema_type.as_str()) {
            let retired_id = cat
                .type_entries
                .get(schema_type.as_str())
                .map(|e| e.id)
                .unwrap_or(0);
            return Err(EngineError::Catalog(
                CatalogError::NameReuseOfRetiredEntry {
                    kind: "type",
                    name: schema_type.clone(),
                    retired_id,
                },
            ));
        }
    }
    for (type_name, type_def) in &schema.types {
        for field in &type_def.fields {
            let qual = format!("{}.{}", type_name, field.name);
            let is_rel = matches!(field.field_type, FieldType::Relation(_));
            if cat.tombstoned_field_quals.contains(qual.as_str()) {
                let retired_id = cat
                    .field_entries
                    .get(qual.as_str())
                    .map(|e| e.id)
                    .unwrap_or(0);
                return Err(EngineError::Catalog(
                    CatalogError::NameReuseOfRetiredEntry {
                        kind: "field",
                        name: qual,
                        retired_id,
                    },
                ));
            }
            if is_rel && cat.tombstoned_rel_quals.contains(qual.as_str()) {
                let retired_id = cat
                    .rel_entries
                    .get(qual.as_str())
                    .map(|e| e.id)
                    .unwrap_or(0);
                return Err(EngineError::Catalog(
                    CatalogError::NameReuseOfRetiredEntry {
                        kind: "relation",
                        name: qual,
                        retired_id,
                    },
                ));
            }
        }
    }

    // PASS 1b — cascade closure: for every dropped type, add ALL of
    // its catalog-known fields and relations to the dropped sets so we
    // tombstone the whole subtree in one commit. Tag them as
    // CascadeParentRetired so observability tells the right story.
    let mut cascaded_fields: HashSet<String> = HashSet::new();
    let mut cascaded_rels: HashSet<String> = HashSet::new();
    if !dropped_types.is_empty() {
        let dropped_type_set: HashSet<&str> =
            dropped_types.iter().map(String::as_str).collect();
        for qual in cat.field_ids.keys() {
            if cat.tombstoned_field_quals.contains(qual.as_str()) {
                continue;
            }
            let (t, _) = split_qualified(qual);
            if dropped_type_set.contains(t) && !dropped_fields.contains(qual) {
                cascaded_fields.insert(qual.clone());
            }
        }
        for qual in cat.rel_ids.keys() {
            if cat.tombstoned_rel_quals.contains(qual.as_str()) {
                continue;
            }
            let (t, _) = split_qualified(qual);
            if dropped_type_set.contains(t) && !dropped_rels.contains(qual) {
                cascaded_rels.insert(qual.clone());
            }
        }
    }

    // PASS 2 — detect kind changes.
    //
    // A kind mismatch is normally a fatal `FieldKindChanged` (the operator
    // changed a field's type without a migration verb). BUT during an
    // in-flight chunked field-type migration the catalog kind is still the
    // SOURCE while the operator has reopened with the TARGET schema — the
    // legitimate "resume me" state. Recognise a *drivable* plan migrating
    // exactly `cat_kind -> want_kind` for this field and accept it; the
    // open path's `auto_resume_migrations` arms the double-write hook and
    // (once the converter is registered) drives the cutover that flips the
    // catalog to match. Only a drivable plan licenses the mismatch — a `Failed` /
    // `AwaitingConverter` plan does NOT (it's parked, not in motion).
    let migration_plans = scan_migration_plans(storage, txn.snapshot())?;
    for (qual, &cat_kind) in &cat.field_kinds {
        let (t, f) = split_qualified(qual);
        let Some(td) = schema.types.get(t) else {
            continue;
        };
        let Some(fd) = td.fields.iter().find(|x| x.name == f) else {
            continue;
        };
        let want_kind = schema_kind_byte(&fd.field_type);
        if cat_kind != want_kind
            && resumable_plan_for_kind_change(&migration_plans, t, f, cat_kind, want_kind).is_none()
        {
            return Err(EngineError::Catalog(CatalogError::FieldKindChanged {
                qualified: qual.clone(),
                was: kind_name(cat_kind),
                now: kind_name(want_kind),
            }));
        }
    }

    // PASS 3 — additive allocation. Deterministic order so two racing
    // additive opens with the same schema delta compute identical IDs.
    let mut puts: Vec<(Bytes, Bytes)> = Vec::new();

    let mut new_type_names: Vec<String> = schema
        .types
        .keys()
        .filter(|t| !cat.type_ids.contains_key(t.as_str()))
        .cloned()
        .collect();
    new_type_names.sort();
    for name in &new_type_names {
        let id = cat.next_type;
        cat.next_type = checked_bump("type", cat.next_type)?;
        let entry = IdEntry::fresh(id, kind_byte::UNSET, now_ms);
        puts.push((KeyBuilder::catalog_type(name), encode_id_entry(&entry)));
        cat.insert_type(name.clone(), entry);
    }

    let mut all_type_names: Vec<&String> = schema.types.keys().collect();
    all_type_names.sort();
    for type_name in all_type_names {
        let td = &schema.types[type_name.as_str()];
        for field in &td.fields {
            let qual = format!("{}.{}", type_name, field.name);
            let kind = schema_kind_byte(&field.field_type);

            if !cat.field_ids.contains_key(&qual) {
                let id = cat.next_field;
                cat.next_field = checked_bump("field", cat.next_field)?;
                let entry = IdEntry::fresh(id, kind, now_ms);
                puts.push((
                    KeyBuilder::catalog_field(type_name, &field.name),
                    encode_id_entry(&entry),
                ));
                cat.insert_field(qual.clone(), entry);
            }

            if matches!(field.field_type, FieldType::Relation(_))
                && !cat.rel_ids.contains_key(&qual)
            {
                let id = cat.next_rel;
                cat.next_rel = checked_bump("rel", cat.next_rel)?;
                let entry = IdEntry::fresh(id, kind_byte::RELATION, now_ms);
                puts.push((
                    KeyBuilder::catalog_rel(type_name, &field.name),
                    encode_id_entry(&entry),
                ));
                cat.insert_rel(qual.clone(), entry);
            }
        }
    }

    // PASS 4 — write tombstones. For each dropped (or cascaded) entry,
    // rewrite its catalog row with `status = Tombstoned` and the
    // retirement metadata TLVs. Re-encoding preserves `unknown_tlvs`
    // verbatim so a future-format binary's payload survives.
    let mut bumped_format = false;
    for name in &dropped_types {
        if let Some(entry) = cat.type_entries.get_mut(name) {
            entry.tombstone(now_ms, RetireReason::ExplicitShrink);
            cat.tombstoned_type_ids.insert(entry.id);
            cat.tombstoned_type_names.insert(name.clone());
            puts.push((
                KeyBuilder::catalog_type(name),
                encode_id_entry(entry),
            ));
            bumped_format = true;
        }
    }
    for qual in &dropped_fields {
        if let Some(entry) = cat.field_entries.get_mut(qual) {
            entry.tombstone(now_ms, RetireReason::ExplicitShrink);
            cat.tombstoned_field_ids.insert(entry.id);
            cat.tombstoned_field_quals.insert(qual.clone());
            let (t, f) = split_qualified(qual);
            puts.push((KeyBuilder::catalog_field(t, f), encode_id_entry(entry)));
            bumped_format = true;
        }
    }
    for qual in &dropped_rels {
        if let Some(entry) = cat.rel_entries.get_mut(qual) {
            entry.tombstone(now_ms, RetireReason::ExplicitShrink);
            cat.tombstoned_rel_ids.insert(entry.id);
            cat.tombstoned_rel_quals.insert(qual.clone());
            let (t, f) = split_qualified(qual);
            puts.push((KeyBuilder::catalog_rel(t, f), encode_id_entry(entry)));
            bumped_format = true;
        }
    }
    // Cascade-tagged fields/relations whose parent type was dropped.
    let mut cascaded_fields_sorted: Vec<&String> = cascaded_fields.iter().collect();
    cascaded_fields_sorted.sort();
    for qual in cascaded_fields_sorted {
        if let Some(entry) = cat.field_entries.get_mut(qual.as_str()) {
            entry.tombstone(now_ms, RetireReason::CascadeParentRetired);
            cat.tombstoned_field_ids.insert(entry.id);
            cat.tombstoned_field_quals.insert(qual.clone());
            let (t, f) = split_qualified(qual);
            puts.push((KeyBuilder::catalog_field(t, f), encode_id_entry(entry)));
            bumped_format = true;
        }
    }
    let mut cascaded_rels_sorted: Vec<&String> = cascaded_rels.iter().collect();
    cascaded_rels_sorted.sort();
    for qual in cascaded_rels_sorted {
        if let Some(entry) = cat.rel_entries.get_mut(qual.as_str()) {
            entry.tombstone(now_ms, RetireReason::CascadeParentRetired);
            cat.tombstoned_rel_ids.insert(entry.id);
            cat.tombstoned_rel_quals.insert(qual.clone());
            let (t, f) = split_qualified(qual);
            puts.push((KeyBuilder::catalog_rel(t, f), encode_id_entry(entry)));
            bumped_format = true;
        }
    }

    // Bump the catalog format version to v2 the first time we write a
    // tombstone. A v1 catalog that never shrinks stays at v1, so a
    // future v1 binary can still open it.
    if bumped_format && cat.format_version < CATALOG_FORMAT_V2 {
        cat.format_version = CATALOG_FORMAT_V2;
        puts.push((
            KeyBuilder::catalog_format(),
            encode_format_version(CATALOG_FORMAT_V2),
        ));
    }

    // Always refresh counters and digest. Two consequences:
    //   (a) Any future open with the same schema takes the digest
    //       fast-path and skips reconcile entirely.
    //   (b) The c:D: write makes EVERY reconcile commit's write-set
    //       overlap with every concurrent reconcile's write-set, so
    //       the LSM's write-write conflict detection serialises us
    //       cleanly even when the additive deltas are disjoint.
    puts.push((
        KeyBuilder::catalog_next_type(),
        encode_counter(cat.next_type),
    ));
    puts.push((
        KeyBuilder::catalog_next_field(),
        encode_counter(cat.next_field),
    ));
    puts.push((KeyBuilder::catalog_next_rel(), encode_counter(cat.next_rel)));
    puts.push((
        KeyBuilder::catalog_digest(),
        Bytes::copy_from_slice(new_digest),
    ));

    storage.put_batch(txn, &puts)?;
    Ok(())
}

// =====================================================================
// SCHEMA DIGEST
// =====================================================================

pub(super) fn compute_schema_digest(schema: &Schema) -> [u8; 32] {
    let mut hasher = Sha256::new();
    let mut type_names: Vec<&String> = schema.types.keys().collect();
    type_names.sort();
    hasher.update((type_names.len() as u32).to_be_bytes());
    for type_name in type_names {
        let td = &schema.types[type_name.as_str()];
        hasher.update((type_name.len() as u32).to_be_bytes());
        hasher.update(type_name.as_bytes());
        hasher.update((td.fields.len() as u32).to_be_bytes());
        for field in &td.fields {
            hasher.update((field.name.len() as u32).to_be_bytes());
            hasher.update(field.name.as_bytes());
            hasher.update([schema_kind_byte(&field.field_type)]);

            // Directive flags: bit 0 indexed, bit 1 unique, bit 2 inverse,
            // bit 3 vectorize, bit 4 fulltext. Other directives (on_delete)
            // are not part of the digest — they don't affect catalog
            // allocation.
            let mut flags: u8 = 0;
            if field.is_indexed() {
                flags |= 0b0001;
            }
            if field.is_unique() {
                flags |= 0b0010;
            }
            if field.inverse().is_some() {
                flags |= 0b0100;
            }
            if field.vectorize().is_some() {
                flags |= 0b1000;
            }
            if field.fulltext().is_some() {
                flags |= 0b1_0000;
            }
            hasher.update([flags]);
            // The full-text index identity (analyzer + positions) is part of
            // the digest too, so an analyzer swap on an otherwise-identical
            // schema surfaces as a change.
            if let Some(ft) = field.fulltext() {
                hasher.update((ft.analyzer.len() as u32).to_be_bytes());
                hasher.update(ft.analyzer.as_bytes());
                hasher.update([ft.positions as u8]);
            }

            // For relations, include the target type name so a target
            // swap surfaces as a digest change (which forces reconcile,
            // which detects the kind change via the kind byte today —
            // and via target-type TLVs in card 4/5).
            if let FieldType::Relation(rel) = &field.field_type {
                hasher.update((rel.target_type.len() as u32).to_be_bytes());
                hasher.update(rel.target_type.as_bytes());
                hasher.update([rel.is_many as u8]);
            }
        }
    }
    hasher.finalize().into()
}
