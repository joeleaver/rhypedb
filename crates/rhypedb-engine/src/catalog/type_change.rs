//! The offline field-type change: [`apply_field_type_change`], its validation,
//! the epoch bump, and the [`FieldCoverMaintainer`] the database supplies so
//! sibling `@indexed` covers are rewritten.

use std::sync::Arc;
use crate::error::{CatalogError, EngineError, EngineResult};
use bytes::Bytes;
use rhypedb_schema::Schema;
use rhypedb_storage::ReadSnapshot;
use rhypedb_storage::key::KeyBuilder;
use rhypedb_storage::lsm::LsmTree;

use super::*;

// =====================================================================
// FIELD-TYPE CHANGE — re-encode every object's value for a field whose
// kind is changing (card 4/5 phase 1).
//
// Scope: plain scalar fields only. `@indexed`, `@unique`, `@vectorize`,
// and relation fields are refused with typed errors — each requires
// follow-on work (index rebuild under the new encoding, uniqueness
// re-check, embedding pipeline, schema-typed relation kinds).
//
// Atomicity: the whole migration commits in one LSM batch under
// `CATALOG_INIT_LOCK`. A 1M-row migration produces a single fsync —
// fine for planned-maintenance use cases, NOT fine for online use.
// The synthesis's shadow-field + double-write + resumable cursor
// design is the right answer for the latter; deferred to a follow-on
// card so we can ship this verb today.
// =====================================================================

/// Supplies the per-object secondary-index covering-payload re-puts an offline
/// field-type change must stage so a covered query on a SIBLING `@indexed`
/// field stops serving the migrated field's stale source value. The covering
/// payload is a full copy of the object blob with NO generation stamp, so the
/// epoch bump this verb already does can't invalidate it — it must
/// be REWRITTEN. The catalog can't reach the engine's `@indexed` metadata +
/// index-key encoding (they live on `Database`), so it asks an implementor (the
/// `Database`) for the extra puts — inverting the dependency so catalog stays
/// the lower layer. Mirrors what the online cutover does via
/// `rewrite_object_and_maintain_covers`.
pub(crate) trait FieldCoverMaintainer {
    /// For a converted object — now serialized (`serialized`) with its migrated
    /// field at the target kind — return the `(key, value)` puts that overwrite
    /// each sibling `@indexed` field's covering payload with the fresh blob.
    /// `fields` is the object's full FieldMap (the indexed values are unchanged
    /// by the migration, so they reproduce the existing index keys).
    fn sibling_index_cover_puts(
        &self,
        type_name: &str,
        object_id: u64,
        fields: &crate::object::FieldMap,
        serialized: &Bytes,
    ) -> Vec<(Bytes, Bytes)>;

    /// Rename-time variant: refresh EVERY `@indexed` field's covering payload
    /// for this object with the post-rename blob `serialized`. A covering blob
    /// is a full copy of the object FieldMap (every field's NAME embedded), so a
    /// field rename stales EVERY index cover on the type — not just the
    /// renamed field's own — and `filter_scan_via_index` would otherwise hand
    /// back objects whose `fields.get(<current name>)` is `None`.
    ///
    /// `current_field_name` maps each field's STABLE `field_id` to its CURRENT
    /// bare name in `fields` — the caller folds in earlier verbs' renames AND this
    /// verb's own old→new. The in-memory index metadata (`indexed_fields`) still
    /// carries pre-plan names, so the maintainer resolves each indexed field's
    /// lookup name through this map by `field_id`. This is correct even when an
    /// EARLIER verb in the same plan already renamed an indexed field (a single
    /// old→new remap cannot resolve that). `field_id`/`kind` are stable across a
    /// rename, so each existing `i:` key is reproduced exactly and the `put`
    /// overwrites the stale-name blob in place. No-op when the type has no
    /// `@indexed` fields.
    fn rename_index_cover_puts(
        &self,
        type_name: &str,
        object_id: u64,
        fields: &crate::object::FieldMap,
        serialized: &Bytes,
        current_field_name: &std::collections::HashMap<u64, String>,
    ) -> Vec<(Bytes, Bytes)>;

    /// The type's in-memory generation epoch. An epoch bump goes past both this
    /// and the persisted `t:` value, so no generation is handed out twice.
    fn live_epoch(&self, type_id: u64) -> u64;

    /// After a batch that bumped the type's `t:` key committed: raise the
    /// in-memory epoch to at least `epoch`. The handle a consuming migration
    /// hands over shares these counters, so this is what keeps it in step.
    fn raise_epoch(&self, type_id: u64, epoch: u64);
}

/// Stage a bump of `type_id`'s generation epoch into `puts` and return the new
/// epoch, to pass to [`FieldCoverMaintainer::raise_epoch`] once the batch
/// commits. Every object of the type moves to a generation no copy was
/// stamped with, so every copy of it in a reverse edge reads as stale — the
/// one write a change to every object of a type at once needs (GH #54).
pub(super) fn stage_epoch_bump(
    storage: &LsmTree,
    snap: &ReadSnapshot,
    overlay: Option<&WriteOverlay>,
    cover: Option<&dyn FieldCoverMaintainer>,
    type_id: u64,
    puts: &mut Vec<(Bytes, Bytes)>,
) -> EngineResult<u64> {
    let key = KeyBuilder::type_epoch(type_id);
    let stored = match overlay {
        Some(o) => o.get_at(storage, snap, &key)?,
        None => storage.get_at(snap, &key)?,
    };
    let persisted = match stored {
        Some(v) if v.len() == 8 => u64::from_be_bytes(v[..].try_into().unwrap()),
        _ => 0,
    };
    let live = cover.map_or(0, |c| c.live_epoch(type_id));
    let epoch = persisted.max(live) + 1;
    puts.push((key, Bytes::copy_from_slice(&epoch.to_be_bytes())));
    Ok(epoch)
}

pub(crate) fn apply_field_type_change(
    storage: &LsmTree,
    schema: &Schema,
    verb: FieldTypeChangeVerb,
    cover: Option<&dyn FieldCoverMaintainer>,
) -> EngineResult<MigrationReport> {
    let _guard = CATALOG_INIT_LOCK.lock();

    let mut txn = storage.begin_txn();
    let snap = Arc::clone(txn.snapshot());

    #[allow(clippy::type_complexity)]
    let result = (|| -> EngineResult<(MigrationReport, bool, Option<(u64, u64)>)> {
        let fv_raw = storage
            .get(&txn, &KeyBuilder::catalog_format())?
            .ok_or_else(|| {
                EngineError::Catalog(CatalogError::MissingRequiredKey {
                    key_debug: "c:F:".into(),
                })
            })?;
        let format_before = decode_format_version("c:F:", &fv_raw)?;
        if format_before > CATALOG_FORMAT_CURRENT {
            return Err(EngineError::Catalog(CatalogError::UnsupportedFormat {
                got: format_before,
                max_supported: CATALOG_FORMAT_CURRENT,
            }));
        }
        let mut cat = load_existing(storage, &snap, format_before)?;

        let qual = format!("{}.{}", verb.type_name, verb.field_name);

        // Offline-surface interlock (shadow-field card 1): refuse a
        // single-commit field-type change while ANY chunked migration plan is
        // unsettled on the same TYPE. The chunked worker rewrites the whole
        // object blob with `migration_lock` dropped, so even a change on a
        // DIFFERENT field of the type would clobber its `o:<type>:*` writes
        // (and two flippers on one field double-write type_change_history).
        // This one site covers all three offline reach paths
        // (Database::change_field_type, *_consuming, and
        // MigrationContext::change_field_type via run_migrations) since they
        // all funnel here. Settled plans (Completed/Cancelled) don't block.
        let plans = scan_migration_plans(storage, &snap)?;
        if let Some((qualified, plan_id)) = active_plan_for_type(&plans, &verb.type_name) {
            return Err(EngineError::Catalog(
                CatalogError::MigrationFieldHasActivePlan { qualified, plan_id },
            ));
        }

        // ---- Validation (shared with the chunked migration create path) -
        let (field_entry, type_id) = validate_field_type_change(
            &cat,
            schema,
            &verb.type_name,
            &verb.field_name,
            verb.target_kind,
        )?;

        // ---- Object scan + closure + re-serialize ---------------------
        let prefix = KeyBuilder::object_prefix(type_id);
        let entries = storage.scan_prefix_at(&snap, &prefix)?;

        let mut puts: Vec<(Bytes, Bytes)> = Vec::with_capacity(entries.len() + 4);
        // Retire every copy of this type's objects. A field-type change
        // rewrites each `o:` blob without the normal update path, so no
        // object's generation would move and every copy in a reverse edge
        // would keep matching — serving the source value. One epoch bump moves
        // every object of the type to a generation no copy carries. Staged
        // FIRST, before any converted blob, so the batch can never hold a
        // converted blob without it. The in-memory epoch is raised after the
        // commit: a consuming migration's new handle shares these counters
        // (GH #54).
        let epoch = stage_epoch_bump(storage, &snap, None, cover, type_id, &mut puts)?;
        let mut objects_converted: u64 = 0;
        for (key, data) in entries {
            if key.len() < 8 {
                continue;
            }
            let id_bytes: [u8; 8] = key[key.len() - 8..].try_into().unwrap();
            let object_id = u64::from_be_bytes(id_bytes);

            let mut fields = crate::object::deserialize_fields(&data);
            if let Some(old_value) = fields.get(&verb.field_name).cloned() {
                let new_value = (verb.converter)(object_id, &old_value).map_err(|e| {
                    EngineError::Catalog(CatalogError::FieldTypeChangeConverterFailed {
                        qualified: qual.clone(),
                        object_id,
                        reason: e.to_string(),
                    })
                })?;
                let got_kind = value_to_kind_byte(&new_value);
                if got_kind != verb.target_kind {
                    return Err(EngineError::Catalog(
                        CatalogError::FieldTypeChangeConverterReturnedWrongKind {
                            qualified: qual.clone(),
                            object_id,
                            got_kind: kind_name(got_kind),
                            want_kind: kind_name(verb.target_kind),
                        },
                    ));
                }
                fields.insert(verb.field_name.clone(), new_value);
                let new_blob = crate::object::serialize_fields(&fields);
                // Refresh sibling @indexed covering payloads with the new blob
                // (they carry no generation stamp, so the bump above can't fix
                // them). Same atomic batch as the o: blob. No-op when there are
                // no @indexed siblings.
                if let Some(cover) = cover {
                    puts.extend(cover.sibling_index_cover_puts(
                        &verb.type_name,
                        object_id,
                        &fields,
                        &new_blob,
                    ));
                }
                puts.push((key.clone(), new_blob));
                objects_converted += 1;
            }
        }

        // ---- Catalog mutation -----------------------------------------
        let now_ms = now_unix_millis();
        let from_kind = field_entry.kind;
        let mut new_entry = field_entry.clone();
        new_entry.kind = verb.target_kind;
        new_entry.type_change_history.insert(
            0,
            TypeChangeRecord {
                from_kind,
                to_kind: verb.target_kind,
                wall_time_unix_ms: now_ms,
            },
        );
        new_entry.last_type_change_at_ms = Some(now_ms);

        puts.push((
            KeyBuilder::catalog_field(&verb.type_name, &verb.field_name),
            encode_id_entry(&new_entry),
        ));
        cat.field_kinds.insert(qual.clone(), verb.target_kind);
        cat.field_entries.insert(qual.clone(), new_entry);

        // Bump catalog format to v4 the first time a type change lands.
        let mut format_after = cat.format_version;
        if format_after < CATALOG_FORMAT_V4 {
            format_after = CATALOG_FORMAT_V4;
            cat.format_version = format_after;
            puts.push((
                KeyBuilder::catalog_format(),
                encode_format_version(CATALOG_FORMAT_V4),
            ));
        }

        // Leave c:D: stale — the next open with the post-change schema
        // computes a different digest (kind contributes to the hash),
        // reconcile runs once, finds no drops/adds/kind-mismatches
        // (we just updated the catalog kind to match), refreshes the
        // digest in its tail commit.

        storage.put_batch(&mut txn, &puts)?;

        let mut report = MigrationReport {
            catalog_format_before: format_before,
            catalog_format_after: format_after,
            ..MigrationReport::default()
        };
        report.field_type_changes.push(FieldTypeChangePair {
            type_name: verb.type_name.clone(),
            field_name: verb.field_name.clone(),
            from_kind,
            to_kind: verb.target_kind,
            field_id: field_entry.id,
            objects_converted,
        });
        Ok((report, true, Some((type_id, epoch))))
    })();

    match result {
        Ok((report, wrote, raised)) => {
            if wrote {
                // Released first: committing may compact, which would keep
                // whatever a snapshot still held can see.
                drop(snap);
                storage.commit(&mut txn)?;
                if let (Some(c), Some((type_id, epoch))) = (cover, raised) {
                    c.raise_epoch(type_id, epoch);
                }
            } else {
                storage.abort(&mut txn);
            }
            Ok(report)
        }
        Err(e) => {
            storage.abort(&mut txn);
            Err(e)
        }
    }
}

/// Shared validation for a scalar field-type change, used by BOTH the
/// offline single-commit path (`apply_field_type_change`) and the chunked
/// migration create path. Runs every gate EXCEPT the active-plan interlock
/// (each caller does its own `active_plan_for_type` check — both refuse while
/// any unsettled plan covers the same type). Returns the
/// validated source field entry (cloned) and its owning type id. The error
/// order is preserved verbatim so the offline-path regression tests stay
/// byte-identical.
pub(super) fn validate_field_type_change(
    cat: &Catalog,
    schema: &Schema,
    type_name: &str,
    field_name: &str,
    target_kind: u8,
) -> EngineResult<(IdEntry, u64)> {
    let qual = format!("{type_name}.{field_name}");
    let field_entry = cat.field_entries.get(&qual).cloned().ok_or_else(|| {
        EngineError::Catalog(CatalogError::FieldTypeChangeSourceNotFound {
            qualified: qual.clone(),
        })
    })?;
    if field_entry.status == TombstoneStatus::Tombstoned {
        return Err(EngineError::Catalog(
            CatalogError::FieldTypeChangeSourceRetired {
                qualified: qual.clone(),
                field_id: field_entry.id,
                retired_at_ms: field_entry.retired_at_ms.unwrap_or(0),
            },
        ));
    }
    if field_entry.kind == target_kind {
        return Err(EngineError::Catalog(CatalogError::FieldTypeChangeNoOp {
            qualified: qual,
        }));
    }
    // Phase 1 only supports SCALAR → SCALAR.
    if !is_scalar_kind(field_entry.kind) || !is_scalar_kind(target_kind) {
        return Err(EngineError::Catalog(
            CatalogError::FieldTypeChangeNonScalar {
                qualified: qual,
                current_kind: kind_name(field_entry.kind),
                requested_kind: kind_name(target_kind),
            },
        ));
    }
    // Refuse a target kind the engine has no writable `Value` for. Every scalar
    // (including DateTime/Json) now has a variant, so this only fires for a
    // non-scalar / unset target — a converter could never return a value whose
    // kind byte matches, so the migration would fail every row. (A converter
    // that targets DateTime/Json must actually produce that Value variant; the
    // per-row contract check still enforces that.) Also closes the latent
    // offline-path bug where, with zero objects, this would vacuously flip the
    // catalog to an unrepresentable kind.
    if !is_representable_target_kind(target_kind) {
        return Err(EngineError::Catalog(
            CatalogError::FieldTypeChangeUnrepresentableTarget {
                qualified: qual,
                kind: kind_name(target_kind),
            },
        ));
    }
    // Refuse @indexed / @unique / @vectorize. We consult the schema's field
    // definition for the source field: the field exists in cat (just
    // validated above), so it must exist in schema (caller passed the
    // in-process Schema).
    let type_def = schema.types.get(type_name).ok_or_else(|| {
        EngineError::Catalog(CatalogError::FieldTypeChangeSourceNotFound {
            qualified: qual.clone(),
        })
    })?;
    let field_def = type_def
        .fields
        .iter()
        .find(|f| f.name == field_name)
        .ok_or_else(|| {
            EngineError::Catalog(CatalogError::FieldTypeChangeSourceNotFound {
                qualified: qual.clone(),
            })
        })?;
    if field_def.is_indexed() {
        return Err(EngineError::Catalog(
            CatalogError::FieldTypeChangeDirectiveUnsupported {
                qualified: qual,
                directive: "@indexed",
                planned_phase: "follow-on",
            },
        ));
    }
    if field_def.is_unique() {
        return Err(EngineError::Catalog(
            CatalogError::FieldTypeChangeDirectiveUnsupported {
                qualified: qual,
                directive: "@unique",
                planned_phase: "follow-on",
            },
        ));
    }
    if field_def.vectorize().is_some() {
        return Err(EngineError::Catalog(
            CatalogError::FieldTypeChangeDirectiveUnsupported {
                qualified: qual,
                directive: "@vectorize",
                planned_phase: "follow-on",
            },
        ));
    }
    // A full-text index is keyed by the field's String tokens; the only
    // target kinds are non-String, which would leave the postings orphaned.
    if field_def.fulltext().is_some() {
        return Err(EngineError::Catalog(
            CatalogError::FieldTypeChangeDirectiveUnsupported {
                qualified: qual,
                directive: "@fulltext",
                planned_phase: "follow-on",
            },
        ));
    }
    // An ordered index's entries encode the field's value in its current
    // kind; the migration rewrites objects but not those entries.
    if type_def.indexes.iter().any(|index| index.fields().any(|f| f == field_name)) {
        return Err(EngineError::Catalog(
            CatalogError::FieldTypeChangeDirectiveUnsupported {
                qualified: qual,
                directive: "@index",
                planned_phase: "follow-on",
            },
        ));
    }
    if field_entry.type_change_history.len() + 1 > MAX_TYPE_CHANGE_HISTORY {
        return Err(EngineError::Catalog(
            CatalogError::FieldTypeChangeHistoryCapExceeded {
                qualified: qual,
                cap: MAX_TYPE_CHANGE_HISTORY,
            },
        ));
    }
    let type_id = *cat.type_ids.get(type_name).ok_or_else(|| {
        EngineError::Catalog(CatalogError::FieldTypeChangeSourceNotFound {
            qualified: qual.clone(),
        })
    })?;
    Ok((field_entry, type_id))
}

fn is_scalar_kind(k: u8) -> bool {
    use kind_byte::*;
    matches!(
        k,
        SCALAR_STRING
            | SCALAR_U32
            | SCALAR_U64
            | SCALAR_I32
            | SCALAR_I64
            | SCALAR_F32
            | SCALAR_F64
            | SCALAR_BOOL
            | SCALAR_DATETIME
            | SCALAR_BYTES
            | SCALAR_JSON
    )
}

/// Target kinds a converter can actually PRODUCE — exactly the kinds
/// `value_to_kind_byte` can emit (every scalar kind now has a `Value` variant).
fn is_representable_target_kind(k: u8) -> bool {
    is_scalar_kind(k)
}

pub(super) fn value_to_kind_byte(v: &crate::object::Value) -> u8 {
    use crate::object::Value as V;
    use kind_byte::*;
    match v {
        V::String(_) => SCALAR_STRING,
        V::U32(_) => SCALAR_U32,
        V::U64(_) => SCALAR_U64,
        V::I32(_) => SCALAR_I32,
        V::I64(_) => SCALAR_I64,
        V::F32(_) => SCALAR_F32,
        V::F64(_) => SCALAR_F64,
        V::Bool(_) => SCALAR_BOOL,
        V::DateTime(_) => SCALAR_DATETIME,
        V::Bytes(_) => SCALAR_BYTES,
        V::Json(_) => SCALAR_JSON,
        V::Null => UNSET,
    }
}
