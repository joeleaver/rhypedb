//! Opening the catalog: [`load_or_initialize`] picks backfill, partial-catalog
//! recovery or load-and-reconcile; the deterministic backfill of a fresh or
//! legacy database; and loading an initialized catalog into a [`Catalog`].

use std::sync::Arc;
use crate::error::{CatalogError, EngineError, EngineResult};
use bytes::Bytes;
use rhypedb_schema::{FieldType, Schema};
use rhypedb_storage::ReadSnapshot;
use rhypedb_storage::key::KeyBuilder;
use rhypedb_storage::lsm::LsmTree;
use std::collections::HashMap;

use super::*;

// =====================================================================
// PUBLIC ENTRY POINT
// =====================================================================

/// Open-time hook. Returns the [`Catalog`] the engine should use.
/// Internally chooses between three paths:
///
/// 1. **Fresh / legacy DB** (no `c:F:`, no `c:I:`): run deterministic
///    backfill from the schema's alphabetical/declaration order, write
///    every catalog row in one atomic commit. For a legacy DB with
///    existing `o:` data the IDs come out byte-equal to what the
///    pre-catalog allocator produced; data round-trips untouched.
///
/// 2. **Partial catalog** (`c:F:` xor `c:I:`): a torn WAL during a
///    previous backfill left half-state. Clear every `c:*` row in one
///    txn and re-run backfill. Idempotent because backfill is
///    deterministic on schema.
///
/// 3. **Initialized catalog** (`c:F:` and `c:I:` both present): load
///    the existing rows, validate counters, fast-path skip if the
///    schema digest matches, otherwise reconcile (detect drops →
///    detect kind changes → additive allocation, write a single
///    atomic commit at the end).
pub(crate) fn load_or_initialize(
    storage: &LsmTree,
    schema: &Schema,
    allow_schema_shrink: bool,
) -> EngineResult<Catalog> {
    // Validate identifier safety once up front — catches phase-1
    // tampering or unusual schema-builder consumers that bypass the
    // parser's checks. The encoder also has debug_assert!s but those
    // are silent in release.
    for (type_name, type_def) in &schema.types {
        check_identifier(type_name)?;
        for field in &type_def.fields {
            check_identifier(&field.name)?;
        }
    }

    // Hold the process-wide catalog lock for the entire attempt-and-
    // retry loop. Concurrent threads in the same process see this lock
    // and serialise; a subsequent thread's open() will observe the
    // earlier thread's writes when it enters.
    let _guard = CATALOG_INIT_LOCK.lock();

    for attempt in 0..COMMIT_RETRY_BUDGET {
        match load_or_initialize_attempt(storage, schema, allow_schema_shrink) {
            Ok(cat) => return Ok(cat),
            Err(EngineError::Storage(rhypedb_storage::Error::WriteConflict)) => {
                // With the process-wide lock held, write-conflict from
                // concurrent threads in this process is impossible.
                // Any conflict here is a multi-process race against
                // the storage dir — out of scope for the catalog and
                // also out of scope for the storage layer (which
                // doesn't lock the data dir either). Surface it after
                // the bounded retry budget so the caller can decide
                // whether to back off.
                if attempt + 1 == COMMIT_RETRY_BUDGET {
                    return Err(EngineError::Catalog(CatalogError::ConcurrentInit));
                }
                continue;
            }
            Err(other) => return Err(other),
        }
    }
    Err(EngineError::Catalog(CatalogError::ConcurrentInit))
}

fn load_or_initialize_attempt(
    storage: &LsmTree,
    schema: &Schema,
    allow_schema_shrink: bool,
) -> EngineResult<Catalog> {
    // Begin the txn before any catalog read. The txn's snapshot
    // anchors the MVCC conflict check to the point our DECISIONS were
    // made; if another opener commits between our reads and our
    // commit, their `commit_version > txn.snapshot`, our overlapping
    // write keys (counters and digest) trip the conflict, and the
    // outer retry loop re-reads and tries again. Taking the snapshot
    // any later (e.g. only at begin_txn() right before commit) lets a
    // concurrent commit slip through with the same snapshot value and
    // produce duplicate IDs — the exact failure mode adversary A0
    // flagged in the design review.
    let mut txn = storage.begin_txn();
    let snap = Arc::clone(txn.snapshot());

    let result = (|| -> EngineResult<(Catalog, bool)> {
        let format_present = storage.get(&txn, &KeyBuilder::catalog_format())?;
        let initialized = storage.get(&txn, &KeyBuilder::catalog_initialized())?;

        match (format_present.as_ref(), initialized.as_ref()) {
            (None, None) => {
                // Fresh DB or pre-catalog legacy DB. Both routes
                // converge on backfill — for a fresh DB it's the first
                // commit; for a legacy DB it produces IDs byte-equal
                // to what the pre-catalog algorithm computed, so
                // existing `o:`/`r:`/`i:`/etc. keys still decode.
                let cat = backfill_into_txn(storage, schema, &mut txn)?;
                Ok((cat, true))
            }
            (Some(_), Some(_)) => {
                let v = decode_format_version("c:F:", format_present.as_ref().unwrap())?;
                if v > CATALOG_FORMAT_CURRENT {
                    return Err(EngineError::Catalog(CatalogError::UnsupportedFormat {
                        got: v,
                        max_supported: CATALOG_FORMAT_CURRENT,
                    }));
                }
                let mut cat = load_existing(storage, &snap, v)?;

                let stored_digest = storage
                    .get(&txn, &KeyBuilder::catalog_digest())?
                    .ok_or_else(|| {
                        EngineError::Catalog(CatalogError::MissingRequiredKey {
                            key_debug: "c:D:".into(),
                        })
                    })?;
                let want_digest = compute_schema_digest(schema);
                if stored_digest.as_ref() == &want_digest[..] {
                    // Fast path: no writes, abort the txn.
                    return Ok((cat, false));
                }
                reconcile_into_txn(
                    storage,
                    schema,
                    &mut cat,
                    allow_schema_shrink,
                    &want_digest,
                    &mut txn,
                )?;
                Ok((cat, true))
            }
            _ => {
                let cat = recover_partial_into_txn(storage, schema, &mut txn, &snap)?;
                Ok((cat, true))
            }
        }
    })();

    match result {
        Ok((cat, wrote)) => {
            if wrote {
                // Released first: committing may compact, which would keep
                // whatever a snapshot still held can see.
                drop(snap);
                storage.commit(&mut txn)?;
            } else {
                storage.abort(&mut txn);
            }
            Ok(cat)
        }
        Err(e) => {
            storage.abort(&mut txn);
            Err(e)
        }
    }
}

// =====================================================================
// BACKFILL — fresh / legacy DB → initialized catalog
// =====================================================================

fn backfill_into_txn(
    storage: &LsmTree,
    schema: &Schema,
    txn: &mut rhypedb_storage::mvcc::Transaction,
) -> EngineResult<Catalog> {
    let now_ms = now_unix_millis();
    let mut cat = Catalog::empty();

    let mut type_names: Vec<String> = schema.types.keys().cloned().collect();
    type_names.sort(); // identical to legacy std String sort

    let mut puts: Vec<(Bytes, Bytes)> = Vec::with_capacity(8 + type_names.len() * 8);

    puts.push((
        KeyBuilder::catalog_format(),
        encode_format_version(CATALOG_FORMAT_V1),
    ));

    for name in &type_names {
        let tid = cat.next_type;
        cat.next_type = checked_bump("type", cat.next_type)?;
        let entry = IdEntry::backfilled(tid, kind_byte::UNSET, now_ms);
        puts.push((KeyBuilder::catalog_type(name), encode_id_entry(&entry)));
        cat.insert_type(name.clone(), entry);

        let type_def = &schema.types[name];
        for field in &type_def.fields {
            let qual = format!("{}.{}", name, field.name);
            let kind = schema_kind_byte(&field.field_type);

            let fid = cat.next_field;
            cat.next_field = checked_bump("field", cat.next_field)?;
            let entry = IdEntry::backfilled(fid, kind, now_ms);
            puts.push((
                KeyBuilder::catalog_field(name, &field.name),
                encode_id_entry(&entry),
            ));
            cat.insert_field(qual.clone(), entry);

            if matches!(field.field_type, FieldType::Relation(_)) {
                let rid = cat.next_rel;
                cat.next_rel = checked_bump("rel", cat.next_rel)?;
                let entry = IdEntry::backfilled(rid, kind_byte::RELATION, now_ms);
                puts.push((
                    KeyBuilder::catalog_rel(name, &field.name),
                    encode_id_entry(&entry),
                ));
                cat.insert_rel(qual.clone(), entry);
            }
        }
    }

    puts.push((
        KeyBuilder::catalog_next_type(),
        encode_counter(cat.next_type),
    ));
    puts.push((
        KeyBuilder::catalog_next_field(),
        encode_counter(cat.next_field),
    ));
    puts.push((KeyBuilder::catalog_next_rel(), encode_counter(cat.next_rel)));

    let digest = compute_schema_digest(schema);
    puts.push((
        KeyBuilder::catalog_digest(),
        Bytes::copy_from_slice(&digest),
    ));

    // `c:I:` is LAST in the batch. WAL framing is per-record, so any
    // replay containing `c:I:` has every preceding record; any replay
    // missing it is a torn-write the recovery branches above clean up.
    puts.push((KeyBuilder::catalog_initialized(), encode_marker(now_ms)));

    storage.put_batch(txn, &puts)?;
    Ok(cat)
}

pub(super) fn recover_partial_into_txn(
    storage: &LsmTree,
    schema: &Schema,
    txn: &mut rhypedb_storage::mvcc::Transaction,
    snap: &ReadSnapshot,
) -> EngineResult<Catalog> {
    // Blanket-clear the catalog keyspace, THEN re-backfill from the live
    // schema. EXEMPT the shadow-field migration keys (`c:P:` plans, the
    // `c:S:` per-partition cursors, the `c:Q:` quarantine sidecars, and the
    // `c:N:M` id counter): they are not schema-derived, so backfill can't
    // recreate them, and a torn-init reopen that hits this branch while a
    // migration is in flight would otherwise
    // silently wipe the plan + per-partition cursors + the counter — losing
    // crash-resume (re-converting every partition from scratch) and letting a
    // freed id be reissued.
    let plan_prefix = KeyBuilder::catalog_migration_plan_prefix();
    let partition_prefix = KeyBuilder::catalog_partition_cursor_prefix();
    let quarantine_prefix = KeyBuilder::catalog_quarantine_prefix();
    // Full-text build markers (`c:X:`) are not schema-derived either: wiping
    // one would re-run a (resumable, idempotent) backfill from scratch and,
    // worse, forget a stale generation that still needs dropping.
    let fulltext_prefix = KeyBuilder::catalog_fulltext_marker_prefix();
    let counter_key = KeyBuilder::catalog_next_migration();
    // The cover-peer soundness marker (`c:C:`) records a fact about the data,
    // not the schema; wiping it would only distrust sound covers until the
    // next `rewrite_covers`, but there is no reason to.
    let cover_peers_key = KeyBuilder::catalog_cover_peers();
    let stale = storage.scan_prefix_at(snap, &KeyBuilder::catalog_prefix_all())?;
    let deletes: Vec<Bytes> = stale
        .into_iter()
        .map(|(k, _)| k)
        .filter(|k| {
            !k.starts_with(&plan_prefix)
                && !k.starts_with(&partition_prefix)
                && !k.starts_with(&quarantine_prefix)
                && !k.starts_with(&fulltext_prefix)
                && k != &counter_key
                && k != &cover_peers_key
        })
        .collect();
    if !deletes.is_empty() {
        storage.delete_batch(txn, &deletes)?;
    }
    backfill_into_txn(storage, schema, txn)
}

// =====================================================================
// LOAD EXISTING — initialized catalog → in-memory Catalog struct
// =====================================================================

pub(super) fn load_existing(storage: &LsmTree, snap: &ReadSnapshot, format_version: u64) -> EngineResult<Catalog> {
    let mut cat = Catalog {
        format_version,
        ..Catalog::default()
    };

    // c:T:* — types
    let type_prefix = KeyBuilder::catalog_prefix_type();
    let mut seen_type_ids: HashMap<u64, String> = HashMap::new();
    for (key, value) in storage.scan_prefix_at(snap, &type_prefix)? {
        let name = std::str::from_utf8(&key[type_prefix.len()..])
            .map_err(|_| {
                EngineError::Catalog(CatalogError::MalformedKey {
                    key_debug: debug_key(&key),
                })
            })?
            .to_string();
        let entry = decode_id_entry(&format!("c:T:{}", name), &value)?;
        // A v1 catalog that has a tombstoned row is internally
        // inconsistent — v1 binaries never write tombstones, so this
        // is either manual tampering or a binary that bumped the row
        // format without bumping `c:F:`. Refuse to open.
        if format_version == CATALOG_FORMAT_V1 && entry.status == TombstoneStatus::Tombstoned {
            return Err(EngineError::Catalog(CatalogError::TombstoneOnV1Catalog {
                row_kind: "type",
                row_id: entry.id,
            }));
        }
        if let Some(prev) = seen_type_ids.insert(entry.id, name.clone()) {
            return Err(EngineError::Catalog(CatalogError::DuplicateId {
                kind: "type",
                id: entry.id,
                first: prev,
                second: name,
            }));
        }
        cat.insert_type(name, entry);
    }

    // c:E:* — fields
    let field_prefix = KeyBuilder::catalog_prefix_field();
    let mut seen_field_ids: HashMap<u64, String> = HashMap::new();
    for (key, value) in storage.scan_prefix_at(snap, &field_prefix)? {
        let payload = &key[field_prefix.len()..];
        let nul = payload.iter().position(|&b| b == 0).ok_or_else(|| {
            EngineError::Catalog(CatalogError::MalformedKey {
                key_debug: debug_key(&key),
            })
        })?;
        let type_name = std::str::from_utf8(&payload[..nul]).map_err(|_| {
            EngineError::Catalog(CatalogError::MalformedKey {
                key_debug: debug_key(&key),
            })
        })?;
        let field_name = std::str::from_utf8(&payload[nul + 1..]).map_err(|_| {
            EngineError::Catalog(CatalogError::MalformedKey {
                key_debug: debug_key(&key),
            })
        })?;
        let qual = format!("{}.{}", type_name, field_name);
        let entry = decode_id_entry(&format!("c:E:{}.{}", type_name, field_name), &value)?;
        if format_version == CATALOG_FORMAT_V1 && entry.status == TombstoneStatus::Tombstoned {
            return Err(EngineError::Catalog(CatalogError::TombstoneOnV1Catalog {
                row_kind: "field",
                row_id: entry.id,
            }));
        }
        if let Some(prev) = seen_field_ids.insert(entry.id, qual.clone()) {
            return Err(EngineError::Catalog(CatalogError::DuplicateId {
                kind: "field",
                id: entry.id,
                first: prev,
                second: qual,
            }));
        }
        cat.insert_field(qual, entry);
    }

    // c:R:* — relations
    let rel_prefix = KeyBuilder::catalog_prefix_rel();
    let mut seen_rel_ids: HashMap<u64, String> = HashMap::new();
    for (key, value) in storage.scan_prefix_at(snap, &rel_prefix)? {
        let payload = &key[rel_prefix.len()..];
        let nul = payload.iter().position(|&b| b == 0).ok_or_else(|| {
            EngineError::Catalog(CatalogError::MalformedKey {
                key_debug: debug_key(&key),
            })
        })?;
        let type_name = std::str::from_utf8(&payload[..nul]).map_err(|_| {
            EngineError::Catalog(CatalogError::MalformedKey {
                key_debug: debug_key(&key),
            })
        })?;
        let field_name = std::str::from_utf8(&payload[nul + 1..]).map_err(|_| {
            EngineError::Catalog(CatalogError::MalformedKey {
                key_debug: debug_key(&key),
            })
        })?;
        let qual = format!("{}.{}", type_name, field_name);
        let entry = decode_id_entry(&format!("c:R:{}.{}", type_name, field_name), &value)?;
        if format_version == CATALOG_FORMAT_V1 && entry.status == TombstoneStatus::Tombstoned {
            return Err(EngineError::Catalog(CatalogError::TombstoneOnV1Catalog {
                row_kind: "relation",
                row_id: entry.id,
            }));
        }
        if let Some(prev) = seen_rel_ids.insert(entry.id, qual.clone()) {
            return Err(EngineError::Catalog(CatalogError::DuplicateId {
                kind: "relation",
                id: entry.id,
                first: prev,
                second: qual,
            }));
        }
        cat.insert_rel(qual, entry);
    }

    // Counters. Self-heal a stale on-disk value to `max(allocated)+1`
    // so torn-WAL tails that dropped a counter bump can't cause silent
    // ID reuse on the next additive allocation.
    let on_disk_type = read_counter(storage, snap, "c:N:T", KeyBuilder::catalog_next_type)?;
    let on_disk_field = read_counter(storage, snap, "c:N:E", KeyBuilder::catalog_next_field)?;
    let on_disk_rel = read_counter(storage, snap, "c:N:R", KeyBuilder::catalog_next_rel)?;

    cat.next_type = self_heal_counter(on_disk_type, cat.type_ids.values().copied().max());
    cat.next_field = self_heal_counter(on_disk_field, cat.field_ids.values().copied().max());
    cat.next_rel = self_heal_counter(on_disk_rel, cat.rel_ids.values().copied().max());

    Ok(cat)
}

fn read_counter(
    storage: &LsmTree,
    snap: &ReadSnapshot,
    key_debug: &str,
    key_fn: fn() -> Bytes,
) -> EngineResult<u64> {
    let raw = storage.get_at(snap, &key_fn())?.ok_or_else(|| {
        EngineError::Catalog(CatalogError::MissingRequiredKey {
            key_debug: key_debug.into(),
        })
    })?;
    decode_counter(key_debug, &raw)
}

fn self_heal_counter(on_disk: u64, max_assigned: Option<u64>) -> u64 {
    match max_assigned {
        Some(m) => on_disk.max(m.saturating_add(1)),
        None => on_disk.max(1),
    }
}
