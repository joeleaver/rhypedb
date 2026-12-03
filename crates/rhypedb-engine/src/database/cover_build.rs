//! Building covers: the reverse-edge cover value written into `r:` entries,
//! the nested forward covers inside it, the covers a create builds from the
//! links still in flight in its transaction, keeping migration shadow fields
//! out of covers, and the comparisons cover maintenance uses.

use bytes::Bytes;
use rhypedb_schema::{FieldType, OnDeletePolicy};
use rhypedb_storage::key::KeyBuilder;

use crate::error::EngineResult;
use crate::object::{FieldMap, Value, deserialize_fields, serialize_fields};

use super::DatabaseCore;
use super::migration_driver::migration_in_flight;
use super::migration_types::is_shadow_sibling_key;

/// One row of the precomputed reverse-relation index used by cascade delete.
/// `is_many` distinguishes forward 1:1 incoming relations (where the source's
/// rev_edge cover embeds the target's data) from many-relations (where the
/// target isn't embedded). The cover-refresh sweeper consults it to decide
/// whether an incoming source S needs Phase 1 re-run after T is updated.
#[derive(Debug, Clone)]
pub(super) struct IncomingRelation {
    pub(super) source_type_id: u64,
    pub(super) source_type: String,
    pub(super) source_field: String,
    pub(super) rel_id: u64,
    pub(super) is_many: bool,
    pub(super) policy: OnDeletePolicy,
    /// Whether ANY of the source's reverse-edge entries can embed this
    /// target. An entry for relation X embeds covers of the source's forward
    /// 1:1 targets OTHER than X, so a 1:1 target reached through
    /// `source_field` is embedded only when the source type has some other
    /// forward relation. When it has none (Thread → Account as its only
    /// relation, say), refreshing covers after the target changes rewrites
    /// entries that never contained it.
    pub(super) embeds_target: bool,
}

/// A to-one edge a cascade delete removes from an object that survives it
/// (`@on_delete(remove)`): `source.field` pointed at a deleted object of
/// `target_type_id`. Collected by `delete_inner`, consumed by
/// `restage_after_peer_losses`.
pub(super) struct PeerLoss {
    pub(super) source_type_id: u64,
    pub(super) source_id: u64,
    pub(super) rel_id: u64,
    pub(super) field: String,
    pub(super) target_type_id: u64,
}

/// Drop the card-2 `<field>__shadow`/`<field>__shadow_cv` siblings from a
/// FieldMap that is about to be embedded in a cover blob. Covers must be
/// SHADOW-FREE: cutover never re-derives cover keyspaces from the shadows, and
/// a shadow baked into a cover would leak via the executor's fusion fast path
/// and never reconcile. Gated by the caller on `migration_in_flight`.
fn strip_shadow_from_cover(map: &mut FieldMap) {
    map.retain(|k, _| !is_shadow_sibling_key(k));
}

/// Return a serialized blob guaranteed shadow-free: if a migration is in flight
/// and `data` carries shadow siblings, deserialize + strip + re-serialize;
/// otherwise hand back the original `Bytes` (refcount only, no copy).
fn shadow_stripped_blob(db: &DatabaseCore, data: Bytes) -> Bytes {
    if !migration_in_flight(db) {
        return data;
    }
    let mut fields = deserialize_fields(&data);
    let before = fields.len();
    strip_shadow_from_cover(&mut fields);
    if fields.len() == before {
        data
    } else {
        serialize_fields(&fields)
    }
}

pub(super) fn build_inflight_cover(
    db: &DatabaseCore,
    txn: &rhypedb_storage::mvcc::Transaction,
    this_field: &str,
    this_target: u64,
    links: &[(String, u64, String, Bytes, u64, u64, bool)],
    this_idx: usize,
) -> EngineResult<Bytes> {
    let other_1to1: Vec<&(String, u64, String, Bytes, u64, u64, bool)> = links
        .iter()
        .enumerate()
        .filter_map(|(j, l)| if j == this_idx || !l.6 { None } else { Some(l) })
        .collect();
    if other_1to1.is_empty() {
        return Ok(Bytes::new());
    }

    // GH #26: the source's own scalars are NOT embedded — no reader consumes
    // them (see `build_covering_rev_value`). The value carries only the peer
    // ids and the peers' capped covers.
    let mut effective = FieldMap::new();
    effective.insert(this_field.to_string(), Value::U64(this_target));
    for link in &other_1to1 {
        effective.insert(link.0.clone(), Value::U64(link.1));
    }
    for link in &other_1to1 {
        // Augment the in-memory target_data with 3rd-degree covers — same
        // recursion as build_covering_rev_value does at link() time. The
        // type of the link's target is stored as link.2.
        let nested = with_nested_forward_covers(db, txn, &link.2, link.3.clone(), link.1)?;
        insert_target_cover(db, &mut effective, &link.0, nested, link.4);
    }
    Ok(serialize_fields(&effective))
}

/// Embed one peer target's serialized object under `<name>__cover` with its
/// generation stamp under `<name>__cover_v` — unless the blob is larger than
/// [`OpenOptions::cover_max_bytes`](super::OpenOptions::cover_max_bytes). An oversized target is left uncovered:
/// the peer id (already in the map) still lets the executor's fusion path
/// find it, and an absent `__cover` routes that id through the ordinary
/// per-id probe — the same path a stale cover takes. Copying a large object
/// into every rev edge that reaches it is what made a text-heavy type grow
/// ~15x on disk (GH #26).
fn insert_target_cover(db: &DatabaseCore, map: &mut FieldMap, name: &str, blob: Bytes, version: u64) {
    if blob.len() > db.opts.cover_max_bytes {
        return;
    }
    map.insert(format!("{name}__cover"), Value::Bytes(blob));
    map.insert(format!("{name}__cover_v"), Value::U64(version));
}

/// Whether two serialized cover values hold the same content. A FieldMap
/// serializes in hash order, so equal covers can differ byte-wise — including
/// the peer objects nested under `<field>__cover`, which are compared the same
/// way, recursively.
pub(super) fn covers_equivalent(a: &[u8], b: &[u8]) -> bool {
    if a == b {
        return true;
    }
    if a.is_empty() || b.is_empty() {
        return false;
    }
    let (fa, fb) = (deserialize_fields(a), deserialize_fields(b));
    fa.len() == fb.len()
        && fa.iter().all(|(k, va)| match (va, fb.get(k)) {
            (Value::Bytes(x), Some(Value::Bytes(y))) if k.ends_with("__cover") => covers_equivalent(x, y),
            (x, Some(y)) => x == y,
            (_, None) => false,
        })
}

pub(super) fn build_covering_rev_value(
    db: &DatabaseCore,
    txn: &rhypedb_storage::mvcc::Transaction,
    source_type: &str,
    source_id: u64,
    field_name: &str,
    target_id: u64,
    overrides: &[(&str, Option<u64>)],
) -> EngineResult<Bytes> {
    // Find OTHER forward 1:1 relation targets already in the edge index.
    //
    // `overrides` supplies the peer of a to-one relation whose edge THIS
    // transaction is changing: a transaction's reads don't see its own
    // buffered writes, so the edge index still shows the old peer (or none).
    // `Some(t)` = the relation now points at `t`; `None` = it points nowhere.
    // Only return a non-empty covering value when at least one such target
    // exists — otherwise the carried fields can't satisfy any fusion lookup,
    // and writing them just bloats the reverse-edge index for no win. (At
    // 100K-scale bench setup this halves the covering data we'd otherwise
    // emit — first link of every pair becomes a normal empty rev edge.)
    let mut other_targets: Vec<(String, u64)> = Vec::new();
    if let Some(type_def) = db.schema.get_type(source_type) {
        for other in &type_def.fields {
            if other.name == field_name {
                continue;
            }
            let rel = match &other.field_type {
                FieldType::Relation(r) => r,
                _ => continue,
            };
            if rel.is_many || other.inverse().is_some() {
                continue;
            }
            if let Some((_, peer)) = overrides.iter().find(|(name, _)| *name == other.name) {
                if let Some(peer) = peer {
                    other_targets.push((other.name.clone(), *peer));
                }
                continue;
            }
            let rel_key = format!("{source_type}.{}", other.name);
            let Some(other_rel_id) = db.rel_ids.get(&rel_key).copied() else {
                continue;
            };
            let prefix = KeyBuilder::edge_prefix(source_id, other_rel_id);
            let entries = db.scan_prefix(txn, &prefix)?;
            if let Some((existing_target, _)) = entries.first() {
                other_targets.push((other.name.clone(), *existing_target));
            }
        }
    }

    if other_targets.is_empty() {
        return Ok(Bytes::new());
    }

    // Otherwise, serialize source's explicit fields + this link's target +
    // each discovered other forward target. Each other target also has its
    // OBJECT FIELDS embedded under `<name>__cover` — second-degree covering.
    // A subsequent traversal that hops *through* this source to one of those
    // other targets (e.g. 2-hop `movie.ratings.user`) can extract the
    // target's fields straight from the covering and skip the per-id LSM
    // probe at terminal materialize.
    //
    // Cost: one extra `storage.get` per other_target at link() time. For the
    // bench's setup (1M ratings × 1 extra probe per second link), that's
    // ~30 seconds added to load — paid once, amortized across every read.
    //
    // GH #26: the SOURCE's own scalar fields are deliberately NOT embedded.
    // Nothing reads them: the executor's fusion path only extracts peer ids
    // (`find_u64_field_in_raw`) and `<peer>__cover` blobs, a terminal
    // materialize re-probes `o:`, a filter re-probes `o:`, and cascade delete
    // only extracts peer ids. Embedding them copied the whole source object
    // (a mail body, say) into every to-many rev edge, and forced every source
    // update to rewrite all of its outbound rev edges.
    let mut effective = FieldMap::new();
    effective.insert(field_name.to_string(), Value::U64(target_id));
    for (name, tid) in &other_targets {
        effective.insert(name.clone(), Value::U64(*tid));
    }

    // Look up each other_target's object fields and embed under `__cover`.
    // Alongside the blob, stamp the target's current generation under
    // `<name>__cover_v` so the executor's fusion path can detect when the
    // embedded snapshot is stale (target has been updated since this
    // rev_edge was written) and fall back to a fresh LSM probe for that
    // specific target — instead of forcing an unbounded rev_edge rewrite
    // on every update to a hot key.
    //
    // Third-degree (3-hop) covering: when the other-target is itself the
    // source of an outgoing 1:1 forward relation, that next-level target's
    // data + cover_v stamp get embedded INSIDE the other-target's serialized
    // form via `with_nested_forward_covers`. A query like `S.<other>.<next>`
    // can then extract `next` straight from the rev_edge bytes — no LSM
    // probe at either hop. Bounded by one extra storage.get per nested
    // 1:1 forward field per other-target.
    if let Some(type_def) = db.schema.get_type(source_type) {
        for (name, tid) in &other_targets {
            let Some(field) = type_def.get_field(name) else {
                continue;
            };
            let rel = match &field.field_type {
                FieldType::Relation(r) => r,
                _ => continue,
            };
            let Some(target_type_id) = db.type_ids.get(&rel.target_type).copied() else {
                continue;
            };
            let target_key = KeyBuilder::object(target_type_id, *tid);
            if let Ok(Some(target_data)) = db.storage.get(txn, &target_key) {
                let nested =
                    with_nested_forward_covers(db, txn, &rel.target_type, target_data, *tid)?;
                let target_version = db.snapshot_generation(txn, target_type_id, *tid)?;
                insert_target_cover(db, &mut effective, name, nested, target_version);
            }
        }
    }

    Ok(serialize_fields(&effective))
}

/// Augment a target's serialized fields with 3rd-degree cover data: for
/// each 1:1 forward (non-inverse, non-many) relation on `target_type`,
/// fetch that next-hop target's data and embed under `<field>__cover` /
/// `<field>__cover_v` directly inside the target's FieldMap before
/// serialization. Also writes `<field>: Value::U64(next_tid)` so the
/// executor's `find_u64_field_in_raw` can locate the next-hop id without
/// a second edge scan.
///
/// This is the engine-side recursion that turns 2-hop covering into
/// 3-hop covering. Depth is capped at one extra level — recursion would
/// be unsound for cyclic 1:1 schemas (e.g. User.partner: User) without
/// cycle detection, and the storage cost compounds. Bench schemas with
/// chained 1:1 forward relations get the win; schemas without any
/// outgoing 1:1 on the target (the existing Movie/User shape) get
/// `target_data` back verbatim.
fn with_nested_forward_covers(
    db: &DatabaseCore,
    txn: &rhypedb_storage::mvcc::Transaction,
    target_type: &str,
    target_data: Bytes,
    target_id: u64,
) -> EngineResult<Bytes> {
    let Some(type_def) = db.schema.get_type(target_type) else {
        // Card 2: even the verbatim-passthrough must not leak `<field>__shadow`.
        return Ok(shadow_stripped_blob(db, target_data));
    };

    // Cheap pre-check: does this type even have any 1:1 forward outgoing
    // relations? If not, skip the deserialize+reserialize round trip and
    // return the original bytes (refcount-only, no copy — unless a migration
    // means it carries shadow siblings to strip).
    let has_any_forward_1to1 = type_def.fields.iter().any(|f| {
        matches!(&f.field_type, FieldType::Relation(rel) if !rel.is_many) && f.inverse().is_none()
    });
    if !has_any_forward_1to1 {
        return Ok(shadow_stripped_blob(db, target_data));
    }

    let mut effective = deserialize_fields(&target_data);
    if migration_in_flight(db) {
        strip_shadow_from_cover(&mut effective);
    }
    let mut wrote_any = false;

    for field in &type_def.fields {
        let rel = match &field.field_type {
            FieldType::Relation(r) => r,
            _ => continue,
        };
        if rel.is_many || field.inverse().is_some() {
            continue;
        }
        let rel_key = format!("{target_type}.{}", field.name);
        let Some(rel_id) = db.rel_ids.get(&rel_key).copied() else {
            continue;
        };
        // Find the next-hop target via the forward edge index.
        let prefix = KeyBuilder::edge_prefix(target_id, rel_id);
        let entries = db.scan_prefix(txn, &prefix)?;
        let Some(&(next_tid, _)) = entries.first() else {
            continue;
        };
        let Some(next_type_id) = db.type_ids.get(&rel.target_type).copied() else {
            continue;
        };
        let next_key = KeyBuilder::object(next_type_id, next_tid);
        let Ok(Some(next_data)) = db.storage.get(txn, &next_key) else {
            continue;
        };
        wrote_any = true;
        effective.insert(field.name.clone(), Value::U64(next_tid));
        // Card 2: the next-hop blob is embedded verbatim — strip its shadows.
        let next_v = db.snapshot_generation(txn, next_type_id, next_tid)?;
        insert_target_cover(
            db,
            &mut effective,
            &field.name,
            shadow_stripped_blob(db, next_data),
            next_v,
        );
    }

    if !wrote_any {
        // No outgoing 1:1 edges actually populated (type has the fields
        // but this instance hasn't been linked yet). Return original bytes
        // unchanged so we don't pay reserialization cost for no benefit
        // (still shadow-stripped if a migration is in flight).
        return Ok(shadow_stripped_blob(db, target_data));
    }
    Ok(serialize_fields(&effective))
}
