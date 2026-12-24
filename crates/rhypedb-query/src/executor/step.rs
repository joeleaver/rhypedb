//! `execute_step`: apply one pipeline step to the current intermediate
//! [`QueryOutput`].

use std::collections::HashSet;

use bytes::Bytes;
use rhypedb_engine::object::{find_bytes_field_in_raw, find_u64_field_in_raw, Object};

use super::mutate::{self, WriteGuard};
use super::predicate::{
    edge_literal_map_to_field_map, evaluate_predicate, literal_map_to_field_map,
    validate_predicate_for_type,
};
use super::search::{run_matches, run_similar};
use super::{
    extract_objects, ids_from_output, materialize_ids, output_type_name, relation_field,
    ExecContext, QueryOutput,
};
use crate::ast::{Source, Step};
use crate::error::{QueryError, QueryResult};

pub(super) fn execute_step(
    ctx: &ExecContext<'_>,
    current: QueryOutput,
    step: &Step,
    source: &Source,
    guard: &WriteGuard<'_>,
) -> QueryResult<QueryOutput> {
    let db = ctx.db;
    match step {
        Step::Traverse { field_name } => {
            // Extract the source type without consuming `current` yet — we
            // need to peek at IdSetWithFields contents for the fusion path
            // before falling through to ids_from_output.
            let source_type_str = output_type_name(&current, source).ok_or_else(|| {
                QueryError::InvalidArgument(format!(
                    "no relation field {field_name}: unknown source type"
                ))
            })?;

            let (target_type, is_inverse, is_one_to_one_forward) = db
                .schema()
                .get_type(&source_type_str)
                .and_then(|td| td.get_field(field_name))
                .and_then(|fd| match &fd.field_type {
                    rhypedb_schema::FieldType::Relation(rel) => Some((
                        rel.target_type.clone(),
                        fd.inverse().is_some(),
                        !rel.is_many && fd.inverse().is_none(),
                    )),
                    _ => None,
                })
                .ok_or_else(|| {
                    QueryError::InvalidArgument(format!(
                        "no relation field {field_name} on {source_type_str}"
                    ))
                })?;

            // Fusion fast path: input is either an IdSetWithFields (came
            // from an inverse traversal) OR an Objects set whose items
            // carry raw_fields (came from a previous fusion that landed
            // on covered data). Either way, the next-hop's id is embedded
            // in the input bytes, readable via `find_u64_field_in_raw`
            // — no HashMap build, no edge scan for this hop.
            //
            // Second-degree win: when the covering ALSO carries
            // `<field>__cover` (the target object's own serialized fields,
            // embedded at link time), we emit Objects whose raw_fields
            // ARE the target's object data — terminal materialize then
            // constructs Objects directly without an LSM probe per id.
            // Avoids the 700-user `multi_get` on the 2-hop bench shape.
            //
            // Third-degree (3-hop) win: when those Objects from a previous
            // fusion step feed into ANOTHER forward-1:1, their raw_fields
            // are the link-time cover, which `with_nested_forward_covers`
            // augments with `<next>__cover`. Re-entering this fast path
            // via the Objects branch extracts the 3rd-degree target from
            // raw_fields without another LSM probe.
            //
            // The peer ids are only the truth when the store says so: one an
            // older rhypedb wrote can carry a peer that was since relinked or
            // unlinked, until `rewrite_covers` repairs it. Such a store takes
            // the streaming path (an edge scan) for this hop.
            let fusion_input: Option<Vec<(u64, Bytes)>> = if is_one_to_one_forward
                && db.cover_peers_sound()
            {
                match &current {
                    QueryOutput::IdSetWithFields { items, .. }
                        if items.iter().any(|(_, bytes)| {
                            find_u64_field_in_raw(bytes, field_name.as_str()).is_some()
                        }) =>
                    {
                        Some(items.clone())
                    }
                    QueryOutput::Objects(objs)
                        if objs.iter().any(|o| {
                            o.raw_fields
                                .as_ref()
                                .and_then(|b| {
                                    find_u64_field_in_raw(b, field_name.as_str())
                                })
                                .is_some()
                        }) =>
                    {
                        // An object decoded eagerly (no raw bytes) carries
                        // no relation ids: it goes in with empty bytes and is
                        // resolved through the edge index like any source
                        // whose bytes lack the next hop.
                        Some(
                            objs.iter()
                                .map(|o| (o.id, o.raw_fields.clone().unwrap_or_default()))
                                .collect(),
                        )
                    }
                    _ => None,
                }
            } else {
                None
            };
            if let Some(items) = fusion_input {
                // Governor: charge this 1:1-forward hop's input against the row
                // budget (and re-check the deadline), like the streaming path
                // charges its edges. Output is 1:1-bounded by the input.
                ctx.governor.charge(items.len() as u64)?;
                let items = &items[..];
                let cover_field_name = format!("{field_name}__cover");
                let cover_v_field_name = format!("{field_name}__cover_v");
                let mut seen: HashSet<u64> = HashSet::with_capacity(items.len());
                let mut covered_items: Vec<(u64, Bytes)> = Vec::with_capacity(items.len());
                let mut id_only: Vec<u64> = Vec::new();
                let mut any_covered = false;
                // Sources whose bytes don't name this hop's target. That is not
                // proof the source has none: an object probed from `o:` (a
                // stale cover's fallback) carries no relation ids at all. They
                // are resolved through the edge index below, never dropped.
                let mut unresolved: Vec<u64> = Vec::new();
                for (source_id, bytes) in items {
                    let Some(tid) = find_u64_field_in_raw(bytes, field_name.as_str()) else {
                        unresolved.push(*source_id);
                        continue;
                    };
                    if seen.insert(tid) {
                        // Cover staleness check: the cover writer stamped
                        // the target's generation at write time under
                        // `<field>__cover_v`. If the target has been updated
                        // since then, its current generation is higher; we
                        // route the id through the `id_only` bucket so a
                        // fresh probe replaces the stale blob.
                        let cover = find_bytes_field_in_raw(bytes, &cover_field_name);
                        let embedded_v =
                            find_u64_field_in_raw(bytes, cover_v_field_name.as_str())
                                .unwrap_or(0);
                        let live_v = db.object_version(target_type.as_str(), tid);
                        // `live_v != 0` is the existence guard. Every live
                        // object is born at generation >= 1, so version 0 means
                        // the target is either DELETED (its counter was
                        // forgotten) or predates the born-at-1 change. Trusting
                        // a cover whose target reads 0 would let a deleted
                        // object surface as a phantom (a never-updated target's
                        // cover_v is also 0, so `embedded_v == live_v` alone
                        // can't tell "alive at v0" from "deleted"). Falling
                        // through to a probe is correct for both; it costs the
                        // fast path only for legacy v0 covers, which self-heal
                        // on the next update/relink.
                        if let Some(c) = cover
                            && embedded_v == live_v
                            && live_v != 0
                        {
                            any_covered = true;
                            covered_items.push((tid, c));
                        } else {
                            id_only.push(tid);
                        }
                    }
                }
                if !unresolved.is_empty() {
                    // Already charged as part of `items` above: a to-one hop
                    // yields at most one edge per source.
                    let groups = db
                        .get_links_many(&source_type_str, &unresolved, field_name)
                        .map_err(QueryError::Engine)?;
                    for group in groups {
                        for (tid, _) in group {
                            if seen.insert(tid) {
                                id_only.push(tid);
                            }
                        }
                    }
                }
                if any_covered && id_only.is_empty() {
                    // Every dedup'd target carried fresh covering data —
                    // construct full Objects right now (with `raw_fields`
                    // populated for zero-copy wire encoding) and skip the
                    // terminal `multi_get` entirely. The single biggest
                    // 2-hop win: the 700-user point lookup pass vanishes.
                    let objects: Vec<Object> = covered_items
                        .into_iter()
                        .map(|(tid, cover)| {
                            Object::from_raw(target_type.clone(), tid, cover)
                        })
                        .collect();
                    return Ok(QueryOutput::Objects(objects));
                }
                if any_covered {
                    // Mixed case: some targets are fresh-covered, some are
                    // stale or never-covered. Build Objects directly for
                    // the fresh ones, and probe the LSM only for the
                    // remaining bucket — keeps the fast-path benefit for
                    // everything that's still good without rebuilding all
                    // rev_edges synchronously on the writer side.
                    let mut objects: Vec<Object> =
                        Vec::with_capacity(covered_items.len() + id_only.len());
                    for (tid, cover) in covered_items {
                        objects.push(Object::from_raw(target_type.clone(), tid, cover));
                    }
                    if !id_only.is_empty() {
                        let probed = db
                            .get_many_lazy(target_type.as_str(), &id_only)
                            .map_err(QueryError::Engine)?;
                        objects.extend(probed);
                    }
                    return Ok(QueryOutput::Objects(objects));
                }
                // Nothing covered (or every cover was stale) — emit id-only
                // and let the downstream materialize_ids/multi_get handle
                // the lookup. Same as pre-covering behaviour.
                let mut out = Vec::with_capacity(covered_items.len() + id_only.len());
                for (tid, _) in covered_items {
                    out.push(tid);
                }
                out.extend(id_only);
                return Ok(QueryOutput::IdSet {
                    type_name: target_type,
                    ids: out,
                });
            }

            // Streaming path: extract (type, ids), walk links in one batched
            // LSM pass.
            let (source_type, source_ids) = ids_from_output(current, source)?;
            let groups = db.get_links_many(&source_type, &source_ids, field_name)?;

            // Governor: charge the edges examined this hop (pre-dedup) against the
            // row budget and re-check the deadline. A chained traversal's
            // multiplicative fan-out fails closed here before it compounds into the
            // next hop. The seed scan cap already bounds `source_ids`, so one hop's
            // edge count is itself bounded.
            let hop_edges: u64 = groups.iter().map(|g| g.len() as u64).sum();
            ctx.governor.charge(hop_edges)?;

            // Inverse traversals: preserve the per-source covering bytes that
            // get_links_many returned (these carry the source's effective
            // fields so the next forward-1:1 hop can fuse via
            // `find_u64_field_in_raw`). Forward traversals just dedup IDs.
            if is_inverse {
                let mut seen: HashSet<u64> = HashSet::with_capacity(source_ids.len());
                let mut items: Vec<(u64, Bytes)> = Vec::new();
                for group in groups {
                    for (target_id, edge_bytes) in group {
                        if seen.insert(target_id) {
                            items.push((target_id, edge_bytes));
                        }
                    }
                }
                Ok(QueryOutput::IdSetWithFields {
                    type_name: target_type,
                    items,
                })
            } else {
                let mut seen: HashSet<u64> = HashSet::with_capacity(source_ids.len());
                let mut out: Vec<u64> = Vec::with_capacity(source_ids.len());
                for group in groups {
                    for (target_id, _edge_bytes) in group {
                        if seen.insert(target_id) {
                            out.push(target_id);
                        }
                    }
                }
                Ok(QueryOutput::IdSet {
                    type_name: target_type,
                    ids: out,
                })
            }
        }

        Step::Filter { predicate } => {
            // Reject unsupported comparisons (e.g. Json ordering) for the current
            // type before materializing, so the contract holds for a chained
            // `.filter()` after a traversal too.
            if let Some(tn) = output_type_name(&current, source) {
                validate_predicate_for_type(db, &tn, predicate)?;
            }
            // Filter is the one step that genuinely needs field data, so an
            // IdSet input must materialize here. Subsequent traversals will
            // re-collapse to IdSet via ids_from_output.
            //
            // For IdSetWithFields we still go through `materialize_ids`
            // rather than deserialize the carried covering bytes — those
            // hold the SOURCE object's fields (the previous hop), not the
            // current type's fields. The Filter predicate is against the
            // current type, so a fresh LSM probe is required.
            // A ranked input stays ranked: filter the rows, keep the scores.
            if let QueryOutput::Scored(rows) = current {
                let filtered = rows
                    .into_iter()
                    .filter_map(|(mut obj, score)| {
                        obj.ensure_fields_deserialized();
                        evaluate_predicate(predicate, &obj.fields).then_some((obj, score))
                    })
                    .collect();
                return Ok(QueryOutput::Scored(filtered));
            }
            let mut objects = match current {
                QueryOutput::IdSet { type_name, ids } => {
                    materialize_ids(db, &type_name, &ids)?
                }
                QueryOutput::IdSetWithFields { type_name, items } => {
                    let ids: Vec<u64> = items.into_iter().map(|(id, _)| id).collect();
                    materialize_ids(db, &type_name, &ids)?
                }
                other => extract_objects(other)?,
            };
            // get_many emits Objects with raw_fields populated for the wire
            // shortcut — predicate evaluation needs the decoded FieldMap.
            for obj in &mut objects {
                obj.ensure_fields_deserialized();
            }
            let filtered = objects
                .into_iter()
                .filter(|obj| evaluate_predicate(predicate, &obj.fields))
                .collect();
            Ok(QueryOutput::Objects(filtered))
        }

        Step::Update { fields } => {
            // Update needs (type, id) only — work directly from IDs.
            let (type_name, ids) = ids_from_output(current, source)?;
            // Bound a bulk update against the row budget (and re-check the deadline).
            ctx.governor.charge(ids.len() as u64)?;
            let field_map = literal_map_to_field_map(db, &type_name, fields)?;
            // Full-text work: the new value indexed once per row, and the old value's postings
            // tombstoned (its stored word count) — both charged before any row is written.
            if ctx.governor.scan_cap().is_some() {
                ctx.governor.charge(
                    db.fulltext_index_words(&type_name, &field_map)
                        .saturating_mul(ids.len() as u64),
                )?;
                ctx.governor.charge(db.fulltext_stored_words(&type_name, &ids, Some(&field_map))?)?;
            }
            // P4 write authz: gate each PRE-mutation object against the `update` rule, with the
            // incoming fields visible as `request.*` (`None` when rules off), inside its write
            // transaction. P0-DBA-6: checking the stored object before the write stops a rule like
            // `resource.author == request.auth.uid` from being defeated by the same update.
            let gate = crate::authz::WriteGate::prepare(
                ctx,
                rhypedb_authz::Op::Update,
                &type_name,
                &ids,
                Some(&field_map),
            )?;
            // An object the guard skips (gone, or no longer matching) is
            // neither written nor returned.
            let mut updated = Vec::with_capacity(ids.len());
            for id in &ids {
                ctx.governor.check_deadline()?;
                if let Some(obj) = mutate::update_one(db, (guard, gate.as_ref()), ctx.origin, &type_name, *id, &field_map)? {
                    updated.push(obj);
                }
            }
            if updated.len() == 1 {
                Ok(QueryOutput::Single(updated.remove(0)))
            } else {
                Ok(QueryOutput::Objects(updated))
            }
        }

        Step::Delete => {
            let (type_name, ids) = ids_from_output(current, source)?;
            ctx.governor.charge(ids.len() as u64)?;
            // Deleting tombstones every stored posting of every @fulltext field.
            if ctx.governor.scan_cap().is_some() {
                ctx.governor.charge(db.fulltext_stored_words(&type_name, &ids, None)?)?;
            }
            // P4 write authz: gate each pre-mutation object against the `delete` rule (no-op off).
            let gate =
                crate::authz::WriteGate::prepare(ctx, rhypedb_authz::Op::Delete, &type_name, &ids, None)?;
            for id in ids {
                ctx.governor.check_deadline()?;
                mutate::delete_one(db, (guard, gate.as_ref()), ctx.origin, &type_name, id)?;
            }
            Ok(QueryOutput::Done)
        }

        Step::Link {
            field_name,
            target_type,
            target_id,
            edge_fields,
        } => {
            let (source_type, ids) = ids_from_output(current, source)?;
            ctx.governor.charge(ids.len() as u64)?;
            // P4 write authz: a link mutates the source object's relationships → gate it as an
            // `update` on the source type (no-op when rules off).
            let gate =
                crate::authz::WriteGate::prepare(ctx, rhypedb_authz::Op::Update, &source_type, &ids, None)?;
            // Resolve the relation field once — every source row has the
            // same type at this point. (Resolved before coercing the edge
            // fields, which need the relation's declared edge-field types.)
            let field_name =
                relation_field::link_field(db, &source_type, target_type, field_name.as_deref())?;
            let edge_map = if edge_fields.is_empty() {
                None
            } else {
                // Coerce each edge literal to its DECLARED edge-field type
                // (RelationType.edge_fields[].scalar_type), mirroring the
                // schema-directed coercion object fields get — otherwise an
                // `f64`/`u64`/`i32`/`i64` edge field is stored as the wrong
                // `Value` variant. `db.link()` validates the result.
                Some(edge_literal_map_to_field_map(
                    db,
                    &source_type,
                    &field_name,
                    edge_fields,
                )?)
            };
            for id in ids {
                let src = (source_type.as_str(), id, field_name.as_str());
                mutate::link_one(db, (guard, gate.as_ref()), ctx.origin, src, *target_id, edge_map.as_ref())?;
            }
            Ok(QueryOutput::Done)
        }

        Step::Unlink {
            field_name,
            target_type,
            target_id,
        } => {
            let (source_type, ids) = ids_from_output(current, source)?;
            ctx.governor.charge(ids.len() as u64)?;
            // P4 write authz: an unlink mutates the source object's relationships → gate as `update`.
            let gate =
                crate::authz::WriteGate::prepare(ctx, rhypedb_authz::Op::Update, &source_type, &ids, None)?;
            let field_name =
                relation_field::link_field(db, &source_type, target_type, field_name.as_deref())?;
            for id in ids {
                let src = (source_type.as_str(), id, field_name.as_str());
                mutate::unlink_one(db, (guard, gate.as_ref()), ctx.origin, src, *target_id)?;
            }
            Ok(QueryOutput::Done)
        }

        Step::Similar {
            field_name,
            query,
            k,
            ef,
            rerank,
        } => {
            // Type AND candidate set come from the live pipeline:
            // `A.filter(...).similar(...)` restricts to the filtered rows;
            // `A.bs.similar(...)` searches the traversed B type. (A bare
            // `Type.similar(...)` is handled in `execute` as a global search.)
            let (type_name, incoming_ids) = ids_from_output(current, source)?;
            let allowed: HashSet<u64> = incoming_ids.into_iter().collect();
            run_similar(
                ctx,
                &type_name,
                field_name,
                query,
                *k,
                Some(&allowed),
                *ef,
                *rerank,
            )
        }

        Step::Matches { field_name, query, k } => {
            // Like `.similar`: the type and the candidate set come from the
            // live pipeline (`A.filter(...).matches(...)`, `A.bs.matches(...)`).
            let (type_name, incoming_ids) = ids_from_output(current, source)?;
            let allowed: HashSet<u64> = incoming_ids.into_iter().collect();
            run_matches(ctx, &type_name, field_name, query, *k, Some(&allowed))
        }

        Step::Limit { count } => {
            // Clamp the requested limit to the governor's `max_limit` so a
            // `.limit(1_000_000_000)` can't be used to demand an absurd buffer.
            let count = ctx.governor.clamp_limit(*count);
            match current {
                QueryOutput::IdSet { type_name, mut ids } => {
                    ids.truncate(count);
                    Ok(QueryOutput::IdSet { type_name, ids })
                }
                QueryOutput::IdSetWithFields { type_name, mut items } => {
                    items.truncate(count);
                    Ok(QueryOutput::IdSetWithFields { type_name, items })
                }
                QueryOutput::Scored(mut rows) => {
                    rows.truncate(count);
                    Ok(QueryOutput::Scored(rows))
                }
                other => {
                    let mut objects = extract_objects(other)?;
                    objects.truncate(count);
                    Ok(QueryOutput::Objects(objects))
                }
            }
        }

        Step::Offset { count } => match current {
            QueryOutput::IdSet { type_name, ids } => {
                let ids: Vec<u64> = ids.into_iter().skip(*count).collect();
                Ok(QueryOutput::IdSet { type_name, ids })
            }
            QueryOutput::IdSetWithFields { type_name, items } => {
                let items: Vec<_> = items.into_iter().skip(*count).collect();
                Ok(QueryOutput::IdSetWithFields { type_name, items })
            }
            QueryOutput::Scored(rows) => {
                let rows: Vec<_> = rows.into_iter().skip(*count).collect();
                Ok(QueryOutput::Scored(rows))
            }
            other => {
                let objects = extract_objects(other)?;
                let skipped = objects.into_iter().skip(*count).collect();
                Ok(QueryOutput::Objects(skipped))
            }
        },
        // `execute` hands a pipeline with `.order_by` to `ordered`, which
        // reads the ordering tail itself.
        Step::OrderBy { .. } | Step::After { .. } => Err(QueryError::Type(
            "internal: an ordering step reached the step executor".into(),
        )),
    }
}
