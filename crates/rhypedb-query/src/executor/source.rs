//! `execute_source`: resolve a query's source (get, get-many, filter, create,
//! create-batch or a whole type) into the first intermediate [`QueryOutput`].

use rhypedb_engine::object::FieldMap;

use super::planner::{leading_limit, plan_filter_scan, stream_objects};
use super::predicate::{literal_map_to_field_map, predicate_fields, validate_predicate_for_type};
use super::{id_set, ExecContext, QueryOutput};
use crate::ast::{Predicate, Source, Step};
use crate::error::QueryResult;

pub(super) fn execute_source(
    ctx: &ExecContext<'_>,
    source: &Source,
    steps: &[Step],
) -> QueryResult<QueryOutput> {
    let db = ctx.db;
    match source {
        Source::Get { type_name, id } => {
            let obj = db.get(type_name, *id)?;
            Ok(QueryOutput::Objects(vec![obj]))
        }

        Source::GetMany { type_name, ids } => id_set::get_many(ctx, type_name, ids),

        Source::Filter {
            type_name,
            predicate,
        } => {
            // Reject unsupported comparisons (e.g. Json ordering) up front, for
            // any predicate shape — before either the pushdown or the full scan.
            validate_predicate_for_type(db, type_name, predicate)?;
            // Rule-based access-path picker: a single comparison pushes straight
            // to the index/zone fast path (with an effective limit if the next
            // step is a bare `.limit(N)`); a top-level AND pushes its most
            // selective indexed conjunct and filters the residual in memory.
            // Anything it can't profitably narrow falls through to the full scan.
            // Clamp the pushed `.limit(N)` to the governor's `max_limit` so the
            // indexed fast path can't be asked to buffer an absurd match count.
            // Not under rules: a pushed limit is cut BEFORE the read rule, so hidden matches would
            // crowd readable ones out of the page (and leak how many there are).
            let pushed_limit = leading_limit(steps)
                .filter(|_| ctx.rules.is_none())
                .map(|n| ctx.governor.clamp_limit(n));
            // Under a row budget, an UNINDEXED single comparison must be
            // governed like any other unindexed scan (refused up front when
            // over budget, charged per row examined). The engine's typed
            // fallback scans the whole type but reports only its matches, so
            // route it through the streamed scan below instead. Ungoverned
            // callers keep the engine path (its zone maps can skip blocks).
            let unindexed_compare = matches!(
                predicate,
                Predicate::Compare { field_path, .. }
                    if !db.is_field_indexed(type_name, field_path)
                        && !db.is_field_unique(type_name, field_path)
            );
            let planned = if unindexed_compare && ctx.governor.scan_cap().is_some() {
                None
            } else {
                plan_filter_scan(db, type_name, predicate, pushed_limit)?
            };
            if let Some(planned) = planned {
                let mut objects = planned.objects;
                // Fast-path objects may carry `raw_fields` — if a downstream
                // step inspects them via `obj.fields`, eagerly populate now.
                // No-op when raw_fields is None.
                for obj in &mut objects {
                    obj.ensure_fields_deserialized();
                }
                // Charge what the plan read (its candidate rows and the index
                // keys it counted, not just the matches) against the budget.
                ctx.governor.charge(planned.rows_read)?;
                return Ok(QueryOutput::Objects(objects));
            }
            // No index/zone pushdown applied — this is an UNINDEXED full scan, the
            // sharpest DoS. The governor refuses it (fail-closed) if the type is
            // over budget, before materializing anything. Streamed: each object
            // decodes only the predicate's fields to be tested; only matches are
            // decoded whole, and a pushed `.limit(N)` stops the walk at N.
            let mut wanted: Vec<&str> = Vec::new();
            predicate_fields(predicate, &mut wanted);
            wanted.sort_unstable();
            wanted.dedup();
            let filtered = stream_objects(ctx, type_name, Some((predicate, &wanted)), pushed_limit)?;
            Ok(QueryOutput::Objects(filtered))
        }

        Source::Create { type_name, fields } => {
            let field_map = literal_map_to_field_map(db, type_name, fields)?;
            // Full-text indexing is write work proportional to the words analyzed:
            // charge it before the write so a huge @fulltext value is refused, not indexed.
            if ctx.governor.scan_cap().is_some() {
                ctx.governor.charge(db.fulltext_index_words(type_name, &field_map))?;
            }
            // P4 create authz: gate the incoming fields before the write (no-op when rules off).
            crate::authz::gate_create(ctx, type_name, &field_map)?;
            let obj = db.create_with_origin(type_name, field_map, ctx.origin)?;
            Ok(QueryOutput::Single(obj))
        }

        Source::CreateBatch { type_name, rows } => {
            // Bound a bulk insert against the row budget (like the Update/Delete/
            // Link/Unlink mutation steps), so a giant createBatch is refused.
            ctx.governor.charge(rows.len() as u64)?;
            let field_maps: Vec<FieldMap> = rows
                .iter()
                .map(|r| literal_map_to_field_map(db, type_name, r))
                .collect::<QueryResult<_>>()?;
            if ctx.governor.scan_cap().is_some() {
                ctx.governor.charge(
                    field_maps
                        .iter()
                        .map(|fm| db.fulltext_index_words(type_name, fm))
                        .fold(0u64, u64::saturating_add),
                )?;
            }
            // P4 create authz: every row must pass the `create` rule (no-op when rules off) — the
            // whole batch fails closed if any row is denied.
            for fm in &field_maps {
                crate::authz::gate_create(ctx, type_name, fm)?;
            }
            let objects = db.create_batch_with_origin(type_name, field_maps, ctx.origin)?;
            Ok(QueryOutput::Objects(objects))
        }

        Source::All { type_name } => {
            // A bare listing, streamed in chunks. A leading `.limit(N)` stops the
            // walk after N live objects — the chunked scan is tombstone-correct,
            // so a run of deleted ids can't make it return too few (the old
            // limited scan could, which is why limits weren't pushed before).
            // Not under read rules: a pushed limit is cut BEFORE the read rule
            // (see the Filter arm). Without a limit, the governor refuses an
            // over-budget type up front, as before.
            let pushed_limit = leading_limit(steps)
                .filter(|_| ctx.rules.is_none())
                .map(|n| ctx.governor.clamp_limit(n));
            let all = stream_objects(ctx, type_name, None, pushed_limit)?;
            Ok(QueryOutput::Objects(all))
        }
    }
}
