//! `.order_by(.field[, asc|desc])`, with `.after(cursor)`, `.offset` and
//! `.limit`: one page of an ordered set.
//!
//! Two paths give the same rows and cursors:
//!
//! * **Index.** The pipeline is a type (`Type`, `Type.filter(...)`, plus any
//!   `.filter(...)` steps), and a declared `@index(eq..., order)` has its
//!   order field and direction and pins only fields the filter fixes with
//!   `==` in a top-level AND. The page is read from that index's group: about
//!   `offset + limit + 1` entries, each fetched and decoded, however many
//!   objects the group holds. Each row is re-checked against the WHOLE filter
//!   and the read rule before it counts, so the index only has to yield a
//!   superset of the matches, in order.
//! * **Sort.** Anything else runs the pipeline as usual, then sorts what it
//!   produced by the same rule ([`Database::order_objects`]).
//!
//! The ordering itself (nulls first ascending, ties by id) is defined once in
//! the engine, so a cursor from either path pages the other.

use rhypedb_engine::database::{Database, OrderedPageRequest, PageCursor};
use rhypedb_engine::object::{Object, Value};
use rhypedb_schema::{FieldType, ScalarType};

use super::planner::flatten_and;
use super::predicate::{evaluate_predicate, field_scalar_type, literal_to_value, validate_predicate_for_type};
use super::{ExecContext, QueryOutput, extract_objects, materialize_ids, output_type_name, run_pipeline};
use crate::ast::{CompareOp, Predicate, Query, Source, Step};
use crate::error::{QueryError, QueryResult};

/// The page a query's tail (`.order_by` onward) asks for.
struct Window<'q> {
    field: &'q str,
    descending: bool,
    after: Option<PageCursor>,
    /// Rows to drop from the front of the ordering (after the cursor).
    skip: usize,
    /// Rows to return after `skip`, or `None` for all of them.
    take: Option<usize>,
}

impl Window<'_> {
    /// Rows to read from the front of the ordering: `skip + take`.
    fn reach(&self) -> usize {
        self.skip.saturating_add(self.take.unwrap_or(usize::MAX))
    }
}

/// Run `query`, whose `steps[at]` is its `.order_by`, and return a
/// [`QueryOutput::Page`].
pub(super) fn execute_ordered(ctx: &ExecContext<'_>, query: &Query, at: usize) -> QueryResult<QueryOutput> {
    let window = window(ctx, &query.steps[at..])?;
    if window.take == Some(0) {
        // Still refuse an unknown or unorderable field and a foreign cursor.
        let type_name = pipeline_type(ctx.db, &query.source, &query.steps[..at])?;
        ctx.db.order_objects(&type_name, Vec::new(), window.field, window.descending, window.after.as_ref(), Some(0))?;
        return Ok(QueryOutput::Page { objects: Vec::new(), next_cursor: None });
    }
    if let Some(plan) = index_plan(ctx, query, at, &window)? {
        return read_index(ctx, &plan, &window);
    }
    sort_pipeline(ctx, query, at, &window)
}

/// Read the tail: `.order_by(...)`, an optional `.after(...)`, then
/// `.offset` / `.limit` steps applied in order.
fn window<'q>(ctx: &ExecContext<'_>, tail: &'q [Step]) -> QueryResult<Window<'q>> {
    let Some(Step::OrderBy { field_name, descending }) = tail.first() else {
        return Err(QueryError::Type("internal: an ordered tail starts with `.order_by`".into()));
    };
    let mut window =
        Window { field: field_name, descending: *descending, after: None, skip: 0, take: None };
    for step in &tail[1..] {
        match step {
            Step::After { cursor } => window.after = Some(PageCursor::decode(cursor)?),
            Step::Offset { count } => {
                window.skip = window.skip.saturating_add(*count);
                // An offset after a limit eats into it (the parser refuses
                // that order; kept exact all the same).
                window.take = window.take.map(|t| t.saturating_sub(*count));
            }
            Step::Limit { count } => {
                let count = ctx.governor.clamp_limit(*count);
                window.take = Some(window.take.map_or(count, |t| t.min(count)));
            }
            other => {
                return Err(QueryError::Type(format!(
                    "internal: {other:?} after `.order_by` (the parser allows only after, offset and limit)"
                )));
            }
        }
    }
    Ok(window)
}

/// An index read that serves the query.
struct IndexPlan<'q> {
    type_name: &'q str,
    /// The index's equality values, by field.
    eq: Vec<(&'q str, Value)>,
    /// Every filter of the pipeline; a row must pass all of them.
    predicates: Vec<&'q Predicate>,
}

/// The index read for this query, if one serves it (see the module docs).
fn index_plan<'q>(
    ctx: &ExecContext<'_>,
    query: &'q Query,
    at: usize,
    window: &Window<'_>,
) -> QueryResult<Option<IndexPlan<'q>>> {
    let (type_name, mut predicates) = match &query.source {
        Source::All { type_name } => (type_name.as_str(), Vec::new()),
        Source::Filter { type_name, predicate } => (type_name.as_str(), vec![predicate]),
        _ => return Ok(None),
    };
    for step in &query.steps[..at] {
        match step {
            Step::Filter { predicate } => predicates.push(predicate),
            _ => return Ok(None),
        }
    }
    let Some(type_def) = ctx.db.schema().get_type(type_name).cloned() else {
        return Ok(None);
    };
    if type_def.indexes.is_empty() {
        return Ok(None);
    }
    for predicate in &predicates {
        validate_predicate_for_type(ctx.db, type_name, predicate)?;
    }

    let mut conjuncts = Vec::new();
    for predicate in &predicates {
        flatten_and(predicate, &mut conjuncts);
    }
    // field -> the value an `==` conjunct pins it to. The first conjunct on a
    // field wins: any row the filter accepts has that value.
    let mut pinned: Vec<(&'q str, Value)> = Vec::new();
    for conjunct in conjuncts {
        if let Some((field, value)) = pinned_value(ctx.db, type_name, conjunct)
            && !pinned.iter().any(|(f, _)| *f == field)
        {
            pinned.push((field, value));
        }
    }

    let best = type_def
        .indexes
        .iter()
        .filter(|index| index.order_field == window.field && index.descending == window.descending)
        .filter(|index| index.eq_fields.iter().all(|f| pinned.iter().any(|(p, _)| p == f)))
        .max_by_key(|index| index.eq_fields.len());
    let Some(index) = best else { return Ok(None) };
    let eq: Vec<(&'q str, Value)> = pinned
        .into_iter()
        .filter(|(field, _)| index.eq_fields.iter().any(|f| f == field))
        .collect();
    let eq_names: Vec<&str> = eq.iter().map(|(f, _)| *f).collect();
    if !ctx.db.has_ordered_index(type_name, &eq_names, window.field, window.descending) {
        return Ok(None);
    }
    Ok(Some(IndexPlan { type_name, eq, predicates }))
}

/// The field and value a conjunct pins with `==`, when an index group holds
/// every row the conjunct accepts.
///
/// The value is converted to the field's declared kind, the kind every
/// stored value has. For each kind the comparison the filter makes (see
/// `compare_values`) is then equality of index components: integers and
/// strings compare exactly; a float literal on an `f32` field matches only a
/// value it converts to exactly; `-0.0` and `0.0` share a component; `NaN`
/// matches nothing; `== null` matches stored `Null`, which is in the null
/// group (with the absent fields the filter does not match). The rows are
/// re-checked against the filter, so the group need only contain them.
fn pinned_value<'q>(db: &Database, type_name: &str, conjunct: &'q Predicate) -> Option<(&'q str, Value)> {
    let Predicate::Compare { field_path, op: CompareOp::Eq, value } = conjunct else {
        return None;
    };
    if field_path.contains('.') {
        return None;
    }
    // (`Json` never sits in an index; a `Bytes` field compares only with
    // `null`, which validation enforces.)
    let scalar = field_scalar_type(db, type_name, field_path)?;
    if matches!(scalar, ScalarType::Json) {
        return None;
    }
    let value = literal_to_value(value, Some(scalar)).ok()?;
    Some((field_path.as_str(), value))
}

/// One page through the index, each row checked against the filter and the
/// read rule and charged to the governor.
fn read_index(ctx: &ExecContext<'_>, plan: &IndexPlan<'_>, window: &Window<'_>) -> QueryResult<QueryOutput> {
    let request = OrderedPageRequest {
        eq: &plan.eq,
        order_field: window.field,
        descending: window.descending,
        after: window.after.as_ref(),
        limit: window.reach(),
    };
    let page = ctx.db.ordered_page_filtered(plan.type_name, &request, |object: &Object| {
        ctx.governor.charge(1)?;
        let matches = plan.predicates.iter().all(|p| evaluate_predicate(p, &object.fields));
        Ok::<_, QueryError>(matches && crate::authz::read_allowed(ctx, object))
    })?;
    ctx.governor.check_exhausted()?;
    let mut objects = page.objects;
    objects.drain(..window.skip.min(objects.len()));
    Ok(QueryOutput::Page { objects, next_cursor: page.next_cursor.map(|c| c.encode()) })
}

/// Run the pipeline before `.order_by`, then sort its rows.
fn sort_pipeline(ctx: &ExecContext<'_>, query: &Query, at: usize, window: &Window<'_>) -> QueryResult<QueryOutput> {
    let type_name = pipeline_type(ctx.db, &query.source, &query.steps[..at])?;
    let (mut result, unfiltered) = run_pipeline(ctx, query, at)?;
    if ctx.rules.is_some() && unfiltered {
        result = crate::authz::read_filter_stage(ctx, result)?;
    }
    let objects = match result {
        QueryOutput::IdSet { type_name, ids } => {
            ctx.governor.charge(ids.len() as u64)?;
            materialize_ids(ctx.db, &type_name, &ids)
        }
        QueryOutput::IdSetWithFields { type_name, items } => {
            ctx.governor.charge(items.len() as u64)?;
            let ids: Vec<u64> = items.into_iter().map(|(id, _)| id).collect();
            materialize_ids(ctx.db, &type_name, &ids)
        }
        other => {
            // A pipeline's rows are all of one type; a mismatch would sort by
            // another type's field.
            if let Some(found) = output_type_name(&other, &query.source)
                && !matches!(other, QueryOutput::Objects(ref o) if o.is_empty())
                && found != type_name
            {
                return Err(QueryError::Type(format!(
                    "internal: `.order_by` expected {type_name} rows, found {found}"
                )));
            }
            extract_objects(other)?
        }
    };
    let mut objects = objects;
    for object in &mut objects {
        object.ensure_fields_deserialized();
    }
    let (mut objects, cursor) = ctx.db.order_objects(
        &type_name,
        objects,
        window.field,
        window.descending,
        window.after.as_ref(),
        Some(window.reach()),
    )?;
    objects.drain(..window.skip.min(objects.len()));
    Ok(QueryOutput::Page { objects, next_cursor: cursor.map(|c| c.encode()) })
}

/// The type of the rows `steps` leave, from the schema: the source's type,
/// moved along each relation traversed. Writes keep the type.
fn pipeline_type(db: &Database, source: &Source, steps: &[Step]) -> QueryResult<String> {
    let mut type_name = super::source_type_name(source)
        .ok_or_else(|| QueryError::Type("internal: a source without a type".into()))?;
    let schema = db.schema();
    for step in steps {
        if let Step::Traverse { field_name } = step {
            let target = schema
                .get_type(&type_name)
                .and_then(|t| t.get_field(field_name))
                .and_then(|f| match &f.field_type {
                    FieldType::Relation(r) => Some(r.target_type.clone()),
                    _ => None,
                })
                .ok_or_else(|| QueryError::Type(format!("no relation field {field_name} on {type_name}")))?;
            type_name = target;
        }
    }
    Ok(type_name)
}
