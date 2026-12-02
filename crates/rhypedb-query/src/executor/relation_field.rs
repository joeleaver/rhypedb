//! Which relation field a `.link(...)` / `.unlink(...)` step writes.

use rhypedb_engine::database::Database;
use rhypedb_schema::{FieldDef, FieldType, InverseDef};

use crate::error::{QueryError, QueryResult};

/// The relation field on `source_type` that a link or unlink to a
/// `target_type` object writes.
///
/// A `named` field (`.link(.parent, Page.get(2))`) must be a relation field of
/// `source_type` whose target is `target_type`. Without one, the field is the
/// only relation field on `source_type` pointing to `target_type`; zero or
/// several such fields (a `parent` and its `@inverse` `children`, both to the
/// same type) is an error that asks for the field to be named.
///
/// The field must not be an `@inverse` one: it has no edges of its own (reads
/// go through the forward relation it names), so it is refused with the
/// equivalent query from the forward side. The unnamed form still counts
/// inverse fields as candidates, so a `parent`/`children` pair stays ambiguous
/// rather than quietly picking `parent`, which may link the other way round
/// from what was meant.
pub(super) fn link_field(
    db: &Database,
    source_type: &str,
    target_type: &str,
    named: Option<&str>,
) -> QueryResult<String> {
    let type_def = db
        .schema()
        .get_type(source_type)
        .ok_or_else(|| QueryError::Type(format!("unknown type {source_type}")))?;

    if let Some(name) = named {
        let field = type_def.get_field(name).ok_or_else(|| {
            QueryError::InvalidArgument(format!("{source_type} has no field `{name}`"))
        })?;
        return match &field.field_type {
            FieldType::Relation(rel) if rel.target_type == target_type => {
                linkable(source_type, field)
            }
            FieldType::Relation(rel) => Err(QueryError::InvalidArgument(format!(
                "{source_type}.{name} points to {}, not {target_type}",
                rel.target_type
            ))),
            _ => Err(QueryError::InvalidArgument(format!(
                "{source_type}.{name} is not a relation field"
            ))),
        };
    }

    let matches: Vec<&FieldDef> = type_def
        .fields
        .iter()
        .filter(|f| {
            matches!(&f.field_type, FieldType::Relation(rel) if rel.target_type == target_type)
        })
        .collect();

    match matches.as_slice() {
        [] => Err(QueryError::InvalidArgument(format!(
            "no relation field on {source_type} points to {target_type}"
        ))),
        [single] => linkable(source_type, single),
        many => {
            let names: Vec<&str> = many.iter().map(|f| f.name.as_str()).collect();
            let forward = many.iter().find(|f| f.inverse().is_none());
            let hint = match (forward, many[0].inverse()) {
                (Some(forward), _) => format!(
                    "name the field, e.g. `.link(.{}, {target_type}.get(id))`",
                    forward.name
                ),
                // Every candidate is an inverse field, so none is linkable
                // from this side: point at the forward side of the first.
                (None, Some(inv)) => format!(
                    "all of them are @inverse fields, so link from the other side, e.g. {}",
                    forward_query(source_type, inv)
                ),
                (None, None) => unreachable!("a field without @inverse is a forward field"),
            };
            Err(QueryError::InvalidArgument(format!(
                "ambiguous: {source_type} has multiple relation fields to {target_type}: \
                 {names:?}; {hint}"
            )))
        }
    }
}

/// `field`'s name if a link can write it; an `@inverse` field is refused with
/// the forward-side query that makes the same relation.
fn linkable(source_type: &str, field: &FieldDef) -> QueryResult<String> {
    match field.inverse() {
        None => Ok(field.name.clone()),
        Some(inv) => Err(QueryError::InvalidArgument(format!(
            "{source_type}.{} is the @inverse of {}.{} and can't be linked or unlinked \
             directly; link from the other side: {}",
            field.name,
            inv.type_name,
            inv.field_name,
            forward_query(source_type, inv)
        ))),
    }
}

/// The forward-side query for an inverse field of `source_type`: the forward
/// field lives on `inv.type_name` and points back at `source_type`, so the
/// link starts from the other object.
fn forward_query(source_type: &str, inv: &InverseDef) -> String {
    format!(
        "`{}.get(other_id).link(.{}, {source_type}.get(this_id))`",
        inv.type_name, inv.field_name
    )
}
