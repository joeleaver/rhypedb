//! Which relation field a `.link(...)` / `.unlink(...)` step writes.

use rhypedb_engine::database::Database;
use rhypedb_schema::FieldType;

use crate::error::{QueryError, QueryResult};

/// The relation field on `source_type` that a link or unlink to a
/// `target_type` object writes.
///
/// A `named` field (`.link(.parent, Page.get(2))`) must be a relation field of
/// `source_type` whose target is `target_type`. Without one, the field is the
/// only relation field on `source_type` pointing to `target_type`; zero or
/// several such fields (a `parent` and its `@inverse` `children`, both to the
/// same type) is an error that asks for the field to be named.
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
            FieldType::Relation(rel) if rel.target_type == target_type => Ok(name.to_string()),
            FieldType::Relation(rel) => Err(QueryError::InvalidArgument(format!(
                "{source_type}.{name} points to {}, not {target_type}",
                rel.target_type
            ))),
            _ => Err(QueryError::InvalidArgument(format!(
                "{source_type}.{name} is not a relation field"
            ))),
        };
    }

    let matches: Vec<&str> = type_def
        .fields
        .iter()
        .filter_map(|f| match &f.field_type {
            FieldType::Relation(rel) if rel.target_type == target_type => Some(f.name.as_str()),
            _ => None,
        })
        .collect();

    match matches.as_slice() {
        [] => Err(QueryError::InvalidArgument(format!(
            "no relation field on {source_type} points to {target_type}"
        ))),
        [single] => Ok((*single).to_string()),
        many => Err(QueryError::InvalidArgument(format!(
            "ambiguous: {source_type} has multiple relation fields to {target_type}: {many:?}; \
             name the field, e.g. `.link(.{}, {target_type}.get(id))`",
            many[0]
        ))),
    }
}
