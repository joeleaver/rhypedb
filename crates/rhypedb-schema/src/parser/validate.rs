use crate::error::{SchemaError, SchemaResult};
use crate::types::*;

pub(super) fn validate_schema(schema: &Schema) -> SchemaResult<()> {
    for type_def in schema.types.values() {
        validate_ordered_indexes(type_def)?;
        let mut field_names = std::collections::HashSet::new();
        for field in &type_def.fields {
            if !field_names.insert(&field.name) {
                return Err(SchemaError::DuplicateField {
                    type_name: type_def.name.clone(),
                    field: field.name.clone(),
                });
            }

            // Reserve the `__` substring (anywhere in the name) for
            // internal sidecar keys. The engine writes these keys inside
            // serialized FieldMaps (cover blobs in rev_edge values):
            //   - `<field>__cover` (Bytes) — second-degree cover blob
            //   - `<field>__cover_v` (U64) — cover generation stamp
            //   - `<field>__shadow` — in-flight field-type migration value
            //
            // A user-declared field whose name CONTAINS `__` anywhere can
            // collide with these suffix patterns (e.g. user field
            // `bar__cover` would be overwritten by the engine's cover for
            // the relation field `bar`). Reject the entire `__` substring
            // rather than just the prefix to close that hole.
            if field.name.contains("__") {
                return Err(SchemaError::Validation(format!(
                    "field '{}.{}': names containing `__` are reserved for internal use \
                     (engine sidecar keys: `<field>__cover`, `<field>__cover_v`, `<field>__shadow`)",
                    type_def.name, field.name
                )));
            }

            // Validate relationship targets exist.
            if let FieldType::Relation(rel) = &field.field_type
                && !schema.types.contains_key(&rel.target_type) {
                    return Err(SchemaError::UnknownType(rel.target_type.clone()));
                }

            // Validate @vectorize references.
            if let Some(vec_def) = field.vectorize() {
                if !matches!(field.field_type, FieldType::Vector(_)) {
                    return Err(SchemaError::Validation(format!(
                        "@vectorize on '{}.{}' requires a Vector field type",
                        type_def.name, field.name
                    )));
                }
                let source = type_def.get_field(&vec_def.source_field).ok_or_else(|| {
                    SchemaError::Validation(format!(
                        "@vectorize source field '{}.{}' not found",
                        type_def.name, vec_def.source_field
                    ))
                })?;
                if !matches!(source.field_type, FieldType::Scalar(ScalarType::String)) {
                    return Err(SchemaError::Validation(format!(
                        "@vectorize source field '{}.{}' must be a String",
                        type_def.name, vec_def.source_field
                    )));
                }
            }

            // Validate @indexed is on a scalar field with a sort-preserving
            // zone/index encoder — ints (fixed-width), strings/bytes
            // (variable-length escape + terminator), bools (1 byte padded
            // to 8), floats (IEEE-754 sortable). Relation / Vector / Edge
            // fields can't carry a value to index.
            if field.is_indexed() && !matches!(field.field_type, FieldType::Scalar(_)) {
                return Err(SchemaError::Validation(format!(
                    "@indexed on '{}.{}' requires a scalar field",
                    type_def.name, field.name
                )));
            }
            // `Json` has a value layer but no ordered zone/index encoder
            // (there is no total order over arbitrary JSON), so a secondary
            // index would silently build nothing — reject up front. (`@unique`
            // still works for exact-match; equality filtering goes through a
            // full scan.) `DateTime` IS ordered-indexable (shares the I64
            // encoding) and is allowed.
            if field.is_indexed()
                && matches!(field.field_type, FieldType::Scalar(ScalarType::Json))
            {
                return Err(SchemaError::Validation(format!(
                    "@indexed is not supported on '{}.{}' (Json has no total order); use \
                     @unique for an exact-match constraint, or filter without a secondary index",
                    type_def.name, field.name
                )));
            }

            // Two `@fulltext` directives could carry conflicting analyzer /
            // positions settings with the first silently winning — reject.
            if field
                .directives
                .iter()
                .filter(|d| matches!(d, Directive::Fulltext(_)))
                .count()
                > 1
            {
                return Err(SchemaError::Validation(format!(
                    "duplicate @fulltext directive on '{}.{}'",
                    type_def.name, field.name
                )));
            }

            // `@fulltext` tokenizes a String value into an inverted index;
            // there is nothing to tokenize on any other field type.
            if field.fulltext().is_some()
                && !matches!(field.field_type, FieldType::Scalar(ScalarType::String))
            {
                return Err(SchemaError::Validation(format!(
                    "@fulltext on '{}.{}' requires a String field",
                    type_def.name, field.name
                )));
            }

            // Validate @index (the HNSW vector-index config directive). It only
            // makes sense on a Vector field — the engine builds an HNSW index
            // for every Vector field and reads this directive for the metric /
            // quantization bit-width / m / ef_construction. Rejecting it here
            // (parse time) keeps a misconfiguration from silently no-op'ing or
            // from failing later at `Vectorizer::new` / server startup.
            if let Some(idx) = field.index() {
                if !matches!(field.field_type, FieldType::Vector(_)) {
                    return Err(SchemaError::Validation(format!(
                        "@index on '{}.{}' requires a Vector field type",
                        type_def.name, field.name
                    )));
                }
                // The HNSW vector index always quantizes (TurboQuant_mse); there
                // is no full-precision in-memory graph path. `quantization: none`
                // is therefore unsupported — omit the parameter for the 4-bit
                // default, or pick turboquant_2bit/3bit/4bit.
                if matches!(idx.quantization, Some(QuantizationType::None)) {
                    return Err(SchemaError::Validation(format!(
                        "@index on '{}.{}': `quantization: none` is not supported for HNSW vector \
                         indexes; omit it for the 4-bit default or use turboquant_2bit/3bit/4bit",
                        type_def.name, field.name
                    )));
                }
                if matches!(idx.m, Some(0)) {
                    return Err(SchemaError::Validation(format!(
                        "@index on '{}.{}': `m` must be >= 1",
                        type_def.name, field.name
                    )));
                }
                if matches!(idx.ef_construction, Some(0)) {
                    return Err(SchemaError::Validation(format!(
                        "@index on '{}.{}': `ef_construction` must be >= 1",
                        type_def.name, field.name
                    )));
                }
            }

            // Validate @inverse references.
            if let Some(inv) = field.inverse() {
                let target_type = schema
                    .types
                    .get(&inv.type_name)
                    .ok_or_else(|| SchemaError::InvalidInverse(format!(
                        "type '{}' not found", inv.type_name
                    )))?;
                if target_type.get_field(&inv.field_name).is_none() {
                    return Err(SchemaError::InvalidInverse(format!(
                        "field '{}.{}' not found",
                        inv.type_name, inv.field_name
                    )));
                }
            }
        }
    }
    Ok(())
}

/// A type-level `@index(...)` must name distinct, existing scalar fields of a
/// kind with a total order (every scalar but `Json`), and two indexes on one
/// type must differ.
fn validate_ordered_indexes(type_def: &TypeDef) -> SchemaResult<()> {
    let mut seen = std::collections::HashSet::new();
    for index in &type_def.indexes {
        let mut fields = std::collections::HashSet::new();
        for name in index.fields() {
            if !fields.insert(name) {
                return Err(SchemaError::Validation(format!(
                    "@index on '{}' names field '{name}' twice",
                    type_def.name
                )));
            }
            let Some(field) = type_def.get_field(name) else {
                return Err(SchemaError::Validation(format!(
                    "@index on '{}' names unknown field '{name}'",
                    type_def.name
                )));
            };
            match &field.field_type {
                FieldType::Scalar(ScalarType::Json) => {
                    return Err(SchemaError::Validation(format!(
                        "@index on '{}' cannot use Json field '{name}' (Json has no total order)",
                        type_def.name
                    )));
                }
                FieldType::Scalar(_) => {}
                _ => {
                    return Err(SchemaError::Validation(format!(
                        "@index on '{}' requires scalar fields; '{name}' is not one",
                        type_def.name
                    )));
                }
            }
        }
        if !seen.insert(index) {
            return Err(SchemaError::Validation(format!(
                "@index on '{}' is declared twice",
                type_def.name
            )));
        }
    }
    Ok(())
}
