//! Validating field and edge values against their schema definitions before
//! a write.

use rhypedb_schema::{FieldType, ScalarType};

use crate::error::{EngineError, EngineResult};
use crate::object::Value;

/// Validate a relation edge-field value against its declared scalar type. The
/// edge-field analogue of the `FieldType::Scalar` arm of [`validate_value`] —
/// an exact `Value`/`ScalarType` variant match (Null is always allowed).
pub(super) fn validate_edge_value(
    edge_def: &rhypedb_schema::EdgeFieldDef,
    value: &Value,
) -> EngineResult<()> {
    if matches!(value, Value::Null) {
        return Ok(());
    }
    let ok = matches!(
        (&edge_def.scalar_type, value),
        (ScalarType::String, Value::String(_))
            | (ScalarType::U32, Value::U32(_))
            | (ScalarType::U64, Value::U64(_))
            | (ScalarType::I32, Value::I32(_))
            | (ScalarType::I64, Value::I64(_))
            | (ScalarType::F32, Value::F32(_))
            | (ScalarType::F64, Value::F64(_))
            | (ScalarType::Bool, Value::Bool(_))
            | (ScalarType::Bytes, Value::Bytes(_))
            | (ScalarType::DateTime, Value::DateTime(_))
            | (ScalarType::Json, Value::Json(_))
    );
    if !ok {
        return Err(EngineError::TypeMismatch {
            field: edge_def.name.clone(),
            expected: format!("{:?}", edge_def.scalar_type),
            got: value.type_name().into(),
        });
    }
    Ok(())
}

pub(super) fn validate_value(field_def: &rhypedb_schema::FieldDef, value: &Value) -> EngineResult<()> {
    if matches!(value, Value::Null) {
        return Ok(());
    }

    match &field_def.field_type {
        FieldType::Scalar(scalar) => {
            let ok = matches!(
                (scalar, value),
                (ScalarType::String, Value::String(_))
                    | (ScalarType::U32, Value::U32(_))
                    | (ScalarType::U64, Value::U64(_))
                    | (ScalarType::I32, Value::I32(_))
                    | (ScalarType::I64, Value::I64(_))
                    | (ScalarType::F32, Value::F32(_))
                    | (ScalarType::F64, Value::F64(_))
                    | (ScalarType::Bool, Value::Bool(_))
                    | (ScalarType::Bytes, Value::Bytes(_))
                    | (ScalarType::DateTime, Value::DateTime(_))
                    | (ScalarType::Json, Value::Json(_))
            );
            if !ok {
                return Err(EngineError::TypeMismatch {
                    field: field_def.name.clone(),
                    expected: format!("{scalar:?}"),
                    got: value.type_name().into(),
                });
            }
        }
        FieldType::Relation(_) => {
            // Relation values at create/update time encode the target object
            // id — accept any unsigned integer literal that fits in u64.
            // Inline-relation creates use this path so the engine can stage
            // edges + rev_edges in the same txn as the object put.
            let ok = matches!(
                value,
                Value::U64(_) | Value::U32(_) | Value::I32(_) | Value::I64(_)
            );
            if !ok {
                return Err(EngineError::TypeMismatch {
                    field: field_def.name.clone(),
                    expected: "relation target id (integer)".into(),
                    got: value.type_name().into(),
                });
            }
        }
        FieldType::Vector(_) => {
            return Err(EngineError::TypeMismatch {
                field: field_def.name.clone(),
                expected: "scalar".into(),
                got: value.type_name().into(),
            });
        }
    }
    Ok(())
}
