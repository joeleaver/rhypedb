//! Predicate evaluation and validation, and conversion of query literals
//! into typed field values.

use std::collections::HashMap;

use rhypedb_engine::database::Database;
use rhypedb_engine::object::{FieldMap, Value};

use crate::ast::{CompareOp, Literal, Predicate};
use crate::error::{QueryError, QueryResult};

pub(super) fn evaluate_predicate(predicate: &Predicate, fields: &FieldMap) -> bool {
    match predicate {
        Predicate::Compare {
            field_path,
            op,
            value,
        } => {
            let field_value = fields.get(field_path.as_str());
            match field_value {
                Some(fv) => compare_values(fv, op, value),
                None => false,
            }
        }
        // Case-sensitive substring on a String value; a missing / null /
        // non-string value never matches (validation already restricts the
        // field to `String`, so the fall-through is only null).
        Predicate::Contains { field_path, needle } => match fields.get(field_path.as_str()) {
            Some(Value::String(s)) => s.contains(needle.as_str()),
            _ => false,
        },
        Predicate::And(left, right) => {
            evaluate_predicate(left, fields) && evaluate_predicate(right, fields)
        }
        Predicate::Or(left, right) => {
            evaluate_predicate(left, fields) || evaluate_predicate(right, fields)
        }
    }
}

pub(super) fn compare_values(field_val: &Value, op: &CompareOp, literal: &Literal) -> bool {
    match (field_val, literal) {
        (Value::String(a), Literal::String(b)) => compare_ord(a.as_str(), op, b.as_str()),
        (Value::U32(a), Literal::Int(b)) => compare_ord(*a as i64, op, *b),
        (Value::U64(a), Literal::Int(b)) => compare_ord(*a as i128, op, *b as i128),
        (Value::I32(a), Literal::Int(b)) => compare_ord(*a as i64, op, *b),
        (Value::I64(a), Literal::Int(b)) => compare_ord(*a, op, *b),
        (Value::F32(a), Literal::Float(b)) => compare_ord(*a as f64, op, *b),
        (Value::F64(a), Literal::Float(b)) => compare_ord(*a, op, *b),
        (Value::F32(a), Literal::Int(b)) => compare_ord(*a as f64, op, *b as f64 ),
        (Value::F64(a), Literal::Int(b)) => compare_ord(*a, op, *b as f64 ),
        (Value::U32(a), Literal::Float(b)) => compare_ord(*a as f64, op, *b),
        (Value::U64(a), Literal::Float(b)) => compare_ord(*a as f64, op, *b),
        (Value::I32(a), Literal::Float(b)) => compare_ord(*a as f64, op, *b),
        (Value::I64(a), Literal::Float(b)) => compare_ord(*a as f64, op, *b),
        (Value::Bool(a), Literal::Bool(b)) => match op {
            CompareOp::Eq => a == b,
            CompareOp::Ne => a != b,
            _ => false,
        },
        // DateTime compares as its i64 epoch-millis — against an int literal or
        // an RFC 3339 string (a malformed string never matches).
        (Value::DateTime(a), Literal::Int(b)) => compare_ord(*a, op, *b),
        (Value::DateTime(a), Literal::String(b)) => {
            match rhypedb_engine::object::datetime_millis_from_rfc3339(b) {
                Ok(bms) => compare_ord(*a, op, bms),
                Err(_) => false,
            }
        }
        // Json supports equality only (ordering is rejected before pushdown).
        (Value::Json(a), Literal::Json(b)) => json_eq(a, b, op),
        (Value::Json(a), Literal::String(b)) => {
            json_eq(a, &serde_json::Value::String(b.clone()), op)
        }
        (Value::Json(a), Literal::Int(b)) => json_eq(a, &serde_json::json!(b), op),
        (Value::Json(a), Literal::Float(b)) => json_eq(a, &serde_json::json!(b), op),
        (Value::Json(a), Literal::Bool(b)) => json_eq(a, &serde_json::Value::Bool(*b), op),
        (_, Literal::Null) => match op {
            CompareOp::Eq => matches!(field_val, Value::Null),
            CompareOp::Ne => !matches!(field_val, Value::Null),
            _ => false,
        },
        _ => false,
    }
}

/// Json equality (`==`/`!=`); any ordering op is `false` (no total order).
pub(super) fn json_eq(a: &serde_json::Value, b: &serde_json::Value, op: &CompareOp) -> bool {
    match op {
        CompareOp::Eq => a == b,
        CompareOp::Ne => a != b,
        _ => false,
    }
}

/// The declared scalar type of `type_name.field`, if it is a scalar field.
pub(super) fn field_scalar_type(
    db: &Database,
    type_name: &str,
    field: &str,
) -> Option<rhypedb_schema::ScalarType> {
    db.schema()
        .get_type(type_name)?
        .fields
        .iter()
        .find(|f| f.name == field)
        .and_then(|f| match &f.field_type {
            rhypedb_schema::FieldType::Scalar(s) => Some(s.clone()),
            _ => None,
        })
}

/// Validate every leaf comparison in a filter predicate against `type_name`'s
/// schema, independent of `And`/`Or` nesting and of whether the comparison takes
/// the index pushdown — so each rule holds for a nested or post-traversal filter,
/// not only a single top-level comparison. Rejecting up front (rather than
/// letting the comparison fall through to a silent empty result) turns an
/// unsupported filter into a clear error. Current rules, by the field's declared
/// scalar type:
///   * `Json` — ordering (`<`/`>`/…) is rejected (no total order over arbitrary
///     JSON); descending into a key/path (`.meta.k`) is rejected (only
///     whole-value `==`/`!=` is supported — JSON path querying is a future card).
///   * `Bytes` — every comparison is rejected EXCEPT `== null` / `!= null`
///     (a blob has no useful query-language equality/ordering form; an exact
///     match would require base64-encoding the whole blob into the query, and
///     ordering is meaningless).
pub(super) fn validate_predicate_for_type(
    db: &Database,
    type_name: &str,
    predicate: &Predicate,
) -> QueryResult<()> {
    use rhypedb_schema::ScalarType as ST;
    match predicate {
        Predicate::Compare { field_path, op, value } => {
            // For a dotted path the head segment names the field; a SCALAR head
            // with a sub-path means descending into a scalar (e.g. a JSON key).
            // A relation head returns `None` here, leaving relation traversals
            // untouched.
            let descends = field_path.contains('.');
            let head = field_path.split('.').next().unwrap_or(field_path);
            match field_scalar_type(db, type_name, head) {
                Some(ST::Json) => {
                    if descends {
                        return Err(QueryError::Type(
                            "querying into a Json field by key/path is not supported yet \
                             (a Json field supports whole-value `==` / `!=` only)"
                                .into(),
                        ));
                    }
                    if matches!(
                        op,
                        CompareOp::Lt | CompareOp::Le | CompareOp::Gt | CompareOp::Ge
                    ) {
                        return Err(QueryError::Type(
                            "ordering comparisons are not supported on Json fields".into(),
                        ));
                    }
                }
                Some(ST::Bytes) => {
                    let null_check = !descends
                        && matches!(value, Literal::Null)
                        && matches!(op, CompareOp::Eq | CompareOp::Ne);
                    if !null_check {
                        return Err(QueryError::Type(
                            "comparisons on Bytes fields are not supported \
                             (only `== null` / `!= null`)"
                                .into(),
                        ));
                    }
                }
                _ => {}
            }
            Ok(())
        }
        // `.contains` is a String-only substring predicate. Any other scalar
        // kind, a path descent, a relation head, or an unknown field would
        // silently match nothing (evaluation just reads the FieldMap), so
        // every one of them is rejected loudly here.
        Predicate::Contains { field_path, .. } => {
            let descends = field_path.contains('.');
            let head = field_path.split('.').next().unwrap_or(field_path);
            match field_scalar_type(db, type_name, head) {
                Some(ST::String) if !descends => Ok(()),
                Some(ST::String) => Err(QueryError::Type(format!(
                    "`.{field_path}.contains(...)`: cannot descend into a String field"
                ))),
                Some(other) => Err(QueryError::Type(format!(
                    "`.contains(...)` requires a String field; `{type_name}.{head}` is {other:?}"
                ))),
                None => {
                    let exists = db
                        .schema()
                        .get_type(type_name)
                        .is_some_and(|t| t.get_field(head).is_some());
                    if exists {
                        Err(QueryError::Type(format!(
                            "`.contains(...)` requires a String field; `{type_name}.{head}` is a \
                             relation or vector field"
                        )))
                    } else {
                        Err(QueryError::Type(format!(
                            "`.contains(...)`: unknown field `{type_name}.{head}`"
                        )))
                    }
                }
            }
        }
        Predicate::And(l, r) | Predicate::Or(l, r) => {
            validate_predicate_for_type(db, type_name, l)?;
            validate_predicate_for_type(db, type_name, r)
        }
    }
}


pub(super) fn compare_ord<T: PartialOrd>(a: T, op: &CompareOp, b: T) -> bool {
    match op {
        CompareOp::Eq => a == b,
        CompareOp::Ne => a != b,
        CompareOp::Lt => a < b,
        CompareOp::Le => a <= b,
        CompareOp::Gt => a > b,
        CompareOp::Ge => a >= b,
    }
}

/// Build a FieldMap from parsed literals, coercing each value into the
/// target type's declared scalar type. Schema-directed coercion is what makes
/// `f64`/`u64`/`i32`/`i64` fields reachable from the query language: the
/// parser only ever produces `Int`/`Float` literals, and the engine's
/// `validate_value` requires an exact `Value`/`ScalarType` match.
pub(super) fn literal_map_to_field_map(
    db: &Database,
    type_name: &str,
    literals: &HashMap<String, Literal>,
) -> QueryResult<FieldMap> {
    let type_def = db.schema().get_type(type_name);
    let mut fields = FieldMap::new();
    for (name, lit) in literals {
        let target = type_def
            .and_then(|td| td.get_field(name))
            .and_then(|fd| match &fd.field_type {
                rhypedb_schema::FieldType::Scalar(st) => Some(st.clone()),
                _ => None,
            });
        fields.insert(name.clone(), literal_to_value(lit, target)?);
    }
    Ok(fields)
}

/// Build an edge-`FieldMap` from parsed literals, coercing each value into the
/// relation's DECLARED edge-field scalar type (`RelationType.edge_fields[].
/// scalar_type`). This is the edge-field analogue of [`literal_map_to_field_map`]:
/// without it, `A.link(B.get(2), { weight: 3.5 })` for a declared `f64` edge
/// field would store `Value::F32` (the best-effort default). An edge-field name
/// the relation doesn't declare gets `target = None` (best-effort) — `db.link()`
/// then rejects it as an unknown edge field, mirroring how `create`/`update`
/// reject unknown object fields.
pub(super) fn edge_literal_map_to_field_map(
    db: &Database,
    source_type: &str,
    field_name: &str,
    literals: &HashMap<String, Literal>,
) -> QueryResult<FieldMap> {
    let edge_types: HashMap<&str, rhypedb_schema::ScalarType> = db
        .schema()
        .get_type(source_type)
        .and_then(|td| td.get_field(field_name))
        .and_then(|fd| match &fd.field_type {
            rhypedb_schema::FieldType::Relation(rel) => Some(rel),
            _ => None,
        })
        .map(|rel| {
            rel.edge_fields
                .iter()
                .map(|ef| (ef.name.as_str(), ef.scalar_type.clone()))
                .collect()
        })
        .unwrap_or_default();

    let mut fields = FieldMap::new();
    for (name, lit) in literals {
        let target = edge_types.get(name.as_str()).cloned();
        fields.insert(name.clone(), literal_to_value(lit, target)?);
    }
    Ok(fields)
}

/// Convert a literal into a `Value`. When the field's declared scalar type is
/// known (`target`), the literal is coerced to match it; otherwise (relation
/// target ids, edge fields the schema doesn't know) a best-effort mapping is
/// used.
pub(super) fn literal_to_value(lit: &Literal, target: Option<rhypedb_schema::ScalarType>) -> QueryResult<Value> {
    use rhypedb_schema::ScalarType as ST;

    // Null is valid for any field type.
    if let Literal::Null = lit {
        return Ok(Value::Null);
    }

    let Some(st) = target else {
        return Ok(match lit {
            Literal::String(s) => Value::String(s.clone()),
            Literal::Int(i) if (0..=u32::MAX as i64).contains(i) => Value::U32(*i as u32),
            Literal::Int(i) => Value::I64(*i),
            Literal::Float(f) => Value::F32(*f as f32),
            Literal::Bool(b) => Value::Bool(*b),
            Literal::Json(v) => Value::Json(v.clone()),
            Literal::Null => Value::Null,
        });
    };

    let mismatch = || QueryError::Type(format!("literal {lit:?} is not valid for a {st:?} field"));
    Ok(match (&st, lit) {
        (ST::String, Literal::String(s)) => Value::String(s.clone()),
        (ST::Bool, Literal::Bool(b)) => Value::Bool(*b),
        (ST::U32, Literal::Int(i)) if (0..=u32::MAX as i64).contains(i) => Value::U32(*i as u32),
        (ST::U64, Literal::Int(i)) if *i >= 0 => Value::U64(*i as u64),
        (ST::I32, Literal::Int(i)) if (i32::MIN as i64..=i32::MAX as i64).contains(i) => {
            Value::I32(*i as i32)
        }
        (ST::I64, Literal::Int(i)) => Value::I64(*i),
        (ST::F32, Literal::Float(f)) => Value::F32(*f as f32),
        (ST::F64, Literal::Float(f)) => Value::F64(*f),
        // Integer literals widen into float fields (`score: 5` for an `f64`).
        (ST::F32, Literal::Int(i)) => Value::F32(*i as f32),
        (ST::F64, Literal::Int(i)) => Value::F64(*i as f64),
        // Bytes: a base64 string literal decodes to raw bytes.
        (ST::Bytes, Literal::String(s)) => {
            Value::Bytes(rhypedb_engine::object::bytes_from_base64(s).map_err(QueryError::Type)?)
        }
        // DateTime: an RFC 3339 string, or an integer epoch-millis literal.
        (ST::DateTime, Literal::String(s)) => Value::DateTime(
            rhypedb_engine::object::datetime_millis_from_rfc3339(s).map_err(QueryError::Type)?,
        ),
        (ST::DateTime, Literal::Int(i)) => Value::DateTime(*i),
        // Json: a raw JSON container, or any scalar literal wrapped as JSON.
        (ST::Json, Literal::Json(v)) => Value::Json(v.clone()),
        (ST::Json, Literal::String(s)) => Value::Json(serde_json::Value::String(s.clone())),
        (ST::Json, Literal::Int(i)) => Value::Json(serde_json::json!(i)),
        (ST::Json, Literal::Float(f)) => Value::Json(serde_json::json!(f)),
        (ST::Json, Literal::Bool(b)) => Value::Json(serde_json::Value::Bool(*b)),
        _ => return Err(mismatch()),
    })
}

/// Full-type scan, bounded by the governor.
///
/// With the governor disabled (embedded/library path) this is byte-identical to
/// the old `db.scan_type(type_name)` — no cap, no error, no behaviour change.
///
/// When a row budget is set, it first takes a TOMBSTONE-CORRECT live count of the
/// type (a count-only keyspace scan that retains only a liveness bool per key, not
/// the object payloads) and FAILS CLOSED if that exceeds `max_rows_scanned` — so a
/// huge unindexed scan is refused BEFORE materializing any objects, without ever
/// silently truncating (which would return wrong results for a listing or a
/// post-scan filter). A type within budget is then materialized in full and
/// charged.
///
/// NB: a previous `scan_type_limited(cap+1)` bound was removed — the *limited*
/// storage scan it used then stopped after N DISTINCT keys INCLUDING tombstones,
/// so leading deleted-but-uncompacted rows could make it return fewer live rows
/// than exist, silently corrupting `Type.limit(N)` (those scans now count only
/// live keys). The count-then-scan here is correct: the count merges the WHOLE prefix.
/// Field names a predicate reads (the projection needed to evaluate it).
pub(super) fn predicate_fields<'a>(predicate: &'a Predicate, out: &mut Vec<&'a str>) {
    match predicate {
        Predicate::Compare { field_path, .. } | Predicate::Contains { field_path, .. } => {
            out.push(field_path.as_str())
        }
        Predicate::And(l, r) | Predicate::Or(l, r) => {
            predicate_fields(l, out);
            predicate_fields(r, out);
        }
    }
}
