//! Write transactions over the network: the `Transaction` frame (`0x0C`) and
//! `POST /query` with `{"transaction": [...]}`.
//!
//! Both carry the JSON op list of [`protocol::TxnOp`], converted here into the
//! query layer's [`ast::Transaction`], which runs as a statement like any
//! `transaction { ... }` block sent as query text: the same executor, rules,
//! limits and result. So the three remote forms cannot drift apart.

use std::collections::HashMap;

use rhypedb_query::ast::{self, IdRef, Literal, TxnValue, MAX_TXN_OPS};
use rhypedb_query::executor::{TxnOpOutput, TxnOutput};
use rhypedb_query::parser::parse_predicate;
use rhypedb_query::QueryError;
use serde::Serialize;

use crate::http::ObjectJson;
use crate::protocol::{TxnId, TxnOp, TxnOpResult, TxnResult};

/// Convert the wire op list into a transaction statement. The op count is
/// checked first, so an oversized list is refused before any conversion work.
pub(crate) fn transaction_from_wire(ops: Vec<TxnOp>) -> Result<ast::Statement, QueryError> {
    if ops.len() > MAX_TXN_OPS {
        return Err(QueryError::ResourceLimitExceeded(format!(
            "transaction has {} operations (max {MAX_TXN_OPS})",
            ops.len()
        )));
    }
    let ops = ops
        .into_iter()
        .enumerate()
        .map(|(i, op)| {
            op_from_wire(op).map_err(|e| match e {
                QueryError::InvalidArgument(msg) => {
                    QueryError::InvalidArgument(format!("transaction op {i}: {msg}"))
                }
                other => other,
            })
        })
        .collect::<Result<_, _>>()?;
    Ok(ast::Statement::Transaction(ast::Transaction { ops }))
}

fn op_from_wire(op: TxnOp) -> Result<ast::TxnOp, QueryError> {
    Ok(match op {
        TxnOp::Create {
            type_name,
            fields,
            refs,
            bind,
        } => ast::TxnOp::Create {
            bind,
            type_name,
            fields: fields_from_wire(fields, refs)?,
        },
        TxnOp::Update {
            type_name,
            id,
            fields,
            refs,
            guard,
        } => ast::TxnOp::Update {
            type_name,
            id: id_from_wire(id),
            fields: fields_from_wire(fields, refs)?,
            guard: guard_from_wire(guard)?,
        },
        TxnOp::Delete {
            type_name,
            id,
            guard,
        } => ast::TxnOp::Delete {
            type_name,
            id: id_from_wire(id),
            guard: guard_from_wire(guard)?,
        },
        TxnOp::Link {
            type_name,
            id,
            field,
            target_type,
            target,
            edge_fields,
            guard,
        } => ast::TxnOp::Link {
            source_type: type_name,
            source: id_from_wire(id),
            field_name: field,
            target_type,
            target: id_from_wire(target),
            edge_fields: edge_fields
                .into_iter()
                .map(|(k, v)| literal_from_json(&k, v).map(|l| (k, l)))
                .collect::<Result<_, _>>()?,
            guard: guard_from_wire(guard)?,
        },
        TxnOp::Unlink {
            type_name,
            id,
            field,
            target_type,
            target,
            guard,
        } => ast::TxnOp::Unlink {
            source_type: type_name,
            source: id_from_wire(id),
            field_name: field,
            target_type,
            target: id_from_wire(target),
            guard: guard_from_wire(guard)?,
        },
    })
}

fn id_from_wire(id: TxnId) -> IdRef {
    match id {
        TxnId::Id(id) => IdRef::Id(id),
        TxnId::Ref(name) => IdRef::Ref(name),
    }
}

/// Literal `fields` plus `refs` (field → the name of an earlier create). A
/// field may be given one way only.
fn fields_from_wire(
    fields: serde_json::Map<String, serde_json::Value>,
    refs: std::collections::BTreeMap<String, String>,
) -> Result<HashMap<String, TxnValue>, QueryError> {
    let mut out = HashMap::with_capacity(fields.len() + refs.len());
    for (name, value) in fields {
        let lit = literal_from_json(&name, value)?;
        out.insert(name, TxnValue::Lit(lit));
    }
    for (name, target) in refs {
        if out.contains_key(&name) {
            return Err(QueryError::InvalidArgument(format!(
                "field `{name}` is in both `fields` and `refs`"
            )));
        }
        out.insert(name, TxnValue::Ref(target));
    }
    Ok(out)
}

fn guard_from_wire(guard: Option<String>) -> Result<Option<ast::Predicate>, QueryError> {
    guard
        .map(|text| {
            parse_predicate(&text)
                .map_err(|e| QueryError::InvalidArgument(format!("`where` {text:?}: {e}")))
        })
        .transpose()
}

/// A JSON field value as the query-language literal it stands for; the
/// executor then coerces it to the field's declared type exactly as it does a
/// literal in query text. An integer past `i64::MAX` has no literal form (and
/// would lose precision as a float), so it is refused rather than rounded.
fn literal_from_json(field: &str, value: serde_json::Value) -> Result<Literal, QueryError> {
    use serde_json::Value as J;
    Ok(match value {
        J::Null => Literal::Null,
        J::Bool(b) => Literal::Bool(b),
        J::Number(n) => {
            if let Some(i) = n.as_i64() {
                Literal::Int(i)
            } else if n.is_u64() {
                return Err(QueryError::InvalidArgument(format!(
                    "field `{field}`: integer {n} is out of range (max {})",
                    i64::MAX
                )));
            } else {
                Literal::Float(n.as_f64().expect("a non-integer JSON number is an f64"))
            }
        }
        J::String(s) => Literal::String(s),
        container @ (J::Array(_) | J::Object(_)) => Literal::Json(container),
    })
}

/// The wire form of a committed transaction's results.
pub(crate) fn result_to_wire(out: TxnOutput) -> TxnResult {
    TxnResult {
        version: out.version,
        results: out
            .results
            .into_iter()
            .map(|r| match r {
                TxnOpOutput::Created { id, object, .. } => TxnOpResult::Created { id, object },
                TxnOpOutput::Updated { id, object, .. } => TxnOpResult::Updated { id, object },
                TxnOpOutput::Deleted => TxnOpResult::Deleted,
                TxnOpOutput::Linked => TxnOpResult::Linked,
                TxnOpOutput::Unlinked { existed } => TxnOpResult::Unlinked { existed },
            })
            .collect(),
    }
}

/// `POST /query`'s `"transaction"` reply: the commit version (a decimal
/// string, as `GET /head` and change events give it, so it survives a
/// JavaScript `JSON.parse`) and one result per operation, in order.
#[derive(Serialize)]
pub(crate) struct TxnJson {
    version: String,
    results: Vec<TxnOpJson>,
}

/// One operation's result: `op` names what it did; a create or update gives
/// the object's `id` and, unless the read rules hide it, the `object`.
#[derive(Serialize)]
pub(crate) struct TxnOpJson {
    op: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    id: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    object: Option<ObjectJson>,
    #[serde(skip_serializing_if = "Option::is_none")]
    existed: Option<bool>,
}

impl From<TxnOutput> for TxnJson {
    fn from(out: TxnOutput) -> Self {
        let op = |op, id, object: Option<rhypedb_engine::object::Object>, existed| TxnOpJson {
            op,
            id,
            object: object.map(ObjectJson::from),
            existed,
        };
        TxnJson {
            version: out.version.to_string(),
            results: out
                .results
                .into_iter()
                .map(|r| match r {
                    TxnOpOutput::Created { id, object, .. } => op("create", Some(id), object, None),
                    TxnOpOutput::Updated { id, object, .. } => op("update", Some(id), object, None),
                    TxnOpOutput::Deleted => op("delete", None, None, None),
                    TxnOpOutput::Linked => op("link", None, None, None),
                    TxnOpOutput::Unlinked { existed } => op("unlink", None, None, Some(existed)),
                })
                .collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ops(json: &str) -> Vec<TxnOp> {
        serde_json::from_str(json).unwrap()
    }

    #[test]
    fn converts_every_op_form() {
        let ast::Statement::Transaction(t) = transaction_from_wire(ops(
            r#"[
                {"op":"create","type":"M","fields":{"n":1,"x":1.5,"s":"a","b":true,"z":null,"j":{"k":[1]}},"as":"m"},
                {"op":"create","type":"C","refs":{"message":"m"}},
                {"op":"update","type":"M","id":{"ref":"m"},"fields":{"n":2},"where":".n == 1"},
                {"op":"link","type":"M","id":5,"target_type":"L","target":{"ref":"m"},"edge_fields":{"w":2}},
                {"op":"unlink","type":"M","id":5,"field":"labels","target_type":"L","target":6},
                {"op":"delete","type":"M","id":7}
            ]"#,
        ))
        .unwrap() else {
            panic!("expected a transaction")
        };
        assert_eq!(t.ops.len(), 6);
        let ast::TxnOp::Create { bind, fields, .. } = &t.ops[0] else { panic!() };
        assert_eq!(bind.as_deref(), Some("m"));
        assert_eq!(fields["n"], TxnValue::Lit(Literal::Int(1)));
        assert_eq!(fields["x"], TxnValue::Lit(Literal::Float(1.5)));
        assert_eq!(fields["z"], TxnValue::Lit(Literal::Null));
        assert_eq!(fields["j"], TxnValue::Lit(Literal::Json(serde_json::json!({"k": [1]}))));
        let ast::TxnOp::Create { fields, .. } = &t.ops[1] else { panic!() };
        assert_eq!(fields["message"], TxnValue::Ref("m".into()));
        let ast::TxnOp::Update { id, guard, .. } = &t.ops[2] else { panic!() };
        assert_eq!(*id, IdRef::Ref("m".into()));
        assert!(guard.is_some());
        let ast::TxnOp::Link { edge_fields, target, .. } = &t.ops[3] else { panic!() };
        assert_eq!(edge_fields["w"], Literal::Int(2));
        assert_eq!(*target, IdRef::Ref("m".into()));
    }

    #[test]
    fn refuses_bad_input() {
        let err = |json: &str| match transaction_from_wire(ops(json)) {
            Err(e) => e.to_string(),
            Ok(_) => panic!("{json} should be refused"),
        };
        assert!(err(r#"[{"op":"create","type":"A","fields":{"n":18446744073709551615}}]"#)
            .contains("out of range"));
        assert!(err(r#"[{"op":"create","type":"A","fields":{"m":1},"refs":{"m":"x"}}]"#)
            .contains("both"));
        assert!(err(r#"[{"op":"delete","type":"A","id":1},{"op":"delete","type":"A","id":1,"where":".x =="}]"#)
            .contains("transaction op 1"));
        let too_many = vec![
            TxnOp::Delete { type_name: "A".into(), id: TxnId::Id(1), guard: None };
            MAX_TXN_OPS + 1
        ];
        assert!(matches!(
            transaction_from_wire(too_many),
            Err(QueryError::ResourceLimitExceeded(_))
        ));
    }
}
