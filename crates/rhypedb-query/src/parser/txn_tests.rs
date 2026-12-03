//! The `transaction { ... }` block's grammar.

use std::collections::HashMap;

use crate::ast::*;
use crate::parser::{parse_query, parse_statement};

fn txn(input: &str) -> Transaction {
    match parse_statement(input).unwrap() {
        Statement::Transaction(t) => t,
        other => panic!("expected a transaction, got {other:?}"),
    }
}

fn lit(l: Literal) -> TxnValue {
    TxnValue::Lit(l)
}

#[test]
fn a_query_is_still_a_query() {
    let q = "User.filter(.age > 3).limit(2)";
    assert_eq!(parse_statement(q).unwrap(), Statement::Query(parse_query(q).unwrap()));
    // A type that merely starts with the keyword is a type, not a block.
    assert!(matches!(
        parse_statement("transactions.get(1)").unwrap(),
        Statement::Query(_)
    ));
}

#[test]
fn every_statement_form_parses() {
    let t = txn(r#"
        transaction {
            let $m = Message.create({ subject: "hi", n: 1 });
            MessageContent.create({ body: "b", message: $m });
            Message.get($m).link(.labels, Label.get(7), { weight: 0.5 });
            Message.get(3).unlink(Label.get($m));
            Thread.get(9).filter(.rev == 3).filter(.open == true).update({ rev: 4, last: $m });
            Draft.get(12).delete();
        }
    "#);
    assert_eq!(t.ops.len(), 6);
    assert_eq!(
        t.ops[0],
        TxnOp::Create {
            bind: Some("m".into()),
            type_name: "Message".into(),
            fields: HashMap::from([
                ("subject".into(), lit(Literal::String("hi".into()))),
                ("n".into(), lit(Literal::Int(1))),
            ]),
        }
    );
    assert_eq!(
        t.ops[1],
        TxnOp::Create {
            bind: None,
            type_name: "MessageContent".into(),
            fields: HashMap::from([
                ("body".into(), lit(Literal::String("b".into()))),
                ("message".into(), TxnValue::Ref("m".into())),
            ]),
        }
    );
    assert_eq!(
        t.ops[2],
        TxnOp::Link {
            source_type: "Message".into(),
            source: IdRef::Ref("m".into()),
            field_name: Some("labels".into()),
            target_type: "Label".into(),
            target: IdRef::Id(7),
            edge_fields: HashMap::from([("weight".into(), Literal::Float(0.5))]),
            guard: None,
        }
    );
    assert_eq!(
        t.ops[3],
        TxnOp::Unlink {
            source_type: "Message".into(),
            source: IdRef::Id(3),
            field_name: None,
            target_type: "Label".into(),
            target: IdRef::Ref("m".into()),
            guard: None,
        }
    );
    let TxnOp::Update { id, guard: Some(Predicate::And(..)), fields, .. } = &t.ops[4] else {
        panic!("expected a guarded update, got {:?}", t.ops[4]);
    };
    assert_eq!(*id, IdRef::Id(9));
    assert_eq!(fields.get("last"), Some(&TxnValue::Ref("m".into())));
    assert_eq!(
        t.ops[5],
        TxnOp::Delete {
            type_name: "Draft".into(),
            id: IdRef::Id(12),
            guard: None,
        }
    );
}

#[test]
fn separators_and_empty_blocks() {
    assert!(txn("transaction {}").ops.is_empty());
    assert!(txn("  transaction{ }  ").ops.is_empty());
    // The last `;` is optional.
    assert_eq!(txn("transaction { A.get(1).delete(); B.get(2).delete() }").ops.len(), 2);
    assert_eq!(txn("transaction { A.get(1).delete(); }").ops.len(), 1);
}

#[test]
fn malformed_blocks_are_refused() {
    for bad in [
        "transaction {",
        "transaction { A.get(1).delete() B.get(2).delete() }",
        // A read is not a transaction statement.
        "transaction { A.get(1) }",
        "transaction { A.filter(.x == 1).delete() }",
        "transaction { A.get(1).limit(3).delete() }",
        "transaction { A.get(1).friends.delete() }",
        // Only a create binds.
        "transaction { let $a = A.get(1).delete() }",
        // A name is `$` then an identifier, with no space between.
        "transaction { let $ a = A.create({}) }",
        "transaction { let a = A.create({}) }",
        "transaction { A.get($).delete() }",
        // Unlink takes no edge fields.
        "transaction { A.get(1).unlink(B.get(2), { w: 1 }) }",
        // A field given twice.
        "transaction { A.create({ x: 1, x: 2 }) }",
        "transaction { A.get(1).delete() } A.get(2)",
    ] {
        assert!(parse_statement(bad).is_err(), "{bad} should not parse");
    }
    // The single-query parser never accepts a block.
    assert!(parse_query("transaction { A.get(1).delete() }").is_err());
}
