//! `transaction { ... }` (GH #87): placeholders, atomicity, guards, write
//! and read rules, the op-count cap and the commit's events, through the
//! query layer. The engine's own transaction semantics are tested in
//! `rhypedb_engine::database::txn_tests`.

use std::sync::Arc;

use rhypedb_authz::{Principal, RulesProgram};
use rhypedb_engine::EngineError;
use rhypedb_engine::database::Database;
use rhypedb_engine::object::Value;
use rhypedb_schema::parser::parse_schema;
use rhypedb_subscribe::{ChangeKind, SubscriptionFilter};

use super::*;
use crate::ast::{IdRef, Transaction};
use crate::parser::{parse_query, parse_statement};

const SCHEMA: &str = r#"
    type Label {
        name: String @unique
        messages: [Message] @inverse(Message.labels)
    }
    type Message {
        subject: String
        step: u64
        ownerUid: String
        labels: [Label]
    }
    type MessageContent {
        body: String
        message: Message @on_delete(cascade)
    }
"#;

fn open(dir: &std::path::Path) -> Arc<Database> {
    Database::open(parse_schema(SCHEMA).unwrap(), dir).unwrap()
}

fn run(ctx: &ExecContext<'_>, text: &str) -> QueryResult<TxnOutput> {
    match execute_statement(ctx, &parse_statement(text)?)? {
        QueryOutput::Transaction(out) => Ok(out),
        other => panic!("expected a transaction result, got {other:?}"),
    }
}

/// The ids a query returns.
fn ids(db: &Database, query: &str) -> Vec<u64> {
    let ctx = ExecContext::new(db, None);
    match crate::executor::execute(&ctx, &parse_query(query).unwrap()).unwrap() {
        QueryOutput::Objects(objs) => objs.iter().map(|o| o.id).collect(),
        QueryOutput::Single(o) => vec![o.id],
        other => panic!("unexpected {other:?}"),
    }
}

fn field(db: &Database, ty: &str, id: u64, name: &str) -> Option<Value> {
    let mut obj = db.get(ty, id).ok()?;
    obj.ensure_fields_deserialized();
    obj.fields.get(name).cloned()
}

fn created_id(r: &TxnOpOutput) -> u64 {
    match r {
        TxnOpOutput::Created { id, .. } => *id,
        other => panic!("expected Created, got {other:?}"),
    }
}

const MESSAGE_WRITE: &str = r#"transaction {
    let $m = Message.create({ subject: "hi", step: 1, ownerUid: "ann" });
    MessageContent.create({ body: "the body", message: $m });
    let $l = Label.create({ name: "new" });
    Message.get($m).link(Label.get($l));
    Message.get($m).update({ step: 2 });
}"#;

#[test]
fn placeholders_resolve_to_the_objects_created_earlier() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let out = run(&ExecContext::new(&db, None), MESSAGE_WRITE).unwrap();
    assert_eq!(out.results.len(), 5);
    let m = created_id(&out.results[0]);
    let content = created_id(&out.results[1]);
    let l = created_id(&out.results[2]);
    assert!(matches!(out.results[3], TxnOpOutput::Linked));
    let TxnOpOutput::Updated { id, object: Some(obj), .. } = &out.results[4] else {
        panic!("expected Updated, got {:?}", out.results[4]);
    };
    assert_eq!(*id, m);
    assert_eq!(obj.fields.get("step"), Some(&Value::U64(2)));
    // The content points at the message; the message at the label.
    assert_eq!(ids(&db, &format!("MessageContent.get({content}).message")), [m]);
    assert_eq!(ids(&db, &format!("Message.get({m}).labels")), [l]);
    assert_eq!(field(&db, "Message", m, "step"), Some(Value::U64(2)));
    assert_eq!(out.version, db.head_version());
}

#[test]
fn a_failing_operation_applies_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let ctx = ExecContext::new(&db, None);
    run(&ctx, r#"transaction { Label.create({ name: "taken" }) }"#).unwrap();
    let before = db.head_version();
    // The last op violates @unique: the message, its content and the link are not applied.
    let err = run(
        &ctx,
        r#"transaction {
            let $m = Message.create({ subject: "hi" });
            MessageContent.create({ body: "b", message: $m });
            let $l = Label.create({ name: "fresh" });
            Message.get($m).link(Label.get($l));
            Label.create({ name: "taken" });
        }"#,
    )
    .unwrap_err();
    assert!(
        matches!(err, QueryError::Engine(EngineError::UniqueViolation { .. })),
        "{err}"
    );
    assert!(ids(&db, "Message").is_empty());
    assert!(ids(&db, "MessageContent").is_empty());
    assert_eq!(ids(&db, "Label").len(), 1);
    assert_eq!(db.head_version(), before);
}

#[test]
fn a_guard_that_no_longer_holds_aborts_everything() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let ctx = ExecContext::new(&db, None);
    let m = created_id(&run(&ctx, r#"transaction { Message.create({ step: 1 }) }"#).unwrap().results[0]);
    let cas = |from: u64, to: u64| {
        format!(
            r#"transaction {{
                Label.create({{ name: "l{to}" }});
                Message.get({m}).filter(.step == {from}).update({{ step: {to} }});
            }}"#
        )
    };
    run(&ctx, &cas(1, 2)).unwrap();
    // The same compare-and-set again: `step` is 2 now, so it aborts, label and all.
    let err = run(&ctx, &cas(1, 3)).unwrap_err();
    assert!(
        matches!(err, QueryError::Engine(EngineError::TransactionGuardRejected { op: 1 })),
        "{err}"
    );
    assert_eq!(field(&db, "Message", m, "step"), Some(Value::U64(2)));
    assert_eq!(ids(&db, "Label").len(), 1);
    // A guard sees the earlier operations of its own transaction.
    run(
        &ctx,
        &format!(
            "transaction {{ Message.get({m}).update({{ step: 5 }}); \
             Message.get({m}).filter(.step == 5).update({{ step: 6 }}) }}"
        ),
    )
    .unwrap();
    assert_eq!(field(&db, "Message", m, "step"), Some(Value::U64(6)));
}

#[test]
fn invalid_and_forward_references_are_refused_before_anything_runs() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let ctx = ExecContext::new(&db, None);
    for (text, needle) in [
        (
            r#"transaction { MessageContent.create({ message: $nope }) }"#,
            "no create binds",
        ),
        (
            r#"transaction { Message.get($later).update({ step: 1 }); let $later = Message.create({}) }"#,
            "creates later",
        ),
        (
            r#"transaction { let $m = Message.create({ step: 1 }); let $m = Message.create({ step: 2 }) }"#,
            "bound twice",
        ),
        // A create cannot refer to itself.
        (r#"transaction { let $m = MessageContent.create({ message: $m }) }"#, "creates later"),
    ] {
        let err = run(&ctx, text).unwrap_err();
        assert!(
            matches!(&err, QueryError::InvalidArgument(msg) if msg.contains(needle)),
            "{text}: {err}"
        );
    }
    assert!(ids(&db, "Message").is_empty());
    assert!(ids(&db, "MessageContent").is_empty());
}

#[test]
fn the_op_count_is_capped() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let ctx = ExecContext::new(&db, None);
    let op = TxnOp::Delete {
        type_name: "Message".into(),
        id: IdRef::Id(1),
        guard: None,
    };
    let txn = Transaction {
        ops: vec![op; MAX_TXN_OPS + 1],
    };
    let err = execute_transaction(&ctx, &txn).unwrap_err();
    assert!(matches!(err, QueryError::ResourceLimitExceeded(_)), "{err}");
}

#[test]
fn the_commit_publishes_one_event_per_object_with_the_origin() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let (_sub, rx) = db.subscriptions().subscribe(SubscriptionFilter::for_type("Message"));
    let mut ctx = ExecContext::new(&db, None);
    ctx.origin = Some(77);
    let out = run(&ctx, MESSAGE_WRITE).unwrap();
    let m = created_id(&out.results[0]);
    let events: Vec<_> = rx.try_iter().collect();
    // The create, the update and the link coalesce into the one Create, with the final fields.
    let creates: Vec<_> = events.iter().filter(|e| e.kind == ChangeKind::Create).collect();
    assert_eq!(creates.len(), 1, "{events:?}");
    let create = creates[0];
    assert_eq!(create.object_id, m);
    assert_eq!(create.version, out.version);
    assert_eq!(create.origin, Some(77));
    assert_eq!(
        create.fields.as_ref().and_then(|f| f.get("step")),
        Some(&serde_json::json!(2))
    );
    assert!(events.iter().all(|e| e.object_id == m && e.version == out.version));
    // Nothing is published for a transaction that does not commit.
    assert!(run(&ctx, r#"transaction { Message.create({}); Message.get(999999).update({ step: 1 }) }"#).is_err());
    assert_eq!(rx.try_iter().count(), 0);
}

const RULES: &str = "\
    match Message { \
        allow create: if request.ownerUid == request.auth.uid; \
        allow read: if resource.ownerUid == request.auth.uid; \
        allow update: if resource.ownerUid == request.auth.uid; \
        allow delete: if resource.ownerUid == request.auth.uid; } \
    match Label { allow create: if true; allow read: if true; } \
    match MessageContent { allow create: if true; allow read: if true; }";

fn ruled<'a>(db: &'a Database, uid: &str) -> ExecContext<'a> {
    let mut c = ExecContext::new(db, None);
    c.principal = Principal::new_authenticated(uid, serde_json::Value::Null);
    c.rules = Some(Arc::new(RulesProgram::compile(RULES, db.schema()).unwrap()));
    c
}

#[test]
fn a_rules_denial_is_permission_denied_and_applies_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let ann = ruled(&db, "ann");
    let bob = ruled(&db, "bob");
    let m = created_id(
        &run(&ann, r#"transaction { Message.create({ ownerUid: "ann", step: 1 }) }"#)
            .unwrap()
            .results[0],
    );
    let labels_before = ids(&db, "Label").len();
    // Bob may create labels but not update Ann's message: the label is not applied either.
    for write in [
        format!("Message.get({m}).update({{ step: 9 }})"),
        format!("Message.get({m}).delete()"),
        format!("Message.get({m}).link(Label.get($l))"),
        format!("Message.get({m}).unlink(Label.get($l))"),
    ] {
        let text = format!(r#"transaction {{ let $l = Label.create({{ name: "x" }}); {write} }}"#);
        let err = run(&bob, &text).unwrap_err();
        assert!(matches!(err, QueryError::PermissionDenied(_)), "{write}: {err}");
    }
    assert_eq!(ids(&db, "Label").len(), labels_before);
    assert_eq!(field(&db, "Message", m, "step"), Some(Value::U64(1)));
    // A create the rule refuses is denied too.
    let err = run(&bob, r#"transaction { Message.create({ ownerUid: "ann" }) }"#).unwrap_err();
    assert!(matches!(err, QueryError::PermissionDenied(_)), "{err}");
    // A missing object under rules is ObjectNotFound, as without them.
    let err = run(&ann, "transaction { Message.get(424242).update({ step: 1 }) }").unwrap_err();
    assert!(
        matches!(err, QueryError::Engine(EngineError::ObjectNotFound { .. })),
        "{err}"
    );
}

#[test]
fn the_rule_sees_the_earlier_operations() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let ann = ruled(&db, "ann");
    // The update is allowed because the create before it made Ann the owner...
    let out = run(
        &ann,
        r#"transaction {
            let $m = Message.create({ ownerUid: "ann", step: 1 });
            Message.get($m).update({ step: 2 });
        }"#,
    )
    .unwrap();
    let m = created_id(&out.results[0]);
    assert_eq!(field(&db, "Message", m, "step"), Some(Value::U64(2)));
    // ...and denied when an earlier operation gave the message away.
    let err = run(
        &ann,
        &format!(
            r#"transaction {{
                Message.get({m}).update({{ ownerUid: "bob" }});
                Message.get({m}).update({{ step: 3 }});
            }}"#
        ),
    )
    .unwrap_err();
    assert!(matches!(err, QueryError::PermissionDenied(_)), "{err}");
    assert_eq!(field(&db, "Message", m, "ownerUid"), Some(Value::String("ann".into())));
}

#[test]
fn results_the_read_rule_hides_carry_the_id_only() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let ann = ruled(&db, "ann");
    let out = run(
        &ann,
        r#"transaction {
            let $m = Message.create({ ownerUid: "ann", step: 1 });
            Message.get($m).update({ ownerUid: "bob" });
        }"#,
    )
    .unwrap();
    // The create's result is the object as created, which Ann may read...
    let TxnOpOutput::Created { id, object: Some(_), .. } = &out.results[0] else {
        panic!("expected a readable Created, got {:?}", out.results[0]);
    };
    // ...the update's is the object Bob now owns: its id only.
    let TxnOpOutput::Updated { id: updated, object: None, .. } = &out.results[1] else {
        panic!("expected a hidden Updated, got {:?}", out.results[1]);
    };
    assert_eq!(id, updated);
    assert_eq!(field(&db, "Message", *id, "ownerUid"), Some(Value::String("bob".into())));
}

/// Every write naming a missing object aborts the transaction with
/// `ObjectNotFound`, with rules on or off: an unlink too, though a single
/// unlink statement of a missing source is a no-op.
#[test]
fn a_missing_object_aborts_with_or_without_rules() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let plain = ExecContext::new(&db, None);
    let ann = ruled(&db, "ann");
    let label = created_id(&run(&plain, r#"transaction { Label.create({ name: "l" }) }"#).unwrap().results[0]);
    for write in [
        "Message.get(424242).update({ step: 1 })".to_string(),
        "Message.get(424242).delete()".to_string(),
        format!("Message.get(424242).link(Label.get({label}))"),
        format!("Message.get(424242).unlink(Label.get({label}))"),
    ] {
        let text = format!(r#"transaction {{ Label.create({{ name: "new" }}); {write} }}"#);
        for (mode, ctx) in [("rules off", &plain), ("rules on", &ann)] {
            let err = run(ctx, &text).unwrap_err();
            assert!(
                matches!(err, QueryError::Engine(EngineError::ObjectNotFound { object_id: 424242, .. })),
                "{write} ({mode}): {err}"
            );
        }
    }
    assert_eq!(ids(&db, "Label"), vec![label], "nothing applied");
}

/// Unlinking from a present source reports whether the edge was there, with
/// rules on or off: the unlink is always guarded (so a missing source aborts,
/// above), and a guard that passes must not change what it does.
#[test]
fn an_unlink_reports_whether_the_edge_existed() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let plain = ExecContext::new(&db, None);
    let ann = ruled(&db, "ann");
    for (mode, ctx) in [("rules off", &plain), ("rules on", &ann)] {
        let out = run(
            ctx,
            &format!(
                r#"transaction {{
                    let $m = Message.create({{ subject: "s", ownerUid: "ann" }});
                    let $l = Label.create({{ name: "{mode}" }});
                    Message.get($m).link(Label.get($l));
                }}"#
            ),
        )
        .unwrap();
        let (m, l) = (created_id(&out.results[0]), created_id(&out.results[1]));
        let unlink = format!("Message.get({m}).unlink(Label.get({l}))");
        let out = run(ctx, &format!("transaction {{ {unlink}; {unlink} }}")).unwrap();
        assert!(
            matches!(
                out.results[..],
                [TxnOpOutput::Unlinked { existed: true }, TxnOpOutput::Unlinked { existed: false }]
            ),
            "{mode}: {:?}",
            out.results
        );
        assert!(ids(&db, &format!("Message.get({m}).labels")).is_empty(), "{mode}");
    }
}
