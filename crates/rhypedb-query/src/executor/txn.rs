//! Executing a [`Transaction`]: every write of the list, in order, committed
//! as one through the engine's `WriteTxn`.
//!
//! The engine gives the atomicity (one commit, one version, all or nothing),
//! the statement-level read-your-own-writes, the retries on conflict and the
//! per-object event coalescing; see `rhypedb_engine::database::txn`. This
//! module adds what a remote caller needs on top:
//!
//! * **Names.** A create may be bound to a name, and later operations refer
//!   to the new object by it. [`resolve_names`] checks every reference before
//!   anything runs: each name is bound once, by a create that comes EARLIER
//!   in the list.
//! * **Values.** Literals are coerced to the declared field types exactly as
//!   for the single verbs; a reference is the created object's id.
//! * **Rules.** A create is gated on its fields (`request.*`) before commit,
//!   as a single create is. Every other operation carries an engine guard: the
//!   operation's own `.filter(...)` predicates, then (rules on) its write rule,
//!   decided inside the transaction on the version it writes, where it sees
//!   the earlier operations. A guard that refuses aborts the transaction;
//!   a refusal by the rule is reported as `PermissionDenied`, as the single
//!   write's `settle` reports it.
//! * **Limits.** At most [`MAX_TXN_OPS`] operations; the governor is charged
//!   one row per operation plus the full-text work, as for the single verbs.
//! * **Read rules on the results.** A created or updated object is returned
//!   only if the principal may read it; otherwise its result carries the id
//!   alone.

use std::cell::OnceCell;
use std::collections::HashMap;

use rhypedb_authz::Op;
use rhypedb_engine::EngineError;
use rhypedb_engine::database::{GuardView, TxnOpResult};
use rhypedb_engine::object::{FieldMap, Object, Value};

use super::predicate::{
    edge_literal_map_to_field_map, evaluate_predicate, literal_map_to_field_map,
    validate_predicate_for_type,
};
use super::{relation_field, ExecContext, QueryOutput};
use crate::ast::{IdRef, Literal, Predicate, Statement, Transaction, TxnOp, TxnValue, MAX_TXN_OPS};
use crate::authz::WriteGate;
use crate::error::{QueryError, QueryResult};

/// A committed transaction: its commit version (the one its change events
/// carry) and one result per operation, in order.
#[derive(Debug)]
pub struct TxnOutput {
    pub version: u64,
    pub results: Vec<TxnOpOutput>,
}

/// What one operation of a committed transaction did.
#[derive(Debug)]
pub enum TxnOpOutput {
    /// The object created. `object` is `None` when the read rule hides it
    /// from the caller; the id is always given (the caller made the object).
    Created {
        type_name: String,
        id: u64,
        object: Option<Object>,
    },
    /// The object as the update left it (`None`: hidden by the read rule).
    Updated {
        type_name: String,
        id: u64,
        object: Option<Object>,
    },
    Deleted,
    Linked,
    /// `existed`: whether there was an edge to remove.
    Unlinked { existed: bool },
}

/// An operation's engine guard, owned for the transaction's duration.
type BoxedGuard<'a> = Box<dyn Fn(&GuardView<'_>) -> bool + 'a>;

/// Execute a statement: a query (see [`super::execute`]) or a transaction.
pub fn execute_statement(ctx: &ExecContext<'_>, statement: &Statement) -> QueryResult<QueryOutput> {
    match statement {
        Statement::Query(query) => super::execute(ctx, query),
        Statement::Transaction(txn) => Ok(QueryOutput::Transaction(execute_transaction(ctx, txn)?)),
    }
}

/// For each name, the index of the create that binds it. Refuses a name bound
/// twice, a reference to a name nothing binds, and a reference to a create
/// that comes later in the list (an operation can only see earlier ones).
pub(crate) fn resolve_names(ops: &[TxnOp]) -> QueryResult<HashMap<&str, usize>> {
    let mut bound: HashMap<&str, usize> = HashMap::new();
    for (i, op) in ops.iter().enumerate() {
        if let Some(name) = op.binds()
            && let Some(first) = bound.insert(name, i)
        {
            return Err(QueryError::InvalidArgument(format!(
                "transaction: ${name} is bound twice (operations {first} and {i})"
            )));
        }
    }
    for (i, op) in ops.iter().enumerate() {
        for name in op.refs() {
            match bound.get(name) {
                Some(&at) if at < i => {}
                Some(&at) => {
                    return Err(QueryError::InvalidArgument(format!(
                        "transaction: operation {i} refers to ${name}, which operation {at} \
                         creates later; an operation can only refer to earlier creates"
                    )));
                }
                None => {
                    return Err(QueryError::InvalidArgument(format!(
                        "transaction: operation {i} refers to ${name}, which no create binds"
                    )));
                }
            }
        }
    }
    Ok(bound)
}

/// One operation, prepared before anything is recorded: everything that does
/// not depend on the ids the transaction's creates are given.
struct Plan<'t> {
    op: &'t TxnOp,
    /// The written type (the source type for a link/unlink).
    type_name: &'t str,
    /// The literal fields, coerced (update/create); refs are added once known.
    fields: FieldMap,
    /// A link/unlink's resolved relation field.
    link_field: String,
    edge_fields: Option<FieldMap>,
    /// The op's guard predicate (none for a create or an unguarded write).
    predicates: Vec<&'t Predicate>,
    /// The write rule this op is gated as, when rules are on (`None` for a create,
    /// which is gated before commit on its fields alone).
    rule_op: Option<Op>,
}

impl Plan<'_> {
    /// Whether the engine call takes a guard. An unlink always does: the engine's
    /// unguarded unlink is a no-op on a missing source, and a guard (which a missing
    /// object never passes) makes it fail as every other operation on a missing object
    /// does, whether or not a rules program adds its own guard.
    fn guarded(&self) -> bool {
        self.rule_op.is_some()
            || !self.predicates.is_empty()
            || matches!(self.op, TxnOp::Unlink { .. })
    }
}

/// Run `txn` and commit it. See the module docs.
pub fn execute_transaction(ctx: &ExecContext<'_>, txn: &Transaction) -> QueryResult<TxnOutput> {
    if txn.ops.len() > MAX_TXN_OPS {
        return Err(QueryError::ResourceLimitExceeded(format!(
            "transaction has {} operations (max {MAX_TXN_OPS})",
            txn.ops.len()
        )));
    }
    let names = resolve_names(&txn.ops)?;
    ctx.governor.charge(txn.ops.len() as u64)?;
    let plans = txn
        .ops
        .iter()
        .map(|op| plan(ctx, op))
        .collect::<QueryResult<Vec<_>>>()?;

    // The guards borrow these, so they are made, at their final length, before the
    // transaction: each op's complete field map (its refs resolved) and its rules gate are
    // filled in as the op is recorded, once the ids of the earlier creates are known.
    let requests: Vec<OnceCell<FieldMap>> = plans.iter().map(|_| OnceCell::new()).collect();
    let gates: Vec<OnceCell<WriteGate<'_>>> = plans.iter().map(|_| OnceCell::new()).collect();
    let guards: Vec<BoxedGuard<'_>> = plans
        .iter()
        .zip(&gates)
        .map(|(plan, gate)| {
            let predicates = &plan.predicates;
            Box::new(move |view: &GuardView<'_>| {
                let gate = gate.get();
                if let Some(g) = gate {
                    g.begin_attempt();
                }
                // As for a single guarded write: a row the predicates no longer select is
                // refused without asking the rule.
                predicates.iter().all(|p| evaluate_predicate(p, view.fields()))
                    && gate.is_none_or(|g| g.allows(view))
            }) as BoxedGuard<'_>
        })
        .collect();

    let mut tx = ctx.db.write_txn();
    tx.set_origin(ctx.origin);
    // The id each op writes (its source, for a link), for errors and for the creates' names.
    let mut ids: Vec<u64> = Vec::with_capacity(plans.len());
    let id_of = |r: &IdRef, ids: &[u64]| match r {
        IdRef::Id(id) => *id,
        // `resolve_names` checked the name is bound by an earlier op, which recorded its id.
        IdRef::Ref(name) => ids[names[name.as_str()]],
    };
    for (i, plan) in plans.iter().enumerate() {
        let guard = plan.guarded().then(|| &*guards[i]);
        let id = match plan.op {
            TxnOp::Create { fields, .. } => {
                let full = with_refs(plan.fields.clone(), fields, &ids, &names);
                crate::authz::gate_create(ctx, plan.type_name, &full)?;
                tx.create(plan.type_name, full)
            }
            TxnOp::Update { id, fields, .. } => {
                let id = id_of(id, &ids);
                let full = with_refs(plan.fields.clone(), fields, &ids, &names);
                let request = requests[i].get_or_init(|| full.clone());
                set_gate(ctx, &gates[i], plan.rule_op, Some(request));
                match guard {
                    Some(g) => tx.update_if(plan.type_name, id, full, g),
                    None => tx.update(plan.type_name, id, full),
                };
                id
            }
            TxnOp::Delete { id, .. } => {
                let id = id_of(id, &ids);
                set_gate(ctx, &gates[i], plan.rule_op, None);
                match guard {
                    Some(g) => tx.delete_if(plan.type_name, id, g),
                    None => tx.delete(plan.type_name, id),
                };
                id
            }
            TxnOp::Link { source, target, .. } => {
                let (source, target) = (id_of(source, &ids), id_of(target, &ids));
                set_gate(ctx, &gates[i], plan.rule_op, None);
                let edge = (plan.type_name, source, plan.link_field.as_str(), target);
                match guard {
                    Some(g) => tx.link_if(edge, plan.edge_fields.clone(), g),
                    None => tx.link(edge.0, edge.1, edge.2, edge.3, plan.edge_fields.clone()),
                };
                source
            }
            TxnOp::Unlink { source, target, .. } => {
                let (source, target) = (id_of(source, &ids), id_of(target, &ids));
                set_gate(ctx, &gates[i], plan.rule_op, None);
                let edge = (plan.type_name, source, plan.link_field.as_str(), target);
                match guard {
                    Some(g) => tx.unlink_if(edge, g),
                    None => tx.unlink(edge.0, edge.1, edge.2, edge.3),
                };
                source
            }
        };
        ids.push(id);
    }

    let commit = match tx.commit() {
        Ok(commit) => commit,
        Err(EngineError::TransactionGuardRejected { op }) => {
            return Err(guard_rejection(&plans[op], gates[op].get(), ids[op], op));
        }
        Err(e) => return Err(e.into()),
    };
    let results = commit
        .results
        .into_iter()
        .map(|r| match r {
            TxnOpResult::Created(obj) => TxnOpOutput::Created {
                type_name: obj.type_name.clone(),
                id: obj.id,
                object: readable(ctx, obj),
            },
            TxnOpResult::Updated(obj) => TxnOpOutput::Updated {
                type_name: obj.type_name.clone(),
                id: obj.id,
                object: readable(ctx, obj),
            },
            TxnOpResult::Deleted => TxnOpOutput::Deleted,
            TxnOpResult::Linked => TxnOpOutput::Linked,
            TxnOpResult::Unlinked { existed } => TxnOpOutput::Unlinked { existed },
        })
        .collect();
    Ok(TxnOutput {
        version: commit.version,
        results,
    })
}

/// Prepare one op: coerce its literals, resolve its link field, validate its guard, and charge
/// its full-text work, as the single verb does before writing.
fn plan<'t>(ctx: &ExecContext<'_>, op: &'t TxnOp) -> QueryResult<Plan<'t>> {
    let db = ctx.db;
    let rules_on = ctx.rules.is_some();
    let empty = Plan {
        op,
        type_name: "",
        fields: FieldMap::new(),
        link_field: String::new(),
        edge_fields: None,
        predicates: Vec::new(),
        rule_op: None,
    };
    let plan = match op {
        TxnOp::Create { type_name, fields, .. } => {
            let fields = literal_map_to_field_map(db, type_name, &literals(fields))?;
            if ctx.governor.scan_cap().is_some() {
                ctx.governor.charge(db.fulltext_index_words(type_name, &fields))?;
            }
            Plan { type_name, fields, ..empty }
        }
        TxnOp::Update { type_name, id, fields, guard } => {
            let fields = literal_map_to_field_map(db, type_name, &literals(fields))?;
            if ctx.governor.scan_cap().is_some() {
                ctx.governor.charge(db.fulltext_index_words(type_name, &fields))?;
                // The old value's postings, for an object that already exists.
                if let IdRef::Id(id) = id {
                    ctx.governor.charge(db.fulltext_stored_words(type_name, &[*id], Some(&fields))?)?;
                }
            }
            Plan {
                type_name,
                fields,
                predicates: guard_predicates(ctx, type_name, guard)?,
                rule_op: rules_on.then_some(Op::Update),
                ..empty
            }
        }
        TxnOp::Delete { type_name, id, guard } => {
            if ctx.governor.scan_cap().is_some()
                && let IdRef::Id(id) = id
            {
                ctx.governor.charge(db.fulltext_stored_words(type_name, &[*id], None)?)?;
            }
            Plan {
                type_name,
                predicates: guard_predicates(ctx, type_name, guard)?,
                rule_op: rules_on.then_some(Op::Delete),
                ..empty
            }
        }
        TxnOp::Link { source_type, field_name, target_type, edge_fields, guard, .. } => {
            let link_field =
                relation_field::link_field(db, source_type, target_type, field_name.as_deref())?;
            let edge_fields = if edge_fields.is_empty() {
                None
            } else {
                Some(edge_literal_map_to_field_map(db, source_type, &link_field, edge_fields)?)
            };
            Plan {
                type_name: source_type,
                link_field,
                edge_fields,
                predicates: guard_predicates(ctx, source_type, guard)?,
                // A link changes the source's relationships: gated as an `update` on it.
                rule_op: rules_on.then_some(Op::Update),
                ..empty
            }
        }
        TxnOp::Unlink { source_type, field_name, target_type, guard, .. } => Plan {
            type_name: source_type,
            link_field: relation_field::link_field(db, source_type, target_type, field_name.as_deref())?,
            predicates: guard_predicates(ctx, source_type, guard)?,
            rule_op: rules_on.then_some(Op::Update),
            ..empty
        },
    };
    Ok(plan)
}

/// A guard predicate, validated against the type as a `.filter()` is.
fn guard_predicates<'t>(
    ctx: &ExecContext<'_>,
    type_name: &str,
    guard: &'t Option<Predicate>,
) -> QueryResult<Vec<&'t Predicate>> {
    match guard {
        Some(p) => {
            validate_predicate_for_type(ctx.db, type_name, p)?;
            Ok(vec![p])
        }
        None => Ok(Vec::new()),
    }
}

/// The literal values of a transaction object body (refs are added later).
fn literals(fields: &HashMap<String, TxnValue>) -> HashMap<String, Literal> {
    fields
        .iter()
        .filter_map(|(name, v)| match v {
            TxnValue::Lit(lit) => Some((name.clone(), lit.clone())),
            TxnValue::Ref(_) => None,
        })
        .collect()
}

/// `fields` plus each `$name` value of `body`, as the id the named create was given.
fn with_refs(
    mut fields: FieldMap,
    body: &HashMap<String, TxnValue>,
    ids: &[u64],
    names: &HashMap<&str, usize>,
) -> FieldMap {
    for (field, v) in body {
        if let TxnValue::Ref(name) = v {
            fields.insert(field.clone(), Value::U64(ids[names[name.as_str()]]));
        }
    }
    fields
}

/// Fill an op's rules gate (rules on and not a create).
fn set_gate<'g>(
    ctx: &'g ExecContext<'g>,
    cell: &OnceCell<WriteGate<'g>>,
    rule_op: Option<Op>,
    request: Option<&'g FieldMap>,
) {
    if let Some(op) = rule_op
        && let Some(gate) = WriteGate::for_transaction(ctx, op, request)
    {
        let _ = cell.set(gate);
    }
}

/// The error for a transaction whose op `index` was refused by its guard: `PermissionDenied`
/// when its write rule refused it; `ObjectNotFound` when only the rule guarded it and the object
/// is gone (what the unguarded call reports); otherwise the engine's guard rejection, for a
/// `.filter(...)` that no longer holds.
fn guard_rejection(plan: &Plan<'_>, gate: Option<&WriteGate<'_>>, id: u64, index: usize) -> QueryError {
    if let Some(g) = gate
        && let Err(denied) = g.verdict(plan.type_name)
    {
        return denied;
    }
    if plan.predicates.is_empty() {
        return EngineError::ObjectNotFound {
            type_name: plan.type_name.into(),
            object_id: id,
        }
        .into();
    }
    EngineError::TransactionGuardRejected { op: index }.into()
}

/// `obj`, unless the read rule hides it from the principal. A rule that can't
/// be decided, because a read it makes fails, hides it too: the transaction is
/// committed by now, so it must not be reported as failed.
fn readable(ctx: &ExecContext<'_>, obj: Object) -> Option<Object> {
    if ctx.rules.is_none() {
        return Some(obj);
    }
    let mut one = vec![obj];
    crate::authz::filter_read(ctx, &mut one).ok()?;
    one.pop()
}

#[cfg(test)]
#[path = "txn_tests.rs"]
mod tests;
