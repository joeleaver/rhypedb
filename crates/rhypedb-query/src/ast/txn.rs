//! A multi-object write transaction: an ordered list of writes committed as
//! one (the engine's `WriteTxn`).
//!
//! It is reached three ways, which all build this same tree: the query
//! language's `transaction { ... }` block, the binary protocol's
//! `Transaction` frame, and `POST /query` with a `"transaction"` body. See
//! `docs/src/queries.md`, "Transactions".
//!
//! A remote caller cannot take ids from the engine's counter, so a create can
//! be named (`bind`) and a later operation can refer to the new object by that
//! name ([`IdRef::Ref`], [`TxnValue::Ref`]). Names are resolved before
//! anything runs: a name no create binds, a name bound twice, and a reference
//! to a create that comes LATER in the list are all refused.

use std::collections::HashMap;

use super::{Literal, Predicate};

/// The most operations one transaction may carry. The frame and body size
/// limits bound the bytes; this bounds the work and the memory the staged
/// writes hold until commit, whatever the encoding's size per operation.
pub const MAX_TXN_OPS: usize = 10_000;

/// A parsed statement: a query, or a transaction.
#[derive(Debug, Clone, PartialEq)]
pub enum Statement {
    Query(super::Query),
    Transaction(Transaction),
}

/// An ordered list of writes, committed as one.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Transaction {
    pub ops: Vec<TxnOp>,
}

/// An object id in a transaction: a literal id, or the object a create of the
/// same transaction makes, by the name it was bound to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IdRef {
    Id(u64),
    Ref(String),
}

/// A field value in a transaction: a literal, or the id of the object a
/// create of the same transaction makes (for a relation field).
#[derive(Debug, Clone, PartialEq)]
pub enum TxnValue {
    Lit(Literal),
    Ref(String),
}

/// One write of a [`Transaction`]. `guard`, when present, is a predicate on
/// the written object (the source, for a link) that must hold on its current
/// version, at the transaction's snapshot plus the earlier operations; if it
/// does not, the whole transaction aborts and nothing is applied.
#[derive(Debug, Clone, PartialEq)]
pub enum TxnOp {
    /// Create an object; `bind` names it for later operations.
    Create {
        bind: Option<String>,
        type_name: String,
        fields: HashMap<String, TxnValue>,
    },
    Update {
        type_name: String,
        id: IdRef,
        fields: HashMap<String, TxnValue>,
        guard: Option<Predicate>,
    },
    Delete {
        type_name: String,
        id: IdRef,
        guard: Option<Predicate>,
    },
    Link {
        source_type: String,
        source: IdRef,
        /// The source's relation field; `None` = the one relation field from
        /// the source type to `target_type`, as for `.link()`.
        field_name: Option<String>,
        target_type: String,
        target: IdRef,
        edge_fields: HashMap<String, Literal>,
        guard: Option<Predicate>,
    },
    Unlink {
        source_type: String,
        source: IdRef,
        field_name: Option<String>,
        target_type: String,
        target: IdRef,
        guard: Option<Predicate>,
    },
}

impl TxnOp {
    /// The name this operation binds, if it is a named create.
    pub fn binds(&self) -> Option<&str> {
        match self {
            TxnOp::Create { bind, .. } => bind.as_deref(),
            _ => None,
        }
    }

    /// Every name this operation refers to, in no particular order.
    pub fn refs(&self) -> Vec<&str> {
        fn field_refs(fields: &HashMap<String, TxnValue>) -> impl Iterator<Item = &str> {
            fields.values().filter_map(|v| match v {
                TxnValue::Ref(name) => Some(name.as_str()),
                TxnValue::Lit(_) => None,
            })
        }
        fn id_ref(id: &IdRef) -> Option<&str> {
            match id {
                IdRef::Ref(name) => Some(name.as_str()),
                IdRef::Id(_) => None,
            }
        }
        match self {
            TxnOp::Create { fields, .. } => field_refs(fields).collect(),
            TxnOp::Update { id, fields, .. } => id_ref(id).into_iter().chain(field_refs(fields)).collect(),
            TxnOp::Delete { id, .. } => id_ref(id).into_iter().collect(),
            TxnOp::Link { source, target, .. } | TxnOp::Unlink { source, target, .. } => {
                id_ref(source).into_iter().chain(id_ref(target)).collect()
            }
        }
    }
}
