//! Write transactions: [`Transaction`], [`Client::transaction`] and
//! `AsyncClient::transaction`.
//!
//! A transaction is an ordered list of writes that the server commits as one:
//! all of them or none, at one commit version, with one change event per
//! changed object. A create's id is not known until the server runs it, so
//! [`Transaction::create`] gives a [`Placeholder`] that later operations use
//! wherever an id goes, and that finds the new id in the result:
//!
//! ```no_run
//! use rhypedb_client::{Client, Transaction};
//! use serde_json::json;
//! let client = Client::connect("127.0.0.1:4201")?;
//! let mut tx = Transaction::new();
//! let message = tx.create("Message", json!({ "subject": "hi" }))?.placeholder();
//! tx.create("MessageContent", json!({ "body": "..." }))?.set_ref("message", &message);
//! tx.link("Message", &message, "Label", 7);
//! tx.update("Thread", 9, json!({ "open": true }))?.only_if(".rev == 3");
//! let done = client.transaction(&tx)?;
//! let id = done.created_id(&message).expect("the message was created");
//! # Ok::<(), rhypedb_client::Error>(())
//! ```
//!
//! If any operation fails (a unique field already taken, an object missing, a
//! guard that does not hold, a security rule that denies it), nothing is
//! applied and the call returns the server's error.
//!
//! A `transaction { ... }` block sent as query text runs the same way and
//! comes back from [`Client::query`] as [`QueryResult::Transaction`](crate::QueryResult::Transaction).
//!
//! The request is the `Transaction` frame (`0x0C`); a server that predates it
//! answers with [`Error::TransactionsUnsupported`].

use rhypedb_wire::object::Object;
use rhypedb_wire::protocol::{self, TxnId, TxnOp, TxnOpResult};
use serde::Serialize;

use crate::{server_error, Client, Error, Result};

/// The id a create of the same [`Transaction`] will give its object, for
/// later operations to refer to, and to look the id up in the
/// [`TransactionResult`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Placeholder {
    /// The [`Transaction`] it belongs to.
    tx: u64,
    /// The create's position in the transaction.
    op: usize,
    name: String,
}

/// An object id in a transaction operation: a literal id or a [`Placeholder`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TxnTarget(TxnId);

impl From<u64> for TxnTarget {
    fn from(id: u64) -> Self {
        TxnTarget(TxnId::Id(id))
    }
}

impl From<&Placeholder> for TxnTarget {
    fn from(p: &Placeholder) -> Self {
        TxnTarget(TxnId::Ref(p.name.clone()))
    }
}

/// An ordered list of writes, committed atomically by
/// [`Client::transaction`]. See the [module docs](self).
///
/// A [`Placeholder`] belongs to the transaction that made it: used in another
/// one, it names no create there, and the server refuses that transaction.
#[derive(Debug, Clone)]
pub struct Transaction {
    ops: Vec<TxnOp>,
    /// Unique per transaction in this process: part of every placeholder's name.
    tag: u64,
}

impl Default for Transaction {
    fn default() -> Self {
        static NEXT_TAG: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        Self {
            ops: Vec::new(),
            tag: NEXT_TAG.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
        }
    }
}

/// The fields of an operation: any value that serializes to a JSON object.
fn object_fields(
    what: &str,
    fields: impl Serialize,
) -> Result<serde_json::Map<String, serde_json::Value>> {
    match serde_json::to_value(fields) {
        Ok(serde_json::Value::Object(map)) => Ok(map),
        Ok(other) => Err(Error::InvalidTransaction(format!(
            "{what} must serialize to a JSON object, not {other}"
        ))),
        Err(e) => Err(Error::InvalidTransaction(format!("{what}: {e}"))),
    }
}

impl Transaction {
    /// An empty transaction.
    pub fn new() -> Self {
        Self::default()
    }

    /// The number of operations recorded.
    pub fn len(&self) -> usize {
        self.ops.len()
    }

    /// Whether no operation is recorded.
    pub fn is_empty(&self) -> bool {
        self.ops.is_empty()
    }

    /// Create an object of `type_name` with `fields` (anything that serializes
    /// to a JSON object). Values are coerced to the declared field types as
    /// query-language literals are.
    pub fn create(&mut self, type_name: &str, fields: impl Serialize) -> Result<Create<'_>> {
        let fields = object_fields("create fields", fields)?;
        let op = self.ops.len();
        self.ops.push(TxnOp::Create {
            type_name: type_name.into(),
            fields,
            refs: Default::default(),
            bind: None,
        });
        Ok(Create { tx: self, op })
    }

    /// Update the object `id` of `type_name` with `fields`.
    pub fn update(
        &mut self,
        type_name: &str,
        id: impl Into<TxnTarget>,
        fields: impl Serialize,
    ) -> Result<Update<'_>> {
        let fields = object_fields("update fields", fields)?;
        self.ops.push(TxnOp::Update {
            type_name: type_name.into(),
            id: id.into().0,
            fields,
            refs: Default::default(),
            guard: None,
        });
        Ok(Update(self.ops.last_mut().expect("just pushed")))
    }

    /// Delete the object `id` of `type_name` (cascading as its schema says).
    pub fn delete(&mut self, type_name: &str, id: impl Into<TxnTarget>) -> Guard<'_> {
        self.ops.push(TxnOp::Delete {
            type_name: type_name.into(),
            id: id.into().0,
            guard: None,
        });
        Guard(self.ops.last_mut().expect("just pushed"))
    }

    /// Link `id` of `type_name` to `target` of `target_type`, through the one
    /// relation field between the two types ([`Link::field`] names it when
    /// there are several).
    pub fn link(
        &mut self,
        type_name: &str,
        id: impl Into<TxnTarget>,
        target_type: &str,
        target: impl Into<TxnTarget>,
    ) -> Link<'_> {
        self.ops.push(TxnOp::Link {
            type_name: type_name.into(),
            id: id.into().0,
            field: None,
            target_type: target_type.into(),
            target: target.into().0,
            edge_fields: Default::default(),
            guard: None,
        });
        Link(self.ops.last_mut().expect("just pushed"))
    }

    /// Remove the link from `id` of `type_name` to `target` of `target_type`;
    /// [`TxnOpResult::Unlinked`] says whether there was one.
    pub fn unlink(
        &mut self,
        type_name: &str,
        id: impl Into<TxnTarget>,
        target_type: &str,
        target: impl Into<TxnTarget>,
    ) -> Unlink<'_> {
        self.ops.push(TxnOp::Unlink {
            type_name: type_name.into(),
            id: id.into().0,
            field: None,
            target_type: target_type.into(),
            target: target.into().0,
            guard: None,
        });
        Unlink(self.ops.last_mut().expect("just pushed"))
    }

    /// The wire form of the operations.
    pub fn ops(&self) -> &[TxnOp] {
        &self.ops
    }
}

/// Set a guard on an operation: the transaction aborts unless `predicate`
/// holds on the object (`.rev == 3`; several calls are ANDed).
fn add_guard(guard: &mut Option<String>, predicate: &str) {
    *guard = Some(match guard.take() {
        None => predicate.to_string(),
        Some(prev) => format!("({prev}) && ({predicate})"),
    });
}

/// Set `field` to the id `p` stands for.
fn add_ref(refs: &mut std::collections::BTreeMap<String, String>, field: &str, p: &Placeholder) {
    refs.insert(field.to_string(), p.name.clone());
}

/// A recorded create: set fields to earlier creates' ids, and get its
/// [`Placeholder`].
pub struct Create<'t> {
    tx: &'t mut Transaction,
    op: usize,
}

impl Create<'_> {
    /// Set `field` (a link-id field such as `message`) to the id of the object
    /// an earlier create of this transaction makes.
    pub fn set_ref(self, field: &str, p: &Placeholder) -> Self {
        if let TxnOp::Create { refs, .. } = &mut self.tx.ops[self.op] {
            add_ref(refs, field, p);
        }
        self
    }

    /// The placeholder for the object this create makes.
    pub fn placeholder(self) -> Placeholder {
        let name = format!("t{}p{}", self.tx.tag, self.op);
        if let TxnOp::Create { bind, .. } = &mut self.tx.ops[self.op] {
            *bind = Some(name.clone());
        }
        Placeholder {
            tx: self.tx.tag,
            op: self.op,
            name,
        }
    }
}

/// A recorded update.
pub struct Update<'t>(&'t mut TxnOp);

impl Update<'_> {
    /// Set `field` to the id of the object an earlier create makes.
    pub fn set_ref(self, field: &str, p: &Placeholder) -> Self {
        if let TxnOp::Update { refs, .. } = self.0 {
            add_ref(refs, field, p);
        }
        self
    }

    /// Abort the transaction unless `predicate` holds on the object.
    pub fn only_if(self, predicate: &str) -> Self {
        if let TxnOp::Update { guard, .. } = self.0 {
            add_guard(guard, predicate);
        }
        self
    }
}

/// A recorded delete.
pub struct Guard<'t>(&'t mut TxnOp);

impl Guard<'_> {
    /// Abort the transaction unless `predicate` holds on the object.
    pub fn only_if(self, predicate: &str) -> Self {
        if let TxnOp::Delete { guard, .. } = self.0 {
            add_guard(guard, predicate);
        }
        self
    }
}

/// A recorded link.
pub struct Link<'t>(&'t mut TxnOp);

impl Link<'_> {
    /// The source's relation field to link through.
    pub fn field(self, name: &str) -> Self {
        if let TxnOp::Link { field, .. } = self.0 {
            *field = Some(name.to_string());
        }
        self
    }

    /// The edge's own fields (anything that serializes to a JSON object).
    pub fn edge_fields(self, fields: impl Serialize) -> Result<Self> {
        let map = object_fields("edge fields", fields)?;
        if let TxnOp::Link { edge_fields, .. } = self.0 {
            *edge_fields = map;
        }
        Ok(self)
    }

    /// Abort the transaction unless `predicate` holds on the source.
    pub fn only_if(self, predicate: &str) -> Self {
        if let TxnOp::Link { guard, .. } = self.0 {
            add_guard(guard, predicate);
        }
        self
    }
}

/// A recorded unlink.
pub struct Unlink<'t>(&'t mut TxnOp);

impl Unlink<'_> {
    /// The source's relation field to unlink through.
    pub fn field(self, name: &str) -> Self {
        if let TxnOp::Unlink { field, .. } = self.0 {
            *field = Some(name.to_string());
        }
        self
    }

    /// Abort the transaction unless `predicate` holds on the source.
    pub fn only_if(self, predicate: &str) -> Self {
        if let TxnOp::Unlink { guard, .. } = self.0 {
            add_guard(guard, predicate);
        }
        self
    }
}

/// A committed transaction.
#[derive(Debug, Clone)]
pub struct TransactionResult {
    /// The commit version, which every change event of the transaction
    /// carries (see [`Client::head_version`]).
    pub version: u64,
    /// One result per operation, in order.
    pub results: Vec<TxnOpResult>,
    /// The tag of the [`Transaction`] it answers; `None` for a query-text block.
    tx: Option<u64>,
}

impl TransactionResult {
    /// The result of the create behind `p`, if `p` belongs to this transaction.
    fn result_of(&self, p: &Placeholder) -> Option<&TxnOpResult> {
        if self.tx != Some(p.tx) {
            return None;
        }
        self.results.get(p.op)
    }

    /// The id the create behind `p` gave its object (`None` for a placeholder
    /// of another transaction).
    pub fn created_id(&self, p: &Placeholder) -> Option<u64> {
        match self.result_of(p)? {
            TxnOpResult::Created { id, .. } => Some(*id),
            _ => None,
        }
    }

    /// The object the create behind `p` made, unless the read rules hide it.
    pub fn created(&self, p: &Placeholder) -> Option<&Object> {
        match self.result_of(p)? {
            TxnOpResult::Created { object, .. } => object.as_ref(),
            _ => None,
        }
    }

    /// The objects the creates and updates return, in operation order.
    pub fn into_objects(self) -> Vec<Object> {
        self.results
            .into_iter()
            .filter_map(|r| match r {
                TxnOpResult::Created { object, .. } | TxnOpResult::Updated { object, .. } => object,
                _ => None,
            })
            .collect()
    }
}

/// Decode a `Transaction` reply payload.
pub(crate) fn decode_result(payload: &[u8], tx: Option<u64>) -> Result<TransactionResult> {
    let r = protocol::decode_transaction_result(payload).map_err(Error::Io)?;
    Ok(TransactionResult {
        version: r.version,
        results: r.results,
        tx,
    })
}

/// Encode a transaction request, refusing one past the frame cap before any I/O.
fn encode_request(tx: &Transaction, origin: Option<u64>) -> Result<Vec<u8>> {
    let payload = protocol::encode_transaction_request(&tx.ops, origin);
    if payload.len() > protocol::MAX_FRAME_PAYLOAD {
        return Err(Error::TransactionTooLarge {
            ops: tx.ops.len(),
            bytes: payload.len(),
        });
    }
    Ok(payload)
}

/// Turn the reply to a `Transaction` request into its result.
fn result_from_reply(frame: &protocol::Frame, tx: &Transaction) -> Result<TransactionResult> {
    match frame.kind {
        protocol::RESP_TRANSACTION => decode_result(&frame.payload, Some(tx.tag)),
        protocol::RESP_ERROR => match server_error(&frame.payload) {
            Error::Server(msg) if protocol::is_legacy_transaction_rejection(&msg) => {
                Err(Error::TransactionsUnsupported)
            }
            other => Err(other),
        },
        other => Err(Error::UnexpectedResponse(other)),
    }
}

impl Client {
    /// Commit `tx` atomically: every operation or none. See [`Transaction`].
    pub fn transaction(&self, tx: &Transaction) -> Result<TransactionResult> {
        self.transaction_with_origin(tx, None)
    }

    /// [`transaction`](Self::transaction), stamping `origin` on every change
    /// event it produces (see [`query_with_origin`](Self::query_with_origin)).
    pub fn transaction_with_origin(
        &self,
        tx: &Transaction,
        origin: Option<u64>,
    ) -> Result<TransactionResult> {
        let payload = encode_request(tx, origin)?;
        result_from_reply(&self.round_trip(protocol::REQ_TRANSACTION, &payload)?, tx)
    }
}

#[cfg(feature = "async")]
impl crate::AsyncClient {
    /// Commit `tx` atomically. See [`Client::transaction`].
    pub async fn transaction(&self, tx: &Transaction) -> Result<TransactionResult> {
        self.transaction_with_origin(tx, None).await
    }

    /// Commit `tx` with a write origin. See [`Client::transaction_with_origin`].
    pub async fn transaction_with_origin(
        &self,
        tx: &Transaction,
        origin: Option<u64>,
    ) -> Result<TransactionResult> {
        let payload = encode_request(tx, origin)?;
        result_from_reply(&self.round_trip(protocol::REQ_TRANSACTION, &payload).await?, tx)
    }
}

#[cfg(test)]
#[path = "txn_tests.rs"]
mod tests;
