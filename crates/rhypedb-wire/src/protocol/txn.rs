//! The write-transaction frames: `Transaction` (`0x0C`) and its reply
//! `Transaction` (`0x8D`).
//!
//! A transaction is an ordered list of writes (create, update, delete, link,
//! unlink) that the server commits as one: all of them or none, at one commit
//! version, with one change event per changed object. A create can be named
//! (`"as"`), and a later operation can refer to the object it makes with
//! `{"ref": name}` in an id position or through `"refs"` for a field value:
//! a remote client cannot know the new id in advance.
//!
//! ```text
//! Transaction request (0x0C)  [flags: u8][origin: u64 BE, if flags & 1][ops: UTF-8 JSON array]
//! Transaction reply   (0x8D)  [version: u64 BE][count: u32 BE] then per operation:
//!     0x01 Created   [id: u64 BE][has_object: u8][object, if has_object]
//!     0x02 Updated   [id: u64 BE][has_object: u8][object, if has_object]
//!     0x03 Deleted
//!     0x04 Linked
//!     0x05 Unlinked  [existed: u8]
//! ```
//!
//! The ops array is the JSON form [`TxnOp`] defines, the same one `POST /query`
//! takes as `{"transaction": [...]}`. Field values are JSON (strings,
//! numbers, booleans, null; arrays and objects for `Json` fields), coerced to
//! the declared field types as query-language literals are. An id is a JSON
//! number, a decimal string (for ids past 2^53 from JavaScript) or
//! `{"ref": name}`. `"where"` is a guard written in the query language's
//! predicate syntax (`".rev == 3"`): if it does not hold on the object, the
//! whole transaction aborts.
//!
//! `has_object` is 0 when the security rules do not let the caller read the
//! object; the id is still given. `version` is the commit version every change
//! event of the transaction carries.
//!
//! Compatibility: a new request kind, so old clients and frames are untouched.
//! A server that predates it answers with its unknown-request-type `Error`
//! ([`is_legacy_transaction_rejection`]). The flags byte's other bits are
//! reserved and must be zero, so a later revision can add options that an
//! older server refuses instead of ignoring. A query-language
//! `transaction { ... }` block sent as a `Query` gets the same reply kind,
//! which a client that predates it reports as an unexpected response.
//! Like a query, it is refused on a subscription connection.

use std::collections::BTreeMap;
use std::io;

use serde::de::Error as _;
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use super::objects::{decode_object, encode_object};
use crate::object::Object;

/// Run a write transaction; replies `Transaction` (or `Error`).
pub const REQ_TRANSACTION: u8 = 0x0C;
/// Reply to a transaction (the frame or a query-language block).
pub const RESP_TRANSACTION: u8 = 0x8D;

/// Request flag: an origin follows the flags byte.
const FLAG_ORIGIN: u8 = 0x01;

const TAG_CREATED: u8 = 0x01;
const TAG_UPDATED: u8 = 0x02;
const TAG_DELETED: u8 = 0x03;
const TAG_LINKED: u8 = 0x04;
const TAG_UNLINKED: u8 = 0x05;

/// An object id in a transaction operation: a literal id, or the object an
/// earlier create of the same transaction makes, by its `"as"` name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TxnId {
    Id(u64),
    Ref(String),
}

impl From<u64> for TxnId {
    fn from(id: u64) -> Self {
        TxnId::Id(id)
    }
}

impl Serialize for TxnId {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        struct Ref<'a> {
            r#ref: &'a str,
        }
        match self {
            TxnId::Id(id) => s.serialize_u64(*id),
            TxnId::Ref(name) => Ref { r#ref: name }.serialize(s),
        }
    }
}

impl<'de> Deserialize<'de> for TxnId {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Ref {
            r#ref: String,
        }
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Raw {
            Id(u64),
            Decimal(String),
            Ref(Ref),
        }
        match Raw::deserialize(d).map_err(|_| {
            D::Error::custom("an id is a number, a decimal string or {\"ref\": name}")
        })? {
            Raw::Id(id) => Ok(TxnId::Id(id)),
            Raw::Decimal(text) => text
                .parse()
                .map(TxnId::Id)
                .map_err(|_| D::Error::custom(format!("{text:?} is not a decimal object id"))),
            Raw::Ref(r) => Ok(TxnId::Ref(r.r#ref)),
        }
    }
}

/// One operation, in the JSON form of the `Transaction` frame and of
/// `POST /query`'s `"transaction"` body. `fields` holds literal values;
/// `refs` maps a field to the name of an earlier create, whose id it takes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum TxnOp {
    Create {
        #[serde(rename = "type")]
        type_name: String,
        #[serde(default, skip_serializing_if = "serde_json::Map::is_empty")]
        fields: serde_json::Map<String, serde_json::Value>,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        refs: BTreeMap<String, String>,
        /// The name later operations refer to the new object by.
        #[serde(rename = "as", default, skip_serializing_if = "Option::is_none")]
        bind: Option<String>,
    },
    Update {
        #[serde(rename = "type")]
        type_name: String,
        id: TxnId,
        #[serde(default, skip_serializing_if = "serde_json::Map::is_empty")]
        fields: serde_json::Map<String, serde_json::Value>,
        #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
        refs: BTreeMap<String, String>,
        #[serde(rename = "where", default, skip_serializing_if = "Option::is_none")]
        guard: Option<String>,
    },
    Delete {
        #[serde(rename = "type")]
        type_name: String,
        id: TxnId,
        #[serde(rename = "where", default, skip_serializing_if = "Option::is_none")]
        guard: Option<String>,
    },
    Link {
        /// The source's type.
        #[serde(rename = "type")]
        type_name: String,
        /// The source.
        id: TxnId,
        /// The source's relation field; omitted = the one relation field
        /// from the source type to `target_type`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        field: Option<String>,
        target_type: String,
        target: TxnId,
        #[serde(default, skip_serializing_if = "serde_json::Map::is_empty")]
        edge_fields: serde_json::Map<String, serde_json::Value>,
        #[serde(rename = "where", default, skip_serializing_if = "Option::is_none")]
        guard: Option<String>,
    },
    Unlink {
        #[serde(rename = "type")]
        type_name: String,
        id: TxnId,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        field: Option<String>,
        target_type: String,
        target: TxnId,
        #[serde(rename = "where", default, skip_serializing_if = "Option::is_none")]
        guard: Option<String>,
    },
}

/// What one operation of a committed transaction did.
#[derive(Debug, Clone)]
pub enum TxnOpResult {
    /// The new object's id, and the object unless the read rules hide it.
    Created { id: u64, object: Option<Object> },
    /// The object as the update left it, unless the read rules hide it.
    Updated { id: u64, object: Option<Object> },
    Deleted,
    Linked,
    /// `existed`: whether there was an edge to remove.
    Unlinked { existed: bool },
}

/// A committed transaction: its commit version and one result per operation.
#[derive(Debug, Clone)]
pub struct TxnResult {
    pub version: u64,
    pub results: Vec<TxnOpResult>,
}

fn invalid(msg: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.into())
}

/// Encode a `Transaction` request payload.
pub fn encode_transaction_request(ops: &[TxnOp], origin: Option<u64>) -> Vec<u8> {
    let json = serde_json::to_vec(ops).expect("transaction ops serialize to JSON");
    let mut out = Vec::with_capacity(9 + json.len());
    match origin {
        Some(origin) => {
            out.push(FLAG_ORIGIN);
            out.extend_from_slice(&origin.to_be_bytes());
        }
        None => out.push(0),
    }
    out.extend_from_slice(&json);
    out
}

/// Decode a `Transaction` request payload into its ops and origin.
pub fn decode_transaction_request(payload: &[u8]) -> io::Result<(Vec<TxnOp>, Option<u64>)> {
    let (&flags, mut rest) = payload
        .split_first()
        .ok_or_else(|| invalid("transaction request is empty"))?;
    if flags & !FLAG_ORIGIN != 0 {
        return Err(invalid(format!("unsupported transaction flags 0x{flags:02x}")));
    }
    let origin = if flags & FLAG_ORIGIN != 0 {
        let (bytes, tail) = rest
            .split_first_chunk::<8>()
            .ok_or_else(|| invalid("transaction origin truncated"))?;
        rest = tail;
        Some(u64::from_be_bytes(*bytes))
    } else {
        None
    };
    let ops = serde_json::from_slice(rest).map_err(|e| invalid(format!("transaction ops: {e}")))?;
    Ok((ops, origin))
}

/// Encode a `Transaction` reply payload into `out`.
pub fn encode_transaction_result_into(result: &TxnResult, out: &mut Vec<u8>) {
    out.extend_from_slice(&result.version.to_be_bytes());
    out.extend_from_slice(&(result.results.len() as u32).to_be_bytes());
    for r in &result.results {
        match r {
            TxnOpResult::Created { id, object } | TxnOpResult::Updated { id, object } => {
                let tag = if matches!(r, TxnOpResult::Created { .. }) {
                    TAG_CREATED
                } else {
                    TAG_UPDATED
                };
                out.push(tag);
                out.extend_from_slice(&id.to_be_bytes());
                match object {
                    Some(obj) => {
                        out.push(1);
                        encode_object(obj, out);
                    }
                    None => out.push(0),
                }
            }
            TxnOpResult::Deleted => out.push(TAG_DELETED),
            TxnOpResult::Linked => out.push(TAG_LINKED),
            TxnOpResult::Unlinked { existed } => {
                out.push(TAG_UNLINKED);
                out.push(u8::from(*existed));
            }
        }
    }
}

/// Decode a `Transaction` reply payload. Strict: a truncated payload, an
/// unknown tag, a flag byte other than 0/1, and trailing bytes are errors.
pub fn decode_transaction_result(data: &[u8]) -> io::Result<TxnResult> {
    let mut pos = 0usize;
    let take = |pos: &mut usize, n: usize| -> io::Result<&[u8]> {
        let end = pos.checked_add(n).filter(|&e| e <= data.len());
        let end = end.ok_or_else(|| invalid("transaction result truncated"))?;
        let bytes = &data[*pos..end];
        *pos = end;
        Ok(bytes)
    };
    let flag = |b: u8| match b {
        0 => Ok(false),
        1 => Ok(true),
        other => Err(invalid(format!("transaction result: bad flag byte {other}"))),
    };
    let version = u64::from_be_bytes(take(&mut pos, 8)?.try_into().unwrap());
    let count = u32::from_be_bytes(take(&mut pos, 4)?.try_into().unwrap()) as usize;
    // Every result is at least one byte: bound the allocation by the payload.
    let mut results = Vec::with_capacity(count.min(data.len()));
    for _ in 0..count {
        let tag = take(&mut pos, 1)?[0];
        let r = match tag {
            TAG_CREATED | TAG_UPDATED => {
                let id = u64::from_be_bytes(take(&mut pos, 8)?.try_into().unwrap());
                let object = if flag(take(&mut pos, 1)?[0])? {
                    let (obj, end) = decode_object(data, pos)?;
                    pos = end;
                    Some(obj)
                } else {
                    None
                };
                if tag == TAG_CREATED {
                    TxnOpResult::Created { id, object }
                } else {
                    TxnOpResult::Updated { id, object }
                }
            }
            TAG_DELETED => TxnOpResult::Deleted,
            TAG_LINKED => TxnOpResult::Linked,
            TAG_UNLINKED => TxnOpResult::Unlinked {
                existed: flag(take(&mut pos, 1)?[0])?,
            },
            other => return Err(invalid(format!("transaction result: unknown tag 0x{other:02x}"))),
        };
        results.push(r);
    }
    if pos != data.len() {
        return Err(invalid("transaction result has trailing bytes"));
    }
    Ok(TxnResult { version, results })
}

/// Whether an `Error` reply to a `Transaction` request is an old server's
/// "unknown request type" (it predates transactions), not a failed transaction.
pub fn is_legacy_transaction_rejection(message: &str) -> bool {
    message.contains("unknown request type") && message.contains("0x0c")
}

#[cfg(test)]
#[path = "txn_tests.rs"]
mod tests;
