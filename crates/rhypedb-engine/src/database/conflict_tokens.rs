//! Conflict tokens: names for stored state that no single stored key covers,
//! so that a decision taken on that state joins the commit's conflict check.
//!
//! Storage is snapshot isolation: a commit fails with `WriteConflict` only
//! when a transaction committed after its snapshot wrote one of its keys, or
//! one it [read-guarded](Transaction::record_read_guard). Two kinds of state
//! escape that check on their own, and each gets a token here (see
//! [`Transaction::record_conflict_token`]: a token is claimed into the
//! committed write set like a written key, but never applied or stored):
//!
//! * **An object's edge set** of one relation, in one direction. Adding an
//!   edge writes a key nobody could have read before (a phantom), so a
//!   transaction that decided on the whole set guards the set's token, and
//!   every link, unlink and linking create claims it ([`claim_edge_sets`]).
//!   A delete's own edge removals don't claim it: a removed edge is one the
//!   reader could have seen, and a reader pins each edge key it saw, which
//!   the delete tombstones. A guard reading a relation through its
//!   `GuardView` guards it, and so does a delete for every edge set of every
//!   object it deletes (recorded through its `TombstoneArena`): the `@on_delete`
//!   policy it applies, and the edges it tombstones, rest on that set being
//!   complete. A link committed after the delete's snapshot then fails the
//!   delete, whose retry sees the new edge (GH #120).
//! * **An object's existence.** A link (or an inline-relation create) checks
//!   that both ends exist and writes neither end's `o:` key. Guarding the
//!   `o:` key would also make it conflict with every update of either end,
//!   which a link does not depend on, so a delete claims the removal token
//!   of every object it deletes (again through its arena) and an edge write guards the
//!   token of each end ([`guard_object_exists`]). A delete committed after
//!   the link's snapshot then fails the link, whose retry finds the object
//!   gone (GH #120).
//!
//! Each half of a link-versus-delete race needs its own token: whichever of
//! the two commits second fails, in either commit order.

use bytes::Bytes;
use rhypedb_storage::mvcc::Transaction;

/// Leading bytes of an edge-set token. Tokens are never stored, so they only
/// have to be distinct from stored keys (whose first byte is a `KeyPrefix`
/// letter) and from each other.
const EDGE_SET_TOKEN_TAG: [u8; 2] = [0x00, b'E'];
/// Leading bytes of an object-removal token.
const OBJECT_REMOVAL_TOKEN_TAG: [u8; 2] = [0x00, b'X'];

/// Which of an object's edge sets of one relation a token names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum EdgeSet {
    /// The edges stored under the object as SOURCE (`e:<source>:<rel>:*`,
    /// read by a forward relation field).
    Outbound,
    /// The edges stored under the object as TARGET (`r:<target>:<rel>:*`,
    /// read by an `@inverse` field and by a delete's `@on_delete` walk).
    Inbound,
}

/// Append the conflict token for one object's set of edges of relation
/// `rel_id`, in one direction, to `buf`; returns its byte range there.
pub(super) fn edge_set_token_into(
    buf: &mut Vec<u8>,
    set: EdgeSet,
    object_id: u64,
    rel_id: u64,
) -> (u32, u32) {
    let direction = match set {
        EdgeSet::Outbound => b'f',
        EdgeSet::Inbound => b'r',
    };
    let start = buf.len() as u32;
    buf.extend_from_slice(&EDGE_SET_TOKEN_TAG);
    buf.push(direction);
    buf.extend_from_slice(&object_id.to_be_bytes());
    buf.extend_from_slice(&rel_id.to_be_bytes());
    (start, buf.len() as u32)
}

/// The conflict token for one object's set of edges of relation `rel_id`, in
/// one direction. Never stored.
pub(super) fn edge_set_token(set: EdgeSet, object_id: u64, rel_id: u64) -> Bytes {
    let mut buf = Vec::with_capacity(EDGE_SET_TOKEN_TAG.len() + 1 + 8 + 8);
    edge_set_token_into(&mut buf, set, object_id, rel_id);
    Bytes::from(buf)
}

/// Append the conflict token for the removal of object `object_id` of
/// `type_id` to `buf`; returns its byte range there.
pub(super) fn object_removal_token_into(
    buf: &mut Vec<u8>,
    type_id: u64,
    object_id: u64,
) -> (u32, u32) {
    let start = buf.len() as u32;
    buf.extend_from_slice(&OBJECT_REMOVAL_TOKEN_TAG);
    buf.extend_from_slice(&type_id.to_be_bytes());
    buf.extend_from_slice(&object_id.to_be_bytes());
    (start, buf.len() as u32)
}

/// The conflict token for the removal of object `object_id` of `type_id`.
/// Never stored.
fn object_removal_token(type_id: u64, object_id: u64) -> Bytes {
    let mut buf = Vec::with_capacity(OBJECT_REMOVAL_TOKEN_TAG.len() + 8 + 8);
    object_removal_token_into(&mut buf, type_id, object_id);
    Bytes::from(buf)
}

/// Claim the edge-set tokens a write of edge `source -[rel]-> target` changes:
/// the source's outbound set and the target's inbound set. Every link, unlink
/// and linking create calls this, so a guard or a delete that read either set
/// conflicts with it.
pub(super) fn claim_edge_sets(txn: &mut Transaction, source_id: u64, rel_id: u64, target_id: u64) {
    txn.record_conflict_token(edge_set_token(EdgeSet::Outbound, source_id, rel_id));
    txn.record_conflict_token(edge_set_token(EdgeSet::Inbound, target_id, rel_id));
}

/// Make `txn` conflict with a later-committed delete of `(type_id,
/// object_id)`, which the caller read as existing: an edge write calls this
/// for both ends.
pub(super) fn guard_object_exists(txn: &mut Transaction, type_id: u64, object_id: u64) {
    txn.record_read_guard(object_removal_token(type_id, object_id));
}
