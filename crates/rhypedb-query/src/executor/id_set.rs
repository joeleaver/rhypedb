//! The `Type.get_many([id, ...])` source: an explicit set of objects by id.
//!
//! It reads through the engine's batched `Database::get_many`, so its
//! semantics are exactly that call's: missing ids are skipped (no error),
//! duplicates collapse to one row, and rows come back in ascending id order
//! whatever order the ids were written in. Everything downstream treats it as
//! a set source, like `Type.filter(..)`:
//!
//! - a `.similar(..)` / `.matches(..)` after it ranks only these objects (the
//!   step's restrict set is exactly the ids found), so its top-k is the true
//!   top-k within the set;
//! - a write after it re-checks each object inside its own transaction
//!   (`WriteGuard::Recheck`, see `mutate`), so an id deleted mid-statement is
//!   skipped rather than an error;
//! - under security rules every returned object passes the read rule, exactly
//!   as a `Type.get(id)` does, and a write straight after it is gated per named
//!   object by the write's own rule (the point-source treatment of `get`).

use super::{ExecContext, QueryOutput};
use crate::error::QueryResult;

/// Read the existing objects of `type_name` among `ids`.
///
/// Each listed id is one point probe, so the governor charges the whole list
/// against the examined-rows budget before anything is read: an over-budget
/// list is refused up front instead of after materializing it.
pub(super) fn get_many(
    ctx: &ExecContext<'_>,
    type_name: &str,
    ids: &[u64],
) -> QueryResult<QueryOutput> {
    ctx.governor.charge(ids.len() as u64)?;
    let objects = ctx.db.get_many(type_name, ids)?;
    Ok(QueryOutput::Objects(objects))
}
