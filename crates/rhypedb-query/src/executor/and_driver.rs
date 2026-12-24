//! Choosing which indexed conjunct of an `AND` drives the scan.
//!
//! The planner reads ONE index range — the driver's — and checks every other
//! conjunct on each candidate in memory. The driver should be the smallest
//! range, and finding it must not cost as much as reading the big ones: a
//! filter such as `owner == X && status == "active"` pairs a range of a few
//! rows with one holding most of the table.
//!
//! rhypedb keeps no per-value statistics, so the sizes are measured instead,
//! from the index keys alone (no object is decoded). Every candidate range
//! gets a resumable counter, and the counters advance in step, by a budget
//! that doubles each round, until a range runs out. After a round, every
//! range still going holds more entries than any that ran out, so the
//! smallest of those is the smallest of all. The budgets sum to less than
//! twice the smallest range (or `FIRST_BUDGET`), so the choice reads about
//! `2 × candidates × smallest range` keys, however large the others are.

use rhypedb_engine::{CompareOp as StorageOp, ReadSnapshot};
use rhypedb_engine::database::{Database, IndexProbe, IndexRangeCounter};

use super::predicate::field_scalar_type;
use crate::ast::{CompareOp, Literal, Predicate};
use crate::error::QueryResult;

/// The first round's budget: a range this small is cheaper to read than to
/// reason about further.
pub(super) const FIRST_BUDGET: usize = 32;

/// The conjunct chosen to drive an `AND`, and the index keys read to choose it.
pub(super) struct Driver<'a> {
    pub conjunct: &'a Predicate,
    pub entries_read: u64,
}

/// Pick the driver among `generators` — `(selectivity rank, conjunct)` pairs
/// from `conjunct_index_generator`, in conjunct order — by measured range
/// size: the smallest wins, ties going to the lower rank, then the earlier
/// conjunct. A lone generator is returned without counting. Generators whose
/// range can't be counted are used only if none can, by rank as before.
///
/// Only the choice depends on the counts. The caller scans the driver's range
/// in full and re-filters by the whole predicate, so results never depend on
/// them.
pub(super) fn pick_driver<'a>(
    db: &Database,
    snapshot: &ReadSnapshot,
    type_name: &str,
    generators: &[(u8, &'a Predicate)],
) -> QueryResult<Option<Driver<'a>>> {
    let by_rank = || {
        generators
            .iter()
            .min_by_key(|(rank, _)| *rank)
            .map(|(_, conjunct)| Driver { conjunct, entries_read: 0 })
    };
    if generators.len() < 2 {
        return Ok(by_rank());
    }
    // A counter per countable generator: (rank, position, conjunct, counter).
    let mut racers: Vec<(u8, usize, &'a Predicate, IndexRangeCounter)> = Vec::new();
    for (pos, (rank, conjunct)) in generators.iter().enumerate() {
        let Some((field, op, target)) = count_target(db, type_name, conjunct) else {
            continue;
        };
        if let Some(counter) = db.index_range_counter(type_name, field, op, target)? {
            racers.push((*rank, pos, conjunct, counter));
        }
    }
    if racers.is_empty() {
        return Ok(by_rank());
    }
    let mut budget = FIRST_BUDGET;
    loop {
        for (_, _, _, counter) in &mut racers {
            counter.advance(db, snapshot, budget)?;
        }
        let winner = racers
            .iter()
            .filter(|(_, _, _, counter)| counter.is_exhausted())
            .min_by_key(|(rank, pos, _, counter)| (counter.matches(), *rank, *pos))
            .map(|(_, _, conjunct, _)| *conjunct);
        if let Some(conjunct) = winner {
            let entries_read = racers
                .iter()
                .map(|(_, _, _, counter)| counter.entries_read() as u64)
                .fold(0u64, u64::saturating_add);
            return Ok(Some(Driver { conjunct, entries_read }));
        }
        // Every range is finite, so some counter runs out eventually.
        budget = budget.saturating_mul(2);
    }
}

/// The engine-level form of an index-generator conjunct: field, storage op and
/// the target encoded the way `try_filter_scan` routes the same literal. `None`
/// for a shape `try_filter_scan` wouldn't serve from a typed index scan.
fn count_target<'p>(
    db: &Database,
    type_name: &str,
    conjunct: &'p Predicate,
) -> Option<(&'p str, StorageOp, IndexProbe<'p>)> {
    let Predicate::Compare {
        field_path,
        op,
        value,
    } = conjunct
    else {
        return None;
    };
    let op = match op {
        CompareOp::Eq => StorageOp::Eq,
        CompareOp::Lt => StorageOp::Lt,
        CompareOp::Le => StorageOp::Le,
        CompareOp::Gt => StorageOp::Gt,
        CompareOp::Ge => StorageOp::Ge,
        CompareOp::Ne => return None,
    };
    use rhypedb_schema::ScalarType as ST;
    let target = match (field_scalar_type(db, type_name, field_path)?, value) {
        (ST::Json, _) => return None,
        (ST::DateTime, Literal::Int(i)) => IndexProbe::Int(*i),
        (ST::DateTime, Literal::String(s)) => {
            IndexProbe::Int(rhypedb_engine::object::datetime_millis_from_rfc3339(s).ok()?)
        }
        (ST::DateTime, _) => return None,
        (_, Literal::Int(i)) => IndexProbe::Int(*i),
        (_, Literal::String(s)) => IndexProbe::Str(s),
        (_, Literal::Bool(b)) => IndexProbe::Bool(*b),
        (_, Literal::Float(f)) => IndexProbe::Float(*f),
        (_, Literal::Json(_) | Literal::Null) => return None,
    };
    Some((field_path.as_str(), op, target))
}
