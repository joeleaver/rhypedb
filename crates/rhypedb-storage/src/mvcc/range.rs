//! What a range scan takes from its transaction, so that it can outlive it: a
//! hold of its own on the snapshot, and the finished statements' writes.

use std::collections::{BTreeMap, VecDeque};
use std::ops::Bound;
use std::sync::Arc;

use bytes::Bytes;

use crate::range::window::WindowSource;
use crate::range::{RawEntry, ScanDirection};

use super::{ActiveSnapshots, Transaction, release_hold};

/// A refcounted hold on a snapshot version, released on drop. While it lives,
/// [`TransactionManager::min_active_snapshot`](super::TransactionManager::min_active_snapshot)
/// is at most that version, so compaction keeps what the snapshot sees.
pub(crate) struct SnapshotHold {
    active: ActiveSnapshots,
    snapshot: u64,
}

impl Drop for SnapshotHold {
    fn drop(&mut self) {
        release_hold(&self.active, self.snapshot);
    }
}

/// The writes of a transaction's finished statements, by user key (see
/// [`Transaction::end_statement`]).
pub(crate) type StatementWrites = BTreeMap<Bytes, Option<Bytes>>;

impl Transaction {
    /// Another hold on this transaction's snapshot, independent of it. `None`
    /// once the transaction has committed or aborted: its own hold is gone, so
    /// the snapshot may already have lost versions to a compaction and can't be
    /// held again.
    pub(crate) fn hold_snapshot(&self) -> Option<SnapshotHold> {
        let active = self.hold.as_ref()?;
        // Our own hold is in the registry and can't be released while `self` is
        // borrowed, so the count goes from at least 1 to at least 2: there is
        // no moment at which the snapshot is unprotected.
        *active.write().entry(self.snapshot).or_insert(0) += 1;
        Some(SnapshotHold {
            active: Arc::clone(active),
            snapshot: self.snapshot,
        })
    }

    /// The finished statements' writes as of now. Shared, not copied: a later
    /// [`end_statement`](Transaction::end_statement) leaves this value alone.
    pub(crate) fn statement_writes(&self) -> Option<Arc<StatementWrites>> {
        let visible = &self.statements.as_ref()?.visible;
        (!visible.is_empty()).then(|| Arc::clone(visible))
    }
}

impl WindowSource for Arc<StatementWrites> {
    fn read_window(
        &self,
        from: Bound<&[u8]>,
        direction: ScanDirection,
        max: usize,
        out: &mut VecDeque<RawEntry>,
    ) {
        match direction {
            ScanDirection::Forward => out.extend(
                self.range::<[u8], _>((from, Bound::Unbounded))
                    .take(max)
                    .map(|(k, v)| (k.clone(), v.clone())),
            ),
            ScanDirection::Reverse => out.extend(
                self.range::<[u8], _>((Bound::Unbounded, from))
                    .rev()
                    .take(max)
                    .map(|(k, v)| (k.clone(), v.clone())),
            ),
        }
    }
}
