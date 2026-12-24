//! [`Group`]: transactions that commit together, in one critical section.

use std::sync::atomic::Ordering;

use bytes::Bytes;
use parking_lot::MutexGuard;
use smallvec::SmallVec;

use super::commit_log::{Claims, CommitState};
use super::{Transaction, TransactionManager};
use crate::Result;

/// A group of commits: they are made durable together, applied together and
/// published together, by one thread, which holds the commit lock from
/// [`start_group`](TransactionManager::start_group) until this is dropped.
///
/// They still commit one after the other, in the order they were
/// [`add`](Self::add)ed, each at its own version: a member that conflicts with
/// an earlier one loses to it, as it would had that one committed alone.
///
/// Until [`publish`](Self::publish) none of it shows outside. The members are
/// kept out of the conflict log, so dropping a group that could not be made
/// durable undoes everything but the versions, which are burned: its batches
/// may be in the WAL, and if they can be neither cut off nor the WAL replaced,
/// a reopen may replay them. A version used again could then alias one of them.
///
/// Every member must keep its snapshot until after the publish: the trim of
/// the conflict log relies on it (see [`TransactionManager::begin`]).
pub(crate) struct Group<'m> {
    manager: &'m TransactionManager,
    state: MutexGuard<'m, CommitState>,
    /// Room for one without a heap allocation: that is every group where
    /// commits don't fsync, and it would be made with the commit lock held.
    commits: SmallVec<[GroupCommit<'m>; 1]>,
}

/// A transaction that commits in a [`Group`].
pub(crate) struct GroupCommit<'m> {
    pub(crate) version: u64,
    txn: &'m Transaction,
    claims: &'m mut Claims,
    /// The `[from, to)` ranges it deletes, which hide only LOWER versions.
    pub(crate) ranges: Vec<(Bytes, Bytes)>,
}

impl GroupCommit<'_> {
    #[inline]
    pub(crate) fn writes(&self) -> &[(Bytes, Option<Bytes>)] {
        &self.txn.writes
    }
}

impl TransactionManager {
    /// Take the commit lock and start an empty group.
    #[inline]
    pub(crate) fn start_group(&self) -> Group<'_> {
        Group { manager: self, state: self.commit_mu.lock(), commits: SmallVec::new() }
    }
}

impl<'m> Group<'m> {
    /// Keep the keys of every commit from now on (see
    /// [`TransactionManager::start_key_log`]). Needed before the first
    /// [`add`](Self::add) if any member deletes a range: a log started later
    /// would claim to know of the members before it.
    pub(crate) fn start_key_log(&mut self) {
        debug_assert!(self.commits.is_empty());
        self.manager.start_key_log_in(&mut self.state);
    }

    /// Fail with `WriteConflict` if `txn` loses to a commit already published.
    #[inline]
    pub(crate) fn check(&self, txn: &Transaction, claims: &Claims) -> Result<()> {
        self.state.check(txn, claims)
    }

    /// Add `txn`, which passed [`check`](Self::check) in this group, and
    /// return the version it commits at; `None`, without adding it, if it loses
    /// to an earlier member.
    ///
    /// The version is consumed here, whatever becomes of the group. `claims`
    /// are used up by the publish.
    #[inline]
    pub(crate) fn add(&mut self, txn: &'m Transaction, claims: &'m mut Claims) -> Option<u64> {
        // No member's snapshot includes another member: none is published.
        if self.commits.iter().any(|c| claims.lose_to_unlogged(txn, c.txn, c.claims)) {
            return None;
        }
        let version = self.state.next_version;
        self.state.next_version = version + 1;
        let ranges = txn
            .ranges()
            .into_iter()
            .flat_map(|r| r.iter().map(|(from, to)| (from.clone(), to.clone())))
            .collect();
        self.commits.push(GroupCommit { version, txn, claims, ranges });
        Some(version)
    }

    /// The members added, in commit order.
    #[inline]
    pub(crate) fn commits(&self) -> &[GroupCommit<'m>] {
        &self.commits
    }

    /// Make every member visible at once. Call it only once all of them are as
    /// durable as they are to be, and applied, and only once.
    #[inline]
    pub(crate) fn publish(&mut self) {
        let Some(last) = self.commits.last().map(|c| c.version) else { return };
        debug_assert!(self.manager.visible_version.load(Ordering::Relaxed) < last, "once");
        // Only transactions need the logs, so read holds do not count here. No
        // member's own entry goes: each holds a snapshot older than them all.
        let holds = self.manager.active_snapshots.read();
        let oldest_txn = holds.keys().copied().min().unwrap_or(u64::MAX);
        drop(holds);
        for c in &mut self.commits {
            self.state.record(c.version, c.txn, c.claims, oldest_txn, &self.manager.log_caps);
        }
        // PUBLISH last (Release): the data is now in the memtable, so making the
        // versions visible can never expose a hole.
        self.manager.visible_version.store(last, Ordering::Release);
    }
}
