//! The log of recent commits, and the check of a transaction against it: first
//! committer wins.

use std::borrow::Cow;
use std::cell::OnceCell;
use std::collections::VecDeque;

use bytes::Bytes;

use super::Transaction;
use super::key_log::{KeyBuf, KeyLog};
use crate::range_delete::RangeUnion;
use crate::{Error, Result};

/// A committed transaction's written keys, for conflict detection: the SORTED,
/// de-duplicated 64-bit fingerprints of the keys (8 bytes per key, binary
/// searchable) rather than the keys themselves — which would also pin every
/// written key's allocation for as long as the entry stays in the log. Two
/// different keys sharing a fingerprint can only cause a spurious
/// `WriteConflict` (the caller retries), never a missed one. AHash: ~10× faster
/// than SipHash on short keys; not HashDoS-resistant, which is fine for keys
/// this process writes itself.
type WriteSet = Box<[u64]>;

/// Conflict-log capacity, in total logged keys across all entries (8 bytes
/// each: 8 MB). Entries are normally trimmed as soon as no active snapshot
/// predates them; the caps only bite while a transaction stays open across a
/// long stretch of other commits. A range delete counts by the size of its
/// bounds.
pub(super) const MAX_LOGGED_KEYS: usize = 1 << 20;
/// Conflict-log capacity, in entries (bounds per-entry overhead for streams of
/// tiny commits).
pub(super) const MAX_LOGGED_TXNS: usize = 1 << 16;

/// Whether two sorted fingerprint slices share an element. Binary-searches the
/// smaller in the larger: O(small · log large).
fn sorted_intersect(a: &[u64], b: &[u64]) -> bool {
    let (small, large) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    small.iter().any(|x| large.binary_search(x).is_ok())
}

/// Tracks a committed transaction for write-write conflict detection.
struct CommittedTxn {
    commit_version: u64,
    write_set: WriteSet,
    /// The ranges it deleted.
    ranges: RangeUnion,
}

impl CommittedTxn {
    /// Its share of `MAX_LOGGED_KEYS`.
    fn weight(&self) -> usize {
        self.write_set.len() + self.ranges.heap_bytes() / 8
    }
}

/// What a transaction is checked by, prepared outside the commit lock.
pub(super) struct Claims<'a> {
    txn: &'a Transaction,
    /// Fingerprints of the keys it writes and the tokens it claims. Conflict
    /// tokens join the write set (so a later transaction guarding one conflicts
    /// with this commit) but, unlike writes, are never applied.
    write_set: Vec<u64>,
    /// The keys this transaction checks for conflicts, when they are not just
    /// the write set: every logged key except its unchecked puts (see
    /// `record_put_unchecked`), which are logged so later transactions conflict
    /// with them, but never make this one fail.
    check_set: Option<Vec<u64>>,
    /// Read guards join the conflict check but are not logged: they are not
    /// writes, so no later transaction can conflict with them.
    guard_set: Vec<u64>,
    /// The checked and guarded keys themselves, sorted: what committed ranges
    /// are looked up in. (Not the tokens, which name no stored key.)
    keys: OnceCell<Vec<&'a Bytes>>,
    /// The written keys for the key log; `Some(None)` when too many to keep.
    logged_keys: OnceCell<Option<KeyBuf>>,
}

impl<'a> Claims<'a> {
    pub(super) fn of(txn: &'a Transaction, hasher: &ahash::RandomState) -> Self {
        let set = |keys: &mut dyn Iterator<Item = &Bytes>| {
            let mut set: Vec<u64> = keys.map(|k| hasher.hash_one(k)).collect();
            set.sort_unstable();
            set.dedup();
            set
        };
        Self {
            write_set: set(
                &mut txn.writes.iter().map(|(k, _)| k).chain(txn.conflict_tokens.iter()),
            ),
            check_set: (!txn.unchecked.is_empty()).then(|| {
                set(&mut Self::checked_writes(txn).chain(txn.conflict_tokens.iter()))
            }),
            guard_set: set(&mut txn.read_guards.iter()),
            keys: OnceCell::new(),
            logged_keys: OnceCell::new(),
            txn,
        }
    }

    fn checked_writes(txn: &Transaction) -> impl Iterator<Item = &Bytes> {
        txn.writes.iter().map(|(k, _)| k).filter(|k| !txn.unchecked.contains(*k))
    }

    /// Do now, outside the commit lock, the work that only a store using range
    /// deletes needs. Whatever is left out is done under the lock if needed.
    pub(super) fn prepare_for_ranges(&self, key_log_cap: usize) {
        self.sorted_keys();
        self.key_buf(key_log_cap);
    }

    fn sorted_keys(&self) -> &[&'a Bytes] {
        self.keys.get_or_init(|| {
            let mut keys: Vec<&Bytes> =
                Self::checked_writes(self.txn).chain(self.txn.read_guards.iter()).collect();
            keys.sort_unstable();
            keys
        })
    }

    fn key_buf(&self, cap: usize) -> &Option<KeyBuf> {
        self.logged_keys.get_or_init(|| KeyBuf::copy(self.txn.writes.iter().map(|(k, _)| k), cap))
    }

    /// Whether one of `ranges` holds a key this transaction writes or guards.
    fn touched_by(&self, ranges: &RangeUnion) -> bool {
        !ranges.is_empty() && {
            let keys = self.sorted_keys();
            ranges.iter().any(|(from, to)| {
                keys.get(keys.partition_point(|k| *k < from)).is_some_and(|k| *k < to)
            })
        }
    }
}

/// The serialized commit state: the next commit version to reserve plus the
/// recent-commit log used for conflict detection. Guarded by
/// `TransactionManager::commit_mu` so the WHOLE commit critical section
/// (conflict-check → reserve version → apply durably → record → publish) is one
/// indivisible step. Nothing outside a held `commit_mu` touches these fields, so
/// there is no drop-then-relock window in which a racing committer could slip a
/// conflicting write past the check.
pub(super) struct CommitState {
    pub(super) next_version: u64,
    committed_log: VecDeque<CommittedTxn>,
    /// Total weight across `committed_log` (for `MAX_LOGGED_KEYS`).
    logged_keys: usize,
    /// Highest commit version dropped from the log by a CAPACITY trim while it
    /// may still have been needed (0 = never). A transaction whose snapshot is
    /// below this cannot be proven conflict-free — a write it must conflict
    /// with may be among the dropped entries — so its commit is refused.
    /// (Ordinary trimming only drops versions older than every active
    /// snapshot, which no transaction can need, and does not move this.)
    trimmed_through: u64,
    /// The recent commits' keys; `None` until the store uses range deletes.
    key_log: Option<KeyLog>,
}

impl CommitState {
    pub(super) fn starting_at(next_version: u64) -> Self {
        Self {
            next_version,
            committed_log: VecDeque::new(),
            logged_keys: 0,
            trimmed_through: 0,
            key_log: None,
        }
    }

    /// Start the key log, unless it has started. `visible` is the last
    /// published commit; later versions were at most burned by a failed one.
    pub(super) fn start_key_log(&mut self, visible: u64) {
        self.key_log.get_or_insert_with(|| KeyLog::starting_after(visible));
    }

    #[cfg(test)]
    pub(super) fn logged_commits(&self) -> usize {
        self.committed_log.len()
    }

    /// The key log's commits and bytes, if it has started.
    #[cfg(test)]
    pub(super) fn key_log_size(&self) -> Option<(usize, usize)> {
        self.key_log.as_ref().map(KeyLog::size)
    }

    /// Fail with `WriteConflict` if a transaction committed after `claims'
    /// snapshot conflicts with it, or may have.
    pub(super) fn check(&self, claims: &Claims<'_>) -> Result<()> {
        let snapshot = claims.txn.version;
        // The log no longer holds every commit since our snapshot: one we
        // conflict with may have been trimmed for capacity. Refuse rather than
        // risk a silent lost update.
        if snapshot < self.trimmed_through {
            return Err(Error::WriteConflict);
        }
        let check_set: Cow<'_, [u64]> =
            Cow::Borrowed(claims.check_set.as_deref().unwrap_or(&claims.write_set));
        let ranges = claims.txn.ranges();

        // Conflict check: any transaction committed AFTER our snapshot that wrote
        // one of our keys or deleted a range holding one, or that deleted a range
        // overlapping one of ours.
        for committed in self.committed_log.iter().filter(|c| c.commit_version > snapshot) {
            if sorted_intersect(&check_set, &committed.write_set)
                || sorted_intersect(&claims.guard_set, &committed.write_set)
                || claims.touched_by(&committed.ranges)
                || ranges.is_some_and(|r| r.overlaps(&committed.ranges))
            {
                return Err(Error::WriteConflict);
            }
        }
        // ... or that wrote a key inside one of our ranges.
        if let (Some(ranges), Some(log)) = (ranges, &self.key_log)
            && log.conflicts(ranges, snapshot)
        {
            return Err(Error::WriteConflict);
        }
        Ok(())
    }

    /// Log the commit of `claims` at `commit_version`, then trim the logs:
    /// entries older than `min_active`, the oldest snapshot a TRANSACTION holds,
    /// are no longer needed; those beyond the capacity go even so.
    pub(super) fn record(
        &mut self,
        commit_version: u64,
        claims: Claims<'_>,
        min_active: u64,
        caps: &LogCaps,
    ) {
        if let Some(log) = &mut self.key_log {
            claims.key_buf(caps.key_bytes);
            log.push(commit_version, claims.logged_keys.into_inner().flatten(), caps.key_bytes);
            log.trim_below(min_active);
        }
        let committed = CommittedTxn {
            commit_version,
            write_set: claims.write_set.into_boxed_slice(),
            ranges: claims.txn.ranges().cloned().unwrap_or_default(),
        };
        self.logged_keys += committed.weight();
        self.committed_log.push_back(committed);

        // Trim entries no longer needed for conflict detection.
        while self.committed_log.front().is_some_and(|c| c.commit_version < min_active) {
            self.pop();
        }
        // Capacity trim: these entries may still be needed by an open
        // transaction, so record how far the log is now incomplete.
        while self.committed_log.len() > caps.txns || self.logged_keys > caps.keys {
            let Some(version) = self.pop() else { break };
            self.trimmed_through = self.trimmed_through.max(version);
        }
    }

    fn pop(&mut self) -> Option<u64> {
        let popped = self.committed_log.pop_front()?;
        self.logged_keys -= popped.weight();
        Some(popped.commit_version)
    }
}

/// How much the logs may hold.
pub(super) struct LogCaps {
    pub(super) keys: usize,
    pub(super) txns: usize,
    pub(super) key_bytes: usize,
}
