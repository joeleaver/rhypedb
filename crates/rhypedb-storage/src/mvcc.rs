use std::collections::{HashMap, HashSet};
use std::ops::Bound;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use bytes::Bytes;
use parking_lot::Mutex;

use crate::Result;
use crate::snapshot::{ReadHolds, ReadSnapshot, SharedHolds};

mod commit_log;
mod key_log;
pub(crate) mod range;
mod txn_ranges;

use commit_log::{Claims, CommitState, LogCaps, MAX_LOGGED_KEYS, MAX_LOGGED_TXNS};
pub(crate) use key_log::MAX_KEY_LOG_BYTES;
use range::StatementWrites;
use txn_ranges::TxnRanges;

/// MVCC transaction manager.
///
/// Assigns monotonically increasing commit versions, tracks active snapshots
/// for GC, and detects write-write conflicts at commit time. Writes are BUFFERED
/// in the `Transaction` and applied to the WAL + memtable only at commit (via the
/// `apply` callback), at the assigned commit version — so an aborted or
/// conflict-losing transaction never touches shared storage, and a committed
/// transaction's version is published to readers only AFTER its data is durable.
pub struct TransactionManager {
    /// The reader-visible version. A snapshot taken at `begin()` sees exactly the
    /// writes of every transaction whose `commit_version <= snapshot`. Advanced
    /// (Release) as the LAST step of a commit — AFTER the writes are applied — so
    /// it never names a version whose data is not yet in the memtable (closing
    /// the provisional-version visibility gap). Readers load it Acquire.
    visible_version: AtomicU64,
    /// Serializes the entire commit critical section (see `CommitState`).
    commit_mu: Mutex<CommitState>,
    /// The snapshots of live transactions, REFCOUNTED by snapshot version. Two
    /// transactions can begin at the same visible version (no commit between
    /// their `begin`s),
    /// so the same snapshot value can be held by several readers at once; a plain
    /// set would let one transaction's commit/abort evict a value another reader
    /// still holds, wrongly raising `min_active_snapshot()` and letting
    /// compaction GC a version — or the conflict-log trim drop an entry — that
    /// the surviving reader still needs. The count is incremented at `begin` and
    /// decremented exactly once per transaction: at commit/abort, or on DROP of
    /// a transaction that was never finished, or once the last clone of its
    /// [`ReadSnapshot`] goes if that is later (an open range scan has one). The
    /// key is removed at zero.
    ///
    /// The drop-release is load-bearing: engine paths routinely `drop(txn)` a
    /// read txn (open/rebuild, migrations, `?` error returns). Before it existed
    /// each such drop leaked a hold forever, pinning `min_active_snapshot()` at
    /// (typically) the recovery version, so compaction kept every version
    /// written since process start — unbounded disk growth on hot keys.
    active_snapshots: SharedHolds,
    /// The snapshots of read-only operations (see [`crate::snapshot`]). Apart
    /// from `active_snapshots`, because only a transaction needs the conflict
    /// log: a long read must not keep its entries.
    read_holds: ReadHolds,
    /// Fingerprints keys for the conflict log (fixed per manager, so commit
    /// and check agree).
    key_hasher: ahash::RandomState,
    log_caps: LogCaps,
    /// Whether the commit log also keeps keys (see [`crate::range_delete`]),
    /// for a look without `commit_mu`. Set under it, never cleared.
    key_log_on: AtomicBool,
}

impl Default for TransactionManager {
    fn default() -> Self {
        Self::new()
    }
}

impl TransactionManager {
    pub fn new() -> Self {
        Self::recover_at_version(0)
    }

    /// Create a transaction manager that resumes from a known version.
    /// Used during recovery to restore the version counter from WAL/SST state.
    pub fn recover_at_version(version: u64) -> Self {
        Self {
            visible_version: AtomicU64::new(version),
            commit_mu: Mutex::new(CommitState::starting_at(version + 1)),
            active_snapshots: SharedHolds::default(),
            read_holds: ReadHolds::new(),
            key_hasher: ahash::RandomState::new(),
            log_caps: LogCaps {
                keys: MAX_LOGGED_KEYS,
                txns: MAX_LOGGED_TXNS,
                key_bytes: MAX_KEY_LOG_BYTES,
            },
            key_log_on: AtomicBool::new(false),
        }
    }

    /// Keep the keys of every commit from now on, for the conflict check of
    /// range deletes. Does nothing once started.
    pub(crate) fn start_key_log(&self) {
        if !self.key_log_on.load(Ordering::Acquire) {
            self.start_key_log_in(&mut self.commit_mu.lock());
        }
    }

    fn start_key_log_in(&self, state: &mut CommitState) {
        // Nothing can be published meanwhile: `state` is locked.
        state.start_key_log(self.visible_version.load(Ordering::Acquire));
        self.key_log_on.store(true, Ordering::Release);
    }

    /// Fail with `WriteConflict` if committing `txn` now would.
    pub(crate) fn check_conflicts(&self, txn: &Transaction) -> Result<()> {
        let claims = Claims::of(txn, &self.key_hasher);
        let mut state = self.commit_mu.lock();
        if txn.ranges().is_some() {
            self.start_key_log_in(&mut state);
        }
        state.check(&claims)
    }

    /// Start a new transaction at a snapshot of the latest committed state.
    ///
    /// The snapshot is read and registered under one hold of the active-set
    /// lock. Were it read first, commits finishing before it was registered
    /// would not know of it: they could trim the conflict-log entries it needs
    /// (its commit would then miss a conflict, a lost update), and compaction
    /// could drop the versions it reads. Read under the lock, a snapshot that
    /// some `min` over the active set missed is at least the version visible
    /// when that `min` was taken, so every version it reads is kept. The log
    /// trim runs before its commit is published, so it relies on one more
    /// thing: the committer holds its own snapshot until after the publish,
    /// which keeps the trim from dropping that commit's own entry.
    pub fn begin(&self) -> Transaction {
        let snapshot = ReadSnapshot::register_shared(&self.active_snapshots, &self.visible_version);
        Transaction {
            version: snapshot.version(),
            snapshot: Some(Arc::new(snapshot)),
            writes: Vec::new(),
            index: HashMap::default(),
            read_guards: Vec::new(),
            conflict_tokens: Vec::new(),
            unchecked: HashSet::default(),
            statements: None,
            ranges: None,
        }
    }

    /// Take a snapshot of the latest committed state for a read-only operation.
    /// Takes no lock, and never makes a writer conflict or wait.
    #[inline]
    pub fn read_snapshot(&self) -> ReadSnapshot {
        self.read_holds.acquire(&self.visible_version)
    }

    /// Commit a transaction's buffered writes.
    ///
    /// `apply(commit_version, writes, ranges)` durably applies the buffer (WAL
    /// append + memtable inserts) at the assigned version: `ranges` are the
    /// `[from, to)` ranges it deletes, which hide only LOWER versions. It runs
    /// INSIDE the serialized critical section, AFTER the conflict check +
    /// version reservation and BEFORE the version is published, which gives
    /// three guarantees:
    ///
    /// * a conflict LOSER's buffer is never applied — the early return on
    ///   conflict happens before `apply`, so it can't overwrite the winner;
    /// * the visible version never names a not-yet-applied version — it is
    ///   published last, after `apply` returns;
    /// * same-key writers serialize, so apply order is well defined.
    ///
    /// On `apply` error the reserved version is consumed but NOT published, and
    /// nothing is logged for conflicts. The transaction is left as it was: the
    /// caller aborts it, or commits it again at a new version.
    ///
    /// The empty-write fast path consumes NO version (a read-only/no-op txn must
    /// not advance the visible version past a version no apply ever published).
    pub fn commit<F>(&self, txn: &mut Transaction, apply: F) -> Result<u64>
    where
        F: FnOnce(u64, &[(Bytes, Option<Bytes>)], &[(Bytes, Bytes)]) -> Result<()>,
    {
        if txn.is_empty() {
            txn.release();
            return Ok(txn.version);
        }

        // Fingerprint our keys once, outside the lock.
        let claims = Claims::of(txn, &self.key_hasher);
        if self.key_log_on.load(Ordering::Acquire) {
            claims.prepare_for_ranges(self.log_caps.key_bytes);
        }

        let mut state = self.commit_mu.lock();
        if txn.ranges().is_some() {
            // Normally started long ago, by `LsmCore::delete_range`.
            self.start_key_log_in(&mut state);
        }

        // The lock is held continuously through publish — no relock window. On
        // a conflict, return WITHOUT applying or consuming a version.
        state.check(&claims)?;

        // Reserve AND consume the version up front (do NOT publish it yet). A
        // failed apply burns this version rather than reusing it: its batch may
        // be in the WAL, and if it can be neither cut off nor the WAL replaced,
        // a reopen may replay it. Reusing the version could then alias that
        // batch. Burning it (a harmless gap in committed versions) keeps every
        // persisted batch at a unique version.
        let commit_version = state.next_version;
        state.next_version = commit_version + 1;

        // Apply durably at the reserved version, still inside the lock. On error
        // the version is consumed (above) but NEVER published, and the caller
        // aborts.
        let ranges: Vec<(Bytes, Bytes)> = txn
            .ranges()
            .into_iter()
            .flat_map(|r| r.iter().map(|(from, to)| (from.clone(), to.clone())))
            .collect();
        apply(commit_version, &txn.writes, &ranges)?;

        // Only transactions need the logs, so read holds do not count here.
        let oldest_txn = self.active_snapshots.read().keys().copied().min().unwrap_or(u64::MAX);
        state.record(commit_version, claims, oldest_txn, &self.log_caps);

        // PUBLISH last (Release): the data is now in the memtable, so making the
        // version visible can never expose a hole.
        self.visible_version.store(commit_version, Ordering::Release);
        drop(state);

        // Only after the publish: the log trim above depends on this hold (see
        // `begin`).
        txn.release();
        Ok(commit_version)
    }

    /// Abort a transaction: drop its buffered writes (never applied) and release
    /// its snapshot. Nothing to undo — the writes never reached the memtable.
    pub fn abort(&self, txn: &mut Transaction) {
        txn.release();
    }

    /// The version garbage collection may work up to: for every key, the
    /// newest version at or below it is the oldest one any read, in progress
    /// or yet to start, can need.
    ///
    /// It is the minimum of every registered snapshot AND the visible version,
    /// so it is a real version even when nothing is registered. The visible
    /// version is loaded first, and both the order and including it matter: a
    /// snapshot registered after its registry was looked at is missed here,
    /// but reads at that version or later (see [`crate::snapshot`] for reads,
    /// [`begin`](Self::begin) for transactions).
    pub fn gc_horizon(&self) -> u64 {
        let visible = self.visible_version.load(Ordering::SeqCst);
        visible.min(self.min_active_snapshot())
    }

    /// The oldest snapshot held, by a transaction or a read, or `u64::MAX` if
    /// there is none. For observing what is held; garbage collection must use
    /// [`gc_horizon`](Self::gc_horizon), which also covers the snapshots taken
    /// while it looks.
    pub fn min_active_snapshot(&self) -> u64 {
        let mut min = u64::MAX;
        self.for_each_hold(|version, _| min = min.min(version));
        min
    }

    /// Observability: `(distinct snapshot versions held, total holds)`, over
    /// transactions and reads. A steadily non-zero count with a growing
    /// `current_version() - min_active_snapshot()` lag is the signature of a
    /// leaked/long-lived txn or snapshot pinning compaction GC.
    pub fn active_snapshot_stats(&self) -> (usize, u64) {
        let (mut versions, mut holds) = (HashSet::new(), 0);
        self.for_each_hold(|version, count| {
            versions.insert(version);
            holds += count;
        });
        (versions.len(), holds)
    }

    fn for_each_hold(&self, mut f: impl FnMut(u64, u64)) {
        for (&version, &count) in self.active_snapshots.read().iter() {
            f(version, count);
        }
        self.read_holds.for_each(f);
    }

    /// Current reader-visible version (latest fully-applied + published commit).
    pub fn current_version(&self) -> u64 {
        self.visible_version.load(Ordering::Acquire)
    }
}

/// A transaction handle. Holds the read snapshot and the buffered writes.
///
/// Writes are buffered here and applied to the WAL + memtable atomically at
/// commit; an abort drops them. By default a transaction does NOT see its own
/// uncommitted writes (reads go to `snapshot`, the buffer is write-only) —
/// which exactly preserves the engine's pre-existing behavior (a put stamped
/// above the read snapshot was already invisible to that snapshot).
///
/// A transaction made of several statements (the engine's multi-object write
/// transaction) calls [`end_statement`](Self::end_statement) after each one:
/// from then on its reads see every write of its FINISHED statements, layered
/// over the snapshot, but still never the writes of the statement in progress.
///
/// Dropping an unfinished transaction is an abort: its writes are discarded and
/// its snapshot released, so no code path (early `?` return, `drop(txn)`, panic
/// unwind) can leak a hold on [`TransactionManager::gc_horizon`]. The snapshot
/// stays held while a clone of it, or a range scan started here, is alive.
pub struct Transaction {
    /// The version of `snapshot`, which outlives it.
    version: u64,
    /// The snapshot this transaction reads at, registered in the manager's
    /// active set; `Some` until the txn is finished (commit/abort) or dropped,
    /// and released when the last reference goes. It owns no write path, so
    /// dropping an unfinished txn can only release the snapshot — its buffered
    /// writes are discarded, never applied.
    snapshot: Option<Arc<ReadSnapshot>>,
    /// Buffered writes, at most one entry per key (last-write-wins via
    /// `index`), in insertion order until a range delete takes some out. `None`
    /// = tombstone. Drives both the WAL append and the memtable apply at
    /// commit, from the same sequence.
    writes: Vec<(Bytes, Option<Bytes>)>,
    /// key → index into `writes`, for O(1) last-write-wins coalescing.
    index: HashMap<Bytes, usize, ahash::RandomState>,
    /// Keys this transaction READ and decided on, without writing them (see
    /// [`record_read_guard`](Self::record_read_guard)). Checked for conflicts
    /// at commit exactly like `writes`, but never applied or logged.
    read_guards: Vec<Bytes>,
    /// Keys this transaction claims for conflict detection only (see
    /// [`record_conflict_token`](Self::record_conflict_token)): fingerprinted
    /// into the committed write set, never applied, logged or persisted.
    conflict_tokens: Vec<Bytes>,
    /// Keys whose buffered write is an unchecked put (see
    /// [`record_put_unchecked`](Self::record_put_unchecked)): logged in the
    /// committed write set, left out of this transaction's own conflict check.
    unchecked: HashSet<Bytes, ahash::RandomState>,
    /// Statement-level read-your-own-writes, `None` until the first
    /// [`end_statement`](Self::end_statement) (so a single-statement
    /// transaction pays nothing and reads exactly as before).
    statements: Option<Statements>,
    /// Range deletes; `None` until the first.
    ranges: Option<Box<TxnRanges>>,
}

impl Transaction {
    /// The snapshot this transaction reads at, for the tree's `*_at` reads.
    /// Clone the `Arc` to keep reading at it while writing to the transaction;
    /// the hold then lasts until the clone is dropped too.
    ///
    /// # Panics
    ///
    /// If the transaction has been committed or aborted: its hold is released,
    /// so compaction may have dropped the versions a read at it would need.
    /// Take a new snapshot instead.
    pub fn snapshot(&self) -> &Arc<ReadSnapshot> {
        self.snapshot
            .as_ref()
            .expect("read at the snapshot of a transaction that has committed or aborted")
    }

    /// [`snapshot`](Self::snapshot), or `None` if the transaction has been
    /// committed or aborted.
    pub(crate) fn live_snapshot(&self) -> Option<&Arc<ReadSnapshot>> {
        self.snapshot.as_ref()
    }

    /// The version this transaction's snapshot was taken at. Unlike
    /// [`snapshot`](Self::snapshot), available after it finished.
    pub fn snapshot_version(&self) -> u64 {
        self.version
    }

    /// Give up this txn's snapshot (idempotent: commit/abort followed by drop
    /// releases once).
    fn release(&mut self) {
        self.snapshot = None;
    }

    /// Buffer a put for `key` (last write per key wins).
    pub fn record_put(&mut self, key: Bytes, value: Bytes) {
        if !self.unchecked.is_empty() {
            self.unchecked.remove(&key);
        }
        self.upsert(key, Some(value));
    }

    /// Buffer a put for `key` that never makes THIS transaction fail its
    /// commit, while still making later conflicting transactions fail.
    ///
    /// The key joins the committed write set like any write, so a transaction
    /// with an older snapshot that wrote (or read-guarded) `key` fails its
    /// commit with `WriteConflict` once this one commits. But this
    /// transaction's own conflict check skips it: a write to `key` committed
    /// after this snapshot does not fail this commit, and the value committed
    /// LAST (by commit version) is the one readers see. Use it only for a key
    /// whose value this transaction means to assert over whatever any
    /// concurrent writer stored, such as a "work is owed" marker that a
    /// background worker also writes: the foreground write must not fail
    /// because the worker touched the marker, and the worker must notice that
    /// the foreground re-asserted it. A later `record_put` or `record_delete`
    /// of the same key in this transaction makes the key checked again.
    pub fn record_put_unchecked(&mut self, key: Bytes, value: Bytes) {
        self.unchecked.insert(key.clone());
        self.upsert(key, Some(value));
    }

    /// Buffer a delete (tombstone) for `key` (last write per key wins).
    pub fn record_delete(&mut self, key: Bytes) {
        if !self.unchecked.is_empty() {
            self.unchecked.remove(&key);
        }
        self.upsert(key, None);
    }

    /// Make the commit fail with `WriteConflict` if any transaction that
    /// committed after this one's snapshot wrote `key`, as if this transaction
    /// had written it too, but without writing it.
    ///
    /// Snapshot isolation only checks write-write overlap, so a decision taken
    /// on a key the transaction reads but does not write (write skew) is not
    /// otherwise protected. A guard closes that gap for the one key: the engine
    /// uses it to make a filter-guarded link/unlink compare-and-set on the
    /// source object's blob. It has no effect on a transaction with no writes,
    /// which commits nothing.
    pub fn record_read_guard(&mut self, key: Bytes) {
        self.read_guards.push(key);
    }

    /// Claim `key` in this transaction's write set for conflict detection,
    /// without writing it: once this transaction commits, any transaction with
    /// an older snapshot that wrote, or [read-guarded](Self::record_read_guard),
    /// `key` fails its commit with `WriteConflict`.
    ///
    /// A token names something no single stored key does, such as "the set of
    /// edges of one relation of one object". Adding an edge writes a key no
    /// earlier reader could have read (a phantom), so a reader that decided on
    /// the whole set guards the set's token, and every writer that changes the
    /// set claims it. Tokens live only in the in-memory commit log: they are
    /// never applied to the memtable, written to the WAL or stored on disk. Like
    /// a read guard, a token has no effect on a transaction with no writes.
    pub fn record_conflict_token(&mut self, key: Bytes) {
        self.conflict_tokens.push(key);
    }

    fn upsert(&mut self, key: Bytes, value: Option<Bytes>) {
        if let Some(st) = &mut self.statements {
            st.dirty.push(key.clone());
        }
        if let Some(&i) = self.index.get(&key) {
            self.writes[i].1 = value;
        } else {
            if let Some(ranges) = &mut self.ranges {
                ranges.note_key(&key);
            }
            self.index.insert(key.clone(), self.writes.len());
            self.writes.push((key, value));
        }
    }

    /// End the current statement: every write buffered so far becomes visible
    /// to this transaction's own reads ([`LsmTree::get`](crate::lsm::LsmTree)
    /// and `scan_prefix` with this transaction), layered over its snapshot. A
    /// buffered tombstone hides the key, and a range delete every key in its
    /// range not written since. Writes buffered after this call stay invisible
    /// until the next call.
    ///
    /// This is statement-level read-your-own-writes: a statement sees what the
    /// statements before it wrote, never its own partial writes, so code that
    /// stages one statement can rely on reading the state it started from.
    /// Visibility only: nothing here touches commit, conflict detection or the
    /// WAL, which all work from the buffered writes as before.
    pub fn end_statement(&mut self) {
        let ranges = self.ranges.as_mut().map(|r| r.finish_statement()).unwrap_or_default();
        match &mut self.statements {
            None => {
                let visible = Arc::new(self.writes.iter().cloned().collect());
                self.statements = Some(Statements { visible, dirty: Vec::new() });
            }
            Some(st) if st.dirty.is_empty() && ranges.is_empty() => {}
            Some(st) => {
                // Copied here only if an open range scan still reads it.
                let visible = Arc::make_mut(&mut st.visible);
                // Ranges first: a write they deleted is no longer buffered, and
                // a buffered one in a range came after it.
                for (from, to) in ranges.iter() {
                    let within = (Bound::Included(from.as_ref()), Bound::Excluded(to.as_ref()));
                    let hidden: Vec<Bytes> =
                        visible.range::<[u8], _>(within).map(|(k, _)| k.clone()).collect();
                    for key in hidden {
                        visible.remove(&key);
                    }
                }
                for key in st.dirty.drain(..) {
                    if let Some(&i) = self.index.get(&key) {
                        visible.insert(key, self.writes[i].1.clone());
                    }
                }
            }
        }
    }

    /// This transaction's own write of `key` from a finished statement (see
    /// [`end_statement`](Self::end_statement)): `Some(Some(v))` written,
    /// `Some(None)` deleted, `None` not written (read the snapshot).
    pub fn statement_write(&self, key: &[u8]) -> Option<Option<&Bytes>> {
        match self.statements.as_ref()?.visible.get(key) {
            Some(value) => Some(value.as_ref()),
            None => self.finished_ranges()?.contains(key).then_some(None),
        }
    }

    /// This transaction's own writes from finished statements under `prefix`,
    /// in key order (tombstones as `None`). Empty unless
    /// [`end_statement`](Self::end_statement) was called. Range deletes are not
    /// among them: [`statement_write`](Self::statement_write) answers for a key.
    pub fn statement_writes_with_prefix(&self, prefix: &[u8]) -> Vec<(Bytes, Option<Bytes>)> {
        let Some(st) = &self.statements else {
            return Vec::new();
        };
        st.visible
            .range::<[u8], _>((Bound::Included(prefix), Bound::Unbounded))
            .take_while(|(k, _)| k.starts_with(prefix))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect()
    }

    /// The buffered writes (deduped), without the range deletes — the sequence the
    /// commit drives both the WAL append and the memtable apply from.
    pub fn writes(&self) -> &[(Bytes, Option<Bytes>)] {
        &self.writes
    }

    /// True if this transaction has buffered neither writes nor range deletes (a
    /// read-only txn).
    pub fn is_empty(&self) -> bool {
        self.writes.is_empty() && self.ranges.is_none()
    }
}

/// The writes of a transaction's finished statements, as its own reads see
/// them (see [`Transaction::end_statement`]).
struct Statements {
    /// Key → its last write by a finished statement (`None` = tombstone),
    /// sorted for prefix scans. Shares the buffered `Bytes`, so it costs one
    /// tree node per key, not a copy of the data. Behind an `Arc` so a range
    /// scan can keep reading it as it was when the scan started.
    visible: Arc<StatementWrites>,
    /// Keys written since the last `end_statement`.
    dirty: Vec<Bytes>,
}

#[cfg(test)]
mod range_tests;
#[cfg(test)]
mod tests;
