//! Committing transactions, and sharing one WAL fsync between those that arrive
//! together (group commit, GH #132).
//!
//! An fsync takes far longer than everything else a commit does, and covers
//! whatever was written before it started. So with `sync_on_commit`, commits
//! queue (see [`queue`]) and one of them, the *leader*, does the work for a
//! *group*: every commit queued by the time it holds the locks. On its own
//! thread, under the locks a single commit needs, it
//!
//! 1. checks each member for conflicts, against the commits already published
//!    and against the members before it ([`Group`]);
//! 2. writes all their WAL batches with one write, and fsyncs once;
//! 3. applies all of them to the memtable, then publishes them at once;
//! 4. answers every member and hands the lead to the next commit in the queue.
//!
//! A commit that arrives while nobody leads leads at once, so a lone committer
//! waits for nothing. While an fsync is under way the commits of other threads
//! gather in the queue: that is what makes groups, not a timer.
//!
//! Without an fsync to share (`sync_on_commit` off, or an in-memory tree) a
//! commit is a group of one on its own thread and never sees the queue.
//!
//! # What must hold
//!
//! - **Nothing shows before it is durable.** A member that isn't yet is known
//!   only to the leader: no reader sees it, no later commit is checked against
//!   it, and nobody has been told of it. A member that loses to an earlier one
//!   of its group is therefore answered with the group, not before, and if the
//!   group fails it gets the group's error: what it lost to never happened.
//! - **A group fails whole.** The WAL is cut back to where the group began, or
//!   replaced (see [`crate::wal`]), before anyone is answered. A failed fsync is
//!   never tried again.
//! - **Each member keeps its snapshot until the publish**, for the conflict log
//!   (see [`TransactionManager::begin`]), and past an error, so that the caller
//!   may commit it again. The whole transaction travels with the queued commit
//!   and comes back with the answer.
//! - **A waiting commit holds no lock.** A flush waiting for the locks of the
//!   leader would otherwise wait for its followers, and they for the leader.
//! - **A leader answers everyone and hands off, even if it panics.** One that
//!   panics after it has begun to write leaves a memtable that may hold part of
//!   a group, and a WAL that may hold all of it. Another commit's publish would
//!   expose the part, and a flush would make it durable. So the tree is then
//!   *dead*: it refuses commits and flushes, and serves reads, until it is
//!   opened again, which recovers from the WAL.
//!
//! [`TransactionManager::begin`]: crate::mvcc::TransactionManager::begin

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use parking_lot::RwLockReadGuard;

use crate::crash_inject::{self, Site};
use crate::mvcc::{Group, GroupCommit, Transaction};
use crate::wal::{FailedBytes, LoggedCommit, Wal};
use crate::{Error, Result};

use super::{LsmCore, PausePoint};

mod queue;

pub(super) use queue::CommitQueue;
#[cfg(test)]
pub(super) use queue::{MAX_GROUP, MAX_GROUP_BYTES};
use queue::{Member, Slot, Turn};

impl LsmCore {
    /// Commit a transaction, checking for write-write conflicts. With the
    /// default `sync_on_commit = true` config, also fsyncs the WAL before
    /// returning — guarantees the writes survive a power loss. Commits from
    /// several threads that arrive together share one fsync, and may share it
    /// on another caller's thread. When the config opts out, the bytes still
    /// reach the kernel via the WAL's `write_all` (so a clean crash is
    /// recoverable) but no fsync syscall runs; matches Postgres's `fsync=off`
    /// mode.
    ///
    /// # Errors
    ///
    /// After an error the transaction is not visible, and it never will be,
    /// in this process or after a reopen: a failed write to the WAL is cut off
    /// the file before this returns. An acknowledged commit is never affected
    /// by one that failed before or after it. If a write or fsync fails, every
    /// commit that shared it gets the error.
    ///
    /// There is one exception. If the failed write can neither be cut off nor
    /// the WAL replaced, nobody can know whether a reopen will find the
    /// transaction. It is not visible in this process, and the error is the
    /// I/O error with a message that says the outcome is unknown. Nothing is
    /// acknowledged on top of it: once any later write succeeds, the WAL has
    /// been replaced and the transaction is gone for good; if the tree is
    /// reopened before that, look whether it is there before repeating it. (A
    /// process that dies inside this call leaves the same doubt, as it always
    /// does.)
    ///
    /// After a failed fsync, or a failed write that could not be cut off, the
    /// next write first replaces the WAL by flushing the memtable, and fails
    /// with that error if it can't (see [`flush`](super::flush)). So writes
    /// resume by themselves once the disk works again, or has room.
    ///
    /// The transaction itself is unchanged by an error: abort it, or commit it
    /// again.
    ///
    /// # Panics
    ///
    /// Should a commit panic while it is being written, the tree takes no more
    /// writes until it is opened again, and the commits that shared its fsync
    /// fail with an error that says their outcome is unknown.
    pub fn commit(&self, txn: &mut Transaction) -> Result<u64> {
        // Fail fast if a concurrent opener has been detected (poisoned guard):
        // cheap atomic load, no I/O. Keeps us from writing into a data dir a
        // second process has stamped (see `crate::lock`).
        if let Some(guard) = &self.dir_guard {
            guard.check_fenced()?;
        }
        let version = if txn.is_empty() {
            // Applies nothing and consumes no version: no lock, no waiting.
            txn.release();
            txn.snapshot_version()
        } else {
            self.mark_before_ranges(txn)?;
            if self.wal.is_some() && self.config.sync_on_commit {
                self.finish_queued(self.queue_commit(txn))?
            } else {
                self.commit_alone(txn)?
            }
        };
        self.reclaim_if_due();
        Ok(version)
    }

    /// The store's first range delete: older releases must refuse the store
    /// before its WAL holds one. A transaction bound to fail anyway must not
    /// cost it that. The mark is never taken back, so once it is there it is
    /// for every later step.
    fn mark_before_ranges(&self, txn: &Transaction) -> Result<()> {
        if txn.ranges().is_some() && !self.range_deletes_marked() {
            self.finish_failed_flush()?;
            self.txn_manager.check_conflicts(txn)?;
            self.mark_range_deletes()?;
        }
        Ok(())
    }

    /// Commit `txn`, which is not empty, on this thread as a group of one.
    fn commit_alone(&self, txn: &mut Transaction) -> Result<u64> {
        let mut claims = self.txn_manager.claims(txn);
        let (fg, mut group) = self.lock_for_group()?;
        if txn.ranges().is_some() {
            // Normally started long ago, by `delete_range`.
            group.start_key_log();
        }
        group.check(txn, &claims)?;
        let version = group.add(txn, &mut claims).expect("the first of a group loses to nobody in it");
        self.write_group(fg, group, &mut Progress::NotWritten).map_err(|f| f.for_written())?;
        // Before the flush: an inline compaction may drop what only this
        // snapshot still kept.
        txn.release();
        self.maybe_flush();
        Ok(version)
    }

    /// Queue the commit of `txn`, which is not empty. It must be
    /// [finished](Self::finish_queued) on this thread.
    fn queue_commit<'t>(&self, txn: &'t mut Transaction) -> Queued<'t> {
        let claims = self.txn_manager.claims(txn);
        let slot = self.commit_queue.enter(txn.take(), claims);
        Queued { txn, slot }
    }

    /// Wait for the outcome of a queued commit, leading a group if its turn to
    /// lead comes first.
    fn finish_queued(&self, mut queued: Queued<'_>) -> Result<u64> {
        const ANSWERED: &str = "a leader answers its own commit";
        if queued.slot.wait() == Turn::Done {
            return queued.take_outcome().expect(ANSWERED);
        }
        // (If it unwinds, the leader answers this commit too, and `queued`,
        // dropped after it, puts the transaction back.)
        let mut leader = Leader::new(self, Arc::clone(&queued.slot));
        leader.lead();
        // Its own snapshot is released before the flush, as in `commit_alone`.
        let outcome = queued.take_outcome().expect(ANSWERED);
        leader.hand_off();
        if leader.progress == Progress::Published {
            self.maybe_flush();
        }
        outcome
    }

    /// Commit transactions as if they had all been queued by the time the first
    /// one led, all on this thread, so that a test can form a group without
    /// threads, and crash it. None may be empty, and nothing else may commit
    /// meanwhile. More than one group takes of them becomes several.
    #[cfg(any(test, feature = "crash-fuzz"))]
    pub fn commit_together(&self, txns: &mut [Transaction]) -> Vec<Result<u64>> {
        for txn in txns.iter() {
            assert!(!txn.is_empty(), "an empty transaction is never queued");
            self.mark_before_ranges(txn).expect("mark the store before its first range delete");
        }
        let queued: Vec<_> = txns.iter_mut().map(|txn| self.queue_commit(txn)).collect();
        queued.into_iter().map(|queued| self.finish_queued(queued)).collect()
    }

    /// Take the locks a group is written under, with the WAL good and no flush
    /// unfinished.
    ///
    /// Lock order: `flush_lock`, then the commit lock (inside the group), then
    /// the WAL's. `flush_lock.read()`, held from before the append until after
    /// the publish, keeps a flush (`flush_lock.write()`) from rotating the
    /// memtable and replacing the WAL in between.
    // Inlined, as `write_group` is: moving a `Group` between them costs a lone
    // commit in memory a few percent.
    #[inline(always)]
    fn lock_for_group(&self) -> Result<(RwLockReadGuard<'_, ()>, Group<'_>)> {
        loop {
            let fg = self.flush_lock.read();
            // A flush failed and none has completed since (see `flush`): retry
            // it before applying anything, and refuse this write if it fails
            // again.
            if self.flush_unfinished() {
                drop(fg);
                self.finish_failed_flush()?;
                continue;
            }
            let group = self.txn_manager.start_group();
            self.refuse_if_dead()?;
            // Checked again now that no other commit can run: the one this
            // waited for may have left the WAL bad.
            if !self.flush_unfinished() {
                return Ok((fg, group));
            }
        }
    }

    /// Write `group` to the WAL, durably if so configured, apply it and publish
    /// it, all of it or nothing, and let go of the locks. `progress` says how far
    /// it got, should this panic.
    #[inline(always)]
    fn write_group(
        &self,
        fg: RwLockReadGuard<'_, ()>,
        mut group: Group<'_>,
        progress: &mut Progress,
    ) -> std::result::Result<(), Failure> {
        // Dropped before `group` and `fg` if this unwinds: the tree must be dead
        // before anyone else gets the locks.
        let mut writing = Writing::start(&self.dead, progress);
        if let Some(wal) = &self.wal {
            let mut wal = wal.lock();
            let start = wal.end();
            let mut logged = wal.append_commits(group.commits().iter().map(GroupCommit::logged));
            if logged.is_ok() && self.config.sync_on_commit {
                self.wal_syncs.fetch_add(1, Ordering::Relaxed);
                logged = wal.sync();
            }
            if let Err(error) = logged {
                let failed_bytes = self.undo_failed_append(&mut wal, start);
                drop(wal);
                writing.failed();
                // Nothing was applied, and nobody can have seen any of it.
                drop(group);
                drop(fg);
                return Err(self.settle_failure(error, failed_bytes));
            }
        }
        // The active memtable cannot rotate under us: rotating needs
        // `flush_lock.write()`, and we hold `.read()`.
        let mt = Arc::clone(&self.levels().active);
        for commit in group.commits() {
            mt.delete_ranges(&commit.ranges, commit.version);
            for (key, value) in commit.writes() {
                match value {
                    Some(v) => mt.put(key, commit.version, v.clone()),
                    None => mt.delete(key, commit.version),
                }
            }
            crash_inject::hit(Site::GroupMidApply);
        }
        group.publish();
        writing.published();
        crash_inject::hit(Site::GroupAfterPublish);
        Ok(())
    }

    /// Repair the WAL after an append or fsync failed: take everything from
    /// `start` on, where the failed group's first batch went, off the file.
    ///
    /// Call it with the locks that keep other commits out still held. If the
    /// WAL is still bad afterwards, the tree's flush is marked unfinished
    /// before they are let go, so that every write from here on replaces the
    /// WAL before it applies anything, and is refused if that fails.
    fn undo_failed_append(&self, wal: &mut Wal, start: u64) -> FailedBytes {
        // A second process that took over the directory may have appended to
        // the file too; its commits are not ours to cut.
        let failed_bytes = match self.verify_owner() {
            Ok(()) => wal.cut_back(start),
            Err(_) => FailedBytes::Unknown,
        };
        if wal.is_bad() {
            self.flush_unfinished.store(true, Ordering::Release);
        }
        failed_bytes
    }

    /// What to tell the commits that failed with `error`. If their bytes may
    /// still be in the WAL, it is replaced at once, which settles that they are
    /// gone; only if that fails too does nobody know. Takes
    /// `flush_lock.write()`, so call it without any lock held.
    fn settle_failure(&self, error: Error, failed_bytes: FailedBytes) -> Failure {
        let replacing = match failed_bytes {
            FailedBytes::Gone => None,
            FailedBytes::Unknown => self.finish_failed_flush().err(),
        };
        Failure { error, replacing }
    }

    /// Fail if a commit panicked half-way (see the [module docs](self)). For
    /// whoever is about to write, with `flush_lock` held, or the commit lock:
    /// the tree dies under both.
    pub(super) fn refuse_if_dead(&self) -> Result<()> {
        if self.dead.load(Ordering::Acquire) {
            return Err(Error::Io(std::io::Error::other(
                "a commit panicked before it was complete: the store takes no more writes until \
                 it is opened again",
            )));
        }
        Ok(())
    }

    /// How many times commits have fsynced the WAL since the tree was opened.
    /// With `sync_on_commit` on, commits that arrive together share one, so this
    /// against the number of commits says how much they do.
    pub fn wal_syncs(&self) -> u64 {
        self.wal_syncs.load(Ordering::Relaxed)
    }
}

impl<'m> GroupCommit<'m> {
    fn logged(&self) -> LoggedCommit<'_> {
        LoggedCommit { version: self.version, writes: self.writes(), ranges: &self.ranges }
    }
}

/// How far a group has got.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Progress {
    /// Nothing of it is in the WAL.
    NotWritten,
    /// Some of it may be in the WAL or the memtable, or it failed.
    Writing,
    /// It is durable, applied and visible.
    Published,
}

/// Exists while a group is written and applied; kills the tree if that unwinds.
struct Writing<'a> {
    dead: &'a AtomicBool,
    progress: &'a mut Progress,
    over: bool,
}

impl<'a> Writing<'a> {
    fn start(dead: &'a AtomicBool, progress: &'a mut Progress) -> Self {
        *progress = Progress::Writing;
        Self { dead, progress, over: false }
    }

    fn failed(&mut self) {
        self.over = true;
    }

    fn published(&mut self) {
        *self.progress = Progress::Published;
        self.over = true;
    }
}

impl Drop for Writing<'_> {
    fn drop(&mut self) {
        if !self.over {
            self.dead.store(true, Ordering::Release);
        }
    }
}

/// Why a group could not be written.
struct Failure {
    error: Error,
    /// Why the WAL could not be replaced either, if the outcome is unknown.
    replacing: Option<Error>,
}

impl Failure {
    /// The error for a member that was written.
    fn for_written(&self) -> Error {
        let Some(replacing) = &self.replacing else { return self.for_unwritten() };
        let error = &self.error;
        unknown_outcome(
            io_kind(error),
            &format!(
                "{error}; the outcome of this commit is unknown: its WAL record could be neither \
                 removed nor replaced ({replacing}), so it is not visible now but may be after \
                 a reopen"
            ),
        )
    }

    /// The error for a member that never was: it had lost to one that was.
    fn for_unwritten(&self) -> Error {
        // `io::Error` can't be cloned. The code of an OS error is all it holds.
        Error::Io(match &self.error {
            Error::Io(e) => match e.raw_os_error() {
                Some(code) => std::io::Error::from_raw_os_error(code),
                None => std::io::Error::new(e.kind(), e.to_string()),
            },
            other => std::io::Error::other(other.to_string()),
        })
    }
}

fn io_kind(error: &Error) -> std::io::ErrorKind {
    match error {
        Error::Io(e) => e.kind(),
        _ => std::io::ErrorKind::Other,
    }
}

fn unknown_outcome(kind: std::io::ErrorKind, message: &str) -> Error {
    Error::Io(std::io::Error::new(kind, message))
}

/// A queued commit, on its own thread. While it is queued the caller's
/// transaction is an empty one; it is put back with the outcome.
struct Queued<'t> {
    txn: &'t mut Transaction,
    slot: Arc<Slot>,
}

impl Queued<'_> {
    /// Put the transaction back and return the outcome, once it is there. A
    /// committed one gives up its snapshot; a failed one keeps it: the caller
    /// may commit it again, checked against every commit since.
    fn take_outcome(&mut self) -> Option<Result<u64>> {
        let (txn, outcome) = self.slot.take_answer()?;
        *self.txn = txn;
        if outcome.is_ok() {
            self.txn.release();
        }
        Some(outcome)
    }
}

impl Drop for Queued<'_> {
    /// Unwinding from a leader's work: the caller may catch it, and must not
    /// find an empty transaction, whose commit would succeed.
    fn drop(&mut self) {
        self.take_outcome();
    }
}

/// The thread that writes the next group. Dropped without
/// [`hand_off`](Self::hand_off), it is unwinding: it then answers whoever it
/// owes an answer, and hands off all the same.
struct Leader<'a> {
    tree: &'a LsmCore,
    own: Arc<Slot>,
    members: Vec<Member>,
    /// The version each of `members` commits at, `None` for one that lost to
    /// another. Empty until they are in the group.
    versions: Vec<Option<u64>>,
    progress: Progress,
    handed_off: bool,
}

impl<'a> Leader<'a> {
    fn new(tree: &'a LsmCore, own: Arc<Slot>) -> Self {
        Self {
            tree,
            own,
            members: Vec::new(),
            versions: Vec::new(),
            progress: Progress::NotWritten,
            handed_off: false,
        }
    }

    /// Write the next group and answer all of it, the leader's own commit
    /// included.
    fn lead(&mut self) {
        let tree = self.tree;
        let (fg, mut group) = match tree.lock_for_group() {
            Ok(locked) => locked,
            Err(e) => {
                // The next in the queue leads, tries again, and reports what
                // it finds itself.
                let own = tree.commit_queue.withdraw(&self.own);
                own.expect("a leader's commit is queued until it gathers").answer(Err(e));
                return;
            }
        };
        // As late as possible: whoever queued while this waited for the locks
        // is in.
        tree.pause_point(PausePoint::GroupBeforeGather);
        self.members = tree.commit_queue.gather();
        if self.members.iter().any(|m| m.txn.ranges().is_some()) {
            // As in `commit_alone`.
            group.start_key_log();
        }

        // A commit that loses to a published one need not wait for the fsync.
        let mut i = 0;
        while let Some(member) = self.members.get(i) {
            match group.check(&member.txn, &member.claims) {
                Ok(()) => i += 1,
                Err(e) => self.members.remove(i).answer(Err(e)),
            }
        }
        if self.members.is_empty() {
            return;
        }

        for member in &mut self.members {
            self.versions.push(group.add(&member.txn, &mut member.claims));
        }
        let written = tree.write_group(fg, group, &mut self.progress);
        tree.pause_point(PausePoint::GroupBeforeAnswer);
        self.answer_all(|version| match (&written, version) {
            (Ok(()), Some(version)) => Ok(version),
            (Ok(()), None) => Err(Error::WriteConflict),
            (Err(failure), Some(_)) => Err(failure.for_written()),
            (Err(failure), None) => Err(failure.for_unwritten()),
        });
    }

    /// Answer every member, given the version it was to commit at.
    fn answer_all(&mut self, outcome: impl Fn(Option<u64>) -> Result<u64>) {
        self.versions.resize(self.members.len(), None);
        // One at a time, so that none is forgotten whatever happens.
        while let Some(member) = self.members.pop() {
            let version = self.versions.pop().flatten();
            member.answer(outcome(version));
        }
    }

    fn hand_off(&mut self) {
        self.handed_off = true;
        self.tree.commit_queue.hand_off();
    }
}

impl Drop for Leader<'_> {
    fn drop(&mut self) {
        if self.handed_off {
            return;
        }
        let not_written = || {
            Error::Io(std::io::Error::other(
                "the thread committing this transaction with others panicked; it was not committed",
            ))
        };
        let progress = self.progress;
        self.answer_all(|version| match (progress, version) {
            (Progress::Published, Some(version)) => Ok(version),
            (Progress::Published, None) => Err(Error::WriteConflict),
            (Progress::Writing, Some(_)) => Err(unknown_outcome(
                std::io::ErrorKind::Other,
                "the thread committing this transaction with others panicked; the outcome of this \
                 commit is unknown: it is not visible now but may be after a reopen",
            )),
            (Progress::Writing, None) | (Progress::NotWritten, _) => Err(not_written()),
        });
        // Not gathered yet: its thread is this one, and must not be picked to
        // lead.
        if let Some(own) = self.tree.commit_queue.withdraw(&self.own) {
            own.answer(Err(not_written()));
        }
        self.tree.commit_queue.hand_off();
    }
}
