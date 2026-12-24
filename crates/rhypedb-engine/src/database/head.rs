//! The head version: the database's latest committed version.

use super::DatabaseCore;

impl DatabaseCore {
    /// The latest committed version: the number every [`ChangeEvent`] carries
    /// as `version` for the commit that produced it. `0` until the first
    /// commit; each commit takes a larger version than every commit before it.
    ///
    /// It is a number to compare with, not something to read at: it holds no
    /// versions against compaction, and no read takes it (take a
    /// [`read_snapshot`](Self::read_snapshot) for that). It is for lining a
    /// change feed up with reads. Subscribe first, then read the head `h`, then read state; every
    /// commit `<= h` is in those reads, so skip events with `version <= h`, and
    /// every commit `> h` arrives as an event.
    ///
    /// Guarantees:
    ///
    /// - **A returned write is at or below the head.** Once a write call
    ///   (`create`, `update`, `delete`, …) has returned, `head_version()`
    ///   returns at least its commit version, on any thread.
    /// - **Monotonic.** A later call never returns a smaller value.
    /// - **Reads after it see everything up to it.** A read started after
    ///   `head_version()` returned `h` observes every commit `<= h` in the
    ///   stored objects and their scalar, unique and relation indexes. The
    ///   full-text index and vector embeddings are derived after a commit
    ///   becomes visible, so for a commit still in flight when the head was
    ///   read, `.matches` / `.similar` may briefly trail it.
    ///
    /// [`ChangeEvent`]: rhypedb_subscribe::ChangeEvent
    pub fn head_version(&self) -> u64 {
        self.storage.txn_manager().current_version()
    }
}
