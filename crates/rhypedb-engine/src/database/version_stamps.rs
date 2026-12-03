//! Object generation stamps on the core: reading an object's version, the
//! snapshot generation a reader stamps covers with, bumping and rolling back
//! versions around writes, and [`PendingBumps`], which rolls a cutover chunk's
//! bumps back unless the chunk committed.

use bytes::Bytes;
use rhypedb_storage::key::KeyBuilder;

use crate::error::EngineResult;

use super::DatabaseCore;

impl DatabaseCore {
    pub fn object_version(&self, type_name: &str, object_id: u64) -> u64 {
        let Some(&type_id) = self.type_ids.get(type_name) else {
            return 0;
        };
        self.version_counters.read().get(type_id, object_id)
    }

    /// The generation of an object as of `txn`'s snapshot — what a cover
    /// writer stamps on a copy it read in that snapshot: the type's persisted
    /// epoch (`t:`, else 0) plus the object's own count (its `g:` key when it
    /// was ever updated, else 1 — born-at-1); the caller has already read the
    /// object in this snapshot, so it exists.
    ///
    /// Not the live counter ([`object_version`](Self::object_version)): writers
    /// bump that BEFORE committing, so a concurrent cover writer would stamp a
    /// generation whose content its snapshot can't see yet, and readers would
    /// trust the stale copy once the bump committed (GH #54).
    pub(super) fn snapshot_generation(
        &self,
        txn: &rhypedb_storage::mvcc::Transaction,
        type_id: u64,
        object_id: u64,
    ) -> EngineResult<u64> {
        let read = |key: Bytes, absent: u64| -> EngineResult<u64> {
            Ok(match self.storage.get(txn, &key)? {
                Some(v) if v.len() == 8 => u64::from_be_bytes(v[..].try_into().unwrap()),
                _ => absent,
            })
        };
        let own = read(KeyBuilder::object_version(type_id, object_id), 1)?;
        let epoch = read(KeyBuilder::type_epoch(type_id), 0)?;
        Ok(epoch + own)
    }

    /// Bump the object's generation; returns `(generation, own count)` — the
    /// generation to roll back with, and the value its `g:` key persists (the
    /// generation without the type epoch).
    pub(super) fn bump_version(&self, type_id: u64, object_id: u64) -> (u64, u64) {
        let mut counters = self.version_counters.write();
        let v = counters.bump(type_id, object_id);
        let own = counters.local(type_id, object_id);
        self.version_counter_count
            .store(counters.updated_len(), std::sync::atomic::Ordering::Relaxed);
        (v, own)
    }

    /// Undo a create's born-at-1 bump whose write didn't land (see
    /// [`VersionCounters::rollback_create`](super::VersionCounters::rollback_create)).
    pub(super) fn rollback_create_version(&self, type_id: u64, object_id: u64) {
        let mut counters = self.version_counters.write();
        counters.rollback_create(type_id, object_id);
        self.version_counter_count
            .store(counters.updated_len(), std::sync::atomic::Ordering::Relaxed);
    }

    /// Undo the bump that returned `bumped` (see [`VersionCounters::rollback`](super::VersionCounters::rollback):
    /// a no-op once another writer bumped past it).
    pub(super) fn rollback_version(&self, type_id: u64, object_id: u64, bumped: u64) {
        let mut counters = self.version_counters.write();
        counters.rollback(type_id, object_id, bumped);
        self.version_counter_count
            .store(counters.updated_len(), std::sync::atomic::Ordering::Relaxed);
    }

    pub(super) fn forget_version(&self, type_id: u64, object_id: u64) {
        let mut counters = self.version_counters.write();
        counters.forget(type_id, object_id);
        self.version_counter_count
            .store(counters.updated_len(), std::sync::atomic::Ordering::Relaxed);
    }
}

/// A cutover chunk's in-memory generation bumps, rolled back on every way out
/// of the chunk — an explicit abort, a retry, or an early `?` return — unless
/// the chunk committed. A leaked bump only makes copies read as stale until the
/// next committed bump, but nothing should leak it.
pub(super) struct PendingBumps<'a> {
    db: &'a DatabaseCore,
    type_id: u64,
    bumps: Vec<(u64, u64)>,
}

impl<'a> PendingBumps<'a> {
    pub(super) fn new(db: &'a DatabaseCore, type_id: u64) -> Self {
        PendingBumps { db, type_id, bumps: Vec::new() }
    }

    /// Record `(object_id, generation)` as bumped by this chunk.
    pub(super) fn push(&mut self, bump: (u64, u64)) {
        self.bumps.push(bump);
    }

    /// Undo every recorded bump now (the chunk is being aborted).
    pub(super) fn roll_back(&mut self) {
        for (object_id, generation) in self.bumps.drain(..) {
            self.db.rollback_version(self.type_id, object_id, generation);
        }
    }

    /// The chunk committed: keep its bumps.
    pub(super) fn committed(&mut self) {
        self.bumps.clear();
    }
}

impl Drop for PendingBumps<'_> {
    fn drop(&mut self) {
        self.roll_back();
    }
}
