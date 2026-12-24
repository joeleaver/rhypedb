//! [`TombstoneLog`]: a memtable's range tombstones, which keep arriving.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use parking_lot::RwLock;

use super::{RangeTombstone, TombstoneSet};

/// An append-only collection of range tombstones that readers see as a few
/// immutable [`TombstoneSet`]s.
///
/// Appending adds a small set, then merges it with its neighbours while they
/// are no bigger, so set sizes at least double from newest to oldest: `n`
/// appends rebuild each tombstone `O(log n)` times, and a reader meets at most
/// `O(log n)` sets.
#[derive(Default)]
pub(crate) struct TombstoneLog {
    /// How many tombstones there are, so a memtable without any is recognised
    /// without taking the lock.
    count: AtomicUsize,
    /// Oldest (largest) first.
    sets: RwLock<Vec<Arc<TombstoneSet>>>,
}

impl TombstoneLog {
    pub(crate) fn is_empty(&self) -> bool {
        self.count.load(Ordering::Acquire) == 0
    }

    /// Add `tombstones`. Appends are serialized by the caller (the commit lock);
    /// the version they carry is published to readers only afterwards.
    pub(crate) fn append(&self, tombstones: Vec<RangeTombstone>) {
        if tombstones.is_empty() {
            return;
        }
        let added = tombstones.len();
        let mut sets = self.sets.read().clone();
        let mut merged = tombstones;
        while sets.last().is_some_and(|s| s.tombstones().len() <= merged.len()) {
            let older = sets.pop().expect("just seen");
            merged.extend_from_slice(older.tombstones());
        }
        sets.push(Arc::new(TombstoneSet::new(merged)));
        // Built outside the lock, so a reader waits only for the swap.
        *self.sets.write() = sets;
        self.count.fetch_add(added, Ordering::Release);
    }

    pub(crate) fn sets(&self) -> Vec<Arc<TombstoneSet>> {
        if self.is_empty() {
            return Vec::new();
        }
        self.sets.read().clone()
    }

    /// Every tombstone, in no particular order.
    pub(crate) fn tombstones(&self) -> Vec<RangeTombstone> {
        self.sets().iter().flat_map(|s| s.tombstones().iter().cloned()).collect()
    }
}
