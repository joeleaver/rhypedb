//! The tree's sources — active memtable, frozen memtables and SSTs — kept as
//! ONE immutable value that is replaced whole on every change.
//!
//! A flush moves rows from the active memtable to the frozen list and then
//! into an SST; a compaction swaps a run of SSTs for their merge. Readers take
//! no flush lock, so each of those hand-overs must be invisible to them: a
//! reader that saw the sources as separately locked lists could read one list
//! before a hand-over and the next after it, and find a committed row in
//! neither (the frozen memtable taken out of `active` before it was put on the
//! frozen list, or a scan reading the SSTs before a flush registered its SST
//! and the frozen list after the flush dropped that memtable).
//!
//! So the sources live together in one [`Levels`] behind one lock, and every
//! change publishes a whole new `Levels` in a single swap. A reader clones the
//! current `Arc<Levels>` (the lock is held only for that clone, never across
//! I/O or a whole flush) and reads every source from that one view, in any
//! order it likes; whatever it took, every committed row is in it.

use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;

use crate::memtable::MemTable;
use crate::sst::SstReader;

use super::LsmCore;
use super::pause::PausePoint;

/// One consistent view of every source a read consults.
pub(crate) struct Levels {
    /// The memtable commits write into.
    pub(crate) active: Arc<MemTable>,
    /// Frozen memtables awaiting (or in) a flush. Oldest → newest.
    pub(crate) immutables: Vec<Arc<MemTable>>,
    /// Oldest → newest. `Arc` so a compaction or a reader can hold them for a
    /// long read without holding any lock.
    pub(crate) ssts: Vec<Arc<SstReader>>,
}

impl Levels {
    /// A tree with `active` as its memtable and `ssts` (oldest → newest).
    pub(crate) fn new(active: Arc<MemTable>, ssts: Vec<Arc<SstReader>>) -> Self {
        Self {
            active,
            immutables: Vec::new(),
            ssts,
        }
    }

    /// The active memtable frozen onto the end of the frozen list, with a
    /// fresh, empty memtable active in its place.
    pub(crate) fn rotated(&self) -> Self {
        let mut immutables = self.immutables.clone();
        immutables.push(Arc::clone(&self.active));
        Self {
            active: Arc::new(MemTable::new()),
            immutables,
            ssts: self.ssts.clone(),
        }
    }

    /// `frozen` replaced by `sst`, the SST it was flushed to: both changes in
    /// one value, so no view holds neither.
    pub(crate) fn with_flushed(&self, frozen: &Arc<MemTable>, sst: Arc<SstReader>) -> Self {
        let mut ssts = self.ssts.clone();
        ssts.push(sst);
        Self {
            active: Arc::clone(&self.active),
            immutables: self
                .immutables
                .iter()
                .filter(|mt| !Arc::ptr_eq(mt, frozen))
                .cloned()
                .collect(),
            ssts,
        }
    }

    /// The SSTs whose paths are in `merged` (one contiguous run) replaced by
    /// `output`, their merge, at the run's place; every other SST — older
    /// ones before it and newer ones after it, including any flushed while
    /// the merge ran — kept in order. `None` drops the run outright (the
    /// merge came out empty).
    pub(crate) fn with_run_replaced(
        &self,
        merged: &HashSet<&Path>,
        output: Option<Arc<SstReader>>,
    ) -> Self {
        let mut output = output;
        let mut ssts = Vec::with_capacity(self.ssts.len() + 1);
        for sst in &self.ssts {
            if merged.contains(sst.path()) {
                if let Some(merged_sst) = output.take() {
                    ssts.push(merged_sst);
                }
            } else {
                ssts.push(Arc::clone(sst));
            }
        }
        Self {
            active: Arc::clone(&self.active),
            immutables: self.immutables.clone(),
            ssts,
        }
    }
}

impl LsmCore {
    /// The current sources, for the tree's own bookkeeping (flush, compaction,
    /// snapshots). Reads use [`read_view`](Self::read_view).
    pub(super) fn levels(&self) -> Arc<Levels> {
        Arc::clone(&self.levels.read())
    }

    /// The view a read consults: every source as of one instant. Holding it
    /// keeps its memtables and SSTs alive (an SST a compaction has since
    /// unlinked stays readable through its open mapping), and never blocks a
    /// flush or a compaction.
    pub(super) fn read_view(&self) -> Arc<Levels> {
        let view = self.levels();
        self.pause_point(PausePoint::ReadAfterView);
        view
    }

    /// Replace the sources with `change(current)`, in one swap. The lock is
    /// held only while `change` builds the new value (cheap: `Arc` clones),
    /// so concurrent changes cannot lose one another's update.
    pub(super) fn publish_levels(&self, change: impl FnOnce(&Levels) -> Levels) {
        let mut levels = self.levels.write();
        *levels = Arc::new(change(&levels));
    }
}
