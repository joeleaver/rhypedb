//! Giving range-deleted space back once no reader can see it (GH #146).
//!
//! A compaction frees the rows a range tombstone hides only once the GC
//! horizon has passed the tombstone: before that, a reader may still see them.
//! While a snapshot older than a tombstone is held, run selection therefore
//! leaves the rows alone ([`pick_run`](super::compaction::pick_run)), and the
//! plan notes the oldest such tombstone here. Whatever then moves the horizon
//! past it starts a compaction, even if nothing is written:
//! - the end of a transaction (commit or abort), checked right there;
//! - the release of a read snapshot, which has no hook (it must stay cheap):
//!   the background worker checks every [`RECHECK`] while a tombstone is
//!   pinned. Without the worker, the next commit or abort does.
//!
//! At open no snapshot is held, so tombstones in the SSTs are noted as due.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Duration;

use crate::sst::SstReader;

use super::LsmCore;

/// How often the background worker checks whether a pinned tombstone is
/// free to drop.
pub(super) const RECHECK: Duration = Duration::from_secs(1);

/// None pinned.
pub(super) const NONE: u64 = u64::MAX;

impl LsmCore {
    /// Note the oldest range tombstone of `ssts` that a reader may still be too
    /// old for, at `horizon`. Called by every compaction plan, which sees the
    /// whole SST set.
    pub(super) fn note_pinned_tombstones(&self, ssts: &[Arc<SstReader>], horizon: u64) {
        let pinned = ssts
            .iter()
            .filter_map(|s| s.tombstones())
            .flat_map(|t| t.tombstones())
            .map(|t| t.version)
            .filter(|&v| v > horizon)
            .min()
            .unwrap_or(NONE);
        let was = self.pinned_tombstones.swap(pinned, Ordering::AcqRel);
        if was == NONE && pinned != NONE && self.config.background_compaction {
            // The worker may be waiting with no deadline: wake it to wait with
            // one. Under its lock, so the wake can't fall between its look at
            // `pinned_tombstones` and its wait.
            let _state = self.compaction_state.0.lock();
            self.compaction_state.1.notify_all();
        }
    }

    /// At open: any tombstone in the SSTs may hide rows no reader can see.
    pub(super) fn note_tombstones_at_open(&self) {
        if self.levels().ssts.iter().any(|s| s.tombstones().is_some()) {
            self.pinned_tombstones.store(0, Ordering::Release);
        }
    }

    /// Whether a tombstone is pinned, so the worker should check again later.
    pub(super) fn tombstones_pinned(&self) -> bool {
        self.config.compact_trigger_ssts != usize::MAX
            && self.pinned_tombstones.load(Ordering::Acquire) != NONE
    }

    /// Whether the horizon has passed the pinned tombstone; if so, it is
    /// cleared (the compaction's plan notes the next), so one horizon move
    /// starts one compaction.
    pub(super) fn take_due_reclaim(&self) -> bool {
        let pinned = self.pinned_tombstones.load(Ordering::Acquire);
        if pinned == NONE || self.config.compact_trigger_ssts == usize::MAX {
            return false;
        }
        self.txn_manager.gc_horizon() >= pinned
            && self
                .pinned_tombstones
                .compare_exchange(pinned, NONE, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
    }

    /// After a transaction ends: start a compaction if that freed a pinned
    /// tombstone. One atomic load when none is pinned.
    pub(super) fn reclaim_if_due(&self) {
        if self.take_due_reclaim() {
            self.start_compaction();
        }
    }

    /// Start a size-tiered compaction: signal the background worker, or run it
    /// inline. An inline failure is reported and retried on a later trigger,
    /// as the worker retries on its next signal.
    pub(super) fn start_compaction(&self) {
        if self.config.background_compaction {
            self.signal_compaction();
        } else if let Err(e) = self.compact_tiered() {
            eprintln!(
                "rhypedb: a compaction in {} failed ({e}); it is retried at the \
                 next flush or transaction end",
                self.config.data_dir.display()
            );
        }
    }
}
