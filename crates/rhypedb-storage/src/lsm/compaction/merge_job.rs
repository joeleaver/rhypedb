//! One merge, planned: which SSTs it takes, and what becomes of their entries
//! and range tombstones.

use std::path::PathBuf;
use std::sync::Arc;

use crate::Result;
use crate::lsm::{Levels, LsmCore};
use crate::range_delete::{MergedRanges, RangeUnion};
use crate::sst::{SstRanges, SstReader, SstWriter};

use super::{CompactionScope, KWayMerge, VersionGc, pick_tiered_run};

pub(super) struct MergeJob {
    /// Oldest → newest, contiguous in the tree's order.
    inputs: Vec<Arc<SstReader>>,
    /// No SST is older than the inputs.
    bottommost: bool,
    /// The GC horizon: no read, now or later, is at an older version.
    horizon: u64,
    /// `None` when no input is a range-delete file.
    ranges: Option<InputRanges>,
}

struct InputRanges {
    merged: MergedRanges,
    /// The highest version the inputs hold. The output states it even if what
    /// had it is dropped, so a reopen never issues a version twice.
    version_floor: u64,
    /// Whether releases that don't know range deletes must go on refusing the
    /// store: they always must, once it has used one, unless it has no files.
    marks_store: bool,
}

impl LsmCore {
    /// The merge `scope` asks for, or `None` if there is nothing to merge.
    pub(super) fn plan_merge(&self, scope: CompactionScope) -> Result<Option<MergeJob>> {
        // Capture the EXACT set of SSTs being merged from one view of the
        // sources. `flush()` only ever APPENDS to the SST list, so any SST that
        // appears after this view is a flush that raced the (lock-free) merge
        // and carries committed data we must NEITHER merge NOR delete. The run
        // is CONTIGUOUS in the oldest→newest order, so the merged output can
        // take its place without reordering shadowing between files.
        let levels = self.levels();
        let ssts = &levels.ssts;
        let run = match scope {
            CompactionScope::All if ssts.len() >= 2 => 0..ssts.len(),
            // Alone, a file can still hold rows its own tombstones hide.
            CompactionScope::All if ssts.iter().any(|s| s.tombstones().is_some()) => 0..1,
            CompactionScope::All => return Ok(None),
            CompactionScope::Tiered => {
                match pick_tiered_run(&merge_weights(ssts), self.config.compact_trigger_ssts) {
                    Some(run) => run,
                    None => return Ok(None),
                }
            }
        };
        // No SST older than the run: a tombstone at the run's floor then
        // shadows nothing and can go.
        let bottommost = run.start == 0;
        let newer = run.end;
        let inputs = ssts[run].to_vec();
        // The GC horizon is read AFTER the inputs are captured, once, and decides
        // every drop of the merge, of entries and of range tombstones. No input
        // can then hold a version newer than the visible one the horizon starts
        // from (a flush excludes commits, so an SST holds only published
        // versions), and whatever snapshot is taken from here on is at least the
        // horizon: no read, in progress or to come, needs what this merge drops.
        let horizon = self.txn_manager.gc_horizon();

        let ranges = if inputs.iter().any(|s| s.needs_range_deletes()) {
            let drop_through = if bottommost { lowest_version_outside(&levels, newer) } else { 0 };
            let tombstones = inputs.iter().filter_map(|s| s.tombstones()).cloned().collect();
            let mut version_floor = 0;
            for sst in &inputs {
                version_floor = version_floor.max(sst.max_version()?);
            }
            Some(InputRanges {
                merged: MergedRanges::plan(tombstones, horizon, drop_through),
                version_floor,
                marks_store: !self.in_memory,
            })
        } else {
            None
        };
        Ok(Some(MergeJob { inputs, bottommost, horizon, ranges }))
    }
}

/// The lowest version of any entry in a source newer than `ssts[..newer]`. A
/// bottommost merge may drop a range tombstone no higher than it: nothing
/// outside the merge is left for the tombstone to hide. Entries committed from
/// now on are newer than every tombstone in an SST.
fn lowest_version_outside(levels: &Levels, newer: usize) -> u64 {
    let ssts = levels.ssts[newer..].iter().map(|s| s.min_entry_version());
    let frozen = levels.immutables.iter().map(|mt| mt.min_entry_version());
    ssts.chain(frozen)
        .chain([levels.active.min_entry_version()])
        .min()
        .unwrap_or(u64::MAX)
}

/// The size of each SST as tiering sees it: its own, plus that of the older data
/// its range tombstones cover. A tombstone is tiny beside the rows it hides;
/// weighed by size alone, it would reach them only once as much new data had
/// been written as it deleted.
fn merge_weights(ssts: &[Arc<SstReader>]) -> Vec<u64> {
    let weigh = |(i, sst): (usize, &Arc<SstReader>)| {
        let mut weight = sst.file_size();
        if let Some(tombstones) = sst.tombstones() {
            let mut covered = RangeUnion::default();
            for t in tombstones.tombstones() {
                covered.insert(t.from.clone(), t.to.clone());
            }
            for (from, to) in covered.iter() {
                for older in &ssts[..i] {
                    weight = weight.saturating_add(older.size_between(from, to));
                }
            }
        }
        weight
    };
    ssts.iter().enumerate().map(weigh).collect()
}

impl MergeJob {
    /// An upper bound on the distinct keys of the output.
    pub(super) fn key_bound(&self) -> usize {
        self.inputs.iter().map(|s| s.max_entry_count()).sum()
    }

    /// What the output carries beside its entries.
    pub(super) fn output_ranges(&self) -> Option<SstRanges> {
        self.ranges.as_ref().map(|r| SstRanges {
            tombstones: r.merged.kept.clone(),
            version_floor: r.version_floor,
        })
    }

    /// Whether the output must be kept even if it has no entries.
    pub(super) fn keeps_empty_output(&self) -> bool {
        self.ranges.as_ref().is_some_and(|r| r.marks_store || !r.merged.kept.is_empty())
    }

    /// Merge the inputs' entries into `writer`, leaving out those no reader can
    /// see, now or later.
    pub(super) fn write_entries(&self, writer: &mut SstWriter) -> Result<()> {
        let mut merge = KWayMerge::new(&self.inputs)?;
        let mut gc = VersionGc::new(self.horizon, self.bottommost);
        let mut dropped = self.ranges.as_ref().and_then(|r| r.merged.dropped());
        while let Some((key, value)) = merge.next_entry()? {
            // Every key read has a version: a block holding one too short for
            // it is refused (see `crate::sst::reader::block`).
            if let Some(dropped) = &mut dropped {
                let (user_key, version) = crate::key::split_internal_key(&key);
                // Older versions of the key are below this one, so the same
                // tombstone drops them too: the version GC need not know.
                if dropped.hiding(user_key, version).is_some() {
                    continue;
                }
            }
            if gc.keep(&key, value.is_none()) {
                writer.add(&key, &value)?;
            }
        }
        Ok(())
    }

    /// Let go of the inputs; their paths.
    pub(super) fn into_paths(self) -> Vec<PathBuf> {
        self.inputs.iter().map(|s| s.path().to_path_buf()).collect()
    }
}
