//! One merge, planned: which SSTs it takes, and what becomes of their entries
//! and range tombstones.

use std::path::PathBuf;
use std::sync::Arc;

use crate::Result;
use crate::lsm::{Levels, LsmCore};
use crate::memtable::MemValue;
use crate::range_delete::{MergedRanges, RangeUnion};
use crate::sst::{SstRanges, SstReader, SstWriter};

use super::high_water::HighWaterKeeper;
use super::{CompactionScope, KWayMerge, Verdict, VersionGc, pick_run};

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
        // The GC horizon is read AFTER the inputs are captured, once, and decides
        // which tombstones weigh in picking the run as well as every drop of the
        // merge, of entries and of range tombstones. No input can then hold a
        // version newer than the visible one the horizon starts from (a flush
        // excludes commits, so an SST holds only published versions), and
        // whatever snapshot is taken from here on is at least the horizon: no
        // read, in progress or to come, needs what this merge drops.
        let horizon = self.txn_manager.gc_horizon();
        self.note_pinned_tombstones(ssts, horizon);
        let run = match scope {
            CompactionScope::All if ssts.len() >= 2 => 0..ssts.len(),
            // Alone, a file can still hold rows its own tombstones hide.
            CompactionScope::All if ssts.iter().any(|s| s.tombstones().is_some()) => 0..1,
            CompactionScope::All => return Ok(None),
            CompactionScope::Tiered => {
                let sizes: Vec<u64> = ssts.iter().map(|s| s.file_size()).collect();
                let mut hidden = Hidden::new(ssts, horizon);
                let reaches = |run| hidden.reaches(run);
                match pick_run(&sizes, self.config.compact_trigger_ssts, reaches) {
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

/// What merging older SSTs with a run of newer ones would free: their rows
/// that the run's range tombstones hide from every reader.
///
/// Only tombstones at or below the GC horizon count. A reader may still be too
/// old for a newer one, so a merge must keep every row under it: counting it
/// would merge the same files again after every such delete, each time
/// rewriting the covered data whole and freeing nothing, for as long as the
/// snapshot is held (GH #146). Once the horizon passes it, it counts at the next
/// compaction, which the horizon's move starts (see `lsm::reclaim`).
///
/// What a counted tombstone covers in an older SST is hidden from every
/// reader: that SST was flushed before the tombstone's commit, so its entries
/// are older than it. So a merge picked for it frees it, and the same files are
/// not picked again for the same tombstones. (One entry per object type may
/// stay, to record its highest id; see [`super::high_water`]. A file of little
/// else can count as hidden again under a later delete, but it is tiny, and
/// every merge leaves fewer files.) (The bytes are estimated from the
/// block index, by [`SstReader::size_between`]; the estimate only decides the
/// pick, never what is dropped.)
struct Hidden<'a> {
    ssts: &'a [Arc<SstReader>],
    /// Each SST's tombstones at or below the horizon, as disjoint ranges.
    settled: Vec<RangeUnion>,
    /// The run whose ranges `run_ranges` holds.
    run: std::ops::Range<usize>,
    run_ranges: RangeUnion,
    /// The bytes of each SST that `run_ranges` hide, as far as asked: each is
    /// looked up once while the ranges stay the same.
    hidden: Vec<Option<u64>>,
}

impl<'a> Hidden<'a> {
    fn new(ssts: &'a [Arc<SstReader>], horizon: u64) -> Self {
        let settled = ssts
            .iter()
            .map(|sst| {
                let mut ranges = RangeUnion::default();
                let tombstones = sst.tombstones().map(|t| t.tombstones()).unwrap_or_default();
                for t in tombstones.iter().filter(|t| t.version <= horizon) {
                    ranges.insert(t.from.clone(), t.to.clone());
                }
                ranges
            })
            .collect();
        let hidden = vec![None; ssts.len()];
        Self { ssts, settled, run: 0..0, run_ranges: RangeUnion::default(), hidden }
    }

    /// The start of the nearest older files, `ssts[start..run.start]`, that
    /// the tombstones of `ssts[run]` hide at least half of; `None` if there are
    /// none.
    fn reaches(&mut self, run: std::ops::Range<usize>) -> Option<usize> {
        // The picker grows a run toward older files: add the new files' ranges
        // to those of the run so far.
        if self.run.end != run.end || self.run.start < run.start {
            self.run = run.end..run.end;
            self.run_ranges = RangeUnion::default();
            self.hidden.fill(None);
        }
        while self.run.start > run.start {
            self.run.start -= 1;
            if !self.settled[self.run.start].is_empty() {
                for (from, to) in self.settled[self.run.start].iter() {
                    self.run_ranges.insert(from.clone(), to.clone());
                }
                self.hidden.fill(None);
            }
        }
        if self.run_ranges.is_empty() {
            return None;
        }
        let (mut hidden, mut size) = (0u64, 0u64);
        for start in (0..run.start).rev() {
            let sst = &self.ssts[start];
            let ranges = &self.run_ranges;
            let in_sst = *self.hidden[start].get_or_insert_with(|| {
                ranges.iter().fold(0u64, |n, (from, to)| n.saturating_add(sst.size_between(from, to)))
            });
            hidden = hidden.saturating_add(in_sst);
            size = size.saturating_add(sst.file_size());
            if hidden.saturating_mul(2) >= size {
                return Some(start);
            }
        }
        None
    }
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
    /// see, now or later, but keeping a record of each type's highest object id
    /// (see [`super::high_water`]).
    pub(super) fn write_entries(&self, writer: &mut SstWriter) -> Result<()> {
        let mut merge = KWayMerge::new(&self.inputs)?;
        let mut gc = VersionGc::new(self.horizon, self.bottommost);
        let mut dropped = self.ranges.as_ref().and_then(|r| r.merged.dropped());
        let mut keeper = HighWaterKeeper::default();
        let mut add = |key: &[u8], value: &MemValue| writer.add(key, value);
        while let Some((key, value)) = merge.next_entry()? {
            // Every key read has a version: a block holding one too short for
            // it is refused (see `crate::sst::reader::block`).
            let hidden = dropped.as_mut().is_some_and(|dropped| {
                let (user_key, version) = crate::key::split_internal_key(&key);
                dropped.hiding(user_key, version).is_some()
            });
            let verdict = if hidden {
                // Older versions of the key are below this one, so the same
                // tombstone drops them too: the version GC need not know.
                Verdict::DropErased
            } else {
                gc.verdict(&key, value.is_none())
            };
            keeper.admit(key, &value, verdict, &mut add)?;
        }
        keeper.finish(&mut add)
    }

    /// Let go of the inputs; their paths.
    pub(super) fn into_paths(self) -> Vec<PathBuf> {
        self.inputs.iter().map(|s| s.path().to_path_buf()).collect()
    }
}
