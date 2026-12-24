//! Compaction: merging runs of SSTs (size-tiered or all at once) with version
//! GC, inline or on the background worker.

use std::io::Write as _;
use std::collections::HashSet;
use std::path::Path;
use std::sync::Arc;

use bytes::Bytes;

use crate::crash_inject::{self, Site};
use crate::sst::{SstReader, SstWriter};
use crate::{Error, Result};

use super::{CompactionState, LsmCore, discard_sst_tmp};

mod high_water;
mod merge_job;

use merge_job::MergeJob;

impl LsmCore {
    /// Compact ALL SST files into a single new SST (a "major" compaction),
    /// dropping versions that no transaction or read in progress can see, and
    /// tombstones that no longer shadow anything.
    ///
    /// Synchronous: blocks until the merge is done. Acquires
    /// `compaction_mutex` so it serializes against the background worker
    /// (avoids two concurrent merges racing on the final swap).
    pub fn compact(&self) -> Result<()> {
        let _guard = self.compaction_mutex.lock();
        let result = self.compact_inner(CompactionScope::All).map(|_| ());
        crate::mem::maybe_release_free_memory();
        result
    }

    /// Run size-tiered compaction until no run qualifies (see
    /// [`pick_run`]). What the automatic trigger does — merges new
    /// data with data of similar size instead of rewriting the whole
    /// database every few flushes (GH #28). Synchronous.
    pub fn compact_tiered(&self) -> Result<()> {
        let _guard = self.compaction_mutex.lock();
        let mut merged = false;
        let result = loop {
            match self.compact_inner(CompactionScope::Tiered) {
                Ok(true) => merged = true,
                Ok(false) => break Ok(()),
                Err(e) => break Err(e),
            }
        };
        if merged {
            crate::mem::maybe_release_free_memory();
        }
        result
    }

    /// The compaction body — the bytes-moving work. Called by `compact`,
    /// `compact_tiered` and the background worker, all of which hold
    /// `compaction_mutex` so this body never runs concurrently with itself.
    /// Returns whether it merged anything.
    ///
    /// Memory is bounded by the number of inputs, not their size (GH #28):
    /// a k-way merge pulls one entry at a time from each input's block cursor
    /// and streams it to the writer, whose bloom filter is built as keys pass.
    fn compact_inner(&self, scope: CompactionScope) -> Result<bool> {
        // Destructive boundary: compaction writes a merged SST and unlinks the
        // inputs. Confirm data-dir ownership before mutating the SST set.
        self.verify_owner()?;

        let Some(job) = self.plan_merge(scope)? else {
            return Ok(false);
        };
        if self.in_memory {
            return self.compact_in_memory(job);
        }

        let sst_path = self.next_sst_path();

        // Compaction writes the WHOLE merged SST before unlinking any input, so
        // on a full disk it fails mid-write. Unlink the partial `.sst.tmp` on
        // that error path — otherwise each retry (the background worker
        // re-triggers) strands another one until a restart's open-time sweep.
        let discard_tmp = |_: &Error| discard_sst_tmp(&sst_path);
        let mut writer = SstWriter::new_with_key_bound(
            &sst_path,
            self.config.zone_extractor.clone(),
            self.config.block_compression,
            job.key_bound(),
        )
        .inspect_err(discard_tmp)?
        .with_ranges(job.output_ranges());

        // Fallible walks: a corrupt block ABORTS the compaction (propagated up)
        // BEFORE the merged SST is published and the inputs are deleted —
        // preserving the inputs. A silently-stopping walk would truncate the
        // merge and then the inputs would be unlinked = permanent data loss.
        job.write_entries(&mut writer).inspect_err(discard_tmp)?;

        let meta = writer.finish().inspect_err(discard_tmp)?;
        // CRASH BOUNDARY: merged SST published on disk, but the manifest still
        // names the inputs: reopen loads the inputs and deletes the merged SST
        // as an orphan.
        crash_inject::hit(Site::CompactionAfterMergedPublished);

        // Release our handles on the inputs before they can be deleted: once
        // no `Arc` remains, their mappings are unmapped (and on platforms that
        // refuse to delete a mapped file, the delete can succeed).
        let keep_empty = job.keeps_empty_output();
        let merged_paths = job.into_paths();

        let merged: HashSet<&Path> = merged_paths.iter().map(|p| p.as_path()).collect();
        let mut retire = merged_paths.clone();
        let new_reader = if meta.entry_count == 0 && !keep_empty {
            // Everything we merged was compacted away: the empty output is
            // never named, and goes with the inputs.
            retire.push(sst_path.clone());
            None
        } else {
            let reader =
                SstReader::open(&sst_path).inspect_err(|_| self.discard_unnamed_sst(&sst_path))?;
            Some(Arc::new(reader))
        };
        let added = new_reader.as_ref().map(|_| sst_path.as_path());

        // Splice the output in where the merged run was, PRESERVING every SST
        // outside the run — older ones before it, and newer ones after it
        // (including any flushed while the merge ran). This keeps the SST list
        // oldest→newest, so point reads' newest-first `.rev()` and the scan
        // readers' oldest-first merge both resolve the newest version of every
        // key. The manifest records this exact order, so it survives a restart.
        // From the manifest write on, the inputs are superseded: they are
        // never loaded again, whether or not their delete below succeeds.
        self.publish_ssts(
            |levels| levels.with_run_replaced(&merged, new_reader.clone()),
            retire,
            added,
        )?;
        // CRASH BOUNDARY: manifest names the merged SST, inputs still on disk:
        // reopen deletes the inputs without reading them.
        crash_inject::hit(Site::CompactionAfterSwap);

        // Delete the inputs (and any earlier leftover). A reader still mapping
        // one may make the platform refuse; it stays queued and is retried
        // after the next flush or compaction, and at the next open.
        self.sweep_obsolete();

        Ok(true)
    }

    /// The in-memory body of [`compact_inner`](Self::compact_inner): the same
    /// merge, into an SST held as bytes, spliced in where
    /// the run was. The inputs are freed when their last reader lets go.
    fn compact_in_memory(&self, job: MergeJob) -> Result<bool> {
        let sst_id = self
            .next_sst_id
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let mut writer = SstWriter::new_in_memory(
            format!("{sst_id:08}.sst"),
            self.config.zone_extractor.clone(),
            self.config.block_compression,
            job.key_bound(),
        )?
        .with_ranges(job.output_ranges());
        job.write_entries(&mut writer)?;
        let (meta, reader) = writer.finish_in_memory()?;
        let output = (meta.entry_count > 0 || job.keeps_empty_output()).then(|| Arc::new(reader));
        let merged_paths = job.into_paths();
        let merged: HashSet<&Path> = merged_paths.iter().map(|p| p.as_path()).collect();
        self.publish_levels(|levels| levels.with_run_replaced(&merged, output));
        Ok(true)
    }
}

/// Background compaction worker. Owns a `Weak<LsmCore>` — the core, never the
/// [`LsmTree`](super::LsmTree) handle — so it can't keep a caller's handle alive or be the one
/// that drops it. `LsmTree`'s `Drop` flips the shutdown flag and joins this
/// thread before the core drops.
pub(super) fn compaction_worker(
    state: Arc<(parking_lot::Mutex<CompactionState>, parking_lot::Condvar)>,
    weak: std::sync::Weak<LsmCore>,
) {
    // The last compaction error logged, so a failure that repeats on every
    // signal is logged once.
    let mut last_error: Option<String> = None;
    loop {
        // Phase A: wait for work. Block on the condvar until something
        // sets `pending` or `shutdown`. Coalescing falls out for free —
        // many `signal_compaction()` calls between two iterations all
        // collapse to one `pending = true`.
        let mut guard = state.0.lock();
        while !guard.pending && !guard.shutdown {
            // While a range tombstone is pinned by a snapshot, check now and
            // then whether a release has freed it (see `super::reclaim`).
            let pinned = weak.upgrade().is_some_and(|lsm| lsm.tombstones_pinned());
            if !pinned {
                state.1.wait(&mut guard);
            } else if state.1.wait_for(&mut guard, super::reclaim::RECHECK).timed_out()
                && weak.upgrade().is_some_and(|lsm| lsm.take_due_reclaim())
            {
                guard.pending = true;
            }
        }
        if guard.shutdown {
            break;
        }
        guard.pending = false;
        guard.running = true;
        drop(guard);

        // Phase B: do the work. If the tree has dropped underneath us,
        // exit cleanly — the shutdown notify would have arrived too.
        if let Some(lsm) = weak.upgrade() {
            #[cfg(test)]
            {
                let mut g = state.0.lock();
                while g.hold {
                    state.1.wait(&mut g);
                }
            }
            let _outer_guard = lsm.compaction_mutex.lock();
            // Size-tiered, repeated while a run qualifies (one merge can
            // complete the next tier). Stop early on shutdown. An error is
            // logged, once until it changes, and doesn't stop the worker: a
            // failed write is tried again on the next signal. (A damaged input
            // fails every time; its file stays, see "A damaged data file" in
            // the operations docs.)
            let mut merged = false;
            loop {
                match lsm.compact_inner(CompactionScope::Tiered) {
                    Ok(true) => (merged, last_error) = (true, None),
                    Ok(false) => {
                        last_error = None;
                        break;
                    }
                    Err(e) => {
                        let e = e.to_string();
                        if last_error.as_ref() != Some(&e) {
                            // Not `eprintln!`: it panics on a closed stderr,
                            // and the worker must live on to mark itself idle.
                            let _ = writeln!(
                                std::io::stderr(),
                                "rhypedb: a compaction in {} failed ({e}); it is retried after \
                                 the next flush",
                                lsm.config.data_dir.display()
                            );
                            last_error = Some(e);
                        }
                        break;
                    }
                }
                if state.0.lock().shutdown {
                    break;
                }
            }
            if merged {
                crate::mem::maybe_release_free_memory();
            }
        }

        // Phase C: mark idle and wake any `wait_for_compaction` callers.
        let mut guard = state.0.lock();
        guard.running = false;
        state.1.notify_all();
    }
    // Even after a clean shutdown exit, wake any waiters so they don't
    // spin forever (e.g. a test calling `wait_for_compaction` right
    // before the tree drops).
    let mut guard = state.0.lock();
    guard.pending = false;
    guard.running = false;
    state.1.notify_all();
}

/// Which SSTs a compaction merges.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CompactionScope {
    /// Every SST into one (explicit `compact()`).
    All,
    /// A contiguous run of similarly-sized SSTs ([`pick_run`]).
    Tiered,
}

/// An older SST joins a candidate run when it is at most this many times the
/// run's accumulated size. 1 means new data is merged with old data only once
/// it has grown to the old data's size, so each byte is rewritten about
/// log2(database / memtable) times over the database's life, instead of on
/// every compaction.
const TIER_SIZE_RATIO: u64 = 1;

/// Read-amplification backstop: with this many times `min_merge` SSTs and no
/// run qualifying by size, merge the cheapest window of `min_merge` anyway.
const MAX_SSTS_FACTOR: usize = 8;

/// Size-tiered run selection over SST sizes ordered oldest → newest. Returns
/// a contiguous index range to merge, or `None`.
///
/// Candidate runs start at each file from the newest down and grow toward
/// older files while the next older file is no bigger than
/// `TIER_SIZE_RATIO` × the run so far; the first run of at least `min_merge`
/// files wins. Merging new data with data of similar size keeps the cost of
/// a compaction proportional to the data being merged, not to the database
/// (GH #28: merging everything rewrote a 275 MB file every 16 MB of writes).
///
/// Where the next older file is too big, `reaches(run)` may still take the run
/// further back: to the start of the nearest older files that the run's range
/// tombstones hide at least half of, so that the merge frees at least half of
/// what it adds. A tombstone is tiny beside the rows it hides; by size alone
/// it would reach them only once as much new data had been written as it
/// deleted. The hidden rows need not be next to the tombstones: under time-
/// ordered keys, a purge of the oldest keys hides rows of the oldest file only.
/// Such a run needs no `min_merge` files: two will do, as that merge is how
/// the deleted rows go. (After a long-held snapshot is released, the
/// tombstones written meanwhile may all be in one small file, merged by
/// ordinary tiering, beside the one file holding their rows.) `reaches` is
/// asked about a growing run, for each `end` from the newest down.
pub(super) fn pick_run(
    sizes: &[u64],
    min_merge: usize,
    mut reaches: impl FnMut(std::ops::Range<usize>) -> Option<usize>,
) -> Option<std::ops::Range<usize>> {
    let min_merge = min_merge.max(2);
    let n = sizes.len();
    for end in (0..n).rev() {
        let mut start = end;
        let mut sum = sizes[end];
        let mut reclaims = false;
        while start > 0 {
            let older = start - 1;
            let next = if sizes[older] <= sum.saturating_mul(TIER_SIZE_RATIO) {
                older
            } else if let Some(to) = reaches(start..end + 1) {
                debug_assert!(to < start);
                reclaims = true;
                to
            } else {
                break;
            };
            sum = sizes[next..start].iter().fold(sum, |sum, &s| sum.saturating_add(s));
            start = next;
        }
        let len = end + 1 - start;
        if len >= min_merge || (reclaims && len >= 2) {
            return Some(start..end + 1);
        }
    }
    if n >= min_merge.saturating_mul(MAX_SSTS_FACTOR) {
        let start = (0..=n - min_merge)
            .min_by_key(|&i| sizes[i..i + min_merge].iter().sum::<u64>())
            .expect("n >= min_merge");
        return Some(start..start + min_merge);
    }
    None
}

/// Streaming k-way merge of SSTs' entries in internal-key order, holding one
/// block per input. An internal key present in more than one input (left by a
/// compaction that crashed before unlinking its inputs) is yielded once — its
/// copies are identical, or a range tombstone hides them all and the older one
/// is what a merge kept to record the key's id (see [`high_water`]). (Visible to `lsm::tests`, whose model of a release
/// before the SST manifest compacts with it.)
pub(super) struct KWayMerge<'a> {
    cursors: Vec<crate::sst::SstEntryCursor<'a>>,
    /// Each cursor's current entry's value; its key lives in `heap`.
    heads: Vec<Option<Bytes>>,
    heap: std::collections::BinaryHeap<std::cmp::Reverse<(Bytes, usize)>>,
    last: Option<Bytes>,
}

impl<'a> KWayMerge<'a> {
    pub(super) fn new(inputs: &'a [Arc<SstReader>]) -> Result<Self> {
        let mut m = Self {
            // Each input is walked once, front to back: hand its pages back as
            // the merge moves past them instead of mapping the whole file in.
            cursors: inputs.iter().map(|r| r.entry_cursor_releasing()).collect(),
            heads: vec![None; inputs.len()],
            heap: std::collections::BinaryHeap::with_capacity(inputs.len()),
            last: None,
        };
        for i in 0..m.cursors.len() {
            m.advance(i)?;
        }
        Ok(m)
    }

    fn advance(&mut self, i: usize) -> Result<()> {
        if let Some(entry) = self.cursors[i].next() {
            let (key, value) = entry?;
            self.heads[i] = value;
            self.heap.push(std::cmp::Reverse((key, i)));
        }
        Ok(())
    }

    pub(super) fn next_entry(&mut self) -> Result<Option<(Bytes, Option<Bytes>)>> {
        while let Some(std::cmp::Reverse((key, i))) = self.heap.pop() {
            let value = self.heads[i].take();
            self.advance(i)?;
            if self.last.as_ref() == Some(&key) {
                continue;
            }
            self.last = Some(key.clone());
            return Ok(Some((key, value)));
        }
        Ok(None)
    }
}

/// Decides which merged entries a compaction keeps.
///
/// Per user key, entries arrive newest version first (the version is stored
/// bit-complemented). Keep every version down to AND INCLUDING the "floor" —
/// the newest version `<= gc_horizon`, the value the OLDEST active reader
/// still sees; every version strictly older than the floor is invisible to all
/// readers and is dropped. (Keeping only "latest + versions >= gc_horizon"
/// would wrongly drop a floor STRICTLY BELOW gc_horizon, stranding a
/// long-lived reader.) With no active reader, `gc_horizon` is the visible
/// version and this collapses to "keep only the latest".
///
/// When the merge is bottommost (no older SST outside it), a floor that is a
/// TOMBSTONE shadows nothing any reader can see, so it is dropped too
/// ([`Verdict::DropErased`]). The merge still keeps one such tombstone per
/// object type, the highest id's, so the store never forgets an object id it
/// handed out (see [`high_water`]).
///
/// A key's entries are NOT always adjacent: internal keys are compared as raw
/// bytes, so a key extending `K` with 0xFF bytes can sort between two of K's
/// versions (GH #27). K's entries all lie in `[K ‖ 00×8, K ‖ FF×8]`, so this
/// tracks every key whose range is still open — at most the keys that are
/// prefixes of the current one, in practice one — instead of only the
/// previous key, which would re-emit K's older versions as if new (and
/// resurrect a deleted value once its tombstone is dropped).
pub(super) struct VersionGc {
    gc_horizon: u64,
    bottommost: bool,
    open: Vec<OpenKey>,
    spare: Vec<Vec<u8>>,
}

struct OpenKey {
    user_key: Vec<u8>,
    floor_kept: bool,
    /// Some entry of this key was kept (written to the output).
    kept_any: bool,
}

/// What [`VersionGc::verdict`] decides for one entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Verdict {
    /// Write the entry.
    Keep,
    /// Drop it: a version no reader can see, below a kept one or below the
    /// floor.
    Drop,
    /// Drop it: the floor of a bottommost merge is a tombstone, and no newer
    /// version of its key was kept, so the key leaves the output entirely.
    /// The merge gives the same verdict for an entry a range tombstone hides.
    DropErased,
}

impl VersionGc {
    pub(super) fn new(gc_horizon: u64, bottommost: bool) -> Self {
        Self {
            gc_horizon,
            bottommost,
            open: Vec::new(),
            spare: Vec::new(),
        }
    }

    /// Whether to write `internal_key` (`is_tombstone`: its value is a delete).
    /// The merge itself goes through [`verdict`](Self::verdict); this is the
    /// plain GC an older release's compaction applies, for the tests that
    /// replay one.
    #[cfg(test)]
    pub(super) fn keep(&mut self, internal_key: &[u8], is_tombstone: bool) -> bool {
        self.verdict(internal_key, is_tombstone) == Verdict::Keep
    }

    /// [`keep`](Self::keep), telling apart the drop that erases a key (see
    /// [`Verdict::DropErased`]).
    pub(super) fn verdict(&mut self, internal_key: &[u8], is_tombstone: bool) -> Verdict {
        if internal_key.len() < 8 {
            return Verdict::Drop;
        }
        let user_key = &internal_key[..internal_key.len() - 8];
        let version =
            !u64::from_be_bytes(internal_key[internal_key.len() - 8..].try_into().unwrap());

        // Close every key whose range this entry is past.
        let mut i = 0;
        while i < self.open.len() {
            let past = internal_key
                .iter()
                .cmp(self.open[i].user_key.iter().chain([0xFFu8; 8].iter()))
                == std::cmp::Ordering::Greater;
            if past {
                self.spare.push(self.open.swap_remove(i).user_key);
            } else {
                i += 1;
            }
        }
        let idx = match self.open.iter().position(|o| o.user_key == user_key) {
            Some(idx) => idx,
            None => {
                // First (newest) entry of this key.
                let mut buf = self.spare.pop().unwrap_or_default();
                buf.clear();
                buf.extend_from_slice(user_key);
                self.open.push(OpenKey {
                    user_key: buf,
                    floor_kept: false,
                    kept_any: false,
                });
                self.open.len() - 1
            }
        };
        let key = &mut self.open[idx];
        if key.floor_kept {
            return Verdict::Drop;
        }
        if version <= self.gc_horizon {
            key.floor_kept = true;
            if is_tombstone && self.bottommost {
                return if key.kept_any {
                    Verdict::Drop
                } else {
                    Verdict::DropErased
                };
            }
        }
        key.kept_any = true;
        Verdict::Keep
    }
}
