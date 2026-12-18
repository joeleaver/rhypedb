//! Flushing memtables to SSTs, and what a flush that fails leaves behind.
//!
//! A flush freezes the active memtable onto the frozen list, writes each
//! frozen memtable to an SST (oldest first), and then replaces the WAL with an
//! empty one, since every row it held is now in an SST.
//!
//! A flush can fail part-way: the disk fills while an SST is written, the
//! manifest cannot be written, the fresh WAL cannot be put in place. Nothing
//! acknowledged may be lost or hidden when it does, so:
//!
//! - **A frozen memtable stays frozen until its own SST is published.** It
//!   remains on the frozen list, where every read still finds its rows, and
//!   the next flush writes it out first, before it freezes the active
//!   memtable. Frozen memtables therefore reach SSTs strictly in the order
//!   they were frozen, so every frozen memtable is newer than every SST and
//!   the read order (active, frozen newest first, SSTs newest first) still
//!   gives each key its newest value. At most one memtable is ever left
//!   frozen by failures: a flush that cannot write it never freezes another.
//! - **The WAL is replaced only when nothing is left frozen.** The WAL holds
//!   every row written since it was last replaced; while some of those rows
//!   are in no SST it is their only durable copy, so a later flush must not
//!   replace it until the stranded memtable is flushed too. A reopen then
//!   recovers them from the WAL.
//! - **Until a flush completes again, writes are refused.** A flush that
//!   failed marks the tree's flush unfinished. The next write retries the
//!   flush before it applies anything; if the retry fails too (the disk is
//!   still full), the write fails with that error and applies nothing. So a
//!   persistent failure neither grows memory nor the WAL without bound, and
//!   writers learn of it. Reads carry on throughout. Once a retry succeeds,
//!   writes resume without any intervention.
//!
//! A WAL that a failed commit left bad (see [`crate::wal`]) is an unfinished
//! flush too, whether or not any memtable holds rows: flushing is what replaces
//! the WAL, and until it has been replaced nothing may be appended to it.
//! Retrying can't make a full disk worse: a failed attempt removes what it
//! wrote, an attempt that got as far as the SST is not repeated, and each
//! refused write makes one attempt.
//!
//! A commit whose own threshold-triggered flush fails has already been
//! applied, durably, before that flush ran: it is acknowledged, and the
//! failure is reported to stderr and to the next writer instead.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use crate::crash_inject::{self, Site};
use crate::memtable::MemTable;
use crate::sst::{SstRanges, SstReader, SstWriter};
use crate::wal::{FreshWal, Wal};
use crate::{Error, Result};

use super::{FailPoint, Levels, LsmCore, PausePoint, discard_sst_tmp};

/// What the SST that `frozen` is flushed to carries beside its entries.
fn ranges_of(frozen: &MemTable) -> Option<SstRanges> {
    let tombstones = frozen.tombstones();
    (!tombstones.is_empty()).then_some(SstRanges { tombstones, version_floor: 0 })
}

impl LsmCore {
    /// Flush the active memtable to a new SST file, after first flushing any
    /// memtable an earlier, failed flush left frozen. On success no memtable
    /// is frozen and the WAL is empty.
    pub fn flush(&self) -> Result<()> {
        // Exclude all writers for the whole pass: the memtable rotate and the
        // WAL replacement must be atomic w.r.t. any concurrent writer's
        // `[WAL append + memtable write]` (which holds `flush_lock.read()`),
        // else a writer can land its row in the new memtable while its WAL
        // record is discarded → committed data lost across reopen.
        let _fg = self.flush_lock.write();
        self.flush_locked()
    }

    /// Whether a flush failed, or a commit left the WAL bad, and no flush has
    /// completed since. Read it while holding `flush_lock` (either side): a
    /// flush changes it only under `flush_lock.write()`. A commit may still set
    /// it under `flush_lock.read()`, inside the commit critical section, so a
    /// commit checks it again in there.
    pub(super) fn flush_unfinished(&self) -> bool {
        self.flush_unfinished.load(Ordering::Acquire)
    }

    /// Complete the flush a failed one left unfinished, unless another
    /// caller already has. A writer calls this before applying anything.
    pub(super) fn finish_failed_flush(&self) -> Result<()> {
        let _fg = self.flush_lock.write();
        if !self.flush_unfinished() {
            return Ok(());
        }
        self.flush_locked()
    }

    /// Check if the active memtable is large enough to flush. If a flush
    /// happens and the SST count crosses the auto-compaction threshold,
    /// either signal the background worker (when `background_compaction` is
    /// on) or run a compaction inline. Both are cheap to skip when the
    /// thresholds aren't crossed (just an atomic-ish read).
    ///
    /// Runs after a commit has been applied and published, so a failure here
    /// cannot fail that commit: a failed flush is reported to stderr and left
    /// unfinished for the next write to retry (and refuse on), and a failed
    /// inline compaction is retried after the next flush, as the background
    /// worker retries on its next signal.
    pub(super) fn maybe_flush(&self) {
        let size = self.levels().active.approximate_size();
        if size < self.config.memtable_flush_size {
            return;
        }
        if let Err(e) = self.flush() {
            eprintln!(
                "rhypedb: a memtable flush in {} failed ({e}); its rows stay in memory \
                 and in the WAL, and the next write retries it",
                self.config.data_dir.display()
            );
            return;
        }
        if self.compaction_due() {
            if self.config.background_compaction {
                self.signal_compaction();
            } else if let Err(e) = self.compact_tiered() {
                eprintln!(
                    "rhypedb: a compaction in {} failed ({e}); it is retried after \
                     the next flush",
                    self.config.data_dir.display()
                );
            }
        }
    }

    /// Whether a flush should start a size-tiered compaction: when SSTs pile
    /// up, or when one has range tombstones, which may by now hide rows in
    /// older files from every reader. The cost is per-flush (rare), but it
    /// pays back on every read path that probes blooms and merges across
    /// layers, and keeps the read amplification flat. Whether anything
    /// merges is [`pick_weighted_run`](super::compaction::pick_weighted_run)'s
    /// call: under a snapshot older than the tombstones nothing does, and the
    /// next flush after its release asks again (GH #146).
    pub(super) fn compaction_due(&self) -> bool {
        let trigger = self.config.compact_trigger_ssts;
        if trigger == usize::MAX {
            // Automatic compaction is off.
            return false;
        }
        let levels = self.levels();
        let ssts = &levels.ssts;
        ssts.len() >= trigger || (ssts.len() >= 2 && ssts.iter().any(|s| s.tombstones().is_some()))
    }

    /// Flush body, assuming the caller ALREADY holds `flush_lock.write()`.
    /// `flush_lock` is a non-reentrant `parking_lot::RwLock`, so a path that
    /// must flush WHILE holding the write lock (e.g. `snapshot_to`) calls this
    /// instead of `flush()` to avoid a self-deadlock.
    pub(super) fn flush_locked(&self) -> Result<()> {
        // Destructive boundary: this pass writes new SSTs (whose ids could
        // collide with a second writer's) and replaces the shared WAL. Confirm
        // we still own the data dir BEFORE touching either — on a foreign
        // owner-stamp this poisons the guard and aborts here, rather than
        // clobbering the other writer.
        self.verify_owner()?;
        let (stranded, active) = {
            let levels = self.levels();
            (levels.immutables.clone(), Arc::clone(&levels.active))
        };
        if stranded.is_empty() && active.is_empty() && !self.flush_unfinished() {
            return Ok(());
        }
        // Until this pass completes, the flush is unfinished: an error below
        // leaves it so, and the next write retries it (see the module docs).
        self.flush_unfinished.store(true, Ordering::Release);

        // The WAL is replaced below. If a failed commit's bytes are still in
        // it, they go now if they can: the steps before that may fail.
        //
        // Every row of the WAL is about to be durable in an SST. Its records
        // must be too, or a power failure (with `sync_on_commit` off) could
        // keep an SST with a delete beside a WAL with only an older put of the
        // key, which replays into a newer source and comes back to life.
        if let Some(wal) = &self.wal {
            let mut wal = wal.lock();
            wal.retry_cut();
            wal.sync_before_flush();
        }

        // A memtable a failed flush left frozen goes first: it is older than
        // the active one, and its SST must precede the active one's.
        for frozen in &stranded {
            self.flush_frozen(frozen)?;
        }

        if !active.is_empty() {
            // Rotate: the active memtable is frozen onto the frozen list and a
            // fresh one becomes active, in ONE publish — a reader sees the
            // frozen memtable either as active or as frozen, never neither.
            // Nothing else can rotate meanwhile: that needs
            // `flush_lock.write()`, held.
            self.publish_levels(Levels::rotated);
            self.pause_point(PausePoint::FlushAfterRotate);
            // CRASH BOUNDARY: memtable rotated + staged in RAM; nothing durable
            // has changed for it (no SST, WAL not replaced) — reopen recovers
            // it wholly from the WAL.
            crash_inject::hit(Site::FlushAfterMemtableRotate);
            self.flush_frozen(&active)?;
        }

        // Every row the WAL holds is now in an SST: nothing is frozen, and
        // no writer can have added to the active memtable (we hold
        // `flush_lock.write()`).
        if let Some(wal) = &self.wal {
            self.reset_wal(wal)?;
        }
        self.flush_unfinished.store(false, Ordering::Release);

        if !self.in_memory {
            // Retry deleting any superseded SST an earlier delete could not
            // remove.
            self.sweep_obsolete();
            // The flushed memtables (their skiplists and every key/value they
            // owned) are freed once the last reader drops them; hand those
            // pages back.
            drop(stranded);
            drop(active);
            crate::mem::maybe_release_free_memory();
        }
        Ok(())
    }

    /// Write `frozen`, a memtable on the frozen list, to a new SST and swap
    /// that SST in for it. On failure `frozen` stays on the frozen list.
    fn flush_frozen(&self, frozen: &Arc<MemTable>) -> Result<()> {
        self.fail_point(FailPoint::WriteSst)?;
        if self.in_memory {
            return self.flush_frozen_to_memory(frozen);
        }
        let sst_path = self.next_sst_path();

        // A failed write (typically ENOSPC) leaves a partial `.sst.tmp`; unlink
        // it on the error path so retries can't stack them up on a full disk.
        // (Not a Drop guard: a crash-injected panic must leave the tmp behind
        // for the open-time sweep, exactly like a real crash.)
        let discard_tmp = |_: &Error| discard_sst_tmp(&sst_path);
        // The memtable's entry count bounds its distinct keys, so the bloom
        // filter is built as entries stream out (no per-key buffering).
        let mut writer = SstWriter::new_with_key_bound(
            &sst_path,
            self.config.zone_extractor.clone(),
            self.config.block_compression,
            frozen.len(),
        )
        .inspect_err(discard_tmp)?
        .with_ranges(ranges_of(frozen));
        for (key, value) in frozen.iter() {
            writer.add(&key, &value).inspect_err(discard_tmp)?;
        }
        writer.finish().inspect_err(discard_tmp)?;
        // CRASH BOUNDARY: SST durable on disk, but NOT yet in the manifest and
        // the WAL is still full — reopen deletes the orphan SST and recovers
        // its rows from the WAL.
        crash_inject::hit(Site::FlushAfterSstFinish);

        // Open the new SST for reads, record it in the manifest, and swap it in
        // for the frozen memtable in ONE publish: a reader sees the rows in one
        // or the other, never in neither. Only once the manifest names the SST
        // may the WAL that also holds its rows be replaced.
        let reader =
            SstReader::open(&sst_path).inspect_err(|_| self.discard_unnamed_sst(&sst_path))?;
        let reader = Arc::new(reader);
        self.publish_ssts(
            |levels| levels.with_flushed(frozen, Arc::clone(&reader)),
            Vec::new(),
            Some(&sst_path),
        )?;
        // CRASH BOUNDARY: SST in the manifest and registered in RAM, WAL still
        // full: reopen loads the SST AND replays the WAL (idempotent
        // double-presence — the same versions dedupe).
        crash_inject::hit(Site::FlushAfterSstRegister);
        Ok(())
    }

    /// The in-memory form of [`flush_frozen`](Self::flush_frozen): the frozen
    /// memtable becomes an SST held as bytes.
    fn flush_frozen_to_memory(&self, frozen: &Arc<MemTable>) -> Result<()> {
        let sst_id = self
            .next_sst_id
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let mut writer = SstWriter::new_in_memory(
            format!("{sst_id:08}.sst"),
            self.config.zone_extractor.clone(),
            self.config.block_compression,
            frozen.len(),
        )?
        .with_ranges(ranges_of(frozen));
        for (key, value) in frozen.iter() {
            writer.add(&key, &value)?;
        }
        let (_, reader) = writer.finish_in_memory()?;
        // One publish, as on disk: the rows are never in neither.
        self.publish_levels(|levels| levels.with_flushed(frozen, Arc::new(reader)));
        Ok(())
    }

    /// Replace the WAL with an empty one, once every row it holds is in an
    /// SST. The fresh WAL is written beside it and renamed into place (see
    /// [`FreshWal`]), so a failure before the rename leaves the old WAL whole
    /// and in use.
    fn reset_wal(&self, wal: &parking_lot::Mutex<Wal>) -> Result<()> {
        let wal_path = self.config.data_dir.join("wal.log");
        // CRASH BOUNDARY: the flush↔WAL-replace race point. SSTs durable; WAL
        // about to be replaced. A crash here leaves SSTs + full WAL =
        // idempotent double-replay (the data-loss bug this ordering was fixed
        // to prevent).
        crash_inject::hit(Site::FlushBeforeWalReplace);
        let fresh = FreshWal::prepare(&wal_path)?;
        if let Err(e) = self.fail_point(FailPoint::ResetWal) {
            fresh.discard();
            return Err(e);
        }
        // Once the rename succeeds, `wal.log` names the fresh file: appends
        // must move to it at once, even if making the rename durable fails.
        *wal.lock() = fresh.install_with(|from, to| {
            self.fail_point(FailPoint::InstallWal)?;
            Ok(std::fs::rename(from, to)?)
        })?;
        self.fail_point(FailPoint::SyncWalDir)?;
        FreshWal::sync_dir(&wal_path)?;
        // CRASH BOUNDARY: WAL replaced by a fresh header; flushed data lives
        // only in the SSTs now.
        crash_inject::hit(Site::FlushAfterWalReplace);
        Ok(())
    }
}
