//! The write paths: buffering a transaction's writes, committing them through
//! the WAL into the active memtable, flushing memtables to SSTs, and online
//! snapshots.

use std::path::Path;
use std::sync::Arc;

use bytes::Bytes;

use crate::crash_inject::{self, Site};
use crate::memtable::MemTable;
use crate::mvcc::Transaction;
use crate::sst::{SstReader, SstWriter};
use crate::wal::Wal;
use crate::{Error, Result};

use super::{Levels, LsmCore, PausePoint, SstSnapshotManifest, discard_sst_tmp};

impl LsmCore {
    /// Write a key-value pair within a transaction.
    pub fn put(&self, txn: &mut Transaction, user_key: &[u8], value: Bytes) -> Result<()> {
        // Buffer into the transaction. The write is applied to the WAL + memtable
        // atomically at commit (see `commit`); it is NOT durable or visible (even
        // to this txn) until then.
        txn.record_put(Bytes::copy_from_slice(user_key), value);
        Ok(())
    }

    /// Delete a key within a transaction.
    pub fn delete(&self, txn: &mut Transaction, user_key: &[u8]) -> Result<()> {
        // Buffer a tombstone; applied at commit (see `put` / `commit`).
        txn.record_delete(Bytes::copy_from_slice(user_key));
        Ok(())
    }

    /// Batched put within a transaction. Equivalent to calling `put` N times
    /// but takes the WAL mutex and the memtable read-lock exactly once and
    /// collapses the N WAL `write_all` syscalls into one. Used by paths that
    /// know they're about to issue many writes back-to-back (`create_batch`,
    /// link cascades), where per-call lock acquire + syscall overhead
    /// dominates the actual storage work.
    pub fn put_batch(&self, txn: &mut Transaction, entries: &[(Bytes, Bytes)]) -> Result<()> {
        if entries.is_empty() {
            return Ok(());
        }
        // Buffer the batch; applied as one framed WAL txn + memtable apply at
        // commit (see `commit`).
        for (key, value) in entries {
            txn.record_put(key.clone(), value.clone());
        }
        Ok(())
    }

    /// Batched delete within a transaction. Mirrors `put_batch`: one WAL
    /// mutex acquire + one `write_all` syscall for the whole tombstone
    /// batch, one memtable read-lock acquire for the inserts. Used by the
    /// cascade-delete path where a User-delete at K=100 ratings issues
    /// ~1,000 single deletes today — the per-call WAL + memtable lock
    /// overhead dominates, not the actual tombstone work.
    pub fn delete_batch(&self, txn: &mut Transaction, keys: &[Bytes]) -> Result<()> {
        if keys.is_empty() {
            return Ok(());
        }
        // Buffer the tombstone batch; applied at commit (see `commit`).
        for key in keys {
            txn.record_delete(key.clone());
        }
        Ok(())
    }

    /// Commit a transaction, checking for write-write conflicts. With the
    /// default `sync_on_commit = true` config, also fsyncs the WAL before
    /// returning — guarantees the writes survive a power loss. When the
    /// config opts out, the bytes still reach the kernel via the WAL's
    /// `write_all` (so a clean crash is recoverable) but no fsync syscall
    /// runs; matches Postgres's `fsync=off` mode.
    pub fn commit(&self, txn: &mut Transaction) -> Result<u64> {
        // Fail fast if a concurrent opener has been detected (poisoned guard):
        // cheap atomic load, no I/O. Keeps us from writing into a data dir a
        // second process has stamped (see `crate::lock`).
        if let Some(guard) = &self.dir_guard {
            guard.check_fenced()?;
        }
        // Apply the transaction's buffered writes durably, then publish.
        //
        // Lock order: `flush_lock.read()` (coordinate with flush's WAL truncate,
        // Step A) is acquired OUTSIDE the serialized commit critical section. The
        // apply closure runs INSIDE the txn_manager's `commit_mu`, AFTER the
        // conflict check + version reservation and BEFORE the version is
        // published — so a conflict loser's buffer is never applied, and the
        // reader-visible version never names a not-yet-applied version. Holding
        // `flush_lock.read()` across the WAL append + memtable apply means a
        // concurrent `flush()` (`flush_lock.write()`) cannot rotate the memtable +
        // truncate the WAL between them. `maybe_flush()` runs only AFTER both
        // locks are released (it needs `flush_lock.write()`).
        let version = {
            let _fg = self.flush_lock.read();
            self.txn_manager.commit(txn, |commit_version, writes| {
                if let Some(wal) = &self.wal {
                    let mut wal = wal.lock();
                    wal.append_txn(writes, commit_version)?;
                    if self.config.sync_on_commit {
                        wal.sync()?;
                    }
                }
                // The active memtable cannot rotate under us: rotating
                // needs `flush_lock.write()`, and we hold `.read()`.
                let mt = Arc::clone(&self.levels().active);
                for (key, value) in writes {
                    match value {
                        Some(v) => mt.put(key, commit_version, v.clone()),
                        None => mt.delete(key, commit_version),
                    }
                }
                Ok(())
            })?
        };
        self.maybe_flush()?;
        Ok(version)
    }

    /// Abort a transaction.
    pub fn abort(&self, txn: &mut Transaction) {
        self.txn_manager.abort(txn);
    }

    /// Check if the active memtable is large enough to flush. If a flush
    /// happens and the SST count crosses the auto-compaction threshold,
    /// either signal the background worker (when `background_compaction` is
    /// on) or run a compaction inline. Both are cheap to skip when the
    /// thresholds aren't crossed (just an atomic-ish read).
    fn maybe_flush(&self) -> Result<()> {
        let size = self.levels().active.approximate_size();
        if size >= self.config.memtable_flush_size {
            self.flush()?;
            // Trigger compaction when SSTs pile up. The cost is per-flush
            // (rare), but it pays back on every read path that probes blooms
            // and merges across layers. Keeps the read amplification flat.
            let sst_count = self.levels().ssts.len();
            if sst_count >= self.config.compact_trigger_ssts {
                if self.config.background_compaction {
                    self.signal_compaction();
                } else {
                    self.compact_tiered()?;
                }
            }
        }
        Ok(())
    }

    /// Mark a compaction as pending and wake the worker. Cheap: a mutex
    /// flip + one condvar notify. Idempotent — if a compaction is already
    /// pending or running, this just sets the flag again (the worker
    /// coalesces by re-checking the SST count when it picks up the job).
    pub(super) fn signal_compaction(&self) {
        let mut guard = self.compaction_state.0.lock();
        guard.pending = true;
        self.compaction_state.1.notify_one();
    }

    /// Block until no compaction is pending or running. Used by tests,
    /// benchmarks, and callers that want to observe a quiescent SST set
    /// before reading. Returns immediately when the worker is idle.
    pub fn wait_for_compaction(&self) {
        let mut guard = self.compaction_state.0.lock();
        while guard.pending || guard.running {
            self.compaction_state.1.wait(&mut guard);
        }
    }

    /// Flush the active memtable to a new SST file.
    pub fn flush(&self) -> Result<()> {
        // Exclude all writers for the whole pass: the memtable rotate and the
        // WAL truncate must be atomic w.r.t. any concurrent writer's
        // `[WAL append + memtable write]` (which holds `flush_lock.read()`),
        // else a writer can land its row in the new memtable while its WAL
        // record is truncated → committed data lost across reopen.
        let _fg = self.flush_lock.write();
        self.flush_locked()
    }

    /// Flush body, assuming the caller ALREADY holds `flush_lock.write()`.
    /// `flush_lock` is a non-reentrant `parking_lot::RwLock`, so a path that
    /// must flush WHILE holding the write lock (e.g. `snapshot_to`) calls this
    /// instead of `flush()` to avoid a self-deadlock.
    fn flush_locked(&self) -> Result<()> {
        // Destructive boundary: this pass writes a new SST (whose id could
        // collide with a second writer's) and truncates the shared WAL. Confirm
        // we still own the data dir BEFORE touching either — on a foreign
        // owner-stamp this poisons the guard and aborts here, rather than
        // clobbering the other writer.
        self.verify_owner()?;
        // Rotate: the active memtable is frozen onto the immutable list and a
        // fresh one becomes active, in ONE publish — a reader sees the frozen
        // memtable either as active or as immutable, never neither. Nothing
        // else can rotate meanwhile: that needs `flush_lock.write()`, held.
        let old_memtable = Arc::clone(&self.levels().active);
        if old_memtable.is_empty() {
            return Ok(());
        }
        self.publish_levels(Levels::rotated);
        self.pause_point(PausePoint::FlushAfterRotate);
        // CRASH BOUNDARY: memtable rotated + staged in RAM; nothing durable has
        // changed (no SST, WAL not truncated) — reopen recovers wholly from WAL.
        crash_inject::hit(Site::FlushAfterMemtableRotate);

        if self.in_memory {
            return self.flush_to_memory(old_memtable);
        }

        // Write SST file.
        let sst_id = self
            .next_sst_id
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let sst_path = self
            .config
            .data_dir
            .join("sst")
            .join(format!("{sst_id:08}.sst"));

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
            old_memtable.len(),
        )
        .inspect_err(discard_tmp)?;
        for (key, value) in old_memtable.iter() {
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
        // may the WAL that also holds its rows be truncated.
        let reader =
            SstReader::open(&sst_path).inspect_err(|_| self.discard_unnamed_sst(&sst_path))?;
        let reader = Arc::new(reader);
        self.publish_ssts(
            |levels| levels.with_flushed(&old_memtable, Arc::clone(&reader)),
            Vec::new(),
            Some(&sst_path),
        )?;
        // CRASH BOUNDARY: SST in the manifest and registered in RAM, WAL still
        // full: reopen loads the SST AND replays the WAL (idempotent
        // double-presence — the same versions dedupe).
        crash_inject::hit(Site::FlushAfterSstRegister);

        // Truncate the WAL — flushed data is now durable in the SST.
        let wal_path = self.config.data_dir.join("wal.log");
        // CRASH BOUNDARY: the flush↔WAL-truncate race point. SST durable; WAL
        // about to be recreated. A crash here leaves SST + full WAL = idempotent
        // double-replay (the data-loss bug this ordering was fixed to prevent).
        crash_inject::hit(Site::FlushBeforeWalTruncate);
        let new_wal = Wal::create_fresh(&wal_path)?;
        if let Some(wal) = &self.wal {
            *wal.lock() = new_wal;
        }
        // CRASH BOUNDARY: WAL truncated to a fresh header; flushed data lives
        // only in the SST now.
        crash_inject::hit(Site::FlushAfterWalTruncate);

        // Retry deleting any superseded SST an earlier delete could not remove.
        self.sweep_obsolete();

        // The flushed memtable (its skiplist and every key/value it owned) is
        // freed once the last reader drops it; hand those pages back.
        drop(old_memtable);
        crate::mem::maybe_release_free_memory();
        Ok(())
    }

    /// Take a consistent online physical snapshot of this LSM into `dst` (a
    /// fresh directory). Flushes the active memtable so all committed data lands
    /// in immutable SSTs, then HARD-LINKS each SST into `dst/sst/` (falling back
    /// to a byte copy across filesystems) and REAL-COPIES `wal.log`. The result
    /// reopens via [`LsmTree::open`](super::LsmTree::open) to exactly the committed state at snapshot
    /// time. Returns the captured SST names + WAL byte size.
    ///
    /// Consistency: holds `flush_lock.write()` (excludes every writer and any
    /// concurrent flush) for the whole pass, and `compaction_mutex` across the
    /// SST enumeration + linking (so a merge cannot splice the set mid-snapshot).
    /// SSTs are written-once + fsync'd and only ever unlinked (never mutated), so
    /// a hard link pins the inode even if a later compaction removes the source.
    /// The WAL is mutable, so it is always copied (never linked) — post-flush it
    /// is header-only.
    pub fn snapshot_to(&self, dst: &Path) -> Result<SstSnapshotManifest> {
        if self.in_memory {
            return Err(Error::Io(std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                "an in-memory tree has no files to snapshot",
            )));
        }
        let _fg = self.flush_lock.write();
        // All committed data into immutable SSTs; WAL becomes header-only.
        self.flush_locked()?;
        // Exclude a concurrent merge from splicing the SST set mid-enumeration.
        let _cg = self.compaction_mutex.lock();

        let dst_sst = dst.join("sst");
        std::fs::create_dir_all(&dst_sst)?;

        // Hard-link only when `dst` is on the SAME filesystem as the data dir
        // (O(1), no bytes copied, the link pins the immutable inode); otherwise
        // copy. A cross-device hard_link fails with EXDEV — handled by the
        // `is_ok()` fall-through below regardless of this hint.
        let prefer_link = {
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                matches!(
                    (std::fs::metadata(&self.config.data_dir), std::fs::metadata(dst)),
                    (Ok(a), Ok(b)) if a.dev() == b.dev()
                )
            }
            #[cfg(not(unix))]
            {
                false
            }
        };

        let mut sst_names = Vec::new();
        let mut max_version = 0u64;
        {
            let levels = self.levels();
            for reader in levels.ssts.iter() {
                let src = reader.path();
                let name = src.file_name().ok_or_else(|| {
                    Error::Io(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "SST path has no file name",
                    ))
                })?;
                let dest = dst_sst.join(name);
                // Immutable SSTs are safe to hard-link; fall back to a byte copy
                // on any link failure (cross-device EXDEV, etc.).
                if !(prefer_link && std::fs::hard_link(src, &dest).is_ok()) {
                    std::fs::copy(src, &dest)?;
                }
                sst_names.push(name.to_string_lossy().into_owned());
                max_version = max_version.max(reader.max_version()?);
                // CRASH BOUNDARY: an SST is now in `dst`, more may remain, and
                // `wal.log` is not copied yet — a partial destination. The source
                // is untouched (SSTs are immutable + only linked/read here).
                crash_inject::hit(Site::SnapshotMidSstCopy);
            }
        }

        // The snapshot's own manifest: exactly these SSTs, in this order.
        // No process owns the snapshot, so it carries no continuity stamp:
        // opening it treats the manifest as possibly stale, which keeps every
        // SST in the directory (the snapshot holds only these).
        let snapshot_manifest = super::manifest::Manifest {
            stamp: None,
            live: sst_names.clone(),
            obsolete: Vec::new(),
        };
        super::manifest::write(&dst_sst, &snapshot_manifest)?;

        // CRASH BOUNDARY: every SST and the manifest are in `dst`; `wal.log`
        // not copied yet.
        crash_inject::hit(Site::SnapshotBeforeWalCopy);

        // The WAL is mutable (truncated + recreated on flush), so ALWAYS copy
        // its bytes — never hard-link (a link would alias the live file and a
        // later truncate would corrupt the snapshot). Header-only post-flush.
        let wal_bytes = std::fs::copy(self.config.data_dir.join("wal.log"), dst.join("wal.log"))?;

        Ok(SstSnapshotManifest {
            sst_names,
            max_version,
            wal_bytes,
        })
    }

    /// The in-memory tail of [`flush_locked`](Self::flush_locked): the rotated
    /// memtable becomes an SST held as bytes. No WAL to truncate.
    fn flush_to_memory(&self, old_memtable: Arc<MemTable>) -> Result<()> {
        let sst_id = self
            .next_sst_id
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let mut writer = SstWriter::new_in_memory(
            format!("{sst_id:08}.sst"),
            self.config.zone_extractor.clone(),
            self.config.block_compression,
            old_memtable.len(),
        )?;
        for (key, value) in old_memtable.iter() {
            writer.add(&key, &value)?;
        }
        let (_, reader) = writer.finish_in_memory()?;
        // One publish, as in `flush_locked`: the rows are never in neither.
        self.publish_levels(|levels| levels.with_flushed(&old_memtable, Arc::new(reader)));
        Ok(())
    }
}
