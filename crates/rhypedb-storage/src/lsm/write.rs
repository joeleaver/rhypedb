//! The write paths: buffering a transaction's writes, committing them through
//! the WAL into the active memtable, and online snapshots. Flushing memtables
//! to SSTs is in [`flush`](super::flush).

use std::path::Path;
use std::sync::Arc;

use bytes::Bytes;

use crate::crash_inject::{self, Site};
use crate::mvcc::Transaction;
use crate::{Error, Result};

use super::{LsmCore, SstSnapshotManifest};

impl LsmCore {
    /// Write a key-value pair within a transaction.
    pub fn put(&self, txn: &mut Transaction, user_key: &[u8], value: Bytes) -> Result<()> {
        // Buffer into the transaction. The write is applied to the WAL + memtable
        // atomically at commit (see `commit`); it is NOT durable or visible (even
        // to this txn) until then.
        txn.record_put(Bytes::copy_from_slice(user_key), value);
        Ok(())
    }

    /// Write a key-value pair that never makes `txn` fail its commit with
    /// `WriteConflict`, while later transactions still conflict with it. The
    /// value committed last wins. See
    /// [`Transaction::record_put_unchecked`] for when this is sound.
    pub fn put_unchecked(&self, txn: &mut Transaction, user_key: &[u8], value: Bytes) -> Result<()> {
        txn.record_put_unchecked(Bytes::copy_from_slice(user_key), value);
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
        // Lock order: `flush_lock.read()` (coordinate with flush's WAL
        // replacement) is acquired OUTSIDE the serialized commit critical
        // section. The apply closure runs INSIDE the txn_manager's `commit_mu`,
        // AFTER the conflict check + version reservation and BEFORE the version
        // is published — so a conflict loser's buffer is never applied, and the
        // reader-visible version never names a not-yet-applied version. Holding
        // `flush_lock.read()` across the WAL append + memtable apply means a
        // concurrent `flush()` (`flush_lock.write()`) cannot rotate the memtable
        // + replace the WAL between them. `maybe_flush()` runs only AFTER both
        // locks are released (it needs `flush_lock.write()`).
        let version = loop {
            let fg = self.flush_lock.read();
            // A flush failed and none has completed since (see `flush`): retry
            // it before applying anything, and refuse this write if it fails
            // again. A read-only transaction applies nothing and goes ahead.
            if !txn.is_empty() && self.flush_unfinished() {
                drop(fg);
                self.finish_failed_flush()?;
                continue;
            }
            // The store's first range delete: older releases must refuse the
            // store before its WAL holds one. A transaction bound to fail
            // anyway must not cost it that.
            if txn.ranges().is_some() && !self.range_deletes_marked() {
                drop(fg);
                self.txn_manager.check_conflicts(txn)?;
                self.mark_range_deletes()?;
                continue;
            }
            break self.txn_manager.commit(txn, |commit_version, writes, ranges| {
                if let Some(wal) = &self.wal {
                    let mut wal = wal.lock();
                    wal.append_commit(writes, ranges, commit_version)?;
                    if self.config.sync_on_commit {
                        wal.sync()?;
                    }
                }
                // The active memtable cannot rotate under us: rotating
                // needs `flush_lock.write()`, and we hold `.read()`.
                let mt = Arc::clone(&self.levels().active);
                mt.delete_ranges(ranges, commit_version);
                for (key, value) in writes {
                    match value {
                        Some(v) => mt.put(key, commit_version, v.clone()),
                        None => mt.delete(key, commit_version),
                    }
                }
                Ok(())
            })?;
        };
        // Applied and published: the commit stands whatever the flush does.
        self.maybe_flush();
        Ok(version)
    }

    /// Abort a transaction.
    pub fn abort(&self, txn: &mut Transaction) {
        self.txn_manager.abort(txn);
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

        // The WAL is mutable (appended to, and replaced on flush), so ALWAYS
        // copy its bytes — never hard-link (a link would alias the live file
        // and later appends would change the snapshot). Header-only post-flush.
        let wal_bytes = std::fs::copy(self.config.data_dir.join("wal.log"), dst.join("wal.log"))?;

        Ok(SstSnapshotManifest {
            sst_names,
            max_version,
            wal_bytes,
        })
    }
}
