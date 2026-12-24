//! Deleting a range of keys, and the mark that keeps releases without range
//! deletes from opening a store that has used one (see
//! [`crate::range_delete`]).

use std::sync::Arc;
use std::sync::atomic::Ordering;

use bytes::Bytes;

use crate::crash_inject::{self, Site};
use crate::mvcc::Transaction;
use crate::sst::{SstRanges, SstReader, SstWriter};
use crate::{Error, Result};

use super::pause::FailPoint;
use super::{LsmCore, discard_sst_tmp};

impl LsmCore {
    /// Delete every key in `[from, to)` within a transaction, at a cost that
    /// does not grow with the number of keys. An empty or inverted range does
    /// nothing.
    ///
    /// It applies at commit, atomically with the transaction's other writes.
    /// Keys the transaction wrote before this call are deleted too; keys it
    /// writes afterwards survive. Its own reads see the deletion once
    /// [`Transaction::end_statement`] is called.
    ///
    /// The commit fails with [`Error::WriteConflict`] if a transaction that
    /// committed after this one's snapshot wrote any key in the range, seen or
    /// not, or deleted an overlapping range. It may also fail that way when this
    /// is the first range delete since the store was opened and others have
    /// committed since the snapshot; a retry succeeds.
    ///
    /// The first range delete a store ever commits makes it unreadable for
    /// releases that don't know range deletes: they refuse to open it.
    ///
    /// The disk space comes back when compaction merges the deletion with the
    /// deleted rows ([`compact`](Self::compact) does so at once).
    pub fn delete_range(&self, txn: &mut Transaction, from: &[u8], to: &[u8]) -> Result<()> {
        if from < to {
            self.txn_manager.start_key_log();
            txn.record_delete_range(Bytes::copy_from_slice(from), Bytes::copy_from_slice(to));
        }
        Ok(())
    }

    /// Whether releases without range deletes refuse this store already.
    pub(super) fn range_deletes_marked(&self) -> bool {
        self.range_deletes_marked.load(Ordering::Acquire)
    }

    /// Make releases without range deletes refuse this store, durably, before
    /// its first range delete reaches the WAL, which they would truncate there:
    /// publish an SST of a version they don't know, with nothing in it.
    pub(super) fn mark_range_deletes(&self) -> Result<()> {
        let _fg = self.flush_lock.write();
        if self.range_deletes_marked() {
            return Ok(());
        }
        self.refuse_if_dead()?;
        // As in a flush: never write beside another owner.
        self.verify_owner()?;
        let sst_path = self.next_sst_path();
        let discard_tmp = |_: &Error| discard_sst_tmp(&sst_path);
        self.fail_point(FailPoint::WriteRangeMark)?;
        SstWriter::new_with_key_bound(&sst_path, None, self.config.block_compression, 0)?
            .with_ranges(Some(SstRanges::default()))
            .finish()
            .inspect_err(discard_tmp)?;
        // CRASH BOUNDARY: the mark is on disk but in no manifest: reopen deletes
        // it as an orphan, and the store is as if never marked.
        crash_inject::hit(Site::RangeMarkAfterSstFinish);
        let reader =
            SstReader::open(&sst_path).inspect_err(|_| self.discard_unnamed_sst(&sst_path))?;
        let reader = Arc::new(reader);
        self.publish_ssts(
            |levels| levels.with_sst(Arc::clone(&reader)),
            Vec::new(),
            Some(&sst_path),
        )?;
        self.range_deletes_marked.store(true, Ordering::Release);
        // CRASH BOUNDARY: the store is marked; the commit that needed it has
        // written nothing yet.
        crash_inject::hit(Site::RangeMarkAfterPublish);
        Ok(())
    }
}
