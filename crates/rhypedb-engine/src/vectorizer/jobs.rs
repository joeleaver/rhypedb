//! The life of one embedding job, from the write that owes it a vector to the
//! commit that settles it.
//!
//! # The durable record that a vector is owed
//!
//! A job is a queue entry (`q:<job_id>`) plus the object's vector-state key
//! (`s:<type>:<object>:<field>`), whose value is the state AND the id of the
//! job that wrote it (see [`state_value`]). A write to a `@vectorize` source
//! field stages both in the write's OWN transaction
//! ([`Vectorizer::stage_jobs`], called by the engine's write paths), so an
//! object and the record that it owes a vector commit atomically: a crash
//! cannot leave one without the other. A claimed job's queue entry is gone, but
//! its `Pending` state stays until the job settles, and the open-time reconcile
//! re-enqueues any `Pending` state with no queue entry.
//!
//! # Why the foreground write never conflicts with the worker
//!
//! The worker writes the same `s:` key when it settles a job (`Indexed`,
//! `Failed`, or deleted for an object that is gone). A write that staged
//! `Pending` with an ordinary put would fail with `WriteConflict` whenever the
//! worker settled the same object after the write's snapshot. So the write
//! stages it with [`LsmTree::put_unchecked`]: it never fails because of it, but
//! the worker's settling transaction does fail if the write committed after the
//! worker's snapshot. The worker then re-reads the key and finds a newer job's
//! stamp: its result is **superseded** (it may have embedded text the newer job
//! replaced), so it leaves the newer job to settle the object. Settling is
//! serialized by `store_lock`, so stores commit and reach the in-memory index
//! in the same order.
//!
//! # Job ids order the jobs of one object
//!
//! A job id is reserved when the job is staged and registered as in flight
//! until its transaction finishes ([`JobReservation`]); `claim_batch` never
//! claims past an in-flight id. So when a job is claimed, every write staged
//! with a SMALLER id has committed and the claim reads its text, and a write
//! that commits after the claim read the text carries a LARGER id, which
//! supersedes the claimed job when it settles.

use std::collections::BTreeSet;

use rhypedb_storage::mvcc::Transaction;

use super::*;

/// The job id stamped on a `Pending` state that no job has been reserved
/// for yet: written by a write made while no vectorizer was attached. It
/// supersedes every job, so no job settles it: attaching a vectorizer, or the
/// open-time reconcile, enqueues a job of its own for it.
pub(crate) const UNASSIGNED_JOB: u64 = u64::MAX;

/// The value of a vector-state key: the state byte, then the big-endian id of
/// the job that wrote it.
pub(crate) fn state_value(state: VectorState, job_id: u64) -> Bytes {
    let mut buf = BytesMut::with_capacity(9);
    buf.put_u8(state as u8);
    buf.put_u64(job_id);
    buf.freeze()
}

/// The job id stamped on a vector-state value. A one-byte value predates the
/// stamps (or was written by bring-your-own-vector ingest, which has no job):
/// it is stamped 0, so any job may settle it.
pub(crate) fn state_stamp(value: &[u8]) -> u64 {
    match value.get(1..9) {
        Some(id) => u64::from_be_bytes(id.try_into().expect("8 bytes")),
        None => 0,
    }
}

/// One job, with the type and vector-field ids its state key is built from.
#[derive(Debug, Clone)]
pub(crate) struct StagedJob {
    pub(crate) type_id: u64,
    pub(crate) field_id: u64,
    pub(crate) job: VectorizeJob,
}

/// A contiguous range of job ids reserved for one transaction and registered
/// as in flight (see `Vectorizer::inflight_enqueues`) until this is dropped.
/// Drop it only once the transaction that writes the ids has committed or
/// been abandoned: until then `claim_batch` must not move past them.
#[must_use = "dropping the reservation lets claims pass ids not yet committed"]
pub(crate) struct JobReservation {
    inflight: Arc<parking_lot::Mutex<BTreeSet<u64>>>,
    first: u64,
}

impl JobReservation {
    /// The first reserved id; the rest follow it.
    pub(crate) fn first(&self) -> u64 {
        self.first
    }
}

impl Drop for JobReservation {
    fn drop(&mut self) {
        self.inflight.lock().remove(&self.first);
    }
}

impl Vectorizer {
    /// Reserve `n` consecutive job ids, registered as in flight until the
    /// returned reservation drops. Allocation and registration happen under
    /// one lock, which `claim_bound` also takes, so no claim can see the
    /// allocation without the registration.
    pub(crate) fn reserve_job_ids(&self, n: usize) -> JobReservation {
        let mut inflight = self.inflight_enqueues.lock();
        let first = self.next_job_id.fetch_add(n as u64, Ordering::SeqCst);
        inflight.insert(first);
        JobReservation { inflight: Arc::clone(&self.inflight_enqueues), first }
    }

    /// Whether this vectorizer reads and writes `storage`.
    pub(crate) fn uses_storage(&self, storage: &Arc<LsmTree>) -> bool {
        Arc::ptr_eq(&self.storage, storage)
    }

    /// Stage `jobs` into `txn`, the transaction of the write that owes them:
    /// a queue entry per job and its state key set `Pending`, stamped with
    /// the job's id. Keep the returned reservation until `txn` has committed
    /// or been dropped. `txn` must be a transaction of this vectorizer's
    /// storage.
    ///
    /// The state key is staged with `put_unchecked`, so the write never fails
    /// because the worker settled the same object meanwhile (see the module
    /// docs); the queue key is fresh, so it cannot conflict either.
    pub(crate) fn stage_jobs(
        &self,
        txn: &mut Transaction,
        jobs: &[StagedJob],
    ) -> EngineResult<JobReservation> {
        let reservation = self.reserve_job_ids(jobs.len());
        for (i, staged) in jobs.iter().enumerate() {
            let job_id = reservation.first() + i as u64;
            self.storage
                .put(txn, &KeyBuilder::queue_entry(job_id), staged.job.serialize())?;
            self.storage.put_unchecked(
                txn,
                &KeyBuilder::vector_state(staged.type_id, staged.job.object_id, staged.field_id),
                state_value(VectorState::Pending, job_id),
            )?;
        }
        Ok(reservation)
    }

    /// The type and vector-field ids of `job` in this vectorizer's schema.
    fn resolve_job(&self, job: &VectorizeJob) -> EngineResult<StagedJob> {
        let type_id = *self
            .type_ids
            .get(&job.type_name)
            .ok_or_else(|| crate::EngineError::TypeNotFound(job.type_name.clone()))?;
        let field_id = *self
            .field_ids
            .get(&format!("{}.{}", job.type_name, job.vector_field))
            .ok_or_else(|| crate::EngineError::FieldNotFound {
                type_name: job.type_name.clone(),
                field: job.vector_field.clone(),
            })?;
        Ok(StagedJob { type_id, field_id, job: job.clone() })
    }

    /// Enqueue a vectorization job for an object.
    pub fn enqueue(&self, job: VectorizeJob) -> EngineResult<()> {
        self.enqueue_many(std::slice::from_ref(&job))
    }

    /// Enqueue several jobs in ONE transaction of their own (one commit, one
    /// WAL sync): each gets a fresh queue entry and its state re-asserted
    /// `Pending`. Used by the worker's model-unavailable re-enqueue, the
    /// open-time reconcile, and callers that enqueue by hand. All-or-nothing:
    /// on `Err` no job was enqueued. A job whose type or vector field this
    /// vectorizer does not know is an error, before anything is written.
    ///
    /// Writes to a `@vectorize` source field through a database with this
    /// vectorizer attached do not come here: they stage their jobs in their
    /// own transaction ([`Self::stage_jobs`]).
    ///
    /// Neither key can conflict (the queue key is fresh, the state key is an
    /// unchecked put), so a `WriteConflict` only means the storage's conflict
    /// log was trimmed under an old snapshot; a fresh attempt clears it.
    pub fn enqueue_many(&self, jobs: &[VectorizeJob]) -> EngineResult<()> {
        const MAX_CONFLICT_RETRIES: usize = 8;
        if jobs.is_empty() {
            return Ok(());
        }
        let staged = jobs
            .iter()
            .map(|job| self.resolve_job(job))
            .collect::<EngineResult<Vec<_>>>()?;
        let mut attempt = 0;
        loop {
            let mut txn = self.storage.begin_txn();
            // Held until this attempt's commit has landed or failed; a failed
            // attempt's ids are holes that are never committed, which claims
            // skip.
            let _reservation = self.stage_jobs(&mut txn, &staged)?;
            match self.storage.commit(&mut txn) {
                Ok(_) => return Ok(()),
                Err(rhypedb_storage::Error::WriteConflict) if attempt < MAX_CONFLICT_RETRIES => {
                    attempt += 1;
                    std::thread::sleep(Duration::from_millis(5 * attempt as u64));
                }
                Err(rhypedb_storage::Error::WriteConflict) => {
                    return Err(crate::EngineError::WriteConflict)
                }
                Err(other) => return Err(crate::EngineError::Storage(other)),
            }
        }
    }

    /// Settle job `job_id` of the object whose state key is `state_key`:
    /// stage the settling writes with `stage` and commit them, unless a newer
    /// job has been staged for the object since (its stamp is larger). Returns
    /// whether the job settled (`false` = superseded; the newer job settles
    /// the object). `job_id: None` is a write with no job (bring-your-own
    /// ingest): it always applies, and a conflict is the caller's error.
    ///
    /// `after_commit` runs once the commit has landed, still under
    /// `store_lock`, so in-memory effects (the HNSW insert) follow commit
    /// order.
    pub(super) fn settle_job(
        &self,
        state_key: &Bytes,
        job_id: Option<u64>,
        stage: impl Fn(&mut Transaction) -> rhypedb_storage::Result<()>,
        after_commit: impl FnOnce(),
    ) -> EngineResult<bool> {
        const MAX_ATTEMPTS: usize = 8;
        let _serial = self.store_lock.lock();
        let mut attempt = 0;
        loop {
            attempt += 1;
            let mut txn = self.storage.begin_txn();
            if let Some(job_id) = job_id
                && let Some(current) = self.storage.get(&txn, state_key)?
                && state_stamp(&current) > job_id
            {
                return Ok(false);
            }
            stage(&mut txn)?;
            match self.storage.commit(&mut txn) {
                Ok(_) => {
                    after_commit();
                    return Ok(true);
                }
                // A write re-asserted `Pending` after our snapshot: re-read
                // the stamp, which now supersedes us.
                Err(rhypedb_storage::Error::WriteConflict)
                    if job_id.is_some() && attempt < MAX_ATTEMPTS => {}
                Err(rhypedb_storage::Error::WriteConflict) => {
                    return Err(crate::EngineError::WriteConflict)
                }
                Err(other) => return Err(crate::EngineError::Storage(other)),
            }
        }
    }

    /// Store one vector under its `v:` key, mark it `Indexed` (stamped with
    /// `job_id`), and insert it into the in-memory HNSW index once that has
    /// committed. The single point where a vector becomes durable and
    /// searchable; shared by the embed worker and `ingest_vector`. Returns
    /// `false` when a newer job superseded `job_id` (nothing was written).
    pub(super) fn store_and_index(
        &self,
        type_name: &str,
        object_id: u64,
        vector_field: &str,
        vector: &[f32],
        job_id: Option<u64>,
    ) -> EngineResult<bool> {
        let index_key = format!("{type_name}.{vector_field}");
        let index = self
            .indexes
            .read()
            .get(&index_key)
            .cloned()
            .ok_or_else(|| crate::EngineError::FieldNotFound {
                type_name: type_name.into(),
                field: vector_field.into(),
            })?;
        let (type_id, field_id) = match (self.type_ids.get(type_name), self.field_ids.get(&index_key)) {
            (Some(&t), Some(&f)) => (t, f),
            _ => {
                return Err(crate::EngineError::FieldNotFound {
                    type_name: type_name.into(),
                    field: vector_field.into(),
                })
            }
        };
        let vector_key = KeyBuilder::vector(type_id, object_id, field_id);
        let state_key = KeyBuilder::vector_state(type_id, object_id, field_id);
        let state = match job_id {
            Some(id) => state_value(VectorState::Indexed, id),
            None => Bytes::from(vec![VectorState::Indexed as u8]),
        };
        let stored = self.settle_job(
            &state_key,
            job_id,
            |txn| {
                // Nothing for this job is durable yet. A crash here must
                // recover through the still-`Pending` state being re-enqueued
                // on reopen.
                crash_inject::hit(crash_inject::Site::VectorizeBeforeStoreCommit);
                self.storage.put(txn, &vector_key, serialize_f32_vec(vector))?;
                self.storage.put(txn, &state_key, state.clone())
            },
            // `HnswIndex::insert` is safe to call concurrently for the graph
            // structure (per-node locks), and re-inserting an object id
            // replaces its node, so the last committed vector wins.
            || index.insert(object_id, vector),
        )?;
        if stored {
            // The object is fully durable (`v:` + `Indexed`); a reopen is a no-op.
            crash_inject::hit(crash_inject::Site::VectorizeAfterStoreCommit);
        }
        Ok(stored)
    }

    /// Mark each claimed job `Failed` (unless superseded). A job that cannot
    /// be resolved any more is skipped: it was resolved when claimed.
    pub(super) fn mark_batch_failed(&self, jobs: &[(VectorizeJob, u64)]) -> EngineResult<()> {
        for (job, job_id) in jobs {
            let Ok(staged) = self.resolve_job(job) else { continue };
            let state_key =
                KeyBuilder::vector_state(staged.type_id, job.object_id, staged.field_id);
            let failed = state_value(VectorState::Failed, *job_id);
            self.settle_job(
                &state_key,
                Some(*job_id),
                |txn| self.storage.put(txn, &state_key, failed.clone()),
                || {},
            )?;
        }
        Ok(())
    }

    /// Delete the `Pending` state of claimed jobs whose source text could not
    /// be read (see `process_batch`), so an object deleted between enqueue
    /// and claim does not linger as a `Pending` orphan until the next open.
    /// A state a newer job has re-asserted is left to that job. A storage
    /// error is logged: the open-time reconcile still covers the row.
    pub(super) fn clear_orphaned_states(&self, jobs: &[(VectorizeJob, u64)]) {
        for (job, job_id) in jobs {
            let Ok(staged) = self.resolve_job(job) else { continue };
            let state_key =
                KeyBuilder::vector_state(staged.type_id, job.object_id, staged.field_id);
            if let Err(e) = self.settle_job(
                &state_key,
                Some(*job_id),
                |txn| self.storage.delete(txn, &state_key),
                || {},
            ) {
                eprintln!("vectorizer: clearing an orphaned Pending state: {e}");
            }
        }
    }
}

#[cfg(test)]
#[path = "jobs_tests.rs"]
mod tests;
