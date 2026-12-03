//! The builder's handle methods on `Database` / `DatabaseCore`: spawning and
//! stopping the thread, the status and failure counts, and the test hooks.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use crate::database::{Database, DatabaseCore};
use crate::error::{EngineError, EngineResult};
use crate::fulltext::build::{BuildState, FulltextIndexStatus};

#[cfg(test)]
use super::ChunkHook;
use super::run::fulltext_builder_main;

impl DatabaseCore {
    /// Spawn the builder thread for this handle's pending tasks (no-op when
    /// there are none). Called once at the end of open / reload.
    pub(in crate::database) fn spawn_fulltext_builder(self: &Arc<Self>) -> EngineResult<()> {
        if self.fulltext_builder.tasks.lock().is_empty() {
            return Ok(());
        }
        let weak = Arc::downgrade(self);
        let builder = Arc::clone(&self.fulltext_builder);
        let handle = std::thread::Builder::new()
            .name("rhypedb-fulltext-build".into())
            .spawn(move || fulltext_builder_main(weak, builder))
            .map_err(|e| EngineError::Storage(rhypedb_storage::Error::Io(e)))?;
        *self.fulltext_builder.handle.lock() = Some(handle);
        Ok(())
    }

    /// Ask the builder to stop at its next chunk boundary and wait for it.
    /// Safe to call from any thread (self-join guarded) and more than once.
    pub(crate) fn stop_fulltext_builder(&self) {
        self.fulltext_builder.stop.store(true, Ordering::Release);
        if let Some(handle) = self.fulltext_builder.handle.lock().take()
            && handle.thread().id() != std::thread::current().id()
        {
            let _ = handle.join();
        }
    }

    /// Test seam: the builder's per-chunk hook (see `FulltextBuilder::chunk_hook`).
    #[cfg(test)]
    pub(crate) fn fulltext_builder_test_hook(
        &self,
    ) -> parking_lot::MutexGuard<'_, Option<ChunkHook>> {
        self.fulltext_builder.chunk_hook.lock()
    }

    /// Per-field build state + progress, sorted by name (for `GET /status`).
    /// Fields in the live schema report their marker state; a field whose
    /// directive was removed (no longer in the schema) is listed as
    /// `dropping` until its sweep finishes, named by `<Type>.<field id>`
    /// (the field name is gone with the schema). `indexed` is clamped to
    /// `total` — objects created during a backfill are visited too.
    pub fn fulltext_status(&self) -> Vec<FulltextIndexStatus> {
        let mut out: Vec<FulltextIndexStatus> = self
            .fulltext_fields
            .iter()
            .flat_map(|(type_name, fields)| {
                fields.iter().map(move |ff| {
                    let total = ff.progress.total();
                    FulltextIndexStatus {
                        name: format!("{type_name}.{}", ff.name),
                        state: ff.progress.state(),
                        generation: ff.generation,
                        documents: ff.stats.snapshot().doc_count,
                        indexed: if total == 0 {
                            ff.progress.visited()
                        } else {
                            ff.progress.visited().min(total)
                        },
                        total,
                    }
                })
            })
            .collect();
        for d in &self.fulltext_builder.drops {
            // Only orphan sweeps (`keep: None`) are a field of their own; a
            // stale-generation sweep belongs to a live field listed above.
            if d.keep.is_some() || d.done.load(Ordering::Acquire) {
                continue;
            }
            let type_name = self
                .type_name_by_id
                .get(&d.type_id)
                .cloned()
                .unwrap_or_else(|| format!("type#{}", d.type_id));
            out.push(FulltextIndexStatus {
                name: format!("{type_name}.field#{}", d.field_id),
                state: BuildState::Dropping,
                generation: 0,
                documents: 0,
                indexed: 0,
                total: 0,
            });
        }
        out.sort_by(|a, b| a.name.cmp(&b.name));
        out
    }

    /// Number of background full-text tasks that ended in an error on this
    /// handle (their durable state is untouched; reopen retries them).
    pub fn fulltext_tasks_failed(&self) -> usize {
        self.fulltext_builder.failed.load(Ordering::Acquire)
    }

    /// Block until every background full-text task of this handle has
    /// completed (builds AND drops), or `timeout` elapses. `true` = idle and
    /// nothing failed. Returns `false` at once if a task failed (see
    /// [`fulltext_tasks_failed`](Self::fulltext_tasks_failed)); a handle
    /// opened with `background_fulltext_build: false` never runs its tasks,
    /// so it returns `false` unless there were none.
    pub fn wait_for_fulltext_builds(&self, timeout: std::time::Duration) -> bool {
        let deadline = crate::time::Instant::now() + timeout;
        loop {
            if self.fulltext_builder.failed.load(Ordering::Acquire) > 0 {
                return false;
            }
            if self.fulltext_builder.pending.load(Ordering::Acquire) == 0 {
                return true;
            }
            if crate::time::Instant::now() >= deadline {
                return false;
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    }
}

impl Database {
    /// Test hook: run this handle's pending tasks ON THE CALLING THREAD (the
    /// crash-fuzz injector arms a thread-local, so the builder must run where
    /// the harness armed it). Requires the handle to have been opened with
    /// `background_fulltext_build: false` (otherwise the thread owns them).
    #[cfg(test)]
    pub(crate) fn run_fulltext_tasks_inline(&self) {
        fulltext_builder_main(Arc::downgrade(&self.core), Arc::clone(&self.fulltext_builder));
    }

    /// Test hook: start the background builder thread now (for a handle opened
    /// with `background_fulltext_build: false`, after installing a chunk hook).
    #[cfg(test)]
    pub(crate) fn spawn_fulltext_builder_for_test(&self) {
        self.core.spawn_fulltext_builder().unwrap();
    }

    /// Test hook: a `Weak` to this handle's core, to observe when the state
    /// behind the handle (storage, files, data-dir lock) is actually gone.
    #[cfg(test)]
    pub(crate) fn core_weak_for_test(&self) -> std::sync::Weak<DatabaseCore> {
        Arc::downgrade(&self.core)
    }
}
