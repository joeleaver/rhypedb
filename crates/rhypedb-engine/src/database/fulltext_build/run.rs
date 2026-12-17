//! The builder's task loop (on its own thread, or inline for an in-memory
//! database) and the drop sweep of stale or retired index rows.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use bytes::Bytes;
use rhypedb_storage::key::{FulltextLayout, KeyBuilder};

use crate::database::DatabaseCore;
use crate::error::EngineResult;

use super::{FULLTEXT_DROP_CHUNK, FulltextBuilder, FulltextTask, KeptGeneration, commit_writes, read_marker};
use super::backfill::run_build;

/// Thread body: run every task in order; stop between chunks when asked.
pub(super) fn fulltext_builder_main(weak: std::sync::Weak<DatabaseCore>, builder: Arc<FulltextBuilder>) {
    let tasks = std::mem::take(&mut *builder.tasks.lock());
    for task in tasks {
        if builder.stop.load(Ordering::Acquire) {
            return;
        }
        let outcome = match &task {
            FulltextTask::Build {
                type_name,
                type_id,
                field,
            } => run_build(&weak, &builder, type_name, *type_id, field),
            FulltextTask::Drop {
                type_id,
                field_id,
                keep,
            } => run_drop(&weak, &builder, *type_id, *field_id, *keep),
        };
        match outcome {
            Ok(true) => {
                if let FulltextTask::Drop {
                    type_id, field_id, ..
                } = &task
                    && let Some(d) = builder
                        .drops
                        .iter()
                        .find(|d| d.type_id == *type_id && d.field_id == *field_id)
                {
                    d.done.store(true, Ordering::Release);
                }
                builder.pending.fetch_sub(1, Ordering::AcqRel);
            }
            // Stopped (or the database went away): leave the remaining tasks
            // pending; the next open re-derives and resumes them.
            Ok(false) => return,
            Err(e) => {
                // Durable state is untouched by a failed chunk (its txn was
                // aborted); the marker stays Building/Dropping so `.matches`
                // keeps refusing with progress and the next open retries.
                eprintln!("full-text builder: {task:?} failed: {e}");
                builder.failed.fetch_add(1, Ordering::AcqRel);
            }
        }
    }
}

/// Sweep index rows of `(type_id, field_id)`, in every key layout, that are
/// not of the generation `keep` (all of them when `None`), then clear the
/// stale flag / delete the marker.
fn run_drop(
    weak: &std::sync::Weak<DatabaseCore>,
    builder: &FulltextBuilder,
    type_id: u64,
    field_id: u64,
    keep: Option<KeptGeneration>,
) -> EngineResult<bool> {
    let families = FulltextLayout::ALL
        .into_iter()
        .flat_map(|layout| layout.all_generations_prefixes(type_id, field_id).map(|p| (layout, p)));
    for (layout, prefix) in families {
        // Rows of the kept generation, if it is in this layout.
        let kept = keep.and_then(|(l, g)| (l == layout).then_some(g));
        let mut start = prefix.clone();
        loop {
            if builder.stop.load(Ordering::Acquire) {
                return Ok(false);
            }
            let Some(db) = weak.upgrade() else {
                return Ok(false);
            };
            let _migration_guard = db.migration_lock.read();
            // Stale/orphan rows are never written by a foreground txn, so a
            // sweep cannot make a user write lose; the lock still keeps the
            // two from interleaving.
            let _maintenance_guard = db.maintenance_lock.write();
            let snapshot = db.storage.read_snapshot();
            let chunk = db.storage.scan_chunk_raw(&snapshot, &prefix, &start, FULLTEXT_DROP_CHUNK)?;
            let deletes: Vec<Bytes> = chunk
                .live
                .iter()
                .filter(|(k, _)| kept.is_none_or(|g| layout.generation(k) != Some(g)))
                .map(|(k, _)| k.clone())
                .collect();
            if !deletes.is_empty() {
                // A conflict here means a live writer touched one of these
                // keys after our snapshot — only possible for the CURRENT
                // generation, which we never delete — so a retry re-scans and
                // simply sees the same stale rows again.
                commit_writes(&db.storage, &[], &deletes)?;
            }
            match chunk.high_water {
                Some(hw) if chunk.more => {
                    // Resume strictly after the highest key visited.
                    let mut next = hw.to_vec();
                    next.push(0);
                    start = Bytes::from(next);
                }
                _ => break,
            }
        }
    }
    // Finalize the marker.
    let Some(db) = weak.upgrade() else {
        return Ok(false);
    };
    let marker_key = KeyBuilder::catalog_fulltext_marker(type_id, field_id);
    match keep {
        Some(_) => {
            let snapshot = db.storage.read_snapshot();
            if let Some(mut m) = read_marker(&db.storage, &snapshot, type_id, field_id)? {
                m.stale_generations = false;
                commit_writes(&db.storage, &[(marker_key, m.encode())], &[])?;
            }
        }
        None => commit_writes(&db.storage, &[], &[marker_key])?,
    }
    Ok(true)
}

/// Run the pending tasks of `builder` (the builder of `core`) to completion on the calling thread (what
/// `Database::run_deferred_work` does for an in-memory database, which never
/// starts the builder thread).
pub(in crate::database) fn run_fulltext_tasks(core: std::sync::Weak<DatabaseCore>, builder: &Arc<FulltextBuilder>) {
    fulltext_builder_main(core, Arc::clone(builder));
}
