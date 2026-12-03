//! Backfill of one `@fulltext` field: chunked, byte-budgeted indexing of
//! the objects that have no `l:` row yet, committed with the advanced marker.

use std::sync::atomic::Ordering;

use bytes::Bytes;
use rhypedb_storage::crash_inject;
use rhypedb_storage::key::KeyBuilder;

use crate::database::DatabaseCore;
use crate::error::{EngineError, EngineResult};
use crate::fulltext::build::{BuildMarker, BuildState};
use crate::fulltext::{FulltextField, StatsDelta, tokenize_for_index};
use crate::object::Value;

use super::{FULLTEXT_BUILD_CHUNK, FULLTEXT_BUILD_CHUNK_BYTES, FulltextBuilder, read_marker};

/// Backfill one field. `Ok(true)` = finished (marker Built), `Ok(false)` =
/// stopped early (marker left Building at the last committed cursor).
pub(super) fn run_build(
    weak: &std::sync::Weak<DatabaseCore>,
    builder: &FulltextBuilder,
    type_name: &str,
    type_id: u64,
    field: &FulltextField,
) -> EngineResult<bool> {
    let marker_key = KeyBuilder::catalog_fulltext_marker(type_id, field.field_id);
    let (mut cursor, stale, total) = {
        let Some(db) = weak.upgrade() else {
            return Ok(false);
        };
        let snapshot = db.storage.read_snapshot();
        let marker = read_marker(&db.storage, snapshot, type_id, field.field_id)?;
        // A marker that already reads Built (raced by a reload that finished
        // the job) is done.
        if marker.as_ref().is_some_and(|m| m.state == BuildState::Built) {
            field.progress.set_state(BuildState::Built);
            return Ok(true);
        }
        let cursor = marker.as_ref().map_or(0, |m| m.cursor);
        let stale = marker.as_ref().is_some_and(|m| m.stale_generations);
        let total = db
            .storage
            .count_prefix_at(snapshot, &KeyBuilder::object_prefix(type_id))?;
        (cursor, stale, total)
    };
    field.progress.set_total(total);

    // Adaptive chunk: halved on every conflict, restored after a clean commit.
    let mut chunk_size = FULLTEXT_BUILD_CHUNK;
    loop {
        if builder.stop.load(Ordering::Acquire) {
            return Ok(false);
        }
        let Some(db) = weak.upgrade() else {
            return Ok(false);
        };
        // Never race a cutover / rename / reload (they hold the write side).
        let _migration_guard = db.migration_lock.read();
        let (visited, next_cursor, done) = loop {
            if builder.stop.load(Ordering::Acquire) {
                return Ok(false);
            }
            // Exclude foreground writes for the whole chunk (begin → commit):
            // no user transaction can straddle this commit, so the chunk can
            // never make a user write the conflict loser (see
            // `Database::maintenance_lock`). Begin the txn INSIDE the window
            // and scan at ITS snapshot, so every write that finished before
            // us is visible and nothing commits behind our back.
            let _maintenance_guard = db.maintenance_lock.write();
            let mut txn = db.storage.begin_txn();
            // Decode only the indexed field: the rest of each blob (bodies,
            // other columns) is never materialized.
            let chunk = db.scan_chunk_projected(
                type_name,
                txn.snapshot(),
                cursor,
                chunk_size,
                &[field.name.as_str()],
            )?;
            // Test seam INSIDE the exclusion window (lock held, chunk read,
            // nothing committed): a hook that starts a foreground write on
            // another thread sees it park on the maintenance lock until this
            // chunk commits — the property under test. The hook itself must
            // not take engine locks (it runs on the builder's thread).
            #[cfg(test)]
            if let Some(hook) = builder.chunk_hook.lock().as_mut() {
                hook(cursor);
            }
            let staged = stage_backfill_chunk(
                &chunk.objects,
                FULLTEXT_BUILD_CHUNK_BYTES,
                |obj, puts, delta| {
                    let Some(Value::String(text)) = obj.fields.get(&field.name) else {
                        return Ok(());
                    };
                    // Already indexed (a live write got there first, or a prior
                    // pass of this chunk committed before a torn tail).
                    let doc_key =
                        KeyBuilder::fulltext_doc(type_id, field.field_id, field.generation, obj.id);
                    if db.storage.get(&txn, &doc_key)?.is_some() {
                        return Ok(());
                    }
                    let doc = tokenize_for_index(field, text);
                    crate::fulltext::stage_doc_puts(type_id, field, obj.id, &doc, puts);
                    delta.add(type_id, field.field_id, 1, doc.doc_len as i64);
                    Ok(())
                },
            )?;
            let StagedChunk { mut puts, delta, processed, cut_after } = staged;
            // Cut early by the byte budget: resume right after the last object
            // indexed (the rest of this chunk is re-scanned next time).
            let (done, next_cursor) = match cut_after {
                Some(last_id) => (false, last_id),
                None => (
                    !chunk.more || chunk.next_cursor.is_none(),
                    chunk.next_cursor.unwrap_or(u64::MAX),
                ),
            };
            // The marker rides in the same framed txn as the rows: WAL replay
            // is all-or-nothing per commit, so a torn tail loses the WHOLE
            // chunk (rows + cursor advance) and the next open redoes it —
            // idempotently, since indexed objects are skipped.
            let marker = BuildMarker {
                state: if done { BuildState::Built } else { BuildState::Building },
                generation: field.generation,
                cursor: next_cursor,
                positions: field.positions,
                stale_generations: stale,
                analyzer: field.analyzer.definition().to_string(),
            };
            puts.push((marker_key.clone(), marker.encode()));
            db.storage.put_batch(&mut txn, &puts)?;
            crash_inject::hit(crash_inject::Site::FulltextBuildBeforeChunkCommit);
            match db.storage.commit(&mut txn) {
                Ok(_) => {
                    crash_inject::hit(crash_inject::Site::FulltextBuildAfterChunkCommit);
                    db.apply_fulltext_delta(&delta);
                    chunk_size = FULLTEXT_BUILD_CHUNK;
                    break (processed as u64, next_cursor, done);
                }
                Err(rhypedb_storage::Error::WriteConflict) => {
                    // A live write inside this chunk's window landed first:
                    // re-scan at a fresh snapshot (its object now has an `l:`
                    // row and is skipped) with a smaller window, so a busy
                    // writer shrinks our steps instead of stalling them.
                    db.storage.abort(&mut txn);
                    chunk_size = (chunk_size / 2).max(1);
                }
                Err(e) => {
                    db.storage.abort(&mut txn);
                    return Err(match e {
                        rhypedb_storage::Error::WriteConflict => EngineError::WriteConflict,
                        other => EngineError::Storage(other),
                    });
                }
            }
        };
        field.progress.add_visited(visited);
        cursor = next_cursor;
        if done {
            field.progress.set_state(BuildState::Built);
            return Ok(true);
        }
    }
}

/// What [`stage_backfill_chunk`] staged for one chunk.
pub(super) struct StagedChunk {
    pub(super) puts: Vec<(Bytes, Bytes)>,
    pub(super) delta: StatsDelta,
    /// Objects handled (indexed, or skipped as textless / already indexed).
    pub(super) processed: usize,
    /// `Some(id)` when the byte budget cut the chunk short after object `id`;
    /// `None` when every object was handled.
    pub(super) cut_after: Option<u64>,
}

/// Run `index_one` over `objects` (ascending id) until the staged rows reach
/// `budget` bytes. Always handles at least one object, so a single huge
/// document can't stall the build; stops BEFORE the object that would start
/// past the budget, never in the middle of one.
pub(super) fn stage_backfill_chunk(
    objects: &[crate::object::Object],
    budget: usize,
    mut index_one: impl FnMut(
        &crate::object::Object,
        &mut Vec<(Bytes, Bytes)>,
        &mut StatsDelta,
    ) -> EngineResult<()>,
) -> EngineResult<StagedChunk> {
    let mut puts: Vec<(Bytes, Bytes)> = Vec::new();
    let mut delta = StatsDelta::default();
    let mut staged_bytes = 0usize;
    let mut processed = 0usize;
    let mut cut_after = None;
    for (i, obj) in objects.iter().enumerate() {
        if processed > 0 && staged_bytes >= budget {
            cut_after = Some(objects[i - 1].id);
            break;
        }
        let before = puts.len();
        index_one(obj, &mut puts, &mut delta)?;
        staged_bytes += puts[before..].iter().map(|(k, v)| k.len() + v.len()).sum::<usize>();
        processed += 1;
    }
    Ok(StagedChunk { puts, delta, processed, cut_after })
}

#[cfg(test)]
mod staging_tests {
    use super::*;
    use crate::object::{FieldMap, Object};

    fn obj(id: u64) -> Object {
        Object { type_name: "T".into(), id, fields: FieldMap::new(), raw_fields: None }
    }

    /// `index_one` that stages one row of `bytes[i]` bytes for object i.
    fn run(bytes: &[usize], budget: usize) -> StagedChunk {
        let objects: Vec<Object> = (1..=bytes.len() as u64).map(obj).collect();
        stage_backfill_chunk(&objects, budget, |o, puts, _| {
            let n = bytes[(o.id - 1) as usize];
            if n > 0 {
                puts.push((Bytes::new(), Bytes::from(vec![0u8; n])));
            }
            Ok(())
        })
        .unwrap()
    }

    #[test]
    fn stops_before_the_object_that_would_start_past_the_budget() {
        let s = run(&[400, 400, 400, 400], 1000);
        // 400 + 400 = 800 < 1000 → third object staged (1200), then cut.
        assert_eq!(s.processed, 3);
        assert_eq!(s.cut_after, Some(3));
        assert_eq!(s.puts.len(), 3);
    }

    #[test]
    fn under_budget_handles_everything() {
        let s = run(&[10, 0, 10, 10], 1000);
        assert_eq!((s.processed, s.cut_after), (4, None));
    }

    #[test]
    fn always_handles_at_least_one_object() {
        let s = run(&[5000, 10], 1000);
        assert_eq!((s.processed, s.cut_after), (1, Some(1)));
    }

    #[test]
    fn skipped_objects_count_as_handled_and_cost_nothing() {
        let s = run(&[0, 0, 0, 2000, 0], 1000);
        assert_eq!((s.processed, s.cut_after), (4, Some(4)));
    }
}
