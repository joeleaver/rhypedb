//! Open-time planning: reconciling each `@fulltext` field's persisted build
//! marker with the schema into the write-path tables and the task list.

use std::sync::Arc;

use bytes::Bytes;
use rhypedb_schema::{Schema, SchemaError};
use rhypedb_storage::ReadSnapshot;
use rhypedb_storage::key::{FulltextKeys, FulltextLayout, KeyBuilder};
use rhypedb_storage::lsm::LsmTree;

use crate::error::{EngineError, EngineResult};
use crate::fulltext::build::{BuildMarker, BuildProgress, BuildState};
use crate::fulltext::{Analyzer, FulltextField, FulltextStats};
use std::collections::HashMap;

use super::{FulltextOpenPlan, FulltextTask, commit_writes};

/// Reconcile every `@fulltext` field's build marker against the schema and
/// derive the write-path tables + the background task list. Runs on every
/// open and reload, BEFORE the `Database` exists.
///
/// Decisions per field:
/// * no marker (fresh directive, or a torn-write wipe) → `Building` from
///   cursor 0 — or `Built` immediately when the type has no objects at all —
///   at generation 0, or past any rows a previous life left (then flagged
///   stale and swept);
/// * marker with the same analyzer + positions, in the current key layout →
///   resume as recorded;
/// * marker with a different identity — including an index still in an
///   older key layout (GH #98) → a new generation in the current layout,
///   `Building`, the old rows flagged stale (swept in the background).
///   Until the rebuild finishes, `.matches` on the field refuses with
///   progress, exactly as after an analyzer change.
///
/// Every generation is built in [`FulltextLayout::CURRENT`] (see
/// [`build_layout`]), and a new one
/// is numbered past every generation whose rows exist in that layout (see
/// [`next_generation`]), so a rebuild never inherits rows it did not write.
///
/// Markers whose `(type_id, field_id)` is no longer a `@fulltext` field in
/// the schema (directive removed, field/type dropped) become `Dropping`.
pub(in crate::database) fn plan_fulltext_open(
    storage: &LsmTree,
    schema: &Schema,
    type_ids: &HashMap<String, u64>,
    field_ids: &HashMap<String, u64>,
) -> EngineResult<FulltextOpenPlan> {
    let snapshot = storage.read_snapshot();
    let mut existing: HashMap<(u64, u64), BuildMarker> = HashMap::new();
    let mut malformed: Vec<Bytes> = Vec::new();
    for (key, value) in storage.scan_prefix_at(&snapshot, &KeyBuilder::catalog_fulltext_marker_prefix())? {
        match (KeyBuilder::catalog_fulltext_marker_ids(&key), BuildMarker::decode(&value)) {
            (Some(ids), Some(m)) => {
                existing.insert(ids, m);
            }
            // A malformed marker is dropped and treated as absent: the rows
            // it described are re-derivable and the backfill is idempotent.
            _ => malformed.push(key),
        }
    }

    let mut puts: Vec<(Bytes, Bytes)> = Vec::new();
    let mut builds: Vec<FulltextTask> = Vec::new();
    let mut drops: Vec<FulltextTask> = Vec::new();
    let mut fields: HashMap<String, Vec<FulltextField>> = HashMap::new();
    let mut stats: HashMap<(u64, u64), Arc<FulltextStats>> = HashMap::new();
    let mut live: std::collections::HashSet<(u64, u64)> = std::collections::HashSet::new();

    let mut type_names: Vec<&String> = schema.types.keys().collect();
    type_names.sort();
    for type_name in type_names {
        let type_def = &schema.types[type_name];
        let type_id = type_ids[type_name];
        let mut list = Vec::new();
        for field in &type_def.fields {
            let Some(ft) = field.fulltext() else {
                continue;
            };
            let analyzer = Analyzer::from_name(&ft.analyzer).ok_or_else(|| {
                EngineError::Schema(SchemaError::Validation(format!(
                    "@fulltext on '{type_name}.{}': analyzer {:?} is not known to this engine build",
                    field.name, ft.analyzer
                )))
            })?;
            let field_id = field_ids[&format!("{type_name}.{}", field.name)];
            live.insert((type_id, field_id));

            let prior = existing.remove(&(type_id, field_id));
            let (marker, changed) = match prior {
                Some(m) if m.matches_config(analyzer.definition(), ft.positions, build_layout())
                    && m.state != BuildState::Dropping =>
                {
                    (m, false)
                }
                prior => {
                    // Identity changed (or the field was mid-drop and came
                    // back, or its key layout is older): a new generation,
                    // old rows flagged stale. With no marker at all, rows of
                    // an earlier life (a torn-write wipe of the marker, or a
                    // store an older rhypedb rebuilt) are stale too.
                    let stale = match &prior {
                        Some(_) => true,
                        None => any_index_rows(storage, &snapshot, type_id, field_id)?,
                    };
                    let generation = if stale {
                        next_generation(
                            storage,
                            &snapshot,
                            (type_id, field_id),
                            (type_name, &field.name),
                            prior.map(|m| m.generation),
                        )?
                    } else {
                        0
                    };
                    (
                        BuildMarker {
                            state: BuildState::Building,
                            generation,
                            cursor: 0,
                            positions: ft.positions,
                            stale_generations: stale,
                            layout: build_layout(),
                            analyzer: analyzer.definition().to_string(),
                        },
                        true,
                    )
                }
            };
            let keys = FulltextKeys::new(marker.layout, type_id, field_id, marker.generation);
            let mut marker = marker;
            // A type with no objects at all needs no backfill: mark Built now
            // so `.matches` works immediately on a fresh database. (Provable
            // emptiness only — `high_water == None` means no key, live or
            // tombstoned, exists under the prefix.)
            let mut changed = changed;
            if marker.state == BuildState::Building && marker.cursor == 0 {
                let prefix = KeyBuilder::object_prefix(type_id);
                let probe = storage.scan_chunk_raw(&snapshot, &prefix, &prefix, 1)?;
                if probe.high_water.is_none() {
                    marker.state = BuildState::Built;
                    changed = true;
                }
            }
            if changed {
                puts.push((KeyBuilder::catalog_fulltext_marker(type_id, field_id), marker.encode()));
            }

            // Corpus stats for the CURRENT generation (see `crate::fulltext`).
            let mut doc_count = 0u64;
            let mut total_tokens = 0u64;
            for (doc_key, value) in storage.scan_prefix_at(&snapshot, keys.docs_prefix())? {
                doc_count += 1;
                match crate::fulltext::decode_doc_len(&value) {
                    Ok(len) => total_tokens += len as u64,
                    // Derived state: count the doc at length 0 and keep
                    // opening rather than take the database offline; the
                    // posting rows still fail the SEARCH that reads them.
                    Err(e) => eprintln!(
                        "warning: full-text doc-length row for {type_name}.{} object {} is corrupt \
                         ({e}); counting it at length 0 — remove and re-add @fulltext to rebuild",
                        field.name,
                        keys.doc_object_id(&doc_key).unwrap_or(0),
                    ),
                }
            }
            let field_stats = Arc::new(FulltextStats::new(doc_count, total_tokens));
            stats.insert((type_id, field_id), Arc::clone(&field_stats));
            let ff = FulltextField {
                name: field.name.clone(),
                field_id,
                generation: marker.generation,
                keys,
                analyzer,
                positions: ft.positions,
                stats: field_stats,
                progress: Arc::new(BuildProgress::new(marker.state)),
            };
            if marker.state == BuildState::Building {
                builds.push(FulltextTask::Build {
                    type_name: type_name.clone(),
                    type_id,
                    field: ff.clone(),
                });
            }
            if marker.stale_generations {
                drops.push(FulltextTask::Drop {
                    type_id,
                    field_id,
                    keep: Some((marker.layout, marker.generation)),
                });
            }
            list.push(ff);
        }
        if !list.is_empty() {
            fields.insert(type_name.clone(), list);
        }
    }

    // Orphaned markers: the field lost its directive (or was dropped with
    // its type). Flag Dropping (durably) and sweep every generation.
    let mut orphans: Vec<((u64, u64), BuildMarker)> = existing.into_iter().collect();
    orphans.sort_by_key(|(ids, _)| *ids);
    for ((type_id, field_id), mut m) in orphans {
        debug_assert!(!live.contains(&(type_id, field_id)));
        if m.state != BuildState::Dropping {
            m.state = BuildState::Dropping;
            puts.push((KeyBuilder::catalog_fulltext_marker(type_id, field_id), m.encode()));
        }
        drops.push(FulltextTask::Drop {
            type_id,
            field_id,
            keep: None,
        });
    }

    if !puts.is_empty() || !malformed.is_empty() {
        commit_writes(storage, &puts, &malformed)?;
    }

    let mut tasks = builds;
    tasks.extend(drops);
    Ok(FulltextOpenPlan {
        fields,
        stats,
        tasks,
    })
}

/// Whether any posting or document row of `(type_id, field_id)` exists, live
/// or tombstoned, in any key layout and generation.
fn any_index_rows(storage: &LsmTree, snapshot: &ReadSnapshot, type_id: u64, field_id: u64) -> EngineResult<bool> {
    for layout in FulltextLayout::ALL {
        for prefix in layout.all_generations_prefixes(type_id, field_id) {
            if storage.scan_chunk_raw(snapshot, &prefix, &prefix, 1)?.high_water.is_some() {
                return Ok(true);
            }
        }
    }
    Ok(false)
}

/// The generation a rebuild of `(type_id, field_id)` should use: one past
/// both the marker's `prior` generation and the highest generation with any
/// row (live or tombstoned) in the layout it will be built in.
///
/// Rows of the current layout above the marker's generation exist only
/// when the marker was lost or rewritten behind this build's back — a
/// torn-write wipe, or an older rhypedb that did not know the current
/// layout, lost the marker and rebuilt the index in its own. Nothing kept
/// those rows in step with later writes, so the new generation must not
/// reuse their number: the backfill would take them as already indexed.
/// Walking the distinct generations costs one bounded probe each (there are
/// only ever a few).
///
/// A generation at `u32::MAX` leaves no number to move to; reusing one could
/// serve rows of an older index, so that is an error (it can only come from
/// a corrupt marker or key: a generation is used per rebuild).
fn next_generation(
    storage: &LsmTree,
    snapshot: &ReadSnapshot,
    (type_id, field_id): (u64, u64),
    (type_name, field): (&str, &str),
    prior: Option<u32>,
) -> EngineResult<u32> {
    let layout = build_layout();
    let mut highest = prior;
    let all = layout.all_generations_prefixes(type_id, field_id);
    for (family, family_prefix) in all.iter().enumerate() {
        let mut start = family_prefix.clone();
        loop {
            let probe = storage.scan_chunk_raw(snapshot, family_prefix, &start, 1)?;
            let Some(key) = probe.high_water else {
                break;
            };
            match layout.generation(&key) {
                Some(g) => {
                    highest = Some(highest.map_or(g, |h| h.max(g)));
                    let Some(next) = g.checked_add(1) else {
                        break;
                    };
                    start = layout.generation_prefixes(type_id, field_id, next)[family].clone();
                }
                // Unparseable (corrupt) key: step past it. The sweep deletes
                // it with the rest of the stale rows.
                None => {
                    let mut next = key.to_vec();
                    next.push(0);
                    start = bytes::Bytes::from(next);
                }
            }
        }
    }
    match highest {
        None => Ok(0),
        Some(h) => h.checked_add(1).ok_or_else(|| {
            EngineError::FulltextIndexCorrupt {
                type_name: type_name.to_string(),
                field: field.to_string(),
                detail: format!("generation {h} leaves no generation for a rebuild"),
            }
        }),
    }
}

/// The key layout new generations are built in: [`FulltextLayout::CURRENT`].
/// Tests can pin another one on their thread (see [`test_layout`]) to create
/// a store exactly as an older rhypedb left it.
fn build_layout() -> FulltextLayout {
    #[cfg(test)]
    if let Some(layout) = test_layout::pinned() {
        return layout;
    }
    FulltextLayout::CURRENT
}

/// Test seam: build new index generations in a given layout on this thread.
#[cfg(test)]
pub(crate) mod test_layout {
    use std::cell::Cell;

    use rhypedb_storage::key::FulltextLayout;

    thread_local! {
        static PINNED: Cell<Option<FulltextLayout>> = const { Cell::new(None) };
    }

    pub(super) fn pinned() -> Option<FulltextLayout> {
        PINNED.with(Cell::get)
    }

    /// Run `f` with every database opened (or reloaded) on this thread
    /// planning its full-text indexes in `layout`.
    pub(crate) fn with<R>(layout: FulltextLayout, f: impl FnOnce() -> R) -> R {
        struct Reset(Option<FulltextLayout>);
        impl Drop for Reset {
            fn drop(&mut self) {
                PINNED.with(|p| p.set(self.0));
            }
        }
        let _reset = Reset(PINNED.with(|p| p.replace(Some(layout))));
        f()
    }
}
