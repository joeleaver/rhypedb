//! Open-time planning: reconciling each `@fulltext` field's persisted build
//! marker with the schema into the write-path tables and the task list.

use std::sync::Arc;

use bytes::Bytes;
use rhypedb_schema::{Schema, SchemaError};
use rhypedb_storage::key::KeyBuilder;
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
/// * no marker (fresh directive, or a torn-write wipe) → generation 0,
///   `Building` from cursor 0 — or `Built` immediately when the type has no
///   objects at all;
/// * marker with the same analyzer + positions → resume as recorded;
/// * marker with a different identity → generation + 1, `Building`, the old
///   generation flagged stale (swept in the background).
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
    for (key, value) in storage.scan_prefix_at(snapshot, &KeyBuilder::catalog_fulltext_marker_prefix())? {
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
                Some(m) if m.matches_config(analyzer.definition(), ft.positions) && m.state != BuildState::Dropping => {
                    (m, false)
                }
                Some(m) => (
                    // Identity changed (or the field was mid-drop and came
                    // back): a new generation, old rows flagged stale.
                    BuildMarker {
                        state: BuildState::Building,
                        generation: m.generation.wrapping_add(1),
                        cursor: 0,
                        positions: ft.positions,
                        stale_generations: true,
                        analyzer: analyzer.definition().to_string(),
                    },
                    true,
                ),
                None => (
                    BuildMarker {
                        state: BuildState::Building,
                        generation: 0,
                        cursor: 0,
                        positions: ft.positions,
                        stale_generations: false,
                        analyzer: analyzer.definition().to_string(),
                    },
                    true,
                ),
            };
            let mut marker = marker;
            // A type with no objects at all needs no backfill: mark Built now
            // so `.matches` works immediately on a fresh database. (Provable
            // emptiness only — `high_water == None` means no key, live or
            // tombstoned, exists under the prefix.)
            let mut changed = changed;
            if marker.state == BuildState::Building && marker.cursor == 0 {
                let prefix = KeyBuilder::object_prefix(type_id);
                let probe = storage.scan_chunk_raw(snapshot, &prefix, &prefix, 1)?;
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
            for (doc_key, value) in storage.scan_prefix_at(
                snapshot,
                &KeyBuilder::fulltext_doc_prefix(type_id, field_id, marker.generation),
            )? {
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
                        KeyBuilder::fulltext_object_id(&doc_key).unwrap_or(0),
                    ),
                }
            }
            let field_stats = Arc::new(FulltextStats::new(doc_count, total_tokens));
            stats.insert((type_id, field_id), Arc::clone(&field_stats));
            let ff = FulltextField {
                name: field.name.clone(),
                field_id,
                generation: marker.generation,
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
                    keep: Some(marker.generation),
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
