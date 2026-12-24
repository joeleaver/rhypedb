//! Open-time recovery: the pending-job reconcile, the HNSW rebuild from the
//! durable `v:` keys, and HNSW snapshots.

use super::*;

impl Vectorizer {
    /// Re-enqueue vectorize jobs orphaned by a crash between `claim_batch`
    /// (which deletes + commits the queue entry up front) and `store_and_index`
    /// (which writes the `v:` vector and flips the state to `Indexed`). Such a
    /// job leaves a durable `vector_state == Pending` with no queue entry and no
    /// vector, and nothing else re-creates it — the HNSW rebuild only sweeps the
    /// `v:` keyspace — so without this the object stays unindexed until its
    /// source row is mutated again (silent loss across a hard kill / jkbase
    /// Pause→SIGKILL). Runs once at open, single-threaded, before the worker
    /// starts, so it cannot race a live claim.
    ///
    /// The same sweep picks up every other `Pending` state with no queue
    /// entry: jobs an earlier process deferred or abandoned (see
    /// [`IndexingStatus::awaiting_reopen`]), and writes made through a
    /// database with no vectorizer attached, which stage only the `Pending`
    /// state (stamped [`UNASSIGNED_JOB`]).
    ///
    /// Only `@vectorize` fields are auto-embedded; bare (BYO) `Vector` fields are
    /// written `Indexed` directly by `ingest_vectors`, so they never sit at
    /// `Pending` and are excluded. A `Pending` state whose queue entry still
    /// exists is a normal backlog job (not an orphan) and is left alone — so a
    /// routine restart never double-enqueues. A `Pending` state whose object no
    /// longer exists (or whose source field is no longer a string) is a true
    /// orphan the worker would only drop; it is cleaned up so the scan converges.
    pub(super) fn reconcile_pending_jobs(&self) -> EngineResult<()> {
        self.enqueue_pending_states(Sweep::AtOpen)
    }

    /// Enqueue every `Pending` state written by a database write with no
    /// vectorizer attached (stamped [`UNASSIGNED_JOB`]); called when this
    /// vectorizer is attached. Safe while the worker runs and writes land: no
    /// queue entry or claim ever holds such a state, each gets a job with a
    /// fresh id (so the superseded rule orders it against any newer write),
    /// and one whose object has no source text left is enqueued anyway, for
    /// the worker to clear under that rule.
    pub(crate) fn adopt_unassigned_jobs(&self) -> EngineResult<()> {
        self.enqueue_pending_states(Sweep::Unassigned)
    }

    fn enqueue_pending_states(&self, sweep: Sweep) -> EngineResult<()> {
        struct Tmpl {
            type_name: String,
            source_field: String,
            vector_field: String,
            model: String,
        }
        // (type_id, field_id) -> job template, for every @vectorize field.
        let mut templates: HashMap<(u64, u64), Tmpl> = HashMap::new();
        for type_def in self.schema.types.values() {
            let Some(&type_id) = self.type_ids.get(&type_def.name) else {
                continue;
            };
            for field in &type_def.fields {
                if !matches!(field.field_type, FieldType::Vector(_)) {
                    continue;
                }
                let Some(vd) = field.vectorize() else {
                    continue;
                };
                let field_key = format!("{}.{}", type_def.name, field.name);
                let Some(&field_id) = self.field_ids.get(&field_key) else {
                    continue;
                };
                templates.insert(
                    (type_id, field_id),
                    Tmpl {
                        type_name: type_def.name.clone(),
                        source_field: vd.source_field.clone(),
                        vector_field: field.name.clone(),
                        model: vd.model.clone(),
                    },
                );
            }
        }
        if templates.is_empty() {
            return Ok(());
        }

        let snapshot = self.storage.read_snapshot();

        // Objects already on the queue (legitimately pending, not orphaned), keyed
        // by (type_id, object_id, field_id). Skip these so a normal restart with a
        // pending backlog doesn't double-enqueue (and double-embed) every job.
        // (An unassigned state never has a job of its own on the queue.)
        let mut queued: HashSet<(u64, u64, u64)> = HashSet::new();
        let queue = match sweep {
            Sweep::AtOpen => self
                .storage
                .scan_prefix_at(&snapshot, &KeyBuilder::queue_prefix())?,
            Sweep::Unassigned => Vec::new(),
        };
        for (_, value) in &queue {
            if let Some(job) = VectorizeJob::deserialize(value) {
                let field_key = format!("{}.{}", job.type_name, job.vector_field);
                if let (Some(&tid), Some(&fid)) = (
                    self.type_ids.get(&job.type_name),
                    self.field_ids.get(&field_key),
                ) {
                    queued.insert((tid, job.object_id, fid));
                }
                // A queued job whose stored type/field name no longer resolves
                // (e.g. renamed after enqueue) is simply omitted from `queued`.
                // Benign: the live worker would itself drop that stale-name job
                // (process_batch resolves by current name), and reconcile keys the
                // state keyspace by the stable field_id, so the object is just
                // re-enqueued under its current name instead.
            }
        }

        let type_ids: HashSet<u64> = templates.keys().map(|(t, _)| *t).collect();
        let mut to_enqueue: Vec<VectorizeJob> = Vec::new();
        let mut stale_states: Vec<Bytes> = Vec::new();

        for type_id in type_ids {
            let prefix = KeyBuilder::vector_state_type_prefix(type_id);
            for (key, value) in &self.storage.scan_prefix_at(&snapshot, &prefix)? {
                // Only Pending states are orphan candidates.
                if value.first().copied().map(VectorState::from) != Some(VectorState::Pending) {
                    continue;
                }
                // Key: s:<type_id>:<object_id>:<field_id> — object_id [11..19],
                // field_id [20..28].
                if key.len() < 28 {
                    continue;
                }
                let object_id = u64::from_be_bytes(key[11..19].try_into().unwrap());
                let field_id = u64::from_be_bytes(key[20..28].try_into().unwrap());
                let Some(tmpl) = templates.get(&(type_id, field_id)) else {
                    continue; // a Vector field without @vectorize — not auto-embedded
                };
                let unassigned = jobs::state_stamp(value) == UNASSIGNED_JOB;
                if sweep == Sweep::Unassigned && !unassigned {
                    continue;
                }
                // Still on the queue → the worker will handle it. Except a
                // state no job was reserved for (written while no vectorizer
                // was attached): it supersedes every queued job, so it needs
                // a job of its own.
                if queued.contains(&(type_id, object_id, field_id)) && !unassigned {
                    continue;
                }

                // Mirror process_batch's filter: re-enqueue only if the source row
                // still exists and carries a string source value; otherwise the
                // state is a true orphan (object deleted / source cleared) and is
                // cleaned up so it isn't re-scanned every restart. A row that
                // can't be read may well exist, so that is an error.
                let obj_key = KeyBuilder::object(type_id, object_id);
                let has_source_text =
                    self.storage.get_at(&snapshot, &obj_key)?.is_some_and(|data| {
                        matches!(
                            deserialize_fields(&data).get(&tmpl.source_field),
                            Some(Value::String(_))
                        )
                    });

                // Only the open-time sweep runs alone, so only it may delete:
                // a live sweep leaves an orphan to the worker.
                if has_source_text || sweep == Sweep::Unassigned {
                    to_enqueue.push(VectorizeJob {
                        type_name: tmpl.type_name.clone(),
                        object_id,
                        source_field: tmpl.source_field.clone(),
                        vector_field: tmpl.vector_field.clone(),
                        model: tmpl.model.clone(),
                    });
                } else {
                    stale_states.push(key.clone());
                }
            }
        }

        // Everything is read; the writes below need no hold on it.
        drop(snapshot);

        // Clean up true orphans (object gone / source cleared) in one txn.
        if !stale_states.is_empty() {
            let mut txn = self.storage.begin_txn();
            for key in &stale_states {
                self.storage.delete(&mut txn, key)?;
            }
            self.storage.commit(&mut txn).map_err(|e| match e {
                rhypedb_storage::Error::WriteConflict => crate::EngineError::WriteConflict,
                other => crate::EngineError::Storage(other),
            })?;
        }

        // Re-enqueue recoverable orphans in one txn (each gets a fresh queue
        // entry and its Pending state re-asserted). Idempotent: a later
        // store_and_index for an already-indexed object just re-inserts the
        // same object_id.
        self.enqueue_many(&to_enqueue)?;

        Ok(())
    }

    pub(super) fn snapshot_path(&self, index_key: &str) -> std::path::PathBuf {
        let sanitized = index_key.replace('.', "_");
        self.storage.data_dir().join(format!("hnsw_{sanitized}.bin"))
    }

    /// Rebuild HNSW indexes from snapshots or persisted vectors.
    /// Tries loading a serialized snapshot first (O(n) sequential read).
    /// Falls back to full rebuild from f32 vectors in the LSM if no
    /// snapshot exists or the snapshot is corrupt.
    pub(super) fn rebuild_indexes(&self) -> EngineResult<()> {
        let mut indexes = self.indexes.write();
        if indexes.is_empty() {
            return Ok(());
        }

        let index_keys: Vec<String> = indexes.keys().cloned().collect();

        for index_key in &index_keys {
            let snapshot_path = self.snapshot_path(index_key);

            // Try loading from snapshot (an in-memory database has none: its
            // storage names no directory).
            if !self.storage.is_in_memory() && snapshot_path.exists() {
                match std::fs::File::open(&snapshot_path) {
                    Ok(file) => {
                        let mut reader = std::io::BufReader::new(file);
                        match QuantizedIndex::load(&mut reader) {
                            Ok(loaded) => {
                                // The schema is the source of truth: the fresh
                                // index already in the map carries the config the
                                // current `@index` directive resolves to. If a
                                // persisted snapshot was built with a different
                                // bits/metric/m/ef_construction, it can't be
                                // reconciled in place — drop it and rebuild from
                                // the LSM f32 (which `save_single_snapshot` then
                                // persists with the new config, so the next
                                // restart matches and does not rebuild again).
                                let mismatch = {
                                    let target = indexes.get(index_key).unwrap();
                                    index_config_mismatch(target, &loaded)
                                };
                                if let Some(reason) = mismatch {
                                    eprintln!(
                                        "HNSW snapshot for {index_key} was built with a different \
                                         @index config ({reason}); rebuilding from LSM to match the schema"
                                    );
                                    // Fall through to the full LSM rebuild below,
                                    // which uses the fresh target-config index.
                                } else {
                                    let loaded = Arc::new(loaded);

                                    // Delta rebuild: insert any vectors in LSM missing from the snapshot.
                                    let delta = self.insert_delta_vectors(
                                        index_key, &loaded,
                                    )?;

                                    indexes.insert(index_key.clone(), loaded);
                                    eprintln!(
                                        "loaded HNSW snapshot for {index_key} ({} vectors, {delta} delta)",
                                        indexes[index_key].len()
                                    );
                                    continue;
                                }
                            }
                            Err(e) => {
                                eprintln!(
                                    "corrupt HNSW snapshot for {index_key}, rebuilding: {e}"
                                );
                            }
                        }
                    }
                    Err(e) => {
                        eprintln!("failed to open HNSW snapshot for {index_key}: {e}");
                    }
                }
            }

            // Full rebuild from f32 vectors in LSM.
            let index = indexes.get(index_key).unwrap();
            let count = self.rebuild_index_from_lsm(index_key, index)?;

            if count > 0 {
                eprintln!("rebuilt HNSW index for {index_key}: {count} vectors");
                self.save_single_snapshot(index_key, index);
            }
        }

        Ok(())
    }

    /// Insert any f32 vectors from the LSM that are missing from a loaded index.
    /// Returns the number of delta vectors inserted.
    pub(super) fn insert_delta_vectors(
        &self,
        index_key: &str,
        index: &QuantizedIndex,
    ) -> EngineResult<usize> {
        let (type_id, field_id) = match self.resolve_index_ids(index_key) {
            Some(ids) => ids,
            None => return Ok(0),
        };

        let vectors = self.scan_vectors_for_field(type_id, field_id)?;
        // Only the vectors not already in the loaded index; insert them in parallel.
        let missing: Vec<(u64, Vec<f32>)> = vectors
            .into_iter()
            .filter(|(object_id, _)| !index.contains_id(*object_id))
            .collect();
        let delta = missing.len();
        index.insert_parallel(&missing);

        Ok(delta)
    }

    /// Rebuild an index fully from f32 vectors in the LSM.
    /// Returns the number of vectors inserted.
    pub(super) fn rebuild_index_from_lsm(
        &self,
        index_key: &str,
        index: &QuantizedIndex,
    ) -> EngineResult<usize> {
        let (type_id, field_id) = match self.resolve_index_ids(index_key) {
            Some(ids) => ids,
            None => return Ok(0),
        };

        let vectors = self.scan_vectors_for_field(type_id, field_id)?;
        let count = vectors.len();
        index.insert_parallel(&vectors);

        Ok(count)
    }

    pub(super) fn resolve_index_ids(&self, index_key: &str) -> Option<(u64, u64)> {
        let mut parts = index_key.splitn(2, '.');
        let type_name = parts.next()?;
        let type_id = *self.type_ids.get(type_name)?;
        let field_id = *self.field_ids.get(index_key)?;
        Some((type_id, field_id))
    }

    pub(super) fn scan_vectors_for_field(
        &self,
        type_id: u64,
        field_id: u64,
    ) -> EngineResult<Vec<(u64, Vec<f32>)>> {
        let prefix = KeyBuilder::vector_prefix(type_id);
        let snapshot = self.storage.read_snapshot();
        let entries = self.storage.scan_prefix_at(&snapshot, &prefix)?;

        let mut results = Vec::new();
        for (key, data) in &entries {
            // Cold-reopen rebuild boundary: a crash partway through this scan must
            // still converge on the next reopen (the rebuild is purely derived
            // from the durable `v:` keyspace and writes nothing).
            crash_inject::hit(crash_inject::Site::VectorizeRebuildMidScan);
            if key.len() < 2 + 8 + 1 + 8 + 1 + 8 {
                continue;
            }
            let key_field_id_bytes: [u8; 8] = key[key.len() - 8..].try_into().unwrap();
            let key_field_id = u64::from_be_bytes(key_field_id_bytes);
            if key_field_id != field_id {
                continue;
            }
            let obj_id_start = key.len() - 8 - 1 - 8;
            let obj_id_bytes: [u8; 8] =
                key[obj_id_start..obj_id_start + 8].try_into().unwrap();
            let object_id = u64::from_be_bytes(obj_id_bytes);

            if let Some(vector) = deserialize_f32_vec(data) {
                results.push((object_id, vector));
            }
        }

        Ok(results)
    }

    /// Save all HNSW index snapshots to disk.
    pub fn save_snapshots(&self) {
        let indexes = self.indexes.read();
        for (index_key, index) in indexes.iter() {
            self.save_single_snapshot(index_key, index);
        }
        self.snapshots_dirty.store(false, Ordering::SeqCst);
        *self.last_snapshot_save.lock() = Instant::now();
    }

    /// Save snapshots if something was indexed since the last save and
    /// either `force` (queue drained / shutting down) or [`SNAPSHOT_INTERVAL`]
    /// has elapsed. See `SNAPSHOT_INTERVAL` for why not after every batch.
    pub(super) fn save_snapshots_if_due(&self, force: bool) {
        if !self.snapshots_dirty.load(Ordering::SeqCst) {
            return;
        }
        if force || self.last_snapshot_save.lock().elapsed() >= SNAPSHOT_INTERVAL {
            self.save_snapshots();
        }
    }

    pub(super) fn save_single_snapshot(&self, index_key: &str, index: &QuantizedIndex) {
        // An in-memory database writes no files: its index is rebuilt from
        // nothing whenever it opens.
        if index.is_empty() || self.storage.is_in_memory() {
            return;
        }
        let path = self.snapshot_path(index_key);
        let tmp_path = path.with_extension("bin.tmp");
        match std::fs::File::create(&tmp_path) {
            Ok(file) => {
                let mut writer = BufWriter::new(file);
                if let Err(e) = index.save(&mut writer) {
                    eprintln!("failed to write HNSW snapshot for {index_key}: {e}");
                    let _ = std::fs::remove_file(&tmp_path);
                    return;
                }
                if let Err(e) = std::io::Write::flush(&mut writer) {
                    eprintln!("failed to flush HNSW snapshot for {index_key}: {e}");
                    let _ = std::fs::remove_file(&tmp_path);
                    return;
                }
                if let Err(e) = std::fs::rename(&tmp_path, &path) {
                    eprintln!("failed to rename HNSW snapshot for {index_key}: {e}");
                    let _ = std::fs::remove_file(&tmp_path);
                }
            }
            Err(e) => {
                eprintln!("failed to create HNSW snapshot file for {index_key}: {e}");
            }
        }
    }
}

/// Which `Pending` states [`Vectorizer::enqueue_pending_states`] enqueues.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Sweep {
    /// At open, before the worker starts: every `Pending` state with no job
    /// on the queue, and orphans are deleted.
    AtOpen,
    /// While live: only the states no job was ever reserved for.
    Unassigned,
}
