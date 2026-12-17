//! Open-time reconcile of ordered indexes against their build-state rows.
//!
//! Each index has a `y:<type_id>:<index_id>` row holding its definition and
//! a state byte:
//!
//! * `BUILDING` is written before a backfill starts.
//! * `BUILT` is written once every object existing then has its entry.
//!
//! On every open and reload, before the handle is returned:
//!
//! * A row whose index is no longer declared (directive removed or changed,
//!   or its type dropped) has its entries swept and is deleted.
//! * A declared index without a `BUILT` row has its range swept (a crash may
//!   have left part of a build, and an old handle may have written entries
//!   after a reload removed the index), then is built from the type's
//!   objects.
//!
//! This runs synchronously, so the work is proportional to the objects of
//! the affected types, once per declaration change. That is sound because
//! nothing else writes meanwhile. On open, no handle exists yet. On reload
//! (and the other rebuilds), the caller holds `migration_lock.write()`,
//! which every write path takes for reading. From then on, every write
//! maintains every declared index in its own transaction.

use std::collections::{HashMap, HashSet};

use bytes::Bytes;
use rhypedb_storage::ReadSnapshot;
use rhypedb_storage::key::KeyBuilder;

use super::OrderedIndex;
use crate::database::DatabaseCore;
use crate::error::{EngineError, EngineResult};
use crate::object::deserialize_fields;

const STATE_BUILDING: u8 = 1;
const STATE_BUILT: u8 = 2;

/// Rows staged per commit while sweeping or building.
const BATCH: usize = 1024;

/// What the reconcile did, for tests and logs.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub(crate) struct ReconcileReport {
    pub(crate) built: usize,
    pub(crate) swept: usize,
    pub(crate) entries_written: usize,
    pub(crate) entries_swept: usize,
}

impl DatabaseCore {
    /// Build missing ordered indexes and sweep undeclared ones (see the
    /// module docs). Called once per open and rebuild, before any thread
    /// starts.
    pub(crate) fn reconcile_ordered_indexes(&self) -> EngineResult<ReconcileReport> {
        let mut report = ReconcileReport::default();
        let snapshot = self.storage.read_snapshot();
        self.refuse_indexes_over_migrating_fields(&snapshot)?;
        let mut states: HashMap<(u64, u64), u8> = HashMap::new();
        for (key, value) in self
            .storage
            .scan_prefix_at(&snapshot, &KeyBuilder::ordered_index_state_prefix())?
        {
            if let (Some(ids), Some(&state)) =
                (KeyBuilder::ordered_index_state_ids(&key), value.first())
            {
                states.insert(ids, state);
            }
        }
        // The sweeps and builds below commit many batches, and read at
        // snapshots of their own.
        drop(snapshot);

        let mut declared: HashSet<(u64, u64)> = HashSet::new();
        for (type_name, list) in &self.ordered_indexes {
            let type_id = self.resolve_type_id(type_name)?;
            for index in list {
                declared.insert((type_id, index.index_id));
            }
        }

        // Sweep first: an undeclared index's rows go whether or not a build
        // follows.
        let mut undeclared: Vec<(u64, u64)> =
            states.keys().filter(|ids| !declared.contains(ids)).copied().collect();
        undeclared.sort_unstable();
        for (type_id, index_id) in undeclared {
            report.entries_swept += self.sweep_ordered_index(type_id, index_id)?;
            self.commit_ordered_rows(&[], &[KeyBuilder::ordered_index_state(type_id, index_id)])?;
            report.swept += 1;
        }

        let mut type_names: Vec<&String> = self.ordered_indexes.keys().collect();
        type_names.sort();
        for type_name in type_names {
            let type_id = self.resolve_type_id(type_name)?;
            let pending: Vec<&OrderedIndex> = self.ordered_indexes[type_name]
                .iter()
                .filter(|index| states.get(&(type_id, index.index_id)) != Some(&STATE_BUILT))
                .collect();
            if pending.is_empty() {
                continue;
            }
            for index in &pending {
                self.commit_ordered_rows(&[state_row(type_id, index, STATE_BUILDING)], &[])?;
                report.entries_swept += self.sweep_ordered_index(type_id, index.index_id)?;
            }
            report.entries_written += self.backfill_ordered_indexes(type_name, type_id, &pending)?;
            let built: Vec<(Bytes, Bytes)> =
                pending.iter().map(|index| state_row(type_id, index, STATE_BUILT)).collect();
            self.commit_ordered_rows(&built, &[])?;
            report.built += pending.len();
        }
        Ok(report)
    }

    /// Refuse a declared index over a field an unsettled type-change plan is
    /// rewriting. Creating such a plan is refused while the index exists
    /// (`validate_field_type_change`), but a schema can add the index while a
    /// plan is in flight. The plan's chunks and cutover rewrite objects
    /// without touching index entries, and the field's value changes kind,
    /// which changes its component. Indexes over the type's other fields are
    /// unaffected: their components don't change. A dry-run plan rewrites
    /// nothing, but it is refused too: the refusal lasts only until it
    /// settles, and one rule for every unsettled plan is simpler to trust.
    fn refuse_indexes_over_migrating_fields(&self, snapshot: &ReadSnapshot) -> EngineResult<()> {
        if self.ordered_indexes.is_empty() {
            return Ok(());
        }
        for plan in crate::catalog::scan_migration_plans(&self.storage, snapshot)? {
            if !plan.status.quiesces() {
                continue;
            }
            let Some(list) = self.ordered_indexes.get(&plan.type_name) else { continue };
            if list.iter().any(|index| index.def.fields().any(|f| f == plan.field_name)) {
                return Err(EngineError::OrderedIndexOverMigratingField {
                    qualified: format!("{}.{}", plan.type_name, plan.field_name),
                    plan_id: plan.plan_id,
                });
            }
        }
        Ok(())
    }

    /// Delete every entry of one index. Returns how many it deleted.
    fn sweep_ordered_index(&self, type_id: u64, index_id: u64) -> EngineResult<usize> {
        let prefix = KeyBuilder::ordered_index_prefix(type_id, index_id);
        let mut start = prefix.to_vec();
        let mut swept = 0;
        loop {
            let snapshot = self.storage.read_snapshot();
            let chunk = self.storage.scan_chunk_raw(&snapshot, &prefix, &start, BATCH)?;
            let keys: Vec<Bytes> = chunk.live.into_iter().map(|(k, _)| k).collect();
            swept += keys.len();
            self.commit_ordered_rows(&[], &keys)?;
            let (Some(high_water), true) = (chunk.high_water, chunk.more) else {
                return Ok(swept);
            };
            // Resume strictly after the highest key visited, live or not:
            // the keyspace is prefix-free, so `key ‖ 0x00` is the smallest
            // key after it.
            start = high_water.to_vec();
            start.push(0);
        }
    }

    /// Put the entries of every `pending` index for every object of the
    /// type, at one snapshot. Returns how many entries it wrote.
    fn backfill_ordered_indexes(
        &self,
        type_name: &str,
        type_id: u64,
        pending: &[&OrderedIndex],
    ) -> EngineResult<usize> {
        let snapshot = self.storage.read_snapshot();
        let mut puts: Vec<(Bytes, Bytes)> = Vec::with_capacity(BATCH);
        let mut written = 0;
        self.for_each_raw_object(type_name, &snapshot, |object_id, data| {
            let fields = deserialize_fields(data);
            for index in pending {
                puts.push((index.key(type_id, &fields, object_id), Bytes::new()));
            }
            if puts.len() >= BATCH {
                written += puts.len();
                self.commit_ordered_rows(&puts, &[])?;
                puts.clear();
            }
            Ok::<_, EngineError>(true)
        })?;
        written += puts.len();
        self.commit_ordered_rows(&puts, &[])?;
        Ok(written)
    }

    /// Commit `puts` and `deletes` in one transaction. Nothing else writes
    /// while the reconcile runs (see the module docs), so a write conflict
    /// cannot happen; one is reported rather than retried.
    pub(super) fn commit_ordered_rows(&self, puts: &[(Bytes, Bytes)], deletes: &[Bytes]) -> EngineResult<()> {
        if puts.is_empty() && deletes.is_empty() {
            return Ok(());
        }
        let mut txn = self.storage.begin_txn();
        let staged = (|| {
            if !puts.is_empty() {
                self.storage.put_batch(&mut txn, puts)?;
            }
            if !deletes.is_empty() {
                self.storage.delete_batch(&mut txn, deletes)?;
            }
            Ok::<_, rhypedb_storage::Error>(())
        })();
        if let Err(e) = staged {
            self.storage.abort(&mut txn);
            return Err(EngineError::Storage(e));
        }
        match self.storage.commit(&mut txn) {
            Ok(_) => Ok(()),
            Err(e) => {
                self.storage.abort(&mut txn);
                Err(match e {
                    rhypedb_storage::Error::WriteConflict => EngineError::WriteConflict,
                    other => EngineError::Storage(other),
                })
            }
        }
    }
}

fn state_row(type_id: u64, index: &OrderedIndex, state: u8) -> (Bytes, Bytes) {
    let mut value = vec![state];
    value.extend_from_slice(&index.definition_bytes());
    (KeyBuilder::ordered_index_state(type_id, index.index_id), Bytes::from(value))
}
