//! Scans: whole-type scans and counts, bounded chunked scans ([`ObjectChunk`]),
//! read snapshots, and the raw prefix scans the other read paths build on.

use bytes::Bytes;
use rhypedb_storage::ReadSnapshot;
use rhypedb_storage::key::KeyBuilder;

use crate::error::{EngineError, EngineResult};
use crate::object::{FieldMap, Object, deserialize_fields, deserialize_fields_projected};

use super::DatabaseCore;

/// One bounded, OOM-safe step of an ascending object scan
/// ([`Database::scan_chunk`]). Mirrors storage's [`rhypedb_storage::lsm::ChunkScan`]
/// but yields decoded [`Object`]s instead of raw key/value pairs.
#[derive(Debug, Clone)]
pub struct ObjectChunk {
    /// Live objects in this chunk, ascending by object id. May be shorter than
    /// the requested `max_distinct` (or empty) when the chunk straddles a run
    /// of tombstoned ids — do NOT treat a short vec as end-of-range.
    pub objects: Vec<Object>,
    /// Highest object id visited this chunk, tombstones included. `None` iff
    /// the range is exhausted (no key at/after the cursor). Pass it back as the
    /// next `cursor` to resume.
    pub next_cursor: Option<u64>,
    /// `true` when more objects may exist strictly past `next_cursor`. `false`
    /// PROVES the scan is complete. Only `!more` (or `next_cursor == None`) is
    /// a sound stop condition.
    pub more: bool,
}

impl DatabaseCore {
    /// Scan all objects of a given type. Uses the LSM prefix scan on the
    /// object key prefix, so this is a real index scan — not a brute-force probe.
    pub fn scan_type(&self, type_name: &str) -> EngineResult<Vec<Object>> {
        let mut objects = Vec::new();
        self.for_each_raw_object(type_name, &self.storage.read_snapshot(), |id, data| {
            objects.push(self.decode_object(type_name, id, data));
            Ok::<_, EngineError>(true)
        })?;
        Ok(objects)
    }

    /// Stream every live object of `type_name` visible at `snapshot`, in
    /// ascending id order, as `(object_id, raw blob)`. `f` returns `Ok(true)`
    /// to continue or `Ok(false)` to stop early. Walks the type in bounded
    /// chunks ([`scan_chunk`](Self::scan_chunk)'s tombstone-correct protocol),
    /// so peak memory is one chunk of blob handles — not a merged copy of the
    /// whole type — whatever `f` keeps. Decode with
    /// [`decode_object`](Self::decode_object) /
    /// [`decode_object_projected`](Self::decode_object_projected).
    pub fn for_each_raw_object<E: From<EngineError>>(
        &self,
        type_name: &str,
        snapshot: &ReadSnapshot,
        mut f: impl FnMut(u64, &Bytes) -> Result<bool, E>,
    ) -> Result<(), E> {
        const CHUNK: usize = 1024;
        let type_id = self.resolve_type_id(type_name)?;
        let prefix = KeyBuilder::object_prefix(type_id);
        let mut start = prefix.clone();
        loop {
            let chunk = self
                .storage
                .scan_chunk_raw(snapshot, &prefix, &start, CHUNK)
                .map_err(|e| E::from(EngineError::Storage(e)))?;
            for (key, data) in &chunk.live {
                if key.len() < 8 {
                    continue;
                }
                let id = u64::from_be_bytes(key[key.len() - 8..].try_into().unwrap());
                if !f(id, data)? {
                    return Ok(());
                }
            }
            let Some(hw) = chunk.high_water else {
                return Ok(());
            };
            if !chunk.more {
                return Ok(());
            }
            // Resume strictly after the highest key visited (live or not).
            let hw_id = u64::from_be_bytes(hw[hw.len() - 8..].try_into().unwrap());
            let Some(next) = hw_id.checked_add(1) else {
                return Ok(());
            };
            start = KeyBuilder::object(type_id, next);
        }
    }

    /// Tombstone-CORRECT live count of one type's objects (a count-only keyspace
    /// scan over `o:<type_id>:` that retains only a liveness bool per key, not the
    /// object payloads). Used by the query governor to refuse an over-budget
    /// unindexed scan BEFORE materializing any objects — much lighter than the
    /// object set, and (unlike a *limited* scan) never under-counts across leading
    /// tombstones.
    pub fn count_type(&self, type_name: &str) -> EngineResult<u64> {
        let type_id = self.resolve_type_id(type_name)?;
        let prefix = KeyBuilder::object_prefix(type_id);
        let snapshot = self.storage.read_snapshot();
        Ok(self.storage.count_prefix_at(&snapshot, &prefix)?)
    }

    /// Metering: total live objects across ALL types — a count-only keyspace scan
    /// (no field deserialize, no value retention). O(n) in object count; for the
    /// infrequently-polled `/status` metering counters. The host cannot compute
    /// this without the engine (it must never parse the guest keyspace).
    pub fn count_objects(&self) -> EngineResult<u64> {
        let snapshot = self.storage.read_snapshot();
        let prefix = KeyBuilder::all_objects_prefix();
        Ok(self.storage.count_prefix_at(&snapshot, &prefix)?)
    }

    /// Metering: total live forward edges (relationship links) across all
    /// relationships. Reverse-edge index entries (`r:`) are excluded, so each link
    /// counts once. Same cost profile as [`count_objects`](Self::count_objects).
    pub fn count_edges(&self) -> EngineResult<u64> {
        let snapshot = self.storage.read_snapshot();
        let prefix = KeyBuilder::all_edges_prefix();
        Ok(self.storage.count_prefix_at(&snapshot, &prefix)?)
    }

    /// Column-projected type scan: like [`scan_type`](Self::scan_type) but
    /// deserializes only `fields` per object. The win scales with the ratio of
    /// skipped columns to kept ones — a wide type scanned for two columns pays
    /// a fraction of the full-deserialize cost.
    pub fn scan_type_projected(
        &self,
        type_name: &str,
        fields: &[&str],
    ) -> EngineResult<Vec<Object>> {
        let mut objects = Vec::new();
        self.for_each_raw_object(type_name, &self.storage.read_snapshot(), |id, data| {
            objects.push(self.decode_object_projected(type_name, id, data, fields));
            Ok::<_, EngineError>(true)
        })?;
        Ok(objects)
    }

    /// One bounded, OOM-safe step of an ascending scan over every live object
    /// of `type_name`, visible at `snapshot`.
    ///
    /// Unlike [`scan_type`](Self::scan_type) — which materializes the whole
    /// type in memory — this walks the `o:<type_id>:` keyspace in chunks of at
    /// most `max_distinct` distinct keys, so a caller (logical export, bulk
    /// re-index) can stream an arbitrarily large type with bounded peak memory.
    ///
    /// Resume protocol: start with `cursor == 0`; each call returns
    /// [`ObjectChunk::next_cursor`] (the highest object id visited this chunk,
    /// tombstones included) — pass it back verbatim as the next `cursor`. Stop
    /// when [`ObjectChunk::more`] is `false` (or `next_cursor` is `None`).
    /// NEVER infer end-of-range from a short `objects` vec: a chunk may straddle
    /// a run of tombstoned object ids, returning few (or zero) live objects
    /// while more live objects remain past `next_cursor`.
    ///
    /// Take one [`read_snapshot`](Self::read_snapshot) for the whole walk and every
    /// chunk sees the same point in time. Compaction keeps what it sees for as
    /// long as the walk lasts; a walk that need not be consistent across chunks
    /// can take one per chunk instead.
    pub fn scan_chunk(
        &self,
        type_name: &str,
        snapshot: &ReadSnapshot,
        cursor: u64,
        max_distinct: usize,
    ) -> EngineResult<ObjectChunk> {
        self.scan_chunk_inner(type_name, snapshot, cursor, max_distinct, None)
    }

    /// [`scan_chunk`](Self::scan_chunk), decoding only `fields` from each
    /// object: the rest of every blob is skipped, never materialized. Same
    /// resume protocol.
    pub fn scan_chunk_projected(
        &self,
        type_name: &str,
        snapshot: &ReadSnapshot,
        cursor: u64,
        max_distinct: usize,
        fields: &[&str],
    ) -> EngineResult<ObjectChunk> {
        self.scan_chunk_inner(type_name, snapshot, cursor, max_distinct, Some(fields))
    }

    fn scan_chunk_inner(
        &self,
        type_name: &str,
        snapshot: &ReadSnapshot,
        cursor: u64,
        max_distinct: usize,
        projection: Option<&[&str]>,
    ) -> EngineResult<ObjectChunk> {
        let type_id = self.resolve_type_id(type_name)?;
        let prefix = KeyBuilder::object_prefix(type_id);

        // `cursor == 0` starts at the prefix; otherwise seek strictly after the
        // last visited object id. A cursor at u64::MAX has no successor key, so
        // the range is already exhausted (matches the migration driver).
        let start = if cursor == 0 {
            prefix.clone()
        } else {
            match cursor.checked_add(1) {
                Some(next) => KeyBuilder::object(type_id, next),
                None => {
                    return Ok(ObjectChunk {
                        objects: Vec::new(),
                        next_cursor: None,
                        more: false,
                    });
                }
            }
        };

        let chunk = self.storage.scan_chunk_raw(snapshot, &prefix, &start, max_distinct)?;

        // Object key is o:<type_id>:<object_id>; the object id is the trailing
        // 8 bytes. high_water lives in the same keyspace, so its tail decodes
        // to the highest id visited (live or tombstoned).
        let next_cursor = chunk
            .high_water
            .as_ref()
            .map(|hw| u64::from_be_bytes(hw[hw.len() - 8..].try_into().unwrap()));

        let mut objects = Vec::with_capacity(chunk.live.len());
        for (key, data) in &chunk.live {
            if key.len() < 8 {
                continue;
            }
            let object_id = u64::from_be_bytes(key[key.len() - 8..].try_into().unwrap());
            let mut fields = match projection {
                Some(wanted) => deserialize_fields_projected(data, wanted),
                None => deserialize_fields(data),
            };
            self.strip_tombstoned_fields(type_name, &mut fields);
            objects.push(Object {
                type_name: type_name.into(),
                id: object_id,
                fields,
                raw_fields: None,
            });
        }

        Ok(ObjectChunk {
            objects,
            next_cursor,
            more: chunk.more,
        })
    }

    /// A snapshot of the current committed state. Pass it to the `*_at` read
    /// methods so a sequence of reads observes ONE point-in-time view — e.g.
    /// the query planner takes one per filter and threads it through every
    /// scan in a multi-index intersection / union.
    ///
    /// It keeps every version it can see from being compacted away until it is
    /// dropped, so drop it as soon as the reads that need it are done.
    pub fn read_snapshot(&self) -> ReadSnapshot {
        self.storage.read_snapshot()
    }

    /// Scan for keys with a given prefix within a transaction (used by
    /// write paths that need to see uncommitted state).
    pub(super) fn scan_prefix(
        &self,
        txn: &rhypedb_storage::mvcc::Transaction,
        prefix: &[u8],
    ) -> EngineResult<Vec<(u64, FieldMap)>> {
        let entries = self.storage.scan_prefix(txn, prefix)?;
        Ok(Self::decode_edge_entries(entries))
    }

    /// Like `scan_prefix` but returns the raw entry value bytes instead of
    /// a decoded `FieldMap`. Used by cascade delete: each rev_edge value
    /// carries the source object's covering blob, and the cascade only
    /// needs to pull a few `u64` fields out of it via the byte-level
    /// `find_u64_field_in_raw` helper — way cheaper than running
    /// `deserialize_fields` on every blob just to read two u64s.
    pub(super) fn scan_prefix_raw(
        &self,
        txn: &rhypedb_storage::mvcc::Transaction,
        prefix: &[u8],
    ) -> EngineResult<Vec<(u64, Bytes)>> {
        let entries = self.storage.scan_prefix(txn, prefix)?;
        let mut out = Vec::with_capacity(entries.len());
        for (key, value) in entries {
            if key.len() < 8 {
                continue;
            }
            let id_bytes: [u8; 8] = key[key.len() - 8..].try_into().unwrap();
            out.push((u64::from_be_bytes(id_bytes), value));
        }
        Ok(out)
    }

    /// Scan for keys with a given prefix at a snapshot version (used by the
    /// read-only fast path).
    pub(super) fn scan_prefix_at(&self, snapshot: &ReadSnapshot, prefix: &[u8]) -> EngineResult<Vec<(u64, FieldMap)>> {
        let entries = self.storage.scan_prefix_at(snapshot, prefix)?;
        Ok(Self::decode_edge_entries(entries))
    }
}
