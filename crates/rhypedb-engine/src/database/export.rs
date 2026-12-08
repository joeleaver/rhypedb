//! Backups and logical export: `backup_to` with its [`BackupManifest`], and the
//! streamed NDJSON `logical_export_stream`.

use std::collections::HashMap;
use std::sync::atomic::Ordering;

use bytes::Bytes;
use rhypedb_schema::FieldType;
use rhypedb_storage::key::KeyBuilder;

use crate::error::{EngineError, EngineResult};
use crate::object::FieldMap;

use super::DatabaseCore;

/// Objects (and vector entries) materialized per chunk during a logical
/// export. Bounds peak memory regardless of how large a type is.
const LOGICAL_EXPORT_CHUNK_SIZE: usize = 1024;

/// Serialize one NDJSON line (a `serde_json::Value`) and write it followed by a
/// newline. `Value` serialization is infallible here — every map key is a
/// string and every numeric field is encoded as a string or a plain integer
/// (no NaN floats) — so only the write itself can fail.
fn write_export_line(writer: &mut dyn std::io::Write, val: &serde_json::Value) -> EngineResult<()> {
    let mut buf = serde_json::to_vec(val).expect("export line Value serialization is infallible");
    buf.push(b'\n');
    writer.write_all(&buf).map_err(export_io_err)
}

/// The byte string immediately after `k` in unsigned-byte order — `k` with a
/// trailing `0x00`. Advances a raw chunked scan strictly past an inclusive
/// high-water key whose tail is not a decodable object id (e.g. the `v:` vector
/// keyspace, where the trailing 8 bytes are the field id).
fn successor_key(k: &[u8]) -> Bytes {
    let mut buf = bytes::BytesMut::with_capacity(k.len() + 1);
    buf.extend_from_slice(k);
    buf.extend_from_slice(&[0u8]);
    buf.freeze()
}

fn export_io_err(e: std::io::Error) -> EngineError {
    EngineError::Storage(rhypedb_storage::Error::Io(e))
}

/// Operator-facing snapshot of a persisted migration plan
/// ([`Database::list_migrations`]). Kind bytes and forward-compat TLVs are
/// deliberately not exposed.
/// What [`Database::backup_to`] captured. Plain data (the engine stays
/// serde-free); the caller serializes this into the on-disk `MANIFEST.json`.
#[derive(Debug, Clone)]
pub struct BackupManifest {
    /// SST file names hard-linked/copied into `<dst>/sst/`.
    pub sst_names: Vec<String>,
    /// Highest committed version across the captured SSTs.
    pub max_version: u64,
    /// Byte size of the captured (post-flush, header-only) `wal.log`.
    pub wal_bytes: u64,
    /// `hnsw_*.bin` vector-index snapshots copied alongside (may be empty).
    pub hnsw_files: Vec<String>,
    /// `(plan_id, converter_name)` of migrations in flight at backup time.
    pub in_flight_migrations: Vec<(u64, String)>,
    /// Wall-clock backup time (ms since epoch); 0 if the clock is unavailable.
    pub created_at_ms: u64,
}

impl DatabaseCore {
    /// Take a consistent physical backup of this database into `dst` (a fresh,
    /// empty directory): the LSM SSTs + WAL (via [`LsmTree::snapshot_to`], which
    /// flushes first and holds the right locks) plus a copy of every
    /// `hnsw_*.bin` vector-index snapshot. The result is openable via
    /// `Database::open(<the schema this DB was opened with>, dst)`.
    ///
    /// Two things are deliberately the CALLER's job: (1) freshening the HNSW
    /// snapshots — the server owns the vectorizer and calls `save_snapshots()`
    /// first; here the `.bin` files are copied as-is and a missing/stale one is
    /// rebuilt from the LSM on open. (2) Writing the on-disk `MANIFEST.json` —
    /// the engine stays serde-free, so the caller serializes the returned
    /// [`BackupManifest`] and writes it LAST, its presence marking the backup
    /// complete.
    pub fn backup_to(&self, dst: &std::path::Path) -> EngineResult<BackupManifest> {
        // SSTs + WAL — the consistent, load-bearing part.
        let sst = self.storage.snapshot_to(dst)?;

        // Copy each hnsw_*.bin (skip the *.bin.tmp the writer renames from).
        let data_dir = self.storage.data_dir();
        let mut hnsw_files = Vec::new();
        for entry in std::fs::read_dir(data_dir).map_err(rhypedb_storage::Error::Io)? {
            let entry = entry.map_err(rhypedb_storage::Error::Io)?;
            let fname = entry.file_name();
            let name = fname.to_string_lossy();
            if name.starts_with("hnsw_") && name.ends_with(".bin") {
                std::fs::copy(entry.path(), dst.join(&*name))
                    .map_err(rhypedb_storage::Error::Io)?;
                hnsw_files.push(name.into_owned());
            }
        }

        // In-flight (non-terminal) migrations + their converter names — so an
        // operator restoring a mid-migration backup knows it will auto-resume
        // and which converters must be registered first.
        let in_flight_migrations = self
            .list_migrations()?
            .into_iter()
            .filter(|m| !m.status.is_terminal())
            .map(|m| (m.plan_id, m.converter_name))
            .collect();

        let created_at_ms = crate::time::SystemTime::now()
            .duration_since(crate::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);

        Ok(BackupManifest {
            sst_names: sst.sst_names,
            max_version: sst.max_version,
            wal_bytes: sst.wal_bytes,
            hnsw_files,
            in_flight_migrations,
            created_at_ms,
        })
    }

    /// Stream a portable, version-independent **logical** dump of this database
    /// to `writer` as NDJSON. Unlike [`backup_to`](Self::backup_to) (which
    /// hard-links the on-disk SSTs/WAL and is tied to the storage format), this
    /// reads data out through the object layer into a self-describing stream
    /// that survives format/version changes and can be inspected by hand.
    ///
    /// Line order is fixed and dependency-safe so a single forward pass can
    /// import it: `header` → `schema` → every type's `object` lines → every
    /// type's forward `edge` lines → every type's raw `vector` lines →
    /// `trailer`. The trailer (with per-type counts and `complete:true`) is
    /// written LAST and is the completeness sentinel — NDJSON has no
    /// end-of-archive marker, so a truncated download is detected by its
    /// absence.
    ///
    /// The whole dump is read at ONE pinned MVCC snapshot. It is refused while
    /// a field-type migration is in flight (stored values diverge from the
    /// declared schema mid-migration). Memory is bounded: objects, edges, and
    /// vectors all stream in chunks; nothing materializes a whole type.
    ///
    /// The embedded schema is the LIVE [`schema`](Self::schema) rendered to SDL
    /// — never the operator's on-disk file, which goes stale after a completed
    /// rename/change-type migration.
    pub fn logical_export_stream(
        &self,
        writer: &mut dyn std::io::Write,
        opts: &crate::logical::LogicalExportOptions,
    ) -> EngineResult<crate::logical::LogicalExportSummary> {
        // Refuse mid field-type migration: stored values diverge from the
        // declared schema until cutover completes, so the dump would be
        // internally inconsistent. The server maps this to HTTP 409.
        let migrating = self.migrating_field_count.load(Ordering::SeqCst);
        if migrating > 0 {
            return Err(EngineError::ExportWhileMigrating {
                migrating_fields: migrating,
            });
        }

        // Resolve + validate the type set, in a deterministic sorted order.
        let mut type_names: Vec<String> = match &opts.types {
            Some(list) if !list.is_empty() => {
                for t in list {
                    if self.schema.get_type(t).is_none() {
                        return Err(EngineError::TypeNotFound(t.clone()));
                    }
                }
                list.clone()
            }
            _ => self.schema.type_names().map(|s| s.to_owned()).collect(),
        };
        type_names.sort();
        type_names.dedup();

        // Pin a REGISTERED read snapshot for the whole dump. begin_txn() inserts
        // it into the MVCC active set, so a concurrent flush+compaction cannot GC
        // versions visible at this snapshot out from under the long-running,
        // multi-pass export and silently drop objects from a dump still marked
        // complete:true. read_snapshot() only reads current_version() and is NOT
        // registered, so it would not hold compaction back. Transaction's Drop
        // does NOT unregister — abort() must run on every path, so the fallible
        // body lives in export_sections and we abort unconditionally after it.
        let mut txn = self.storage.begin_txn();
        let snapshot = txn.snapshot();
        let result = self.export_sections(writer, opts, &type_names, snapshot);
        self.storage.abort(&mut txn);
        result
    }

    /// Write the header → schema → objects → edges → vectors → trailer sections
    /// of a logical export at the caller-pinned `snapshot`. Split out from
    /// [`logical_export_stream`](Self::logical_export_stream) so its snapshot
    /// transaction is reliably aborted on every return path — including the `?`
    /// early-returns when the writer (a disconnected client, a full disk) fails.
    fn export_sections(
        &self,
        writer: &mut dyn std::io::Write,
        opts: &crate::logical::LogicalExportOptions,
        type_names: &[String],
        snapshot: u64,
    ) -> EngineResult<crate::logical::LogicalExportSummary> {
        use crate::logical::{self, TypeCounts, VectorMode};

        let included: std::collections::HashSet<&str> =
            type_names.iter().map(String::as_str).collect();
        let chunk_size = LOGICAL_EXPORT_CHUNK_SIZE;

        let created_at_ms = crate::time::SystemTime::now()
            .duration_since(crate::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        let vectors_tag = match opts.vectors {
            VectorMode::Raw => "raw",
            VectorMode::None => "none",
            VectorMode::Reembed => "reembed",
        };

        // (1) HEADER.
        write_export_line(
            writer,
            &serde_json::json!({
                "kind": "header",
                "format": logical::FORMAT_TAG,
                "created_at_ms": created_at_ms,
                "export_version": snapshot,
                "vectors": vectors_tag,
                "types": type_names,
                // Every object id this store handed out is below it, deleted
                // objects' included; import reserves ids up to it so none is
                // handed out again (GH #115).
                "next_object_id": self.next_object_id(),
            }),
        )?;

        // (2) SCHEMA — the LIVE schema rendered to SDL.
        write_export_line(
            writer,
            &serde_json::json!({
                "kind": "schema",
                "sdl": rhypedb_schema::emit_schema(&self.schema),
            }),
        )?;

        let mut counts: std::collections::BTreeMap<String, TypeCounts> =
            std::collections::BTreeMap::new();
        for t in type_names {
            counts.insert(t.clone(), TypeCounts::default());
        }

        // (3) OBJECT lines — every type, ascending object id, scalars only.
        for type_name in type_names {
            let mut cursor = 0u64;
            loop {
                let chunk = self.scan_chunk(type_name, snapshot, cursor, chunk_size)?;
                for obj in &chunk.objects {
                    write_export_line(
                        writer,
                        &serde_json::json!({
                            "kind": "object",
                            "type": type_name,
                            "id": obj.id.to_string(),
                            "fields": logical::fields_to_json(&obj.fields),
                        }),
                    )?;
                    counts.get_mut(type_name).unwrap().objects += 1;
                }
                match chunk.next_cursor {
                    Some(next) if chunk.more => cursor = next,
                    _ => break,
                }
            }
        }

        // (4) EDGE lines — forward (non-@inverse) relations only, after ALL
        // objects so both endpoints exist on a single-pass import. @inverse
        // fields are the reverse view of another type's forward edge and would
        // duplicate them. Read at the pinned snapshot (not get_links, which
        // takes its own).
        for type_name in type_names {
            let type_def = self.schema.get_type(type_name).unwrap();
            // (field name, rel_id, target-type-included?) for each forward rel.
            let forward: Vec<(&str, u64, bool)> = type_def
                .fields
                .iter()
                .filter(|f| {
                    matches!(f.field_type, FieldType::Relation(_)) && f.inverse().is_none()
                })
                .filter_map(|f| {
                    let rel_id = *self.rel_ids.get(&format!("{type_name}.{}", f.name))?;
                    let FieldType::Relation(rel) = &f.field_type else {
                        return None;
                    };
                    Some((f.name.as_str(), rel_id, included.contains(rel.target_type.as_str())))
                })
                .collect();
            if forward.is_empty() {
                continue;
            }

            let mut cursor = 0u64;
            loop {
                let chunk = self.scan_chunk(type_name, snapshot, cursor, chunk_size)?;
                for obj in &chunk.objects {
                    for (field_name, rel_id, target_included) in &forward {
                        let prefix = KeyBuilder::edge_prefix(obj.id, *rel_id);
                        let links = self.scan_prefix_at(snapshot, &prefix)?;
                        if links.is_empty() {
                            continue;
                        }
                        if !target_included {
                            counts.get_mut(type_name).unwrap().dangling_edges_skipped +=
                                links.len() as u64;
                            continue;
                        }
                        for (dst, edge_fields) in links {
                            write_export_line(
                                writer,
                                &serde_json::json!({
                                    "kind": "edge",
                                    "type": type_name,
                                    "src": obj.id.to_string(),
                                    "field": field_name,
                                    "dst": dst.to_string(),
                                    "edge_fields": logical::fields_to_json(&edge_fields),
                                }),
                            )?;
                            counts.get_mut(type_name).unwrap().edges += 1;
                        }
                    }
                }
                match chunk.next_cursor {
                    Some(next) if chunk.more => cursor = next,
                    _ => break,
                }
            }
        }

        // (5) VECTOR lines (Raw or Reembed) — streamed over the v:<type_id>:
        // keyspace. The stored value is already big-endian f32, shipped
        // verbatim as base64; import decodes it and rebuilds the HNSW graph.
        // In Reembed mode the @vectorize fields are omitted (regenerated from
        // source text on import); BYO vector fields still ship raw.
        if opts.vectors != VectorMode::None {
            for type_name in type_names {
                let type_def = self.schema.get_type(type_name).unwrap();
                // field_id -> field name for this type's LIVE vector fields;
                // leftover vectors of a retired field are skipped (no field to
                // import them into).
                let mut vec_field_names: HashMap<u64, &str> = HashMap::new();
                for f in type_def.vector_fields() {
                    // Reembed: skip @vectorize fields (regenerated on import);
                    // a BYO field has no source text and must still ship raw.
                    if opts.vectors == VectorMode::Reembed && f.vectorize().is_some() {
                        continue;
                    }
                    if let Some(fid) = self.field_ids.get(&format!("{type_name}.{}", f.name)) {
                        vec_field_names.insert(*fid, f.name.as_str());
                    }
                }
                if vec_field_names.is_empty() {
                    continue;
                }

                let type_id = self.resolve_type_id(type_name)?;
                let v_prefix = KeyBuilder::vector_prefix(type_id);
                let mut start = v_prefix.clone();
                loop {
                    let chunk =
                        self.storage
                            .scan_chunk_raw(snapshot, &v_prefix, &start, chunk_size)?;
                    for (key, value) in &chunk.live {
                        // v:<type_id>:<object_id>:<field_id> — field_id is the
                        // trailing 8 bytes; object_id the 8 before its separator.
                        if key.len() < 17 {
                            continue;
                        }
                        let field_id =
                            u64::from_be_bytes(key[key.len() - 8..].try_into().unwrap());
                        let Some(field_name) = vec_field_names.get(&field_id) else {
                            continue;
                        };
                        let object_id = u64::from_be_bytes(
                            key[key.len() - 17..key.len() - 9].try_into().unwrap(),
                        );
                        write_export_line(
                            writer,
                            &serde_json::json!({
                                "kind": "vector",
                                "type": type_name,
                                "id": object_id.to_string(),
                                "field": field_name,
                                "dims": value.len() / 4,
                                "f32": logical::encode_bytes(value),
                            }),
                        )?;
                        counts.get_mut(type_name).unwrap().vectors += 1;
                    }
                    match &chunk.high_water {
                        Some(hw) if chunk.more => start = successor_key(hw),
                        _ => break,
                    }
                }
            }
        }

        // (6) TRAILER — last line, the completeness sentinel.
        let mut counts_obj = serde_json::Map::new();
        for (t, c) in &counts {
            counts_obj.insert(
                t.clone(),
                serde_json::json!({
                    "objects": c.objects,
                    "edges": c.edges,
                    "vectors": c.vectors,
                    "dangling_edges_skipped": c.dangling_edges_skipped,
                }),
            );
        }
        write_export_line(
            writer,
            &serde_json::json!({
                "kind": "trailer",
                "complete": true,
                "counts": serde_json::Value::Object(counts_obj),
            }),
        )?;
        writer.flush().map_err(export_io_err)?;

        Ok(crate::logical::LogicalExportSummary { counts })
    }
}

pub(super) fn fields_to_json(fields: &FieldMap) -> HashMap<String, serde_json::Value> {
    fields
        .iter()
        .map(|(k, v)| (k.clone(), crate::object::value_to_query_json(v)))
        .collect()
}
