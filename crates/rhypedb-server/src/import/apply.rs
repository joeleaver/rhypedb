//! The streaming import pass: object, edge and vector lines re-inserted
//! through the write path.

use std::io::BufRead;
use std::path::Path;

use bytes::Bytes;
use rhypedb_engine::database::Database;
use rhypedb_engine::logical;
use rhypedb_engine::object::FieldMap;
use rhypedb_engine::vectorizer::Vectorizer;
use serde_json::Value as Json;

use super::{IMPORT_CHUNK, ImportOptions, ImportReport, VectorImportMode};

fn flush_objects(
    db: &Database,
    ty: &Option<String>,
    buf: &mut Vec<(u64, FieldMap)>,
    reject_existing: bool,
) -> Result<(), String> {
    if let Some(t) = ty
        && !buf.is_empty()
    {
        db.restore_objects(t, std::mem::take(buf), reject_existing)
            .map_err(|e| format!("restore objects of {t}: {e}"))?;
    }
    Ok(())
}

/// Decode a big-endian f32 vector payload (as stored in `v:` keys / shipped in a
/// dump) into a `Vec<f32>`.
fn bytes_to_f32_be(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>().0.iter().map(|c| f32::from_be_bytes(*c)).collect()
}

fn flush_vectors(
    db: &Database,
    key: &Option<(String, String)>,
    buf: &mut Vec<(u64, Bytes)>,
    vectorizer: Option<&Vectorizer>,
) -> Result<(), String> {
    if let Some((t, f)) = key
        && !buf.is_empty()
    {
        let rows = std::mem::take(buf);
        match vectorizer {
            // Online: write through the live vectorizer so the vectors land in
            // the in-memory HNSW index and are immediately searchable.
            // `restore_vectors` writes only the LSM `v:` keys, which the live
            // index would not see until the next restart rebuilds it.
            Some(vz) => {
                let f32_rows: Vec<(u64, Vec<f32>)> =
                    rows.iter().map(|(id, b)| (*id, bytes_to_f32_be(b))).collect();
                vz.ingest_vectors(t, f, &f32_rows)
                    .map_err(|e| format!("ingest vectors of {t}.{f}: {e}"))?;
            }
            // Offline: the HNSW index rebuilds from the `v:` keys on next open.
            None => {
                db.restore_vectors(t, f, &rows)
                    .map_err(|e| format!("restore vectors of {t}.{f}: {e}"))?;
            }
        }
    }
    Ok(())
}

pub(super) fn import_pass(
    path: &Path,
    db: &Database,
    opts: &ImportOptions,
    reject_existing: bool,
    vectorizer: Option<&Vectorizer>,
) -> Result<ImportReport, String> {
    let file =
        std::fs::File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let lines = std::io::BufReader::new(file).lines();
    let mut report = ImportReport::default();

    let mut obj_type: Option<String> = None;
    let mut obj_buf: Vec<(u64, FieldMap)> = Vec::new();
    let mut vec_key: Option<(String, String)> = None;
    let mut vec_buf: Vec<(u64, Bytes)> = Vec::new();

    for line in lines {
        let line = line.map_err(|e| format!("read error: {e}"))?;
        if line.trim().is_empty() {
            continue;
        }
        let v: Json = serde_json::from_str(&line).map_err(|e| format!("invalid JSON line: {e}"))?;
        match v.get("kind").and_then(Json::as_str) {
            // Header + schema were consumed up front (validate + open).
            Some("header") | Some("schema") => {}

            Some("object") => {
                let t = str_field(&v, "type")?;
                if obj_type.as_deref() != Some(t) {
                    // Type changed → flush the previous type's buffer.
                    flush_objects(db, &obj_type, &mut obj_buf, reject_existing)?;
                    obj_type = Some(t.to_owned());
                }
                let id = u64_field(&v, "id")?;
                let fields = logical::fields_from_json(field_obj(&v, "fields")?)
                    .map_err(|e| format!("object {t}:{id} fields: {e}"))?;
                obj_buf.push((id, fields));
                if obj_buf.len() >= IMPORT_CHUNK {
                    flush_objects(db, &obj_type, &mut obj_buf, reject_existing)?;
                }
                report.objects += 1;
            }

            Some("edge") => {
                // All objects precede all edges, so every endpoint now exists.
                flush_objects(db, &obj_type, &mut obj_buf, reject_existing)?;
                obj_type = None;
                let src_type = str_field(&v, "type")?;
                let src = u64_field(&v, "src")?;
                let field = str_field(&v, "field")?;
                let dst = u64_field(&v, "dst")?;
                let edge_fields = logical::fields_from_json(field_obj(&v, "edge_fields")?)
                    .map_err(|e| format!("edge {src_type}:{src}.{field}->{dst}: {e}"))?;
                let edge_fields = if edge_fields.is_empty() {
                    None
                } else {
                    Some(edge_fields)
                };
                db.link(src_type, src, field, dst, edge_fields)
                    .map_err(|e| format!("link {src_type}:{src}.{field}->{dst}: {e}"))?;
                report.edges += 1;
            }

            Some("vector") => {
                flush_objects(db, &obj_type, &mut obj_buf, reject_existing)?;
                obj_type = None;
                if opts.vectors == VectorImportMode::None {
                    continue;
                }
                let t = str_field(&v, "type")?;
                let field = str_field(&v, "field")?;
                let key = (t.to_owned(), field.to_owned());
                if vec_key.as_ref() != Some(&key) {
                    flush_vectors(db, &vec_key, &mut vec_buf, vectorizer)?;
                    vec_key = Some(key);
                }
                let id = u64_field(&v, "id")?;
                let raw = logical::decode_bytes(
                    v.get("f32").and_then(Json::as_str).ok_or("vector missing `f32`")?,
                )
                .map_err(|e| format!("vector {t}:{id}.{field}: {e}"))?;
                vec_buf.push((id, Bytes::from(raw)));
                if vec_buf.len() >= IMPORT_CHUNK {
                    flush_vectors(db, &vec_key, &mut vec_buf, vectorizer)?;
                }
                report.vectors += 1;
            }

            Some("trailer") => {
                flush_objects(db, &obj_type, &mut obj_buf, reject_existing)?;
                obj_type = None;
                flush_vectors(db, &vec_key, &mut vec_buf, vectorizer)?;
                vec_key = None;
                if let Some(c) = v.get("counts").and_then(Json::as_object) {
                    report.types = c.len();
                }
            }

            other => return Err(format!("unknown line kind: {other:?}")),
        }
    }

    // The trailer was validated to be present + last, so the buffers above are
    // already flushed; this is a belt-and-suspenders final flush.
    flush_objects(db, &obj_type, &mut obj_buf, reject_existing)?;
    flush_vectors(db, &vec_key, &mut vec_buf, vectorizer)?;
    Ok(report)
}

pub(super) fn str_field<'a>(v: &'a Json, name: &str) -> Result<&'a str, String> {
    v.get(name)
        .and_then(Json::as_str)
        .ok_or_else(|| format!("line missing string field `{name}`"))
}

pub(super) fn u64_field(v: &Json, name: &str) -> Result<u64, String> {
    let s = str_field(v, name)?;
    s.parse::<u64>()
        .map_err(|e| format!("invalid `{name}` {s:?}: {e}"))
}

fn field_obj<'a>(v: &'a Json, name: &str) -> Result<&'a Json, String> {
    let f = v.get(name).ok_or_else(|| format!("line missing `{name}`"))?;
    if !f.is_object() {
        return Err(format!("`{name}` must be a JSON object"));
    }
    Ok(f)
}
