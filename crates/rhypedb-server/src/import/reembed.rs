//! Reembed mode: re-derive `@vectorize` vectors from source text (offline),
//! or enqueue them for the live embedding worker (online).

use std::collections::BTreeMap;
use std::io::BufRead;
use std::path::Path;

#[cfg(feature = "fastembed")]
use bytes::Bytes;
use rhypedb_engine::database::Database;
use rhypedb_engine::vectorizer::Vectorizer;
use serde_json::Value as Json;

#[cfg(feature = "fastembed")]
use super::IMPORT_CHUNK;
use super::ImportReport;
use super::apply::{str_field, u64_field};

/// Reembed mode: re-derive every `@vectorize` field's vectors by embedding its
/// source text, then store them. Runs after objects are restored but before the
/// staging dir is flushed + swapped, so a model that can't be loaded fails the
/// whole import with the target dir untouched. Objects whose source field is
/// absent or non-string are skipped (no text → no vector), mirroring the live
/// `@vectorize` path.
#[cfg(feature = "fastembed")]
pub(super) fn reembed_pass(db: &Database, report: &mut ImportReport) -> Result<(), String> {
    use rhypedb_embed::{Embedder, FastEmbedder};
    use rhypedb_engine::object::Value;
    use rhypedb_schema::types::FieldType;
    use std::collections::HashMap;

    // (type, vector_field, source_field, model, dims) for every @vectorize field.
    let mut targets: Vec<(String, String, String, String, usize)> = Vec::new();
    for type_def in db.schema().types.values() {
        for f in type_def.vector_fields() {
            let Some(vz) = f.vectorize() else { continue };
            let FieldType::Vector(vt) = &f.field_type else {
                continue;
            };
            targets.push((
                type_def.name.clone(),
                f.name.clone(),
                vz.source_field.clone(),
                vz.model.clone(),
                vt.dimensions as usize,
            ));
        }
    }
    if targets.is_empty() {
        return Ok(());
    }

    // One embedder per distinct model; loaded lazily and FAILS the import
    // cleanly if a model is unavailable.
    let mut embedders: HashMap<String, FastEmbedder> = HashMap::new();

    for (type_name, vfield, source, model, dims) in &targets {
        if !embedders.contains_key(model) {
            let e = FastEmbedder::new(model).map_err(|e| {
                format!("reembed: model '{model}' for {type_name}.{vfield} is unavailable: {e}")
            })?;
            if e.dimensions() != *dims {
                return Err(format!(
                    "reembed: model '{model}' emits {}-dim vectors but \
                     {type_name}.{vfield} is Vector<{dims}>",
                    e.dimensions()
                ));
            }
            embedders.insert(model.clone(), e);
        }
        let embedder = embedders.get_mut(model).expect("just inserted");

        let mut cursor = 0u64;
        loop {
            // A snapshot per chunk, not held while the chunk is embedded:
            // nothing but this pass writes to the database.
            let chunk = db
                .scan_chunk(type_name, &db.read_snapshot(), cursor, IMPORT_CHUNK)
                .map_err(|e| format!("reembed: scan {type_name}: {e}"))?;
            let mut ids: Vec<u64> = Vec::with_capacity(chunk.objects.len());
            let mut texts: Vec<&str> = Vec::with_capacity(chunk.objects.len());
            for obj in &chunk.objects {
                if let Some(Value::String(s)) = obj.fields.get(source) {
                    ids.push(obj.id);
                    texts.push(s.as_str());
                }
            }
            if !ids.is_empty() {
                let vecs = embedder
                    .embed(&texts)
                    .map_err(|e| format!("reembed: embed {type_name}.{vfield}: {e}"))?;
                let rows: Vec<(u64, Bytes)> = ids
                    .iter()
                    .zip(vecs.iter())
                    .map(|(id, v)| {
                        let mut b = bytes::BytesMut::with_capacity(v.len() * 4);
                        for x in v {
                            b.extend_from_slice(&x.to_be_bytes());
                        }
                        (*id, b.freeze())
                    })
                    .collect();
                let n = rows.len() as u64;
                db.restore_vectors(type_name, vfield, &rows)
                    .map_err(|e| format!("reembed: store {type_name}.{vfield}: {e}"))?;
                report.vectors += n;
            }
            match chunk.next_cursor {
                Some(next) if chunk.more => cursor = next,
                _ => break,
            }
        }
    }
    Ok(())
}

/// Reembed mode, built WITHOUT the `fastembed` feature: there is no built-in
/// embedder to re-derive vectors with. A dump that carries no `@vectorize` field
/// has nothing to reembed, so the import still succeeds (a no-op here); a dump
/// that DOES have `@vectorize` fields cannot be reembedded, so the import fails
/// cleanly before the staging dir is swapped — mirroring the unavailable-model
/// failure of the real path, target dir untouched.
#[cfg(not(feature = "fastembed"))]
pub(super) fn reembed_pass(db: &Database, _report: &mut ImportReport) -> Result<(), String> {
    let has_vectorize = db
        .schema()
        .types
        .values()
        .any(|t| t.vector_fields().any(|f| f.vectorize().is_some()));
    if has_vectorize {
        return Err("reembed import needs the built-in embedder, but this server \
                    was built without the `fastembed` feature (no ONNX). Rebuild \
                    with a fastembed/onnx-* feature, or import a `raw` dump that \
                    carries its vectors."
            .into());
    }
    Ok(())
}

/// Enqueue an embedding job per imported `@vectorize` object so the live
/// vectorizer worker re-derives the vectors from source text. Runs AFTER the
/// objects are committed (so the worker always finds them). Returns the number
/// of jobs enqueued.
pub(super) fn enqueue_reembed(
    src: &Path,
    db: &Database,
    vectorizer: Option<&Vectorizer>,
) -> Result<u64, String> {
    use rhypedb_engine::vectorizer::VectorizeJob;
    // Live @vectorize defs: type -> [(source_field, vector_field, model)].
    let mut defs: BTreeMap<String, Vec<(String, String, String)>> = BTreeMap::new();
    for type_def in db.schema().types.values() {
        for f in type_def.vector_fields() {
            if let Some(vzdef) = f.vectorize() {
                defs.entry(type_def.name.clone()).or_default().push((
                    vzdef.source_field.clone(),
                    f.name.clone(),
                    vzdef.model.clone(),
                ));
            }
        }
    }
    // No @vectorize fields → reembed is a no-op (the dump's BYO vectors, if any,
    // were already restored). Only @vectorize fields need the worker.
    if defs.is_empty() {
        return Ok(0);
    }
    let vz = vectorizer.ok_or(
        "reembed import needs the live embedding worker, but this server started \
         without a vectorizer",
    )?;
    // Re-read the object lines and enqueue a job per (object, @vectorize field).
    let file = std::fs::File::open(src).map_err(|e| format!("open {}: {e}", src.display()))?;
    let mut count = 0u64;
    for line in std::io::BufReader::new(file).lines() {
        let line = line.map_err(|e| format!("read error: {e}"))?;
        if line.trim().is_empty() {
            continue;
        }
        let v: Json =
            serde_json::from_str(&line).map_err(|e| format!("invalid JSON line: {e}"))?;
        if v.get("kind").and_then(Json::as_str) != Some("object") {
            continue;
        }
        let t = str_field(&v, "type")?;
        let Some(fields) = defs.get(t) else { continue };
        let id = u64_field(&v, "id")?;
        for (source, vfield, model) in fields {
            vz.enqueue(VectorizeJob {
                type_name: t.to_string(),
                object_id: id,
                source_field: source.clone(),
                vector_field: vfield.clone(),
                model: model.clone(),
            })
            .map_err(|e| format!("enqueue reembed {t}:{id}.{vfield}: {e}"))?;
            count += 1;
        }
    }
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::import::tests::vec_bytes;
    use crate::import::{ImportOptions, VectorImportMode, run_import, run_online_import};
    use rhypedb_engine::logical::LogicalExportOptions;
    use rhypedb_engine::object::{FieldMap, Value};
    use rhypedb_schema::parser::parse_schema;

    #[test]
    fn reembed_export_omits_vectorize_keeps_byo() {
        use rhypedb_engine::logical::VectorMode;
        let dir = tempfile::tempdir().unwrap();
        let sdl = r#"
            type Doc {
                body: String
                auto: Vector<4> @vectorize(source: "body", model: "all-MiniLM-L6-v2")
                byo: Vector<4>
            }
        "#;
        let db = Database::open(parse_schema(sdl).unwrap(), dir.path()).unwrap();
        let mut f = FieldMap::new();
        f.insert("body".into(), Value::String("hello".into()));
        let id = db.create("Doc", f).unwrap().id;
        // Raw vectors into BOTH fields (no embedding needed for the test).
        db.restore_vectors("Doc", "auto", &[(id, vec_bytes(1.0))]).unwrap();
        db.restore_vectors("Doc", "byo", &[(id, vec_bytes(2.0))]).unwrap();

        // Reembed export: the @vectorize field is omitted (regenerated on
        // import), the BYO field still ships raw.
        let mut out = Vec::new();
        db.logical_export_stream(
            &mut out,
            &LogicalExportOptions { types: None, vectors: VectorMode::Reembed },
        )
        .unwrap();
        let s = String::from_utf8(out).unwrap();
        let vec_lines: Vec<&str> =
            s.lines().filter(|l| l.contains(r#""kind":"vector""#)).collect();
        assert_eq!(vec_lines.len(), 1, "only the BYO vector should be emitted");
        assert!(vec_lines[0].contains(r#""field":"byo""#), "got {}", vec_lines[0]);
        assert!(
            !s.contains(r#""field":"auto""#),
            "the @vectorize field must be omitted in reembed mode"
        );

        // Raw export (default) still includes BOTH fields.
        let mut raw = Vec::new();
        db.logical_export_stream(&mut raw, &LogicalExportOptions::default()).unwrap();
        let raw = String::from_utf8(raw).unwrap();
        assert_eq!(
            raw.lines().filter(|l| l.contains(r#""kind":"vector""#)).count(),
            2,
            "raw export includes both vector fields"
        );
    }

    #[cfg(feature = "fastembed")]
    #[test]
    fn reembed_import_refuses_unavailable_model() {
        // A @vectorize field whose model is unsupported fails a reembed import
        // cleanly (before the swap), leaving the target untouched. No network:
        // an unknown model name is rejected by the embedder immediately.
        use rhypedb_engine::logical::VectorMode;
        let dir = tempfile::tempdir().unwrap();
        let sdl = r#"
            type Doc {
                body: String
                auto: Vector<4> @vectorize(source: "body", model: "nope-not-a-real-model")
            }
        "#;
        let db = Database::open(parse_schema(sdl).unwrap(), dir.path()).unwrap();
        let mut f = FieldMap::new();
        f.insert("body".into(), Value::String("hello".into()));
        db.create("Doc", f).unwrap();
        let mut out = Vec::new();
        db.logical_export_stream(
            &mut out,
            &LogicalExportOptions { types: None, vectors: VectorMode::Reembed },
        )
        .unwrap();
        let file = dir.path().join("dump.ndjson");
        std::fs::write(&file, &out).unwrap();

        let target = tempfile::tempdir().unwrap();
        let r = run_import(
            &file,
            target.path(),
            &ImportOptions { force: false, vectors: VectorImportMode::Reembed },
        );
        let msg = r.expect_err("reembed must fail on an unavailable model");
        assert!(
            msg.contains("model") && msg.contains("unavailable"),
            "got: {msg}"
        );
        assert!(
            std::fs::read_dir(target.path()).unwrap().next().is_none(),
            "target must be untouched on a failed reembed import"
        );
    }

    // Built WITHOUT the fastembed feature: a reembed import of a dump that has
    // @vectorize fields fails cleanly (no built-in embedder), but a reembed
    // import of a vector-free dump still succeeds.
    #[cfg(not(feature = "fastembed"))]
    #[test]
    fn reembed_without_fastembed_refuses_vectorize_but_allows_plain() {
        use rhypedb_engine::logical::VectorMode;

        // (a) A @vectorize field → reembed import must fail before the swap.
        let dir = tempfile::tempdir().unwrap();
        let sdl = r#"
            type Doc {
                body: String
                auto: Vector<4> @vectorize(source: "body", model: "bge-small-en-v1.5")
            }
        "#;
        let db = Database::open(parse_schema(sdl).unwrap(), dir.path()).unwrap();
        let mut f = FieldMap::new();
        f.insert("body".into(), Value::String("hello".into()));
        db.create("Doc", f).unwrap();
        let mut out = Vec::new();
        db.logical_export_stream(
            &mut out,
            &LogicalExportOptions { types: None, vectors: VectorMode::Reembed },
        )
        .unwrap();
        let file = dir.path().join("dump.ndjson");
        std::fs::write(&file, &out).unwrap();
        let target = tempfile::tempdir().unwrap();
        let msg = run_import(
            &file,
            target.path(),
            &ImportOptions { force: false, vectors: VectorImportMode::Reembed },
        )
        .expect_err("reembed of @vectorize data must fail without fastembed");
        assert!(msg.contains("fastembed"), "got: {msg}");
        assert!(
            std::fs::read_dir(target.path()).unwrap().next().is_none(),
            "target must be untouched on a failed reembed import"
        );

        // (b) A vector-free dump → reembed import is a no-op and succeeds.
        let pdir = tempfile::tempdir().unwrap();
        let pdb = Database::open(
            parse_schema("type Note { body: String }").unwrap(),
            pdir.path(),
        )
        .unwrap();
        let mut pf = FieldMap::new();
        pf.insert("body".into(), Value::String("plain".into()));
        pdb.create("Note", pf).unwrap();
        let mut pout = Vec::new();
        pdb.logical_export_stream(
            &mut pout,
            &LogicalExportOptions { types: None, vectors: VectorMode::Reembed },
        )
        .unwrap();
        let pfile = pdir.path().join("plain.ndjson");
        std::fs::write(&pfile, &pout).unwrap();
        let ptarget = tempfile::tempdir().unwrap();
        run_import(
            &pfile,
            ptarget.path(),
            &ImportOptions { force: false, vectors: VectorImportMode::Reembed },
        )
        .expect("reembed of a vector-free dump must succeed without fastembed");
    }

    #[test]
    fn online_reembed_without_vectorizer_refuses() {
        // Reembed online needs the live embedding worker; with no vectorizer it
        // must refuse cleanly rather than silently leave @vectorize fields empty.
        use rhypedb_engine::logical::VectorMode;
        let sdl = r#"type Doc {
            body: String
            auto: Vector<4> @vectorize(source: "body", model: "all-MiniLM-L6-v2")
        }"#;
        let src_dir = tempfile::tempdir().unwrap();
        let src = Database::open(parse_schema(sdl).unwrap(), src_dir.path()).unwrap();
        let mut f = FieldMap::new();
        f.insert("body".into(), Value::String("hello".into()));
        src.create("Doc", f).unwrap();
        let mut buf = Vec::new();
        src.logical_export_stream(
            &mut buf,
            &LogicalExportOptions { types: None, vectors: VectorMode::Reembed },
        )
        .unwrap();
        let dump = src_dir.path().join("d.ndjson");
        std::fs::write(&dump, &buf).unwrap();

        let tgt_dir = tempfile::tempdir().unwrap();
        let target = Database::open(parse_schema(sdl).unwrap(), tgt_dir.path()).unwrap();
        let err = run_online_import(&dump, &target, VectorImportMode::Reembed, None)
            .expect_err("reembed online without a vectorizer must fail");
        assert!(err.contains("reembed") && err.contains("vectorizer"), "got: {err}");
    }
}
