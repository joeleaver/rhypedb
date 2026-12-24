//! Offline logical IMPORT — reconstruct a database from a `rhypedb-logical-export`
//! NDJSON dump (Overboard cmqikqug4), the counterpart of `Database::logical_export_stream`.
//!
//! Unlike export (an HTTP endpoint + thin CLI client), import is an ENGINE
//! operation: it opens the data dir directly and re-inserts every row through
//! the write path. So it ships as the offline `rhypedb-import` binary (the
//! server must be STOPPED), not the HTTP CLI — the CLI does not link the engine.
//!
//! All-or-nothing at the dir level: the whole import is built in a sibling
//! STAGING dir and atomically renamed into place only after it fully succeeds,
//! so a failure (a bad line, an I/O error, an unparseable schema) leaves the
//! target data dir completely untouched — never a wiped-and-partial dir.
//!
//! Flow:
//! 1. Validate the file (header format + trailer + per-type counts) AND parse
//!    the embedded schema — all non-destructive — and guard the target dir
//!    (refuse a non-empty one without `--force`). Nothing is touched yet.
//! 2. `Database::open` a fresh STAGING dir (a sibling of the target) and stream
//!    the dependency-safe sections into it: object lines → `restore_objects`
//!    (id-preserving, chunked per type); edge lines → `Database::link` (every
//!    endpoint exists by then — two-pass-by-stream-order handles cycles, no topo
//!    sort); vector lines → `restore_vectors` (verbatim raw f32, chunked per
//!    field; the HNSW graph rebuilds from those `v:` keys on the next start).
//!    Write `schema.rhype` so the operator can start the server.
//! 3. Atomically swap the staging dir into the target; the staging dir is
//!    removed on any earlier failure, leaving the target intact.

use std::path::Path;

use rhypedb_engine::database::Database;
use rhypedb_engine::vectorizer::Vectorizer;
use rhypedb_schema::parser::parse_schema;

mod apply;
mod reembed;
mod staging;
mod validate;

use apply::import_pass;
use reembed::{enqueue_reembed, reembed_pass};
use staging::{StagingGuard, guard_target, staging_path, swap_into_place};
use validate::{validate_file, verify_counts};

/// Objects / vectors re-inserted per engine call. Bounds peak memory.
const IMPORT_CHUNK: usize = 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VectorImportMode {
    /// Import the raw f32 vectors (default); the HNSW rebuilds on next open.
    Raw,
    /// Skip vector lines entirely.
    None,
    /// Re-derive every `@vectorize` field's vectors by embedding its source
    /// text — the counterpart of a `reembed` export, which omits them. BYO
    /// vector fields still come from the dump's raw lines. Loads the embedding
    /// model named in the schema and FAILS the whole import (before the swap)
    /// if that model is unavailable. Lossy + non-deterministic vs. the originals.
    Reembed,
}

pub struct ImportOptions {
    pub force: bool,
    pub vectors: VectorImportMode,
}

#[derive(Debug, Default)]
pub struct ImportReport {
    pub types: usize,
    pub objects: u64,
    pub edges: u64,
    pub vectors: u64,
    /// Online reembed only: how many `@vectorize` embedding jobs were enqueued
    /// for the live worker to process asynchronously (the offline reembed path
    /// embeds synchronously and counts those under `vectors` instead).
    pub reembed_enqueued: u64,
}

/// Run an offline logical import of `src` into `data_dir`.
pub fn run_import(
    src: &Path,
    data_dir: &Path,
    opts: &ImportOptions,
) -> Result<ImportReport, String> {
    // 1. Validate the file + parse the embedded schema (both NON-destructive),
    //    and guard the target — all BEFORE anything is touched, so a truncated
    //    dump or an unparseable schema refuses with the target dir intact.
    let validated = validate_file(src)?;
    let schema = parse_schema(&validated.sdl)
        .map_err(|e| format!("embedded schema is invalid: {e}"))?;
    guard_target(data_dir, opts.force)?;

    // 2. Build the ENTIRE import in a sibling staging dir (same filesystem, so
    //    the final rename is atomic). The staging dir is removed on ANY failure
    //    below, leaving the target untouched — the import is all-or-nothing.
    let staging = staging_path(data_dir)?;
    let mut guard = StagingGuard::new(staging.clone());
    std::fs::create_dir_all(&staging).map_err(|e| format!("create staging dir: {e}"))?;

    let report = {
        let db = Database::open(schema, &staging)
            .map_err(|e| format!("open staging dir: {e}"))?;
        reserve_source_ids(&db, &validated)?;
        // Offline: fresh staging dir, so ids never collide (reject_existing=false);
        // vectors restore to LSM only and the HNSW rebuilds on first open.
        let mut report = import_pass(src, &db, opts, false, None)?;
        // The validation above checked the file's INTERNAL counts; re-check what
        // we actually imported against the trailer to catch a file that changed
        // between the validate read and the import read (TOCTOU). verify_counts
        // checks vector totals only in Raw mode, so it runs BEFORE the reembed
        // pass adds regenerated vectors.
        verify_counts(&report, &validated, opts)?;
        // Reembed mode: regenerate every @vectorize field's vectors from source
        // text (the dump omitted them). Done before the swap so an unavailable
        // model fails the whole import with the target dir untouched.
        if opts.vectors == VectorImportMode::Reembed {
            reembed_pass(&db, &mut report)?;
        }
        // Materialize the memtable to SSTs before handing the dir over.
        db.storage()
            .flush()
            .map_err(|e| format!("flush staging dir: {e}"))?;
        report
        // `db` drops here, releasing the LSM on the staging dir.
    };

    // Make the dir self-contained + startable: the server needs a --schema file
    // (the dump embeds the schema instead).
    std::fs::write(staging.join("schema.rhype"), &validated.sdl)
        .map_err(|e| format!("write schema.rhype: {e}"))?;

    // 3. Atomically swap the staging dir into place. Only NOW is the target
    //    touched; on success the staging dir was moved, so disarm cleanup.
    swap_into_place(&staging, data_dir)?;
    guard.disarm();
    Ok(report)
}

/// Apply a logical export to a LIVE, already-open database — the online
/// counterpart of [`run_import`]. The live server holds the data dir open, so
/// there is NO staging + atomic swap: this writes directly, which makes it
/// **additive and non-atomic** (a mid-stream failure can leave partial data).
/// It is **insert-only and refuses id collisions**: the id-preserving, no-remap
/// format is built for restoring a whole database into a *fresh* dir, not for
/// merging into a populated one, and overwriting an existing id would leave its
/// prior unique/index/edge entries stale — so an imported id that already
/// exists fails the import (`RestoreObjectExists`). That still allows importing
/// into a populated DB with a disjoint id space; to replace existing data,
/// import into a fresh database. Objects apply against the LIVE schema (the
/// dump's schema line is ignored); a field the schema lacks surfaces as an
/// error. The caller MUST refuse a concurrent field-type migration first.
///
/// Vectors are written through the live `vectorizer` (when present) so they are
/// immediately searchable. In `Reembed` mode the dump omits `@vectorize`
/// vectors; this enqueues an embedding job per imported `@vectorize` object so
/// the live worker re-derives them from source text asynchronously.
pub fn run_online_import(
    src: &Path,
    db: &Database,
    vectors: VectorImportMode,
    vectorizer: Option<&Vectorizer>,
) -> Result<ImportReport, String> {
    let validated = validate_file(src)?;
    let opts = ImportOptions { force: false, vectors };
    // Before any data: the live server goes on creating objects while the import
    // runs, and after it fails half-way.
    reserve_source_ids(db, &validated)?;
    // Online: additive into the live DB — refuse an id that already exists, and
    // write vectors through the live index (when a vectorizer is present).
    let mut report = import_pass(src, db, &opts, true, vectorizer)?;
    verify_counts(&report, &validated, &opts)?;
    if vectors == VectorImportMode::Reembed {
        report.reembed_enqueued = enqueue_reembed(src, db, vectorizer)?;
    }
    Ok(report)
}

/// Carry the source's object-id high-water over: an id the source handed out
/// to an object it then deleted is in no object line, yet something outside
/// the dump may still hold it, so it must not name a new object here either.
fn reserve_source_ids(db: &Database, validated: &validate::Validated) -> Result<(), String> {
    match validated.next_object_id {
        Some(next) => db
            .reserve_object_ids(next)
            .map_err(|e| format!("reserve source object ids: {e}")),
        None => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bytes::Bytes;
    use rhypedb_engine::logical::LogicalExportOptions;
    use rhypedb_engine::object::{FieldMap, Value};

    fn export_to_string(db: &Database) -> String {
        let mut out = Vec::new();
        db.logical_export_stream(&mut out, &LogicalExportOptions::default())
            .unwrap();
        String::from_utf8(out).unwrap()
    }

    pub(super) fn vec_bytes(base: f32) -> Bytes {
        let mut b = bytes::BytesMut::new();
        for i in 0..4 {
            b.extend_from_slice(&(base + i as f32).to_be_bytes());
        }
        b.freeze()
    }

    #[test]
    fn import_round_trips_full_export() {
        // Source DB: scalars, a forward relation with edge fields, an @inverse
        // back-ref, a self-relation CYCLE, and raw vectors.
        let src_dir = tempfile::tempdir().unwrap();
        let sdl = r#"
            type User {
                name: String @unique
                age: u32
                posts: [Post] @inverse(Post.author)
                buddy: User
                embedding: Vector<4>
            }
            type Post {
                title: String
                rating: f64
                author: User { weight: f32 }
            }
        "#;
        let db = Database::open(parse_schema(sdl).unwrap(), src_dir.path()).unwrap();

        let mk = |db: &Database, ty: &str, pairs: Vec<(&str, Value)>| {
            let mut f = FieldMap::new();
            for (k, v) in pairs {
                f.insert(k.into(), v);
            }
            db.create(ty, f).unwrap().id
        };
        let u1 = mk(&db, "User", vec![("name", Value::String("Ada".into())), ("age", Value::U32(36))]);
        let u2 = mk(&db, "User", vec![("name", Value::String("Alan".into())), ("age", Value::U32(41))]);
        let p1 = mk(&db, "Post", vec![("title", Value::String("OCN".into())), ("rating", Value::F64(4.5))]);
        let p2 = mk(&db, "Post", vec![("title", Value::String("Mind".into())), ("rating", Value::F64(3.0))]);
        let mut weight = FieldMap::new();
        weight.insert("weight".into(), Value::F32(0.5));
        db.link("Post", p1, "author", u1, Some(weight)).unwrap();
        db.link("Post", p2, "author", u2, None).unwrap();
        // Self-relation CYCLE: u1.buddy -> u2 -> u1.
        db.link("User", u1, "buddy", u2, None).unwrap();
        db.link("User", u2, "buddy", u1, None).unwrap();
        db.restore_vectors("User", "embedding", &[(u1, vec_bytes(1.0)), (u2, vec_bytes(5.0))])
            .unwrap();

        let export1 = export_to_string(&db);
        let export_file = src_dir.path().join("dump.ndjson");
        std::fs::write(&export_file, &export1).unwrap();

        // Import into a fresh dir.
        let imp_dir = tempfile::tempdir().unwrap();
        let report = run_import(
            &export_file,
            imp_dir.path(),
            &ImportOptions { force: false, vectors: VectorImportMode::Raw },
        )
        .unwrap();
        assert_eq!(report.objects, 4);
        assert_eq!(report.edges, 4, "2 author + 2 buddy; @inverse posts not emitted");
        assert_eq!(report.vectors, 2);
        assert_eq!(report.types, 2);
        assert!(imp_dir.path().join("schema.rhype").is_file(), "schema written for startup");

        // Re-open + re-export: the data lines (everything past the header's
        // timestamp/snapshot) must match the original byte-for-byte — proving
        // objects (ids + scalars), forward edges (+ edge_fields + the cycle), and
        // raw vectors all round-tripped.
        let db2 = Database::open(parse_schema(sdl).unwrap(), imp_dir.path()).unwrap();
        let export2 = export_to_string(&db2);
        let lines1: Vec<&str> = export1.lines().skip(1).collect();
        let lines2: Vec<&str> = export2.lines().skip(1).collect();
        assert_eq!(lines1, lines2, "re-export of the imported DB must match the original");

        // Explicit spot-checks for readability.
        assert_eq!(
            db2.get("User", u1).unwrap().fields.get("name"),
            Some(&Value::String("Ada".into()))
        );
        let buddy = |id| -> Vec<u64> {
            db2.get_links("User", id, "buddy").unwrap().into_iter().map(|(i, _)| i).collect()
        };
        assert_eq!(buddy(u1), vec![u2], "cycle edge u1->u2 preserved");
        assert_eq!(buddy(u2), vec![u1], "cycle edge u2->u1 preserved");
        let author = db2.get_links("Post", p1, "author").unwrap();
        assert_eq!(author[0].0, u1);
        assert_eq!(author[0].1.get("weight"), Some(&Value::F32(0.5)), "edge field preserved");
        let posts: Vec<u64> = db2.get_links("User", u1, "posts").unwrap().into_iter().map(|(i, _)| i).collect();
        assert_eq!(posts, vec![p1], "@inverse reconstructed from the forward edge");

        // @unique still enforced; next_object_id seeded past the restored max.
        let mut dup = FieldMap::new();
        dup.insert("name".into(), Value::String("Ada".into()));
        assert!(db2.create("User", dup).is_err());
        let mut nf = FieldMap::new();
        nf.insert("name".into(), Value::String("New".into()));
        nf.insert("age".into(), Value::U32(1));
        assert!(db2.create("User", nf).unwrap().id > p2, "ids continue past the restored max");
    }

    /// The source's deleted newest object is in no object line, yet its id
    /// must not name a new object in the imported store, even after reopening
    /// it (GH #115). A header without the field imports as before.
    #[test]
    fn import_carries_the_id_high_water_over() {
        let dir = tempfile::tempdir().unwrap();
        let sdl = r#"type T { n: u32 }"#;
        let db = Database::open(parse_schema(sdl).unwrap(), dir.path()).unwrap();
        let mut f = FieldMap::new();
        f.insert("n".into(), Value::U32(1));
        let kept = db.create("T", f.clone()).unwrap().id;
        let deleted = db.create("T", f.clone()).unwrap().id;
        db.delete("T", deleted).unwrap();
        let full = export_to_string(&db);
        let file = dir.path().join("dump.ndjson");
        std::fs::write(&file, &full).unwrap();
        let opts = ImportOptions { force: false, vectors: VectorImportMode::Raw };

        let target = tempfile::tempdir().unwrap();
        run_import(&file, target.path(), &opts).unwrap();
        let db2 = Database::open(parse_schema(sdl).unwrap(), target.path()).unwrap();
        assert!(db2.get("T", kept).is_ok());
        let next = db2.create("T", f.clone()).unwrap().id;
        assert!(next > deleted, "imported store reused the source's deleted id {deleted}");
        drop(db2);

        // Online import into a live store reserves the same way.
        let live_dir = tempfile::tempdir().unwrap();
        let live = Database::open(parse_schema(sdl).unwrap(), live_dir.path()).unwrap();
        run_online_import(&file, &live, VectorImportMode::Raw, None).unwrap();
        drop(live);
        let live = Database::open(parse_schema(sdl).unwrap(), live_dir.path()).unwrap();
        assert!(live.create("T", f.clone()).unwrap().id > deleted);

        // An export from before the header carried `next_object_id`.
        let old: String = full
            .lines()
            .map(|l| {
                if l.contains("\"kind\":\"header\"") {
                    let mut h: serde_json::Value = serde_json::from_str(l).unwrap();
                    h.as_object_mut().unwrap().remove("next_object_id").unwrap();
                    format!("{h}\n")
                } else {
                    format!("{l}\n")
                }
            })
            .collect();
        std::fs::write(&file, &old).unwrap();
        let old_target = tempfile::tempdir().unwrap();
        run_import(&file, old_target.path(), &opts).unwrap();
        let db3 = Database::open(parse_schema(sdl).unwrap(), old_target.path()).unwrap();
        assert!(db3.create("T", f).unwrap().id > kept);
    }

    /// The live server creates objects while an online import runs, and after
    /// one failed half-way: the source's ids must be out of reach from the
    /// import's first write on.
    #[test]
    fn a_failed_online_import_leaves_the_source_ids_reserved() {
        let dir = tempfile::tempdir().unwrap();
        let sdl = "type T { n: u32 } type Z { n: u32 }";
        let db = Database::open(parse_schema(sdl).unwrap(), dir.path()).unwrap();
        let mut f = FieldMap::new();
        f.insert("n".into(), Value::U32(1));
        db.create("T", f.clone()).unwrap();
        db.create("Z", f.clone()).unwrap();
        let deleted = db.create("T", f.clone()).unwrap().id;
        db.delete("T", deleted).unwrap();
        let file = dir.path().join("dump.ndjson");
        std::fs::write(&file, export_to_string(&db)).unwrap();

        // The live schema has no `Z`, so the import fails after `T`'s objects.
        let live_dir = tempfile::tempdir().unwrap();
        let live =
            Database::open(parse_schema("type T { n: u32 }").unwrap(), live_dir.path()).unwrap();
        run_online_import(&file, &live, VectorImportMode::Raw, None).unwrap_err();
        assert_eq!(live.count_type("T").unwrap(), 1, "it failed after its first write");
        let next = live.create("T", f).unwrap().id;
        assert!(next > deleted, "id {next} is one the source used, up to {deleted}");
    }

    #[test]
    fn import_refuses_an_absurd_id_counter() {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(parse_schema("type T { n: u32 }").unwrap(), dir.path()).unwrap();
        let full = export_to_string(&db);
        let file = dir.path().join("dump.ndjson");
        let field = format!("\"next_object_id\":{}", db.next_object_id());
        assert!(full.contains(&field), "{full}");
        std::fs::write(&file, full.replace(&field, &format!("\"next_object_id\":{}", u64::MAX)))
            .unwrap();
        let err = validate_file(&file).err().expect("refused");
        assert!(err.contains("next_object_id"), "{err}");
    }

    #[test]
    fn import_refuses_truncated_and_nonempty() {
        let dir = tempfile::tempdir().unwrap();
        let sdl = r#"type T { n: u32 }"#;
        let db = Database::open(parse_schema(sdl).unwrap(), dir.path()).unwrap();
        let mut f = FieldMap::new();
        f.insert("n".into(), Value::U32(1));
        db.create("T", f).unwrap();
        let full = export_to_string(&db);
        let file = dir.path().join("dump.ndjson");

        // Truncated (drop the trailer) → refused, nothing materialized.
        let truncated: String = full
            .lines()
            .filter(|l| !l.contains("\"trailer\""))
            .map(|l| format!("{l}\n"))
            .collect();
        std::fs::write(&file, &truncated).unwrap();
        let target = tempfile::tempdir().unwrap();
        let r = run_import(
            &file,
            target.path(),
            &ImportOptions { force: false, vectors: VectorImportMode::Raw },
        );
        assert!(r.is_err() && r.unwrap_err().contains("trailer"));

        // A complete file into a NON-EMPTY dir without --force is refused.
        std::fs::write(&file, &full).unwrap();
        std::fs::write(target.path().join("stray.txt"), b"x").unwrap();
        let r = run_import(
            &file,
            target.path(),
            &ImportOptions { force: false, vectors: VectorImportMode::Raw },
        );
        assert!(r.is_err() && r.unwrap_err().contains("not empty"));
        // With --force it succeeds and FULLY REPLACES the target (the stray file
        // is gone — the staging dir is swapped in, not merged).
        let r = run_import(
            &file,
            target.path(),
            &ImportOptions { force: true, vectors: VectorImportMode::Raw },
        );
        assert!(r.is_ok(), "got {r:?}");
        assert!(
            !target.path().join("stray.txt").exists(),
            "--force replaces the dir wholesale; no stale files survive"
        );
    }

    #[test]
    fn import_bad_schema_leaves_target_untouched() {
        // A dump that passes structural validation but whose embedded SDL is
        // unparseable must be refused BEFORE the target dir is touched (the
        // destructive swap happens only after a full successful import).
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(parse_schema("type T { n: u32 }").unwrap(), dir.path()).unwrap();
        let mut f = FieldMap::new();
        f.insert("n".into(), Value::U32(1));
        db.create("T", f).unwrap();
        let full = export_to_string(&db);

        // Corrupt the schema line's SDL but keep counts + trailer valid.
        let bad: String = full
            .lines()
            .map(|l| {
                if l.contains("\"kind\":\"schema\"") {
                    r#"{"kind":"schema","sdl":"type type !!! not valid"}"#.to_string()
                } else {
                    l.to_string()
                }
            })
            .collect::<Vec<_>>()
            .join("\n")
            + "\n";
        let file = dir.path().join("bad.ndjson");
        std::fs::write(&file, &bad).unwrap();

        // Pre-populate the target (inside a controlled base so we can check for a
        // leaked staging dir as a sibling).
        let base = tempfile::tempdir().unwrap();
        let target = base.path().join("data");
        std::fs::create_dir_all(&target).unwrap();
        std::fs::write(target.join("marker.txt"), b"keep me").unwrap();

        let r = run_import(
            &file,
            &target,
            &ImportOptions { force: true, vectors: VectorImportMode::Raw },
        );
        assert!(r.is_err() && r.unwrap_err().contains("schema"), "bad SDL must be rejected");
        assert!(target.join("marker.txt").is_file(), "target untouched on failure");
        let leaked = std::fs::read_dir(base.path())
            .unwrap()
            .flatten()
            .filter(|e| e.file_name().to_string_lossy().starts_with(".rhypedb-"))
            .count();
        assert_eq!(leaked, 0, "no staging dir leaked");
    }

    #[test]
    fn online_import_refuses_id_collision() {
        // A LIVE target DB already holding User id 1.
        let sdl = r#"type User { score: i64
            note: String }"#;
        let tgt_dir = tempfile::tempdir().unwrap();
        let target = Database::open(parse_schema(sdl).unwrap(), tgt_dir.path()).unwrap();
        let mut f = FieldMap::new();
        f.insert("score".into(), Value::I64(1));
        f.insert("note".into(), Value::String("original".into()));
        let id1 = target.create("User", f).unwrap().id;

        // Source DB (same schema) whose first id collides with the target's.
        let src_dir = tempfile::tempdir().unwrap();
        let src = Database::open(parse_schema(sdl).unwrap(), src_dir.path()).unwrap();
        for (s, n) in [(11i64, "from-import"), (22, "new")] {
            let mut a = FieldMap::new();
            a.insert("score".into(), Value::I64(s));
            a.insert("note".into(), Value::String(n.into()));
            src.create("User", a).unwrap();
        }
        let dump = src_dir.path().join("d.ndjson");
        let mut buf = Vec::new();
        src.logical_export_stream(&mut buf, &LogicalExportOptions::default()).unwrap();
        std::fs::write(&dump, &buf).unwrap();
        drop(src);

        // Online import is additive: the colliding id is REFUSED (no overwrite).
        let err = run_online_import(&dump, &target, VectorImportMode::Raw, None)
            .expect_err("a colliding id must be refused");
        assert!(err.contains("already exists"), "got: {err}");
        // The existing object is untouched.
        assert_eq!(
            target.get("User", id1).unwrap().fields.get("note"),
            Some(&Value::String("original".into())),
            "existing object must not be overwritten"
        );
    }

    #[test]
    fn online_import_indexes_vectors_for_live_search() {
        use std::sync::Arc;
        // BYO vector field (no @vectorize → no model/worker needed).
        let sdl = r#"type Doc { body: String
            vec: Vector<4> }"#;
        // Source DB with one vector.
        let src_dir = tempfile::tempdir().unwrap();
        let src = Database::open(parse_schema(sdl).unwrap(), src_dir.path()).unwrap();
        let mut f = FieldMap::new();
        f.insert("body".into(), Value::String("x".into()));
        let id = src.create("Doc", f).unwrap().id;
        src.restore_vectors("Doc", "vec", &[(id, vec_bytes(1.0))]).unwrap();
        let dump = src_dir.path().join("d.ndjson");
        let mut buf = Vec::new();
        src.logical_export_stream(&mut buf, &LogicalExportOptions::default()).unwrap();
        std::fs::write(&dump, &buf).unwrap();
        drop(src);

        // Live target with a vectorizer over its (empty) storage.
        let tgt_dir = tempfile::tempdir().unwrap();
        let target = Database::open(parse_schema(sdl).unwrap(), tgt_dir.path()).unwrap();
        let vz = Arc::new(
            Vectorizer::new(
                Arc::clone(target.storage()),
                target.schema().clone(),
                target.type_ids().clone(),
                target.field_ids().clone(),
            )
            .unwrap(),
        );

        // Online import WITH the vectorizer routes vectors through the live index.
        let report =
            run_online_import(&dump, &target, VectorImportMode::Raw, Some(&vz)).unwrap();
        assert_eq!(report.objects, 1);
        assert_eq!(report.vectors, 1);

        // The vector is in the live HNSW index immediately — no restart needed.
        let status = vz.status().unwrap();
        let idx = status
            .index_stats
            .iter()
            .find(|s| s.name == "Doc.vec")
            .expect("Doc.vec index exists");
        assert_eq!(idx.vectors, 1, "imported vector reached the live HNSW index");
    }
}
