//! Backups, logical export, `restore_objects` / `restore_vectors`, and object
//! and edge metering.

use rhypedb_schema::parser::parse_schema;
use rhypedb_storage::key::KeyBuilder;

use super::*;

#[test]
fn backup_to_roundtrip_reopens_with_objects() {
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(r#"type Movie { title: String year: u32 }"#).unwrap();
    let db = Database::open(schema, dir.path()).unwrap();
    let mut ids = Vec::new();
    for (t, y) in [("Aliens", 1986u32), ("Heat", 1995)] {
        let mut f = FieldMap::new();
        f.insert("title".into(), Value::String(t.into()));
        f.insert("year".into(), Value::U32(y));
        ids.push(db.create("Movie", f).unwrap().id);
    }

    // Back up to a fresh dir (same filesystem → hard-linked SSTs).
    let backup_dir = tempfile::tempdir().unwrap();
    let manifest = db.backup_to(backup_dir.path()).unwrap();
    assert!(
        !manifest.sst_names.is_empty(),
        "backup must capture at least one SST"
    );
    assert!(manifest.in_flight_migrations.is_empty());

    // Reopen the BACKUP as an independent database — all objects present.
    let schema2 = parse_schema(r#"type Movie { title: String year: u32 }"#).unwrap();
    let restored = Database::open(schema2, backup_dir.path()).unwrap();
    assert_eq!(
        restored.get("Movie", ids[0]).unwrap().fields.get("title"),
        Some(&Value::String("Aliens".into()))
    );
    assert_eq!(
        restored.get("Movie", ids[1]).unwrap().fields.get("year"),
        Some(&Value::U32(1995))
    );
}

/// Build a small DB with two types, a forward relation carrying an edge
/// field, an @inverse back-reference, and raw vectors. Returns the db plus
/// the created ids for assertions.
fn export_fixture() -> (tempfile::TempDir, Arc<Database>, u64, u64, u64, u64) {
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(
        r#"
        type User {
            name: String @unique
            age: u32
            posts: [Post] @inverse(Post.author)
            embedding: Vector<4>
        }
        type Post {
            title: String
            rating: f64
            author: User { weight: f32 }
        }
        "#,
    )
    .unwrap();
    let db = Database::open(schema, dir.path()).unwrap();

    let mut u1f = FieldMap::new();
    u1f.insert("name".into(), Value::String("Ada".into()));
    u1f.insert("age".into(), Value::U32(36));
    let u1 = db.create("User", u1f).unwrap().id;
    let mut u2f = FieldMap::new();
    u2f.insert("name".into(), Value::String("Alan".into()));
    u2f.insert("age".into(), Value::U32(41));
    let u2 = db.create("User", u2f).unwrap().id;

    let mut p1f = FieldMap::new();
    p1f.insert("title".into(), Value::String("On Computable Numbers".into()));
    p1f.insert("rating".into(), Value::F64(4.5));
    let p1 = db.create("Post", p1f).unwrap().id;
    let mut ef = FieldMap::new();
    ef.insert("weight".into(), Value::F32(0.5));
    db.link("Post", p1, "author", u1, Some(ef)).unwrap();

    let mut p2f = FieldMap::new();
    p2f.insert("title".into(), Value::String("Mind".into()));
    p2f.insert("rating".into(), Value::F64(3.0));
    let p2 = db.create("Post", p2f).unwrap().id;
    db.link("Post", p2, "author", u2, None).unwrap();

    // Raw vectors straight to the v: keyspace (no embedder in-test).
    let user_type_id = *db.type_ids().get("User").unwrap();
    let emb_field_id = *db.field_ids().get("User.embedding").unwrap();
    let mut txn = db.storage.begin_txn();
    for (id, arr) in [(u1, [1.0f32, 2.0, 3.0, 4.0]), (u2, [5.0, 6.0, 7.0, 8.0])] {
        let key = KeyBuilder::vector(user_type_id, id, emb_field_id);
        let mut buf = bytes::BytesMut::new();
        for v in arr {
            buf.extend_from_slice(&v.to_be_bytes());
        }
        db.storage.put(&mut txn, &key, buf.freeze()).unwrap();
    }
    db.storage.commit(&mut txn).unwrap();

    (dir, db, u1, u2, p1, p2)
}

fn parse_ndjson(out: &[u8]) -> Vec<serde_json::Value> {
    std::str::from_utf8(out)
        .unwrap()
        .lines()
        .filter(|l| !l.is_empty())
        .map(|l| serde_json::from_str(l).unwrap())
        .collect()
}

#[test]
fn logical_export_stream_emits_ordered_complete_dump() {
    use crate::logical::LogicalExportOptions;
    let (_dir, db, u1, _u2, p1, _p2) = export_fixture();

    let mut out = Vec::new();
    let summary = db
        .logical_export_stream(&mut out, &LogicalExportOptions::default())
        .unwrap();
    let lines = parse_ndjson(&out);

    // Header first; types sorted.
    assert_eq!(lines[0]["kind"], "header");
    assert_eq!(lines[0]["format"], crate::logical::FORMAT_TAG);
    assert_eq!(lines[0]["vectors"], "raw");
    assert_eq!(lines[0]["types"], serde_json::json!(["Post", "User"]));
    // Schema second; re-parses.
    assert_eq!(lines[1]["kind"], "schema");
    assert!(parse_schema(lines[1]["sdl"].as_str().unwrap()).is_ok());

    // Global section order: all objects, then all edges, then all vectors,
    // then trailer LAST.
    let kinds: Vec<&str> = lines.iter().map(|l| l["kind"].as_str().unwrap()).collect();
    let last_object = kinds.iter().rposition(|k| *k == "object").unwrap();
    let first_edge = kinds.iter().position(|k| *k == "edge").unwrap();
    let last_edge = kinds.iter().rposition(|k| *k == "edge").unwrap();
    let first_vector = kinds.iter().position(|k| *k == "vector").unwrap();
    assert!(last_object < first_edge, "all objects precede any edge");
    assert!(last_edge < first_vector, "all edges precede any vector");
    assert_eq!(*kinds.last().unwrap(), "trailer");

    let objects: Vec<_> = lines.iter().filter(|l| l["kind"] == "object").collect();
    let edges: Vec<_> = lines.iter().filter(|l| l["kind"] == "edge").collect();
    let vectors: Vec<_> = lines.iter().filter(|l| l["kind"] == "vector").collect();
    assert_eq!(objects.len(), 4, "2 users + 2 posts");
    assert_eq!(edges.len(), 2, "forward Post.author only, NOT the User.posts inverse");
    assert_eq!(vectors.len(), 2);
    assert!(
        edges.iter().all(|e| e["type"] == "Post" && e["field"] == "author"),
        "no inverse-edge duplication"
    );

    // ids are emitted as decimal strings; hoist them out of the closures.
    let (u1s, p1s) = (u1.to_string(), p1.to_string());

    // Edge fields survive with type fidelity.
    let e1 = edges.iter().find(|e| e["src"] == p1s).unwrap();
    assert_eq!(e1["dst"], u1s);
    assert_eq!(e1["edge_fields"]["weight"]["t"], "f32");

    // Scalar fidelity on an object line (u32 carried as a decimal string).
    let ada = objects
        .iter()
        .find(|o| o["type"] == "User" && o["id"] == u1s)
        .unwrap();
    assert_eq!(ada["fields"]["name"]["v"], "Ada");
    assert_eq!(ada["fields"]["age"]["t"], "u32");
    assert_eq!(ada["fields"]["age"]["v"], "36");

    // Vector bytes are byte-equal to the stored v: value.
    let v1 = vectors.iter().find(|v| v["id"] == u1s).unwrap();
    assert_eq!(v1["dims"], 4);
    assert_eq!(v1["field"], "embedding");
    let decoded = crate::logical::decode_bytes(v1["f32"].as_str().unwrap()).unwrap();
    let mut expect = Vec::new();
    for v in [1.0f32, 2.0, 3.0, 4.0] {
        expect.extend_from_slice(&v.to_be_bytes());
    }
    assert_eq!(decoded, expect);

    // Trailer counts + summary agree.
    let trailer = lines.last().unwrap();
    assert_eq!(trailer["complete"], true);
    assert_eq!(trailer["counts"]["User"]["objects"], 2);
    assert_eq!(trailer["counts"]["Post"]["objects"], 2);
    assert_eq!(trailer["counts"]["Post"]["edges"], 2);
    assert_eq!(trailer["counts"]["User"]["vectors"], 2);
    assert_eq!(summary.counts["Post"].edges, 2);
    assert_eq!(summary.counts["User"].vectors, 2);
    assert_eq!(summary.total_dangling_skipped(), 0);
}

#[test]
fn logical_export_refuses_while_field_migrating() {
    use crate::logical::LogicalExportOptions;
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(r#"type T { a: u32 }"#).unwrap();
    let db = Database::open(schema, dir.path()).unwrap();

    // Simulate an in-flight field-type migration (the gate the export reads).
    db.migrating_field_count.store(1, Ordering::SeqCst);
    let mut out = Vec::new();
    let err = db
        .logical_export_stream(&mut out, &LogicalExportOptions::default())
        .unwrap_err();
    assert!(matches!(
        err,
        EngineError::ExportWhileMigrating { migrating_fields: 1 }
    ));
    assert!(out.is_empty(), "nothing written when refused");

    // Clearing the gate lets it through.
    db.migrating_field_count.store(0, Ordering::SeqCst);
    let mut ok = Vec::new();
    assert!(db
        .logical_export_stream(&mut ok, &LogicalExportOptions::default())
        .is_ok());
}

#[test]
fn logical_export_selective_types_skips_dangling_edges() {
    use crate::logical::{LogicalExportOptions, VectorMode};
    let (_dir, db, _u1, _u2, _p1, _p2) = export_fixture();

    // Export only Post; its forward author -> User edges are now dangling
    // (target type excluded) and must be skipped + counted, not emitted.
    let opts = LogicalExportOptions {
        types: Some(vec!["Post".into()]),
        vectors: VectorMode::None,
    };
    let mut out = Vec::new();
    let summary = db.logical_export_stream(&mut out, &opts).unwrap();
    let lines = parse_ndjson(&out);

    assert_eq!(lines[0]["types"], serde_json::json!(["Post"]));
    assert!(
        lines.iter().all(|l| l["kind"] != "edge"),
        "dangling edges are not emitted"
    );
    assert!(
        lines
            .iter()
            .filter(|l| l["kind"] == "object")
            .all(|o| o["type"] == "Post"),
        "only the selected type's objects"
    );
    assert!(
        lines.iter().all(|l| l["kind"] != "vector"),
        "vectors=none drops embeddings"
    );
    assert_eq!(summary.total_dangling_skipped(), 2, "both posts' author edges");
    assert_eq!(lines.last().unwrap()["complete"], true);
}

#[test]
fn logical_export_survives_concurrent_compaction() {
    use crate::logical::LogicalExportOptions;

    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(r#"type Item { n: u32 }"#).unwrap();
    let db = Database::open(schema, dir.path()).unwrap();
    let mut ids = Vec::new();
    for n in 0..20u32 {
        let mut f = FieldMap::new();
        f.insert("n".into(), Value::U32(n));
        ids.push(db.create("Item", f).unwrap().id);
    }
    // Flush the originals to SST1 so a later flush+compact has >= 2 SSTs to
    // merge (compact() is a no-op below 2). The victim is NOT the last-written
    // object, so its committed version is strictly below the export snapshot.
    db.storage.flush().unwrap();
    let victim = ids[5];

    // A sink that, on the first byte written (the header line — before any
    // object is scanned), performs a concurrent update + flush + compaction
    // on the same DB: the worst-case interleave for a long-lived export.
    // Without the registered snapshot + floor-preserving compaction, the
    // victim's pinned version is GC'd and it vanishes from a dump still
    // marked complete:true.
    struct CompactMidStream {
        db: Arc<Database>,
        victim: u64,
        fired: bool,
        out: Vec<u8>,
    }
    impl std::io::Write for CompactMidStream {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            if !self.fired {
                self.fired = true;
                let mut f = FieldMap::new();
                f.insert("n".into(), Value::U32(99999));
                self.db.update("Item", self.victim, f).unwrap();
                self.db.storage.flush().unwrap();
                self.db.storage.compact().unwrap();
            }
            self.out.extend_from_slice(buf);
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    let mut sink = CompactMidStream {
        db: db.clone(),
        victim,
        fired: false,
        out: Vec::new(),
    };
    let summary = db
        .logical_export_stream(&mut sink, &LogicalExportOptions::default())
        .unwrap();

    let lines = parse_ndjson(&sink.out);
    let objects: Vec<_> = lines.iter().filter(|l| l["kind"] == "object").collect();
    assert_eq!(objects.len(), 20, "no object GC'd out from under the pinned export");
    let victim_id = victim.to_string();
    let victim_line = objects
        .iter()
        .find(|o| o["id"] == victim_id)
        .expect("victim survived");
    assert_eq!(
        victim_line["fields"]["n"]["v"], "5",
        "export reads the pinned-snapshot value, not the concurrent update"
    );
    assert_eq!(summary.counts["Item"].objects, 20);
}

#[test]
fn restore_objects_preserves_ids_and_rebuilds_indexes() {
    use rhypedb_storage::zone::CompareOp;
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(r#"type User { name: String @unique  score: i64 @indexed }"#).unwrap();
    let db = Database::open(schema, dir.path()).unwrap();

    // Restore with non-contiguous, caller-supplied ids (as a logical import
    // would, preserving the source ids).
    let rows = vec![
        (5u64, {
            let mut f = FieldMap::new();
            f.insert("name".into(), Value::String("Ada".into()));
            f.insert("score".into(), Value::I64(10));
            f
        }),
        (9u64, {
            let mut f = FieldMap::new();
            f.insert("name".into(), Value::String("Alan".into()));
            f.insert("score".into(), Value::I64(20));
            f
        }),
    ];
    db.restore_objects("User", rows, false).unwrap();

    // Ids preserved exactly.
    assert_eq!(
        db.get("User", 5).unwrap().fields.get("name"),
        Some(&Value::String("Ada".into()))
    );
    assert_eq!(
        db.get("User", 9).unwrap().fields.get("score"),
        Some(&Value::I64(20))
    );

    // A later create does NOT collide with a restored id (fetch_max moved
    // next_object_id past 9).
    let bob = {
        let mut f = FieldMap::new();
        f.insert("name".into(), Value::String("Bob".into()));
        f.insert("score".into(), Value::I64(30));
        db.create("User", f).unwrap()
    };
    assert!(bob.id > 9, "new id {} must exceed the max restored id 9", bob.id);

    // @unique is enforced post-restore: re-inserting "Ada" is rejected.
    let dup = {
        let mut f = FieldMap::new();
        f.insert("name".into(), Value::String("Ada".into()));
        f.insert("score".into(), Value::I64(99));
        db.create("User", f)
    };
    assert!(matches!(dup, Err(EngineError::UniqueViolation { .. })), "got {dup:?}");

    // @indexed covering entries were rebuilt: the index scan finds the
    // restored row by its id.
    let hits = db
        .filter_scan("User", "score", CompareOp::Eq, 10, None)
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].id, 5);
}

#[test]
fn restore_objects_is_all_or_nothing_on_unique_conflict() {
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(r#"type User { name: String @unique }"#).unwrap();
    let db = Database::open(schema, dir.path()).unwrap();
    // Two rows in one call sharing a @unique value — the whole call must
    // roll back (a buffered unique put is invisible to a later row's read,
    // so staged-dedup is what catches it).
    let rows = vec![
        (1u64, {
            let mut f = FieldMap::new();
            f.insert("name".into(), Value::String("dup".into()));
            f
        }),
        (2u64, {
            let mut f = FieldMap::new();
            f.insert("name".into(), Value::String("dup".into()));
            f
        }),
    ];
    let r = db.restore_objects("User", rows, false);
    assert!(matches!(r, Err(EngineError::UniqueViolation { .. })), "got {r:?}");
    // Nothing landed.
    assert!(db.get("User", 1).is_err());
    assert!(db.get("User", 2).is_err());
    // And next_object_id was NOT advanced (commit never happened), so a
    // fresh create still starts low.
    let o = {
        let mut f = FieldMap::new();
        f.insert("name".into(), Value::String("ok".into()));
        db.create("User", f).unwrap()
    };
    assert_eq!(o.id, 1, "no id burned by the rolled-back restore");
}

#[test]
fn restore_objects_survives_reopen() {
    // Restored ids + values persist across a close/reopen, and the reopened
    // handle's next_object_id is seeded past them (no collision).
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(r#"type Item { n: u32 }"#).unwrap();
    {
        let db = Database::open(schema.clone(), dir.path()).unwrap();
        let rows: Vec<(u64, FieldMap)> = [3u64, 7, 42]
            .into_iter()
            .map(|id| {
                let mut f = FieldMap::new();
                f.insert("n".into(), Value::U32(id as u32));
                (id, f)
            })
            .collect();
        db.restore_objects("Item", rows, false).unwrap();
    }
    let db = Database::open(schema, dir.path()).unwrap();
    assert_eq!(db.get("Item", 42).unwrap().fields.get("n"), Some(&Value::U32(42)));
    let next = {
        let mut f = FieldMap::new();
        f.insert("n".into(), Value::U32(0));
        db.create("Item", f).unwrap()
    };
    assert!(next.id > 42, "reopened next_object_id must clear the restored max");
}

#[test]
fn restore_vectors_writes_exact_v_keys() {
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(r#"type Doc { embedding: Vector<3> }"#).unwrap();
    let db = Database::open(schema, dir.path()).unwrap();
    db.restore_objects("Doc", vec![(7, FieldMap::new())], false).unwrap();

    let mut buf = bytes::BytesMut::new();
    for f in [1.0f32, 2.0, 3.0] {
        buf.extend_from_slice(&f.to_be_bytes());
    }
    let payload = buf.freeze();
    db.restore_vectors("Doc", "embedding", &[(7, payload.clone())]).unwrap();

    // The v: key holds the verbatim payload.
    let type_id = *db.type_ids().get("Doc").unwrap();
    let field_id = *db.field_ids().get("Doc.embedding").unwrap();
    let key = KeyBuilder::vector(type_id, 7, field_id);
    let got = db.storage.get_at(&db.storage.read_snapshot(), &key).unwrap();
    assert_eq!(got.as_deref(), Some(&payload[..]));

    // A wrong-length payload is rejected (dims*4 enforced).
    let bad = db.restore_vectors(
        "Doc",
        "embedding",
        &[(7, bytes::Bytes::from_static(&[0, 1, 2, 3]))],
    );
    assert!(matches!(bad, Err(EngineError::TypeMismatch { .. })), "got {bad:?}");
}

#[test]
fn metering_counts_objects_and_edges() {
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(
        r#"
        type User {
            name: String
            favourites: [Movie] @on_delete(remove)
        }
        type Movie { title: String }
        "#,
    )
    .unwrap();
    let db = Database::open(schema, dir.path()).unwrap();
    assert_eq!(db.count_objects().unwrap(), 0);
    assert_eq!(db.count_edges().unwrap(), 0);

    let mut m = FieldMap::new();
    m.insert("title".into(), Value::String("A".into()));
    let movie1 = db.create("Movie", m).unwrap();
    let mut m = FieldMap::new();
    m.insert("title".into(), Value::String("B".into()));
    let movie2 = db.create("Movie", m).unwrap();
    let mut u = FieldMap::new();
    u.insert("name".into(), Value::String("Alice".into()));
    let user = db.create("User", u).unwrap();
    assert_eq!(db.count_objects().unwrap(), 3, "3 live objects");
    assert_eq!(db.count_edges().unwrap(), 0, "no links yet");

    db.link("User", user.id, "favourites", movie1.id, None).unwrap();
    db.link("User", user.id, "favourites", movie2.id, None).unwrap();
    assert_eq!(
        db.count_edges().unwrap(),
        2,
        "two forward links (reverse `r:` entries are not counted)"
    );

    // A delete drops the object count and, via @on_delete(remove), its inbound
    // edge — counts reflect live rows only, never tombstones.
    db.delete("Movie", movie1.id).unwrap();
    assert_eq!(db.count_objects().unwrap(), 2, "one object deleted");
    assert_eq!(db.count_edges().unwrap(), 1, "the removed movie's edge is gone");
}
