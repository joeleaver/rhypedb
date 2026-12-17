//! The background backfill: adding a directive, resuming, racing writers,
//! generation bumps and sweeps, dropping a directive or the last handle.

use super::*;

#[test]
fn adding_the_directive_backfills_existing_objects_to_a_clean_build() {
    let rows = sample_rows(1300); // > 2 chunks of 512
    let dir = TempDir::new().unwrap();
    {
        let db = open_sdl(&dir, SCHEMA_WITHOUT_TITLE_INDEX);
        let batch: Vec<(u64, FieldMap)> = rows
            .iter()
            .map(|(id, title, tag)| {
                let mut f = fields(&[("body", s("b")), ("tag", s(tag)), ("n", Value::I64(1))]);
                if let Some(t) = title {
                    f.insert("title".into(), s(t));
                }
                (*id, f)
            })
            .collect();
        db.restore_objects("Note", batch, true).unwrap();
    }
    let db = open(&dir);
    assert!(db.wait_for_fulltext_builds(BUILD_TIMEOUT), "build did not finish");
    assert_eq!(state_of(&db, "title"), crate::fulltext::BuildState::Built);
    let st = db.fulltext_status();
    let title = st.iter().find(|s| s.name == "Note.title").unwrap();
    assert_eq!((title.indexed, title.total), (1300, 1300));
    assert_eq!(title.generation, 0);

    let borrowed: Vec<(u64, Option<&str>, &str)> =
        rows.iter().map(|(i, t, g)| (*i, t.as_deref(), g.as_str())).collect();
    let (_cdir, clean) = clean_build(SCHEMA, &borrowed);
    assert_eq!(raw_rows(&db, "title"), raw_rows(&clean, "title"));
    assert_eq!(stats(&db, "title"), stats(&clean, "title"));
    for q in ["invoice", "+draft +w3", "\"invoice 700\"", "w12 common", "nothing"] {
        assert_eq!(scored(&db, "title", q), scored(&clean, "title", q), "{q}");
    }
    // Marker persisted as Built; a reopen needs no build.
    let db2 = {
        drop(db);
        open(&dir)
    };
    assert_eq!(state_of(&db2, "title"), crate::fulltext::BuildState::Built);
    assert!(db2.wait_for_fulltext_builds(std::time::Duration::from_millis(10)));
    assert_eq!(scored(&db2, "title", "invoice"), scored(&clean, "title", "invoice"));
}

/// Long documents: each chunk hits the staged-bytes budget long before 512
/// objects, so the build cuts chunks early and resumes after the last
/// document it indexed — many times. The result must be byte-identical to a
/// clean build (no document skipped or indexed twice at a cut).
#[test]
fn byte_budget_cuts_chunks_without_skipping_or_duplicating_documents() {
    let n = 700u64;
    let rows: Vec<(u64, Option<String>, String)> = (1..=n)
        .map(|i| {
            // ~350 distinct terms per document → ~20 KB of index rows each,
            // so the 2 MiB budget cuts roughly every hundred documents.
            let words: Vec<String> = (0..350).map(|w| format!("d{i}w{w}")).collect();
            let title = if i % 50 == 0 { None } else { Some(format!("common {}", words.join(" "))) };
            (i, title, format!("t{i}"))
        })
        .collect();
    let dir = TempDir::new().unwrap();
    {
        let db = open_sdl(&dir, SCHEMA_WITHOUT_TITLE_INDEX);
        let batch: Vec<(u64, FieldMap)> = rows
            .iter()
            .map(|(id, title, tag)| {
                let mut f = fields(&[("body", s("b")), ("tag", s(tag)), ("n", Value::I64(1))]);
                if let Some(t) = title {
                    f.insert("title".into(), s(t));
                }
                (*id, f)
            })
            .collect();
        db.restore_objects("Note", batch, true).unwrap();
    }
    let db = open(&dir);
    assert!(db.wait_for_fulltext_builds(BUILD_TIMEOUT), "build did not finish");
    assert_eq!(state_of(&db, "title"), crate::fulltext::BuildState::Built);
    let st = db.fulltext_status();
    let title = st.iter().find(|s| s.name == "Note.title").unwrap();
    assert_eq!((title.indexed, title.total), (n, n));

    let borrowed: Vec<(u64, Option<&str>, &str)> =
        rows.iter().map(|(i, t, g)| (*i, t.as_deref(), g.as_str())).collect();
    let (_cdir, clean) = clean_build(SCHEMA, &borrowed);
    assert_eq!(raw_rows(&db, "title"), raw_rows(&clean, "title"));
    assert_eq!(stats(&db, "title"), stats(&clean, "title"));
    for q in ["common", "d1w0", "d699w349", "+common +d350w7"] {
        assert_eq!(scored(&db, "title", q), scored(&clean, "title", q), "{q}");
    }
}

#[test]
fn writes_before_and_during_the_backfill_converge() {
    let rows = sample_rows(1100);
    let dir = TempDir::new().unwrap();
    {
        let db = open_sdl(&dir, SCHEMA_WITHOUT_TITLE_INDEX);
        let batch: Vec<(u64, FieldMap)> = rows
            .iter()
            .map(|(id, title, tag)| {
                let mut f = fields(&[("body", s("b")), ("tag", s(tag)), ("n", Value::I64(1))]);
                if let Some(t) = title {
                    f.insert("title".into(), s(t));
                }
                (*id, f)
            })
            .collect();
        db.restore_objects("Note", batch, true).unwrap();
    }
    // Phase 1: directive added, builder OFF — live writes hit a partially
    // indexed type (update of an unindexed object, delete, new create).
    {
        let db = open_no_build(&dir, SCHEMA);
        db.update("Note", 2, fields(&[("title", s("rewritten two"))])).unwrap();
        db.delete("Note", 3).unwrap();
        db.update("Note", 7, fields(&[("title", s("was null now set"))])).unwrap();
        note(&db, "brand new eleven", "new", "n1");
        assert_eq!(state_of(&db, "title"), crate::fulltext::BuildState::Building);
    }
    // Phase 2: builder ON — the backfill covers everything else, and a
    // writer thread keeps mutating while it runs.
    let db = open(&dir);
    let writer = {
        let db = std::sync::Arc::clone(&db);
        std::thread::spawn(move || {
            for i in 0..60u64 {
                let id = 100 + (i * 17) % 900;
                // Pre-directive objects: some are being backfilled right now.
                let _ = db.update("Note", id, fields(&[("title", s(&format!("live edit {i}")))]));
            }
        })
    };
    writer.join().unwrap();
    assert!(db.wait_for_fulltext_builds(BUILD_TIMEOUT));
    assert_eq!(state_of(&db, "title"), crate::fulltext::BuildState::Built);

    // Invariant check against the objects themselves: every object with a
    // String title is exactly one indexed document whose current terms are
    // all findable, and there are no orphan rows.
    let mut expect_docs = 0u64;
    let mut expect_postings = 0usize;
    let mut expect_tokens = 0u64;
    let snap = db.storage().read_snapshot();
    let mut cursor = 0;
    loop {
        let chunk = db.scan_chunk("Note", &snap, cursor, 500).unwrap();
        for obj in &chunk.objects {
            if let Some(Value::String(t)) = obj.fields.get("title") {
                let doc = crate::fulltext::tokenize_for_index(db.fulltext_field("Note", "title").unwrap(), t);
                expect_docs += 1;
                expect_postings += doc.terms.len();
                expect_tokens += doc.doc_len as u64;
                // Findability: every term of a sample of objects (a full
                // sweep is O(docs × postings) in a debug build).
                if obj.id % 9 == 0 || obj.id < 12 || obj.id > 1090 {
                    for (term, _) in &doc.terms {
                        assert!(
                            ids(&db, "title", &format!("+{term}"), 5000).contains(&obj.id),
                            "object {} not findable by {term:?}",
                            obj.id
                        );
                    }
                }
            }
        }
        match chunk.next_cursor {
            Some(c) if chunk.more => cursor = c,
            _ => break,
        }
    }
    assert_eq!(raw_rows(&db, "title"), (expect_postings, expect_docs as usize));
    assert_eq!(stats(&db, "title"), CorpusStats { doc_count: expect_docs, total_tokens: expect_tokens });
    assert!(ids(&db, "title", "rewritten", 10).contains(&2));
    assert!(ids(&db, "title", "eleven", 10).len() == 1);
}

#[test]
fn positions_change_bumps_the_generation_and_sweeps_the_old_rows() {
    const NO_POSITIONS: &str = r#"
        type Owner { name: String }
        type Note {
            title: String @fulltext(positions: false)
            body: String @fulltext(positions: false)
            tag: String @unique
            n: i64
            owner: Owner @on_delete(cascade)
        }
    "#;
    let dir = TempDir::new().unwrap();
    {
        let db = open_sdl(&dir, NO_POSITIONS);
        for i in 0..700 {
            note(&db, &format!("distributed consensus {i}"), "b", &format!("t{i}"));
        }
        assert!(db.fulltext_search("Note", "title", "\"distributed consensus\"", 5, None, None).is_err());
        assert_eq!(markers(&db).iter().find(|(k, _)| k.1 == db.field_ids()["Note.title"]).unwrap().1.generation, 0);
    }
    // Reopen with positions ON (= SCHEMA): new generation, rebuild, sweep.
    let db = open(&dir);
    assert!(db.wait_for_fulltext_builds(BUILD_TIMEOUT));
    assert_eq!(state_of(&db, "title"), crate::fulltext::BuildState::Built);
    assert_eq!(db.fulltext_field("Note", "title").unwrap().generation, 1);
    assert_eq!(ids(&db, "title", "\"distributed consensus\"", 1000).len(), 700);
    // Exactly one generation's rows remain: 3 distinct terms per doc.
    assert_eq!(raw_rows(&db, "title"), (700 * 3, 700));
    let m = markers(&db)
        .into_iter()
        .find(|(k, _)| k.1 == db.field_ids()["Note.title"])
        .unwrap()
        .1;
    assert_eq!((m.generation, m.positions, m.stale_generations), (1, true, false));
    assert_eq!(m.state, crate::fulltext::BuildState::Built);
}

#[test]
fn removing_the_directive_drops_every_row_and_the_marker() {
    let dir = TempDir::new().unwrap();
    {
        let db = open(&dir);
        for i in 0..50 {
            note(&db, &format!("gone soon {i}"), "b", &format!("t{i}"));
        }
        assert_eq!(markers(&db).len(), 2);
    }
    let db = open_sdl(&dir, SCHEMA_WITHOUT_TITLE_INDEX);
    assert!(db.wait_for_fulltext_builds(BUILD_TIMEOUT));
    assert_eq!(raw_rows(&db, "title"), (0, 0));
    assert_eq!(raw_rows(&db, "body"), (50, 50));
    let ms = markers(&db);
    assert_eq!(ms.len(), 1, "only the body marker remains: {ms:?}");
    assert_eq!(ms[0].0.1, db.field_ids()["Note.body"]);
    // And re-adding it later rebuilds from scratch (new generation).
    drop(db);
    let db = open(&dir);
    assert!(db.wait_for_fulltext_builds(BUILD_TIMEOUT));
    assert_eq!(ids(&db, "title", "gone", 100).len(), 50);
}

#[test]
fn a_build_resumes_from_the_persisted_cursor() {
    let dir = TempDir::new().unwrap();
    let field_id;
    {
        let db = open(&dir);
        for i in 0..900 {
            note(&db, &format!("resume {i}"), "b", &format!("t{i}"));
        }
        field_id = db.field_ids()["Note.title"];
        // Rewind the marker to Building at a mid-way cursor, as a crash
        // between a chunk's commits would leave it.
        let type_id = db.type_ids()["Note"];
        let m = crate::fulltext::build::BuildMarker {
            state: crate::fulltext::BuildState::Building,
            generation: 0,
            cursor: 450,
            positions: true,
            stale_generations: false,
            layout: FulltextLayout::CURRENT,
            analyzer: crate::fulltext::Analyzer::Simple.definition().into(),
        };
        let mut txn = db.storage().begin_txn();
        db.storage()
            .put(&mut txn, &KeyBuilder::catalog_fulltext_marker(type_id, field_id), m.encode())
            .unwrap();
        db.storage().commit(&mut txn).unwrap();
    }
    let db = open(&dir);
    assert!(db.wait_for_fulltext_builds(BUILD_TIMEOUT));
    assert_eq!(state_of(&db, "title"), crate::fulltext::BuildState::Built);
    // No duplicates, nothing lost: 2 distinct terms per doc, 900 docs.
    assert_eq!(raw_rows(&db, "title"), (1800, 900));
    assert_eq!(stats(&db, "title"), CorpusStats { doc_count: 900, total_tokens: 1800 });
    let st = db.fulltext_status();
    let t = st.iter().find(|s| s.name == "Note.title").unwrap();
    assert!(t.indexed <= 450 && t.total == 900, "{t:?}");
    assert_eq!(markers(&db).into_iter().find(|(k, _)| k.1 == field_id).unwrap().1.state, crate::fulltext::BuildState::Built);
}

/// GH #29: dropping the last handle while a background worker is mid-task
/// (holding its reference to the database) must not return until the worker
/// has stopped and the storage — files and data-dir lock — is released, so the
/// directory can be reopened at once. The full-text builder is parked inside a
/// chunk; under the old design the caller's drop returned right there with the
/// builder still holding the lock, and a reopen could fail `DataDirLocked`.
#[test]
fn dropping_the_last_handle_waits_for_a_busy_worker_and_frees_the_dir() {
    let rows = sample_rows(700);
    let dir = TempDir::new().unwrap();
    {
        let db = open_sdl(&dir, SCHEMA_WITHOUT_TITLE_INDEX);
        let batch: Vec<(u64, FieldMap)> = rows
            .iter()
            .map(|(id, title, tag)| {
                let mut f = fields(&[("body", s("b")), ("tag", s(tag)), ("n", Value::I64(1))]);
                if let Some(t) = title {
                    f.insert("title".into(), s(t));
                }
                (*id, f)
            })
            .collect();
        db.restore_objects("Note", batch, true).unwrap();
    }
    let db = open_no_build(&dir, SCHEMA);
    let (parked_tx, parked_rx) = std::sync::mpsc::channel::<()>();
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let release_rx = parking_lot::Mutex::new(Some(release_rx));
    *db.fulltext_builder_test_hook() = Some(Box::new(move |cursor: u64| {
        if cursor == 0
            && let Some(rx) = release_rx.lock().take()
        {
            parked_tx.send(()).unwrap();
            rx.recv().unwrap();
        }
    }));
    db.spawn_fulltext_builder_for_test();
    parked_rx.recv_timeout(BUILD_TIMEOUT).expect("builder reached its first chunk");

    let core = db.core_weak_for_test();
    let dropper = std::thread::spawn(move || drop(db)); // the last handle
    std::thread::sleep(std::time::Duration::from_millis(100));
    assert!(!dropper.is_finished(), "drop returned while the builder still held the database");
    release_tx.send(()).unwrap();
    dropper.join().unwrap();
    assert!(core.upgrade().is_none(), "database state outlived the last handle's drop");

    // Reopen at once: no DataDirLocked; the stopped build resumes from its marker.
    let db = open_sdl(&dir, SCHEMA);
    let deadline = std::time::Instant::now() + BUILD_TIMEOUT;
    while state_of(&db, "title") != crate::fulltext::BuildState::Built {
        assert!(std::time::Instant::now() < deadline, "resumed build never finished");
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
}

/// A delete / set-to-null / rewrite racing the first backfill chunk from
/// another thread: the writer blocks on the maintenance lock until the chunk
/// has committed (proven by observing the chunk's rows before its own write
/// lands), then its write undoes the chunk's rows for that object — the final
/// index equals a clean build of the final state, and no user write fails.
#[test]
fn deletes_and_null_sets_racing_a_backfill_chunk_never_fail_or_resurrect() {
    let rows = sample_rows(700);
    let dir = TempDir::new().unwrap();
    {
        let db = open_sdl(&dir, SCHEMA_WITHOUT_TITLE_INDEX);
        let batch: Vec<(u64, FieldMap)> = rows
            .iter()
            .map(|(id, title, tag)| {
                let mut f = fields(&[("body", s("b")), ("tag", s(tag)), ("n", Value::I64(1))]);
                if let Some(t) = title {
                    f.insert("title".into(), s(t));
                }
                (*id, f)
            })
            .collect();
        db.restore_objects("Note", batch, true).unwrap();
    }
    let db = open_no_build(&dir, SCHEMA);
    assert_eq!(state_of(&db, "title"), crate::fulltext::BuildState::Building);
    // Racing the first chunk (ids 1..=512) from another thread: delete 300,
    // null 301, rewrite 302. The hook fires while the chunk HOLDS the
    // maintenance lock, so the racer's first write parks until the chunk
    // commits; the hook only waits for the racer to have started.
    let racer_handle: std::sync::Arc<parking_lot::Mutex<Option<std::thread::JoinHandle<bool>>>> =
        std::sync::Arc::new(parking_lot::Mutex::new(None));
    {
        let racer = std::sync::Arc::clone(&db);
        let holder = std::sync::Arc::clone(&racer_handle);
        let mut fired = false;
        *db.fulltext_builder_test_hook() = Some(Box::new(move |cursor: u64| {
            if fired || cursor != 0 {
                return;
            }
            fired = true;
            let racer = std::sync::Arc::clone(&racer);
            let (started_tx, started_rx) = std::sync::mpsc::channel::<()>();
            *holder.lock() = Some(std::thread::spawn(move || {
                let type_id = racer.type_ids()["Note"];
                let field_id = racer.field_ids()["Note.title"];
                started_tx.send(()).unwrap();
                // Blocks on the maintenance lock until the chunk commits.
                racer.delete("Note", 300).unwrap();
                // Proof the delete ran AFTER the chunk: its neighbours' `l:`
                // rows (written by that chunk) are visible now.
                let snap = racer.storage().read_snapshot();
                let neighbours_indexed = racer
                    .storage()
                    .get_at(&snap, &FulltextKeys::new(FulltextLayout::CURRENT, type_id, field_id, 0).doc(299))
                    .unwrap()
                    .is_some();
                racer.update("Note", 301, fields(&[("title", Value::Null)])).unwrap();
                racer.update("Note", 302, fields(&[("title", s("rewritten after chunk"))])).unwrap();
                neighbours_indexed
            }));
            started_rx.recv().unwrap();
            // Let the racer reach (and park on) the lock this chunk holds.
            std::thread::sleep(std::time::Duration::from_millis(50));
        }));
    }
    db.run_fulltext_tasks_inline();
    assert_eq!(state_of(&db, "title"), crate::fulltext::BuildState::Built);
    assert_eq!(db.fulltext_tasks_failed(), 0);
    let waited_for_chunk = racer_handle.lock().take().unwrap().join().unwrap();
    assert!(waited_for_chunk, "the racing writer must have waited for the chunk to commit");

    // Expected final state = rows minus 300, 301 nulled, 302 rewritten.
    let mut expected: Vec<(u64, Option<String>, String)> =
        rows.iter().filter(|(id, _, _)| *id != 300).cloned().collect();
    for r in expected.iter_mut() {
        if r.0 == 301 {
            r.1 = None;
        }
        if r.0 == 302 {
            r.1 = Some("rewritten after chunk".into());
        }
    }
    let borrowed: Vec<(u64, Option<&str>, &str)> =
        expected.iter().map(|(i, t, g)| (*i, t.as_deref(), g.as_str())).collect();
    let (_cdir, clean) = clean_build(SCHEMA, &borrowed);
    assert_eq!(raw_rows(&db, "title"), raw_rows(&clean, "title"));
    assert_eq!(stats(&db, "title"), stats(&clean, "title"));
    // 300's and 301's old titles are gone; 302 is findable by its new text only.
    assert!(ids(&db, "title", "+invoice +300", 10).is_empty());
    assert!(ids(&db, "title", "+invoice +301", 10).is_empty());
    assert!(ids(&db, "title", "+invoice +302", 10).is_empty());
    assert_eq!(ids(&db, "title", "+rewritten +chunk", 10), vec![302]);
    assert_eq!(scored(&db, "title", "invoice"), scored(&clean, "title", "invoice"));
}

#[test]
fn status_lists_a_removed_field_as_dropping_until_swept() {
    let dir = TempDir::new().unwrap();
    let field_id = {
        let db = open(&dir);
        for i in 0..20 {
            note(&db, &format!("gone {i}"), "b", &format!("t{i}"));
        }
        db.field_ids()["Note.title"]
    };
    let db = open_no_build(&dir, SCHEMA_WITHOUT_TITLE_INDEX);
    let st = db.fulltext_status();
    let dropping = st
        .iter()
        .find(|s| s.state == crate::fulltext::BuildState::Dropping)
        .expect("removed field shows as dropping");
    assert_eq!(dropping.name, format!("Note.field#{field_id}"));
    assert_eq!(st.iter().filter(|s| s.name == "Note.body").count(), 1);
    drop(db);
    let db = open_sdl(&dir, SCHEMA_WITHOUT_TITLE_INDEX);
    assert!(db.wait_for_fulltext_builds(BUILD_TIMEOUT));
    assert!(db.fulltext_status().iter().all(|s| s.state == crate::fulltext::BuildState::Built));
    assert_eq!(raw_rows(&db, "title"), (0, 0));
}
