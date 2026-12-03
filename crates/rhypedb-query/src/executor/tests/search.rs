use super::*;
use crate::executor::search::{
    resolve_search, resolve_similar_defaults, ResolvedSearch, MAX_VECTOR_SEARCH_POOL,
};

#[test]
fn resolve_similar_defaults_precedence() {
    // Omitted in the query -> the server-wide default fills in.
    assert_eq!(
        resolve_similar_defaults(None, None, Some(128), Some(40)),
        (Some(128), Some(40))
    );
    // An explicit per-query value always wins over the default.
    assert_eq!(
        resolve_similar_defaults(Some(256), Some(64), Some(128), Some(40)),
        (Some(256), Some(64))
    );
    // `rerank: 0` is an EXPLICIT "off" and must NOT be replaced by a default.
    assert_eq!(
        resolve_similar_defaults(None, Some(0), Some(128), Some(40)),
        (Some(128), Some(0))
    );
    // No default configured -> the query is unchanged (engine heuristics apply).
    assert_eq!(
        resolve_similar_defaults(None, None, None, None),
        (None, None)
    );
    // Mixed: ef explicit, rerank defaulted.
    assert_eq!(
        resolve_similar_defaults(Some(300), None, Some(128), Some(40)),
        (Some(300), Some(40))
    );
}

/// Deterministic proof that the server-wide defaults actually FLOW INTO the
/// resolved HNSW parameters (the part a recall-based test can't show, because
/// HNSW construction and the quantizer rotation are both non-deterministic).
#[test]
fn resolve_search_applies_defaults_and_clamps() {
    // Global (unrestricted), no query params, no defaults: the engine's own
    // heuristic ef (k.max(50) = 50), pool = k, no rerank.
    assert_eq!(
        resolve_search(None, None, None, None, 1, false),
        ResolvedSearch { search_k: 1, ef: 50, exact_rescore: false }
    );
    // A server `RHYPEDB_EF` default REACHES the resolved ef — 200, not the
    // heuristic 50. This is exactly what would NOT happen if run_similar
    // failed to thread the default through.
    assert_eq!(
        resolve_search(None, None, Some(200), None, 1, false),
        ResolvedSearch { search_k: 1, ef: 200, exact_rescore: false }
    );
    // A server `RHYPEDB_RERANK` default turns rerank ON and grows the pool to
    // at least the rerank size (ef stays at the heuristic, floored to search_k).
    assert_eq!(
        resolve_search(None, None, None, Some(10), 1, false),
        ResolvedSearch { search_k: 10, ef: 50, exact_rescore: true }
    );
    // An explicit per-query value wins over BOTH defaults; `rerank: 0` is an
    // explicit "off" that the default must not resurrect.
    assert_eq!(
        resolve_search(Some(7), Some(0), Some(200), Some(10), 5, false),
        ResolvedSearch { search_k: 5, ef: 7, exact_rescore: false }
    );
    // Restricted (post-filter) path: over-fetch base_k = 4*k, heuristic ef =
    // max(2*search_k, 64); the default ef still flows in and floors to search_k.
    assert_eq!(
        resolve_search(None, None, Some(200), None, 2, true),
        ResolvedSearch { search_k: 8, ef: 200, exact_rescore: false }
    );
    // Safety cap: a default far above MAX_VECTOR_SEARCH_POOL is clamped (so a
    // server-wide default can't exhaust a small VM any more than a per-query
    // value could).
    assert_eq!(
        resolve_search(None, None, Some(1_000_000), Some(1_000_000), 1, false),
        ResolvedSearch {
            search_k: MAX_VECTOR_SEARCH_POOL,
            ef: MAX_VECTOR_SEARCH_POOL,
            exact_rescore: true
        }
    );
}

/// End-to-end smoke that the full defaults path — `ExecContext` defaults →
/// `execute()` → `run_similar` → `search_vector` → materialize — runs and
/// returns the correct exact match with the defaults set. The deterministic
/// proof that the defaults change the *resolved parameters* lives in
/// `resolve_search_applies_defaults_and_clamps`; this test guards the wiring
/// end-to-end (no panic / type error) over a real index. Uses a
/// bring-your-own `Vector` field so no embed model is needed.
#[test]
fn similar_query_executes_with_server_defaults_set() {
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(
        r#"
            type Doc {
                title: String
                v: Vector<4>
            }
            "#,
    )
    .unwrap();
    let db = Database::open(schema.clone(), dir.path()).unwrap();

    let vectorizer = Vectorizer::new(
        std::sync::Arc::clone(db.storage()),
        schema,
        db.type_ids().clone(),
        db.field_ids().clone(),
    )
    .unwrap();

    // Four orthonormal vectors, one per Doc.
    let basis = [
        [1.0f32, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let mut ids = Vec::new();
    for (i, vec) in basis.iter().enumerate() {
        let mut f = FieldMap::new();
        f.insert("title".into(), Value::String(format!("doc-{i}")));
        let obj = db.create("Doc", f).unwrap();
        vectorizer.ingest_vector("Doc", obj.id, "v", vec).unwrap();
        ids.push(obj.id);
    }

    // Query equals the second basis vector -> Doc #1 is the unique nearest.
    let q = parse_query("Doc.similar(.v, [0.0, 1.0, 0.0, 0.0], k: 1)").unwrap();
    let top_id = |ctx: &ExecContext<'_>| match execute(ctx, &q).unwrap() {
        QueryOutput::Scored(rows) => {
            assert_eq!(rows.len(), 1);
            // The score is the index's (quantized) distance estimate for the
            // nearest neighbour — finite, and small for an exact match.
            assert!(rows[0].1.score.is_finite() && rows[0].1.score < 0.5, "{}", rows[0].1.score);
            assert_eq!(rows[0].1.rerank_score, None, "no cross-encoder configured");
            rows[0].0.id
        }
        other => panic!("expected Scored, got {other:?}"),
    };

    // No defaults: engine heuristics; explicit defaults via the context.
    let mut ctx = ExecContext::new(&db, Some(&vectorizer));
    let baseline = top_id(&ctx);
    ctx.default_ef = Some(200);
    ctx.default_rerank = Some(10);
    let with_defaults = top_id(&ctx);

    assert_eq!(baseline, ids[1]);
    assert_eq!(with_defaults, ids[1]);
}

#[test]
fn similar_on_empty_filtered_set_returns_empty() {
    // A filter that matches nothing before .similar() yields an empty
    // result and must NOT require a vectorizer or trigger a wrong-type
    // index lookup (the empty candidate set short-circuits first).
    let dir = tempfile::tempdir().unwrap();
    let db = product_db(dir.path());
    let ctx = ExecContext::new(&db, None);
    execute(
        &ctx,
        &parse_query(
            r#"Product.create({ name: "a", price: 1.0, big: 1, rating: 1, delta: 0 })"#,
        )
        .unwrap(),
    )
    .unwrap();

    let q = parse_query(r#"Product.filter(.rating > 9999).similar(.name, "x", k: 5)"#).unwrap();
    match execute(&ctx, &q).unwrap() {
        QueryOutput::Scored(o) => assert!(o.is_empty()),
        other => panic!("expected empty Scored, got {other:?}"),
    }
}

fn scored_ids(out: QueryOutput) -> Vec<(u64, f32)> {
    match out {
        QueryOutput::Scored(rows) => rows.into_iter().map(|(o, s)| (o.id, s.score)).collect(),
        other => panic!("expected Scored, got {other:?}"),
    }
}

#[test]
fn matches_step_ranks_over_fulltext_fields_end_to_end() {
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(
        r#"
            type Author { name: String  posts: [Post] @inverse(Post.author) }
            type Post {
                title: String @fulltext
                body: String @fulltext(positions: false)
                published: Bool
                author: Author
            }
            "#,
    )
    .unwrap();
    let db = Database::open(schema, dir.path()).unwrap();
    let ctx = ExecContext::new(&db, None);
    let run = |q: &str| execute(&ctx, &parse_query(q).unwrap());
    let single_id = |out: QueryOutput| match out {
        QueryOutput::Single(o) => o.id,
        other => panic!("expected Single, got {other:?}"),
    };

    let alice = single_id(run(r#"Author.create({ name: "alice" })"#).unwrap());
    let bob = single_id(run(r#"Author.create({ name: "bob" })"#).unwrap());
    let p1 = single_id(
        run(&format!(
            r#"Post.create({{ title: "Invoice 4471 draft", body: "pay the invoice", published: true, author: {alice} }})"#
        ))
        .unwrap(),
    );
    let p2 = single_id(
        run(&format!(
            r#"Post.create({{ title: "invoice invoice run", body: "milk", published: false, author: {alice} }})"#
        ))
        .unwrap(),
    );
    let p3 = single_id(
        run(&format!(
            r#"Post.create({{ title: "groceries", body: "the invoice", published: true, author: {bob} }})"#
        ))
        .unwrap(),
    );

    // Bare global search: ranked, scored, k honored.
    let rows = scored_ids(run(r#"Post.matches(.title, "invoice", k: 10)"#).unwrap());
    assert_eq!(rows.iter().map(|r| r.0).collect::<Vec<_>>(), vec![p2, p1]);
    assert!(rows[0].1 > rows[1].1 && rows[1].1 > 0.0);
    assert_eq!(scored_ids(run(r#"Post.matches(.title, "invoice", k: 1)"#).unwrap()).len(), 1);

    // After a filter: the candidate set is restricted BEFORE the top-k cut.
    let rows = scored_ids(
        run(r#"Post.filter(.published == true).matches(.title, "invoice", k: 1)"#).unwrap(),
    );
    assert_eq!(rows.iter().map(|r| r.0).collect::<Vec<_>>(), vec![p1]);

    // After a traversal: only bob's posts are candidates (p3), even though
    // alice's p1 would outrank it globally.
    let rows = scored_ids(
        run(&format!(r#"Author.get({bob}).posts.matches(.body, "invoice", k: 5)"#)).unwrap(),
    );
    assert_eq!(rows.iter().map(|r| r.0).collect::<Vec<_>>(), vec![p3]);
    let rows = scored_ids(
        run(&format!(r#"Author.get({alice}).posts.matches(.body, "invoice", k: 5)"#)).unwrap(),
    );
    assert_eq!(rows.iter().map(|r| r.0).collect::<Vec<_>>(), vec![p1]);

    // Required term + phrase (title stores positions), OR semantics.
    assert_eq!(
        scored_ids(run(r#"Post.matches(.title, "+invoice +draft", k: 5)"#).unwrap())
            .iter()
            .map(|r| r.0)
            .collect::<Vec<_>>(),
        vec![p1]
    );
    assert_eq!(
        scored_ids(run(r#"Post.matches(.title, "\"invoice run\"", k: 5)"#).unwrap())
            .iter()
            .map(|r| r.0)
            .collect::<Vec<_>>(),
        vec![p2]
    );
    let mut any: Vec<u64> = scored_ids(run(r#"Post.matches(.title, "groceries draft", k: 5)"#).unwrap())
        .iter()
        .map(|r| r.0)
        .collect();
    any.sort_unstable();
    assert_eq!(any, vec![p1, p3]);

    // Downstream steps keep rank + score: filter / limit / offset.
    let rows = scored_ids(
        run(r#"Post.matches(.title, "invoice", k: 10).filter(.published == true)"#).unwrap(),
    );
    assert_eq!(rows.iter().map(|r| r.0).collect::<Vec<_>>(), vec![p1]);
    let all = scored_ids(run(r#"Post.matches(.title, "invoice", k: 10)"#).unwrap());
    let limited = scored_ids(run(r#"Post.matches(.title, "invoice", k: 10).limit(1)"#).unwrap());
    assert_eq!(limited, vec![all[0]]);
    let offset = scored_ids(run(r#"Post.matches(.title, "invoice", k: 10).offset(1)"#).unwrap());
    assert_eq!(offset, vec![all[1]]);
    // A traversal after the ranked step collapses to plain objects.
    match run(r#"Post.matches(.title, "invoice", k: 10).author"#).unwrap() {
        QueryOutput::Objects(objs) => assert_eq!(objs.len(), 1, "one distinct author"),
        other => panic!("expected Objects, got {other:?}"),
    }

    // Errors are loud: not @fulltext, phrase on positions:false, empty
    // query, unknown field.
    for q in [
        r#"Post.matches(.published, "x", k: 5)"#,
        r#"Post.matches(.body, "\"the invoice\"", k: 5)"#,
        r#"Post.matches(.title, "...", k: 5)"#,
        r#"Post.matches(.nosuch, "x", k: 5)"#,
        r#"Author.matches(.name, "alice", k: 5)"#,
    ] {
        assert!(run(q).is_err(), "{q}");
    }
    // An emptied pipeline short-circuits without touching the index.
    assert!(scored_ids(run(r#"Post.filter(.published == 42).matches(.title, "invoice", k: 5)"#).unwrap()).is_empty());

    // Updating / deleting is reflected immediately.
    run(&format!(r#"Post.get({p2}).update({{ title: "nothing here" }})"#)).unwrap();
    assert_eq!(
        scored_ids(run(r#"Post.matches(.title, "invoice", k: 10)"#).unwrap()).len(),
        1
    );
    run(&format!(r#"Post.get({p1}).delete()"#)).unwrap();
    assert!(scored_ids(run(r#"Post.matches(.title, "invoice", k: 10)"#).unwrap()).is_empty());
}

#[test]
fn matches_step_passes_prefix_terms_and_english_analyzer_through() {
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(
        r#"
            type Post {
                title: String @fulltext(analyzer: "english")
                body: String @fulltext
            }
            "#,
    )
    .unwrap();
    let db = Database::open(schema, dir.path()).unwrap();
    let ctx = ExecContext::new(&db, None);
    let run = |q: &str| execute(&ctx, &parse_query(q).unwrap());
    let single_id = |out: QueryOutput| match out {
        QueryOutput::Single(o) => o.id,
        other => panic!("expected Single, got {other:?}"),
    };
    let p1 = single_id(run(r#"Post.create({ title: "the security cameras", body: "camera" })"#).unwrap());
    let p2 = single_id(run(r#"Post.create({ title: "a campaign", body: "campaign trail" })"#).unwrap());
    let p3 = single_id(run(r#"Post.create({ title: "calm seas", body: "calm" })"#).unwrap());
    let ids = |out| scored_ids(out).into_iter().map(|r| r.0).collect::<Vec<u64>>();
    let plain_ids = |out: QueryOutput| match out {
        QueryOutput::Objects(v) => v.into_iter().map(|o| o.id).collect::<Vec<u64>>(),
        other => panic!("expected Objects, got {other:?}"),
    };

    // english: inflections match; the phrase stems both sides.
    assert_eq!(ids(run(r#"Post.matches(.title, "camera", k: 10)"#).unwrap()), vec![p1]);
    assert_eq!(ids(run(r#"Post.matches(.title, "\"security camera\"", k: 10)"#).unwrap()), vec![p1]);
    // `.contains` stays literal (and unscored) on the same field.
    assert_eq!(plain_ids(run(r#"Post.filter(.title.contains("camera"))"#).unwrap()), vec![p1]);
    assert_eq!(plain_ids(run(r#"Post.filter(.title.contains("cameras"))"#).unwrap()), vec![p1]);
    assert!(plain_ids(run(r#"Post.filter(.title.contains("Camera"))"#).unwrap()).is_empty());
    // Prefix terms pass through the QL string literal untouched.
    let mut got = ids(run(r#"Post.matches(.body, "cam*", k: 10)"#).unwrap());
    got.sort_unstable();
    assert_eq!(got, vec![p1, p2]);
    assert_eq!(ids(run(r#"Post.matches(.body, "ca*", k: 10)"#).unwrap()).len(), 3);
    assert_eq!(ids(run(r#"Post.matches(.title, "+cam* +campaign", k: 10)"#).unwrap()), vec![p2]);
    let _ = p3;
    // Syntax errors are query errors carrying the engine's message.
    let err = run(r#"Post.matches(.body, "c*", k: 10)"#).unwrap_err().to_string();
    assert!(err.contains("too short"), "{err}");
    let err = run(r#"Post.matches(.body, "\"cam* trail\"", k: 10)"#).unwrap_err().to_string();
    assert!(err.contains("inside a phrase"), "{err}");
}

#[test]
fn matches_step_is_governed_by_k_clamp_and_posting_budget() {
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(r#"type Post { title: String @fulltext }"#).unwrap();
    let db = Database::open(schema, dir.path()).unwrap();
    for i in 0..6 {
        let mut f = FieldMap::new();
        f.insert("title".into(), Value::String(format!("term number {i}")));
        db.create("Post", f).unwrap();
    }
    // max_limit clamps k.
    let limits = crate::governor::GovernorLimits {
        max_limit: 2,
        ..crate::governor::GovernorLimits::UNLIMITED
    };
    let ctx = gov_ctx(&db, limits);
    let q = parse_query(r#"Post.matches(.title, "term", k: 100)"#).unwrap();
    assert_eq!(scored_ids(execute(&ctx, &q).unwrap()).len(), 2);
    // Every posting examined (6 for `term`) AND every clause's walk over
    // them (6 more) is charged against the row budget.
    let budget = |max_rows_scanned| {
        gov_ctx(
            &db,
            crate::governor::GovernorLimits {
                max_rows_scanned,
                ..crate::governor::GovernorLimits::UNLIMITED
            },
        )
    };
    for over in [5, 11] {
        let err = execute(&budget(over), &q).unwrap_err();
        // The refusal names the configured cap, never the remaining budget
        // (which would disclose how many rows earlier steps examined).
        assert!(
            matches!(&err, QueryError::ResourceLimitExceeded(m) if m.contains(&format!("more than {over} rows"))),
            "{err}"
        );
    }
    assert_eq!(scored_ids(execute(&budget(12), &q).unwrap()).len(), 6);
    // A phrase repeating one word is charged per repeat, not once, plus its position walk:
    // postings 6 + decoded positions 6, walks 3 × 6, position walk Σtf₀ 6 × 2 = 42.
    let repeated = parse_query(r#"Post.matches(.title, "\"term term term\"", k: 5)"#).unwrap();
    assert!(matches!(execute(&budget(41), &repeated), Err(QueryError::ResourceLimitExceeded(_))));
    assert!(execute(&budget(42), &repeated).is_ok());
}

#[test]
fn fulltext_writes_are_charged_per_analyzed_word() {
    let dir = tempfile::tempdir().unwrap();
    let schema = rhypedb_schema::parser::parse_schema(
        "type Post { title: String @fulltext  note: String }",
    )
    .unwrap();
    let db = Database::open(schema, dir.path()).unwrap();
    let limits = crate::governor::GovernorLimits {
        max_rows_scanned: 100,
        ..crate::governor::GovernorLimits::DEFAULT
    };
    let run = |q: &str| {
        let mut ctx = ExecContext::new(&db, None);
        ctx.governor = Governor::new(limits, rhypedb_engine::time::Instant::now());
        execute(&ctx, &crate::parser::parse_query(q).unwrap())
    };
    let words = |n: usize| vec!["w"; n].join(" ");
    // Under the budget: indexed. Over it: refused before the write.
    assert!(run(&format!(r#"Post.create({{ title: "{}" }})"#, words(90))).is_ok());
    let err = run(&format!(r#"Post.create({{ title: "{}" }})"#, words(150))).unwrap_err();
    assert!(matches!(err, QueryError::ResourceLimitExceeded(_)), "{err}");
    // A non-@fulltext field costs nothing extra.
    assert!(run(&format!(r#"Post.create({{ note: "{}" }})"#, words(150))).is_ok());
    // A batch sums its rows' words; an update multiplies by rows touched.
    let batch = format!(r#"Post.create_batch([{{ title: "{0}" }}, {{ title: "{0}" }}])"#, words(60));
    assert!(matches!(run(&batch), Err(QueryError::ResourceLimitExceeded(_))));
    assert!(run(r#"Post.filter(.title == "w").update({ title: "a b" })"#).is_ok());
    let n = match run("Post").unwrap() {
        QueryOutput::Objects(o) => o.len(),
        other => panic!("{other:?}"),
    };
    assert_eq!(n, 2, "the refused create and batch wrote nothing");
}
