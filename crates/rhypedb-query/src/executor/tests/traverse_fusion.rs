use super::*;

#[test]
fn execute_traverse() {
    let dir = tempfile::tempdir().unwrap();
    let db = test_db(dir.path());

    let alice = create_user(&db, "Alice", 25);
    let bob = create_user(&db, "Bob", 30);
    db.link("User", alice.id, "friends", bob.id, None)
        .unwrap();

    let q = parse_query(&format!("User.get({}).friends", alice.id)).unwrap();
    let result = execute(&ExecContext::new(&db, None), &q).unwrap();

    match result {
        QueryOutput::Objects(mut objs) => {
            assert_eq!(objs.len(), 1);
            // Terminal materialize uses `get_many_lazy` — the wire path
            // would emit `raw_fields` directly. Direct in-memory readers
            // call `ensure_fields_deserialized` to populate `fields`.
            objs[0].ensure_fields_deserialized();
            assert_eq!(
                objs[0].fields.get("name"),
                Some(&Value::String("Bob".into()))
            );
        }
        _ => panic!("expected Objects"),
    }
}

#[test]
fn fusion_returns_fresh_target_after_second_degree_update() {
    // End-to-end: bench-shape graph (User ↔ Rating ↔ Movie) and a 2-hop
    // covered fusion. The rev_edge on Movie's side embeds User's
    // serialized fields as `user__cover` plus a `user__cover_v` stamp.
    // Updating User.name afterwards bumps the per-object generation
    // counter; the next time we run the 2-hop fusion query, the
    // executor's `<field>__cover_v` vs `db.object_version(...)` check
    // detects mismatch and falls through to a fresh LSM probe via
    // `get_many_lazy`. The returned User must reflect the new name.
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(
        r#"
            type User {
                name: String
                ratings: [Rating] @inverse(Rating.user)
            }

            type Movie {
                title: String
                ratings: [Rating] @inverse(Rating.movie)
            }

            type Rating {
                stars: u32
                user: User
                movie: Movie
            }
            "#,
    )
    .unwrap();
    let db = Database::open(schema, dir.path()).unwrap();

    let mut uf = FieldMap::new();
    uf.insert("name".into(), Value::String("Alice".into()));
    let alice = db.create("User", uf).unwrap();

    let mut mf = FieldMap::new();
    mf.insert("title".into(), Value::String("Aliens".into()));
    let movie = db.create("Movie", mf).unwrap();

    let mut rf = FieldMap::new();
    rf.insert("stars".into(), Value::U32(5));
    let rating = db.create("Rating", rf).unwrap();

    db.link("Rating", rating.id, "user", alice.id, None).unwrap();
    db.link("Rating", rating.id, "movie", movie.id, None).unwrap();

    // Baseline: fusion should return Alice as-is via the fast covered
    // path (no LSM probe).
    let q = parse_query(&format!(
        "Movie.get({}).ratings.user",
        movie.id
    ))
    .unwrap();
    let result = execute(&ExecContext::new(&db, None), &q).unwrap();
    let objs = match result {
        QueryOutput::Objects(objs) => objs,
        other => panic!("expected Objects, got {other:?}"),
    };
    assert_eq!(objs.len(), 1);
    let mut returned = objs.into_iter().next().unwrap();
    returned.ensure_fields_deserialized();
    assert_eq!(
        returned.fields.get("name"),
        Some(&Value::String("Alice".into()))
    );

    // Mutate Alice. The rev_edge on Movie's side still carries her
    // old serialized blob — only the per-object generation moves.
    let mut upd = FieldMap::new();
    upd.insert("name".into(), Value::String("Renamed".into()));
    db.update("User", alice.id, upd).unwrap();

    // Re-run the same fusion. Cover_v < live counter, so the executor
    // routes Alice through `get_many_lazy` instead of using the stale
    // cover — the returned name must be the post-update value.
    let q = parse_query(&format!(
        "Movie.get({}).ratings.user",
        movie.id
    ))
    .unwrap();
    let result = execute(&ExecContext::new(&db, None), &q).unwrap();
    let objs = match result {
        QueryOutput::Objects(objs) => objs,
        other => panic!("expected Objects, got {other:?}"),
    };
    assert_eq!(objs.len(), 1);
    let mut returned = objs.into_iter().next().unwrap();
    returned.ensure_fields_deserialized();
    assert_eq!(
        returned.fields.get("name"),
        Some(&Value::String("Renamed".into())),
        "fusion must fall through to a fresh probe when the embedded \
             cover_v is stale relative to the live generation counter"
    );
}

#[test]
fn fusion_drops_target_deleted_without_prior_update() {
    // Phantom-read regression: a target that is CREATED-but-NEVER-UPDATED
    // gets `<field>__cover_v = object_version(target) = 0`. If that target
    // is then DELETED, `object_version` still returns 0 (no counter entry),
    // so the executor's `embedded_v == live_v` staleness check sees `0 == 0`
    // and treats the stale cover as fresh — serving the deleted object
    // straight from the embedded blob, with no LSM probe to catch the
    // deletion. The deleted target must NOT appear in results.
    //
    // `Rating.user @on_delete(remove)` lets us delete the User while the
    // Movie-side rev_edge that embeds `user__cover` survives — that
    // surviving cover is exactly what could phantom the deleted user.
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(
        r#"
            type User {
                name: String
                ratings: [Rating] @inverse(Rating.user)
            }

            type Movie {
                title: String
                ratings: [Rating] @inverse(Rating.movie)
            }

            type Rating {
                stars: u32
                user: User @on_delete(remove)
                movie: Movie
            }
            "#,
    )
    .unwrap();
    let db = Database::open(schema, dir.path()).unwrap();

    let mut uf = FieldMap::new();
    uf.insert("name".into(), Value::String("Alice".into()));
    let alice = db.create("User", uf).unwrap();

    let mut mf = FieldMap::new();
    mf.insert("title".into(), Value::String("Aliens".into()));
    let movie = db.create("Movie", mf).unwrap();

    let mut rf = FieldMap::new();
    rf.insert("stars".into(), Value::U32(5));
    let rating = db.create("Rating", rf).unwrap();

    db.link("Rating", rating.id, "user", alice.id, None).unwrap();
    db.link("Rating", rating.id, "movie", movie.id, None).unwrap();

    // Born-at-1: a live, never-updated object reads generation >= 1, so
    // generation 0 is reserved for "absent" (never-created or deleted).
    assert_eq!(db.object_version("User", alice.id), 1);

    // Baseline fusion returns Alice from the fresh cover.
    let q = parse_query(&format!("Movie.get({}).ratings.user", movie.id)).unwrap();
    let result = execute(&ExecContext::new(&db, None), &q).unwrap();
    assert!(
        matches!(&result, QueryOutput::Objects(o) if o.len() == 1),
        "baseline: expected 1 user, got {result:?}"
    );

    // Delete Alice (never updated). Rating.user is @on_delete(remove), so
    // the Rating survives and the Movie-side rev_edge keeps user__cover.
    db.delete("User", alice.id).unwrap();
    assert!(
        db.get("User", alice.id).is_err(),
        "Alice must be gone from the LSM after delete"
    );

    // Re-run the fusion. A deleted object must never surface.
    let q = parse_query(&format!("Movie.get({}).ratings.user", movie.id)).unwrap();
    let result = execute(&ExecContext::new(&db, None), &q).unwrap();
    let objs = match result {
        QueryOutput::Objects(objs) => objs,
        other => panic!("expected Objects, got {other:?}"),
    };
    assert!(
        objs.is_empty(),
        "deleted user surfaced as a phantom via a stale cover (cover_v 0 == live 0): {:?}",
        objs.into_iter()
            .map(|mut o| {
                o.ensure_fields_deserialized();
                o.fields.get("name").cloned()
            })
            .collect::<Vec<_>>()
    );
}

#[test]
fn fusion_phantom_stays_closed_across_restart() {
    // The born bit is no longer a persisted `g:` key — it is reconstructed
    // at open() from the `o:*` object scan. This proves dropping that key
    // does not reintroduce the never-updated-then-deleted phantom across a
    // restart: a deleted target's `o:` key is gone, so the reopen scan
    // never re-seeds its generation, `object_version` reads 0, and the
    // surviving Movie-side `user__cover` is rejected.
    let dir = tempfile::tempdir().unwrap();
    let schema_text = r#"
            type User {
                name: String
                ratings: [Rating] @inverse(Rating.user)
            }
            type Movie {
                title: String
                ratings: [Rating] @inverse(Rating.movie)
            }
            type Rating {
                stars: u32
                user: User @on_delete(remove)
                movie: Movie
            }
        "#;

    let (alice_id, movie_id) = {
        let db = Database::open(parse_schema(schema_text).unwrap(), dir.path()).unwrap();
        let mut uf = FieldMap::new();
        uf.insert("name".into(), Value::String("Alice".into()));
        let alice = db.create("User", uf).unwrap();
        let mut mf = FieldMap::new();
        mf.insert("title".into(), Value::String("Aliens".into()));
        let movie = db.create("Movie", mf).unwrap();
        let mut rf = FieldMap::new();
        rf.insert("stars".into(), Value::U32(5));
        let rating = db.create("Rating", rf).unwrap();
        db.link("Rating", rating.id, "user", alice.id, None).unwrap();
        db.link("Rating", rating.id, "movie", movie.id, None).unwrap();
        // Delete Alice (never updated) while the Movie-side cover survives.
        db.delete("User", alice.id).unwrap();
        (alice.id, movie.id)
    };

    // Reopen: version_counters is rebuilt from disk (o:* seed + g:* override).
    let db = Database::open(parse_schema(schema_text).unwrap(), dir.path()).unwrap();
    assert_eq!(
        db.object_version("User", alice_id),
        0,
        "deleted target must read generation 0 after restart (not re-seeded)"
    );

    let q = parse_query(&format!("Movie.get({movie_id}).ratings.user")).unwrap();
    let result = execute(&ExecContext::new(&db, None), &q).unwrap();
    let objs = match result {
        QueryOutput::Objects(objs) => objs,
        other => panic!("expected Objects, got {other:?}"),
    };
    assert!(
        objs.is_empty(),
        "deleted user phantomed via a stale cover after restart: {:?}",
        objs.into_iter()
            .map(|mut o| {
                o.ensure_fields_deserialized();
                o.fields.get("name").cloned()
            })
            .collect::<Vec<_>>()
    );
}

#[test]
fn fusion_drops_nested_3hop_target_deleted_without_prior_update() {
    // Same phantom, one level deeper: the deleted target sits in a NESTED
    // 3-hop cover (`director__cover` embedded inside `movie__cover`). The
    // nested read reuses the same guarded fusion loop, so a never-updated
    // Director that is deleted must not surface through the nested cover.
    // `Movie.director @on_delete(remove)` lets us delete the Director while
    // the Movie (and the rev_edge carrying the nested cover) survives.
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(
        r#"
            type Director {
                name: String
            }
            type Movie {
                title: String
                director: Director @on_delete(remove)
                ratings: [Rating] @inverse(Rating.movie)
            }
            type User {
                name: String
                ratings: [Rating] @inverse(Rating.user)
            }
            type Rating {
                stars: u32
                user: User
                movie: Movie
            }
            "#,
    )
    .unwrap();
    let db = Database::open(schema, dir.path()).unwrap();

    let mut df = FieldMap::new();
    df.insert("name".into(), Value::String("Scott".into()));
    let director = db.create("Director", df).unwrap();
    let mut mf = FieldMap::new();
    mf.insert("title".into(), Value::String("Alien".into()));
    mf.insert("director".into(), Value::U64(director.id));
    let movie = db.create("Movie", mf).unwrap();
    let mut uf = FieldMap::new();
    uf.insert("name".into(), Value::String("Alice".into()));
    let user = db.create("User", uf).unwrap();
    let mut rf = FieldMap::new();
    rf.insert("stars".into(), Value::U32(5));
    rf.insert("user".into(), Value::U64(user.id));
    rf.insert("movie".into(), Value::U64(movie.id));
    db.create("Rating", rf).unwrap();

    // Baseline: the 3-hop fusion resolves the director.
    let q = parse_query(&format!("User.get({}).ratings.movie.director", user.id)).unwrap();
    let result = execute(&ExecContext::new(&db, None), &q).unwrap();
    assert!(
        matches!(&result, QueryOutput::Objects(o) if o.len() == 1),
        "baseline: expected 1 director, got {result:?}"
    );

    // Delete the never-updated Director; Movie survives (remove policy),
    // so the nested director__cover (cover_v == 1) lingers in the rev_edge.
    db.delete("Director", director.id).unwrap();

    let q = parse_query(&format!("User.get({}).ratings.movie.director", user.id)).unwrap();
    let result = execute(&ExecContext::new(&db, None), &q).unwrap();
    let objs = match result {
        QueryOutput::Objects(objs) => objs,
        other => panic!("expected Objects, got {other:?}"),
    };
    assert!(
        objs.is_empty(),
        "deleted director surfaced as a phantom via a stale NESTED 3-hop cover: {:?}",
        objs.into_iter()
            .map(|mut o| {
                o.ensure_fields_deserialized();
                o.fields.get("name").cloned()
            })
            .collect::<Vec<_>>()
    );
}

fn three_hop_db(dir: &std::path::Path) -> std::sync::Arc<Database> {
    let schema = parse_schema(
        r#"
            type Director {
                name: String
            }
            type Movie {
                title: String
                director: Director
                ratings: [Rating] @inverse(Rating.movie)
            }
            type User {
                name: String
                ratings: [Rating] @inverse(Rating.user)
            }
            type Rating {
                stars: u32
                user: User
                movie: Movie
            }
            "#,
    )
    .unwrap();
    Database::open(schema, dir).unwrap()
}

/// End-to-end 3-hop covering: `User.get(X).ratings.movie.director`.
///
/// Pre-3-hop: hop 4 (`.director`) would fall through to a per-movie
/// LSM probe because the executor's fast-path only handles 2-hop. With
/// 3-hop covers embedded in rev_edge bytes, the second forward-1:1
/// hop also routes through the fusion path — the Object's raw_fields
/// carry the movie's serialized blob WITH `director` + `director__cover`
/// inline, so the executor extracts the director directly.
#[test]
fn execute_three_hop_traverse_via_cover_fusion() {
    let dir = tempfile::tempdir().unwrap();
    let db = three_hop_db(dir.path());

    let mut df = FieldMap::new();
    df.insert("name".into(), Value::String("Scott".into()));
    let director = db.create("Director", df).unwrap();

    let mut mf = FieldMap::new();
    mf.insert("title".into(), Value::String("Alien".into()));
    mf.insert("director".into(), Value::U64(director.id));
    let movie = db.create("Movie", mf).unwrap();

    let mut uf = FieldMap::new();
    uf.insert("name".into(), Value::String("Alice".into()));
    let user = db.create("User", uf).unwrap();

    let mut rf = FieldMap::new();
    rf.insert("stars".into(), Value::U32(5));
    rf.insert("user".into(), Value::U64(user.id));
    rf.insert("movie".into(), Value::U64(movie.id));
    db.create("Rating", rf).unwrap();

    let q = parse_query(&format!(
        "User.get({}).ratings.movie.director",
        user.id
    ))
    .unwrap();
    let result =
        execute(&ExecContext::new(&db, None), &q).unwrap();

    match result {
        QueryOutput::Objects(mut objs) => {
            assert_eq!(objs.len(), 1, "should resolve to one director");
            objs[0].ensure_fields_deserialized();
            assert_eq!(objs[0].type_name, "Director");
            assert_eq!(
                objs[0].fields.get("name"),
                Some(&Value::String("Scott".into())),
                "director name should round-trip through 3-hop cover"
            );
        }
        other => panic!("expected Objects, got {other:?}"),
    }
}

#[test]
fn execute_three_hop_cover_falls_through_on_stale_director() {
    // Director's cover_v stamp is checked at extract time. After we
    // update the director (bumping its generation), the embedded
    // `director__cover_v` in the movie cover is stale; the executor
    // routes through `get_many_lazy` to fetch the fresh director and
    // still returns correct data. (Sweeper is on by default; we
    // observe the slow-path fallback via a query that returns the
    // post-update state.)
    let dir = tempfile::tempdir().unwrap();
    let db = three_hop_db(dir.path());

    let mut df = FieldMap::new();
    df.insert("name".into(), Value::String("Scott".into()));
    let director = db.create("Director", df).unwrap();
    let mut mf = FieldMap::new();
    mf.insert("title".into(), Value::String("Alien".into()));
    mf.insert("director".into(), Value::U64(director.id));
    let movie = db.create("Movie", mf).unwrap();
    let mut uf = FieldMap::new();
    uf.insert("name".into(), Value::String("Alice".into()));
    let user = db.create("User", uf).unwrap();
    let mut rf = FieldMap::new();
    rf.insert("stars".into(), Value::U32(5));
    rf.insert("user".into(), Value::U64(user.id));
    rf.insert("movie".into(), Value::U64(movie.id));
    db.create("Rating", rf).unwrap();

    // Bump the director — embedded cover is now stale until the
    // sweeper repairs OR a reader detects the cover_v mismatch.
    let mut upd = FieldMap::new();
    upd.insert("name".into(), Value::String("Renamed".into()));
    db.update("Director", director.id, upd).unwrap();

    let q = parse_query(&format!(
        "User.get({}).ratings.movie.director",
        user.id
    ))
    .unwrap();
    let result =
        execute(&ExecContext::new(&db, None), &q).unwrap();

    match result {
        QueryOutput::Objects(mut objs) => {
            assert_eq!(objs.len(), 1);
            objs[0].ensure_fields_deserialized();
            // The post-update name must be reflected — either via
            // sweeper repair (fast path) or cover_v fall-through
            // (slow path). Both are correct outcomes.
            assert_eq!(
                objs[0].fields.get("name"),
                Some(&Value::String("Renamed".into())),
                "stale director cover must be detected + replaced"
            );
        }
        other => panic!("expected Objects, got {other:?}"),
    }
}
