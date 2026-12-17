//! Covers: rewriting legacy covers, the cover-size cap, inline relations at
//! create and the reverse-edge covers they produce.

use rhypedb_schema::parser::parse_schema;

use crate::object::find_bytes_field_in_raw;

use super::cover_build::covers_equivalent;
use super::test_support::{build_one_rating, covering_schema};
use super::*;

/// `rewrite_covers` turns a pre-#26 store into exactly what the current
/// rules write. Two databases get identical histories; one then has its
/// covers rewritten into the old shapes (the source's own fields in every
/// non-empty reverse edge, full object copies in every index entry, a
/// stale peer cover). After the pass, its `r:` and `i:` keyspaces equal
/// the fresh database's byte for byte, queries agree, a second pass
/// rewrites nothing, and deleted objects get no entries back.
#[test]
fn rewrite_covers_turns_legacy_covers_into_current_ones() {
    use rhypedb_storage::key::KeyBuilder;
    let schema = r#"
        type Thread { subject: String  notes: String }
        type Label { name: String }
        type Message {
            date: u64 @indexed
            body: String
            thread: Thread
            account: Thread
            labels: [Label]
        }
    "#;
    let build = |dir: &std::path::Path| {
        let db = Database::open_with_options(
            parse_schema(schema).unwrap(),
            dir,
            OpenOptions { background_cover_refresh: false, ..Default::default() },
        )
        .unwrap();
        let mk = |t: &str, f: &[(&str, Value)]| {
            let mut m = FieldMap::new();
            for (k, v) in f {
                m.insert((*k).into(), v.clone());
            }
            db.create(t, m).unwrap().id
        };
        let threads: Vec<u64> = (0..4)
            .map(|i| {
                let notes = if i % 2 == 0 { "n".repeat(3000) } else { "short".into() };
                mk("Thread", &[("subject", Value::String(format!("t{i}"))), ("notes", Value::String(notes))])
            })
            .collect();
        let labels: Vec<u64> =
            (0..3).map(|i| mk("Label", &[("name", Value::String(format!("L{i}")))])).collect();
        let mut msgs = Vec::new();
        for i in 0..40u64 {
            let body = if i % 3 == 0 { "b".repeat(2500) } else { format!("m{i}") };
            let m = mk("Message", &[("date", Value::U64(i)), ("body", Value::String(body))]);
            db.link("Message", m, "thread", threads[(i % 4) as usize], None).unwrap();
            db.link("Message", m, "account", threads[((i + 1) % 4) as usize], None).unwrap();
            for l in 0..(i % 3) {
                db.link("Message", m, "labels", labels[l as usize], None).unwrap();
            }
            msgs.push(m);
        }
        // (No target update here: with the background refresh off, the
        // fresh database would keep a stale peer cover the pass refreshes.
        // The planted `thread__cover_v = 0` below covers that refresh.)
        db.delete("Message", msgs[5]).unwrap();
        (db, msgs)
    };
    let (fresh_dir, old_dir) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let (fresh, _) = build(fresh_dir.path());
    let (old, msgs) = build(old_dir.path());

    // Rewrite `old` into the pre-#26 shapes.
    let msg_type = old.type_ids()["Message"];
    {
        let snap = old.storage().read_snapshot();
        let mut txn = old.storage().begin_txn();
        for (key, value) in old.storage().scan_prefix_at(&snap, b"r:").unwrap() {
            if value.is_empty() {
                continue;
            }
            let source = u64::from_be_bytes(key[key.len() - 8..].try_into().unwrap());
            let blob = old.storage().get_at(&snap, &KeyBuilder::object(msg_type, source)).unwrap();
            let mut f = deserialize_fields(&value);
            if let Some(blob) = blob {
                f.extend(deserialize_fields(&blob)); // the source's own fields
            }
            f.insert("thread__cover_v".into(), Value::U64(0)); // a stale stamp
            old.storage().put(&mut txn, &key, serialize_fields(&f)).unwrap();
        }
        for (key, _) in old.storage().scan_prefix_at(&snap, b"i:").unwrap() {
            let id = u64::from_be_bytes(key[key.len() - 8..].try_into().unwrap());
            let blob = old.storage().get_at(&snap, &KeyBuilder::object(msg_type, id)).unwrap().unwrap();
            old.storage().put(&mut txn, &key, blob).unwrap(); // full copy at any size
        }
        old.storage().commit(&mut txn).unwrap();
    }
    let keyspace = |db: &Database, p: &[u8]| {
        db.storage().scan_prefix_at(&db.storage().read_snapshot(), p).unwrap()
    };
    assert_ne!(keyspace(&old, b"r:"), keyspace(&fresh, b"r:"), "legacy shape planted");

    let stats = old.rewrite_covers().unwrap();
    assert!(stats.rev_edges_rewritten > 0 && stats.index_entries_rewritten > 0, "{stats:?}");
    // Reverse edges by content (a cover's field order is hash order).
    let (got, want) = (keyspace(&old, b"r:"), keyspace(&fresh, b"r:"));
    assert_eq!(got.len(), want.len());
    for ((gk, gv), (wk, wv)) in got.iter().zip(&want) {
        assert_eq!(gk, wk);
        assert!(covers_equivalent(gv, wv), "rev edge {gk:?} differs");
        assert_eq!(gv.is_empty(), wv.is_empty());
    }
    // Index payloads: same keys; each is empty (object over the cap) or
    // byte-equal to that object's own blob — exactly what writes produce.
    let (got, want) = (keyspace(&old, b"i:"), keyspace(&fresh, b"i:"));
    assert_eq!(got.len(), want.len());
    let snap = old.storage().read_snapshot();
    for ((gk, gv), (wk, wv)) in got.iter().zip(&want) {
        assert_eq!(gk, wk);
        assert_eq!(gv.is_empty(), wv.is_empty(), "index entry {gk:?}");
        if !gv.is_empty() {
            let id = u64::from_be_bytes(gk[gk.len() - 8..].try_into().unwrap());
            let blob = old.storage().get_at(&snap, &KeyBuilder::object(msg_type, id)).unwrap().unwrap();
            assert_eq!(gv, &blob);
        }
    }
    assert_eq!(keyspace(&old, b"e:"), keyspace(&fresh, b"e:"));

    let again = old.rewrite_covers().unwrap();
    assert_eq!((again.rev_edges_rewritten, again.index_entries_rewritten), (0, 0), "{again:?}");

    // The deleted message stays gone; listings agree.
    assert!(old.get("Message", msgs[5]).is_err());
    for db in [&old, &fresh] {
        assert!(db.get_links("Message", msgs[5], "labels").unwrap().is_empty());
    }
    let by_date = |db: &Database| {
        db.filter_scan("Message", "date", rhypedb_storage::zone::CompareOp::Ge, 0, None)
            .unwrap()
            .into_iter()
            .map(|o| (o.id, o.fields.get("body").cloned()))
            .collect::<Vec<_>>()
    };
    assert_eq!(by_date(&old), by_date(&fresh));
}

/// GH #26 storage shape. A small row's `i:` entry is a covering copy, a
/// row past `cover_max_bytes` gets an empty entry; a rev edge never holds
/// its source's own scalars; a peer target past the cap keeps its id in
/// the rev edge but not a `__cover` copy.
#[test]
fn cover_cap_storage_shape() {
    use rhypedb_storage::key::KeyBuilder;
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(
        r#"
        type Thread { subject: String  notes: String }
        type Label { name: String }
        type Message {
            date: u64 @indexed
            body: String
            thread: Thread
            account: Thread
            labels: [Label]
        }
        "#,
    )
    .unwrap();
    let db = Database::open(schema, dir.path()).unwrap();
    let mk = |t: &str, f: &[(&str, Value)]| {
        let mut m = FieldMap::new();
        for (k, v) in f {
            m.insert((*k).into(), v.clone());
        }
        db.create(t, m).unwrap().id
    };
    let small_thread = mk("Thread", &[("subject", Value::String("hi".into()))]);
    let big_thread = mk("Thread", &[("notes", Value::String("n".repeat(4000)))]);
    let label = mk("Label", &[("name", Value::String("Inbox".into()))]);
    let small = mk("Message", &[("date", Value::U64(1)), ("body", Value::String("short".into()))]);
    let big = mk("Message", &[("date", Value::U64(2)), ("body", Value::String("b".repeat(4000)))]);
    for (msg, account) in [(small, small_thread), (big, big_thread)] {
        db.link("Message", msg, "thread", small_thread, None).unwrap();
        db.link("Message", msg, "account", account, None).unwrap();
        db.link("Message", msg, "labels", label, None).unwrap();
    }

    let snap = db.storage().read_snapshot();
    let type_id = db.type_ids()["Message"];
    let field_id = db.field_ids()["Message.date"];
    let idx = db
        .storage()
        .scan_prefix_at(&snap, &KeyBuilder::field_index_prefix(type_id, field_id))
        .unwrap();
    assert_eq!(idx.len(), 2);
    assert!(!idx[0].1.is_empty(), "small row keeps its covering copy");
    assert!(idx[1].1.is_empty(), "big row's index entry carries no copy");

    let labels_rel = db.rel_ids()["Message.labels"];
    for (msg, account) in [(small, small_thread), (big, big_thread)] {
        let txn = db.storage().begin_txn();
        let rev = db
            .storage()
            .get(&txn, &KeyBuilder::reverse_edge(label, labels_rel, msg))
            .unwrap()
            .unwrap();
        drop(txn);
        let f = deserialize_fields(&rev);
        assert!(!f.contains_key("date") && !f.contains_key("body"), "no source scalars: {f:?}");
        assert_eq!(f.get("thread"), Some(&Value::U64(small_thread)));
        assert_eq!(f.get("account"), Some(&Value::U64(account)));
        assert!(f.contains_key("thread__cover"), "small peer is covered");
        assert_eq!(
            f.contains_key("account__cover"),
            account == small_thread,
            "a peer past the cap is referenced by id only: {f:?}"
        );
        assert!(rev.len() < 200, "rev edge stays small: {} bytes", rev.len());
    }

    // Reads are unchanged: both messages come back whole through the index.
    let got = db
        .filter_scan("Message", "date", rhypedb_storage::zone::CompareOp::Ge, 0, None)
        .unwrap();
    let ids: Vec<u64> = got.iter().map(|o| o.id).collect();
    assert_eq!(ids, vec![small, big]);
    assert_eq!(got[1].fields.get("body"), Some(&Value::String("b".repeat(4000))));
}

#[test]
fn inline_relations_at_create_skip_separate_link_calls() {
    // The whole point of accepting relation fields in `create`: writing
    // Rating + its forward edges to User and Movie happens in ONE txn,
    // and `get_links` round-trips show the edges landed.
    let (db, uid, mid, rid, _dir) = {
        let dir = tempfile::tempdir().unwrap();
        let db = Database::open(covering_schema(), dir.path()).unwrap();
        let mut uf = FieldMap::new();
        uf.insert("name".into(), Value::String("Alice".into()));
        let user = db.create("User", uf).unwrap();
        let mut mf = FieldMap::new();
        mf.insert("title".into(), Value::String("Aliens".into()));
        let movie = db.create("Movie", mf).unwrap();
        let mut rf = FieldMap::new();
        rf.insert("stars".into(), Value::U32(5));
        rf.insert("user".into(), Value::U64(user.id));
        rf.insert("movie".into(), Value::U64(movie.id));
        let rating = db.create("Rating", rf).unwrap();
        (db, user.id, movie.id, rating.id, dir)
    };

    // Rating object only carries scalars (relations went to edge index).
    let fetched = db.get("Rating", rid).unwrap();
    assert_eq!(fetched.fields.get("stars"), Some(&Value::U32(5)));
    assert!(!fetched.fields.contains_key("user"));
    assert!(!fetched.fields.contains_key("movie"));

    // Forward edges visible to get_links.
    let user_links = db.get_links("Rating", rid, "user").unwrap();
    assert_eq!(user_links.len(), 1);
    assert_eq!(user_links[0].0, uid);

    let movie_links = db.get_links("Rating", rid, "movie").unwrap();
    assert_eq!(movie_links.len(), 1);
    assert_eq!(movie_links[0].0, mid);
}

#[test]
fn inline_relations_yield_symmetric_covers() {
    // Sequential link() writes asymmetric covers: only the second link
    // gets a `<peer>__cover` blob. Inline-relations at create build
    // covers from in-memory state, so BOTH rev_edges land with full
    // peer covers. Test verifies the user-side rev_edge now carries
    // `movie__cover` (which the historical flow left empty).
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(covering_schema(), dir.path()).unwrap();
    let mut uf = FieldMap::new();
    uf.insert("name".into(), Value::String("Alice".into()));
    let user = db.create("User", uf).unwrap();
    let mut mf = FieldMap::new();
    mf.insert("title".into(), Value::String("Aliens".into()));
    let movie = db.create("Movie", mf).unwrap();
    let mut rf = FieldMap::new();
    rf.insert("stars".into(), Value::U32(5));
    rf.insert("user".into(), Value::U64(user.id));
    rf.insert("movie".into(), Value::U64(movie.id));
    db.create("Rating", rf).unwrap();

    let user_side = db.get_links_many("User", &[user.id], "ratings").unwrap();
    assert_eq!(user_side[0].len(), 1);
    let (_rid, user_side_cover) = &user_side[0][0];
    // movie__cover should be present in user-side rev_edge cover.
    let movie_cover = find_bytes_field_in_raw(user_side_cover, "movie__cover").expect(
        "inline-relations create should write symmetric covers — \
             movie__cover missing from user-side rev_edge",
    );
    let movie_fields = deserialize_fields(&movie_cover);
    assert_eq!(
        movie_fields.get("title"),
        Some(&Value::String("Aliens".into()))
    );

    // Movie-side rev_edge should also carry user__cover.
    let movie_side = db.get_links_many("Movie", &[movie.id], "ratings").unwrap();
    let (_rid, movie_side_cover) = &movie_side[0][0];
    let user_cover = find_bytes_field_in_raw(movie_side_cover, "user__cover")
        .expect("user__cover missing from movie-side rev_edge");
    let user_fields = deserialize_fields(&user_cover);
    assert_eq!(
        user_fields.get("name"),
        Some(&Value::String("Alice".into()))
    );
}

#[test]
fn inline_relations_reject_inverse_field() {
    // Inverse fields are virtual — setting one at create time would
    // have no edge index to land in. Engine must reject before any
    // mutation.
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(covering_schema(), dir.path()).unwrap();
    let mut uf = FieldMap::new();
    uf.insert("name".into(), Value::String("Alice".into()));
    // User.ratings is @inverse(Rating.user) — virtual.
    uf.insert("ratings".into(), Value::U64(42));
    let result = db.create("User", uf);
    assert!(matches!(result, Err(EngineError::TypeMismatch { .. })));
}

#[test]
fn inline_relations_reject_missing_target() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(covering_schema(), dir.path()).unwrap();
    // Reference a User that doesn't exist.
    let mut rf = FieldMap::new();
    rf.insert("stars".into(), Value::U32(5));
    rf.insert("user".into(), Value::U64(99_999));
    let result = db.create("Rating", rf);
    assert!(matches!(result, Err(EngineError::ObjectNotFound { .. })));
}

#[test]
fn cascade_extracts_peer_targets_from_cover_blob() {
    // Cover-extract optimization: when cascading from User → Rating,
    // the parent's inbound scan returns the rev_edge value which
    // (with symmetric covers from inline-relations) embeds the
    // movie target id. The recursive delete extracts it without a
    // forward-edge `scan_prefix` and tombstones the movie-side rev
    // edge. Test verifies the Movie's rev_edge for the Rating is
    // gone after the User cascade — proves the cover-extract path
    // staged the right keys.
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(
        r#"
        type User {
            name: String
            email: String @unique
            ratings: [Rating] @inverse(Rating.user)
        }
        type Movie {
            title: String
            ratings: [Rating] @inverse(Rating.movie)
        }
        type Rating {
            stars: u32
            user: User @on_delete(cascade)
            movie: Movie @on_delete(cascade)
        }
        "#,
    )
    .unwrap();
    let db = Database::open(schema, dir.path()).unwrap();

    let mut uf = FieldMap::new();
    uf.insert("name".into(), Value::String("Alice".into()));
    uf.insert("email".into(), Value::String("alice@x".into()));
    let user = db.create("User", uf).unwrap();
    let mut mf = FieldMap::new();
    mf.insert("title".into(), Value::String("Aliens".into()));
    let movie = db.create("Movie", mf).unwrap();
    let mut rf = FieldMap::new();
    rf.insert("stars".into(), Value::U32(5));
    rf.insert("user".into(), Value::U64(user.id));
    rf.insert("movie".into(), Value::U64(movie.id));
    let rating = db.create("Rating", rf).unwrap();

    // Sanity: Movie has the Rating in its rev_edge index.
    let before = db.get_links_many("Movie", &[movie.id], "ratings").unwrap();
    assert_eq!(before[0].len(), 1, "rating should be linked to movie");

    // Cascade-delete the User. Rating cascades. The Movie's rev_edge
    // entry for the rating should be tombstoned via the cover-extract
    // path (not via an outbound scan, but the bench observable is the
    // same: gone).
    db.delete("User", user.id).unwrap();

    let after = db.get_links_many("Movie", &[movie.id], "ratings").unwrap();
    assert!(
        after[0].is_empty(),
        "Movie's rev_edge to the cascaded Rating must be tombstoned \
         after the User cascade (cover-extract path)"
    );
    // Rating itself must be gone.
    assert!(db.get("Rating", rating.id).is_err());
}

#[test]
fn create_batch_inline_relations_lands_all_edges() {
    // create_batch with inline relations: 3 ratings in one txn each
    // linking to the same user + movie; verify each rating's forward
    // edges resolve correctly via get_links.
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(covering_schema(), dir.path()).unwrap();
    let mut uf = FieldMap::new();
    uf.insert("name".into(), Value::String("Alice".into()));
    let user = db.create("User", uf).unwrap();
    let mut mf = FieldMap::new();
    mf.insert("title".into(), Value::String("Aliens".into()));
    let movie = db.create("Movie", mf).unwrap();

    let rows: Vec<FieldMap> = (1u32..=3)
        .map(|s| {
            let mut r = FieldMap::new();
            r.insert("stars".into(), Value::U32(s));
            r.insert("user".into(), Value::U64(user.id));
            r.insert("movie".into(), Value::U64(movie.id));
            r
        })
        .collect();
    let ratings = db.create_batch("Rating", rows).unwrap();
    assert_eq!(ratings.len(), 3);

    // Three rev_edges hanging off the movie.
    let movie_side = db.get_links_many("Movie", &[movie.id], "ratings").unwrap();
    assert_eq!(movie_side[0].len(), 3);

    // Each rating's forward edge to the user.
    for r in &ratings {
        let user_links = db.get_links("Rating", r.id, "user").unwrap();
        assert_eq!(user_links.len(), 1);
        assert_eq!(user_links[0].0, user.id);
    }
}

#[test]
fn rev_edge_cover_omits_source_scalars_and_survives_source_update() {
    // GH #26: the rev_edge stored on Movie's side for this Rating carries
    // the Rating's PEER ids and the peer's (User's) cover — never the
    // Rating's own scalars, which no reader consumes. So a Rating update
    // leaves the entry byte-for-byte unchanged instead of rewriting it.
    let (db, uid, mid, rid, _dir) = build_one_rating(covering_schema());

    let read_cover = |db: &DatabaseCore| {
        let groups = db.get_links_many("Movie", &[mid], "ratings").unwrap();
        assert_eq!(groups[0].len(), 1);
        assert_eq!(groups[0][0].0, rid);
        groups[0][0].1.clone()
    };
    let before = read_cover(&db);
    let cover_fields = deserialize_fields(&before);
    assert_eq!(cover_fields.get("user"), Some(&Value::U64(uid)));
    assert_eq!(cover_fields.get("movie"), Some(&Value::U64(mid)));
    assert!(cover_fields.contains_key("user__cover"), "{cover_fields:?}");
    assert!(
        !cover_fields.contains_key("stars"),
        "source scalars must not be copied into rev edges: {cover_fields:?}"
    );

    let mut upd = FieldMap::new();
    upd.insert("stars".into(), Value::U32(1));
    db.update("Rating", rid, upd).unwrap();
    assert_eq!(read_cover(&db), before, "a source update must not rewrite its rev edges");
    // And the row itself reads the new value (from `o:`).
    let r = db.get("Rating", rid).unwrap();
    assert_eq!(r.fields.get("stars"), Some(&Value::U32(1)));
}
