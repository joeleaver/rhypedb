//! Cover staleness and refresh: second-degree staleness, the refresh worker,
//! bounded and targeted refresh batches, and three-hop covers.

use rhypedb_schema::parser::parse_schema;

use crate::object::find_bytes_field_in_raw;

use super::cover_refresh::COVER_REFRESH_BATCH;
use super::cover_refresh::drain_coalesced;
use super::test_support::{build_one_rating, covering_schema};
use super::*;

/// Open the covering-schema database with the background cover-refresh
/// sweeper disabled. Used by tests that need to observe the cover_v
/// mismatch BEFORE the sweeper would otherwise repair it.
fn build_one_rating_no_sweeper(
    schema: Schema,
) -> (Arc<Database>, u64, u64, u64, tempfile::TempDir) {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open_with_options(
        schema,
        dir.path(),
        OpenOptions {
            background_cover_refresh: false,
            ..Default::default()
        },
    )
    .unwrap();

    let mut uf = FieldMap::new();
    uf.insert("name".into(), Value::String("Alice".into()));
    let user = db.create("User", uf).unwrap();
    let mut mf = FieldMap::new();
    mf.insert("title".into(), Value::String("Aliens".into()));
    let movie = db.create("Movie", mf).unwrap();
    let mut rf = FieldMap::new();
    rf.insert("stars".into(), Value::U32(5));
    let rating = db.create("Rating", rf).unwrap();
    db.link("Rating", rating.id, "user", user.id, None).unwrap();
    db.link("Rating", rating.id, "movie", movie.id, None)
        .unwrap();
    (db, user.id, movie.id, rating.id, dir)
}

#[test]
fn second_degree_cover_staleness_is_detectable_via_versions() {
    // Phase 2 invalidation-tombstone design: User.update does NOT
    // synchronously rewrite the rev_edge values that embedded the user
    // under `user__cover`. Instead it bumps the per-object generation
    // counter; cover writers stamp the target's version into
    // `<name>__cover_v`. Readers compare against the live counter and
    // fall through to a fresh LSM probe when they disagree — bounded
    // write cost regardless of fan-in.
    //
    // (Phase 3, the background cover-refresh sweeper, ASYNCHRONOUSLY
    // repairs the stale covers later. This test runs with the sweeper
    // disabled so the post-update inspection is deterministic.)
    let (db, uid, mid, _rid, _dir) = build_one_rating_no_sweeper(covering_schema());

    assert_eq!(
        db.object_version("User", uid),
        1,
        "born-at-1: a freshly-created object has generation 1 (0 is reserved for absent)"
    );

    let mut upd = FieldMap::new();
    upd.insert("name".into(), Value::String("Renamed".into()));
    db.update("User", uid, upd).unwrap();

    assert_eq!(
        db.object_version("User", uid),
        2,
        "successful update must bump the per-object generation (1 -> 2)"
    );

    let groups = db.get_links_many("Movie", &[mid], "ratings").unwrap();
    let group = &groups[0];
    assert_eq!(group.len(), 1);
    let (_rid, cover) = &group[0];

    // The cover bytes still contain the OLD user data (we did not
    // rewrite the rev_edge — that's the whole point of the tombstone).
    let user_cover_bytes = find_bytes_field_in_raw(cover, "user__cover")
        .expect("user__cover should be embedded in the rev_edge");
    let user_fields = deserialize_fields(&user_cover_bytes);
    assert_eq!(
        user_fields.get("name"),
        Some(&Value::String("Alice".into())),
        "rev_edge value is not rewritten on a Phase 2 source-target update"
    );

    // …but the stamped `user__cover_v` is below the live counter,
    // which is exactly the signal the executor uses to fall through.
    let stamped_v = crate::object::find_u64_field_in_raw(cover, "user__cover_v")
        .expect("cover_v stamp should be present");
    assert_eq!(
        stamped_v, 1,
        "stamp records the target's generation (born-at-1) as of cover-write time"
    );
    assert!(
        stamped_v < db.object_version("User", uid),
        "stamp < live counter triggers reader fall-through"
    );
}

/// Helper: poll the `r:<movie>:movie:<rating>` rev_edge value and read
/// the embedded `user__cover_v` stamp. Returns the stamp or `None` if
/// the rev_edge isn't present or doesn't carry a cover.
fn read_movie_side_user_cover_v(db: &DatabaseCore, movie_id: u64) -> Option<u64> {
    let groups = db.get_links_many("Movie", &[movie_id], "ratings").ok()?;
    let group = groups.into_iter().next()?;
    let (_rid, cover) = group.into_iter().next()?;
    crate::object::find_u64_field_in_raw(&cover, "user__cover_v")
}

fn read_movie_side_user_name(db: &DatabaseCore, movie_id: u64) -> Option<String> {
    let groups = db.get_links_many("Movie", &[movie_id], "ratings").ok()?;
    let group = groups.into_iter().next()?;
    let (_rid, cover) = group.into_iter().next()?;
    let inner = crate::object::find_bytes_field_in_raw(&cover, "user__cover")?;
    let fields = deserialize_fields(&inner);
    match fields.get("name")? {
        Value::String(s) => Some(s.clone()),
        _ => None,
    }
}

/// Poll predicate up to `attempts` × 10ms. Returns true if the predicate
/// held within the window. Used by sweeper tests to wait for the
/// background thread to repair a stale cover without sleeping for a
/// fixed (potentially flaky) duration.
fn poll_until(mut p: impl FnMut() -> bool, attempts: u32) -> bool {
    for _ in 0..attempts {
        if p() {
            return true;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    p()
}

#[test]
fn cover_refresh_worker_repairs_stale_user_cover() {
    // End-to-end check that the background sweeper rewrites the
    // movie-side rev_edge `user__cover` after the user updates. Verifies:
    //   1. Pre-update: cover_v stamp == 1 (born-at-1, user never updated).
    //   2. Post-update + post-sweep: cover_v stamp matches the new
    //      live generation AND the embedded cover bytes reflect the new
    //      user.name.
    let (db, uid, mid, _rid, _dir) = build_one_rating(covering_schema());

    let stamp_before =
        read_movie_side_user_cover_v(&db, mid).expect("cover_v should be present pre-update");
    assert_eq!(stamp_before, 1);

    let mut upd = FieldMap::new();
    upd.insert("name".into(), Value::String("Renamed".into()));
    db.update("User", uid, upd).unwrap();
    let new_v = db.object_version("User", uid);
    assert_eq!(new_v, 2);

    // Sweeper runs asynchronously; poll until repair lands or fail.
    let repaired = poll_until(
        || read_movie_side_user_cover_v(&db, mid) == Some(new_v),
        200, // ≤ 2 seconds; sweeper should take micros
    );
    assert!(
        repaired,
        "cover-refresh worker did not stamp the new cover_v within 2s"
    );

    assert_eq!(
        read_movie_side_user_name(&db, mid).as_deref(),
        Some("Renamed"),
        "embedded user__cover bytes must contain the post-update name"
    );
}

#[test]
fn cover_refresh_idempotent_under_repeated_bumps() {
    // Multiple updates in quick succession enqueue multiple sweeps.
    // Each sweep is independently safe: the final rev_edge state still
    // reflects the LAST update.
    let (db, uid, mid, _rid, _dir) = build_one_rating(covering_schema());

    for new_name in ["B", "C", "D", "E"] {
        let mut upd = FieldMap::new();
        upd.insert("name".into(), Value::String(new_name.into()));
        db.update("User", uid, upd).unwrap();
    }
    let final_v = db.object_version("User", uid);

    let landed = poll_until(
        || {
            read_movie_side_user_cover_v(&db, mid) == Some(final_v)
                && read_movie_side_user_name(&db, mid).as_deref() == Some("E")
        },
        200,
    );
    assert!(landed, "sweeper did not converge on the final state");
}

// --- Scoped / batched / coalesced cover refresh -------------------------

fn refresh_stats(db: &DatabaseCore) -> (u64, u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    let st = &db.cover_refresh_stats;
    let targets = st.targets.load(std::sync::atomic::Ordering::Acquire);
    (targets, st.batches.load(Relaxed), st.entries.load(Relaxed))
}

/// Hub shape: every Thread points at one Account and has no other
/// relation, so no Thread entry can embed the Account. Updating the
/// Account must not rewrite any of them (it used to rewrite all of them,
/// byte-identical, in one transaction under the maintenance lock).
#[test]
fn hub_update_rewrites_nothing_when_no_source_can_embed_it() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(
        parse_schema(
            r#"
            type Account {
                cursor: String
                threads: [Thread] @inverse(Thread.account)
            }
            type Thread {
                subject: String
                account: Account
            }
            "#,
        )
        .unwrap(),
        dir.path(),
    )
    .unwrap();
    let mut af = FieldMap::new();
    af.insert("cursor".into(), Value::String("c0".into()));
    let acct = db.create("Account", af).unwrap();
    for i in 0..300 {
        let mut tf = FieldMap::new();
        tf.insert("subject".into(), Value::String(format!("t{i}")));
        let t = db.create("Thread", tf).unwrap();
        db.link("Thread", t.id, "account", acct.id, None).unwrap();
    }
    let mut upd = FieldMap::new();
    upd.insert("cursor".into(), Value::String("c1".into()));
    db.update("Account", acct.id, upd).unwrap();
    assert!(
        poll_until(|| refresh_stats(&db).0 >= 1, 200),
        "worker never processed the Account update"
    );
    let (_, batches, entries) = refresh_stats(&db);
    assert_eq!(entries, 0, "rewrote {entries} entries that cannot embed the Account");
    assert_eq!(batches, 0);
    assert_eq!(db.get_links("Account", acct.id, "threads").unwrap().len(), 300);
}

fn mail_schema() -> Schema {
    parse_schema(
        r#"
        type Thread {
            subject: String
            messages: [Message] @inverse(Message.thread)
        }
        type Label {
            name: String
            messages: [Message] @inverse(Message.labels)
        }
        type Message {
            n: u32
            thread: Thread
            labels: [Label]
        }
        "#,
    )
    .unwrap()
}

/// The thread subject embedded in a label-side entry for `label_id`
/// (one per message), via the raw reverse-edge covers.
fn label_side_thread_subjects(db: &DatabaseCore, label_id: u64) -> Vec<Option<String>> {
    let groups = db.get_links_many("Label", &[label_id], "messages").unwrap();
    groups
        .into_iter()
        .next()
        .unwrap_or_default()
        .into_iter()
        .map(|(_mid, cover)| {
            let inner = crate::object::find_bytes_field_in_raw(&cover, "thread__cover")?;
            match deserialize_fields(&inner).get("subject")? {
                Value::String(s) => Some(s.clone()),
                _ => None,
            }
        })
        .collect()
}

/// Messages reach the Thread through `thread` only. Their label-side
/// entries embed the Thread (as `thread__cover`) and must be refreshed;
/// the thread-side entries embed the Message and its labels — unchanged —
/// and must not be rewritten.
#[test]
fn refresh_rewrites_only_entries_that_embed_the_target() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(mail_schema(), dir.path()).unwrap();
    let mut tf = FieldMap::new();
    tf.insert("subject".into(), Value::String("old".into()));
    let thread = db.create("Thread", tf).unwrap();
    let labels: Vec<u64> = (0..2)
        .map(|i| {
            let mut lf = FieldMap::new();
            lf.insert("name".into(), Value::String(format!("L{i}")));
            db.create("Label", lf).unwrap().id
        })
        .collect();
    for n in 0..3u32 {
        let mut mf = FieldMap::new();
        mf.insert("n".into(), Value::U32(n));
        let m = db.create("Message", mf).unwrap();
        db.link("Message", m.id, "thread", thread.id, None).unwrap();
        for &l in &labels {
            db.link("Message", m.id, "labels", l, None).unwrap();
        }
    }
    assert_eq!(label_side_thread_subjects(&db, labels[0]), vec![Some("old".into()); 3]);

    let mut upd = FieldMap::new();
    upd.insert("subject".into(), Value::String("new".into()));
    db.update("Thread", thread.id, upd).unwrap();
    assert!(poll_until(|| refresh_stats(&db).0 >= 1, 200));
    let (_, batches, entries) = refresh_stats(&db);
    assert_eq!(entries, 3 * 2, "3 messages x 2 label-side entries; thread-side skipped");
    assert_eq!(batches, 1);
    for &l in &labels {
        assert_eq!(label_side_thread_subjects(&db, l), vec![Some("new".into()); 3]);
    }
}

/// A target with more sources than one batch commits in several bounded
/// transactions, and every embedded cover still ends up fresh.
#[test]
fn refresh_commits_in_bounded_batches() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(mail_schema(), dir.path()).unwrap();
    let mut tf = FieldMap::new();
    tf.insert("subject".into(), Value::String("old".into()));
    let thread = db.create("Thread", tf).unwrap();
    let mut lf = FieldMap::new();
    lf.insert("name".into(), Value::String("Inbox".into()));
    let label = db.create("Label", lf).unwrap();
    let n_msgs = 2 * COVER_REFRESH_BATCH + 88;
    for n in 0..n_msgs {
        let mut mf = FieldMap::new();
        mf.insert("n".into(), Value::U32(n as u32));
        let m = db.create("Message", mf).unwrap();
        db.link("Message", m.id, "thread", thread.id, None).unwrap();
        db.link("Message", m.id, "labels", label.id, None).unwrap();
    }
    let mut upd = FieldMap::new();
    upd.insert("subject".into(), Value::String("new".into()));
    db.update("Thread", thread.id, upd).unwrap();
    assert!(poll_until(|| refresh_stats(&db).0 >= 1 && refresh_stats(&db).1 >= 3, 500));
    let (_, batches, entries) = refresh_stats(&db);
    assert_eq!(batches, 3);
    assert_eq!(entries, n_msgs as u64);
    let subjects = label_side_thread_subjects(&db, label.id);
    assert_eq!(subjects.len(), n_msgs);
    assert!(subjects.iter().all(|s| s.as_deref() == Some("new")));
}

#[test]
fn drain_coalesced_dedups_queued_targets_in_order() {
    let (tx, rx) = std::sync::mpsc::channel();
    for t in [(1, 7), (2, 9), (1, 7), (1, 7), (3, 1), (2, 9)] {
        tx.send(t).unwrap();
    }
    let first = rx.recv().unwrap();
    assert_eq!(drain_coalesced(&rx, first), vec![(1, 7), (2, 9), (3, 1)]);
    assert!(rx.try_recv().is_err(), "everything queued was taken");
}

#[test]
fn cover_refresh_worker_disabled_leaves_cover_stale() {
    // With the background sweeper opted out, an update never rewrites
    // the embedded cover — the OnlyHand path is the reader's cover_v
    // fall-through. This guards against the sweeper being silently
    // re-enabled by future refactors.
    let (db, uid, mid, _rid, _dir) = build_one_rating_no_sweeper(covering_schema());

    let mut upd = FieldMap::new();
    upd.insert("name".into(), Value::String("Renamed".into()));
    db.update("User", uid, upd).unwrap();

    // Give a real sweeper a generous window to PROVE it isn't running.
    std::thread::sleep(std::time::Duration::from_millis(100));

    let stamp = read_movie_side_user_cover_v(&db, mid).unwrap();
    assert_eq!(
        stamp, 1,
        "no sweeper means cover_v stays at the born-at-1 value stamped at link time"
    );
    assert_eq!(
        read_movie_side_user_name(&db, mid).as_deref(),
        Some("Alice"),
        "no sweeper means embedded user.name must stay at the pre-update value"
    );
}

/// Schema with a chained 1:1 forward relation: `Rating.movie` → Movie,
/// `Movie.director` → Director. Used by the 3-hop covering tests below
/// to verify the recursive cover embed.
fn three_hop_schema() -> Schema {
    parse_schema(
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
    .unwrap()
}

/// Verify the cover writer embeds the 3rd-degree target's data inside
/// the 2nd-degree cover blob. Inspecting the rev_edge bytes directly:
/// `r:user:rel:rating` value should carry `movie__cover` which itself
/// is a serialized FieldMap containing `director: U64(...)` and
/// `director__cover: Bytes(...)` with the director's data.
#[test]
fn three_hop_cover_embeds_director_inside_movie_cover() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(three_hop_schema(), dir.path()).unwrap();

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

    // Walk the user-side rev_edge → extract the movie_cover →
    // extract director from inside that cover.
    let groups = db.get_links_many("User", &[user.id], "ratings").unwrap();
    let (_rid, rating_cover) = &groups[0][0];
    let movie_cover_bytes =
        crate::object::find_bytes_field_in_raw(rating_cover, "movie__cover")
            .expect("rating rev_edge should embed movie__cover");
    let director_in_movie =
        crate::object::find_u64_field_in_raw(&movie_cover_bytes, "director")
            .expect("movie__cover should carry director id (3-hop)");
    assert_eq!(director_in_movie, director.id);
    let director_cover_bytes =
        crate::object::find_bytes_field_in_raw(&movie_cover_bytes, "director__cover")
            .expect("movie__cover should carry director__cover (3-hop)");
    let director_fields = deserialize_fields(&director_cover_bytes);
    assert_eq!(
        director_fields.get("name"),
        Some(&Value::String("Scott".into()))
    );
    let stamp = crate::object::find_u64_field_in_raw(&movie_cover_bytes, "director__cover_v")
        .expect("movie__cover should carry director__cover_v stamp");
    assert_eq!(stamp, 1, "born-at-1: a freshly-created director has generation 1");
}

#[test]
fn three_hop_cover_omitted_when_target_has_no_forward_1to1() {
    // The Movie-side rev_edge's `user__cover` should NOT carry any
    // <next>__cover — User has no forward 1:1 relations to embed
    // (only the @inverse `ratings`). Pre-check in
    // `with_nested_forward_covers` should short-circuit and return
    // the original target bytes unchanged.
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(three_hop_schema(), dir.path()).unwrap();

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

    // The Movie-side rev_edge contains user__cover. User has no
    // forward 1:1 — that cover should be User's bare scalars.
    let groups = db.get_links_many("Movie", &[movie.id], "ratings").unwrap();
    let (_rid, rating_cover) = &groups[0][0];
    let user_cover_bytes = crate::object::find_bytes_field_in_raw(rating_cover, "user__cover")
        .expect("movie-side rev_edge should embed user__cover");
    let user_fields = deserialize_fields(&user_cover_bytes);
    assert_eq!(
        user_fields.get("name"),
        Some(&Value::String("Alice".into()))
    );
    // No nested cover fields should appear since User has no outgoing 1:1.
    assert!(
        !user_fields
            .keys()
            .any(|k| k.ends_with("__cover") || k.ends_with("__cover_v")),
        "user__cover should not embed any nested __cover entries"
    );
}

#[test]
fn three_hop_cover_picked_up_after_separate_link_call() {
    // Inline-relations create above goes through build_inflight_cover.
    // The legacy `create + link` flow goes through build_covering_rev_value.
    // Verify the 3-hop nesting works for that path too. Link order
    // matters: the first link sees no peers and writes an empty
    // rev_edge; the second link embeds the first link's target. So
    // we link movie FIRST and user SECOND — the user-side rev_edge
    // (the second one written) ends up with `movie__cover`, which
    // is where 3-hop embeds `director` + `director__cover`.
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(three_hop_schema(), dir.path()).unwrap();

    let mut df = FieldMap::new();
    df.insert("name".into(), Value::String("Scott".into()));
    let director = db.create("Director", df).unwrap();
    let mut mf = FieldMap::new();
    mf.insert("title".into(), Value::String("Alien".into()));
    let movie = db.create("Movie", mf).unwrap();
    db.link("Movie", movie.id, "director", director.id, None)
        .unwrap();

    let mut uf = FieldMap::new();
    uf.insert("name".into(), Value::String("Alice".into()));
    let user = db.create("User", uf).unwrap();
    let mut rf = FieldMap::new();
    rf.insert("stars".into(), Value::U32(5));
    let rating = db.create("Rating", rf).unwrap();
    db.link("Rating", rating.id, "movie", movie.id, None)
        .unwrap();
    db.link("Rating", rating.id, "user", user.id, None).unwrap();

    let groups = db.get_links_many("User", &[user.id], "ratings").unwrap();
    let (_rid, rating_cover) = &groups[0][0];
    let movie_cover_bytes =
        crate::object::find_bytes_field_in_raw(rating_cover, "movie__cover")
            .expect("rating rev_edge should embed movie__cover (legacy link path)");
    let director_in_movie =
        crate::object::find_u64_field_in_raw(&movie_cover_bytes, "director");
    assert_eq!(
        director_in_movie,
        Some(director.id),
        "3-hop embed should kick in on the link() path too"
    );
}
