//! Renaming relation fields, and fields covered by reverse-edge covers: links,
//! cascades, unique constraints and covers survive the rename.

use rhypedb_schema::parser::parse_schema;

use super::*;

#[test]
fn rename_relation_then_scalar_same_type_cover_correct() {
    // Regression for the design-review BLOCKER: renaming a RELATION field
    // BEFORE a SCALAR field of the SAME type in one plan. The scalar verb must
    // still rewrite the rev-edge covers for that relation — it enumerates
    // forward relations by stable rel_id from the catalog, not by the (already
    // re-keyed) field name — so the scalar field's NEW name lands in the cover.
    // Needs TWO forward-1:1 relations so the rev covers are populated at all
    // (the recommendation rev cover carries the source's scalar fields + the
    // favourite peer sidecars).
    use crate::catalog::RenameVerb;
    use rhypedb_storage::key::KeyBuilder;
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(
        r#"
        type User {
            name: String
            favourite: Movie
            recommendation: Movie
        }
        type Movie { title: String }
        "#,
    )
    .unwrap();
    let db = Database::open(schema, dir.path()).unwrap();
    let mut m1 = FieldMap::new();
    m1.insert("title".into(), Value::String("Inception".into()));
    let movie1 = db.create("Movie", m1).unwrap();
    let mut m2 = FieldMap::new();
    m2.insert("title".into(), Value::String("Tenet".into()));
    let movie2 = db.create("Movie", m2).unwrap();
    let mut uf = FieldMap::new();
    uf.insert("name".into(), Value::String("Alice".into()));
    let user = db.create("User", uf).unwrap();
    db.link("User", user.id, "favourite", movie1.id, None).unwrap();
    db.link("User", user.id, "recommendation", movie2.id, None)
        .unwrap();
    // recommendation is the 2nd-linked 1:1 relation, so ITS OWN rev cover is
    // the populated one (carries the user's `name` + favourite's peer
    // sidecars). Rename THAT relation so its non-empty cover is what the scalar
    // verb must refresh — the only shape that fails under name-based relation
    // enumeration.
    let rec_id = db.rel_ids()["User.recommendation"];
    // Fresh covers carry no source scalars (GH #26); plant the legacy shape
    // so the scalar verb's cover rewrite is exercised.
    plant_legacy_source_scalars(
        &db,
        &KeyBuilder::reverse_edge(movie2.id, rec_id, user.id),
        &[("name", Value::String("Alice".into()))],
    );

    // Relation rename FIRST, then the scalar rename — the order that broke.
    // verb 1 re-keys cat.rel_ids (recommendation→suggested); verb 2 (scalar)
    // must STILL find that relation by rel_id to refresh `name`→`handle` in its
    // cover (fix 3), AND read verb 1's rewrite through the overlay so it does
    // not clobber the recommendation→suggested rename (fix 1).
    let verbs = [
        RenameVerb::Field {
            type_name: "User".into(),
            old: "recommendation".into(),
            new: "suggested".into(),
        },
        RenameVerb::Field {
            type_name: "User".into(),
            old: "name".into(),
            new: "handle".into(),
        },
    ];
    crate::catalog::apply_migration_with_cover(&db.storage, &db.schema, &verbs, Some(&**db))
        .unwrap();

    let rev_key = KeyBuilder::reverse_edge(movie2.id, rec_id, user.id);
    let txn = db.storage().begin_txn();
    let rev_val = db
        .storage()
        .get(&txn, &rev_key)
        .unwrap()
        .expect("populated rev_edge cover exists");
    drop(txn);
    let cover = crate::object::deserialize_fields(&rev_val);
    // fix 3: the scalar's NEW name reached the renamed relation's own cover.
    assert!(
        cover.contains_key("handle"),
        "renamed scalar present in cover: {cover:?}"
    );
    assert!(
        !cover.contains_key("name"),
        "old scalar name gone from cover: {cover:?}"
    );
    // fix 1: verb 1's relation rename survived verb 2's overlay-read rewrite.
    assert!(
        cover.contains_key("suggested"),
        "renamed relation key present: {cover:?}"
    );
    assert!(
        !cover.contains_key("recommendation"),
        "old relation key gone: {cover:?}"
    );
}

#[test]
fn rename_two_relations_one_plan() {
    // Two forward-1:1 relations of one type renamed in ONE plan: the second
    // verb must read the first verb's cover rewrite through the overlay (the
    // rev cover carries the OTHER relation's peer sidecars), else verb 2 would
    // clobber verb 1's rename. Both renamed keys must survive in the cover.
    use crate::catalog::RenameVerb;
    use rhypedb_storage::key::KeyBuilder;
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(
        r#"
        type User {
            name: String
            favourite: Movie
            recommendation: Movie
        }
        type Movie { title: String }
        "#,
    )
    .unwrap();
    let db = Database::open(schema, dir.path()).unwrap();
    let mut m1 = FieldMap::new();
    m1.insert("title".into(), Value::String("Inception".into()));
    let movie1 = db.create("Movie", m1).unwrap();
    let mut m2 = FieldMap::new();
    m2.insert("title".into(), Value::String("Tenet".into()));
    let movie2 = db.create("Movie", m2).unwrap();
    let mut uf = FieldMap::new();
    uf.insert("name".into(), Value::String("Alice".into()));
    let user = db.create("User", uf).unwrap();
    db.link("User", user.id, "favourite", movie1.id, None).unwrap();
    db.link("User", user.id, "recommendation", movie2.id, None)
        .unwrap();
    let rec_id = db.rel_ids()["User.recommendation"];

    let verbs = [
        RenameVerb::Field {
            type_name: "User".into(),
            old: "favourite".into(),
            new: "top_pick".into(),
        },
        RenameVerb::Field {
            type_name: "User".into(),
            old: "recommendation".into(),
            new: "suggested".into(),
        },
    ];
    crate::catalog::apply_migration_with_cover(&db.storage, &db.schema, &verbs, Some(&**db))
        .unwrap();

    // suggested's (=recommendation's) rev cover holds top_pick's (=favourite's)
    // peer sidecars AND its own renamed key. Both renames must survive.
    let rev_key = KeyBuilder::reverse_edge(movie2.id, rec_id, user.id);
    let txn = db.storage().begin_txn();
    let rev_val = db
        .storage()
        .get(&txn, &rev_key)
        .unwrap()
        .expect("rev cover exists");
    drop(txn);
    let cover = crate::object::deserialize_fields(&rev_val);
    assert!(
        cover.contains_key("suggested"),
        "own renamed key present: {cover:?}"
    );
    assert!(
        cover.contains_key("top_pick") || cover.contains_key("top_pick__cover"),
        "peer renamed sidecar present: {cover:?}"
    );
    assert!(
        !cover.contains_key("favourite") && !cover.contains_key("favourite__cover"),
        "old peer keys gone: {cover:?}"
    );
    assert!(
        !cover.contains_key("recommendation"),
        "old own key gone: {cover:?}"
    );
}

#[test]
fn rename_plain_field_refreshes_sibling_indexed_cover() {
    // Latent phase-2 bug, fixed in phase 3: renaming a PLAIN scalar field
    // must refresh SIBLING @indexed covers — a covering blob is a full
    // object FieldMap, so it embeds the renamed plain field's name too.
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(
        r#"
        type Movie {
            title: String
            year: u32 @indexed
        }
        "#,
    )
    .unwrap();
    let db = Database::open(schema, dir.path()).unwrap();
    let mut f = FieldMap::new();
    f.insert("title".into(), Value::String("Aliens".into()));
    f.insert("year".into(), Value::U32(1986));
    db.create("Movie", f).unwrap();
    db.storage.flush().unwrap();
    // Rename the PLAIN field `title`; `year` stays @indexed.
    db.rename_field("Movie", "title", "name").unwrap();
    drop(db);

    let after = parse_schema(
        r#"
        type Movie {
            name: String
            year: u32 @indexed
        }
        "#,
    )
    .unwrap();
    let db2 = Database::open(after, dir.path()).unwrap();
    // A covered filter_scan on the SIBLING @indexed `year` must return the
    // object with the renamed plain field under its NEW name.
    let results = db2
        .filter_scan(
            "Movie",
            "year",
            rhypedb_storage::zone::CompareOp::Eq,
            1986,
            None,
        )
        .unwrap();
    assert_eq!(results.len(), 1);
    assert_eq!(
        results[0].fields.get("name"),
        Some(&Value::String("Aliens".into())),
        "sibling @indexed cover must carry the renamed plain field under its new name; got {:?}",
        results[0].fields
    );
    assert!(
        !results[0].fields.contains_key("title"),
        "old name must be gone from the sibling cover: {:?}",
        results[0].fields
    );
}

#[test]
fn rename_field_unique_preserves_constraint_post_rename() {
    // Phase 3 @unique lift: u: keys are field_id-keyed with object_id as
    // value, so the constraint survives a rename untouched.
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(
        r#"
        type User {
            name: String
            email: String @unique
        }
        "#,
    )
    .unwrap();
    let db = Database::open(schema, dir.path()).unwrap();
    let mut f = FieldMap::new();
    f.insert("name".into(), Value::String("Alice".into()));
    f.insert("email".into(), Value::String("a@x.com".into()));
    db.create("User", f).unwrap();
    db.rename_field("User", "email", "email_addr").unwrap();
    drop(db);

    let schema_after = parse_schema(
        r#"
        type User {
            name: String
            email_addr: String @unique
        }
        "#,
    )
    .unwrap();
    let db2 = Database::open(schema_after, dir.path()).unwrap();
    // The pre-rename value is still indexed under the same field_id, so a
    // colliding insert under the NEW name is rejected.
    let mut dup = FieldMap::new();
    dup.insert("name".into(), Value::String("Bob".into()));
    dup.insert("email_addr".into(), Value::String("a@x.com".into()));
    assert!(matches!(
        db2.create("User", dup),
        Err(EngineError::UniqueViolation { .. })
    ));
    // A different value still inserts.
    let mut ok = FieldMap::new();
    ok.insert("name".into(), Value::String("Carol".into()));
    ok.insert("email_addr".into(), Value::String("c@x.com".into()));
    db2.create("User", ok).unwrap();
}

#[test]
fn rename_relation_field_rewrites_rev_edge_covers() {
    // Phase 3 relation lift: renaming a relation field rewrites both the
    // bare peer key AND the __cover / __cover_v sidecars embedded in OTHER
    // forward-1:1 relations' rev_edge covers.
    let dir = tempfile::tempdir().unwrap();
    let schema_before = parse_schema(
        r#"
        type User {
            name: String
            favourite: Movie
            recommendation: Movie
        }
        type Movie {
            title: String
        }
        "#,
    )
    .unwrap();
    let db = Database::open(schema_before, dir.path()).unwrap();
    let mut m1 = FieldMap::new();
    m1.insert("title".into(), Value::String("Inception".into()));
    let movie1 = db.create("Movie", m1).unwrap();
    let mut m2 = FieldMap::new();
    m2.insert("title".into(), Value::String("Tenet".into()));
    let movie2 = db.create("Movie", m2).unwrap();
    let mut uf = FieldMap::new();
    uf.insert("name".into(), Value::String("Alice".into()));
    let user = db.create("User", uf).unwrap();
    db.link("User", user.id, "favourite", movie1.id, None).unwrap();
    db.link("User", user.id, "recommendation", movie2.id, None)
        .unwrap();

    // Rename the `favourite` RELATION field. Its peer sidecars
    // (favourite__cover / __cover_v) live inside `recommendation`'s
    // rev_edge cover; its bare key lives in its own rev_edge cover.
    let report = db.rename_field("User", "favourite", "top_pick").unwrap();
    assert_eq!(report.renamed_fields.len(), 1);
    assert!(
        report.renamed_fields[0].covers_rewritten >= 1,
        "expected at least one rev_edge cover rewrite, got {}",
        report.renamed_fields[0].covers_rewritten
    );

    use rhypedb_storage::key::KeyBuilder;
    // recommendation's rev_edge cover embeds the `favourite` peer sidecars.
    let rec_rel_id = db.rel_ids()["User.recommendation"];
    let rev_key = KeyBuilder::reverse_edge(movie2.id, rec_rel_id, user.id);
    let txn = db.storage().begin_txn();
    let rev_val = db
        .storage()
        .get(&txn, &rev_key)
        .unwrap()
        .expect("rev_edge for the recommendation link must exist");
    drop(txn);
    let cover = crate::object::deserialize_fields(&rev_val);
    assert!(
        cover.contains_key("top_pick"),
        "renamed peer key present in cover: {cover:?}"
    );
    assert!(
        cover.contains_key("top_pick__cover"),
        "renamed peer __cover present in cover: {cover:?}"
    );
    assert!(
        !cover.contains_key("favourite") && !cover.contains_key("favourite__cover"),
        "old peer keys must be gone from cover: {cover:?}"
    );
}

#[test]
fn cascade_delete_via_renamed_relation_field() {
    // Phase 3 relation lift: an @on_delete(cascade) relation still fires
    // after the relation field is renamed — the rebuilt cascade cache +
    // rewritten rev_edge cover resolve the NEW name.
    let dir = tempfile::tempdir().unwrap();
    let schema_before = parse_schema(
        r#"
        type User {
            name: String
        }
        type Post {
            title: String
            author: User @on_delete(cascade)
        }
        "#,
    )
    .unwrap();
    let db = Database::open(schema_before, dir.path()).unwrap();
    let mut uf = FieldMap::new();
    uf.insert("name".into(), Value::String("Alice".into()));
    let user = db.create("User", uf).unwrap();
    let mut pf = FieldMap::new();
    pf.insert("title".into(), Value::String("Hello".into()));
    pf.insert("author".into(), Value::U64(user.id));
    let post = db.create("Post", pf).unwrap();

    let report = db.rename_field("Post", "author", "writer").unwrap();
    assert_eq!(report.renamed_fields.len(), 1);
    drop(db);

    let schema_after = parse_schema(
        r#"
        type User {
            name: String
        }
        type Post {
            title: String
            writer: User @on_delete(cascade)
        }
        "#,
    )
    .unwrap();
    let db2 = Database::open(schema_after, dir.path()).unwrap();
    assert!(db2.get("Post", post.id).is_ok(), "post survives the rename");
    // Deleting the referenced user cascades to delete the post, resolving
    // the relationship via the renamed `writer` field.
    db2.delete("User", user.id).unwrap();
    assert!(
        db2.get("Post", post.id).is_err(),
        "post must be cascade-deleted via the renamed relation"
    );
    assert!(db2.get("User", user.id).is_err());
}

#[test]
fn rename_many_relation_field_preserves_links() {
    // A MANY relation has no rev_edge covers (covers_rewritten == 0), but
    // the dual catalog re-key + reopen must keep forward links resolvable
    // under the NEW name (edges are rel_id-keyed and stable).
    let dir = tempfile::tempdir().unwrap();
    let schema_before = parse_schema(
        r#"
        type User {
            name: String
            friends: [User]
        }
        "#,
    )
    .unwrap();
    let db = Database::open(schema_before, dir.path()).unwrap();
    let mut a = FieldMap::new();
    a.insert("name".into(), Value::String("A".into()));
    let ua = db.create("User", a).unwrap();
    let mut b = FieldMap::new();
    b.insert("name".into(), Value::String("B".into()));
    let ub = db.create("User", b).unwrap();
    db.link("User", ua.id, "friends", ub.id, None).unwrap();

    let report = db.rename_field("User", "friends", "buddies").unwrap();
    assert_eq!(report.renamed_fields.len(), 1);
    assert_eq!(
        report.renamed_fields[0].covers_rewritten, 0,
        "a many relation carries no rev_edge covers to rewrite"
    );
    drop(db);

    let after = parse_schema(
        r#"
        type User {
            name: String
            buddies: [User]
        }
        "#,
    )
    .unwrap();
    let db2 = Database::open(after, dir.path()).unwrap();
    let links = db2.get_links("User", ua.id, "buddies").unwrap();
    assert_eq!(links.len(), 1, "the link must resolve under the new name");
    assert_eq!(links[0].0, ub.id);
}

/// Rewrite the rev_edge at `rev_key` into the PRE-GH-#26 shape, which
/// also embedded the source's own scalar fields. Covers written today
/// never carry them, but databases written before still do, and the
/// catalog's rename passes must keep those consistent.
fn plant_legacy_source_scalars(db: &DatabaseCore, rev_key: &[u8], scalars: &[(&str, Value)]) {
    let mut txn = db.storage().begin_txn();
    let current = db.storage().get(&txn, rev_key).unwrap().expect("rev_edge exists");
    let mut fields = crate::object::deserialize_fields(&current);
    for (k, v) in scalars {
        fields.insert((*k).into(), v.clone());
    }
    db.storage()
        .put(&mut txn, rev_key, crate::object::serialize_fields(&fields))
        .unwrap();
    db.storage().commit(&mut txn).unwrap();
}

/// rename_field rewrites the embedded source-side FieldMap inside
/// every `r:<target>:<rel>:<source>` reverse-edge cover blob whose
/// source is an object of the renamed type. Without this, the
/// executor's covering-fast-path reads stale field names directly
/// out of the cover bytes (the `cover_v` stamp matches because
/// rename doesn't bump it, so the staleness fall-through never
/// fires). Regression for the PR #6 adversarial-review blocker.
///
/// Setup: User with TWO forward 1:1 relations (`favourite` +
/// `recommendation`) so `build_covering_rev_value` writes a
/// non-empty cover (the empty-when-no-peer optimization at
/// `database.rs::build_covering_rev_value` line 3391-3393 keeps
/// the cover empty for single-relation types).
#[test]
fn rename_field_rewrites_rev_edge_cover_blobs() {
    let dir = tempfile::tempdir().unwrap();
    let schema_before = parse_schema(
        r#"
        type User {
            name: String
            favourite: Movie
            recommendation: Movie
        }
        type Movie {
            title: String
        }
        "#,
    )
    .unwrap();
    let db = Database::open(schema_before, dir.path()).unwrap();

    let mut m1 = FieldMap::new();
    m1.insert("title".into(), Value::String("Inception".into()));
    let movie1 = db.create("Movie", m1).unwrap();
    let mut m2 = FieldMap::new();
    m2.insert("title".into(), Value::String("Tenet".into()));
    let movie2 = db.create("Movie", m2).unwrap();

    let mut user_fields = FieldMap::new();
    user_fields.insert("name".into(), Value::String("Alice".into()));
    let user = db.create("User", user_fields).unwrap();

    // Link both forward 1:1 — the SECOND link triggers
    // `build_covering_rev_value` to write a non-empty cover for
    // BOTH rev_edges (it re-emits the first one as part of the
    // covering pass).
    db.link("User", user.id, "favourite", movie1.id, None).unwrap();
    db.link("User", user.id, "recommendation", movie2.id, None).unwrap();

    // Fresh covers carry no source scalars (GH #26); give this one the
    // legacy shape so the rename's cover pass has something to rewrite.
    use rhypedb_storage::key::KeyBuilder;
    let rec_rel_id = db.rel_ids()["User.recommendation"];
    let rev_key = KeyBuilder::reverse_edge(movie2.id, rec_rel_id, user.id);
    plant_legacy_source_scalars(&db, &rev_key, &[("name", Value::String("Alice".into()))]);

    let report = db.rename_field("User", "name", "handle").unwrap();
    assert_eq!(report.renamed_fields.len(), 1);
    let pair = &report.renamed_fields[0];
    assert_eq!(pair.objects_rewritten, 1);
    assert!(
        pair.covers_rewritten >= 1,
        "expected at least 1 rev_edge cover rewrite, got {}",
        pair.covers_rewritten,
    );

    // Read the rev_edge for the second link directly and assert
    // its embedded FieldMap has `handle` (not `name`).
    let txn = db.storage().begin_txn();
    let rev_val = db
        .storage()
        .get(&txn, &rev_key)
        .unwrap()
        .expect("rev_edge for the linked pair must exist");
    drop(txn);
    assert!(
        !rev_val.is_empty(),
        "rev_edge value must be a non-empty cover (two forward 1:1 → coverable)",
    );
    let cover_fields = crate::object::deserialize_fields(&rev_val);
    assert_eq!(
        cover_fields.get("handle"),
        Some(&Value::String("Alice".into())),
        "rev_edge cover must carry the value under the NEW field name post-rename; got {cover_fields:?}",
    );
    assert!(
        !cover_fields.contains_key("name"),
        "rev_edge cover must NOT retain the OLD field name post-rename; got {cover_fields:?}",
    );
}
