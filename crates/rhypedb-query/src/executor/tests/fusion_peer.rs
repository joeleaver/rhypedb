use super::*;
use crate::parser::parse_query;
use rhypedb_engine::database::OpenOptions;
use rhypedb_schema::parser::parse_schema;

fn named(db: &Database, ty: &str, v: &str) -> u64 {
    let mut f = FieldMap::new();
    f.insert("name".into(), Value::String(v.into()));
    db.create(ty, f).unwrap().id
}

fn ids(db: &Database, q: &str) -> Vec<u64> {
    let q = parse_query(q).unwrap();
    let mut ids: Vec<u64> = match execute(&ExecContext::new(db, None), &q).unwrap() {
        QueryOutput::Objects(o) => o.iter().map(|o| o.id).collect(),
        QueryOutput::IdSet { ids, .. } => ids,
        other => panic!("unexpected {other:?}"),
    };
    ids.sort_unstable();
    ids
}

#[test]
fn inverse_then_to_one_follows_link_order_and_relinks() {
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(
        r#"
            type User { name: String  ratings: [Rating] @inverse(Rating.user) }
            type Movie { name: String  ratings: [Rating] @inverse(Rating.movie) }
            type Rating { stars: u32  user: User  movie: Movie }
            "#,
    )
    .unwrap();
    let db = Database::open(schema, dir.path()).unwrap();
    let (u1, u2, u3) = (named(&db, "User", "u1"), named(&db, "User", "u2"), named(&db, "User", "u3"));
    let m = named(&db, "Movie", "m");
    let r1 = db.create("Rating", FieldMap::new()).unwrap().id;
    let r2 = db.create("Rating", FieldMap::new()).unwrap().id;
    db.link("Rating", r1, "user", u1, None).unwrap();
    db.link("Rating", r1, "movie", m, None).unwrap();
    // The other order: r2's Movie-side edge is written before its user.
    db.link("Rating", r2, "movie", m, None).unwrap();
    db.link("Rating", r2, "user", u2, None).unwrap();
    let q = format!("Movie.get({m}).ratings.user");
    assert_eq!(ids(&db, &q), vec![u1, u2]);

    db.unlink("Rating", r1, "user", u1).unwrap();
    db.link("Rating", r1, "user", u3, None).unwrap();
    assert_eq!(ids(&db, &q), vec![u2, u3]);
}

#[test]
fn a_probed_object_in_a_mixed_hop_keeps_its_next_hop() {
    // Movie.ratings → fused Users (from covers); updating u1 stales its
    // cover so u1 is probed from `o:` — a blob with no relation ids. The
    // next 1:1 hop (`country`) must still reach u1's country.
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(
        r#"
            type Country { name: String  users: [User] @inverse(User.country) }
            type User { name: String  country: Country  ratings: [Rating] @inverse(Rating.user) }
            type Movie { name: String  ratings: [Rating] @inverse(Rating.movie) }
            type Rating { stars: u32  user: User  movie: Movie }
            "#,
    )
    .unwrap();
    let opts = OpenOptions {
        background_cover_refresh: false,
        ..Default::default()
    };
    let db = Database::open_with_options(schema, dir.path(), opts).unwrap();
    let (c1, c2) = (named(&db, "Country", "c1"), named(&db, "Country", "c2"));
    let (u1, u2) = (named(&db, "User", "u1"), named(&db, "User", "u2"));
    db.link("User", u1, "country", c1, None).unwrap();
    db.link("User", u2, "country", c2, None).unwrap();
    let m = named(&db, "Movie", "m");
    for u in [u1, u2] {
        let r = db.create("Rating", FieldMap::new()).unwrap().id;
        db.link("Rating", r, "user", u, None).unwrap();
        db.link("Rating", r, "movie", m, None).unwrap();
    }
    let q = format!("Movie.get({m}).ratings.user.country");
    assert_eq!(ids(&db, &q), vec![c1, c2]);

    let mut f = FieldMap::new();
    f.insert("name".into(), Value::String("renamed".into()));
    db.update("User", u1, f).unwrap();
    assert_eq!(ids(&db, &q), vec![c1, c2]);
}
/// GH #54: a field rename must not leave fused rows carrying the old
/// name — the copies in reverse-edge covers predate the rename.
#[test]
fn a_fused_hop_after_a_rename_returns_the_new_field_name() {
    let dir = tempfile::tempdir().unwrap();
    let before = r#"
            type User { name: String  favourite: Movie  recommendation: Movie }
            type Movie { NAME: String  recommended_to: [User] @inverse(User.recommendation) }
        "#;
    let opts = || OpenOptions {
        background_cover_refresh: false,
        ..Default::default()
    };
    let rows = |db: &Database, q: &str| -> Vec<FieldMap> {
        let q = parse_query(q).unwrap();
        match execute(&ExecContext::new(db, None), &q).unwrap() {
            QueryOutput::Objects(mut o) => o
                .iter_mut()
                .map(|o| {
                    o.ensure_fields_deserialized();
                    o.fields.clone()
                })
                .collect(),
            other => panic!("unexpected {other:?}"),
        }
    };
    let (m1, m2);
    {
        let db = Database::open_with_options(parse_schema(&before.replace("NAME", "title")).unwrap(), dir.path(), opts()).unwrap();
        let mut f = FieldMap::new();
        f.insert("title".into(), Value::String("Inception".into()));
        m1 = db.create("Movie", f).unwrap().id;
        m2 = db.create("Movie", FieldMap::new()).unwrap().id;
        let u = db.create("User", FieldMap::new()).unwrap().id;
        db.link("User", u, "favourite", m1, None).unwrap();
        db.link("User", u, "recommendation", m2, None).unwrap();
        let got = rows(&db, &format!("Movie.get({m2}).recommended_to.favourite"));
        assert_eq!(got.len(), 1);
        assert_eq!(got[0].get("title"), Some(&Value::String("Inception".into())));
        db.rename_field("Movie", "title", "headline").unwrap();
    }
    let db = Database::open_with_options(parse_schema(&before.replace("NAME", "headline")).unwrap(), dir.path(), opts()).unwrap();
    let got = rows(&db, &format!("Movie.get({m2}).recommended_to.favourite"));
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].get("headline"), Some(&Value::String("Inception".into())), "{got:?}");
    assert!(!got[0].contains_key("title"), "old name leaked: {got:?}");
    let _ = m1;
}
