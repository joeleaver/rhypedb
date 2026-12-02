//! `.link(.field, Target.get(id))` and `.unlink(.field, Target.get(id))` name
//! the source's relation field, which a type with several relation fields to
//! the same target type (a `parent` and its `@inverse` `children`, say) needs:
//! the unnamed form can't tell them apart and refuses. The unnamed form keeps
//! working wherever it is unambiguous. An `@inverse` field is never linked
//! directly, named or not: the error shows the forward-side query instead.

use std::sync::Arc;

use rhypedb_engine::database::Database;
use rhypedb_engine::object::{FieldMap, Value};
use rhypedb_query::QueryError;
use rhypedb_query::executor::{ExecContext, QueryOutput, execute};
use rhypedb_query::parser::parse_query;
use rhypedb_schema::parser::parse_schema;

const SDL: &str = r#"
type Page {
    title: String
    parent: Page
    children: [Page] @inverse(Page.parent)
    related: [Page] {
        weight: f64
    }
}
type Site {
    home: Page
}
type Author {
    posts: [Post] @inverse(Post.author)
}
type Post {
    author: Author
    tags: [Tag]
    featured: [Tag]
}
type Tag {
    tagged: [Post] @inverse(Post.tags)
    featuring: [Post] @inverse(Post.featured)
}
type Folder {
    contents: [Folder] @inverse(Folder.up)
    up: Folder
}
"#;

fn open(dir: &std::path::Path) -> Arc<Database> {
    Database::open(parse_schema(SDL).unwrap(), dir).unwrap()
}

fn run(db: &Database, q: &str) -> Result<QueryOutput, QueryError> {
    execute(&ExecContext::new(db, None), &parse_query(q).unwrap())
}

fn page(db: &Database, title: &str) -> u64 {
    let mut f = FieldMap::new();
    f.insert("title".into(), Value::String(title.into()));
    db.create("Page", f).unwrap().id
}

fn links(db: &Database, ty: &str, id: u64, field: &str) -> Vec<u64> {
    db.get_links(ty, id, field).unwrap().into_iter().map(|(t, _)| t).collect()
}

fn ids(out: QueryOutput) -> Vec<u64> {
    match out {
        QueryOutput::Objects(o) => o.iter().map(|o| o.id).collect(),
        other => panic!("expected rows, got {other:?}"),
    }
}

fn invalid_argument(out: Result<QueryOutput, QueryError>) -> String {
    match out {
        Err(QueryError::InvalidArgument(msg)) => msg,
        other => panic!("expected InvalidArgument, got {other:?}"),
    }
}

#[test]
fn the_unnamed_form_is_ambiguous_with_several_fields_and_says_how_to_fix_it() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let (a, b) = (page(&db, "a"), page(&db, "b"));
    for q in [
        format!("Page.get({a}).link(Page.get({b}))"),
        format!("Page.get({a}).unlink(Page.get({b}))"),
    ] {
        let msg = invalid_argument(run(&db, &q));
        assert!(msg.contains("ambiguous") && msg.contains("name the field"), "{msg}");
        assert!(msg.contains("`.link(.parent, Page.get(id))`"), "{msg}");
    }
    assert!(links(&db, "Page", a, "parent").is_empty());
}

/// The hint names a field a link can write, even when an `@inverse` field
/// comes first in the type.
#[test]
fn the_ambiguity_hint_suggests_a_forward_field() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let (a, b) = (folder(&db), folder(&db));
    let msg = invalid_argument(run(&db, &format!("Folder.get({a}).link(Folder.get({b}))")));
    assert!(msg.contains("ambiguous") && msg.contains("`.link(.up, Folder.get(id))`"), "{msg}");
    assert!(links(&db, "Folder", a, "up").is_empty());
}

#[test]
fn a_named_inverse_field_is_refused_with_the_forward_query() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let (parent, child) = (page(&db, "parent"), page(&db, "child"));
    let forward = "`Page.get(other_id).link(.parent, Page.get(this_id))`";

    let msg = invalid_argument(run(&db, &format!("Page.get({parent}).link(.children, Page.get({child}))")));
    assert!(msg.contains("Page.children is the @inverse of Page.parent") && msg.contains(forward), "{msg}");
    assert!(ids(run(&db, &format!("Page.get({parent}).children")).unwrap()).is_empty());
    assert!(links(&db, "Page", child, "parent").is_empty());

    // Unlinking through the inverse leaves a forward-made link in place.
    run(&db, &format!("Page.get({child}).link(.parent, Page.get({parent}))")).unwrap();
    let msg = invalid_argument(run(&db, &format!("Page.get({parent}).unlink(.children, Page.get({child}))")));
    assert!(msg.contains("Page.children is the @inverse of Page.parent") && msg.contains(forward), "{msg}");
    assert_eq!(ids(run(&db, &format!("Page.get({parent}).children")).unwrap()), vec![child]);
    assert_eq!(links(&db, "Page", child, "parent"), vec![parent]);
}

/// The unnamed form whose only candidate is an inverse field is refused the
/// same way, rather than writing an edge no read returns.
#[test]
fn an_unnamed_link_whose_only_field_is_an_inverse_is_refused() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let author = db.create("Author", FieldMap::new()).unwrap().id;
    let post = db.create("Post", FieldMap::new()).unwrap().id;
    let forward = "`Post.get(other_id).link(.author, Author.get(this_id))`";
    for q in [
        format!("Author.get({author}).link(Post.get({post}))"),
        format!("Author.get({author}).unlink(Post.get({post}))"),
    ] {
        let msg = invalid_argument(run(&db, &q));
        assert!(msg.contains("Author.posts is the @inverse of Post.author") && msg.contains(forward), "{msg}");
    }
    assert!(ids(run(&db, &format!("Author.get({author}).posts")).unwrap()).is_empty());
    assert!(links(&db, "Post", post, "author").is_empty());

    // The forward side links, and the inverse reads it.
    run(&db, &format!("Post.get({post}).link(Author.get({author}))")).unwrap();
    assert_eq!(ids(run(&db, &format!("Author.get({author}).posts")).unwrap()), vec![post]);
}

/// Several candidates that are all inverse fields: still ambiguous, and the
/// hint points at the forward side since none is linkable from this one.
#[test]
fn several_inverse_only_candidates_point_to_the_forward_side() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let tag = db.create("Tag", FieldMap::new()).unwrap().id;
    let post = db.create("Post", FieldMap::new()).unwrap().id;
    let msg = invalid_argument(run(&db, &format!("Tag.get({tag}).link(Post.get({post}))")));
    assert!(
        msg.contains("ambiguous")
            && msg.contains("all of them are @inverse fields")
            && msg.contains("`Post.get(other_id).link(.tags, Tag.get(this_id))`"),
        "{msg}"
    );
    assert!(links(&db, "Post", post, "tags").is_empty());
}

fn folder(db: &Database) -> u64 {
    db.create("Folder", FieldMap::new()).unwrap().id
}

#[test]
fn a_named_field_links_and_unlinks_exactly_that_relation() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let (child, parent, other) = (page(&db, "child"), page(&db, "parent"), page(&db, "other"));

    run(&db, &format!("Page.get({child}).link(.parent, Page.get({parent}))")).unwrap();
    assert_eq!(links(&db, "Page", child, "parent"), vec![parent]);
    assert!(links(&db, "Page", child, "related").is_empty());
    // The inverse reflects the link.
    assert_eq!(ids(run(&db, &format!("Page.get({parent}).children")).unwrap()), vec![child]);

    // A different field to the same type, with edge fields.
    run(
        &db,
        &format!("Page.get({child}).link(.related, Page.get({other}), {{ weight: 2 }})"),
    )
    .unwrap();
    let related = db.get_links("Page", child, "related").unwrap();
    assert_eq!(related.len(), 1);
    assert_eq!(related[0].0, other);
    assert_eq!(related[0].1.get("weight"), Some(&Value::F64(2.0)), "edge literal coerced to f64");
    assert_eq!(links(&db, "Page", child, "parent"), vec![parent], "parent untouched");

    // Unlinking one field leaves the other alone.
    run(&db, &format!("Page.get({child}).unlink(.parent, Page.get({parent}))")).unwrap();
    assert!(links(&db, "Page", child, "parent").is_empty());
    assert!(ids(run(&db, &format!("Page.get({parent}).children")).unwrap()).is_empty());
    assert_eq!(links(&db, "Page", child, "related"), vec![other]);
    run(&db, &format!("Page.get({child}).unlink(.related, Page.get({other}))")).unwrap();
    assert!(links(&db, "Page", child, "related").is_empty());
}

#[test]
fn a_named_field_works_after_a_set_source() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let root = page(&db, "root");
    let kids: Vec<u64> = (0..3).map(|i| page(&db, &format!("kid{i}"))).collect();
    run(&db, &format!(r#"Page.filter(.title != "root").link(.parent, Page.get({root}))"#)).unwrap();
    let mut got = ids(run(&db, &format!("Page.get({root}).children")).unwrap());
    got.sort_unstable();
    assert_eq!(got, kids);
}

#[test]
fn the_unnamed_form_still_works_when_unambiguous() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let home = page(&db, "home");
    let site = db.create("Site", FieldMap::new()).unwrap().id;
    run(&db, &format!("Site.get({site}).link(Page.get({home}))")).unwrap();
    assert_eq!(links(&db, "Site", site, "home"), vec![home]);
    run(&db, &format!("Site.get({site}).unlink(Page.get({home}))")).unwrap();
    assert!(links(&db, "Site", site, "home").is_empty());
    // And naming the only field is equally fine.
    run(&db, &format!("Site.get({site}).link(.home, Page.get({home}))")).unwrap();
    assert_eq!(links(&db, "Site", site, "home"), vec![home]);
}

#[test]
fn a_wrong_named_field_is_refused_before_anything_is_written() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let a = page(&db, "a");
    let site = db.create("Site", FieldMap::new()).unwrap().id;
    let cases = [
        (format!("Page.get({a}).link(.nope, Page.get({a}))"), "has no field `nope`"),
        (format!("Page.get({a}).link(.title, Page.get({a}))"), "not a relation field"),
        (format!("Site.get({site}).link(.home, Site.get({site}))"), "points to Page, not Site"),
        (format!("Page.get({a}).unlink(.nope, Page.get({a}))"), "has no field `nope`"),
        (format!("Site.get({site}).unlink(.home, Site.get({site}))"), "points to Page, not Site"),
    ];
    for (q, want) in cases {
        let msg = invalid_argument(run(&db, &q));
        assert!(msg.contains(want), "{q}: {msg}");
    }
    assert!(links(&db, "Site", site, "home").is_empty());
    assert!(links(&db, "Page", a, "parent").is_empty());
}
