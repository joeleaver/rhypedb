//! `link` / `unlink` (and their guarded forms) refuse an `@inverse` field
//! before writing anything. An edge under the inverse field's own relation id
//! would be an orphan: both sides read through the forward relation's edges,
//! so neither would ever show it.

use super::*;
use rhypedb_storage::key::KeyBuilder;
use std::path::Path;
use rhypedb_schema::parser::parse_schema;

fn open(dir: &Path) -> Arc<Database> {
    let schema = parse_schema(
        r#"
        type Page {
            title: String
            parent: Page
            children: [Page] @inverse(Page.parent)
        }
        "#,
    )
    .unwrap();
    Database::open(schema, dir).unwrap()
}

fn page(db: &Database) -> u64 {
    db.create("Page", FieldMap::new()).unwrap().id
}

fn targets(db: &Database, id: u64, field: &str) -> Vec<u64> {
    db.get_links("Page", id, field).unwrap().into_iter().map(|(t, _)| t).collect()
}

/// Every forward and reverse edge stored under `Page.children`'s own
/// relation id, for any of `ids`: what an accepted inverse link would leave.
fn edges_under_inverse_rel(db: &Database, ids: &[u64]) -> usize {
    let rel_id = db.rel_ids["Page.children"];
    let txn = db.storage.begin_txn();
    ids.iter()
        .map(|&id| {
            let fwd = db.scan_prefix_raw(&txn, &KeyBuilder::edge_prefix(id, rel_id)).unwrap();
            let rev = db.scan_prefix_raw(&txn, &KeyBuilder::reverse_edge_prefix(id, rel_id)).unwrap();
            fwd.len() + rev.len()
        })
        .sum()
}

fn assert_refused<T: std::fmt::Debug>(res: EngineResult<T>) {
    match res {
        Err(e @ EngineError::InverseFieldNotLinkable { .. }) => {
            let msg = e.to_string();
            assert!(
                msg.contains("Page.children is the @inverse of Page.parent")
                    && msg.contains("set parent on the Page object"),
                "{msg}"
            );
        }
        other => panic!("expected InverseFieldNotLinkable, got {other:?}"),
    }
}

#[test]
fn link_through_an_inverse_field_is_refused_and_writes_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let (parent, child) = (page(&db), page(&db));

    assert_refused(db.link("Page", parent, "children", child, None));
    assert_refused(db.link_if("Page", parent, "children", child, None, None, &|_| true));

    assert!(targets(&db, parent, "children").is_empty());
    assert!(targets(&db, child, "parent").is_empty());
    assert_eq!(edges_under_inverse_rel(&db, &[parent, child]), 0, "orphan edge written");

    // The forward side is how the relation is made, and both sides see it.
    db.link("Page", child, "parent", parent, None).unwrap();
    assert_eq!(targets(&db, parent, "children"), vec![child]);
    assert_eq!(targets(&db, child, "parent"), vec![parent]);
}

#[test]
fn unlink_through_an_inverse_field_is_refused_and_leaves_the_link() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(dir.path());
    let (parent, child) = (page(&db), page(&db));
    db.link("Page", child, "parent", parent, None).unwrap();

    assert_refused(db.unlink("Page", parent, "children", child));
    assert_refused(db.unlink_if("Page", parent, "children", child, None, &|_| true));

    assert_eq!(targets(&db, parent, "children"), vec![child]);
    assert_eq!(targets(&db, child, "parent"), vec![parent]);
    assert_eq!(edges_under_inverse_rel(&db, &[parent, child]), 0);

    db.unlink("Page", child, "parent", parent).unwrap();
    assert!(targets(&db, parent, "children").is_empty());
}
