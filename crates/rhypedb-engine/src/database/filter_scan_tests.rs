//! Filter queries on a zone-mapped integer field read each row's current
//! version, whichever file holds it (GH #144).

use rhypedb_schema::parser::parse_schema;
use rhypedb_storage::zone::CompareOp;

use super::*;

fn n(value: i64) -> FieldMap {
    let mut fields = FieldMap::new();
    fields.insert("n".into(), Value::I64(value));
    fields
}

/// Rows created and flushed match; then one is updated so that it no longer
/// does, and another deleted, and those writes flushed to a newer file whose
/// block the zone map rules out. The query must not return the older versions.
#[test]
fn a_filter_query_returns_no_row_whose_newer_version_no_longer_matches() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(parse_schema("type T { n: i64 }").unwrap(), dir.path()).unwrap();
    let updated = db.create("T", n(50)).unwrap().id;
    let deleted = db.create("T", n(50)).unwrap().id;
    let kept = db.create("T", n(50)).unwrap().id;
    db.storage().flush().unwrap();

    db.update("T", updated, n(10)).unwrap();
    db.delete("T", deleted).unwrap();
    db.storage().flush().unwrap();

    let ids = |op, target| -> Vec<u64> {
        let rows = db.filter_scan("T", "n", op, target, None).unwrap();
        rows.iter().map(|object| object.id).collect()
    };
    assert_eq!(ids(CompareOp::Gt, 40), vec![kept]);
    assert_eq!(ids(CompareOp::Eq, 50), vec![kept]);
    assert_eq!(ids(CompareOp::Lt, 40), vec![updated]);

    // And with the current versions in the memtable instead.
    db.update("T", kept, n(5)).unwrap();
    assert_eq!(ids(CompareOp::Gt, 40), Vec::<u64>::new());
}
