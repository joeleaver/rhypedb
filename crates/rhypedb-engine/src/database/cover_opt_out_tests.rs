//! `@indexed(cover: false)` (GH #98): entries without a copy of the object,
//! the same filter results as a covering index, and a store switched either
//! way brought in line by `rewrite_covers`.

use rhypedb_schema::parser::parse_schema;
use rhypedb_storage::key::KeyBuilder;
use rhypedb_storage::zone::CompareOp;

use super::*;

const COVERED: &str = r#"
    type Message {
        seen: Bool @indexed
        date: u64 @indexed
        subject: String
    }
"#;
const SEEN_BARE: &str = r#"
    type Message {
        seen: Bool @indexed(cover: false)
        date: u64 @indexed
        subject: String
    }
"#;

fn open(dir: &std::path::Path, sdl: &str) -> std::sync::Arc<Database> {
    Database::open_with_options(
        parse_schema(sdl).unwrap(),
        dir,
        OpenOptions { background_cover_refresh: false, ..Default::default() },
    )
    .unwrap()
}

fn message(seen: bool, date: u64, subject: &str) -> FieldMap {
    let mut f = FieldMap::new();
    f.insert("seen".into(), Value::Bool(seen));
    f.insert("date".into(), Value::U64(date));
    f.insert("subject".into(), Value::String(subject.into()));
    f
}

/// The same writes in any database: creates (single and batched), an update
/// that moves an entry, one that rewrites its payload in place, a delete.
fn workload(db: &Database) {
    for i in 0..20u64 {
        db.create("Message", message(i % 3 == 0, i, &format!("subject {i}"))).unwrap();
    }
    let batch: Vec<FieldMap> = (20..30u64).map(|i| message(i % 2 == 0, i, "batched")).collect();
    db.create_batch("Message", batch).unwrap();
    let ids: Vec<u64> = all(db).into_iter().map(|(id, _)| id).collect();
    let mut moved = FieldMap::new();
    moved.insert("seen".into(), Value::Bool(true));
    db.update("Message", ids[1], moved).unwrap();
    let mut renamed = FieldMap::new();
    renamed.insert("subject".into(), Value::String("renamed".into()));
    db.update("Message", ids[3], renamed).unwrap();
    db.delete("Message", ids[6]).unwrap();
}

/// Every object by id, as the filter reads return them.
fn all(db: &Database) -> Vec<(u64, FieldMap)> {
    let mut out: Vec<(u64, FieldMap)> = db
        .filter_scan("Message", "date", CompareOp::Ge, 0, None)
        .unwrap()
        .into_iter()
        .map(|o| (o.id, o.fields))
        .collect();
    out.sort_by_key(|(id, _)| *id);
    out
}

/// What filters on both indexes return, in index order.
fn reads(db: &Database) -> Vec<Vec<(u64, FieldMap)>> {
    let rows = |objs: Vec<crate::object::Object>| objs.into_iter().map(|o| (o.id, o.fields)).collect();
    vec![
        rows(db.filter_scan_bool("Message", "seen", CompareOp::Eq, true, None).unwrap()),
        rows(db.filter_scan_bool("Message", "seen", CompareOp::Eq, false, Some(4)).unwrap()),
        rows(db.filter_scan("Message", "date", CompareOp::Ge, 10, None).unwrap()),
    ]
}

/// `(entries, entries with a cover, value bytes)` of `Message.<field>`.
fn entries(db: &Database, field: &str) -> (usize, usize, usize) {
    let type_id = db.type_ids()["Message"];
    let field_id = db.field_ids()[&format!("Message.{field}")];
    let snap = db.storage().read_snapshot();
    let rows = db
        .storage()
        .scan_prefix_at(&snap, &KeyBuilder::field_index_prefix(type_id, field_id))
        .unwrap();
    let covered = rows.iter().filter(|(_, v)| !v.is_empty()).count();
    (rows.len(), covered, rows.iter().map(|(_, v)| v.len()).sum())
}

#[test]
fn bare_entries_read_back_like_covered_ones() {
    let (covered_dir, bare_dir) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let covered = open(covered_dir.path(), COVERED);
    let bare = open(bare_dir.path(), SEEN_BARE);
    workload(&covered);
    workload(&bare);

    let (n, with_cover, _) = entries(&bare, "seen");
    assert_eq!((n, with_cover), (29, 0), "no `seen` entry carries a copy");
    assert_eq!(entries(&bare, "date"), entries(&covered, "date"), "`date` still covers");
    assert_eq!(entries(&covered, "seen").1, 29);
    let reads_bare = reads(&bare);
    assert!(reads_bare.iter().all(|r| !r.is_empty()));
    assert_eq!(reads_bare, reads(&covered));
}

#[test]
fn rewrite_covers_brings_a_switched_field_in_line_both_ways() {
    let dir = tempfile::tempdir().unwrap();
    let (expected, covered_bytes) = {
        let db = open(dir.path(), COVERED);
        workload(&db);
        (reads(&db), entries(&db, "seen").2)
    };

    // Switched off: existing entries keep their copies until the rewrite
    // (both forms read the same), new writes are bare at once.
    let db = open(dir.path(), SEEN_BARE);
    assert_eq!(entries(&db, "seen").1, 29);
    assert_eq!(reads(&db), expected);
    let stats = db.rewrite_covers().unwrap();
    assert_eq!(stats.index_entries_rewritten, 29, "only the `seen` entries changed");
    assert!(covered_bytes > 29 * 20, "{covered_bytes}");
    assert_eq!(entries(&db, "seen"), (29, 0, 0), "every copy dropped");
    assert_eq!(reads(&db), expected);
    assert_eq!(db.rewrite_covers().unwrap().index_entries_rewritten, 0, "a rerun has nothing to do");
    drop(db);

    // And back on: the rewrite restores every copy.
    let db = open(dir.path(), COVERED);
    assert_eq!(db.rewrite_covers().unwrap().index_entries_rewritten, 29);
    assert_eq!(entries(&db, "seen"), (29, 29, covered_bytes));
    assert_eq!(reads(&db), expected);
}
