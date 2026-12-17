//! Secondary indexes on integer fields: filter scans via the index, index
//! maintenance on update / delete / cascade / batch, covering index values, and
//! correctness after a flush.

use rhypedb_schema::parser::parse_schema;

use super::test_support::{count_index_entries, test_schema};
use super::*;

#[test]
fn filter_scan_matches_full_scan_then_filter() {
    // 50 users with ages 1..=50. Filter "age > 30" should return 20.
    use rhypedb_storage::zone::CompareOp;

    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(test_schema(), dir.path()).unwrap();

    for i in 1u32..=50 {
        let mut f = FieldMap::new();
        f.insert("name".into(), Value::String(format!("User{i}")));
        f.insert("email".into(), Value::String(format!("u{i}@example.com")));
        f.insert("age".into(), Value::U32(i));
        db.create("User", f).unwrap();
    }

    let gt = db
        .filter_scan("User", "age", CompareOp::Gt, 30, None)
        .unwrap();
    assert_eq!(gt.len(), 20, "age > 30 should match users with age 31..=50");
    for u in &gt {
        match u.fields.get("age") {
            Some(Value::U32(v)) => assert!(*v > 30, "stray user with age {v}"),
            other => panic!("missing/bad age: {:?}", other),
        }
    }

    let eq = db
        .filter_scan("User", "age", CompareOp::Eq, 25, None)
        .unwrap();
    assert_eq!(eq.len(), 1);
    assert!(matches!(eq[0].fields.get("age"), Some(Value::U32(25))));

    let lt = db
        .filter_scan("User", "age", CompareOp::Lt, 5, None)
        .unwrap();
    assert_eq!(lt.len(), 4, "age < 5 should match users 1..=4");
}

fn indexed_schema() -> Schema {
    parse_schema(
        r#"
        type Movie {
            title: String
            year: u32 @indexed
        }
        "#,
    )
    .unwrap()
}

#[test]
fn indexed_field_create_writes_index_entry() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(indexed_schema(), dir.path()).unwrap();

    let mut f = FieldMap::new();
    f.insert("title".into(), Value::String("Alien".into()));
    f.insert("year".into(), Value::U32(1979));
    db.create("Movie", f).unwrap();

    assert_eq!(count_index_entries(&db), 1);
}

#[test]
fn indexed_field_filter_scan_eq_uses_index() {
    use rhypedb_storage::zone::CompareOp;

    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(indexed_schema(), dir.path()).unwrap();

    // Three at 2000, two at 1990, one at 2010.
    for _ in 0..3 {
        let mut f = FieldMap::new();
        f.insert("title".into(), Value::String("M".into()));
        f.insert("year".into(), Value::U32(2000));
        db.create("Movie", f).unwrap();
    }
    for _ in 0..2 {
        let mut f = FieldMap::new();
        f.insert("title".into(), Value::String("M".into()));
        f.insert("year".into(), Value::U32(1990));
        db.create("Movie", f).unwrap();
    }
    let mut f = FieldMap::new();
    f.insert("title".into(), Value::String("M".into()));
    f.insert("year".into(), Value::U32(2010));
    db.create("Movie", f).unwrap();

    let hits = db
        .filter_scan("Movie", "year", CompareOp::Eq, 2000, None)
        .unwrap();
    assert_eq!(hits.len(), 3);
    for h in &hits {
        assert_eq!(h.fields.get("year"), Some(&Value::U32(2000)));
    }
}

#[test]
fn indexed_field_filter_scan_range_with_limit() {
    use rhypedb_storage::zone::CompareOp;

    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(indexed_schema(), dir.path()).unwrap();

    for y in 1950u32..=2020 {
        let mut f = FieldMap::new();
        f.insert("title".into(), Value::String(format!("M{y}")));
        f.insert("year".into(), Value::U32(y));
        db.create("Movie", f).unwrap();
    }

    let gt = db
        .filter_scan("Movie", "year", CompareOp::Gt, 2010, None)
        .unwrap();
    assert_eq!(gt.len(), 10, "years 2011..=2020 should match");

    let gt_limited = db
        .filter_scan("Movie", "year", CompareOp::Gt, 2010, Some(3))
        .unwrap();
    assert_eq!(gt_limited.len(), 3);

    let lt = db
        .filter_scan("Movie", "year", CompareOp::Lt, 1955, None)
        .unwrap();
    assert_eq!(lt.len(), 5, "years 1950..=1954 should match");

    let le = db
        .filter_scan("Movie", "year", CompareOp::Le, 1952, None)
        .unwrap();
    assert_eq!(le.len(), 3, "years 1950..=1952 should match");
}

#[test]
fn indexed_field_update_updates_index_entry() {
    use rhypedb_storage::zone::CompareOp;

    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(indexed_schema(), dir.path()).unwrap();

    let mut f = FieldMap::new();
    f.insert("title".into(), Value::String("M".into()));
    f.insert("year".into(), Value::U32(1979));
    let movie = db.create("Movie", f).unwrap();
    assert_eq!(count_index_entries(&db), 1);

    // Update the year — old idx entry drops, new one appears.
    let mut upd = FieldMap::new();
    upd.insert("year".into(), Value::U32(1986));
    db.update("Movie", movie.id, upd).unwrap();
    assert_eq!(count_index_entries(&db), 1);

    let old = db
        .filter_scan("Movie", "year", CompareOp::Eq, 1979, None)
        .unwrap();
    assert_eq!(old.len(), 0, "old year value should no longer be indexed");

    let new = db
        .filter_scan("Movie", "year", CompareOp::Eq, 1986, None)
        .unwrap();
    assert_eq!(new.len(), 1);
    assert_eq!(new[0].id, movie.id);
}

#[test]
fn indexed_field_delete_removes_index_entry() {
    use rhypedb_storage::zone::CompareOp;

    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(indexed_schema(), dir.path()).unwrap();

    let mut f1 = FieldMap::new();
    f1.insert("title".into(), Value::String("A".into()));
    f1.insert("year".into(), Value::U32(2000));
    let a = db.create("Movie", f1).unwrap();

    let mut f2 = FieldMap::new();
    f2.insert("title".into(), Value::String("B".into()));
    f2.insert("year".into(), Value::U32(2000));
    db.create("Movie", f2).unwrap();

    assert_eq!(count_index_entries(&db), 2);

    db.delete("Movie", a.id).unwrap();
    assert_eq!(count_index_entries(&db), 1);

    let hits = db
        .filter_scan("Movie", "year", CompareOp::Eq, 2000, None)
        .unwrap();
    assert_eq!(
        hits.len(),
        1,
        "deleted entry must not reappear via the index"
    );
}

#[test]
fn indexed_field_cascade_delete_removes_index_entries() {
    use rhypedb_storage::zone::CompareOp;

    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(
        r#"
        type User { name: String }
        type Movie {
            title: String
            year: u32 @indexed
            owner: User @on_delete(cascade)
        }
        "#,
    )
    .unwrap();
    let db = Database::open(schema, dir.path()).unwrap();

    let mut uf = FieldMap::new();
    uf.insert("name".into(), Value::String("Alice".into()));
    let alice = db.create("User", uf).unwrap();

    for y in [1979u32, 1986, 1993] {
        let mut f = FieldMap::new();
        f.insert("title".into(), Value::String(format!("M{y}")));
        f.insert("year".into(), Value::U32(y));
        let m = db.create("Movie", f).unwrap();
        db.link("Movie", m.id, "owner", alice.id, None).unwrap();
    }
    assert_eq!(count_index_entries(&db), 3);

    db.delete("User", alice.id).unwrap();
    assert_eq!(
        count_index_entries(&db),
        0,
        "cascade-deleted movies must also drop their secondary-index entries"
    );

    let hits = db
        .filter_scan("Movie", "year", CompareOp::Eq, 1986, None)
        .unwrap();
    assert_eq!(hits.len(), 0);
}

#[test]
fn indexed_field_batch_writes_index_entries() {
    use rhypedb_storage::zone::CompareOp;

    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(indexed_schema(), dir.path()).unwrap();

    let rows: Vec<FieldMap> = (1950u32..1960)
        .map(|y| {
            let mut f = FieldMap::new();
            f.insert("title".into(), Value::String(format!("M{y}")));
            f.insert("year".into(), Value::U32(y));
            f
        })
        .collect();
    db.create_batch("Movie", rows).unwrap();

    assert_eq!(count_index_entries(&db), 10);

    let mid = db
        .filter_scan("Movie", "year", CompareOp::Eq, 1955, None)
        .unwrap();
    assert_eq!(mid.len(), 1);
}

#[test]
fn indexed_field_covering_returns_full_fieldmap() {
    // Covering index: filter_scan should return Movies with their full
    // FieldMap (title + year) populated from the index entry value,
    // without doing a per-id get_many probe.
    use rhypedb_storage::zone::CompareOp;

    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(indexed_schema(), dir.path()).unwrap();

    for y in 2010u32..=2015 {
        let mut f = FieldMap::new();
        f.insert("title".into(), Value::String(format!("Movie of {y}")));
        f.insert("year".into(), Value::U32(y));
        db.create("Movie", f).unwrap();
    }

    let hits = db
        .filter_scan("Movie", "year", CompareOp::Eq, 2013, None)
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].fields.get("year"), Some(&Value::U32(2013)));
    assert_eq!(
        hits[0].fields.get("title"),
        Some(&Value::String("Movie of 2013".into())),
        "covering index must surface the title field, not just the indexed value"
    );

    let range = db
        .filter_scan("Movie", "year", CompareOp::Gt, 2012, Some(3))
        .unwrap();
    assert_eq!(range.len(), 3);
    for h in &range {
        assert!(h.fields.contains_key("title"));
        assert!(h.fields.contains_key("year"));
    }
}

#[test]
fn indexed_field_covering_value_refreshes_on_non_indexed_update() {
    // Covering value is the full FieldMap. An update to a NON-indexed
    // field (title) must also rewrite the covering value, otherwise the
    // filter_scan reads back stale data.
    use rhypedb_storage::zone::CompareOp;

    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(indexed_schema(), dir.path()).unwrap();

    let mut f = FieldMap::new();
    f.insert("title".into(), Value::String("Old Title".into()));
    f.insert("year".into(), Value::U32(1999));
    let movie = db.create("Movie", f).unwrap();

    // Update the title; year stays the same.
    let mut upd = FieldMap::new();
    upd.insert("title".into(), Value::String("New Title".into()));
    db.update("Movie", movie.id, upd).unwrap();

    // filter_scan via index should see the NEW title, not the stale Old Title.
    let hits = db
        .filter_scan("Movie", "year", CompareOp::Eq, 1999, None)
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(
        hits[0].fields.get("title"),
        Some(&Value::String("New Title".into())),
        "covering value must be refreshed even when only a non-indexed field changed"
    );
}

/// Regression (prod disk-fill): `Database::open` drops txns without
/// commit/abort on its open/rebuild paths. That used to leak an MVCC snapshot
/// hold pinned at the open-time version, so compaction kept every version of
/// a hot object forever. After open + N flushed updates + compact, the old
/// versions must be GC'd: the files hold about one version's worth of data.
/// (A snapshot that IS held keeps them: that is what it is for.)
#[test]
fn open_then_hot_updates_compact_away_old_versions() {
    const BODY: usize = 8 * 1024;
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(
        parse_schema("type Doc { body: String  n: u32 }").unwrap(),
        dir.path(),
    )
    .unwrap();
    let tm = db.storage().txn_manager();
    assert_eq!(tm.min_active_snapshot(), u64::MAX, "open leaked a snapshot hold");

    // Text that does not compress, so the files' size counts the versions.
    let mut x = 1u64;
    let body: String = std::iter::repeat_with(|| {
        x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        char::from(b' ' + ((x >> 33) % 94) as u8)
    })
    .take(BODY)
    .collect();
    let mut f = FieldMap::new();
    f.insert("body".into(), Value::String(body));
    f.insert("n".into(), Value::U32(0));
    let id = db.create("Doc", f).unwrap().id;
    db.storage().flush().unwrap();
    let early = db.storage().read_snapshot();
    let update = |n: u32| {
        let mut u = FieldMap::new();
        u.insert("n".into(), Value::U32(n));
        db.update("Doc", id, u).unwrap();
        db.storage().flush().unwrap();
    };
    let sst_bytes = || -> u64 {
        std::fs::read_dir(dir.path().join("sst"))
            .unwrap()
            .map(|e| e.unwrap().metadata().unwrap().len())
            .sum()
    };

    for n in 1..=20u32 {
        update(n);
    }
    // An update whose target is missing returns Err via `?` mid-txn — the
    // error-path drop must release too.
    assert!(db.update("Doc", id + 999, FieldMap::new()).is_err());
    assert_eq!(tm.active_snapshot_stats(), (1, 1), "only `early` is held");

    db.storage().compact().unwrap();
    let old = db.get_many_at(&early, "Doc", &[id]).unwrap();
    assert_eq!(old[0].fields.get("n"), Some(&Value::U32(0)), "held, so kept");
    assert!(sst_bytes() > 15 * BODY as u64);

    drop(early);
    update(21);
    db.storage().compact().unwrap();
    assert!(
        sst_bytes() < 3 * BODY as u64,
        "the old versions must be garbage-collected, but the files hold {} bytes",
        sst_bytes()
    );
    let latest = db.get("Doc", id).unwrap();
    assert_eq!(latest.fields.get("n"), Some(&Value::U32(21)));
}

#[test]
fn indexed_field_correct_after_flush() {
    // SST + memtable path: half the data is on disk, half is in memory.
    // Both layers must contribute index entries to the prefix scan.
    use rhypedb_storage::zone::CompareOp;

    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(indexed_schema(), dir.path()).unwrap();

    for y in 1950u32..1960 {
        let mut f = FieldMap::new();
        f.insert("title".into(), Value::String(format!("M{y}")));
        f.insert("year".into(), Value::U32(y));
        db.create("Movie", f).unwrap();
    }
    db.storage().flush().unwrap();

    for y in 1960u32..1970 {
        let mut f = FieldMap::new();
        f.insert("title".into(), Value::String(format!("M{y}")));
        f.insert("year".into(), Value::U32(y));
        db.create("Movie", f).unwrap();
    }

    let gt = db
        .filter_scan("Movie", "year", CompareOp::Gt, 1954, None)
        .unwrap();
    assert_eq!(
        gt.len(),
        15,
        "should include 1955..=1969 across both flushed SST and active memtable"
    );
}

#[test]
fn filter_scan_correct_after_flush() {
    // Force a flush mid-create so the predicate spans both memtable
    // (no zone map) and SST (zone map). Result must still be correct.
    use rhypedb_storage::zone::CompareOp;

    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(test_schema(), dir.path()).unwrap();

    for i in 1u32..=20 {
        let mut f = FieldMap::new();
        f.insert("name".into(), Value::String(format!("U{i}")));
        f.insert("email".into(), Value::String(format!("u{i}@x")));
        f.insert("age".into(), Value::U32(i));
        db.create("User", f).unwrap();
    }
    db.storage().flush().unwrap();

    // Add 20 more after the flush — these live in the memtable, with
    // no zone map, so filter_scan must still find them via the
    // memtable's full-scan fallback path.
    for i in 21u32..=40 {
        let mut f = FieldMap::new();
        f.insert("name".into(), Value::String(format!("U{i}")));
        f.insert("email".into(), Value::String(format!("u{i}@x")));
        f.insert("age".into(), Value::U32(i));
        db.create("User", f).unwrap();
    }

    let gt = db
        .filter_scan("User", "age", CompareOp::Gt, 15, None)
        .unwrap();
    assert_eq!(gt.len(), 25, "should include 16..=40");
}
