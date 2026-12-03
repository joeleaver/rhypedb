//! `.order_by(...)` pages: the index path and the sort path against a
//! brute-force oracle, cursors shared between them, the residual filter,
//! offsets, the read rule, and the bound on rows read.

use super::*;
use crate::governor::GovernorLimits;

const SCHEMA: &str = r#"
    type Msg @index(place, at desc) @index(at) {
        place: String
        at: i64
        n: u32
        flag: Bool
    }
"#;

fn msg_db(dir: &std::path::Path) -> std::sync::Arc<Database> {
    Database::open(parse_schema(SCHEMA).unwrap(), dir).unwrap()
}

/// `place`: `None` leaves the field absent; `Some(None)` stores `Null`.
fn msg(db: &Database, place: Option<Option<&str>>, at: Option<i64>, n: u32) -> u64 {
    let mut f = FieldMap::new();
    if let Some(place) = place {
        f.insert("place".into(), place.map_or(Value::Null, |p| Value::String(p.into())));
    }
    if let Some(at) = at {
        f.insert("at".into(), Value::I64(at));
    }
    f.insert("n".into(), Value::U32(n));
    f.insert("flag".into(), Value::Bool(!n.is_multiple_of(3)));
    db.create("Msg", f).unwrap().id
}

/// Deterministic rows: four places (one stored `Null`, one absent), many
/// ties on `at`, some rows without `at`.
fn populate(db: &Database, rows: u32) {
    let places = [Some(Some("a")), Some(Some("b")), Some(None), None];
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = |below: u64| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 33) % below
    };
    for n in 0..rows {
        let place = places[next(4) as usize];
        let at = (next(8) != 0).then(|| next(15) as i64 - 7);
        msg(db, place, at, n);
    }
}

/// The ids `keep` accepts, ordered by `at` (nulls first ascending, last
/// descending), ties by id in the same direction.
fn oracle(db: &Database, keep: impl Fn(&Object) -> bool, descending: bool) -> Vec<u64> {
    let mut rows: Vec<(Option<i64>, u64)> = db
        .scan_type("Msg")
        .unwrap()
        .into_iter()
        .filter(|o| keep(o))
        .map(|o| {
            let at = match o.fields.get("at") {
                Some(Value::I64(v)) => Some(*v),
                _ => None,
            };
            (at, o.id)
        })
        .collect();
    rows.sort();
    if descending {
        rows.reverse();
    }
    rows.into_iter().map(|(_, id)| id).collect()
}

fn place_is(o: &Object, place: &str) -> bool {
    matches!(o.fields.get("place"), Some(Value::String(p)) if p == place)
}

fn page(ctx: &ExecContext<'_>, q: &str) -> QueryResult<(Vec<u64>, Option<String>)> {
    match execute(ctx, &parse_query(q)?)? {
        QueryOutput::Page { objects, next_cursor } => {
            Ok((objects.iter().map(|o| o.id).collect(), next_cursor))
        }
        other => panic!("expected a page, got {other:?}"),
    }
}

/// Every page of `base` (a query ending in `.order_by(...)`), `size` rows
/// at a time; also returns each page's cursor.
fn all_pages(ctx: &ExecContext<'_>, base: &str, size: usize) -> (Vec<u64>, Vec<String>) {
    let (mut ids, mut cursors) = (Vec::new(), Vec::new());
    let mut after: Option<String> = None;
    loop {
        let q = match &after {
            Some(c) => format!("{base}.after(\"{c}\").limit({size})"),
            None => format!("{base}.limit({size})"),
        };
        let (rows, next) = page(ctx, &q).unwrap();
        assert!(rows.len() <= size);
        ids.extend(rows);
        match next {
            Some(c) => {
                cursors.push(c.clone());
                after = Some(c);
            }
            None => return (ids, cursors),
        }
    }
}

#[test]
fn index_and_sort_paths_page_the_oracle_with_the_same_cursors() {
    let dir = tempfile::tempdir().unwrap();
    let db = msg_db(dir.path());
    populate(&db, 400);
    let ctx = ExecContext::new(&db, None);
    for place in ["a", "b"] {
        let want = oracle(&db, |o| place_is(o, place), true);
        // `place == P` pins the (place, at desc) index.
        let indexed = format!("Msg.filter(.place == \"{place}\").order_by(.at, desc)");
        // The same set through an `||`, which pins nothing: the sort path.
        let sorted =
            format!("Msg.filter(.place == \"{place}\" || .place == \"{place}\").order_by(.at, desc)");
        for size in [1, 7, 50] {
            let (ids, cursors) = all_pages(&ctx, &indexed, size);
            assert_eq!(ids, want, "index path, place {place}, page size {size}");
            let (sorted_ids, sorted_cursors) = all_pages(&ctx, &sorted, size);
            assert_eq!(sorted_ids, want, "sort path, place {place}, page size {size}");
            assert_eq!(cursors, sorted_cursors, "the two paths issue the same cursors");
        }
    }
    // A type-wide index (`@index(at)`), and an ordering no index has.
    let (ids, _) = all_pages(&ctx, "Msg.order_by(.at)", 33);
    assert_eq!(ids, oracle(&db, |_| true, false));
    let (ids, _) = all_pages(&ctx, "Msg.order_by(.at, desc)", 33);
    assert_eq!(ids, oracle(&db, |_| true, true));
}

#[test]
fn a_cursor_from_one_path_pages_the_other() {
    let dir = tempfile::tempdir().unwrap();
    let db = msg_db(dir.path());
    populate(&db, 200);
    let ctx = ExecContext::new(&db, None);
    let want = oracle(&db, |o| place_is(o, "a"), true);
    let (first, cursor) =
        page(&ctx, "Msg.filter(.place == \"a\").order_by(.at, desc).limit(10)").unwrap();
    let cursor = cursor.unwrap();
    let (second, _) = page(
        &ctx,
        &format!("Msg.filter(.place == \"a\" || .place == \"a\").order_by(.at, desc).after(\"{cursor}\").limit(10)"),
    )
    .unwrap();
    assert_eq!([first, second].concat(), want[..20]);
}

#[test]
fn the_whole_filter_holds_on_the_index_path() {
    let dir = tempfile::tempdir().unwrap();
    let db = msg_db(dir.path());
    populate(&db, 400);
    let ctx = ExecContext::new(&db, None);
    // A residual conjunct, a filter step after the source, and an `||`.
    let base = "Msg.filter(.place == \"a\" && .n > 100).filter(.flag == true || .n < 150).order_by(.at, desc)";
    let want = oracle(
        &db,
        |o| {
            let n = match o.fields["n"] {
                Value::U32(n) => n,
                _ => unreachable!(),
            };
            let flag = o.fields["flag"] == Value::Bool(true);
            place_is(o, "a") && n > 100 && (flag || n < 150)
        },
        true,
    );
    assert!(want.len() > 20, "the residual leaves enough rows to page");
    let (ids, _) = all_pages(&ctx, base, 6);
    assert_eq!(ids, want);
}

#[test]
fn eq_null_matches_stored_null_only() {
    let dir = tempfile::tempdir().unwrap();
    let db = msg_db(dir.path());
    populate(&db, 300);
    let ctx = ExecContext::new(&db, None);
    // The index's null group holds absent and `Null` places alike; the
    // filter matches only a stored `Null`.
    let want = oracle(&db, |o| o.fields.get("place") == Some(&Value::Null), true);
    let (ids, _) = all_pages(&ctx, "Msg.filter(.place == null).order_by(.at, desc)", 9);
    assert_eq!(ids, want);
    assert!(!want.is_empty());
}

#[test]
fn offset_and_limit_window_the_ordering() {
    let dir = tempfile::tempdir().unwrap();
    let db = msg_db(dir.path());
    populate(&db, 200);
    let ctx = ExecContext::new(&db, None);
    let want = oracle(&db, |o| place_is(o, "b"), true);
    for base in [
        "Msg.filter(.place == \"b\").order_by(.at, desc)",
        "Msg.filter(.place == \"b\" || .place == \"b\").order_by(.at, desc)",
    ] {
        let (ids, cursor) = page(&ctx, &format!("{base}.offset(3).limit(4)")).unwrap();
        assert_eq!(ids, want[3..7]);
        let (next, _) = page(&ctx, &format!("{base}.after(\"{}\").limit(2)", cursor.unwrap())).unwrap();
        assert_eq!(next, want[7..9], "the cursor continues after the window");
        let (all, none) = page(&ctx, &format!("{base}.offset(5)")).unwrap();
        assert_eq!(all, want[5..]);
        assert!(none.is_none());
        let (empty, none) = page(&ctx, &format!("{base}.limit(0)")).unwrap();
        assert!(empty.is_empty() && none.is_none());
    }
}

#[test]
fn foreign_and_malformed_cursors_are_refused() {
    let dir = tempfile::tempdir().unwrap();
    let db = msg_db(dir.path());
    populate(&db, 50);
    let ctx = ExecContext::new(&db, None);
    let (_, cursor) = page(&ctx, "Msg.order_by(.at, desc).limit(5)").unwrap();
    let cursor = cursor.unwrap();
    for q in [
        format!("Msg.order_by(.at).after(\"{cursor}\").limit(5)"),
        format!("Msg.order_by(.n, desc).after(\"{cursor}\").limit(5)"),
        "Msg.order_by(.at).after(\"not-a-cursor\")".to_string(),
    ] {
        let err = page(&ctx, &q).unwrap_err();
        assert!(
            matches!(err, QueryError::Engine(rhypedb_engine::EngineError::InvalidPageCursor(_))),
            "{q}: {err:?}"
        );
    }
}

#[test]
fn the_index_path_reads_a_page_not_the_group() {
    let dir = tempfile::tempdir().unwrap();
    let db = msg_db(dir.path());
    for n in 0..2000 {
        msg(&db, Some(Some("big")), Some(n as i64), n);
    }
    let tight = GovernorLimits { max_rows_scanned: 200, ..GovernorLimits::UNLIMITED };
    let ctx = gov_ctx(&db, tight);
    // 50 rows plus one to learn a next page exists: well inside 200.
    let (ids, cursor) =
        page(&ctx, "Msg.filter(.place == \"big\").order_by(.at, desc).limit(50)").unwrap();
    assert_eq!(ids.len(), 50);
    assert!(cursor.is_some());
    // The sort path decodes the whole group first and runs out of budget.
    let ctx = gov_ctx(&db, tight);
    let err = page(&ctx, "Msg.filter(.place == \"big\" || .place == \"big\").order_by(.at, desc).limit(50)")
        .unwrap_err();
    assert!(matches!(err, QueryError::ResourceLimitExceeded(_)), "{err:?}");
}

#[test]
fn pages_hold_only_readable_rows_and_stay_full() {
    let dir = tempfile::tempdir().unwrap();
    let db = msg_db(dir.path());
    populate(&db, 300);
    let rules = std::sync::Arc::new(
        rhypedb_authz::RulesProgram::compile("match Msg { allow read: if resource.flag; }", db.schema())
            .unwrap(),
    );
    let mut ctx = ExecContext::new(&db, None);
    ctx.rules = Some(rules);
    let want = oracle(&db, |o| place_is(o, "a") && o.fields["flag"] == Value::Bool(true), true);
    for base in [
        "Msg.filter(.place == \"a\").order_by(.at, desc)",
        "Msg.filter(.place == \"a\" || .place == \"a\").order_by(.at, desc)",
    ] {
        let (first, _) = page(&ctx, &format!("{base}.limit(8)")).unwrap();
        assert_eq!(first, want[..8], "{base}: a full page of readable rows");
        let (ids, _) = all_pages(&ctx, base, 8);
        assert_eq!(ids, want, "{base}");
    }
}

#[test]
fn pages_see_writes_between_them() {
    let dir = tempfile::tempdir().unwrap();
    let db = msg_db(dir.path());
    let ids: Vec<u64> = (0..30).map(|n| msg(&db, Some(Some("a")), Some(n as i64), n)).collect();
    let ctx = ExecContext::new(&db, None);
    let base = "Msg.filter(.place == \"a\").order_by(.at, desc)";
    let (first, cursor) = page(&ctx, &format!("{base}.limit(10)")).unwrap();
    assert_eq!(first, ids[20..].iter().rev().copied().collect::<Vec<_>>());
    // Delete the row the cursor came from and the next one; insert one
    // before the cursor (not seen) and one after it (seen).
    db.delete("Msg", ids[20]).unwrap();
    db.delete("Msg", ids[19]).unwrap();
    msg(&db, Some(Some("a")), Some(100), 100);
    let late = msg(&db, Some(Some("a")), Some(15), 101);
    let (second, _) = page(&ctx, &format!("{base}.after(\"{}\").limit(5)", cursor.unwrap())).unwrap();
    // `late` ties ids[15] on `at`; descending, the larger id comes first.
    let want: Vec<u64> = vec![ids[18], ids[17], ids[16], late, ids[15]];
    assert_eq!(second, want);
}
