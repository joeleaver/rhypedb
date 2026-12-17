//! Page reads against the oracle: both directions, ties, nulls, paging
//! under concurrent writes, and the bound on entries read.

use super::support::{
    FEED, Lcg, fields, index_entry_count, msg, open, oracle, page_all, sort_all,
};
use crate::database::{OrderedPageRequest, PageCursor};
use crate::object::Value;
use crate::error::EngineError;

const PLACES: [Option<&str>; 4] = [Some("a"), Some("b"), Some("c"), None];

fn place_value(place: Option<&str>) -> Value {
    place.map_or(Value::Null, |p| Value::String(p.into()))
}

/// Random rows with many ties on `at` and some absent fields.
fn populate(db: &crate::database::Database, rows: u32, seed: u64) {
    let mut rng = Lcg(seed);
    for n in 0..rows {
        let place = PLACES[rng.below(4) as usize];
        let at = match rng.below(10) {
            0 => None,
            _ => Some(rng.below(20) as i64 - 10),
        };
        msg(db, place, at, n);
    }
}

#[test]
fn every_group_and_direction_matches_the_oracle() {
    let db = open(FEED);
    populate(&db, 400, 7);
    for place in PLACES {
        let eq = [("place", place_value(place))];
        for descending in [false, true] {
            let want = oracle(&db, &eq, "at", descending);
            assert!(!want.is_empty());
            for limit in [1, 7, 1000] {
                assert_eq!(page_all(&db, &eq, "at", descending, limit), want, "{place:?}");
                assert_eq!(sort_all(&db, &eq, "at", descending, limit), want, "{place:?}");
            }
        }
    }
    // No equality fields: the whole type in `at` order.
    assert_eq!(page_all(&db, &[], "at", false, 13), oracle(&db, &[], "at", false));
}

#[test]
fn strings_order_bytewise_including_prefixes_and_zero_bytes() {
    let db = open(FEED);
    for (n, p) in ["ab", "a", "a\0", "a\0\0b", "", "b", "\u{7f}", "é", "a\u{1}"].iter().enumerate() {
        msg(&db, Some(p), None, n as u32);
        msg(&db, Some(p), None, 100 + n as u32);
    }
    msg(&db, None, None, 999);
    assert_eq!(page_all(&db, &[], "place", false, 3), oracle(&db, &[], "place", false));
    assert_eq!(sort_all(&db, &[], "place", false, 3), oracle(&db, &[], "place", false));
}

#[test]
fn floats_order_numerically_and_zeroes_tie() {
    let db = open(FEED);
    for (n, s) in [0.0, -0.0, 1.5, -1.5, f64::INFINITY, f64::NEG_INFINITY, 1e-300, -0.0, 2.0]
        .into_iter()
        .enumerate()
    {
        db.create("Msg", fields(&[("score", Value::F64(s)), ("n", Value::U32(n as u32))]))
            .unwrap();
    }
    db.create("Msg", fields(&[("n", Value::U32(99))])).unwrap();
    let want = oracle(&db, &[], "score", true);
    assert_eq!(page_all(&db, &[], "score", true, 2), want);
    assert_eq!(sort_all(&db, &[], "score", true, 2), want);
    // Nulls last when descending.
    let last = db.get("Msg", *want.last().unwrap()).unwrap();
    assert_eq!(last.fields.get("score"), None);
}

#[test]
fn a_cursor_pages_both_paths_alike() {
    let db = open(FEED);
    populate(&db, 120, 11);
    let eq = [("place", Value::String("a".into()))];
    let first = db
        .ordered_page(
            "Msg",
            &OrderedPageRequest {
                eq: &eq,
                order_field: "at",
                descending: true,
                after: None,
                limit: 5,
            },
        )
        .unwrap();
    let cursor = first.next_cursor.unwrap();
    let rest_index = db
        .ordered_page(
            "Msg",
            &OrderedPageRequest {
                eq: &eq,
                order_field: "at",
                descending: true,
                after: Some(&cursor),
                limit: 1000,
            },
        )
        .unwrap();
    let matches = oracle(&db, &eq, "at", true)
        .into_iter()
        .map(|id| db.get("Msg", id).unwrap())
        .collect();
    let (rest_sort, next) =
        db.order_objects("Msg", matches, "at", true, Some(&cursor), None).unwrap();
    assert!(next.is_none());
    let ids = |v: &[crate::object::Object]| v.iter().map(|o| o.id).collect::<Vec<_>>();
    assert_eq!(ids(&rest_index.objects), ids(&rest_sort));
    let mut all = ids(&first.objects);
    all.extend(ids(&rest_sort));
    assert_eq!(all, oracle(&db, &eq, "at", true));
}

#[test]
fn paging_sees_writes_after_the_cursor_and_not_before() {
    let db = open(FEED);
    for at in 0..20 {
        msg(&db, Some("p"), Some(at * 10), at as u32);
    }
    let eq = [("place", Value::String("p".into()))];
    let read = |after: Option<&PageCursor>, limit| {
        db.ordered_page(
            "Msg",
            &OrderedPageRequest { eq: &eq, order_field: "at", descending: true, after, limit },
        )
        .unwrap()
    };
    let at_of = |id| db.get("Msg", id).unwrap().fields["at"].clone();

    // Page 1: at 190..150.
    let page1 = read(None, 5);
    let cursor = page1.next_cursor.clone().unwrap();
    assert_eq!(at_of(page1.objects[4].id), Value::I64(150));

    // Between pages: a newer row (before the cursor: not seen), an older one
    // (after it: seen), a tie with the cursor row (an id above it sorts
    // before it in a descending order, so not seen), a delete of a row the
    // next page would hold, and a delete of the cursor row itself.
    msg(&db, Some("p"), Some(500), 100);
    let older = msg(&db, Some("p"), Some(145), 101);
    let tie = msg(&db, Some("p"), Some(150), 102);
    let doomed = oracle(&db, &eq, "at", true)
        .into_iter()
        .find(|id| at_of(*id) == Value::I64(120))
        .unwrap();
    db.delete("Msg", doomed).unwrap();
    db.delete("Msg", page1.objects[4].id).unwrap();
    // Moving a row from before the cursor to after it makes it appear again
    // on a later page; moving one out of the group hides it.
    let moved = page1.objects[0].id;
    db.update("Msg", moved, fields(&[("at", Value::I64(5))])).unwrap();
    let left = oracle(&db, &eq, "at", true)
        .into_iter()
        .find(|id| at_of(*id) == Value::I64(100))
        .unwrap();
    db.update("Msg", left, fields(&[("place", Value::String("q".into()))])).unwrap();

    let rest = read(Some(&cursor), 1000);
    let rest: Vec<u64> = rest.objects.iter().map(|o| o.id).collect();
    assert!(rest.contains(&older));
    assert!(!rest.contains(&tie));
    assert!(!rest.contains(&doomed));
    assert!(!rest.contains(&left));
    assert!(rest.contains(&moved));
    // Exactly the oracle's rows after the cursor position.
    let want: Vec<u64> = oracle(&db, &eq, "at", true)
        .into_iter()
        .filter(|id| match at_of(*id) {
            Value::I64(at) => at < 150 || (at == 150 && *id < page1.objects[4].id),
            _ => true,
        })
        .collect();
    assert_eq!(rest, want);
}

#[test]
fn a_page_reads_limit_plus_one_entries_however_large_the_group() {
    let db = open(FEED);
    for n in 0..2000 {
        msg(&db, Some("big"), Some(n as i64), n);
    }
    for n in 0..50 {
        msg(&db, Some("small"), Some(n as i64), n);
    }
    let eq = [("place", Value::String("big".into()))];
    let mut after = None;
    let mut pages = 0;
    loop {
        let page = db
            .ordered_page(
                "Msg",
                &OrderedPageRequest {
                    eq: &eq,
                    order_field: "at",
                    descending: true,
                    after: after.as_ref(),
                    limit: 50,
                },
            )
            .unwrap();
        pages += 1;
        // 50 rows and one more to learn there is a next page; the last
        // page has no row after it to read.
        let expected = if pages < 40 { 51 } else { 50 };
        assert_eq!(page.entries_read, expected, "page {pages}");
        match page.next_cursor {
            Some(c) => after = Some(c),
            None => break,
        }
    }
    assert_eq!(pages, 40);

    // An unbounded page is the whole group, read a window at a time.
    let all = db
        .ordered_page(
            "Msg",
            &OrderedPageRequest {
                eq: &eq,
                order_field: "at",
                descending: true,
                after: None,
                limit: usize::MAX,
            },
        )
        .unwrap();
    assert_eq!(all.objects.len(), 2000);
    assert!(all.next_cursor.is_none());
}

#[test]
fn a_rejecting_filter_widens_the_scan_and_keeps_order() {
    let db = open(FEED);
    populate(&db, 600, 3);
    let eq = [("place", Value::String("b".into()))];
    let want: Vec<u64> = oracle(&db, &eq, "at", false)
        .into_iter()
        .filter(|id| matches!(db.get("Msg", *id).unwrap().fields["n"], Value::U32(n) if n % 9 == 0))
        .collect();
    let mut got = Vec::new();
    let mut after: Option<PageCursor> = None;
    loop {
        let page = db
            .ordered_page_at(
                &db.storage.read_snapshot(),
                "Msg",
                &OrderedPageRequest {
                    eq: &eq,
                    order_field: "at",
                    descending: false,
                    after: after.as_ref(),
                    limit: 4,
                },
                |o| Ok::<_, EngineError>(matches!(o.fields["n"], Value::U32(n) if n % 9 == 0)),
            )
            .unwrap();
        got.extend(page.objects.iter().map(|o| o.id));
        match page.next_cursor {
            Some(c) => after = Some(c),
            None => break,
        }
    }
    assert_eq!(got, want);
}

#[test]
fn writes_keep_exactly_one_entry_per_object_and_index() {
    let db = open(FEED);
    populate(&db, 200, 5);
    let ids = oracle(&db, &[], "at", false);
    let mut rng = Lcg(9);
    for id in &ids {
        match rng.below(4) {
            0 => db.delete("Msg", *id).unwrap(),
            1 => {
                db.update("Msg", *id, fields(&[("at", Value::I64(rng.below(5) as i64))]))
                    .unwrap();
            }
            2 => {
                db.update("Msg", *id, fields(&[("place", Value::Null)])).unwrap();
            }
            _ => {
                // Touches no indexed field.
                db.update("Msg", *id, fields(&[("n", Value::U32(7))])).unwrap();
            }
        }
    }
    let live = db.scan_type("Msg").unwrap().len();
    assert_eq!(index_entry_count(&db), live * 5);
    for place in PLACES {
        let eq = [("place", place_value(place))];
        assert_eq!(page_all(&db, &eq, "at", true, 6), oracle(&db, &eq, "at", true));
    }
}

#[test]
fn a_write_transaction_maintains_the_index() {
    let db = open(FEED);
    let mut txn = db.write_txn();
    txn.create("Msg", fields(&[("place", Value::String("t".into())), ("at", Value::I64(1))]));
    txn.create("Msg", fields(&[("place", Value::String("t".into())), ("at", Value::I64(2))]));
    txn.commit().unwrap();
    let eq = [("place", Value::String("t".into()))];
    assert_eq!(page_all(&db, &eq, "at", true, 1).len(), 2);
    assert_eq!(index_entry_count(&db), 10);
}

#[test]
fn a_zero_limit_reads_nothing_on_either_path() {
    let db = open(FEED);
    for n in 0..5 {
        msg(&db, Some("a"), Some(n as i64), n);
    }
    let eq = [("place", Value::String("a".into()))];
    let page = db
        .ordered_page(
            "Msg",
            &OrderedPageRequest {
                eq: &eq,
                order_field: "at",
                descending: false,
                after: None,
                limit: 0,
            },
        )
        .unwrap();
    assert!(page.objects.is_empty());
    assert!(page.next_cursor.is_none());
    assert_eq!(page.entries_read, 0);

    let all = db.scan_type("Msg").unwrap();
    let (rows, cursor) = db.order_objects("Msg", all, "at", false, None, Some(0)).unwrap();
    assert!(rows.is_empty());
    assert!(cursor.is_none());
}
