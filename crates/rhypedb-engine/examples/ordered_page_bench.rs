//! Ordered-page benchmark (GH #96): "the 50 newest messages in a place, then
//! the next 50", for a place holding 2,000 messages among 20,000 others.
//!
//! * `filter + sort` is the shape available before ordered indexes: the
//!   equality read through the `@indexed` secondary index
//!   (`filter_scan_str`), which decodes every one of the place's messages,
//!   then a sort and a cut to 50.
//! * `order_objects` is the engine's sort path (`.order_by` with no index
//!   that serves it): the same read, sorted by the shared ordering rule.
//! * `ordered_page` reads the page through `@index(place, at desc)`: 51
//!   entries and 50 decoded objects, for the first page and for one deep in
//!   the feed alike.
//!
//! Run with: `cargo run --release --example ordered_page_bench`

use std::time::{Duration, Instant};

use rhypedb_engine::database::{Database, OrderedPageRequest, PageCursor};
use rhypedb_engine::object::{FieldMap, Value};
use rhypedb_schema::parser::parse_schema;
use rhypedb_storage::zone::CompareOp;

const SCHEMA: &str = r#"
    type Msg @index(place, at desc) {
        place: String @indexed
        at: i64
        author: String
        body: String
    }
"#;
const HOT: usize = 2_000;
const OTHERS: usize = 20_000;
const PAGE: usize = 50;
const ITERS: usize = 200;

fn message(place: &str, at: i64) -> FieldMap {
    let mut f = FieldMap::new();
    f.insert("place".into(), Value::String(place.into()));
    f.insert("at".into(), Value::I64(at));
    f.insert("author".into(), Value::String(format!("user-{}", at % 97)));
    f.insert("body".into(), Value::String(format!("message {at}: {}", "lorem ipsum ".repeat(16))));
    f
}

/// Median and p95 of `ITERS` runs of `f`.
fn time(mut f: impl FnMut() -> usize) -> (Duration, Duration, usize) {
    let mut runs: Vec<Duration> = Vec::with_capacity(ITERS);
    let mut rows = 0;
    for _ in 0..ITERS {
        let start = Instant::now();
        rows = std::hint::black_box(f());
        runs.push(start.elapsed());
    }
    runs.sort();
    (runs[ITERS / 2], runs[ITERS * 95 / 100], rows)
}

fn report(label: &str, (median, p95, rows): (Duration, Duration, usize)) {
    println!("{label:<34} median {median:>10.1?}   p95 {p95:>10.1?}   rows {rows}");
}

fn main() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(parse_schema(SCHEMA).unwrap(), dir.path()).unwrap();
    // Interleave the hot place with the others, as a live feed would.
    let mut others = 0;
    for at in 0..HOT as i64 {
        db.create("Msg", message("hot", at)).unwrap();
        for _ in 0..OTHERS / HOT {
            db.create("Msg", message(&format!("place-{}", others % 400), others as i64)).unwrap();
            others += 1;
        }
    }
    db.storage().flush().unwrap();
    println!("{HOT} messages in the place, {OTHERS} elsewhere; page of {PAGE}; {ITERS} runs each\n");

    let newest_by_sort = || {
        let mut rows = db.filter_scan_str("Msg", "place", CompareOp::Eq, "hot", None).unwrap();
        rows.sort_by_key(|o| match o.fields.get("at") {
            Some(Value::I64(at)) => std::cmp::Reverse((*at, o.id)),
            _ => std::cmp::Reverse((i64::MIN, o.id)),
        });
        rows.truncate(PAGE);
        rows.len()
    };
    report("filter + sort (first page)", time(newest_by_sort));

    let by_order_objects = || {
        let rows = db.filter_scan_str("Msg", "place", CompareOp::Eq, "hot", None).unwrap();
        db.order_objects("Msg", rows, "at", true, None, Some(PAGE)).unwrap().0.len()
    };
    report("order_objects (first page)", time(by_order_objects));

    let eq = [("place", Value::String("hot".into()))];
    let page_after = |after: Option<&PageCursor>| {
        db.ordered_page(
            "Msg",
            &OrderedPageRequest { eq: &eq, order_field: "at", descending: true, after, limit: PAGE },
        )
        .unwrap()
    };
    report("ordered_page (first page)", time(|| page_after(None).objects.len()));

    // A cursor 20 pages into the feed (rows 1,000-1,049).
    let mut cursor = None;
    for _ in 0..20 {
        cursor = page_after(cursor.as_ref()).next_cursor;
    }
    let deep = cursor.expect("the feed has 40 pages");
    report("ordered_page (page 21)", time(|| page_after(Some(&deep)).objects.len()));
    let read = page_after(Some(&deep)).entries_read;
    println!("\nindex entries read per page: {read} (the place holds {HOT})");
}
