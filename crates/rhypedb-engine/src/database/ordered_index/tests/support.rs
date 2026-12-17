//! Fixtures and the brute-force oracle the ordered-index tests compare
//! against. The oracle sorts with plain `Value` comparisons, independent of
//! the byte encoding under test.

use std::cmp::Ordering;
use std::sync::Arc;

use rhypedb_schema::parser::parse_schema;
use rhypedb_storage::key::KeyBuilder;

use crate::database::{Database, OpenOptions, OrderedPageRequest, PageCursor};
use crate::object::{FieldMap, Object, Value};

/// A feed: two indexes on (place, at) in both directions, an `at`-only
/// index, a string-ordered index and a float-ordered one.
pub(super) const FEED: &str = r#"
type Msg @index(place, at desc) @index(place, at) @index(at) @index(place) @index(score desc) {
    place: String
    at: i64
    score: f64
    n: u32
    body: Json
}
"#;

pub(super) fn open(schema: &str) -> Arc<Database> {
    Database::open_in_memory(parse_schema(schema).unwrap(), OpenOptions::default()).unwrap()
}

pub(super) fn fields(pairs: &[(&str, Value)]) -> FieldMap {
    let mut f = FieldMap::new();
    for (k, v) in pairs {
        f.insert((*k).into(), v.clone());
    }
    f
}

/// Create a `Msg`; a `None` leaves the field absent.
pub(super) fn msg(db: &Database, place: Option<&str>, at: Option<i64>, n: u32) -> u64 {
    let mut f = fields(&[("n", Value::U32(n))]);
    if let Some(p) = place {
        f.insert("place".into(), Value::String(p.into()));
    }
    if let Some(a) = at {
        f.insert("at".into(), Value::I64(a));
    }
    db.create("Msg", f).unwrap().id
}

/// A deterministic pseudo-random sequence (an LCG), so failures reproduce.
pub(super) struct Lcg(pub(super) u64);

impl Lcg {
    pub(super) fn below(&mut self, n: u64) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 33) % n
    }
}

/// The order of two values of one field: absent / `Null` first, then by
/// value (floats numerically, so `-0.0 == 0.0`).
fn cmp_values(a: Option<&Value>, b: Option<&Value>) -> Ordering {
    let a = a.filter(|v| !matches!(v, Value::Null));
    let b = b.filter(|v| !matches!(v, Value::Null));
    match (a, b) {
        (None, None) => Ordering::Equal,
        (None, Some(_)) => Ordering::Less,
        (Some(_), None) => Ordering::Greater,
        (Some(Value::I64(x)), Some(Value::I64(y))) => x.cmp(y),
        (Some(Value::F64(x)), Some(Value::F64(y))) => x.partial_cmp(y).unwrap(),
        (Some(Value::String(x)), Some(Value::String(y))) => x.as_bytes().cmp(y.as_bytes()),
        (a, b) => panic!("oracle cannot compare {a:?} and {b:?}"),
    }
}

/// Every `Msg` whose `eq` fields equal the given values (`Null` meaning
/// absent), ordered by `order` then id, reversed when `descending`.
pub(super) fn oracle(
    db: &Database,
    eq: &[(&str, Value)],
    order: &str,
    descending: bool,
) -> Vec<u64> {
    let mut rows: Vec<Object> = db
        .scan_type("Msg")
        .unwrap()
        .into_iter()
        .filter(|o| {
            eq.iter().all(|(f, v)| {
                let have = o.fields.get(*f).filter(|v| !matches!(v, Value::Null));
                match v {
                    Value::Null => have.is_none(),
                    v => have == Some(v),
                }
            })
        })
        .collect();
    rows.sort_by(|a, b| {
        cmp_values(a.fields.get(order), b.fields.get(order)).then(a.id.cmp(&b.id))
    });
    let mut ids: Vec<u64> = rows.into_iter().map(|o| o.id).collect();
    if descending {
        ids.reverse();
    }
    ids
}

/// Read a whole ordering through the index, `limit` rows a page, passing
/// each cursor through its string form. Checks that no page reads more
/// than `limit + 1` entries.
pub(super) fn page_all(
    db: &Database,
    eq: &[(&str, Value)],
    order: &str,
    descending: bool,
    limit: usize,
) -> Vec<u64> {
    let mut after: Option<PageCursor> = None;
    let mut out = Vec::new();
    loop {
        let request = OrderedPageRequest {
            eq,
            order_field: order,
            descending,
            after: after.as_ref(),
            limit,
        };
        let page = db.ordered_page("Msg", &request).unwrap();
        assert!(page.entries_read <= limit + 1, "read {} for {limit}", page.entries_read);
        assert!(page.objects.len() <= limit);
        out.extend(page.objects.iter().map(|o| o.id));
        match page.next_cursor {
            Some(cursor) => {
                assert_eq!(page.objects.len(), limit, "a short page claims a next page");
                after = Some(PageCursor::decode(&cursor.encode()).unwrap());
            }
            None => return out,
        }
    }
}

/// The same ordering through `order_objects`, over the materialized
/// matches, `limit` rows a page.
pub(super) fn sort_all(
    db: &Database,
    eq: &[(&str, Value)],
    order: &str,
    descending: bool,
    limit: usize,
) -> Vec<u64> {
    let mut after: Option<PageCursor> = None;
    let mut out = Vec::new();
    loop {
        let matches: Vec<Object> = oracle(db, eq, order, descending)
            .into_iter()
            .map(|id| db.get("Msg", id).unwrap())
            .collect();
        let (rows, next) = db
            .order_objects("Msg", matches, order, descending, after.as_ref(), Some(limit))
            .unwrap();
        out.extend(rows.iter().map(|o| o.id));
        match next {
            Some(cursor) => after = Some(cursor),
            None => return out,
        }
    }
}

/// Every `x:` key in the store (all ordered indexes of all types).
pub(super) fn index_entry_count(db: &Database) -> usize {
    let snapshot = db.storage.read_snapshot();
    db.storage.scan_prefix_at(&snapshot, b"x:").unwrap().len()
}

/// Every `y:` build-state row in the store.
pub(super) fn state_row_count(db: &Database) -> usize {
    let snapshot = db.storage.read_snapshot();
    db.storage
        .scan_prefix_at(&snapshot, &KeyBuilder::ordered_index_state_prefix())
        .unwrap()
        .len()
}
