//! `index_range_counter`: the counted size of an index range must equal what
//! the unbounded `filter_scan_*` index walk returns for the same comparison,
//! for every indexed kind and operator, across tombstones, however the count
//! is split into advances.

use rhypedb_schema::parser::parse_schema;
use rhypedb_storage::zone::CompareOp;

use super::*;

const OPS: [CompareOp; 5] = [
    CompareOp::Eq,
    CompareOp::Lt,
    CompareOp::Le,
    CompareOp::Gt,
    CompareOp::Ge,
];

fn counted_schema() -> Schema {
    parse_schema(
        r#"
        type Row {
            i: i32 @indexed
            u: u64 @indexed
            t: DateTime @indexed
            b: Bool @indexed
            f: f64 @indexed
            s: String @indexed
            c: String @indexed(cover: false)
            plain: i64
        }
        "#,
    )
    .unwrap()
}

/// Strings sharing prefixes, the empty string and embedded NULs, so the
/// variable-width boundaries (`Gt` past every key of a value) are exercised.
const STRINGS: [&str; 7] = ["", "a", "a\0", "a\0b", "ab", "b", "\0"];

fn row(k: i64) -> FieldMap {
    let mut f = FieldMap::new();
    f.insert("i".into(), Value::I32((k % 7 - 3) as i32));
    f.insert("u".into(), Value::U64((k % 5) as u64 * 1_000));
    f.insert("t".into(), Value::DateTime((k % 6 - 2) * 86_400_000));
    f.insert("b".into(), Value::Bool(k % 3 == 0));
    f.insert(
        "f".into(),
        Value::F64([-1.5, -0.0, 0.0, 2.5][(k % 4) as usize]),
    );
    f.insert("s".into(), Value::String(STRINGS[(k % 7) as usize].into()));
    f.insert("c".into(), Value::String(STRINGS[(k % 5) as usize].into()));
    f.insert("plain".into(), Value::I64(k));
    f
}

/// 140 rows, then a third deleted and some updated: tombstones in every
/// field's range, at every value.
fn seeded(dir: &std::path::Path) -> std::sync::Arc<Database> {
    let db = Database::open(counted_schema(), dir).unwrap();
    let ids: Vec<u64> = (0..140)
        .map(|k| db.create("Row", row(k)).unwrap().id)
        .collect();
    for (k, id) in ids.iter().enumerate() {
        if k % 3 == 1 {
            db.delete("Row", *id).unwrap();
        } else if k % 5 == 2 {
            db.update("Row", *id, row(k as i64 * 11 + 3)).unwrap();
        }
    }
    db
}

/// Check the counter against the unbounded scan's length: one advance with a
/// budget below, at and above it, and the whole range in uneven steps.
fn check(db: &Database, field: &str, op: CompareOp, probe: IndexProbe<'_>, scanned: usize) {
    let snapshot = db.read_snapshot();
    let counter = || {
        db.index_range_counter("Row", field, op, probe)
            .unwrap()
            .unwrap_or_else(|| panic!("{field} {op:?} {probe:?}: no index"))
    };
    let what = format!("{field} {op:?} {probe:?} (scan: {scanned})");
    for budget in [0, 1, scanned.saturating_sub(1), scanned, scanned + 1, usize::MAX] {
        let mut c = counter();
        c.advance(db, &snapshot, budget).unwrap();
        assert_eq!(c.matches(), scanned.min(budget), "{what} budget {budget}");
        assert_eq!(c.is_exhausted(), budget > 0 && scanned <= budget, "{what} budget {budget}");
        assert!(c.entries_read() <= budget.saturating_add(1), "{what} budget {budget}");
    }
    // Advances of 1, 2, 3, … resume where the last stopped.
    let mut c = counter();
    let mut step = 1;
    while !c.is_exhausted() {
        let before = c.matches();
        c.advance(db, &snapshot, step).unwrap();
        if !c.is_exhausted() {
            assert_eq!(c.matches(), before + step, "{what} step {step}");
        }
        step += 1;
    }
    assert_eq!(c.matches(), scanned, "{what} stepwise");
}

#[test]
fn counts_equal_the_index_scan_for_every_kind_and_op() {
    let dir = tempfile::tempdir().unwrap();
    let db = seeded(dir.path());
    let snap = db.read_snapshot();
    for op in OPS {
        for target in -5..=5i64 {
            let n = db
                .filter_scan_at(&snap, "Row", "i", op, target, None)
                .unwrap()
                .len();
            check(&db, "i", op, IndexProbe::Int(target), n);
            let t = target * 86_400_000;
            let n = db
                .filter_scan_at(&snap, "Row", "t", op, t, None)
                .unwrap()
                .len();
            check(&db, "t", op, IndexProbe::Int(t), n);
        }
        for target in [0, 999, 1_000, 2_500, 4_000, 9_000, i64::MAX] {
            let n = db
                .filter_scan_at(&snap, "Row", "u", op, target, None)
                .unwrap()
                .len();
            check(&db, "u", op, IndexProbe::Int(target), n);
        }
        for target in [true, false] {
            let n = db
                .filter_scan_bool_at(&snap, "Row", "b", op, target, None)
                .unwrap()
                .len();
            check(&db, "b", op, IndexProbe::Bool(target), n);
        }
        for target in [-2.0, -1.5, -0.0, 0.0, 1.0, 2.5, 3.0] {
            let n = db
                .filter_scan_float_at(&snap, "Row", "f", op, target, None)
                .unwrap()
                .len();
            check(&db, "f", op, IndexProbe::Float(target), n);
        }
        for target in STRINGS.iter().copied().chain(["", "a\0a", "aa", "c"]) {
            for field in ["s", "c"] {
                let n = db
                    .filter_scan_str_at(&snap, "Row", field, op, target, None)
                    .unwrap()
                    .len();
                check(&db, field, op, IndexProbe::Str(target), n);
            }
        }
    }
}

#[test]
fn uncountable_comparisons_are_none() {
    let dir = tempfile::tempdir().unwrap();
    let db = seeded(dir.path());
    let count = |field, op, probe| db.index_range_counter("Row", field, op, probe).unwrap().is_some();
    // `Ne` is never a narrowing term.
    assert!(!count("i", CompareOp::Ne, IndexProbe::Int(0)));
    // Unindexed field.
    assert!(!count("plain", CompareOp::Eq, IndexProbe::Int(3)));
    // Kind mismatches.
    assert!(!count("s", CompareOp::Eq, IndexProbe::Int(3)));
    assert!(!count("i", CompareOp::Eq, IndexProbe::Str("3")));
    assert!(!count("b", CompareOp::Eq, IndexProbe::Float(1.0)));
    // An integer the declared width can't hold leaves the index.
    assert!(!count("i", CompareOp::Gt, IndexProbe::Int(i64::from(i32::MAX) + 1)));
    assert!(!count("u", CompareOp::Lt, IndexProbe::Int(-1)));
}

#[test]
fn ranges_at_the_ends_of_the_integer_domain() {
    // `> i64::MAX` encodes to the largest key value, so nothing lies past it.
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema("type Row { n: i64 @indexed }").unwrap();
    let db = Database::open(schema, dir.path()).unwrap();
    for n in [i64::MIN, 0, i64::MAX] {
        let mut f = FieldMap::new();
        f.insert("n".into(), Value::I64(n));
        db.create("Row", f).unwrap();
    }
    let snap = db.read_snapshot();
    let count = |op, target| {
        let mut c = db.index_range_counter("Row", "n", op, IndexProbe::Int(target)).unwrap().unwrap();
        c.advance(&db, &snap, 10).unwrap();
        assert!(c.is_exhausted());
        c.matches()
    };
    assert_eq!(count(CompareOp::Gt, i64::MAX), 0);
    assert_eq!(count(CompareOp::Ge, i64::MAX), 1);
    assert_eq!(count(CompareOp::Le, i64::MAX), 3);
    assert_eq!(count(CompareOp::Lt, i64::MIN), 0);
    assert_eq!(count(CompareOp::Le, i64::MIN), 1);
    assert_eq!(count(CompareOp::Gt, i64::MIN), 2);
    assert_eq!(count(CompareOp::Eq, i64::MAX), 1);
}
