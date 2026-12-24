use super::*;
use crate::executor::predicate::evaluate_predicate;

// ===== Randomized equivalence: indexed plans vs. the full scan =====
//
// Two databases hold the same rows: one with every field `@indexed` (and a
// `@unique` slug), one with no index at all, where every filter is the
// streamed full scan. Random filters — AND/OR mixes of every operator over
// every indexed scalar kind, null literals, absent fields, out-of-range
// integers, ordering, offsets and limits — must return identical results on
// both, and match `evaluate_predicate` over every row. Updates and deletes
// leave index tombstones and stale `u:` entries for the plans to skip.

const INDEXED: &str = r#"
    type Item {
        a: String @indexed
        b: String @indexed
        n: i32 @indexed
        u: u32 @indexed
        t: DateTime @indexed
        f: f64 @indexed
        flag: Bool @indexed
        cold: Bool @indexed(cover: false)
        slug: String @unique
        plain: i64
    }
"#;

const PLAIN: &str = r#"
    type Item {
        a: String
        b: String
        n: i32
        u: u32
        t: DateTime
        f: f64
        flag: Bool
        cold: Bool
        slug: String
        plain: i64
    }
"#;

/// xorshift64*: a small deterministic generator, so a failure reproduces.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
    fn chance(&mut self, percent: u64) -> bool {
        self.below(100) < percent
    }
    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len() as u64) as usize]
    }
}

/// `a` is skewed (one value holds most rows), `b` is spread; both include the
/// empty string. Every field is absent from some rows.
const A_VALUES: &[&str] = &["hot", "hot", "hot", "hot", "hot", "warm", "cold", ""];
const B_VALUES: &[&str] = &[
    "b0", "b1", "b2", "b3", "b4", "b5", "b6", "b7", "b8", "b9", "",
];
const T_BASE: i64 = 1_767_225_600_000; // 2026-01-01T00:00:00Z

fn random_fields(rng: &mut Rng, slug: u64) -> FieldMap {
    let mut f = FieldMap::new();
    let put = |f: &mut FieldMap, rng: &mut Rng, name: &str, v: Value| {
        if !rng.chance(8) {
            f.insert(name.into(), v);
        }
    };
    let a = rng.pick(A_VALUES).to_string();
    put(&mut f, rng, "a", Value::String(a));
    let b = rng.pick(B_VALUES).to_string();
    put(&mut f, rng, "b", Value::String(b));
    let n = rng.below(41) as i32 - 20;
    put(&mut f, rng, "n", Value::I32(n));
    let u = rng.below(30) as u32;
    put(&mut f, rng, "u", Value::U32(u));
    let t = T_BASE + (rng.below(20) as i64 - 10) * 86_400_000;
    put(&mut f, rng, "t", Value::DateTime(t));
    let fl = *rng.pick(&[-2.5, -0.0, 0.0, 0.5, 1.5, 3.0]);
    put(&mut f, rng, "f", Value::F64(fl));
    let flag = rng.chance(85);
    put(&mut f, rng, "flag", Value::Bool(flag));
    let cold = rng.chance(30);
    put(&mut f, rng, "cold", Value::Bool(cold));
    put(&mut f, rng, "slug", Value::String(format!("s{slug}")));
    let plain = rng.below(10) as i64;
    put(&mut f, rng, "plain", Value::I64(plain));
    f
}

/// Fill both databases with the same rows, then update and delete some, so
/// both hold the same live objects under the same ids.
fn seed_pair(rng: &mut Rng, indexed: &Database, plain: &Database, rows: u64) {
    let mut ids = Vec::new();
    for slug in 0..rows {
        let fields = random_fields(rng, slug);
        let i = indexed.create("Item", fields.clone()).unwrap().id;
        let p = plain.create("Item", fields).unwrap().id;
        assert_eq!(i, p, "both databases allocate ids alike");
        ids.push(i);
    }
    for (k, id) in ids.iter().enumerate() {
        if rng.chance(15) {
            // A fresh slug keeps `@unique` satisfied; the update moves the
            // row's index entries and leaves tombstones at the old ones.
            let mut fields = random_fields(rng, rows + k as u64);
            // Some fields set to null outright (a nulled `@unique` slug
            // leaves a stale `u:` entry the probe must re-check).
            let mut names: Vec<String> = fields.keys().cloned().collect();
            names.sort();
            for name in names {
                if rng.chance(10) {
                    fields.insert(name, Value::Null);
                }
            }
            indexed.update("Item", *id, fields.clone()).unwrap();
            plain.update("Item", *id, fields).unwrap();
        } else if rng.chance(10) {
            indexed.delete("Item", *id).unwrap();
            plain.delete("Item", *id).unwrap();
        }
    }
}

/// One random comparison, as query text.
fn random_compare(rng: &mut Rng) -> String {
    let op = *rng.pick(&["==", "==", "==", "!=", "<", "<=", ">", ">="]);
    let null = rng.chance(5);
    let value = match rng.below(9) {
        0 => ("a", format!("{:?}", rng.pick(A_VALUES))),
        1 => ("b", format!("{:?}", rng.pick(B_VALUES))),
        2 => ("n", format!("{}", rng.below(51) as i64 - 25)),
        // Out-of-range literals for a u32 included.
        3 => ("u", format!("{}", rng.below(40) as i64 - 5)),
        4 => {
            let day = rng.below(24) as i64 - 12;
            if rng.chance(50) {
                ("t", format!("{}", T_BASE + day * 86_400_000))
            } else {
                (
                    "t",
                    format!("\"2026-01-{:02}T00:00:00Z\"", (day + 13).clamp(1, 31)),
                )
            }
        }
        5 => (
            "f",
            (*rng.pick(&["-2.5", "-0.0", "0.0", "0.5", "1.0", "3.0"])).to_string(),
        ),
        6 => ("flag", (*rng.pick(&["true", "false"])).to_string()),
        7 => ("cold", (*rng.pick(&["true", "false"])).to_string()),
        _ => ("slug", format!("\"s{}\"", rng.below(260))),
    };
    let (field, literal) = value;
    let (op, literal) = if null {
        (*rng.pick(&["==", "!="]), "null".to_string())
    } else if matches!(field, "flag" | "cold") {
        // Bools take only equality and inequality.
        (*rng.pick(&["==", "!="]), literal)
    } else {
        (op, literal)
    };
    format!(".{field} {op} {literal}")
}

/// A random filter: an AND of 2–4 terms, each a comparison or (sometimes) an
/// OR of two; sometimes an OR at the root instead.
fn random_filter(rng: &mut Rng) -> String {
    let term = |rng: &mut Rng| {
        if rng.chance(15) {
            format!("({} || {})", random_compare(rng), random_compare(rng))
        } else {
            random_compare(rng)
        }
    };
    let joiner = if rng.chance(15) { " || " } else { " && " };
    let terms: Vec<String> = (0..2 + rng.below(3)).map(|_| term(rng)).collect();
    terms.join(joiner)
}

/// A random tail: nothing, a limit, an offset and limit, or an ordered page.
fn random_tail(rng: &mut Rng) -> String {
    match rng.below(5) {
        0 | 1 => String::new(),
        2 => format!(".limit({})", 1 + rng.below(10)),
        3 => format!(".offset({}).limit({})", rng.below(5), 1 + rng.below(10)),
        _ => {
            let field = rng.pick(&["n", "a", "t", "f", "u", "plain"]);
            let dir = if rng.chance(50) { ", desc" } else { "" };
            format!(".order_by(.{field}{dir}).limit({})", 1 + rng.below(15))
        }
    }
}

/// Ids (in result order) and whether a next page follows.
fn run_query(db: &Database, query: &str) -> (Vec<u64>, bool) {
    let ctx = ExecContext::new(db, None);
    let parsed = parse_query(query).unwrap_or_else(|e| panic!("{query}: {e:?}"));
    match execute(&ctx, &parsed).unwrap_or_else(|e| panic!("{query}: {e:?}")) {
        QueryOutput::Objects(objs) => (objs.into_iter().map(|o| o.id).collect(), false),
        QueryOutput::Page {
            objects,
            next_cursor,
        } => (
            objects.into_iter().map(|o| o.id).collect(),
            next_cursor.is_some(),
        ),
        other => panic!("{query}: unexpected output {other:?}"),
    }
}

/// `evaluate_predicate` over every live row, in id order.
fn oracle_ids(db: &Database, filter: &str) -> Vec<u64> {
    let query = format!("Item.filter({filter})");
    let Source::Filter { predicate, .. } = parse_query(&query).unwrap().source else {
        panic!("a filter source");
    };
    let mut all = db.scan_type("Item").unwrap();
    for o in &mut all {
        o.ensure_fields_deserialized();
    }
    all.into_iter()
        .filter(|o| evaluate_predicate(&predicate, &o.fields))
        .map(|o| o.id)
        .collect()
}

#[test]
fn random_filters_match_the_full_scan() {
    for seed in [
        0x9E37_79B9_7F4A_7C15u64,
        0xD1B5_4A32_D192_ED03,
        0x2545_F491_4F6C_DD1D,
    ] {
        let dir_i = tempfile::tempdir().unwrap();
        let dir_p = tempfile::tempdir().unwrap();
        let indexed = Database::open(parse_schema(INDEXED).unwrap(), dir_i.path()).unwrap();
        let plain = Database::open(parse_schema(PLAIN).unwrap(), dir_p.path()).unwrap();
        let mut rng = Rng(seed);
        seed_pair(&mut rng, &indexed, &plain, 240);
        for _ in 0..400 {
            let filter = random_filter(&mut rng);
            let query = format!("Item.filter({filter}){}", random_tail(&mut rng));
            let got = run_query(&indexed, &query);
            let want = run_query(&plain, &query);
            assert_eq!(got, want, "seed {seed:#x}: {query}");
            if !query.contains(".limit") {
                assert_eq!(
                    got.0,
                    oracle_ids(&indexed, &filter),
                    "seed {seed:#x}: {query}"
                );
            }
        }
    }
}
