//! Secondary indexes on DateTime, string, bool, float and bytes fields:
//! ordering, range scans and index maintenance.

use rhypedb_schema::parser::parse_schema;

use super::test_support::count_index_entries;
use super::*;

// -----------------------------------------------------------------
// DateTime ordered secondary index + range pushdown (card cmqn571cn)
// -----------------------------------------------------------------

fn datetime_indexed_schema() -> Schema {
    parse_schema(r#"type Event { name: String  created: DateTime @indexed }"#).unwrap()
}

fn datetime_plain_schema() -> Schema {
    // No @indexed -> exercises the zone-map fallback path of filter_scan.
    parse_schema(r#"type Event { name: String  created: DateTime }"#).unwrap()
}

fn make_event(db: &DatabaseCore, name: &str, ms: i64) {
    let mut f = FieldMap::new();
    f.insert("name".into(), Value::String(name.into()));
    f.insert("created".into(), Value::DateTime(ms));
    db.create("Event", f).unwrap();
}

#[test]
fn indexed_datetime_create_writes_index_entry() {
    // @indexed DateTime now builds an `i:` secondary-index entry (previously
    // it silently built nothing, which is why @indexed DateTime was rejected
    // at the schema parser).
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(datetime_indexed_schema(), dir.path()).unwrap();
    make_event(&db, "a", 1000);
    assert_eq!(count_index_entries(&db), 1);
}

/// Run all six comparison ops against a DateTime field and return the set of
/// matching millis (sorted). Shared by the indexed and zone-map parity test.
fn datetime_op_results(db: &DatabaseCore, target: i64) -> Vec<(rhypedb_storage::zone::CompareOp, Vec<i64>)> {
    use rhypedb_storage::zone::CompareOp;
    let ops = [
        CompareOp::Eq,
        CompareOp::Ne,
        CompareOp::Lt,
        CompareOp::Le,
        CompareOp::Gt,
        CompareOp::Ge,
    ];
    ops.into_iter()
        .map(|op| {
            let mut got: Vec<i64> = db
                .filter_scan("Event", "created", op, target, None)
                .unwrap()
                .iter()
                .map(|o| match o.fields.get("created") {
                    Some(Value::DateTime(ms)) => *ms,
                    other => panic!("missing/bad created: {other:?}"),
                })
                .collect();
            got.sort_unstable();
            (op, got)
        })
        .collect()
}

#[test]
fn indexed_datetime_ordering_including_negative_millis() {
    use rhypedb_storage::zone::CompareOp;
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(datetime_indexed_schema(), dir.path()).unwrap();

    // Pre-epoch (negative), epoch, and post-epoch timestamps.
    for (n, ms) in [("pre", -10_000i64), ("epoch", 0), ("post", 10_000)] {
        make_event(&db, n, ms);
    }

    let results = datetime_op_results(&db, 0);
    let expect = |op: CompareOp| {
        results.iter().find(|(o, _)| *o == op).map(|(_, v)| v.clone()).unwrap()
    };
    // The MSB-flip encoding sorts negatives below positives.
    assert_eq!(expect(CompareOp::Eq), vec![0]);
    assert_eq!(expect(CompareOp::Ne), vec![-10_000, 10_000]);
    assert_eq!(expect(CompareOp::Lt), vec![-10_000]);
    assert_eq!(expect(CompareOp::Le), vec![-10_000, 0]);
    assert_eq!(expect(CompareOp::Gt), vec![10_000]);
    assert_eq!(expect(CompareOp::Ge), vec![0, 10_000]);

    // Gt against a negative target picks up epoch + post.
    let gt_neg = db
        .filter_scan("Event", "created", CompareOp::Gt, -10_000, None)
        .unwrap();
    assert_eq!(gt_neg.len(), 2);
}

#[test]
fn indexed_datetime_gt_i64_max_is_empty() {
    // i64::MAX encodes to u64::MAX; the Gt seek path guards against the
    // `target_u64 + 1` overflow and returns empty.
    use rhypedb_storage::zone::CompareOp;
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(datetime_indexed_schema(), dir.path()).unwrap();
    make_event(&db, "a", 0);
    make_event(&db, "b", 1_000_000);
    // With a limit (triggers the seek-then-scan path) and without.
    assert!(
        db.filter_scan("Event", "created", CompareOp::Gt, i64::MAX, Some(10))
            .unwrap()
            .is_empty()
    );
    assert!(
        db.filter_scan("Event", "created", CompareOp::Gt, i64::MAX, None)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn datetime_indexed_and_zone_map_paths_agree() {
    // Same dataset + same queries on an @indexed DateTime field (secondary
    // index path) and a plain DateTime field (zone-map fallback path) must
    // return identical result sets.
    let data = [-50_000i64, -1, 0, 1, 1000, 999_999, i64::MAX];
    let target = 1000;

    let dir_idx = tempfile::tempdir().unwrap();
    let db_idx = Database::open(datetime_indexed_schema(), dir_idx.path()).unwrap();
    let dir_plain = tempfile::tempdir().unwrap();
    let db_plain = Database::open(datetime_plain_schema(), dir_plain.path()).unwrap();
    for (i, ms) in data.iter().enumerate() {
        make_event(&db_idx, &format!("e{i}"), *ms);
        make_event(&db_plain, &format!("e{i}"), *ms);
    }
    // Sanity: the indexed DB actually built index entries; the plain one did not.
    assert_eq!(count_index_entries(&db_idx), data.len());
    assert_eq!(count_index_entries(&db_plain), 0);

    assert_eq!(
        datetime_op_results(&db_idx, target),
        datetime_op_results(&db_plain, target),
        "indexed and zone-map paths must agree"
    );
}

#[test]
fn unique_datetime_still_works() {
    // @unique DateTime uses the plain-BE `u:` keyspace, independent of the
    // new sign-flipped `i:` index keyspace; duplicates are still rejected.
    let dir = tempfile::tempdir().unwrap();
    let schema =
        parse_schema(r#"type Event { name: String  created: DateTime @unique }"#).unwrap();
    let db = Database::open(schema, dir.path()).unwrap();
    make_event(&db, "first", 5000);
    let mut dup = FieldMap::new();
    dup.insert("name".into(), Value::String("second".into()));
    dup.insert("created".into(), Value::DateTime(5000));
    let res = db.create("Event", dup);
    assert!(
        matches!(res, Err(EngineError::UniqueViolation { .. })),
        "duplicate @unique DateTime should be rejected, got {res:?}"
    );
    // A different timestamp is fine.
    make_event(&db, "third", 6000);
}

#[test]
fn indexed_datetime_update_and_delete_maintain_index() {
    use rhypedb_storage::zone::CompareOp;
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(datetime_indexed_schema(), dir.path()).unwrap();

    let mut f = FieldMap::new();
    f.insert("name".into(), Value::String("a".into()));
    f.insert("created".into(), Value::DateTime(1000));
    let ev = db.create("Event", f).unwrap();
    assert_eq!(count_index_entries(&db), 1);

    // Update the timestamp — the old index entry drops, a new one appears.
    let mut upd = FieldMap::new();
    upd.insert("created".into(), Value::DateTime(2000));
    db.update("Event", ev.id, upd).unwrap();
    assert_eq!(count_index_entries(&db), 1);
    assert!(
        db.filter_scan("Event", "created", CompareOp::Eq, 1000, None)
            .unwrap()
            .is_empty()
    );
    assert_eq!(
        db.filter_scan("Event", "created", CompareOp::Eq, 2000, None)
            .unwrap()
            .len(),
        1
    );

    // Delete removes the index entry.
    db.delete("Event", ev.id).unwrap();
    assert_eq!(count_index_entries(&db), 0);
}

fn string_indexed_schema() -> Schema {
    parse_schema(
        r#"
        type User {
            name: String @indexed
            bio: String
        }
        "#,
    )
    .unwrap()
}

#[test]
fn string_indexed_create_writes_index_entry() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(string_indexed_schema(), dir.path()).unwrap();

    assert_eq!(count_index_entries(&db), 0);

    let mut f = FieldMap::new();
    f.insert("name".into(), Value::String("Alice".into()));
    f.insert("bio".into(), Value::String("hi".into()));
    db.create("User", f).unwrap();

    assert_eq!(count_index_entries(&db), 1);
}

#[test]
fn string_indexed_filter_scan_eq_uses_index() {
    use rhypedb_storage::zone::CompareOp;
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(string_indexed_schema(), dir.path()).unwrap();

    for n in &["Alice", "Bob", "Carol", "Alice", "Dave"] {
        let mut f = FieldMap::new();
        f.insert("name".into(), Value::String((*n).into()));
        db.create("User", f).unwrap();
    }

    let hits = db
        .filter_scan_str("User", "name", CompareOp::Eq, "Alice", None)
        .unwrap();
    assert_eq!(hits.len(), 2);
    for h in &hits {
        assert_eq!(h.fields.get("name"), Some(&Value::String("Alice".into())));
    }
}

#[test]
fn string_indexed_terminator_disambiguates_prefix() {
    // "ab"'s value-prefix must NOT match keys for "abc" — the embedded
    // \x00\x00 terminator is what makes the prefix unambiguous.
    use rhypedb_storage::zone::CompareOp;
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(string_indexed_schema(), dir.path()).unwrap();

    for n in &["ab", "abc", "abcd", "b"] {
        let mut f = FieldMap::new();
        f.insert("name".into(), Value::String((*n).into()));
        db.create("User", f).unwrap();
    }

    let ab = db
        .filter_scan_str("User", "name", CompareOp::Eq, "ab", None)
        .unwrap();
    assert_eq!(ab.len(), 1);
    assert_eq!(ab[0].fields.get("name"), Some(&Value::String("ab".into())));
}

#[test]
fn string_indexed_values_with_embedded_nul_roundtrip() {
    // The escape rule (0x00 -> 0x00 0x01) is what keeps embedded NUL
    // values distinct from the terminator. Verify both Eq lookup and
    // sort order with embedded NULs.
    use rhypedb_storage::zone::CompareOp;
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(string_indexed_schema(), dir.path()).unwrap();

    let with_nul: String = "ab\0c".into();
    let without_nul: String = "ab".into();

    let mut f1 = FieldMap::new();
    f1.insert("name".into(), Value::String(with_nul.clone()));
    db.create("User", f1).unwrap();

    let mut f2 = FieldMap::new();
    f2.insert("name".into(), Value::String(without_nul.clone()));
    db.create("User", f2).unwrap();

    let hit = db
        .filter_scan_str("User", "name", CompareOp::Eq, &with_nul, None)
        .unwrap();
    assert_eq!(hit.len(), 1);
    assert_eq!(
        hit[0].fields.get("name"),
        Some(&Value::String(with_nul.clone()))
    );

    // "ab" alone must NOT match the "ab\0c" entry.
    let hit_short = db
        .filter_scan_str("User", "name", CompareOp::Eq, "ab", None)
        .unwrap();
    assert_eq!(hit_short.len(), 1);
    assert_eq!(
        hit_short[0].fields.get("name"),
        Some(&Value::String(without_nul))
    );
}

#[test]
fn string_indexed_filter_scan_range() {
    use rhypedb_storage::zone::CompareOp;
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(string_indexed_schema(), dir.path()).unwrap();

    for n in &["alice", "bob", "carol", "dave", "eve"] {
        let mut f = FieldMap::new();
        f.insert("name".into(), Value::String((*n).into()));
        db.create("User", f).unwrap();
    }

    let lt = db
        .filter_scan_str("User", "name", CompareOp::Lt, "carol", None)
        .unwrap();
    let mut lt_names: Vec<_> = lt
        .iter()
        .filter_map(|o| match o.fields.get("name") {
            Some(Value::String(s)) => Some(s.clone()),
            _ => None,
        })
        .collect();
    lt_names.sort();
    assert_eq!(lt_names, vec!["alice".to_string(), "bob".into()]);

    let ge = db
        .filter_scan_str("User", "name", CompareOp::Ge, "carol", None)
        .unwrap();
    assert_eq!(ge.len(), 3);

    let ne = db
        .filter_scan_str("User", "name", CompareOp::Ne, "carol", None)
        .unwrap();
    assert_eq!(ne.len(), 4);

    let lt_limited = db
        .filter_scan_str("User", "name", CompareOp::Lt, "carol", Some(1))
        .unwrap();
    assert_eq!(lt_limited.len(), 1);
}

#[test]
fn string_indexed_update_updates_index_entry() {
    use rhypedb_storage::zone::CompareOp;
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(string_indexed_schema(), dir.path()).unwrap();

    let mut f = FieldMap::new();
    f.insert("name".into(), Value::String("Alice".into()));
    let user = db.create("User", f).unwrap();
    assert_eq!(count_index_entries(&db), 1);

    let mut upd = FieldMap::new();
    upd.insert("name".into(), Value::String("Bob".into()));
    db.update("User", user.id, upd).unwrap();
    assert_eq!(count_index_entries(&db), 1);

    let old = db
        .filter_scan_str("User", "name", CompareOp::Eq, "Alice", None)
        .unwrap();
    assert_eq!(old.len(), 0);

    let new = db
        .filter_scan_str("User", "name", CompareOp::Eq, "Bob", None)
        .unwrap();
    assert_eq!(new.len(), 1);
    assert_eq!(new[0].id, user.id);
}

#[test]
fn string_indexed_delete_removes_index_entry() {
    use rhypedb_storage::zone::CompareOp;
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(string_indexed_schema(), dir.path()).unwrap();

    let mut f1 = FieldMap::new();
    f1.insert("name".into(), Value::String("Alice".into()));
    let a = db.create("User", f1).unwrap();

    let mut f2 = FieldMap::new();
    f2.insert("name".into(), Value::String("Alice".into()));
    db.create("User", f2).unwrap();
    assert_eq!(count_index_entries(&db), 2);

    db.delete("User", a.id).unwrap();
    assert_eq!(count_index_entries(&db), 1);

    let hits = db
        .filter_scan_str("User", "name", CompareOp::Eq, "Alice", None)
        .unwrap();
    assert_eq!(hits.len(), 1);
}

#[test]
fn string_indexed_covering_returns_full_fieldmap() {
    // Covering: the filter_scan result must include all the source
    // object's scalar fields, not just the indexed column.
    use rhypedb_storage::zone::CompareOp;
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(string_indexed_schema(), dir.path()).unwrap();

    let mut f = FieldMap::new();
    f.insert("name".into(), Value::String("Alice".into()));
    f.insert("bio".into(), Value::String("hello world".into()));
    db.create("User", f).unwrap();

    let hits = db
        .filter_scan_str("User", "name", CompareOp::Eq, "Alice", None)
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(
        hits[0].fields.get("bio"),
        Some(&Value::String("hello world".into())),
        "covering payload must include non-indexed scalars"
    );
}

fn multi_indexed_schema() -> Schema {
    // One type with every indexable scalar type so the dispatch code
    // gets exercised across all encoders in one place.
    parse_schema(
        r#"
        type Item {
            name: String @indexed
            active: Bool @indexed
            rating: f32 @indexed
            weight: f64 @indexed
            hash: Bytes @indexed
            age: u32 @indexed
        }
        "#,
    )
    .unwrap()
}

#[test]
fn bool_indexed_eq_uses_index() {
    use rhypedb_storage::zone::CompareOp;
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(multi_indexed_schema(), dir.path()).unwrap();

    for active in [true, true, false, true, false] {
        let mut f = FieldMap::new();
        f.insert("name".into(), Value::String("x".into()));
        f.insert("active".into(), Value::Bool(active));
        f.insert("rating".into(), Value::F32(0.0));
        f.insert("weight".into(), Value::F64(0.0));
        f.insert("hash".into(), Value::Bytes(bytes::Bytes::from_static(b"")));
        f.insert("age".into(), Value::U32(0));
        db.create("Item", f).unwrap();
    }

    let actives = db
        .filter_scan_bool("Item", "active", CompareOp::Eq, true, None)
        .unwrap();
    assert_eq!(actives.len(), 3);
    for h in &actives {
        assert_eq!(h.fields.get("active"), Some(&Value::Bool(true)));
    }

    let inactives = db
        .filter_scan_bool("Item", "active", CompareOp::Eq, false, None)
        .unwrap();
    assert_eq!(inactives.len(), 2);
}

#[test]
fn float_indexed_range_preserves_order() {
    // The sortable-float encoding must keep numeric order across the
    // sign boundary (negatives sort below positives) AND within each
    // sign (smaller magnitudes closer to zero).
    use rhypedb_storage::zone::CompareOp;
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(multi_indexed_schema(), dir.path()).unwrap();

    for r in [-3.5f32, -0.5, 0.0, 0.25, 1.5, 4.0] {
        let mut f = FieldMap::new();
        f.insert("name".into(), Value::String("x".into()));
        f.insert("active".into(), Value::Bool(false));
        f.insert("rating".into(), Value::F32(r));
        f.insert("weight".into(), Value::F64(0.0));
        f.insert("hash".into(), Value::Bytes(bytes::Bytes::from_static(b"")));
        f.insert("age".into(), Value::U32(0));
        db.create("Item", f).unwrap();
    }

    let lt0 = db
        .filter_scan_float("Item", "rating", CompareOp::Lt, 0.0, None)
        .unwrap();
    assert_eq!(lt0.len(), 2, "values < 0.0 should match -3.5 and -0.5");

    let ge_half = db
        .filter_scan_float("Item", "rating", CompareOp::Ge, 0.5, None)
        .unwrap();
    assert_eq!(ge_half.len(), 2, "values >= 0.5 should match 1.5 and 4.0");

    let eq_zero = db
        .filter_scan_float("Item", "rating", CompareOp::Eq, 0.0, None)
        .unwrap();
    assert_eq!(eq_zero.len(), 1);
}

#[test]
fn bytes_indexed_eq_and_range() {
    // Bytes uses the same variable-length escape encoding as String,
    // including round-trip through 0x00 bytes.
    use rhypedb_storage::zone::CompareOp;
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(multi_indexed_schema(), dir.path()).unwrap();

    let payloads: &[&[u8]] = &[b"\x00ab", b"abc", b"abcd", b"abc\x00xyz", b"zzz"];
    for &p in payloads {
        let mut f = FieldMap::new();
        f.insert("name".into(), Value::String("x".into()));
        f.insert("active".into(), Value::Bool(false));
        f.insert("rating".into(), Value::F32(0.0));
        f.insert("weight".into(), Value::F64(0.0));
        f.insert(
            "hash".into(),
            Value::Bytes(bytes::Bytes::copy_from_slice(p)),
        );
        f.insert("age".into(), Value::U32(0));
        db.create("Item", f).unwrap();
    }

    // "abc" Eq should match only the exact "abc" payload — not "abcd"
    // and not "abc\x00xyz".
    let hits = db
        .filter_scan_bytes("Item", "hash", CompareOp::Eq, b"abc", None)
        .unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(
        hits[0].fields.get("hash"),
        Some(&Value::Bytes(bytes::Bytes::from_static(b"abc")))
    );

    // "abc" with embedded NUL should round-trip via Eq.
    let with_nul = db
        .filter_scan_bytes("Item", "hash", CompareOp::Eq, b"abc\x00xyz", None)
        .unwrap();
    assert_eq!(with_nul.len(), 1);

    // Range: < "abc" should hit only "\x00ab".
    let lt = db
        .filter_scan_bytes("Item", "hash", CompareOp::Lt, b"abc", None)
        .unwrap();
    assert_eq!(lt.len(), 1);
}

#[test]
fn float_index_scans_treat_both_zeros_as_equal() {
    // `-0.0` and `+0.0` compare equal, but their index keys differ. Every
    // operator against either zero must return exactly the rows the value
    // comparison keeps, in index order (`==`: id order), limited or not.
    use rhypedb_storage::zone::CompareOp;
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema("type Row { f: f64 @indexed }").unwrap();
    let db = Database::open(schema, dir.path()).unwrap();
    let values = [-1.0, 0.0, -0.0, 2.0, -0.0, 0.0];
    for v in values {
        let mut f = FieldMap::new();
        f.insert("f".into(), Value::F64(v));
        db.create("Row", f).unwrap();
    }
    let ops = [
        CompareOp::Eq,
        CompareOp::Ne,
        CompareOp::Lt,
        CompareOp::Le,
        CompareOp::Gt,
        CompareOp::Ge,
    ];
    for target in [0.0, -0.0] {
        for op in ops {
            let keep = |v: f64| match op {
                CompareOp::Eq => v == target,
                CompareOp::Ne => v != target,
                CompareOp::Lt => v < target,
                CompareOp::Le => v <= target,
                CompareOp::Gt => v > target,
                CompareOp::Ge => v >= target,
            };
            let mut want: Vec<u64> = (0..values.len())
                .filter(|&i| keep(values[i]))
                .map(|i| i as u64 + 1)
                .collect();
            let all = db.filter_scan_float("Row", "f", op, target, None).unwrap();
            let mut got: Vec<u64> = all.iter().map(|o| o.id).collect();
            let in_key_order = got.clone();
            if op == CompareOp::Eq {
                // One value: id order, as an equality walk returns any other.
                assert!(got.is_sorted(), "f == {target:?}: {got:?}");
            }
            got.sort_unstable();
            want.sort_unstable();
            assert_eq!(got, want, "f {op:?} {target:?}");
            for n in 1..=want.len() {
                let limited = db
                    .filter_scan_float("Row", "f", op, target, Some(n))
                    .unwrap();
                let ids: Vec<u64> = limited.iter().map(|o| o.id).collect();
                assert_eq!(ids, in_key_order[..n], "f {op:?} {target:?} limit {n}");
            }
        }
    }
}

#[test]
fn updating_a_float_between_zero_and_negative_zero_moves_its_index_entry() {
    // `-0.0 == 0.0` as values, but their float index keys differ. An update
    // between them must replace the entry, not leave the old key (and its
    // stale copy of the object) behind for range scans to return.
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema("type Row { f: f64 @indexed  name: String }").unwrap();
    let db = Database::open(schema, dir.path()).unwrap();
    let mut f = FieldMap::new();
    f.insert("f".into(), Value::F64(0.0));
    f.insert("name".into(), Value::String("old".into()));
    let id = db.create("Row", f).unwrap().id;

    for (value, name) in [(-0.0, "new"), (0.0, "newer")] {
        let mut up = FieldMap::new();
        up.insert("f".into(), Value::F64(value));
        up.insert("name".into(), Value::String(name.into()));
        db.update("Row", id, up).unwrap();

        assert_eq!(
            count_index_entries(&db),
            1,
            "one entry after the update to {value:?}"
        );
        let hits = db
            .filter_scan_float("Row", "f", rhypedb_storage::zone::CompareOp::Ge, -1.0, None)
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].id, id);
        assert_eq!(
            hits[0].fields.get("name"),
            Some(&Value::String(name.into()))
        );
        let bits = match hits[0].fields.get("f") {
            Some(Value::F64(v)) => v.to_bits(),
            other => panic!("f is {other:?}"),
        };
        assert_eq!(bits, f64::to_bits(value));
    }
}
