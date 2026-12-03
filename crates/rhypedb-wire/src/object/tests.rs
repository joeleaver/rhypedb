use super::*;

#[test]
fn serialize_roundtrip() {
    let mut fields = FieldMap::new();
    fields.insert("name".into(), Value::String("Alice".into()));
    fields.insert("age".into(), Value::U32(30));
    fields.insert("score".into(), Value::F64(95.5));
    fields.insert("active".into(), Value::Bool(true));

    let encoded = serialize_fields(&fields);
    let decoded = deserialize_fields(&encoded);

    assert_eq!(decoded.len(), 4);
    assert_eq!(decoded.get("name"), Some(&Value::String("Alice".into())));
    assert_eq!(decoded.get("age"), Some(&Value::U32(30)));
    assert_eq!(decoded.get("score"), Some(&Value::F64(95.5)));
    assert_eq!(decoded.get("active"), Some(&Value::Bool(true)));
}

#[test]
fn serialize_empty() {
    let fields = FieldMap::new();
    let encoded = serialize_fields(&fields);
    let decoded = deserialize_fields(&encoded);
    assert!(decoded.is_empty());
}

#[test]
fn try_deserialize_fields_matches_serialize_and_reports_end() {
    let mut fields = FieldMap::new();
    fields.insert("name".into(), Value::String("Alice".into()));
    fields.insert("age".into(), Value::U32(30));
    fields.insert("blob".into(), Value::Bytes(Bytes::from_static(b"\x00\xff")));
    fields.insert("when".into(), Value::DateTime(500));
    let encoded = serialize_fields(&fields);
    let (parsed, end) = try_deserialize_fields(&encoded[..], 0).unwrap();
    assert_eq!(end, encoded.len());
    assert_eq!(parsed, fields);
}

#[test]
fn try_deserialize_fields_rejects_malformed_without_panic() {
    // Truncating a valid encoding by ANY number of trailing bytes errs.
    let mut fields = FieldMap::new();
    fields.insert("age".into(), Value::U64(42));
    let good = serialize_fields(&fields);
    for cut in 1..good.len() {
        assert!(
            try_deserialize_fields(&good[..good.len() - cut], 0).is_err(),
            "truncation by {cut} must error, not panic"
        );
    }

    // A non-UTF-8 field name → error (not a `from_utf8` panic). count=1,
    // name_len=2, name=[0xff,0xff].
    assert!(try_deserialize_fields(&[0, 1, 0, 2, 0xff, 0xff], 0).is_err());

    // An unknown value tag → error. count=1, name_len=1, name="x", tag=99.
    assert!(try_deserialize_fields(&[0, 1, 0, 1, b'x', 99], 0).is_err());

    // A tag whose fixed value is missing → error (no out-of-range slice).
    // count=1, name "x", tag=3 (U64 needs 8 value bytes) with none present.
    assert!(try_deserialize_fields(&[0, 1, 0, 1, b'x', 3], 0).is_err());

    // A String value with a length that runs off the buffer → error.
    // count=1, name "x", tag=1, len=0x00000010 (16) but no value bytes.
    assert!(try_deserialize_fields(&[0, 1, 0, 1, b'x', 1, 0, 0, 0, 16], 0).is_err());
}

#[test]
fn datetime_json_bytes_roundtrip() {
    let mut fields = FieldMap::new();
    fields.insert("name".into(), Value::String("Alice".into()));
    fields.insert("created".into(), Value::DateTime(1_781_841_600_123));
    fields.insert("blob".into(), Value::Bytes(Bytes::from_static(b"\x00\xff\x10raw")));
    fields.insert(
        "meta".into(),
        Value::Json(serde_json::json!({"k": 1, "tags": ["a", "b"], "nested": {"x": true}})),
    );

    // Full round-trip through both serialize paths.
    let decoded = deserialize_fields(&serialize_fields(&fields));
    assert_eq!(decoded, fields);
    let mut into = Vec::new();
    serialize_fields_into(&fields, &mut into);
    assert_eq!(deserialize_fields(&into), fields);

    // Single-field projection (the column-projection primitive) must also
    // skip past + materialize the new tags correctly.
    let bytes = serialize_fields(&fields);
    assert_eq!(extract_field(&bytes, "created"), Some(Value::DateTime(1_781_841_600_123)));
    assert_eq!(
        extract_field(&bytes, "meta"),
        Some(Value::Json(serde_json::json!({"k": 1, "tags": ["a", "b"], "nested": {"x": true}})))
    );
    assert_eq!(extract_field(&bytes, "name"), Some(Value::String("Alice".into())));
    // Projected deserialize of a field AFTER the new tags must land correctly,
    // proving the skip path advances past DateTime/Json.
    let proj = deserialize_fields_projected(&bytes, &["name", "blob"]);
    assert_eq!(proj.get("name"), Some(&Value::String("Alice".into())));
    assert_eq!(proj.get("blob"), Some(&Value::Bytes(Bytes::from_static(b"\x00\xff\x10raw"))));
}

#[test]
fn value_to_query_json_is_faithful() {
    // Bytes → base64, DateTime → RFC 3339, Json → inline.
    assert_eq!(
        value_to_query_json(&Value::Bytes(Bytes::from_static(b"hello"))),
        serde_json::json!("aGVsbG8=")
    );
    assert_eq!(
        value_to_query_json(&Value::DateTime(0)),
        serde_json::json!("1970-01-01T00:00:00Z")
    );
    assert_eq!(
        value_to_query_json(&Value::Json(serde_json::json!({"a": [1, 2]}))),
        serde_json::json!({"a": [1, 2]})
    );
}

#[test]
fn datetime_rfc3339_roundtrip() {
    // Anchored conversions.
    assert_eq!(datetime_millis_from_rfc3339("1970-01-01T00:00:00Z").unwrap(), 0);
    assert_eq!(datetime_millis_from_rfc3339("1970-01-01T00:00:00.500Z").unwrap(), 500);
    assert_eq!(rfc3339_from_millis(0), "1970-01-01T00:00:00Z");

    // millis → string → millis is stable for a spread of inputs.
    for s in [
        "2026-06-20T12:00:00Z",
        "2000-01-01T00:00:00.123Z",
        "1969-12-31T23:59:59Z", // pre-epoch (negative millis)
    ] {
        let ms = datetime_millis_from_rfc3339(s).unwrap();
        let back = rfc3339_from_millis(ms);
        assert_eq!(
            datetime_millis_from_rfc3339(&back).unwrap(),
            ms,
            "round-trip for {s}"
        );
    }
    // Malformed input is a clean error, not a panic.
    assert!(datetime_millis_from_rfc3339("not-a-date").is_err());
}

#[test]
fn find_u64_field_in_raw_finds_each_int_tag() {
    let mut fields = FieldMap::new();
    fields.insert("u32_field".into(), Value::U32(42));
    fields.insert("u64_field".into(), Value::U64(0xdead_beef_cafe));
    fields.insert("i32_field".into(), Value::I32(-7));
    fields.insert("i64_field".into(), Value::I64(-9_000_000_000));
    let bytes = serialize_fields(&fields);

    assert_eq!(find_u64_field_in_raw(&bytes, "u32_field"), Some(42));
    assert_eq!(find_u64_field_in_raw(&bytes, "u64_field"), Some(0xdead_beef_cafe));
    assert_eq!(find_u64_field_in_raw(&bytes, "i32_field"), Some(-7i64 as u64));
    assert_eq!(
        find_u64_field_in_raw(&bytes, "i64_field"),
        Some(-9_000_000_000i64 as u64)
    );
}

#[test]
fn find_u64_field_in_raw_misses_non_int_and_missing() {
    let mut fields = FieldMap::new();
    fields.insert("name".into(), Value::String("hi".into()));
    fields.insert("x".into(), Value::U64(7));
    let bytes = serialize_fields(&fields);

    assert_eq!(find_u64_field_in_raw(&bytes, "name"), None, "string tag isn't an int");
    assert_eq!(find_u64_field_in_raw(&bytes, "x"), Some(7));
    assert_eq!(find_u64_field_in_raw(&bytes, "nope"), None);
}

#[test]
fn find_u64_field_in_raw_handles_empty() {
    assert_eq!(find_u64_field_in_raw(&[], "x"), None);
    let empty = serialize_fields(&FieldMap::new());
    assert_eq!(find_u64_field_in_raw(&empty, "x"), None);
}

#[test]
fn serialize_bytes_value() {
    let mut fields = FieldMap::new();
    fields.insert("data".into(), Value::Bytes(Bytes::from_static(b"binary")));

    let encoded = serialize_fields(&fields);
    let decoded = deserialize_fields(&encoded);

    assert_eq!(
        decoded.get("data"),
        Some(&Value::Bytes(Bytes::from_static(b"binary")))
    );
}

#[test]
fn extract_field_returns_each_value_type() {
    let mut fields = FieldMap::new();
    fields.insert("s".into(), Value::String("hi".into()));
    fields.insert("u32".into(), Value::U32(7));
    fields.insert("u64".into(), Value::U64(0xdead_beef));
    fields.insert("i32".into(), Value::I32(-7));
    fields.insert("i64".into(), Value::I64(-9_000_000_000));
    fields.insert("f32".into(), Value::F32(1.5));
    fields.insert("f64".into(), Value::F64(2.25));
    fields.insert("b".into(), Value::Bool(true));
    fields.insert("by".into(), Value::Bytes(Bytes::from_static(b"\x00\x01raw")));
    fields.insert("n".into(), Value::Null);
    let data = serialize_fields(&fields);

    assert_eq!(extract_field(&data, "s"), Some(Value::String("hi".into())));
    assert_eq!(extract_field(&data, "u32"), Some(Value::U32(7)));
    assert_eq!(extract_field(&data, "u64"), Some(Value::U64(0xdead_beef)));
    assert_eq!(extract_field(&data, "i32"), Some(Value::I32(-7)));
    assert_eq!(extract_field(&data, "i64"), Some(Value::I64(-9_000_000_000)));
    assert_eq!(extract_field(&data, "f32"), Some(Value::F32(1.5)));
    assert_eq!(extract_field(&data, "f64"), Some(Value::F64(2.25)));
    assert_eq!(extract_field(&data, "b"), Some(Value::Bool(true)));
    assert_eq!(
        extract_field(&data, "by"),
        Some(Value::Bytes(Bytes::from_static(b"\x00\x01raw")))
    );
    assert_eq!(extract_field(&data, "n"), Some(Value::Null));
}

#[test]
fn extract_field_missing_and_empty() {
    let mut fields = FieldMap::new();
    fields.insert("x".into(), Value::U32(1));
    let data = serialize_fields(&fields);
    assert_eq!(extract_field(&data, "nope"), None);
    assert_eq!(extract_field(&Bytes::new(), "x"), None);
}

#[test]
fn extract_field_skips_past_variable_width_fields() {
    // A large Bytes field BEFORE the target exercises the O(1) skip of a
    // variable-width payload (read len, advance — no copy).
    let mut fields = FieldMap::new();
    fields.insert("blob".into(), Value::Bytes(Bytes::from(vec![9u8; 4096])));
    fields.insert("name".into(), Value::String("zebra".into()));
    fields.insert("target".into(), Value::I64(-42));
    let data = serialize_fields(&fields);
    // Whatever the HashMap iteration order, the target is reachable.
    assert_eq!(extract_field(&data, "target"), Some(Value::I64(-42)));
}

#[test]
fn projected_returns_only_wanted_and_matches_full() {
    let mut fields = FieldMap::new();
    fields.insert("a".into(), Value::String("alpha".into()));
    fields.insert("b".into(), Value::U64(99));
    fields.insert("c".into(), Value::Bytes(Bytes::from_static(b"data")));
    fields.insert("d".into(), Value::Bool(false));
    let data = serialize_fields(&fields);

    let proj = deserialize_fields_projected(&data, &["a", "c"]);
    assert_eq!(proj.len(), 2);
    assert_eq!(proj.get("a"), Some(&Value::String("alpha".into())));
    assert_eq!(proj.get("c"), Some(&Value::Bytes(Bytes::from_static(b"data"))));
    assert!(!proj.contains_key("b"));
    assert!(!proj.contains_key("d"));

    // Projected values agree with a full deserialize.
    let full = deserialize_fields(&data);
    for k in ["a", "c"] {
        assert_eq!(proj.get(k), full.get(k));
    }
}

#[test]
fn projected_empty_and_missing_names() {
    let mut fields = FieldMap::new();
    fields.insert("a".into(), Value::U32(1));
    let data = serialize_fields(&fields);
    assert!(deserialize_fields_projected(&data, &[]).is_empty());
    // A wanted name that's absent simply doesn't appear.
    let proj = deserialize_fields_projected(&data, &["a", "ghost"]);
    assert_eq!(proj.len(), 1);
    assert_eq!(proj.get("a"), Some(&Value::U32(1)));
}
