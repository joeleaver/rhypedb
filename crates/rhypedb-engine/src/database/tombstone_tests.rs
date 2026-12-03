//! Retired (schema-shrunk) types and fields: reads strip them and writes refuse
//! them.

use rhypedb_schema::parser::parse_schema;

use super::*;

fn open_with_shrink(schema: Schema, dir: &std::path::Path) -> Arc<Database> {
    let opts = OpenOptions {
        allow_schema_shrink: true,
        ..Default::default()
    };
    Database::open_with_options(schema, dir, opts).unwrap()
}

// -----------------------------------------------------------------
// Tombstone gating — read paths
// -----------------------------------------------------------------

/// A retired (shrunk-away) field's value stays in the stored blob until the object is
/// rewritten; the lazy multi-get ships `raw_fields` verbatim to the wire, so it must not
/// return the retired value either (it did — review finding).
#[test]
fn get_many_lazy_never_ships_a_retired_field() {
    let dir = tempfile::tempdir().unwrap();
    let big = parse_schema("type Doc { body: String  secret: String }").unwrap();
    let db = Database::open(big, dir.path()).unwrap();
    let mut fields = FieldMap::new();
    fields.insert("body".into(), Value::String("hello".into()));
    fields.insert("secret".into(), Value::String("sk_live_x".into()));
    let id = db.create("Doc", fields).unwrap().id;
    drop(db);
    let db = open_with_shrink(parse_schema("type Doc { body: String }").unwrap(), dir.path());
    let mut objs = db.get_many_lazy("Doc", &[id]).unwrap();
    assert!(objs[0].raw_fields.is_none(), "the verbatim blob must not reach the wire");
    objs[0].ensure_fields_deserialized();
    assert!(objs[0].fields.contains_key("body"));
    assert!(!objs[0].fields.contains_key("secret"));
}

/// A type that was retired via schema shrink must error with
/// `TypeRetired` (not `TypeNotFound`) when named in `get`. The
/// distinction matters because the operator's mental model is
/// different: "you removed it" vs. "you typoed."
#[test]
fn get_on_retired_type_returns_type_retired() {
    let dir = tempfile::tempdir().unwrap();
    // Open with two types, insert into both, retire one, reopen.
    let big = parse_schema(
        r#"
        type User { name: String }
        type Movie { title: String }
        "#,
    )
    .unwrap();
    let db = Database::open(big, dir.path()).unwrap();
    let mut fields = FieldMap::new();
    fields.insert("title".into(), Value::String("Inception".into()));
    let movie = db.create("Movie", fields).unwrap();
    drop(db);

    let smaller = parse_schema(r#"type User { name: String }"#).unwrap();
    let db2 = open_with_shrink(smaller, dir.path());
    let err = db2.get("Movie", movie.id).unwrap_err();
    let EngineError::TypeRetired { name, .. } = err else {
        panic!("expected TypeRetired, got {err}");
    };
    assert_eq!(name, "Movie");
}

/// A field that was retired on a still-live type is stripped from
/// the returned FieldMap. The on-disk bytes are preserved.
#[test]
fn get_strips_retired_field_from_returned_field_map() {
    let dir = tempfile::tempdir().unwrap();
    let big = parse_schema(
        r#"
        type User {
            name: String
            nickname: String
        }
        "#,
    )
    .unwrap();
    let db = Database::open(big, dir.path()).unwrap();
    let mut fields = FieldMap::new();
    fields.insert("name".into(), Value::String("Alice".into()));
    fields.insert("nickname".into(), Value::String("Ally".into()));
    let user = db.create("User", fields).unwrap();
    drop(db);

    let smaller = parse_schema(r#"type User { name: String }"#).unwrap();
    let db2 = open_with_shrink(smaller, dir.path());
    let fetched = db2.get("User", user.id).unwrap();
    assert!(fetched.fields.contains_key("name"));
    assert!(
        !fetched.fields.contains_key("nickname"),
        "retired field must be stripped from returned FieldMap"
    );
}

/// `scan_type` on a retired type errors; on a live type, the
/// returned FieldMaps have any retired fields stripped.
#[test]
fn scan_type_strips_retired_fields_and_rejects_retired_types() {
    let dir = tempfile::tempdir().unwrap();
    let big = parse_schema(
        r#"
        type User {
            name: String
            nickname: String
        }
        type Movie { title: String }
        "#,
    )
    .unwrap();
    let db = Database::open(big, dir.path()).unwrap();
    for i in 0..3 {
        let mut f = FieldMap::new();
        f.insert("name".into(), Value::String(format!("u{i}")));
        f.insert("nickname".into(), Value::String(format!("nick{i}")));
        db.create("User", f).unwrap();
        let mut f = FieldMap::new();
        f.insert("title".into(), Value::String(format!("m{i}")));
        db.create("Movie", f).unwrap();
    }
    drop(db);

    let smaller = parse_schema(r#"type User { name: String }"#).unwrap();
    let db2 = open_with_shrink(smaller, dir.path());
    let users = db2.scan_type("User").unwrap();
    assert_eq!(users.len(), 3);
    for u in &users {
        assert!(u.fields.contains_key("name"));
        assert!(!u.fields.contains_key("nickname"));
    }
    let err = db2.scan_type("Movie").unwrap_err();
    assert!(matches!(err, EngineError::TypeRetired { .. }));
}

// -----------------------------------------------------------------
// Tombstone gating — write paths
// -----------------------------------------------------------------

#[test]
fn create_on_retired_type_returns_type_retired() {
    let dir = tempfile::tempdir().unwrap();
    let big = parse_schema(
        r#"
        type User { name: String }
        type Movie { title: String }
        "#,
    )
    .unwrap();
    let db = Database::open(big, dir.path()).unwrap();
    drop(db);
    let smaller = parse_schema(r#"type User { name: String }"#).unwrap();
    let db2 = open_with_shrink(smaller, dir.path());
    let mut f = FieldMap::new();
    f.insert("title".into(), Value::String("x".into()));
    let err = db2.create("Movie", f).unwrap_err();
    assert!(matches!(err, EngineError::TypeRetired { .. }));
}

#[test]
fn update_with_retired_field_returns_field_retired() {
    let dir = tempfile::tempdir().unwrap();
    let big = parse_schema(
        r#"
        type User {
            name: String
            nickname: String
        }
        "#,
    )
    .unwrap();
    let db = Database::open(big, dir.path()).unwrap();
    let mut f = FieldMap::new();
    f.insert("name".into(), Value::String("Alice".into()));
    f.insert("nickname".into(), Value::String("Ally".into()));
    let user = db.create("User", f).unwrap();
    drop(db);

    let smaller = parse_schema(r#"type User { name: String }"#).unwrap();
    let db2 = open_with_shrink(smaller, dir.path());
    let mut updates = FieldMap::new();
    updates.insert("nickname".into(), Value::String("Newname".into()));
    let err = db2.update("User", user.id, updates).unwrap_err();
    let EngineError::FieldRetired { field, .. } = err else {
        panic!("expected FieldRetired, got {err}");
    };
    assert_eq!(field, "nickname");
}

#[test]
fn delete_on_retired_type_returns_type_retired() {
    let dir = tempfile::tempdir().unwrap();
    let big = parse_schema(
        r#"
        type User { name: String }
        type Movie { title: String }
        "#,
    )
    .unwrap();
    let db = Database::open(big, dir.path()).unwrap();
    let mut f = FieldMap::new();
    f.insert("title".into(), Value::String("x".into()));
    let movie = db.create("Movie", f).unwrap();
    drop(db);
    let smaller = parse_schema(r#"type User { name: String }"#).unwrap();
    let db2 = open_with_shrink(smaller, dir.path());
    let err = db2.delete("Movie", movie.id).unwrap_err();
    assert!(matches!(err, EngineError::TypeRetired { .. }));
}
