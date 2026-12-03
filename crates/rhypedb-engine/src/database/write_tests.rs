//! Basic writes: update, delete, field validation, links and edge properties,
//! on-delete policies, write-origin stamps, inverse traversal, recursive
//! cascades and object-id recovery.

use rhypedb_schema::parser::parse_schema;

use super::test_support::test_schema;
use super::*;

#[test]
fn update_object() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(test_schema(), dir.path()).unwrap();

    let mut fields = FieldMap::new();
    fields.insert("name".into(), Value::String("Alice".into()));
    fields.insert("age".into(), Value::U32(30));

    let user = db.create("User", fields).unwrap();

    let mut updates = FieldMap::new();
    updates.insert("age".into(), Value::U32(31));

    let updated = db.update("User", user.id, updates).unwrap();
    assert_eq!(updated.fields.get("age"), Some(&Value::U32(31)));
    assert_eq!(
        updated.fields.get("name"),
        Some(&Value::String("Alice".into()))
    );
}

#[test]
fn delete_object() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(test_schema(), dir.path()).unwrap();

    let mut fields = FieldMap::new();
    fields.insert("name".into(), Value::String("Bob".into()));

    let user = db.create("User", fields).unwrap();
    db.delete("User", user.id).unwrap();

    let result = db.get("User", user.id);
    assert!(matches!(result, Err(EngineError::ObjectNotFound { .. })));
}

#[test]
fn reject_invalid_field_type() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(test_schema(), dir.path()).unwrap();

    let mut fields = FieldMap::new();
    fields.insert("name".into(), Value::U32(42)); // wrong type

    let result = db.create("User", fields);
    assert!(matches!(result, Err(EngineError::TypeMismatch { .. })));
}

#[test]
fn reject_unknown_field() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(test_schema(), dir.path()).unwrap();

    let mut fields = FieldMap::new();
    fields.insert("nonexistent".into(), Value::String("nope".into()));

    let result = db.create("User", fields);
    assert!(matches!(result, Err(EngineError::FieldNotFound { .. })));
}

#[test]
fn reject_unknown_type() {
    let dir = tempfile::tempdir().unwrap();
    let db = Database::open(test_schema(), dir.path()).unwrap();

    let result = db.create("NonExistent", FieldMap::new());
    assert!(matches!(result, Err(EngineError::TypeNotFound(_))));
}

#[test]
fn link_and_get_links() {
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(
        r#"
        type User {
            name: String
            friends: [User] @on_delete(remove)
        }
        "#,
    )
    .unwrap();
    let db = Database::open(schema, dir.path()).unwrap();

    let mut f1 = FieldMap::new();
    f1.insert("name".into(), Value::String("Alice".into()));
    let alice = db.create("User", f1).unwrap();

    let mut f2 = FieldMap::new();
    f2.insert("name".into(), Value::String("Bob".into()));
    let bob = db.create("User", f2).unwrap();

    db.link("User", alice.id, "friends", bob.id, None).unwrap();

    let links = db.get_links("User", alice.id, "friends").unwrap();
    assert_eq!(links.len(), 1);
    assert_eq!(links[0].0, bob.id);
}

#[test]
fn link_multiple_targets() {
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(
        r#"
        type User {
            name: String
            friends: [User] @on_delete(remove)
        }
        "#,
    )
    .unwrap();
    let db = Database::open(schema, dir.path()).unwrap();

    let alice = db
        .create("User", {
            let mut f = FieldMap::new();
            f.insert("name".into(), Value::String("Alice".into()));
            f
        })
        .unwrap();
    let bob = db
        .create("User", {
            let mut f = FieldMap::new();
            f.insert("name".into(), Value::String("Bob".into()));
            f
        })
        .unwrap();
    let carol = db
        .create("User", {
            let mut f = FieldMap::new();
            f.insert("name".into(), Value::String("Carol".into()));
            f
        })
        .unwrap();

    db.link("User", alice.id, "friends", bob.id, None).unwrap();
    db.link("User", alice.id, "friends", carol.id, None)
        .unwrap();

    let links = db.get_links("User", alice.id, "friends").unwrap();
    assert_eq!(links.len(), 2);
    let ids: Vec<_> = links.iter().map(|(id, _)| *id).collect();
    assert!(ids.contains(&bob.id));
    assert!(ids.contains(&carol.id));
}

#[test]
fn unlink_removes_edge() {
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(
        r#"
        type User {
            name: String
            friends: [User] @on_delete(remove)
        }
        "#,
    )
    .unwrap();
    let db = Database::open(schema, dir.path()).unwrap();

    let mut f1 = FieldMap::new();
    f1.insert("name".into(), Value::String("Alice".into()));
    let alice = db.create("User", f1).unwrap();

    let mut f2 = FieldMap::new();
    f2.insert("name".into(), Value::String("Bob".into()));
    let bob = db.create("User", f2).unwrap();

    db.link("User", alice.id, "friends", bob.id, None).unwrap();
    db.unlink("User", alice.id, "friends", bob.id).unwrap();

    let links = db.get_links("User", alice.id, "friends").unwrap();
    assert_eq!(links.len(), 0);
}

#[test]
fn link_with_edge_properties() {
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(
        r#"
        type User {
            name: String
            favorite_movies: [Movie] {
                rating: f32
            } @on_delete(remove)
        }
        type Movie {
            title: String
        }
        "#,
    )
    .unwrap();
    let db = Database::open(schema, dir.path()).unwrap();

    let mut uf = FieldMap::new();
    uf.insert("name".into(), Value::String("Alice".into()));
    let alice = db.create("User", uf).unwrap();

    let mut mf = FieldMap::new();
    mf.insert("title".into(), Value::String("Alien".into()));
    let alien = db.create("Movie", mf).unwrap();

    let mut edge_props = FieldMap::new();
    edge_props.insert("rating".into(), Value::F32(4.5));

    db.link(
        "User",
        alice.id,
        "favorite_movies",
        alien.id,
        Some(edge_props),
    )
    .unwrap();

    let links = db.get_links("User", alice.id, "favorite_movies").unwrap();
    assert_eq!(links.len(), 1);
    assert_eq!(links[0].0, alien.id);
    assert_eq!(links[0].1.get("rating"), Some(&Value::F32(4.5)));
}

fn edge_validation_db(
    dir: &std::path::Path,
    rating_type: &str,
) -> (std::sync::Arc<Database>, u64, u64) {
    let schema = parse_schema(&format!(
        r#"
        type User {{
            name: String
            favorite_movies: [Movie] {{ rating: {rating_type} }} @on_delete(remove)
        }}
        type Movie {{ title: String }}
        "#
    ))
    .unwrap();
    let db = Database::open(schema, dir).unwrap();
    let mut uf = FieldMap::new();
    uf.insert("name".into(), Value::String("Alice".into()));
    let alice = db.create("User", uf).unwrap();
    let mut mf = FieldMap::new();
    mf.insert("title".into(), Value::String("Alien".into()));
    let alien = db.create("Movie", mf).unwrap();
    (db, alice.id, alien.id)
}

#[test]
fn link_rejects_wrong_edge_value_variant() {
    let dir = tempfile::tempdir().unwrap();
    // Declared f64, but a caller passes an F32 value — must be rejected,
    // not silently stored as the wrong variant.
    let (db, user, movie) = edge_validation_db(dir.path(), "f64");
    let mut bad = FieldMap::new();
    bad.insert("rating".into(), Value::F32(4.5));
    let err = db.link("User", user, "favorite_movies", movie, Some(bad));
    assert!(
        matches!(err, Err(EngineError::TypeMismatch { .. })),
        "got {err:?}"
    );
    // The matching variant is accepted.
    let mut good = FieldMap::new();
    good.insert("rating".into(), Value::F64(4.5));
    db.link("User", user, "favorite_movies", movie, Some(good)).unwrap();
}

#[test]
fn link_rejects_undeclared_edge_field() {
    let dir = tempfile::tempdir().unwrap();
    let (db, user, movie) = edge_validation_db(dir.path(), "f32");
    let mut bad = FieldMap::new();
    bad.insert("bogus".into(), Value::F32(1.0));
    let err = db.link("User", user, "favorite_movies", movie, Some(bad));
    assert!(
        matches!(err, Err(EngineError::FieldNotFound { .. })),
        "got {err:?}"
    );
}

#[test]
fn delete_with_on_delete_deny() {
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(
        r#"
        type User {
            name: String
        }
        type Post {
            title: String
            author: User @on_delete(deny)
        }
        "#,
    )
    .unwrap();
    let db = Database::open(schema, dir.path()).unwrap();

    let mut uf = FieldMap::new();
    uf.insert("name".into(), Value::String("Alice".into()));
    let alice = db.create("User", uf).unwrap();

    let mut pf = FieldMap::new();
    pf.insert("title".into(), Value::String("Hello World".into()));
    let post = db.create("Post", pf).unwrap();

    db.link("Post", post.id, "author", alice.id, None).unwrap();

    // Deleting alice should be denied because a post references her.
    let result = db.delete("User", alice.id);
    assert!(matches!(result, Err(EngineError::DeleteDenied { .. })));

    // Alice should still exist.
    assert!(db.get("User", alice.id).is_ok());
}

#[test]
fn delete_with_on_delete_cascade() {
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(
        r#"
        type User {
            name: String
        }
        type Post {
            title: String
            author: User @on_delete(cascade)
        }
        "#,
    )
    .unwrap();
    let db = Database::open(schema, dir.path()).unwrap();

    let mut uf = FieldMap::new();
    uf.insert("name".into(), Value::String("Alice".into()));
    let alice = db.create("User", uf).unwrap();

    let mut pf = FieldMap::new();
    pf.insert("title".into(), Value::String("Hello World".into()));
    let post = db.create("Post", pf).unwrap();

    db.link("Post", post.id, "author", alice.id, None).unwrap();

    // Deleting alice should cascade-delete the post.
    db.delete("User", alice.id).unwrap();

    assert!(matches!(
        db.get("User", alice.id),
        Err(EngineError::ObjectNotFound { .. })
    ));
    assert!(matches!(
        db.get("Post", post.id),
        Err(EngineError::ObjectNotFound { .. })
    ));
}

/// Issue #13: the `*_with_origin` write verbs stamp their opaque origin onto
/// every emitted `ChangeEvent`; the plain verbs stamp `None`; and a cascade
/// delete fans the SAME origin onto every event it produces.
/// Regression (found 2026-09-13, flaky ~30%): an `update` queues the
/// cover-refresh worker for its target; the worker's rev-edge rewrite
/// then raced the user's very next `delete` of that target (both write
/// `r:<target>:<rel>:<source>`) and, being first to commit, made the USER
/// the `WriteConflict` loser. The maintenance lock excludes the two, so a
/// foreground write can never lose to background housekeeping. Loops the
/// exact sequence many times: any single failure is the bug.
#[test]
fn background_cover_refresh_never_fails_a_foreground_write() {
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(
        r#"
        type User { name: String }
        type Post { title: String  author: User @on_delete(cascade) }
        "#,
    )
    .unwrap();
    let db = Database::open(schema, dir.path()).unwrap();
    for i in 0..150 {
        let mut uf = FieldMap::new();
        uf.insert("name".into(), Value::String(format!("u{i}")));
        let user = db.create("User", uf).unwrap();
        let mut pf = FieldMap::new();
        pf.insert("title".into(), Value::String("p".into()));
        let post = db.create("Post", pf).unwrap();
        db.link("Post", post.id, "author", user.id, None).unwrap();
        let mut uf2 = FieldMap::new();
        uf2.insert("name".into(), Value::String(format!("u{i}-renamed")));
        // The update queues a cover refresh of `user`; the worker rewrites
        // post's rev edge under user concurrently with what follows.
        db.update("User", user.id, uf2).unwrap();
        db.unlink("Post", post.id, "author", user.id)
            .unwrap_or_else(|e| panic!("iteration {i}: unlink lost to maintenance: {e}"));
        db.link("Post", post.id, "author", user.id, None)
            .unwrap_or_else(|e| panic!("iteration {i}: link lost to maintenance: {e}"));
        let mut uf3 = FieldMap::new();
        uf3.insert("name".into(), Value::String(format!("u{i}-again")));
        db.update("User", user.id, uf3).unwrap();
        db.delete("User", user.id)
            .unwrap_or_else(|e| panic!("iteration {i}: delete lost to maintenance: {e}"));
        assert!(db.get("Post", post.id).is_err(), "cascade removed the post");
    }
}

#[test]
fn write_origin_stamps_change_events() {
    use rhypedb_subscribe::{ChangeKind, SubscriptionFilter};
    use std::time::Duration;

    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(
        r#"
        type User { name: String }
        type Post { title: String  author: User @on_delete(cascade) }
        "#,
    )
    .unwrap();
    let db = Database::open(schema, dir.path()).unwrap();
    let (_id, rx) = db.subscriptions().subscribe(SubscriptionFilter::all());
    let next = |rx: &std::sync::mpsc::Receiver<rhypedb_subscribe::ChangeEvent>| {
        rx.recv_timeout(Duration::from_secs(1)).expect("an event")
    };

    // create_with_origin → Create event carries the origin.
    let mut uf = FieldMap::new();
    uf.insert("name".into(), Value::String("Alice".into()));
    let alice = db.create_with_origin("User", uf, Some(42)).unwrap();
    let e = next(&rx);
    assert_eq!((e.kind, e.type_name.as_str(), e.origin), (ChangeKind::Create, "User", Some(42)));

    // plain create → untagged.
    let mut pf = FieldMap::new();
    pf.insert("title".into(), Value::String("Hello".into()));
    let post = db.create("Post", pf).unwrap();
    let e = next(&rx);
    assert_eq!((e.kind, e.origin), (ChangeKind::Create, None));

    // link_with_origin → the source's edge event carries the origin (the
    // edge events themselves are covered in `link_events_tests`).
    db.link_with_origin("Post", post.id, "author", alice.id, None, Some(45)).unwrap();
    let e = next(&rx);
    assert_eq!((e.kind, e.origin), (ChangeKind::Update, Some(45)));
    assert!(e.edge.is_some());

    // update_with_origin → Update event carries the origin.
    let mut uf2 = FieldMap::new();
    uf2.insert("name".into(), Value::String("Alicia".into()));
    db.update_with_origin("User", alice.id, uf2, Some(43)).unwrap();
    let e = next(&rx);
    assert_eq!((e.kind, e.origin), (ChangeKind::Update, Some(43)));

    // delete_with_origin → the top-level AND cascaded Delete events all
    // carry the ONE origin passed to the call.
    db.delete_with_origin("User", alice.id, Some(44)).unwrap();
    let mut deletes = Vec::new();
    while let Ok(e) = rx.recv_timeout(Duration::from_millis(300)) {
        deletes.push(e);
    }
    assert_eq!(deletes.len(), 2, "User + cascaded Post = 2 delete events");
    assert!(deletes.iter().all(|e| e.kind == ChangeKind::Delete));
    assert!(
        deletes.iter().all(|e| e.origin == Some(44)),
        "every cascade delete event must carry the same origin"
    );
    let types: std::collections::HashSet<&str> =
        deletes.iter().map(|e| e.type_name.as_str()).collect();
    assert!(types.contains("User") && types.contains("Post"));
}

/// Issue #13 (Inc 2): the bulk write verbs stamp the SAME origin on every
/// per-row event; the plain bulk verbs stamp `None`.
#[test]
fn bulk_write_origin_stamps_all_rows() {
    use rhypedb_subscribe::{ChangeKind, SubscriptionFilter};
    use std::time::Duration;

    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(r#"type User { name: String }"#).unwrap();
    let db = Database::open(schema, dir.path()).unwrap();
    let (_id, rx) = db.subscriptions().subscribe(SubscriptionFilter::all());
    let drain = |rx: &std::sync::mpsc::Receiver<rhypedb_subscribe::ChangeEvent>, n: usize| {
        let mut v = Vec::new();
        for _ in 0..n {
            v.push(rx.recv_timeout(Duration::from_secs(1)).expect("an event"));
        }
        assert!(rx.recv_timeout(Duration::from_millis(100)).is_err(), "exactly {n} events");
        v
    };
    let row = |name: &str| {
        let mut f = FieldMap::new();
        f.insert("name".into(), Value::String(name.into()));
        f
    };

    // create_batch_with_origin → every per-row Create event carries origin.
    db.create_batch_with_origin("User", vec![row("A"), row("B"), row("C")], Some(77))
        .unwrap();
    let evs = drain(&rx, 3);
    assert!(evs.iter().all(|e| e.kind == ChangeKind::Create && e.origin == Some(77)));

    // plain create_batch → untagged.
    db.create_batch("User", vec![row("D"), row("E")]).unwrap();
    let evs = drain(&rx, 2);
    assert!(evs.iter().all(|e| e.origin.is_none()));

    // restore_objects_with_origin → every per-object Create event carries origin.
    db.restore_objects_with_origin(
        "User",
        vec![(9001, row("R1")), (9002, row("R2"))],
        true,
        Some(88),
    )
    .unwrap();
    let evs = drain(&rx, 2);
    assert!(evs.iter().all(|e| e.kind == ChangeKind::Create && e.origin == Some(88)));
    let ids: std::collections::HashSet<u64> = evs.iter().map(|e| e.object_id).collect();
    assert!(ids.contains(&9001) && ids.contains(&9002));

    // plain restore_objects → untagged (delegates with origin = None).
    db.restore_objects("User", vec![(9003, row("R3"))], true).unwrap();
    let evs = drain(&rx, 1);
    assert!(evs.iter().all(|e| e.kind == ChangeKind::Create && e.origin.is_none()));
}

#[test]
fn inverse_relationship_traversal() {
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(
        r#"
        type User {
            name: String
            posts: [Post] @inverse(Post.author)
        }
        type Post {
            title: String
            author: User @on_delete(cascade)
        }
        "#,
    )
    .unwrap();
    let db = Database::open(schema, dir.path()).unwrap();

    let mut uf = FieldMap::new();
    uf.insert("name".into(), Value::String("Alice".into()));
    let alice = db.create("User", uf).unwrap();

    let mut pf1 = FieldMap::new();
    pf1.insert("title".into(), Value::String("First Post".into()));
    let post1 = db.create("Post", pf1).unwrap();

    let mut pf2 = FieldMap::new();
    pf2.insert("title".into(), Value::String("Second Post".into()));
    let post2 = db.create("Post", pf2).unwrap();

    // Link posts to alice via Post.author
    db.link("Post", post1.id, "author", alice.id, None).unwrap();
    db.link("Post", post2.id, "author", alice.id, None).unwrap();

    // Traverse via User.posts (which is @inverse of Post.author)
    let posts = db.get_links("User", alice.id, "posts").unwrap();
    assert_eq!(posts.len(), 2);
    let ids: Vec<_> = posts.iter().map(|(id, _)| *id).collect();
    assert!(ids.contains(&post1.id));
    assert!(ids.contains(&post2.id));
}

#[test]
fn recursive_cascade_delete() {
    let dir = tempfile::tempdir().unwrap();
    let schema = parse_schema(
        r#"
        type User {
            name: String
        }
        type Post {
            title: String
            author: User @on_delete(cascade)
        }
        type Comment {
            body: String
            post: Post @on_delete(cascade)
        }
        "#,
    )
    .unwrap();
    let db = Database::open(schema, dir.path()).unwrap();

    let mut uf = FieldMap::new();
    uf.insert("name".into(), Value::String("Alice".into()));
    let alice = db.create("User", uf).unwrap();

    let mut pf = FieldMap::new();
    pf.insert("title".into(), Value::String("My Post".into()));
    let post = db.create("Post", pf).unwrap();
    db.link("Post", post.id, "author", alice.id, None).unwrap();

    let mut cf = FieldMap::new();
    cf.insert("body".into(), Value::String("Great post!".into()));
    let comment = db.create("Comment", cf).unwrap();
    db.link("Comment", comment.id, "post", post.id, None)
        .unwrap();

    // Deleting alice should cascade to post, which cascades to comment.
    db.delete("User", alice.id).unwrap();

    assert!(matches!(
        db.get("User", alice.id),
        Err(EngineError::ObjectNotFound { .. })
    ));
    assert!(matches!(
        db.get("Post", post.id),
        Err(EngineError::ObjectNotFound { .. })
    ));
    assert!(matches!(
        db.get("Comment", comment.id),
        Err(EngineError::ObjectNotFound { .. })
    ));
}

#[test]
fn object_id_recovery_after_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let schema = test_schema();

    let first_id;
    {
        let db = Database::open(schema.clone(), dir.path()).unwrap();
        let mut f = FieldMap::new();
        f.insert("name".into(), Value::String("Alice".into()));
        let obj = db.create("User", f).unwrap();
        first_id = obj.id;
    }

    // Reopen — new objects should get IDs after the existing ones.
    {
        let db = Database::open(schema, dir.path()).unwrap();
        let mut f = FieldMap::new();
        f.insert("name".into(), Value::String("Bob".into()));
        let obj = db.create("User", f).unwrap();
        assert!(
            obj.id > first_id,
            "new ID {} should be > existing ID {}",
            obj.id,
            first_id
        );

        // Original object should still exist.
        let alice = db.get("User", first_id).unwrap();
        assert_eq!(
            alice.fields.get("name"),
            Some(&Value::String("Alice".into()))
        );
    }
}
