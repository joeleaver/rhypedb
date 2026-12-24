//! GH #120: a transaction that adds an edge and one that deletes an end of it
//! must not both commit, or the edge dangles, whatever `@on_delete` says.
//!
//! The deterministic tests stage both writes on transactions opened at the
//! same snapshot (neither sees the other) and commit them in each order. The
//! second commit must fail with `WriteConflict`, and a retry of it, at a
//! fresh snapshot, must then give the answer the sequential order gives:
//! `ObjectNotFound` for a link to a deleted object, `DeleteDenied` for a
//! delete under `deny`, the edge removed or the source cascaded otherwise.
//! The stress test races the public calls on threads.

use std::sync::{Arc, Barrier};

use super::write_create::CreateKind;
use super::write_ctx::WriteCtx;
use super::*;
use rhypedb_schema::parser::parse_schema;
use rhypedb_storage::key::KeyBuilder;

fn open() -> Arc<Database> {
    let schema = parse_schema(
        r#"
        type Media { name: String }
        type DenyRef { name: String  media: Media @on_delete(deny) }
        type RemoveRef { name: String  media: Media @on_delete(remove) }
        type CascadeRef { name: String  media: Media @on_delete(cascade) }
        type Album { name: String  items: [Media] @on_delete(remove) }
        type Folder { name: String  items: [Media] @on_delete(cascade) }
        type Pin { name: String  media: Media @on_delete(cascade)  other: Media }
        "#,
    )
    .unwrap();
    Database::open_in_memory(schema, OpenOptions::default()).unwrap()
}

/// The `@on_delete` policy of the edge under test, by the source type and
/// relation field that carry it.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Policy {
    Deny,
    Remove,
    Cascade,
    /// `remove`, on a to-many relation.
    RemoveMany,
}

const POLICIES: [Policy; 4] = [Policy::Deny, Policy::Remove, Policy::Cascade, Policy::RemoveMany];

impl Policy {
    fn source(self) -> (&'static str, &'static str) {
        match self {
            Policy::Deny => ("DenyRef", "media"),
            Policy::Remove => ("RemoveRef", "media"),
            Policy::Cascade => ("CascadeRef", "media"),
            Policy::RemoveMany => ("Album", "items"),
        }
    }
}

fn named(db: &Database, ty: &str) -> u64 {
    let mut f = FieldMap::new();
    f.insert("name".into(), Value::String(format!("a {ty}")));
    db.create(ty, f).unwrap().id
}

/// No edge of `source.field` names a missing object, from either end.
fn assert_no_dangling(db: &Database, p: Policy, source: u64, media: u64) {
    let (ty, field) = p.source();
    let source_alive = db.get(ty, source).is_ok();
    let media_alive = db.get("Media", media).is_ok();
    let rel = db.rel_ids[&format!("{ty}.{field}")];
    let txn = db.storage.begin_txn();
    let forward = db.scan_prefix_raw(&txn, &KeyBuilder::edge_prefix(source, rel)).unwrap();
    let reverse = db.scan_prefix_raw(&txn, &KeyBuilder::reverse_edge_prefix(media, rel)).unwrap();
    for (target, _) in &forward {
        assert!(source_alive, "{p:?}: deleted source {source} still has an edge to {target}");
        assert!(db.get("Media", *target).is_ok(), "{p:?}: edge to deleted Media {target}");
    }
    for (from, _) in &reverse {
        assert!(media_alive, "{p:?}: deleted Media {media} still has an inbound edge from {from}");
        assert!(db.get(ty, *from).is_ok(), "{p:?}: inbound edge from deleted {ty} {from}");
    }
}

fn is_conflict<T: std::fmt::Debug>(r: EngineResult<T>) -> bool {
    match r {
        Err(EngineError::WriteConflict) => true,
        other => panic!("expected WriteConflict, got {other:?}"),
    }
}

/// What the retried delete must do once it sees the committed link.
fn assert_delete_after_link(db: &Database, p: Policy, source: u64, media: u64) {
    let (ty, field) = p.source();
    let result = db.delete("Media", media);
    if p == Policy::Deny {
        assert!(matches!(result, Err(EngineError::DeleteDenied { .. })), "{p:?}: {result:?}");
        assert_eq!(db.get_links(ty, source, field).unwrap().len(), 1);
        assert!(db.get("Media", media).is_ok());
    } else {
        result.unwrap();
        assert!(db.get("Media", media).is_err());
        if p == Policy::Cascade {
            assert!(db.get(ty, source).is_err(), "cascade must delete the new source");
        } else {
            assert!(db.get_links(ty, source, field).unwrap().is_empty(), "{p:?}: edge kept");
        }
    }
    assert_no_dangling(db, p, source, media);
}

/// Stage `link` and `delete` at one snapshot; commit the link first.
#[test]
fn link_then_delete_fails_the_delete() {
    for p in POLICIES {
        let db = open();
        let (ty, field) = p.source();
        let media = named(&db, "Media");
        let source = named(&db, ty);
        let mut link = WriteCtx::new(&db, None);
        let mut delete = WriteCtx::new(&db, None);
        assert!(db.stage_link(&mut link, (ty, source, field, media), None, None).unwrap());
        assert!(db.stage_delete(&mut delete, "Media", media, None).unwrap());
        link.commit().unwrap();
        assert!(is_conflict(delete.commit()), "{p:?}");
        assert_delete_after_link(&db, p, source, media);
    }
}

/// Stage `link` and `delete` at one snapshot; commit the delete first.
#[test]
fn delete_then_link_fails_the_link() {
    for p in POLICIES {
        let db = open();
        let (ty, field) = p.source();
        let media = named(&db, "Media");
        let source = named(&db, ty);
        let mut link = WriteCtx::new(&db, None);
        let mut delete = WriteCtx::new(&db, None);
        assert!(db.stage_link(&mut link, (ty, source, field, media), None, None).unwrap());
        assert!(db.stage_delete(&mut delete, "Media", media, None).unwrap());
        delete.commit().unwrap();
        assert!(is_conflict(link.commit()), "{p:?}");
        let retry = db.link(ty, source, field, media, None);
        assert!(matches!(retry, Err(EngineError::ObjectNotFound { .. })), "{p:?}: {retry:?}");
        assert!(db.get_links(ty, source, field).unwrap().is_empty());
        assert_no_dangling(&db, p, source, media);
    }
}

/// A create that links inline races a delete of its target, in each order.
#[test]
fn inline_create_races_delete_of_target() {
    for p in POLICIES {
        for create_first in [true, false] {
            let db = open();
            let (ty, field) = p.source();
            let media = named(&db, "Media");
            let source = db.next_object_id.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let mut fields = FieldMap::new();
            fields.insert(field.into(), Value::U64(media));
            let mut create = WriteCtx::new(&db, None);
            let mut delete = WriteCtx::new(&db, None);
            db.stage_create(&mut create, ty, source, &fields, &mut HashMap::new(), CreateKind::New)
                .unwrap();
            assert!(db.stage_delete(&mut delete, "Media", media, None).unwrap());
            if create_first {
                create.commit().unwrap();
                assert!(is_conflict(delete.commit()), "{p:?}");
                assert_delete_after_link(&db, p, source, media);
            } else {
                delete.commit().unwrap();
                assert!(is_conflict(create.commit()), "{p:?}");
                let retry = db.create(ty, fields.clone());
                assert!(matches!(retry, Err(EngineError::ObjectNotFound { .. })), "{p:?}: {retry:?}");
                assert_no_dangling(&db, p, source, media);
            }
        }
    }
}

/// The same race from the other end: a link out of an object that a
/// concurrent transaction deletes. Its outbound edges die with it, so the new
/// edge must not survive it either.
#[test]
fn link_races_delete_of_its_source() {
    for p in POLICIES {
        for link_first in [true, false] {
            let db = open();
            let (ty, field) = p.source();
            let media = named(&db, "Media");
            let source = named(&db, ty);
            let mut link = WriteCtx::new(&db, None);
            let mut delete = WriteCtx::new(&db, None);
            assert!(db.stage_link(&mut link, (ty, source, field, media), None, None).unwrap());
            assert!(db.stage_delete(&mut delete, ty, source, None).unwrap());
            if link_first {
                link.commit().unwrap();
                assert!(is_conflict(delete.commit()), "{p:?}");
                db.delete(ty, source).unwrap();
            } else {
                delete.commit().unwrap();
                assert!(is_conflict(link.commit()), "{p:?}");
                let retry = db.link(ty, source, field, media, None);
                assert!(matches!(retry, Err(EngineError::ObjectNotFound { .. })), "{p:?}: {retry:?}");
            }
            assert!(db.get(ty, source).is_err());
            assert!(db.get("Media", media).is_ok(), "{p:?}: deleting a source never touches its target");
            assert_no_dangling(&db, p, source, media);
        }
    }
}

/// A link out of an object that a delete of another object cascades to: the
/// new edge must die with the cascaded object, so the cascade must see it.
/// `Folder.items` is a to-many relation the cascade walks by scanning;
/// `Pin.other` is a to-one relation next to the cascading one, whose peer the
/// cascade reads from the parent's reverse-edge cover (empty here, so the
/// new edge is one the cover can't name).
#[test]
fn link_races_a_cascade_to_its_source() {
    for (ty, parent_field, field) in [("Folder", "items", "items"), ("Pin", "media", "other")] {
        for link_first in [true, false] {
            let db = open();
            let parent = named(&db, "Media");
            let other = named(&db, "Media");
            let child = named(&db, ty);
            db.link(ty, child, parent_field, parent, None).unwrap();
            let mut link = WriteCtx::new(&db, None);
            let mut delete = WriteCtx::new(&db, None);
            assert!(db.stage_link(&mut link, (ty, child, field, other), None, None).unwrap());
            assert!(db.stage_delete(&mut delete, "Media", parent, None).unwrap());
            if link_first {
                link.commit().unwrap();
                assert!(is_conflict(delete.commit()), "{ty}");
                db.delete("Media", parent).unwrap();
            } else {
                delete.commit().unwrap();
                assert!(is_conflict(link.commit()), "{ty}");
                let retry = db.link(ty, child, field, other, None);
                assert!(matches!(retry, Err(EngineError::ObjectNotFound { .. })), "{ty}: {retry:?}");
            }
            assert!(db.get(ty, child).is_err(), "{ty}: the cascade must delete the child");
            assert!(db.get("Media", other).is_ok());
            let rel = db.rel_ids[&format!("{ty}.{field}")];
            let txn = db.storage.begin_txn();
            let inbound = db.scan_prefix_raw(&txn, &KeyBuilder::reverse_edge_prefix(other, rel)).unwrap();
            assert!(inbound.is_empty(), "{ty}: Media {other} keeps an edge from deleted {ty} {child}");
            let outbound = db.scan_prefix_raw(&txn, &KeyBuilder::edge_prefix(child, rel)).unwrap();
            assert!(outbound.is_empty(), "{ty}: deleted {ty} {child} keeps an outbound edge");
        }
    }
}

/// A multi-write transaction that links (or creates with an inline link) to
/// an object deleted after its snapshot: its commit conflicts, its own retry
/// re-stages every step, and the step that needs the deleted object then
/// fails the transaction with `ObjectNotFound`, leaving nothing behind.
#[test]
fn write_txn_retries_into_object_not_found() {
    for inline in [false, true] {
        let db = open();
        let (ty, field) = Policy::Deny.source();
        let media = named(&db, "Media");
        let source = named(&db, ty);
        let bystander = named(&db, "Media");
        let deleted = std::cell::Cell::new(false);
        // The first step's guard commits the competing delete: after the
        // transaction took its snapshot, before it commits.
        let guard = |_: &GuardView<'_>| {
            if !deleted.replace(true) {
                db.delete("Media", media).unwrap();
            }
            true
        };
        let mut renamed = FieldMap::new();
        renamed.insert("name".into(), Value::String("renamed".into()));
        let mut txn = db.write_txn();
        txn.update_if("Media", bystander, renamed, &guard);
        let created = if inline {
            let mut fields = FieldMap::new();
            fields.insert(field.into(), Value::U64(media));
            Some(txn.create(ty, fields))
        } else {
            txn.link(ty, source, field, media, None);
            None
        };
        let result = txn.commit();
        assert!(matches!(result, Err(EngineError::ObjectNotFound { .. })), "inline={inline}: {result:?}");
        assert!(db.get_links(ty, source, field).unwrap().is_empty());
        if let Some(id) = created {
            assert!(db.get(ty, id).is_err(), "the failed transaction must not create");
        }
        let rel = db.rel_ids[&format!("{ty}.{field}")];
        let txn = db.storage.begin_txn();
        assert!(db.scan_prefix_raw(&txn, &KeyBuilder::reverse_edge_prefix(media, rel)).unwrap().is_empty());
    }
}

/// A link reads its ends' existence, not their fields: an update of either
/// end, committed in either order, does not conflict with it.
#[test]
fn link_does_not_conflict_with_an_update_of_either_end() {
    let db = open();
    let (ty, field) = Policy::Deny.source();
    for (update_ty, first) in [("Media", true), ("Media", false), (ty, true), (ty, false)] {
        let media = named(&db, "Media");
        let source = named(&db, ty);
        let id = if update_ty == "Media" { media } else { source };
        let mut renamed = FieldMap::new();
        renamed.insert("name".into(), Value::String("renamed".into()));
        let mut link = WriteCtx::new(&db, None);
        let mut update = WriteCtx::new(&db, None);
        assert!(db.stage_link(&mut link, (ty, source, field, media), None, None).unwrap());
        assert!(db.stage_update(&mut update, update_ty, id, renamed, None).unwrap().is_some());
        let (a, b) = if first { (link, update) } else { (update, link) };
        a.commit().unwrap();
        b.commit().unwrap();
        assert_eq!(db.get_links(ty, source, field).unwrap().len(), 1);
    }
}

/// The guarded forms retry the conflict themselves and report the outcome
/// the winner left: `delete_if` is denied by the committed link.
#[test]
fn delete_if_retries_into_the_policy() {
    let db = open();
    let (ty, field) = Policy::Deny.source();
    let media = named(&db, "Media");
    let source = named(&db, ty);
    let linked = std::cell::Cell::new(false);
    // Commit the competing link from inside the guard: after the delete's
    // attempt took its snapshot, before it commits.
    let guard = |_: &GuardView<'_>| {
        if !linked.replace(true) {
            db.link(ty, source, field, media, None).unwrap();
        }
        true
    };
    let result = db.delete_if("Media", media, None, &guard);
    assert!(matches!(result, Err(EngineError::DeleteDenied { .. })), "{result:?}");
    assert_no_dangling(&db, Policy::Deny, source, media);
}

/// Retry a plain write on `WriteConflict`, as a caller of the unguarded API
/// does.
fn retrying<T>(mut write: impl FnMut() -> EngineResult<T>) -> EngineResult<T> {
    loop {
        match write() {
            Err(EngineError::WriteConflict) => continue,
            other => return other,
        }
    }
}

/// The issue's reproduction, for every policy: a link and a delete of its
/// target released together on two threads. Every run ends in one of the
/// sequential outcomes, and no run leaves an edge to a missing object.
#[test]
fn concurrent_link_and_delete_never_dangle() {
    const RUNS: usize = 300;
    for p in POLICIES {
        let db = open();
        let (ty, field) = p.source();
        for _ in 0..RUNS {
            let media = named(&db, "Media");
            let source = named(&db, ty);
            let barrier = Arc::new(Barrier::new(2));
            let (d1, b1) = (Arc::clone(&db), Arc::clone(&barrier));
            let linker = std::thread::spawn(move || {
                b1.wait();
                retrying(|| d1.link(ty, source, field, media, None))
            });
            let (d2, b2) = (Arc::clone(&db), Arc::clone(&barrier));
            let deleter = std::thread::spawn(move || {
                b2.wait();
                retrying(|| d2.delete("Media", media))
            });
            let (link, delete) = (linker.join().unwrap(), deleter.join().unwrap());
            match (&link, &delete) {
                // Linked first; the delete then saw the edge.
                (Ok(()), Err(EngineError::DeleteDenied { .. })) if p == Policy::Deny => {}
                (Ok(()), Ok(())) if p != Policy::Deny => {}
                // Deleted first; the link then found no target.
                (Err(EngineError::ObjectNotFound { .. }), Ok(())) => {}
                other => panic!("{p:?}: not a sequential outcome: {other:?}"),
            }
            assert_no_dangling(&db, p, source, media);
        }
    }
}
