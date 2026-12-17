//! `Database::head_version`: the latest committed version, the number change
//! events carry as `version`. These tests pin the guarantees a change-feed
//! consumer relies on to line the feed up with its reads: a returned write is
//! at or below the head, the head never goes back, and a read started after a
//! head read of `h` observes every commit `<= h`.

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Barrier};
use std::thread;

use rhypedb_engine::database::Database;
use rhypedb_engine::object::{FieldMap, Value};
use rhypedb_schema::parser::parse_schema;
use rhypedb_subscribe::{ChangeEvent, ChangeKind, SubscriptionFilter};

const SCHEMA: &str = "type Item { name: String @unique  n: u64 @indexed }";

fn open(dir: &tempfile::TempDir) -> Arc<Database> {
    Database::open(parse_schema(SCHEMA).unwrap(), dir.path()).unwrap()
}

fn item(name: &str, n: u64) -> FieldMap {
    let mut f = FieldMap::new();
    f.insert("name".into(), Value::String(name.into()));
    f.insert("n".into(), Value::U64(n));
    f
}

/// The one event a single-object write just produced.
fn only_event(rx: &Receiver<ChangeEvent>) -> ChangeEvent {
    let ev = rx.try_recv().expect("the write published its event before returning");
    assert!(rx.try_recv().is_err(), "exactly one event");
    ev
}

#[test]
fn every_returned_write_is_at_or_below_the_head() {
    let dir = tempfile::tempdir().unwrap();
    let db = open(&dir);
    let (_sub, rx) = db.subscriptions().subscribe(SubscriptionFilter::all());

    let mut last = db.head_version();
    assert_eq!(last, db.read_snapshot().version(), "the head is what a snapshot reads at");

    let created = db.create("Item", item("a", 1)).unwrap();
    let ev = only_event(&rx);
    assert_eq!(ev.kind, ChangeKind::Create);
    assert!(ev.version > last, "a commit takes a version above the previous head");
    let head = db.head_version();
    assert!(head >= ev.version, "head {head} below the returned create's version {}", ev.version);
    last = head;

    db.update("Item", created.id, item("a", 2)).unwrap();
    let ev = only_event(&rx);
    assert_eq!(ev.kind, ChangeKind::Update);
    assert!(ev.version > last);
    let head = db.head_version();
    assert!(head >= ev.version, "head {head} below the returned update's version {}", ev.version);
    last = head;

    db.delete("Item", created.id).unwrap();
    let ev = only_event(&rx);
    assert_eq!(ev.kind, ChangeKind::Delete);
    assert!(ev.version > last);
    assert!(db.head_version() >= ev.version);
}

#[test]
fn the_head_survives_a_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let head = {
        let db = open(&dir);
        db.create("Item", item("a", 1)).unwrap();
        db.create("Item", item("b", 2)).unwrap();
        db.head_version()
    };
    let db = open(&dir);
    assert!(db.head_version() >= head, "a reopened database's head never goes back");
}

/// Writers commit on several threads while a reader repeatedly reads the head,
/// then scans the type and probes the `@unique` index for every name a writer
/// will create. Every create whose event version is `<= h` must be found by
/// both reads that followed the head read of `h` (the object rows and the
/// index rows commit together), and the head must never go back.
#[test]
fn a_read_after_a_head_read_observes_every_commit_up_to_it() {
    const WRITERS: usize = 4;
    const PER_WRITER: usize = 150;

    let dir = tempfile::tempdir().unwrap();
    let db = open(&dir);
    let (_sub, rx) = db.subscriptions().subscribe(SubscriptionFilter::for_type("Item"));

    let start = Arc::new(Barrier::new(WRITERS + 1));
    let done = Arc::new(AtomicBool::new(false));

    let reader = {
        let (db, start, done) = (db.clone(), start.clone(), done.clone());
        thread::spawn(move || {
            start.wait();
            let mut samples = Vec::new();
            let mut last = 0;
            loop {
                let finished = done.load(Ordering::Acquire);
                let head = db.head_version();
                assert!(head >= last, "head went back: {last} -> {head}");
                last = head;
                let ids: HashSet<u64> = db.scan_type("Item").unwrap().iter().map(|o| o.id).collect();
                let by_unique: HashSet<u64> = (0..WRITERS)
                    .flat_map(|w| (0..PER_WRITER).map(move |i| format!("w{w}-{i}")))
                    .filter_map(|name| {
                        db.find_by_unique("Item", "name", &Value::String(name)).unwrap().map(|o| o.id)
                    })
                    .collect();
                samples.push((head, ids, by_unique));
                if finished {
                    return samples;
                }
            }
        })
    };

    let writers: Vec<_> = (0..WRITERS)
        .map(|w| {
            let (db, start) = (db.clone(), start.clone());
            thread::spawn(move || {
                start.wait();
                for i in 0..PER_WRITER {
                    db.create("Item", item(&format!("w{w}-{i}"), i as u64)).unwrap();
                }
            })
        })
        .collect();
    for w in writers {
        w.join().unwrap();
    }
    done.store(true, Ordering::Release);
    let samples = reader.join().unwrap();

    let creates: Vec<(u64, u64)> = rx.try_iter().map(|ev| (ev.version, ev.object_id)).collect();
    assert_eq!(creates.len(), WRITERS * PER_WRITER, "one event per create");

    // The reader's last sample started after every writer returned.
    let (final_head, final_ids, final_unique) = samples.last().unwrap();
    assert!(creates.iter().all(|(v, _)| v <= final_head), "every returned create is <= the head");
    assert_eq!(final_ids.len(), WRITERS * PER_WRITER);
    assert_eq!(final_unique, final_ids, "the unique index finds exactly the scanned objects");

    let mut checked = 0usize;
    for (head, ids, by_unique) in &samples {
        for (version, id) in &creates {
            if version <= head {
                assert!(
                    ids.contains(id),
                    "create of {id} at version {version} is <= head {head} but the scan after it missed it"
                );
                assert!(
                    by_unique.contains(id),
                    "create of {id} at version {version} is <= head {head} but the unique lookup after it missed it"
                );
                checked += 1;
            }
        }
    }
    assert!(samples.len() > 1 && checked > 0, "the reader sampled while writers ran");
}
