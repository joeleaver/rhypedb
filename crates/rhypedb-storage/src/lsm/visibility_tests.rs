//! A flush must never hide an acknowledged write from a concurrent reader.
//!
//! A flush moves a memtable's rows from the active memtable to the frozen
//! (immutable) list and then into an SST. Readers take no flush lock, so every
//! state a reader can observe must hold every committed row in some source.
//! These tests pause a flush, or a reader, at the exact point where an
//! unsynchronised hand-over would leave a row in no source the reader looks
//! at, and check every read path still sees it.

use std::sync::Arc;
use std::sync::mpsc;
use std::time::Duration;

use bytes::Bytes;

use super::pause::PausePoint;
use super::*;
use crate::key::{KeyBuilder, KeyPrefix, SEPARATOR};
use crate::zone::{CompareOp, FieldPredicate};

/// Bound on every wait, so a missing pause point fails the test instead of
/// hanging it.
const WAIT: Duration = Duration::from_secs(30);

/// Object type the tests write under.
const TYPE_ID: u64 = 7;

/// Rows flushed to an SST before the paused flush, and rows still in the
/// active memtable when it starts.
const IN_SST: u64 = 3;
const IN_ACTIVE: u64 = 4;
const TOTAL: usize = (IN_SST + IN_ACTIVE) as usize;

fn object_prefix() -> Vec<u8> {
    let mut p = vec![KeyPrefix::Object as u8, SEPARATOR];
    p.extend_from_slice(&TYPE_ID.to_be_bytes());
    p.push(SEPARATOR);
    p
}

fn config(dir: &std::path::Path) -> LsmConfig {
    let mut c = LsmConfig::new(dir);
    // Only the tests flush; a size-triggered flush would move the window.
    c.memtable_flush_size = usize::MAX;
    c.compact_trigger_ssts = usize::MAX;
    c.background_compaction = false;
    c.sync_on_commit = false;
    c
}

/// A tree holding `IN_SST` rows in an SST and `IN_ACTIVE` acknowledged rows in
/// its active memtable. The temp dir (on-disk trees only) must outlive it.
fn seeded_tree(in_memory: bool) -> (Option<tempfile::TempDir>, Arc<LsmTree>) {
    let (dir, tree) = if in_memory {
        let tree = LsmTree::open_in_memory(LsmConfig::new("unused")).unwrap();
        (None, tree)
    } else {
        let dir = tempfile::tempdir().unwrap();
        let tree = LsmTree::open(config(dir.path())).unwrap();
        (Some(dir), tree)
    };
    for id in 0..IN_SST + IN_ACTIVE {
        if id == IN_SST {
            tree.flush().unwrap();
        }
        let mut txn = tree.begin_txn();
        tree.put(
            &mut txn,
            &KeyBuilder::object(TYPE_ID, id),
            Bytes::from_static(b"v"),
        )
        .unwrap();
        tree.commit(&mut txn).unwrap();
    }
    assert_eq!(tree.sst_count(), 1);
    (dir, tree)
}

/// A read path under test: how many of the seeded rows it sees at `version`.
type Reader = fn(&LsmTree, u64) -> usize;

fn readers() -> Vec<(&'static str, Reader)> {
    vec![
        ("get_at", |t, v| {
            (0..IN_SST + IN_ACTIVE)
                .filter(|id| {
                    t.get_at(v, &KeyBuilder::object(TYPE_ID, *id))
                        .unwrap()
                        .is_some()
                })
                .count()
        }),
        ("multi_get_at", |t, v| {
            let keys: Vec<Bytes> = (0..IN_SST + IN_ACTIVE)
                .map(|id| KeyBuilder::object(TYPE_ID, id))
                .collect();
            let refs: Vec<&[u8]> = keys.iter().map(|k| k.as_ref()).collect();
            t.multi_get_at(v, &refs)
                .unwrap()
                .iter()
                .filter(|r| r.is_some())
                .count()
        }),
        ("scan_prefix_at", |t, v| {
            t.scan_prefix_at(v, &object_prefix()).unwrap().len()
        }),
        ("multi_scan_prefix_at", |t, v| {
            t.multi_scan_prefix_at(v, &[&object_prefix()]).unwrap()[0].len()
        }),
        ("scan_prefix_filtered_at", |t, v| {
            // `Ne` never lets a zone map skip a block: a pure visibility check.
            let pred = FieldPredicate {
                field_id: 0,
                op: CompareOp::Ne,
                target: 0,
            };
            t.scan_prefix_filtered_at(v, &object_prefix(), &pred)
                .unwrap()
                .len()
        }),
        ("count_prefix_at", |t, v| {
            t.count_prefix_at(v, &object_prefix()).unwrap() as usize
        }),
        ("scan_chunk_raw", |t, v| {
            let p = object_prefix();
            t.scan_chunk_raw(v, &p, &p, 1000).unwrap().live.len()
        }),
        ("live_object_ids", |t, _| {
            // Reads at the current snapshot; nothing commits during these tests.
            t.live_object_ids()
                .unwrap()
                .get(&TYPE_ID)
                .map_or(0, |ids| ids.len() as usize)
        }),
    ]
}

/// Install a hook that, the FIRST time `point` is reached, reports it on the
/// returned receiver and blocks that thread until the returned sender is used
/// (or dropped). Later hits pass straight through.
fn pause_once(tree: &LsmTree, point: PausePoint) -> (mpsc::Receiver<()>, mpsc::Sender<()>) {
    let (reached_tx, reached_rx) = mpsc::channel::<()>();
    let (resume_tx, resume_rx) = mpsc::channel::<()>();
    let gate = parking_lot::Mutex::new(Some((reached_tx, resume_rx)));
    tree.set_pause_hook(Some(Arc::new(move |p| {
        if p != point {
            return;
        }
        let first = gate.lock().take();
        if let Some((reached, resume)) = first {
            let _ = reached.send(());
            let _ = resume.recv_timeout(WAIT);
        }
    })));
    (reached_rx, resume_tx)
}

/// While a flush is paused just after rotating the memtable, every read path
/// sees every acknowledged row — the frozen memtable is already readable.
#[test]
fn a_flush_paused_after_rotation_hides_no_acknowledged_row() {
    let mut failures = Vec::new();
    for in_memory in [false, true] {
        for (name, read) in readers() {
            let (_dir, tree) = seeded_tree(in_memory);
            let (reached, resume) = pause_once(&tree, PausePoint::FlushAfterRotate);
            let flusher = {
                let tree = Arc::clone(&tree);
                std::thread::spawn(move || tree.flush())
            };
            reached
                .recv_timeout(WAIT)
                .expect("flush never reached its pause point");

            let version = tree.read_snapshot();
            let seen = read(&tree, version);

            resume.send(()).unwrap();
            flusher.join().unwrap().unwrap();
            tree.set_pause_hook(None);
            if seen != TOTAL {
                failures.push(format!(
                    "{name} (in_memory={in_memory}): saw {seen} of {TOTAL}"
                ));
            }
            assert_eq!(
                read(&tree, version),
                TOTAL,
                "{name} (in_memory={in_memory}) after flush"
            );
            assert_eq!(tree.sst_count(), 2);
        }
    }
    assert!(
        failures.is_empty(),
        "mid-flush reads missed acknowledged rows: {failures:#?}"
    );
}

/// A whole flush that runs after a reader took its view of the tree (and
/// before it read anything) hides no acknowledged row from that reader:
/// the view it took still holds the rows the flush moved.
#[test]
fn a_flush_inside_a_reads_window_hides_no_acknowledged_row() {
    let mut failures = Vec::new();
    for in_memory in [false, true] {
        for (name, read) in readers() {
            let (_dir, tree) = seeded_tree(in_memory);
            let version = tree.read_snapshot();
            let (reached, resume) = pause_once(&tree, PausePoint::ReadAfterView);
            let reader = {
                let tree = Arc::clone(&tree);
                std::thread::spawn(move || read(&tree, version))
            };
            reached
                .recv_timeout(WAIT)
                .expect("read never reached its pause point");

            tree.flush().unwrap();
            assert_eq!(tree.sst_count(), 2);

            resume.send(()).unwrap();
            let seen = reader.join().unwrap();
            tree.set_pause_hook(None);
            if seen != TOTAL {
                failures.push(format!(
                    "{name} (in_memory={in_memory}): saw {seen} of {TOTAL}"
                ));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "reads spanning a flush missed acknowledged rows: {failures:#?}"
    );
}
