//! What a transaction's own writes, range deletes and reads do to one another.
//! jkbase's mail store relies on the three ordering rules tested first.

use std::ops::Bound;

use super::*;
use crate::lsm::{RangeScanOptions, ScanDirection};

const BEFORE: &[(&str, &str)] = &[("a", "old"), ("k1", "old"), ("k2", "old"), ("k3", "old"), ("z", "old")];

fn seeded(dir: &Path) -> Arc<LsmTree> {
    let tree = open(dir);
    for (k, v) in BEFORE {
        put_kv(&tree, k.as_bytes(), v.as_bytes());
    }
    tree
}

/// Run `body` in a transaction over the rows of `BEFORE`, commit, and expect
/// `want` at every stage. Also with the old rows already in an SST, so that the
/// range tombstone and what it hides start in different sources.
fn check(body: impl Fn(&LsmTree, &mut Transaction), want: &[(&str, &str)]) {
    for flushed in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let tree = seeded(dir.path());
        if flushed {
            tree.flush().unwrap();
        }
        let mut txn = tree.begin_txn();
        body(&tree, &mut txn);
        tree.commit(&mut txn).unwrap();
        at_every_stage(dir.path(), tree, |tree, stage| {
            assert_eq!(rows(tree, b""), pairs(want), "{stage}");
            for key in ["a", "k1", "k15", "k2", "k3", "z"] {
                let value = want.iter().find(|(k, _)| *k == key);
                let value = value.map(|(_, v)| Bytes::copy_from_slice(v.as_bytes()));
                let got = tree.get_at(&tree.read_snapshot(), key.as_bytes()).unwrap();
                assert_eq!(got, value, "{key} {stage}");
            }
        });
    }
}

#[test]
fn rule_1_writes_before_the_range_delete_are_deleted() {
    check(
        |tree, txn| {
            put(tree, txn, b"k15", b"new");
            put(tree, txn, b"k2", b"new");
            tree.delete_range(txn, b"k", b"l").unwrap();
        },
        &[("a", "old"), ("z", "old")],
    );
}

#[test]
fn rule_1_holds_across_end_statement() {
    check(
        |tree, txn| {
            put(tree, txn, b"k15", b"new");
            txn.end_statement();
            put(tree, txn, b"k2", b"new");
            txn.end_statement();
            tree.delete_range(txn, b"k", b"l").unwrap();
            txn.end_statement();
        },
        &[("a", "old"), ("z", "old")],
    );
}

#[test]
fn rule_2_writes_after_the_range_delete_survive() {
    for statements in [false, true] {
        check(
            |tree, txn| {
                tree.delete_range(txn, b"k", b"l").unwrap();
                if statements {
                    txn.end_statement();
                }
                put(tree, txn, b"k15", b"new");
                put(tree, txn, b"k2", b"new");
            },
            &[("a", "old"), ("k15", "new"), ("k2", "new"), ("z", "old")],
        );
    }
}

#[test]
fn rule_3_own_reads_follow_finished_statements() {
    let dir = tempfile::tempdir().unwrap();
    let tree = seeded(dir.path());
    let mut txn = tree.begin_txn();
    let reads = Arc::clone(&tree);
    // The same by every kind of scan.
    let own = |txn: &Transaction| {
        let rows = reads.scan_prefix(txn, b"").unwrap();
        for direction in [ScanDirection::Forward, ScanDirection::Reverse] {
            let opts = RangeScanOptions { direction, keys_only: false };
            let scan = reads.scan_range(txn, Bound::Unbounded, Bound::Unbounded, opts).unwrap();
            let mut ranged: Vec<_> = scan.map(|row| row.unwrap()).collect();
            if direction == ScanDirection::Reverse {
                ranged.reverse();
            }
            assert_eq!(ranged, rows, "{direction:?}");
        }
        text(rows)
    };
    let get = |txn: &Transaction, k: &[u8]| reads.get(txn, k).unwrap();

    put(&tree, &mut txn, b"k0", b"new");
    txn.end_statement();
    tree.delete_range(&mut txn, b"k", b"k3").unwrap();
    // Not before the statement ends.
    assert!(get(&txn, b"k1").is_some() && get(&txn, b"k0").is_some());
    assert_eq!(own(&txn).len(), 6);

    txn.end_statement();
    assert_eq!(own(&txn), pairs(&[("a", "old"), ("k3", "old"), ("z", "old")]));
    for hidden in [b"k1".as_slice(), b"k0", b"k2"] {
        assert_eq!(get(&txn, hidden), None);
    }
    assert_eq!(get(&txn, b"k3"), Some(Bytes::from("old")));
    // A prefix the range holds entirely, and one it holds nothing of.
    assert!(tree.scan_prefix(&txn, b"k2").unwrap().is_empty());
    assert_eq!(tree.scan_prefix(&txn, b"k3").unwrap().len(), 1);

    put(&tree, &mut txn, b"k2", b"again");
    assert_eq!(get(&txn, b"k2"), None);
    txn.end_statement();
    assert_eq!(get(&txn, b"k2"), Some(Bytes::from("again")));
    let want = pairs(&[("a", "old"), ("k2", "again"), ("k3", "old"), ("z", "old")]);
    assert_eq!(own(&txn), want);

    // Nobody else sees any of it before the commit.
    assert_eq!(rows(&tree, b""), pairs(BEFORE));
    tree.commit(&mut txn).unwrap();
    drop(reads);
    at_every_stage(dir.path(), tree, |tree, stage| {
        assert_eq!(rows(tree, b""), want, "{stage}");
    });
}

#[test]
fn put_range_delete_put_of_one_key_keeps_the_last() {
    for statements in [false, true] {
        let end = move |txn: &mut Transaction| {
            if statements {
                txn.end_statement();
            }
        };
        check(
            |tree, txn| {
                put(tree, txn, b"k2", b"first");
                end(txn);
                tree.delete_range(txn, b"k", b"l").unwrap();
                end(txn);
                put(tree, txn, b"k2", b"second");
                end(txn);
            },
            &[("a", "old"), ("k2", "second"), ("z", "old")],
        );
        check(
            |tree, txn| {
                tree.delete_range(txn, b"k", b"l").unwrap();
                end(txn);
                put(tree, txn, b"k2", b"first");
                tree.delete(txn, b"k2").unwrap();
                end(txn);
                put(tree, txn, b"k3", b"kept");
            },
            &[("a", "old"), ("k3", "kept"), ("z", "old")],
        );
    }
}

#[test]
fn several_overlapping_range_deletes_apply_in_order() {
    check(
        |tree, txn| {
            tree.delete_range(txn, b"k1", b"k2").unwrap();
            put(tree, txn, b"k15", b"one"); // Deleted by the next.
            tree.delete_range(txn, b"k12", b"k3").unwrap();
            put(tree, txn, b"k15", b"two");
            put(tree, txn, b"k2", b"two"); // Deleted by the last.
            tree.delete_range(txn, b"k2", b"k25").unwrap();
            tree.delete_range(txn, b"k2", b"k25").unwrap();
        },
        &[("a", "old"), ("k15", "two"), ("k3", "old"), ("z", "old")],
    );
    // Two that don't meet.
    check(
        |tree, txn| {
            tree.delete_range(txn, b"a", b"b").unwrap();
            tree.delete_range(txn, b"k2", b"zz").unwrap();
        },
        &[("k1", "old")],
    );
}

#[test]
fn the_range_is_half_open_and_an_empty_or_inverted_one_does_nothing() {
    check(
        |tree, txn| {
            tree.delete_range(txn, b"k1", b"k3").unwrap();
        },
        &[("a", "old"), ("k3", "old"), ("z", "old")],
    );
    let dir = tempfile::tempdir().unwrap();
    let tree = seeded(dir.path());
    let version = tree.read_snapshot().version();
    let mut txn = tree.begin_txn();
    tree.delete_range(&mut txn, b"k1", b"k1").unwrap();
    tree.delete_range(&mut txn, b"k3", b"k1").unwrap();
    tree.delete_range(&mut txn, b"", b"").unwrap();
    txn.record_delete_range(Bytes::from("z"), Bytes::from("a"));
    assert!(txn.is_empty());
    assert_eq!(tree.commit(&mut txn).unwrap(), version);
    assert_eq!(rows(&tree, b""), pairs(BEFORE));
    // It leaves no trace that would bar older releases.
    assert!(!tree.range_deletes_marked() && tree.sst_count() == 0);
}

#[test]
fn an_aborted_or_dropped_range_delete_does_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let tree = seeded(dir.path());
    let mut txn = tree.begin_txn();
    tree.delete_range(&mut txn, b"a", b"zz").unwrap();
    tree.abort(&mut txn);
    let mut txn = tree.begin_txn();
    tree.delete_range(&mut txn, b"a", b"zz").unwrap();
    drop(txn);
    assert_eq!(rows(&tree, b""), pairs(BEFORE));
    assert!(!tree.range_deletes_marked());
}

#[test]
fn older_snapshots_still_see_the_rows() {
    let dir = tempfile::tempdir().unwrap();
    let tree = seeded(dir.path());
    let reader = tree.begin_txn();
    del_range(&tree, b"k", b"l");
    put_kv(&tree, b"k2", b"new");
    let between = tree.begin_txn();
    del_range(&tree, b"a", b"k25");
    let check = |stage: &str| {
        let own = |txn| text(tree.scan_prefix(txn, b"").unwrap());
        assert_eq!(own(&reader), pairs(BEFORE), "{stage}");
        assert_eq!(own(&between), pairs(&[("a", "old"), ("k2", "new"), ("z", "old")]), "{stage}");
        assert_eq!(rows(&tree, b""), pairs(&[("z", "old")]), "{stage}");
    };
    check("in the memtable");
    tree.flush().unwrap();
    check("in an SST");
    // A compaction keeps what the two readers can see.
    put_kv(&tree, b"z", b"old");
    tree.flush().unwrap();
    tree.compact().unwrap();
    check("compacted");
    drop((reader, between));
    tree.compact().unwrap();
    assert_eq!(rows(&tree, b""), pairs(&[("z", "old")]));
    assert_eq!((sst_entries(&tree), sst_tombstones(&tree)), (1, 0));
}
