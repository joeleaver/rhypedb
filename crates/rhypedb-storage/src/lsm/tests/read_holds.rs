//! Compaction keeps every version a read in progress needs (GH #126), and
//! nothing a finished one needed.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use super::*;
use crate::zone::{CompareOp, FieldPredicate};

/// Overwrite `k`, then move everything to SSTs and merge them: what used to
/// take a version away from a read already under way.
fn overwrite_and_compact(tree: &LsmTree, k: &[u8], v: &[u8]) {
    put_kv(tree, k, v);
    tree.flush().unwrap();
    tree.compact().unwrap();
}

/// The issue's reproduction, through every read that takes a snapshot: each
/// sees the overwritten row and the deleted one after a compaction.
#[test]
fn every_read_at_a_held_snapshot_survives_overwrite_and_compaction() {
    for in_memory in [false, true] {
        let dir = tempfile::tempdir().unwrap();
        let tree = if in_memory {
            LsmTree::open_in_memory(test_config(dir.path())).unwrap()
        } else {
            LsmTree::open(test_config(dir.path())).unwrap()
        };
        put_kv(&tree, b"k:a", b"old");
        put_kv(&tree, b"k:b", b"gone later");
        tree.flush().unwrap();

        let s = tree.read_snapshot();
        del_k(&tree, b"k:b");
        overwrite_and_compact(&tree, b"k:a", b"new");
        // Again, so that versions newer than the snapshot get merged too.
        overwrite_and_compact(&tree, b"k:a", b"newer");
        assert_eq!(tree.sst_count(), 1);

        let a = (Bytes::from("k:a"), Bytes::from("old"));
        let b = (Bytes::from("k:b"), Bytes::from("gone later"));
        let rows = vec![a.clone(), b.clone()];
        assert_eq!(tree.get_at(&s, b"k:a").unwrap(), Some(a.1.clone()));
        assert_eq!(tree.get_at(&s, b"k:b").unwrap(), Some(b.1.clone()));
        assert_eq!(
            tree.multi_get_at(&s, &[b"k:a", b"k:b"]).unwrap(),
            vec![Some(a.1.clone()), Some(b.1.clone())]
        );
        assert_eq!(tree.scan_prefix_at(&s, b"k:").unwrap(), rows);
        assert_eq!(
            tree.multi_scan_prefix_at(&s, &[b"k:"]).unwrap(),
            vec![rows.clone()]
        );
        // `Ne` on a field the rows have no zone for: an unfiltered scan.
        let pred = FieldPredicate {
            field_id: 0,
            op: CompareOp::Ne,
            target: 0,
        };
        assert_eq!(
            tree.scan_prefix_filtered_at(&s, b"k:", &pred).unwrap(),
            rows
        );
        assert_eq!(tree.count_prefix_at(&s, b"k:").unwrap(), 2);
        assert_eq!(tree.scan_prefix_at_limited(&s, b"k:", 2).unwrap(), rows);
        assert_eq!(
            tree.scan_from_at_limited(&s, b"k:", b"k:b", 2).unwrap(),
            vec![b]
        );
        assert_eq!(
            tree.scan_chunk_raw(&s, b"k:", b"k:", 10).unwrap().live,
            rows
        );

        // A snapshot taken now sees the new state.
        let now = tree.read_snapshot();
        assert_eq!(
            tree.scan_prefix_at(&now, b"k:").unwrap(),
            vec![(a.0, Bytes::from("newer"))]
        );
    }
}

/// The other side: once the snapshot is dropped, compaction collects.
#[test]
fn dropping_the_snapshot_lets_compaction_collect() {
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();
    let versions = |tree: &LsmTree| -> usize {
        tree.read_view()
            .ssts
            .iter()
            .map(|sst| sst.max_entry_count())
            .sum()
    };
    put_kv(&tree, b"k", b"v0");
    let held = tree.read_snapshot();
    overwrite_and_compact(&tree, b"k", b"v1");
    overwrite_and_compact(&tree, b"k", b"v2");
    assert_eq!(versions(&tree), 3, "held: v0 and all that is newer");

    drop(held);
    overwrite_and_compact(&tree, b"k", b"v3");
    assert_eq!(versions(&tree), 1, "released: only the newest is left");
}

/// Readers, a writer and a compactor at once. Each commit rewrites every key
/// with one round number, and deletes or restores one key, so a read at any
/// snapshot must find exactly the rows of one round, whatever is compacted
/// meanwhile, and must find them again when it repeats.
#[test]
fn reads_stay_consistent_under_concurrent_overwrites_and_compactions() {
    const KEYS: u64 = 24;
    const SEEDS: u64 = 4;
    for seed in 0..SEEDS {
        let dir = tempfile::tempdir().unwrap();
        let mut config = test_config(dir.path());
        config.sync_on_commit = false;
        let tree = LsmTree::open(config).unwrap();
        let key = |i: u64| format!("k:{i:04}").into_bytes();
        // In round `r`, key `r % KEYS` is absent and the rest hold `r`.
        let write_round = |r: u64| {
            let mut txn = tree.begin_txn();
            for i in 0..KEYS {
                if i == r % KEYS {
                    tree.delete(&mut txn, &key(i)).unwrap();
                } else {
                    tree.put(&mut txn, &key(i), Bytes::from(r.to_string()))
                        .unwrap();
                }
            }
            tree.commit(&mut txn).unwrap();
        };
        write_round(0);

        let stop = AtomicBool::new(false);
        let compactions = AtomicUsize::new(0);
        std::thread::scope(|s| {
            s.spawn(|| {
                let mut r = 0;
                while !stop.load(Ordering::Relaxed) {
                    r += 1;
                    write_round(r);
                }
            });
            s.spawn(|| {
                while !stop.load(Ordering::Relaxed) {
                    tree.flush().unwrap();
                    tree.compact().unwrap();
                    compactions.fetch_add(1, Ordering::Relaxed);
                }
            });
            let readers: Vec<_> = (0..4u64)
                .map(|reader| {
                    let (tree, compactions) = (&tree, &compactions);
                    s.spawn(move || -> std::result::Result<(), String> {
                        let mut rng = (seed * 31 + reader + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                        let mut next = move || {
                            rng ^= rng << 13;
                            rng ^= rng >> 7;
                            rng ^= rng << 17;
                            rng
                        };
                        for _ in 0..40 {
                            let snapshot = tree.read_snapshot();
                            let rows = tree.scan_prefix_at(&snapshot, b"k:").unwrap();
                            let round: u64 = rows
                                .first()
                                .and_then(|(_, v)| std::str::from_utf8(v).ok()?.parse().ok())
                                .ok_or("the first scan found no rows")?;
                            let want = |i: u64| {
                                (i != round % KEYS).then(|| Bytes::from(round.to_string()))
                            };
                            // Hold it across some compactions, reading between.
                            let until = compactions.load(Ordering::Relaxed) + next() as usize % 3;
                            loop {
                                let last = compactions.load(Ordering::Relaxed) >= until;
                                let i = next() % KEYS;
                                let got = tree.get_at(&snapshot, &key(i)).unwrap();
                                if got != want(i) {
                                    return Err(format!("round {round}, key {i}: got {got:?}"));
                                }
                                let rows = tree.scan_prefix_at(&snapshot, b"k:").unwrap();
                                let expected: Vec<(Bytes, Bytes)> = (0..KEYS)
                                    .filter_map(|i| Some((Bytes::from(key(i)), want(i)?)))
                                    .collect();
                                if rows != expected {
                                    return Err(format!(
                                        "round {round}: a scan found {} of {} rows",
                                        rows.len(),
                                        expected.len()
                                    ));
                                }
                                if last {
                                    break;
                                }
                            }
                        }
                        Ok(())
                    })
                })
                .collect();
            let results: Vec<_> = readers.into_iter().map(|r| r.join()).collect();
            // Before looking at the results: a failure must not leave the
            // writer and the compactor running.
            stop.store(true, Ordering::Relaxed);
            for result in results {
                assert_eq!(result.expect("a reader panicked"), Ok(()), "seed {seed}");
            }
        });
        assert_eq!(tree.txn_manager().active_snapshot_stats(), (0, 0));
    }
}
