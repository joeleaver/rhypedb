//! Bounds that don't line up with stored keys, and the prefix-free rule.

use super::*;
use std::ops::Bound::{Excluded, Included, Unbounded};

/// Run `check` with the same rows in the memtable, in an SST, and split.
fn in_every_layer(rows: &[&'static [u8]], check: impl Fn(&LsmTree)) {
    for flush_after in [None, Some(rows.len() / 2), Some(rows.len())] {
        let tree = in_memory();
        for (i, row) in rows.iter().enumerate() {
            if flush_after == Some(i) {
                tree.flush().unwrap();
            }
            write(&tree, [(row, Some("v"))]);
        }
        if flush_after == Some(rows.len()) {
            tree.flush().unwrap();
        }
        check(&tree);
    }
}

#[test]
fn a_bound_that_extends_a_stored_key() {
    in_every_layer(&[b"a1", b"b1", b"c1"], |tree| {
        // `b1` is below `b1‖00`, though every stored version of it sorts after.
        for bound in [&b"b1\0"[..], b"b1\0\0\0", b"b1\xFF", b"b1\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFF"] {
            for lower in [Included(bound), Excluded(bound)] {
                assert_eq!(keys(tree, lower, Unbounded, FORWARD), [b"c1"], "{lower:?}");
                assert_eq!(keys(tree, lower, Unbounded, REVERSE), [b"c1"], "{lower:?}");
            }
            for upper in [Included(bound), Excluded(bound)] {
                assert_eq!(keys(tree, Unbounded, upper, FORWARD), [b"a1", b"b1"], "{upper:?}");
                assert_eq!(keys(tree, Unbounded, upper, REVERSE), [b"b1", b"a1"], "{upper:?}");
            }
            // Both bounds extend it, with nothing between them.
            let above = [bound, b"\xFF"].concat();
            for opts in [FORWARD, REVERSE] {
                assert!(keys(tree, Included(bound), Excluded(&above), opts).is_empty());
            }
        }
    });
}

#[test]
fn a_bound_that_is_a_stored_key_or_a_prefix_of_some() {
    in_every_layer(&[b"a1", b"b1", b"b2", b"c1"], |tree| {
        assert_eq!(keys(tree, Included(b"b1"), Included(b"b2"), FORWARD), [b"b1", b"b2"]);
        assert_eq!(keys(tree, Excluded(b"b1"), Included(b"b2"), REVERSE), [b"b2"]);
        assert_eq!(keys(tree, Included(b"b1"), Excluded(b"b2"), REVERSE), [b"b1"]);
        assert_eq!(keys(tree, Included(b"b1"), Included(b"b1"), REVERSE), [b"b1"]);
        assert_eq!(keys(tree, Included(b"b"), Excluded(b"c"), FORWARD), [b"b1", b"b2"]);
        assert_eq!(keys(tree, Excluded(b"b"), Included(b"c"), REVERSE), [b"b2", b"b1"]);
        assert_eq!(keys(tree, Included(b""), Unbounded, FORWARD).len(), 4);
        assert!(keys(tree, Unbounded, Excluded(b""), REVERSE).is_empty());
    });
}

#[test]
fn empty_and_inverted_ranges_yield_nothing() {
    in_every_layer(&[b"a1", b"b1", b"c1"], |tree| {
        for opts in [FORWARD, REVERSE] {
            for (lower, upper) in [
                (Included(&b"c1"[..]), Included(&b"a1"[..])),
                (Excluded(b"c"), Excluded(b"a")),
                (Excluded(b"b1"), Excluded(b"b1")),
                (Included(b"b1"), Excluded(b"b1")),
                (Excluded(b"b1"), Included(b"b1")),
                (Excluded(b"b1"), Excluded(b"b1\0")),
                (Included(b"b2"), Included(b"b9")),
                (Included(b"d"), Unbounded),
                (Unbounded, Included(b"a")),
            ] {
                assert!(keys(tree, lower, upper, opts).is_empty(), "{lower:?} {upper:?}");
            }
        }
    });
    assert!(keys(&in_memory(), Unbounded, Unbounded, REVERSE).is_empty());
}

#[test]
fn resuming_after_the_last_key_visits_every_key_once() {
    let tree = in_memory();
    for id in 0..100 {
        write(&tree, [(id_key(id), Some("v"))]);
        if id % 30 == 0 {
            tree.flush().unwrap();
        }
    }
    let txn = tree.begin_txn();
    for opts in [FORWARD, REVERSE] {
        let mut seen: Vec<u64> = Vec::new();
        let mut last: Option<Bytes> = None;
        loop {
            let resume = last.as_deref().map_or(Unbounded, Excluded);
            let (lower, upper) = match opts.direction {
                ScanDirection::Forward => (resume, Unbounded),
                ScanDirection::Reverse => (Unbounded, resume),
            };
            let page: Vec<_> = tree
                .scan_range(&txn, lower, upper, opts)
                .unwrap()
                .take(7)
                .map(|row| row.unwrap().0)
                .collect();
            let Some(end) = page.last() else { break };
            last = Some(end.clone());
            seen.extend(page.iter().map(|k| id_of(k)));
        }
        if opts.direction == ScanDirection::Reverse {
            seen.reverse();
        }
        assert_eq!(seen, (0..100).collect::<Vec<_>>());
    }
}

/// The guard must fire wherever the two keys live, in either direction.
#[cfg(debug_assertions)]
#[test]
fn a_keyspace_that_is_not_prefix_free_panics_in_debug_builds() {
    for split in [false, true] {
        for opts in [FORWARD, REVERSE] {
            let tree = in_memory();
            write(&tree, [("a", Some("v"))]);
            if split {
                tree.flush().unwrap();
            }
            write(&tree, [("a1", Some("v")), ("a2", Some("v"))]);
            let scan = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                keys(&tree, Unbounded, Unbounded, opts)
            }));
            let panic = scan.expect_err("must not return rows out of order");
            let message = panic.downcast_ref::<String>().unwrap();
            assert!(message.contains("not prefix-free"), "{message}");
        }
    }
}

/// Also when one key of the pair is outside the range, where the scan would
/// end before it reached the rows inside.
#[cfg(debug_assertions)]
#[test]
fn a_prefix_pair_across_the_end_of_the_range_panics_in_debug_builds() {
    in_every_layer(&[b"a", b"a1", b"a2", b"b"], |tree| {
        for (lower, upper, opts) in [
            // `a` is met first and is below the range.
            (Included(&b"a1"[..]), Excluded(&b"a3"[..]), REVERSE),
            // `a1` is met first and is above the range.
            (Included(b"a"), Included(b"a"), FORWARD),
            (Included(b"a"), Included(b"a"), REVERSE),
            (Unbounded, Excluded(b"a1"), FORWARD),
        ] {
            let scan = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                keys(tree, lower, upper, opts)
            }));
            // Keys that live in different sources don't hide one another.
            let Err(panic) = scan else {
                let all = scan.unwrap();
                let mut want = vec![b"a".to_vec(), b"a1".to_vec(), b"a2".to_vec()];
                let range = crate::range::KeyRange::new(lower, upper);
                want.retain(|k| !range.is_below(k) && !range.is_above(k));
                if opts == REVERSE {
                    want.reverse();
                }
                assert_eq!(all, want, "{lower:?} {upper:?} {opts:?}");
                assert!(tree.sst_count() == 1 && !tree.levels().active.is_empty());
                continue;
            };
            let message = panic.downcast_ref::<String>().unwrap();
            assert!(message.contains("not prefix-free"), "{message}");
        }
    });
}
