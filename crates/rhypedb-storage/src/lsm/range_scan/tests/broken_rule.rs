//! The debug-build guard (`crate::range::guard`): over stored keys that are NOT
//! prefix-free, a scan read to its end returns the right rows or panics.

use std::cell::Cell;
use std::ops::Bound::{Excluded, Included, Unbounded};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Once;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::bounds::in_every_layer;
use super::model::{Model, Row, expected};
use super::*;
use crate::mvcc::Transaction;

/// Run `scan`, or return the guard's message if that panics. Any other panic
/// goes on. The guard's panics are expected by the thousand here, so they are
/// not printed; the hook is shared by all threads, so it only keeps quiet for
/// one that is in here.
fn guarded<T>(scan: impl FnOnce() -> T) -> std::result::Result<T, String> {
    thread_local! {
        static QUIET: Cell<bool> = const { Cell::new(false) };
    }
    static HOOK: Once = Once::new();
    HOOK.call_once(|| {
        let print = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if !QUIET.get() {
                print(info);
            }
        }));
    });
    QUIET.set(true);
    let out = catch_unwind(AssertUnwindSafe(scan));
    QUIET.set(false);
    out.map_err(|panic| match panic.downcast::<String>() {
        Ok(message) if message.contains("not prefix-free") => *message,
        Ok(message) => panic!("not the guard's panic: {message}"),
        Err(panic) => std::panic::resume_unwind(panic),
    })
}

#[test]
fn a_pair_in_the_range_panics_wherever_the_keys_live() {
    in_every_layer(&[b"a", b"a1", b"a2"], |tree| {
        for opts in [FORWARD, REVERSE] {
            guarded(|| keys(tree, Unbounded, Unbounded, opts)).expect_err("out of order");
        }
    });
}

/// The walk ends too early, or in reverse starts in the wrong place.
#[test]
fn a_pair_that_spoils_an_end_of_the_range_panics() {
    let stored: [&[&'static [u8]]; 3] = [
        &[b"a", b"a1", b"a2", b"b"],
        &[b"\xFFa\0", b"\xFF\xFF", b"\xFF\xFF\xFF"],
        &[b"a", b"a\xFF", b"a\xFF1"],
    ];
    for (rows, lower, upper, opts) in [
        // `a` is met first and is below the range.
        (stored[0], Included(&b"a1"[..]), Excluded(&b"a3"[..]), REVERSE),
        // `a1` is met first and is above the range.
        (stored[0], Included(b"a"), Included(b"a"), FORWARD),
        (stored[0], Included(b"a"), Included(b"a"), REVERSE),
        (stored[0], Unbounded, Excluded(b"a1"), FORWARD),
        // `a1` is met first and is in the range, and so is `a` behind it.
        (stored[0], Included(b"a"), Included(b"a1"), REVERSE),
        (stored[0], Unbounded, Included(b"a1"), REVERSE),
        // An extension with `FF` sorts behind the shorter key, not before it.
        (stored[1], Included(b"a\xFF\0"), Included(b"\xFF\xFF\xFF"), REVERSE),
        // Two keys below the range lie between its start and `a\xFF1`.
        (stored[2], Included(b"a\xFF1"), Unbounded, REVERSE),
    ] {
        let tree = in_memory();
        write(&tree, rows.iter().map(|key| (key, Some("v"))));
        for _ in 0..2 {
            guarded(|| keys(&tree, lower, upper, opts)).expect_err("wrong rows");
            tree.flush().unwrap();
        }
    }
}

/// A walk in reverse that starts behind the upper bound, at a key that is a
/// prefix of it, meets a key above the range. (Its last byte puts that key
/// between version 1 of `a` and the position `a‖FF…`.)
#[test]
fn a_key_above_the_range_met_in_reverse_panics() {
    let tree = in_memory();
    write(&tree, [&b"a"[..], b"a\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFE"].map(|key| (key, Some("v"))));
    let upper = Included(&b"a\xFF\xFF\xFF\xFF\xFF\xFF\xFF\x01"[..]);
    for _ in 0..2 {
        let message = guarded(|| keys(&tree, Unbounded, upper, REVERSE)).expect_err("wrong rows");
        assert!(message.contains("is above the range"), "{message}");
        tree.flush().unwrap();
    }
}

/// A key written after the snapshot splits the versions of a shorter one, which
/// a walk in reverse then takes for two keys.
#[test]
fn a_pair_that_makes_a_key_come_twice_panics() {
    let tree = in_memory();
    for value in ["1", "2", "3"] {
        write(&tree, [("a", Some(value))]);
    }
    let txn = tree.begin_txn();
    assert_eq!(txn.snapshot_version(), 3);
    // Sorts between versions 2 and 1 of `a`.
    write(&tree, [(b"a\xFF\xFF\xFF\xFF\xFF\xFF\xFF\xFD", Some("later"))]);
    for _ in 0..2 {
        let values = |opts| {
            let scan = tree.scan_range(&txn, Unbounded, Unbounded, opts).unwrap();
            scan.map(|row| row.unwrap().1).collect::<Vec<_>>()
        };
        assert_eq!(guarded(|| values(FORWARD)).unwrap(), ["3"]);
        guarded(|| values(REVERSE)).expect_err("`a` came twice");
        tree.flush().unwrap();
    }
}

/// A pair split over two sources, one key outside the range, hides nothing.
#[test]
fn a_pair_that_does_the_scan_no_harm_gives_the_right_rows() {
    let tree = in_memory();
    write(&tree, [("a", Some("v"))]);
    tree.flush().unwrap();
    write(&tree, [("a1", Some("v")), ("a2", Some("v"))]);
    let rows = guarded(|| keys(&tree, Included(b"a1"), Excluded(b"a3"), REVERSE));
    assert_eq!(rows.unwrap(), [b"a2", b"a1"]);
}

/// Few bytes, so that many keys prefix one another, with `FF` well represented:
/// versions are stored inverted, so a key that goes on with `FF` bytes sorts
/// behind the versions of the shorter key, or (seven of them, and one more byte)
/// between them.
fn random_key(rng: &mut StdRng) -> Vec<u8> {
    let mut key = Vec::new();
    for _ in 0..rng.random_range(0..4) {
        key.push([0x00, 0x61, 0xFF][rng.random_range(0..3)]);
    }
    if rng.random_bool(0.25) {
        key.extend([0xFF; 7]);
        if rng.random_bool(0.8) {
            key.push(!rng.random_range(0..16));
        }
    }
    key
}

fn random_bound(rng: &mut StdRng, stored: &[Vec<u8>]) -> Bound<Vec<u8>> {
    let key = match rng.random_range(0..10) {
        0..2 => return Unbounded,
        2..6 => stored[rng.random_range(0..stored.len())].clone(),
        _ => random_key(rng),
    };
    if rng.random_bool(0.5) { Included(key) } else { Excluded(key) }
}

/// Puts and deletes of the keys in `stored`, and range deletes if `ranges`,
/// buffered in `txn` and applied to `model`.
fn stage(
    rng: &mut StdRng,
    tree: &LsmTree,
    stored: &[Vec<u8>],
    ranges: bool,
    txn: &mut Transaction,
    model: &mut Model,
) {
    for _ in 0..rng.random_range(1..4) {
        if ranges && rng.random_bool(0.25) {
            let (Included(from) | Excluded(from), Included(to) | Excluded(to)) =
                (random_bound(rng, stored), random_bound(rng, stored))
            else {
                continue;
            };
            tree.delete_range(txn, &from, &to).unwrap();
            model.retain(|key, _| !(from <= *key && *key < to));
            continue;
        }
        let key = &stored[rng.random_range(0..stored.len())];
        if rng.random_bool(0.3) {
            tree.delete(txn, key).unwrap();
            model.remove(key);
        } else {
            let value = rng.random::<u64>().to_be_bytes().to_vec();
            tree.put(txn, key, Bytes::from(value.clone())).unwrap();
            model.insert(key.clone(), value);
        }
    }
}

#[test]
fn random_keyspaces_give_the_right_rows_or_panic() {
    // Seeds are fixed, so a failure reproduces; RANGE_SCAN_SEEDS runs more.
    let seeds = std::env::var("RANGE_SCAN_SEEDS").map_or(4, |s| s.parse().unwrap());
    let (mut right, mut panicked) = (0, 0);
    for seed in 0..seeds * 1_000 {
        let rng = &mut StdRng::seed_from_u64(seed);
        // Two keys show a pair's own effect; more hide one pair behind another.
        let mut stored: Vec<Vec<u8>> = vec![random_key(rng)];
        for _ in 0..rng.random_range(1..7) {
            // Often an extension of another one.
            let mut key = match rng.random_range(0..5) {
                0..2 => stored[rng.random_range(0..stored.len())].clone(),
                _ => Vec::new(),
            };
            key.extend(random_key(rng));
            stored.push(key);
        }
        let prefix_free = stored
            .iter()
            .all(|a| stored.iter().all(|b| a == b || !b.starts_with(a)));
        let flushes = [0.0, 0.2][rng.random_range(0..2)];
        let ranges = seed % 2 == 1;

        let tree = in_memory();
        let mut committed = Model::new();
        let mut readers = Vec::new();
        for _ in 0..rng.random_range(1..16) {
            let mut txn = tree.begin_txn();
            stage(rng, &tree, &stored, ranges, &mut txn, &mut committed);
            tree.commit(&mut txn).unwrap();
            if rng.random_bool(flushes) {
                tree.flush().unwrap();
            }
            if rng.random_bool(0.2) {
                readers.push((tree.begin_txn(), committed.clone()));
            }
        }
        readers.push((tree.begin_txn(), committed));
        if rng.random_bool(0.3) {
            let (txn, sees) = readers.last_mut().unwrap();
            stage(rng, &tree, &stored, ranges, txn, sees);
            txn.end_statement();
        }
        if rng.random_bool(0.5) {
            tree.flush().unwrap();
        }

        for _ in 0..40 {
            let (txn, sees) = &readers[rng.random_range(0..readers.len())];
            let (lower, upper) = (random_bound(rng, &stored), random_bound(rng, &stored));
            let opts = [FORWARD, REVERSE][rng.random_range(0..2)];
            let scan = guarded(|| -> Vec<Row> {
                tree.scan_range(
                    txn,
                    lower.as_ref().map(Vec::as_slice),
                    upper.as_ref().map(Vec::as_slice),
                    opts,
                )
                .unwrap()
                .map(|row| row.map(|(key, value)| (key.to_vec(), value.to_vec())).unwrap())
                .collect()
            });
            let context = format!("seed {seed}, {stored:x?}, {lower:x?}..{upper:x?} {opts:?}");
            match scan {
                Ok(rows) => {
                    assert_eq!(rows, expected(sees, &lower, &upper, opts), "{context}");
                    // Even in the right order, the pair itself is reported.
                    assert!(
                        rows.iter().all(|(a, _)| rows.iter().all(|(b, _)| a == b || !b.starts_with(a))),
                        "a pair went unnoticed: {context}"
                    );
                    right += usize::from(!rows.is_empty());
                }
                Err(message) => {
                    assert!(!prefix_free, "false panic: {message}, {context}");
                    panicked += 1;
                }
            }
        }
    }
    assert!(right > 1_000 && panicked > 1_000, "{right} right, {panicked} panicked");
}
