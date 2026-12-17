//! The tombstone structures against brute force.

use std::collections::BTreeSet;
use std::sync::Arc;

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::*;

/// Short keys over a tiny alphabet with both extremes, so that bounds collide,
/// touch and prefix one another.
fn random_key(rng: &mut StdRng) -> Bytes {
    let len = rng.random_range(0..4);
    (0..len).map(|_| [0x00, b'a', b'b', 0xFF][rng.random_range(0..4)]).collect::<Vec<u8>>().into()
}

fn all_keys() -> Vec<Bytes> {
    let mut keys = vec![Bytes::new()];
    let mut from = 0;
    for _ in 0..4 {
        let to = keys.len();
        for i in from..to {
            for c in [0x00, b'a', b'b', 0xFF] {
                let mut k = keys[i].to_vec();
                k.push(c);
                keys.push(k.into());
            }
        }
        from = to;
    }
    keys
}

fn random_tombstones(rng: &mut StdRng, n: usize) -> Vec<RangeTombstone> {
    let mut out = Vec::new();
    while out.len() < n {
        let (a, b) = (random_key(rng), random_key(rng));
        if a < b {
            out.push(RangeTombstone { from: a, to: b, version: rng.random_range(1..20) });
        }
    }
    out
}

fn newest(tombstones: &[RangeTombstone], key: &[u8], snapshot: u64) -> Option<u64> {
    let holds = |t: &&RangeTombstone| {
        t.from.as_ref() <= key && key < t.to.as_ref() && t.version <= snapshot
    };
    tombstones.iter().filter(holds).map(|t| t.version).max()
}

#[test]
fn a_cover_finds_the_newest_visible_tombstone_of_every_key() {
    let keys = all_keys();
    for seed in 0..150 {
        let mut rng = StdRng::seed_from_u64(seed);
        let n = rng.random_range(1..14);
        let tombstones = random_tombstones(&mut rng, n);
        let sets = tombstones.chunks(5).map(|c| Arc::new(TombstoneSet::new(c.to_vec())));
        let sets: Vec<_> = sets.collect();
        for snapshot in [0, 1, 7, 13, 19, u64::MAX] {
            let cover = ReadCover::new(snapshot, sets.iter().cloned());
            let mut cursor = ReadAt::new(snapshot, cover.as_ref()).cursor();
            for (i, key) in keys.iter().enumerate() {
                let want = newest(&tombstones, key, snapshot);
                assert_eq!(cursor.newest(key).map(|t| t.version), want, "{key:?} in order");
                // A jump, then back: the remembered interval must not leak.
                let other = &keys[(i * 7919) % keys.len()];
                let want = newest(&tombstones, other, snapshot);
                assert_eq!(cursor.newest(other).map(|t| t.version), want, "{other:?} jumping");
                let v = rng.random_range(0..21);
                assert_eq!(cursor.hiding(other, v).is_some(), want.is_some_and(|r| v < r));
            }
        }
    }
}

#[test]
fn a_prefix_is_hidden_only_when_every_key_under_it_is() {
    let keys = all_keys();
    let mut hidden = 0;
    for seed in 0..300 {
        let mut rng = StdRng::seed_from_u64(seed);
        let tombstones = random_tombstones(&mut rng, 4);
        let cover = ReadCover::new(19, [Arc::new(TombstoneSet::new(tombstones.clone()))]);
        for prefix in &keys {
            let max_entry = rng.random_range(0..19);
            if cover.as_ref().unwrap().cursor().hides_prefix(prefix, max_entry) {
                hidden += 1;
                assert!(!prefix.iter().all(|&b| b == 0xFF), "nothing encloses {prefix:?}");
                for key in keys.iter().filter(|k| k.starts_with(prefix)) {
                    assert!(newest(&tombstones, key, 19).is_some_and(|r| max_entry < r));
                }
                // Far beyond the keys enumerated, too.
                let mut high = prefix.to_vec();
                high.extend([0xFF; 12]);
                assert!(newest(&tombstones, &high, 19).is_some_and(|r| max_entry < r));
            }
        }
    }
    assert!(hidden > 1000, "the case must occur ({hidden})");
}

#[test]
fn prefix_end_is_the_first_key_past_the_prefix() {
    assert_eq!(prefix_end(b""), None);
    assert_eq!(prefix_end(&[0xFF, 0xFF]), None);
    assert_eq!(prefix_end(b"a"), Some(b"b".to_vec()));
    assert_eq!(prefix_end(&[b'a', 0xFF, 0xFF]), Some(b"b".to_vec()));
}

#[test]
fn a_log_shows_every_tombstone_in_few_sets() {
    let mut rng = StdRng::seed_from_u64(1);
    let tombstones = random_tombstones(&mut rng, 1000);
    let log = TombstoneLog::default();
    assert!(log.is_empty() && log.sets().is_empty());
    for (i, t) in tombstones.iter().enumerate() {
        log.append(vec![t.clone()]);
        assert!(log.sets().len() <= 12, "{} sets after {i}", log.sets().len());
    }
    assert!(!log.is_empty());
    let sorted = |mut v: Vec<RangeTombstone>| {
        v.sort_by(|a, b| (a.version, &a.from, &a.to).cmp(&(b.version, &b.from, &b.to)));
        v
    };
    assert_eq!(sorted(log.tombstones()), sorted(tombstones));
}

#[test]
fn a_union_holds_exactly_the_keys_of_its_ranges() {
    let keys = all_keys();
    for seed in 0..200 {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut build = |n: usize| {
            let mut union = RangeUnion::default();
            let mut held = BTreeSet::new();
            let mut ranges = Vec::new();
            for _ in 0..n {
                let (a, b) = (random_key(&mut rng), random_key(&mut rng));
                held.extend(keys.iter().filter(|k| a <= **k && **k < b).cloned());
                union.insert(a.clone(), b.clone());
                if a < b {
                    ranges.push((a, b));
                }
            }
            (union, held, ranges)
        };
        let (x, x_keys, x_ranges) = build(6);
        let (y, _, y_ranges) = build(3);
        for key in &keys {
            assert_eq!(x.contains(key), x_keys.contains(key), "{key:?}");
        }
        for prefix in keys.iter().filter(|k| k.len() < 3) {
            if x.contains_prefix(prefix) {
                assert!(keys.iter().filter(|k| k.starts_with(prefix)).all(|k| x.contains(k)));
                let mut high = prefix.to_vec();
                high.extend([0xFF; 12]);
                assert!(x.contains(&high));
            }
        }
        let overlap = x_ranges.iter().any(|(a, b)| y_ranges.iter().any(|(c, d)| a < d && c < b));
        assert_eq!((x.overlaps(&y), y.overlaps(&x)), (overlap, overlap));
        // Disjoint, not touching, ascending.
        let parts: Vec<_> = x.iter().collect();
        assert!(parts.windows(2).all(|w| w[0].1 < w[1].0));
    }
}

/// What a merge promises: a reader at or above the horizon sees the same entries
/// with the output's tombstones as with the inputs', given that the entries the
/// plan drops are gone; and older sources stay hidden unless told they can't
/// matter.
#[test]
fn a_merge_plan_changes_nothing_a_reader_can_see() {
    let keys = all_keys();
    for seed in 0..60 {
        let mut rng = StdRng::seed_from_u64(seed);
        let tombstones = random_tombstones(&mut rng, 8);
        let inputs: Vec<_> =
            tombstones.chunks(3).map(|c| Arc::new(TombstoneSet::new(c.to_vec()))).collect();
        let horizon = [0, 5, 10, 25, u64::MAX][rng.random_range(0..5)];
        let drop_through = [0, 4, 12, u64::MAX][rng.random_range(0..4)];
        let plan = MergedRanges::plan(inputs, horizon, drop_through);
        let mut dropped = plan.dropped();
        for key in &keys {
            for v in 0..20 {
                let is_dropped =
                    dropped.as_mut().is_some_and(|d| d.hiding(key, v).is_some());
                assert_eq!(is_dropped, newest(&tombstones, key, horizon).is_some_and(|r| v < r));
                for snapshot in horizon.min(20)..21 {
                    let before = newest(&tombstones, key, snapshot).is_some_and(|r| v < r);
                    let after = newest(&plan.kept, key, snapshot).is_some_and(|r| v < r);
                    assert!(before || !after, "a tombstone was invented");
                    // An entry of the merge: hidden before means dropped or
                    // still hidden.
                    assert_eq!(before, is_dropped || after, "{key:?}@{v} at {snapshot}");
                    // An entry outside it, which `drop_through` speaks for.
                    if v >= drop_through || drop_through == 0 {
                        assert_eq!(before, after, "outside: {key:?}@{v} at {snapshot}");
                    }
                }
            }
        }
        // The settled part is disjoint pieces, so it can't grow merge by merge.
        let mut settled: Vec<_> = plan.kept.iter().filter(|t| t.version <= horizon).collect();
        settled.sort_by(|a, b| a.from.cmp(&b.from));
        assert!(settled.windows(2).all(|w| w[0].to <= w[1].from));
    }
}
