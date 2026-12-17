//! First committer wins, for ranges against keys and against ranges.

use super::*;

/// Run `first` and `second` in two transactions that began together, and commit
/// them in that order. Whether the second failed with `WriteConflict`.
fn second_conflicts(
    first: impl Fn(&LsmTree, &mut Transaction),
    second: impl Fn(&LsmTree, &mut Transaction),
) -> bool {
    let dir = tempfile::tempdir().unwrap();
    let tree = open(dir.path());
    put_kv(&tree, b"k2", b"old");
    let (mut a, mut b) = (tree.begin_txn(), tree.begin_txn());
    first(&tree, &mut a);
    second(&tree, &mut b);
    // The second also writes elsewhere, which must not be applied if it fails.
    put(&tree, &mut b, b"~elsewhere", b"x");
    tree.commit(&mut a).unwrap();
    let before = tree.read_snapshot();
    match tree.commit(&mut b) {
        Ok(_) => false,
        Err(Error::WriteConflict) => {
            assert_eq!(tree.read_snapshot().version(), before.version());
            assert_eq!(tree.get_at(&before, b"~elsewhere").unwrap(), None);
            true
        }
        Err(e) => panic!("{e}"),
    }
}

fn range<'a>(from: &'a str, to: &'a str) -> impl Fn(&LsmTree, &mut Transaction) + 'a {
    move |tree, txn| tree.delete_range(txn, from.as_bytes(), to.as_bytes()).unwrap()
}

#[test]
fn a_range_delete_fails_if_a_key_in_it_was_written_meanwhile() {
    let k_to_l = range("k", "l");
    // An update, a delete, and an insert of a key it could not see.
    assert!(second_conflicts(|t, txn| put(t, txn, b"k2", b"new"), &k_to_l));
    assert!(second_conflicts(|t, txn| t.delete(txn, b"k2").unwrap(), &k_to_l));
    assert!(second_conflicts(|t, txn| put(t, txn, b"k", b"new"), &k_to_l));
    assert!(second_conflicts(
        |t, txn| t.put_unchecked(txn, b"k5", Bytes::from("new")).unwrap(),
        &k_to_l
    ));
    // The end is not in it, and neither is a key written and range-deleted.
    assert!(!second_conflicts(|t, txn| put(t, txn, b"l", b"new"), &k_to_l));
    assert!(!second_conflicts(|t, txn| put(t, txn, b"j\xFF", b"new"), &k_to_l));
}

#[test]
fn a_range_delete_fails_if_an_overlapping_range_was_deleted_meanwhile() {
    for (from, to) in [("k", "l"), ("a", "k1"), ("k5", "z"), ("a", "z"), ("k1", "k2")] {
        assert!(second_conflicts(range(from, to), range("k", "l")), "{from}..{to}");
    }
    for (from, to) in [("a", "k"), ("l", "z")] {
        assert!(!second_conflicts(range(from, to), range("k", "l")), "{from}..{to}");
    }
}

#[test]
fn a_write_or_a_guard_in_a_range_deleted_meanwhile_fails() {
    let k_to_l = range("k", "l");
    assert!(second_conflicts(&k_to_l, |t, txn| put(t, txn, b"k2", b"new")));
    assert!(second_conflicts(&k_to_l, |t, txn| put(t, txn, b"k9", b"insert")));
    assert!(second_conflicts(&k_to_l, |t, txn| t.delete(txn, b"k").unwrap()));
    assert!(second_conflicts(&k_to_l, |_, txn| txn.record_read_guard(Bytes::from("k2"))));
    assert!(!second_conflicts(&k_to_l, |t, txn| put(t, txn, b"l", b"new")));
    assert!(!second_conflicts(&k_to_l, |_, txn| txn.record_read_guard(Bytes::from("l"))));
}

#[test]
fn an_unchecked_put_commits_into_a_deleted_range_and_survives() {
    let dir = tempfile::tempdir().unwrap();
    let tree = open(dir.path());
    let (mut a, mut b) = (tree.begin_txn(), tree.begin_txn());
    tree.delete_range(&mut a, b"k", b"l").unwrap();
    tree.put_unchecked(&mut b, b"k2", Bytes::from("owed")).unwrap();
    tree.commit(&mut a).unwrap();
    tree.commit(&mut b).unwrap();
    at_every_stage(dir.path(), tree, |tree, stage| {
        assert_eq!(rows(tree, b""), pairs(&[("k2", "owed")]), "{stage}");
    });
}

#[test]
fn conflict_tokens_are_no_stored_keys() {
    let token = |_: &LsmTree, txn: &mut Transaction| txn.record_conflict_token(Bytes::from("k5"));
    assert!(!second_conflicts(range("k", "l"), token));
    let token = |t: &LsmTree, txn: &mut Transaction| {
        txn.record_conflict_token(Bytes::from("k5"));
        put(t, txn, b"other", b"x");
    };
    assert!(!second_conflicts(token, range("k", "l")));
}

/// A transaction that began before the key log cannot be proven free of
/// conflicts. It is refused, and its retry is not.
#[test]
fn the_first_range_delete_of_a_process_never_misses_an_earlier_commit() {
    let dir = tempfile::tempdir().unwrap();
    let tree = open(dir.path());
    let mut txn = tree.begin_txn();
    put_kv(&tree, b"k2", b"unseen"); // Not logged: no range delete yet.
    tree.delete_range(&mut txn, b"k", b"l").unwrap();
    assert!(matches!(tree.commit(&mut txn), Err(Error::WriteConflict)));
    assert!(!tree.range_deletes_marked(), "a failed range delete marked the store");

    let mut retry = tree.begin_txn();
    tree.delete_range(&mut retry, b"k", b"l").unwrap();
    tree.commit(&mut retry).unwrap();
    assert!(rows(&tree, b"").is_empty());

    // Recorded on the transaction itself, past `LsmCore::delete_range`.
    let dir = tempfile::tempdir().unwrap();
    let tree = open(dir.path());
    let mut txn = tree.begin_txn();
    txn.record_delete_range(Bytes::from("k"), Bytes::from("l"));
    put_kv(&tree, b"k2", b"unseen");
    assert!(matches!(tree.commit(&mut txn), Err(Error::WriteConflict)));
    let mut retry = tree.begin_txn();
    retry.record_delete_range(Bytes::from("k"), Bytes::from("l"));
    tree.commit(&mut retry).unwrap();
    assert!(rows(&tree, b"").is_empty());
}

/// Threads of writers and range deletes, while the tree flushes and compacts
/// under them. Afterwards: no two commits that conflict overlap in time, and the
/// rows are what the commits produce in version order.
#[test]
fn concurrent_range_deletes_and_writes_serialize() {
    use std::collections::BTreeMap;
    struct Done {
        snapshot: u64,
        version: u64,
        puts: Vec<u64>,
        range: Option<(u64, u64)>,
    }
    let key = |id: u64| [&b"k:"[..], &id.to_be_bytes()].concat();
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(LsmConfig {
        memtable_flush_size: 16 << 10,
        compact_trigger_ssts: 3,
        background_compaction: true,
        sync_on_commit: false,
        ..test_config(dir.path())
    })
    .unwrap();

    let work = |seed: u64| {
        use rand::{Rng, SeedableRng};
        let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
        let mut done = Vec::new();
        for _ in 0..600 {
            let mut txn = tree.begin_txn();
            let snapshot = txn.snapshot_version();
            let range = rng.random_bool(0.2).then(|| {
                let from = rng.random_range(0..200);
                (from, from + rng.random_range(1..20))
            });
            if let Some((from, to)) = range {
                tree.delete_range(&mut txn, &key(from), &key(to)).unwrap();
            }
            let puts: Vec<u64> =
                (0..rng.random_range(0..4)).map(|_| rng.random_range(0..200)).collect();
            for &id in &puts {
                put(&tree, &mut txn, &key(id), &snapshot.to_be_bytes());
            }
            if rng.random_bool(0.3) {
                std::thread::yield_now();
            }
            match tree.commit(&mut txn) {
                Ok(_) if puts.is_empty() && range.is_none() => {}
                Ok(version) => done.push(Done { snapshot, version, puts, range }),
                Err(Error::WriteConflict) => {}
                Err(e) => panic!("{e}"),
            }
        }
        done
    };
    let mut done: Vec<Done> = std::thread::scope(|s| {
        let threads: Vec<_> = (0..4).map(|seed| s.spawn(move || work(seed))).collect();
        threads.into_iter().flat_map(|t| t.join().unwrap()).collect()
    });
    done.sort_by_key(|d| d.version);

    let holds = |range: Option<(u64, u64)>, id: &u64| range.is_some_and(|r| (r.0..r.1).contains(id));
    let mut overlaps = 0;
    for (i, b) in done.iter().enumerate() {
        for a in done[..i].iter().rev().take_while(|a| a.version > b.snapshot) {
            overlaps += 1;
            let meet = match (a.range, b.range) {
                (Some(x), Some(y)) => x.0 < y.1 && y.0 < x.1,
                _ => false,
            };
            let clash = meet
                || a.puts.iter().any(|id| b.puts.contains(id) || holds(b.range, id))
                || b.puts.iter().any(|id| holds(a.range, id));
            assert!(!clash, "versions {} and {} both committed", a.version, b.version);
        }
    }
    assert!(overlaps > 20 && done.iter().filter(|d| d.range.is_some()).count() > 50);

    let mut want = BTreeMap::new();
    for d in &done {
        want.retain(|id, _| !holds(d.range, id));
        want.extend(d.puts.iter().map(|&id| (id, d.snapshot)));
    }
    let want: Vec<(Bytes, Bytes)> = want
        .into_iter()
        .map(|(id, v)| (key(id).into(), Bytes::copy_from_slice(&v.to_be_bytes())))
        .collect();
    let all = |tree: &LsmTree| tree.scan_prefix_at(&tree.read_snapshot(), b"k:").unwrap();
    tree.wait_for_compaction();
    assert_eq!(all(&tree), want);
    tree.compact().unwrap();
    assert_eq!(all(&tree), want);
    drop(tree);
    assert_eq!(all(&open(dir.path())), want);
}
