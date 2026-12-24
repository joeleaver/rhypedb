//! Unit tests for [`Group`]: its members win and lose as they would one after
//! the other, and show outside all at once or not at all.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::*;
use crate::Error;

fn noop_apply(_v: u64, _w: &[(Bytes, Option<Bytes>)], _r: &[(Bytes, Bytes)]) -> Result<()> {
    Ok(())
}

fn key(i: u32) -> Bytes {
    Bytes::from(format!("k{i:02}"))
}

/// One thing a transaction does.
#[derive(Debug, Clone, Copy)]
enum Op {
    Put(u32),
    PutUnchecked(u32),
    Delete(u32),
    Guard(u32),
    Token(u32),
    DeleteRange(u32, u32),
}

const KEYS: u32 = 24;

fn random_ops(rng: &mut StdRng) -> Vec<Op> {
    let mut ops: Vec<Op> = (0..rng.random_range(1..4))
        .map(|_| {
            let k = rng.random_range(0..KEYS);
            match rng.random_range(0..7) {
                0 | 1 => Op::Put(k),
                2 => Op::PutUnchecked(k),
                3 => Op::Delete(k),
                4 => Op::Guard(k),
                5 => Op::Token(k),
                _ => Op::DeleteRange(k, k + rng.random_range(1..5)),
            }
        })
        .collect();
    // Something to commit; far from the rest, so it decides nothing.
    ops.push(Op::Put(1000 + rng.random_range(0..1_000_000)));
    ops
}

fn txn_of(tm: &TransactionManager, ops: &[Op]) -> Transaction {
    let mut txn = tm.begin();
    let value = Bytes::from_static(b"v");
    for &op in ops {
        match op {
            Op::Put(k) => txn.record_put(key(k), value.clone()),
            Op::PutUnchecked(k) => txn.record_put_unchecked(key(k), value.clone()),
            Op::Delete(k) => txn.record_delete(key(k)),
            Op::Guard(k) => txn.record_read_guard(key(k)),
            Op::Token(k) => txn.record_conflict_token(Bytes::from(format!("token{k}"))),
            Op::DeleteRange(from, to) => txn.record_delete_range(key(from), key(to)),
        }
    }
    txn
}

/// Commit `txns` as one group and return the version of each, `None` for one
/// that lost.
fn commit_group(tm: &TransactionManager, txns: &mut [Transaction]) -> Vec<Option<u64>> {
    let mut claims: Vec<Claims> = txns.iter().map(|t| tm.claims(t)).collect();
    let mut group = tm.start_group();
    if txns.iter().any(|t| t.ranges().is_some()) {
        group.start_key_log();
    }
    let visible = tm.current_version();
    let versions = txns
        .iter()
        .zip(&mut claims)
        .map(|(t, c)| group.check(t, c).ok().and_then(|()| group.add(t, c)))
        .collect();
    assert_eq!(tm.current_version(), visible, "nothing shows before the publish");
    group.publish();
    drop(group);
    txns.iter_mut().for_each(|t| tm.abort(t));
    versions
}

/// A group accepts, refuses and numbers exactly the transactions that
/// committing them one by one would, and so do the commits after it.
#[test]
fn a_group_decides_as_commits_one_by_one_do() {
    let mut lost_in_group = 0;
    for seed in 0..3000 {
        let mut rng = StdRng::seed_from_u64(seed);
        let (grouped, single) = (TransactionManager::new(), TransactionManager::new());
        if rng.random_bool(0.8) {
            grouped.start_key_log();
            single.start_key_log();
        }
        // Rounds overlap: some transactions of one begin before the last.
        let mut early: Vec<(Vec<Op>, Transaction, Transaction)> = Vec::new();
        for round in 0..4 {
            let mut now = std::mem::take(&mut early);
            for list in [&mut now, &mut early] {
                for _ in 0..rng.random_range(0..4) {
                    let ops = random_ops(&mut rng);
                    let pair = (txn_of(&grouped, &ops), txn_of(&single, &ops));
                    list.push((ops, pair.0, pair.1));
                }
            }
            let (mut ops, mut group, mut one_by_one) = (Vec::new(), Vec::new(), Vec::new());
            for (o, g, s) in now {
                ops.push(o);
                group.push(g);
                one_by_one.push(s);
            }
            let has_ranges = group.iter().any(|t| t.ranges().is_some());
            if has_ranges {
                // The first range delete is refused if the log starts after a
                // commit it missed; a group starts the log before them all.
                single.start_key_log();
            }
            let before = grouped.current_version();
            let got = commit_group(&grouped, &mut group);
            let want: Vec<Option<u64>> = one_by_one
                .iter_mut()
                .map(|t| {
                    let committed = single.commit(t, noop_apply).ok();
                    single.abort(t);
                    committed
                })
                .collect();
            assert_eq!(got, want, "seed {seed} round {round}: {ops:?}");
            assert_eq!(grouped.current_version(), single.current_version());
            let accepted = got.iter().flatten().count() as u64;
            assert_eq!(grouped.current_version(), before + accepted);
            lost_in_group += got.len() as u64 - accepted;
        }
    }
    assert!(lost_in_group > 1000, "the transactions hardly ever conflict");
}

/// Members begun at different snapshots, and one begun while the group is
/// under way: no trim drops an entry that one of them still needs.
#[test]
fn a_group_keeps_the_log_entries_an_open_transaction_needs() {
    let tm = TransactionManager::new();
    tm.start_key_log();
    let mut old = txn_of(&tm, &[Op::Put(2), Op::DeleteRange(7, 8)]);
    let mut txns = [txn_of(&tm, &[Op::Put(1)]), txn_of(&tm, &[Op::Put(2)])];
    assert_eq!(commit_group(&tm, &mut txns), [Some(1), Some(2)]);
    assert!(matches!(tm.commit(&mut old, noop_apply), Err(Error::WriteConflict)));
    drop(old);

    let txns = [txn_of(&tm, &[Op::Put(3)]), txn_of(&tm, &[Op::Put(4)])];
    let mut claims = txns.each_ref().map(|t| tm.claims(t));
    let mut group = tm.start_group();
    for (txn, claims) in txns.iter().zip(&mut claims) {
        group.check(txn, claims).unwrap();
        group.add(txn, claims).unwrap();
    }
    let mut during = txn_of(&tm, &[Op::DeleteRange(3, 4)]);
    assert_eq!(during.snapshot_version(), 2, "none of the group shows yet");
    group.publish();
    drop(group);
    drop(txns);
    assert!(matches!(tm.commit(&mut during, noop_apply), Err(Error::WriteConflict)));
}

/// A group that is dropped instead of published never happened: nobody loses
/// to it. Its versions are gone all the same.
#[test]
fn an_abandoned_group_only_burns_its_versions() {
    let tm = TransactionManager::new();
    tm.start_key_log();
    let mut after = txn_of(&tm, &[Op::Put(1), Op::DeleteRange(2, 9)]);
    let mut txns = [
        txn_of(&tm, &[Op::Put(1)]),
        txn_of(&tm, &[Op::Put(3)]),
        txn_of(&tm, &[Op::Put(1)]),
    ];
    {
        let mut claims = txns.each_ref().map(|t| tm.claims(t));
        let mut group = tm.start_group();
        let versions: Vec<_> =
            txns.iter().zip(&mut claims).map(|(t, c)| group.add(t, c)).collect();
        assert_eq!(versions, [Some(1), Some(2), None]);
    }
    assert_eq!(tm.current_version(), 0);
    assert_eq!(tm.commit_mu.lock().logged_commits(), 0);
    assert_eq!(tm.commit(&mut after, noop_apply).unwrap(), 3);
    // Its members can be tried again.
    txns.iter_mut().for_each(|t| tm.abort(t));
    assert_eq!(tm.commit(&mut txn_of(&tm, &[Op::Put(1)]), noop_apply).unwrap(), 4);
}
