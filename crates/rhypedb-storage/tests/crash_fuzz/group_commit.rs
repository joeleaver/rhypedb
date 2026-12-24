//! A crash while several commits share one WAL write and fsync. Whatever the
//! moment, what a reopen finds is the commits before the group and the first
//! few of its members, in commit order and each of them whole.

use std::panic::AssertUnwindSafe;
use std::path::Path;
use std::sync::Arc;

use bytes::Bytes;
use rhypedb_storage::crash_inject::{self, Caught, Mode, Site};
use rhypedb_storage::Error;
use rhypedb_storage::lsm::LsmTree;
use rhypedb_storage::mvcc::Transaction;

use crate::oracle::{Expect, verify_recovered};
use crate::workload::{
    KEYSPACE, Rng, Write, Writes, apply_to_shadow, begin_writes, commit_random_txn, gen_writes,
    harness_config, key, read_keyspace,
};

type Shadow = Vec<Option<Bytes>>;

/// A store with some history, and transactions about to commit together.
struct Case {
    db: Arc<LsmTree>,
    shadow: Shadow,
    txns: Vec<Transaction>,
    writes: Vec<Writes>,
}

/// The same for the same seed, whatever the directory.
fn prepare(dir: &Path, seed: u64, members: usize) -> Case {
    let mut rng = Rng::new(seed);
    let mut shadow = vec![None; KEYSPACE as usize];
    let db = LsmTree::open(harness_config(dir)).unwrap();
    for _ in 0..rng.below(8) {
        if rng.below(10) < 2 {
            db.flush().unwrap();
        } else {
            commit_random_txn(&db, &mut rng, &mut shadow);
        }
    }
    let writes: Vec<Writes> = (0..members).map(|_| gen_writes(&mut rng)).collect();
    let txns = writes.iter().map(|writes| {
        let mut txn = begin_writes(&db, writes);
        // Some also rely on what they only read, as constraints do.
        match rng.below(4) {
            0 => txn.record_read_guard(Bytes::from(key(rng.below(KEYSPACE)))),
            1 => txn.record_conflict_token(Bytes::from(vec![rng.below(3) as u8])),
            _ => {}
        }
        txn
    });
    let txns = txns.collect();
    Case { db, shadow, txns, writes }
}

/// What committing the members one by one, each with its own fsync, comes to.
struct OneByOne {
    /// The WAL before the first, and after each member that committed.
    ends: Vec<usize>,
    /// The keyspace at each of those moments.
    states: Vec<Shadow>,
    wal: Vec<u8>,
    lost: usize,
    /// Whether any member deletes a range.
    ranges: bool,
}

fn one_by_one(seed: u64, members: usize) -> OneByOne {
    let dir = tempfile::tempdir().unwrap();
    let Case { db, mut shadow, mut txns, writes } = prepare(dir.path(), seed, members);
    let wal = || std::fs::read(dir.path().join("wal.log")).unwrap();
    let (mut ends, mut states, mut lost) = (vec![wal().len()], vec![shadow.clone()], 0);
    for (txn, writes) in txns.iter_mut().zip(&writes) {
        match db.commit(txn) {
            Ok(_) => {
                apply_to_shadow(&mut shadow, writes);
                ends.push(wal().len());
                states.push(shadow.clone());
            }
            Err(Error::WriteConflict) => lost += 1,
            Err(e) => panic!("{e}"),
        }
    }
    let ranges = writes.iter().flatten().any(|w| matches!(w, Write::DeleteRange(..)));
    OneByOne { ends, states, wal: wal(), lost, ranges }
}

impl OneByOne {
    /// The keyspace that a WAL cut off at `len` holds.
    fn state_at(&self, len: usize) -> &Shadow {
        let whole = self.ends.iter().rposition(|end| *end <= len).unwrap();
        &self.states[whole]
    }
}

/// Every site a group passes, for groups of one, two and five.
#[test]
fn a_group_survives_a_crash_as_its_first_members() {
    let mut lost = 0;
    for seed in 0..12u64 {
        for members in [1, 2, 5] {
            let want = one_by_one(seed, members);
            lost += want.lost;
            let committing = want.states.len() - 1;
            let sites = [
                Site::WalBeforeWrite,
                Site::WalMidWrite,
                Site::WalAfterFlushBeforeFsync,
                Site::WalAfterFsync,
                Site::GroupAfterPublish,
            ];
            let sites = sites.map(|site| (site, 1)).into_iter();
            // Part of the group in memory: hit once per member.
            for (site, hits) in sites.chain((1..=committing).map(|n| (Site::GroupMidApply, n))) {
                crash_at(seed, members, &want, site, hits as u64);
            }
        }
    }
    assert!(lost > 5, "some members must have lost to others: {lost}");
}

fn crash_at(seed: u64, members: usize, want: &OneByOne, site: Site, hits: u64) {
    let ctx = format!("seed={seed} members={members} site={site:?} hit={hits}");
    let dir = tempfile::tempdir().unwrap();
    let Case { db, shadow, mut txns, .. } = prepare(dir.path(), seed, members);
    crash_inject::arm(site, hits, Mode::Crash);
    let outcome = crash_inject::catch_crash(AssertUnwindSafe(|| {
        db.commit_together(&mut txns);
    }));
    crash_inject::disarm();
    assert_eq!(outcome, Caught::Crashed(site), "{ctx}");

    // Had it been a panic and not a crash: readers see all of the group or
    // nothing, and once part of it may be somewhere, no write goes on top.
    let published = site == Site::GroupAfterPublish;
    let visible = if published { want.states.last().unwrap() } else { &shadow };
    assert_eq!(read_keyspace(&db), *visible, "{ctx}");
    let mut another = begin_writes(&db, &gen_writes(&mut Rng::without_ranges(seed)));
    if !published {
        assert!(db.commit(&mut another).is_err() && db.flush().is_err(), "{ctx}");
    }

    drop((another, txns));
    db.discard_for_crash_recovery();
    drop(db);
    let wal = std::fs::read(dir.path().join("wal.log")).unwrap();
    // The bytes are those of the same commits one by one: the format is the same.
    let (start, end) = (want.ends[0], want.wal.len());
    let written = match site {
        Site::WalBeforeWrite => start,
        Site::WalMidWrite => start + (end - start) / 2,
        _ => end,
    };
    assert!(wal[..] == want.wal[..written], "{ctx}");
    verify_recovered(dir.path(), want.state_at(written), None, Expect::Reverted, seed, site);
}

/// Power fails before the fsync, and the file ends anywhere in the group.
#[test]
fn a_group_torn_at_any_byte_recovers_to_its_first_members() {
    // (A seed whose five members all commit, with ranges among them.)
    let (seed, want) = (0..)
        .map(|seed| (seed, one_by_one(seed, 5)))
        .find(|(_, want)| want.states.len() == 6 && want.ranges)
        .unwrap();
    let dir = tempfile::tempdir().unwrap();
    let Case { db, mut txns, .. } = prepare(dir.path(), seed, 5);
    crash_inject::arm(Site::WalAfterFlushBeforeFsync, 1, Mode::Crash);
    let outcome = crash_inject::catch_crash(AssertUnwindSafe(|| {
        db.commit_together(&mut txns);
    }));
    crash_inject::disarm();
    assert_eq!(outcome, Caught::Crashed(Site::WalAfterFlushBeforeFsync));
    drop(txns);
    db.discard_for_crash_recovery();
    drop(db);

    for len in want.ends[0]..=want.wal.len() {
        let torn = tempfile::tempdir().unwrap();
        std::fs::create_dir(torn.path().join("sst")).unwrap();
        for sub in ["", "sst"] {
            for entry in std::fs::read_dir(dir.path().join(sub)).unwrap() {
                let entry = entry.unwrap();
                if entry.file_type().unwrap().is_file() {
                    std::fs::copy(entry.path(), torn.path().join(sub).join(entry.file_name()))
                        .unwrap();
                }
            }
        }
        let wal = std::fs::OpenOptions::new()
            .write(true)
            .open(torn.path().join("wal.log"))
            .unwrap();
        wal.set_len(len as u64).unwrap();
        drop(wal);
        let recovered = LsmTree::open(harness_config(torn.path())).unwrap();
        assert_eq!(read_keyspace(&recovered), *want.state_at(len), "cut at {len}");
    }
}
