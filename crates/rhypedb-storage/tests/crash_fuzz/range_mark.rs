//! The first range delete of a store. Before it reaches the WAL, an SST that
//! releases without range deletes refuse must be published, or such a release
//! would open the store and cut the WAL off at the record it doesn't know.

use bytes::Bytes;
use rhypedb_storage::crash_inject::{self, Caught, Mode, Site};
use rhypedb_storage::lsm::LsmTree;
use std::panic::AssertUnwindSafe;
use std::path::Path;

use crate::oracle::{Expect, verify_recovered};
use crate::workload::{
    KEYSPACE, Rng, Writes, apply_to_shadow, apply_writes, commit_random_txn, gen_range,
    harness_config, read_keyspace,
};

/// The WAL's type byte for a range delete, after a record's checksum and version.
const RANGE_DELETE: u8 = 4;

/// Whether the WAL holds a range delete. Walks the records as an older release
/// would: `[crc 4][version 8][type 1][key len 4][value len 4][key][value]`.
fn wal_holds_a_range_delete(dir: &Path) -> bool {
    let wal = std::fs::read(dir.join("wal.log")).unwrap();
    let len = |at: usize| u32::from_be_bytes(wal[at..at + 4].try_into().unwrap()) as usize;
    let mut at = 8;
    while at + 21 <= wal.len() {
        if wal[at + 12] == RANGE_DELETE {
            return true;
        }
        at += 21 + len(at + 13) + len(at + 17);
    }
    false
}

/// Whether an SST has a version (the 4 bytes after its magic) above 8, the
/// highest that releases without range deletes know.
fn refuses_older_releases(dir: &Path) -> bool {
    let files = std::fs::read_dir(dir.join("sst")).unwrap().map(|e| e.unwrap().path());
    files.filter(|p| p.extension().is_some_and(|x| x == "sst")).any(|p| {
        let head = std::fs::read(&p).unwrap();
        u32::from_be_bytes(head[4..8].try_into().unwrap()) > 8
    })
}

#[test]
fn fuzz_first_range_delete_recovers_and_is_never_unmarked_in_the_wal() {
    const SITES: [(Site, Expect, bool); 5] = [
        (Site::RangeMarkAfterSstFinish, Expect::Reverted, false),
        (Site::RangeMarkAfterPublish, Expect::Reverted, true),
        (Site::WalAfterWriteBeforeFlush, Expect::Reverted, true),
        (Site::WalAfterFlushBeforeFsync, Expect::Survived, true),
        (Site::WalAfterFsync, Expect::Survived, true),
    ];
    for seed in 0..16u64 {
        for (site, expect, marked) in SITES {
            let dir = tempfile::tempdir().unwrap();
            let mut shadow: Vec<Option<Bytes>> = vec![None; KEYSPACE as usize];
            let mut rng = Rng::without_ranges(seed);
            let db = LsmTree::open(harness_config(dir.path())).unwrap();
            for _ in 0..3 + rng.below(28) {
                if rng.below(10) < 2 {
                    db.flush().unwrap();
                } else {
                    commit_random_txn(&db, &mut rng, &mut shadow);
                }
            }
            assert!(!refuses_older_releases(dir.path()));

            let writes: Writes = vec![gen_range(&mut rng)];
            crash_inject::arm(site, 1, Mode::Crash);
            let outcome = crash_inject::catch_crash(AssertUnwindSafe(|| {
                apply_writes(&db, &writes);
                unreachable!("the commit must have crashed at the armed site");
            }));
            assert_eq!(outcome, Caught::Crashed(site), "seed={seed}");
            crash_inject::disarm();
            db.discard_for_crash_recovery();
            drop(db);

            assert_eq!(wal_holds_a_range_delete(dir.path()), expect == Expect::Survived);
            let ctx = format!("seed={seed} site={site:?}");
            if marked {
                assert!(refuses_older_releases(dir.path()), "{ctx}");
            }
            verify_recovered(dir.path(), &shadow, Some(&writes), expect, seed, site);
            // A mark that was never published is gone, and the store as before.
            assert_eq!(refuses_older_releases(dir.path()), marked, "{ctx}");

            // And it can delete ranges like any other.
            let db = LsmTree::open(harness_config(dir.path())).unwrap();
            apply_writes(&db, &writes);
            apply_to_shadow(&mut shadow, &writes);
            assert!(refuses_older_releases(dir.path()), "{ctx}");
            assert_eq!(read_keyspace(&db), shadow, "{ctx}");
            db.flush().unwrap();
            db.compact().unwrap();
            assert!(refuses_older_releases(dir.path()), "{ctx}");
            assert_eq!(read_keyspace(&db), shadow, "{ctx}");
        }
    }
}
