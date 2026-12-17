use bytes::Bytes;
use rhypedb_storage::crash_inject::{self, Caught, Mode, Site};
use rhypedb_storage::lsm::LsmTree;
use std::panic::AssertUnwindSafe;
use std::path::Path;

use crate::workload::{
    FOOTER_BYTES, KEYSPACE, Rng, Writes, apply_to_shadow, apply_writes, commit_random_txn,
    gen_writes, harness_config, is_flush_site, read_keyspace,
};

// ---------------------------------------------------------------------------
// Oracle
// ---------------------------------------------------------------------------

/// The expected fate of the in-flight transaction after recovery. Unlike a
/// lenient "reverted OR survived" disjunction, each fuzz case asserts the EXACT
/// arm its site + fault deterministically produce — so a recovery bug that picks
/// the WRONG atomic arm (drops a durable txn, or resurrects a discarded one) is
/// caught, not aliased onto an accepted alternative.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Expect {
    /// In-flight txn did NOT survive — recovered keyspace == shadow.
    Reverted,
    /// In-flight txn survived — recovered keyspace == shadow + in-flight writes.
    Survived,
}

/// Cold-reopen the data dir and assert recovery. The recovered keyspace must
/// EXACTLY equal the expected state (`expect` selects reverted vs survived);
/// recovery must be idempotent; and — the broad guard for the torn-WAL-tail
/// cleanup — a commit made AFTER recovery must survive a further reopen.
pub(crate) fn verify_recovered(
    dir: &Path,
    shadow: &[Option<Bytes>],
    in_flight: Option<&Writes>,
    expect: Expect,
    seed: u64,
    site: Site,
) {
    let want = {
        let mut s = shadow.to_vec();
        if let (Expect::Survived, Some(wf)) = (expect, in_flight) {
            apply_to_shadow(&mut s, wf);
        }
        s
    };

    // First cold reopen (the reopen succeeding proves the data-dir lock was
    // released by the simulated crash's teardown).
    let db1 = LsmTree::open(harness_config(dir)).unwrap();
    let rec = read_keyspace(&db1);
    assert_eq!(
        rec, want,
        "recovered state != expected {expect:?} (seed={seed} site={site:?})\n  rec ={rec:?}\n  want={want:?}"
    );
    drop(db1);

    // Second cold reopen: recovery must be idempotent (catches non-idempotent
    // double-replay, e.g. an SST-durable-but-WAL-not-replaced crash).
    let db2 = LsmTree::open(harness_config(dir)).unwrap();
    let rec2 = read_keyspace(&db2);
    assert_eq!(
        rec2, rec,
        "recovery is not idempotent across a second reopen (seed={seed} site={site:?})"
    );

    // Post-recovery durability: a commit made AFTER recovery must survive a
    // further cold reopen. A torn tail left in the WAL would conflate this
    // commit's framing and drop it on reopen — this asserts the tail was cleaned.
    // (`__after__` sorts before the `k####` keyspace, so it never perturbs the
    // enumeration; it also proves the recovered tree is writable + advancing.)
    let sentinel: &[u8] = b"__after__";
    {
        let mut t = db2.begin_txn();
        db2.put(&mut t, sentinel, Bytes::from_static(b"durable"))
            .unwrap();
        db2.commit(&mut t).unwrap();
    }
    assert_eq!(
        db2.get_at(&db2.read_snapshot(), sentinel)
            .unwrap()
            .as_deref(),
        Some(&b"durable"[..])
    );
    drop(db2);

    let db3 = LsmTree::open(harness_config(dir)).unwrap();
    assert_eq!(
        db3.get_at(&db3.read_snapshot(), sentinel)
            .unwrap()
            .as_deref(),
        Some(&b"durable"[..]),
        "post-recovery commit lost on reopen — torn WAL tail not cleaned (seed={seed} site={site:?})"
    );
    assert_eq!(
        read_keyspace(&db3),
        want,
        "keyspace changed after a post-recovery commit+reopen (seed={seed} site={site:?})"
    );
}

/// One fuzz case: build a deterministic preamble of durable commits + flushes,
/// inject a crash at `site` during the next commit (WAL site) or flush (flush
/// site), tear down, and verify recovery against the EXACT expected outcome.
///
/// `torn` (WAL sites only) additionally lops the footer off the in-flight
/// batch's un-fsync'd tail, modelling power loss — so framed replay must discard
/// the torn batch. This is the only path that exercises the torn-batch-discard
/// branch (small batches are otherwise strictly all-or-nothing on disk).
pub(crate) fn run_case(seed: u64, site: Site, torn: bool) {
    let dir = tempfile::tempdir().unwrap();
    let mut shadow: Vec<Option<Bytes>> = vec![None; KEYSPACE as usize];
    let mut rng = Rng::new(seed);

    let db = LsmTree::open(harness_config(dir.path())).unwrap();

    // Preamble: deterministic durable history. Explicit flushes (~20%) move data
    // into SSTs and replace the WAL, so recovery exercises SST+WAL reconciliation
    // — not just a flat WAL replay.
    let n_ops = 3 + rng.below(28);
    for _ in 0..n_ops {
        if rng.below(10) < 2 {
            db.flush().unwrap();
        } else {
            commit_random_txn(&db, &mut rng, &mut shadow);
        }
    }

    let wal_path = dir.path().join("wal.log");

    if is_flush_site(site) {
        assert!(!torn, "the torn axis is WAL-only");
        // Dirty the memtable so flush_locked gets past its is_empty short-circuit
        // and reaches the armed site.
        commit_random_txn(&db, &mut rng, &mut shadow);
        crash_inject::arm(site, 1, Mode::Crash);
        let outcome = crash_inject::catch_crash(AssertUnwindSafe(|| {
            let _ = db.flush();
            unreachable!("flush must have crashed at the armed site");
        }));
        assert_eq!(
            outcome,
            Caught::Crashed(site),
            "expected a crash at {site:?} (seed={seed})"
        );
        crash_inject::disarm();
        db.discard_for_crash_recovery();
        drop(db);
        // A flush never loses, duplicates, or resurrects committed data.
        verify_recovered(dir.path(), &shadow, None, Expect::Reverted, seed, site);
    } else {
        let writes = gen_writes(&mut rng);
        let len_before = std::fs::metadata(&wal_path).unwrap().len();
        crash_inject::arm(site, 1, Mode::Crash);
        let outcome = crash_inject::catch_crash(AssertUnwindSafe(|| {
            apply_writes(&db, &writes);
            unreachable!("commit must have crashed at the armed site");
        }));
        assert_eq!(
            outcome,
            Caught::Crashed(site),
            "expected a crash at {site:?} (seed={seed})"
        );
        crash_inject::disarm();
        // Faithful teardown, then drop (releases the lock + fds).
        db.discard_for_crash_recovery();
        drop(db);

        let expect = if torn {
            // Power loss on the un-fsync'd tail: the in-flight batch (incl. footer)
            // reached the page cache at WalAfterFlushBeforeFsync; tearing the footer
            // off un-terminates it so framed replay discards the whole batch.
            let len_after = std::fs::metadata(&wal_path).unwrap().len();
            assert!(
                len_after >= len_before + FOOTER_BYTES,
                "in-flight batch too small to tear a footer (seed={seed})"
            );
            let f = std::fs::OpenOptions::new()
                .write(true)
                .open(&wal_path)
                .unwrap();
            f.set_len(len_after - FOOTER_BYTES).unwrap();
            drop(f);
            Expect::Reverted
        } else {
            match site {
                // Nothing of the batch was written.
                Site::WalBeforeWrite => Expect::Reverted,
                // Batch reached the page cache (and fsync, for the latter) before
                // the in-process kill -> survives a SIGKILL-equivalent crash.
                Site::WalAfterFlushBeforeFsync | Site::WalAfterFsync => Expect::Survived,
                _ => unreachable!("non-WAL site in the WAL branch"),
            }
        };
        verify_recovered(dir.path(), &shadow, Some(&writes), expect, seed, site);
    }
}
