use bytes::Bytes;
use rhypedb_storage::crash_inject::{self, Caught, Mode, Site};
use rhypedb_storage::lsm::LsmTree;
use std::panic::AssertUnwindSafe;

use crate::oracle::run_case;
use crate::workload::{
    FOOTER_BYTES, KEYSPACE, Rng, apply_writes, commit_random_txn, gen_writes, harness_config,
    read_keyspace,
};

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// The full boundary sweep across a seed corpus, asserting the EXACT recovery
/// outcome per site. A failing case prints its seed + site for exact replay.
#[test]
fn fuzz_wal_and_flush_boundaries_recover() {
    const WAL_SITES: [Site; 3] = [
        Site::WalAfterWriteBeforeFlush,
        Site::WalAfterFlushBeforeFsync,
        Site::WalAfterFsync,
    ];
    const FLUSH_SITES: [Site; 5] = [
        Site::FlushAfterMemtableRotate,
        Site::FlushAfterSstFinish,
        Site::FlushAfterSstRegister,
        Site::FlushBeforeWalReplace,
        Site::FlushAfterWalReplace,
    ];
    for seed in 0..16u64 {
        for site in WAL_SITES {
            run_case(seed, site, false);
        }
        // Torn power-loss axis (WAL only): tear the footer off an un-fsync'd
        // in-flight batch so framed replay MUST discard it. This is the only path
        // that drives the torn-batch-discard branch — small batches are otherwise
        // strictly all-or-nothing on disk, so the sweep would never exercise it.
        run_case(seed, Site::WalAfterFlushBeforeFsync, true);
        for site in FLUSH_SITES {
            run_case(seed, site, false);
        }
    }
}

/// Power-loss: a transaction whose WAL bytes reached the OS page cache but were
/// NOT yet fsync'd (crash at `WalAfterFlushBeforeFsync`) is lost if power fails
/// before the kernel writes the tail to the platter. Model that by truncating
/// the un-fsync'd tail, then assert framed replay discards the torn transaction
/// WHOLE while every fsync'd commit before it survives.
#[test]
fn torn_tail_power_loss_discards_unfsynced_in_flight_txn() {
    let dir = tempfile::tempdir().unwrap();
    let mut shadow: Vec<Option<Bytes>> = vec![None; KEYSPACE as usize];
    let mut rng = Rng::new(0x70726E); // "prn"

    let db = LsmTree::open(harness_config(dir.path())).unwrap();
    // Durable, fsync'd committed history.
    for _ in 0..10 {
        commit_random_txn(&db, &mut rng, &mut shadow);
    }

    let wal_path = dir.path().join("wal.log");
    let len_before = std::fs::metadata(&wal_path).unwrap().len();

    // Crash after the in-flight txn's full batch reached the page cache (the
    // append_txn write_all + flush ran) but before sync_all.
    let writes = gen_writes(&mut rng);
    crash_inject::arm(Site::WalAfterFlushBeforeFsync, 1, Mode::Crash);
    let outcome = crash_inject::catch_crash(AssertUnwindSafe(|| {
        apply_writes(&db, &writes);
        unreachable!("commit must have crashed before fsync");
    }));
    assert_eq!(outcome, Caught::Crashed(Site::WalAfterFlushBeforeFsync));
    crash_inject::disarm();

    db.discard_for_crash_recovery();
    drop(db);

    // The in-flight batch (data records + footer) extended the WAL past the last
    // fsync. Power loss: lop off the footer so the trailing batch is unterminated.
    let len_after = std::fs::metadata(&wal_path).unwrap().len();
    assert!(
        len_after >= len_before + FOOTER_BYTES,
        "in-flight txn should have appended at least a footer ({len_before}..{len_after})"
    );
    let f = std::fs::OpenOptions::new().write(true).open(&wal_path).unwrap();
    f.set_len(len_after - FOOTER_BYTES).unwrap(); // tear off the footer, stay within the in-flight batch
    drop(f);

    // Recovery: the torn in-flight txn is dropped wholesale; everything fsync'd
    // before it survives exactly.
    let recovered = LsmTree::open(harness_config(dir.path())).unwrap();
    let rec = read_keyspace(&recovered);
    assert_eq!(
        rec, shadow,
        "torn power-loss tail must discard exactly the in-flight txn"
    );
}

/// Regression test for a data-loss bug FOUND BY THIS HARNESS: recovering from a
/// torn (un-footered) WAL left the orphaned records in the file, so the next
/// committed transaction was appended after them and a later replay folded them
/// into its footer-count check — silently dropping a durably-fsync'd commit (and
/// resurrecting the stale prior value) on a second crash. Fixed by truncating
/// the WAL to its valid prefix on recovery (Wal::replay_with_valid_len +
/// LsmTree::open). Without the fix, `k0007` reads back as a stale preamble value
/// after the second reopen.
#[test]
fn probe_commit_after_torn_recovery_survives_second_crash() {
    let dir = tempfile::tempdir().unwrap();
    let mut shadow: Vec<Option<Bytes>> = vec![None; KEYSPACE as usize];
    let mut rng = Rng::new(1);

    let db = LsmTree::open(harness_config(dir.path())).unwrap();
    for _ in 0..5 {
        commit_random_txn(&db, &mut rng, &mut shadow);
    }

    let wal_path = dir.path().join("wal.log");
    let len_before = std::fs::metadata(&wal_path).unwrap().len();

    // Produce a torn (un-footered) trailing batch on disk.
    let writes = gen_writes(&mut rng);
    crash_inject::arm(Site::WalAfterFlushBeforeFsync, 1, Mode::Crash);
    let outcome = crash_inject::catch_crash(AssertUnwindSafe(|| {
        apply_writes(&db, &writes);
        unreachable!();
    }));
    assert_eq!(outcome, Caught::Crashed(Site::WalAfterFlushBeforeFsync));
    crash_inject::disarm();
    db.discard_for_crash_recovery();
    drop(db);
    let len_after = std::fs::metadata(&wal_path).unwrap().len();
    assert!(len_after >= len_before + FOOTER_BYTES);
    let f = std::fs::OpenOptions::new().write(true).open(&wal_path).unwrap();
    f.set_len(len_after - FOOTER_BYTES).unwrap(); // tear off footer -> torn trailing batch on disk
    drop(f);

    // Recover from the torn WAL, then commit a NEW txn.
    let db2 = LsmTree::open(harness_config(dir.path())).unwrap();
    let mut t = db2.begin_txn();
    db2.put(&mut t, b"k0007", Bytes::from_static(b"AFTER_RECOVERY")).unwrap();
    db2.commit(&mut t).unwrap();
    assert_eq!(
        db2.get_at(&db2.read_snapshot(), b"k0007").unwrap().as_deref(),
        Some(&b"AFTER_RECOVERY"[..]),
        "present before reopen"
    );
    drop(db2);

    // SECOND cold reopen (no flush happened): does the post-recovery commit survive?
    let db3 = LsmTree::open(harness_config(dir.path())).unwrap();
    let got = db3.get_at(&db3.read_snapshot(), b"k0007").unwrap();
    assert_eq!(
        got.as_deref(),
        Some(&b"AFTER_RECOVERY"[..]),
        "post-torn-recovery commit LOST on second crash (got {got:?}) -- WAL torn-tail not cleaned on recovery"
    );
}

/// Inc-1 acceptance (kept): a crash injected mid-WAL-append unwinds the in-flight
/// commit, the teardown faithfully discards the un-flushed bytes (it must NOT
/// flush them — that would mask the data-loss class), the data-dir lock is
/// released so a cold reopen succeeds, and recovery keeps everything committed
/// before the crash while dropping the torn in-flight transaction.
#[test]
fn smoke_crash_in_wal_append_loses_only_the_in_flight_txn() {
    let dir = tempfile::tempdir().unwrap();

    let db = LsmTree::open(harness_config(dir.path())).unwrap();
    {
        let mut txn = db.begin_txn();
        db.put(&mut txn, b"a", Bytes::from_static(b"1")).unwrap();
        db.commit(&mut txn).unwrap(); // durably committed before the crash
    }

    // Crash on the next WAL append, before its BufWriter flush.
    crash_inject::arm(Site::WalAfterWriteBeforeFlush, 1, Mode::Crash);
    let outcome = crash_inject::catch_crash(AssertUnwindSafe(|| {
        let mut txn = db.begin_txn();
        db.put(&mut txn, b"b", Bytes::from_static(b"2")).unwrap();
        let _ = db.commit(&mut txn); // unwinds inside append_txn
        unreachable!("commit must have crashed at the armed site");
    }));
    assert_eq!(outcome, Caught::Crashed(Site::WalAfterWriteBeforeFlush));
    crash_inject::disarm();

    db.discard_for_crash_recovery();
    drop(db);

    // Cold reopen: the pre-crash commit survives; the in-flight txn is gone. Its
    // whole batch (a tiny payload, well under the 8 KiB BufWriter capacity) sat
    // in the un-flushed buffer the teardown discarded, so its footer never
    // reached the WAL and framed replay drops the txn whole. (A batch >= 8 KiB
    // could instead be page-cache-durable and survive — see the Site docs; the
    // fuzz oracle predicts from framing/atomicity, not payload size.)
    let recovered = LsmTree::open(harness_config(dir.path())).unwrap();
    let snap = recovered.read_snapshot();
    assert_eq!(recovered.get_at(&snap, b"a").unwrap().as_deref(), Some(&b"1"[..]));
    assert_eq!(
        recovered.get_at(&snap, b"b").unwrap(),
        None,
        "in-flight txn must not survive"
    );
}
