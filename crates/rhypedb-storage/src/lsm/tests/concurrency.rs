//! Concurrent writers, flushes and compactions: no committed write lost or torn.

use super::*;

// Regression: background compaction must not drop committed data. With
// small flushes + background compaction, the writer flushes new SSTs WHILE
// the compaction worker is merging an earlier snapshot. The buggy
// `compact_inner` `clear()`d the whole SST list and deleted every file at
// swap time, destroying those concurrently-flushed SSTs (and their data was
// already out of the WAL) — so both point reads AND scans lost ~77% of keys.
// This drives that race hard and asserts every key survives, including
// across a reopen (durability).
#[test]
fn compaction_preserves_concurrently_flushed_data() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = LsmConfig {
        data_dir: dir.path().to_path_buf(),
        memtable_flush_size: 16 * 1024, // force many flushes
        compact_trigger_ssts: 4,        // and background compaction -> merge
        zone_extractor: None,
        sync_on_commit: false,
        background_compaction: true,
        block_compression: SstCompression::Lz4,
    };
    let tree = LsmTree::open(cfg).unwrap();

    let n: u64 = 20_000;
    let val = Bytes::from(vec![7u8; 256]);
    let key = |id: u64| {
        let mut k = b"v:".to_vec();
        k.extend_from_slice(&id.to_be_bytes());
        k
    };
    // Commit in batches, like the ingest path.
    for chunk in (0..n).collect::<Vec<_>>().chunks(2000) {
        let mut txn = tree.begin_txn();
        for &id in chunk {
            tree.put(&mut txn, &key(id), val.clone()).unwrap();
        }
        tree.commit(&mut txn).unwrap();
    }

    let count_misses = || {
        let snap = tree.read_snapshot();
        let mut miss_single = 0;
        for id in 0..n {
            if tree.get_at(&snap, &key(id)).unwrap().is_none() {
                miss_single += 1;
            }
        }
        let keys: Vec<Vec<u8>> = (0..n).map(key).collect();
        let refs: Vec<&[u8]> = keys.iter().map(|k| k.as_slice()).collect();
        let batch = tree.multi_get_at(&snap, &refs).unwrap();
        let miss_batch = batch.iter().filter(|v| v.is_none()).count();
        (miss_single, miss_batch)
    };

    // Read immediately (possibly mid-compaction) — the query does not wait.
    let (ms_imm, mb_imm) = count_misses();
    // Then quiesce compaction and read again.
    tree.wait_for_compaction();
    let (ms_settled, mb_settled) = count_misses();
    // Scans must also see every key (data is on disk, not just point-read).
    let snap = tree.read_snapshot();
    let scanned = tree.scan_prefix_at(&snap, b"v:").unwrap().len();

    assert_eq!(
        (ms_imm, mb_imm, ms_settled, mb_settled),
        (0, 0, 0, 0),
        "point reads lost committed keys after background compaction"
    );
    assert_eq!(
        scanned, n as usize,
        "scan lost committed keys after compaction"
    );

    // Durability: reopen the tree from disk and confirm nothing was lost.
    drop(tree);
    let reopened = LsmTree::open(LsmConfig {
        data_dir: dir.path().to_path_buf(),
        memtable_flush_size: 16 * 1024,
        compact_trigger_ssts: 4,
        zone_extractor: None,
        sync_on_commit: false,
        background_compaction: false,
        block_compression: SstCompression::Lz4,
    })
    .unwrap();
    let snap = reopened.read_snapshot();
    let reopened_scanned = reopened.scan_prefix_at(&snap, b"v:").unwrap().len();
    assert_eq!(
        reopened_scanned, n as usize,
        "keys lost across reopen after background compaction"
    );
}

// === Concurrent-writer contract (gating card 3 / parallel migration) ===
//
// Card 3 (parallel migration workers) spawns N threads, each converting a
// DISJOINT object-id sub-range with its own write txn, all committing
// concurrently while flushes fire mid-flight. The engine was built for
// effectively-serialized writers (`put` stamps the SHARED active memtable
// at a provisional version `current_version()+1` BEFORE the commit-time
// conflict check), and no test ever exercised multiple concurrent writer
// THREADS. These tests establish — empirically — whether the disjoint
// concurrent-writer model loses or corrupts COMMITTED data. They are the
// gate: if the gate passes, parallel backfill is safe to build on this
// substrate; if it fails, the write path must be hardened first.

// GATE: N threads writing disjoint key ranges, committing in small batches
// with a tiny flush size + background compaction so flushes/compactions
// fire CONSTANTLY while other threads have in-flight (put-but-not-yet-
// committed) txns. Every committed key must survive: point read, scan, AND
// a reopen from disk. A single lost/torn key fails the gate.
#[test]
fn concurrent_disjoint_writers_no_committed_loss() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = LsmConfig {
        data_dir: dir.path().to_path_buf(),
        memtable_flush_size: 4 * 1024, // tiny -> flush mid-flight, constantly
        compact_trigger_ssts: 4,       // + background compaction races writers
        zone_extractor: None,
        sync_on_commit: false,
        background_compaction: true,
        block_compression: SstCompression::Lz4,
    };
    let tree = LsmTree::open(cfg).unwrap();

    const THREADS: u64 = 12;
    const PER_THREAD: u64 = 2_000;
    const BATCH: u64 = 20; // small -> many commits -> wide in-flight overlap

    // Globally-disjoint key: `o:<thread BE><local BE>`; value encodes the
    // global id so a torn/wrong value (not just a miss) is also caught.
    let key = |t: u64, local: u64| -> Bytes {
        let mut k = b"o:".to_vec();
        k.extend_from_slice(&t.to_be_bytes());
        k.extend_from_slice(&local.to_be_bytes());
        Bytes::from(k)
    };
    let val = |t: u64, local: u64| -> Bytes {
        let mut v = Vec::with_capacity(16);
        v.extend_from_slice(&t.to_be_bytes());
        v.extend_from_slice(&local.to_be_bytes());
        Bytes::from(v)
    };

    let barrier = std::sync::Arc::new(std::sync::Barrier::new(THREADS as usize));
    let mut handles = Vec::new();
    for t in 0..THREADS {
        let tree = std::sync::Arc::clone(&tree);
        let barrier = std::sync::Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            barrier.wait(); // release all writers at once -> maximal overlap
            let mut local = 0u64;
            while local < PER_THREAD {
                let end = (local + BATCH).min(PER_THREAD);
                let entries: Vec<(Bytes, Bytes)> =
                    (local..end).map(|l| (key(t, l), val(t, l))).collect();
                // Retry on WriteConflict (disjoint ranges shouldn't conflict
                // with each other, but the engine is optimistic — be honest).
                loop {
                    let mut txn = tree.begin_txn();
                    tree.put_batch(&mut txn, &entries).unwrap();
                    match tree.commit(&mut txn) {
                        Ok(_) => break,
                        Err(Error::WriteConflict) => {
                            tree.abort(&mut txn);
                            continue;
                        }
                        Err(e) => panic!("unexpected commit error: {e:?}"),
                    }
                }
                local = end;
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }

    let total = (THREADS * PER_THREAD) as usize;

    // Every committed key present + correct via point read.
    let check_all_present = |tree: &LsmTree| {
        let snap = tree.read_snapshot();
        let mut misses = 0u64;
        let mut wrong = 0u64;
        for t in 0..THREADS {
            for l in 0..PER_THREAD {
                match tree.get_at(&snap, &key(t, l)).unwrap() {
                    None => misses += 1,
                    Some(v) if v != val(t, l) => wrong += 1,
                    Some(_) => {}
                }
            }
        }
        (misses, wrong)
    };

    let (misses, wrong) = check_all_present(&tree);
    assert_eq!(
        (misses, wrong),
        (0, 0),
        "concurrent disjoint writers lost/corrupted committed keys (point read)"
    );
    // Quiesce compaction, then scan must also see every key.
    tree.wait_for_compaction();
    let snap = tree.read_snapshot();
    let scanned = tree.scan_prefix_at(&snap, b"o:").unwrap().len();
    assert_eq!(scanned, total, "scan lost committed keys");

    // Durability across reopen.
    drop(tree);
    let reopened = LsmTree::open(LsmConfig {
        data_dir: dir.path().to_path_buf(),
        memtable_flush_size: 4 * 1024,
        compact_trigger_ssts: 4,
        zone_extractor: None,
        sync_on_commit: false,
        background_compaction: false,
        block_compression: SstCompression::Lz4,
    })
    .unwrap();
    let (misses, wrong) = check_all_present(&reopened);
    assert_eq!(
        (misses, wrong),
        (0, 0),
        "concurrent disjoint writers lost/corrupted committed keys across reopen"
    );
    let snap = reopened.read_snapshot();
    let scanned = reopened.scan_prefix_at(&snap, b"o:").unwrap().len();
    assert_eq!(scanned, total, "scan lost committed keys across reopen");
}

// Concurrent writers contending for the SAME keys: every key must end
// present with a WELL-FORMED value written by a real thread (no missing
// key, no byte-torn/partial value), and the conflict detector must reject
// overlapping commits. This checks structural integrity under same-key
// contention; it deliberately does NOT assert committed-only survivorship —
// that property is a KNOWN defect (a conflict loser's value can overwrite
// the committed winner's) pinned by the `#[ignore]`d deterministic test
// `same_key_conflict_loser_must_not_overwrite_committed_winner` and fixed
// by storage Step B. (Asserting survivorship here would fail today.)
#[test]
fn concurrent_conflicting_writers_no_torn_values() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = LsmConfig {
        data_dir: dir.path().to_path_buf(),
        memtable_flush_size: 4 * 1024,
        compact_trigger_ssts: 4,
        zone_extractor: None,
        sync_on_commit: false,
        background_compaction: true,
        block_compression: SstCompression::Lz4,
    };
    let tree = LsmTree::open(cfg).unwrap();

    const THREADS: u64 = 8;
    const KEYS: u64 = 400;
    const ROUNDS: u64 = 30;

    let key = |k: u64| -> Bytes {
        let mut b = b"k:".to_vec();
        b.extend_from_slice(&k.to_be_bytes());
        Bytes::from(b)
    };
    // value = [thread u8 | round u8-ish] — first byte is the writing thread.
    let barrier = std::sync::Arc::new(std::sync::Barrier::new(THREADS as usize));
    let mut handles = Vec::new();
    for t in 0..THREADS {
        let tree = std::sync::Arc::clone(&tree);
        let barrier = std::sync::Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            barrier.wait();
            for r in 0..ROUNDS {
                for k in 0..KEYS {
                    let v = Bytes::from(vec![t as u8, (r & 0xff) as u8, 0xAB]);
                    loop {
                        let mut txn = tree.begin_txn();
                        tree.put(&mut txn, &key(k), v.clone()).unwrap();
                        match tree.commit(&mut txn) {
                            Ok(_) => break,
                            Err(Error::WriteConflict) => {
                                tree.abort(&mut txn);
                                continue;
                            }
                            Err(e) => panic!("unexpected: {e:?}"),
                        }
                    }
                }
            }
        }));
    }
    for h in handles {
        h.join().unwrap();
    }

    // Every key must be present with a well-formed value written by a real
    // thread (no missing key, no torn/partial value).
    tree.wait_for_compaction();
    let snap = tree.read_snapshot();
    for k in 0..KEYS {
        let v = tree
            .get_at(&snap, &key(k))
            .unwrap()
            .unwrap_or_else(|| panic!("key {k} missing after concurrent contention"));
        assert_eq!(v.len(), 3, "key {k} has a torn value: {v:?}");
        assert!(
            (v[0] as u64) < THREADS,
            "key {k} value from no real thread: {v:?}"
        );
        assert_eq!(v[2], 0xAB, "key {k} value sentinel corrupted: {v:?}");
    }
}

// An ABORTED txn's writes never reach storage: they are buffered in the
// Transaction and dropped on abort (Step B), so they are invisible to reads.
#[test]
fn aborted_txn_data_visibility_probe() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = LsmConfig {
        data_dir: dir.path().to_path_buf(),
        memtable_flush_size: 1024,
        compact_trigger_ssts: usize::MAX,
        zone_extractor: None,
        sync_on_commit: false,
        background_compaction: false,
        block_compression: SstCompression::Lz4,
    };
    let tree = LsmTree::open(cfg).unwrap();

    let key = |k: u64| -> Bytes {
        let mut b = b"a:".to_vec();
        b.extend_from_slice(&k.to_be_bytes());
        Bytes::from(b)
    };

    // Write 200 keys in a txn, then ABORT (never commit).
    let mut txn = tree.begin_txn();
    for k in 0..200u64 {
        tree.put(&mut txn, &key(k), Bytes::from(vec![9u8; 32]))
            .unwrap();
    }
    tree.abort(&mut txn);

    let snap = tree.read_snapshot();
    let visible = (0..200u64)
        .filter(|&k| tree.get_at(&snap, &key(k)).unwrap().is_some())
        .count();

    // Buffered + dropped on abort → never visible.
    assert_eq!(
        visible, 0,
        "ABORTED txn rows visible at the current snapshot ({visible}/200)"
    );
}

// Regression (Step B fixed the old "resurrection" defect): an aborted txn's
// write is buffered and dropped, never applied to the memtable, so a LATER
// commit of a DIFFERENT key cannot resurrect it. (Pre-Step-B, both shared a
// provisional version and the ghost reappeared once current_version advanced.)
#[test]
fn aborted_txn_data_does_not_resurrect_after_later_commit() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = LsmConfig {
        data_dir: dir.path().to_path_buf(),
        memtable_flush_size: 1 << 20,
        compact_trigger_ssts: usize::MAX,
        zone_extractor: None,
        sync_on_commit: false,
        background_compaction: false,
        block_compression: SstCompression::Lz4,
    };
    let tree = LsmTree::open(cfg).unwrap();

    let ghost = b"g:ghost";
    let other = b"g:other";

    // Txn A writes the ghost key, then aborts (buffer dropped).
    let mut a = tree.begin_txn();
    tree.put(&mut a, ghost, Bytes::from_static(b"GHOST"))
        .unwrap();
    tree.abort(&mut a);

    let snap0 = tree.read_snapshot();
    assert!(
        tree.get_at(&snap0, ghost).unwrap().is_none(),
        "ghost visible pre-commit"
    );

    // Txn B writes a DIFFERENT key and commits.
    let mut b = tree.begin_txn();
    tree.put(&mut b, other, Bytes::from_static(b"OTHER"))
        .unwrap();
    tree.commit(&mut b).unwrap();

    // The ghost stays gone — no resurrection.
    let snap1 = tree.read_snapshot();
    assert!(
        tree.get_at(&snap1, ghost).unwrap().is_none(),
        "aborted ghost resurrected after a later commit (Step-B regression)"
    );
}

// Regression (Step B): on SAME-key concurrent writes, the WriteConflict
// LOSER must NOT overwrite the committed WINNER. Pre-Step-B, both txns wrote
// the shared memtable at the same provisional version before the conflict
// check, so the loser's row physically replaced the winner's. With
// buffer-in-txn the loser's buffer is discarded on conflict and never
// applied, so the winner survives (incl. across reopen).
#[test]
fn same_key_conflict_loser_must_not_overwrite_committed_winner() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = LsmConfig {
        data_dir: dir.path().to_path_buf(),
        memtable_flush_size: 1 << 20,
        compact_trigger_ssts: usize::MAX,
        zone_extractor: None,
        sync_on_commit: false,
        background_compaction: false,
        block_compression: SstCompression::Lz4,
    };
    let tree = LsmTree::open(cfg).unwrap();
    let k: &[u8] = b"k:dup";

    // A and B both write the SAME key; both `put` before either commits.
    let mut a = tree.begin_txn();
    let mut b = tree.begin_txn();
    tree.put(&mut a, k, Bytes::from_static(b"WINNER")).unwrap();
    tree.put(&mut b, k, Bytes::from_static(b"LOSER")).unwrap();

    // A commits (no prior conflict); B then conflicts with A and aborts.
    tree.commit(&mut a).unwrap();
    assert!(
        matches!(tree.commit(&mut b), Err(Error::WriteConflict)),
        "B must conflict with A on the shared key"
    );
    tree.abort(&mut b);

    // The committed winner's value must survive — not the aborted loser's.
    let snap = tree.read_snapshot();
    assert_eq!(
        tree.get_at(&snap, k).unwrap().as_deref(),
        Some(&b"WINNER"[..]),
        "committed winner's value was overwritten by the aborted loser"
    );
}

// Last-write-wins within a single txn must hold across the WAL too: the
// buffer coalesces put/delete/put on one key to its final value, and the WAL
// append + memtable apply are driven from that same deduped sequence, so a
// reopen (WAL replay) reconstructs the same final value.
#[test]
fn same_key_multiple_writes_in_one_txn_last_wins_across_reopen() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = LsmConfig {
        data_dir: dir.path().to_path_buf(),
        memtable_flush_size: 1 << 20, // keep it in the WAL (force replay on reopen)
        compact_trigger_ssts: usize::MAX,
        zone_extractor: None,
        sync_on_commit: true,
        background_compaction: false,
        block_compression: SstCompression::Lz4,
    };
    let tree = LsmTree::open(cfg).unwrap();
    let k: &[u8] = b"k:multi";

    let mut txn = tree.begin_txn();
    tree.put(&mut txn, k, Bytes::from_static(b"v1")).unwrap();
    tree.delete(&mut txn, k).unwrap();
    tree.put(&mut txn, k, Bytes::from_static(b"v2")).unwrap();
    tree.commit(&mut txn).unwrap();

    let snap = tree.read_snapshot();
    assert_eq!(tree.get_at(&snap, k).unwrap().as_deref(), Some(&b"v2"[..]));

    // Reopen → replay the WAL → same final value.
    drop(tree);
    let reopened = LsmTree::open(LsmConfig {
        data_dir: dir.path().to_path_buf(),
        memtable_flush_size: 1 << 20,
        compact_trigger_ssts: usize::MAX,
        zone_extractor: None,
        sync_on_commit: true,
        background_compaction: false,
        block_compression: SstCompression::Lz4,
    })
    .unwrap();
    let snap = reopened.read_snapshot();
    assert_eq!(
        reopened.get_at(&snap, k).unwrap().as_deref(),
        Some(&b"v2"[..]),
        "last-write-wins not preserved across WAL replay"
    );
}

// A multi-record transaction is atomic across reopen even when a flush races
// its commit: every committed multi-key txn is either wholly present or
// (if torn) wholly absent — never a partial set of its keys.
#[test]
fn multi_record_txn_atomic_across_reopen_with_concurrent_flush() {
    let dir = tempfile::tempdir().unwrap();
    let cfg = LsmConfig {
        data_dir: dir.path().to_path_buf(),
        memtable_flush_size: 4 * 1024, // force flushes mid-stream
        compact_trigger_ssts: 4,
        zone_extractor: None,
        sync_on_commit: false,
        background_compaction: true,
        block_compression: SstCompression::Lz4,
    };
    let tree = LsmTree::open(cfg).unwrap();

    // Each txn writes a primary + two "index" keys sharing a txn id; the
    // invariant: a txn's three keys are all-present or all-absent.
    const TXNS: u64 = 4000;
    let pk = |t: u64| Bytes::from(format!("p:{t:08}"));
    let i1 = |t: u64| Bytes::from(format!("i1:{t:08}"));
    let i2 = |t: u64| Bytes::from(format!("i2:{t:08}"));
    for t in 0..TXNS {
        let mut txn = tree.begin_txn();
        tree.put_batch(
            &mut txn,
            &[
                (pk(t), Bytes::from_static(b"x")),
                (i1(t), Bytes::from_static(b"x")),
                (i2(t), Bytes::from_static(b"x")),
            ],
        )
        .unwrap();
        tree.commit(&mut txn).unwrap();
    }
    tree.wait_for_compaction();
    drop(tree);

    let reopened = LsmTree::open(LsmConfig {
        data_dir: dir.path().to_path_buf(),
        memtable_flush_size: 4 * 1024,
        compact_trigger_ssts: 4,
        zone_extractor: None,
        sync_on_commit: false,
        background_compaction: false,
        block_compression: SstCompression::Lz4,
    })
    .unwrap();
    let snap = reopened.read_snapshot();
    for t in 0..TXNS {
        let p = reopened.get_at(&snap, &pk(t)).unwrap().is_some();
        let a = reopened.get_at(&snap, &i1(t)).unwrap().is_some();
        let b = reopened.get_at(&snap, &i2(t)).unwrap().is_some();
        assert!(
            p == a && a == b,
            "txn {t} torn across reopen: p={p} i1={a} i2={b}"
        );
    }
    // All txns committed cleanly (no crash injected), so all must be present.
    assert!(
        reopened.get_at(&snap, &pk(TXNS - 1)).unwrap().is_some(),
        "committed txns lost across reopen"
    );
}
