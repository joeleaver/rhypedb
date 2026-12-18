//! Compaction: merging, version GC, tombstones, size-tiered run selection and a model check.

use super::*;
use crate::lsm::compaction::pick_run;

/// Run selection where no merge frees anything: by size alone.
fn pick_tiered_run(sizes: &[u64], min_merge: usize) -> Option<std::ops::Range<usize>> {
    pick_run(sizes, min_merge, |_| None)
}

#[test]
fn compaction_merges_sst_files() {
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();

    // Write and flush multiple times to create multiple SSTs.
    for batch in 0..3u64 {
        for i in 0..20u64 {
            let mut txn = tree.begin_txn();
            let key = format!("key-{:04}", batch * 20 + i);
            let value = format!("value-{}-padding-for-size", batch * 20 + i);
            tree.put(&mut txn, key.as_bytes(), Bytes::from(value))
                .unwrap();
            tree.commit(&mut txn).unwrap();
        }
        tree.flush().unwrap();
    }

    let sst_count_before = tree.sst_count();
    assert!(sst_count_before >= 3);

    tree.compact().unwrap();

    assert_eq!(tree.sst_count(), 1);

    // All keys still readable.
    let txn = tree.begin_txn();
    for i in 0..60u64 {
        let key = format!("key-{i:04}");
        let val = tree.get(&txn, key.as_bytes()).unwrap();
        assert!(val.is_some(), "key {key} missing after compaction");
    }
}

#[test]
fn open_fails_loudly_on_a_corrupt_sst_block() {
    // A corrupt SST block must surface as an Err at open (via the fallible
    // max_version walk) rather than silently restoring a too-low version
    // counter. Pre-fix, the v6 iterator silently stopped on a bad block.
    let dir = tempfile::tempdir().unwrap();
    {
        let tree = LsmTree::open(test_config(dir.path())).unwrap();
        for i in 0..40u64 {
            let mut txn = tree.begin_txn();
            let key = format!("key-{i:04}");
            let value = format!("value-{i}-some-compressible-padding-aaaaaaaa");
            tree.put(&mut txn, key.as_bytes(), Bytes::from(value))
                .unwrap();
            tree.commit(&mut txn).unwrap();
        }
        tree.flush().unwrap();
    } // drop the tree -> releases the mmap + the data-dir flock.

    // Corrupt the first SST's block-0 frame header (uncomp_len MSB -> over
    // the cap). The data region starts at byte 8; uncomp_len is bytes [9..13].
    let sst_dir = dir.path().join("sst");
    let mut sst_path = None;
    for e in std::fs::read_dir(&sst_dir).unwrap() {
        let p = e.unwrap().path();
        if p.extension().and_then(|x| x.to_str()) == Some("sst") {
            sst_path = Some(p);
            break;
        }
    }
    let sst_path = sst_path.expect("at least one SST file");
    let mut bytes = std::fs::read(&sst_path).unwrap();
    bytes[9] = 0xFF;
    std::fs::write(&sst_path, &bytes).unwrap();

    // Reopen: the corrupt block must make open() fail, not silently proceed.
    let result = LsmTree::open(test_config(dir.path()));
    assert!(
        matches!(result, Err(Error::SstCorrupted(_))),
        "open should fail with SstCorrupted on a corrupt block, got {:?}",
        result.map(|_| "Ok")
    );
}

#[test]
fn compaction_drops_old_versions() {
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();

    // Write a key, flush, then update it and flush again.
    let mut txn1 = tree.begin_txn();
    tree.put(&mut txn1, b"versioned", Bytes::from("v1"))
        .unwrap();
    tree.commit(&mut txn1).unwrap();
    tree.flush().unwrap();

    let mut txn2 = tree.begin_txn();
    tree.put(&mut txn2, b"versioned", Bytes::from("v2"))
        .unwrap();
    tree.commit(&mut txn2).unwrap();
    tree.flush().unwrap();

    assert!(tree.sst_count() >= 2);

    tree.compact().unwrap();
    assert_eq!(tree.sst_count(), 1);

    // Should see latest value.
    let txn3 = tree.begin_txn();
    assert_eq!(
        tree.get(&txn3, b"versioned").unwrap(),
        Some(Bytes::from("v2"))
    );
}

#[test]
fn compaction_preserves_floor_version_for_active_reader() {
    // A long-lived reader holds a snapshot ABOVE a key's committed version
    // (so its visible value is the "floor" version, strictly below the
    // snapshot). A concurrent update + flush + compaction must NOT GC that
    // floor version out from under the reader — the data-loss path a logical
    // export exposed. Exercises BOTH fixes together: the floor-preserving
    // compaction rule AND refcounted active snapshots (the updater shares the
    // reader's snapshot value, so a plain-set remove on its commit would
    // wrongly evict the reader's registration and raise min_active).
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();

    let mut t = tree.begin_txn();
    tree.put(&mut t, b"K", Bytes::from("v1")).unwrap();
    tree.commit(&mut t).unwrap();
    // Advance the version well past K's commit so the reader's snapshot sits
    // strictly above K's version (K is the floor, below the snapshot).
    for i in 0..5 {
        let mut p = tree.begin_txn();
        tree.put(&mut p, format!("pad{i}").as_bytes(), Bytes::from("x"))
            .unwrap();
        tree.commit(&mut p).unwrap();
    }
    tree.flush().unwrap();

    // The long-lived reader pins (and registers) a snapshot.
    let reader = tree.begin_txn();
    assert_eq!(tree.get(&reader, b"K").unwrap(), Some(Bytes::from("v1")));

    // Concurrent update of K (new version > the reader's snapshot) + flush +
    // compaction, all while `reader` is still open. The updater begins at the
    // SAME visible version as the reader, so it shares the snapshot value.
    let mut u = tree.begin_txn();
    tree.put(&mut u, b"K", Bytes::from("v2")).unwrap();
    tree.commit(&mut u).unwrap();
    tree.flush().unwrap();
    assert!(tree.sst_count() >= 2);
    tree.compact().unwrap();

    // The reader still sees its pinned floor version — not the concurrent
    // update, and not a vanished key.
    assert_eq!(
        tree.get(&reader, b"K").unwrap(),
        Some(Bytes::from("v1")),
        "compaction must not GC the floor version an active reader still sees"
    );

    // And a fresh reader correctly sees the latest value.
    let after = tree.begin_txn();
    assert_eq!(tree.get(&after, b"K").unwrap(), Some(Bytes::from("v2")));
}

#[test]
fn compaction_removes_tombstones() {
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();

    let mut txn1 = tree.begin_txn();
    tree.put(&mut txn1, b"ephemeral", Bytes::from("here"))
        .unwrap();
    tree.commit(&mut txn1).unwrap();
    tree.flush().unwrap();

    let mut txn2 = tree.begin_txn();
    tree.delete(&mut txn2, b"ephemeral").unwrap();
    tree.commit(&mut txn2).unwrap();
    tree.flush().unwrap();

    tree.compact().unwrap();

    let txn3 = tree.begin_txn();
    assert_eq!(tree.get(&txn3, b"ephemeral").unwrap(), None);
}

#[test]
fn compaction_skipped_with_fewer_than_two_ssts() {
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();

    let mut txn = tree.begin_txn();
    tree.put(&mut txn, b"solo", Bytes::from("value")).unwrap();
    tree.commit(&mut txn).unwrap();
    tree.flush().unwrap();

    assert_eq!(tree.sst_count(), 1);
    tree.compact().unwrap();
    assert_eq!(tree.sst_count(), 1); // unchanged
}

/// Count every (version-suffixed) entry across all on-disk SSTs.
fn total_sst_entries(tree: &LsmTree) -> usize {
    let mut n = 0;
    for sst in tree.levels().ssts.iter() {
        sst.try_for_each_entry(|_, _| n += 1).unwrap();
    }
    n
}

/// Regression (prod disk-fill): engine open/rebuild paths `drop(txn)`
/// without commit/abort. That used to leak the snapshot hold forever, pinning
/// `min_active_snapshot()` at the open-time version so compaction kept EVERY
/// later version of a hot key (1,812 versions of one object filled 1 GiB).
/// A dropped txn must release, and compaction must collapse to latest-only.
#[test]
fn compaction_gcs_old_versions_after_txns_are_merely_dropped() {
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();

    // Open-time shape: a read txn and an abandoned read-write txn, both
    // just dropped.
    let ro = tree.begin_txn();
    let _ = tree.get(&ro, b"hot").unwrap();
    drop(ro);
    let mut rw = tree.begin_txn();
    tree.put(&mut rw, b"never", Bytes::from("applied")).unwrap();
    drop(rw);
    assert_eq!(tree.txn_manager().min_active_snapshot(), u64::MAX);

    const UPDATES: usize = 20;
    for i in 0..UPDATES {
        let mut txn = tree.begin_txn();
        tree.put(&mut txn, b"hot", Bytes::from(format!("v{i}")))
            .unwrap();
        tree.commit(&mut txn).unwrap();
        tree.flush().unwrap();
    }
    assert_eq!(total_sst_entries(&tree), UPDATES, "one version per flush");

    tree.compact().unwrap();
    assert_eq!(tree.sst_count(), 1);
    assert_eq!(
        total_sst_entries(&tree),
        1,
        "only the latest version survives"
    );
    let snap = tree.read_snapshot();
    assert_eq!(
        tree.get_at(&snap, b"hot").unwrap().as_deref(),
        Some(format!("v{}", UPDATES - 1).as_bytes())
    );
    // The dropped read-write txn's buffered write was never applied.
    assert_eq!(tree.get_at(&snap, b"never").unwrap(), None);
}

/// Counterpart: a txn that is genuinely LIVE still pins its versions
/// (the drop-release must not weaken MVCC for real readers).
#[test]
fn compaction_keeps_floor_for_a_live_txn() {
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();
    let mut seed = tree.begin_txn();
    tree.put(&mut seed, b"hot", Bytes::from("v0")).unwrap();
    tree.commit(&mut seed).unwrap();
    tree.flush().unwrap();

    let reader = tree.begin_txn();
    for i in 1..5 {
        let mut txn = tree.begin_txn();
        tree.put(&mut txn, b"hot", Bytes::from(format!("v{i}")))
            .unwrap();
        tree.commit(&mut txn).unwrap();
        tree.flush().unwrap();
    }
    tree.compact().unwrap();
    assert_eq!(
        total_sst_entries(&tree),
        5,
        "versions >= the live floor kept"
    );
    assert_eq!(
        tree.get(&reader, b"hot").unwrap().as_deref(),
        Some(&b"v0"[..])
    );

    drop(reader);
    // Need >=2 SSTs to compact again.
    let mut txn = tree.begin_txn();
    tree.put(&mut txn, b"other", Bytes::from("x")).unwrap();
    tree.commit(&mut txn).unwrap();
    tree.flush().unwrap();
    tree.compact().unwrap();
    assert_eq!(total_sst_entries(&tree), 2, "hot latest + other");
}

/// ENOSPC: a compaction that runs out of disk mid-write must not strand its
/// partial `.sst.tmp`. Needs a genuinely tiny filesystem, so it is opt-in:
///   sudo mount -t tmpfs -o size=1m tmpfs /mnt/tiny && sudo chown $USER /mnt/tiny
///   RHYPEDB_TINY_FS=/mnt/tiny cargo test -p rhypedb-storage -- --ignored enospc
#[test]
#[ignore = "needs RHYPEDB_TINY_FS pointing at a small (~1 MiB) filesystem"]
fn enospc_compaction_unlinks_partial_tmp() {
    let Ok(root) = std::env::var("RHYPEDB_TINY_FS") else {
        return;
    };
    let dir = tempfile::tempdir_in(root).unwrap();
    let mut cfg = test_config(dir.path());
    cfg.memtable_flush_size = 64 * 1024;
    cfg.block_compression = SstCompression::None;
    cfg.sync_on_commit = false;
    let tree = LsmTree::open(cfg).unwrap();
    let mut rng_state = 0x9e3779b97f4a7c15u64;
    let mut noise = |n: usize| {
        (0..n)
            .map(|_| {
                rng_state ^= rng_state << 13;
                rng_state ^= rng_state >> 7;
                rng_state ^= rng_state << 17;
                rng_state as u8
            })
            .collect::<Vec<u8>>()
    };
    // Fill until a write fails, keeping >=2 SSTs so compaction has work.
    let mut i = 0u32;
    loop {
        let mut txn = tree.begin_txn();
        tree.put(
            &mut txn,
            format!("k{i:06}").as_bytes(),
            Bytes::from(noise(4096)),
        )
        .unwrap();
        if tree.commit(&mut txn).is_err() || tree.flush().is_err() {
            break;
        }
        i += 1;
        assert!(i < 100_000, "filesystem never filled");
    }
    assert!(tree.sst_count() >= 2, "need inputs to compact");
    let tmps = |d: &Path| {
        std::fs::read_dir(d.join("sst"))
            .unwrap()
            .filter(|e| {
                e.as_ref()
                    .unwrap()
                    .file_name()
                    .to_string_lossy()
                    .ends_with(".sst.tmp")
            })
            .count()
    };
    assert_eq!(tmps(dir.path()), 0, "failed flushes must not strand tmps");
    assert!(tree.compact().is_err(), "compaction should hit ENOSPC");
    assert_eq!(tmps(dir.path()), 0, "failed compaction must unlink its tmp");
}

// --- GH #28: size-tiered, streaming compaction --------------------------

#[test]
fn pick_tiered_run_merges_similar_sizes_from_the_newest_end() {
    // Too few files.
    assert_eq!(pick_tiered_run(&[4, 4, 4], 4), None);
    // Four equal flushes merge.
    assert_eq!(pick_tiered_run(&[4, 4, 4, 4], 4), Some(0..4));
    // A big old file is left alone until the newer data reaches its size.
    assert_eq!(pick_tiered_run(&[275, 4, 4, 4, 4], 4), Some(1..5));
    assert_eq!(pick_tiered_run(&[275, 64, 16, 4], 4), None);
    // ...and joins once it has.
    assert_eq!(pick_tiered_run(&[16, 4, 4, 4, 4], 4), Some(0..5));
    // A newer, bigger file absorbs the smaller ones behind it...
    assert_eq!(pick_tiered_run(&[275, 4, 4, 4, 4, 100], 4), Some(1..6));
    // ...but a run need not end at the newest file.
    assert_eq!(pick_tiered_run(&[275, 4, 4, 4, 4, 1], 4), Some(1..5));
    // Read-amplification backstop: strictly growing sizes never form a
    // run, but 8x min_merge files force the cheapest window.
    let growing: Vec<u64> = (0..32).map(|i| 1u64 << (32 - i)).collect();
    assert_eq!(pick_tiered_run(&growing[..31], 4), None);
    assert_eq!(pick_tiered_run(&growing, 4), Some(28..32));
}

/// GH #146: files too big to join by size join a run whose tombstones hide at
/// least half of them, and two files are then enough.
#[test]
fn pick_run_reaches_big_files_only_when_the_merge_frees_them() {
    // A big file, and a small one whose tombstones hide most of it.
    let sizes = [1000, 10];
    assert_eq!(pick_run(&sizes, 4, |_| None), None, "nothing to free: too few files");
    assert_eq!(pick_run(&sizes, 4, |run| (run == (1..2)).then_some(0)), Some(0..2));
    // A run that grows by size alone still needs `min_merge` files.
    assert_eq!(pick_run(&[10, 10], 4, |_| Some(0)), None);
    // The rows may be further back than the next file: the run jumps there, and
    // `reaches` is asked only where size did not decide.
    let asked = std::cell::RefCell::new(Vec::new());
    let reaches = |run: std::ops::Range<usize>| {
        asked.borrow_mut().push((run.start, run.end));
        (run.start == 3).then_some(1)
    };
    assert_eq!(pick_run(&[500, 1000, 200, 10, 10], 4, reaches), Some(0..5));
    assert_eq!(*asked.borrow(), vec![(3, 5)], "size took in the oldest file");
    // A plain run of the newest files takes in an older file it frees.
    assert_eq!(pick_run(&[1000, 4, 4, 4, 4], 4, |_| None), Some(1..5));
    assert_eq!(pick_run(&[1000, 4, 4, 4, 4], 4, |run| (run.start == 1).then_some(0)), Some(0..5));
}

fn sst_names(tree: &LsmTree) -> Vec<PathBuf> {
    tree.levels()
        .ssts
        .iter()
        .map(|s| s.path().to_path_buf())
        .collect()
}

/// The point of #28: new data no longer forces a rewrite of the big old
/// SST — tiered compaction merges the small new files among themselves.
#[test]
fn tiered_compaction_leaves_a_big_old_sst_alone() {
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = test_config(dir.path());
    cfg.memtable_flush_size = usize::MAX;
    cfg.compact_trigger_ssts = 4;
    let tree = LsmTree::open(cfg).unwrap();
    let big_val = vec![b'x'; 1000];
    for i in 0..2000u32 {
        put_kv(&tree, format!("big{i:05}").as_bytes(), &big_val);
    }
    tree.flush().unwrap();
    let big = sst_names(&tree);
    assert_eq!(big.len(), 1);
    for f in 0..4u32 {
        put_kv(&tree, format!("small{f}").as_bytes(), b"v");
        tree.flush().unwrap();
    }
    assert_eq!(tree.sst_count(), 5);
    tree.compact_tiered().unwrap();
    let after = sst_names(&tree);
    assert_eq!(after.len(), 2, "the four small SSTs merge into one");
    assert_eq!(after[0], big[0], "the big SST is untouched (same file)");
    let snap = tree.read_snapshot();
    for f in 0..4u32 {
        assert_eq!(
            tree.get_at(&snap, format!("small{f}").as_bytes())
                .unwrap()
                .as_deref(),
            Some(&b"v"[..])
        );
    }
    assert_eq!(
        tree.get_at(&snap, b"big00042").unwrap().as_deref(),
        Some(big_val.as_slice())
    );
}

/// A tombstone is dropped only when the merge is bottommost; above older
/// data it must survive, or the deleted value would reappear.
#[test]
fn tombstones_drop_only_in_a_bottommost_merge() {
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = test_config(dir.path());
    cfg.memtable_flush_size = usize::MAX;
    cfg.compact_trigger_ssts = 4;
    let tree = LsmTree::open(cfg).unwrap();
    // Big old SST holding the value.
    let filler = vec![b'f'; 1000];
    for i in 0..1000u32 {
        put_kv(&tree, format!("fill{i:05}").as_bytes(), &filler);
    }
    put_kv(&tree, b"victim", b"alive");
    tree.flush().unwrap();
    // Four small SSTs, one carrying the tombstone.
    del_k(&tree, b"victim");
    tree.flush().unwrap();
    for f in 0..3u32 {
        put_kv(&tree, format!("s{f}").as_bytes(), b"v");
        tree.flush().unwrap();
    }
    tree.compact_tiered().unwrap();
    assert_eq!(tree.sst_count(), 2, "small SSTs merged above the big one");
    let snap = tree.read_snapshot();
    assert_eq!(
        tree.get_at(&snap, b"victim").unwrap(),
        None,
        "tombstone kept"
    );
    let mut tomb = 0;
    tree.levels().ssts[1]
        .try_for_each_entry(|k, v| {
            if &k[..k.len() - 8] == b"victim" && v.is_none() {
                tomb += 1;
            }
        })
        .unwrap();
    assert_eq!(tomb, 1, "non-bottommost merge must keep the tombstone");

    // A full (bottommost) compaction removes both the value and the tombstone.
    tree.compact().unwrap();
    assert_eq!(tree.get_at(&tree.read_snapshot(), b"victim").unwrap(), None);
    let mut victim_entries = 0;
    tree.levels().ssts[0]
        .try_for_each_entry(|k, _| {
            if &k[..k.len() - 8] == b"victim" {
                victim_entries += 1;
            }
        })
        .unwrap();
    assert_eq!(victim_entries, 0);
    drop(tree);
    let reopened = LsmTree::open(test_config(dir.path())).unwrap();
    assert_eq!(
        reopened
            .get_at(&reopened.read_snapshot(), b"victim")
            .unwrap(),
        None
    );
}

/// A key that extends `K` with 0xFF bytes sorts BETWEEN K's tombstone and
/// K's older value. Version GC must still treat them as one key: drop the
/// older value (not re-emit it as a "new" key) when the tombstone goes.
#[test]
fn compaction_gc_groups_versions_split_by_an_interleaved_key() {
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = test_config(dir.path());
    cfg.memtable_flush_size = usize::MAX;
    let tree = LsmTree::open(cfg).unwrap();
    put_kv(&tree, b"K", b"old"); // version 1: inverted ..FE
    for i in 0..8u32 {
        put_kv(&tree, format!("pad{i}").as_bytes(), b"p");
    }
    del_k(&tree, b"K"); // version 10: inverted ..F5
    // K ‖ FF×7 ‖ F8 ‖ 'z' sorts between ..F5 and ..FE.
    let mut between = b"K".to_vec();
    between.extend_from_slice(&[0xFF; 7]);
    between.extend_from_slice(&[0xF8, b'z']);
    put_kv(&tree, &between, b"neighbor");
    tree.flush().unwrap();
    put_kv(&tree, b"other", b"o");
    tree.flush().unwrap();
    tree.compact().unwrap();
    let snap = tree.read_snapshot();
    assert_eq!(
        tree.get_at(&snap, b"K").unwrap(),
        None,
        "deleted K resurrected"
    );
    assert_eq!(
        tree.get_at(&snap, &between).unwrap().as_deref(),
        Some(&b"neighbor"[..])
    );
    let mut k_entries = 0;
    tree.levels().ssts[0]
        .try_for_each_entry(|k, _| {
            if &k[..k.len() - 8] == b"K" {
                k_entries += 1;
            }
        })
        .unwrap();
    assert_eq!(k_entries, 0, "bottommost merge leaves nothing of K");
}

/// Randomized model check: puts / deletes over a small key space with
/// prefix-related keys, interleaved flushes, tiered and full compactions
/// and reopens, against a BTreeMap.
#[test]
fn compaction_matches_a_model_under_random_workload() {
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    for compression in [SstCompression::None, SstCompression::Lz4] {
        let dir = tempfile::tempdir().unwrap();
        let mk_cfg = || {
            let mut cfg = test_config(dir.path());
            cfg.block_compression = compression;
            cfg.memtable_flush_size = usize::MAX;
            cfg.compact_trigger_ssts = 3;
            cfg.sync_on_commit = false; // 6000 commits; durability isn't under test
            cfg
        };
        let mut tree = LsmTree::open(mk_cfg()).unwrap();
        let keys: Vec<Vec<u8>> = (0..60u32)
            .map(|i| format!("k{}", i % 30).into_bytes())
            .chain((0..10u32).map(|i| {
                let mut k = format!("k{i}").into_bytes();
                k.extend_from_slice(&[0xFF; 7]);
                k.push(0xF0 + (i as u8));
                k
            }))
            .collect();
        let mut model: std::collections::BTreeMap<Vec<u8>, Vec<u8>> = Default::default();
        for step in 0..3000u32 {
            let k = &keys[(next() % keys.len() as u64) as usize];
            match next() % 10 {
                0..=5 => {
                    let v = format!("v{step}").into_bytes();
                    put_kv(&tree, k, &v);
                    model.insert(k.clone(), v);
                }
                6..=7 => {
                    del_k(&tree, k);
                    model.remove(k);
                }
                _ => {}
            }
            match step % 97 {
                13 | 41 | 70 => tree.flush().unwrap(),
                90 => {
                    tree.flush().unwrap();
                    tree.compact_tiered().unwrap();
                }
                _ => {}
            }
            if step % 1000 == 999 {
                if step == 1999 {
                    tree.compact().unwrap();
                }
                drop(tree);
                tree = LsmTree::open(mk_cfg()).unwrap();
            }
        }
        tree.flush().unwrap();
        tree.compact_tiered().unwrap();
        let snap = tree.read_snapshot();
        for k in &keys {
            assert_eq!(
                tree.get_at(&snap, k).unwrap().as_deref(),
                model.get(k).map(|v| v.as_slice()),
                "{compression:?} key {k:?}"
            );
        }
        tree.compact().unwrap();
        let snap = tree.read_snapshot();
        for k in &keys {
            assert_eq!(
                tree.get_at(&snap, k).unwrap().as_deref(),
                model.get(k).map(|v| v.as_slice()),
                "{compression:?} after full compaction, key {k:?}"
            );
        }
    }
}
