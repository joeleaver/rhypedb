//! Online snapshots, prefix-related user keys, the newest-wins merge and live object ids.

use super::*;
use crate::lsm::merge::merge_layers_newest_wins;

#[test]
fn snapshot_to_roundtrip_reopens_with_same_data() {
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();

    // Mix flushed (in an SST) + unflushed (only WAL/memtable) data so the
    // snapshot's flush-first step is exercised.
    let mut txn = tree.begin_txn();
    tree.put(&mut txn, b"k:a", Bytes::from_static(b"va"))
        .unwrap();
    tree.put(&mut txn, b"k:b", Bytes::from_static(b"vb"))
        .unwrap();
    tree.commit(&mut txn).unwrap();
    tree.flush().unwrap(); // a + b now durable in an SST
    let mut txn = tree.begin_txn();
    tree.put(&mut txn, b"k:c", Bytes::from_static(b"vc"))
        .unwrap();
    tree.commit(&mut txn).unwrap(); // c only in the WAL/memtable

    // Snapshot to a fresh dir (same filesystem → hard-links).
    let snap_dir = tempfile::tempdir().unwrap();
    let manifest = tree.snapshot_to(snap_dir.path()).unwrap();
    assert!(
        !manifest.sst_names.is_empty(),
        "snapshot must capture at least one SST"
    );

    // Reopening the snapshot yields ALL committed data, incl. the row that
    // was only in the WAL at snapshot time (snapshot_to flushes first).
    let restored = LsmTree::open(test_config(snap_dir.path())).unwrap();
    let s = restored.read_snapshot();
    assert_eq!(
        restored.get_at(s, b"k:a").unwrap().as_deref(),
        Some(&b"va"[..])
    );
    assert_eq!(
        restored.get_at(s, b"k:b").unwrap().as_deref(),
        Some(&b"vb"[..])
    );
    assert_eq!(
        restored.get_at(s, b"k:c").unwrap().as_deref(),
        Some(&b"vc"[..])
    );
}

#[test]
fn snapshot_is_independent_point_in_time() {
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();
    let mut txn = tree.begin_txn();
    tree.put(&mut txn, b"k:1", Bytes::from_static(b"before"))
        .unwrap();
    tree.commit(&mut txn).unwrap();

    let snap_dir = tempfile::tempdir().unwrap();
    tree.snapshot_to(snap_dir.path()).unwrap();

    // Keep writing to the ORIGINAL after the snapshot, then churn the SST
    // set with a compaction (which unlinks the old source SSTs the snapshot
    // hard-linked — the linked inodes must survive).
    let mut txn = tree.begin_txn();
    tree.put(&mut txn, b"k:2", Bytes::from_static(b"after"))
        .unwrap();
    tree.commit(&mut txn).unwrap();
    tree.flush().unwrap();
    tree.compact().unwrap();

    // The snapshot is a frozen point-in-time: k:1 present, post-snapshot
    // k:2 absent, and the compaction of the original did not corrupt it.
    let restored = LsmTree::open(test_config(snap_dir.path())).unwrap();
    let s = restored.read_snapshot();
    assert_eq!(
        restored.get_at(s, b"k:1").unwrap().as_deref(),
        Some(&b"before"[..])
    );
    assert_eq!(
        restored.get_at(s, b"k:2").unwrap(),
        None,
        "a write made AFTER the snapshot must not appear in it"
    );
}

// --- GH #27: point reads of a user key that is a PREFIX of another -------
//
// Internal keys are `user_key ‖ !version` compared as raw bytes, so a
// LONGER user key sorts BEFORE a shorter key it extends whenever its next
// byte is below the inverted version's first byte (0xFF for any real
// version): `a10‖…` < `a1‖ff…`. A point read that seeks to the start of
// `a1` and treats "first different user key" as "past it" sees `a10` and
// misses `a1`. And a key that extends `a1` with 0xFF bytes can sort IN
// BETWEEN `a1`'s versions. Every point-read path (memtable, SST single and
// batch, both SST formats) must find exactly the right version anyway.

/// `a1`, plus keys that extend it: `a10`, `a1\0`, and two keys whose next
/// bytes are 0xFF so they interleave with `a1`'s own versions.
fn prefix_family() -> Vec<Vec<u8>> {
    let mut ff_short = b"a1".to_vec();
    ff_short.extend_from_slice(&[0xFF; 7]); // interleaves with a1's versions
    let mut ff_long = b"a1".to_vec();
    ff_long.extend_from_slice(&[0xFF; 9]);
    // `a1` is written first: its v1 is a tiny version (inverted: FF×7 FE-ish)
    // and its v2 comes after one commit per key (inverted: FF×7 F6-ish). This
    // key's bytes after `a1` (FF×7 FA …) sort strictly BETWEEN a1's two
    // versions in the SST, splitting them.
    let mut ff_between = b"a1".to_vec();
    ff_between.extend_from_slice(&[0xFF; 7]);
    ff_between.extend_from_slice(&[0xFA, b'z']);
    vec![
        ff_between,
        b"a1".to_vec(),
        b"a10".to_vec(),
        b"a1\0".to_vec(),
        b"a100".to_vec(),
        ff_short,
        ff_long,
        b"a".to_vec(),
    ]
}

/// Writes v1 of every key, then v2 of every key, recording the snapshot
/// between them. Returns (snapshot after v1, snapshot after v2).
fn write_prefix_family(tree: &LsmTree, keys: &[Vec<u8>]) -> (u64, u64) {
    for k in keys {
        let mut txn = tree.begin_txn();
        let mut v = b"v1:".to_vec();
        v.extend_from_slice(k);
        tree.put(&mut txn, k, Bytes::from(v)).unwrap();
        tree.commit(&mut txn).unwrap();
    }
    let s1 = tree.read_snapshot();
    for k in keys {
        let mut txn = tree.begin_txn();
        let mut v = b"v2:".to_vec();
        v.extend_from_slice(k);
        tree.put(&mut txn, k, Bytes::from(v)).unwrap();
        tree.commit(&mut txn).unwrap();
    }
    (s1, tree.read_snapshot())
}

fn expect_family(tree: &LsmTree, keys: &[Vec<u8>], snap: u64, tag: &str, ctx: &str) {
    let refs: Vec<&[u8]> = keys.iter().map(|k| k.as_slice()).collect();
    let batch = tree.multi_get_at(snap, &refs).unwrap();
    for (i, k) in keys.iter().enumerate() {
        let mut want = tag.as_bytes().to_vec();
        want.extend_from_slice(k);
        let got = tree.get_at(snap, k).unwrap();
        assert_eq!(
            got.as_deref(),
            Some(want.as_slice()),
            "{ctx}: get_at({k:?}) at snapshot {snap}"
        );
        assert_eq!(
            batch[i].as_deref(),
            Some(want.as_slice()),
            "{ctx}: multi_get_at[{k:?}] at snapshot {snap}"
        );
    }
    // A key nobody wrote, sitting inside the family's range, stays a miss.
    assert_eq!(
        tree.get_at(snap, b"a11").unwrap(),
        None,
        "{ctx}: a11 must miss"
    );
}

fn check_prefix_family(compression: SstCompression) {
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = test_config(dir.path());
    cfg.block_compression = compression;
    cfg.memtable_flush_size = usize::MAX; // flush only when told to
    let tree = LsmTree::open(cfg).unwrap();
    let keys = prefix_family();
    let (s1, s2) = write_prefix_family(&tree, &keys);

    expect_family(&tree, &keys, s1, "v1:", "memtable");
    expect_family(&tree, &keys, s2, "v2:", "memtable");

    tree.flush().unwrap();
    expect_family(&tree, &keys, s1, "v1:", "one SST");
    expect_family(&tree, &keys, s2, "v2:", "one SST");

    // Pin s2 with a live transaction so compaction must keep the versions
    // it sees (unpinned old versions are legitimately GC'd).
    let pin = tree.begin_txn();
    assert_eq!(pin.snapshot(), s2);
    // Reverse order of writes into a second SST, then merge both.
    let rev: Vec<Vec<u8>> = keys.iter().rev().cloned().collect();
    let (_, s3) = write_prefix_family(&tree, &rev);
    tree.flush().unwrap();
    expect_family(&tree, &keys, s2, "v2:", "two SSTs, old snapshot");
    expect_family(&tree, &keys, s3, "v2:", "two SSTs");
    tree.compact().unwrap();
    expect_family(&tree, &keys, s2, "v2:", "compacted, old snapshot");
    expect_family(&tree, &keys, s3, "v2:", "compacted");
    drop(pin);
    drop(tree);

    let mut cfg = test_config(dir.path());
    cfg.block_compression = compression;
    let reopened = LsmTree::open(cfg).unwrap();
    expect_family(
        &reopened,
        &keys,
        reopened.read_snapshot(),
        "v2:",
        "reopened",
    );
}

#[test]
fn point_reads_find_a_key_that_is_a_prefix_of_another_uncompressed() {
    check_prefix_family(SstCompression::None);
}

#[test]
fn point_reads_find_a_key_that_is_a_prefix_of_another_lz4() {
    check_prefix_family(SstCompression::Lz4);
}

/// Many keys per family so the v5 batch cursor crosses sparse-index
/// blocks while the needles (sorted by user key) disagree with the
/// on-disk (internal-key) order.
#[test]
fn multi_get_at_prefix_families_across_blocks() {
    for compression in [SstCompression::None, SstCompression::Lz4] {
        let dir = tempfile::tempdir().unwrap();
        let mut cfg = test_config(dir.path());
        cfg.block_compression = compression;
        cfg.memtable_flush_size = usize::MAX;
        let tree = LsmTree::open(cfg).unwrap();
        let mut keys: Vec<Vec<u8>> = Vec::new();
        for i in 0..300u32 {
            keys.push(format!("k{i}").into_bytes()); // k1 ⊂ k10 ⊂ k100 …
        }
        let mut txn = tree.begin_txn();
        for k in &keys {
            tree.put(&mut txn, k, Bytes::from(k.clone())).unwrap();
        }
        tree.commit(&mut txn).unwrap();
        tree.flush().unwrap();
        let snap = tree.read_snapshot();
        let mut probe = keys.clone();
        probe.push(b"k".to_vec()); // misses
        probe.push(b"k1000".to_vec());
        let refs: Vec<&[u8]> = probe.iter().map(|k| k.as_slice()).collect();
        let got = tree.multi_get_at(snap, &refs).unwrap();
        for (i, k) in probe.iter().enumerate() {
            let want = if i < keys.len() {
                Some(k.as_slice())
            } else {
                None
            };
            assert_eq!(got[i].as_deref(), want, "{compression:?} multi_get {k:?}");
            assert_eq!(
                tree.get_at(snap, k).unwrap().as_deref(),
                want,
                "{compression:?} get {k:?}"
            );
        }
    }
}

// --- Scan order with prefix-related user keys ---------------------------

fn prefix_related_tree(flush: bool) -> (tempfile::TempDir, Arc<LsmTree>) {
    let dir = tempfile::tempdir().unwrap();
    let mut cfg = test_config(dir.path());
    cfg.memtable_flush_size = usize::MAX;
    let tree = LsmTree::open(cfg).unwrap();
    // Written in a scrambled order; internal (raw-byte) order of these is
    // a10, a1\0, a1, a — the reverse of user order for each prefix chain.
    for k in [&b"p:a1"[..], b"p:a", b"p:a10", b"p:a1\0", b"p:b"] {
        put_kv(&tree, k, k);
    }
    if flush {
        tree.flush().unwrap();
    }
    (dir, tree)
}

/// The k-way merge against the `BTreeMap` overwrite-merge it replaced,
/// over random runs: overlapping keys, tombstones, prefix-related keys
/// (runs out of user-key order), empty runs, one run, many runs.
#[test]
fn merge_layers_matches_a_btreemap_overwrite_merge() {
    let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let alphabet: [&[u8]; 6] = [b"a", b"a1", b"a1\0", b"a10", b"b", b"ba"];
    for case in 0..2_000 {
        let n_layers = (next() % 7) as usize;
        let mut layers: Vec<Vec<(Bytes, Option<Bytes>)>> = Vec::new();
        for rank in 0..n_layers {
            let mut keys: Vec<Vec<u8>> = Vec::new();
            for _ in 0..(next() % 12) {
                let mut k = b"p:".to_vec();
                k.extend_from_slice(alphabet[(next() % 6) as usize]);
                k.push((next() % 4) as u8 + b'0');
                if next() % 3 == 0 {
                    // Sometimes a key that is a prefix of others.
                    k.pop();
                }
                keys.push(k);
            }
            keys.sort();
            keys.dedup();
            if next() % 4 == 0 {
                // A source's scan order may differ from user-key order.
                keys.reverse();
            }
            let run = keys
                .into_iter()
                .map(|k| {
                    let v = (next() % 4 != 0).then(|| Bytes::from(format!("{case}-{rank}")));
                    (Bytes::from(k), v)
                })
                .collect();
            layers.push(run);
        }
        let mut reference: std::collections::BTreeMap<Bytes, Option<Bytes>> =
            std::collections::BTreeMap::new();
        for run in &layers {
            for (k, v) in run {
                reference.insert(k.clone(), v.clone());
            }
        }
        let want: Vec<(Bytes, Bytes)> = reference
            .into_iter()
            .filter_map(|(k, v)| v.map(|v| (k, v)))
            .collect();
        assert_eq!(merge_layers_newest_wins(layers), want, "case {case}");
    }
}

/// Unbounded scans merge layers by USER key (re-sorting a source run that
/// is in internal-key order), so they return true user-key order even
/// where internal order differs.
#[test]
fn unbounded_scans_return_user_key_order_for_prefix_related_keys() {
    for flush in [false, true] {
        let (_dir, tree) = prefix_related_tree(flush);
        let got: Vec<Vec<u8>> = tree
            .scan_prefix_at(tree.read_snapshot(), b"p:")
            .unwrap()
            .into_iter()
            .map(|(k, _)| k.to_vec())
            .collect();
        let want: Vec<Vec<u8>> = [&b"p:a"[..], b"p:a1", b"p:a1\0", b"p:a10", b"p:b"]
            .iter()
            .map(|k| k.to_vec())
            .collect();
        assert_eq!(got, want, "flush={flush}");
    }
}

/// The bounded scans' prefix-free requirement is enforced in debug builds:
/// a chunked walk over prefix-related keys fails loudly instead of
/// silently skipping rows.
#[test]
#[cfg(debug_assertions)]
#[should_panic(expected = "not prefix-free")]
fn bounded_scan_over_prefix_related_keys_trips_the_debug_guard() {
    let (_dir, tree) = prefix_related_tree(true);
    let _ = tree.scan_chunk_raw(tree.read_snapshot(), b"p:", b"p:", 10);
}

/// `live_object_ids` against a full scan of the object keyspace, over
/// random histories of object puts/deletes (and non-object keys around
/// them) with flushes, compactions and reopens — including reopens after
/// rewriting some SSTs into the two older formats (no meta block; meta
/// block without the id section), which must be walked instead. The census's
/// high-water is checked against every object id ever written, deleted ones
/// included.
#[test]
fn live_object_ids_matches_a_full_object_scan() {
    use crate::key::KeyBuilder;
    use std::collections::{BTreeMap, BTreeSet};

    fn scan_live(tree: &LsmTree) -> BTreeMap<u64, BTreeSet<u64>> {
        let prefix = [crate::key::KeyPrefix::Object as u8, crate::key::SEPARATOR];
        let mut out: BTreeMap<u64, BTreeSet<u64>> = BTreeMap::new();
        for (k, _) in tree.scan_prefix_at(tree.read_snapshot(), &prefix).unwrap() {
            let (t, id) = crate::idsum::object_key_ids(&k).expect("object key");
            out.entry(t).or_default().insert(id);
        }
        out
    }
    fn summarized(tree: &LsmTree) -> BTreeMap<u64, BTreeSet<u64>> {
        tree.live_object_ids()
            .unwrap()
            .into_iter()
            .map(|(t, ids)| (t, ids.iter().collect()))
            .collect()
    }

    for seed in 1..=10u64 {
        let mut rng = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mut next = move |n: u64| {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng % n
        };
        let dir = tempfile::tempdir().unwrap();
        let config = || {
            let mut c = test_config(dir.path());
            c.sync_on_commit = false; // durability isn't under test; fsync dominates
            if seed % 2 == 0 {
                c.block_compression = SstCompression::None;
            }
            c
        };
        let mut tree = LsmTree::open(config()).unwrap();
        let mut model: BTreeMap<u64, BTreeSet<u64>> = BTreeMap::new();
        // The highest object id ever written, put or delete: what the
        // census's high-water must report however compaction, reopens and
        // older SST formats have reshaped the files (GH #115).
        let mut high_water: Option<u64> = None;
        let mut reopens = 0;
        let mut step = 0u32;
        for _ in 0..400 {
            let op = next(100);
            let structural = op >= 85;
            match op {
                0..=44 => {
                    // One txn of 1-4 object writes, maybe with a neighbour key.
                    let mut txn = tree.begin_txn();
                    for _ in 0..1 + next(4) {
                        let (t, id) = (1 + next(3), next(40));
                        let key = KeyBuilder::object(t, id);
                        high_water = high_water.max(Some(id));
                        if next(3) == 0 {
                            tree.delete(&mut txn, &key).unwrap();
                            model.entry(t).or_default().remove(&id);
                        } else {
                            let v = vec![b'x'; next(300) as usize];
                            tree.put(&mut txn, &key, Bytes::from(v)).unwrap();
                            model.entry(t).or_default().insert(id);
                        }
                    }
                    if next(2) == 0 {
                        let edge = KeyBuilder::edge(next(40), 1, next(40));
                        tree.put(&mut txn, &edge, Bytes::from_static(b"e")).unwrap();
                    }
                    tree.commit(&mut txn).unwrap();
                }
                45..=84 => {
                    // Keys of the neighbouring keyspaces, sharing ids and type ids
                    // with the objects (`o:` itself only ever holds object keys).
                    let mut txn = tree.begin_txn();
                    let (t, id) = (1 + next(3), next(40));
                    tree.put(
                        &mut txn,
                        &KeyBuilder::object_version(t, id),
                        Bytes::from_static(b"g"),
                    )
                    .unwrap();
                    tree.put(
                        &mut txn,
                        &KeyBuilder::reverse_edge(id, t, next(40)),
                        Bytes::from_static(b"r"),
                    )
                    .unwrap();
                    if next(4) == 0 {
                        tree.delete(&mut txn, &KeyBuilder::edge(id, 1, next(40)))
                            .unwrap();
                    }
                    tree.commit(&mut txn).unwrap();
                }
                85..=92 => tree.flush().unwrap(),
                93..=95 => tree.compact().unwrap(),
                _ => {
                    tree.flush().unwrap();
                    drop(tree);
                    reopens += 1;
                    let ssts: Vec<_> = std::fs::read_dir(dir.path().join("sst"))
                        .unwrap()
                        .map(|e| e.unwrap().path())
                        .filter(|p| p.extension().is_some_and(|e| e == "sst"))
                        .collect();
                    for p in &ssts {
                        let header = std::fs::read(p).unwrap();
                        let version = u32::from_be_bytes(header[4..8].try_into().unwrap());
                        if version < 7 {
                            continue; // already rewritten as a pre-meta file
                        }
                        match next(4) {
                            0 => crate::sst::legacy::strip_meta_to_legacy(p),
                            1 => crate::sst::legacy::drop_object_id_section(p),
                            _ => {}
                        }
                    }
                    tree = LsmTree::open(config()).unwrap();
                }
            }
            model.retain(|_, ids| !ids.is_empty());
            step += 1;
            if structural || step.is_multiple_of(20) {
                assert_eq!(scan_live(&tree), model, "seed {seed}: scan vs model");
                assert_eq!(summarized(&tree), model, "seed {seed}: summaries vs model");
                assert_eq!(
                    tree.object_id_census().unwrap().high_water,
                    high_water,
                    "seed {seed}: high-water vs every id written"
                );
            }
        }
        assert!(reopens > 0, "seed {seed} never reopened");
    }
}
