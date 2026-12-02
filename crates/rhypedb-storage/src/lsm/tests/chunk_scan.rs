//! Resumable chunked range scans (`scan_chunk_raw`) and multi-version keys straddling block boundaries.

use super::*;

// --- scan_chunk_raw (resumable chunked range scan) -------------------

// A test key under prefix `P:` whose 8-byte BE suffix == `id`, so
// lexicographic order matches numeric order (like real object keys).
fn ckey(id: u64) -> Bytes {
    let mut k = b"P:".to_vec();
    k.extend_from_slice(&id.to_be_bytes());
    Bytes::from(k)
}

fn ckey_id(k: &[u8]) -> u64 {
    u64::from_be_bytes(k[k.len() - 8..].try_into().unwrap())
}

// Drive scan_chunk_raw to completion exactly as the migration worker
// does: advance the cursor to `high_water`, stop on `!more` or an empty
// range. Returns every live id seen, in scan order.
fn collect_via_chunks(tree: &LsmTree, chunk_size: usize) -> Vec<u64> {
    let prefix = b"P:";
    let mut out = Vec::new();
    let mut cursor: Option<u64> = None;
    loop {
        let start = match cursor {
            None => Bytes::from(prefix.to_vec()),
            Some(c) => ckey(c + 1),
        };
        let snap = tree.txn_manager().current_version();
        let chunk = tree
            .scan_chunk_raw(snap, prefix, &start, chunk_size)
            .unwrap();
        let Some(hw) = chunk.high_water.clone() else {
            break;
        };
        for (k, _v) in &chunk.live {
            out.push(ckey_id(k));
        }
        cursor = Some(ckey_id(&hw));
        if !chunk.more {
            break;
        }
    }
    out
}

// A chunked scan resumes at `high_water ‖ \0`. While the keys are still in a
// memtable (no flush), the resume must not re-read the high-water key itself:
// `hw ‖ version` sorts after the `hw\0` seek point.
#[test]
fn scan_chunk_raw_resume_in_memtable_never_rereads_the_high_water_key() {
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(LsmConfig {
        memtable_flush_size: 64 * 1024 * 1024, // keep everything in the memtable
        ..test_config(dir.path())
    })
    .unwrap();
    for id in 0..50u64 {
        let mut txn = tree.begin_txn();
        tree.put(&mut txn, &ckey(id), Bytes::from("v")).unwrap();
        tree.commit(&mut txn).unwrap();
    }
    for chunk in [1usize, 3, 7] {
        let got = collect_via_raw_resume(&tree, chunk);
        assert_eq!(got, (0..50).collect::<Vec<u64>>(), "chunk size {chunk}");
    }
}

/// Resume exactly as the full-text postings scan does: `start = high_water ‖ \0`.
fn collect_via_raw_resume(tree: &LsmTree, chunk_size: usize) -> Vec<u64> {
    let prefix = b"P:";
    let mut out = Vec::new();
    let mut start = Bytes::from(prefix.to_vec());
    for _ in 0..10_000 {
        let snap = tree.txn_manager().current_version();
        let chunk = tree
            .scan_chunk_raw(snap, prefix, &start, chunk_size)
            .unwrap();
        out.extend(chunk.live.iter().map(|(k, _)| ckey_id(k)));
        match chunk.high_water {
            Some(hw) if chunk.more => {
                let mut next = hw.to_vec();
                next.push(0);
                start = Bytes::from(next);
            }
            _ => return out,
        }
    }
    panic!("resumed scan did not terminate");
}

// The load-bearing correctness property: a run of tombstones LONGER than
// the chunk size must not strand the live keys beyond it. A caller that
// resumed from the last LIVE key a one-shot bounded window returned would
// land its cursor inside the run, get an empty window, and wrongly
// conclude end-of-range. scan_chunk_raw's tombstone-inclusive high_water
// walks straight through.
#[test]
fn scan_chunk_raw_walks_through_long_tombstone_run() {
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();

    for id in 0..100u64 {
        let mut txn = tree.begin_txn();
        tree.put(&mut txn, &ckey(id), Bytes::from("v")).unwrap();
        tree.commit(&mut txn).unwrap();
    }
    // Delete a contiguous run of 50 (ids 20..70) — far longer than the
    // chunk size of 8.
    for id in 20..70u64 {
        let mut txn = tree.begin_txn();
        tree.delete(&mut txn, &ckey(id)).unwrap();
        tree.commit(&mut txn).unwrap();
    }

    // `visited` counts the tombstones a chunk walks, so a budgeted caller
    // pays for a run that yields no live rows.
    let snap = tree.txn_manager().current_version();
    let run = tree.scan_chunk_raw(snap, b"P:", &ckey(20), 8).unwrap();
    assert!(run.live.is_empty());
    assert_eq!(run.visited, 8);

    let got = collect_via_chunks(&tree, 8);
    let expected: Vec<u64> = (0..20).chain(70..100).collect();
    assert_eq!(got, expected, "long tombstone run stranded live keys");
}

// Validates the `more` signal across MULTIPLE sources that each stay
// UNDER the cap but together overflow it. A naive `more = any source
// saturated` would report exhaustion after the first chunk and drop the
// overflow; the correct `more = saturated || merged_len > cap` continues.
#[test]
fn scan_chunk_raw_more_reflects_cross_source_overflow() {
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();

    // Even ids -> flushed to an SST.
    for id in [0u64, 2, 4, 6, 8] {
        let mut txn = tree.begin_txn();
        tree.put(&mut txn, &ckey(id), Bytes::from("v")).unwrap();
        tree.commit(&mut txn).unwrap();
    }
    tree.flush().unwrap();
    // Odd ids -> live in the active memtable.
    for id in [1u64, 3, 5, 7, 9] {
        let mut txn = tree.begin_txn();
        tree.put(&mut txn, &ckey(id), Bytes::from("v")).unwrap();
        tree.commit(&mut txn).unwrap();
    }

    // cap 8: SST returns 5 (<8), memtable returns 5 (<8) — neither
    // saturates — but merged is 10 distinct > 8, so the first chunk MUST
    // set more=true.
    let snap = tree.txn_manager().current_version();
    let first = tree.scan_chunk_raw(snap, b"P:", b"P:", 8).unwrap();
    assert_eq!(first.live.len(), 8);
    assert!(first.more, "cross-source overflow must report more=true");

    let got = collect_via_chunks(&tree, 8);
    assert_eq!(got, (0..10).collect::<Vec<_>>());
}

// Regression: a multi-version user key whose two versions STRADDLE a
// sparse-index block boundary (ENTRIES_PER_BLOCK = 16) must point-read
// the LATEST after a flush. We place 15 single-version keys (SST entries
// 0..14) ahead of the target, so the target's two versions land at
// entries 15 (newest) and 16 (oldest) — across the block boundary. The
// old `get_versioned` seek (largest internal key) landed on block 1,
// started its scan at the OLD version, and returned it — a stale-read
// data-loss bug the chunked field-type migration surfaced.
#[test]
fn flush_of_multi_version_key_straddling_block_boundary_reads_latest() {
    let dir = tempfile::tempdir().unwrap();
    let target = b"B:target";
    {
        let tree = LsmTree::open(test_config(dir.path())).unwrap();
        // 15 keys sorting BEFORE the target -> SST entries 0..14.
        for i in 0..15u64 {
            let mut t = tree.begin_txn();
            tree.put(&mut t, format!("A:{i:06}").as_bytes(), Bytes::from("a"))
                .unwrap();
            tree.commit(&mut t).unwrap();
        }
        // Target, two versions -> entries 15 (v2, newest) and 16 (v1).
        let mut t = tree.begin_txn();
        tree.put(&mut t, target, Bytes::from("v1")).unwrap();
        tree.commit(&mut t).unwrap();
        let mut t = tree.begin_txn();
        tree.put(&mut t, target, Bytes::from("v2")).unwrap();
        tree.commit(&mut t).unwrap();
        // A few keys sorting AFTER, so the target isn't the last entry.
        for i in 0..5u64 {
            let mut t = tree.begin_txn();
            tree.put(&mut t, format!("C:{i:06}").as_bytes(), Bytes::from("c"))
                .unwrap();
            tree.commit(&mut t).unwrap();
        }
        tree.flush().unwrap();
    }
    let tree = LsmTree::open(test_config(dir.path())).unwrap();
    assert_eq!(
        tree.get_at(tree.read_snapshot(), target).unwrap(),
        Some(Bytes::from("v2")),
        "straddling multi-version key read the STALE version"
    );
}

// Same straddle as above, but through the BATCHED point-lookup path
// (`multi_get_at` -> SstReader::multi_get_versioned). The seek
// there had the identical lowest-version seed bug; `get_many` /
// traversals must agree with `get`.
#[test]
fn multi_get_of_multi_version_key_straddling_block_boundary_reads_latest() {
    let dir = tempfile::tempdir().unwrap();
    let target: &[u8] = b"B:target";
    {
        let tree = LsmTree::open(test_config(dir.path())).unwrap();
        for i in 0..15u64 {
            let mut t = tree.begin_txn();
            tree.put(&mut t, format!("A:{i:06}").as_bytes(), Bytes::from("a"))
                .unwrap();
            tree.commit(&mut t).unwrap();
        }
        let mut t = tree.begin_txn();
        tree.put(&mut t, target, Bytes::from("v1")).unwrap();
        tree.commit(&mut t).unwrap();
        let mut t = tree.begin_txn();
        tree.put(&mut t, target, Bytes::from("v2")).unwrap();
        tree.commit(&mut t).unwrap();
        for i in 0..5u64 {
            let mut t = tree.begin_txn();
            tree.put(&mut t, format!("C:{i:06}").as_bytes(), Bytes::from("c"))
                .unwrap();
            tree.commit(&mut t).unwrap();
        }
        tree.flush().unwrap();
    }
    let tree = LsmTree::open(test_config(dir.path())).unwrap();
    let snap = tree.read_snapshot();
    let got = tree.multi_get_at(snap, &[target]).unwrap();
    assert_eq!(
        got,
        vec![Some(Bytes::from("v2"))],
        "batched multi_get returned the STALE version (must match get_at)"
    );
    // Differential: both paths agree.
    assert_eq!(got[0], tree.get_at(snap, target).unwrap());
}

// An empty range yields high_water=None (the worker's terminal signal).
#[test]
fn scan_chunk_raw_empty_range_high_water_none() {
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();
    let snap = tree.txn_manager().current_version();
    let chunk = tree.scan_chunk_raw(snap, b"P:", b"P:", 8).unwrap();
    assert!(chunk.live.is_empty());
    assert!(chunk.high_water.is_none());
    assert!(!chunk.more);
}
