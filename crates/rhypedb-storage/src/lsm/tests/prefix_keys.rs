//! Batched reads over keys that are not prefix-free (GH #143).
//!
//! An SST's entries sort by internal key, `user_key ‖ !version`, so the user
//! keys of its first and last entries are not its smallest and largest: `a:b`
//! sorts before `a`, and a key that extends `k` with 0xFF bytes can sort
//! between two versions of `k`. The batched reads used to skip a file by
//! comparing user keys against those two entries, and so skipped files that
//! held the key or prefix sought. Every key here is read with `get_at` or
//! `scan_prefix_at` too, which never had the bug, as the reference.

use super::*;

fn b(s: &[u8]) -> Bytes {
    Bytes::copy_from_slice(s)
}

/// Each key alone through `multi_get_at` (so no other needle keeps the file
/// in play), then all of them in one batch, against `get_at`.
fn assert_multi_get(tree: &LsmTree, keys: &[&[u8]]) {
    let s = tree.read_snapshot();
    let want: Vec<Option<Bytes>> = keys.iter().map(|k| tree.get_at(&s, k).unwrap()).collect();
    assert!(want.iter().all(Option::is_some), "every key is stored: {want:?}");
    for (key, want) in keys.iter().zip(&want) {
        assert_eq!(tree.multi_get_at(&s, &[key]).unwrap(), vec![want.clone()], "multi_get_at {key:?}");
    }
    assert_eq!(tree.multi_get_at(&s, keys).unwrap(), want, "multi_get_at of the batch");
}

/// Each prefix alone through `multi_scan_prefix_at`, then all of them in one
/// batch, against `scan_prefix_at`.
fn assert_multi_scan(tree: &LsmTree, prefixes: &[&[u8]]) {
    let s = tree.read_snapshot();
    let want: Vec<Vec<(Bytes, Bytes)>> = prefixes.iter().map(|p| tree.scan_prefix_at(&s, p).unwrap()).collect();
    assert!(want.iter().all(|rows| !rows.is_empty()), "every prefix has rows: {want:?}");
    for (prefix, want) in prefixes.iter().zip(&want) {
        assert_eq!(tree.multi_scan_prefix_at(&s, &[prefix]).unwrap(), vec![want.clone()], "multi_scan {prefix:?}");
    }
    assert_eq!(tree.multi_scan_prefix_at(&s, prefixes).unwrap(), want, "multi_scan of the batch");
}

#[test]
fn batched_reads_find_a_key_that_prefixes_another() {
    // The issue's reproduction, as filed.
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();
    put_kv(&tree, b"a", b"1");
    put_kv(&tree, b"a:b", b"2");
    tree.flush().unwrap();
    let s = tree.read_snapshot();
    assert_eq!(tree.get_at(&s, b"a").unwrap(), Some(Bytes::from("1")));
    assert_eq!(tree.multi_get_at(&s, &[b"a"]).unwrap(), vec![Some(Bytes::from("1"))]);
    assert_eq!(
        tree.multi_scan_prefix_at(&s, &[b"a:"]).unwrap(),
        vec![vec![(Bytes::from("a:b"), Bytes::from("2"))]]
    );
}

#[test]
fn a_prefix_key_in_the_first_middle_and_last_sst() {
    // Three files, oldest first. In the first the pair opens the file (its
    // first entry is `a:b`, which hides `a`), in the middle one it is all of
    // the file, and in the last it closes the file (its last entry is `z`,
    // which hides `z:b`).
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();
    for (key, value) in [(&b"a"[..], &b"a"[..]), (b"a:b", b"a:b"), (b"b1", b"b1"), (b"b2", b"b2")] {
        put_kv(&tree, key, value);
    }
    tree.flush().unwrap();
    put_kv(&tree, b"m", b"m");
    put_kv(&tree, b"m:b", b"m:b");
    tree.flush().unwrap();
    for (key, value) in [(&b"y1"[..], &b"y1"[..]), (b"y2", b"y2"), (b"z", b"z"), (b"z:b", b"z:b")] {
        put_kv(&tree, key, value);
    }
    tree.flush().unwrap();
    assert_eq!(sst_files(dir.path()).len(), 3);

    assert_multi_get(&tree, &[b"a", b"a:b", b"m", b"m:b", b"z", b"z:b"]);
    assert_multi_scan(&tree, &[b"a:", b"m:", b"z:"]);
    // A prefix equal to the shorter key matches both.
    assert_multi_scan(&tree, &[b"a", b"m", b"z"]);
}

#[test]
fn a_key_extended_with_ff_bytes_sorts_among_its_versions() {
    // `k` at two versions, then `k ‖ !v2`: its entry sorts after `k`'s newer
    // version and before its older one, so the file's first and last entries
    // are both `k`'s, and the extension is past `k` in user order.
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();
    put_kv(&tree, b"k", b"old");
    put_kv(&tree, b"k", b"new");
    let newer = tree.read_snapshot().version();
    let extension = [&b"k"[..], &(!newer).to_be_bytes()].concat();
    put_kv(&tree, &extension, b"ext");
    tree.flush().unwrap();

    let s = tree.read_snapshot();
    assert_eq!(tree.get_at(&s, b"k").unwrap(), Some(Bytes::from("new")));
    assert_eq!(tree.get_at(&s, &extension).unwrap(), Some(Bytes::from("ext")));
    assert_multi_get(&tree, &[b"k", &extension]);
    assert_multi_scan(&tree, &[&extension]);
    // Not asserted here: a scan of `k` itself returns `k` twice, its stale
    // version too, because the walk's one-key dedup assumes a key's versions
    // are adjacent. That is the scan walk, not the bounds check this file
    // tests; reported apart from GH #143.
}

#[test]
fn several_versions_of_a_key_that_prefixes_another() {
    // Every version of `a` sorts after `a:b`, and the old ones stay visible to
    // an old snapshot.
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();
    put_kv(&tree, b"a", b"1");
    let old = tree.read_snapshot();
    put_kv(&tree, b"a", b"2");
    put_kv(&tree, b"a", b"3");
    put_kv(&tree, b"a:b", b"x");
    tree.flush().unwrap();

    assert_multi_get(&tree, &[b"a", b"a:b"]);
    assert_eq!(tree.multi_get_at(&old, &[b"a"]).unwrap(), vec![Some(Bytes::from("1"))]);
    assert_multi_scan(&tree, &[b"a:"]);
}

#[test]
fn the_empty_key_and_one_byte_keys() {
    // The empty key prefixes every other: its entries come last in the file.
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();
    put_kv(&tree, b"", b"empty");
    put_kv(&tree, b"a", b"a");
    put_kv(&tree, b"b", b"b");
    tree.flush().unwrap();

    assert_multi_get(&tree, &[b"", b"a", b"b"]);
    assert_multi_scan(&tree, &[b"a", b"b"]);
    let s = tree.read_snapshot();
    assert_eq!(
        tree.multi_scan_prefix_at(&s, &[b""]).unwrap(),
        vec![vec![(b(b""), b(b"empty")), (b(b"a"), b(b"a")), (b(b"b"), b(b"b"))]]
    );
}
