//! Statement-level read-your-own-writes ([`Transaction::end_statement`]): a
//! transaction's reads see the writes of its finished statements over its
//! snapshot, never those of the statement in progress, and nothing else about
//! the transaction changes.

use super::*;

fn b(s: &str) -> Bytes {
    Bytes::copy_from_slice(s.as_bytes())
}

fn keys(rows: &[(Bytes, Bytes)]) -> Vec<&[u8]> {
    rows.iter().map(|(k, _)| k.as_ref()).collect()
}

#[test]
fn without_end_statement_a_transaction_never_reads_its_own_writes() {
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();
    put_kv(&tree, b"p:a", b"old");

    let mut txn = tree.begin_txn();
    tree.put(&mut txn, b"p:a", b("new")).unwrap();
    tree.put(&mut txn, b"p:b", b("new")).unwrap();
    assert_eq!(tree.get(&txn, b"p:a").unwrap(), Some(b("old")));
    assert_eq!(tree.get(&txn, b"p:b").unwrap(), None);
    assert_eq!(
        keys(&tree.scan_prefix(&txn, b"p:").unwrap()),
        vec![b"p:a" as &[u8]]
    );
}

#[test]
fn finished_statements_are_visible_and_the_current_one_is_not() {
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();
    put_kv(&tree, b"p:a", b"old-a");
    put_kv(&tree, b"p:c", b"old-c");
    // One row in an SST, so the overlay merges over every kind of source.
    tree.flush().unwrap();
    put_kv(&tree, b"p:d", b"old-d");

    let mut txn = tree.begin_txn();
    // Statement 1: overwrite a, add b, delete c.
    tree.put(&mut txn, b"p:a", b("s1-a")).unwrap();
    tree.put(&mut txn, b"p:b", b("s1-b")).unwrap();
    tree.delete(&mut txn, b"p:c").unwrap();
    txn.end_statement();

    // Statement 2 sees statement 1, layered over the snapshot.
    assert_eq!(tree.get(&txn, b"p:a").unwrap(), Some(b("s1-a")));
    assert_eq!(tree.get(&txn, b"p:b").unwrap(), Some(b("s1-b")));
    assert_eq!(tree.get(&txn, b"p:c").unwrap(), None);
    assert_eq!(tree.get(&txn, b"p:d").unwrap(), Some(b("old-d")));
    let rows = tree.scan_prefix(&txn, b"p:").unwrap();
    assert_eq!(keys(&rows), vec![b"p:a" as &[u8], b"p:b", b"p:d"]);
    assert_eq!(rows[0].1, b("s1-a"));

    // Statement 2's own writes stay invisible to itself...
    tree.put(&mut txn, b"p:a", b("s2-a")).unwrap();
    tree.put(&mut txn, b"p:c", b("s2-c")).unwrap();
    tree.delete(&mut txn, b"p:d").unwrap();
    assert_eq!(tree.get(&txn, b"p:a").unwrap(), Some(b("s1-a")));
    assert_eq!(tree.get(&txn, b"p:c").unwrap(), None);
    assert_eq!(
        keys(&tree.scan_prefix(&txn, b"p:").unwrap()),
        vec![b"p:a" as &[u8], b"p:b", b"p:d"]
    );

    // ...until it ends.
    txn.end_statement();
    assert_eq!(tree.get(&txn, b"p:a").unwrap(), Some(b("s2-a")));
    assert_eq!(tree.get(&txn, b"p:c").unwrap(), Some(b("s2-c")));
    assert_eq!(tree.get(&txn, b"p:d").unwrap(), None);
    assert_eq!(
        keys(&tree.scan_prefix(&txn, b"p:").unwrap()),
        vec![b"p:a" as &[u8], b"p:b", b"p:c"]
    );
    // Prefix bounds hold: a key outside the prefix never leaks in.
    tree.put(&mut txn, b"q:x", b("other")).unwrap();
    txn.end_statement();
    assert_eq!(tree.scan_prefix(&txn, b"p:").unwrap().len(), 3);

    // Nothing is visible to anyone else before commit; the commit applies the
    // last write per key.
    let other = tree.begin_txn();
    assert_eq!(tree.get(&other, b"p:b").unwrap(), None);
    drop(other);
    tree.commit(&mut txn).unwrap();
    let after = tree.begin_txn();
    assert_eq!(tree.get(&after, b"p:a").unwrap(), Some(b("s2-a")));
    assert_eq!(tree.get(&after, b"p:c").unwrap(), Some(b("s2-c")));
    assert_eq!(tree.get(&after, b"p:d").unwrap(), None);
    assert_eq!(tree.get(&after, b"q:x").unwrap(), Some(b("other")));
}

#[test]
fn statement_writes_do_not_change_conflict_detection() {
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();

    let mut txn = tree.begin_txn();
    tree.put(&mut txn, b"k", b("mine")).unwrap();
    txn.end_statement();
    // A concurrent commit to the same key after our snapshot still wins.
    put_kv(&tree, b"k", b"theirs");
    assert!(matches!(tree.commit(&mut txn), Err(Error::WriteConflict)));
    let after = tree.begin_txn();
    assert_eq!(tree.get(&after, b"k").unwrap(), Some(b("theirs")));
}

#[test]
fn an_aborted_multi_statement_transaction_applies_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();
    {
        let mut txn = tree.begin_txn();
        tree.put(&mut txn, b"x", b("1")).unwrap();
        txn.end_statement();
        tree.put(&mut txn, b"y", b("2")).unwrap();
        txn.end_statement();
        tree.abort(&mut txn);
    }
    let after = tree.begin_txn();
    assert_eq!(tree.get(&after, b"x").unwrap(), None);
    assert_eq!(tree.get(&after, b"y").unwrap(), None);
}
