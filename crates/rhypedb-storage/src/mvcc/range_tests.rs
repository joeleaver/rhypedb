//! Unit tests for the key log that range deletes are checked against.

use super::*;
use crate::Error;

fn noop_apply(_v: u64, _w: &[(Bytes, Option<Bytes>)], _r: &[(Bytes, Bytes)]) -> Result<()> {
    Ok(())
}

fn manager(key_bytes: usize) -> TransactionManager {
    let mut tm = TransactionManager::new();
    tm.log_caps.key_bytes = key_bytes;
    tm
}

fn put(tm: &TransactionManager, key: String) {
    let mut txn = tm.begin();
    txn.record_put(Bytes::from(key), Bytes::from("v"));
    tm.commit(&mut txn, noop_apply).unwrap();
}

fn range(tm: &TransactionManager, from: &str, to: &str) -> Transaction {
    let mut txn = tm.begin();
    txn.record_delete_range(Bytes::from(from.to_owned()), Bytes::from(to.to_owned()));
    txn
}

fn log_size(tm: &TransactionManager) -> Option<(usize, usize)> {
    tm.commit_mu.lock().key_log_size()
}

/// Past the cap the oldest keys go, and a range delete that would have needed
/// them is refused. A point write as old is not.
#[test]
fn a_full_key_log_refuses_only_old_range_deletes() {
    let tm = manager(4096);
    tm.start_key_log();
    let mut old_range = range(&tm, "x", "y");
    let mut old_point = tm.begin();
    old_point.record_put(Bytes::from("z"), Bytes::from("v"));
    for i in 0..1000 {
        put(&tm, format!("k{i:04}"));
    }
    let (_, bytes) = log_size(&tm).unwrap();
    assert!(bytes <= 4096, "{bytes}");
    let mut new_range = range(&tm, "x", "y");
    put(&tm, "k".to_owned());
    tm.commit(&mut new_range, noop_apply).unwrap();
    assert!(matches!(tm.commit(&mut old_range, noop_apply), Err(Error::WriteConflict)));
    tm.abort(&mut old_range);
    tm.commit(&mut old_point, noop_apply).unwrap();
}

#[test]
fn a_point_write_never_depends_on_the_key_log() {
    let tm = manager(0);
    tm.start_key_log();
    let mut old = tm.begin();
    old.record_put(Bytes::from("x"), Bytes::from("v"));
    for i in 0..100 {
        put(&tm, format!("k{i:04}"));
    }
    assert_eq!(log_size(&tm), Some((0, 0)));
    tm.commit(&mut old, noop_apply).unwrap();
}

/// One commit with more keys than the log may hold.
#[test]
fn a_commit_too_big_to_log_refuses_range_deletes_before_it() {
    let tm = manager(4096);
    tm.start_key_log();
    let mut before = range(&tm, "x", "y");
    let mut txn = tm.begin();
    for i in 0..1000 {
        txn.record_put(Bytes::from(format!("k{i:04}")), Bytes::from("v"));
    }
    tm.commit(&mut txn, noop_apply).unwrap();
    assert!(matches!(tm.commit(&mut before, noop_apply), Err(Error::WriteConflict)));
    tm.abort(&mut before);
    tm.commit(&mut range(&tm, "x", "y"), noop_apply).unwrap();
}

/// Keys are kept only while an open transaction may need them, and not at all
/// before the first range delete.
#[test]
fn the_key_log_is_off_until_needed_and_trimmed_with_the_transactions() {
    let tm = manager(MAX_KEY_LOG_BYTES);
    let held = tm.begin();
    put(&tm, "a".to_owned());
    assert_eq!(log_size(&tm), None);
    tm.start_key_log();
    for i in 0..100 {
        put(&tm, format!("k{i:04}"));
    }
    assert_eq!(log_size(&tm).unwrap().0, 100);
    drop(held);
    for i in 0..3 {
        put(&tm, format!("l{i}"));
    }
    assert!(log_size(&tm).unwrap().0 <= 3);
}

/// A read in progress needs no conflict check, so it keeps no keys either.
#[test]
fn a_read_hold_does_not_keep_the_key_log() {
    let tm = manager(MAX_KEY_LOG_BYTES);
    tm.start_key_log();
    let _held = tm.read_snapshot();
    for i in 0..100 {
        put(&tm, format!("k{i:04}"));
    }
    assert!(log_size(&tm).unwrap().0 <= 2);
}
