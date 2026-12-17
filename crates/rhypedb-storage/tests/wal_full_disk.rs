//! Commits on a disk that fills up and then has room again (GH #133), with a
//! real short write rather than an injected one: `RLIMIT_FSIZE` makes the
//! kernel cut a write off at a file size, as a full disk does. The limit is the
//! whole process's, so this is the only test in its binary. Every other failure
//! is injected, in the crate's unit tests.
#![cfg(target_os = "linux")]

use bytes::Bytes;
use rhypedb_storage::Result;
use rhypedb_storage::lsm::{LsmConfig, LsmTree};

/// Let no file grow past `bytes`, or lift the limit with `None`.
fn limit_file_size(bytes: Option<u64>) {
    // SAFETY: plain calls on a local, fully initialised struct.
    unsafe {
        // A write past the limit also raises a signal, which would kill us.
        libc::signal(libc::SIGXFSZ, libc::SIG_IGN);
        let mut limit = libc::rlimit {
            rlim_cur: 0,
            rlim_max: 0,
        };
        assert_eq!(libc::getrlimit(libc::RLIMIT_FSIZE, &mut limit), 0);
        limit.rlim_cur = bytes.unwrap_or(limit.rlim_max);
        assert_eq!(libc::setrlimit(libc::RLIMIT_FSIZE, &limit), 0);
    }
}

fn put(tree: &LsmTree, key: &str, len: usize) -> Result<u64> {
    let mut txn = tree.begin_txn();
    tree.put(&mut txn, key.as_bytes(), Bytes::from(vec![7u8; len]))?;
    tree.commit(&mut txn)
}

fn present(tree: &LsmTree) -> Vec<&'static str> {
    let snapshot = tree.read_snapshot();
    ["before", "failed", "after0", "after1", "after2"]
        .into_iter()
        .filter(|key| tree.get_at(&snapshot, key.as_bytes()).unwrap().is_some())
        .collect()
}

#[test]
fn a_full_disk_costs_no_acknowledged_commit() {
    a_commit_cut_short_harms_no_other();
    a_store_opens_for_reads_when_its_wal_cannot_be_copied();
}

/// Open copies the WAL, which takes room. Without it the store still opens,
/// reads, and refuses writes until there is some.
fn a_store_opens_for_reads_when_its_wal_cannot_be_copied() {
    let dir = tempfile::tempdir().unwrap();
    put(
        &LsmTree::open(LsmConfig::new(dir.path())).unwrap(),
        "before",
        100_000,
    )
    .unwrap();
    limit_file_size(Some(10_000));
    let opened = LsmTree::open(LsmConfig::new(dir.path()));
    let refused = opened.as_ref().map(|tree| put(tree, "failed", 10));
    limit_file_size(None);
    assert!(refused.unwrap().is_err());
    let tree = opened.unwrap();
    assert_eq!(present(&tree), ["before"]);
    put(&tree, "after0", 10).unwrap();
    drop(tree);
    let tree = LsmTree::open(LsmConfig::new(dir.path())).unwrap();
    assert_eq!(present(&tree), ["before", "after0"]);
}

fn a_commit_cut_short_harms_no_other() {
    let mut wrong = Vec::new();
    // The failed commit is larger than any user-space buffer, then smaller; it
    // is followed by commits, then by nothing but a close.
    for (failed_len, commits_after) in [(100_000, 3), (2_000, 3), (100_000, 0), (2_000, 0)] {
        for sync_on_commit in [true, false] {
            let dir = tempfile::tempdir().unwrap();
            let config = || {
                let mut config = LsmConfig::new(dir.path());
                config.sync_on_commit = sync_on_commit;
                config
            };
            let mut acknowledged = vec!["before"];
            {
                let tree = LsmTree::open(config()).unwrap();
                put(&tree, "before", 10).unwrap();
                let len = std::fs::metadata(dir.path().join("wal.log")).unwrap().len();
                limit_file_size(Some(len + 100));
                let failed = put(&tree, "failed", failed_len);
                limit_file_size(None);
                assert!(failed.is_err());
                for key in ["after0", "after1", "after2"]
                    .into_iter()
                    .take(commits_after)
                {
                    put(&tree, key, 10).unwrap();
                    acknowledged.push(key);
                }
                assert_eq!(present(&tree), acknowledged);
            }
            let reopened = present(&LsmTree::open(config()).unwrap());
            if reopened != acknowledged {
                wrong.push(format!(
                    "a failed commit of {failed_len} bytes, sync_on_commit={sync_on_commit}: \
                     acknowledged {acknowledged:?}, found {reopened:?} after a reopen"
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
