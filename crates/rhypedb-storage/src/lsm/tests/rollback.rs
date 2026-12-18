//! Rolling back to a release from before the SST manifest, and forward again,
//! over one data directory.
//!
//! [`OldRelease`] reproduces what such a release (the last one is 20aa951)
//! does to the directory, with the building blocks it used. It stamps `LOCK`
//! as its `DataDirGuard` did (an `owner_id`, no continuity line); at open it
//! removes `*.sst.tmp`, takes every `*.sst` as live ordered by highest
//! version (tie: file id), numbers its next SST one past the highest on disk
//! and replays the WAL; a flush writes its memtable with `SstWriter` and
//! recreates the WAL; a compaction of every SST runs the same k-way merge and
//! version GC (no reader open, so bottommost with no snapshot), drops an
//! empty output, and unlinks the inputs, ignoring a refused unlink. It never
//! reads or writes `MANIFEST`. (Its writes go through its WAL before they
//! reach the memtable; here they are flushed before the "process" exits, so
//! the WAL's part is only that the flush truncates it.)

use std::sync::Arc;

use super::*;
use crate::lsm::compaction::{KWayMerge, VersionGc};
use crate::memtable::MemTable;
use crate::sst::SstReader;

struct OldRelease {
    dir: PathBuf,
    /// Oldest → newest.
    ssts: Vec<Arc<SstReader>>,
    next_id: u64,
    memtable: MemTable,
    version: u64,
}

impl OldRelease {
    fn open(dir: &Path) -> Self {
        std::fs::write(
            dir.join("LOCK"),
            format!(
                "owner_id={:032x}\npid={}\nhost=old-release\n",
                rand::random::<u128>() | 1,
                std::process::id()
            ),
        )
        .unwrap();
        let sst_dir = dir.join("sst");
        let mut found: Vec<(u64, u64, SstReader)> = Vec::new();
        let mut max_id = 0;
        let mut version = 0;
        for entry in std::fs::read_dir(&sst_dir).unwrap() {
            let path = entry.unwrap().path();
            let name = path.file_name().unwrap().to_str().unwrap().to_string();
            if name.ends_with(".sst.tmp") {
                std::fs::remove_file(&path).unwrap();
                continue;
            }
            if path.extension().is_some_and(|e| e == "sst") {
                let id = path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .and_then(|s| s.parse::<u64>().ok())
                    .unwrap_or(0);
                max_id = max_id.max(id);
                let reader = SstReader::open(&path).unwrap();
                let max_version = reader.max_version().unwrap();
                version = version.max(max_version);
                found.push((id, max_version, reader));
            }
        }
        found.sort_by(|a, b| a.1.cmp(&b.1).then(a.0.cmp(&b.0)));
        let memtable = MemTable::new();
        let (records, _) = Wal::replay_with_valid_len(dir.join("wal.log")).unwrap();
        for record in records {
            version = version.max(record.version);
            match record.record_type {
                RecordType::Put => memtable.put(&record.key, record.version, record.value),
                RecordType::Delete => memtable.delete(&record.key, record.version),
                RecordType::Commit => {}
                RecordType::RangeDelete => unreachable!("that release has none"),
            }
        }
        Self {
            dir: dir.to_path_buf(),
            ssts: found.into_iter().map(|(_, _, r)| Arc::new(r)).collect(),
            next_id: max_id + 1,
            memtable,
            version,
        }
    }

    fn put(&mut self, key: &[u8], value: &[u8]) {
        self.version += 1;
        self.memtable
            .put(key, self.version, Bytes::copy_from_slice(value));
    }

    fn delete(&mut self, key: &[u8]) {
        self.version += 1;
        self.memtable.delete(key, self.version);
    }

    fn next_path(&mut self) -> PathBuf {
        let id = self.next_id;
        self.next_id += 1;
        self.dir.join("sst").join(format!("{id:08}.sst"))
    }

    fn flush(&mut self) -> PathBuf {
        let path = self.next_path();
        let mut writer =
            SstWriter::new_with_key_bound(&path, None, SstCompression::Lz4, self.memtable.len())
                .unwrap();
        for (key, value) in self.memtable.iter() {
            writer.add(&key, &value).unwrap();
        }
        writer.finish().unwrap();
        self.ssts.push(Arc::new(SstReader::open(&path).unwrap()));
        Wal::create_fresh(self.dir.join("wal.log")).unwrap();
        self.memtable = MemTable::new();
        path
    }

    /// Merge every SST into one; unlink the inputs, except `refused`.
    fn compact_all(&mut self, refused: &[PathBuf]) {
        let inputs = std::mem::take(&mut self.ssts);
        let path = self.next_path();
        let bound = inputs.iter().map(|s| s.max_entry_count()).sum();
        let mut writer =
            SstWriter::new_with_key_bound(&path, None, SstCompression::Lz4, bound).unwrap();
        let mut merge = KWayMerge::new(&inputs).unwrap();
        let mut gc = VersionGc::new(u64::MAX, true);
        while let Some((key, value)) = merge.next_entry().unwrap() {
            if gc.keep(&key, value.is_none()) {
                writer.add(&key, &value).unwrap();
            }
        }
        drop(merge);
        let meta = writer.finish().unwrap();
        let input_paths: Vec<PathBuf> = inputs.iter().map(|s| s.path().to_path_buf()).collect();
        drop(inputs);
        if meta.entry_count == 0 {
            std::fs::remove_file(&path).unwrap();
        } else {
            self.ssts.push(Arc::new(SstReader::open(&path).unwrap()));
        }
        for input in input_paths.iter().filter(|p| !refused.contains(p)) {
            let _ = std::fs::remove_file(input);
        }
    }
}

fn get(tree: &LsmTree, key: &[u8]) -> Option<Bytes> {
    let txn = tree.begin_txn();
    tree.get(&txn, key).unwrap()
}

fn open(dir: &Path) -> Arc<LsmTree> {
    LsmTree::open(test_config(dir)).unwrap()
}

/// The blocker this design answers: an older release's flush (its rows now
/// only in its SST, the WAL truncated) must survive rolling forward. A
/// manifest trusted blindly deleted that SST as unlisted.
#[test]
fn an_older_release_flush_survives_rolling_forward() {
    let dir = tempfile::tempdir().unwrap();
    let tree = open(dir.path());
    put_kv(&tree, b"a", b"new 1");
    put_kv(&tree, b"b", b"new 1");
    tree.flush().unwrap();
    put_kv(&tree, b"in-wal", b"new, unflushed");
    drop(tree);

    let mut old = OldRelease::open(dir.path());
    old.put(b"a", b"old 2");
    old.put(b"c", b"old 2");
    let old_sst = old.flush();
    drop(old);

    let tree = open(dir.path());
    assert!(old_sst.exists());
    assert_eq!(get(&tree, b"a").as_deref(), Some(&b"old 2"[..]));
    assert_eq!(get(&tree, b"b").as_deref(), Some(&b"new 1"[..]));
    assert_eq!(get(&tree, b"c").as_deref(), Some(&b"old 2"[..]));
    assert_eq!(
        get(&tree, b"in-wal").as_deref(),
        Some(&b"new, unflushed"[..]),
        "the older release flushed the WAL's rows into its SST"
    );
    drop(tree);
    // Now listed: still there on the next open, which trusts the manifest.
    let tree = open(dir.path());
    assert_eq!(get(&tree, b"c").as_deref(), Some(&b"old 2"[..]));
}

/// An older release's compaction deletes SSTs the manifest lists live; the
/// manifest is then stale, not damaged, and open goes on with what is there.
#[test]
fn an_older_release_compaction_survives_rolling_forward() {
    let dir = tempfile::tempdir().unwrap();
    let tree = open(dir.path());
    put_kv(&tree, b"a", b"new");
    tree.flush().unwrap();
    put_kv(&tree, b"b", b"new");
    tree.flush().unwrap();
    drop(tree);

    let mut old = OldRelease::open(dir.path());
    old.put(b"c", b"old");
    old.delete(b"a");
    old.flush();
    old.compact_all(&[]);
    drop(old);

    let tree = open(dir.path());
    assert_eq!(tree.sst_count(), 1);
    assert_eq!(get(&tree, b"a"), None);
    assert_eq!(get(&tree, b"b").as_deref(), Some(&b"new"[..]));
    assert_eq!(get(&tree, b"c").as_deref(), Some(&b"old"[..]));
}

/// An older release's compaction can leave nothing at all (every row
/// deleted): every listed SST is gone and no new one exists. That too opens.
#[test]
fn an_older_release_compacting_everything_away_opens() {
    let dir = tempfile::tempdir().unwrap();
    let tree = open(dir.path());
    put_kv(&tree, b"a", b"new");
    tree.flush().unwrap();
    del_k(&tree, b"a");
    tree.flush().unwrap();
    drop(tree);

    let mut old = OldRelease::open(dir.path());
    old.compact_all(&[]);
    drop(old);

    let tree = open(dir.path());
    assert_eq!(tree.sst_count(), 0);
    assert_eq!(get(&tree, b"a"), None);
}

/// What this version superseded stays dead across a rollback and a roll
/// forward: the older release loads a leftover input (as it would after the
/// same interruption of its own compaction), but once this version opens the
/// directory again the leftover is deleted, while what the older release
/// wrote meanwhile is kept.
#[test]
fn a_superseded_sst_stays_dead_across_a_rollback() {
    let dir = tempfile::tempdir().unwrap();
    let tree = open(dir.path());
    put_kv(&tree, b"gone", b"deleted value");
    tree.flush().unwrap();
    let value_sst = sst_files(dir.path()).pop().unwrap();
    del_k(&tree, b"gone");
    tree.flush().unwrap();
    // A second name for the input, so it outlives the compaction's unlink
    // as the very same file: an unlink the platform refused.
    let pinned = dir.path().join("pinned");
    std::fs::hard_link(&value_sst, &pinned).unwrap();
    tree.compact().unwrap();
    assert!(!value_sst.exists());
    std::fs::hard_link(&pinned, &value_sst).unwrap();
    std::fs::remove_file(&pinned).unwrap();
    drop(tree);

    let mut old = OldRelease::open(dir.path());
    old.put(b"kept", b"old");
    old.flush();
    drop(old);

    let tree = open(dir.path());
    assert_eq!(get(&tree, b"gone"), None, "a superseded SST came back");
    assert!(!value_sst.exists(), "the superseded SST must be deleted");
    assert_eq!(get(&tree, b"kept").as_deref(), Some(&b"old"[..]));
}

/// After deletes, an older release reuses the next free number, which the
/// manifest may still list as superseded. The file there is a new one, with
/// live rows, and must not be taken for the superseded one — even when its
/// bytes are identical (the older release recovered its version counter from
/// an empty directory and wrote the same row again).
#[test]
fn a_name_an_older_release_reuses_is_not_taken_for_the_superseded_file() {
    let dir = tempfile::tempdir().unwrap();
    let tree = open(dir.path());
    put_kv(&tree, b"k", b"v");
    tree.flush().unwrap();
    del_k(&tree, b"k");
    tree.flush().unwrap();
    tree.compact().unwrap();
    assert_eq!(tree.sst_count(), 0);
    assert!(tree.obsolete_ssts().is_empty(), "inputs deleted");
    drop(tree);
    let listed = std::fs::read_to_string(dir.path().join("sst").join("MANIFEST")).unwrap();
    assert!(listed.contains("obsolete 00000001.sst"), "{listed}");

    // File timestamps tick at the kernel's clock granularity (a few ms); a
    // real restart is far slower than that.
    std::thread::sleep(std::time::Duration::from_millis(50));
    let mut old = OldRelease::open(dir.path());
    old.put(b"k", b"v");
    let reused = old.flush();
    drop(old);
    assert_eq!(reused.file_name().unwrap(), "00000001.sst");

    let tree = open(dir.path());
    assert!(reused.exists());
    assert_eq!(get(&tree, b"k").as_deref(), Some(&b"v"[..]));
}

/// Several rounds of both releases over one directory, each flushing and
/// compacting; nothing committed is lost, nothing deleted comes back, and
/// once this version is back the manifest is trusted again.
#[test]
fn alternating_releases_lose_nothing() {
    let dir = tempfile::tempdir().unwrap();
    let mut expected: std::collections::BTreeMap<Vec<u8>, Option<Vec<u8>>> = Default::default();
    for round in 0..3u8 {
        let tree = open(dir.path());
        for (key, value) in &expected {
            assert_eq!(
                get(&tree, key).as_deref(),
                value.as_deref(),
                "round {round}"
            );
        }
        let key = |i: u8| vec![b'n', round, i];
        put_kv(&tree, &key(0), b"new");
        put_kv(&tree, &key(1), b"new");
        tree.flush().unwrap();
        del_k(&tree, &key(1));
        tree.flush().unwrap();
        tree.compact().unwrap();
        put_kv(&tree, &key(2), b"new, flushed after the compaction");
        tree.flush().unwrap();
        expected.insert(key(0), Some(b"new".to_vec()));
        expected.insert(key(1), None);
        expected.insert(key(2), Some(b"new, flushed after the compaction".to_vec()));
        drop(tree);

        let mut old = OldRelease::open(dir.path());
        let key = |i: u8| vec![b'o', round, i];
        old.put(&key(0), b"old");
        old.flush();
        old.delete(&[b'n', round, 0]);
        old.put(&key(1), b"old");
        old.flush();
        if round % 2 == 0 {
            old.compact_all(&[]);
        }
        expected.insert(key(0), Some(b"old".to_vec()));
        expected.insert(key(1), Some(b"old".to_vec()));
        expected.insert(vec![b'n', round, 0], None);
        drop(old);
    }
    let tree = open(dir.path());
    for (key, value) in &expected {
        assert_eq!(get(&tree, key).as_deref(), value.as_deref());
    }
    drop(tree);

    // Back to this version only: a missing live SST is an error again.
    let tree = open(dir.path());
    drop(tree);
    std::fs::remove_file(sst_files(dir.path()).remove(0)).unwrap();
    assert!(matches!(
        LsmTree::open(test_config(dir.path())),
        Err(Error::SstCorrupted(_))
    ));
}
