//! Which SSTs are live across a restart: the manifest, and what happens to a
//! compaction's inputs that outlive the compaction on disk.

use super::*;

/// The `.sst` files in `dir/sst`, sorted.
fn sst_files(dir: &Path) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir.join("sst"))
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "sst"))
        .collect();
    files.sort();
    files
}

/// A key written, then deleted, each flushed to its own SST, so a bottommost
/// merge of the two drops the tombstone along with the value. Returns the
/// tree and the SST holding the (since deleted) value.
fn deleted_key_in_two_ssts(dir: &Path) -> (Arc<LsmTree>, PathBuf) {
    let tree = LsmTree::open(test_config(dir)).unwrap();
    put_kv(&tree, b"gone", b"old value");
    tree.flush().unwrap();
    let value_sst = sst_files(dir).pop().unwrap();
    let mut txn = tree.begin_txn();
    tree.delete(&mut txn, b"gone").unwrap();
    tree.commit(&mut txn).unwrap();
    tree.flush().unwrap();
    assert_eq!(tree.sst_count(), 2);
    (tree, value_sst)
}

fn read_gone(tree: &LsmTree) -> Option<Bytes> {
    let txn = tree.begin_txn();
    tree.get(&txn, b"gone").unwrap()
}

/// A compaction input still on disk after the compaction — because the
/// platform refused to delete it (an open mapping, on Windows) or because the
/// process died between the swap and the unlink — must not come back as a
/// live SST on reopen. If it did, the value the dropped tombstone deleted
/// would be read again.
#[test]
fn leftover_compaction_input_does_not_resurrect_a_deleted_key() {
    let dir = tempfile::tempdir().unwrap();
    let (tree, value_sst) = deleted_key_in_two_ssts(dir.path());
    let kept = std::fs::read(&value_sst).unwrap();

    tree.compact().unwrap();
    assert_eq!(read_gone(&tree), None);
    // The unlink of this input "failed": the file is still there.
    std::fs::write(&value_sst, &kept).unwrap();
    drop(tree);

    let reopened = LsmTree::open(test_config(dir.path())).unwrap();
    assert_eq!(
        read_gone(&reopened),
        None,
        "a superseded SST came back to life"
    );
    assert!(!value_sst.exists(), "open must delete the superseded SST");
}

/// The same, when the process dies after the manifest names the merged SST
/// but before any input is deleted.
#[test]
fn inputs_left_by_a_crash_after_the_swap_are_never_loaded() {
    let dir = tempfile::tempdir().unwrap();
    let (tree, _) = deleted_key_in_two_ssts(dir.path());
    let inputs: Vec<(PathBuf, Vec<u8>)> = sst_files(dir.path())
        .into_iter()
        .map(|p| {
            let bytes = std::fs::read(&p).unwrap();
            (p, bytes)
        })
        .collect();
    tree.compact().unwrap();
    drop(tree);
    // Put every input back, as if none of the unlinks had run.
    for (path, bytes) in &inputs {
        std::fs::write(path, bytes).unwrap();
    }

    let reopened = LsmTree::open(test_config(dir.path())).unwrap();
    assert_eq!(read_gone(&reopened), None);
    for (path, _) in &inputs {
        assert!(
            !path.exists(),
            "{} should have been deleted",
            path.display()
        );
    }
    assert!(reopened.obsolete_ssts().is_empty());
}

/// A superseded SST whose delete is refused stays queued — not forgotten, and
/// not loaded — and is deleted by a later sweep once the delete can succeed.
#[test]
fn a_refused_delete_is_retried() {
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();
    put_kv(&tree, b"k", b"v");
    tree.flush().unwrap();
    drop(tree);
    // An entry no `remove_file` can delete: a non-empty directory with an
    // SST's name, standing in for a file a platform refuses to delete.
    let stuck = dir.path().join("sst").join("00000090.sst");
    std::fs::create_dir(&stuck).unwrap();
    std::fs::write(stuck.join("inner"), b"x").unwrap();

    let tree = LsmTree::open(test_config(dir.path())).unwrap();
    assert_eq!(tree.obsolete_ssts(), vec![stuck.clone()]);
    assert_eq!(
        tree.sst_count(),
        1,
        "the superseded entry must not be loaded"
    );
    // Still refused: still queued.
    tree.sweep_obsolete();
    assert_eq!(tree.obsolete_ssts(), vec![stuck.clone()]);

    // The obstacle clears; the next flush's sweep deletes it.
    std::fs::remove_dir_all(&stuck).unwrap();
    std::fs::write(&stuck, b"stale").unwrap();
    put_kv(&tree, b"k2", b"v2");
    tree.flush().unwrap();
    assert!(tree.obsolete_ssts().is_empty());
    assert!(!stuck.exists());
    // The new SST is numbered past every entry that was on disk at open.
    let newest = sst_files(dir.path()).pop().unwrap();
    assert_eq!(newest.file_name().unwrap(), "00000091.sst");
}

/// A data directory from before the manifest opens with every SST live, as
/// before, and gets a manifest at once.
#[test]
fn a_directory_without_a_manifest_opens_and_gains_one() {
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();
    put_kv(&tree, b"a", b"1");
    tree.flush().unwrap();
    put_kv(&tree, b"a", b"2");
    tree.flush().unwrap();
    drop(tree);
    let manifest = dir.path().join("sst").join("MANIFEST");
    std::fs::remove_file(&manifest).unwrap();

    let tree = LsmTree::open(test_config(dir.path())).unwrap();
    assert!(manifest.exists());
    assert_eq!(tree.sst_count(), 2);
    let txn = tree.begin_txn();
    assert_eq!(tree.get(&txn, b"a").unwrap().as_deref(), Some(&b"2"[..]));
}

/// The manifest is trusted only when it is intact and every file it names is
/// there; otherwise open refuses rather than guessing.
#[test]
fn a_damaged_manifest_or_a_missing_live_sst_fails_open() {
    let dir = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();
    put_kv(&tree, b"a", b"1");
    tree.flush().unwrap();
    drop(tree);
    let manifest = dir.path().join("sst").join("MANIFEST");
    let good = std::fs::read_to_string(&manifest).unwrap();

    std::fs::write(&manifest, good.replace("00000001.sst", "00000002.sst")).unwrap();
    assert!(matches!(
        LsmTree::open(test_config(dir.path())),
        Err(Error::SstCorrupted(_))
    ));

    std::fs::remove_file(sst_files(dir.path()).pop().unwrap()).unwrap();
    std::fs::write(&manifest, &good).unwrap();
    assert!(matches!(
        LsmTree::open(test_config(dir.path())),
        Err(Error::SstCorrupted(_))
    ));
}

/// The manifest keeps its names in the order given (not by id: a merged SST
/// has a higher id than SSTs flushed while it was merged, yet is older), and
/// rejects a changed or malformed file.
#[test]
fn the_manifest_round_trips_names_in_order() {
    let dir = tempfile::tempdir().unwrap();
    let names = vec!["00000007.sst".to_string(), "00000003.sst".to_string()];
    crate::lsm::manifest::write(dir.path(), &names).unwrap();
    let text = std::fs::read_to_string(dir.path().join("MANIFEST")).unwrap();
    assert_eq!(crate::lsm::manifest::parse(&text).unwrap(), names);
    assert!(crate::lsm::manifest::parse(&text.replace("00000007", "00000008")).is_err());
    assert!(crate::lsm::manifest::parse("rhypedb sst manifest 1\n../evil\n").is_err());
}

/// A snapshot carries its own manifest, naming exactly the SSTs it copied.
#[test]
fn a_snapshot_has_a_manifest_of_its_ssts() {
    let dir = tempfile::tempdir().unwrap();
    let snap = tempfile::tempdir().unwrap();
    let tree = LsmTree::open(test_config(dir.path())).unwrap();
    put_kv(&tree, b"a", b"1");
    let copied = tree.snapshot_to(snap.path()).unwrap();
    let text = std::fs::read_to_string(snap.path().join("sst").join("MANIFEST")).unwrap();
    assert_eq!(
        crate::lsm::manifest::parse(&text).unwrap(),
        copied.sst_names
    );
}
