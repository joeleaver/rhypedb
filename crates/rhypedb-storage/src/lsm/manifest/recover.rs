//! `open`: which SSTs in the directory are live, given the manifest and the
//! continuity token the data-dir lock inherited (see the module doc of
//! [`super`] for the rules and why they hold).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::sst::SstReader;
use crate::{Error, Result};

use super::format::{self, Fingerprint, MANIFEST_TMP, Manifest, sst_id};
use super::{fingerprints, sweep};

/// The live SSTs `open` found, oldest → newest, and what it learned on the way.
pub(in crate::lsm) struct LiveSet {
    pub(in crate::lsm) readers: Vec<Arc<SstReader>>,
    /// Highest version in any live SST.
    pub(in crate::lsm) max_version: u64,
    /// Highest file id of any `*.sst` on disk or named by the manifest, so a
    /// new SST never takes a name the manifest still mentions.
    pub(in crate::lsm) max_sst_id: u64,
    /// Superseded SSTs `open` could not delete.
    pub(in crate::lsm) obsolete: Vec<PathBuf>,
    /// The continuity token the manifest is now written under. When it is
    /// not the one the lock inherited, the caller stamps it into the lock.
    pub(in crate::lsm) stamp: u128,
}

/// How far the manifest found on disk can be trusted.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Trust {
    /// No manifest: a directory from before it existed.
    Legacy,
    /// Only this version has opened the directory since the manifest was
    /// written: every file it does not mention is this version's own unpublished
    /// output, and every file it names live must be there.
    Current,
    /// Something else (an older release, a restore, a copy) may have opened
    /// and changed the directory since: files it does not mention may be live.
    Stale,
}

/// Find the live SSTs in `sst_dir`, delete the ones known to be superseded,
/// and leave a manifest recording the result under the returned stamp.
///
/// `inherited` is the continuity token the data-dir lock found; `fresh` a new
/// one to start a chain with when the manifest's is not `inherited`.
pub(in crate::lsm) fn open_live_set(
    sst_dir: &Path,
    inherited: Option<u128>,
    fresh: u128,
) -> Result<LiveSet> {
    remove_temps(sst_dir)?;
    let mut on_disk: HashMap<String, PathBuf> = HashMap::new();
    let mut max_sst_id = 0u64;
    for entry in std::fs::read_dir(sst_dir)? {
        let path = entry?.path();
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if let Some(id) = sst_id(name) {
            max_sst_id = max_sst_id.max(id);
            on_disk.insert(name.to_string(), path);
        }
    }

    let manifest = format::read(sst_dir)?;
    let trust = match &manifest {
        None => Trust::Legacy,
        Some(m) if m.stamp.is_some() && m.stamp == inherited => Trust::Current,
        Some(_) => Trust::Stale,
    };
    let manifest = manifest.unwrap_or_default();
    if trust == Trust::Stale {
        note(
            sst_dir,
            "was not written by the last process to open this directory (an older release, a restore or a copy may have changed it since): every SST it does not list as superseded is kept and loaded, and a missing one is not an error",
        );
    }
    for name in manifest
        .live
        .iter()
        .chain(manifest.obsolete.iter().map(|(n, _)| n))
    {
        max_sst_id = max_sst_id.max(sst_id(name).unwrap_or(0));
    }

    // Named live, in the manifest's order.
    let mut named: Vec<(String, PathBuf)> = Vec::with_capacity(manifest.live.len());
    let mut missing: Vec<&str> = Vec::new();
    for name in &manifest.live {
        match on_disk.remove(name) {
            Some(path) => named.push((name.clone(), path)),
            None => missing.push(name),
        }
    }
    if !missing.is_empty() {
        if trust == Trust::Current {
            return Err(missing_error(sst_dir, &missing));
        }
        // An older release's compaction deletes its inputs; their rows are
        // in its merged SST (loaded below as an unlisted file), or were
        // compacted away.
        note(
            sst_dir,
            &format!(
                "lists {} as live, but they are gone; opening without them",
                missing.join(", ")
            ),
        );
    }

    // Listed superseded. When current, the name alone is certain: this
    // version never reuses one. When stale, an older release may have reused
    // it, so the file must still look like the one that was listed (length,
    // modification time and tail CRC: a heuristic, see `Fingerprint`).
    let mut superseded: Vec<PathBuf> = Vec::new();
    let mut unlisted: Vec<(String, PathBuf)> = Vec::new();
    for (name, listed) in &manifest.obsolete {
        let Some(path) = on_disk.remove(name) else {
            continue;
        };
        if trust == Trust::Current || Fingerprint::of(&path)?.as_ref() == Some(listed) {
            superseded.push(path);
        } else {
            note(
                sst_dir,
                &format!(
                    "lists {name} as superseded, but the file there now is a different one; keeping and loading it"
                ),
            );
            unlisted.push((name.clone(), path));
        }
    }

    // Everything else on disk.
    let mut rest: Vec<(String, PathBuf)> = on_disk.into_iter().collect();
    rest.sort();
    for (name, path) in rest {
        match trust {
            // Written by this version after its last manifest write and never
            // published: a flush's (its rows are still in the WAL) or a
            // compaction's (its inputs are still listed live).
            Trust::Current => superseded.push(path),
            Trust::Legacy => named.push((name, path)),
            Trust::Stale => {
                note(
                    sst_dir,
                    &format!("does not list {name}; keeping and loading it"),
                );
                unlisted.push((name, path));
            }
        }
    }

    // Load. The manifest's order holds only for exactly the files it names;
    // otherwise order by each file's highest version (tie: file id), as
    // releases before the manifest always did. A file-id order is wrong after
    // a compaction: the merged SST gets a high id but holds OLD data.
    let keep_order = trust == Trust::Current && unlisted.is_empty();
    named.extend(unlisted);
    let mut loaded: Vec<(u64, u64, SstReader)> = Vec::with_capacity(named.len());
    let mut max_version = 0u64;
    for (name, path) in named {
        let reader = SstReader::open(path)?;
        let version = reader.max_version()?;
        max_version = max_version.max(version);
        loaded.push((version, sst_id(&name).unwrap_or(0), reader));
    }
    if !keep_order {
        loaded.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
    }
    let readers: Vec<Arc<SstReader>> = loaded.into_iter().map(|(_, _, r)| Arc::new(r)).collect();

    // Record the result before deleting anything, so a delete that does not
    // happen (a crash, a refusal) is still known to be superseded next time.
    let stamp = match (trust, manifest.stamp) {
        (Trust::Current, Some(stamp)) => stamp,
        _ => fresh,
    };
    let record = Manifest {
        stamp: Some(stamp),
        live: super::names_of(&readers)?,
        obsolete: fingerprints(&superseded)?,
    };
    format::write(sst_dir, &record)?;
    sweep(&mut superseded);

    Ok(LiveSet {
        readers,
        max_version,
        max_sst_id,
        obsolete: superseded,
        stamp,
    })
}

/// Remove the leftovers of a write that never finished: an `SstWriter` temp
/// (its data is still in the WAL or in the compaction's inputs) or a manifest
/// temp (the manifest it was replacing is still in place). Neither is read.
fn remove_temps(sst_dir: &Path) -> Result<()> {
    for entry in std::fs::read_dir(sst_dir)? {
        let path = entry?.path();
        let is_tmp = path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.ends_with(".sst.tmp") || n == MANIFEST_TMP);
        if is_tmp {
            // Best effort: a temp is never read, and the next open retries.
            let _ = std::fs::remove_file(&path);
        }
    }
    Ok(())
}

/// Log a decision `open` made about the directory's SSTs. The storage crate
/// has no logger; like the rest of the server's diagnostics, this goes to
/// stderr.
fn note(sst_dir: &Path, what: &str) {
    eprintln!("rhypedb: the SST manifest in {} {what}", sst_dir.display());
}

fn missing_error(sst_dir: &Path, missing: &[&str]) -> Error {
    let data_dir = sst_dir.parent().unwrap_or(sst_dir);
    Error::SstCorrupted(format!(
        "the SST manifest in {} lists {} as live, but {} missing. Only this \
         version has opened the directory since the manifest was written, so \
         the file was lost or removed outside rhypedb, and opening without it \
         would silently drop its rows. Restore the data directory from a \
         backup; or, to accept the loss, delete {} while no process has the \
         directory open: the next open then treats the manifest as possibly \
         stale and opens with the SSTs that are there. See \"SST manifest\" in \
         the operations guide.",
        sst_dir.display(),
        missing.join(", "),
        if missing.len() == 1 {
            "it is"
        } else {
            "they are"
        },
        data_dir.join("LOCK").display(),
    ))
}
