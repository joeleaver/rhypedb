//! The SST manifest: the durable record of which SST files are live, in what
//! order, and which were superseded.
//!
//! Without it, `open` took every `*.sst` in the directory as live. A
//! compaction's inputs are superseded the moment its swap is published, but
//! they leave the directory only when their unlink succeeds — and an unlink
//! can be refused (a platform that will not delete a mapped file, while a
//! reader still holds it) or never run (the process dies between the swap and
//! the unlinks). An input left behind came back as a live SST on the next
//! open, and after a bottommost merge that dropped a tombstone, the value the
//! tombstone deleted was read again.
//!
//! So every change to the SST set is first written to `sst/MANIFEST`,
//! atomically (see [`format`] for the file), and only then published to
//! readers. The manifest lists the live SSTs in read order and, as
//! *obsolete*, every SST superseded (or written but never published) whose
//! delete has not been seen to succeed, each with a fingerprint of the file.
//! A refused delete is retried after each later flush or compaction and at
//! the next open; until it succeeds the file stays listed.
//!
//! # What `open` does with each file
//!
//! Releases before the manifest ignore it, never delete it, and may run on
//! the directory between two runs of this one (a rollback, then a roll
//! forward). They flush and compact by directory listing and stamp a new
//! token into `LOCK` at every open. So the manifest also records the
//! *continuity token* (see `crate::lock`, layer 3) it was written under:
//! each open of this version carries the token forward in `LOCK`, and an
//! older release's open drops it. `open` compares the two:
//!
//! * **No manifest** (a directory from before it): every `*.sst` is live,
//!   ordered by the highest version each holds, as before; a manifest is
//!   written at once.
//! * **Current** (the tokens match: only this version has opened the
//!   directory since the manifest was written): the files listed live are
//!   loaded in the listed order, and every one must be there — a missing one
//!   was lost outside rhypedb, and `open` fails rather than drop its rows. A
//!   file not mentioned at all is this version's own unpublished output (a
//!   flush's, whose rows are still in the WAL, or a compaction's, whose
//!   inputs are still listed live) and is deleted.
//! * **Stale** (the tokens differ: an older release, a restore or a copy may
//!   have changed the directory): a file the manifest does not mention may be
//!   live data that release wrote, so it is kept and loaded, and a listed
//!   file that is gone is taken as that release's compaction having removed
//!   it. Files are then ordered by highest version, as that release would.
//!
//! A file listed obsolete is deleted, never loaded: that is the guarantee
//! this module exists for. When current, its name settles it (this version
//! never reuses a name). When stale, the file must also still match the
//! fingerprint it was listed with: an older release numbers its next SST one
//! past the highest on disk, so after deletes it can reuse a listed name, and
//! a file that differs (in length, tail bytes or modification time) is kept
//! and loaded. The fingerprint relies on length, modification time and a tail
//! CRC; it is not a content hash. A copy of a data directory should keep
//! `LOCK` and the files' modification times (`cp -a`, `rsync -a`): a copy
//! that drops `LOCK` and does not preserve modification times can let a
//! superseded file load again (an unsupported way to copy). On a filesystem
//! with coarse (1 to 2 second) timestamps, a reused name with the same length
//! and tail within one tick would in theory be mistaken for the superseded
//! file; that is unlikely, since numbering reuses names only after the
//! directory has been emptied.
//!
//! Each decision except a routine delete is logged to stderr.
//! `open` then writes a fresh manifest of the result (starting a new token
//! chain when the old one was broken) before deleting anything.
//!
//! The crash windows:
//! * a flush's SST written but not yet in the manifest: the WAL still holds
//!   its rows (it is truncated only after the manifest names the SST), so
//!   `open` deletes the orphan (or, when stale, loads it: the same rows twice
//!   is harmless) and replays the WAL;
//! * a compaction's merged SST written but not yet in the manifest: the
//!   inputs are still listed live, so `open` deletes the merged orphan (or
//!   loads it beside them: redundant, never wrong);
//! * the manifest written, inputs not yet unlinked: the inputs are listed
//!   obsolete, so `open` deletes them, in either mode.
//!
//! **Rolling back** to a release before the manifest: it loads every `*.sst`
//! present, so a superseded input not yet deleted is live to it again, as
//! after the same interruption of its own compaction. **Rolling forward**
//! again: the manifest is stale, and `open` proceeds as above — keeping what
//! the older release wrote, still deleting what this version superseded.
//!
//! **Recovery.** A damaged manifest fails `open`, and so does a missing live
//! file in the current mode; each error says what to do, and the operations
//! guide ("SST manifest") explains it.

mod format;
mod recover;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::crash_inject::{self, Site};
use crate::sst::SstReader;
use crate::{Error, Result};

use super::{Levels, LsmCore};

pub(crate) use format::{Fingerprint, Manifest, write};
pub(super) use recover::open_live_set;

/// SST files the manifest no longer names, waiting to be deleted.
pub(super) struct ManifestState {
    /// Paths whose delete has not succeeded yet.
    obsolete: Vec<PathBuf>,
    /// `true` after a manifest write failed: the manifest on disk may then
    /// be the old one or the new one, so a file named by either must not be
    /// deleted until a later write succeeds.
    unsettled: bool,
    /// The continuity token every manifest this process writes carries.
    stamp: u128,
}

impl ManifestState {
    pub(super) fn new(obsolete: Vec<PathBuf>, stamp: u128) -> Self {
        Self {
            obsolete,
            unsettled: false,
            stamp,
        }
    }

    /// Forget the pending deletes, as a process that died would (crash-fuzz
    /// teardown: the next open must find and delete them itself).
    #[cfg(feature = "crash-fuzz")]
    pub(super) fn forget(&mut self) {
        self.obsolete.clear();
    }
}

impl LsmCore {
    /// Replace the SST set with `change(current)`: written to the manifest
    /// first, then published to readers. On success, `retire` (files the new
    /// set no longer names) become obsolete — listed so in the manifest just
    /// written, with their fingerprints; call
    /// [`sweep_obsolete`](Self::sweep_obsolete) to delete them. On failure
    /// nothing is published and `added` (the new file `change` would have
    /// named) becomes obsolete, to be listed and deleted once a later
    /// manifest write succeeds.
    ///
    /// `change` may run twice (once to build the manifest, once to publish);
    /// both runs see the same SSTs, since the set only changes under the
    /// manifest lock held here.
    pub(super) fn publish_ssts(
        &self,
        change: impl Fn(&Levels) -> Levels,
        retire: Vec<PathBuf>,
        added: Option<&Path>,
    ) -> Result<()> {
        if self.in_memory {
            self.publish_levels(change);
            return Ok(());
        }
        let mut state = self.manifest.lock();
        let next = change(&self.levels());
        let written = (|| {
            let mut superseded = state.obsolete.clone();
            superseded.extend(retire.iter().cloned());
            let manifest = Manifest {
                stamp: Some(state.stamp),
                live: names_of(&next.ssts)?,
                obsolete: fingerprints(&superseded)?,
            };
            write(&self.sst_dir(), &manifest)
        })();
        if let Err(e) = written {
            state.unsettled = true;
            state.obsolete.extend(added.map(Path::to_path_buf));
            return Err(e);
        }
        state.unsettled = false;
        self.publish_levels(change);
        state.obsolete.extend(retire);
        Ok(())
    }

    /// Queue `path`, an SST written but never named by any manifest (its
    /// publish failed before the manifest write), for deletion.
    pub(super) fn discard_unnamed_sst(&self, path: &Path) {
        self.manifest.lock().obsolete.push(path.to_path_buf());
    }

    /// Try to delete every obsolete SST (see [`publish_ssts`](Self::publish_ssts));
    /// what cannot be deleted yet — a platform refusing to delete a file a
    /// reader still maps — stays queued for the next sweep or open.
    pub(super) fn sweep_obsolete(&self) {
        let mut state = self.manifest.lock();
        if !state.unsettled {
            sweep(&mut state.obsolete);
        }
    }

    /// The obsolete SSTs not deleted yet.
    #[cfg(test)]
    pub(super) fn obsolete_ssts(&self) -> Vec<PathBuf> {
        self.manifest.lock().obsolete.clone()
    }

    fn sst_dir(&self) -> PathBuf {
        self.config.data_dir.join("sst")
    }
}

/// The SST file names of `ssts`, in order.
pub(super) fn names_of(ssts: &[Arc<SstReader>]) -> Result<Vec<String>> {
    ssts.iter().map(|sst| file_name(sst.path())).collect()
}

/// `(name, fingerprint)` of each path that still exists, for the manifest's
/// obsolete list. One already gone needs no listing.
fn fingerprints(paths: &[PathBuf]) -> Result<Vec<(String, Fingerprint)>> {
    let mut listed: Vec<(String, Fingerprint)> = Vec::with_capacity(paths.len());
    for path in paths {
        let name = file_name(path)?;
        if listed.iter().any(|(n, _)| *n == name) {
            continue;
        }
        if let Some(fp) = Fingerprint::of(path)? {
            listed.push((name, fp));
        }
    }
    Ok(listed)
}

fn file_name(path: &Path) -> Result<String> {
    path.file_name()
        .and_then(|n| n.to_str())
        .map(str::to_string)
        .ok_or_else(|| Error::SstCorrupted(format!("SST path {} has no file name", path.display())))
}

/// Delete each path in `paths`, keeping the ones whose delete failed.
fn sweep(paths: &mut Vec<PathBuf>) {
    paths.retain(|path| {
        let deleted = remove_if_present(path).is_ok();
        if deleted {
            // CRASH BOUNDARY: some obsolete SSTs deleted, others not yet. The
            // manifest lists every one of them as superseded, so a reopen
            // deletes the rest and never reads them.
            crash_inject::hit(Site::CompactionMidUnlink);
        }
        !deleted
    });
}

/// Delete `path`; already gone counts as deleted.
fn remove_if_present(path: &Path) -> std::io::Result<()> {
    match std::fs::remove_file(path) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        other => other,
    }
}
