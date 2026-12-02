//! The SST manifest: the durable record of which SST files are live, and in
//! what order.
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
//! So every change to the SST set is first written here, atomically (a
//! `MANIFEST.tmp` written, fsynced and renamed over `MANIFEST`, then the
//! directory fsynced), and only then published to readers. `open` loads
//! exactly the files the manifest names, in its order, and deletes every other
//! `*.sst`. A file the manifest no longer names is *obsolete*: it is deleted
//! as soon as possible, and a refused delete is retried (after each later
//! flush or compaction, and at the next open) — never silently dropped, and
//! never able to make the file live again.
//!
//! The crash windows this closes:
//! * a flush's SST written but not yet in the manifest: the WAL still holds
//!   its rows (it is truncated only after the manifest names the SST), so
//!   `open` deletes the orphan and replays the WAL;
//! * a compaction's merged SST written but not yet in the manifest: the
//!   inputs are still named, so `open` deletes the merged orphan;
//! * the manifest written, inputs not yet unlinked: the inputs are not named,
//!   so `open` deletes them.
//!
//! **Compatibility.** A data directory written before the manifest existed
//! has none: `open` then takes every `*.sst` as live, as it always did, and
//! writes the manifest at once, so from then on the directory is protected.
//! Production data opens unchanged. (An older binary ignores `MANIFEST` and
//! falls back to the directory listing.)

use std::collections::HashMap;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::crash_inject::{self, Site};
use crate::sst::SstReader;
use crate::{Error, Result};

use super::{Levels, LsmCore};

/// The manifest's file name, inside the `sst/` directory (so the directory
/// fsync that makes it durable also makes the SST renames durable).
const MANIFEST: &str = "MANIFEST";
const MANIFEST_TMP: &str = "MANIFEST.tmp";
/// First line of the manifest: format name and version.
const HEADER: &str = "rhypedb sst manifest 1";
/// Prefix of the last line, followed by the CRC32 (8 lowercase hex digits)
/// of every byte before that line.
const CRC_PREFIX: &str = "crc32 ";

/// SST files the manifest no longer names, waiting to be deleted.
#[derive(Default)]
pub(super) struct ManifestState {
    /// Paths whose delete has not succeeded yet.
    obsolete: Vec<PathBuf>,
    /// `false` after a manifest write failed: the manifest on disk may then
    /// be the old one or the new one, so a file named by either must not be
    /// deleted until a later write succeeds.
    unsettled: bool,
}

impl ManifestState {
    pub(super) fn with_obsolete(obsolete: Vec<PathBuf>) -> Self {
        Self {
            obsolete,
            unsettled: false,
        }
    }

    /// Forget the pending deletes, as a process that died would (crash-fuzz
    /// teardown: the next open must find and delete them itself).
    #[cfg(feature = "crash-fuzz")]
    pub(super) fn forget(&mut self) {
        self.obsolete.clear();
    }
}

/// The live SSTs `open` found, oldest → newest, and what it learned on the way.
pub(super) struct LiveSet {
    pub(super) readers: Vec<Arc<SstReader>>,
    /// Highest version in any live SST.
    pub(super) max_version: u64,
    /// Highest file id of ANY `*.sst` in the directory, live or not, so a new
    /// SST never takes the name of a file still waiting to be deleted.
    pub(super) max_sst_id: u64,
    /// Superseded SSTs `open` could not delete.
    pub(super) obsolete: Vec<PathBuf>,
}

/// Find the live SSTs in `sst_dir`, delete the superseded ones, and make sure
/// a manifest records the live set.
pub(super) fn open_live_set(sst_dir: &Path) -> Result<LiveSet> {
    // Leftovers of a write that never finished: an `SstWriter` temp (its data
    // is still in the WAL or in the compaction's inputs) or a manifest temp
    // (the manifest it was replacing is still in place). Neither is ever read.
    for entry in std::fs::read_dir(sst_dir)? {
        let path = entry?.path();
        let is_tmp = path
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.ends_with(".sst.tmp") || n == MANIFEST_TMP);
        if is_tmp {
            // Best effort: a temp is never read, and the next open retries.
            let _ = remove_if_present(&path);
        }
    }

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

    let mut max_version = 0u64;
    let readers = match read(sst_dir)? {
        Some(names) => {
            let mut readers = Vec::with_capacity(names.len());
            for name in &names {
                let path = on_disk.remove(name).ok_or_else(|| {
                    Error::SstCorrupted(format!("the SST manifest names {name}, which is missing"))
                })?;
                let reader = SstReader::open(path)?;
                max_version = max_version.max(reader.max_version()?);
                readers.push(Arc::new(reader));
            }
            readers
        }
        None => {
            // A directory from before the manifest: every SST is live. Order
            // them oldest → newest by the highest version each holds (tie:
            // file id). A file-id order is wrong after a compaction: the
            // merged SST gets a high id but holds OLD data, so by id it would
            // outrank SSTs flushed while the merge ran.
            let mut found: Vec<(u64, u64, SstReader)> = Vec::with_capacity(on_disk.len());
            for (name, path) in on_disk.drain() {
                let id = sst_id(&name).unwrap_or(0);
                let reader = SstReader::open(path)?;
                let version = reader.max_version()?;
                max_version = max_version.max(version);
                found.push((version, id, reader));
            }
            found.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));
            let readers: Vec<Arc<SstReader>> =
                found.into_iter().map(|(_, _, r)| Arc::new(r)).collect();
            write(sst_dir, &names_of(&readers)?)?;
            readers
        }
    };

    // Whatever the manifest does not name is superseded (or an orphan whose
    // rows are still in the WAL or in the named SSTs).
    let mut obsolete: Vec<PathBuf> = on_disk.into_values().collect();
    sweep(&mut obsolete);

    Ok(LiveSet {
        readers,
        max_version,
        max_sst_id,
        obsolete,
    })
}

impl LsmCore {
    /// Replace the SST set with `change(current)`: written to the manifest
    /// first, then published to readers. On success, `retire` (files the new
    /// set no longer names) become obsolete; call
    /// [`sweep_obsolete`](Self::sweep_obsolete) to delete them. On failure
    /// nothing is published and `added` (the new file `change` would have
    /// named) becomes obsolete, to be deleted once a later manifest write
    /// succeeds.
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
        let written = names_of(&next.ssts).and_then(|names| write(&self.sst_dir(), &names));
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

/// Write `names` (oldest → newest) as the manifest in `sst_dir`, atomically
/// and durably. On error the old manifest is still in place unless the
/// rename itself happened (only the directory fsync failed).
pub(super) fn write(sst_dir: &Path, names: &[String]) -> Result<()> {
    let mut body = String::with_capacity(HEADER.len() + 1 + names.len() * 13);
    body.push_str(HEADER);
    body.push('\n');
    for name in names {
        body.push_str(name);
        body.push('\n');
    }
    let crc = crc32fast::hash(body.as_bytes());
    body.push_str(&format!("{CRC_PREFIX}{crc:08x}\n"));

    let tmp = sst_dir.join(MANIFEST_TMP);
    let written = (|| -> std::io::Result<()> {
        let mut file = std::fs::File::create(&tmp)?;
        file.write_all(body.as_bytes())?;
        file.sync_all()?;
        std::fs::rename(&tmp, sst_dir.join(MANIFEST))
    })();
    if let Err(e) = written {
        // The temp is never read; `open` removes it if this fails too.
        let _ = std::fs::remove_file(&tmp);
        return Err(e.into());
    }
    sync_dir(sst_dir)?;
    Ok(())
}

/// The manifest in `sst_dir`: the live SST names oldest → newest, or `None`
/// when there is none (a directory from before the manifest).
fn read(sst_dir: &Path) -> Result<Option<Vec<String>>> {
    let text = match std::fs::read_to_string(sst_dir.join(MANIFEST)) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    parse(&text).map(Some)
}

pub(super) fn parse(text: &str) -> Result<Vec<String>> {
    let corrupt = |why: &str| Error::SstCorrupted(format!("SST manifest: {why}"));
    let body_end = text
        .trim_end_matches('\n')
        .rfind('\n')
        .map(|i| i + 1)
        .ok_or_else(|| corrupt("too short"))?;
    let (body, trailer) = text.split_at(body_end);
    let stored = trailer
        .trim_end_matches('\n')
        .strip_prefix(CRC_PREFIX)
        .and_then(|hex| u32::from_str_radix(hex, 16).ok())
        .ok_or_else(|| corrupt("no checksum line"))?;
    if crc32fast::hash(body.as_bytes()) != stored {
        return Err(corrupt("checksum mismatch"));
    }
    let mut lines = body.lines();
    if lines.next() != Some(HEADER) {
        return Err(corrupt("unknown header"));
    }
    lines
        .map(|name| {
            sst_id(name)
                .map(|_| name.to_string())
                .ok_or_else(|| corrupt("a line is not an SST file name"))
        })
        .collect()
}

/// The id of an SST file name (`NNNNNNNN.sst`), or `None` for any other name.
fn sst_id(name: &str) -> Option<u64> {
    let stem = name.strip_suffix(".sst")?;
    if stem.is_empty() || !stem.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    stem.parse().ok()
}

fn names_of(ssts: &[Arc<SstReader>]) -> Result<Vec<String>> {
    ssts.iter()
        .map(|sst| {
            sst.path()
                .file_name()
                .and_then(|n| n.to_str())
                .map(str::to_string)
                .ok_or_else(|| Error::SstCorrupted("SST path has no file name".into()))
        })
        .collect()
}

/// Delete each path in `paths`, keeping the ones whose delete failed.
pub(super) fn sweep(paths: &mut Vec<PathBuf>) {
    paths.retain(|path| {
        let deleted = remove_if_present(path).is_ok();
        if deleted {
            // CRASH BOUNDARY: some obsolete SSTs deleted, others not yet. The
            // manifest no longer names any of them, so a reopen deletes the
            // rest and never reads them.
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

/// Make a rename into `dir` durable. Windows cannot open a directory as a
/// file to fsync it; NTFS journals the rename's metadata itself.
fn sync_dir(dir: &Path) -> Result<()> {
    #[cfg(unix)]
    std::fs::File::open(dir)?.sync_all()?;
    #[cfg(not(unix))]
    let _ = dir;
    Ok(())
}
