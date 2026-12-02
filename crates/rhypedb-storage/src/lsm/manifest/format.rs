//! The manifest file: its text format, and how it is read and written.
//!
//! ```text
//! rhypedb sst manifest 1
//! stamp 0123456789abcdef0123456789abcdef
//! live 00000007.sst
//! live 00000009.sst
//! obsolete 00000003.sst 81234 1764667200123456789 9f3a01c2
//! crc32 5d41402a
//! ```
//!
//! * `stamp`: the continuity token of the process that wrote it (see
//!   `crate::lock`), or `none` (a snapshot's manifest, which no process owns).
//! * `live`: the live SSTs, oldest → newest. The order is the read order.
//! * `obsolete`: SSTs a flush or compaction superseded (or never published)
//!   whose delete has not been seen to succeed, each with the [`Fingerprint`]
//!   it had when it was listed, so a later file that merely reuses the name
//!   is never taken for it.
//! * `crc32`: the CRC32 of every byte before that line.

use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

use crate::{Error, Result};

/// The manifest's file name, inside the `sst/` directory (so the directory
/// fsync that makes it durable also makes the SST renames durable).
pub(in crate::lsm) const MANIFEST: &str = "MANIFEST";
pub(in crate::lsm) const MANIFEST_TMP: &str = "MANIFEST.tmp";
/// First line of the manifest: format name and version.
const HEADER: &str = "rhypedb sst manifest 1";
/// Prefix of the last line, followed by the CRC32 (8 lowercase hex digits)
/// of every byte before that line.
const CRC_PREFIX: &str = "crc32 ";
/// How much of a file's end the fingerprint hashes: the footer, the meta
/// block (versions, entry count) and the tail of the filters and index.
const TAIL_BYTES: u64 = 4096;

/// What identifies one particular file behind a name: its length, its
/// modification time, and a CRC32 of its last [`TAIL_BYTES`]. This is a
/// heuristic, not a content hash. A file written later under the same name
/// (an older release reuses the next free number) normally differs in its
/// modification time. On a filesystem with coarse (1 to 2 second) timestamps,
/// a reused name with the same length and tail within one tick would be taken
/// for the original; that is unlikely, since names are reused only after the
/// directory has been emptied of higher numbers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Fingerprint {
    len: u64,
    /// Nanoseconds since the Unix epoch; 0 where the platform has none.
    mtime_ns: u128,
    /// 0 for an entry that is not a regular file (it has no bytes to hash).
    tail_crc: u32,
}

impl Fingerprint {
    /// The fingerprint of the file at `path` now, or `None` if nothing is
    /// there.
    pub(crate) fn of(path: &Path) -> std::io::Result<Option<Self>> {
        let meta = match std::fs::metadata(path) {
            Ok(meta) => meta,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(e),
        };
        let mtime_ns = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_nanos());
        let tail_crc = if meta.is_file() {
            let mut file = std::fs::File::open(path)?;
            let take = meta.len().min(TAIL_BYTES);
            file.seek(SeekFrom::Start(meta.len() - take))?;
            let mut tail = Vec::with_capacity(take as usize);
            file.take(take).read_to_end(&mut tail)?;
            crc32fast::hash(&tail)
        } else {
            0
        };
        Ok(Some(Self {
            len: meta.len(),
            mtime_ns,
            tail_crc,
        }))
    }
}

/// The contents of a manifest file.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct Manifest {
    /// The continuity token it was written under; `None` for a snapshot's.
    pub(crate) stamp: Option<u128>,
    /// Live SST names, oldest → newest.
    pub(crate) live: Vec<String>,
    /// Superseded SSTs not yet seen deleted, with their fingerprints.
    pub(crate) obsolete: Vec<(String, Fingerprint)>,
}

impl Manifest {
    fn encode(&self) -> String {
        let mut body = String::with_capacity(64 + (self.live.len() + self.obsolete.len()) * 64);
        body.push_str(HEADER);
        body.push('\n');
        match self.stamp {
            Some(token) => body.push_str(&format!("stamp {token:032x}\n")),
            None => body.push_str("stamp none\n"),
        }
        for name in &self.live {
            body.push_str(&format!("live {name}\n"));
        }
        for (name, fp) in &self.obsolete {
            body.push_str(&format!(
                "obsolete {name} {} {} {:08x}\n",
                fp.len, fp.mtime_ns, fp.tail_crc
            ));
        }
        let crc = crc32fast::hash(body.as_bytes());
        body.push_str(&format!("{CRC_PREFIX}{crc:08x}\n"));
        body
    }

    /// Parse a manifest file's text. Anything but an intact manifest of this
    /// format is an error naming what is wrong.
    pub(crate) fn parse(text: &str) -> std::result::Result<Self, String> {
        let body_end = text
            .trim_end_matches('\n')
            .rfind('\n')
            .map(|i| i + 1)
            .ok_or("too short")?;
        let (body, trailer) = text.split_at(body_end);
        let stored = trailer
            .trim_end_matches('\n')
            .strip_prefix(CRC_PREFIX)
            .and_then(|hex| u32::from_str_radix(hex, 16).ok())
            .ok_or("no checksum line")?;
        if crc32fast::hash(body.as_bytes()) != stored {
            return Err("checksum mismatch".into());
        }
        let mut lines = body.lines();
        if lines.next() != Some(HEADER) {
            return Err("unknown header".into());
        }
        let stamp = match lines.next().and_then(|l| l.strip_prefix("stamp ")) {
            Some("none") => None,
            Some(hex) => Some(u128::from_str_radix(hex, 16).map_err(|_| "a bad stamp")?),
            None => return Err("no stamp line".into()),
        };
        let mut manifest = Manifest {
            stamp,
            ..Manifest::default()
        };
        let mut seen = std::collections::HashSet::new();
        for line in lines {
            let mut words = line.split(' ');
            let (kind, name) = (words.next(), words.next());
            let name = name
                .filter(|n| sst_id(n).is_some())
                .ok_or("a line does not name an SST file")?;
            if !seen.insert(name) {
                return Err(format!("{name} is listed twice"));
            }
            match kind {
                Some("live") if words.next().is_none() => manifest.live.push(name.to_string()),
                Some("obsolete") => {
                    let fp = parse_fingerprint(&mut words).ok_or("a bad obsolete line")?;
                    manifest.obsolete.push((name.to_string(), fp));
                }
                _ => return Err("a line is neither live nor obsolete".into()),
            }
        }
        Ok(manifest)
    }
}

fn parse_fingerprint<'a>(words: &mut impl Iterator<Item = &'a str>) -> Option<Fingerprint> {
    let len = words.next()?.parse().ok()?;
    let mtime_ns = words.next()?.parse().ok()?;
    let tail_crc = u32::from_str_radix(words.next()?, 16).ok()?;
    words.next().is_none().then_some(Fingerprint {
        len,
        mtime_ns,
        tail_crc,
    })
}

/// Write `manifest` in `sst_dir`, atomically and durably (`MANIFEST.tmp`
/// written, fsynced and renamed over `MANIFEST`, then the directory fsynced).
/// On error the old manifest is still in place unless the rename itself
/// happened (only the directory fsync failed).
pub(crate) fn write(sst_dir: &Path, manifest: &Manifest) -> Result<()> {
    let body = manifest.encode();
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

/// The manifest in `sst_dir`, or `None` when there is none (a directory
/// written before the manifest existed). A damaged one is an error that says
/// how to recover.
pub(super) fn read(sst_dir: &Path) -> Result<Option<Manifest>> {
    let path = sst_dir.join(MANIFEST);
    let text = match std::fs::read(&path) {
        Ok(bytes) => String::from_utf8(bytes).map_err(|_| "not UTF-8".to_string()),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e.into()),
    };
    text.and_then(|t| Manifest::parse(&t))
        .map(Some)
        .map_err(|why| {
            Error::SstCorrupted(format!(
                "the SST manifest {} is damaged ({why}). It records which SSTs a \
             compaction superseded, so the directory cannot be opened safely \
             without it. Restore the data directory from a backup; or move the \
             manifest aside, and the next open takes every *.sst in the \
             directory as live (as releases before the manifest did), at the \
             risk that a superseded SST left on disk brings deleted rows back. \
             See \"SST manifest\" in the operations guide.",
                path.display()
            ))
        })
}

/// The id of an SST file name (`NNNNNNNN.sst`), or `None` for any other name.
pub(super) fn sst_id(name: &str) -> Option<u64> {
    let stem = name.strip_suffix(".sst")?;
    if stem.is_empty() || !stem.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    stem.parse().ok()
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
