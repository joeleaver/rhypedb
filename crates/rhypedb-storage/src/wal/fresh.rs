//! Replacing the WAL with a fresh, empty one once a flush has put every row
//! it holds into SSTs.
//!
//! The fresh WAL is written beside the live one, as `<wal>.tmp`, made durable,
//! and renamed over it. Until the rename the live WAL is untouched, so a
//! failure anywhere before it (a full disk, an I/O error) leaves the tree
//! appending to a whole WAL, and the next flush simply tries again. Truncating
//! the live file in place instead could fail between the truncate and the
//! header write and leave a WAL with no framing header that later appends
//! would then extend, which a reopen would misread.

use std::fs::{File, OpenOptions};
use std::io::Read;
use std::path::{Path, PathBuf};

use super::faults::{self, Step};
use super::{WAL_MAGIC, Wal};
use crate::Result;

/// A fresh WAL written beside the live one and not yet in its place.
pub struct FreshWal {
    tmp: PathBuf,
    path: PathBuf,
    file: File,
    len: u64,
}

/// The sibling a fresh WAL for `path` is written to before it replaces it.
pub fn fresh_tmp_path(path: &Path) -> PathBuf {
    let mut s = path.to_path_buf().into_os_string();
    s.push(".tmp");
    PathBuf::from(s)
}

impl FreshWal {
    /// Write a durable, empty framed WAL beside the one at `path`. A file
    /// left at the temporary path by an earlier failure or crash is replaced.
    pub fn prepare(path: &Path) -> Result<Self> {
        Self::write(
            path,
            &WAL_MAGIC[..],
            WAL_MAGIC.len() as u64,
            [Step::FreshWrite, Step::FreshSync],
        )
    }

    /// Write the first `len` bytes of `contents`, a whole WAL, to a durable
    /// file beside the one at `path`, a buffer at a time, so a large WAL is
    /// never held in memory. `contents` ending sooner is an error. `steps` are
    /// the write and the fsync, for a test to fail.
    pub(super) fn write(
        path: &Path,
        contents: impl Read,
        len: u64,
        steps: [Step; 2],
    ) -> Result<Self> {
        const BUFFER: usize = 64 * 1024;
        let tmp = fresh_tmp_path(path);
        let written = (|| {
            let mut file = OpenOptions::new()
                .create(true)
                .write(true)
                .truncate(true)
                .open(&tmp)?;
            let mut contents = contents.take(len);
            let mut buf = vec![0; BUFFER.min(len as usize)];
            let mut left = len;
            while left > 0 {
                let n = match contents.read(&mut buf) {
                    Ok(0) => return Err(std::io::Error::from(std::io::ErrorKind::UnexpectedEof)),
                    Ok(n) => n,
                    Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                    Err(e) => return Err(e),
                };
                faults::write_all(&mut file, path, steps[0], &buf[..n])?;
                left -= n as u64;
            }
            faults::sync(&file, path, steps[1])?;
            Ok(file)
        })();
        match written {
            Ok(file) => Ok(Self {
                tmp,
                path: path.to_path_buf(),
                file,
                len,
            }),
            Err(e) => {
                remove_tmp(&tmp);
                Err(e.into())
            }
        }
    }

    /// Put the fresh WAL in the live one's place and return it, open for
    /// appends. On a failed rename the live WAL is untouched and the fresh
    /// file is removed.
    ///
    /// Once the rename succeeds the live WAL's name refers to the fresh file,
    /// so the caller must switch its appends to the returned WAL even when
    /// making the rename durable then fails (see [`Self::sync_dir`]): appends
    /// to the old handle would reach a file no name refers to.
    pub fn install(self) -> Result<Wal> {
        self.install_with(|from, to| Ok(std::fs::rename(from, to)?))
    }

    /// [`Self::install`], with `rename` moving the fresh file (its first
    /// argument) over the live WAL (its second). A flush passes a rename that
    /// a test can make fail, as a real rename can, to check what a failed
    /// rename leaves behind.
    pub fn install_with(self, rename: impl FnOnce(&Path, &Path) -> Result<()>) -> Result<Wal> {
        if let Err(e) = rename(&self.tmp, &self.path) {
            remove_tmp(&self.tmp);
            return Err(e);
        }
        Ok(Wal::at(self.path, self.file, self.len))
    }

    /// Give up on this fresh WAL: remove it, leaving the live one in place.
    pub fn discard(self) {
        remove_tmp(&self.tmp);
    }

    /// Make the rename of a fresh WAL into `wal_path`'s directory durable.
    /// Windows cannot open a directory as a file to fsync it; NTFS journals
    /// the rename's metadata itself.
    pub fn sync_dir(wal_path: &Path) -> Result<()> {
        #[cfg(unix)]
        if let Some(dir) = wal_path.parent() {
            // A bare file name is in the current directory.
            let dir = if dir.as_os_str().is_empty() {
                Path::new(".")
            } else {
                dir
            };
            File::open(dir)?.sync_all()?;
        }
        #[cfg(not(unix))]
        let _ = wal_path;
        Ok(())
    }
}

/// Remove a fresh WAL that will not be installed. A failure to remove it is
/// harmless: nothing reads the temporary path, and the next
/// [`FreshWal::prepare`] truncates whatever is there.
fn remove_tmp(tmp: &Path) {
    let _ = std::fs::remove_file(tmp);
}
