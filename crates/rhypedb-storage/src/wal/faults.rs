//! The WAL's file operations that can fail, each behind a named [`Step`] so a
//! test can make it fail the way a full disk or a broken one does.
//!
//! A test installs a hook for one WAL path (`inject`); the WAL calls it, on
//! whichever thread it is running, before each step on that path or on the
//! fresh file about to replace it. The hook may fail the step, look at the
//! files as a crash at that moment would leave them, or block while the test
//! drives another thread. Outside `cfg(test)` there is no hook and these are
//! the plain file operations.
//!
//! A flush has its own `FailPoint`s, in `lsm::pause`, for what it does once the
//! fresh file is written: the rename, the directory sync, and the rest.

use std::fs::File;
use std::io::{self, Write};
use std::path::Path;

/// A file operation on the WAL that a test may make fail.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Step {
    /// Writing a batch. It may fail with part of the batch written.
    Append,
    /// The fsync that makes appended batches durable.
    Sync,
    /// Cutting a failed write off the end of the file.
    Cut,
    /// The fsync that makes the cut durable.
    CutSync,
    /// Writing the fresh WAL that is to replace this one.
    FreshWrite,
    /// The fsync of the fresh WAL, before it is renamed into place.
    FreshSync,
    /// Copying a recovered WAL to a new file at open (`Wal::settle`).
    SettleWrite,
    /// The fsync of that copy.
    SettleSync,
    /// Renaming the copy over the WAL.
    SettleRename,
    /// Syncing the directory after that rename.
    SettleSyncDir,
}

/// `file.write_all(buf)`, as `step` of the WAL at `path`.
#[inline(always)]
pub(super) fn write_all(file: &mut File, path: &Path, step: Step, buf: &[u8]) -> io::Result<()> {
    #[cfg(test)]
    if let Some(fault) = hook::at(path, step) {
        file.write_all(&buf[..fault.written.min(buf.len())])?;
        return Err(fault.kind.into());
    }
    let _ = (path, step);
    file.write_all(buf)
}

/// `file.sync_all()`, as `step` of the WAL at `path`.
#[inline(always)]
pub(super) fn sync(file: &File, path: &Path, step: Step) -> io::Result<()> {
    check(path, step)?;
    file.sync_all()
}

/// `file.set_len(len)`, as `step` of the WAL at `path`.
#[inline(always)]
pub(super) fn set_len(file: &File, path: &Path, step: Step, len: u64) -> io::Result<()> {
    check(path, step)?;
    file.set_len(len)
}

/// Reach `step` of the WAL at `path`, whose operation the caller does itself.
#[inline(always)]
pub(super) fn check(path: &Path, step: Step) -> io::Result<()> {
    #[cfg(test)]
    if let Some(fault) = hook::at(path, step) {
        return Err(fault.kind.into());
    }
    let _ = (path, step);
    Ok(())
}

#[cfg(test)]
pub(crate) use hook::{Fault, inject};

#[cfg(test)]
mod hook {
    use std::io::ErrorKind;
    use std::path::{Path, PathBuf};
    use std::sync::Arc;

    use super::Step;

    /// How a step fails.
    #[derive(Debug, Clone, Copy)]
    pub(crate) struct Fault {
        pub kind: ErrorKind,
        /// For a write: how many of its bytes reach the file first.
        pub written: usize,
    }

    type Hook = Arc<dyn Fn(Step) -> Option<Fault> + Send + Sync>;

    static HOOKS: parking_lot::Mutex<Vec<(PathBuf, Hook)>> = parking_lot::Mutex::new(Vec::new());

    /// The hook on one WAL path; dropping it removes the hook.
    #[must_use]
    pub(crate) struct Injected(PathBuf);

    impl Drop for Injected {
        fn drop(&mut self) {
            HOOKS.lock().retain(|(path, _)| *path != self.0);
        }
    }

    /// Call `hook` before every [`Step`] on the WAL at `path`, until the
    /// returned guard drops. `Some` fails the step.
    pub(crate) fn inject(
        path: &Path,
        hook: impl Fn(Step) -> Option<Fault> + Send + Sync + 'static,
    ) -> Injected {
        HOOKS.lock().push((path.to_path_buf(), Arc::new(hook)));
        Injected(path.to_path_buf())
    }

    pub(super) fn at(path: &Path, step: Step) -> Option<Fault> {
        // Cloned out, so a hook that blocks holds no lock.
        let hook = HOOKS
            .lock()
            .iter()
            .find(|(p, _)| p == path)
            .map(|(_, h)| Arc::clone(h));
        hook.and_then(|hook| hook(step))
    }
}
