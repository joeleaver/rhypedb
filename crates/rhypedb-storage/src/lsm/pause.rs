//! Test-only pause points inside the tree's flush and read paths, and fail
//! points where it writes files.
//!
//! A unit test installs a hook on one tree (`LsmCore::set_pause_hook`); the
//! tree calls it at each [`PausePoint`] it reaches, and the hook may block
//! there while the test drives another thread into the window. This is how the
//! flush/read interleavings are tested deterministically instead of by
//! hammering threads and hoping the scheduler lands in a few-instruction gap.
//!
//! A fail point is the same idea for errors: a test installs a hook
//! (`LsmCore::set_fail_hook`) that may make the step at a [`FailPoint`] fail,
//! as a full disk or an I/O error would, so the tree's handling of a failed
//! flush is tested without filling a real disk.
//!
//! Outside `cfg(test)` there are no hook fields, [`LsmCore::pause_point`] is an
//! empty `#[inline(always)]` function and [`LsmCore::fail_point`] always
//! returns `Ok`, so shipped code is unchanged. The enums themselves are always
//! compiled because they are those functions' argument types.

use super::LsmCore;
use crate::Result;

/// A place in the tree's code where a test may pause the calling thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PausePoint {
    /// In a flush, just after the active memtable has been frozen and a fresh
    /// one installed, before the frozen memtable is written to an SST.
    FlushAfterRotate,
    /// In a read, just after the reader has taken its view of the tree's
    /// sources and before it reads any of them.
    ReadAfterView,
    /// In a commit that leads a group, holding every lock the group needs, just
    /// before it takes the queued commits.
    GroupBeforeGather,
    /// In the same, once the group is written, applied and visible, and before
    /// anyone is answered.
    GroupBeforeAnswer,
}

/// A step in a flush, or in marking a store before its first range delete, that
/// a test may make fail.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FailPoint {
    /// Writing a frozen memtable's SST, before anything is written.
    WriteSst,
    /// Replacing the WAL with a fresh one, once its rows are all in SSTs:
    /// after the fresh file is written, before it takes the WAL's place.
    ResetWal,
    /// Renaming the fresh WAL over the live one: the rename itself fails.
    InstallWal,
    /// Making the fresh WAL's rename durable by syncing its directory, after
    /// the rename has succeeded.
    SyncWalDir,
    /// Writing the empty SST that marks a store before its first range delete.
    WriteRangeMark,
}

/// What a test installs: called with every [`PausePoint`] the tree reaches.
#[cfg(test)]
pub(crate) type PauseHook = std::sync::Arc<dyn Fn(PausePoint) + Send + Sync>;

/// What a test installs: called with every [`FailPoint`] the tree reaches; an
/// `Err` becomes that step's error.
#[cfg(test)]
pub(crate) type FailHook = std::sync::Arc<dyn Fn(FailPoint) -> Result<()> + Send + Sync>;

impl LsmCore {
    /// Reach `point`: runs the installed test hook, if any. A no-op outside
    /// `cfg(test)`.
    #[inline(always)]
    pub(super) fn pause_point(&self, point: PausePoint) {
        #[cfg(test)]
        {
            // Clone the hook out so it runs without the slot's lock held: a
            // hook that blocks must not stop another thread reaching its own
            // pause point.
            let hook = self.pause_hook.lock().clone();
            if let Some(hook) = hook {
                hook(point);
            }
        }
        #[cfg(not(test))]
        let _ = point;
    }

    /// Install (or with `None`, remove) this tree's pause hook.
    #[cfg(test)]
    pub(crate) fn set_pause_hook(&self, hook: Option<PauseHook>) {
        *self.pause_hook.lock() = hook;
    }

    /// Reach `point`: the installed test hook's verdict, if any. Always `Ok`
    /// outside `cfg(test)`.
    #[inline(always)]
    pub(super) fn fail_point(&self, point: FailPoint) -> Result<()> {
        #[cfg(test)]
        {
            let hook = self.fail_hook.lock().clone();
            if let Some(hook) = hook {
                return hook(point);
            }
        }
        let _ = point;
        Ok(())
    }

    /// Install (or with `None`, remove) this tree's fail hook.
    #[cfg(test)]
    pub(crate) fn set_fail_hook(&self, hook: Option<FailHook>) {
        *self.fail_hook.lock() = hook;
    }
}
