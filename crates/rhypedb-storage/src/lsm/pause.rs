//! Test-only pause points inside the tree's flush and read paths.
//!
//! A unit test installs a hook on one tree ([`LsmCore::set_pause_hook`]); the
//! tree calls it at each [`PausePoint`] it reaches, and the hook may block
//! there while the test drives another thread into the window. This is how the
//! flush/read interleavings are tested deterministically instead of by
//! hammering threads and hoping the scheduler lands in a few-instruction gap.
//!
//! Outside `cfg(test)` there is no hook field and [`LsmCore::pause_point`] is an
//! empty `#[inline(always)]` function, so shipped code is unchanged. The enum
//! itself is always compiled because it is that function's argument type.

use super::LsmCore;

/// A place in the tree's code where a test may pause the calling thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PausePoint {
    /// In a flush, just after the active memtable has been frozen and a fresh
    /// one installed, before the frozen memtable is written to an SST.
    FlushAfterRotate,
    /// In a read, just after the reader has taken its view of the tree's
    /// sources and before it reads any of them.
    ReadAfterView,
}

/// What a test installs: called with every [`PausePoint`] the tree reaches.
#[cfg(test)]
pub(crate) type PauseHook = std::sync::Arc<dyn Fn(PausePoint) + Send + Sync>;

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
}
