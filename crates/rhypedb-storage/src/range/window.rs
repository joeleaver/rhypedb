//! A cursor over an in-memory sorted map (a memtable, or a transaction's
//! statement writes) that OWNS its handle on the map.
//!
//! A map iterator borrows the map, so an owned cursor cannot keep one. It
//! copies a small window of entries (handles, not bytes) instead, and looks the
//! map up again from the window's last key when that runs out. The window
//! starts tiny, so reading one row costs a few entries, and doubles up to a
//! fixed cap, so a long walk pays for a lookup only once per window.

use std::collections::VecDeque;
use std::ops::Bound;

use bytes::Bytes;

use crate::Result;

use super::{InternalCursor, KeyRange, RawEntry, ReadCount, ScanDirection, note_read};

const FIRST_WINDOW: usize = 4;
const MAX_WINDOW: usize = 64;

/// A sorted map a [`WindowCursor`] can walk.
pub(crate) trait WindowSource {
    /// Append to `out` the first `max` entries inside the lower bound `from`,
    /// ascending (forward), or the last `max` inside the upper bound `from`,
    /// descending (reverse).
    fn read_window(
        &self,
        from: Bound<&[u8]>,
        direction: ScanDirection,
        max: usize,
        out: &mut VecDeque<RawEntry>,
    );
}

pub(crate) struct WindowCursor<S> {
    source: S,
    direction: ScanDirection,
    window: VecDeque<RawEntry>,
    /// The last key copied into a window: where the next one resumes. `None`
    /// when there is nothing more to read.
    resume: Option<Bytes>,
    window_size: usize,
}

impl<S: WindowSource> WindowCursor<S> {
    pub(crate) fn new(source: S) -> Self {
        Self {
            source,
            direction: ScanDirection::Forward,
            window: VecDeque::new(),
            resume: None,
            window_size: FIRST_WINDOW,
        }
    }

    fn fill(&mut self, from: Bound<&[u8]>) {
        self.source
            .read_window(from, self.direction, self.window_size, &mut self.window);
        note_read(ReadCount { entries: self.window.len(), ..ReadCount::default() });
        // A short window reached the end of the map.
        self.resume = if self.window.len() < self.window_size {
            None
        } else {
            self.window.back().map(|(key, _)| key.clone())
        };
        self.window_size = (self.window_size * 2).min(MAX_WINDOW);
    }

    /// Infallible [`InternalCursor::seek`].
    pub(crate) fn seek_window(
        &mut self,
        from: Bound<&[u8]>,
        direction: ScanDirection,
    ) -> Option<RawEntry> {
        self.direction = direction;
        self.window.clear();
        self.window_size = FIRST_WINDOW;
        self.fill(from);
        self.window.pop_front()
    }

    /// Infallible [`InternalCursor::step`].
    pub(crate) fn step_window(&mut self) -> Option<RawEntry> {
        if self.window.is_empty() {
            let last = self.resume.take()?;
            self.fill(Bound::Excluded(&last));
        }
        self.window.pop_front()
    }
}

impl<S: WindowSource> InternalCursor for WindowCursor<S> {
    fn seek(
        &mut self,
        from: Bound<&[u8]>,
        direction: ScanDirection,
        _range: &KeyRange,
    ) -> Result<Option<RawEntry>> {
        Ok(self.seek_window(from, direction))
    }

    fn step(&mut self, _range: &KeyRange) -> Result<Option<RawEntry>> {
        Ok(self.step_window())
    }
}
