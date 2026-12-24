//! [`KeyLog`]: the keys of recent commits, which a range delete is checked
//! against (see [`crate::range_delete`], "Conflicts").

use std::collections::VecDeque;

use bytes::Bytes;

use crate::range_delete::RangeUnion;

/// Capacity of the key log, in bytes. Entries normally go as soon as no open
/// transaction predates them; the cap only bites while one stays open across a
/// long stretch of other commits, and then only range deletes are refused.
pub(crate) const MAX_KEY_LOG_BYTES: usize = 16 << 20;

/// What an entry costs beside its keys, so that a stream of tiny commits is
/// bounded too.
const ENTRY_OVERHEAD: usize = std::mem::size_of::<(u64, KeyBuf)>() + 16;

/// The keys of one commit: `[len u32][key]`, one after the other.
#[derive(Debug)]
pub(super) struct KeyBuf(Box<[u8]>);

impl KeyBuf {
    /// Copy `keys`, or `None` when they alone would not fit the log.
    pub(super) fn copy<'a>(
        keys: impl Iterator<Item = &'a Bytes> + Clone,
        cap: usize,
    ) -> Option<Self> {
        let size: usize = keys.clone().map(|k| 4 + k.len()).sum();
        if size > cap {
            return None;
        }
        let mut buf = Vec::with_capacity(size);
        for k in keys {
            buf.extend_from_slice(&(k.len() as u32).to_ne_bytes());
            buf.extend_from_slice(k);
        }
        Some(Self(buf.into_boxed_slice()))
    }

    fn keys(&self) -> impl Iterator<Item = &[u8]> {
        let mut rest = &self.0[..];
        std::iter::from_fn(move || {
            let (len, tail) = rest.split_first_chunk::<4>()?;
            let (key, tail) = tail.split_at(u32::from_ne_bytes(*len) as usize);
            rest = tail;
            Some(key)
        })
    }
}

#[derive(Debug)]
pub(super) struct KeyLog {
    /// Commit version → its keys, oldest first.
    entries: VecDeque<(u64, KeyBuf)>,
    bytes: usize,
    /// The log knows nothing of commits at or below this version.
    trimmed_through: u64,
}

impl KeyLog {
    /// A log that starts after the commit at `version`.
    pub(super) fn starting_after(version: u64) -> Self {
        Self { entries: VecDeque::new(), bytes: 0, trimmed_through: version }
    }

    /// Record a commit's keys; `None` when they were too many to copy.
    pub(super) fn push(&mut self, commit_version: u64, keys: Option<KeyBuf>, cap: usize) {
        match keys {
            Some(keys) => {
                self.bytes += keys.0.len() + ENTRY_OVERHEAD;
                self.entries.push_back((commit_version, keys));
                while self.bytes > cap {
                    let (version, _) = self.pop().expect("bytes are held by entries");
                    self.trimmed_through = version;
                }
            }
            None => {
                self.entries.clear();
                self.bytes = 0;
                self.trimmed_through = commit_version;
            }
        }
    }

    fn pop(&mut self) -> Option<(u64, KeyBuf)> {
        let popped = self.entries.pop_front()?;
        self.bytes -= popped.1.0.len() + ENTRY_OVERHEAD;
        Some(popped)
    }

    /// Drop the entries no open transaction predates.
    pub(super) fn trim_below(&mut self, min_active: u64) {
        while self.entries.front().is_some_and(|(version, _)| *version < min_active) {
            self.pop();
        }
    }

    #[cfg(test)]
    pub(super) fn size(&self) -> (usize, usize) {
        (self.entries.len(), self.bytes)
    }

    /// Whether a commit after `snapshot` wrote a key in `ranges`, or may have.
    pub(super) fn conflicts(&self, ranges: &RangeUnion, snapshot: u64) -> bool {
        snapshot < self.trimmed_through
            || self
                .entries
                .iter()
                .filter(|(version, _)| *version > snapshot)
                .any(|(_, keys)| keys.keys().any(|k| ranges.contains(k)))
    }
}
