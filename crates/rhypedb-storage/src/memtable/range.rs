//! Ordered walks over a memtable, for the range scan.

use std::collections::VecDeque;
use std::ops::Bound;
use std::sync::Arc;

use crate::range::window::WindowSource;
use crate::range::{RawEntry, ScanDirection};

use super::MemTable;

impl WindowSource for Arc<MemTable> {
    /// Safe beside concurrent commits: they only add entries, at versions above
    /// any snapshot already taken, so a scan never misses one it should see.
    fn read_window(
        &self,
        from: Bound<&[u8]>,
        direction: ScanDirection,
        max: usize,
        out: &mut VecDeque<RawEntry>,
    ) {
        match direction {
            ScanDirection::Forward => out.extend(
                self.map
                    .range::<[u8], _>((from, Bound::Unbounded))
                    .take(max)
                    .map(|e| (e.key().clone(), e.value().clone())),
            ),
            ScanDirection::Reverse => out.extend(
                self.map
                    .range::<[u8], _>((Bound::Unbounded, from))
                    .rev()
                    .take(max)
                    .map(|e| (e.key().clone(), e.value().clone())),
            ),
        }
    }
}
