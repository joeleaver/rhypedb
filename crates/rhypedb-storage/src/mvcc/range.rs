//! The finished statements' writes of a transaction, as a range scan reads them:
//! shared, so that the scan can outlive the transaction.

use std::collections::{BTreeMap, VecDeque};
use std::ops::Bound;
use std::sync::Arc;

use bytes::Bytes;

use crate::range::window::WindowSource;
use crate::range::{RawEntry, ScanDirection};

use super::Transaction;

/// The writes of a transaction's finished statements, by user key (see
/// [`Transaction::end_statement`]).
pub(crate) type StatementWrites = BTreeMap<Bytes, Option<Bytes>>;

impl Transaction {
    /// The finished statements' writes as of now. Shared, not copied: a later
    /// [`end_statement`](Transaction::end_statement) leaves this value alone.
    pub(crate) fn statement_writes(&self) -> Option<Arc<StatementWrites>> {
        let visible = &self.statements.as_ref()?.visible;
        (!visible.is_empty()).then(|| Arc::clone(visible))
    }
}

impl WindowSource for Arc<StatementWrites> {
    fn read_window(
        &self,
        from: Bound<&[u8]>,
        direction: ScanDirection,
        max: usize,
        out: &mut VecDeque<RawEntry>,
    ) {
        match direction {
            ScanDirection::Forward => out.extend(
                self.range::<[u8], _>((from, Bound::Unbounded))
                    .take(max)
                    .map(|(k, v)| (k.clone(), v.clone())),
            ),
            ScanDirection::Reverse => out.extend(
                self.range::<[u8], _>((Bound::Unbounded, from))
                    .rev()
                    .take(max)
                    .map(|(k, v)| (k.clone(), v.clone())),
            ),
        }
    }
}
