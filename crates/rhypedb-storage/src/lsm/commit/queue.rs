//! [`CommitQueue`]: the commits waiting to be written, and who writes them.
//!
//! A commit [`enter`](CommitQueue::enter)s the queue with its transaction and
//! then either leads, if nobody does, or waits. A leader takes commits off the
//! front of the queue, its own first, writes them, answers each, and hands the
//! lead to the commit now at the front. The lead is given up only when the queue
//! is empty, and every queued commit has a thread waiting for its turn, so
//! nothing is ever left in the queue with nobody to write it.
//!
//! Nothing here takes a storage lock, and a waiting thread holds none: a flush
//! that waits for the leader's locks must not wait for its followers too.

use std::collections::VecDeque;
use std::sync::Arc;

use parking_lot::{Condvar, Mutex};

use crate::Result;
use crate::mvcc::{Claims, Transaction};
use crate::wal::LoggedCommit;

/// The most commits a group takes.
pub(in crate::lsm) const MAX_GROUP: usize = 64;
/// About the most bytes a group writes to the WAL, unless its first commit alone
/// is larger: a commit doesn't wait for a huge one behind it.
pub(in crate::lsm) const MAX_GROUP_BYTES: usize = 1 << 20;

#[derive(Default)]
pub(in crate::lsm) struct CommitQueue(Mutex<Queue>);

#[derive(Default)]
struct Queue {
    waiting: VecDeque<Arc<Slot>>,
    /// Whether a thread leads, or has been told to.
    leading: bool,
}

/// One queued commit, shared by its own thread and the leader's.
pub(super) struct Slot {
    /// About the bytes it takes in the WAL.
    bytes: usize,
    state: Mutex<State>,
    changed: Condvar,
}

enum State {
    Waiting(Transaction, Claims),
    /// As `Waiting`, and its own thread is to lead.
    Lead(Transaction, Claims),
    /// With the leader, or back with its own thread.
    Taken,
    Done(Transaction, Result<u64>),
}

/// What a queued commit's own thread does next.
#[derive(Debug, PartialEq, Eq)]
pub(super) enum Turn {
    Lead,
    /// The answer is there.
    Done,
}

/// A commit a leader has taken off the queue, to answer.
pub(super) struct Member {
    slot: Arc<Slot>,
    pub(super) txn: Transaction,
    pub(super) claims: Claims,
}

impl Member {
    /// Hand the transaction back to its own thread with the outcome.
    pub(super) fn answer(self, outcome: Result<u64>) {
        *self.slot.state.lock() = State::Done(self.txn, outcome);
        self.slot.changed.notify_one();
    }
}

impl CommitQueue {
    pub(super) fn enter(&self, txn: Transaction, claims: Claims) -> Arc<Slot> {
        let points = LoggedCommit { version: 0, writes: txn.writes(), ranges: &[] };
        let bytes = points.encoded_len() + txn.ranges().map_or(0, |r| r.heap_bytes());

        let mut queue = self.0.lock();
        let state = match std::mem::replace(&mut queue.leading, true) {
            false => State::Lead(txn, claims),
            true => State::Waiting(txn, claims),
        };
        let slot = Arc::new(Slot { bytes, state: Mutex::new(state), changed: Condvar::new() });
        queue.waiting.push_back(Arc::clone(&slot));
        slot
    }

    /// Take the leader's next group: as many commits off the front as the
    /// limits allow, at least one if there is any.
    pub(super) fn gather(&self) -> Vec<Member> {
        let mut queue = self.0.lock();
        let mut bytes = 0;
        let fitting = queue.waiting.iter().take(MAX_GROUP).take_while(|slot| {
            let first = bytes == 0;
            bytes += slot.bytes;
            first || bytes <= MAX_GROUP_BYTES
        });
        let count = fitting.count();
        queue.waiting.drain(..count).map(Slot::into_member).collect()
    }

    /// Take the leader's own commit off the queue, unless it has been gathered.
    pub(super) fn withdraw(&self, own: &Arc<Slot>) -> Option<Member> {
        let mut queue = self.0.lock();
        let at = queue.waiting.iter().position(|slot| Arc::ptr_eq(slot, own))?;
        queue.waiting.remove(at).map(Slot::into_member)
    }

    /// Stop leading: the commit at the front of the queue leads next, if there
    /// is one. Only for the leader, once, with its own commit off the queue.
    pub(super) fn hand_off(&self) {
        let mut queue = self.0.lock();
        debug_assert!(queue.leading);
        match queue.waiting.front() {
            Some(slot) => slot.lead(),
            None => queue.leading = false,
        }
    }

    #[cfg(test)]
    pub(in crate::lsm) fn waiting(&self) -> usize {
        self.0.lock().waiting.len()
    }

    #[cfg(test)]
    pub(in crate::lsm) fn has_leader(&self) -> bool {
        self.0.lock().leading
    }
}

impl Slot {
    fn into_member(self: Arc<Self>) -> Member {
        let state = std::mem::replace(&mut *self.state.lock(), State::Taken);
        match state {
            State::Waiting(txn, claims) | State::Lead(txn, claims) => {
                Member { slot: self, txn, claims }
            }
            State::Taken | State::Done(..) => unreachable!("only a queued commit is taken"),
        }
    }

    fn lead(&self) {
        let mut state = self.state.lock();
        *state = match std::mem::replace(&mut *state, State::Taken) {
            State::Waiting(txn, claims) => State::Lead(txn, claims),
            other => other,
        };
        self.changed.notify_one();
    }

    /// Wait until this commit is to lead or has been answered.
    pub(super) fn wait(&self) -> Turn {
        let mut state = self.state.lock();
        loop {
            match *state {
                State::Lead(..) => return Turn::Lead,
                State::Done(..) => return Turn::Done,
                State::Waiting(..) | State::Taken => self.changed.wait(&mut state),
            }
        }
    }

    /// The answer, if there is one and it has not been taken yet.
    pub(super) fn take_answer(&self) -> Option<(Transaction, Result<u64>)> {
        let mut state = self.state.lock();
        match std::mem::replace(&mut *state, State::Taken) {
            State::Done(txn, outcome) => Some((txn, outcome)),
            other => {
                *state = other;
                None
            }
        }
    }
}
