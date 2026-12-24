//! Crash-recovery fuzz harness for the LSM storage engine (Overboard cmqshgpnx).
//!
//! Gated on the `crash-fuzz` feature so the whole file vanishes from a default
//! build. Run with:
//!
//! ```text
//! cargo test -p rhypedb-storage --features crash-fuzz --test crash_fuzz
//! ```
//!
//! - Inc 1 wired the injection sites and proved the simulated-crash → teardown →
//!   cold-reopen loop is faithful (`smoke_*`).
//! - Inc 2 (this) adds the seeded deterministic workload generator + the
//!   `verify_recovered` oracle, sweeps every WAL/flush boundary across seeds,
//!   and a TornTail power-loss test.
//!
//! ## Oracle model
//!
//! A workload commits transactions over a small fixed keyspace, recording the
//! last committed value per key in a SHADOW model (updated only after
//! `commit()` returns `Ok`). One injected crash interrupts either a commit (WAL
//! sites) or an explicit flush (flush sites). After teardown + cold reopen, the
//! oracle asserts:
//!
//! - **Flush-site crash:** the recovered keyspace equals the shadow EXACTLY — a
//!   flush is never allowed to lose, duplicate, or resurrect committed data.
//! - **WAL-site crash:** the in-flight transaction is ATOMIC — the recovered
//!   keyspace equals the shadow (txn reverted) OR the shadow with the in-flight
//!   writes applied (txn survived). Any other result is a torn/partial write and
//!   fails. Which of the two is
//!   exact per site: see `oracle::run_case`.
//!
//! Transactions write keys, delete keys and delete ranges of keys; a range delete
//! is a write like any other to the oracle. `range_mark` covers the first one a
//! store ever commits, which makes the store unreadable for older releases
//! before it writes anything.
//!
//! `group_commit` crashes several commits that share one fsync: those that
//! survive are the first few, in commit order, each of them whole.
//!
//! Plus: recovery is IDEMPOTENT (a second cold reopen yields the identical
//! state, catching double-replay), the recovered tree is writable and its
//! versioning advanced past recovery (a probe commit), and the data-dir lock was
//! released (the reopens succeed at all).
#![cfg(feature = "crash-fuzz")]

mod compaction;
mod group_commit;
mod oracle;
mod range_mark;
mod snapshot;
mod wal_flush;
mod workload;
