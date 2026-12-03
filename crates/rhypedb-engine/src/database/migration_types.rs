//! The types of the field-type migration machinery: the public plan, summary,
//! progress, quarantine and event types, the event hub that fans events out to
//! subscribers, and the in-memory state (driver signal and handle, the
//! migrating-field write hook) a running migration keeps on the core.

use std::sync::Arc;
use std::sync::atomic::Ordering;

use rhypedb_schema::FieldType;

use crate::error::EngineError;

/// Completion signal for a migration driver (shadow-field card 3/5). `finished`
/// flips true when the driver stops (any disposition); `wait_take_error` blocks
/// on the condvar until then and TAKES the terminal error (worker convert error
/// / cutover refusal) the ASYNC create driver recorded — the inline resume path
/// propagates its error through the normal return, so it leaves the error
/// `None`. The `finished` atomic doubles as a lock-free check for the
/// registration gate (reap a finished leftover without taking the inner mutex).
/// Shared (`Arc`) between the registry entry and the driver, so the driver can
/// signal completion even after `Database::drop` has drained the registry.
pub(super) struct MigrationSignal {
    finished: std::sync::atomic::AtomicBool,
    error: parking_lot::Mutex<Option<EngineError>>,
    cv: parking_lot::Condvar,
}

impl MigrationSignal {
    pub(super) fn new() -> Self {
        Self {
            finished: std::sync::atomic::AtomicBool::new(false),
            error: parking_lot::Mutex::new(None),
            cv: parking_lot::Condvar::new(),
        }
    }

    /// Driver: record the terminal error (if any) + wake every waiter. Setting
    /// `finished` UNDER the error mutex (the same one `wait_take_error` parks on)
    /// is what rules out a lost wakeup.
    pub(super) fn mark_done(&self, error: Option<EngineError>) {
        let mut g = self.error.lock();
        *g = error;
        self.finished
            .store(true, std::sync::atomic::Ordering::Release);
        self.cv.notify_all();
    }

    /// Lock-free "the driver has stopped" check for the registration gate.
    pub(super) fn is_finished(&self) -> bool {
        self.finished.load(std::sync::atomic::Ordering::Acquire)
    }

    /// Waiter: block until the driver stops, then TAKE the terminal error (so a
    /// second waiter sees `None` — the durable plan status is the multi-waiter
    /// source of truth).
    pub(super) fn wait_take_error(&self) -> Option<EngineError> {
        let mut g = self.error.lock();
        while !self.finished.load(std::sync::atomic::Ordering::Acquire) {
            self.cv.wait(&mut g);
        }
        g.take()
    }
}

/// A registered in-flight migration driver (shadow-field card 3/5). One per
/// `plan_id` (the registration is the double-driver gate). The ASYNC create
/// driver does NOT remove its own entry on exit — it just `mark_done`s the
/// signal and returns; the entry (with its still-joinable handle) is reaped by
/// `wait_for_migration` (join + remove), by the registration gate (a finished
/// leftover), or by `Database::drop` (drain + join). Keeping the handle until a
/// JOIN is what makes a `wait; drop; reopen` sequence race-free.
pub(super) struct MigrationDriver {
    /// Run/Pause/Cancel byte (`catalog::migration_control`), polled by every
    /// partition worker BETWEEN chunks. `pause_migration`/`cancel_migration`
    /// store into it; `Database::drop` stores PAUSE.
    pub(super) control: Arc<std::sync::atomic::AtomicU8>,
    /// Completion signal — `wait_for_migration` blocks on it.
    pub(super) signal: Arc<MigrationSignal>,
    /// `Some` for the async create driver (its detached thread, joined by
    /// `wait_for_migration` / `Database::drop`); `None` for an inline resume /
    /// auto-resume drive (which runs on the calling thread — no thread to join,
    /// and its `InlineDriveGuard` removes the entry synchronously on exit).
    pub(super) handle: Option<std::thread::JoinHandle<()>>,
}

/// A per-`(type, field)` double-write hook for an in-flight chunked field-type
/// migration (shadow-field card 2). A writer touching the field stamps a
/// converted `<field>__shadow` sibling via this hook so the write carries the
/// migration forward instead of being rejected.
pub(crate) struct MigratingFieldHook {
    pub field_name: String,
    /// `None` = the plan's pinned converter is not registered in this
    /// `Database` yet (e.g. a fresh open before `register_converter`). A write
    /// to the field then FAILS CLOSED (`MigrationFieldConverterUnresolved`,
    /// card 2b) rather than land source-only with no shadow — which cutover
    /// would later refuse. Resolves to `Some` once the converter is registered
    /// and the hook is re-armed.
    pub converter: Option<crate::catalog::RegisteredConverter>,
    /// On-disk kind the converter must produce (validates converter output).
    pub target_kind: u8,
    /// Pinned converter version; stamped onto each `<field>__shadow_cv` sibling
    /// so cutover can refuse a shadow written by a stale converter (card 2c).
    pub converter_version: u32,
    pub plan_id: u64,
}

/// True if `key` is a card-2 migration shadow sibling (`<field>__shadow` or
/// `<field>__shadow_cv`) — siblings written into the object blob during a
/// migration that must never leak to callers. (The `__`-infix namespace is
/// reserved, like the `__cover` covers.)
pub(crate) fn is_shadow_sibling_key(key: &str) -> bool {
    key.ends_with("__shadow") || key.ends_with("__shadow_cv")
}

/// Spec for a chunked field-type migration (shadow-field card 1/5). The
/// converter must already be registered via [`Database::register_converter`]
/// under `(converter_name, converter_version)` — the pair is pinned in the
/// persisted plan so a restart re-resolves the same body (a missing or
/// version-skewed converter parks the plan `AwaitingConverter` on resume
/// rather than running the wrong logic).
#[derive(Debug, Clone)]
pub struct MigrationPlanSpec {
    pub type_name: String,
    pub field_name: String,
    pub target_field_type: rhypedb_schema::FieldType,
    pub converter_name: String,
    pub converter_version: u32,
    /// Objects converted per chunk commit; `0` uses the engine default
    /// (`DEFAULT_MIGRATION_CHUNK_SIZE`). Smaller = more frequent cursor
    /// commits (lower re-do on crash) at more fsyncs.
    pub chunk_size: u64,
    /// Card 4: per-row converter-failure policy (default `Stop`).
    pub error_policy: crate::catalog::ErrorPolicy,
    /// Card 4: when `true`, run the converter over every row to estimate
    /// `objects_converted`/`error_count` but write NOTHING and never cut over —
    /// a preflight. Default `false`.
    pub dry_run: bool,
    /// Card 4: cap on quarantined/errored rows; exceeding it auto-stops the
    /// migration (`Failed`). `0` → `DEFAULT_QUARANTINE_CAP` (100K).
    pub quarantine_cap: u64,
    /// Card 5: override the number of parallel backfill workers. `None` →
    /// auto (one per CPU, capped at 8). Clamped into `1..=MAX_PARALLEL_DEGREE`.
    pub parallel_degree: Option<u8>,
}

impl Default for MigrationPlanSpec {
    /// Defaults for the non-identifying knobs (card 4): `Stop` policy, not a
    /// dry-run, engine-default chunk size + quarantine cap. The identifying
    /// fields (type/field/target/converter) are placeholders the caller MUST
    /// override — provided only so `..Default::default()` can supply the card-4
    /// knobs without every call site spelling them out.
    fn default() -> Self {
        Self {
            type_name: String::new(),
            field_name: String::new(),
            target_field_type: rhypedb_schema::FieldType::Scalar(rhypedb_schema::ScalarType::I64),
            converter_name: String::new(),
            converter_version: 0,
            chunk_size: 0,
            error_policy: crate::catalog::ErrorPolicy::Stop,
            dry_run: false,
            quarantine_cap: 0,
            parallel_degree: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct MigrationSummary {
    pub plan_id: u64,
    pub type_name: String,
    pub field_name: String,
    /// The field type this plan migrates the field TO. `None` only for a
    /// non-scalar target (which `change_field_type` rejects, so in practice
    /// always `Some`). Lets the server build the post-cutover schema for an
    /// in-place hot-reload without a `catalog → Schema` reconstructor.
    pub target_field_type: Option<FieldType>,
    pub status: crate::catalog::MigrationStatus,
    /// Highest object id whose conversion is durably committed.
    pub cursor: u64,
    /// Observability counter — completion is proven by an exhaustion scan,
    /// not by this value (a torn re-scan can double-count).
    pub objects_converted: u64,
    pub chunk_size: u64,
    pub converter_name: String,
    pub converter_version: u32,
    pub created_at_ms: u64,
    /// Card 4: rows whose converter failed during backfill (a historical count;
    /// the live unresolved-quarantine count is `list_quarantined().len()`).
    pub error_count: u64,
    /// Card 4: per-row failure policy.
    pub error_policy: crate::catalog::ErrorPolicy,
    /// Card 4: a dry-run preflight (wrote nothing, never cut over).
    pub dry_run: bool,
}

/// Operator-facing view of one quarantined row (card 4,
/// [`Database::list_quarantined`]).
#[derive(Debug, Clone)]
pub struct QuarantineEntry {
    pub object_id: u64,
    pub error_msg: String,
    pub errored_at_ms: u64,
    pub attempted_converter_name: String,
}

/// One partition's live progress within a parallel migration (card 5,
/// [`Database::query_migration_progress`]). A legacy single-worker plan is
/// reported as one synthetic partition over `[1, id_upper_bound)`.
#[derive(Debug, Clone)]
pub struct PartitionProgress {
    pub idx: u8,
    /// Inclusive low / exclusive high object-id bound the worker owns.
    pub lo: u64,
    pub hi: u64,
    /// Highest object id whose shadow is durably committed in this partition.
    pub cursor: u64,
    pub objects_converted: u64,
    pub errors: u64,
    pub done: bool,
}

/// Live progress snapshot of one migration plan (card 5,
/// [`Database::query_migration_progress`]). Aggregates the per-partition
/// `c:S:` cursors and derives an ETA from the durable `created_at_ms` and the
/// converted count.
#[derive(Debug, Clone)]
pub struct MigrationProgress {
    pub plan_id: u64,
    pub type_name: String,
    pub field_name: String,
    pub status: crate::catalog::MigrationStatus,
    pub phase: crate::catalog::MigrationPhase,
    pub dry_run: bool,
    pub parallel_degree: Option<u8>,
    /// `id_upper_bound - 1` — the count of object ids in `[1, U)` at plan
    /// creation. The progress denominator. Overcounts if rows in the range
    /// were deleted (converted may never reach this), which is acceptable for a
    /// "wait or come back" ETA.
    pub total_objects: u64,
    pub objects_converted: u64,
    pub errors: u64,
    pub created_at_ms: u64,
    pub now_ms: u64,
    /// Conversion rate over the whole run (`converted / elapsed`). `None`
    /// unless the plan is `Running` with at least one converted row.
    pub objects_per_sec: Option<f64>,
    /// Projected completion wall-clock (unix ms): `now + remaining/rate`.
    /// `None` unless the plan is `Running` with a positive rate.
    pub eta_unix_ms: Option<u64>,
    pub partitions: Vec<PartitionProgress>,
}

/// Filter for [`Database::list_migrations_filtered`] (card 5). A `None` field
/// matches everything; set fields are ANDed.
#[derive(Debug, Clone, Default)]
pub struct MigrationFilter {
    pub status: Option<crate::catalog::MigrationStatus>,
    pub type_name: Option<String>,
}

/// Handle returned by [`Database::start_field_type_migration_async`] (card 5).
/// The operator-facing surface is keyed by `plan_id`; `created_at_ms` is
/// captured once at creation (immutable thereafter) for client-side ETA math.
#[derive(Debug, Clone, Copy)]
pub struct MigrationHandle {
    pub plan_id: u64,
    pub created_at_ms: u64,
}

/// One live event on a migration's progress stream (card 5,
/// [`Database::subscribe_migration_events`]). Events are best-effort and
/// non-replayed: a subscriber attached after an event was published never sees
/// it (poll [`Database::query_migration_progress`] for the current state).
/// Every variant carries `plan_id` so the hub can filter per subscriber.
#[derive(Debug, Clone)]
pub enum MigrationEvent {
    /// A partition worker committed one chunk of shadow backfill.
    ChunkCompleted {
        plan_id: u64,
        partition_idx: u8,
        cursor: u64,
        objects_converted: u64,
    },
    /// A partition exhausted its `[lo, hi)` range (durable `done`).
    PartitionDone { plan_id: u64, partition_idx: u8 },
    /// The cutover pass began (all partitions backfilled).
    CutoverStarted { plan_id: u64 },
    /// The cutover pass completed; the catalog kind is flipped.
    CutoverDone { plan_id: u64 },
    /// A terminal cancel's rollback pass began (card 5 — stripping shadows).
    RollbackStarted { plan_id: u64 },
    /// The plan reached a new durable status (Completed / Cancelled /
    /// DryRunCompleted / Failed).
    StatusChanged {
        plan_id: u64,
        status: crate::catalog::MigrationStatus,
    },
    /// The driver surfaced a terminal error (the plan parked `Failed`).
    Failed { plan_id: u64, message: String },
}

impl MigrationEvent {
    pub fn plan_id(&self) -> u64 {
        match self {
            MigrationEvent::ChunkCompleted { plan_id, .. }
            | MigrationEvent::PartitionDone { plan_id, .. }
            | MigrationEvent::CutoverStarted { plan_id }
            | MigrationEvent::CutoverDone { plan_id }
            | MigrationEvent::RollbackStarted { plan_id }
            | MigrationEvent::StatusChanged { plan_id, .. }
            | MigrationEvent::Failed { plan_id, .. } => *plan_id,
        }
    }

    /// True for an event that ENDS a plan's stream — a settled `StatusChanged`
    /// or a `Failed`. (`CutoverDone` is always followed by a `Completed`
    /// `StatusChanged`, so it is not itself terminal.) The hub drops a plan's
    /// subscribers after a terminal event.
    pub fn is_terminal(&self) -> bool {
        match self {
            MigrationEvent::Failed { .. } => true,
            MigrationEvent::StatusChanged { status, .. } => matches!(
                status,
                crate::catalog::MigrationStatus::Completed
                    | crate::catalog::MigrationStatus::Cancelled
                    | crate::catalog::MigrationStatus::DryRunCompleted
            ),
            _ => false,
        }
    }
}

struct MigrationEventSub {
    id: u64,
    plan_id: u64,
    sender: std::sync::mpsc::Sender<MigrationEvent>,
}

/// Per-plan migration event fan-out (card 5). Mirrors `SubscriptionHub`
/// (`rhypedb-subscribe`): `std::sync::mpsc` channels (runtime-agnostic — the
/// engine has no tokio dependency; the server bridges to async for SSE).
/// `publish` is non-blocking (unbounded channel) and never holds a storage txn
/// or `migration_lock` across the send, so a slow/absent consumer cannot
/// backpressure a migration worker. Dead subscribers are reaped lazily on the
/// first failed send (the receiver was dropped).
pub(crate) struct MigrationEventHub {
    subs: parking_lot::RwLock<Vec<MigrationEventSub>>,
    next_id: std::sync::atomic::AtomicU64,
}

impl MigrationEventHub {
    pub(crate) fn new() -> Self {
        Self {
            subs: parking_lot::RwLock::new(Vec::new()),
            next_id: std::sync::atomic::AtomicU64::new(1),
        }
    }

    pub(crate) fn subscribe(
        &self,
        plan_id: u64,
    ) -> (u64, std::sync::mpsc::Receiver<MigrationEvent>) {
        let (sender, receiver) = std::sync::mpsc::channel();
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        self.subs.write().push(MigrationEventSub {
            id,
            plan_id,
            sender,
        });
        (id, receiver)
    }

    pub(crate) fn publish(&self, event: MigrationEvent) {
        let plan = event.plan_id();
        // A terminal event ends the plan's stream — after delivering it, drop ALL
        // of that plan's subscribers (no further events will ever come, so an
        // un-dropped receiver would otherwise linger in `subs` forever; lazy
        // send-failure reaping only fires on a FUTURE publish that never happens).
        let terminal = event.is_terminal();
        let mut dead = Vec::new();
        {
            let subs = self.subs.read();
            for s in subs.iter() {
                if s.plan_id == plan && s.sender.send(event.clone()).is_err() {
                    dead.push(s.id);
                }
            }
        }
        if terminal {
            self.subs.write().retain(|s| s.plan_id != plan);
        } else if !dead.is_empty() {
            self.subs.write().retain(|s| !dead.contains(&s.id));
        }
    }
}
