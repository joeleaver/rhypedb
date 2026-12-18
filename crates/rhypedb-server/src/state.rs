//! Shared server state: the [`AppState`] that every HTTP handler and
//! binary-protocol connection holds, with accessors for the live database
//! handle, the per-query governor and the request principal.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, AtomicUsize};
use std::sync::Arc;

use arc_swap::ArcSwap;
use rhypedb_engine::database::Database;
use rhypedb_engine::vectorizer::Vectorizer;
use rhypedb_schema::Schema;

use crate::query_cache::QueryCache;

/// What [`AppState::metering_cache`] holds.
pub(crate) type MeteringCounts = (std::time::Instant, Result<(u64, u64), String>);

pub(crate) struct AppState {
    /// The live database handle. Wrapped in `ArcSwap` so an in-place hot-reload
    /// (after a `change_field_type` migration cuts over, or via `/admin/reload`)
    /// can swap in a fresh handle on the SAME storage under the post-cutover
    /// schema — no process restart. Read it via [`AppState::db`].
    pub(crate) db: ArcSwap<Database>,
    pub(crate) vectorizer: Option<Arc<Vectorizer>>,
    pub(crate) query_cache: QueryCache,
    /// Concurrency limit for query execution, which runs on the blocking pool (see
    /// [`run_query`](crate::exec::run_query)): a query is CPU-bound and bounded only by the governor's deadline, so
    /// the number running at once is capped near the core count. Waiting for a slot happens
    /// on the async side, leaving the runtime's workers free for I/O the whole time.
    pub(crate) query_slots: Arc<tokio::sync::Semaphore>,
    /// Card 5: the `RHYPEDB_ADMIN_TOKEN` env value, read ONCE at startup.
    /// `None` → the `/admin/migrations*` routes return 403 (admin disabled);
    /// `Some` → a request must present a matching `Authorization: Bearer <token>`
    /// or get 401. A quick safety net; real RBAC is a separate epic.
    pub(crate) admin_token: Option<String>,
    /// Schema-epoch lock for in-place hot-reload. Every operation that uses the
    /// handle for schema-driven work (query execute, migration `start`) takes
    /// `.read()` for that ONE operation; a reload takes `.write()`, which drains
    /// in-flight readers, swaps `db`, then releases — so nothing straddles the
    /// swap. Uncontended in steady state (writers appear only on reload).
    pub(crate) reload_lock: tokio::sync::RwLock<()>,
    /// Target schemas captured at migration-create time, keyed by `plan_id`, so
    /// the per-plan completion watcher can hot-reload to the post-cutover schema
    /// without reconstructing it from the catalog (no `catalog → Schema` exists).
    /// Entries are removed when the plan settles.
    pub(crate) pending_reload_schemas: std::sync::Mutex<HashMap<u64, Schema>>,
    /// The `--data-dir` the engine opened. Used by `/admin/backup/stream` to
    /// place the temporary snapshot dir on the SAME filesystem (so SSTs hard-link).
    pub(crate) data_dir: std::path::PathBuf,
    /// The `--schema` SDL file. There is no `Schema → SDL` serializer, so a backup
    /// copies this file in so the restored data dir is openable.
    pub(crate) schema_path: std::path::PathBuf,
    /// Server-wide default HNSW search width (`ef`) for `.similar` queries that
    /// omit `ef:`, read ONCE from `RHYPEDB_EF` at startup. `None` = use the
    /// engine's per-shape heuristic. Threaded into every query's `ExecContext`.
    pub(crate) default_ef: Option<usize>,
    /// Server-wide default rerank pool size for `.similar` queries that omit
    /// `rerank:`, read ONCE from `RHYPEDB_RERANK`. `None` = no full-precision
    /// rerank by default. A per-query `ef:`/`rerank:` always overrides these.
    pub(crate) default_rerank: Option<usize>,
    /// How long in-flight requests may drain on shutdown before a forced flush+exit
    /// (config `graceful_drain_secs`, default 20s). Read by `serve`.
    pub(crate) graceful_drain: std::time::Duration,
    /// How long to wait for the vectorizer embed worker to quiesce on shutdown
    /// (config `worker_quiesce_budget_secs`, default 10s). Read by `serve`.
    pub(crate) worker_quiesce_budget: std::time::Duration,
    /// Process-wide count of active network subscriptions (binary-protocol
    /// SUBSCRIBE), bounded by [`MAX_SUBSCRIPTIONS_TOTAL`](crate::tcp::subscriptions::MAX_SUBSCRIPTIONS_TOTAL). Shared (`Arc`) so a
    /// connection's cleanup guard can decrement it on disconnect. Bounds both
    /// the per-commit `publish()` fan-out and the worst-case buffered memory.
    pub(crate) network_subs: Arc<AtomicUsize>,
    /// Cumulative change events dropped because a subscriber's bounded buffer
    /// overflowed (each drop is signalled to that client via `SubLagged`).
    /// Exposed in `/status` as a slow-consumer health signal.
    pub(crate) events_dropped: Arc<AtomicU64>,
    /// Per-query resource-governor limits, read ONCE from `RHYPEDB_MAX_QUERY_*` at
    /// startup. `Some` = on (the default, generous DoS caps); `None` = disabled via
    /// `RHYPEDB_QUERY_GOVERNOR`. Armed into a fresh `Governor` per request.
    pub(crate) query_governor: Option<rhypedb_query::GovernorLimits>,
    /// Cumulative count of queries executed (HTTP `/query` + binary protocol), a
    /// per-instance metering signal exposed in `/status`. Bumped once per query.
    pub(crate) queries_total: Arc<AtomicU64>,
    /// Short-TTL cache of the expensive `/status` count scans (object/edge live
    /// counts): when they were taken, and `(objects, edges)` or the error
    /// that stopped the scan. `/status` is open + loopback-only, so
    /// this bounds how often a hammering caller can trigger an O(n) keyspace scan
    /// (self-amplification) — at most once per [`METERING_CACHE_TTL`].
    pub(crate) metering_cache: std::sync::Mutex<Option<MeteringCounts>>,
    /// P4 data-plane authz — the compiled default-deny security-rules program, or `None` = **authz
    /// off** (every `ExecContext` gets `rules = None`, so the executor takes its exact pre-P4 path).
    /// Fixed at startup; a schema hot-reload does NOT recompile rules — a stale rule referencing a
    /// renamed field resolves to `null` and fails **closed** (never open); a restart recompiles.
    pub(crate) rules: Option<Arc<rhypedb_authz::RulesProgram>>,
    /// P4 — verifies an end-user JWT into a [`rhypedb_authz::Principal`] offline, against the
    /// project's JWKS. `None` = no verification configured ⇒ every request is anonymous. Never
    /// `None` when [`AppState::rules`] is `Some` (startup refuses that combination).
    pub(crate) principal_source: Option<Arc<rhypedb_authz::JwtSource>>,
}

/// How long an object/edge count is reused before `/status` re-scans. Small enough
/// that metering stays fresh, large enough that a burst of polls scans at most once.
pub(crate) const METERING_CACHE_TTL: std::time::Duration = std::time::Duration::from_secs(3);

impl AppState {
    /// Load the current database handle (a cheap `ArcSwap` load). Operations that
    /// do schema-driven work should hold [`AppState::reload_lock`]`.read()` around
    /// the load + use so a hot-reload cannot swap the handle mid-operation.
    pub(crate) fn db(&self) -> Arc<Database> {
        self.db.load_full()
    }

    /// Build a fresh per-request query governor from the configured limits (arming
    /// the wall-clock deadline at `now`); a no-op [`Governor::disabled`] when the
    /// governor is turned off. Called once per query.
    ///
    /// [`Governor::disabled`]: rhypedb_query::Governor::disabled
    pub(crate) fn governor(&self) -> rhypedb_query::Governor {
        match self.query_governor {
            Some(limits) => rhypedb_query::Governor::new(limits, std::time::Instant::now()),
            None => rhypedb_query::Governor::disabled(),
        }
    }

    /// Resolve a request's bearer token into a verified [`rhypedb_authz::Principal`] (P4). Anonymous
    /// when no verifier is configured or the token is absent/invalid — which, under a rules program,
    /// is subject to default-deny, never fail-open.
    pub(crate) fn principal(&self, bearer: Option<&str>) -> rhypedb_authz::Principal {
        use rhypedb_authz::PrincipalSource;
        match &self.principal_source {
            Some(src) => src.principal(bearer),
            None => rhypedb_authz::Principal::anonymous(),
        }
    }
}
