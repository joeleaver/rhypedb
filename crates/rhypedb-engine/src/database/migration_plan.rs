//! Planning and starting migrations: the declarative `run_migrations` and
//! `change_field_type` paths, converter registration, `create_field_type_migration`
//! and its async start, and the migrating-field hook that makes writes
//! double-write the shadow field while a migration runs.

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use rhypedb_schema::Schema;

use crate::error::{EngineError, EngineResult};
use crate::object::{FieldMap, Value};

use super::migration_types::{
    MigratingFieldHook, MigrationDriver, MigrationHandle, MigrationPlanSpec,
};
use super::{Database, DatabaseCore};

impl Database {
    /// `Arc<Self>`-consuming variant of `change_field_type`. See
    /// `rename_type_consuming` for the shared semantics.
    pub fn change_field_type_consuming<F>(
        self: &Arc<Self>,
        type_name: &str,
        field_name: &str,
        target_field_type: rhypedb_schema::FieldType,
        converter: F,
        post_schema: Schema,
    ) -> EngineResult<(crate::catalog::MigrationReport, Arc<Self>)>
    where
        F: Fn(u64, &crate::object::Value) -> EngineResult<crate::object::Value>
            + Send
            + Sync
            + 'static,
    {
        self.check_not_migrated()?;
        // Stop the builder before the write lock (see `reload_handle`).
        self.stop_fulltext_builder();
        let _guard = self.migration_lock.write();
        let report =
            self.change_field_type_inner(type_name, field_name, target_field_type, converter)?;
        let new_db = self.clone_into_new_handle(post_schema)?;
        Ok((report, new_db))
    }

    /// `Arc<Self>`-consuming variant of `run_migrations`. See
    /// `rename_type_consuming` for the shared semantics.
    pub fn run_migrations_consuming(
        self: &Arc<Self>,
        migrations: Vec<crate::catalog::Migration>,
        post_schema: Schema,
    ) -> EngineResult<(crate::catalog::MigrationLogReport, Arc<Self>)> {
        self.check_not_migrated()?;
        // Stop the builder before the write lock (see `reload_handle`).
        self.stop_fulltext_builder();
        let _guard = self.migration_lock.write();
        let report = self.run_migrations_inner(migrations)?;
        let new_db = self.clone_into_new_handle(post_schema)?;
        Ok((report, new_db))
    }
}

impl DatabaseCore {
    /// Apply pending migrations from the supplied list, idempotent
    /// across repeated calls. Validates that the list hasn't been
    /// reordered or renamed at any already-applied ordinal.
    ///
    /// Typical usage flow (card 5/5):
    ///
    /// ```ignore
    /// let migrations = vec![
    ///     Migration::new("001_rename_user", |m| m.rename_type("User", "Account")),
    ///     Migration::new("002_score_to_float", |m| m.change_field_type(
    ///         "Account", "score", FieldType::Scalar(ScalarType::F64),
    ///         |_, v| Ok(Value::F64(/* ... */)),
    ///     )),
    /// ];
    /// let db = Database::open(initial_schema, dir)?;
    /// let report = db.run_migrations(migrations)?;
    /// drop(db);
    /// let db = Database::open(post_migration_schema, dir)?;
    /// ```
    pub fn run_migrations(
        &self,
        migrations: Vec<crate::catalog::Migration>,
    ) -> EngineResult<crate::catalog::MigrationLogReport> {
        self.check_not_migrated()?;
        let _migration_guard = self.migration_lock.write();
        self.run_migrations_inner(migrations)
    }

    fn run_migrations_inner(
        &self,
        migrations: Vec<crate::catalog::Migration>,
    ) -> EngineResult<crate::catalog::MigrationLogReport> {
        crate::catalog::run_migrations(&self.storage, &self.schema, migrations, Some(self))
    }

    /// Change a scalar field's type. The closure converts each
    /// existing object's value to the target type; the call holds
    /// `CATALOG_INIT_LOCK` and commits every re-encoded object plus
    /// the catalog kind-byte update as one atomic LSM batch.
    ///
    /// **Card 4/5 phase 1 scope.** Supports plain scalar fields only.
    /// `@indexed`, `@unique`, `@vectorize`, and relation kinds are
    /// refused with typed errors — each requires follow-on work
    /// (index rebuild under the new encoding, uniqueness re-check,
    /// embedding pipeline). The single-commit design is appropriate
    /// for offline / maintenance-window migrations of small to medium
    /// databases; large online migrations need the resumable
    /// shadow-field machinery the synthesis design spelled out, which
    /// is deferred.
    ///
    /// Like `rename_type`, the caller MUST drop this `Database` handle
    /// after a successful call and re-open with the post-change schema
    /// — the in-memory `field_kinds` / `schema` are stale otherwise.
    pub fn change_field_type<F>(
        &self,
        type_name: &str,
        field_name: &str,
        target_field_type: rhypedb_schema::FieldType,
        converter: F,
    ) -> EngineResult<crate::catalog::MigrationReport>
    where
        F: Fn(u64, &crate::object::Value) -> EngineResult<crate::object::Value>
            + Send
            + Sync
            + 'static,
    {
        self.check_not_migrated()?;
        let _migration_guard = self.migration_lock.write();
        self.change_field_type_inner(type_name, field_name, target_field_type, converter)
    }

    fn change_field_type_inner<F>(
        &self,
        type_name: &str,
        field_name: &str,
        target_field_type: rhypedb_schema::FieldType,
        converter: F,
    ) -> EngineResult<crate::catalog::MigrationReport>
    where
        F: Fn(u64, &crate::object::Value) -> EngineResult<crate::object::Value>
            + Send
            + Sync
            + 'static,
    {
        let target_kind = crate::catalog::schema_kind_byte_public(&target_field_type);
        let verb = crate::catalog::FieldTypeChangeVerb {
            type_name: type_name.into(),
            field_name: field_name.into(),
            target_kind,
            converter: Box::new(converter),
        };
        crate::catalog::apply_field_type_change(&self.storage, &self.schema, verb, Some(self))
    }

    /// Install (or replace) the card-2 double-write hook for `type_id`'s
    /// `hook.field_name`. MUST hold `migration_lock.write()`. Clone-on-write
    /// swap of the ArcSwap; keeps `migrating_field_count` in sync. Replacing an
    /// existing hook for the same field (e.g. re-arming with a now-resolved
    /// converter) does not change the count.
    pub(crate) fn arm_field_hook(&self, type_id: u64, hook: MigratingFieldHook) {
        let mut m = (**self.migrating_fields.load()).clone();
        let by_field = m.entry(type_id).or_default();
        let is_new = !by_field.contains_key(&hook.field_name);
        by_field.insert(hook.field_name.clone(), Arc::new(hook));
        self.migrating_fields.store(Arc::new(m));
        if is_new {
            self.migrating_field_count
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }
    }

    /// Remove the card-2 hook(s) for `plan_id` on `type_id` (its migration
    /// completed/cancelled). Keyed by plan id so callers needn't thread the
    /// field name. Same locking contract as `arm_field_hook`.
    pub(crate) fn disarm_field_hook(&self, type_id: u64, plan_id: u64) {
        let mut m = (**self.migrating_fields.load()).clone();
        let mut removed = 0usize;
        if let Some(by_field) = m.get_mut(&type_id) {
            let before = by_field.len();
            by_field.retain(|_, h| h.plan_id != plan_id);
            removed = before - by_field.len();
            if by_field.is_empty() {
                m.remove(&type_id);
            }
        }
        self.migrating_fields.store(Arc::new(m));
        if removed > 0 {
            self.migrating_field_count
                .fetch_sub(removed, std::sync::atomic::Ordering::SeqCst);
        }
    }

    /// Card-2 double-write producer hook. Called on the create + update paths
    /// immediately BEFORE the object blob is serialized: for every field of
    /// `type_id` currently mid-migration that is present (non-Null) in `fields`,
    /// stamp a converted `<field>__shadow` sibling (+ `<field>__shadow_cv` =
    /// the converter version) so the write carries the migration forward. The
    /// `migration_field_count` gate (load `Relaxed`, early-return on 0) keeps a
    /// non-migrating database at one atomic load and no lock/map/String work.
    /// FAILS CLOSED (`MigrationFieldConverterUnresolved`) if a migrating field's
    /// converter isn't registered — never lands a source-only value that
    /// cutover would later refuse. Caller holds `migration_lock.read()` so the
    /// hook set is stable for the whole op.
    pub(super) fn apply_migrating_field_hook(
        &self,
        type_id: u64,
        type_name: &str,
        object_id: u64,
        fields: &mut FieldMap,
    ) -> EngineResult<()> {
        if self
            .migrating_field_count
            .load(std::sync::atomic::Ordering::Relaxed)
            == 0
        {
            return Ok(());
        }
        let map = self.migrating_fields.load();
        let Some(by_field) = map.get(&type_id) else {
            return Ok(());
        };
        let mut shadows: Vec<(String, Value)> = Vec::new();
        for (field_name, hook) in by_field.iter() {
            let Some(value) = fields.get(field_name) else {
                continue; // this write doesn't touch the migrating field
            };
            if matches!(value, Value::Null) {
                continue; // Null/absent source carries no shadow (mirrors the worker)
            }
            let converter = hook.converter.as_ref().ok_or_else(|| {
                EngineError::MigrationFieldConverterUnresolved {
                    type_name: type_name.to_string(),
                    field: field_name.clone(),
                    plan_id: hook.plan_id,
                }
            })?;
            let new_value = converter(object_id, value)?;
            let got = crate::catalog::value_to_kind_byte_public(&new_value);
            if got != hook.target_kind {
                return Err(EngineError::Catalog(
                    crate::CatalogError::FieldTypeChangeConverterReturnedWrongKind {
                        qualified: format!("{type_name}.{field_name}"),
                        object_id,
                        got_kind: crate::catalog::kind_name_public(got),
                        want_kind: crate::catalog::kind_name_public(hook.target_kind),
                    },
                ));
            }
            shadows.push((format!("{field_name}__shadow"), new_value));
            shadows.push((
                format!("{field_name}__shadow_cv"),
                Value::U32(hook.converter_version),
            ));
        }
        for (k, v) in shadows {
            fields.insert(k, v);
        }
        Ok(())
    }

    /// Register a named row converter for chunked field-type migrations
    /// (shadow-field card 1). A migration is created against a converter
    /// `name`; the `(name, version)` pair is pinned in the persisted plan
    /// and re-resolved here at create and after a restart. Bumping
    /// `version` for a changed converter body makes an in-flight plan park
    /// `AwaitingConverter` rather than silently run the new logic over rows
    /// already converted by the old one. Per-`Database`, so converters in
    /// one tenant's DB never resolve in another's.
    pub fn register_converter<F>(&self, name: &str, version: u32, converter: F)
    where
        F: Fn(u64, &Value) -> EngineResult<Value> + Send + Sync + 'static,
    {
        self.converters
            .write()
            .insert(name.to_string(), (version, Arc::new(converter)));
    }

    /// Resolve a converter by `(name, version)`. `None` if absent or the
    /// registered version differs (→ the caller parks `AwaitingConverter`).
    pub(super) fn resolve_converter(&self, name: &str, version: u32) -> Option<crate::catalog::RegisteredConverter> {
        self.converters
            .read()
            .get(name)
            .and_then(|(v, c)| (*v == version).then(|| Arc::clone(c)))
    }

    /// Create and run a chunked, crash-resumable field-type migration
    /// (shadow-field card 2/5). Synchronous: backfills a converted
    /// `<field>__shadow` sibling for every object in per-chunk commits, then
    /// cuts over (promote shadow → source + reconcile covers + flip the catalog
    /// kind), returning the durable plan id. ONLINE: concurrent writes proceed
    /// throughout via the double-write hook — a write to the migrating field
    /// whose converter is unresolved is the only one rejected
    /// (`MigrationFieldConverterUnresolved`, fail-closed).
    ///
    /// Unlike the single-commit [`Database::change_field_type`], this never
    /// holds `CATALOG_INIT_LOCK` across the scan-and-rewrite, commits at
    /// chunk boundaries, and resumes from the last durable cursor after a
    /// crash (see `open` auto-resume). The converter must be registered
    /// first via [`Database::register_converter`].
    ///
    /// Like the other migrate verbs, on success this handle's in-memory
    /// schema is STALE (the catalog kind changed underneath it): drop it and
    /// reopen with the schema where the field has the target type before
    /// issuing further writes to the migrated type.
    /// Create a chunked field-type migration and START it ASYNCHRONOUSLY,
    /// returning the plan id IMMEDIATELY (shadow-field card 3/5). A detached
    /// driver thread fans out `N` parallel partition workers over the
    /// pre-existing object range `[1, U)`, then runs the single-threaded cutover.
    ///
    /// CONTRACT CHANGE vs card 2: the verb NO LONGER drives to completion before
    /// returning. The plan + double-write hook are committed synchronously (so
    /// every write after this returns carries the migration forward), but the
    /// backfill + cutover run in the background. Use `wait_for_migration(plan_id)`
    /// to block until the driver finishes, `pause_migration` / `resume_field_type_migration`
    /// to control it. As with the other migrate verbs, on completion this handle's
    /// in-memory schema is stale (the catalog kind flipped underneath it) — reopen
    /// with the target schema before further writes to the migrated type.
    pub fn create_field_type_migration(&self, spec: MigrationPlanSpec) -> EngineResult<u64> {
        self.check_not_migrated()?;
        let target_kind = crate::catalog::schema_kind_byte_public(&spec.target_field_type);
        // Resolve the converter up front: fail fast rather than persist a
        // plan that can never run. (The resume-after-restart path, where the
        // plan already exists, parks `AwaitingConverter` instead.)
        let converter = self
            .resolve_converter(&spec.converter_name, spec.converter_version)
            .ok_or_else(|| EngineError::ConverterNotRegistered {
                name: spec.converter_name.clone(),
                version: spec.converter_version,
            })?;

        // Resolve the parallel degree before the lock (cheap): an explicit
        // `spec.parallel_degree` override (card 5), else one worker per CPU capped
        // at 8. Always clamped into `1..=MAX_PARALLEL_DEGREE`.
        let parallel_degree = match spec.parallel_degree {
            Some(n) => (n as usize).clamp(1, crate::catalog::MAX_PARALLEL_DEGREE as usize) as u8,
            None => std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .clamp(1, 8)
                .min(crate::catalog::MAX_PARALLEL_DEGREE as usize) as u8,
        };

        // Setup under the migration write-barrier: validate, allocate + persist
        // the plan (with the parallel degree + the pre-existing id upper bound),
        // and arm the double-write hook atomically so no writer slips a
        // create/update into the migrating field between plan and hook (which
        // would land source-only with no shadow that cutover then refuses).
        let created = {
            let _guard = self.migration_lock.write();
            // U = `next_object_id` snapshot. Every object that exists now has
            // an id `< U` (a worker converts it). Every object created after
            // the lock releases is staged and committed under one
            // `migration_lock.read()`, so it is born WITH the shadow via the
            // now-armed hook, whatever its id: `>= U` for `create` /
            // `create_batch` (they take the lock THEN `fetch_add`), possibly
            // `< U` for a `WriteTxn` create (its id was taken when the create
            // was recorded, before the commit took the lock). A worker never
            // visits ids `>= U`; one visiting a born-with-shadow row below U
            // skips it (`convert_row_for_backfill` sees the shadow at the
            // current converter version), and cutover and cancel scan the
            // whole type, not `[1, U)`. Persisting U atomically with the plan
            // (below) closes any torn-U window.
            let id_upper_bound = self.next_object_id.load(Ordering::SeqCst);
            let created = crate::catalog::create_migration_plan(
                &self.storage,
                &self.schema,
                &spec.type_name,
                &spec.field_name,
                target_kind,
                &spec.converter_name,
                spec.converter_version,
                spec.chunk_size,
                Some(parallel_degree),
                id_upper_bound,
                spec.error_policy,
                spec.dry_run,
                spec.quarantine_cap,
            )?;
            // Install the double-write hook so live writes to the migrating field
            // carry it forward (card 2d — no quiesce; writes proceed). Card 4: a
            // DRY-RUN does NOT arm the hook — it's a preflight that writes nothing
            // and never cuts over, so live writes proceed normally (no shadow,
            // nothing to disarm or leak).
            if !spec.dry_run {
                self.arm_field_hook(
                    created.type_id,
                    MigratingFieldHook {
                        field_name: spec.field_name.clone(),
                        converter: Some(Arc::clone(&converter)),
                        target_kind,
                        converter_version: spec.converter_version,
                        plan_id: created.plan_id,
                    },
                );
            }
            created
        };

        // Spawn the detached driver WITHOUT holding `migration_lock` so live
        // writes (to this type and others) proceed during the (potentially long)
        // backfill; the double-write hook keeps every write's shadow current. On
        // a spawn failure, fall back to driving inline (synchronous) so the
        // migration still completes (a fresh plan id, so the inline drive's
        // registration can't collide).
        if self
            .spawn_migration_driver(created.plan_id, created.type_id, converter.clone())
            .is_err()
        {
            self.drive_migration_to_completion(created.plan_id, created.type_id, Some(&converter))?;
        }
        Ok(created.plan_id)
    }

    /// The double-driver gate (card 3/5), run while HOLDING the registry lock:
    /// refuse if an ACTIVE driver already owns `plan_id`, else REAP a finished
    /// leftover (its thread already `mark_done`d — drop its handle, detaching the
    /// spent thread). The `is_finished` check is lock-free (the signal's atomic),
    /// so this never nests the registry lock under the signal mutex. Callers then
    /// insert the fresh entry under the SAME lock (so the async path's handle is
    /// stored atomically with the entry — no window where `Database::drop` /
    /// `wait_for_migration` could see a `None` handle and fail to join the live
    /// thread).
    pub(super) fn gate_locked(
        reg: &mut HashMap<u64, MigrationDriver>,
        plan_id: u64,
    ) -> EngineResult<()> {
        if let Some(existing) = reg.get(&plan_id) {
            if !existing.signal.is_finished() {
                return Err(EngineError::MigrationAlreadyRunning { plan_id });
            }
            reg.remove(&plan_id); // finished leftover — reap (detach its spent thread)
        }
        Ok(())
    }

    /// Async operator entry point (card 5): start a field-type migration and
    /// return a [`MigrationHandle`] (the plan id + its immutable
    /// `created_at_ms`) immediately. Thin wrapper over
    /// [`create_field_type_migration`](Self::create_field_type_migration) (which
    /// already arms the hook + spawns the detached driver) — kept separate so
    /// the existing synchronous-completion callers (cards 1-4 tests) are
    /// untouched. The post-create load is race-free: `created_at_ms` never
    /// changes after the plan record is first written.
    pub fn start_field_type_migration_async(
        &self,
        spec: MigrationPlanSpec,
    ) -> EngineResult<MigrationHandle> {
        let plan_id = self.create_field_type_migration(spec)?;
        let created_at_ms = {
            let txn = self.storage.begin_txn();
            crate::catalog::load_migration_plan(&self.storage, &txn, plan_id)?.created_at_ms
        };
        Ok(MigrationHandle {
            plan_id,
            created_at_ms,
        })
    }
}
