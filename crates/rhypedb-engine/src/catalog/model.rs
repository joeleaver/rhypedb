//! The in-memory catalog model: an id-entry row ([`IdEntry`]) with its
//! tombstone status and rename / type-change history, the retirement report,
//! and the [`Catalog`] the engine resolves type, field and relation ids from.

use bytes::Bytes;
use std::collections::{HashMap, HashSet};

use super::*;

/// Whether a catalog row is live (the schema still names it) or
/// tombstoned (retired forever — its numeric ID will never be reused).
/// Stored on disk in TLV `0x10` of every id-entry row; phase-2 binaries
/// write `Tombstoned` only via the shrink-allowed reconcile path. The
/// implicit value when TLV `0x10` is absent is `Live` — a v1-format row
/// has no status TLV and decodes cleanly as `Live`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TombstoneStatus {
    Live,
    Tombstoned,
}

/// Why a catalog row was retired. Stored on disk in TLV `0x13`. Only
/// meaningful on rows whose status is `Tombstoned`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RetireReason {
    /// The operator explicitly removed this entry from the schema.
    ExplicitShrink,
    /// This field or relation was retired because its parent type was
    /// retired in the same reconcile commit.
    CascadeParentRetired,
}

/// One step in a catalog row's rename audit chain. Stored on disk in
/// TLV `0x20` as part of the `previous_names` vector. Most-recent rename
/// is at index 0; the oldest is at `chain.len() - 1`. Card 3/5 only
/// writes records for **type** renames (rename_field is deferred to a
/// follow-on card that addresses zone-map name-hash keying).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenameRecord {
    pub from: String,
    pub to: String,
    pub wall_time_unix_ms: u64,
}

/// One step in a catalog row's type-change audit chain. Stored on disk
/// in TLV `0x30` as part of the `type_change_history` vector. Most
/// recent at index 0.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TypeChangeRecord {
    pub from_kind: u8,
    pub to_kind: u8,
    pub wall_time_unix_ms: u64,
}

/// A single decoded id-entry row. `unknown_tlvs` carries every TLV the
/// decoder didn't recognise, in original byte order, so a rewrite from
/// a phase-1 binary preserves phase-2+ state verbatim.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct IdEntry {
    pub id: u64,
    pub assigned_at: u64,
    pub assigned_by: u8,
    pub kind: u8,
    /// `Live` for v1 rows (TLV 0x10 absent) and unretired v2 rows.
    /// `Tombstoned` only on rows the reconcile shrink path wrote.
    pub status: TombstoneStatus,
    /// Unix millis when the tombstone was written. `None` on `Live`
    /// rows. Cheap observability for "when was this retired?" without
    /// loading the (deferred) migration log.
    pub retired_at_ms: Option<u64>,
    /// Why this entry was retired. `None` on `Live` rows.
    pub retired_reason: Option<RetireReason>,
    /// Rename audit chain. Empty for never-renamed entries. The most
    /// recent rename is at index 0. Encoded on disk under TLV 0x20.
    pub previous_names: Vec<RenameRecord>,
    /// Mirror of the head-of-chain `wall_time_unix_ms` for cheap
    /// "last touched" reads. None for never-renamed entries.
    pub last_renamed_at_ms: Option<u64>,
    /// Field-type change audit chain. Empty for fields whose kind has
    /// never been migrated. Encoded on disk under TLV 0x30.
    pub type_change_history: Vec<TypeChangeRecord>,
    /// Mirror of the head-of-chain `wall_time_unix_ms` for the type
    /// change chain. None when `type_change_history` is empty.
    pub last_type_change_at_ms: Option<u64>,
    pub unknown_tlvs: Vec<(u8, Bytes)>,
}

impl IdEntry {
    pub(super) fn fresh(id: u64, kind: u8, now_ms: u64) -> Self {
        Self {
            id,
            assigned_at: now_ms,
            assigned_by: ASSIGNED_BY_FRESH,
            kind,
            status: TombstoneStatus::Live,
            retired_at_ms: None,
            retired_reason: None,
            previous_names: Vec::new(),
            last_renamed_at_ms: None,
            type_change_history: Vec::new(),
            last_type_change_at_ms: None,
            unknown_tlvs: Vec::new(),
        }
    }

    pub(super) fn backfilled(id: u64, kind: u8, now_ms: u64) -> Self {
        Self {
            id,
            assigned_at: now_ms,
            assigned_by: ASSIGNED_BY_BACKFILL,
            kind,
            status: TombstoneStatus::Live,
            retired_at_ms: None,
            retired_reason: None,
            previous_names: Vec::new(),
            last_renamed_at_ms: None,
            type_change_history: Vec::new(),
            last_type_change_at_ms: None,
            unknown_tlvs: Vec::new(),
        }
    }

    /// Mark a live entry as tombstoned. Caller is responsible for
    /// re-encoding and committing the row.
    pub(super) fn tombstone(&mut self, now_ms: u64, reason: RetireReason) {
        self.status = TombstoneStatus::Tombstoned;
        self.retired_at_ms = Some(now_ms);
        self.retired_reason = Some(reason);
    }
}

/// Retirement metadata for a single tombstoned catalog entry. Reserved
/// for the operator-facing `Database::last_retirement_report()` API
/// which will land in a follow-on card; today every retired entry is
/// also recorded on its `IdEntry` via the on-disk TLVs.
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct RetiredEntry {
    pub id: u64,
    pub name: String,
    pub reason: RetireReason,
    pub retired_at_ms: u64,
}

/// Result of a single shrink-allowed reconcile commit. See `RetiredEntry`.
#[allow(dead_code)]
#[derive(Debug, Clone, Default)]
pub struct RetirementReport {
    pub retired_types: Vec<RetiredEntry>,
    pub retired_fields: Vec<RetiredEntry>,
    pub retired_relations: Vec<RetiredEntry>,
    pub catalog_format_before: u64,
    pub catalog_format_after: u64,
}

impl RetirementReport {
    #[allow(dead_code)]
    pub fn is_empty(&self) -> bool {
        self.retired_types.is_empty()
            && self.retired_fields.is_empty()
            && self.retired_relations.is_empty()
    }
}

/// The in-memory catalog the engine consults during open(). The
/// `*_ids` projections include every ID ever allocated (live or
/// tombstoned); the parallel `tombstoned_*` sets carry only the retired
/// subset. Hot read paths check the negative case (id is NOT in the
/// tombstoned set → live → proceed) so the common case is one
/// `HashSet::contains` against an empty/tiny set.
#[derive(Debug, Default)]
pub(crate) struct Catalog {
    pub type_ids: HashMap<String, u64>,
    pub field_ids: HashMap<String, u64>,
    pub rel_ids: HashMap<String, u64>,
    pub field_kinds: HashMap<String, u8>,

    pub type_entries: HashMap<String, IdEntry>,
    pub field_entries: HashMap<String, IdEntry>,
    pub rel_entries: HashMap<String, IdEntry>,

    /// Tombstoned numeric IDs, partitioned by row kind. Populated by
    /// `load_existing` from on-disk status TLVs and by reconcile when
    /// it tombstones a row in the current commit. Retired IDs ALSO
    /// remain in `type_ids` / `field_ids` / `rel_ids` so the
    /// duplicate-ID scan still sees them and counter self-heal still
    /// respects them — these sets are "the subset of the ids maps that
    /// is retired."
    pub tombstoned_type_ids: HashSet<u64>,
    pub tombstoned_field_ids: HashSet<u64>,
    pub tombstoned_rel_ids: HashSet<u64>,

    /// Tombstoned names, partitioned the same way. Used by reconcile's
    /// name-reuse refusal (refusing to allocate a fresh ID for a name
    /// that's already retired — preserves the invariant that a retired
    /// name's data can never be silently re-bound).
    pub tombstoned_type_names: HashSet<String>,
    pub tombstoned_field_quals: HashSet<String>,
    pub tombstoned_rel_quals: HashSet<String>,

    /// The on-disk catalog format version. `1` for legacy / fresh
    /// catalogs that never shrank; `2` once any tombstone has been
    /// written.
    pub format_version: u64,

    pub next_type: u64,
    pub next_field: u64,
    pub next_rel: u64,
}

impl Catalog {
    pub(super) fn empty() -> Self {
        Self {
            next_type: 1,
            next_field: 1,
            next_rel: 1,
            format_version: CATALOG_FORMAT_V1,
            ..Self::default()
        }
    }

    pub(super) fn insert_type(&mut self, name: String, entry: IdEntry) {
        self.type_ids.insert(name.clone(), entry.id);
        if entry.status == TombstoneStatus::Tombstoned {
            self.tombstoned_type_ids.insert(entry.id);
            self.tombstoned_type_names.insert(name.clone());
        }
        self.type_entries.insert(name, entry);
    }

    pub(super) fn insert_field(&mut self, qual: String, entry: IdEntry) {
        self.field_ids.insert(qual.clone(), entry.id);
        self.field_kinds.insert(qual.clone(), entry.kind);
        if entry.status == TombstoneStatus::Tombstoned {
            self.tombstoned_field_ids.insert(entry.id);
            self.tombstoned_field_quals.insert(qual.clone());
        }
        self.field_entries.insert(qual, entry);
    }

    pub(super) fn insert_rel(&mut self, qual: String, entry: IdEntry) {
        self.rel_ids.insert(qual.clone(), entry.id);
        if entry.status == TombstoneStatus::Tombstoned {
            self.tombstoned_rel_ids.insert(entry.id);
            self.tombstoned_rel_quals.insert(qual.clone());
        }
        self.rel_entries.insert(qual, entry);
    }

    /// Tombstone an existing live entry. Updates in-memory state to
    /// match what the caller is about to commit to disk. Idempotent:
    /// re-tombstoning an already-tombstoned entry is a no-op.
    ///
    /// Currently unused — `reconcile_into_txn` mutates `IdEntry` and
    /// the tombstoned sets directly because it also encodes and stages
    /// the row in the same loop. Kept for follow-on cards (rename API,
    /// field-type-change migration) that may tombstone an entry from a
    /// different code path.
    #[allow(dead_code)]
    fn mark_type_tombstoned(&mut self, name: &str, now_ms: u64, reason: RetireReason) {
        if let Some(entry) = self.type_entries.get_mut(name) {
            if entry.status == TombstoneStatus::Tombstoned {
                return;
            }
            entry.tombstone(now_ms, reason);
            self.tombstoned_type_ids.insert(entry.id);
            self.tombstoned_type_names.insert(name.to_string());
        }
    }

    #[allow(dead_code)]
    fn mark_field_tombstoned(&mut self, qual: &str, now_ms: u64, reason: RetireReason) {
        if let Some(entry) = self.field_entries.get_mut(qual) {
            if entry.status == TombstoneStatus::Tombstoned {
                return;
            }
            entry.tombstone(now_ms, reason);
            self.tombstoned_field_ids.insert(entry.id);
            self.tombstoned_field_quals.insert(qual.to_string());
        }
    }

    #[allow(dead_code)]
    fn mark_rel_tombstoned(&mut self, qual: &str, now_ms: u64, reason: RetireReason) {
        if let Some(entry) = self.rel_entries.get_mut(qual) {
            if entry.status == TombstoneStatus::Tombstoned {
                return;
            }
            entry.tombstone(now_ms, reason);
            self.tombstoned_rel_ids.insert(entry.id);
            self.tombstoned_rel_quals.insert(qual.to_string());
        }
    }
}
