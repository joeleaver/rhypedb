//! Change events for `link` / `unlink` (and their guarded `_if` forms).
//!
//! A committed edge change is published as an
//! [`Update`](rhypedb_subscribe::ChangeKind::Update)
//! event carrying an [`EdgeChange`]:
//!
//! - **Kind `Update`.** A relationship is part of an object's state (it reads
//!   as a field), so a subscriber filtering on `Update` must hear of it. It is
//!   also the only kind that every shipped client decodes: a new kind would
//!   make older Rust and TypeScript clients fail the subscription.
//! - **For the source,** with the forward relation field and the target as the
//!   peer.
//! - **For the target, once per `@inverse` field** its type declares over the
//!   relation, with that inverse field and the source as the peer: a reader of
//!   the inverse field sees the change from the target's side. A target whose
//!   type declares no inverse gets no event (nothing it reads changed).
//! - **Version** = the commit's version, and every event of one commit shares
//!   it, as a cascade delete's events do. **Origin** = the write's origin.
//! - **Fields** = the event object's scalar fields as of that version, as an
//!   update's event carries them: the edge write changed none of them, but a
//!   server's read rules authorize every event against its fields (an event
//!   without them is denied). The **peer**'s fields as of that version ride
//!   along unserialized ([`ChangeEvent::peer_fields`]), so the server can also
//!   check the subscriber may read the object at the other end: a query never
//!   shows a linked object its reader may not read, and an event must not
//!   either. Both are read at the commit's own version, not the latest, so a
//!   later write cannot leak into (or be authorized by) this event; the
//!   caller pins a snapshot below that version before committing
//!   ([`edge_event_pin`](DatabaseCore::edge_event_pin)) so compaction keeps
//!   what the read needs.
//! - **Only what committed.** A guard that rejects, an error, or an `unlink` of
//!   an edge that did not exist publishes nothing. A to-one `link` that
//!   replaces the relation's previous target publishes the `Unlink` of the old
//!   edge before the `Link` of the new one.
//!
//! Two other writes add or remove edges, and publish the same events a `link`
//! or `unlink` of those edges would, for every end that is still there to hear
//! of it (GH #80):
//!
//! - **A create with inline relations** (`create`, `create_batch`,
//!   `restore_objects`) adds an edge from the new object to each target. The
//!   new object's own `Create` already reports it, so only the targets'
//!   `@inverse` sides get a `Link`, after the `Create` events.
//! - **A delete, with its cascade,** removes every edge of every object it
//!   deletes. An object that survives it (the source of an
//!   `@on_delete(remove)` edge to a deleted object, or the target of a deleted
//!   object's edge) gets the `Unlink` an `unlink` of that edge would give it,
//!   after the `Delete` events. Its peer is gone at the commit's version, so
//!   the peer's fields are read as they were just before the commit.
//!
//! Both record their edges on the write's
//! [`WriteCtx`](super::write_ctx::WriteCtx) like a `link` or `unlink` does, so
//! in a [`WriteTxn`](super::WriteTxn) they coalesce with the transaction's
//! other edge changes to each edge's net change, and an end the transaction
//! created or deleted gets no event of its own.

use std::collections::HashMap;
use std::sync::Arc;

use rhypedb_schema::FieldType;
use rhypedb_storage::ReadSnapshot;
use rhypedb_storage::key::KeyBuilder;
use rhypedb_subscribe::{EdgeChange, EdgeEvent, EdgeOp};

use super::{DatabaseCore, deserialize_fields, fields_to_json};

/// An object's scalar fields as a change event carries them.
type EventFields = HashMap<String, serde_json::Value>;

/// One edge that a committed transaction added or removed, named from its
/// source side.
pub(super) struct EdgeWrite<'a> {
    pub op: EdgeOp,
    pub source_type: &'a str,
    pub source_id: u64,
    pub field: &'a str,
    pub target_type: &'a str,
    pub target_id: u64,
}

/// What the committing transaction did to one end of an [`EdgeWrite`]: whether
/// that end gets an edge event, and the snapshot its fields are read at when it
/// is the other end's peer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum End {
    /// It exists before and after the commit: it gets the event, and as a
    /// peer its fields are read at the commit's version.
    Kept,
    /// The commit created it: its own `Create` event covers the edge, and as
    /// a peer its fields are read at the commit's version.
    Created,
    /// The commit deleted it: its own `Delete` event covers the edge, and as a
    /// peer its fields are read just below the commit's version (at the
    /// commit's own version it is gone, and an event whose peer cannot be read
    /// is denied by every read rule).
    Deleted,
}

/// Where a commit's edge events read their fields.
struct CommitSnapshots {
    /// Just below the commit's version.
    before: ReadSnapshot,
    /// At the commit's version.
    after: ReadSnapshot,
}

/// An edge a create stages from an inline relation field: the new object's
/// `field` points at `target_type` `target_id`. Collected by
/// `stage_create_writes` for the create's edge events.
pub(super) struct InlineEdge {
    pub field: String,
    pub target_type: String,
    pub target_id: u64,
}

/// An edge a cascade delete removes, by type id, collected by
/// `delete_inner` for the survivors' edge events.
/// `field` is the source type's forward relation field.
pub(super) struct CascadeEdge<'a> {
    pub source_type_id: u64,
    pub source_id: u64,
    pub field: &'a str,
    pub target_type_id: u64,
    pub target_id: u64,
}

impl DatabaseCore {
    /// Take before committing an edge write, and hand to
    /// [`publish_edge_writes`](Self::publish_edge_writes) after: a snapshot
    /// hold below the commit's version, which keeps compaction from dropping
    /// the object versions the events read at that version. `None` when
    /// nobody is subscribed, so an unobserved write pays nothing.
    pub(super) fn edge_event_pin(&self) -> Option<Arc<ReadSnapshot>> {
        self.subscriptions
            .has_subscribers()
            .then(|| Arc::new(self.storage.read_snapshot()))
    }

    /// Publish the events for `edges`, all committed at `version` by a write
    /// tagged `origin`, in order. `pin` is what
    /// [`edge_event_pin`](Self::edge_event_pin) returned before the commit;
    /// it is released when this returns. Without one (nobody was subscribed
    /// when the write committed) nothing is published: a subscription that
    /// opens while a write commits is concurrent with it, and may or may not
    /// see it.
    ///
    /// `end(type, id)` says what the commit did to each end. A `Created` or
    /// `Deleted` end gets no event of its own: its `Create` or `Delete` event
    /// in the same commit reports the change (the other side still gets
    /// one). A `Deleted` end that is the PEER of an event has its fields read
    /// at `version - 1`, the last version it exists at (the pin, taken before
    /// the commit, keeps that version readable): read at `version` they would
    /// be missing, and a server's read rules deny an event without them.
    pub(super) fn publish_edge_writes(
        &self,
        version: u64,
        origin: Option<u64>,
        edges: &[EdgeWrite<'_>],
        pin: Option<Arc<ReadSnapshot>>,
        end: &dyn Fn(&str, u64) -> End,
    ) {
        let Some(pin) = pin else {
            return;
        };
        if !self.subscriptions.has_subscribers() {
            return;
        }
        // The pin is from before the commit, so it covers both of these.
        let at = CommitSnapshots {
            before: pin.at_later(version - 1),
            after: pin.at_later(version),
        };
        for e in edges {
            let (source_end, target_end) =
                (end(e.source_type, e.source_id), end(e.target_type, e.target_id));
            let source = (e.source_type, e.source_id, source_end);
            let target = (e.target_type, e.target_id, target_end);
            if source_end == End::Kept {
                self.subscriptions
                    .publish_edge_with(version, e.source_type, e.source_id, origin, || {
                        self.edge_event(&at, e.op, e.field, source, target)
                    });
            }
            if target_end == End::Kept {
                for inverse in self.inverse_fields_of(e.target_type, e.source_type, e.field) {
                    self.subscriptions
                        .publish_edge_with(version, e.target_type, e.target_id, origin, || {
                            self.edge_event(&at, e.op, inverse, target, source)
                        });
                }
            }
        }
    }

    /// The event for `object`'s side of an edge to `peer`, with the object's
    /// fields read after the commit and the peer's where its [`End`] says.
    fn edge_event(
        &self,
        at: &CommitSnapshots,
        op: EdgeOp,
        field: &str,
        object: (&str, u64, End),
        peer: (&str, u64, End),
    ) -> EdgeEvent {
        let peer_at = match peer.2 {
            End::Kept | End::Created => &at.after,
            End::Deleted => &at.before,
        };
        EdgeEvent {
            edge: EdgeChange {
                op,
                field: field.to_string(),
                peer_type: peer.0.to_string(),
                peer_id: peer.1,
            },
            fields: self.event_fields_at(&at.after, (object.0, object.1)),
            peer_fields: self.event_fields_at(peer_at, (peer.0, peer.1)),
        }
    }

    /// `(type, id)`'s scalar fields as of `snapshot`, or `None` if it cannot be
    /// read there (gone, or a storage error): an event without fields is one
    /// a server's read rules deny, so a failed read fails closed.
    pub(super) fn event_fields_at(
        &self,
        snapshot: &ReadSnapshot,
        (type_name, id): (&str, u64),
    ) -> Option<EventFields> {
        let type_id = *self.type_ids.get(type_name)?;
        let blob = self
            .storage
            .get_at(snapshot, &KeyBuilder::object(type_id, id))
            .ok()??;
        let mut fields = deserialize_fields(&blob);
        self.strip_tombstoned_fields(type_name, &mut fields);
        Some(fields_to_json(&fields))
    }

    /// The `@inverse` fields of `target_type` over the forward relation
    /// `source_type.field`.
    fn inverse_fields_of(&self, target_type: &str, source_type: &str, field: &str) -> Vec<&str> {
        let Some(t) = self.schema.get_type(target_type) else {
            return Vec::new();
        };
        t.fields
            .iter()
            .filter(|f| {
                matches!(f.field_type, FieldType::Relation(_))
                    && f.inverse()
                        .is_some_and(|inv| inv.type_name == source_type && inv.field_name == field)
            })
            .map(|f| f.name.as_str())
            .collect()
    }
}
