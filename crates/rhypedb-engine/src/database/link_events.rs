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

use std::collections::{HashMap, HashSet};

use rhypedb_schema::FieldType;
use rhypedb_storage::key::KeyBuilder;
use rhypedb_storage::mvcc::Transaction;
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
/// that end gets an edge event, and the version its fields are read at when it
/// is the other end's peer.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum End {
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

/// An edge a create stages from an inline relation field: `source_id.field`
/// points at `target_type` `target_id`. Collected by `stage_create_writes`
/// for [`publish_created_edges`](DatabaseCore::publish_created_edges).
pub(super) struct InlineEdge {
    pub source_id: u64,
    pub field: String,
    pub target_type: String,
    pub target_id: u64,
}

/// An edge a cascade delete removes, by type id, collected by
/// `delete_inner` for [`publish_cascade_unlinks`](DatabaseCore::publish_cascade_unlinks).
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
    pub(super) fn edge_event_pin(&self) -> Option<Transaction> {
        self.subscriptions
            .has_subscribers()
            .then(|| self.storage.begin_txn())
    }

    /// [`edge_event_pin`](Self::edge_event_pin) for a create that staged
    /// `edges` from inline relations: none when it staged none, since its
    /// `Create` events read nothing back.
    pub(super) fn created_edges_pin(&self, edges: &[InlineEdge]) -> Option<Transaction> {
        if edges.is_empty() {
            None
        } else {
            self.edge_event_pin()
        }
    }

    /// Publish the events for `edges`, all committed at `version` by a write
    /// tagged `origin`, in order. `pin` is what
    /// [`edge_event_pin`](Self::edge_event_pin) returned before the commit;
    /// it is released when this returns. Without one (nobody was subscribed
    /// when the write committed) nothing is published: a subscription that
    /// opens while a write commits is concurrent with it, and may or may not
    /// see it.
    pub(super) fn publish_edge_writes(
        &self,
        version: u64,
        origin: Option<u64>,
        edges: &[EdgeWrite<'_>],
        pin: Option<Transaction>,
    ) {
        let edges = edges.iter().map(|e| (e, End::Kept, End::Kept));
        self.publish_edge_ends(version, origin, edges, pin);
    }

    /// Publish the `Link` events of the edges a committed create staged from
    /// inline relation fields: one for each `@inverse` field of each target,
    /// with the new object as the peer. The new objects' own `Create` events,
    /// published before this, cover the source side. `pin` is as for
    /// [`publish_edge_writes`](Self::publish_edge_writes).
    pub(super) fn publish_created_edges(
        &self,
        version: u64,
        origin: Option<u64>,
        source_type: &str,
        edges: &[InlineEdge],
        pin: Option<Transaction>,
    ) {
        if pin.is_none() {
            return;
        }
        let writes: Vec<EdgeWrite<'_>> = edges
            .iter()
            .map(|e| EdgeWrite {
                op: EdgeOp::Link,
                source_type,
                source_id: e.source_id,
                field: &e.field,
                target_type: &e.target_type,
                target_id: e.target_id,
            })
            .collect();
        let ends = writes.iter().map(|e| (e, End::Created, End::Kept));
        self.publish_edge_ends(version, origin, ends, pin);
    }

    /// Publish the `Unlink` events of the edges a committed cascade delete
    /// removed, for each end that survived it (an object in `deleted` did
    /// not). An edge whose ends were both deleted publishes nothing: their
    /// `Delete` events cover it. `pin` is as for
    /// [`publish_edge_writes`](Self::publish_edge_writes).
    pub(super) fn publish_cascade_unlinks(
        &self,
        version: u64,
        origin: Option<u64>,
        edges: &[CascadeEdge<'_>],
        deleted: &HashSet<(u64, u64)>,
        pin: Option<Transaction>,
    ) {
        let type_name = |type_id: u64| {
            self.type_name_by_id
                .get(&type_id)
                .map(String::as_str)
                .unwrap_or_default()
        };
        let end = |type_id: u64, id: u64| {
            if deleted.contains(&(type_id, id)) {
                End::Deleted
            } else {
                End::Kept
            }
        };
        let writes: Vec<(EdgeWrite<'_>, End, End)> = edges
            .iter()
            .map(|e| {
                let write = EdgeWrite {
                    op: EdgeOp::Unlink,
                    source_type: type_name(e.source_type_id),
                    source_id: e.source_id,
                    field: e.field,
                    target_type: type_name(e.target_type_id),
                    target_id: e.target_id,
                };
                (write, end(e.source_type_id, e.source_id), end(e.target_type_id, e.target_id))
            })
            .filter(|(_, source, target)| *source == End::Kept || *target == End::Kept)
            .collect();
        let ends = writes.iter().map(|(e, source, target)| (e, *source, *target));
        self.publish_edge_ends(version, origin, ends, pin);
    }

    /// Publish each edge's events for the ends that get one ([`End::Kept`]):
    /// the source with its forward field, the target once per `@inverse`
    /// field. Without `pin`, nothing (see
    /// [`publish_edge_writes`](Self::publish_edge_writes)).
    fn publish_edge_ends<'e, 'a: 'e>(
        &self,
        version: u64,
        origin: Option<u64>,
        edges: impl IntoIterator<Item = (&'e EdgeWrite<'a>, End, End)>,
        pin: Option<Transaction>,
    ) {
        let Some(_pin) = pin else {
            return;
        };
        if !self.subscriptions.has_subscribers() {
            return;
        }
        for (e, source_end, target_end) in edges {
            let source = (e.source_type, e.source_id, source_end);
            let target = (e.target_type, e.target_id, target_end);
            if source_end == End::Kept {
                self.subscriptions
                    .publish_edge_with(version, e.source_type, e.source_id, origin, || {
                        self.edge_event(version, e.op, e.field, source, target)
                    });
            }
            if target_end == End::Kept {
                for inverse in self.inverse_fields_of(e.target_type, e.source_type, e.field) {
                    self.subscriptions
                        .publish_edge_with(version, e.target_type, e.target_id, origin, || {
                            self.edge_event(version, e.op, inverse, target, source)
                        });
                }
            }
        }
    }

    /// The event for `object`'s side of an edge to `peer`, with the object's
    /// fields read at `version` and the peer's where its [`End`] says.
    fn edge_event(
        &self,
        version: u64,
        op: EdgeOp,
        field: &str,
        object: (&str, u64, End),
        peer: (&str, u64, End),
    ) -> EdgeEvent {
        let peer_version = match peer.2 {
            End::Kept | End::Created => version,
            // The commit's version is at least 1, and the pin the caller took
            // before committing keeps this version readable.
            End::Deleted => version - 1,
        };
        EdgeEvent {
            edge: EdgeChange {
                op,
                field: field.to_string(),
                peer_type: peer.0.to_string(),
                peer_id: peer.1,
            },
            fields: self.event_fields_at(version, (object.0, object.1)),
            peer_fields: self.event_fields_at(peer_version, (peer.0, peer.1)),
        }
    }

    /// `(type, id)`'s scalar fields as of `version`, or `None` if it cannot be
    /// read there (gone, or a storage error): an event without fields is one
    /// a server's read rules deny, so a failed read fails closed.
    pub(super) fn event_fields_at(&self, version: u64, (type_name, id): (&str, u64)) -> Option<EventFields> {
        let type_id = *self.type_ids.get(type_name)?;
        let blob = self
            .storage
            .get_at(version, &KeyBuilder::object(type_id, id))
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
