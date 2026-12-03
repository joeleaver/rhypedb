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

use std::collections::HashMap;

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

/// What a commit did to one end of an edge it changed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum End {
    /// Exists before and after the commit.
    Kept,
    /// Created by the commit.
    Created,
    /// Deleted by the commit.
    Deleted,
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
        pin: Option<Transaction>,
        end: &dyn Fn(&str, u64) -> End,
    ) {
        let Some(_pin) = pin else {
            return;
        };
        if !self.subscriptions.has_subscribers() {
            return;
        }
        for e in edges {
            let source = (e.source_type, e.source_id, end(e.source_type, e.source_id));
            let target = (e.target_type, e.target_id, end(e.target_type, e.target_id));
            if source.2 == End::Kept {
                self.subscriptions
                    .publish_edge_with(version, e.source_type, e.source_id, origin, || {
                        self.edge_event(version, e.op, e.field, source, target)
                    });
            }
            if target.2 != End::Kept {
                continue;
            }
            for inverse in self.inverse_fields_of(e.target_type, e.source_type, e.field) {
                self.subscriptions
                    .publish_edge_with(version, e.target_type, e.target_id, origin, || {
                        self.edge_event(version, e.op, inverse, target, source)
                    });
            }
        }
    }

    /// The event for `object`'s side of an edge to `peer`, with both ends'
    /// fields read at `version` (a deleted peer's at `version - 1`).
    fn edge_event(
        &self,
        version: u64,
        op: EdgeOp,
        field: &str,
        object: (&str, u64, End),
        peer: (&str, u64, End),
    ) -> EdgeEvent {
        let peer_version = if peer.2 == End::Deleted { version - 1 } else { version };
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
