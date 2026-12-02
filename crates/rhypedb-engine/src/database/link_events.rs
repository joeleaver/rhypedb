//! Change events for `link` / `unlink` (and their guarded `_if` forms).
//!
//! A committed edge change is published as an
//! [`Update`](rhypedb_subscribe::ChangeKind::Update)
//! event carrying an [`EdgeChange`] and no `fields`:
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
//! - **Only what committed.** A guard that rejects, an error, or an `unlink` of
//!   an edge that did not exist publishes nothing. A to-one `link` that
//!   replaces the relation's previous target publishes the `Unlink` of the old
//!   edge before the `Link` of the new one.

use rhypedb_schema::FieldType;
use rhypedb_subscribe::{EdgeChange, EdgeOp};

use super::DatabaseCore;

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

impl DatabaseCore {
    /// Publish the events for `edges`, all committed at `version` by a write
    /// tagged `origin`, in order.
    pub(super) fn publish_edge_writes(
        &self,
        version: u64,
        origin: Option<u64>,
        edges: &[EdgeWrite<'_>],
    ) {
        if !self.subscriptions.has_subscribers() {
            return;
        }
        for e in edges {
            self.subscriptions
                .publish_edge_with(version, e.source_type, e.source_id, origin, || EdgeChange {
                    op: e.op,
                    field: e.field.to_string(),
                    peer_type: e.target_type.to_string(),
                    peer_id: e.target_id,
                });
            for inverse in self.inverse_fields_of(e.target_type, e.source_type, e.field) {
                self.subscriptions.publish_edge_with(
                    version,
                    e.target_type,
                    e.target_id,
                    origin,
                    || EdgeChange {
                        op: e.op,
                        field: inverse.to_string(),
                        peer_type: e.source_type.to_string(),
                        peer_id: e.source_id,
                    },
                );
            }
        }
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
