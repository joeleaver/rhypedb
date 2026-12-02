//! `link` / `unlink` refuse an `@inverse` relation field.
//!
//! An `@inverse` field (`children: [Page] @inverse(Page.parent)`) has no edges
//! of its own: every read of it goes through the reverse edges of the forward
//! relation it names. An edge written under the inverse field's own relation
//! id would therefore be an orphan that no read returns, and the link would
//! appear to succeed while changing nothing either side can see. So the write
//! paths that name a relation field refuse an inverse one before writing
//! anything, and say which forward field to link instead. They do not
//! redirect the write to the forward relation: that would silently swap the
//! link's direction, and the caller's source and target with it.
//!
//! `create` / `update` already refuse a value for an inverse field (it is
//! virtual there too); this covers the edge-by-name entry points `link`,
//! `unlink`, `link_if` and `unlink_if`.

use crate::error::{EngineError, EngineResult};
use rhypedb_schema::FieldDef;

/// `Err(InverseFieldNotLinkable)` when `field` (of `source_type`) is an
/// `@inverse` field, naming the forward field to link from instead.
pub(super) fn refuse_inverse(source_type: &str, field: &FieldDef) -> EngineResult<()> {
    match field.inverse() {
        None => Ok(()),
        Some(inv) => Err(EngineError::InverseFieldNotLinkable {
            type_name: source_type.into(),
            field: field.name.clone(),
            forward_type: inv.type_name.clone(),
            forward_field: inv.field_name.clone(),
        }),
    }
}
