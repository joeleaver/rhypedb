//! Reading ordered pages: through an index ([`DatabaseCore::ordered_page`])
//! or by sorting a materialized set ([`DatabaseCore::order_objects`]). Both
//! order rows by the same bytes ([`super::encode::sort_position`]) and issue
//! the same cursors, so a cursor from one path pages the other correctly.

use rhypedb_schema::{FieldType, ScalarType, TypeDef};
use rhypedb_storage::key::KeyBuilder;

use super::encode::{self, PageCursor};
use super::{OrderedIndex, check_eq_value};
use crate::database::DatabaseCore;
use crate::error::{EngineError, EngineResult};
use crate::object::{Object, Value};

/// Most index entries one scan step reads.
const MAX_WINDOW: usize = 4096;

/// One page request against an ordered index.
#[derive(Debug, Clone, Copy)]
pub struct OrderedPageRequest<'a> {
    /// The value of every equality field of the index, in any order. Each
    /// value must have its field's declared kind, or be `Null` (the group of
    /// objects whose field is null or absent).
    pub eq: &'a [(&'a str, Value)],
    /// The index's order field.
    pub order_field: &'a str,
    /// The index's direction.
    pub descending: bool,
    /// Start right after this position (from an earlier page's
    /// `next_cursor`), or at the first row when `None`.
    pub after: Option<&'a PageCursor>,
    /// Most rows to return. Zero reads nothing and returns an empty page
    /// with no cursor.
    pub limit: usize,
}

/// One page of an ordering.
#[derive(Debug, Clone)]
pub struct OrderedPage {
    /// The rows, in order.
    pub objects: Vec<Object>,
    /// Where the next page starts, or `None` when no row follows this page.
    pub next_cursor: Option<PageCursor>,
    /// Index entries read, each of them one object fetched and decoded. With
    /// no row filter this is at most `limit + 1` (the extra entry tells
    /// whether another page exists), however many objects match the
    /// equality.
    pub entries_read: usize,
}

impl DatabaseCore {
    /// The declared index of `type_name` that serves an ordering by
    /// `order_field` with `eq_fields` pinned by equality: the same set of
    /// equality fields, the same order field and direction. Query planners
    /// use it to decide between [`ordered_page`](Self::ordered_page) and
    /// [`order_objects`](Self::order_objects).
    pub fn has_ordered_index(
        &self,
        type_name: &str,
        eq_fields: &[&str],
        order_field: &str,
        descending: bool,
    ) -> bool {
        self.find_ordered_index(type_name, eq_fields, order_field, descending).is_some()
    }

    fn find_ordered_index(
        &self,
        type_name: &str,
        eq_fields: &[&str],
        order_field: &str,
        descending: bool,
    ) -> Option<&OrderedIndex> {
        let mut wanted: Vec<&str> = eq_fields.to_vec();
        wanted.sort_unstable();
        self.ordered_indexes_of(type_name).iter().find(|index| {
            let mut have: Vec<&str> = index.def.eq_fields.iter().map(String::as_str).collect();
            have.sort_unstable();
            index.def.order_field == order_field
                && index.def.descending == descending
                && have == wanted
        })
    }

    /// One page through the ordered index the request names, at a fresh
    /// snapshot. See [`ordered_page_at`](Self::ordered_page_at).
    pub fn ordered_page(
        &self,
        type_name: &str,
        request: &OrderedPageRequest<'_>,
    ) -> EngineResult<OrderedPage> {
        self.ordered_page_at(self.storage.read_snapshot(), type_name, request, |_| Ok(true))
    }

    /// [`ordered_page_at`](Self::ordered_page_at) at a fresh snapshot.
    pub fn ordered_page_filtered<F, E>(
        &self,
        type_name: &str,
        request: &OrderedPageRequest<'_>,
        accept: F,
    ) -> Result<OrderedPage, E>
    where
        F: FnMut(&Object) -> Result<bool, E>,
        E: From<EngineError>,
    {
        self.ordered_page_at(self.storage.read_snapshot(), type_name, request, accept)
    }

    /// One page through an ordered index, at `snapshot`: the first
    /// `request.limit` rows after `request.after` whose equality fields hold
    /// `request.eq` and that `accept` keeps, in the index's order.
    ///
    /// Reads only the entries it returns, plus the rows `accept` rejects,
    /// plus one more to learn whether a next page exists. Other objects
    /// matching the equality are never touched. `accept` sees each candidate
    /// row first (a residual filter, a read rule, a budget charge). An error
    /// from it ends the read with that error.
    ///
    /// Errors: [`EngineError::NoOrderedIndex`] when no declared index has
    /// exactly these equality fields, order field and direction;
    /// [`EngineError::InvalidPageCursor`] for a cursor of another ordering;
    /// a type mismatch for an equality value of the wrong kind.
    pub fn ordered_page_at<F, E>(
        &self,
        snapshot: u64,
        type_name: &str,
        request: &OrderedPageRequest<'_>,
        mut accept: F,
    ) -> Result<OrderedPage, E>
    where
        F: FnMut(&Object) -> Result<bool, E>,
        E: From<EngineError>,
    {
        let type_id = self.resolve_type_id(type_name)?;
        let type_def = self.live_type_def(type_name)?;
        let eq_names: Vec<&str> = request.eq.iter().map(|(f, _)| *f).collect();
        let index = self
            .find_ordered_index(type_name, &eq_names, request.order_field, request.descending)
            .ok_or_else(|| no_index_error(type_name, &eq_names, request))?;
        for (field, value) in request.eq {
            check_eq_value(type_def, field, value)?;
        }
        if let Some(after) = request.after {
            after.check_ordering(type_id, index.order_field_id, index.def.descending)?;
        }
        if request.limit == 0 {
            return Ok(OrderedPage { objects: Vec::new(), next_cursor: None, entries_read: 0 });
        }

        let eq_components: Vec<Vec<u8>> = index
            .def
            .eq_fields
            .iter()
            .map(|field| {
                let value = request.eq.iter().find(|(f, _)| f == field).map(|(_, v)| v);
                encode::component(value)
            })
            .collect();
        if request.limit == 0 {
            return Ok(OrderedPage { objects: Vec::new(), next_cursor: None, entries_read: 0 });
        }
        let group = index.group_prefix(type_id, &eq_components);
        let mut start = group.to_vec();
        if let Some(after) = request.after {
            start.extend_from_slice(&after.position());
            // The keyspace is prefix-free: `key ‖ 0x00` is the first key
            // after `key`.
            start.push(0);
        }

        // `limit` may be `usize::MAX` ("the whole ordering"): no step reads
        // more than `MAX_WINDOW` entries at once.
        let want = request.limit.saturating_add(1);
        let mut objects: Vec<Object> = Vec::with_capacity(want.min(1024));
        let mut entries_read = 0;
        let mut window = want.min(MAX_WINDOW);
        'scan: loop {
            let entries = self.storage.scan_from_at_limited(snapshot, &group, &start, window).map_err(EngineError::Storage)?;
            let exhausted = entries.len() < window;
            let ids: Vec<u64> = entries
                .iter()
                .map(|(key, _)| {
                    index.object_id_of(key).ok_or_else(|| EngineError::OrderedIndexCorrupt {
                        type_name: type_name.to_string(),
                        detail: "an index key is too short to hold an object id".into(),
                    })
                })
                .collect::<EngineResult<_>>()?;
            let object_keys: Vec<bytes::Bytes> =
                ids.iter().map(|id| KeyBuilder::object(type_id, *id)).collect();
            let key_refs: Vec<&[u8]> = object_keys.iter().map(|k| k.as_ref()).collect();
            let blobs = self.storage.multi_get_at(snapshot, &key_refs).map_err(EngineError::Storage)?;
            let mut rejected = false;
            for (id, blob) in ids.into_iter().zip(blobs) {
                // The entry and the object are written in one transaction, so
                // at one snapshot an entry always has its object.
                let blob = blob.ok_or_else(|| EngineError::OrderedIndexCorrupt {
                    type_name: type_name.to_string(),
                    detail: format!("index entry for object {id}, which does not exist"),
                })?;
                entries_read += 1;
                let object = self.decode_object(type_name, id, &blob);
                if accept(&object)? {
                    objects.push(object);
                    if objects.len() == want {
                        break 'scan;
                    }
                } else {
                    rejected = true;
                }
            }
            let Some((last, _)) = entries.last() else { break };
            if exhausted {
                break;
            }
            start = last.to_vec();
            start.push(0);
            let missing = (want - objects.len()).min(MAX_WINDOW);
            window = if rejected { (window * 2).min(MAX_WINDOW).max(missing) } else { missing };
        }

        let next_cursor = if objects.len() > request.limit {
            objects.truncate(request.limit);
            let last = objects.last().expect("limit is at least one");
            Some(self.cursor_for(type_id, index.order_field_id, index, last))
        } else {
            None
        };
        Ok(OrderedPage { objects, next_cursor, entries_read })
    }

    fn cursor_for(
        &self,
        type_id: u64,
        order_field_id: u64,
        index: &OrderedIndex,
        object: &Object,
    ) -> PageCursor {
        PageCursor {
            type_id,
            order_field_id,
            descending: index.def.descending,
            order_component: encode::component(object.fields.get(&index.def.order_field)),
            object_id: object.id,
        }
    }

    /// Order `objects` (all of type `type_name`) by `order_field`, the same
    /// way an ordered index does: by the field's value with nulls first
    /// (last when `descending`), ties by id in the same direction. Then keep
    /// the rows after `after`, and at most `limit` of them. Returns the rows
    /// and, when `limit` cut rows off, the cursor of the last row kept. A
    /// zero `limit` returns no rows and no cursor, as an index page does.
    ///
    /// This is the path for an ordering no declared index serves. It sorts
    /// what it is given, so the caller has already materialized every match.
    pub fn order_objects(
        &self,
        type_name: &str,
        objects: Vec<Object>,
        order_field: &str,
        descending: bool,
        after: Option<&PageCursor>,
        limit: Option<usize>,
    ) -> EngineResult<(Vec<Object>, Option<PageCursor>)> {
        let type_id = self.resolve_type_id(type_name)?;
        let type_def = self.live_type_def(type_name)?;
        check_orderable(type_def, order_field)
            .map_err(|e| self.field_retired_error(type_name, order_field).unwrap_or(e))?;
        let order_field_id = self.field_ids[&format!("{type_name}.{order_field}")];
        let floor = match after {
            Some(cursor) => {
                cursor.check_ordering(type_id, order_field_id, descending)?;
                Some(cursor.position())
            }
            None => None,
        };
        let mut keyed: Vec<(Vec<u8>, Vec<u8>, Object)> = objects
            .into_iter()
            .map(|object| {
                let component = encode::component(object.fields.get(order_field));
                let position = encode::sort_position(&component, object.id, descending);
                (position, component, object)
            })
            .filter(|(position, _, _)| floor.as_ref().is_none_or(|f| position > f))
            .collect();
        keyed.sort_unstable_by(|a, b| a.0.cmp(&b.0));

        let limit = limit.unwrap_or(usize::MAX);
        let more = keyed.len() > limit;
        keyed.truncate(limit);
        let next_cursor = match (more, keyed.last()) {
            (true, Some((_, component, object))) => Some(PageCursor {
                type_id,
                order_field_id,
                descending,
                order_component: component.clone(),
                object_id: object.id,
            }),
            _ => None,
        };
        Ok((keyed.into_iter().map(|(_, _, o)| o).collect(), next_cursor))
    }

    fn live_type_def(&self, type_name: &str) -> EngineResult<&TypeDef> {
        self.schema
            .get_type(type_name)
            .ok_or_else(|| EngineError::TypeNotFound(type_name.into()))
    }
}

/// `order_by` takes a scalar field with a total order: every scalar but
/// `Json`.
fn check_orderable(type_def: &TypeDef, field: &str) -> EngineResult<()> {
    let field_def = type_def.get_field(field).ok_or_else(|| EngineError::FieldNotFound {
        type_name: type_def.name.clone(),
        field: field.to_string(),
    })?;
    match &field_def.field_type {
        FieldType::Scalar(ScalarType::Json) | FieldType::Relation(_) | FieldType::Vector(_) => {
            Err(EngineError::NotOrderable {
                type_name: type_def.name.clone(),
                field: field.to_string(),
            })
        }
        FieldType::Scalar(_) => Ok(()),
    }
}

fn no_index_error(type_name: &str, eq: &[&str], request: &OrderedPageRequest<'_>) -> EngineError {
    let mut fields: Vec<&str> = eq.to_vec();
    fields.push(request.order_field);
    EngineError::NoOrderedIndex {
        type_name: type_name.to_string(),
        wanted: format!(
            "@index({}{})",
            fields.join(", "),
            if request.descending { " desc" } else { "" }
        ),
    }
}
