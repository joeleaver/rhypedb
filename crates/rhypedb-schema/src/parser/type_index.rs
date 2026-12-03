//! Type-level directives: the ordered indexes declared between a type's name
//! and its `{`, as in `type Message @index(place, created desc) { ... }`.

use super::Parser;
use crate::error::SchemaResult;
use crate::types::OrderedIndexDef;

impl Parser<'_> {
    /// Zero or more `@index(...)` directives before a type's body.
    pub(super) fn parse_type_directives(&mut self) -> SchemaResult<Vec<OrderedIndexDef>> {
        let mut indexes = Vec::new();
        loop {
            self.skip_whitespace();
            if self.peek() != Some('@') {
                return Ok(indexes);
            }
            self.advance();
            let name = self.parse_ident()?;
            if name != "index" {
                return Err(self.error(format!(
                    "unknown type directive: @{name} (a type takes only @index(...))"
                )));
            }
            indexes.push(self.parse_ordered_index()?);
        }
    }

    /// The parenthesized field list of a type-level `@index`: one or more
    /// field names separated by commas, the last of which may be followed by
    /// `asc` (the default) or `desc`.
    fn parse_ordered_index(&mut self) -> SchemaResult<OrderedIndexDef> {
        self.expect('(')?;
        let mut fields: Vec<String> = Vec::new();
        let mut direction: Option<bool> = None;
        loop {
            if direction.is_some() {
                return Err(self.error(
                    "only the last field of @index(...) takes asc/desc; the fields before it \
                     are matched with ==, so their direction has no meaning"
                        .into(),
                ));
            }
            fields.push(self.parse_ident()?);
            self.skip_whitespace();
            if self.peek().is_some_and(|c| c.is_alphabetic()) {
                let word = self.parse_ident()?;
                direction = Some(match word.as_str() {
                    "asc" => false,
                    "desc" => true,
                    other => {
                        return Err(self.error(format!(
                            "expected asc, desc, ',' or ')' after an @index field, got '{other}'"
                        )));
                    }
                });
                self.skip_whitespace();
            }
            match self.advance() {
                Some(',') => continue,
                Some(')') => break,
                Some(ch) => {
                    return Err(self.error(format!(
                        "expected ',' or ')' in @index(...), got '{ch}'"
                    )));
                }
                None => return Err(self.error("unterminated @index(...)".into())),
            }
        }
        let order_field = fields.pop().expect("the loop parses at least one field");
        Ok(OrderedIndexDef {
            eq_fields: fields,
            order_field,
            descending: direction.unwrap_or(false),
        })
    }
}
