//! The arguments of the `.link(...)` and `.unlink(...)` steps.
//!
//! ```text
//! link   = "link("   [ "." FIELD "," ] IDENT ".get(" INT ")" [ "," object ] ")"
//! unlink = "unlink(" [ "." FIELD "," ] IDENT ".get(" INT ")" ")"
//! ```
//!
//! The optional leading `.field` names the source's relation field. Without
//! it the executor picks the one relation field on the source type that
//! points to the target type, which is ambiguous when there are several (a
//! `parent` and its `@inverse` `children`, say).

use std::collections::HashMap;

use super::Parser;
use crate::ast::Step;
use crate::error::QueryResult;

impl Parser<'_> {
    /// The arguments of `.link(...)`, after the step name.
    pub(super) fn parse_link_args(&mut self) -> QueryResult<Step> {
        self.expect_char('(')?;
        let field_name = self.parse_link_field()?;
        let (target_type, target_id) = self.parse_link_target()?;
        self.skip_ws();
        let edge_fields = if self.peek() == Some(',') {
            self.advance();
            self.parse_object()?
        } else {
            HashMap::new()
        };
        self.expect_char(')')?;
        Ok(Step::Link {
            field_name,
            target_type,
            target_id,
            edge_fields,
        })
    }

    /// The arguments of `.unlink(...)`, after the step name.
    pub(super) fn parse_unlink_args(&mut self) -> QueryResult<Step> {
        self.expect_char('(')?;
        let field_name = self.parse_link_field()?;
        let (target_type, target_id) = self.parse_link_target()?;
        self.expect_char(')')?;
        Ok(Step::Unlink {
            field_name,
            target_type,
            target_id,
        })
    }

    /// An optional leading `.field,` naming the relation field.
    fn parse_link_field(&mut self) -> QueryResult<Option<String>> {
        self.skip_ws();
        if self.peek() != Some('.') {
            return Ok(None);
        }
        self.advance();
        let field = self.parse_ident()?;
        self.expect_char(',')?;
        Ok(Some(field))
    }

    /// `Target.get(id)`.
    fn parse_link_target(&mut self) -> QueryResult<(String, u64)> {
        let target_type = self.parse_ident()?;
        self.expect_char('.')?;
        self.expect_str("get")?;
        self.expect_char('(')?;
        let target_id = self.parse_int()? as u64;
        self.expect_char(')')?;
        Ok((target_type, target_id))
    }
}

#[cfg(test)]
mod tests {
    use crate::ast::{Literal, Step};
    use crate::error::QueryError;
    use crate::parser::parse_query;

    fn last_step(q: &str) -> Step {
        parse_query(q).unwrap().steps.pop().unwrap()
    }

    #[test]
    fn link_names_its_field_or_leaves_it_to_the_executor() {
        match last_step("Page.get(1).link(.parent, Page.get(2))") {
            Step::Link { field_name, target_type, target_id, edge_fields } => {
                assert_eq!(field_name.as_deref(), Some("parent"));
                assert_eq!((target_type.as_str(), target_id), ("Page", 2));
                assert!(edge_fields.is_empty());
            }
            other => panic!("{other:?}"),
        }
        match last_step("User.get(1).link( .rated , Movie.get(42), { rating: 4.5 })") {
            Step::Link { field_name, edge_fields, .. } => {
                assert_eq!(field_name.as_deref(), Some("rated"));
                assert_eq!(edge_fields.get("rating"), Some(&Literal::Float(4.5)));
            }
            other => panic!("{other:?}"),
        }
        assert!(matches!(
            last_step("Page.get(1).link(Page.get(2))"),
            Step::Link { field_name: None, .. }
        ));
    }

    #[test]
    fn unlink_names_its_field_or_leaves_it_to_the_executor() {
        assert_eq!(
            last_step("Page.get(1).unlink(.parent, Page.get(2))"),
            Step::Unlink {
                field_name: Some("parent".into()),
                target_type: "Page".into(),
                target_id: 2
            }
        );
        assert!(matches!(
            last_step("Page.get(1).unlink(Page.get(2))"),
            Step::Unlink { field_name: None, .. }
        ));
    }

    #[test]
    fn malformed_field_arguments_are_refused() {
        for bad in [
            "Page.get(1).link(.parent Page.get(2))",
            "Page.get(1).link(., Page.get(2))",
            "Page.get(1).link(.parent)",
            "Page.get(1).link(.parent, .children, Page.get(2))",
            "Page.get(1).unlink(.parent Page.get(2))",
            "Page.get(1).unlink(.parent, Page.get(2), { a: 1 })",
        ] {
            assert!(
                matches!(parse_query(bad), Err(QueryError::Parse { .. })),
                "{bad} must be a parse error"
            );
        }
    }
}
