//! The id list of the `Type.get_many([id, ...])` source.

use super::Parser;
use crate::error::QueryResult;

impl Parser<'_> {
    /// `"[" (ID ("," ID)* [","])? "]"` — a list of object ids, kept exactly as
    /// written (duplicates and order included; the executor applies the
    /// engine's sort + dedup). A trailing comma is accepted, as in
    /// `create_batch`. The scan is iterative, so a list of many thousands of
    /// ids costs no recursion.
    pub(super) fn parse_id_list(&mut self) -> QueryResult<Vec<u64>> {
        self.expect_char('[')?;
        let mut ids = Vec::new();
        self.skip_ws();
        if self.peek() == Some(']') {
            self.advance();
            return Ok(ids);
        }
        loop {
            ids.push(self.parse_id()?);
            self.skip_ws();
            match self.peek() {
                Some(',') => {
                    self.advance();
                    self.skip_ws();
                    if self.peek() == Some(']') {
                        self.advance();
                        return Ok(ids);
                    }
                }
                Some(']') => {
                    self.advance();
                    return Ok(ids);
                }
                _ => return Err(self.error("expected ',' or ']' in id list")),
            }
        }
    }

    /// One object id: an unsigned decimal in the full `u64` range. A sign, a
    /// fraction or an out-of-range value is a parse error, never wrapped or
    /// truncated into some other id.
    fn parse_id(&mut self) -> QueryResult<u64> {
        self.skip_ws();
        let start = self.pos;
        while matches!(self.peek(), Some(ch) if ch.is_ascii_digit()) {
            self.advance();
        }
        if self.pos == start {
            return Err(self.error("expected an object id (an unsigned integer)"));
        }
        if matches!(self.peek(), Some('.' | 'e' | 'E')) {
            return Err(self.error("an object id must be a whole number"));
        }
        self.input[start..self.pos]
            .parse()
            .map_err(|_| self.error("object id does not fit in an unsigned 64-bit integer"))
    }
}

#[cfg(test)]
mod tests {
    use crate::ast::{Source, Step};
    use crate::error::QueryError;
    use crate::parser::parse_query;

    fn ids_of(q: &str) -> Vec<u64> {
        match parse_query(q).unwrap().source {
            Source::GetMany { type_name, ids } => {
                assert_eq!(type_name, "User");
                ids
            }
            other => panic!("expected GetMany, got {other:?}"),
        }
    }

    #[test]
    fn parses_ids_as_written() {
        assert_eq!(ids_of("User.get_many([3, 1, 2])"), vec![3, 1, 2]);
        assert_eq!(ids_of("User.get_many([ 7 ,7,  7 ])"), vec![7, 7, 7]);
        assert_eq!(ids_of("User.get_many([1, 2,])"), vec![1, 2]);
        assert_eq!(ids_of("User.get_many([])"), Vec::<u64>::new());
        assert_eq!(ids_of("User.get_many( [ ] )"), Vec::<u64>::new());
        assert_eq!(
            ids_of("User.get_many([18446744073709551615])"),
            vec![u64::MAX]
        );
    }

    #[test]
    fn chains_like_any_source() {
        let q = parse_query("User.get_many([1, 2]).filter(.age > 3).friends.limit(5)").unwrap();
        assert_eq!(q.steps.len(), 3);
        assert!(matches!(&q.steps[1], Step::Traverse { field_name } if field_name == "friends"));
        assert_eq!(q.steps[2], Step::Limit { count: 5 });
    }

    #[test]
    fn a_large_list_parses() {
        let ids: Vec<u64> = (1..=20_000).collect();
        let list = ids
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join(", ");
        assert_eq!(ids_of(&format!("User.get_many([{list}])")), ids);
    }

    #[test]
    fn malformed_lists_are_refused() {
        for bad in [
            "User.get_many()",
            "User.get_many(1, 2)",
            "User.get_many([1 2])",
            "User.get_many([1,,2])",
            "User.get_many([,])",
            "User.get_many([-1])",
            "User.get_many([+1])",
            "User.get_many([1.5])",
            "User.get_many([1e3])",
            "User.get_many([\"1\"])",
            "User.get_many([18446744073709551616])",
            "User.get_many([1, 2]",
            "User.get_many([1, 2)",
        ] {
            assert!(
                matches!(parse_query(bad), Err(QueryError::Parse { .. })),
                "{bad} must be a parse error"
            );
        }
    }
}
