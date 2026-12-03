use std::collections::HashMap;

use crate::error::{SchemaError, SchemaResult};
use crate::types::*;

mod type_index;
mod validate;

use validate::validate_schema;

/// Parse an SDL string into a validated Schema.
pub fn parse_schema(input: &str) -> SchemaResult<Schema> {
    let mut parser = Parser::new(input);
    let mut types = HashMap::new();

    parser.skip_whitespace();
    while !parser.is_eof() {
        let type_def = parser.parse_type_def()?;
        if types.contains_key(&type_def.name) {
            return Err(SchemaError::DuplicateType(type_def.name));
        }
        types.insert(type_def.name.clone(), type_def);
        parser.skip_whitespace();
    }

    let schema = Schema { types };
    validate_schema(&schema)?;
    Ok(schema)
}

struct Parser<'a> {
    input: &'a str,
    pos: usize,
    line: usize,
    col: usize,
}

impl<'a> Parser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            input,
            pos: 0,
            line: 1,
            col: 1,
        }
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.input.len()
    }

    fn peek(&self) -> Option<char> {
        self.input[self.pos..].chars().next()
    }

    fn advance(&mut self) -> Option<char> {
        let ch = self.peek()?;
        self.pos += ch.len_utf8();
        if ch == '\n' {
            self.line += 1;
            self.col = 1;
        } else {
            self.col += 1;
        }
        Some(ch)
    }

    fn skip_whitespace(&mut self) {
        while let Some(ch) = self.peek() {
            if ch.is_whitespace() {
                self.advance();
            } else if ch == '/' && self.input[self.pos..].starts_with("//") {
                // Line comment.
                while let Some(c) = self.advance() {
                    if c == '\n' {
                        break;
                    }
                }
            } else {
                break;
            }
        }
    }

    fn expect(&mut self, expected: char) -> SchemaResult<()> {
        self.skip_whitespace();
        match self.advance() {
            Some(ch) if ch == expected => Ok(()),
            Some(ch) => Err(self.error(format!("expected '{expected}', got '{ch}'"))),
            None => Err(self.error(format!("expected '{expected}', got EOF"))),
        }
    }

    fn parse_ident(&mut self) -> SchemaResult<String> {
        self.skip_whitespace();
        let start = self.pos;
        while let Some(ch) = self.peek() {
            if ch.is_alphanumeric() || ch == '_' {
                self.advance();
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(self.error("expected identifier".into()));
        }
        Ok(self.input[start..self.pos].to_string())
    }

    fn parse_u32(&mut self) -> SchemaResult<u32> {
        self.skip_whitespace();
        let start = self.pos;
        while let Some(ch) = self.peek() {
            if ch.is_ascii_digit() {
                self.advance();
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(self.error("expected number".into()));
        }
        self.input[start..self.pos]
            .parse()
            .map_err(|_| self.error("invalid number".into()))
    }

    fn error(&self, message: String) -> SchemaError {
        SchemaError::Parse {
            line: self.line,
            col: self.col,
            message,
        }
    }

    fn parse_type_def(&mut self) -> SchemaResult<TypeDef> {
        self.skip_whitespace();
        let keyword = self.parse_ident()?;
        if keyword != "type" {
            return Err(self.error(format!("expected 'type', got '{keyword}'")));
        }

        let name = self.parse_ident()?;
        let indexes = self.parse_type_directives()?;
        self.expect('{')?;

        let mut fields = Vec::new();
        loop {
            self.skip_whitespace();
            if self.peek() == Some('}') {
                self.advance();
                break;
            }
            fields.push(self.parse_field_def()?);
        }

        Ok(TypeDef {
            name,
            fields,
            indexes,
        })
    }

    fn parse_field_def(&mut self) -> SchemaResult<FieldDef> {
        let name = self.parse_ident()?;
        self.expect(':')?;

        let field_type = self.parse_field_type()?;

        // Parse optional edge fields for relationships: { rating: f32, ... }
        let field_type = if let FieldType::Relation(mut rel) = field_type {
            self.skip_whitespace();
            if self.peek() == Some('{') {
                rel.edge_fields = self.parse_edge_fields()?;
            }
            FieldType::Relation(rel)
        } else {
            field_type
        };

        // Parse directives.
        let mut directives = Vec::new();
        loop {
            self.skip_whitespace();
            if self.peek() == Some('@') {
                self.advance();
                directives.push(self.parse_directive()?);
            } else {
                break;
            }
        }

        Ok(FieldDef {
            name,
            field_type,
            directives,
        })
    }

    fn parse_field_type(&mut self) -> SchemaResult<FieldType> {
        self.skip_whitespace();

        // Check for array type: [TypeName]
        if self.peek() == Some('[') {
            self.advance();
            let inner = self.parse_ident()?;
            self.expect(']')?;

            // Could be [Vector<N>] but that doesn't make sense — vectors aren't arrays of types.
            // Arrays are always relationships.
            return Ok(FieldType::Relation(RelationType {
                target_type: inner,
                is_many: true,
                edge_fields: Vec::new(),
            }));
        }

        let type_name = self.parse_ident()?;

        // Check for Vector<N>
        if type_name == "Vector" {
            self.expect('<')?;
            let dims = self.parse_u32()?;
            self.expect('>')?;
            return Ok(FieldType::Vector(VectorType { dimensions: dims }));
        }

        // Check if this is a scalar type.
        if let Some(scalar) = parse_scalar_type(&type_name) {
            return Ok(FieldType::Scalar(scalar));
        }

        // Otherwise it's a singular relationship.
        Ok(FieldType::Relation(RelationType {
            target_type: type_name,
            is_many: false,
            edge_fields: Vec::new(),
        }))
    }

    fn parse_edge_fields(&mut self) -> SchemaResult<Vec<EdgeFieldDef>> {
        self.expect('{')?;
        let mut fields = Vec::new();

        loop {
            self.skip_whitespace();
            if self.peek() == Some('}') {
                self.advance();
                break;
            }

            let name = self.parse_ident()?;
            self.expect(':')?;
            let type_name = self.parse_ident()?;
            let scalar_type = parse_scalar_type(&type_name).ok_or_else(|| {
                self.error(format!("edge field must be a scalar type, got '{type_name}'"))
            })?;

            fields.push(EdgeFieldDef { name, scalar_type });

            // Optional comma.
            self.skip_whitespace();
            if self.peek() == Some(',') {
                self.advance();
            }
        }

        Ok(fields)
    }

    fn parse_directive(&mut self) -> SchemaResult<Directive> {
        let name = self.parse_ident()?;

        match name.as_str() {
            "unique" => Ok(Directive::Unique),

            "indexed" => {
                let mut def = IndexedDef::default();
                self.skip_whitespace();
                // Bare `@indexed` takes the default; `@indexed(cover: false)`
                // sets it.
                if self.peek() != Some('(') {
                    return Ok(Directive::Indexed(def));
                }
                self.advance();
                let key = self.parse_ident()?;
                if key != "cover" {
                    return Err(self.error(format!("unknown @indexed parameter: {key}")));
                }
                self.expect(':')?;
                def.cover = self.parse_bool_value()?;
                self.expect(')')?;
                Ok(Directive::Indexed(def))
            }

            "on_delete" => {
                self.expect('(')?;
                let policy_name = self.parse_ident()?;
                self.expect(')')?;
                let policy = match policy_name.as_str() {
                    "remove" => OnDeletePolicy::Remove,
                    "cascade" => OnDeletePolicy::Cascade,
                    "deny" => OnDeletePolicy::Deny,
                    _ => {
                        return Err(SchemaError::InvalidOnDelete(policy_name));
                    }
                };
                Ok(Directive::OnDelete(policy))
            }

            "inverse" => {
                self.expect('(')?;
                let type_name = self.parse_ident()?;
                self.expect('.')?;
                let field_name = self.parse_ident()?;
                self.expect(')')?;
                Ok(Directive::Inverse(InverseDef {
                    type_name,
                    field_name,
                }))
            }

            "index" => {
                self.expect('(')?;
                let index_type_name = self.parse_ident()?;
                let index_type = match index_type_name.as_str() {
                    "hnsw" => IndexType::Hnsw,
                    _ => return Err(self.error(format!("unknown index type: {index_type_name}"))),
                };

                let mut metric = None;
                let mut quantization = None;
                let mut m = None;
                let mut ef_construction = None;

                // Parse optional key-value parameters.
                loop {
                    self.skip_whitespace();
                    if self.peek() == Some(')') {
                        self.advance();
                        break;
                    }
                    self.expect(',')?;
                    let key = self.parse_ident()?;
                    self.expect(':')?;

                    match key.as_str() {
                        "metric" => {
                            let val = self.parse_ident()?;
                            metric = Some(match val.as_str() {
                                "cosine" => DistanceMetric::Cosine,
                                "l2" => DistanceMetric::L2,
                                "dot_product" => DistanceMetric::DotProduct,
                                _ => return Err(self.error(format!("unknown metric: {val}"))),
                            });
                        }
                        "quantization" => {
                            let val = self.parse_ident()?;
                            quantization = Some(match val.as_str() {
                                "turboquant_2bit" => QuantizationType::TurboQuant2Bit,
                                "turboquant_3bit" => QuantizationType::TurboQuant3Bit,
                                "turboquant_4bit" => QuantizationType::TurboQuant4Bit,
                                "none" => QuantizationType::None,
                                _ => {
                                    return Err(
                                        self.error(format!("unknown quantization: {val}"))
                                    )
                                }
                            });
                        }
                        "m" => {
                            m = Some(self.parse_u32()?);
                        }
                        "ef_construction" => {
                            ef_construction = Some(self.parse_u32()?);
                        }
                        _ => return Err(self.error(format!("unknown index parameter: {key}"))),
                    }
                }

                Ok(Directive::Index(IndexDef {
                    index_type,
                    metric,
                    quantization,
                    m,
                    ef_construction,
                }))
            }

            "vectorize" => {
                self.expect('(')?;
                let mut source_field = None;
                let mut model = None;

                loop {
                    self.skip_whitespace();
                    if self.peek() == Some(')') {
                        self.advance();
                        break;
                    }
                    if source_field.is_some() || model.is_some() {
                        self.expect(',')?;
                    }

                    let key = self.parse_ident()?;
                    self.expect(':')?;

                    match key.as_str() {
                        "source" => {
                            self.skip_whitespace();
                            source_field = Some(self.parse_string_value()?);
                        }
                        "model" => {
                            self.skip_whitespace();
                            model = Some(self.parse_string_value()?);
                        }
                        _ => {
                            return Err(
                                self.error(format!("unknown @vectorize parameter: {key}"))
                            )
                        }
                    }
                }

                let source_field = source_field.ok_or_else(|| {
                    self.error("@vectorize requires 'source' parameter".into())
                })?;
                let model = model.ok_or_else(|| {
                    self.error("@vectorize requires 'model' parameter".into())
                })?;

                Ok(Directive::Vectorize(VectorizeDef {
                    source_field,
                    model,
                }))
            }

            "fulltext" => {
                let mut def = FulltextDef::default();
                self.skip_whitespace();
                // Bare `@fulltext` takes every default; `@fulltext(...)`
                // carries `key: value` pairs.
                if self.peek() != Some('(') {
                    return Ok(Directive::Fulltext(def));
                }
                self.advance();
                let mut seen_analyzer = false;
                let mut seen_positions = false;
                loop {
                    self.skip_whitespace();
                    if self.peek() == Some(')') {
                        self.advance();
                        break;
                    }
                    if seen_analyzer || seen_positions {
                        self.expect(',')?;
                    }
                    let key = self.parse_ident()?;
                    self.expect(':')?;
                    match key.as_str() {
                        "analyzer" => {
                            if seen_analyzer {
                                return Err(self.error(
                                    "duplicate @fulltext parameter: analyzer".into(),
                                ));
                            }
                            seen_analyzer = true;
                            let name = self.parse_string_value()?;
                            if !FulltextDef::KNOWN_ANALYZERS.contains(&name.as_str()) {
                                return Err(self.error(format!(
                                    "unknown @fulltext analyzer: \"{name}\" (known: {})",
                                    FulltextDef::KNOWN_ANALYZERS.join(", ")
                                )));
                            }
                            def.analyzer = name;
                        }
                        "positions" => {
                            if seen_positions {
                                return Err(self.error(
                                    "duplicate @fulltext parameter: positions".into(),
                                ));
                            }
                            seen_positions = true;
                            def.positions = self.parse_bool_value()?;
                        }
                        _ => {
                            return Err(
                                self.error(format!("unknown @fulltext parameter: {key}"))
                            )
                        }
                    }
                }
                Ok(Directive::Fulltext(def))
            }

            _ => Err(self.error(format!("unknown directive: @{name}"))),
        }
    }

    /// A bare `true` / `false` literal (directive parameter values).
    fn parse_bool_value(&mut self) -> SchemaResult<bool> {
        self.skip_whitespace();
        // A non-identifier start (e.g. a quoted "yes") gets the same clear
        // message instead of a bare "expected identifier".
        if !self.peek().is_some_and(|c| c.is_alphabetic()) {
            let found = self.peek().map(|c| c.to_string()).unwrap_or_default();
            return Err(self.error(format!("expected `true` or `false`, found `{found}`")));
        }
        let word = self.parse_ident()?;
        match word.as_str() {
            "true" => Ok(true),
            "false" => Ok(false),
            _ => Err(self.error(format!("expected `true` or `false`, found `{word}`"))),
        }
    }

    fn parse_string_value(&mut self) -> SchemaResult<String> {
        self.skip_whitespace();
        self.expect('"')?;
        let start = self.pos;
        while let Some(ch) = self.peek() {
            if ch == '"' {
                let s = self.input[start..self.pos].to_string();
                self.advance();
                return Ok(s);
            }
            self.advance();
        }
        Err(self.error("unterminated string".into()))
    }
}

fn parse_scalar_type(name: &str) -> Option<ScalarType> {
    match name {
        "String" => Some(ScalarType::String),
        "u32" => Some(ScalarType::U32),
        "u64" => Some(ScalarType::U64),
        "i32" => Some(ScalarType::I32),
        "i64" => Some(ScalarType::I64),
        "f32" => Some(ScalarType::F32),
        "f64" => Some(ScalarType::F64),
        "Bool" => Some(ScalarType::Bool),
        "DateTime" => Some(ScalarType::DateTime),
        "Bytes" => Some(ScalarType::Bytes),
        "Json" => Some(ScalarType::Json),
        _ => None,
    }
}

#[cfg(test)]
mod tests;
#[cfg(test)]
mod indexed_tests;
