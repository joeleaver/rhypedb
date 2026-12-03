//! Every query and schema example in the user docs (`docs/src/*.md`) and the
//! repository README goes through the real parser, so an example the language
//! does not accept fails here instead of on a reader's first try (GH #65).
//! This checks syntax only: an example that parses but does something other
//! than its prose says (links from the wrong object, say) is not caught.
//!
//! Every fenced block in the docs states what it holds in its info string:
//!
//! - ` ```query ` — statements (queries and `transaction { ... }` blocks).
//!   Each must parse with [`parse_statement`].
//!   A statement ends at the end of a line where its brackets balance, so a
//!   long `create` can span lines. `//` to the end of a line (outside a
//!   string) is a note for the reader, not part of the query, and is dropped.
//! - ` ```schema ` — a schema. It must parse and validate with [`parse_schema`].
//! - ` ```bash ` / ` ```sh ` / ` ```json ` — the queries inside are checked:
//!   `rhypedb-cli ... -e '<query>'` arguments and `"query": "<query>"` members.
//! - Anything else (` ```text `, ` ```rust `, ` ```toml `, …) is not checked.
//!
//! A block with no info string is an error: the author says what it is.
//!
//! The `no-parse` attribute (` ```query,no-parse `, ` ```schema,no-parse `)
//! marks a deliberate sketch: a vector written with `...`, a lone field
//! declaration, a schema excerpt naming types it does not define. The test
//! then requires the block NOT to parse, so the marker can't outlive the
//! reason for it: once a sketch becomes a valid example, drop the marker.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use rhypedb_query::parser::parse_statement;
use rhypedb_schema::parser::parse_schema;

/// One fenced block: where it opens, its info string split into the language
/// and attributes, and its body lines (each with its 1-based line number).
struct Fence {
    open_line: usize,
    lang: String,
    attrs: Vec<String>,
    body: Vec<(usize, String)>,
}

/// One statement pulled out of the docs, with the line it starts on.
#[derive(Debug, PartialEq)]
struct Statement {
    line: usize,
    text: String,
}

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// The fenced blocks of one Markdown file. An unterminated fence is an error.
fn fences(markdown: &str) -> Result<Vec<Fence>, String> {
    let mut out = Vec::new();
    let mut open: Option<Fence> = None;
    for (idx, raw) in markdown.lines().enumerate() {
        let line_no = idx + 1;
        let trimmed = raw.trim_start();
        match open.as_mut() {
            Some(fence) => {
                if trimmed.trim_end() == "```" {
                    out.push(open.take().expect("fence is open"));
                } else {
                    fence.body.push((line_no, raw.to_string()));
                }
            }
            None => {
                if let Some(info) = trimmed.strip_prefix("```") {
                    let mut parts = info.trim().split(',').map(|s| s.trim().to_string());
                    let lang = parts.next().unwrap_or_default();
                    open = Some(Fence {
                        open_line: line_no,
                        lang,
                        attrs: parts.filter(|a| !a.is_empty()).collect(),
                        body: Vec::new(),
                    });
                }
            }
        }
    }
    match open {
        Some(fence) => Err(format!("line {}: fence is never closed", fence.open_line)),
        None => Ok(out),
    }
}

/// Split a ```query block into statements: `//` notes outside strings are
/// dropped, and a statement ends at the end of a line where every bracket it
/// opened is closed. An unclosed bracket or string at the end is an error.
fn query_statements(body: &[(usize, String)]) -> Result<Vec<Statement>, String> {
    let mut out = Vec::new();
    let mut current = String::new();
    let mut start_line = 0;
    let mut depth: i64 = 0;
    let mut in_string = false;
    let mut last_line = 0;
    for (line_no, raw) in body {
        last_line = *line_no;
        let mut kept = String::new();
        let mut chars = raw.chars().peekable();
        let mut escaped = false;
        while let Some(ch) = chars.next() {
            if in_string {
                kept.push(ch);
                if escaped {
                    escaped = false;
                } else if ch == '\\' {
                    escaped = true;
                } else if ch == '"' {
                    in_string = false;
                }
                continue;
            }
            match ch {
                '/' if chars.peek() == Some(&'/') => break,
                '"' => in_string = true,
                '(' | '[' | '{' => depth += 1,
                ')' | ']' | '}' => depth -= 1,
                _ => {}
            }
            kept.push(ch);
        }
        if in_string {
            return Err(format!("line {line_no}: string literal runs past the end of the line"));
        }
        if depth < 0 {
            return Err(format!("line {line_no}: closing bracket with nothing open"));
        }
        let kept = kept.trim();
        if !kept.is_empty() {
            if current.is_empty() {
                start_line = *line_no;
            } else {
                current.push('\n');
            }
            current.push_str(kept);
        }
        if depth == 0 && !current.is_empty() {
            out.push(Statement { line: start_line, text: std::mem::take(&mut current) });
        }
    }
    if !current.is_empty() {
        return Err(format!(
            "line {start_line}: statement still has an open bracket at the end of the block (line {last_line})"
        ));
    }
    Ok(out)
}

/// The queries inside a shell or JSON block: `rhypedb-cli ... -e '<query>'`
/// arguments and `"query": "<json string>"` members.
fn embedded_queries(body: &[(usize, String)]) -> Result<Vec<Statement>, String> {
    let mut out = Vec::new();
    for (line_no, raw) in body {
        if raw.contains("rhypedb-cli") {
            let mut rest = raw.as_str();
            while let Some(at) = rest.find("-e '") {
                let after = &rest[at + 4..];
                let end = after
                    .find('\'')
                    .ok_or_else(|| format!("line {line_no}: unterminated -e '...' argument"))?;
                out.push(Statement { line: *line_no, text: after[..end].to_string() });
                rest = &after[end + 1..];
            }
        }
        let mut rest = raw.as_str();
        while let Some(at) = rest.find("\"query\"") {
            let after = rest[at + "\"query\"".len()..].trim_start();
            let Some(after) = after.strip_prefix(':') else {
                rest = &rest[at + 1..];
                continue;
            };
            let after = after.trim_start();
            let end = json_string_end(after)
                .ok_or_else(|| format!("line {line_no}: \"query\" member is not a JSON string"))?;
            let text: String = serde_json::from_str(&after[..end])
                .map_err(|e| format!("line {line_no}: bad JSON string in \"query\": {e}"))?;
            out.push(Statement { line: *line_no, text });
            rest = &after[end..];
        }
    }
    Ok(out)
}

/// The byte length of the JSON string literal `s` starts with, quotes included.
fn json_string_end(s: &str) -> Option<usize> {
    let mut chars = s.char_indices();
    if chars.next()?.1 != '"' {
        return None;
    }
    let mut escaped = false;
    for (i, ch) in chars {
        if escaped {
            escaped = false;
        } else if ch == '\\' {
            escaped = true;
        } else if ch == '"' {
            return Some(i + 1);
        }
    }
    None
}

/// Tallies of what was checked, so a test that silently checks nothing fails.
#[derive(Default)]
struct Checked {
    queries: usize,
    schemas: usize,
    sketches: usize,
}

/// Check one file's blocks, appending a line per problem to `errors`.
fn check_file(name: &str, markdown: &str, checked: &mut Checked, errors: &mut String) {
    let fences = match fences(markdown) {
        Ok(f) => f,
        Err(e) => {
            let _ = writeln!(errors, "{name}: {e}");
            return;
        }
    };
    for fence in fences {
        let at = format!("{name}:{}", fence.open_line);
        let no_parse = fence.attrs.iter().any(|a| a == "no-parse");
        if let Some(bad) = fence.attrs.iter().find(|a| a.as_str() != "no-parse") {
            let _ = writeln!(errors, "{at}: unknown fence attribute `{bad}` (only `no-parse` is known)");
            continue;
        }
        match fence.lang.as_str() {
            "" => {
                let _ = writeln!(
                    errors,
                    "{at}: fenced block has no info string; tag it `query`, `schema`, `text`, `bash`, …"
                );
            }
            "query" => match query_statements(&fence.body) {
                Err(e) => {
                    let _ = writeln!(errors, "{name}: {e}");
                }
                Ok(statements) if statements.is_empty() => {
                    let _ = writeln!(errors, "{at}: ```query block holds no statement");
                }
                Ok(statements) => {
                    for s in statements {
                        let result = parse_statement(&s.text);
                        if no_parse {
                            checked.sketches += 1;
                            if result.is_ok() {
                                let _ = writeln!(
                                    errors,
                                    "{name}:{}: parses, so drop `no-parse` from its block: {}",
                                    s.line, s.text
                                );
                            }
                        } else {
                            checked.queries += 1;
                            if let Err(e) = result {
                                let _ = writeln!(errors, "{name}:{}: {e}\n    {}", s.line, s.text);
                            }
                        }
                    }
                }
            },
            "schema" => {
                let text: String =
                    fence.body.iter().map(|(_, l)| l.as_str()).collect::<Vec<_>>().join("\n");
                let result = parse_schema(&text);
                if no_parse {
                    checked.sketches += 1;
                    if result.is_ok() {
                        let _ = writeln!(errors, "{at}: schema parses, so drop `no-parse` from its block");
                    }
                } else {
                    checked.schemas += 1;
                    if let Err(e) = result {
                        let _ = writeln!(errors, "{at}: schema does not parse: {e}");
                    }
                }
            }
            "bash" | "sh" | "json" => {
                if no_parse {
                    let _ = writeln!(errors, "{at}: `no-parse` is only for `query` and `schema` blocks");
                    continue;
                }
                match embedded_queries(&fence.body) {
                    Err(e) => {
                        let _ = writeln!(errors, "{name}: {e}");
                    }
                    Ok(statements) => {
                        for s in statements {
                            checked.queries += 1;
                            if let Err(e) = parse_statement(&s.text) {
                                let _ = writeln!(errors, "{name}:{}: {e}\n    {}", s.line, s.text);
                            }
                        }
                    }
                }
            }
            _ if no_parse => {
                let _ = writeln!(errors, "{at}: `no-parse` is only for `query` and `schema` blocks");
            }
            _ => {}
        }
    }
}

#[test]
fn every_docs_example_parses() {
    let dir = repo_root().join("docs/src");
    let mut files: Vec<PathBuf> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("reading {}: {e}", dir.display()))
        .map(|entry| entry.expect("dir entry").path())
        .filter(|p| p.extension().is_some_and(|ext| ext == "md"))
        .collect();
    files.sort();
    assert!(files.len() > 5, "found only {} Markdown files in {}", files.len(), dir.display());
    files.push(repo_root().join("README.md"));

    let mut checked = Checked::default();
    let mut errors = String::new();
    for path in &files {
        let name = path.file_name().expect("file name").to_string_lossy();
        let markdown = std::fs::read_to_string(path).expect("read docs page");
        check_file(&name, &markdown, &mut checked, &mut errors);
    }
    assert!(errors.is_empty(), "docs examples that don't match the language:\n{errors}");
    // The docs hold well over this many; a drop to near zero means the
    // extraction broke, not that the docs got shorter.
    assert!(checked.queries >= 50, "checked only {} queries", checked.queries);
    assert!(checked.schemas >= 3, "checked only {} schemas", checked.schemas);
}

// ---- the extractor itself ----

fn body(text: &str) -> Vec<(usize, String)> {
    text.lines().enumerate().map(|(i, l)| (i + 1, l.to_string())).collect()
}

fn texts(statements: Vec<Statement>) -> Vec<String> {
    statements.into_iter().map(|s| s.text).collect()
}

#[test]
fn statements_split_per_line_and_span_lines_while_brackets_are_open() {
    let block = body(
        "User.get(1)\n\nEvent.create({\n  a: 1,   // note\n  b: [1, 2]\n})\nUser   // all users\n",
    );
    let statements = query_statements(&block).unwrap();
    assert_eq!(statements[0], Statement { line: 1, text: "User.get(1)".into() });
    assert_eq!(statements[1].line, 3);
    assert_eq!(statements[1].text, "Event.create({\na: 1,\nb: [1, 2]\n})");
    assert_eq!(statements[2], Statement { line: 7, text: "User".into() });
    assert_eq!(statements.len(), 3);
}

#[test]
fn slashes_and_brackets_inside_strings_are_part_of_the_query() {
    let block = body(r#"Post.filter(.url == "https://x/(y") // note"#);
    assert_eq!(texts(query_statements(&block).unwrap()), [r#"Post.filter(.url == "https://x/(y")"#]);
    let escaped = body(r#"User.create({ name: "a \"q\" // b" })"#);
    assert_eq!(
        texts(query_statements(&escaped).unwrap()),
        [r#"User.create({ name: "a \"q\" // b" })"#]
    );
}

#[test]
fn an_unclosed_statement_is_an_error_not_a_silent_skip() {
    assert!(query_statements(&body("User.create({ name: \"a\"")).is_err());
    assert!(query_statements(&body("User.get(1))")).is_err());
    assert!(query_statements(&body("User.filter(.name == \"a)")).is_err());
}

#[test]
fn shell_and_json_blocks_yield_their_queries() {
    let block = body(concat!(
        "rhypedb-cli -e 'User.get(1)'\n",
        "curl -d '{\"query\": \"User.get(1).update({ name: \\\"Ann\\\" })\"}'\n",
        "{ \"query\":\"User\", \"origin\": \"9\" }\n",
        "echo -e 'not a query'\n",
    ));
    assert_eq!(
        texts(embedded_queries(&block).unwrap()),
        ["User.get(1)", r#"User.get(1).update({ name: "Ann" })"#, "User"]
    );
}

#[test]
fn untagged_unknown_and_stale_markers_are_reported() {
    let check = |md: &str| {
        let mut checked = Checked::default();
        let mut errors = String::new();
        check_file("t.md", md, &mut checked, &mut errors);
        errors
    };
    assert!(check("```\nUser.get(1)\n```\n").contains("no info string"));
    assert!(check("```query,ignore\nUser\n```\n").contains("unknown fence attribute"));
    assert!(check("```query,no-parse\nUser.get(1)\n```\n").contains("drop `no-parse`"));
    assert!(check("```query,no-parse\nUser.get(1, ...)\n```\n").is_empty());
    assert!(check("```query\nPost.create({ author: User.get(1) })\n```\n").contains("t.md:2"));
    assert!(check("```text\nanything ( at all\n```\n").is_empty());
    assert!(check("```query\nUser\n").contains("never closed"));
}
