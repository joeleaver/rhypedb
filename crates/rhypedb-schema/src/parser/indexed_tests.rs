//! `@indexed` and its `cover` parameter.

use super::*;

fn indexed_of(sdl: &str) -> IndexedDef {
    let schema = parse_schema(sdl).unwrap();
    *schema.types["T"].fields[0].indexed().expect("field carries @indexed")
}

#[test]
fn bare_indexed_covers() {
    assert_eq!(indexed_of("type T { f: Bool @indexed }"), IndexedDef { cover: true });
    assert_eq!(indexed_of("type T { f: Bool @indexed(cover: true) }"), IndexedDef::default());
}

#[test]
fn cover_false_is_parsed_and_still_indexed() {
    let schema = parse_schema("type T { f: Bool @indexed( cover : false ) @unique }").unwrap();
    let f = &schema.types["T"].fields[0];
    assert!(f.is_indexed() && f.is_unique());
    assert_eq!(f.indexed(), Some(&IndexedDef { cover: false }));
}

#[test]
fn bad_indexed_parameters_are_rejected() {
    for (sdl, needle) in [
        ("type T { f: Bool @indexed(covers: false) }", "unknown @indexed parameter: covers"),
        ("type T { f: Bool @indexed(cover: no) }", "expected `true` or `false`"),
        ("type T { f: Bool @indexed(cover: false, cover: true) }", "expected ')'"),
        ("type T { f: Bool @indexed() }", "expected identifier"),
    ] {
        let err = parse_schema(sdl).unwrap_err().to_string();
        assert!(err.contains(needle), "{sdl}: {err}");
    }
}

#[test]
fn cover_false_is_still_refused_on_json() {
    assert!(parse_schema("type T { f: Json @indexed(cover: false) }").is_err());
}
