use super::*;

#[test]
fn internal_key_roundtrip() {
    let user_key = KeyBuilder::object(1, 42);
    let ik = InternalKey::new(&user_key, 100);
    assert_eq!(ik.user_key(), &user_key[..]);
    assert_eq!(ik.version(), 100);
}

#[test]
fn internal_key_ordering() {
    let user_key = KeyBuilder::object(1, 42);
    let v10 = InternalKey::new(&user_key, 10);
    let v20 = InternalKey::new(&user_key, 20);
    // Higher version should sort FIRST (lower bytes due to bit inversion)
    assert!(v20 < v10);
}

#[test]
fn different_user_keys_sort_by_prefix() {
    let k1 = InternalKey::new(&KeyBuilder::object(1, 1), 5);
    let k2 = InternalKey::new(&KeyBuilder::object(1, 2), 5);
    assert!(k1 < k2);
}

#[test]
fn edge_key_structure() {
    let key = KeyBuilder::edge(10, 20, 30);
    assert_eq!(key[0], b'e');
    assert_eq!(key[1], b':');
}

#[test]
fn prefix_is_prefix_of_full_key() {
    let prefix = KeyBuilder::edge_prefix(10, 20);
    let full = KeyBuilder::edge(10, 20, 30);
    assert!(full.starts_with(&prefix));
}

#[test]
fn fulltext_keys_layout_prefixes_and_arena_parity() {
    let term = b"invoice\x00\x00"; // engine-encoded term carries its terminator
    let posting = KeyBuilder::fulltext_posting(7, 3, 2, term, 99);
    // f : type(8) : field(8) : gen(4) : term obj(8)
    assert_eq!(posting[0], b'f');
    assert_eq!(posting.len(), 1 + 1 + 8 + 1 + 8 + 1 + 4 + 1 + term.len() + 8);
    assert_eq!(&posting[2..10], &7u64.to_be_bytes());
    assert_eq!(&posting[11..19], &3u64.to_be_bytes());
    assert_eq!(&posting[20..24], &2u32.to_be_bytes());
    assert_eq!(KeyBuilder::fulltext_object_id(&posting), Some(99));

    let term_prefix = KeyBuilder::fulltext_term_prefix(7, 3, 2, term);
    assert!(posting.starts_with(&term_prefix));
    // A longer term sharing the bytes does NOT match the exact-term prefix.
    let longer = KeyBuilder::fulltext_posting(7, 3, 2, b"invoices\x00\x00", 99);
    assert!(!longer.starts_with(&term_prefix));
    let field_prefix = KeyBuilder::fulltext_field_prefix(7, 3, 2);
    assert!(posting.starts_with(&field_prefix));
    assert!(term_prefix.starts_with(&field_prefix));
    // A different generation is a different namespace.
    assert!(!KeyBuilder::fulltext_posting(7, 3, 3, term, 99).starts_with(&field_prefix));
    let all = KeyBuilder::fulltext_field_all_generations_prefix(7, 3);
    assert!(KeyBuilder::fulltext_posting(7, 3, 3, term, 99).starts_with(&all));
    assert!(field_prefix.starts_with(&all));

    let doc = KeyBuilder::fulltext_doc(7, 3, 2, 99);
    assert_eq!(doc[0], b'l');
    assert_eq!(KeyBuilder::fulltext_object_id(&doc), Some(99));
    assert!(doc.starts_with(&KeyBuilder::fulltext_doc_prefix(7, 3, 2)));
    assert!(doc.starts_with(&KeyBuilder::fulltext_doc_all_generations_prefix(7, 3)));
    assert!(!KeyBuilder::fulltext_doc(7, 3, 1, 99).starts_with(&KeyBuilder::fulltext_doc_prefix(7, 3, 2)));
    assert_eq!(KeyBuilder::fulltext_object_id(b"short"), None);

    // The encoded term (with its terminator) slices back out of a posting
    // key; an unterminated prefix scan key is not a posting.
    assert_eq!(KeyBuilder::fulltext_posting_term(&posting), Some(&term[..]));
    assert_eq!(KeyBuilder::fulltext_posting_term(&longer), Some(&b"invoices\x00\x00"[..]));
    let escaped = KeyBuilder::fulltext_posting(7, 3, 2, b"a\x00\x01b\x00\x00", 5);
    assert_eq!(KeyBuilder::fulltext_posting_term(&escaped), Some(&b"a\x00\x01b\x00\x00"[..]));
    assert_eq!(KeyBuilder::fulltext_posting_term(&KeyBuilder::fulltext_term_prefix(7, 3, 2, b"inv")), None);
    assert_eq!(KeyBuilder::fulltext_posting_term(&KeyBuilder::fulltext_posting(7, 3, 2, b"x", 5)), None);
    assert_eq!(KeyBuilder::fulltext_posting_term(&doc), None);
    // The unterminated prefix `inv` covers every term starting with it.
    let scan = KeyBuilder::fulltext_term_prefix(7, 3, 2, b"inv");
    assert!(posting.starts_with(&scan) && longer.starts_with(&scan));
    assert!(!KeyBuilder::fulltext_posting(7, 3, 2, b"in\x00\x00", 1).starts_with(&scan));

    // Generation decodes from either key shape; marker ids round-trip.
    assert_eq!(KeyBuilder::fulltext_generation(&posting), Some(2));
    assert_eq!(KeyBuilder::fulltext_generation(&doc), Some(2));
    assert_eq!(KeyBuilder::fulltext_generation(b"short"), None);
    let marker = KeyBuilder::catalog_fulltext_marker(7, 3);
    assert!(marker.starts_with(&KeyBuilder::catalog_fulltext_marker_prefix()));
    assert!(marker.starts_with(&KeyBuilder::catalog_prefix_all()));
    assert_eq!(KeyBuilder::catalog_fulltext_marker_ids(&marker), Some((7, 3)));
    assert_eq!(KeyBuilder::catalog_fulltext_marker_ids(&marker[..10]), None);

    // Arena builders produce byte-identical keys.
    let mut buf = Vec::new();
    let (s, e) = KeyBuilder::fulltext_posting_into(&mut buf, 7, 3, 2, term, 99);
    assert_eq!(&buf[s as usize..e as usize], &posting[..]);
    let (s, e) = KeyBuilder::fulltext_doc_into(&mut buf, 7, 3, 2, 99);
    assert_eq!(&buf[s as usize..e as usize], &doc[..]);
}

#[test]
fn field_index_key_structure() {
    let key = KeyBuilder::field_index(1, 0xdead_beef, &[0; 8], 42);
    assert_eq!(key[0], b'i');
    assert_eq!(key[1], b':');
}

#[test]
fn field_index_prefix_is_prefix_of_full_key() {
    let prefix = KeyBuilder::field_index_prefix(1, 0xdead);
    let full = KeyBuilder::field_index(1, 0xdead, &[1, 2, 3, 4, 5, 6, 7, 8], 99);
    assert!(full.starts_with(&prefix));
}

#[test]
fn field_index_value_prefix_is_prefix_of_full_key() {
    let value: [u8; 8] = [9, 8, 7, 6, 5, 4, 3, 2];
    let prefix = KeyBuilder::field_index_value_prefix(7, 0xbeef, &value);
    let full = KeyBuilder::field_index(7, 0xbeef, &value, 1234);
    assert!(full.starts_with(&prefix));
}

#[test]
fn field_index_var_prefix_is_prefix_of_full_key() {
    let value = b"hello\x00\x00";
    let prefix = KeyBuilder::field_index_var_value_prefix(1, 0xdead, value);
    let full = KeyBuilder::field_index_var(1, 0xdead, value, 99);
    assert!(full.starts_with(&prefix));
    // Object id occupies the last 8 bytes — no separator before it.
    let id_bytes: [u8; 8] = full[full.len() - 8..].try_into().unwrap();
    assert_eq!(u64::from_be_bytes(id_bytes), 99);
}

#[test]
fn field_index_var_keys_sort_by_value() {
    // Encoded "abc" < encoded "abd" by byte-wise comparison.
    let lo = KeyBuilder::field_index_var(1, 0xfeed, b"abc\x00\x00", 100);
    let hi = KeyBuilder::field_index_var(1, 0xfeed, b"abd\x00\x00", 5);
    assert!(lo < hi);
}

#[test]
fn field_index_var_value_prefix_disambiguates_via_terminator() {
    // "abc\x00\x00" prefix must NOT match "abcd\x00\x00" — the embedded
    // terminator is the disambiguator (without it, "abc" would prefix
    // every value beginning with "abc").
    let prefix = KeyBuilder::field_index_var_value_prefix(1, 0xfeed, b"abc\x00\x00");
    let other = KeyBuilder::field_index_var(1, 0xfeed, b"abcd\x00\x00", 99);
    assert!(!other.starts_with(&prefix));
}

#[test]
fn field_index_keys_sort_by_value_then_id() {
    // Same type+field, two different encoded values: the lower value's
    // key must sort before the higher value's, regardless of id.
    let lo = KeyBuilder::field_index(1, 0xfeed, &10u64.to_be_bytes(), 100);
    let hi = KeyBuilder::field_index(1, 0xfeed, &20u64.to_be_bytes(), 5);
    assert!(lo < hi);

    // Same encoded value, two different ids: ascending by id.
    let id1 = KeyBuilder::field_index(1, 0xfeed, &10u64.to_be_bytes(), 1);
    let id2 = KeyBuilder::field_index(1, 0xfeed, &10u64.to_be_bytes(), 2);
    assert!(id1 < id2);
}

#[test]
fn catalog_header_keys_have_expected_bytes() {
    assert_eq!(&KeyBuilder::catalog_format()[..], b"c:F:");
    assert_eq!(&KeyBuilder::catalog_initialized()[..], b"c:I:");
    assert_eq!(&KeyBuilder::catalog_metadata()[..], b"c:M:");
    assert_eq!(&KeyBuilder::catalog_digest()[..], b"c:D:");
    assert_eq!(&KeyBuilder::catalog_next_type()[..], b"c:N:T");
    assert_eq!(&KeyBuilder::catalog_next_field()[..], b"c:N:E");
    assert_eq!(&KeyBuilder::catalog_next_rel()[..], b"c:N:R");
}

#[test]
fn catalog_type_field_rel_keys_have_expected_bytes() {
    let t = KeyBuilder::catalog_type("User");
    assert_eq!(&t[..], b"c:T:User");

    let f = KeyBuilder::catalog_field("User", "name");
    assert_eq!(&f[..4], b"c:E:");
    assert_eq!(&f[4..8], b"User");
    assert_eq!(f[8], 0u8);
    assert_eq!(&f[9..], b"name");

    let r = KeyBuilder::catalog_rel("User", "friends");
    assert_eq!(&r[..4], b"c:R:");
    assert_eq!(&r[4..8], b"User");
    assert_eq!(r[8], 0u8);
    assert_eq!(&r[9..], b"friends");
}

#[test]
fn migration_plan_and_counter_keys_have_expected_bytes() {
    // Counter `c:N:M` is distinct from the `c:M:` metadata header and
    // from the other `c:N:*` counters.
    assert_eq!(&KeyBuilder::catalog_next_migration()[..], b"c:N:M");
    assert_ne!(
        &KeyBuilder::catalog_next_migration()[..],
        &KeyBuilder::catalog_metadata()[..]
    );

    // Plan record `c:P:<u64 BE>`; prefix `c:P:` is a true prefix.
    let p = KeyBuilder::catalog_migration_plan(0x0102_0304_0506_0708);
    assert_eq!(&p[..4], b"c:P:");
    assert_eq!(&p[4..], &0x0102_0304_0506_0708u64.to_be_bytes());
    let prefix_p = KeyBuilder::catalog_migration_plan_prefix();
    assert_eq!(&prefix_p[..], b"c:P:");
    assert!(p.starts_with(&prefix_p));
    assert!(prefix_p.starts_with(&KeyBuilder::catalog_prefix_all()));
    // BE plan-id ordering = numeric ordering (scan returns ascending ids).
    assert!(KeyBuilder::catalog_migration_plan(1) < KeyBuilder::catalog_migration_plan(2));
}

#[test]
fn catalog_prefixes_match_their_entries() {
    let prefix_t = KeyBuilder::catalog_prefix_type();
    let prefix_f = KeyBuilder::catalog_prefix_field();
    let prefix_r = KeyBuilder::catalog_prefix_rel();
    let prefix_all = KeyBuilder::catalog_prefix_all();

    assert!(KeyBuilder::catalog_type("User").starts_with(&prefix_t));
    assert!(KeyBuilder::catalog_field("User", "name").starts_with(&prefix_f));
    assert!(KeyBuilder::catalog_rel("User", "friends").starts_with(&prefix_r));

    assert!(prefix_t.starts_with(&prefix_all));
    assert!(prefix_f.starts_with(&prefix_all));
    assert!(prefix_r.starts_with(&prefix_all));
    assert!(KeyBuilder::catalog_format().starts_with(&prefix_all));
}

#[test]
fn catalog_field_and_rel_disambiguate_via_nul() {
    // The `\x00` separator means `c:E:Use\x00rname` and `c:E:User\x00name`
    // are distinct keys even though both could exist if we used `.` as
    // the separator (since `.` is allowed in user identifier territory).
    let a = KeyBuilder::catalog_field("Use", "rname");
    let b = KeyBuilder::catalog_field("User", "name");
    assert_ne!(a, b);
}

#[test]
fn ordered_index_keys_layout() {
    let prefix = KeyBuilder::ordered_index_prefix(7, 9);
    assert_eq!(prefix.len(), ORDERED_INDEX_PREFIX_LEN);
    assert_eq!(&prefix[..2], b"x:");
    let key = KeyBuilder::ordered_index(7, 9, b"body");
    assert!(key.starts_with(&prefix));
    assert_eq!(&key[prefix.len()..], b"body");
    // Distinct indexes of one type never share a prefix.
    assert!(!KeyBuilder::ordered_index(7, 10, b"").starts_with(&prefix));
    let state = KeyBuilder::ordered_index_state(7, 9);
    assert!(state.starts_with(&KeyBuilder::ordered_index_state_prefix()));
    assert_eq!(KeyBuilder::ordered_index_state_ids(&state), Some((7, 9)));
    assert_eq!(KeyBuilder::ordered_index_state_ids(&prefix), None);
}
