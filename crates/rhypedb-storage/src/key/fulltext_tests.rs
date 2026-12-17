use super::*;

const BOUNDARIES: &[u64] = &[
    0,
    1,
    0xF7,
    0xF8,
    0xFF,
    0x100,
    0xFFFF,
    0x1_0000,
    0xFF_FFFF,
    0x100_0000,
    u32::MAX as u64,
    u32::MAX as u64 + 1,
    u64::MAX - 1,
    u64::MAX,
];

fn ord(v: u64) -> Vec<u8> {
    let mut b = Vec::new();
    put_ord_u64(&mut b, v);
    b
}

#[test]
fn ord_u64_round_trips_preserves_order_and_is_prefix_free() {
    for &v in BOUNDARIES {
        let enc = ord(v);
        assert_eq!(get_ord_u64(&enc), Some((v, enc.len())), "{v:#x}");
        // Trailing bytes are not consumed.
        let mut longer = enc.clone();
        longer.extend_from_slice(b"tail");
        assert_eq!(get_ord_u64(&longer), Some((v, enc.len())));
        // Truncation is detected.
        assert_eq!(get_ord_u64(&enc[..enc.len() - 1]), None);
    }
    for pair in BOUNDARIES.windows(2) {
        let (a, b) = (ord(pair[0]), ord(pair[1]));
        assert!(a < b, "{:#x} must encode below {:#x}", pair[0], pair[1]);
        assert!(!b.starts_with(&a) && !a.starts_with(&b));
    }
    // Sizes: one byte below 248, then a length byte + significant bytes.
    assert_eq!(ord(0xF7).len(), 1);
    assert_eq!(ord(0xF8).len(), 2);
    assert_eq!(ord(0xFFFF).len(), 3);
    assert_eq!(ord(1_000_000).len(), 4);
    assert_eq!(ord(u64::MAX).len(), 9);
}

#[test]
fn ord_u64_rejects_non_canonical_encodings() {
    // 5 written long-form, and a two-byte body with a leading zero.
    assert_eq!(get_ord_u64(&[0xF8, 0x05]), None);
    assert_eq!(get_ord_u64(&[0xF9, 0x00, 0xFF]), None);
    assert_eq!(get_ord_u64(&[]), None);
    assert_eq!(get_ord_u64(&[0xFF, 1, 2, 3]), None);
}

#[test]
fn both_layouts_build_and_parse_the_same_index() {
    let term = b"invoice\x00\x00"; // engine-encoded term carries its terminator
    let longer = b"invoices\x00\x00";
    let escaped = b"a\x00\x01b\x00\x00";
    for layout in FulltextLayout::ALL {
        for (type_id, field_id, generation, object_id) in [
            (7, 3, 2, 99),
            (300, 70_000, 0xF8, 1 << 40),
            (0, 0, 0, 0),
            (u64::MAX, u64::MAX, u32::MAX, u64::MAX),
        ] {
            let keys = FulltextKeys::new(layout, type_id, field_id, generation);
            assert_eq!(keys.layout(), layout);
            let posting = keys.posting(term, object_id);
            assert!(posting.starts_with(keys.postings_prefix()));
            assert_eq!(
                keys.posting_object_id(&posting),
                Some(object_id),
                "{layout:?}"
            );
            assert_eq!(keys.posting_term(&posting), Some(&term[..]));
            assert_eq!(layout.generation(&posting), Some(generation));

            let exact = keys.term_prefix(term);
            assert!(posting.starts_with(&exact));
            // A longer term sharing the bytes does NOT match the exact-term prefix…
            let long = keys.posting(longer, object_id);
            assert!(!long.starts_with(&exact));
            assert_eq!(keys.posting_term(&long), Some(&longer[..]));
            // …but the unterminated prefix covers both, and not a shorter term.
            let range = keys.term_prefix(b"inv");
            assert!(posting.starts_with(&range) && long.starts_with(&range));
            assert!(!keys.posting(b"in\x00\x00", 1).starts_with(&range));
            assert_eq!(keys.posting_term(&range), None);
            // An escaped NUL inside the term is not its terminator.
            let esc = keys.posting(escaped, 5);
            assert_eq!(keys.posting_term(&esc), Some(&escaped[..]));
            assert_eq!(keys.posting_object_id(&esc), Some(5));

            let doc = keys.doc(object_id);
            assert!(doc.starts_with(keys.docs_prefix()));
            assert_eq!(keys.doc_object_id(&doc), Some(object_id));
            assert_eq!(layout.generation(&doc), Some(generation));
            assert_eq!(keys.posting_term(&doc), None);
            assert_eq!(keys.posting_object_id(&doc), None);
            assert_eq!(keys.doc_object_id(&posting), None);

            let [all_postings, all_docs] = layout.all_generations_prefixes(type_id, field_id);
            assert!(posting.starts_with(&all_postings) && doc.starts_with(&all_docs));
            let [gen_postings, gen_docs] =
                layout.generation_prefixes(type_id, field_id, generation);
            assert_eq!(
                (&gen_postings, &gen_docs),
                (keys.postings_prefix(), keys.docs_prefix())
            );

            // Arena builders produce byte-identical keys.
            let mut buf = b"junk".to_vec();
            let (s, e) = keys.posting_into(&mut buf, term, object_id);
            assert_eq!(&buf[s as usize..e as usize], &posting[..]);
            let (s, e) = keys.doc_into(&mut buf, object_id);
            assert_eq!(&buf[s as usize..e as usize], &doc[..]);
        }
        // A different generation, field or type is a different namespace.
        let keys = FulltextKeys::new(layout, 7, 3, 2);
        for other in [
            FulltextKeys::new(layout, 7, 3, 3),
            FulltextKeys::new(layout, 7, 4, 2),
            FulltextKeys::new(layout, 8, 3, 2),
        ] {
            assert!(!other.posting(term, 1).starts_with(keys.postings_prefix()));
            assert!(!other.doc(1).starts_with(keys.docs_prefix()));
            assert_eq!(keys.posting_object_id(&other.posting(term, 1)), None);
        }
        assert!(
            !FulltextKeys::new(layout, 7, 4, 0)
                .posting(term, 1)
                .starts_with(&layout.all_generations_prefixes(7, 3)[0])
        );
        assert_eq!(layout.generation(b"short"), None);
    }
}

#[test]
fn the_layouts_never_share_a_key_or_a_prefix() {
    let fixed = FulltextKeys::new(FulltextLayout::Fixed, 7, 3, 2);
    let compact = FulltextKeys::new(FulltextLayout::Compact, 7, 3, 2);
    let (fp, cp) = (
        fixed.posting(b"t\x00\x00", 9),
        compact.posting(b"t\x00\x00", 9),
    );
    let (fd, cd) = (fixed.doc(9), compact.doc(9));
    for (key, family) in [(&fp, b'f'), (&fd, b'l'), (&cp, b'w'), (&cd, b'd')] {
        assert_eq!(&key[..2], &[family, b':']);
    }
    for prefix in FulltextLayout::Fixed.all_generations_prefixes(7, 3) {
        assert!(!cp.starts_with(&prefix) && !cd.starts_with(&prefix));
    }
    for prefix in FulltextLayout::Compact.all_generations_prefixes(7, 3) {
        assert!(!fp.starts_with(&prefix) && !fd.starts_with(&prefix));
    }
    assert_eq!(FulltextLayout::Compact.generation(&fp), None);
    assert_eq!(FulltextLayout::Fixed.generation(&cp), None);
    assert_eq!(compact.posting_object_id(&fp), None);
}

#[test]
fn compact_keys_sort_like_fixed_keys_and_are_about_half_the_size() {
    // Postings of one generation sort by term, then object id, in both
    // layouts; the compact generation prefix sorts after every lower one.
    let terms: [&[u8]; 4] = [
        b"a\x00\x00",
        b"a\x00\x01\x00\x00",
        b"ab\x00\x00",
        b"b\x00\x00",
    ];
    let ids = [0u64, 1, 0xF7, 0xF8, 300, 1 << 20, u64::MAX];
    for layout in FulltextLayout::ALL {
        let keys = FulltextKeys::new(layout, 7, 3, 2);
        let mut expected = Vec::new();
        for t in terms {
            for &id in &ids {
                expected.push(keys.posting(t, id));
            }
        }
        let mut sorted = expected.clone();
        sorted.sort();
        assert_eq!(sorted, expected, "{layout:?}");
        let docs: Vec<_> = ids.iter().map(|&id| keys.doc(id)).collect();
        assert!(docs.windows(2).all(|w| w[0] < w[1]));
    }
    for layout in FulltextLayout::ALL {
        for g in [0u32, 1, 0xF7, 0xF8, 70_000] {
            let lower = FulltextKeys::new(layout, 7, 3, g);
            let [next_postings, next_docs] = layout.generation_prefixes(7, 3, g + 1);
            assert!(next_postings > lower.posting(b"\xff\xff\x00\x00", u64::MAX));
            assert!(next_docs > lower.doc(u64::MAX));
        }
    }

    // The issue's store: small catalog ids, a 9-byte escaped term, object
    // ids around a million.
    let term = b"mailbox\x00\x00";
    let fixed = FulltextKeys::new(FulltextLayout::Fixed, 12, 40, 1).posting(term, 1_000_000);
    let compact = FulltextKeys::new(FulltextLayout::Compact, 12, 40, 1).posting(term, 1_000_000);
    assert_eq!(fixed.len(), 25 + term.len() + 8);
    assert_eq!(compact.len(), 5 + term.len() + 4);
    assert_eq!(fixed.len() - compact.len(), 24);
}

/// The fixed layout is byte for byte the `f:`/`l:` format every rhypedb
/// before GH #98 wrote, so a store it built is read and swept as it is.
#[test]
fn the_fixed_layout_is_the_pre_98_format() {
    let (t, f, g, obj) = (
        0x0102_0304_0506_0708u64,
        0x1112_1314_1516_1718u64,
        0x2122_2324u32,
        0x3132_3334_3536_3738u64,
    );
    let head = |tag: u8| {
        let mut v = vec![tag, b':'];
        v.extend_from_slice(&t.to_be_bytes());
        v.push(b':');
        v.extend_from_slice(&f.to_be_bytes());
        v.push(b':');
        v
    };
    let with_gen = |tag: u8| {
        let mut v = head(tag);
        v.extend_from_slice(&g.to_be_bytes());
        v.push(b':');
        v
    };
    let term = b"inv\0\x01oice\0\0";
    let keys = FulltextKeys::new(FulltextLayout::Fixed, t, f, g);
    let mut posting = with_gen(b'f');
    posting.extend_from_slice(term);
    posting.extend_from_slice(&obj.to_be_bytes());
    assert_eq!(&keys.posting(term, obj)[..], &posting[..]);
    let mut doc = with_gen(b'l');
    doc.extend_from_slice(&obj.to_be_bytes());
    assert_eq!(&keys.doc(obj)[..], &doc[..]);
    assert_eq!(&keys.postings_prefix()[..], &with_gen(b'f')[..]);
    assert_eq!(&keys.docs_prefix()[..], &with_gen(b'l')[..]);
    let [all_postings, all_docs] = FulltextLayout::Fixed.all_generations_prefixes(t, f);
    assert_eq!(
        (&all_postings[..], &all_docs[..]),
        (&head(b'f')[..], &head(b'l')[..])
    );
    assert_eq!(FulltextLayout::Fixed.generation(&posting), Some(g));
    assert_eq!(keys.posting_object_id(&posting), Some(obj));
    assert_eq!(keys.doc_object_id(&doc), Some(obj));
}
