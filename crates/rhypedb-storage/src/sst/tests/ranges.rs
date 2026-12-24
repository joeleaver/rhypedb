//! The range-tombstone section: what is damaged in it is an error, never "no
//! range deletes here".

use super::*;
use crate::range_delete::RangeTombstone;
use crate::sst::SstRanges;

#[test]
fn damaged_range_tombstones_are_refused_at_open() {
    for compression in [SstCompression::None, SstCompression::Lz4] {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("1.sst");
        let tombstone = |from: &'static str, to: &'static str, version| RangeTombstone {
            from: Bytes::from(from),
            to: Bytes::from(to),
            version,
        };
        let tombstones = vec![tombstone("b", "f", 5), tombstone("range-from", "range-to", 6)];
        let mut writer = SstWriter::new_with_key_bound(&path, None, compression, 1)
            .unwrap()
            .with_ranges(Some(SstRanges { tombstones, version_floor: 0 }));
        let key = crate::key::InternalKey::new(b"c", 4).into_bytes();
        writer.add(&key, &Some(Bytes::from("v"))).unwrap();
        writer.finish().unwrap();
        assert_eq!(SstReader::open(&path).unwrap().tombstones().unwrap().tombstones().len(), 2);

        let good = std::fs::read(&path).unwrap();
        let refused = |damage: &dyn Fn(&mut Vec<u8>), what: &str| {
            let mut bytes = good.clone();
            damage(&mut bytes);
            std::fs::write(&path, bytes).unwrap();
            let opened = SstReader::open(&path);
            assert!(matches!(opened, Err(Error::SstCorrupted(_))), "{compression:?} {what}");
        };
        // The section: tag, length, checksum, highest entry version, count, and
        // the tombstones, of which the last ends with its `to`.
        let end = good.windows(8).rposition(|w| w == b"range-to").unwrap() + 8;
        let body = 4 + 8 + 4 + (16 + 2) + (16 + 18);
        let start = end - body - 5;
        assert_eq!(good[start..start + 5], [2, 0, 0, 0, body as u8]);
        for at in start..end {
            for bit in 0..8 {
                refused(&|bytes| bytes[at] ^= 1 << bit, &format!("byte {} bit {bit}", at - start));
            }
        }
        // A version that has no such section.
        refused(&|bytes| bytes[7] -= 2, "an older version");
    }
}
