//! A file's object-id summary (see [`crate::idsum`]): decoded when the writer
//! recorded one that still holds, otherwise collected by a walk.

use crate::Result;
use crate::idsum::{OBJECT_KEY_LEN, ObjectIdSummary, object_key_ids};
use crate::key::{KeyPrefix, SEPARATOR};
use crate::range_delete::{ReadAt, ReadCover, prefix_end};
use crate::sst::format::INTERNAL_KEY_SUFFIX;

use super::SstReader;

const OBJECTS: [u8; 2] = [KeyPrefix::Object as u8, SEPARATOR];

impl SstReader {
    /// The object ids this file holds, by the kind of their newest entry:
    /// decoded from the meta block when the writer recorded them, otherwise
    /// (files written before the summary existed) collected by walking just
    /// this file's object keyspace — the cost every open used to pay for every
    /// file.
    pub fn object_id_summary(&self) -> Result<ObjectIdSummary> {
        if let Some(r) = &self.object_ids_range {
            return ObjectIdSummary::decode(&self.data[r.clone()]);
        }
        self.walk_object_ids(u64::MAX.into())
    }

    /// [`object_id_summary`](Self::object_id_summary) as a read at `version`
    /// under `cover` sees it: ids whose newest entry a range tombstone hides
    /// count as deleted. The recorded summary knows nothing of other files'
    /// tombstones, so a file one of them may affect is walked.
    ///
    /// Also the highest object id the file mentions at all. The walk seeks past
    /// hidden runs, so its summary may leave that one out.
    pub(crate) fn object_id_summary_under(
        &self,
        version: u64,
        cover: Option<&ReadCover>,
    ) -> Result<(ObjectIdSummary, Option<u64>)> {
        // No last key: the file has no entries, and nothing to walk. No first
        // key: its first block is damaged. The walk then reports it if the
        // object keys start there, and is right without it if they don't.
        if let (Some(cover), Some(last)) = (cover, &self.last_key) {
            let end = prefix_end(&OBJECTS).expect("not all FF");
            // The bounds are internal keys (GH #143), where a key can follow
            // its own extensions. So the smallest user key may be a prefix of
            // the first entry's (an object key is `OBJECT_KEY_LEN` long). Every
            // user key is at most the last internal key; `last ‖ 00`, just above
            // it, bounds them whether the check takes its end as inclusive or
            // not.
            let first = match &self.first_key {
                Some(first) => {
                    let user_key = &first[..first.len().saturating_sub(INTERNAL_KEY_SUFFIX)];
                    &user_key[..user_key.len().min(OBJECT_KEY_LEN)]
                }
                None => &OBJECTS[..],
            };
            let last = [last.as_ref(), &[0x00]].concat();
            let (from, to) = (first.max(&OBJECTS), last.as_slice().min(&end));
            if from <= to && cover.reaches(from, to, self.min_entry_version()) {
                let highest = self.object_id_summary()?.highest_id();
                return Ok((self.walk_object_ids(ReadAt::new(version, Some(cover)))?, highest));
            }
        }
        let summary = self.object_id_summary()?;
        let highest = summary.highest_id();
        Ok((summary, highest))
    }

    fn walk_object_ids(&self, at: ReadAt<'_>) -> Result<ObjectIdSummary> {
        let mut summary = ObjectIdSummary::default();
        let mut start = OBJECTS.to_vec();
        loop {
            let rows = self.scan_from_max(&OBJECTS, &start, at, 4096)?;
            let more = rows.len() == 4096;
            for (key, value) in &rows {
                if let Some((type_id, object_id)) = object_key_ids(key) {
                    summary.record(type_id, object_id, value.is_some());
                }
            }
            match rows.last() {
                Some((last, _)) if more => {
                    // Smallest key after `last`.
                    start = last.to_vec();
                    start.push(0);
                }
                _ => break,
            }
        }
        // The walk touched the pages around every object key (about half of a
        // text-heavy file). It runs once, at open; hand them back rather than
        // keep them mapped until something else happens to read them.
        self.release_pages(0, self.data_end);
        Ok(summary)
    }

    /// Whether the writer recorded an object-id summary in this file.
    pub fn has_object_id_summary(&self) -> bool {
        self.object_ids_range.is_some()
    }
}
