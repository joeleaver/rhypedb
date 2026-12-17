//! Debug-build checks that a range scan's keyspace is prefix-free (see
//! [`super`]). Release builds run none of this.
//!
//! What they promise: a scan read to its end that would return other rows than
//! a sorted map of the same keys panics instead. They never panic over a
//! prefix-free keyspace, whatever the bounds. A pair of keys that breaks the
//! rule without changing the scan's rows may go unnoticed. Both are about the
//! keys as read back: a damaged file can turn one key into another that breaks
//! the rule, which nothing here can tell from a key stored that way.
//!
//! # Why four checks are enough
//!
//! A source's walk covers one unbroken stretch of its entries, so it can go
//! wrong in four ways only:
//!
//! - **Entries behind the stretch** (in internal order), at the upper bound
//!   `u`. An entry of a key above `u` lies at or after the raw position `u`, so
//!   a walk that ends (or, in reverse, starts) there has covered everything
//!   before `u`. What lies after it and is in the range belongs to a PREFIX of
//!   `u`, or to `u` itself. Those can be looked up one by one:
//!   [`assert_none_behind`].
//! - **Entries in front of the stretch**, at the lower bound `l`. Every entry of
//!   a key in the range is at or after the raw position `l`. A forward walk
//!   starts there. One in reverse ends at the first key below the range, which
//!   may lie after `l`: [`assert_none_in_front`] reads on to `l`.
//! - **Entries within the stretch from outside the range.** Forward, the walk
//!   skips or stops at each such key. In reverse it stops at one below the
//!   range, but takes it that none is above. One can be, if the walk started
//!   behind `u`, at a key that is a prefix of `u`: [`assert_not_above`].
//! - **Entries within the stretch in another order than their user keys**, or a
//!   key's versions with another key between them. Two entries are in the wrong
//!   order only if the key of one is a prefix of the other's. The source then
//!   yields the second key right after the first, or the same key twice, and
//!   as it is out of turn the merge passes it on at once:
//!   [`assert_prefix_free_step`] sees the two side by side.
//!
//! A walk that skips a deleted range covers several stretches, each within a
//! range of its own: the scan's, cut off at the far end of what it skipped. What
//! can go wrong at a skip is the same as at the scan's ends, at the last key
//! read before it, and is checked there in the same way.
//!
//! The two that read take a cursor of their own, so that the scan's is not moved.
//! They pass quietly over a block that can't be read: an error there must not
//! show in debug builds only.

use std::ops::Bound;

use crate::key::InternalKey;

use super::{InternalCursor, KeyRange, ScanDirection, split_internal, uncounted};

/// The walk takes `end`, an entry's position at or after the upper bound, for
/// the end of the range in this source. Panic if a key in the range has an
/// entry the snapshot sees behind it.
///
/// Such a key is never there in a prefix-free keyspace. It is a prefix of the
/// bound, and so is the key at `end` if that one is in the range; if it is above
/// the range, only a key that it extends can sort behind it.
pub(super) fn assert_none_behind(
    mut entries: impl InternalCursor,
    snapshot: u64,
    end: &[u8],
    range: &KeyRange,
) {
    let (Bound::Included(upper) | Bound::Excluded(upper)) = &range.upper else {
        return;
    };
    uncounted(|| {
        for key in (0..=upper.len()).map(|len| &upper[..len]) {
            if range.is_below(key) || range.is_above(key) {
                continue;
            }
            let newest = InternalKey::new(key, snapshot).into_bytes();
            let oldest = InternalKey::new(key, 0).into_bytes();
            let from = if newest.as_ref() > end {
                Bound::Included(newest.as_ref())
            } else {
                Bound::Excluded(end)
            };
            // Look at every entry up to the oldest version, not just the first:
            // keys that extend this one with `FF` bytes can lie in between.
            let mut next = entries.seek(from, ScanDirection::Forward);
            while let Ok(Some((entry, _))) = next
                && entry <= oldest
            {
                let Ok((found, _)) = split_internal(&entry) else { return };
                assert!(
                    found != key,
                    "range scan over a keyspace that is not prefix-free: {key:?} is in the \
                     range, but sorts behind the entry {end:?} of another key, where the range \
                     should end",
                );
                next = entries.step();
            }
        }
    })
}

/// A walk in reverse ends at an entry of `below`, a key below the range.
/// `entries` is at that entry. Panic if there is an entry of another key between
/// it and the lower bound.
///
/// There is none in a prefix-free keyspace: if `below` has an entry after the
/// bound it is a prefix of the bound, so everything in between starts with it
/// too, and belongs to `below`, to an extension of it, or to a prefix of it.
pub(super) fn assert_none_in_front(
    mut entries: impl InternalCursor,
    below: &[u8],
    range: &KeyRange,
) {
    let (Bound::Included(lower) | Bound::Excluded(lower)) = &range.lower else {
        return;
    };
    uncounted(|| {
        while let Ok(Some((entry, _))) = entries.step()
            && entry >= lower
        {
            let Ok((found, _)) = split_internal(&entry) else { return };
            assert!(
                found == below,
                "range scan over a keyspace that is not prefix-free: one of the stored keys \
                 {below:?} and {found:?} is a prefix of the other",
            );
        }
    })
}

/// Panic if `key`, met by a walk in reverse, is above the range.
///
/// The walk starts before the upper bound, or at the last entry of a key that is
/// a prefix of the bound. All that lies between the bound and that entry starts
/// with the same prefix, so a key above the range found there extends it.
pub(super) fn assert_not_above(key: &[u8], range: &KeyRange) {
    assert!(
        !range.is_above(key),
        "range scan over a keyspace that is not prefix-free: {key:?} is above the range, but \
         sorts before an entry of a key that is a prefix of it",
    );
}

/// Panic if one of two consecutive keys of the merged scan, tombstones
/// included, is a prefix of the other, or if they are the same key.
pub(crate) fn assert_prefix_free_step(prev: Option<&[u8]>, next: &[u8]) {
    if let Some(prev) = prev {
        assert!(
            !prev.starts_with(next) && !next.starts_with(prev),
            "range scan over a keyspace that is not prefix-free: of the consecutive keys \
             {prev:?} and {next:?} one is a prefix of the other, or a key came twice",
        );
    }
}
