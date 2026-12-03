//! Full-text index build markers and progress.
//!
//! Every `@fulltext` field owns one persisted **build marker**
//! (`c:X:<type_id><field_id>`, see `KeyBuilder::catalog_fulltext_marker`)
//! recording the field's live index identity and build state:
//!
//! ```text
//! [format u8 = 1][state u8][generation u32 BE][cursor u64 BE]
//! [positions u8][stale_generations u8][identity_len u16 BE][identity utf-8]
//! ```
//!
//! `identity` is the analyzer definition (`english/3`), followed by
//! [`LAYOUT_TAG`] and the key layout's name when the keys are not in the
//! original [`FulltextLayout::Fixed`] layout: `english/3;keys=compact`. A
//! fixed-layout marker is therefore byte for byte what every rhypedb before
//! GH #98 wrote, and the layout is carried where an older release reads it.
//!
//! Why not a new format byte: an older release rejects a marker it cannot
//! decode, deletes it as malformed and starts over at generation 0 with no
//! sweep — keeping its own old rows, which miss every write made since, and
//! serving them. Through the identity string instead, an older release
//! decodes the marker, sees an analyzer it does not have, and takes its
//! analyzer-change path: a new generation, a full rebuild in its own layout,
//! and a sweep of its other generations. A downgrade part-way through the
//! migration is then correct, and the compact rows it leaves are swept when
//! this build reopens the store (see `next_generation` in the open plan).
//!
//! The same holds forward: a tag this build does not know reads as part of
//! an analyzer definition it does not know, so the index is rebuilt.
//!
//! * `generation` namespaces the field's posting and document keys. It is
//!   bumped when the analyzer, the `positions` setting or the key `layout`
//!   changes, so the live writers and the rebuild write fresh keys while the
//!   previous generation's rows are dropped in the background — no reader
//!   ever sees a mix of two token streams.
//! * `layout` (decoded from `identity`) — the [`FulltextLayout`] of the
//!   current generation's keys. A store whose marker records an older layout
//!   is rebuilt into [`FulltextLayout::CURRENT`] at open, through the same
//!   generation bump as an analyzer change (see `plan_fulltext_open`).
//! * `state` — `Building` (the backfill has not covered every object yet;
//!   `.matches` refuses with progress), `Built`, or `Dropping` (the directive
//!   was removed / the field or type dropped; every row of every generation
//!   is being deleted, then the marker itself).
//! * `cursor` — the object id the backfill resumes after (the write paths
//!   keep indexing new writes regardless, and the backfill skips any object
//!   that already has an `l:` row, so resuming is idempotent).
//! * `stale_generations` — set on a generation bump until the background
//!   sweep has deleted every row of the older generations.
//!
//! The marker is the ONLY durable build state; in-memory progress
//! ([`BuildProgress`]) is rebuilt from it at open.

use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};

use bytes::Bytes;
use rhypedb_storage::key::FulltextLayout;

/// Build state of one field's index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum BuildState {
    Building = 0,
    Built = 1,
    Dropping = 2,
}

impl BuildState {
    pub fn from_byte(b: u8) -> Option<Self> {
        match b {
            0 => Some(Self::Building),
            1 => Some(Self::Built),
            2 => Some(Self::Dropping),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Building => "building",
            Self::Built => "built",
            Self::Dropping => "dropping",
        }
    }
}

/// Marker format. Unchanged by GH #98 on purpose (see the module docs).
const MARKER_FORMAT: u8 = 1;
/// Fixed part of a marker, up to and including `identity_len`.
const MARKER_HEADER: usize = 18;

/// Separates the analyzer definition from the key layout's name in a
/// marker's stored identity. Analyzer definitions never contain it.
pub const LAYOUT_TAG: &str = ";keys=";

/// The name a layout is stored under after [`LAYOUT_TAG`]; `None` for
/// [`FulltextLayout::Fixed`], which is stored untagged.
fn layout_name(layout: FulltextLayout) -> Option<&'static str> {
    match layout {
        FulltextLayout::Fixed => None,
        FulltextLayout::Compact => Some("compact"),
    }
}

/// The persisted build marker of one `@fulltext` field.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BuildMarker {
    pub state: BuildState,
    pub generation: u32,
    pub cursor: u64,
    pub positions: bool,
    pub stale_generations: bool,
    /// Key layout of the current generation's rows.
    pub layout: FulltextLayout,
    /// The analyzer definition, without the layout tag.
    pub analyzer: String,
}

impl BuildMarker {
    pub fn encode(&self) -> Bytes {
        let identity = match layout_name(self.layout) {
            Some(name) => {
                debug_assert!(!self.analyzer.contains(LAYOUT_TAG));
                format!("{}{LAYOUT_TAG}{name}", self.analyzer)
            }
            None => self.analyzer.clone(),
        };
        let mut out = Vec::with_capacity(MARKER_HEADER + identity.len());
        out.push(MARKER_FORMAT);
        out.push(self.state as u8);
        out.extend_from_slice(&self.generation.to_be_bytes());
        out.extend_from_slice(&self.cursor.to_be_bytes());
        out.push(self.positions as u8);
        out.push(self.stale_generations as u8);
        out.extend_from_slice(&(identity.len() as u16).to_be_bytes());
        out.extend_from_slice(identity.as_bytes());
        Bytes::from(out)
    }

    /// Decode a marker value. `None` = malformed (treated by the caller as
    /// "absent": a fresh build, which is always safe — the rows are
    /// re-derivable and the backfill skips already-indexed objects).
    pub fn decode(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < MARKER_HEADER || bytes[0] != MARKER_FORMAT {
            return None;
        }
        let state = BuildState::from_byte(bytes[1])?;
        let generation = u32::from_be_bytes(bytes[2..6].try_into().ok()?);
        let cursor = u64::from_be_bytes(bytes[6..14].try_into().ok()?);
        let positions = match bytes[14] {
            0 => false,
            1 => true,
            _ => return None,
        };
        let stale_generations = match bytes[15] {
            0 => false,
            1 => true,
            _ => return None,
        };
        let len = u16::from_be_bytes(bytes[16..18].try_into().ok()?) as usize;
        if bytes.len() != MARKER_HEADER + len {
            return None;
        }
        let identity = std::str::from_utf8(&bytes[MARKER_HEADER..]).ok()?;
        // A tag naming a layout this build knows is split off; anything else
        // stays in the definition, which then matches no analyzer here.
        let (analyzer, layout) = identity
            .rsplit_once(LAYOUT_TAG)
            .and_then(|(analyzer, name)| {
                FulltextLayout::ALL
                    .into_iter()
                    .find(|&l| layout_name(l) == Some(name))
                    .map(|l| (analyzer, l))
            })
            .unwrap_or((identity, FulltextLayout::Fixed));
        Some(Self {
            state,
            generation,
            cursor,
            positions,
            stale_generations,
            layout,
            analyzer: analyzer.to_string(),
        })
    }

    /// Whether this marker describes the index the schema's directive asks
    /// for: the same analyzer DEFINITION (`Analyzer::definition`, which
    /// changes when an analyzer's behaviour does), the same positions
    /// setting, and keys in `layout` (the layout this build writes,
    /// [`FulltextLayout::CURRENT`]).
    pub fn matches_config(&self, analyzer: &str, positions: bool, layout: FulltextLayout) -> bool {
        self.analyzer == analyzer && self.positions == positions && self.layout == layout
    }
}

/// Live, in-memory view of one field's build, mirrored from the marker and
/// advanced by the builder thread. Read by `fulltext_search` (the gate) and
/// `GET /status` (progress).
#[derive(Debug)]
pub struct BuildProgress {
    state: AtomicU8,
    /// Objects the backfill has visited so far (indexed or already indexed).
    visited: AtomicU64,
    /// Objects of the type when the backfill started (0 until it starts).
    total: AtomicU64,
}

impl BuildProgress {
    pub fn new(state: BuildState) -> Self {
        Self {
            state: AtomicU8::new(state as u8),
            visited: AtomicU64::new(0),
            total: AtomicU64::new(0),
        }
    }

    pub fn state(&self) -> BuildState {
        BuildState::from_byte(self.state.load(Ordering::Acquire)).unwrap_or(BuildState::Building)
    }

    pub fn set_state(&self, state: BuildState) {
        self.state.store(state as u8, Ordering::Release);
    }

    pub fn visited(&self) -> u64 {
        self.visited.load(Ordering::Relaxed)
    }

    pub fn total(&self) -> u64 {
        self.total.load(Ordering::Relaxed)
    }

    pub fn set_total(&self, total: u64) {
        self.total.store(total, Ordering::Relaxed);
    }

    pub fn add_visited(&self, n: u64) {
        self.visited.fetch_add(n, Ordering::Relaxed);
    }
}

/// One line of `GET /status`'s `fulltext.indexes`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FulltextIndexStatus {
    /// `Type.field`.
    pub name: String,
    pub state: BuildState,
    pub generation: u32,
    /// Documents currently in the index (corpus stat).
    pub documents: u64,
    /// Backfill progress: objects visited / objects at backfill start. Both
    /// 0 once a build finished at open on an empty type.
    pub indexed: u64,
    pub total: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(layout: FulltextLayout) -> BuildMarker {
        BuildMarker {
            state: BuildState::Building,
            generation: 7,
            cursor: 123_456,
            positions: false,
            stale_generations: true,
            layout,
            analyzer: "simple/2".into(),
        }
    }

    #[test]
    fn marker_round_trips_and_rejects_malformed() {
        for layout in FulltextLayout::ALL {
            let m = sample(layout);
            let enc = m.encode();
            assert_eq!(enc[0], MARKER_FORMAT);
            assert_eq!(BuildMarker::decode(&enc), Some(m.clone()), "{layout:?}");
            assert!(m.matches_config("simple/2", false, layout));
            assert!(!m.matches_config("simple/2", true, layout));
            assert!(!m.matches_config("english/3", false, layout));
            // A marker of any other layout is a different identity.
            for other in FulltextLayout::ALL.into_iter().filter(|&l| l != layout) {
                assert!(!m.matches_config("simple/2", false, other));
            }
            for st in [BuildState::Building, BuildState::Built, BuildState::Dropping] {
                let m2 = BuildMarker { state: st, ..m.clone() };
                assert_eq!(BuildMarker::decode(&m2.encode()).unwrap().state, st);
            }
        }
        // Malformed shapes decode to None (caller treats as absent).
        let enc = sample(FulltextLayout::Compact).encode();
        assert_eq!(BuildMarker::decode(&[]), None);
        assert_eq!(BuildMarker::decode(&enc[..10]), None);
        assert_eq!(BuildMarker::decode(&enc[..enc.len() - 1]), None);
        for (at, byte) in [(0, 2), (0, 9), (1, 9), (14, 2), (15, 2)] {
            let mut bad = enc.to_vec();
            bad[at] = byte;
            assert_eq!(BuildMarker::decode(&bad), None, "byte {at} = {byte}");
        }
        let mut trailing = enc.to_vec();
        trailing.push(0);
        assert_eq!(BuildMarker::decode(&trailing), None);
    }

    /// A fixed-layout marker is byte for byte what a rhypedb from before
    /// GH #98 wrote, both ways; the compact layout rides in the identity.
    #[test]
    fn the_layout_is_carried_in_the_stored_identity() {
        let mut v1 = vec![1u8, BuildState::Built as u8];
        v1.extend_from_slice(&3u32.to_be_bytes());
        v1.extend_from_slice(&u64::MAX.to_be_bytes());
        v1.push(1); // positions
        v1.push(0); // stale_generations
        v1.extend_from_slice(&9u16.to_be_bytes());
        v1.extend_from_slice(b"english/2");
        let fixed = BuildMarker {
            state: BuildState::Built,
            generation: 3,
            cursor: u64::MAX,
            positions: true,
            stale_generations: false,
            layout: FulltextLayout::Fixed,
            analyzer: "english/2".into(),
        };
        assert_eq!(BuildMarker::decode(&v1), Some(fixed.clone()));
        assert_eq!(fixed.encode().to_vec(), v1);
        assert!(!fixed.matches_config("english/2", true, FulltextLayout::CURRENT));

        let compact = BuildMarker { layout: FulltextLayout::Compact, ..fixed };
        let enc = compact.encode();
        assert_eq!(&enc[..16], &v1[..16], "same header");
        assert_eq!(&enc[18..], b"english/2;keys=compact");
        assert_eq!(u16::from_be_bytes([enc[16], enc[17]]) as usize, enc.len() - 18);
        assert_eq!(BuildMarker::decode(&enc), Some(compact));
    }

    /// A layout tag this build does not know (a later rhypedb's) is part of
    /// an analyzer definition it does not know: the marker decodes, matches
    /// nothing, and so the index is rebuilt. It re-encodes unchanged.
    #[test]
    fn an_unknown_layout_tag_reads_as_an_unknown_analyzer() {
        let later = BuildMarker { analyzer: "simple/2;keys=sorted".into(), ..sample(FulltextLayout::Fixed) };
        let enc = later.encode();
        let m = BuildMarker::decode(&enc).expect("decodes");
        assert_eq!((m.analyzer.as_str(), m.layout), ("simple/2;keys=sorted", FulltextLayout::Fixed));
        for layout in FulltextLayout::ALL {
            assert!(!m.matches_config("simple/2", false, layout));
        }
        assert_eq!(m.encode(), enc);
    }

    #[test]
    fn analyzer_definitions_never_contain_the_layout_tag() {
        use crate::fulltext::Analyzer;
        for a in [Analyzer::Simple, Analyzer::English] {
            // Exhaustive, so a new analyzer has to be added to the list above.
            match a {
                Analyzer::Simple | Analyzer::English => {}
            }
            assert!(!a.definition().contains(LAYOUT_TAG), "{}", a.definition());
        }
    }

    #[test]
    fn progress_tracks_state_and_counters() {
        let p = BuildProgress::new(BuildState::Building);
        assert_eq!(p.state(), BuildState::Building);
        p.set_total(10);
        p.add_visited(4);
        p.add_visited(6);
        assert_eq!((p.visited(), p.total()), (10, 10));
        p.set_state(BuildState::Built);
        assert_eq!(p.state(), BuildState::Built);
        assert_eq!(BuildState::Dropping.as_str(), "dropping");
    }
}
