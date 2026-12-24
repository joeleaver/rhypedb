//! Non-destructive validation of an export file before anything is written.

use std::collections::BTreeMap;
use std::io::BufRead;
use std::path::Path;

use rhypedb_engine::logical::FORMAT_TAG;
use serde_json::Value as Json;

use super::{ImportOptions, ImportReport, VectorImportMode};

pub(super) struct Validated {
    pub(super) sdl: String,
    /// Total [objects, edges, vectors] across all types, from the trailer.
    totals: [u64; 3],
    /// The source's id high-water, from the header: every object id it
    /// handed out is below it. `None` for an export made before the header
    /// carried it.
    pub(super) next_object_id: Option<u64>,
}

pub(super) fn verify_counts(
    report: &ImportReport,
    validated: &Validated,
    opts: &ImportOptions,
) -> Result<(), String> {
    let [objects, edges, vectors] = validated.totals;
    if report.objects != objects || report.edges != edges {
        return Err(format!(
            "imported counts diverge from the trailer (objects {}/{objects}, edges {}/{edges}) \
             — did the source file change during import?",
            report.objects, report.edges
        ));
    }
    if opts.vectors == VectorImportMode::Raw && report.vectors != vectors {
        return Err(format!(
            "imported vectors {} != trailer {vectors} — did the source file change during import?",
            report.vectors
        ));
    }
    Ok(())
}

/// Validate the export file's structure: a `header` first line with the
/// expected format tag, a `schema` line, a `trailer` LAST line marked
/// `complete:true`, and per-type object/edge/vector counts that match the
/// actual lines. Streams the file (bounded memory).
pub(super) fn validate_file(path: &Path) -> Result<Validated, String> {
    let file =
        std::fs::File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let mut lines = std::io::BufReader::new(file).lines();

    let header_line = loop {
        match lines.next() {
            Some(Ok(l)) if l.trim().is_empty() => continue,
            Some(Ok(l)) => break l,
            Some(Err(e)) => return Err(format!("read error: {e}")),
            None => return Err("empty export file".into()),
        }
    };
    let header: Json =
        serde_json::from_str(&header_line).map_err(|e| format!("first line is not JSON: {e}"))?;
    if header.get("kind").and_then(Json::as_str) != Some("header") {
        return Err("first line is not a header".into());
    }
    if header.get("format").and_then(Json::as_str) != Some(FORMAT_TAG) {
        return Err(format!("unknown/incompatible format (expected {FORMAT_TAG})"));
    }
    let next_object_id = match header.get("next_object_id") {
        None => None,
        // Half the id space is out of any real store's reach; near its end, the
        // importing store's counter would soon wrap around to used ids.
        Some(v) => Some(
            v.as_u64()
                .filter(|&next| next <= u64::MAX / 2)
                .ok_or_else(|| format!("header next_object_id is not a usable id: {v}"))?,
        ),
    };

    let mut sdl: Option<String> = None;
    let mut tally: BTreeMap<String, [u64; 3]> = BTreeMap::new();
    let mut trailer: Option<Json> = None;
    for line in lines {
        let line = line.map_err(|e| format!("read error: {e}"))?;
        if line.trim().is_empty() {
            continue;
        }
        if trailer.is_some() {
            return Err("malformed export: lines present after the trailer".into());
        }
        let v: Json = serde_json::from_str(&line).map_err(|e| format!("invalid JSON line: {e}"))?;
        match v.get("kind").and_then(Json::as_str) {
            Some("schema") => {
                sdl = Some(
                    v.get("sdl")
                        .and_then(Json::as_str)
                        .ok_or("schema line missing string `sdl`")?
                        .to_owned(),
                );
            }
            Some(kind @ ("object" | "edge" | "vector")) => {
                let t = v.get("type").and_then(Json::as_str).unwrap_or("").to_string();
                let slot = tally.entry(t).or_default();
                match kind {
                    "object" => slot[0] += 1,
                    "edge" => slot[1] += 1,
                    _ => slot[2] += 1,
                }
            }
            Some("trailer") => trailer = Some(v),
            Some("header") => return Err("unexpected second header line".into()),
            other => return Err(format!("unknown line kind: {other:?}")),
        }
    }

    let sdl = sdl.ok_or("export has no schema line")?;
    let trailer = trailer.ok_or("export INCOMPLETE: no trailer line (truncated)")?;
    if trailer.get("complete").and_then(Json::as_bool) != Some(true) {
        return Err("export trailer is not marked complete".into());
    }
    let counts_obj = trailer
        .get("counts")
        .and_then(Json::as_object)
        .ok_or("trailer is missing per-type counts")?;

    let mut totals = [0u64; 3];
    for (t, c) in counts_obj {
        let want = [
            c.get("objects").and_then(Json::as_u64).unwrap_or(0),
            c.get("edges").and_then(Json::as_u64).unwrap_or(0),
            c.get("vectors").and_then(Json::as_u64).unwrap_or(0),
        ];
        let got = tally.remove(t).unwrap_or([0, 0, 0]);
        if got != want {
            return Err(format!(
                "count mismatch for type {t}: trailer says objects={} edges={} vectors={}, \
                 file has objects={} edges={} vectors={}",
                want[0], want[1], want[2], got[0], got[1], got[2]
            ));
        }
        for i in 0..3 {
            totals[i] += want[i];
        }
    }
    if let Some((t, _)) = tally.iter().next() {
        return Err(format!("type {t} has data lines but is absent from the trailer counts"));
    }

    Ok(Validated {
        sdl,
        totals,
        next_object_id,
    })
}
