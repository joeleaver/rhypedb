//! `migrate`: drive and watch the server's online schema migrations.

use crate::{Cli, MigrateAction, QuarantineAction, admin_get, admin_post, http_error};

pub(crate) fn run_migrate(cli: &Cli, action: &MigrateAction) -> Result<(), String> {
    match action {
        MigrateAction::Start {
            type_name,
            field,
            to,
            converter,
            converter_version,
            chunk,
            parallel,
            policy,
            quarantine_cap,
            dry_run,
        } => {
            let mut body = serde_json::json!({
                "type": type_name, "field": field, "to": to,
                "converter": converter, "converter_version": converter_version,
                "chunk": chunk, "quarantine_cap": quarantine_cap, "dry_run": dry_run,
            });
            if let Some(p) = parallel {
                body["parallel"] = serde_json::json!(p);
            }
            if let Some(p) = policy {
                body["policy"] = serde_json::json!(p);
            }
            let (status, resp) = admin_post(cli, "/admin/migrations", body)?;
            if status != 200 {
                return Err(http_error(status, &resp));
            }
            println!(
                "started migration {} (created_at_ms {})",
                resp["migration_id"], resp["created_at_ms"]
            );
        }
        MigrateAction::Status { id: Some(id) } => {
            let (status, resp) = admin_get(cli, &format!("/admin/migrations/{id}"))?;
            if status != 200 {
                return Err(http_error(status, &resp));
            }
            print_progress(&resp);
        }
        MigrateAction::Status { id: None } => {
            let (status, resp) = admin_get(cli, "/admin/migrations")?;
            if status != 200 {
                return Err(http_error(status, &resp));
            }
            print_migration_table(resp["migrations"].as_array().unwrap_or(&vec![]));
        }
        MigrateAction::Pause { id } => {
            verb(cli, &format!("/admin/migrations/{id}/pause"), "paused")?
        }
        MigrateAction::Resume { id } => {
            verb(cli, &format!("/admin/migrations/{id}/resume"), "resuming")?
        }
        MigrateAction::Cancel { id } => {
            verb(cli, &format!("/admin/migrations/{id}/cancel"), "cancelling")?
        }
        MigrateAction::Cutover { id } => verb(
            cli,
            &format!("/admin/migrations/{id}/cutover"),
            "cutting over",
        )?,
        MigrateAction::Quarantine {
            action: QuarantineAction::List { id },
        } => {
            let (status, resp) = admin_get(cli, &format!("/admin/migrations/{id}/quarantine"))?;
            if status != 200 {
                return Err(http_error(status, &resp));
            }
            let rows = resp["quarantined"].as_array().cloned().unwrap_or_default();
            if rows.is_empty() {
                println!("(no quarantined rows)");
            }
            for r in &rows {
                println!(
                    "object {}: {} (converter {}, at {})",
                    r["object_id"], r["error"], r["attempted_converter"], r["errored_at_ms"]
                );
            }
        }
        MigrateAction::Quarantine {
            action: QuarantineAction::Retry { id, new_converter },
        } => {
            let (status, resp) = admin_post(
                cli,
                &format!("/admin/migrations/{id}/quarantine/retry"),
                serde_json::json!({ "new_converter": new_converter }),
            )?;
            if status != 200 {
                return Err(http_error(status, &resp));
            }
            println!("resolved {} quarantined row(s)", resp["resolved"]);
        }
        MigrateAction::Events { id } => stream_events(cli, *id)?,
    }
    Ok(())
}

fn verb(cli: &Cli, path: &str, label: &str) -> Result<(), String> {
    let (status, resp) = admin_post(cli, path, serde_json::json!({}))?;
    if status != 200 {
        return Err(http_error(status, &resp));
    }
    println!("OK ({label})");
    Ok(())
}

fn print_migration_table(rows: &[serde_json::Value]) {
    if rows.is_empty() {
        println!("(no migrations)");
        return;
    }
    println!(
        "{:>5}  {:<20} {:<16} {:>10}  CONVERTER",
        "ID", "TYPE.FIELD", "STATUS", "CONVERTED"
    );
    for r in rows {
        let tf = format!(
            "{}.{}",
            r["type"].as_str().unwrap_or("?"),
            r["field"].as_str().unwrap_or("?")
        );
        // Pull numbers out as primitives — serde_json::Value's Display ignores the
        // formatter width, so format them as integers for the columns to align.
        println!(
            "{:>5}  {:<20} {:<16} {:>10}  {}",
            r["plan_id"].as_u64().unwrap_or(0),
            tf,
            r["status"].as_str().unwrap_or("?"),
            r["objects_converted"].as_u64().unwrap_or(0),
            r["converter"].as_str().unwrap_or("?"),
        );
    }
}

fn print_progress(p: &serde_json::Value) {
    println!(
        "migration {} — {}.{}",
        p["plan_id"],
        p["type"].as_str().unwrap_or("?"),
        p["field"].as_str().unwrap_or("?")
    );
    println!("  status:    {}", p["status"].as_str().unwrap_or("?"));
    println!("  phase:     {}", p["phase"].as_str().unwrap_or("?"));
    println!(
        "  progress:  {} / {} objects ({} errors)",
        p["objects_converted"], p["total_objects"], p["errors"]
    );
    if let Some(rate) = p["objects_per_sec"].as_f64() {
        println!("  rate:      {rate:.1} obj/s");
    }
    if let Some(eta) = p["eta_unix_ms"].as_u64() {
        let now = p["now_ms"].as_u64().unwrap_or(eta);
        let remaining_s = eta.saturating_sub(now) as f64 / 1000.0;
        println!("  eta:       ~{remaining_s:.0}s (unix_ms {eta})");
    }
    if let Some(parts) = p["partitions"].as_array() {
        for pp in parts {
            println!(
                "  partition {}: [{}, {}) cursor {} converted {} done {}",
                pp["idx"], pp["lo"], pp["hi"], pp["cursor"], pp["objects_converted"], pp["done"]
            );
        }
    }
}

/// Consume the SSE stream, printing one line per event, until a terminal event
/// (cutover_done / failed / status_changed to a settled status) or EOF.
fn stream_events(cli: &Cli, id: u64) -> Result<(), String> {
    use std::io::BufRead;
    let url = format!("{}/admin/migrations/{id}/events", cli.host);
    let mut req = ureq::get(&url).config().http_status_as_error(false).build();
    if let Some(t) = &cli.admin_token {
        req = req.header("Authorization", format!("Bearer {t}"));
    }
    let resp = req.call().map_err(|e| format!("connection error: {e}"))?;
    let status = resp.status().as_u16();
    if status != 200 {
        return Err(format!("server returned {status}"));
    }
    let reader = std::io::BufReader::new(resp.into_body().into_reader());
    let mut saw_terminal = false;
    for line in reader.lines() {
        let line = line.map_err(|e| format!("stream error: {e}"))?;
        // SSE data frames: `data: {json}`. Skip event:/id:/keep-alive (`:`) lines.
        let Some(data) = line.strip_prefix("data:") else {
            continue;
        };
        let data = data.trim();
        if data.is_empty() {
            continue;
        }
        let ev: serde_json::Value = match serde_json::from_str(data) {
            Ok(v) => v,
            Err(_) => continue,
        };
        let kind = ev["type"].as_str().unwrap_or("?");
        println!("{kind}: {ev}");
        // Failed / a settled status_changed ends the stream. (cutover_done is
        // always followed by a Completed status_changed, so it is not terminal.)
        let terminal = kind == "failed"
            || (kind == "status_changed"
                && matches!(
                    ev["status"].as_str(),
                    Some("Cancelled" | "Completed" | "DryRunCompleted")
                ));
        if terminal {
            saw_terminal = true;
            break;
        }
    }
    if !saw_terminal {
        eprintln!("(stream closed before the migration settled — re-run `migrate status {id}`)");
    }
    Ok(())
}
