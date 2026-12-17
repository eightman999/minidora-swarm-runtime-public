//! Subprocess adapters for RustXNG, RustScrapling, and Mekiki.
//!
//! Security & boundary invariants:
//! - Uses `Command::new` argv arrays only (never shell interpolation).
//! - RustScrapling: hard-rejects `stealth` / anti-bot bypass modes; enforces SSRF
//!   validation + Imozuru wall/length gates before saving raw text.
//! - Mekiki: strictly read-only OSS discovery/inspection/verification/audit.

use crate::imozuru::ImozuruWorkspace;
use crate::json::{parse_json, JsonValue};
use crate::safety::{detect_wall_or_challenge, validate_public_http_url};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

#[derive(Clone, Debug)]
pub struct ToolPaths {
    pub rustxng: PathBuf,
    pub rustscrapling: PathBuf,
    pub mekiki: PathBuf,
    pub babelea: PathBuf,
    pub rustxng_url: Option<String>,
    pub rustxng_profile: String,
}

impl ToolPaths {
    pub fn from_root(root: &Path) -> Self {
        let bin = root.join("bin");
        let rustxng_url = std::env::var("MINIDORA_RUSTXNG_URL")
            .ok()
            .filter(|s| !s.trim().is_empty());
        let rustxng_profile = std::env::var("MINIDORA_RUSTXNG_PROFILE")
            .ok()
            .filter(|s| matches!(s.as_str(), "standard" | "clean"))
            .unwrap_or_else(|| "standard".to_owned());
        Self {
            rustxng: resolve_bin(&bin, "rustxng"),
            rustscrapling: resolve_bin(&bin, "rustscrapling"),
            mekiki: resolve_bin(&bin, "mekiki"),
            babelea: resolve_bin(&bin, "babelea"),
            rustxng_url,
            rustxng_profile,
        }
    }

    pub fn health_json(&self) -> JsonValue {
        JsonValue::object([
            ("babelea", probe_version(&self.babelea)),
            ("rustxng", probe_version(&self.rustxng)),
            ("rustscrapling", probe_version(&self.rustscrapling)),
            ("mekiki", probe_version(&self.mekiki)),
            (
                "rustxng_profile",
                JsonValue::from(self.rustxng_profile.as_str()),
            ),
            (
                "rustxng_url",
                self.rustxng_url
                    .as_deref()
                    .map(JsonValue::from)
                    .unwrap_or(JsonValue::Null),
            ),
        ])
    }
}

fn resolve_bin(bin_dir: &Path, name: &str) -> PathBuf {
    let candidate = bin_dir.join(name);
    if candidate.exists() {
        candidate
    } else {
        PathBuf::from(name)
    }
}

fn probe_version(path: &Path) -> JsonValue {
    let out = Command::new(path).arg("--version").output();
    match out {
        Ok(o) => {
            let line = String::from_utf8_lossy(&o.stdout)
                .lines()
                .next()
                .unwrap_or("")
                .trim()
                .to_owned();
            JsonValue::object([
                ("path", JsonValue::from(path.display().to_string())),
                ("ok", JsonValue::from(o.status.success())),
                ("version", JsonValue::from(line)),
            ])
        }
        Err(e) => JsonValue::object([
            ("path", JsonValue::from(path.display().to_string())),
            ("ok", JsonValue::from(false)),
            ("error", JsonValue::from(e.to_string())),
        ]),
    }
}

/// Run RustXNG metasearch via its official stdio MCP (`search` tool), returning structured hits
/// and optionally logging raw hits into `<topic>/queries.jsonl`.
pub fn run_rustxng_search(
    tools: &ToolPaths,
    ws: &ImozuruWorkspace,
    query: &str,
    limit: usize,
    language: Option<&str>,
    time_range: Option<&str>,
    topic: Option<&str>,
    round: u64,
    by: &str,
) -> Result<JsonValue, String> {
    if query.trim().is_empty() {
        return Err("query must not be empty".to_owned());
    }
    let limit = limit.clamp(1, 10);
    let mut args_map = vec![
        ("query", JsonValue::from(query)),
        ("limit", JsonValue::from(limit)),
    ];
    if let Some(lang) = language.filter(|s| !s.trim().is_empty()) {
        args_map.push(("language", JsonValue::from(lang)));
    }
    if let Some(tr) = time_range.filter(|s| !s.trim().is_empty()) {
        args_map.push(("time_range", JsonValue::from(tr)));
    }

    let init_req = JsonValue::object([
        ("jsonrpc", JsonValue::from("2.0")),
        ("id", JsonValue::from(1i64)),
        ("method", JsonValue::from("initialize")),
        (
            "params",
            JsonValue::object([
                ("protocolVersion", JsonValue::from("2024-11-05")),
                ("capabilities", JsonValue::object(Vec::<(&str, JsonValue)>::new())),
                (
                    "clientInfo",
                    JsonValue::object([
                        ("name", JsonValue::from("minidora-engine")),
                        ("version", JsonValue::from("0.1.0")),
                    ]),
                ),
            ]),
        ),
    ]);
    let call_req = JsonValue::object([
        ("jsonrpc", JsonValue::from("2.0")),
        ("id", JsonValue::from(2i64)),
        ("method", JsonValue::from("tools/call")),
        (
            "params",
            JsonValue::object([
                ("name", JsonValue::from("search")),
                ("arguments", JsonValue::object(args_map)),
            ]),
        ),
    ]);

    let mut child = Command::new(&tools.rustxng)
        .args(["mcp", "--profile", &tools.rustxng_profile])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("failed to launch rustxng: {e}"))?;

    if let Some(mut stdin) = child.stdin.take() {
        let notif = r#"{"jsonrpc":"2.0","method":"notifications/initialized"}"#;
        let payload = format!(
            "{}\n{}\n{}\n",
            init_req.to_json_string(),
            notif,
            call_req.to_json_string()
        );
        stdin
            .write_all(payload.as_bytes())
            .map_err(|e| format!("failed writing to rustxng stdin: {e}"))?;
    }
    let output = child
        .wait_with_output()
        .map_err(|e| format!("rustxng wait failed: {e}"))?;

    let stdout = String::from_utf8_lossy(&output.stdout);
    let mut parsed_result: Option<JsonValue> = None;
    for line in stdout.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(msg) = parse_json(trimmed) {
            if msg.get_u64("id") == Some(2) {
                if let Some(err) = msg.get("error") {
                    return Err(format!("rustxng MCP error: {}", err.to_json_string()));
                }
                if let Some(res) = msg.get("result") {
                    if let Some(sc) = res.get("structuredContent") {
                        parsed_result = Some(sc.clone());
                    } else if let Some(text) = res
                        .get("content")
                        .and_then(|c| c.as_array())
                        .and_then(|a| a.first())
                        .and_then(|item| item.get_str("text"))
                    {
                        parsed_result = parse_json(text).ok();
                    }
                }
            }
        }
    }

    let search_data = parsed_result.ok_or_else(|| {
        let stderr = String::from_utf8_lossy(&output.stderr);
        format!(
            "rustxng returned no structured search result (exit={:?}, stderr={})",
            output.status.code(),
            stderr.chars().take(400).collect::<String>()
        )
    })?;

    let mut imozuru_logged_line = None;
    if let Some(t) = topic {
        let hits: Vec<JsonValue> = search_data
            .get("results")
            .and_then(|r| r.as_array())
            .map(|arr| {
                arr.iter()
                    .map(|item| {
                        JsonValue::object([
                            (
                                "title",
                                JsonValue::from(item.get_str("title").unwrap_or("")),
                            ),
                            ("url", JsonValue::from(item.get_str("url").unwrap_or(""))),
                            (
                                "snippet",
                                JsonValue::from(item.get_str("snippet").unwrap_or("")),
                            ),
                        ])
                    })
                    .collect()
            })
            .unwrap_or_default();
        let line_no = ws.append_query_record(t, round, by, query, "RustXNG", hits)?;
        imozuru_logged_line = Some(line_no);
    }

    Ok(JsonValue::object([
        ("engine", JsonValue::from("rustxng")),
        ("profile", JsonValue::from(tools.rustxng_profile.as_str())),
        (
            "queries_jsonl_line",
            imozuru_logged_line
                .map(JsonValue::from)
                .unwrap_or(JsonValue::Null),
        ),
        ("data", search_data),
    ]))
}

/// Fetch a public URL via RustScrapling (`http` or sandboxed `browser` ONLY — never `stealth`),
/// run SSRF + Imozuru wall/length gates, and optionally persist raw Markdown to `sources/`.
pub fn run_rustscrapling_fetch(
    tools: &ToolPaths,
    ws: &ImozuruWorkspace,
    url: &str,
    tier: &str,
    topic: Option<&str>,
    name: Option<&str>,
    short_ok: bool,
    overwrite: bool,
) -> Result<JsonValue, String> {
    let safe_url = validate_public_http_url(url)?;
    let safe_tier = match tier {
        "http" => "http",
        "browser" => "browser",
        "stealth" | "auto" => {
            return Err(
                "tier 'stealth'/'auto' is disabled by policy (no CAPTCHA/anti-bot bypass); use 'http' or sandboxed 'browser'"
                    .to_owned(),
            );
        }
        other => {
            return Err(format!(
                "invalid tier '{other}'; allowed values are 'http' or 'browser'"
            ));
        }
    };

    let output = Command::new(&tools.rustscrapling)
        .args([
            "--no-input",
            "--no-auto-update",
            "auto",
            &safe_url,
            "--tier",
            safe_tier,
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| format!("failed to execute rustscrapling: {e}"))?;

    let exit_code = output.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);

    if exit_code == 4 || exit_code == 5 {
        let reason = if exit_code == 4 {
            "blocked_or_waf"
        } else {
            "auth_required"
        };
        if let Some(t) = topic {
            let _ = ws.append_fetch_log(
                t,
                &safe_url,
                &safe_url,
                "FAIL",
                &format!("rustscrapling:{safe_tier}"),
                None,
                0,
                None,
                Some(reason),
            );
        }
        return Err(format!(
            "FAIL({reason}): target is gated (exit {exit_code}); do not bypass — open in user browser and ingest"
        ));
    }
    if !output.status.success() {
        return Err(format!(
            "rustscrapling failed (exit={exit_code}): {}",
            stderr.chars().take(400).collect::<String>()
        ));
    }

    let parsed = parse_json(stdout.trim())
        .map_err(|e| format!("failed to parse rustscrapling JSON: {e}"))?;
    let resolved_url = parsed
        .get_str("url")
        .unwrap_or(&safe_url)
        .to_owned();
    // Re-check resolved redirect URL against SSRF rules.
    let _ = validate_public_http_url(&resolved_url)?;

    let title = parsed
        .get("metadata")
        .and_then(|m| m.get_str("title"))
        .unwrap_or("");
    let raw_body = parsed
        .get("content")
        .and_then(|c| c.get_str("markdown"))
        .filter(|s| !s.trim().is_empty())
        .or_else(|| parsed.get("content").and_then(|c| c.get_str("text")))
        .unwrap_or("");
    let markdown_owned = if !title.trim().is_empty() && !raw_body.contains(title.trim()) {
        format!("# {}\n\n{}", title.trim(), raw_body)
    } else {
        raw_body.to_owned()
    };
    let markdown = markdown_owned.as_str();

    let status_code = parsed.get_u64("status").unwrap_or(0);
    let via = format!("rustscrapling:{safe_tier}");

    // Always run wall/challenge detection even in preview mode (when topic/name are omitted).
    if let Some(wall) = detect_wall_or_challenge(title, markdown) {
        if let Some(t) = topic {
            let _ = ws.append_fetch_log(
                t,
                &safe_url,
                &resolved_url,
                "FAIL",
                &via,
                None,
                markdown.chars().count(),
                None,
                Some(wall),
            );
        }
        return Err(format!(
            "FAIL({wall}): page gated by wall/login/challenge; open in user browser and ingest"
        ));
    }

    if let (Some(t), Some(file_stem)) = (topic, name) {
        let saved = ws.save_raw_source(
            t,
            file_stem,
            &safe_url,
            &resolved_url,
            title,
            markdown,
            &via,
            short_ok,
            overwrite,
        )?;
        return Ok(JsonValue::object([
            ("status", JsonValue::from("OK")),
            ("http_status", JsonValue::from(status_code)),
            ("url", JsonValue::from(safe_url.as_str())),
            ("resolved_url", JsonValue::from(resolved_url.as_str())),
            ("title", JsonValue::from(title)),
            ("via", JsonValue::from(via)),
            ("topic", JsonValue::from(t)),
            ("source_file", JsonValue::from(format!("sources/{}", saved.file))),
            ("sha256", JsonValue::from(saved.sha256)),
            ("chars", JsonValue::from(saved.chars)),
            ("lines", JsonValue::from(saved.lines)),
        ]));
    }

    let preview: String = markdown.chars().take(12000).collect();
    Ok(JsonValue::object([
        ("status", JsonValue::from("OK")),
        ("http_status", JsonValue::from(status_code)),
        ("url", JsonValue::from(safe_url.as_str())),
        ("resolved_url", JsonValue::from(resolved_url.as_str())),
        ("title", JsonValue::from(title)),
        ("via", JsonValue::from(via)),
        ("chars", JsonValue::from(markdown.chars().count())),
        ("truncated", JsonValue::from(markdown.chars().count() > 12000)),
        ("markdown", JsonValue::from(preview)),
    ]))
}

/// Read-only OSS discovery, inspection, verification, alternatives, compare, or manifest audit via Mekiki.
pub fn run_mekiki(
    tools: &ToolPaths,
    action: &str,
    target: Option<&str>,
    targets: &[String],
    ecosystem: Option<&str>,
    language: Option<&str>,
    limit: Option<usize>,
    manifest_path: Option<&str>,
) -> Result<JsonValue, String> {
    let mut cmd = Command::new(&tools.mekiki);
    cmd.arg("--json");
    if let Some(url) = tools.rustxng_url.as_deref() {
        cmd.args(["--search-url", url]);
    }
    match action {
        "discover" => {
            let q = safe_pos_arg(
                target.ok_or_else(|| "target (query) is required for discover".to_owned())?,
                "target",
            )?;
            cmd.arg("discover").arg(q);
            if let Some(lang) = language.filter(|s| !s.trim().is_empty()) {
                cmd.args(["--language", lang]);
            }
            if let Some(lim) = limit {
                cmd.args(["--limit", &lim.clamp(1, 20).to_string()]);
            }
        }
        "inspect" => {
            let repo = safe_pos_arg(
                target.ok_or_else(|| "target (owner/repo) is required for inspect".to_owned())?,
                "target",
            )?;
            cmd.arg("inspect").arg(repo);
        }
        "verify" => {
            let pkg = safe_pos_arg(
                target.ok_or_else(|| "target (package or repo) is required for verify".to_owned())?,
                "target",
            )?;
            cmd.arg("verify").arg(pkg);
            if let Some(eco) = ecosystem.filter(|s| !s.trim().is_empty()) {
                cmd.args(["--ecosystem", eco]);
            }
        }
        "alternatives" => {
            let tgt = safe_pos_arg(
                target.ok_or_else(|| "target is required for alternatives".to_owned())?,
                "target",
            )?;
            cmd.arg("alternatives").arg(tgt);
            if let Some(lang) = language.filter(|s| !s.trim().is_empty()) {
                cmd.args(["--language", lang]);
            }
            if let Some(lim) = limit {
                cmd.args(["--limit", &lim.clamp(1, 20).to_string()]);
            }
        }
        "compare" => {
            if targets.len() < 2 {
                return Err("compare requires at least 2 entries in targets".to_owned());
            }
            cmd.arg("compare");
            for t in targets.iter().take(6) {
                cmd.arg(safe_pos_arg(t, "targets[]")?);
            }
        }
        "audit" => {
            let path = safe_pos_arg(
                manifest_path
                    .or(target)
                    .ok_or_else(|| "manifest_path is required for audit".to_owned())?,
                "manifest_path",
            )?;
            cmd.arg("audit").arg(path);
        }
        "doctor" => {
            cmd.arg("doctor");
        }
        other => {
            return Err(format!(
                "unknown mekiki action '{other}' (expected discover|inspect|verify|alternatives|compare|audit|doctor)"
            ));
        }
    }

    let output = cmd
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .output()
        .map_err(|e| format!("failed to execute mekiki: {e}"))?;

    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let data = parse_json(stdout.trim()).unwrap_or_else(|_| {
        JsonValue::object([
            ("raw_stdout", JsonValue::from(stdout.chars().take(8000).collect::<String>())),
            ("raw_stderr", JsonValue::from(stderr.chars().take(1000).collect::<String>())),
        ])
    });

    Ok(JsonValue::object([
        ("engine", JsonValue::from("mekiki")),
        ("action", JsonValue::from(action)),
        ("exit_code", JsonValue::from(i64::from(output.status.code().unwrap_or(-1)))),
        ("data", data),
    ]))
}

fn safe_pos_arg<'a>(val: &'a str, label: &str) -> Result<&'a str, String> {
    let trimmed = val.trim();
    if trimmed.is_empty() {
        return Err(format!("{label} must not be empty"));
    }
    if trimmed.starts_with('-') {
        return Err(format!("{label} must not start with '-'"));
    }
    Ok(trimmed)
}
