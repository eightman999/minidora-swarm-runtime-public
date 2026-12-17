//! Hardened JSON-RPC 2.0 MCP stdio server (`2024-11-05`) exposing 9 non-overlapping tools:
//! 1. engine_status
//! 2. search_web       (RustXNG metasearch + Imozuru queries.jsonl)
//! 3. fetch_source     (RustScrapling http/browser + SSRF/wall gates + Imozuru sources/)
//! 4. inspect_oss      (Mekiki read-only OSS discovery/inspect/verify/alternatives/compare/audit)
//! 5. topic_manage     (Imozuru map.md / log.md / evidence-based stop_check)
//! 6. babelea_ingest   (Babelea raw source chunking or direct upsert/tombstone)
//! 7. babelea_query    (Babelea deterministic topic/federated retrieval + SHA256 re-verification)
//! 8. memory_turn      (Babelea WAL-backed session memory + auto-supersession + hybrid_pack)
//! 9. verify_quotes    (Imozuru mechanical file:line±2 quote verification)

use crate::imozuru::{ImozuruWorkspace, ALLOWED_SOURCE_TAGS};
use crate::json::{parse_json, JsonValue};
use crate::store::BabeleaHub;
use crate::tools::{run_mekiki, run_rustscrapling_fetch, run_rustxng_search, ToolPaths};
use std::io::{self, BufRead, BufReader, Write};
use std::path::PathBuf;

pub const MAX_RPC_LINE_BYTES: usize = 16 * 1024 * 1024;
const PROTOCOL_VERSION: &str = "2024-11-05";

pub struct EngineState {
    pub root: PathBuf,
    pub tools: ToolPaths,
    pub workspace: ImozuruWorkspace,
    pub babelea: BabeleaHub,
}

impl EngineState {
    pub fn open(root: PathBuf) -> Result<Self, String> {
        let research_root = root.join("data/research");
        let babelea_root = root.join("data/babelea");
        std::fs::create_dir_all(&research_root).map_err(|e| e.to_string())?;
        std::fs::create_dir_all(&babelea_root).map_err(|e| e.to_string())?;
        let tools = ToolPaths::from_root(&root);
        let workspace = ImozuruWorkspace::new(research_root.clone());
        let babelea = BabeleaHub::open(babelea_root, research_root)?;
        Ok(Self {
            root,
            tools,
            workspace,
            babelea,
        })
    }

    pub fn call_tool(&mut self, name: &str, args: &JsonValue) -> Result<JsonValue, String> {
        match name {
            "engine_status" => Ok(JsonValue::object([
                ("engine", JsonValue::from("minidora-engine")),
                ("version", JsonValue::from(env!("CARGO_PKG_VERSION"))),
                ("root", JsonValue::from(self.root.display().to_string())),
                ("tools", self.tools.health_json()),
                ("babelea", self.babelea.stats_json()),
                (
                    "imozuru_topics",
                    JsonValue::array(
                        self.workspace
                            .list_topics()
                            .into_iter()
                            .map(JsonValue::from)
                            .collect(),
                    ),
                ),
            ])),

            "search_web" => {
                let query = args
                    .get_str("query")
                    .ok_or_else(|| "missing required string 'query'".to_owned())?;
                let limit = args.get_usize("limit").unwrap_or(8);
                let language = args.get_str("language");
                let time_range = args.get_str("time_range");
                let topic = args.get_str("topic");
                let round = args.get_u64("round").unwrap_or(0);
                let by = args.get_str("by").unwrap_or("rustxng");
                run_rustxng_search(
                    &self.tools,
                    &self.workspace,
                    query,
                    limit,
                    language,
                    time_range,
                    topic,
                    round,
                    by,
                )
            }

            "fetch_source" => {
                let url = args
                    .get_str("url")
                    .ok_or_else(|| "missing required string 'url'".to_owned())?;
                let tier = args.get_str("tier").unwrap_or("http");
                let topic = args.get_str("topic");
                let name = args.get_str("name");
                let short_ok = args.get_bool("short_ok").unwrap_or(false);
                let overwrite = args.get_bool("overwrite").unwrap_or(false);
                let auto_ingest = args.get_bool("auto_ingest").unwrap_or(false);
                let source_tag = args.get_str("source_tag").unwrap_or("公式");
                if !ALLOWED_SOURCE_TAGS.contains(&source_tag) {
                    return Err(format!(
                        "source_tag must be one of {:?}",
                        ALLOWED_SOURCE_TAGS
                    ));
                }
                let provenance = args.get_str("provenance").unwrap_or("fetch_source");

                let fetched = run_rustscrapling_fetch(
                    &self.tools,
                    &self.workspace,
                    url,
                    tier,
                    topic,
                    name,
                    short_ok,
                    overwrite,
                )?;

                if let (Some(t), Some(src_file)) = (topic, fetched.get_str("source_file")) {
                    let fname = src_file.strip_prefix("sources/").unwrap_or(src_file);
                    let title = fetched.get_str("title").unwrap_or(fname);
                    let resolved = fetched.get_str("resolved_url").unwrap_or(url);
                    if ALLOWED_SOURCE_TAGS.contains(&source_tag) {
                        let _ = self.workspace.append_source_row(
                            t, source_tag, title, fname, resolved, provenance,
                        );
                    }
                    if auto_ingest {
                        let ing = self.babelea.ingest_raw_source_file(
                            t,
                            fname,
                            source_tag,
                            resolved,
                        )?;
                        return Ok(JsonValue::object([
                            ("fetch", fetched),
                            ("ingest", ing),
                        ]));
                    }
                }
                Ok(fetched)
            }

            "inspect_oss" => {
                let action = args
                    .get_str("action")
                    .ok_or_else(|| "missing required string 'action'".to_owned())?;
                let target = args.get_str("target");
                let targets = args.get_string_array("targets");
                let ecosystem = args.get_str("ecosystem");
                let language = args.get_str("language");
                let limit = args.get_usize("limit");
                let manifest_path = args.get_str("manifest_path");
                run_mekiki(
                    &self.tools,
                    action,
                    target,
                    &targets,
                    ecosystem,
                    language,
                    limit,
                    manifest_path,
                )
            }

            "topic_manage" => {
                let action = args
                    .get_str("action")
                    .ok_or_else(|| "missing required string 'action'".to_owned())?;
                let topic = args.get_str("topic");
                match action {
                    "list" => Ok(JsonValue::object([(
                        "topics",
                        JsonValue::array(
                            self.workspace
                                .list_topics()
                                .into_iter()
                                .map(JsonValue::from)
                                .collect(),
                        ),
                    )])),
                    "init" => {
                        let t = topic.ok_or_else(|| "topic is required for init".to_owned())?;
                        let q = args
                            .get_str("question")
                            .ok_or_else(|| "question is required for init".to_owned())?;
                        let title = args.get_str("title");
                        let first_q = args.get_str("first_query");
                        let points = args.get_string_array("points");
                        self.workspace.init_topic(t, q, title, first_q, &points)
                    }
                    "log" => {
                        let t = topic.ok_or_else(|| "topic is required for log".to_owned())?;
                        let entry = args
                            .get_str("entry")
                            .ok_or_else(|| "entry is required for log".to_owned())?;
                        self.workspace.append_log(t, entry)?;
                        Ok(JsonValue::object([
                            ("topic", JsonValue::from(t)),
                            ("logged", JsonValue::from(true)),
                        ]))
                    }
                    "stop_check" => {
                        let t =
                            topic.ok_or_else(|| "topic is required for stop_check".to_owned())?;
                        self.workspace.stop_check(t)
                    }
                    other => Err(format!(
                        "unknown topic_manage action '{other}' (expected list|init|log|stop_check)"
                    )),
                }
            }

            "babelea_ingest" => {
                let mode = args.get_str("mode").unwrap_or("source_file");
                match mode {
                    "source_file" => {
                        let topic = args
                            .get_str("topic")
                            .ok_or_else(|| "topic is required for mode=source_file".to_owned())?;
                        let file = args
                            .get_str("file")
                            .ok_or_else(|| "file is required for mode=source_file".to_owned())?;
                        let tag = args.get_str("source_tag").unwrap_or("公式");
                        if !ALLOWED_SOURCE_TAGS.contains(&tag) {
                            return Err(format!(
                                "source_tag must be one of {:?}",
                                ALLOWED_SOURCE_TAGS
                            ));
                        }
                        let url = args.get_str("url").unwrap_or("");
                        self.babelea.ingest_raw_source_file(topic, file, tag, url)
                    }
                    "upsert" => {
                        let text = args
                            .get_str("text")
                            .ok_or_else(|| "text is required for mode=upsert".to_owned())?;
                        let topic = args.get_str("topic");
                        let title = args.get_str("title");
                        let supersede = args.get_fact_id_strict("supersede_fact_id")?;
                        let auto_sup = args.get_bool("auto_supersede").unwrap_or(false);
                        self.babelea
                            .upsert_fact(topic, text, title, supersede, auto_sup)
                    }
                    "tombstone" => {
                        let fid = args
                            .get_fact_id_strict("fact_id")?
                            .ok_or_else(|| "fact_id decimal string is required".to_owned())?;
                        let topic = args.get_str("topic");
                        self.babelea.tombstone_fact(topic, fid)
                    }
                    other => Err(format!(
                        "unknown babelea_ingest mode '{other}' (expected source_file|upsert|tombstone)"
                    )),
                }
            }

            "babelea_query" => {
                let query = args
                    .get_str("query")
                    .ok_or_else(|| "missing required string 'query'".to_owned())?;
                let topic = args.get_str("topic");
                let anchors = args.get_string_array("anchors");
                let top_k = args.get_usize("top_k").unwrap_or(16);
                let budget_tokens = args.get_usize("budget_tokens").unwrap_or(512);
                let include_memory = args.get_bool("include_memory").unwrap_or(false);
                self.babelea
                    .query(query, topic, &anchors, top_k, budget_tokens, include_memory)
            }

            "memory_turn" => {
                let action = args
                    .get_str("action")
                    .ok_or_else(|| "missing required string 'action' (append|recall)".to_owned())?;
                let session_id = args.get_str("session_id").unwrap_or("default");
                let turn_id = args.get_str("turn_id");
                let text = args.get_str("text");
                let query = args.get_str("query");
                let budget_tokens = args.get_usize("budget_tokens").unwrap_or(512);
                let memory_ratio = args.get_f64("memory_ratio").unwrap_or(0.5);
                let auto_supersede = args.get_bool("auto_supersede").unwrap_or(true);
                self.babelea.memory_turn(
                    action,
                    session_id,
                    turn_id,
                    text,
                    query,
                    budget_tokens,
                    memory_ratio,
                    auto_supersede,
                )
            }

            "verify_quotes" => {
                let topic = args
                    .get_str("topic")
                    .ok_or_else(|| "missing required string 'topic'".to_owned())?;
                let raw_checks = args
                    .get("checks")
                    .and_then(|v| v.as_array())
                    .ok_or_else(|| "missing required array 'checks'".to_owned())?;
                let mut parsed = Vec::with_capacity(raw_checks.len());
                for item in raw_checks {
                    let file = item
                        .get_str("file")
                        .ok_or_else(|| "each check requires 'file'".to_owned())?
                        .to_owned();
                    let line = item
                        .get_usize("line")
                        .ok_or_else(|| "each check requires integer 'line' (>=1)".to_owned())?;
                    let quote = item
                        .get_str("quote")
                        .ok_or_else(|| "each check requires 'quote'".to_owned())?
                        .to_owned();
                    parsed.push((file, line, quote));
                }
                let results = self.workspace.verify_quotes(topic, &parsed)?;
                let all_ok = results.iter().all(|r| r.ok);
                let passed = results.iter().filter(|r| r.ok).count();
                let rows: Vec<JsonValue> = results
                    .into_iter()
                    .map(|r| {
                        JsonValue::object([
                            ("file", JsonValue::from(r.file)),
                            ("line", JsonValue::from(r.line)),
                            ("ok", JsonValue::from(r.ok)),
                            (
                                "matched_line",
                                r.matched_line
                                    .map(JsonValue::from)
                                    .unwrap_or(JsonValue::Null),
                            ),
                            ("reason", JsonValue::from(r.reason)),
                        ])
                    })
                    .collect();
                Ok(JsonValue::object([
                    ("topic", JsonValue::from(topic)),
                    ("all_ok", JsonValue::from(all_ok)),
                    ("passed", JsonValue::from(passed)),
                    ("total", JsonValue::from(rows.len())),
                    ("results", JsonValue::array(rows)),
                ]))
            }

            "verify_claims" => {
                let draft = args
                    .get_str("draft")
                    .ok_or_else(|| "missing required string 'draft'".to_owned())?;
                let raw_spans = args
                    .get("spans")
                    .and_then(|v| v.as_array())
                    .ok_or_else(|| "missing required array 'spans'".to_owned())?;
                let prune_only = args.get_bool("prune_only").unwrap_or(false);
                let mut spans = Vec::with_capacity(raw_spans.len());
                for (i, item) in raw_spans.iter().enumerate() {
                    let span_num = item
                        .get_u64("span_num")
                        .and_then(|v| u32::try_from(v).ok())
                        .unwrap_or(i as u32);
                    let text = item
                        .get_str("text")
                        .ok_or_else(|| "each span requires 'text'".to_owned())?
                        .to_owned();
                    let tier = item.get_str("trust").unwrap_or("L1").to_owned();
                    spans.push((span_num, text, tier));
                }
                self.babelea.verify_claims(draft, &spans, prune_only)
            }

            other => Err(format!("unknown tool '{other}'")),
        }
    }
}

pub fn serve_stdio(state: &mut EngineState) -> io::Result<()> {
    let stdin = io::stdin();
    let mut reader = BufReader::new(stdin.lock());
    let stdout = io::stdout();
    let mut out = stdout.lock();
    let mut buf = Vec::new();

    loop {
        buf.clear();
        let (n, truncated) = read_bounded_line(&mut reader, &mut buf, MAX_RPC_LINE_BYTES)?;
        if n == 0 {
            break;
        }
        if truncated {
            write_rpc_error(
                &mut out,
                JsonValue::Null,
                -32600,
                "request exceeds MAX_RPC_LINE_BYTES",
            )?;
            continue;
        }
        let line = match std::str::from_utf8(&buf) {
            Ok(s) => s.trim(),
            Err(_) => {
                write_rpc_error(&mut out, JsonValue::Null, -32700, "invalid UTF-8")?;
                continue;
            }
        };
        if line.is_empty() {
            continue;
        }
        let req = match parse_json(line) {
            Ok(v) => v,
            Err(e) => {
                write_rpc_error(&mut out, JsonValue::Null, -32700, &format!("parse error: {e}"))?;
                continue;
            }
        };
        if req.as_object().is_none() {
            write_rpc_error(
                &mut out,
                JsonValue::Null,
                -32600,
                "invalid request: expected JSON object",
            )?;
            continue;
        }
        let id = req.get("id").cloned();
        let Some(method) = req.get_str("method") else {
            if let Some(id_val) = id {
                write_rpc_error(&mut out, id_val, -32600, "missing method")?;
            }
            continue;
        };

        // Notifications have no id and require no reply.
        if id.is_none() {
            continue;
        }
        let id_val = id.unwrap();
        let params = req
            .get("params")
            .cloned()
            .unwrap_or_else(|| JsonValue::object(Vec::<(&str, JsonValue)>::new()));

        let resp = match method {
            "initialize" => Ok(JsonValue::object([
                ("protocolVersion", JsonValue::from(PROTOCOL_VERSION)),
                (
                    "capabilities",
                    JsonValue::object([(
                        "tools",
                        JsonValue::object(Vec::<(&str, JsonValue)>::new()),
                    )]),
                ),
                (
                    "serverInfo",
                    JsonValue::object([
                        ("name", JsonValue::from("minidora-engine")),
                        ("version", JsonValue::from(env!("CARGO_PKG_VERSION"))),
                    ]),
                ),
                (
                    "instructions",
                    JsonValue::from(
                        "Unified Rust research & memory runtime (Babelea + RustXNG + RustScrapling + Mekiki + Imozuru). Keep raw sources un-summarized; verify quotes mechanically; never bypass CAPTCHA/WAF walls.",
                    ),
                ),
            ])),
            "ping" => Ok(JsonValue::object(Vec::<(&str, JsonValue)>::new())),
            "tools/list" => Ok(JsonValue::object([("tools", tool_schemas())])),
            "tools/call" => {
                let tool_name = params.get_str("name").unwrap_or("");
                if !is_known_tool(tool_name) {
                    Err((-32602, format!("unknown tool: {tool_name}")))
                } else {
                    let tool_args = params
                        .get("arguments")
                        .cloned()
                        .unwrap_or_else(|| JsonValue::object(Vec::<(&str, JsonValue)>::new()));
                    match state.call_tool(tool_name, &tool_args) {
                        Ok(payload) => Ok(JsonValue::object([
                            (
                                "content",
                                JsonValue::array(vec![JsonValue::object([
                                    ("type", JsonValue::from("text")),
                                    ("text", JsonValue::from(payload.to_json_string())),
                                ])]),
                            ),
                            ("structuredContent", payload),
                            ("isError", JsonValue::from(false)),
                        ])),
                        Err(err_msg) => Ok(JsonValue::object([
                            (
                                "content",
                                JsonValue::array(vec![JsonValue::object([
                                    ("type", JsonValue::from("text")),
                                    ("text", JsonValue::from(err_msg)),
                                ])]),
                            ),
                            ("isError", JsonValue::from(true)),
                        ])),
                    }
                }
            }
            _ => Err((-32601, format!("method not found: {method}"))),
        };

        match resp {
            Ok(result) => {
                let envelope = JsonValue::object([
                    ("jsonrpc", JsonValue::from("2.0")),
                    ("id", id_val),
                    ("result", result),
                ]);
                writeln!(out, "{}", envelope.to_json_string())?;
                out.flush()?;
            }
            Err((code, msg)) => {
                write_rpc_error(&mut out, id_val, code, &msg)?;
            }
        }
    }
    Ok(())
}

fn is_known_tool(name: &str) -> bool {
    matches!(
        name,
        "engine_status"
            | "search_web"
            | "fetch_source"
            | "inspect_oss"
            | "topic_manage"
            | "babelea_ingest"
            | "babelea_query"
            | "memory_turn"
            | "verify_quotes"
            | "verify_claims"
    )
}

fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    buf: &mut Vec<u8>,
    max_bytes: usize,
) -> io::Result<(usize, bool)> {
    let mut total = 0usize;
    let mut truncated = false;
    loop {
        let avail = reader.fill_buf()?;
        if avail.is_empty() {
            return Ok((total, truncated));
        }
        if let Some(pos) = avail.iter().position(|&b| b == b'\n') {
            let take = pos + 1;
            if !truncated && buf.len() + take <= max_bytes {
                buf.extend_from_slice(&avail[..take]);
            } else {
                truncated = true;
            }
            reader.consume(take);
            total += take;
            return Ok((total, truncated));
        }
        let len = avail.len();
        if !truncated && buf.len() + len <= max_bytes {
            buf.extend_from_slice(avail);
        } else {
            truncated = true;
        }
        reader.consume(len);
        total += len;
    }
}

fn write_rpc_error<W: Write>(
    out: &mut W,
    id: JsonValue,
    code: i64,
    message: &str,
) -> io::Result<()> {
    let err = JsonValue::object([
        ("jsonrpc", JsonValue::from("2.0")),
        ("id", id),
        (
            "error",
            JsonValue::object([
                ("code", JsonValue::from(code)),
                ("message", JsonValue::from(message)),
            ]),
        ),
    ]);
    writeln!(out, "{}", err.to_json_string())?;
    out.flush()
}

fn prop(ty: &str, desc: &str) -> JsonValue {
    JsonValue::object([
        ("type", JsonValue::from(ty)),
        ("description", JsonValue::from(desc)),
    ])
}

fn str_array_prop(desc: &str) -> JsonValue {
    JsonValue::object([
        ("type", JsonValue::from("array")),
        ("description", JsonValue::from(desc)),
        ("items", JsonValue::object([("type", JsonValue::from("string"))])),
    ])
}

fn tool_def(
    name: &str,
    description: &str,
    properties: Vec<(&str, JsonValue)>,
    required: &[&str],
) -> JsonValue {
    JsonValue::object([
        ("name", JsonValue::from(name)),
        ("description", JsonValue::from(description)),
        (
            "inputSchema",
            JsonValue::object([
                ("type", JsonValue::from("object")),
                ("properties", JsonValue::object(properties)),
                (
                    "required",
                    JsonValue::array(required.iter().map(|s| JsonValue::from(*s)).collect()),
                ),
            ]),
        ),
    ])
}

pub fn tool_schemas() -> JsonValue {
    JsonValue::array(vec![
        tool_def(
            "engine_status",
            "Inspect runtime health of Babelea, RustXNG, RustScrapling, Mekiki, and Imozuru topics.",
            vec![],
            &[],
        ),
        tool_def(
            "search_web",
            "Metasearch via self-hosted RustXNG (search only, never fetches pages). Optionally logs raw hits to Imozuru queries.jsonl.",
            vec![
                ("query", prop("string", "Search query string")),
                ("limit", prop("integer", "Max results (1..=10, default 8)")),
                ("language", prop("string", "Optional search language e.g. 'ja' or 'en'")),
                ("time_range", prop("string", "Optional time range: day|week|month|year")),
                ("topic", prop("string", "Optional Imozuru topic slug to log hits into queries.jsonl")),
                ("round", prop("integer", "Imozuru research round number (default 0)")),
                ("by", prop("string", "Label for searcher in queries.jsonl")),
            ],
            &["query"],
        ),
        tool_def(
            "fetch_source",
            "Fetch a public http(s) URL via RustScrapling (http or sandboxed browser only; stealth/CAPTCHA bypass disabled), enforce SSRF + Imozuru wall/length gates, optionally save raw Markdown into sources/ and ingest into Babelea.",
            vec![
                ("url", prop("string", "Public http:// or https:// URL")),
                ("tier", prop("string", "Fetch tier: 'http' (default) or 'browser'")),
                ("topic", prop("string", "Optional Imozuru topic slug to save raw source")),
                ("name", prop("string", "File stem under sources/ (e.g. author-2026-title)")),
                ("short_ok", prop("boolean", "Allow <1000 chars for genuinely short primary sources")),
                ("overwrite", prop("boolean", "Overwrite existing raw source file (default false)")),
                ("auto_ingest", prop("boolean", "Also chunk and ingest into topic Babelea .bpack")),
                ("source_tag", prop("string", "Imozuru source tag: 論文|本人|公式|観察|まとめ")),
                ("provenance", prop("string", "How this source was discovered (round/move)")),
            ],
            &["url"],
        ),
        tool_def(
            "inspect_oss",
            "Read-only OSS discovery, comparison, inspection, verification (anti-slopsquatting), and manifest audit via Mekiki.",
            vec![
                ("action", prop("string", "discover|inspect|verify|alternatives|compare|audit|doctor")),
                ("target", prop("string", "Query, package name, or owner/repo")),
                ("targets", str_array_prop("2..6 repositories for action=compare")),
                ("ecosystem", prop("string", "Optional package ecosystem (crates|npm|pypi|go|rubygems|packagist|nuget)")),
                ("language", prop("string", "Optional language filter")),
                ("limit", prop("integer", "Optional result limit (1..=20)")),
                ("manifest_path", prop("string", "Path to Cargo.lock/package-lock.json etc. for action=audit")),
            ],
            &["action"],
        ),
        tool_def(
            "topic_manage",
            "Manage Imozuru research workspaces: list topics, initialize map.md/log.md, append log entries, or evaluate evidence-based stopping criteria (stop_check).",
            vec![
                ("action", prop("string", "list|init|log|stop_check")),
                ("topic", prop("string", "Topic slug (ASCII alphanumeric, '-', '_')")),
                ("question", prop("string", "Research question (for init)")),
                ("title", prop("string", "Short topic title (for init)")),
                ("first_query", prop("string", "Initial search query (for init)")),
                ("points", str_array_prop("Research points to check off in map.md (for init)")),
                ("entry", prop("string", "Log line to append to log.md (for log)")),
            ],
            &["action"],
        ),
        tool_def(
            "babelea_ingest",
            "Ingest un-summarized line-numbered Imozuru raw sources into per-topic Babelea .bpack/.bwal, or upsert/tombstone live facts (fact_id is strictly a decimal string).",
            vec![
                ("mode", prop("string", "source_file (default) | upsert | tombstone")),
                ("topic", prop("string", "Topic slug (omit for shared memory pack in upsert/tombstone)")),
                ("file", prop("string", "Filename in sources/ for mode=source_file")),
                ("source_tag", prop("string", "Imozuru tag: 論文|本人|公式|観察|まとめ")),
                ("url", prop("string", "Source URL for provenance")),
                ("text", prop("string", "Fact text for mode=upsert")),
                ("title", prop("string", "Optional title for mode=upsert")),
                ("supersede_fact_id", prop("string", "Decimal string fact_id to supersede")),
                ("auto_supersede", prop("boolean", "Auto-supersede conflicting facts on upsert")),
                ("fact_id", prop("string", "Decimal string fact_id for mode=tombstone")),
            ],
            &[],
        ),
        tool_def(
            "babelea_query",
            "Deterministic sub-millisecond retrieval & fixed-token-budget packing from Babelea (single topic or federated across all mounted topics), with raw-file SHA-256 citation verification.",
            vec![
                ("query", prop("string", "Retrieval query")),
                ("topic", prop("string", "Optional topic slug; omit for federated query across all topics")),
                ("anchors", str_array_prop("Optional anchor terms to boost")),
                ("top_k", prop("integer", "Max hits (1..=64, default 16)")),
                ("budget_tokens", prop("integer", "Fixed token budget (16..=4096, default 512)")),
                ("include_memory", prop("boolean", "Include conversational memory pack in federated query")),
            ],
            &["query"],
        ),
        tool_def(
            "memory_turn",
            "WAL-backed conversational memory via Babelea OverlayEngine (replaces fragile fixed-turn history): append turns with auto-superseding facts or recall via hybrid_pack.",
            vec![
                ("action", prop("string", "append | recall")),
                ("session_id", prop("string", "Session identifier (default 'default')")),
                ("turn_id", prop("string", "Optional turn identifier for append")),
                ("text", prop("string", "Turn text for append")),
                ("query", prop("string", "Query text for recall")),
                ("budget_tokens", prop("integer", "Token budget for recall (32..=4096, default 512)")),
                ("memory_ratio", prop("number", "Ratio of budget for episodic turns vs semantic facts (0.0..=1.0, default 0.5)")),
                ("auto_supersede", prop("boolean", "Also upsert with auto_supersede on append (default true)")),
            ],
            &["action"],
        ),
        tool_def(
            "verify_quotes",
            "Imozuru mechanical quote verification: checks each {file, line, quote} literally exists in raw sources/<file> within line ± 2.",
            vec![
                ("topic", prop("string", "Topic slug")),
                (
                    "checks",
                    JsonValue::object([
                        ("type", JsonValue::from("array")),
                        ("description", JsonValue::from("List of {file, line, quote} items to verify")),
                        (
                            "items",
                            JsonValue::object([
                                ("type", JsonValue::from("object")),
                                (
                                    "properties",
                                    JsonValue::object([
                                        ("file", prop("string", "Filename under sources/")),
                                        ("line", prop("integer", "1-based line number")),
                                        ("quote", prop("string", "Exact quote substring")),
                                    ]),
                                ),
                                (
                                    "required",
                                    JsonValue::array(vec![
                                        JsonValue::from("file"),
                                        JsonValue::from("line"),
                                        JsonValue::from("quote"),
                                    ]),
                                ),
                            ]),
                        ),
                    ]),
                ),
            ],
            &["topic", "checks"],
        ),
        tool_def(
            "verify_claims",
            "Babelea-preview sub-500us EvidenceFrame + SubClaimRepair verifier: checks numeric/unit/identifier/negation fidelity and L0 trust-tier provenance on draft text against cited #sN spans.",
            vec![
                ("draft", prop("string", "Draft response text containing [#s0] citations")),
                ("prune_only", prop("boolean", "Prune invalid clauses instead of replacing with verbatim spans (default false)")),
                (
                    "spans",
                    JsonValue::object([
                        ("type", JsonValue::from("array")),
                        ("description", JsonValue::from("Evidence spans [{span_num, text, trust}] where trust is L0|L1|L2|L3 or Imozuru tag (公式/論文/本人/観察/まとめ)")),
                        (
                            "items",
                            JsonValue::object([
                                ("type", JsonValue::from("object")),
                                (
                                    "properties",
                                    JsonValue::object([
                                        ("span_num", prop("integer", "Span index N for #sN citation")),
                                        ("text", prop("string", "Verbatim evidence excerpt")),
                                        ("trust", prop("string", "Trust tier: L0|L1|L2|L3 or 公式|論文|本人|観察|まとめ")),
                                    ]),
                                ),
                                (
                                    "required",
                                    JsonValue::array(vec![JsonValue::from("text")]),
                                ),
                            ]),
                        ),
                    ]),
                ),
            ],
            &["draft", "spans"],
        ),
    ])
}
