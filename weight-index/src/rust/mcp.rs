//! Hardened JSON-RPC 2.0 MCP stdio server (`2024-11-05`) exposing 5 focused tools:
//! 1. weight_index_status
//! 2. weight_index_scan
//! 3. weight_index_engram
//! 4. weight_index_route
//! 5. weight_index_bench

use crate::engram::EngramStore;
use crate::io_telemetry::{advise_dontneed, advise_random, bf16_to_f32, IoCounter, ProcIoSnapshot};
use crate::json::{parse_json, JsonValue};
use crate::rabitq::RABITQ_DIM;
use crate::sha256::to_hex;
use crate::widx_format::WidxFile;
use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

pub const MAX_RPC_LINE_BYTES: usize = 8 * 1024 * 1024;
const PROTOCOL_VERSION: &str = "2024-11-05";

pub struct RuntimeState {
    pub root: PathBuf,
    pub index_path: PathBuf,
    pub python_bin: PathBuf,
    pub worker_script: PathBuf,
    pub optane_slab_path: PathBuf,
    pub widx: Option<WidxFile>,
    pub shard_files: HashMap<u16, File>,
    pub engram_store: Option<EngramStore>,
    pub io: IoCounter,
}

impl RuntimeState {
    pub fn new(root: PathBuf, index_path: Option<PathBuf>) -> Self {
        // The worker changes directory. Keep runtime paths stable for a relative --root.
        let root = std::path::absolute(&root).unwrap_or(root);
        let idx = index_path
            .map(|path| std::path::absolute(&path).unwrap_or(path))
            .unwrap_or_else(|| root.join("index/deepseek_v41_l0_l7.widx"));
        let python_bin = std::env::var_os("WIDX_PYTHON")
            .map(PathBuf::from)
            .unwrap_or_else(|| root.join(".venv/bin/python"));
        let worker_script = root.join("src/python/worker_cli.py");
        let optane_dir = std::env::var_os("WIDX_OPTANE_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| root.join("engram_l2"));
        let optane_slab_path = optane_dir.join("engram_l2_slab.bin");

        Self {
            root,
            index_path: idx,
            python_bin,
            worker_script,
            optane_slab_path,
            widx: None,
            shard_files: HashMap::new(),
            engram_store: None,
            io: IoCounter::new(),
        }
    }

    pub fn ensure_loaded(&mut self) -> Result<(), String> {
        if self.widx.is_some() {
            return Ok(());
        }
        if !self.index_path.exists() {
            return Err(format!(
                "index file not found: {} (build it with worker_cli.py build-index)",
                self.index_path.display()
            ));
        }
        let wf = WidxFile::open_and_verify(&self.index_path, false)?;
        wf.verify_shards_stat()?;
        for s in &wf.shards {
            let f = File::open(&s.path)
                .map_err(|e| format!("open shard {}: {}", s.path, e))?;
            advise_random(&f);
            self.shard_files.insert(s.shard_id, f);
        }
        let l2 = Some(self.optane_slab_path.as_path());
        let store = EngramStore::new(262_144, l2, 4_000_000)
            .map_err(|e| format!("open engram store: {}", e))?;
        self.engram_store = Some(store);
        self.widx = Some(wf);
        Ok(())
    }

    fn read_bf16_row(&self, tensor_name: &str, row_id: u32) -> Result<Vec<f32>, String> {
        let wf = self.widx.as_ref().ok_or_else(|| "index not loaded".to_owned())?;
        let st = wf
            .find_static(tensor_name)
            .ok_or_else(|| format!("static tensor '{}' not found in .widx", tensor_name))?;
        if (row_id as u64) >= st.rows {
            return Err(format!("row_id {} >= rows {}", row_id, st.rows));
        }
        let file = self
            .shard_files
            .get(&st.shard_id)
            .ok_or_else(|| format!("shard {} not open", st.shard_id))?;
        let row_bytes = (st.cols as usize) * 2;
        let off = st.offset + (row_id as u64) * (row_bytes as u64);
        let mut raw = vec![0u8; row_bytes];
        self.io
            .read_exact_at(file, off, &mut raw)
            .map_err(|e| e.to_string())?;
        let mut out = Vec::with_capacity(st.cols as usize);
        for chunk in raw.chunks_exact(2) {
            out.push(bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])));
        }
        Ok(out)
    }

    fn read_expert_gate_row(&self, proto_id: u32) -> Result<Vec<f32>, String> {
        let layer = proto_id / 384;
        let expert = proto_id % 384;
        let tensor_name = format!("layers.{}.ffn.gate.weight", layer);
        self.read_bf16_row(&tensor_name, expert)
    }

    pub fn tool_status(&mut self) -> Result<JsonValue, String> {
        let loaded = self.ensure_loaded().is_ok();
        let index_info = if let Some(ref wf) = self.widx {
            JsonValue::object([
                ("loaded", JsonValue::from(true)),
                ("path", JsonValue::from(self.index_path.display().to_string())),
                ("version", JsonValue::from(wf.header.version as u64)),
                ("total_bytes", JsonValue::from(wf.header.total_file_bytes)),
                ("tail_sha256", JsonValue::from(to_hex(&wf.tail_sha256))),
                ("shard_count", JsonValue::from(wf.shards.len())),
                ("expert_dir_entries", JsonValue::from(wf.experts.len())),
                ("static_tensors", JsonValue::from(wf.statics.len())),
                ("has_embed_rabitq", JsonValue::from(wf.rabitq_embed.is_some())),
                ("has_head_rabitq", JsonValue::from(wf.rabitq_head.is_some())),
                ("has_expert_rabitq", JsonValue::from(wf.rabitq_experts.is_some())),
                ("has_engram_meta", JsonValue::from(wf.engram_meta.is_some())),
            ])
        } else {
            JsonValue::object([
                ("loaded", JsonValue::from(false)),
                ("path", JsonValue::from(self.index_path.display().to_string())),
            ])
        };

        let engram_info = if let Some(ref es) = self.engram_store {
            JsonValue::object([
                ("l1_ram_entries", JsonValue::from(es.l1_ram.len())),
                ("l2_slab_path", JsonValue::from(self.optane_slab_path.display().to_string())),
                (
                    "l2_slab_entries",
                    JsonValue::from(es.l2_slab.as_ref().map(|s| s.len()).unwrap_or(0)),
                ),
            ])
        } else {
            JsonValue::Null
        };

        let py_ok = self.python_bin.exists() && self.worker_script.exists();
        Ok(JsonValue::object([
            ("engine", JsonValue::from("widx")),
            ("version", JsonValue::from(env!("CARGO_PKG_VERSION"))),
            ("root", JsonValue::from(self.root.display().to_string())),
            ("index", index_info),
            ("engram_cache", engram_info),
            ("python_worker_ready", JsonValue::from(py_ok)),
            ("shards_verified", JsonValue::from(loaded)),
        ]))
    }

    pub fn tool_scan(&mut self, args: &JsonValue) -> Result<JsonValue, String> {
        self.ensure_loaded()?;
        let target = args.get_str("target").unwrap_or("embed");
        let top_k = args.get_usize("top_k").unwrap_or(10).clamp(1, 100);
        let nprobe = args.get_usize("nprobe").unwrap_or(16).clamp(1, 256);
        let rerank_k = args.get_usize("rerank_k").unwrap_or(64).clamp(top_k, 512);
        let cold = args.get_bool("cold").unwrap_or(false);

        // Query can be specified either by `query_row_id` (read from shard) or `query_vector` (5120 finite f32s)
        let query: Vec<f32> = if let Some(arr) = args.get_array("query_vector") {
            if arr.len() != RABITQ_DIM {
                return Err(format!("query_vector must have len {}", RABITQ_DIM));
            }
            let mut vec = Vec::with_capacity(RABITQ_DIM);
            for (idx, v) in arr.iter().enumerate() {
                let f = v
                    .as_f64()
                    .ok_or_else(|| format!("query_vector[{}] must be numeric", idx))?;
                if !f.is_finite() {
                    return Err(format!("query_vector[{}] must be finite", idx));
                }
                vec.push(f as f32);
            }
            vec
        } else if let Some(qid_raw) = args.get_u64("query_row_id") {
            let qid = u32::try_from(qid_raw)
                .map_err(|_| format!("query_row_id {} out of u32 range", qid_raw))?;
            let src = args.get_str("query_source").unwrap_or(target);
            match src {
                "embed" => self.read_bf16_row("embed.weight", qid)?,
                "head" => self.read_bf16_row("head.weight", qid)?,
                "experts" => self.read_expert_gate_row(qid)?,
                _ => return Err(format!("unknown query_source '{}'", src)),
            }
        } else {
            return Err("provide either 'query_row_id' or 'query_vector'".to_owned());
        };

        if cold {
            for f in self.shard_files.values() {
                let _ = advise_dontneed(f, 0, 0);
            }
        }

        let proc_before = ProcIoSnapshot::read_current();
        let bytes_before = self.io.logical_bytes();
        let t0 = Instant::now();

        let (cands, scanned) = {
            let wf = self.widx.as_ref().unwrap();
            let block = match target {
                "embed" => wf.rabitq_embed.as_ref(),
                "head" => wf.rabitq_head.as_ref(),
                "experts" => wf.rabitq_experts.as_ref(),
                _ => return Err(format!("unknown target '{}' (embed|head|experts)", target)),
            }
            .ok_or_else(|| format!("target '{}' not present in .widx", target))?;
            block.scan(&query, nprobe, rerank_k, true)
        };
        let scan_ms = t0.elapsed().as_secs_f64() * 1000.0;

        // Exact BF16 pread rescoring of top-R candidates
        let q_norm = query
            .iter()
            .map(|&v| (v as f64) * (v as f64))
            .sum::<f64>()
            .sqrt() as f32;
        let t_rescore = Instant::now();
        let mut rescored: Vec<(u32, f32, f32)> = Vec::with_capacity(cands.len());
        for c in &cands {
            let row = match target {
                "embed" => self.read_bf16_row("embed.weight", c.row_id)?,
                "head" => self.read_bf16_row("head.weight", c.row_id)?,
                "experts" => self.read_expert_gate_row(c.row_id)?,
                _ => unreachable!(),
            };
            let mut dot = 0.0f64;
            let mut rn_sq = 0.0f64;
            for (&a, &b) in query.iter().zip(&row) {
                dot += (a as f64) * (b as f64);
                rn_sq += (b as f64) * (b as f64);
            }
            let cos = if q_norm > 1e-12 && rn_sq > 1e-24 {
                (dot / ((q_norm as f64) * rn_sq.sqrt())) as f32
            } else {
                0.0
            };
            rescored.push((c.row_id, cos, c.approx_score));
        }
        rescored.sort_by(|a, b| b.1.total_cmp(&a.1));
        rescored.truncate(top_k);
        let rescore_ms = t_rescore.elapsed().as_secs_f64() * 1000.0;
        let total_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let logical_bytes = self.io.logical_bytes() - bytes_before;
        let proc_delta = ProcIoSnapshot::read_current().delta_since(proc_before);

        let hits: Vec<JsonValue> = rescored
            .into_iter()
            .map(|(id, exact_cos, approx_cos)| {
                if target == "experts" {
                    JsonValue::object([
                        ("id", JsonValue::from(id)),
                        ("layer", JsonValue::from(id / 384)),
                        ("expert_id", JsonValue::from(id % 384)),
                        ("exact_cosine", JsonValue::from(exact_cos)),
                        ("approx_cosine", JsonValue::from(approx_cos)),
                    ])
                } else {
                    JsonValue::object([
                        ("row_id", JsonValue::from(id)),
                        ("exact_cosine", JsonValue::from(exact_cos)),
                        ("approx_cosine", JsonValue::from(approx_cos)),
                    ])
                }
            })
            .collect();

        Ok(JsonValue::object([
            ("target", JsonValue::from(target)),
            ("nprobe", JsonValue::from(nprobe)),
            ("rerank_k", JsonValue::from(rerank_k)),
            ("scanned_entries", JsonValue::from(scanned)),
            ("scan_ms", JsonValue::from(scan_ms)),
            ("rescore_ms", JsonValue::from(rescore_ms)),
            ("total_ms", JsonValue::from(total_ms)),
            ("logical_read_bytes", JsonValue::from(logical_bytes)),
            ("proc_io_read_bytes", JsonValue::from(proc_delta.read_bytes)),
            ("hits", JsonValue::array(hits)),
        ]))
    }

    pub fn tool_engram(&mut self, args: &JsonValue) -> Result<JsonValue, String> {
        self.ensure_loaded()?;
        let layer_raw = args.get_u64("layer_id").unwrap_or(1);
        let layer_id = u32::try_from(layer_raw)
            .map_err(|_| format!("layer_id {} out of range", layer_raw))?;
        let salt_shift = args.get_bool("salt_shift").unwrap_or(false);
        let cold = args.get_bool("cold").unwrap_or(false);
        let token_arr = args
            .get_array("token_ids")
            .ok_or_else(|| "missing required integer array 'token_ids'".to_owned())?;
        if token_arr.is_empty() || token_arr.len() > 256 {
            return Err("token_ids length must be in 1..=256".to_owned());
        }
        let mut token_ids = Vec::with_capacity(token_arr.len());
        for v in token_arr {
            let id = v
                .as_i64()
                .ok_or_else(|| "token_ids must contain integers".to_owned())?;
            let id_u32 = u32::try_from(id)
                .map_err(|_| format!("token_id {} out of u32 range", id))?;
            token_ids.push(id_u32);
        }

        let wf = self.widx.as_ref().unwrap();
        let em = wf
            .engram_meta
            .as_ref()
            .ok_or_else(|| "ENGRAM_HASH_META not present in .widx".to_owned())?;
        let layer_meta = em.layer(layer_id)?.clone();
        let hashed = em.hash_sequence(&token_ids, layer_id, salt_shift)?;
        let flat_rows: Vec<u64> = hashed.iter().flat_map(|r| r.iter().copied()).collect();

        let shard_file = self
            .shard_files
            .get(&layer_meta.shard_id)
            .ok_or_else(|| format!("engram shard {} not open", layer_meta.shard_id))?;

        if cold {
            let _ = advise_dontneed(shard_file, 0, 0);
            if let Some(ref store) = self.engram_store {
                if let Some(ref slab) = store.l2_slab {
                    let _ = slab.drop_page_cache();
                }
            }
            // Reset L1 RAM cache on explicit cold test
            let l2 = Some(self.optane_slab_path.as_path());
            if let Ok(fresh) = EngramStore::new(262_144, l2, 4_000_000) {
                self.engram_store = Some(fresh);
            }
        }

        let proc_before = ProcIoSnapshot::read_current();
        let t0 = Instant::now();
        let store = self.engram_store.as_mut().unwrap();
        let (rows_map, stats) = store
            .fetch_batch(&layer_meta, shard_file, &flat_rows)
            .map_err(|e| e.to_string())?;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let proc_delta = ProcIoSnapshot::read_current().delta_since(proc_before);

        // Compute deterministic payload checksum summary (no huge binary dump in JSON)
        let mut nonzero_bytes = 0u64;
        for row in rows_map.values() {
            nonzero_bytes += row.iter().filter(|&&b| b != 0).count() as u64;
        }

        Ok(JsonValue::object([
            ("layer_id", JsonValue::from(layer_id)),
            ("salt_shift", JsonValue::from(salt_shift)),
            ("seq_len", JsonValue::from(token_ids.len())),
            ("total_lookups", JsonValue::from(stats.total_lookups)),
            ("unique_rows", JsonValue::from(stats.unique_rows)),
            ("l1_ram_hits", JsonValue::from(stats.l1_ram_hits)),
            ("l2_slab_hits", JsonValue::from(stats.l2_slab_hits)),
            ("l3_hdd_misses", JsonValue::from(stats.l3_hdd_misses)),
            ("logical_read_bytes", JsonValue::from(stats.logical_bytes_read)),
            ("proc_io_read_bytes", JsonValue::from(proc_delta.read_bytes)),
            ("nonzero_payload_bytes", JsonValue::from(nonzero_bytes)),
            ("elapsed_ms", JsonValue::from(elapsed_ms)),
            (
                "sample_row_ids",
                JsonValue::array(
                    flat_rows
                        .iter()
                        .take(8)
                        .map(|&r| JsonValue::from(r))
                        .collect(),
                ),
            ),
        ]))
    }

    fn run_python_worker(&self, subcmd: &str, args: &JsonValue) -> Result<JsonValue, String> {
        if !self.python_bin.exists() {
            return Err(format!(
                "Python interpreter not found: {}",
                self.python_bin.display()
            ));
        }
        if !self.worker_script.exists() {
            return Err(format!(
                "CUDA worker script not found: {}",
                self.worker_script.display()
            ));
        }
        let payload = args.to_json_string();
        let output = Command::new(&self.python_bin)
            .arg(&self.worker_script)
            .arg(subcmd)
            .arg("--index")
            .arg(&self.index_path)
            .arg("--args-json")
            .arg(&payload)
            .env("WIDX_ROOT", &self.root)
            .current_dir(&self.root)
            .output()
            .map_err(|e| format!("failed to spawn python worker: {}", e))?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(format!(
                "python worker '{}' failed ({}): {}",
                subcmd,
                output.status,
                stderr.trim()
            ));
        }
        let stdout = String::from_utf8_lossy(&output.stdout);
        parse_json(stdout.trim()).map_err(|e| {
            format!(
                "invalid JSON from python worker: {} (raw: {})",
                e,
                &stdout.chars().take(400).collect::<String>()
            )
        })
    }

    pub fn call_tool(&mut self, name: &str, args: &JsonValue) -> Result<JsonValue, String> {
        match name {
            "weight_index_status" => self.tool_status(),
            "weight_index_scan" => self.tool_scan(args),
            "weight_index_engram" => self.tool_engram(args),
            "weight_index_route" => self.run_python_worker("route", args),
            "weight_index_bench" => self.run_python_worker("bench", args),
            _ => Err(format!("unknown tool '{}'", name)),
        }
    }
}

pub fn tools_list_json() -> JsonValue {
    JsonValue::array(vec![
        tool_schema(
            "weight_index_status",
            "Inspect verified DeepSeek-V4.1-Flash shards, .widx v1 fingerprint, Engram cache tiers, and CUDA worker health.",
            JsonValue::empty_object(),
            &[],
        ),
        tool_schema(
            "weight_index_scan",
            "RaBitQ 1-bit + IVF scan over static embed.weight, head.weight, or L0-L7 expert prototypes with exact BF16 pread rescoring.",
            JsonValue::object([
                ("target", prop("string", "Index target: embed | head | experts (default: embed)")),
                ("query_row_id", prop("integer", "Row ID from query_source to use as query vector")),
                ("query_source", prop("string", "Source table for query_row_id: embed | head | experts")),
                ("top_k", prop("integer", "Number of exact rescored results to return (default: 10)")),
                ("nprobe", prop("integer", "IVF clusters to probe (default: 16)")),
                ("rerank_k", prop("integer", "Shortlist size for exact BF16 pread rescoring (default: 64)")),
                ("cold", prop("boolean", "Issue POSIX_FADV_DONTNEED before scan (default: false)")),
            ]),
            &[],
        ),
        tool_schema(
            "weight_index_engram",
            "Deterministic O(1) N-gram hash lookup over L1/L14 Engram static tables with L1 RAM + L2 Optane/NVMe fused 264B cache and elevator-sorted HDD batch pread.",
            JsonValue::object([
                ("token_ids", prop("array", "Sequence of DeepSeek token IDs (1..256 integers)")),
                ("layer_id", prop("integer", "Engram layer ID: 1 or 14 (default: 1)")),
                ("salt_shift", prop("boolean", "Anti-Potemkin Control #3: half-prime bucket shift (default: false)")),
                ("cold", prop("boolean", "Drop page cache & reset L1 RAM before lookup (default: false)")),
            ]),
            &["token_ids"],
        ),
        tool_schema(
            "weight_index_route",
            "Run L0..L_max partial DeepSeek execution with 3-tier MoE SLRU cache, L1 Engram fusion, and selectable routing/prefetch policy on a CUDA host.",
            JsonValue::object([
                ("text", prop("string", "Input text (general prose or code, non-translation)")),
                ("policy", prop("string", "exact_oracle | slru | lru | pregate | swarm | solo | random | permuted | salt_shift")),
                ("max_layer", prop("integer", "Last layer index to execute (0..7, default: 7)")),
                ("adaptive_k", prop("boolean", "Enable AdapMoE-style adaptive top-k budgeting (default: false)")),
                ("cold", prop("boolean", "Drop OS page cache and clear VRAM/RAM caches first (default: false)")),
            ]),
            &["text"],
        ),
        tool_schema(
            "weight_index_bench",
            "Execute reproducible cold/warm GPU benchmark & ablation suites (B0-B7, Controls #1-#6) and save JSON/CSV results.",
            JsonValue::object([
                ("suite", prop("string", "quick | full (default: quick)")),
                ("output_dir", prop("string", "Optional output directory for JSON/CSV artifacts")),
            ]),
            &[],
        ),
    ])
}

fn prop(ty: &str, desc: &str) -> JsonValue {
    JsonValue::object([
        ("type", JsonValue::from(ty)),
        ("description", JsonValue::from(desc)),
    ])
}

fn tool_schema(name: &str, desc: &str, properties: JsonValue, required: &[&str]) -> JsonValue {
    JsonValue::object([
        ("name", JsonValue::from(name)),
        ("description", JsonValue::from(desc)),
        (
            "inputSchema",
            JsonValue::object([
                ("type", JsonValue::from("object")),
                ("properties", properties),
                (
                    "required",
                    JsonValue::array(required.iter().map(|&s| JsonValue::from(s)).collect()),
                ),
            ]),
        ),
    ])
}

fn rpc_result(id: JsonValue, result: JsonValue) -> JsonValue {
    JsonValue::object([
        ("jsonrpc", JsonValue::from("2.0")),
        ("id", id),
        ("result", result),
    ])
}

fn rpc_error(id: JsonValue, code: i64, message: &str) -> JsonValue {
    JsonValue::object([
        ("jsonrpc", JsonValue::from("2.0")),
        ("id", id),
        (
            "error",
            JsonValue::object([
                ("code", JsonValue::from(code)),
                ("message", JsonValue::from(message)),
            ]),
        ),
    ])
}

pub fn serve_stdio(state: &mut RuntimeState) -> io::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = BufReader::new(stdin.lock());
    let mut out = stdout.lock();
    let mut line = String::new();

    loop {
        line.clear();
        let n = (&mut reader)
            .take((MAX_RPC_LINE_BYTES as u64) + 1)
            .read_line(&mut line)?;
        if n == 0 {
            break;
        }
        if line.len() > MAX_RPC_LINE_BYTES {
            // Drain remainder of oversized line until newline/EOF
            let mut drain = [0u8; 4096];
            if !line.ends_with('\n') {
                loop {
                    let m = reader.read(&mut drain)?;
                    if m == 0 || drain[..m].contains(&b'\n') {
                        break;
                    }
                }
            }
            let err = rpc_error(JsonValue::Null, -32600, "request line exceeds max bytes");
            writeln!(out, "{}", err.to_json_string())?;
            out.flush()?;
            continue;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let req = match parse_json(trimmed) {
            Ok(v) => v,
            Err(e) => {
                let err = rpc_error(JsonValue::Null, -32700, &format!("parse error: {}", e));
                writeln!(out, "{}", err.to_json_string())?;
                out.flush()?;
                continue;
            }
        };
        let id = req.get("id").cloned().unwrap_or(JsonValue::Null);
        let is_notification = req.get("id").is_none();
        let method = req.get_str("method").unwrap_or("");

        let resp = match method {
            "initialize" => rpc_result(
                id,
                JsonValue::object([
                    ("protocolVersion", JsonValue::from(PROTOCOL_VERSION)),
                    (
                        "capabilities",
                        JsonValue::object([("tools", JsonValue::empty_object())]),
                    ),
                    (
                        "serverInfo",
                        JsonValue::object([
                            ("name", JsonValue::from("minidora-weight-index")),
                            ("version", JsonValue::from(env!("CARGO_PKG_VERSION"))),
                        ]),
                    ),
                ]),
            ),
            "notifications/initialized" | "initialized" => {
                continue;
            }
            "ping" => rpc_result(id, JsonValue::empty_object()),
            "tools/list" => rpc_result(
                id,
                JsonValue::object([("tools", tools_list_json())]),
            ),
            "tools/call" => {
                let params = req.get("params").cloned().unwrap_or(JsonValue::empty_object());
                let tool_name = params.get_str("name").unwrap_or("");
                let tool_args = params
                    .get("arguments")
                    .cloned()
                    .unwrap_or(JsonValue::empty_object());
                match state.call_tool(tool_name, &tool_args) {
                    Ok(val) => rpc_result(
                        id,
                        JsonValue::object([
                            (
                                "content",
                                JsonValue::array(vec![JsonValue::object([
                                    ("type", JsonValue::from("text")),
                                    ("text", JsonValue::from(val.to_json_string())),
                                ])]),
                            ),
                            ("isError", JsonValue::from(false)),
                        ]),
                    ),
                    Err(e) => rpc_result(
                        id,
                        JsonValue::object([
                            (
                                "content",
                                JsonValue::array(vec![JsonValue::object([
                                    ("type", JsonValue::from("text")),
                                    ("text", JsonValue::from(e)),
                                ])]),
                            ),
                            ("isError", JsonValue::from(true)),
                        ]),
                    ),
                }
            }
            _ => {
                if is_notification {
                    continue;
                }
                rpc_error(id, -32601, &format!("method not found: {}", method))
            }
        };

        if !is_notification {
            writeln!(out, "{}", resp.to_json_string())?;
            out.flush()?;
        }
    }
    Ok(())
}

pub fn default_root() -> PathBuf {
    if let Ok(r) = std::env::var("WIDX_ROOT") {
        return PathBuf::from(r);
    }
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}
