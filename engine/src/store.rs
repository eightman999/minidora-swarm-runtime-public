//! Embedded Babelea v0.2.0 knowledge & conversational memory store.
//!
//! Hardening applied per architecture review:
//! - Always binds `.bwal` + `.btomb` + canonicalized anchor path.
//! - Separate per-topic `.bpack` files prevent uncompacted delta facet leaks.
//! - Dedicated `memory.bpack` for WAL-backed session turns & auto-superseding facts.
//! - Emits all 64-bit `FactId` values strictly as decimal strings.
//! - Caps `top_k <= 64` and `budget_tokens <= 4096` for safe SSH stdio framing.
//! - Verifies raw Imozuru `sources/` file SHA-256 on citation lookup.

use crate::json::JsonValue;
use crate::safety::{sha256_hex, utc_now, validate_slug, validate_source_filename};
use babelea::fact::FactId;
use babelea::federated::{FederatedMount, PackDomain};
use babelea::overlay::{OverlayEngine, OverlayStats};
use babelea::serialize::evidence_frame::{EvidenceCandidate, EvidenceFrame, TrustTier};
use babelea::serialize::subclaim_repair::{RepairMode, SubClaimRepair};
use babelea::tokenizer::{O200kTokenizer, Tokenizer};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

pub const MAX_TOP_K: usize = 64;
pub const MAX_BUDGET_TOKENS: usize = 4096;
pub const AUTO_COMPACT_THRESHOLD: usize = 1024;
const CHUNK_MAX_LINES: usize = 10;
const CHUNK_MAX_CHARS: usize = 500;

pub struct BabeleaHub {
    pub root: PathBuf,
    pub research_root: PathBuf,
    tok: O200kTokenizer,
    memory: OverlayEngine,
    topics: BTreeMap<String, OverlayEngine>,
}

impl BabeleaHub {
    pub fn open(babelea_root: PathBuf, research_root: PathBuf) -> Result<Self, String> {
        fs::create_dir_all(babelea_root.join("topics")).map_err(|e| e.to_string())?;
        let canon_root = fs::canonicalize(&babelea_root).unwrap_or(babelea_root);
        let tok = O200kTokenizer::new();
        let mem_bpack = canon_root.join("memory.bpack");
        let memory = open_bound_engine(&mem_bpack, &tok)?;

        Ok(Self {
            root: canon_root,
            research_root,
            tok,
            memory,
            topics: BTreeMap::new(),
        })
    }

    pub fn list_topic_packs(&self) -> Vec<String> {
        let dir = self.root.join("topics");
        let Ok(rd) = fs::read_dir(&dir) else {
            return Vec::new();
        };
        let mut names = Vec::new();
        for entry in rd.flatten() {
            let p = entry.path();
            if p.extension().and_then(|s| s.to_str()) == Some("bpack") {
                if let Some(stem) = p.file_stem().and_then(|s| s.to_str()) {
                    // Ignore internal shard files like `<topic>.s0001.bpack`.
                    if !stem.contains('.') {
                        names.push(stem.to_owned());
                    }
                }
            }
        }
        names.sort();
        names
    }

    pub fn stats_json(&mut self) -> JsonValue {
        let _ = self.memory.sync_external_changes(&self.tok);
        let ms = self.memory.stats();
        let topic_names = self.list_topic_packs();
        let mut topic_stats = Vec::new();
        for name in &topic_names {
            if let Ok(eng) = self.ensure_topic_engine(name) {
                let s = eng.stats();
                topic_stats.push(JsonValue::object([
                    ("topic", JsonValue::from(name.as_str())),
                    ("live_facts", JsonValue::from(s.total_live)),
                    ("base_live", JsonValue::from(s.base_live)),
                    ("delta_facts", JsonValue::from(s.delta_facts)),
                ]));
            }
        }
        JsonValue::object([
            ("root", JsonValue::from(self.root.display().to_string())),
            ("memory", overlay_stats_json(&ms)),
            ("topics", JsonValue::array(topic_stats)),
        ])
    }

    fn ensure_topic_engine(&mut self, topic: &str) -> Result<&mut OverlayEngine, String> {
        let slug = validate_slug(topic, "topic")?;
        if !self.topics.contains_key(&slug) {
            let bpack = self.root.join("topics").join(format!("{slug}.bpack"));
            let eng = open_bound_engine(&bpack, &self.tok)?;
            self.topics.insert(slug.clone(), eng);
        }
        let eng = self.topics.get_mut(&slug).unwrap();
        let _ = eng.sync_external_changes(&self.tok);
        Ok(eng)
    }

    /// Chunk an immutable raw Imozuru `sources/<file>` on exact line boundaries and ingest into
    /// the topic's `.bpack` + `.bwal` without summarizing or modifying raw text.
    pub fn ingest_raw_source_file(
        &mut self,
        topic: &str,
        file: &str,
        source_tag: &str,
        url: &str,
    ) -> Result<JsonValue, String> {
        let slug = validate_slug(topic, "topic")?;
        let rel = file.strip_prefix("sources/").unwrap_or(file);
        let safe_file = validate_source_filename(rel)?;
        let raw_path = self.research_root.join(&slug).join("sources").join(&safe_file);
        let raw_bytes = fs::read(&raw_path)
            .map_err(|e| format!("failed to read {}: {e}", raw_path.display()))?;
        let file_sha = sha256_hex(&raw_bytes);
        let short_sha = &file_sha[..12];
        let text = String::from_utf8(raw_bytes)
            .map_err(|_| format!("source file {} is not valid UTF-8", safe_file))?;

        let chunks = chunk_lines(&text, CHUNK_MAX_LINES, CHUNK_MAX_CHARS);
        if chunks.is_empty() {
            return Err("source file is empty".to_owned());
        }

        let bpack = self.root.join("topics").join(format!("{slug}.bpack"));
        if !self.topics.contains_key(&slug) {
            let eng = open_bound_engine(&bpack, &self.tok)?;
            self.topics.insert(slug.clone(), eng);
        }
        let eng = self.topics.get_mut(&slug).unwrap();
        let _ = eng.sync_external_changes(&self.tok);

        let mut all_ids: Vec<String> = Vec::new();
        let mut chunk_meta = Vec::new();
        for (line_start, line_end, body) in &chunks {
            let title = format!(
                "src:{safe_file}:L{line_start}-L{line_end}|tag:{source_tag}|sha:{short_sha}|url:{url}"
            );
            let tagged_body = format!("[src:{safe_file}:L{line_start}-L{line_end}|tag:{source_tag}|sha:{short_sha}]\n{body}");
            let ids = eng
                .upsert_fact(&self.tok, &tagged_body, &slug, Some(&title), Vec::new(), None)
                .map_err(|e| format!("babelea ingest failed: {e}"))?;
            let id_strs: Vec<String> = ids.iter().map(|f| f.to_string()).collect();
            chunk_meta.push(JsonValue::object([
                ("line_start", JsonValue::from(*line_start)),
                ("line_end", JsonValue::from(*line_end)),
                (
                    "fact_ids",
                    JsonValue::array(id_strs.iter().cloned().map(JsonValue::from).collect()),
                ),
            ]));
            all_ids.extend(id_strs);
        }

        let stats = eng.stats();
        Ok(JsonValue::object([
            ("topic", JsonValue::from(slug)),
            ("source_file", JsonValue::from(format!("sources/{safe_file}"))),
            ("file_sha256", JsonValue::from(file_sha)),
            ("chunks_ingested", JsonValue::from(chunks.len())),
            ("facts_created", JsonValue::from(all_ids.len())),
            (
                "fact_ids",
                JsonValue::array(all_ids.into_iter().map(JsonValue::from).collect()),
            ),
            ("chunks", JsonValue::array(chunk_meta)),
            ("store_stats", overlay_stats_json(&stats)),
        ]))
    }

    /// Direct fact upsert (with optional supersede/auto_supersede) into a topic or memory pack.
    pub fn upsert_fact(
        &mut self,
        topic: Option<&str>,
        text: &str,
        title: Option<&str>,
        supersede_fact_id: Option<u64>,
        auto_supersede: bool,
    ) -> Result<JsonValue, String> {
        let pack_name = topic.unwrap_or("memory");
        let (ids, superseded) = if let Some(t) = topic {
            let slug = validate_slug(t, "topic")?;
            let bpack = self.root.join("topics").join(format!("{slug}.bpack"));
            if !self.topics.contains_key(&slug) {
                let eng = open_bound_engine(&bpack, &self.tok)?;
                self.topics.insert(slug.clone(), eng);
            }
            let eng = self.topics.get_mut(&slug).unwrap();
            let _ = eng.sync_external_changes(&self.tok);
            upsert_into(eng, &self.tok, text, &slug, title, supersede_fact_id, auto_supersede)?
        } else {
            let _ = self.memory.sync_external_changes(&self.tok);
            upsert_into(
                &mut self.memory,
                &self.tok,
                text,
                "memory",
                title,
                supersede_fact_id,
                auto_supersede,
            )?
        };
        Ok(JsonValue::object([
            ("pack", JsonValue::from(pack_name)),
            (
                "fact_ids",
                JsonValue::array(ids.into_iter().map(|f| JsonValue::from(f.to_string())).collect()),
            ),
            (
                "superseded_ids",
                JsonValue::array(
                    superseded
                        .into_iter()
                        .map(|f| JsonValue::from(f.to_string()))
                        .collect(),
                ),
            ),
        ]))
    }

    pub fn tombstone_fact(&mut self, topic: Option<&str>, fact_id: u64) -> Result<JsonValue, String> {
        let removed = if let Some(t) = topic {
            let slug = validate_slug(t, "topic")?;
            let bpack = self.root.join("topics").join(format!("{slug}.bpack"));
            if !self.topics.contains_key(&slug) {
                let eng = open_bound_engine(&bpack, &self.tok)?;
                self.topics.insert(slug.clone(), eng);
            }
            let eng = self.topics.get_mut(&slug).unwrap();
            eng.tombstone_fact_synced(&self.tok, fact_id)
                .map_err(|e| e.to_string())?
        } else {
            self.memory
                .tombstone_fact_synced(&self.tok, fact_id)
                .map_err(|e| e.to_string())?
        };
        Ok(JsonValue::object([
            ("fact_id", JsonValue::from(fact_id.to_string())),
            ("tombstoned", JsonValue::from(removed)),
        ]))
    }

    /// Deterministic query across a single topic OR federated across all topics + memory.
    pub fn query(
        &mut self,
        query: &str,
        topic: Option<&str>,
        anchors: &[String],
        top_k: usize,
        budget_tokens: usize,
        include_memory: bool,
    ) -> Result<JsonValue, String> {
        let top_k = top_k.clamp(1, MAX_TOP_K);
        let budget = budget_tokens.clamp(16, MAX_BUDGET_TOKENS);

        if let Some(t) = topic {
            let slug = validate_slug(t, "topic")?;
            let bpack = self.root.join("topics").join(format!("{slug}.bpack"));
            if !self.topics.contains_key(&slug) {
                if !bpack.exists() {
                    return Err(format!("topic pack '{slug}' does not exist yet"));
                }
                let eng = open_bound_engine(&bpack, &self.tok)?;
                self.topics.insert(slug.clone(), eng);
            }
            let eng = self.topics.get_mut(&slug).unwrap();
            let _ = eng.sync_external_changes(&self.tok);
            let (hits, stats) = eng.search(&self.tok, query, anchors, None, top_k);
            let packed = eng.pack_hits(&self.tok, &hits, budget, 0.0, stats);
            let mut hit_rows = Vec::with_capacity(packed.hits.len());
            for h in &packed.hits {
                let text = eng.hit_text(&self.tok, h);
                let verification = verify_raw_provenance(&self.research_root, &slug, &text);
                hit_rows.push(JsonValue::object([
                    ("fact_id", JsonValue::from(h.fact_id.to_string())),
                    ("topic", JsonValue::from(slug.as_str())),
                    ("score", JsonValue::from(h.score)),
                    ("anchor_matched", JsonValue::from(h.anchor_matched)),
                    ("verification", JsonValue::from(verification)),
                    ("text", JsonValue::from(text)),
                ]));
            }
            return Ok(JsonValue::object([
                ("mode", JsonValue::from("topic")),
                ("topic", JsonValue::from(slug)),
                ("total_tokens", JsonValue::from(packed.total_tokens)),
                ("budget_tokens", JsonValue::from(budget)),
                ("hit_count", JsonValue::from(hit_rows.len())),
                ("hits", JsonValue::array(hit_rows)),
                ("pack_text", JsonValue::from(packed.text)),
            ]));
        }

        // Federated query across all persisted topic packs (+ optional memory pack).
        let mut fed = FederatedMount::new();
        let topic_names = self.list_topic_packs();
        for name in &topic_names {
            let bpack = self.root.join("topics").join(format!("{name}.bpack"));
            let btomb = bpack.with_extension("btomb");
            let bwal = bpack.with_extension("bwal");
            if let Ok(eng) = OverlayEngine::open_or_create_with_wal(
                &bpack,
                Some(&btomb),
                Some(&bwal),
                &self.tok,
            ) {
                fed.mount(name.as_str(), PackDomain::Knowledge, eng);
            }
        }
        if include_memory {
            let mem_bpack = self.root.join("memory.bpack");
            let mem_tomb = mem_bpack.with_extension("btomb");
            let mem_wal = mem_bpack.with_extension("bwal");
            if let Ok(eng) = OverlayEngine::open_or_create_with_wal(
                &mem_bpack,
                Some(&mem_tomb),
                Some(&mem_wal),
                &self.tok,
            ) {
                fed.mount("memory", PackDomain::Memory, eng);
            }
        }
        let packed = fed.pack_dedup_default(&self.tok, query, anchors, budget, top_k);
        let mut hit_rows = Vec::with_capacity(packed.hits.len());
        for fh in &packed.hits {
            let text = self.tok.decode(&fh.tokens);
            let verification = if fh.mount_name == "memory" {
                "session_memory"
            } else {
                verify_raw_provenance(&self.research_root, &fh.mount_name, &text)
            };
            hit_rows.push(JsonValue::object([
                ("fact_id", JsonValue::from(fh.hit.fact_id.to_string())),
                ("mount", JsonValue::from(fh.mount_name.as_str())),
                ("score", JsonValue::from(fh.routed_score)),
                ("verification", JsonValue::from(verification)),
                ("text", JsonValue::from(text)),
            ]));
        }
        Ok(JsonValue::object([
            ("mode", JsonValue::from("federated")),
            ("mounted_topics", JsonValue::from(topic_names.len())),
            ("total_tokens", JsonValue::from(packed.total_tokens)),
            ("budget_tokens", JsonValue::from(budget)),
            ("hit_count", JsonValue::from(hit_rows.len())),
            ("hits", JsonValue::array(hit_rows)),
            ("pack_text", JsonValue::from(packed.text)),
        ]))
    }

    /// WAL-backed conversational memory turn + optional auto-superseding fact + hybrid recall.
    pub fn memory_turn(
        &mut self,
        action: &str,
        session_id: &str,
        turn_id: Option<&str>,
        text: Option<&str>,
        query: Option<&str>,
        budget_tokens: usize,
        memory_ratio: f64,
        auto_supersede: bool,
    ) -> Result<JsonValue, String> {
        let _ = self.memory.sync_external_changes(&self.tok);
        let (_, today) = utc_now();
        let budget = budget_tokens.clamp(32, MAX_BUDGET_TOKENS);

        match action {
            "append" => {
                let body = text.ok_or_else(|| "text is required for action=append".to_owned())?;
                let tid = turn_id
                    .map(ToOwned::to_owned)
                    .unwrap_or_else(|| format!("t{}", self.memory.total_memory_turns() + 1));
                let stored_tokens = self
                    .memory
                    .append_memory_turn(&self.tok, session_id, tid.as_str(), i64::from(today), body)
                    .map_err(|e| format!("append_memory_turn failed: {e}"))?;
                let (fact_ids, superseded_ids) = if auto_supersede {
                    self.memory
                        .upsert_fact_auto_supersede(
                            &self.tok,
                            body,
                            "memory",
                            Some(session_id),
                            Vec::new(),
                        )
                        .map_err(|e| format!("upsert_fact_auto_supersede failed: {e}"))?
                } else {
                    (Vec::new(), Vec::new())
                };
                let stats = self.memory.stats();
                Ok(JsonValue::object([
                    ("action", JsonValue::from("append")),
                    ("session_id", JsonValue::from(session_id)),
                    ("turn_id", JsonValue::from(tid)),
                    ("day", JsonValue::from(u64::from(today))),
                    ("stored_tokens", JsonValue::from(stored_tokens)),
                    (
                        "fact_ids",
                        JsonValue::array(
                            fact_ids
                                .into_iter()
                                .map(|f| JsonValue::from(f.to_string()))
                                .collect(),
                        ),
                    ),
                    (
                        "superseded_ids",
                        JsonValue::array(
                            superseded_ids
                                .into_iter()
                                .map(|f| JsonValue::from(f.to_string()))
                                .collect(),
                        ),
                    ),
                    ("stats", overlay_stats_json(&stats)),
                ]))
            }
            "recall" => {
                let q = query
                    .or(text)
                    .ok_or_else(|| "query is required for action=recall".to_owned())?;
                let hp = self.memory.hybrid_pack(
                    &self.tok,
                    q,
                    Some(i64::from(today)),
                    &[],
                    None,
                    budget,
                    memory_ratio.clamp(0.0, 1.0),
                );
                let mem_hits: Vec<JsonValue> = hp
                    .memory_pack
                    .hits
                    .iter()
                    .map(|h| {
                        JsonValue::object([
                            ("session_id", JsonValue::from(h.session_id.as_str())),
                            ("turn_id", JsonValue::from(h.turn_id.as_str())),
                            ("score", JsonValue::from(h.score)),
                            ("text", JsonValue::from(self.tok.decode(&h.excerpt_tokens))),
                        ])
                    })
                    .collect();
                let fact_hits: Vec<JsonValue> = hp
                    .knowledge_pack
                    .hits
                    .iter()
                    .map(|h| {
                        JsonValue::object([
                            ("fact_id", JsonValue::from(h.fact_id.to_string())),
                            ("score", JsonValue::from(h.score)),
                            ("text", JsonValue::from(self.memory.hit_text(&self.tok, h))),
                        ])
                    })
                    .collect();
                let packed_text = self.tok.decode(&hp.tokens);
                Ok(JsonValue::object([
                    ("action", JsonValue::from("recall")),
                    ("query", JsonValue::from(q)),
                    ("total_tokens", JsonValue::from(hp.total_tokens)),
                    ("budget_tokens", JsonValue::from(budget)),
                    ("memory_hits", JsonValue::array(mem_hits)),
                    ("fact_hits", JsonValue::array(fact_hits)),
                    ("pack_text", JsonValue::from(packed_text)),
                ]))
            }
            other => Err(format!("unknown memory action '{other}' (expected append|recall)")),
        }
    }

    /// Sub-500µs claim verification & repair powered by Babelea-preview's
    /// `EvidenceFrame` (Biba trust tiers) + `SubClaimRepair` (numeric/identifier/negation/L0 checks).
    pub fn verify_claims(
        &self,
        draft: &str,
        spans: &[(u32, String, String)],
        prune_only: bool,
    ) -> Result<JsonValue, String> {
        let (_, today) = utc_now();
        let mut candidates = Vec::with_capacity(spans.len());
        for (span_num, text, tier_str) in spans {
            let tokens = self.tok.encode_text(text);
            let mut c = EvidenceCandidate::new(*span_num, tokens, text.as_str());
            c.trust = parse_trust_tier(tier_str);
            candidates.push(c);
        }
        let frame = EvidenceFrame::resolve_as_of(candidates, Some(i64::from(today)));
        let dfa = SubClaimRepair::build_dfa_for_frame(&self.tok, &frame);
        let mode = if prune_only {
            RepairMode::PruneOnly
        } else {
            RepairMode::ReplaceWithBsrcOrPrune
        };
        let repairer = SubClaimRepair::new(&frame, &dfa).with_mode(mode);
        let report = repairer.verify_and_repair(draft);

        let clauses: Vec<JsonValue> = report
            .clauses
            .iter()
            .map(|c| {
                JsonValue::object([
                    ("original_text", JsonValue::from(c.original_text.as_str())),
                    (
                        "cited_span_ids",
                        JsonValue::array(
                            c.cited_span_ids
                                .iter()
                                .cloned()
                                .map(JsonValue::from)
                                .collect(),
                        ),
                    ),
                    (
                        "disposition",
                        JsonValue::from(format!("{:?}", c.disposition)),
                    ),
                    (
                        "violations",
                        JsonValue::array(
                            c.violations
                                .iter()
                                .map(|v| JsonValue::from(format!("{v:?}")))
                                .collect(),
                        ),
                    ),
                    (
                        "emitted_text",
                        c.emitted_text
                            .as_deref()
                            .map(JsonValue::from)
                            .unwrap_or(JsonValue::Null),
                    ),
                ])
            })
            .collect();

        Ok(JsonValue::object([
            ("clean", JsonValue::from(report.is_clean())),
            ("repaired_text", JsonValue::from(report.repaired_text)),
            ("preserved_count", JsonValue::from(report.preserved_count)),
            ("replaced_count", JsonValue::from(report.replaced_count)),
            ("prefixed_l0_count", JsonValue::from(report.prefixed_l0_count)),
            ("pruned_count", JsonValue::from(report.pruned_count)),
            ("clauses", JsonValue::array(clauses)),
        ]))
    }
}

fn parse_trust_tier(s: &str) -> TrustTier {
    match s.trim() {
        "L3" | "L3Sovereign" | "sovereign" => TrustTier::L3Sovereign,
        "L2" | "L2Verified" | "verified" | "公式" => TrustTier::L2Verified,
        "L1" | "L1Corroborated" | "corroborated" | "論文" | "本人" => TrustTier::L1Corroborated,
        _ => TrustTier::L0Unverified,
    }
}

fn open_bound_engine(bpack_path: &Path, tok: &O200kTokenizer) -> Result<OverlayEngine, String> {
    let btomb = bpack_path.with_extension("btomb");
    let bwal = bpack_path.with_extension("bwal");
    let mut eng = OverlayEngine::open_or_create_with_wal(
        bpack_path,
        Some(&btomb),
        Some(&bwal),
        tok,
    )
    .map_err(|e| format!("failed to open babelea store: {e}"))?;
    let canon = fs::canonicalize(bpack_path).unwrap_or_else(|_| bpack_path.to_path_buf());
    eng.set_auto_compact(AUTO_COMPACT_THRESHOLD, canon);
    Ok(eng)
}

fn upsert_into(
    eng: &mut OverlayEngine,
    tok: &O200kTokenizer,
    text: &str,
    pack: &str,
    title: Option<&str>,
    supersede_fact_id: Option<u64>,
    auto_supersede: bool,
) -> Result<(Vec<FactId>, Vec<FactId>), String> {
    if auto_supersede {
        eng.upsert_fact_auto_supersede(tok, text, pack, title, Vec::new())
            .map_err(|e| format!("upsert_fact_auto_supersede failed: {e}"))
    } else {
        let ids = eng
            .upsert_fact(
                tok,
                text,
                pack,
                title,
                Vec::new(),
                supersede_fact_id,
            )
            .map_err(|e| format!("upsert_fact failed: {e}"))?;
        Ok((ids, Vec::new()))
    }
}

fn overlay_stats_json(s: &OverlayStats) -> JsonValue {
    JsonValue::object([
        ("base_facts", JsonValue::from(u64::from(s.base_facts))),
        ("base_dead", JsonValue::from(s.base_dead)),
        ("base_live", JsonValue::from(s.base_live)),
        ("delta_facts", JsonValue::from(s.delta_facts)),
        ("total_live", JsonValue::from(s.total_live)),
        ("memory_turns", JsonValue::from(s.memory_turns)),
    ])
}

/// Split raw text strictly on line boundaries (`1`-based inclusive line ranges).
fn chunk_lines(text: &str, max_lines: usize, max_chars: usize) -> Vec<(usize, usize, String)> {
    let lines: Vec<&str> = text.lines().collect();
    let mut chunks = Vec::new();
    let mut idx = 0usize;
    while idx < lines.len() {
        let start = idx;
        let mut buf = String::new();
        let mut count = 0usize;
        while idx < lines.len() && count < max_lines {
            let line = lines[idx];
            if count > 0 && buf.chars().count() + line.chars().count() + 1 > max_chars {
                break;
            }
            if count > 0 {
                buf.push('\n');
            }
            buf.push_str(line);
            idx += 1;
            count += 1;
        }
        if !buf.trim().is_empty() {
            chunks.push((start + 1, idx, buf));
        }
    }
    chunks
}

/// If a Babelea hit carries `src:<file>:L<start>-L<end>|...|sha:<12hex>`, verify that the
/// immutable raw file still exists and its SHA-256 matches.
fn verify_raw_provenance(research_root: &Path, topic: &str, hit_text: &str) -> &'static str {
    let Some(pos) = hit_text.find("src:") else {
        return "unverified_cache";
    };
    let tail = &hit_text[pos + 4..];
    let Some((file_part, rest)) = tail.split_once(":L") else {
        return "unverified_cache";
    };
    let Ok(safe_file) = validate_source_filename(file_part) else {
        return "verification_failed";
    };
    let Some(sha_pos) = rest.find("|sha:") else {
        return "unverified_cache";
    };
    let expected_prefix = rest[sha_pos + 5..]
        .split(['|', '\n', ' ', ']'])
        .next()
        .unwrap_or("");
    if expected_prefix.len() < 8 {
        return "unverified_cache";
    }
    let path = research_root.join(topic).join("sources").join(safe_file);
    let Ok(bytes) = fs::read(&path) else {
        return "unverified_cache";
    };
    let actual = sha256_hex(&bytes);
    if actual.starts_with(expected_prefix) {
        "verified_exact"
    } else {
        "verification_failed"
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::imozuru::ImozuruWorkspace;

    #[test]
    fn ingest_query_and_memory_supersession_roundtrip() {
        let base = std::env::temp_dir().join(format!("babelea-hub-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let research = base.join("research");
        let bab = base.join("babelea");
        let ws = ImozuruWorkspace::new(research.clone());
        ws.init_topic("demo", "Test question", Some("Demo"), Some("demo"), &[])
            .unwrap();
        let body = "Minidora uses Babelea for deterministic token-space recall.\n"
            .repeat(25);
        ws.save_raw_source(
            "demo",
            "note",
            "https://example.org/demo",
            "https://example.org/demo",
            "Demo",
            &body,
            "test",
            false,
            true,
        )
        .unwrap();

        let mut hub = BabeleaHub::open(bab, research).unwrap();
        let ing = hub
            .ingest_raw_source_file("demo", "note.md", "本人", "https://example.org/demo")
            .unwrap();
        assert!(ing.get_usize("facts_created").unwrap() >= 1);

        let q = hub
            .query("deterministic token-space recall", Some("demo"), &[], 8, 512, false)
            .unwrap();
        assert!(q.get_usize("hit_count").unwrap() >= 1, "query={q}");
        let first_hit = &q.get("hits").unwrap().as_array().unwrap()[0];
        assert!(first_hit.get_str("fact_id").is_some());
        assert_eq!(first_hit.get_str("verification"), Some("verified_exact"));

        // Federated query across all topics
        let fq = hub
            .query("deterministic token-space recall", None, &[], 8, 512, false)
            .unwrap();
        assert!(fq.get_usize("hit_count").unwrap() >= 1, "fed={fq}");

        // Conversational memory with correction
        hub.memory_turn(
            "append",
            "s1",
            Some("t1"),
            Some("集合場所は駅の北口です。"),
            None,
            256,
            0.5,
            true,
        )
        .unwrap();
        hub.memory_turn(
            "append",
            "s1",
            Some("t2"),
            Some("変更：集合場所は駅の南口です。"),
            None,
            256,
            0.5,
            true,
        )
        .unwrap();
        let rec = hub
            .memory_turn("recall", "s1", None, None, Some("集合場所はどこ？"), 256, 0.5, false)
            .unwrap();
        assert!(rec.get_str("pack_text").unwrap().contains("南口"));

        // Babelea-preview SubClaimRepair verification
        let vc = hub
            .verify_claims(
                "Latency is 999ms [#s0].",
                &[(0, "Latency is 12ms in release builds.".to_owned(), "公式".to_owned())],
                false,
            )
            .unwrap();
        assert_eq!(vc.get_bool("clean"), Some(false), "vc={vc}");

        let _ = fs::remove_dir_all(&base);
    }
}
