//! Gradient-free deterministic auto-tuner (`babelea tune`) & high-resolution throughput
//! benchmark engine (`babelea bench`) — extracted and generalized from `Babelea-Minidora`.

use crate::bpack::{compile_to_bytes, Bpack, BsrcStore, BuildOptions};
use crate::fact::TokenId;
use crate::federated::{FederatedMount, PackDomain};
use crate::index::Index;
use crate::ingest::{ingest_raw_facts, RawFact};
use crate::memory::{MemoryConfig, MemoryIndex};
use crate::overlay::OverlayEngine;
use crate::pack::{
    assess_hit_confidence, ConfidenceReport, PackConfidence, INSUFFICIENT_EVIDENCE_SENTINEL,
};
use crate::serve::parse_json;
use crate::store::Store;
use crate::text_norm::{
    content_stems, submodular_marginal_gain, DedupSignature, DEFAULT_DEDUP_THRESHOLD,
};
use crate::tokenizer::Tokenizer;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::time::Instant;

#[derive(Clone, Debug, PartialEq)]
pub struct BpackTuningProfile {
    pub top_k: usize,
    pub coverage_weight: f64,
    pub saturation_gamma: f64,
    pub gain_length_exponent: f64,
    pub dedup_threshold: f64,
    pub u4_min_top_score: f64,
    pub u4_min_query_coverage: f64,
}

impl Default for BpackTuningProfile {
    fn default() -> Self {
        Self {
            top_k: 32,
            coverage_weight: 2.20,
            saturation_gamma: 0.30,
            gain_length_exponent: 0.25,
            dedup_threshold: DEFAULT_DEDUP_THRESHOLD,
            u4_min_top_score: 0.50,
            u4_min_query_coverage: 0.20,
        }
    }
}

fn json_as_f64(v: &crate::serve::JsonVal) -> Option<f64> {
    match v {
        crate::serve::JsonVal::Num(n) => Some(*n),
        crate::serve::JsonVal::UInt(u) => Some(*u as f64),
        crate::serve::JsonVal::Str(s) => s.parse::<f64>().ok(),
        _ => None,
    }
    .filter(|x| x.is_finite())
}

fn json_as_bool(v: &crate::serve::JsonVal) -> Option<bool> {
    match v {
        crate::serve::JsonVal::Bool(b) => Some(*b),
        crate::serve::JsonVal::Str(s) if s.eq_ignore_ascii_case("true") => Some(true),
        crate::serve::JsonVal::Str(s) if s.eq_ignore_ascii_case("false") => Some(false),
        _ => None,
    }
}

impl BpackTuningProfile {
    pub fn to_json_pretty(&self) -> String {
        format!(
            "{{\n  \"top_k\": {},\n  \"coverage_weight\": {:.4},\n  \"saturation_gamma\": {:.4},\n  \"gain_length_exponent\": {:.4},\n  \"dedup_threshold\": {:.4},\n  \"u4_min_top_score\": {:.4},\n  \"u4_min_query_coverage\": {:.4}\n}}\n",
            self.top_k,
            self.coverage_weight,
            self.saturation_gamma,
            self.gain_length_exponent,
            self.dedup_threshold,
            self.u4_min_top_score,
            self.u4_min_query_coverage,
        )
    }

    pub fn save_json(&self, path: &Path) -> Result<(), String> {
        std::fs::write(path, self.to_json_pretty())
            .map_err(|e| format!("failed to write {}: {e}", path.display()))
    }

    pub fn load_json(path: &Path) -> Result<Self, String> {
        let raw = std::fs::read_to_string(path)
            .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
        Self::from_json_str(&raw)
    }

    pub fn from_json_str(raw: &str) -> Result<Self, String> {
        let val = parse_json(raw).map_err(|e| format!("invalid tuning profile JSON: {e}"))?;
        let mut p = Self::default();
        if let Some(v) = val.get("top_k").and_then(|x| x.as_usize()) {
            p.top_k = v.clamp(1, 512);
        }
        if let Some(v) = val.get("coverage_weight").and_then(json_as_f64) {
            p.coverage_weight = v.clamp(0.0, 20.0);
        }
        if let Some(v) = val.get("saturation_gamma").and_then(json_as_f64) {
            p.saturation_gamma = v.clamp(0.01, 1.0);
        }
        if let Some(v) = val.get("gain_length_exponent").and_then(json_as_f64) {
            p.gain_length_exponent = v.clamp(0.0, 1.5);
        }
        if let Some(v) = val.get("dedup_threshold").and_then(json_as_f64) {
            p.dedup_threshold = v.clamp(0.50, 1.0);
        }
        if let Some(v) = val.get("u4_min_top_score").and_then(json_as_f64) {
            p.u4_min_top_score = v.clamp(0.0, 50.0);
        }
        if let Some(v) = val.get("u4_min_query_coverage").and_then(json_as_f64) {
            p.u4_min_query_coverage = v.clamp(0.0, 1.0);
        }
        Ok(p)
    }
}

#[derive(Clone, Debug)]
pub struct TunedPackOutput {
    pub tokens: Vec<TokenId>,
    pub text: String,
    pub hit_count: usize,
    pub confidence: ConfidenceReport,
    pub gated: bool,
}

#[allow(clippy::too_many_arguments)]
pub fn pack_bpack_with_profile<T: Tokenizer>(
    pack: &Bpack,
    tokenizer: &T,
    query: &str,
    budget_tokens: usize,
    facet_mask: Option<u64>,
    tombstone: Option<&crate::bpack::Tombstone>,
    bsrc: Option<&BsrcStore>,
    profile: &BpackTuningProfile,
    gate_insufficient: bool,
) -> TunedPackOutput {
    let q_tokens = tokenizer.encode_text(query);
    let (hits, _stats) =
        pack.search_block_max_wand(&q_tokens, facet_mask, tombstone, profile.top_k.max(1));

    if hits.is_empty() || budget_tokens == 0 {
        let conf = assess_hit_confidence(tokenizer, query, &[]);
        let text = if gate_insufficient {
            INSUFFICIENT_EVIDENCE_SENTINEL.to_string()
        } else {
            String::new()
        };
        return TunedPackOutput {
            tokens: Vec::new(),
            text,
            hit_count: 0,
            confidence: conf,
            gated: true,
        };
    }

    let q_stems: Vec<String> = {
        let mut seen = HashSet::new();
        content_stems(query)
            .into_iter()
            .filter(|s| seen.insert(s.clone()))
            .collect()
    };
    let stem_to_qi: HashMap<&str, usize> = q_stems
        .iter()
        .enumerate()
        .map(|(i, s)| (s.as_str(), i))
        .collect();

    struct Cand {
        dense_id: u32,
        wand_score: f64,
        tokens: Vec<TokenId>,
        decoded: String,
        matched_q: Vec<usize>,
    }

    let q_matcher = crate::reasoning::QueryContentMatcher::new(query);
    let mut cands: Vec<Cand> = Vec::with_capacity(hits.len());
    let mut local_df = vec![0usize; q_stems.len()];
    for h in &hits {
        let toks = if let Some(store) = bsrc {
            if let Some(span_text) = pack.fact_span(h.dense_id).and_then(|sp| store.excerpt(sp)) {
                let vt = tokenizer.encode_text(span_text);
                if !vt.is_empty() && vt.len() <= budget_tokens / 2 {
                    vt
                } else {
                    pack.fact_tokens(h.dense_id)
                }
            } else {
                pack.fact_tokens(h.dense_id)
            }
        } else {
            pack.fact_tokens(h.dense_id)
        };
        if toks.is_empty() {
            continue;
        }
        let decoded = tokenizer.decode(&toks);
        if !q_matcher.matches_fact(&decoded) {
            continue;
        }
        let mut matched_q: Vec<usize> = Vec::new();
        if !stem_to_qi.is_empty() {
            let mut seen_qi = HashSet::new();
            for st in content_stems(&decoded) {
                if let Some(&qi) = stem_to_qi.get(st.as_str()) {
                    if seen_qi.insert(qi) {
                        matched_q.push(qi);
                        local_df[qi] += 1;
                    }
                }
            }
        }
        cands.push(Cand {
            dense_id: h.dense_id,
            wand_score: h.score,
            tokens: toks,
            decoded,
            matched_q,
        });
    }

    let n_cands = cands.len().max(1) as f64;
    let term_idfs: Vec<f64> = local_df
        .iter()
        .map(|&df| ((n_cands + 1.0) / (df as f64 + 0.5)).ln().max(0.5))
        .collect();

    let mut covered = vec![0u32; q_stems.len()];
    let mut used = vec![false; cands.len()];
    let mut dedup_pool: Vec<DedupSignature> = Vec::new();
    let mut out_tokens: Vec<TokenId> = Vec::new();
    let mut scored_selected: Vec<(f64, Vec<TokenId>)> = Vec::new();
    let delim = tokenizer.delimiter();

    loop {
        let delim_cost = if scored_selected.is_empty() { 0 } else { 1 };
        let mut best_idx: Option<usize> = None;
        let mut best_val = f64::NEG_INFINITY;

        for (i, c) in cands.iter().enumerate() {
            if used[i] || out_tokens.len() + delim_cost + c.tokens.len() > budget_tokens {
                continue;
            }
            let cov_gain = if term_idfs.is_empty() {
                0.0
            } else {
                submodular_marginal_gain(
                    &term_idfs,
                    &c.matched_q,
                    &covered,
                    profile.saturation_gamma,
                )
            };
            let raw_gain = c.wand_score + profile.coverage_weight * cov_gain;
            let cost_denom = (c.tokens.len().max(1) as f64).powf(profile.gain_length_exponent);
            let utility = raw_gain / cost_denom.max(1e-6);
            if utility > best_val
                || (utility == best_val
                    && best_idx.is_some_and(|bi| c.dense_id < cands[bi].dense_id))
            {
                best_val = utility;
                best_idx = Some(i);
            }
        }

        let Some(chosen_i) = best_idx else {
            break;
        };
        used[chosen_i] = true;

        let c = &cands[chosen_i];
        if profile.dedup_threshold < 0.9999 {
            let sig = DedupSignature::from_text(&c.decoded);
            if sig.is_near_duplicate_of(&dedup_pool, profile.dedup_threshold) {
                continue;
            }
            dedup_pool.push(sig);
        }
        for &qi in &c.matched_q {
            covered[qi] += 1;
        }
        if delim_cost == 1 {
            out_tokens.push(delim);
        }
        out_tokens.extend_from_slice(&c.tokens);
        scored_selected.push((c.wand_score, c.tokens.clone()));
    }

    let mut conf = assess_hit_confidence(tokenizer, query, &scored_selected);
    if conf.level != PackConfidence::Insufficient
        && (conf.top_score < profile.u4_min_top_score
            || conf.query_coverage < profile.u4_min_query_coverage)
    {
        conf.level = PackConfidence::Insufficient;
    }

    let gated = conf.level == PackConfidence::Insufficient;
    let (final_tokens, final_text) = if gate_insufficient && gated {
        (Vec::new(), INSUFFICIENT_EVIDENCE_SENTINEL.to_string())
    } else {
        let raw_text = tokenizer.decode(&out_tokens);
        (out_tokens, raw_text)
    };

    TunedPackOutput {
        tokens: final_tokens,
        text: final_text,
        hit_count: hits.len(),
        confidence: conf,
        gated,
    }
}

#[derive(Clone, Debug)]
pub struct QaTuneCase {
    pub id: String,
    pub query: String,
    pub gold_targets: Vec<String>,
    pub expect_abstain: bool,
}

#[derive(Clone, Debug)]
pub struct TuneReport {
    pub initial_score: f64,
    pub final_score: f64,
    pub cases: usize,
    pub best_profile: BpackTuningProfile,
}

pub fn load_qa_tune_jsonl(path: &Path) -> Result<Vec<QaTuneCase>, String> {
    let raw = std::fs::read_to_string(path)
        .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    let mut out = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let v = parse_json(t).map_err(|e| format!("line {}: {e}", idx + 1))?;
        let id = v
            .get("id")
            .and_then(|x| {
                x.as_str()
                    .map(str::to_string)
                    .or_else(|| x.as_u64().map(|n| n.to_string()))
            })
            .unwrap_or_else(|| format!("q{}", idx + 1));
        let query = v
            .get("query")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_string();
        if query.trim().is_empty() {
            continue;
        }
        let expect_abstain = v
            .get("expect_abstain")
            .and_then(json_as_bool)
            .unwrap_or(false);
        let mut gold_targets = Vec::new();
        for key in ["gold", "gold_answer", "expected", "answer"] {
            if let Some(s) = v.get(key).and_then(|x| x.as_str()) {
                if !s.trim().is_empty() {
                    gold_targets.push(s.trim().to_string());
                }
            }
        }
        if let Some(crate::serve::JsonVal::Arr(arr)) = v.get("expected_substrings") {
            for item in arr {
                if let Some(s) = item.as_str() {
                    if !s.trim().is_empty() {
                        gold_targets.push(s.trim().to_string());
                    }
                }
            }
        }
        out.push(QaTuneCase {
            id,
            query,
            gold_targets,
            expect_abstain,
        });
    }
    if out.is_empty() {
        return Err(format!("no valid QA cases found in {}", path.display()));
    }
    Ok(out)
}

pub fn evaluate_bpack_profile<T: Tokenizer>(
    pack: &Bpack,
    tokenizer: &T,
    cases: &[QaTuneCase],
    budget_tokens: usize,
    profile: &BpackTuningProfile,
) -> f64 {
    if cases.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0f64;
    for c in cases {
        let out = pack_bpack_with_profile(
            pack,
            tokenizer,
            &c.query,
            budget_tokens,
            None,
            None,
            None,
            profile,
            true,
        );
        let case_score = if c.expect_abstain {
            if out.gated { 1.0 } else { 0.0 }
        } else if out.gated {
            0.0
        } else {
            score_pack_against_gold(&out.text, &c.gold_targets)
        };
        sum += case_score;
    }
    sum / (cases.len() as f64)
}

fn score_pack_against_gold(pack_text: &str, gold_targets: &[String]) -> f64 {
    if gold_targets.is_empty() {
        return if pack_text.trim().is_empty() { 0.0 } else { 1.0 };
    }
    let pack_low = pack_text.to_ascii_lowercase();
    let pack_stems: HashSet<String> = content_stems(pack_text).into_iter().collect();
    let mut total = 0.0f64;
    for g in gold_targets {
        let g_low = g.to_ascii_lowercase();
        if pack_low.contains(&g_low) {
            total += 1.0;
        } else {
            let g_stems = content_stems(g);
            if g_stems.is_empty() {
                total += 0.0;
            } else {
                let matched = g_stems.iter().filter(|s| pack_stems.contains(*s)).count();
                total += (matched as f64) / (g_stems.len() as f64);
            }
        }
    }
    total / (gold_targets.len() as f64)
}

pub fn tune_bpack_profile<T: Tokenizer>(
    pack: &Bpack,
    tokenizer: &T,
    cases: &[QaTuneCase],
    budget_tokens: usize,
    initial: BpackTuningProfile,
    rounds: usize,
) -> TuneReport {
    let initial_score = evaluate_bpack_profile(pack, tokenizer, cases, budget_tokens, &initial);
    let mut best = initial;
    let mut best_score = initial_score;

    let steps: [(usize, &[f64]); 7] = [
        (0, &[-16.0, -8.0, 8.0, 16.0, 32.0]),
        (1, &[-1.2, -0.5, 0.5, 1.2, 2.5]),
        (2, &[-0.15, -0.08, 0.08, 0.15, 0.25]),
        (3, &[-0.20, -0.10, 0.10, 0.25, 0.50]),
        (4, &[-0.08, -0.04, 0.04, 0.08]),
        (5, &[-0.40, -0.20, 0.20, 0.50, 1.00]),
        (6, &[-0.15, -0.08, 0.08, 0.15, 0.25]),
    ];

    for r in 0..rounds.max(1) {
        let decay = 1.0 / ((r + 1) as f64);
        let mut improved = false;
        for &(param_id, deltas) in &steps {
            let base_p = best.clone();
            for &d in deltas {
                let mut cand = base_p.clone();
                apply_profile_delta(&mut cand, param_id, d * decay);
                if cand == best {
                    continue;
                }
                let sc = evaluate_bpack_profile(pack, tokenizer, cases, budget_tokens, &cand);
                if sc > best_score + 1e-6 {
                    best_score = sc;
                    best = cand;
                    improved = true;
                }
            }
        }
        if !improved {
            break;
        }
    }

    TuneReport {
        initial_score,
        final_score: best_score,
        cases: cases.len(),
        best_profile: best,
    }
}

fn apply_profile_delta(p: &mut BpackTuningProfile, param_id: usize, delta: f64) {
    match param_id {
        0 => {
            let next = (p.top_k as isize) + (delta.round() as isize);
            p.top_k = next.clamp(4, 256) as usize;
        }
        1 => p.coverage_weight = (p.coverage_weight + delta).clamp(0.0, 12.0),
        2 => p.saturation_gamma = (p.saturation_gamma + delta).clamp(0.05, 1.0),
        3 => p.gain_length_exponent = (p.gain_length_exponent + delta).clamp(0.0, 1.0),
        4 => p.dedup_threshold = (p.dedup_threshold + delta).clamp(0.65, 1.0),
        5 => p.u4_min_top_score = (p.u4_min_top_score + delta).clamp(0.0, 20.0),
        6 => p.u4_min_query_coverage = (p.u4_min_query_coverage + delta).clamp(0.0, 0.90),
        _ => {}
    }
}

pub fn tune_memory_config<T: Tokenizer>(
    mem: &MemoryIndex,
    tokenizer: &T,
    cases: &[(String, Vec<String>)],
    initial: MemoryConfig,
    rounds: usize,
) -> (MemoryConfig, f64, f64) {
    let eval = |cfg: &MemoryConfig| -> f64 {
        if cases.is_empty() {
            return 0.0;
        }
        let mut acc = 0.0f64;
        for (q, gold_ids) in cases {
            let pack = mem.retrieve_and_pack(tokenizer, q, cfg);
            if gold_ids.is_empty() {
                continue;
            }
            let hit_ids: HashSet<&str> = pack.hits.iter().map(|h| h.turn_id.as_str()).collect();
            let found = gold_ids
                .iter()
                .filter(|g| hit_ids.contains(g.as_str()))
                .count();
            acc += (found as f64) / (gold_ids.len() as f64);
        }
        acc / (cases.len() as f64)
    };

    let init_recall = eval(&initial);
    let mut best = initial;
    let mut best_recall = init_recall;

    for r in 0..rounds.max(1) {
        let scale = 1.0 / ((r + 1) as f64);
        let mut improved = false;
        for param_id in 0..6 {
            let base = best;
            for &d in &[-0.20, -0.10, 0.10, 0.20] {
                let mut cand = base;
                let step = d * scale;
                match param_id {
                    0 => cand.neighbor_weight = (cand.neighbor_weight + step).clamp(0.0, 1.5),
                    1 => cand.session_weight = (cand.session_weight + step).clamp(0.0, 1.5),
                    2 => cand.bridge_weight = (cand.bridge_weight + step).clamp(0.0, 1.5),
                    3 => cand.bigram_weight = (cand.bigram_weight + step).clamp(0.0, 2.0),
                    4 => cand.coverage_weight = (cand.coverage_weight + step * 2.0).clamp(0.1, 5.0),
                    5 => cand.coverage_gamma = (cand.coverage_gamma + step * 0.5).clamp(0.05, 0.95),
                    _ => {}
                }
                let rec = eval(&cand);
                if rec > best_recall + 1e-6 {
                    best_recall = rec;
                    best = cand;
                    improved = true;
                }
            }
        }
        if !improved {
            break;
        }
    }

    (best, init_recall, best_recall)
}

#[derive(Clone, Debug)]
pub struct BenchReport {
    pub shards: usize,
    pub total_facts: u64,
    pub queries_executed: usize,
    pub budget_tokens: usize,
    pub top_k: usize,
    pub elapsed_ms: f64,
    pub qps: f64,
    pub mean_us: f64,
    pub p50_us: u128,
    pub p95_us: u128,
    pub p99_us: u128,
    pub avg_packed_tokens: f64,
    pub wand_skip_ratio: f64,
}

pub fn build_synthetic_bpack<T: Tokenizer>(tokenizer: &T, num_facts: usize) -> Bpack {
    let n = num_facts.max(8);
    let mut store = Store::new();
    let mut index = Index::new();
    let domains = ["tokyo", "osaka", "rust", "bpack", "wand", "cache", "kernel", "graph"];
    let raws: Vec<RawFact> = (0..n)
        .map(|i| {
            let dom = domains[i % domains.len()];
            let stmt = format!(
                "Service_{i} in cluster_{} runs {dom} protocol on port {} with latency {}ms.",
                i % 32,
                8000 + (i % 200),
                1 + (i % 25)
            );
            RawFact {
                source_span: (0, stmt.len()),
                statement: stmt,
                aliases: Vec::new(),
                title: None,
            }
        })
        .collect();
    ingest_raw_facts(&mut store, &mut index, tokenizer, &raws, "synthetic", 19800);
    let bytes = compile_to_bytes(&store, &index, tokenizer, &BuildOptions::default());
    Bpack::from_bytes(bytes).expect("valid synthetic bpack")
}

pub fn run_bpack_benchmark<T: Tokenizer + Sync>(
    packs: Vec<Bpack>,
    tokenizer: &T,
    queries: &[String],
    iters: usize,
    budget_tokens: usize,
    top_k: usize,
    profile: Option<&BpackTuningProfile>,
) -> BenchReport {
    assert!(!packs.is_empty(), "at least one Bpack is required");
    let default_queries: Vec<String>;
    let active_queries: &[String] = if queries.is_empty() {
        default_queries = vec![
            "tokyo protocol port latency".to_string(),
            "rust kernel cache cluster_3".to_string(),
            "Service_7 bpack wand graph".to_string(),
            "osaka cluster_12 port 8012".to_string(),
        ];
        &default_queries
    } else {
        queries
    };

    let total_runs = iters.max(1);
    let mut latencies_us: Vec<u128> = Vec::with_capacity(total_runs);
    let mut total_packed_tokens = 0usize;
    let mut total_blocks = 0u64;
    let mut skipped_blocks = 0u64;

    if packs.len() == 1 {
        let pack = &packs[0];
        let total_facts = pack.num_facts() as u64;
        let _ = pack.search_block_max_wand(&tokenizer.encode_text(&active_queries[0]), None, None, top_k);

        let wall_t0 = Instant::now();
        for i in 0..total_runs {
            let q = &active_queries[i % active_queries.len()];
            let t0 = Instant::now();
            if let Some(prof) = profile {
                let out = pack_bpack_with_profile(
                    pack,
                    tokenizer,
                    q,
                    budget_tokens,
                    None,
                    None,
                    None,
                    prof,
                    false,
                );
                total_packed_tokens += out.tokens.len();
            } else {
                let qt = tokenizer.encode_text(q);
                let (hits, stats) = pack.search_block_max_wand(&qt, None, None, top_k);
                let (_, toks) =
                    pack.pack_tokens_within_budget(&hits, tokenizer.delimiter(), budget_tokens);
                total_packed_tokens += toks.len();
                total_blocks += (stats.blocks_decoded + stats.blocks_skipped) as u64;
                skipped_blocks += stats.blocks_skipped as u64;
            }
            latencies_us.push(t0.elapsed().as_micros());
        }
        let elapsed_s = wall_t0.elapsed().as_secs_f64().max(1e-9);
        summarize_bench(
            1,
            total_facts,
            total_runs,
            budget_tokens,
            top_k,
            elapsed_s,
            latencies_us,
            total_packed_tokens,
            total_blocks,
            skipped_blocks,
        )
    } else {
        let total_facts: u64 = packs.iter().map(|p| p.num_facts() as u64).sum();
        let shards = packs.len();
        let mut fed = FederatedMount::new();
        for (idx, p) in packs.into_iter().enumerate() {
            fed.mount(
                format!("shard_{idx}"),
                PackDomain::General,
                OverlayEngine::from_bpack(p),
            );
        }
        let _ = fed.pack(tokenizer, &active_queries[0], &[], budget_tokens, top_k);

        let wall_t0 = Instant::now();
        for i in 0..total_runs {
            let q = &active_queries[i % active_queries.len()];
            let t0 = Instant::now();
            let out = fed.pack(tokenizer, q, &[], budget_tokens, top_k);
            total_packed_tokens += out.total_tokens;
            latencies_us.push(t0.elapsed().as_micros());
        }
        let elapsed_s = wall_t0.elapsed().as_secs_f64().max(1e-9);
        summarize_bench(
            shards,
            total_facts,
            total_runs,
            budget_tokens,
            top_k,
            elapsed_s,
            latencies_us,
            total_packed_tokens,
            0,
            0,
        )
    }
}

#[allow(clippy::too_many_arguments)]
fn summarize_bench(
    shards: usize,
    total_facts: u64,
    runs: usize,
    budget_tokens: usize,
    top_k: usize,
    elapsed_s: f64,
    mut latencies_us: Vec<u128>,
    total_packed_tokens: usize,
    total_blocks: u64,
    skipped_blocks: u64,
) -> BenchReport {
    latencies_us.sort_unstable();
    let n = latencies_us.len().max(1);
    let sum_us: u128 = latencies_us.iter().copied().sum();
    let pct = |p: usize| -> u128 {
        let idx = ((n - 1) * p) / 100;
        latencies_us[idx]
    };
    let wand_skip_ratio = if total_blocks > 0 {
        (skipped_blocks as f64) / (total_blocks as f64)
    } else {
        0.0
    };
    BenchReport {
        shards,
        total_facts,
        queries_executed: runs,
        budget_tokens,
        top_k,
        elapsed_ms: elapsed_s * 1000.0,
        qps: (runs as f64) / elapsed_s,
        mean_us: (sum_us as f64) / (n as f64),
        p50_us: pct(50),
        p95_us: pct(95),
        p99_us: pct(99),
        avg_packed_tokens: (total_packed_tokens as f64) / (n as f64),
        wand_skip_ratio,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::O200kTokenizer;

    #[test]
    fn tuning_profile_json_roundtrip_and_coordinate_descent_improves_or_holds_score() {
        let tok = O200kTokenizer::new();
        let mut store = Store::new();
        let mut index = Index::new();
        let raws: Vec<RawFact> = [
            "Production database runs in the Tokyo region on port 5432.",
            "Staging database runs in the Osaka region on port 5433.",
            "Blue folding umbrella is stored in the entrance stand.",
        ]
        .iter()
        .map(|s| RawFact {
            statement: (*s).to_string(),
            source_span: (0, s.len()),
            aliases: Vec::new(),
            title: None,
        })
        .collect();
        ingest_raw_facts(&mut store, &mut index, &tok, &raws, "ops", 19800);
        let bpack = Bpack::from_bytes(compile_to_bytes(
            &store,
            &index,
            &tok,
            &BuildOptions::default(),
        ))
        .unwrap();

        let cases = vec![
            QaTuneCase {
                id: "1".to_string(),
                query: "Which region does the production database run in?".to_string(),
                gold_targets: vec!["Tokyo".to_string()],
                expect_abstain: false,
            },
            QaTuneCase {
                id: "2".to_string(),
                query: "How much is the monthly price of the umbrella?".to_string(),
                gold_targets: Vec::new(),
                expect_abstain: true,
            },
        ];

        let start = BpackTuningProfile {
            u4_min_query_coverage: 0.0,
            ..BpackTuningProfile::default()
        };
        let rep = tune_bpack_profile(&bpack, &tok, &cases, 128, start, 2);
        assert!(rep.final_score >= rep.initial_score);
        assert_eq!(rep.final_score, 1.0);

        let json = rep.best_profile.to_json_pretty();
        let parsed = BpackTuningProfile::from_json_str(&json).unwrap();
        assert!((parsed.coverage_weight - rep.best_profile.coverage_weight).abs() < 1e-3);
    }

    #[test]
    fn synthetic_bpack_benchmark_runs_single_and_federated() {
        let tok = O200kTokenizer::new();
        let p1 = build_synthetic_bpack(&tok, 64);
        let rep1 = run_bpack_benchmark(vec![p1], &tok, &[], 12, 128, 16, None);
        assert_eq!(rep1.queries_executed, 12);
        assert!(rep1.qps > 0.0);

        let f1 = build_synthetic_bpack(&tok, 32);
        let f2 = build_synthetic_bpack(&tok, 32);
        let rep_fed = run_bpack_benchmark(vec![f1, f2], &tok, &[], 12, 128, 16, None);
        assert_eq!(rep_fed.shards, 2);
        assert_eq!(rep_fed.queries_executed, 12);
    }

    #[test]
    fn tuning_profile_rejects_nan_and_inf_and_gated_pack_clears_tokens() {
        // Issue #81: NaN / inf strings must not bypass clamp() and disable U4 gates.
        let raw = r#"{
            "coverage_weight": "NaN",
            "saturation_gamma": "inf",
            "gain_length_exponent": "-inf",
            "dedup_threshold": "NaN",
            "u4_min_top_score": "NaN",
            "u4_min_query_coverage": "infinity"
        }"#;
        let p = BpackTuningProfile::from_json_str(raw).unwrap();
        let def = BpackTuningProfile::default();
        assert_eq!(p.coverage_weight, def.coverage_weight);
        assert_eq!(p.saturation_gamma, def.saturation_gamma);
        assert_eq!(p.gain_length_exponent, def.gain_length_exponent);
        assert_eq!(p.dedup_threshold, def.dedup_threshold);
        assert_eq!(p.u4_min_top_score, def.u4_min_top_score);
        assert_eq!(p.u4_min_query_coverage, def.u4_min_query_coverage);

        // Issue #81: when gate_insufficient && gated, tokens must be cleared.
        let tok = O200kTokenizer::new();
        let mut store = Store::new();
        let mut index = Index::new();
        let stmt = "Production database runs in the Tokyo region on port 5432.";
        ingest_raw_facts(
            &mut store,
            &mut index,
            &tok,
            &[RawFact {
                statement: stmt.to_string(),
                source_span: (0, stmt.len()),
                aliases: Vec::new(),
                title: None,
            }],
            "ops",
            19800,
        );
        let bpack = Bpack::from_bytes(compile_to_bytes(
            &store,
            &index,
            &tok,
            &BuildOptions::default(),
        ))
        .unwrap();
        let strict = BpackTuningProfile {
            u4_min_top_score: 50.0,
            ..BpackTuningProfile::default()
        };
        let out = pack_bpack_with_profile(
            &bpack,
            &tok,
            "Tokyo region",
            128,
            None,
            None,
            None,
            &strict,
            true,
        );
        assert!(out.gated);
        assert_eq!(out.text, INSUFFICIENT_EVIDENCE_SENTINEL);
        assert!(
            out.tokens.is_empty(),
            "gated output must not leak rejected tokens"
        );
    }
}
