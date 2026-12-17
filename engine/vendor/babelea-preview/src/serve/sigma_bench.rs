//! Phase 9 (`#41`): Deterministic, procedural (contamination-free), zero-GPU,
//! zero-network 7-Dimensional Babelea Sigma Benchmark Suite (`sigma-bench`).
//!
//! Evaluates end-to-end across [`Bpack`] + [`BsrcStore`] + [`OverlayEngine`] + [`BproofCertificate`]:
//! 1. Budget 100 / 250 / 500 Token Answer-in-Context & Scope Survival (`.bsrc`-exclusive marker verified)
//! 2. Multilingual & Synthetic-DSL Exact Recall (EN / JA / ZH / Code, fact-ID bound)
//! 3. Temporal Update & Contradiction Detection Accuracy (fact-ID supersession & revocation bound)
//! 4. Prefix Stability & Multi-Turn Delta Efficiency (novel-word rephrase fact-level suppression)
//! 5. Multi-Source Independence & Summary-Drift Immunity (distinct `"lab_a"` / `"lab_b"` packs + duplicate dedup)
//! 6. Snapshot Diff & Merge Determinism (exact `FactId` set equality + bit-exact digest)
//! 7. Sub-100µs `Bproof` Offline Audit Latency & Tamper Rejection (`30/30` = `100%`)

use super::bproof::{
    hash256, hex_encode_32, verify_bproof_offline, BproofCertificate, BproofIssueParams,
    BproofRejectReason, BproofVerifyContext, BsrcMerkleTree, TRUST_TIER_COLD_ARCHIVE,
    TRUST_TIER_L1_CORROBORATED, TRUST_TIER_L2_VERIFIED,
};
use super::{obj, JsonVal};
use crate::bpack::{
    compile_to_bytes, merge_bpacks_to_bytes, Bpack, BsrcStore, BuildOptions, Tombstone,
};
use crate::fact::{fnv1a, FactId};
use crate::index::Index;
use crate::ingest::{ingest_raw_facts, RawFact};
use crate::overlay::{OverlayEngine, OverlaySource};
use crate::store::Store;
use crate::text_norm::DEFAULT_DEDUP_THRESHOLD;
use crate::tokenizer::{O200kTokenizer, Tokenizer};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;
use std::time::Instant;

const BSRC_WIRE_MAGIC: [u8; 8] = *b"BSRC\x00\x01\x00\x00";

static SHARED_BENCH_TOKENIZER: OnceLock<O200kTokenizer> = OnceLock::new();

fn bench_tokenizer() -> &'static O200kTokenizer {
    SHARED_BENCH_TOKENIZER.get_or_init(O200kTokenizer::new)
}

// ---------------------------------------------------------------------------
// SplitMix64 procedural contamination-free generator (overflow-safe & 32/64-bit invariant)
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct ProceduralRng {
    state: u64,
}

impl ProceduralRng {
    fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9E37_79B9_7F4A_7C15,
        }
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[inline]
    fn range_u32(&mut self, lo: u32, hi_inclusive: u32) -> u32 {
        let span = (hi_inclusive - lo + 1) as u64;
        lo + ((self.next_u64() % span) as u32)
    }

    /// Synthesize a novel, contamination-free ASCII technical entity identifier.
    fn synth_entity(&mut self, idx: usize) -> String {
        const PREFIXES: [&str; 8] = [
            "Kestrel", "Vortex", "Zephyr", "Chronos", "Helios", "Aegis", "Quasar", "Stratos",
        ];
        const CORES: [&str; 8] = [
            "Mesh", "Vault", "Core", "Relay", "Fabric", "Node", "Gate", "Pulse",
        ];
        let p = PREFIXES[(self.next_u64() % (PREFIXES.len() as u64)) as usize];
        let c = CORES[(self.next_u64() % (CORES.len() as u64)) as usize];
        let tag = self.range_u32(100, 999);
        format!("{p}{idx}x{tag}{c}")
    }

    /// Synthesize a deterministic `(ASCII_Phonetic_Name, Katakana_Name)` pair for cross-script JA evaluation.
    /// Uses `u64` modulo reduction prior to addition to avoid debug-build `usize` overflow and pointer-width drift.
    fn synth_en_katakana_pair(&mut self, idx: usize) -> (String, String) {
        const PAIRS: [(&str, &str); 6] = [
            ("Kestrel", "ケストレル"),
            ("Zephyr", "ゼファー"),
            ("Helios", "ヘリオス"),
            ("Stratos", "ストラトス"),
            ("Vortex", "ボルテックス"),
            ("Chronos", "クロノス"),
        ];
        let offset = (self.next_u64() % (PAIRS.len() as u64)) as usize;
        let (en, ja) = PAIRS[(idx % PAIRS.len() + offset) % PAIRS.len()];
        let code = ((idx % 5_000) as u32) * 17 + self.range_u32(11, 25);
        (format!("{en}{code}"), format!("{ja}{code}"))
    }
}

/// Build an in-memory [`BsrcStore`] directly from UTF-8 source text without touching the filesystem.
fn build_in_memory_bsrc(source_text: &str) -> BsrcStore {
    let payload = source_text.as_bytes();
    let crc = fnv1a(payload);
    let mut wire = Vec::with_capacity(24 + payload.len());
    wire.extend_from_slice(&BSRC_WIRE_MAGIC);
    wire.extend_from_slice(&(payload.len() as u64).to_le_bytes());
    wire.extend_from_slice(&crc.to_le_bytes());
    wire.extend_from_slice(payload);
    BsrcStore::from_bytes(wire).expect("valid in-memory BsrcStore")
}

#[inline]
fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

#[inline]
fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

// ---------------------------------------------------------------------------
// Public report types
// ---------------------------------------------------------------------------

/// Result of one dimension in the 7-Dimensional Babelea Sigma Benchmark Suite.
#[derive(Clone, Debug, PartialEq)]
pub struct SigmaDimensionScore {
    pub id: u8,
    pub key: &'static str,
    pub title: &'static str,
    pub score: f64,
    pub target_threshold: f64,
    pub passed: bool,
    pub elapsed_us: f64,
    pub primary_metric_label: &'static str,
    pub primary_metric_display: String,
    pub details: BTreeMap<String, JsonVal>,
}

impl SigmaDimensionScore {
    pub fn to_json(&self) -> JsonVal {
        obj(vec![
            ("id", JsonVal::UInt(self.id as u64)),
            ("key", JsonVal::Str(self.key.to_string())),
            ("title", JsonVal::Str(self.title.to_string())),
            ("score", JsonVal::Num(round4(self.score))),
            (
                "target_threshold",
                JsonVal::Num(round4(self.target_threshold)),
            ),
            ("passed", JsonVal::Bool(self.passed)),
            ("elapsed_us", JsonVal::Num(round3(self.elapsed_us))),
            (
                "primary_metric_label",
                JsonVal::Str(self.primary_metric_label.to_string()),
            ),
            (
                "primary_metric_display",
                JsonVal::Str(self.primary_metric_display.clone()),
            ),
            ("details", JsonVal::Obj(self.details.clone())),
        ])
    }
}

/// Complete report emitted by [`run_sigma_benchmark_suite`].
#[derive(Clone, Debug, PartialEq)]
pub struct SigmaBenchReport {
    pub seed: u64,
    pub corpus_digest_hex: String,
    pub dimensions: Vec<SigmaDimensionScore>,
    pub overall_score: f64,
    pub bproof_median_verify_us: f64,
    pub bproof_tamper_rejection_rate: f64,
    pub total_elapsed_ms: f64,
    pub all_passed: bool,
}

impl SigmaBenchReport {
    /// Emit structured [`JsonVal`] representation suitable for JSON-RPC / automated CI gates.
    pub fn to_json(&self) -> JsonVal {
        let dims_json: Vec<JsonVal> = self.dimensions.iter().map(|d| d.to_json()).collect();
        obj(vec![
            ("seed", JsonVal::UInt(self.seed)),
            (
                "corpus_digest_hex",
                JsonVal::Str(self.corpus_digest_hex.clone()),
            ),
            (
                "num_dimensions",
                JsonVal::UInt(self.dimensions.len() as u64),
            ),
            ("overall_score", JsonVal::Num(round4(self.overall_score))),
            (
                "bproof_median_verify_us",
                JsonVal::Num(round3(self.bproof_median_verify_us)),
            ),
            (
                "bproof_tamper_rejection_rate",
                JsonVal::Num(round4(self.bproof_tamper_rejection_rate)),
            ),
            (
                "total_elapsed_ms",
                JsonVal::Num(round3(self.total_elapsed_ms)),
            ),
            ("all_passed", JsonVal::Bool(self.all_passed)),
            ("dimensions", JsonVal::Arr(dims_json)),
            ("markdown_table", JsonVal::Str(self.to_markdown_table())),
        ])
    }

    /// Render a publication-ready Markdown score table across all 7 dimensions.
    pub fn to_markdown_table(&self) -> String {
        let mut md = String::with_capacity(1536);
        md.push_str(&format!(
            "### Babelea Sigma 7D Benchmark Report (seed: `0x{:016x}`, corpus: `{}`)\n\n",
            self.seed,
            &self.corpus_digest_hex[..16]
        ));
        md.push_str(
            "| # | Dimension | Score | Threshold | Primary Metric | Latency (us) | Status |\n",
        );
        md.push_str("| --- | --- | --- | --- | --- | --- | --- |\n");
        for d in &self.dimensions {
            md.push_str(&format!(
                "| {} | {} | {:.1}% | {:.1}% | {}: {} | {:.1} | {} |\n",
                d.id,
                d.title,
                d.score * 100.0,
                d.target_threshold * 100.0,
                d.primary_metric_label,
                d.primary_metric_display,
                d.elapsed_us,
                if d.passed { "PASS" } else { "FAIL" }
            ));
        }
        md.push_str(&format!(
            "\n**Overall 7D Score**: `{:.2}%` | **Bproof Median Audit**: `{:.2} us` | **Tamper Rejection**: `{:.1}%` | **Suite Result**: `{}`\n",
            self.overall_score * 100.0,
            self.bproof_median_verify_us,
            self.bproof_tamper_rejection_rate * 100.0,
            if self.all_passed { "ALL 7 PASSED" } else { "FAILED" }
        ));
        md
    }
}

fn detail_map(pairs: Vec<(&str, JsonVal)>) -> BTreeMap<String, JsonVal> {
    let mut m = BTreeMap::new();
    for (k, v) in pairs {
        m.insert(k.to_string(), v);
    }
    m
}

struct Dim1TargetSpec {
    raw_prod_idx: usize,
    entity: String,
    scope_env: String,
    prod_port: String,
    stage_port: String,
    bsrc_only_marker: String,
}

// ---------------------------------------------------------------------------
// Dimension 1: Budget 100 / 250 / 500 Token Answer-in-Context & Scope Survival
// ---------------------------------------------------------------------------

fn eval_dim1_budget_and_scope<T: Tokenizer>(
    rng: &mut ProceduralRng,
    tok: &T,
    digest_acc: &mut Vec<u8>,
) -> SigmaDimensionScore {
    let t0 = Instant::now();
    let mut store = Store::new();
    let mut index = Index::new();
    let mut source_buf = String::with_capacity(8192);
    let mut raws = Vec::new();
    let mut targets: Vec<Dim1TargetSpec> = Vec::new();

    for i in 0..10 {
        let ent = rng.synth_entity(i);
        // Disjoint port allocations across all entities and distractors prevent cross-entity false hits.
        let prod_port = (7100 + (i as u32) * 73 + rng.range_u32(1, 59)).to_string();
        let stage_port = (8100 + (i as u32) * 73 + rng.range_u32(1, 59)).to_string();
        let pin_code = rng.range_u32(1000, 9999);
        let bsrc_marker = format!("[bsrc-seal:D1-{i}-{pin_code}]");

        let compact_prod = format!(
            "{ent} production ingress listens on port {prod_port} with strict mTLS scope."
        );
        // `.bsrc` carries an exclusive verbatim provenance seal absent from the indexed `TokenArena`.
        let verbatim_prod = format!(
            "{ent} production ingress listens on port {prod_port} with strict mTLS scope {bsrc_marker}."
        );
        let start1 = source_buf.len();
        source_buf.push_str(&verbatim_prod);
        source_buf.push('\n');
        let raw_prod_idx = raws.len();
        raws.push(RawFact {
            statement: compact_prod,
            source_span: (start1, start1 + verbatim_prod.len()),
            aliases: vec![],
            title: Some(format!("{ent}:prod")),
        });

        let s_stage = format!(
            "{ent} staging sandbox listens on port {stage_port} for synthetic replay checks."
        );
        let start2 = source_buf.len();
        source_buf.push_str(&s_stage);
        source_buf.push('\n');
        raws.push(RawFact {
            statement: s_stage.clone(),
            source_span: (start2, start2 + s_stage.len()),
            aliases: vec![],
            title: Some(format!("{ent}:staging")),
        });

        targets.push(Dim1TargetSpec {
            raw_prod_idx,
            entity: ent,
            scope_env: "production ingress".to_string(),
            prod_port,
            stage_port,
            bsrc_only_marker: bsrc_marker,
        });
    }

    // Add 24 shared-vocabulary distractors in disjoint 9100..9999 port range to stress 100-token budgets.
    for d in 0..24 {
        let noise_port = 9100 + (d as u32) * 31 + rng.range_u32(1, 23);
        let stmt = format!(
            "BackgroundMonitor{d} diagnostic telemetry probe reports auxiliary port {noise_port} under nominal load."
        );
        let st = source_buf.len();
        source_buf.push_str(&stmt);
        source_buf.push('\n');
        raws.push(RawFact {
            statement: stmt.clone(),
            source_span: (st, st + stmt.len()),
            aliases: vec![],
            title: Some(format!("bg:{d}")),
        });
    }

    digest_acc.extend_from_slice(source_buf.as_bytes());
    let bsrc = build_in_memory_bsrc(&source_buf);
    let dim1_ids = ingest_raw_facts(&mut store, &mut index, tok, &raws, "dim1", 20_800);
    let bpack = Bpack::from_bytes(compile_to_bytes(
        &store,
        &index,
        tok,
        &BuildOptions::default(),
    ))
    .expect("dim1 bpack");
    let engine = OverlayEngine::from_bpack(bpack);

    let budgets = [100usize, 250usize, 500usize];
    let mut hits_by_budget = [0usize; 3];
    let mut scope_survived = 0usize;
    let mut budget_compliant = 0usize;
    let total_trials = targets.len() * budgets.len();
    let mut verbatim_promotions_ok = 0usize;
    let mut negative_no_sidecar_clean = 0usize;

    for t in &targets {
        let expected_fid = dim1_ids[t.raw_prod_idx];
        let q = format!("{} {} port", t.entity, t.scope_env);
        let (hits, stats) = engine.search(tok, &q, std::slice::from_ref(&t.entity), None, 16);
        for (b_idx, &budget) in budgets.iter().enumerate() {
            let packed = engine.pack_hits_dedup(
                tok,
                &hits,
                budget,
                0.0,
                DEFAULT_DEDUP_THRESHOLD,
                stats,
            );
            if packed.total_tokens <= budget {
                budget_compliant += 1;
            }
            // Verify the exact expected FactId was packed and decode that specific fact's tokens!
            if let Some(target_hit) = packed.hits.iter().find(|h| h.fact_id == expected_fid) {
                let target_txt = tok.decode(&engine.hit_tokens(target_hit));
                if target_txt.contains(t.prod_port.as_str()) {
                    hits_by_budget[b_idx] += 1;
                    if target_txt.contains(t.entity.as_str())
                        && target_txt.contains("production")
                        && !target_txt.contains(t.stage_port.as_str())
                    {
                        scope_survived += 1;
                    }
                }
            }
        }

        let wand_q = tok.encode_text(&q);
        let (bhits, _) = engine.base().search_block_max_wand(&wand_q, None, None, 8);
        // Positive trial WITH `.bsrc` sidecar: must recover `.bsrc`-exclusive marker within 100 tokens.
        let promoted =
            engine
                .base()
                .pack_with_verbatim_promotion(tok, &bhits, 100, Some(&bsrc), 1);
        let promoted_txt = tok.decode(&promoted);
        // Negative control WITHOUT `.bsrc` sidecar: token fallback must NOT contain `.bsrc`-exclusive marker.
        let fallback_only =
            engine
                .base()
                .pack_with_verbatim_promotion(tok, &bhits, 100, None, 1);
        let fallback_txt = tok.decode(&fallback_only);
        let no_sidecar_lacks_marker = !fallback_txt.contains(t.bsrc_only_marker.as_str());
        if no_sidecar_lacks_marker {
            negative_no_sidecar_clean += 1;
        }
        if promoted.len() <= 100
            && promoted_txt.contains(t.entity.as_str())
            && promoted_txt.contains(t.prod_port.as_str())
            && promoted_txt.contains(t.bsrc_only_marker.as_str())
            && no_sidecar_lacks_marker
        {
            verbatim_promotions_ok += 1;
        }
    }

    let r100 = (hits_by_budget[0] as f64) / (targets.len() as f64);
    let r250 = (hits_by_budget[1] as f64) / (targets.len() as f64);
    let r500 = (hits_by_budget[2] as f64) / (targets.len() as f64);
    let scope_rate = (scope_survived as f64) / (total_trials as f64);
    let compliance_rate = (budget_compliant as f64) / (total_trials as f64);
    let verbatim_rate = (verbatim_promotions_ok as f64) / (targets.len() as f64);
    let no_sidecar_reject_rate = (negative_no_sidecar_clean as f64) / (targets.len() as f64);
    let score = (r100 + r250 + r500 + scope_rate + compliance_rate + verbatim_rate) / 6.0;
    let threshold = 0.90;

    SigmaDimensionScore {
        id: 1,
        key: "budget_answer_and_scope_survival",
        title: "Budget 100/250/500 Tok Answer & Scope Survival",
        score,
        target_threshold: threshold,
        passed: score >= threshold && compliance_rate == 1.0 && no_sidecar_reject_rate == 1.0,
        elapsed_us: t0.elapsed().as_nanos() as f64 / 1_000.0,
        primary_metric_label: "100/250/500-Tok Recall",
        primary_metric_display: format!(
            "{:.0}%/{:.0}%/{:.0}%",
            r100 * 100.0,
            r250 * 100.0,
            r500 * 100.0
        ),
        details: detail_map(vec![
            ("budget_100_recall", JsonVal::Num(round4(r100))),
            ("budget_250_recall", JsonVal::Num(round4(r250))),
            ("budget_500_recall", JsonVal::Num(round4(r500))),
            ("scope_survival_rate", JsonVal::Num(round4(scope_rate))),
            (
                "strict_budget_compliance",
                JsonVal::Num(round4(compliance_rate)),
            ),
            ("bsrc_verbatim_100tok_rate", JsonVal::Num(round4(verbatim_rate))),
            (
                "no_sidecar_negative_control",
                JsonVal::Num(round4(no_sidecar_reject_rate)),
            ),
        ]),
    }
}

struct Dim2ProbeSpec {
    raw_idx: usize,
    query: String,
    expected_entity: String,
    expected_val: String,
    modality_idx: usize,
}

// ---------------------------------------------------------------------------
// Dimension 2: Multilingual & Synthetic-DSL Exact Recall (EN / JA / ZH / Code)
// ---------------------------------------------------------------------------

fn eval_dim2_multilingual_and_dsl<T: Tokenizer>(
    rng: &mut ProceduralRng,
    tok: &T,
    digest_acc: &mut Vec<u8>,
) -> SigmaDimensionScore {
    let t0 = Instant::now();
    let mut store = Store::new();
    let mut index = Index::new();
    let mut raws = Vec::new();
    let mut probes: Vec<Dim2ProbeSpec> = Vec::new();

    for i in 0..4 {
        let step = i as u32;

        // 0: English technical prose (strictly disjoint values across trials)
        let en_ent = rng.synth_entity(100 + i);
        let en_val = format!("{}ms", 12 + step * 21 + rng.range_u32(0, 15));
        let en_stmt = format!("{en_ent} consensus heartbeat timeout is {en_val} under quorum.");
        let en_idx = raws.len();
        raws.push(RawFact {
            statement: en_stmt.clone(),
            source_span: (0, en_stmt.len()),
            aliases: vec![],
            title: Some(format!("en:{i}")),
        });
        probes.push(Dim2ProbeSpec {
            raw_idx: en_idx,
            query: format!("{en_ent} heartbeat timeout"),
            expected_entity: en_ent,
            expected_val: en_val,
            modality_idx: 0,
        });

        // 1: Japanese (Kanji + Katakana + cross-script ASCII->Katakana phonetic recall; unique MPa values!)
        let (ascii_name, kata_name) = rng.synth_en_katakana_pair(i);
        let ja_val = format!("{}MPa", 14 + step * 11 + rng.range_u32(0, 8));
        let ja_stmt = format!("{kata_name}冷却系の定格圧力上限は{ja_val}に設定されている。");
        let ja_idx = raws.len();
        raws.push(RawFact {
            statement: ja_stmt.clone(),
            source_span: (0, ja_stmt.len()),
            aliases: vec![(kata_name.clone(), ascii_name.clone())],
            title: Some(format!("ja:{i}")),
        });
        let ja_query = if i % 2 == 0 {
            format!("{kata_name} 定格圧力上限")
        } else {
            format!("{ascii_name} 定格圧力上限")
        };
        probes.push(Dim2ProbeSpec {
            raw_idx: ja_idx,
            query: ja_query,
            expected_entity: kata_name,
            expected_val: ja_val,
            modality_idx: 1,
        });

        // 2: Chinese (ZH) technical specification (strictly disjoint node counts)
        let zh_tag = 200 + step * 180 + rng.range_u32(1, 150);
        let zh_ent = format!("星枢引擎{zh_tag}");
        let zh_val = format!("{}节点", 5 + step * 9 + rng.range_u32(0, 6));
        let zh_stmt = format!("{zh_ent}分布式仲裁集群的最小法定人数为{zh_val}。");
        let zh_idx = raws.len();
        raws.push(RawFact {
            statement: zh_stmt.clone(),
            source_span: (0, zh_stmt.len()),
            aliases: vec![],
            title: Some(format!("zh:{i}")),
        });
        probes.push(Dim2ProbeSpec {
            raw_idx: zh_idx,
            query: format!("{zh_ent} 仲裁集群 法定人数"),
            expected_entity: zh_ent,
            expected_val: zh_val,
            modality_idx: 2,
        });

        // 3: Synthetic DSL & Rust Code symbol contract (strictly disjoint error codes)
        let fn_tag = 300 + step * 150 + rng.range_u32(1, 120);
        let fn_name = format!("verify_sigma_frame_{i}_{fn_tag}");
        let err_code = format!("E_SIGMA_{}", 4000 + step * 220 + rng.range_u32(1, 199));
        let dsl_stmt = format!(
            "rule {fn_name}(hdr: BproofHeader, tier >= 2) -> Result<Frame, {err_code}> in src/kernel_{i}.rs"
        );
        let dsl_idx = raws.len();
        raws.push(RawFact {
            statement: dsl_stmt.clone(),
            source_span: (0, dsl_stmt.len()),
            aliases: vec![],
            title: Some(format!("dsl:{i}")),
        });
        probes.push(Dim2ProbeSpec {
            raw_idx: dsl_idx,
            query: format!("{fn_name} BproofHeader"),
            expected_entity: fn_name,
            expected_val: err_code,
            modality_idx: 3,
        });
    }

    // Multilingual distractors
    for d in 0..16 {
        let s = format!(
            "Auxiliary telemetry shard {d} 補助ログ記録および系统状态快照 idle_tick_{d}."
        );
        raws.push(RawFact {
            statement: s.clone(),
            source_span: (0, s.len()),
            aliases: vec![],
            title: None,
        });
    }

    for r in &raws {
        digest_acc.extend_from_slice(r.statement.as_bytes());
    }
    let dim2_ids = ingest_raw_facts(&mut store, &mut index, tok, &raws, "dim2", 20_800);
    let bpack = Bpack::from_bytes(compile_to_bytes(
        &store,
        &index,
        tok,
        &BuildOptions::default(),
    ))
    .expect("dim2 bpack");
    let engine = OverlayEngine::from_bpack(bpack);

    let mut per_mod_hits = [0usize; 4];
    let mut per_mod_tot = [0usize; 4];

    for p in &probes {
        per_mod_tot[p.modality_idx] += 1;
        let expected_fid = dim2_ids[p.raw_idx];
        let (hits, stats) = engine.search(tok, &p.query, &[], None, 12);
        let packed = engine.pack_hits(tok, &hits, 180, 0.0, stats);
        // Require the exact expected FactId to be packed AND carry both its entity and expected value!
        if let Some(target_hit) = packed.hits.iter().find(|h| h.fact_id == expected_fid) {
            let hit_txt = tok.decode(&engine.hit_tokens(target_hit));
            if hit_txt.contains(p.expected_entity.as_str())
                && hit_txt.contains(p.expected_val.as_str())
            {
                per_mod_hits[p.modality_idx] += 1;
            }
        }
    }

    let en_r = (per_mod_hits[0] as f64) / (per_mod_tot[0] as f64);
    let ja_r = (per_mod_hits[1] as f64) / (per_mod_tot[1] as f64);
    let zh_r = (per_mod_hits[2] as f64) / (per_mod_tot[2] as f64);
    let dsl_r = (per_mod_hits[3] as f64) / (per_mod_tot[3] as f64);
    let score = (en_r + ja_r + zh_r + dsl_r) / 4.0;
    let threshold = 0.90;

    SigmaDimensionScore {
        id: 2,
        key: "multilingual_and_synthetic_dsl_recall",
        title: "Multilingual & Synthetic-DSL Exact Recall (EN/JA/ZH/Code)",
        score,
        target_threshold: threshold,
        passed: score >= threshold,
        elapsed_us: t0.elapsed().as_nanos() as f64 / 1_000.0,
        primary_metric_label: "EN/JA/ZH/DSL",
        primary_metric_display: format!(
            "{:.0}%/{:.0}%/{:.0}%/{:.0}%",
            en_r * 100.0,
            ja_r * 100.0,
            zh_r * 100.0,
            dsl_r * 100.0
        ),
        details: detail_map(vec![
            ("en_exact_recall", JsonVal::Num(round4(en_r))),
            ("ja_exact_recall", JsonVal::Num(round4(ja_r))),
            ("zh_exact_recall", JsonVal::Num(round4(zh_r))),
            ("synthetic_dsl_code_recall", JsonVal::Num(round4(dsl_r))),
        ]),
    }
}

// ---------------------------------------------------------------------------
// Dimension 3: Temporal Update & Contradiction Detection Accuracy
// ---------------------------------------------------------------------------

fn eval_dim3_temporal_and_contradiction<T: Tokenizer>(
    rng: &mut ProceduralRng,
    tok: &T,
    digest_acc: &mut Vec<u8>,
) -> SigmaDimensionScore {
    let t0 = Instant::now();
    let mut store = Store::new();
    let mut index = Index::new();
    let mut source_buf = String::with_capacity(4096);
    let mut raws = Vec::new();
    let mut updates: Vec<(String, u32, u32)> = Vec::new();

    for i in 0..8 {
        let ent = rng.synth_entity(200 + i);
        let old_limit = 100 + (i as u32) * 25 + rng.range_u32(0, 19);
        let new_limit = 400 + (i as u32) * 35 + rng.range_u32(0, 29);
        let old_stmt = format!("{ent} rate limit is {old_limit} req/s on 2026-03-10.");
        let st = source_buf.len();
        source_buf.push_str(&old_stmt);
        source_buf.push('\n');
        raws.push(RawFact {
            statement: old_stmt.clone(),
            source_span: (st, st + old_stmt.len()),
            aliases: vec![],
            title: Some(format!("rate:{i}")),
        });
        updates.push((ent, old_limit, new_limit));
    }

    digest_acc.extend_from_slice(source_buf.as_bytes());
    let base_ids = ingest_raw_facts(&mut store, &mut index, tok, &raws, "policy", 20_522);
    let bpack = Bpack::from_bytes(compile_to_bytes(
        &store,
        &index,
        tok,
        &BuildOptions::default(),
    ))
    .expect("dim3 bpack");
    let mut engine = OverlayEngine::from_bpack(bpack);
    let tree = BsrcMerkleTree::build(source_buf.as_bytes());

    let mut pre_update_certs = Vec::with_capacity(updates.len());
    for (i, &fid) in base_ids.iter().enumerate() {
        let cert = BproofCertificate::issue_from_engine(
            &engine,
            &tree,
            BproofIssueParams {
                manifest_gen: engine.manifest_generation(),
                as_of_day: 20_525,
                min_trust_tier: TRUST_TIER_L1_CORROBORATED,
                ..BproofIssueParams::default()
            },
            &[(fid, TRUST_TIER_L1_CORROBORATED)],
        )
        .unwrap_or_else(|e| panic!("pre-update cert {i}: {e}"));
        pre_update_certs.push(cert);
    }

    let mut active_recall_ok = 0usize;
    let mut stale_contradiction_caught = 0usize;

    for (i, (ent, old_v, new_v)) in updates.iter().enumerate() {
        let old_fid = base_ids[i];
        let new_stmt = format!("{ent} rate limit is {new_v} req/s on 2026-11-20.");
        let (new_ids, superseded) = engine
            .upsert_fact_auto_supersede(tok, &new_stmt, "policy", None, Vec::new())
            .expect("temporal upsert");

        let q = format!("{ent} rate limit");
        let (hits, stats) = engine.search(tok, &q, std::slice::from_ref(ent), None, 8);
        let packed = engine.pack_hits(tok, &hits, 128, 0.0, stats);

        let superseded_exact = superseded.contains(&old_fid);
        let old_excluded = !packed.hits.iter().any(|h| h.fact_id == old_fid);
        let new_hit_valid = packed
            .hits
            .iter()
            .find(|h| new_ids.contains(&h.fact_id))
            .is_some_and(|h| {
                let txt = tok.decode(&engine.hit_tokens(h));
                txt.contains(ent.as_str())
                    && txt.contains(&new_v.to_string())
                    && !txt.contains(&format!(" {old_v} "))
            });
        if superseded_exact && old_excluded && new_hit_valid && !packed.text.contains(&format!(" {old_v} "))
        {
            active_recall_ok += 1;
        }

        let ctx = BproofVerifyContext {
            engine: Some(&engine),
            required_min_trust_tier: TRUST_TIER_L1_CORROBORATED,
            ..BproofVerifyContext::default()
        };
        let audit = verify_bproof_offline(&pre_update_certs[i], source_buf.as_bytes(), &ctx);
        if !audit.valid
            && audit.reject_reason == Some(BproofRejectReason::FactRevoked { fact_id: old_fid })
        {
            stale_contradiction_caught += 1;
        }
    }

    let sup_acc = (active_recall_ok as f64) / (updates.len() as f64);
    let contra_acc = (stale_contradiction_caught as f64) / (updates.len() as f64);
    let score = 0.5 * sup_acc + 0.5 * contra_acc;
    let threshold = 0.95;

    SigmaDimensionScore {
        id: 3,
        key: "temporal_update_and_contradiction_accuracy",
        title: "Temporal Update & Contradiction Detection Accuracy",
        score,
        target_threshold: threshold,
        passed: score >= threshold,
        elapsed_us: t0.elapsed().as_nanos() as f64 / 1_000.0,
        primary_metric_label: "Supersede / Revoke",
        primary_metric_display: format!("{:.0}% / {:.0}%", sup_acc * 100.0, contra_acc * 100.0),
        details: detail_map(vec![
            ("temporal_supersession_accuracy", JsonVal::Num(round4(sup_acc))),
            (
                "stale_proof_contradiction_rejection",
                JsonVal::Num(round4(contra_acc)),
            ),
        ]),
    }
}

// ---------------------------------------------------------------------------
// Dimension 4: Prefix Stability & Multi-Turn Delta Efficiency
// ---------------------------------------------------------------------------

fn eval_dim4_prefix_stability_and_delta<T: Tokenizer>(
    rng: &mut ProceduralRng,
    tok: &T,
    digest_acc: &mut Vec<u8>,
) -> SigmaDimensionScore {
    let t0 = Instant::now();
    let mut store = Store::new();
    let mut index = Index::new();
    let mut raws = Vec::new();
    let mut specs: Vec<(String, u32, String)> = Vec::new();

    for i in 0..8 {
        let ent = rng.synth_entity(300 + i);
        let cap = 64 + (i as u32) * 48 + rng.range_u32(1, 31);
        let chan_tag = format!("Subchan{i}v{}", rng.range_u32(10, 99));
        let stmt = format!(
            "{ent} persistent KV ring buffer capacity is {cap} MiB on {chan_tag}."
        );
        digest_acc.extend_from_slice(stmt.as_bytes());
        raws.push(RawFact {
            statement: stmt.clone(),
            source_span: (0, stmt.len()),
            aliases: vec![],
            title: Some(format!("kv:{i}")),
        });
        specs.push((ent, cap, chan_tag));
    }

    let dim4_ids = ingest_raw_facts(&mut store, &mut index, tok, &raws, "session", 20_800);
    let bpack = Bpack::from_bytes(compile_to_bytes(
        &store,
        &index,
        tok,
        &BuildOptions::default(),
    ))
    .expect("dim4 bpack");
    let mut engine = OverlayEngine::from_bpack(bpack);
    engine.pin_session_anchor("sigma-bench-sess", dim4_ids[0]);

    let mut prev_prefix: Vec<u32> = Vec::new();
    let mut monotonic_turns = 0usize;
    let turn_schedule = [0usize, 1, 1, 2, 3, 2];
    let total_turns = turn_schedule.len();

    for (turn_idx, &ent_idx) in turn_schedule.iter().enumerate() {
        let (ref ent, _, _) = specs[ent_idx];
        let q = format!("Inspect {ent} persistent KV ring buffer capacity");
        let res = engine.session_turn(tok, "sigma-bench-sess", &q, 384, 0.65, 16);
        if turn_idx == 0 {
            if !res.resident_prefix_tokens.is_empty() {
                monotonic_turns += 1;
            }
        } else {
            let is_monotonic_prefix = res.resident_prefix_tokens.len() >= prev_prefix.len()
                && res.resident_prefix_tokens[..prev_prefix.len()] == prev_prefix[..];
            if is_monotonic_prefix && res.prefix_reused {
                monotonic_turns += 1;
            }
        }
        prev_prefix = res.resident_prefix_tokens;
    }

    // Multi-turn preconscious delta efficiency across 3 unseen entities:
    // 1. Turn 1 MUST retrieve the exact target entity + capacity MiB within budget.
    // 2. Turn 2 issues a REPHRASED query containing brand-new query words (`Audit`, `{chan_tag}`, `allocation`)
    //    so `novel_triggers` is non-empty and search runs, proving fact-level `emitted_facts` delta suppression!
    // 3. Turn 3 exact-repeat query also emits 0 redundant delta tokens.
    let probe_indices = [5usize, 6, 7];
    let mut delta_trials_ok = 0usize;
    let mut first_novel_tokens_sample = 0usize;

    for &p_idx in &probe_indices {
        let (ref unseen_ent, expected_cap, ref chan_tag) = specs[p_idx];
        let sess_name = format!("sigma-bench-pre-{p_idx}");

        let first_delta = engine.preconscious_delta_repack(
            tok,
            &sess_name,
            &format!("Checking {unseen_ent} ring buffer"),
            None,
            128,
            12,
        );
        if p_idx == 6 {
            first_novel_tokens_sample = first_delta.delta_tokens;
        }
        let turn1_has_target = first_delta.triggered
            && first_delta.delta_tokens > 0
            && first_delta.delta_tokens <= 128
            && first_delta.delta_premise.contains(unseen_ent.as_str())
            && first_delta
                .delta_premise
                .contains(&format!("{expected_cap} MiB"));

        let rephrased_delta = engine.preconscious_delta_repack(
            tok,
            &sess_name,
            &format!("Audit {unseen_ent} {chan_tag} allocation"),
            None,
            128,
            12,
        );
        let turn2_rephrase_suppressed = !rephrased_delta.novel_triggers.is_empty()
            && !rephrased_delta.triggered
            && rephrased_delta.delta_tokens == 0
            && !rephrased_delta.delta_premise.contains(unseen_ent.as_str());

        let exact_repeat = engine.preconscious_delta_repack(
            tok,
            &sess_name,
            &format!("Checking {unseen_ent} ring buffer"),
            None,
            128,
            12,
        );
        let turn3_repeat_zero = !exact_repeat.triggered && exact_repeat.delta_tokens == 0;

        if turn1_has_target && turn2_rephrase_suppressed && turn3_repeat_zero {
            delta_trials_ok += 1;
        }
    }

    let delta_eff = (delta_trials_ok as f64) / (probe_indices.len() as f64);
    let prefix_rate = (monotonic_turns as f64) / (total_turns as f64);
    let score = 0.65 * prefix_rate + 0.35 * delta_eff;
    let threshold = 0.95;

    SigmaDimensionScore {
        id: 4,
        key: "prefix_stability_and_delta_efficiency",
        title: "Prefix Stability & Multi-Turn Delta Efficiency",
        score,
        target_threshold: threshold,
        passed: score >= threshold,
        elapsed_us: t0.elapsed().as_nanos() as f64 / 1_000.0,
        primary_metric_label: "KV Monotonic / Delta-Suppr",
        primary_metric_display: format!("{:.0}% / {:.0}%", prefix_rate * 100.0, delta_eff * 100.0),
        details: detail_map(vec![
            (
                "monotonic_prefix_stability",
                JsonVal::Num(round4(prefix_rate)),
            ),
            (
                "rephrased_fact_delta_suppression",
                JsonVal::Num(round4(delta_eff)),
            ),
            (
                "final_resident_prefix_tokens",
                JsonVal::UInt(prev_prefix.len() as u64),
            ),
            (
                "first_novel_delta_tokens",
                JsonVal::UInt(first_novel_tokens_sample as u64),
            ),
        ]),
    }
}

struct Dim5CaseSpec {
    entity: String,
    exact_tag_a: String,
    val_a: String,
    val_b: String,
    id_lab_a_primary: FactId,
    id_lab_a_duplicate: FactId,
    id_lab_b_conflict: FactId,
}

// ---------------------------------------------------------------------------
// Dimension 5: Multi-Source Independence & Summary-Drift Immunity
// ---------------------------------------------------------------------------

fn hit_pack_name(engine: &OverlayEngine, source: OverlaySource) -> Option<&str> {
    match source {
        OverlaySource::Base { dense_id } => engine.base().fact_pack_name(dense_id),
        OverlaySource::Shard {
            shard_idx,
            dense_id,
        } => engine
            .shards()
            .get(shard_idx as usize)
            .and_then(|s| s.bpack.fact_pack_name(dense_id)),
        OverlaySource::Delta => None,
    }
}

fn eval_dim5_multisource_and_drift_immunity<T: Tokenizer>(
    rng: &mut ProceduralRng,
    tok: &T,
    digest_acc: &mut Vec<u8>,
) -> SigmaDimensionScore {
    let t0 = Instant::now();
    let mut store = Store::new();
    let mut index = Index::new();
    let mut source_buf = String::with_capacity(6144);
    let mut raws_lab_a_primary = Vec::new();
    let mut raws_lab_a_dup = Vec::new();
    let mut raws_lab_b = Vec::new();
    let mut raw_specs: Vec<(String, String, String, String)> = Vec::new();

    for i in 0..6 {
        let ent = rng.synth_entity(400 + i);
        let whole = 12 + (i as u32) * 12 + rng.range_u32(0, 7);
        let dec = 101 + (i as u32) * 131 + rng.range_u32(0, 97);
        let exact_val = format!("{whole}.{dec}");
        let alt_val = format!("{}.{}", whole + 4, dec);
        let tag_a = format!("[calibrated: ISO-17025-LabA-{i}]");
        let tag_b = format!("[calibrated: ISO-17025-LabB-{i}]");

        let verbatim_a = format!(
            "{ent} primary sensor calibration constant is {exact_val} mV/K {tag_a}."
        );
        let st_a = source_buf.len();
        source_buf.push_str(&verbatim_a);
        source_buf.push('\n');

        let verbatim_b = format!(
            "{ent} primary sensor calibration constant is {alt_val} mV/K {tag_b}."
        );
        let st_b = source_buf.len();
        source_buf.push_str(&verbatim_b);
        source_buf.push('\n');

        let compact_a = format!("{ent} primary sensor calibration constant is {exact_val} mV/K.");
        // Near-identical duplicate paraphrase from Lab A (distinct FactId, identical stems & numeric reading).
        let duplicate_a =
            format!("Primary sensor calibration constant for {ent} is {exact_val} mV/K.");
        let conflict_b = format!("{ent} primary sensor calibration constant is {alt_val} mV/K.");

        raws_lab_a_primary.push(RawFact {
            statement: compact_a,
            source_span: (st_a, st_a + verbatim_a.len()),
            aliases: vec![],
            title: Some(format!("labA-primary:{i}")),
        });
        raws_lab_a_dup.push(RawFact {
            statement: duplicate_a,
            source_span: (st_a, st_a + verbatim_a.len()),
            aliases: vec![],
            title: Some(format!("labA-dup:{i}")),
        });
        raws_lab_b.push(RawFact {
            statement: conflict_b,
            source_span: (st_b, st_b + verbatim_b.len()),
            aliases: vec![],
            title: Some(format!("labB:{i}")),
        });
        raw_specs.push((ent, tag_a, exact_val, alt_val));
    }

    digest_acc.extend_from_slice(source_buf.as_bytes());
    let bsrc = build_in_memory_bsrc(&source_buf);
    // Ingest under distinct `source_pack` names `"lab_a"` and `"lab_b"`!
    let ids_a1 = ingest_raw_facts(&mut store, &mut index, tok, &raws_lab_a_primary, "lab_a", 20_800);
    let ids_a_dup = ingest_raw_facts(&mut store, &mut index, tok, &raws_lab_a_dup, "lab_a", 20_800);
    let ids_b = ingest_raw_facts(&mut store, &mut index, tok, &raws_lab_b, "lab_b", 20_800);

    let cases: Vec<Dim5CaseSpec> = raw_specs
        .into_iter()
        .enumerate()
        .map(|(i, (entity, exact_tag_a, val_a, val_b))| Dim5CaseSpec {
            entity,
            exact_tag_a,
            val_a,
            val_b,
            id_lab_a_primary: ids_a1[i],
            id_lab_a_duplicate: ids_a_dup[i],
            id_lab_b_conflict: ids_b[i],
        })
        .collect();

    let bpack = Bpack::from_bytes(compile_to_bytes(
        &store,
        &index,
        tok,
        &BuildOptions::default(),
    ))
    .expect("dim5 bpack");
    let engine = OverlayEngine::from_bpack(bpack);

    let mut conflict_and_dedup_ok = 0usize;
    let mut drift_immune_verbatim = 0usize;

    for c in &cases {
        if c.id_lab_a_primary == c.id_lab_a_duplicate {
            continue;
        }
        let q = format!("{} sensor calibration constant", c.entity);
        let (hits, stats) = engine.search(tok, &q, std::slice::from_ref(&c.entity), None, 12);

        // Verify all 3 distinct facts (Lab A primary, Lab A duplicate, Lab B conflict) exist in raw hits.
        let raw_has_all_3 = hits.iter().any(|h| h.fact_id == c.id_lab_a_primary)
            && hits.iter().any(|h| h.fact_id == c.id_lab_a_duplicate)
            && hits.iter().any(|h| h.fact_id == c.id_lab_b_conflict);

        let dedup_pack =
            engine.pack_hits_dedup(tok, &hits, 250, 0.0, DEFAULT_DEDUP_THRESHOLD, stats);

        let mut lab_a_surviving = 0usize;
        let mut lab_a_val_ok = false;
        let mut lab_b_surviving = 0usize;
        let mut lab_b_val_ok = false;

        for h in &dedup_pack.hits {
            let p_name = hit_pack_name(&engine, h.source);
            let txt = tok.decode(&engine.hit_tokens(h));
            if h.fact_id == c.id_lab_a_primary || h.fact_id == c.id_lab_a_duplicate {
                if p_name == Some("lab_a") {
                    lab_a_surviving += 1;
                    if txt.contains(c.entity.as_str()) && txt.contains(c.val_a.as_str()) {
                        lab_a_val_ok = true;
                    }
                }
            } else if h.fact_id == c.id_lab_b_conflict && p_name == Some("lab_b") {
                lab_b_surviving += 1;
                if txt.contains(c.entity.as_str()) && txt.contains(c.val_b.as_str()) {
                    lab_b_val_ok = true;
                }
            }
        }

        // Both distinct sources ("lab_a" and "lab_b") MUST survive, while Lab A's duplicate MUST be deduplicated to 1!
        if raw_has_all_3
            && lab_a_surviving == 1
            && lab_a_val_ok
            && lab_b_surviving == 1
            && lab_b_val_ok
        {
            conflict_and_dedup_ok += 1;
        }

        // Verbatim promotion from .bsrc recovers exact ISO-17025 qualifier + unrounded decimals (absent without .bsrc).
        let q_toks = tok.encode_text(&q);
        let (bhits, _) = engine.base().search_block_max_wand(&q_toks, None, None, 8);
        let promoted =
            engine
                .base()
                .pack_with_verbatim_promotion(tok, &bhits, 250, Some(&bsrc), 3);
        let promoted_txt = tok.decode(&promoted);
        let without_bsrc =
            engine
                .base()
                .pack_with_verbatim_promotion(tok, &bhits, 250, None, 3);
        let without_bsrc_txt = tok.decode(&without_bsrc);
        if promoted_txt.contains(c.entity.as_str())
            && promoted_txt.contains(c.val_a.as_str())
            && promoted_txt.contains(c.exact_tag_a.as_str())
            && !without_bsrc_txt.contains(c.exact_tag_a.as_str())
        {
            drift_immune_verbatim += 1;
        }
    }

    let indep_rate = (conflict_and_dedup_ok as f64) / (cases.len() as f64);
    let drift_immunity = (drift_immune_verbatim as f64) / (cases.len() as f64);
    let score = 0.5 * indep_rate + 0.5 * drift_immunity;
    let threshold = 0.95;

    SigmaDimensionScore {
        id: 5,
        key: "multisource_independence_and_drift_immunity",
        title: "Multi-Source Independence & Summary-Drift Immunity",
        score,
        target_threshold: threshold,
        passed: score >= threshold,
        elapsed_us: t0.elapsed().as_nanos() as f64 / 1_000.0,
        primary_metric_label: "Multi-Pack+Dedup / Zero-Drift",
        primary_metric_display: format!(
            "{:.0}% / {:.0}%",
            indep_rate * 100.0,
            drift_immunity * 100.0
        ),
        details: detail_map(vec![
            (
                "independent_numeric_conflict_survival",
                JsonVal::Num(round4(indep_rate)),
            ),
            (
                "verbatim_summary_drift_immunity",
                JsonVal::Num(round4(drift_immunity)),
            ),
        ]),
    }
}

// ---------------------------------------------------------------------------
// Dimension 6: Snapshot Diff & Merge Determinism
// ---------------------------------------------------------------------------

fn live_fact_id_set(bp: &Bpack, tb: Option<&Tombstone>) -> BTreeSet<FactId> {
    let mut s = BTreeSet::new();
    for d in 0..bp.num_facts() {
        if tb.is_some_and(|t| t.is_dead(d)) {
            continue;
        }
        if let Some(m) = bp.fact_meta(d) {
            if !m.is_superseded() {
                s.insert(m.fact_id_hash);
            }
        }
    }
    s
}

fn compute_snapshot_diff(
    snap_a: &Bpack,
    tomb_a: Option<&Tombstone>,
    snap_b: &Bpack,
    tomb_b: Option<&Tombstone>,
) -> (BTreeSet<FactId>, BTreeSet<FactId>, BTreeSet<FactId>) {
    let set_a = live_fact_id_set(snap_a, tomb_a);
    let set_b = live_fact_id_set(snap_b, tomb_b);
    let added: BTreeSet<FactId> = set_b.difference(&set_a).copied().collect();
    let removed: BTreeSet<FactId> = set_a.difference(&set_b).copied().collect();
    let unchanged: BTreeSet<FactId> = set_a.intersection(&set_b).copied().collect();
    (added, removed, unchanged)
}

fn eval_dim6_snapshot_diff_and_merge<T: Tokenizer>(
    rng: &mut ProceduralRng,
    tok: &T,
    digest_acc: &mut Vec<u8>,
) -> SigmaDimensionScore {
    let t0 = Instant::now();
    let mut store_a = Store::new();
    let mut idx_a = Index::new();
    let mut store_b = Store::new();
    let mut idx_b = Index::new();

    let mut shared_raws = Vec::new();
    let mut branch_b_only = Vec::new();
    for i in 0..8 {
        let ent = rng.synth_entity(500 + i);
        let v = 10 + (i as u32) * 11 + rng.range_u32(0, 7);
        let stmt = format!("{ent} invariant epoch counter is {v}.");
        digest_acc.extend_from_slice(stmt.as_bytes());
        shared_raws.push(RawFact {
            statement: stmt.clone(),
            source_span: (0, stmt.len()),
            aliases: vec![],
            title: Some(format!("shared:{i}")),
        });
    }
    for i in 0..4 {
        let ent = rng.synth_entity(550 + i);
        let v = 100 + (i as u32) * 150 + rng.range_u32(0, 99);
        let stmt = format!("{ent} newly merged capability vector is {v}.");
        digest_acc.extend_from_slice(stmt.as_bytes());
        branch_b_only.push(RawFact {
            statement: stmt.clone(),
            source_span: (0, stmt.len()),
            aliases: vec![],
            title: Some(format!("branchB:{i}")),
        });
    }

    let ids_a = ingest_raw_facts(&mut store_a, &mut idx_a, tok, &shared_raws, "git", 20_800);
    let _ = ingest_raw_facts(&mut store_b, &mut idx_b, tok, &shared_raws, "git", 20_800);
    let ids_b_new =
        ingest_raw_facts(&mut store_b, &mut idx_b, tok, &branch_b_only, "git", 20_801);

    let pack_a = Bpack::from_bytes(compile_to_bytes(
        &store_a,
        &idx_a,
        tok,
        &BuildOptions::default(),
    ))
    .expect("pack_a");
    let pack_b = Bpack::from_bytes(compile_to_bytes(
        &store_b,
        &idx_b,
        tok,
        &BuildOptions::default(),
    ))
    .expect("pack_b");

    // Tombstone 2 specific shared facts in snapshot B (`ids_a[0]` and `ids_a[1]`).
    let expected_removed: BTreeSet<FactId> = [ids_a[0], ids_a[1]].into_iter().collect();
    let expected_unchanged: BTreeSet<FactId> = ids_a[2..].iter().copied().collect();
    let expected_added: BTreeSet<FactId> = ids_b_new.iter().copied().collect();
    let expected_merged: BTreeSet<FactId> = expected_unchanged
        .union(&expected_added)
        .copied()
        .collect();

    let mut tomb_b = Tombstone::new(pack_b.num_facts());
    let mut killed = 0usize;
    for d in 0..pack_b.num_facts() {
        if let Some(m) = pack_b.fact_meta(d) {
            if expected_removed.contains(&m.fact_id_hash) {
                tomb_b.mark_dead(d);
                killed += 1;
            }
        }
    }

    // Compare exact `BTreeSet<FactId>` membership across added, removed, and retained sets!
    let (added, removed, unchanged) = compute_snapshot_diff(&pack_a, None, &pack_b, Some(&tomb_b));
    let diff_exact = killed == 2
        && added == expected_added
        && removed == expected_removed
        && unchanged == expected_unchanged;

    let mut tomb_a_for_merge = Tombstone::new(pack_a.num_facts());
    for d in 0..pack_a.num_facts() {
        if let Some(m) = pack_a.fact_meta(d) {
            if expected_removed.contains(&m.fact_id_hash) {
                tomb_a_for_merge.mark_dead(d);
            }
        }
    }
    let merge_inputs = [
        (&pack_a, Some(&tomb_a_for_merge)),
        (&pack_b, Some(&tomb_b)),
    ];
    let merged_bytes_1 =
        merge_bpacks_to_bytes(&merge_inputs, &BuildOptions::default()).expect("merge 1");
    let merged_bytes_2 =
        merge_bpacks_to_bytes(&merge_inputs, &BuildOptions::default()).expect("merge 2");
    let h1 = hash256(&merged_bytes_1);
    let h2 = hash256(&merged_bytes_2);
    let merged_pack = Bpack::from_bytes(merged_bytes_1).expect("merged bpack");
    let actual_merged_ids = live_fact_id_set(&merged_pack, None);

    let merge_deterministic = h1 == h2
        && merged_pack.verify_integrity().is_ok()
        && merged_pack.num_facts() as usize == expected_merged.len()
        && actual_merged_ids == expected_merged;

    let score = 0.5 * f64::from(u8::from(diff_exact))
        + 0.5 * f64::from(u8::from(merge_deterministic));

    SigmaDimensionScore {
        id: 6,
        key: "snapshot_diff_and_merge_determinism",
        title: "Snapshot Diff & Merge Determinism",
        score,
        target_threshold: 1.0,
        passed: score == 1.0,
        elapsed_us: t0.elapsed().as_nanos() as f64 / 1_000.0,
        primary_metric_label: "Exact Set + Digest",
        primary_metric_display: format!(
            "{} (+{} / -{})",
            if diff_exact && merge_deterministic {
                "MATCH"
            } else {
                "DRIFT"
            },
            added.len(),
            removed.len()
        ),
        details: detail_map(vec![
            ("diff_added", JsonVal::UInt(added.len() as u64)),
            ("diff_removed", JsonVal::UInt(removed.len() as u64)),
            ("diff_unchanged", JsonVal::UInt(unchanged.len() as u64)),
            ("diff_exact_sets", JsonVal::Bool(diff_exact)),
            ("merge_exact_sets_and_digest", JsonVal::Bool(merge_deterministic)),
            ("merged_bpack_sha256", JsonVal::Str(hex_encode_32(&h1))),
        ]),
    }
}

// ---------------------------------------------------------------------------
// Dimension 7: < 100µs Bproof Offline Audit Latency & Tamper Rejection (100%)
// ---------------------------------------------------------------------------

fn eval_dim7_bproof_audit_and_tamper<T: Tokenizer>(
    rng: &mut ProceduralRng,
    tok: &T,
    digest_acc: &mut Vec<u8>,
) -> (SigmaDimensionScore, f64, f64) {
    let t0 = Instant::now();
    let mut store = Store::new();
    let mut index = Index::new();
    let mut source_buf = String::with_capacity(20_000);
    let mut raws = Vec::new();
    let mut span_coords = Vec::new();

    for i in 0..10 {
        let ent = rng.synth_entity(600 + i);
        let checksum_val = rng.range_u32(10_000, 99_999);
        let stmt = format!(
            "{ent} sovereign page-sealed invariant value is {checksum_val} on 2026-12-16."
        );
        let st = source_buf.len();
        source_buf.push_str(&stmt);
        source_buf.push('\n');
        raws.push(RawFact {
            statement: stmt.clone(),
            source_span: (st, st + stmt.len()),
            aliases: vec![],
            title: Some(format!("proof:{i}")),
        });
        span_coords.push((st, stmt.len()));
        for p in 0..24 {
            source_buf.push_str(&format!(
                "PagePaddingBlock-{i}-{p}: deterministic verifiable sidecar filler bytes.\n"
            ));
        }
    }

    digest_acc.extend_from_slice(source_buf.as_bytes());
    let bsrc = build_in_memory_bsrc(&source_buf);
    let bsrc_bytes = bsrc.as_str().as_bytes();
    let tree = BsrcMerkleTree::from_bsrc_store(&bsrc);

    let fact_ids = ingest_raw_facts(&mut store, &mut index, tok, &raws, "bproof", 20_804);
    let bpack = Bpack::from_bytes(compile_to_bytes(
        &store,
        &index,
        tok,
        &BuildOptions::default(),
    ))
    .expect("dim7 bpack");
    let mut engine = OverlayEngine::from_bpack(bpack);

    let sla_cert = BproofCertificate::issue_from_engine(
        &engine,
        &tree,
        BproofIssueParams {
            manifest_gen: engine.manifest_generation(),
            as_of_day: 20_804,
            modality: 1,
            conformal_alpha_q8: 13,
            min_trust_tier: TRUST_TIER_L1_CORROBORATED,
            unsat_checked: true,
        },
        &[
            (fact_ids[0], TRUST_TIER_L2_VERIFIED),
            (fact_ids[1], TRUST_TIER_L1_CORROBORATED),
        ],
    )
    .expect("sla_cert");

    let valid_ctx = BproofVerifyContext {
        expected_merkle_root: Some(tree.root()),
        expected_commitment_digest: None,
        expected_manifest_gen: Some(engine.manifest_generation()),
        required_as_of_day: Some(20_804),
        required_min_trust_tier: TRUST_TIER_L1_CORROBORATED,
        require_unsat_checked: true,
        max_conformal_alpha_q8: Some(25),
        engine: Some(&engine),
        revoked_fact_ids: &[],
        live_trust_tiers: &[],
        expected_fact_spans: &[],
        enforce_bitemporal_window: true,
        full_source_audit: false,
    };

    let _warm = verify_bproof_offline(&sla_cert, bsrc_bytes, &valid_ctx);
    let mut samples_ns = Vec::with_capacity(21);
    let mut valid_passes = 0usize;
    for _ in 0..21 {
        let rep = verify_bproof_offline(&sla_cert, bsrc_bytes, &valid_ctx);
        if rep.valid {
            valid_passes += 1;
        }
        samples_ns.push(rep.elapsed_ns);
    }
    samples_ns.sort_unstable();
    let median_us = (samples_ns[samples_ns.len() / 2] as f64) / 1_000.0;

    let mut tamper_rejected = 0usize;
    let total_tamper_trials = 30usize;

    for i in 0..10 {
        let cert_i = BproofCertificate::issue_from_engine(
            &engine,
            &tree,
            BproofIssueParams {
                min_trust_tier: TRUST_TIER_L1_CORROBORATED,
                ..BproofIssueParams::default()
            },
            &[(fact_ids[i], TRUST_TIER_L1_CORROBORATED)],
        )
        .expect("cert_i");

        // (A) 1-byte .bsrc bit-flip inside span i
        let (st, len) = span_coords[i];
        let mut tampered_bsrc = bsrc_bytes.to_vec();
        let flip_idx = st + ((rng.next_u64() % (len as u64)) as usize);
        tampered_bsrc[flip_idx] ^= 0x01;
        let rep_byte =
            verify_bproof_offline(&cert_i, &tampered_bsrc, &BproofVerifyContext::default());
        if !rep_byte.valid
            && matches!(
                rep_byte.reject_reason,
                Some(BproofRejectReason::MerkleProofFailed { .. })
            )
        {
            tamper_rejected += 1;
        }

        // (B) Live trust-tier demotion to ColdArchive
        let demoted = [(fact_ids[i], TRUST_TIER_COLD_ARCHIVE)];
        let tier_ctx = BproofVerifyContext {
            required_min_trust_tier: TRUST_TIER_L1_CORROBORATED,
            live_trust_tiers: &demoted,
            ..BproofVerifyContext::default()
        };
        let rep_tier = verify_bproof_offline(&cert_i, bsrc_bytes, &tier_ctx);
        if !rep_tier.valid
            && matches!(
                rep_tier.reject_reason,
                Some(BproofRejectReason::TrustTierMismatch { .. })
            )
        {
            tamper_rejected += 1;
        }

        // (C) Tombstone revocation in OverlayEngine (.btomb)
        let _ = engine.tombstone_fact(fact_ids[i]);
        let tomb_ctx = BproofVerifyContext {
            engine: Some(&engine),
            required_min_trust_tier: TRUST_TIER_L1_CORROBORATED,
            ..BproofVerifyContext::default()
        };
        let rep_tomb = verify_bproof_offline(&cert_i, bsrc_bytes, &tomb_ctx);
        if !rep_tomb.valid
            && rep_tomb.reject_reason
                == Some(BproofRejectReason::FactRevoked {
                    fact_id: fact_ids[i],
                })
        {
            tamper_rejected += 1;
        }
    }

    let valid_rate = (valid_passes as f64) / 21.0;
    let rejection_rate = (tamper_rejected as f64) / (total_tamper_trials as f64);
    let sla_ok = median_us < 100.0;
    let score = if sla_ok {
        0.5 * valid_rate + 0.5 * rejection_rate
    } else {
        0.5 * rejection_rate
    };

    let dim = SigmaDimensionScore {
        id: 7,
        key: "bproof_offline_audit_and_tamper_rejection",
        title: "Sub-100us Bproof Offline Audit & Tamper Rejection",
        score,
        target_threshold: 1.0,
        passed: valid_rate == 1.0 && rejection_rate == 1.0 && sla_ok,
        elapsed_us: t0.elapsed().as_nanos() as f64 / 1_000.0,
        primary_metric_label: "Median Audit / Reject",
        primary_metric_display: format!("{median_us:.2} us / {:.1}%", rejection_rate * 100.0),
        details: detail_map(vec![
            ("median_verify_us", JsonVal::Num(round3(median_us))),
            ("within_100us_sla", JsonVal::Bool(sla_ok)),
            (
                "tamper_trials_total",
                JsonVal::UInt(total_tamper_trials as u64),
            ),
            (
                "tamper_trials_rejected",
                JsonVal::UInt(tamper_rejected as u64),
            ),
            (
                "tamper_rejection_rate",
                JsonVal::Num(round4(rejection_rate)),
            ),
            ("bsrc_pages", JsonVal::UInt(tree.num_pages() as u64)),
        ]),
    };

    (dim, median_us, rejection_rate)
}

// ---------------------------------------------------------------------------
// Public entry points
// ---------------------------------------------------------------------------

/// Execute the complete deterministic, zero-GPU, zero-network 7-Dimensional
/// Babelea Sigma Benchmark Suite using the shared `o200k_base` BPE tokenizer.
pub fn run_sigma_benchmark_suite(seed: u64) -> SigmaBenchReport {
    run_sigma_benchmark_suite_with_tokenizer(seed, bench_tokenizer())
}

/// Execute the 7-Dimensional Babelea Sigma Benchmark Suite with an explicit [`Tokenizer`].
pub fn run_sigma_benchmark_suite_with_tokenizer<T: Tokenizer>(
    seed: u64,
    tokenizer: &T,
) -> SigmaBenchReport {
    let suite_start = Instant::now();
    let mut rng = ProceduralRng::new(seed);
    let mut digest_acc = Vec::with_capacity(32_768);
    digest_acc.extend_from_slice(&seed.to_le_bytes());

    let d1 = eval_dim1_budget_and_scope(&mut rng, tokenizer, &mut digest_acc);
    let d2 = eval_dim2_multilingual_and_dsl(&mut rng, tokenizer, &mut digest_acc);
    let d3 = eval_dim3_temporal_and_contradiction(&mut rng, tokenizer, &mut digest_acc);
    let d4 = eval_dim4_prefix_stability_and_delta(&mut rng, tokenizer, &mut digest_acc);
    let d5 = eval_dim5_multisource_and_drift_immunity(&mut rng, tokenizer, &mut digest_acc);
    let d6 = eval_dim6_snapshot_diff_and_merge(&mut rng, tokenizer, &mut digest_acc);
    let (d7, median_verify_us, tamper_rejection_rate) =
        eval_dim7_bproof_audit_and_tamper(&mut rng, tokenizer, &mut digest_acc);

    let dimensions = vec![d1, d2, d3, d4, d5, d6, d7];
    let overall_score =
        dimensions.iter().map(|d| d.score).sum::<f64>() / (dimensions.len() as f64);
    let all_passed = dimensions.iter().all(|d| d.passed);
    let corpus_digest_hex = hex_encode_32(&hash256(&digest_acc));
    let total_elapsed_ms = (suite_start.elapsed().as_nanos() as f64) / 1_000_000.0;

    SigmaBenchReport {
        seed,
        corpus_digest_hex,
        dimensions,
        overall_score,
        bproof_median_verify_us: median_verify_us,
        bproof_tamper_rejection_rate: tamper_rejection_rate,
        total_elapsed_ms,
        all_passed,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_procedural_rng_produces_distinct_reproducible_corpora() {
        let mut r1 = ProceduralRng::new(42);
        let mut r2 = ProceduralRng::new(42);
        let mut r3 = ProceduralRng::new(43);
        let e1 = r1.synth_entity(0);
        let e2 = r2.synth_entity(0);
        let e3 = r3.synth_entity(0);
        assert_eq!(e1, e2);
        assert_ne!(e1, e3);
    }

    #[test]
    fn synth_en_katakana_pair_never_overflows_on_extreme_indices_or_seeds() {
        // Test usize::MAX index and extreme seeds in debug mode (with overflow checks active).
        for seed in [0u64, 1, u64::MAX, 0x9E37_79B9_7F4A_7C15, 20_261_216] {
            let mut rng = ProceduralRng::new(seed);
            let (en, ja) = rng.synth_en_katakana_pair(usize::MAX);
            assert!(!en.is_empty());
            assert!(!ja.is_empty());
        }
    }
}
