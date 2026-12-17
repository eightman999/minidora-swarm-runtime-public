//! Phase 6B Sub-Issue #23: Zero-LLM Query Modality Classifier & 40-Bit Bloom
//! 4-Term Monotone Submodular Packer with 1-Pass `TypedVerbatimSkeleton`.
//!
//! Combines:
//! 1. Multilingual (`EN`/`JA`/`ZH`) deterministic query modality routing
//!    ([`classify_query_modality`] -> `Current`, `AsOf(i32)`, `Diff`, `Aggregate`).
//! 2. 4-term monotone submodular objective:
//!    $$F(S) = F_{\text{rel}}(S) + F_{\text{cov}}(S) + F_{\text{fac}}(S) + F_{\text{div}}(S)$$
//!    evaluated via 1-cycle 40-bit Content Bloom bitwise coverage
//!    `((!covered_bloom40) & cand.bloom40 & mask40).count_ones()` aligned with
//!    `.bpack` v2 `FactMetaV2` (`crate::reasoning::compute_fact_content_bloom40`).
//! 3. Upper-bound pruned Lin–Bilmes cost-normalized greedy optimization with singleton/pair fallback.
//! 4. `Diff` mode `[prev, curr]` (and chained `A -> B -> C`) transition-pair bundling across
//!    both verbatim and skeleton tiers, plus strict real-tokenizer (`Tokenizer` / `O200kTokenizer`)
//!    token-budget compliance so rendered frames never exceed `budget_tokens`.

use std::sync::OnceLock;

use crate::fact::FactId;
use crate::tokenizer::{O200kTokenizer, Tokenizer};

/// Mask selecting the low 40 content-Bloom bits stored in `FactMetaV2::content_bloom40()`.
pub const BLOOM40_MASK: u64 = (1u64 << 40) - 1;

/// Returns a process-wide cached [`O200kTokenizer`] instance so repeated packing calls
/// incur zero BPE rank-table reload overhead.
pub fn default_o200k_tokenizer() -> &'static O200kTokenizer {
    static INSTANCE: OnceLock<O200kTokenizer> = OnceLock::new();
    INSTANCE.get_or_init(O200kTokenizer::new)
}

/// Precomputed concave diversity increments $\sqrt{k + 1} - \sqrt{k}$ for $k \in 0..16$.
const SQRT_DIFF_LUT: [f64; 16] = [
    1.000_000_000_000_00,
    0.414_213_562_373_10,
    0.317_837_245_195_78,
    0.267_949_192_431_12,
    0.236_067_977_499_79,
    0.213_421_765_283_39,
    0.196_261_568_294_60,
    0.182_675_813_681_48,
    0.171_572_875_253_81,
    0.162_277_660_168_38,
    0.154_347_130_187_02,
    0.147_467_556_793_53,
    0.141_421_356_237_31,
    0.136_055_512_754_64,
    0.131_249_219_725_04,
    0.126_905_654_600_40,
];

/// Temporal and comparative query modality classified with zero LLM calls.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum QueryModality {
    /// Latest active non-superseded factual state.
    Current,
    /// Point-in-time historical snapshot anchored to a 4-digit year (`YYYY`).
    AsOf(i32),
    /// State-transition / comparative query requiring `[prev, curr]` evidence pairs.
    Diff,
    /// Enumeration, count, sum, average, or multi-entity synthesis across active facts.
    Aggregate,
}

/// Deterministically classifies `query` into [`QueryModality`] across English,
/// Japanese, and Chinese temporal & comparative lexical cues (`0` LLM tokens).
pub fn classify_query_modality(query: &str) -> QueryModality {
    let q = query.trim().to_lowercase();
    if q.is_empty() {
        return QueryModality::Current;
    }

    let years = extract_all_years(&q);

    const DIFF_CUES: &[&str] = &[
        "diff ",
        "difference",
        "compare ",
        "comparison",
        " vs ",
        " vs.",
        "versus",
        "changed",
        "change ",
        "change?",
        "changes ",
        "before and after",
        "transition",
        "evolution",
        "migrated",
        "superseded",
        "history of",
        "timeline of",
        "previous and current",
        "old vs new",
        // Japanese
        "差分",
        "違い",
        "比較",
        "変更",
        "どう変わ",
        "変わっ",
        "変遷",
        "推移",
        "新旧",
        "前後",
        "履歴",
        // Chinese
        "差异",
        "区别",
        "比较",
        "对比",
        "变化",
        "变更",
        "演变",
        "新旧",
        "前后",
        "历史",
    ];
    if DIFF_CUES.iter().any(|c| q.contains(c)) || years.len() >= 2 {
        return QueryModality::Diff;
    }

    const AGG_CUES: &[&str] = &[
        "how many",
        "total ",
        "total?",
        "sum of",
        "average",
        "mean ",
        "median",
        "count of",
        "list all",
        "all active",
        "across all",
        "every ",
        "summarize",
        "summary of",
        "breakdown",
        // Japanese
        "合計",
        "総数",
        "総計",
        "平均",
        "一覧",
        "すべて",
        "全て",
        "いくつ",
        "何件",
        "何個",
        "何人",
        "件数",
        "集計",
        "まとめ",
        "内訳",
        // Chinese
        "总计",
        "合计",
        "总数",
        "平均",
        "所有",
        "全部",
        "多少个",
        "多少条",
        "汇总",
        "统计",
        "列表",
    ];
    if AGG_CUES.iter().any(|c| q.contains(c)) {
        return QueryModality::Aggregate;
    }

    if let Some(&year) = years.first() {
        if q.contains("before ")
            || q.contains("prior to ")
            || q.contains("より前")
            || q.contains("之前")
        {
            return QueryModality::AsOf(year - 1);
        }
        const AS_OF_CUES: &[&str] = &[
            "as of",
            "in ",
            "during ",
            "at the end of",
            "back in",
            "circa",
            "on ",
            // Japanese
            "時点",
            "当時",
            "年現在",
            "年の",
            "年における",
            "において",
            "年",
            // Chinese
            "截至",
            "当时",
            "年时",
            "年的",
            "在",
        ];
        if AS_OF_CUES.iter().any(|c| q.contains(c)) {
            return QueryModality::AsOf(year);
        }
    }

    QueryModality::Current
}

/// Computes a 40-bit Content Bloom mask (`BLOOM40_MASK`) aligned directly with `.bpack` v2
/// `FactMetaV2` (`crate::reasoning::compute_fact_content_bloom40`), augmented with cross-script
/// phonetic opposite-tag bits (`Tag 5 <-> Tag 6`) so both same-script features (ASCII stems,
/// numbers like `"250"`, Katakana edges, Kanji compounds/heads) and cross-script queries
/// (`"オーロラ"` <-> `"Aurora"`) match stored `FactMetaV2` Bloom masks.
pub fn compute_content_bloom40_mask(text: &str) -> u64 {
    let same_script = crate::reasoning::compute_fact_content_bloom40(text);
    let cross_script = compute_cross_script_phonetic_bloom40(text);
    (same_script | cross_script) & BLOOM40_MASK
}

/// Computes the exact single-fact 40-bit `FactMetaV2` content Bloom mask without cross-script
/// query expansion (`crate::reasoning::compute_fact_content_bloom40(fact_text) & BLOOM40_MASK`).
#[inline]
pub fn compute_fact_bloom40_mask(fact_text: &str) -> u64 {
    crate::reasoning::compute_fact_content_bloom40(fact_text) & BLOOM40_MASK
}

fn compute_cross_script_phonetic_bloom40(text: &str) -> u64 {
    if text.is_empty() {
        return 0;
    }
    let mut plain = String::with_capacity(text.len() + 8);
    let mut prev_ascii_lower = false;
    for ch in text.chars() {
        if ch.is_ascii_alphabetic() {
            if ch.is_ascii_uppercase() && prev_ascii_lower {
                plain.push(' ');
            }
            plain.push(ch.to_ascii_lowercase());
            prev_ascii_lower = ch.is_ascii_lowercase();
        } else if ('\u{30A0}'..='\u{30FF}').contains(&ch) {
            if prev_ascii_lower {
                plain.push(' ');
            }
            plain.push(ch);
            prev_ascii_lower = false;
        } else {
            if !plain.ends_with(' ') && !plain.is_empty() {
                plain.push(' ');
            }
            prev_ascii_lower = false;
        }
    }
    if plain.trim().is_empty() {
        return 0;
    }
    crate::reasoning::QueryContentMatcher::new(&plain)
        .disjunctive_bloom40()
        .unwrap_or(0)
}

/// Candidate fact record supplied to the Phase 6B modal submodular packer.
#[derive(Clone, Debug)]
pub struct ModalCandidate {
    pub fact_id: FactId,
    /// Base retrieval / CHASE relevance score ($\ge 0$).
    pub relevance: f64,
    /// 40-bit content-feature Bloom mask (`FactMetaV2::content_bloom40()`).
    pub bloom40: u64,
    /// Token cost of the full verbatim span (`>= 1`).
    pub verbatim_tokens: usize,
    /// Optional explicit token floor for the compact skeleton (`None` = measured via `Tokenizer`).
    pub skeleton_tokens: Option<usize>,
    /// Biba trust tier (`0..=3`, rendered as `L0`..`L3` in skeletons).
    pub tier: u8,
    /// Provenance source/document group identifier for concave source diversity.
    pub source_id: u32,
    /// Canonical subject surface (used for slot saturation, `Diff` pairing, and skeletons).
    pub subject: String,
    /// Canonical predicate / attribute key (used for slot saturation and `Diff` pairing).
    pub attribute_key: String,
    /// Compact normalized value rendered on the right-hand side of `Subj->Val` skeletons.
    pub value: String,
    /// Full verbatim evidence span text.
    pub verbatim_span: String,
    /// `YYYY-MM` timestamp tag (e.g. `"2026-12"`) rendered inside [`TypedVerbatimSkeleton`].
    pub year_month: String,
    /// Optional validity start year (`YYYY`).
    pub valid_from_year: Option<i32>,
    /// Optional validity end year (`YYYY`; `None` = open-ended).
    pub valid_to_year: Option<i32>,
    /// `true` if superseded by a newer state transition.
    pub is_superseded: bool,
    /// Optional predecessor `fact_id` superseded by this candidate (explicit `Diff` link).
    pub supersedes_fact_id: Option<FactId>,
}

/// Compact typed skeleton entry (`@s42[L2,2026-12]: Subj->Val`) eliminating multi-turn
/// round-trip dereference passes under tight 100–500 token budgets.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TypedVerbatimSkeleton {
    pub fact_id: FactId,
    pub tier: u8,
    pub year_month: String,
    pub rendered: String,
    pub token_cost: usize,
}

impl TypedVerbatimSkeleton {
    /// Formats a candidate as `@s{id}[L{tier},{ym}]: {Subj}->{Val}` and measures its exact
    /// token footprint under the default [`O200kTokenizer`].
    pub fn from_candidate(cand: &ModalCandidate) -> Self {
        Self::from_candidate_with_tokenizer(cand, default_o200k_tokenizer())
    }

    /// Formats a candidate as `@s{id}[L{tier},{ym}]: {Subj}->{Val}` and measures its exact
    /// token count using `tokenizer` (never undercounting multi-digit IDs, dates, or CJK text).
    pub fn from_candidate_with_tokenizer<T: Tokenizer + ?Sized>(
        cand: &ModalCandidate,
        tokenizer: &T,
    ) -> Self {
        let (tier, ym, rendered) = render_skeleton_parts(cand);
        let measured = tokenizer.encode_text(&rendered).len().max(1);
        let token_cost = cand
            .skeleton_tokens
            .map_or(measured, |explicit| explicit.max(measured));
        Self {
            fact_id: cand.fact_id,
            tier,
            year_month: ym,
            rendered,
            token_cost,
        }
    }

    #[inline]
    fn from_candidate_o200k_upper_bound(cand: &ModalCandidate, precomputed_cost: usize) -> Self {
        let (tier, ym, rendered) = render_skeleton_parts(cand);
        Self {
            fact_id: cand.fact_id,
            tier,
            year_month: ym,
            rendered,
            token_cost: precomputed_cost,
        }
    }
}

fn render_skeleton_parts(cand: &ModalCandidate) -> (u8, String, String) {
    let tier = cand.tier.min(3);
    let ym_raw = cand.year_month.trim();
    let ym = if ym_raw.is_empty() {
        "2026-12".to_string()
    } else if ym_raw.is_ascii() && ym_raw.len() <= 7 && !ym_raw.contains(' ') {
        ym_raw.to_string()
    } else {
        let mut s = String::with_capacity(7);
        push_compact_clean(&mut s, ym_raw, 7);
        s
    };

    let mut rendered = String::with_capacity(48);
    rendered.push_str("@s");
    push_u64_decimal(&mut rendered, cand.fact_id);
    rendered.push_str("[L");
    rendered.push((b'0' + tier) as char);
    rendered.push(',');
    rendered.push_str(&ym);
    rendered.push_str("]: ");
    push_compact_clean(&mut rendered, &cand.subject, 12);
    rendered.push_str("->");
    push_compact_clean(&mut rendered, &cand.value, 12);
    (tier, ym, rendered)
}

/// Objective weights and budget ratios for [`pack_modal_submodular`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModalPackerConfig {
    /// Hard total token budget $B$ (e.g. $B \in [100, 500]$).
    pub budget_tokens: usize,
    /// Fraction of `budget_tokens` reserved for full verbatim spans (`0.80..=0.85`, default `0.82`);
    /// the remaining `15..=20%+` unused slack is allocated to compact [`TypedVerbatimSkeleton`] items.
    pub verbatim_budget_ratio: f64,
    /// Weight on modality-adjusted relevance ($F_{\text{rel}}$).
    pub weight_relevance: f64,
    /// Weight per newly covered query 40-bit Bloom bit ($F_{\text{cov}}$).
    pub weight_query_coverage: f64,
    /// Weight on predicate-slot + corpus Bloom facility saturation ($F_{\text{fac}}$).
    pub weight_facility_saturation: f64,
    /// Decay factor $\gamma \in (0, 1)$ for slot saturation $(1 - \gamma^k)$.
    pub facility_gamma: f64,
    /// Weight on concave per-source square-root diversity $\sum_s \sqrt{c_s}$ ($F_{\text{div}}$).
    pub weight_source_diversity: f64,
    /// Co-survival bonus awarded to complete `[prev, curr]` transition pairs in `Diff` mode.
    pub diff_pair_bonus: f64,
}

impl Default for ModalPackerConfig {
    fn default() -> Self {
        Self {
            budget_tokens: 250,
            verbatim_budget_ratio: 0.82,
            weight_relevance: 1.0,
            weight_query_coverage: 0.65,
            weight_facility_saturation: 0.85,
            facility_gamma: 0.35,
            weight_source_diversity: 0.55,
            diff_pair_bonus: 2.0,
        }
    }
}

impl ModalPackerConfig {
    #[inline]
    pub fn with_budget(budget_tokens: usize) -> Self {
        Self {
            budget_tokens,
            ..Self::default()
        }
    }
}

/// Output of a 1-pass Phase 6B modal submodular pack.
#[derive(Clone, Debug, PartialEq)]
pub struct ModalPackResult {
    pub modality: QueryModality,
    /// Fact IDs packed as full verbatim spans (80–85% primary budget tier).
    pub verbatim_fact_ids: Vec<FactId>,
    /// Compact typed skeletons packed in the secondary tier.
    pub skeletons: Vec<TypedVerbatimSkeleton>,
    /// Matched `(prev_fact_id, curr_fact_id)` transition pairs surviving in `Diff` mode.
    pub diff_pairs_covered: Vec<(FactId, FactId)>,
    pub verbatim_tokens: usize,
    pub skeleton_tokens: usize,
    pub total_tokens: usize,
    /// Final 40-bit Content Bloom union across all packed verbatim + skeleton items.
    pub covered_bloom40: u64,
    /// Total 4-term monotone submodular objective value $F(S)$.
    pub objective_value: f64,
}

impl ModalPackResult {
    /// Returns `true` if `fact_id` survived in either the verbatim tier or skeleton tier.
    pub fn contains_fact(&self, fact_id: FactId) -> bool {
        self.verbatim_fact_ids.contains(&fact_id)
            || self.skeletons.iter().any(|s| s.fact_id == fact_id)
    }

    /// Renders the 1-pass frame payload combining verbatim spans and compact typed skeletons.
    pub fn render_frame(&self, candidates: &[ModalCandidate]) -> String {
        let mut out = String::new();
        for &fid in &self.verbatim_fact_ids {
            if let Some(c) = candidates.iter().find(|c| c.fact_id == fid) {
                if !out.is_empty() {
                    out.push('\n');
                }
                out.push_str(&c.verbatim_span);
            }
        }
        for sk in &self.skeletons {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str(&sk.rendered);
        }
        out
    }
}

#[derive(Clone, Copy, Default)]
struct FastCand {
    modal_rel: f64,
    /// Reciprocal of incremental verbatim step cost `1.0 / (verbatim_cost + nl_step)` so
    /// CELF lazy-greedy upper bounds share the exact same denominator across iterations!
    inv_v_step: f64,
    /// Reciprocal of incremental skeleton step cost `1.0 / (skeleton_cost + nl_step)`.
    inv_s_step: f64,
    bloom40: u64,
    verbatim_cost: u16,
    skeleton_cost: u16,
    slot_idx: u16,
    src_idx: u16,
}

#[derive(Clone, Copy)]
struct FastWeights {
    w_rel: f64,
    w_cov: f64,
    w_fac_global_bit: f64,
    slot_gain_lut: [f64; 16],
    src_gain_lut: [f64; 16],
    diff_pair_bonus: f64,
    gamma: f64,
    w_fac: f64,
    w_div: f64,
}

impl FastWeights {
    fn from_cfg(cfg: &ModalPackerConfig) -> Self {
        let mut slot_gain_lut = [0.0f64; 16];
        let mut g_pow = 1.0f64;
        let base_slot = cfg.weight_facility_saturation * (1.0 - cfg.facility_gamma);
        for item in &mut slot_gain_lut {
            *item = base_slot * g_pow;
            g_pow *= cfg.facility_gamma;
        }
        let mut src_gain_lut = [0.0f64; 16];
        for (k, item) in src_gain_lut.iter_mut().enumerate() {
            *item = cfg.weight_source_diversity * SQRT_DIFF_LUT[k];
        }
        Self {
            w_rel: cfg.weight_relevance,
            w_cov: cfg.weight_query_coverage,
            w_fac_global_bit: cfg.weight_facility_saturation * 0.05,
            slot_gain_lut,
            src_gain_lut,
            diff_pair_bonus: cfg.diff_pair_bonus,
            gamma: cfg.facility_gamma,
            w_fac: cfg.weight_facility_saturation,
            w_div: cfg.weight_source_diversity,
        }
    }

    #[inline(always)]
    fn slot_gain(&self, k: u16) -> f64 {
        let ku = k as usize;
        if ku < 16 {
            self.slot_gain_lut[ku]
        } else {
            self.w_fac * (1.0 - self.gamma) * self.gamma.powi(k as i32)
        }
    }

    #[inline(always)]
    fn src_gain(&self, k: u16) -> f64 {
        let ku = k as usize;
        if ku < 16 {
            self.src_gain_lut[ku]
        } else {
            let kf = k as f64;
            self.w_div * ((kf + 1.0).sqrt() - kf.sqrt())
        }
    }
}

/// Runs query modality classification + 4-term monotone submodular packing verified against
/// the default [`O200kTokenizer`].
pub fn pack_for_query(
    query: &str,
    candidates: &[ModalCandidate],
    cfg: &ModalPackerConfig,
) -> ModalPackResult {
    pack_for_query_with_tokenizer(query, candidates, cfg, default_o200k_tokenizer())
}

/// Same as [`pack_for_query`], verifying exact rendered verbatim, skeleton, and delimiter
/// token counts against an explicit `tokenizer`.
pub fn pack_for_query_with_tokenizer<T: Tokenizer + ?Sized>(
    query: &str,
    candidates: &[ModalCandidate],
    cfg: &ModalPackerConfig,
    tokenizer: &T,
) -> ModalPackResult {
    let modality = classify_query_modality(query);
    let query_mask40 = compute_content_bloom40_mask(query);
    pack_modal_submodular_with_tokenizer(modality, query_mask40, candidates, cfg, tokenizer)
}

/// Core 4-term monotone submodular packer (`< 100µs` for 128 candidates) enforcing provable
/// `O200kTokenizer` token-budget non-exceedance without invoking regex BPE when the strict
/// byte-level BPE upper bound already certifies `<= cfg.budget_tokens`.
pub fn pack_modal_submodular(
    modality: QueryModality,
    query_bloom40_mask: u64,
    candidates: &[ModalCandidate],
    cfg: &ModalPackerConfig,
) -> ModalPackResult {
    pack_modal_submodular_internal::<O200kTokenizer>(
        modality,
        query_bloom40_mask,
        candidates,
        cfg,
        None,
    )
}

/// Core 4-term monotone submodular packer enforcing strict `<= cfg.budget_tokens` compliance
/// measured directly via `tokenizer`.
pub fn pack_modal_submodular_with_tokenizer<T: Tokenizer + ?Sized>(
    modality: QueryModality,
    query_bloom40_mask: u64,
    candidates: &[ModalCandidate],
    cfg: &ModalPackerConfig,
    tokenizer: &T,
) -> ModalPackResult {
    pack_modal_submodular_internal(
        modality,
        query_bloom40_mask,
        candidates,
        cfg,
        Some(tokenizer),
    )
}

fn pack_modal_submodular_internal<T: Tokenizer + ?Sized>(
    modality: QueryModality,
    query_bloom40_mask: u64,
    candidates: &[ModalCandidate],
    cfg: &ModalPackerConfig,
    explicit_tokenizer: Option<&T>,
) -> ModalPackResult {
    let budget = cfg.budget_tokens;
    if budget == 0 || candidates.is_empty() {
        return ModalPackResult {
            modality,
            verbatim_fact_ids: Vec::new(),
            skeletons: Vec::new(),
            diff_pairs_covered: Vec::new(),
            verbatim_tokens: 0,
            skeleton_tokens: 0,
            total_tokens: 0,
            covered_bloom40: 0,
            objective_value: 0.0,
        };
    }

    let mask40 = if query_bloom40_mask == 0 {
        BLOOM40_MASK
    } else {
        query_bloom40_mask & BLOOM40_MASK
    };

    if candidates.len() <= 128 {
        return pack_fast_128(modality, mask40, candidates, cfg, explicit_tokenizer);
    }

    pack_general_large(modality, mask40, candidates, cfg, explicit_tokenizer)
}

fn pack_fast_128<T: Tokenizer + ?Sized>(
    modality: QueryModality,
    mask40: u64,
    candidates: &[ModalCandidate],
    cfg: &ModalPackerConfig,
    explicit_tokenizer: Option<&T>,
) -> ModalPackResult {
    let n = candidates.len();
    let budget = cfg.budget_tokens;
    let ratio = cfg.verbatim_budget_ratio.clamp(0.80, 0.85);
    let verbatim_budget = ((budget as f64) * ratio).floor() as usize;
    let fw = FastWeights::from_cfg(cfg);
    let is_o200k = explicit_tokenizer.is_none_or(|t| t.id() == "o200k_base:1");
    let nl_unit = usize::from(is_o200k);
    let use_strict_fast_bound = explicit_tokenizer.is_none();

    let mut diff_pairs_buf = [(0usize, 0usize); 128];
    let mut num_diff_pairs = 0usize;
    let mut in_diff_mask: u128 = 0;
    if modality == QueryModality::Diff {
        num_diff_pairs = discover_diff_pairs_128(candidates, &mut diff_pairs_buf);
        let mut p = 0usize;
        while p < num_diff_pairs {
            let (pi, ci) = diff_pairs_buf[p];
            in_diff_mask |= (1u128 << pi) | (1u128 << ci);
            p += 1;
        }
    }
    let diff_pairs = &diff_pairs_buf[..num_diff_pairs];

    let mut dup_drop_mask: u128 = 0;
    let mut monotonic_ids = true;
    {
        let mut prev_id = 0u64;
        let mut k = 0usize;
        while k < n {
            let fid = candidates[k].fact_id;
            if k > 0 && fid <= prev_id {
                monotonic_ids = false;
                break;
            }
            prev_id = fid;
            k += 1;
        }
    }
    if !monotonic_ids {
        let mut seen_ids = [u64::MAX; 256];
        let mut seen_id_idx = [0usize; 256];
        let mut k = 0usize;
        while k < n {
            let fid = candidates[k].fact_id;
            if fid != u64::MAX {
                let mut fpos = ((fid as usize).wrapping_mul(0x9e37_79b1)) & 255;
                loop {
                    let cur = seen_ids[fpos];
                    if cur == u64::MAX {
                        seen_ids[fpos] = fid;
                        seen_id_idx[fpos] = k;
                        break;
                    } else if cur == fid {
                        let prev_i = seen_id_idx[fpos];
                        if candidates[k].relevance > candidates[prev_i].relevance {
                            dup_drop_mask |= 1u128 << prev_i;
                            seen_id_idx[fpos] = k;
                        } else {
                            dup_drop_mask |= 1u128 << k;
                        }
                        break;
                    }
                    fpos = (fpos + 1) & 255;
                }
            }
            k += 1;
        }
    }

    let mut slot_keys = [0u64; 256];
    let mut slot_ids = [0u16; 256];
    let mut num_slots = 0u16;

    let mut src_keys = [u32::MAX; 256];
    let mut src_ids = [0u16; 256];
    let mut num_srcs = 0u16;

    let mut fast = [FastCand::default(); 128];
    let mut ub_ratio = [0.0f64; 128];
    let mut init_g0 = [0.0f64; 128];
    let mut best_single_val = 0.0f64;
    let mut best_single_pick: Option<(usize, Option<usize>, usize)> = None;
    let mut best_iter0_ratio = 0.0f64;
    let mut best_iter0_idx: Option<usize> = None;

    let w_rel = fw.w_rel;
    let w_cov = fw.w_cov;
    let w_fac_bit = fw.w_fac_global_bit;
    let slot0_plus_src0 = fw.slot_gain_lut[0] + fw.src_gain_lut[0];

    let mut idx = 0usize;
    while idx < n {
        let c = &candidates[idx];

        let sh = compute_slot_hash_swar(&c.subject, &c.attribute_key, c.fact_id);
        let mut pos = (sh as usize) & 255;
        let slot_idx = loop {
            let k = slot_keys[pos];
            if k == 0 {
                slot_keys[pos] = sh;
                slot_ids[pos] = num_slots;
                let id = num_slots;
                num_slots += 1;
                break id;
            } else if k == sh {
                break slot_ids[pos];
            }
            pos = (pos + 1) & 255;
        };

        let sk_raw = c.source_id ^ 0x5a5a_5a5a;
        let mut spos = ((sk_raw as usize).wrapping_mul(0x9e37_79b1)) & 255;
        let src_idx = loop {
            let k = src_keys[spos];
            if k == u32::MAX {
                src_keys[spos] = c.source_id;
                src_ids[spos] = num_srcs;
                let id = num_srcs;
                num_srcs += 1;
                break id;
            } else if k == c.source_id {
                break src_ids[spos];
            }
            spos = (spos + 1) & 255;
        };

        let v_est = if c.verbatim_tokens == 0 { 1 } else { c.verbatim_tokens };
        let s_est = if use_strict_fast_bound {
            let fid = c.fact_id;
            let id_t = if fid < 1_000 { 1 } else { o200k_u64_digit_tokens(fid) };
            let ym_b = c.year_month.as_bytes();
            let ym_t = if ym_b.is_empty() || (ym_b.len() == 7 && ym_b[4] == b'-') {
                4
            } else if ym_b.len() < 21 {
                ym_b.len()
            } else {
                21
            };
            let sl = c.subject.len();
            let st = if sl == 0 { 1 } else if sl <= 12 { sl } else if c.subject.is_ascii() { 12 } else { strict_non_ascii_piece_byte_ub(&c.subject, 12) };
            let vl = c.value.len();
            let vt = if vl == 0 { 1 } else if vl <= 12 { vl } else if c.value.is_ascii() { 12 } else { strict_non_ascii_piece_byte_ub(&c.value, 12) };
            let ub = 6 + id_t + ym_t + st + vt;
            match c.skeleton_tokens {
                Some(ex) if ex > ub => ex,
                _ => ub,
            }
        } else {
            estimate_skeleton_tokens_fast_cand(c, is_o200k)
        };
        let v_cost = if v_est > (u16::MAX as usize) { u16::MAX } else { v_est as u16 };
        let s_cost = if s_est > (u16::MAX as usize) { u16::MAX } else { s_est as u16 };

        let in_pair = (in_diff_mask & (1u128 << idx)) != 0;
        let modal_rel = adjust_relevance_for_modality(c, modality, in_pair);
        let bloom40 = c.bloom40 & BLOOM40_MASK;
        let inv_v_step = 1.0 / (((v_cost as usize) + nl_unit) as f64);
        let inv_s_step = 1.0 / (((s_cost as usize) + nl_unit) as f64);

        fast[idx] = FastCand {
            modal_rel,
            inv_v_step,
            inv_s_step,
            bloom40,
            verbatim_cost: v_cost,
            skeleton_cost: s_cost,
            slot_idx,
            src_idx,
        };

        if (dup_drop_mask & (1u128 << idx)) == 0 && (v_cost as usize) <= verbatim_budget {
            let g0 = w_rel * modal_rel
                + w_cov * ((bloom40 & mask40).count_ones() as f64)
                + w_fac_bit * (bloom40.count_ones() as f64)
                + slot0_plus_src0;
            init_g0[idx] = g0;
            ub_ratio[idx] = g0 * inv_v_step;
            let r0 = g0 / (v_cost as f64);
            if r0 > best_iter0_ratio {
                best_iter0_ratio = r0;
                best_iter0_idx = Some(idx);
            }
            if g0 > best_single_val {
                best_single_val = g0;
                best_single_pick = Some((idx, None, v_cost as usize));
            }
        }
        idx += 1;
    }

    if dup_drop_mask != 0 {
        best_single_val = 0.0;
        best_single_pick = None;
        best_iter0_ratio = 0.0;
        best_iter0_idx = None;
        for i in 0..n {
            if (dup_drop_mask & (1u128 << i)) == 0
                && (fast[i].verbatim_cost as usize) <= verbatim_budget
            {
                let g0 = init_g0[i];
                let r0 = g0 / (fast[i].verbatim_cost as f64);
                if r0 > best_iter0_ratio {
                    best_iter0_ratio = r0;
                    best_iter0_idx = Some(i);
                }
                if g0 > best_single_val {
                    best_single_val = g0;
                    best_single_pick = Some((i, None, fast[i].verbatim_cost as usize));
                }
            }
        }
    }

    for &(pi, ci) in diff_pairs {
        if (dup_drop_mask & ((1u128 << pi) | (1u128 << ci))) != 0 {
            continue;
        }
        let pair_cost = (fast[pi].verbatim_cost as usize) + (fast[ci].verbatim_cost as usize) + nl_unit;
        if pair_cost <= verbatim_budget {
            let val = pair_gain_raw(0, &[0; 128], &[0; 128], &fast[pi], &fast[ci], mask40, &fw);
            if val > best_single_val {
                best_single_val = val;
                best_single_pick = Some((pi, Some(ci), pair_cost));
            }
        }
    }

    let full_mask: u128 = (if n == 128 {
        u128::MAX
    } else {
        (1u128 << n) - 1
    }) & !dup_drop_mask;
    let mut rem_mask: u128 = full_mask;
    let mut packed_mask: u128 = 0;
    let mut covered_bloom: u64 = 0;
    let mut slot_counts = [0u16; 128];
    let mut src_counts = [0u16; 128];
    let mut greedy_obj = 0.0f64;
    let mut greedy_cost = 0usize;
    let mut verbatim_picks = [0usize; 128];
    let mut num_verbatim = 0usize;

    // Fast-commit Iteration 0 directly from the pre-scan whenever `num_diff_pairs == 0`
    // (eliminates an entire 128-candidate scan AND sets `num_verbatim = 1` so all remaining
    // iterations share uniform `nl_sep == nl_unit` for 100% tight CELF upper-bound pruning!).
    if num_diff_pairs == 0 {
        if let Some(i0) = best_iter0_idx {
            covered_bloom |= fast[i0].bloom40;
            slot_counts[fast[i0].slot_idx as usize] += 1;
            src_counts[fast[i0].src_idx as usize] += 1;
            rem_mask &= !(1u128 << i0);
            packed_mask |= 1u128 << i0;
            verbatim_picks[0] = i0;
            num_verbatim = 1;
            greedy_obj = init_g0[i0];
            greedy_cost = fast[i0].verbatim_cost as usize;
        }
    }

    loop {
        let rem_budget = verbatim_budget.saturating_sub(greedy_cost);
        if rem_budget == 0 || rem_mask == 0 || num_verbatim >= 128 {
            break;
        }
        let nl_sep = if num_verbatim > 0 { nl_unit } else { 0 };

        let mut best_ratio = 0.0f64;
        let mut best_choice: Option<(usize, Option<usize>, usize, f64)> = None;

        if num_diff_pairs > 0 {
            for &(pi, ci) in diff_pairs {
                let p_packed = (packed_mask & (1u128 << pi)) != 0;
                let c_packed = (packed_mask & (1u128 << ci)) != 0;
                if !p_packed && !c_packed {
                    let both_bit = (1u128 << pi) | (1u128 << ci);
                    if (rem_mask & both_bit) != both_bit || num_verbatim + 2 > 128 {
                        continue;
                    }
                    let pair_cost = nl_sep
                        + (fast[pi].verbatim_cost as usize)
                        + nl_unit
                        + (fast[ci].verbatim_cost as usize);
                    if pair_cost > rem_budget {
                        continue;
                    }
                    let bonus_extra = newly_completed_pairs_count(
                        diff_pairs,
                        packed_mask,
                        (1u128 << pi) | (1u128 << ci),
                    )
                    .saturating_sub(1);
                    let gain = pair_gain_raw(
                        covered_bloom,
                        &slot_counts,
                        &src_counts,
                        &fast[pi],
                        &fast[ci],
                        mask40,
                        &fw,
                    ) + (bonus_extra as f64) * fw.diff_pair_bonus;
                    let r = gain / (pair_cost as f64);
                    if r > best_ratio {
                        best_ratio = r;
                        best_choice = Some((pi, Some(ci), pair_cost, gain));
                    }
                } else if p_packed ^ c_packed {
                    let partner = if p_packed { ci } else { pi };
                    if (rem_mask & (1u128 << partner)) == 0 {
                        continue;
                    }
                    let step_cost = nl_sep + (fast[partner].verbatim_cost as usize);
                    if step_cost > rem_budget {
                        continue;
                    }
                    let completed =
                        newly_completed_pairs_count(diff_pairs, packed_mask, 1u128 << partner);
                    let gain = single_gain_raw(
                        covered_bloom,
                        &slot_counts,
                        &src_counts,
                        &fast[partner],
                        mask40,
                        &fw,
                    ) + (completed as f64) * fw.diff_pair_bonus;
                    let r = gain / (step_cost as f64);
                    if r > best_ratio {
                        best_ratio = r;
                        best_choice = Some((partner, None, step_cost, gain));
                    }
                }
            }
        }

        let mut scan = rem_mask;
        while scan != 0 {
            let i = scan.trailing_zeros() as usize;
            scan &= scan - 1;

            if nl_sep == nl_unit && (in_diff_mask & (1u128 << i)) == 0 && ub_ratio[i] <= best_ratio
            {
                continue;
            }
            let c = &fast[i];
            let cost = nl_sep + (c.verbatim_cost as usize);
            if cost > rem_budget {
                ub_ratio[i] = 0.0;
                rem_mask &= !(1u128 << i);
                continue;
            }
            let completed = if num_diff_pairs > 0 && (in_diff_mask & (1u128 << i)) != 0 {
                newly_completed_pairs_count(diff_pairs, packed_mask, 1u128 << i)
            } else {
                0
            };
            let base_g = single_gain_raw(covered_bloom, &slot_counts, &src_counts, c, mask40, &fw);
            let step_r = base_g * c.inv_v_step;
            ub_ratio[i] = step_r;
            let (gain, r) = if completed == 0 && nl_sep == nl_unit {
                (base_g, step_r)
            } else {
                let g = base_g + (completed as f64) * fw.diff_pair_bonus;
                (g, g / (cost as f64))
            };
            if r > best_ratio {
                best_ratio = r;
                best_choice = Some((i, None, cost, gain));
            }
        }

        let Some((first_idx, second_opt, step_cost, step_gain)) = best_choice else {
            break;
        };

        covered_bloom |= fast[first_idx].bloom40;
        slot_counts[fast[first_idx].slot_idx as usize] += 1;
        src_counts[fast[first_idx].src_idx as usize] += 1;
        rem_mask &= !(1u128 << first_idx);
        packed_mask |= 1u128 << first_idx;
        verbatim_picks[num_verbatim] = first_idx;
        num_verbatim += 1;

        if let Some(sec_idx) = second_opt {
            covered_bloom |= fast[sec_idx].bloom40;
            slot_counts[fast[sec_idx].slot_idx as usize] += 1;
            src_counts[fast[sec_idx].src_idx as usize] += 1;
            rem_mask &= !(1u128 << sec_idx);
            packed_mask |= 1u128 << sec_idx;
            verbatim_picks[num_verbatim] = sec_idx;
            num_verbatim += 1;
        }
        greedy_obj += step_gain;
        greedy_cost += step_cost;
    }

    if best_single_val > greedy_obj {
        if let Some((first_idx, second_opt, cost)) = best_single_pick {
            covered_bloom = 0;
            slot_counts = [0u16; 128];
            src_counts = [0u16; 128];
            num_verbatim = 0;
            packed_mask = 0;

            covered_bloom |= fast[first_idx].bloom40;
            slot_counts[fast[first_idx].slot_idx as usize] += 1;
            src_counts[fast[first_idx].src_idx as usize] += 1;
            verbatim_picks[num_verbatim] = first_idx;
            num_verbatim += 1;
            packed_mask |= 1u128 << first_idx;

            if let Some(sec_idx) = second_opt {
                covered_bloom |= fast[sec_idx].bloom40;
                slot_counts[fast[sec_idx].slot_idx as usize] += 1;
                src_counts[fast[sec_idx].src_idx as usize] += 1;
                verbatim_picks[num_verbatim] = sec_idx;
                num_verbatim += 1;
                packed_mask |= 1u128 << sec_idx;
            }
            greedy_obj = best_single_val;
            greedy_cost = cost;
        }
    }

    let max_skeleton_cap = budget.saturating_sub(greedy_cost);

    // Capacity 128 matching the 128-candidate fast path so 65..=128 skeletons never panic!
    let mut skeleton_picks = [0usize; 128];
    let mut num_skeletons = 0usize;
    let mut skeleton_used_est = 0usize;
    let mut sk_fallback_triggered = false;

    let mut sk_rem_mask = full_mask & !packed_mask;
    if max_skeleton_cap > 0 && sk_rem_mask != 0 {
        let base_obj = greedy_obj;

        let first_sk_nl = if num_verbatim > 0 { nl_unit } else { 0 };
        let mut sk_ub = [0.0f64; 128];
        let mut min_sk_cost = usize::MAX;
        let mut best_sk_alt_gain = 0.0f64;
        let mut best_sk_alt_pick: Option<(usize, Option<usize>, usize)> = None;

        let mut init_scan = sk_rem_mask;
        while init_scan != 0 {
            let i = init_scan.trailing_zeros() as usize;
            init_scan &= init_scan - 1;
            let c = &fast[i];
            let c_sk_cost = (c.skeleton_cost as usize) + first_sk_nl;
            if c_sk_cost <= max_skeleton_cap {
                if (c.skeleton_cost as usize) < min_sk_cost {
                    min_sk_cost = c.skeleton_cost as usize;
                }
                let completed = if num_diff_pairs > 0 {
                    newly_completed_pairs_count(diff_pairs, packed_mask, 1u128 << i)
                } else {
                    0
                };
                let base_g =
                    single_gain_raw(covered_bloom, &slot_counts, &src_counts, c, mask40, &fw);
                sk_ub[i] = base_g * c.inv_s_step;
                let g = base_g + (completed as f64) * fw.diff_pair_bonus;
                if g > best_sk_alt_gain {
                    best_sk_alt_gain = g;
                    best_sk_alt_pick = Some((i, None, c_sk_cost));
                }
            } else {
                sk_rem_mask &= !(1u128 << i);
            }
        }

        if num_diff_pairs > 0 {
            for &(pi, ci) in diff_pairs {
                let both = (1u128 << pi) | (1u128 << ci);
                if (sk_rem_mask & both) == both {
                    let pcost = first_sk_nl
                        + (fast[pi].skeleton_cost as usize)
                        + nl_unit
                        + (fast[ci].skeleton_cost as usize);
                    if pcost <= max_skeleton_cap {
                        let bonus_extra =
                            newly_completed_pairs_count(diff_pairs, packed_mask, both)
                                .saturating_sub(1);
                        let val = pair_gain_raw(
                            covered_bloom,
                            &slot_counts,
                            &src_counts,
                            &fast[pi],
                            &fast[ci],
                            mask40,
                            &fw,
                        ) + (bonus_extra as f64) * fw.diff_pair_bonus;
                        if val > best_sk_alt_gain {
                            best_sk_alt_gain = val;
                            best_sk_alt_pick = Some((pi, Some(ci), pcost));
                        }
                    }
                }
            }
        }

        if min_sk_cost != usize::MAX {
            loop {
                let rem = max_skeleton_cap.saturating_sub(skeleton_used_est);
                if rem < min_sk_cost || sk_rem_mask == 0 || num_skeletons >= 128 {
                    break;
                }
                let nl_sep = if (num_verbatim + num_skeletons) > 0 {
                    nl_unit
                } else {
                    0
                };
                let mut best_r = 0.0f64;
                let mut best_choice: Option<(usize, Option<usize>, usize, f64)> = None;

                if num_diff_pairs > 0 {
                    for &(pi, ci) in diff_pairs {
                        let p_packed = (packed_mask & (1u128 << pi)) != 0;
                        let c_packed = (packed_mask & (1u128 << ci)) != 0;
                        if !p_packed && !c_packed {
                            let both = (1u128 << pi) | (1u128 << ci);
                            if (sk_rem_mask & both) != both || num_skeletons + 2 > 128 {
                                continue;
                            }
                            let pcost = nl_sep
                                + (fast[pi].skeleton_cost as usize)
                                + nl_unit
                                + (fast[ci].skeleton_cost as usize);
                            if pcost > rem {
                                continue;
                            }
                            let bonus_extra =
                                newly_completed_pairs_count(diff_pairs, packed_mask, both)
                                    .saturating_sub(1);
                            let gain = pair_gain_raw(
                                covered_bloom,
                                &slot_counts,
                                &src_counts,
                                &fast[pi],
                                &fast[ci],
                                mask40,
                                &fw,
                            ) + (bonus_extra as f64) * fw.diff_pair_bonus;
                            let r = gain / (pcost as f64);
                            if r > best_r {
                                best_r = r;
                                best_choice = Some((pi, Some(ci), pcost, gain));
                            }
                        } else if p_packed ^ c_packed {
                            let partner = if p_packed { ci } else { pi };
                            if (sk_rem_mask & (1u128 << partner)) == 0 {
                                continue;
                            }
                            let scost = nl_sep + (fast[partner].skeleton_cost as usize);
                            if scost > rem {
                                continue;
                            }
                            let completed = newly_completed_pairs_count(
                                diff_pairs,
                                packed_mask,
                                1u128 << partner,
                            );
                            let gain = single_gain_raw(
                                covered_bloom,
                                &slot_counts,
                                &src_counts,
                                &fast[partner],
                                mask40,
                                &fw,
                            ) + (completed as f64) * fw.diff_pair_bonus;
                            let r = gain / (scost as f64);
                            if r > best_r {
                                best_r = r;
                                best_choice = Some((partner, None, scost, gain));
                            }
                        }
                    }
                }

                let mut scan = sk_rem_mask;
                while scan != 0 {
                    let i = scan.trailing_zeros() as usize;
                    scan &= scan - 1;
                    if nl_sep == nl_unit
                        && (in_diff_mask & (1u128 << i)) == 0
                        && sk_ub[i] <= best_r
                    {
                        continue;
                    }
                    let c = &fast[i];
                    let scost = nl_sep + (c.skeleton_cost as usize);
                    if scost > rem {
                        sk_ub[i] = 0.0;
                        sk_rem_mask &= !(1u128 << i);
                        continue;
                    }
                    let completed = if num_diff_pairs > 0 && (in_diff_mask & (1u128 << i)) != 0 {
                        newly_completed_pairs_count(diff_pairs, packed_mask, 1u128 << i)
                    } else {
                        0
                    };
                    let base_g =
                        single_gain_raw(covered_bloom, &slot_counts, &src_counts, c, mask40, &fw);
                    let step_r = base_g * c.inv_s_step;
                    sk_ub[i] = step_r;
                    let (g, r) = if completed == 0 && nl_sep == nl_unit {
                        (base_g, step_r)
                    } else {
                        let gt = base_g + (completed as f64) * fw.diff_pair_bonus;
                        (gt, gt / (scost as f64))
                    };
                    if r > best_r {
                        best_r = r;
                        best_choice = Some((i, None, scost, g));
                    }
                }

                let Some((first_sk, second_sk, step_cost, step_gain)) = best_choice else {
                    break;
                };
                covered_bloom |= fast[first_sk].bloom40;
                slot_counts[fast[first_sk].slot_idx as usize] += 1;
                src_counts[fast[first_sk].src_idx as usize] += 1;
                sk_rem_mask &= !(1u128 << first_sk);
                packed_mask |= 1u128 << first_sk;
                skeleton_picks[num_skeletons] = first_sk;
                num_skeletons += 1;

                if let Some(sec_sk) = second_sk {
                    covered_bloom |= fast[sec_sk].bloom40;
                    slot_counts[fast[sec_sk].slot_idx as usize] += 1;
                    src_counts[fast[sec_sk].src_idx as usize] += 1;
                    sk_rem_mask &= !(1u128 << sec_sk);
                    packed_mask |= 1u128 << sec_sk;
                    skeleton_picks[num_skeletons] = sec_sk;
                    num_skeletons += 1;
                }
                greedy_obj += step_gain;
                skeleton_used_est += step_cost;
            }

            if base_obj + best_sk_alt_gain > greedy_obj {
                if let Some((first_sk, second_sk, alt_cost)) = best_sk_alt_pick {
                    skeleton_picks[0] = first_sk;
                    num_skeletons = 1;
                    if let Some(sec_sk) = second_sk {
                        skeleton_picks[1] = sec_sk;
                        num_skeletons = 2;
                    }
                    skeleton_used_est = alt_cost;
                    sk_fallback_triggered = true;
                }
            }
        }
    }

    if let Some(tokenizer) = explicit_tokenizer {
        return finalize_verified_pack(
            modality,
            mask40,
            candidates,
            &fast,
            diff_pairs,
            &fw,
            &mut verbatim_picks,
            &mut num_verbatim,
            &mut skeleton_picks,
            &mut num_skeletons,
            budget,
            tokenizer,
        );
    }

    let mut needs_bpe_audit = false;
    {
        let mut k = 0usize;
        while k < num_verbatim {
            let c = &candidates[verbatim_picks[k]];
            if c.verbatim_span.len() > c.verbatim_tokens.wrapping_mul(5) {
                needs_bpe_audit = true;
                break;
            }
            k += 1;
        }
    }
    if needs_bpe_audit || greedy_cost + skeleton_used_est > budget {
        return finalize_verified_pack(
            modality,
            mask40,
            candidates,
            &fast,
            diff_pairs,
            &fw,
            &mut verbatim_picks,
            &mut num_verbatim,
            &mut skeleton_picks,
            &mut num_skeletons,
            budget,
            default_o200k_tokenizer(),
        );
    }

    let built_skeletons: Vec<TypedVerbatimSkeleton> = skeleton_picks[..num_skeletons]
        .iter()
        .map(|&si| {
            TypedVerbatimSkeleton::from_candidate_o200k_upper_bound(
                &candidates[si],
                fast[si].skeleton_cost as usize,
            )
        })
        .collect();

    if !sk_fallback_triggered && num_diff_pairs == 0 {
        let mut verbatim_fact_ids = Vec::with_capacity(num_verbatim);
        for &vi in &verbatim_picks[..num_verbatim] {
            verbatim_fact_ids.push(candidates[vi].fact_id);
        }
        return ModalPackResult {
            modality,
            verbatim_fact_ids,
            skeletons: built_skeletons,
            diff_pairs_covered: Vec::new(),
            verbatim_tokens: greedy_cost,
            skeleton_tokens: skeleton_used_est,
            total_tokens: greedy_cost + skeleton_used_est,
            covered_bloom40: covered_bloom,
            objective_value: greedy_obj,
        };
    }

    assemble_pack_outcome(
        modality,
        mask40,
        candidates,
        &fast,
        diff_pairs,
        &fw,
        &verbatim_picks[..num_verbatim],
        &skeleton_picks[..num_skeletons],
        built_skeletons,
        greedy_cost,
        skeleton_used_est,
    )
}

#[allow(clippy::too_many_arguments)]
fn finalize_verified_pack<T: Tokenizer + ?Sized>(
    modality: QueryModality,
    mask40: u64,
    candidates: &[ModalCandidate],
    fast: &[FastCand; 128],
    diff_pairs: &[(usize, usize)],
    fw: &FastWeights,
    verbatim_picks: &mut [usize; 128],
    num_verbatim: &mut usize,
    skeleton_picks: &mut [usize; 128],
    num_skeletons: &mut usize,
    budget: usize,
    tokenizer: &T,
) -> ModalPackResult {
    let mut built_skeletons: Vec<TypedVerbatimSkeleton> = skeleton_picks[..*num_skeletons]
        .iter()
        .map(|&si| TypedVerbatimSkeleton::from_candidate_with_tokenizer(&candidates[si], tokenizer))
        .collect();

    let (verbatim_tokens, skeleton_tokens) = loop {
        let mut v_declared_sum = 0usize;
        let mut v_rendered = String::new();
        for &vi in &verbatim_picks[..*num_verbatim] {
            v_declared_sum += candidates[vi].verbatim_tokens.max(1);
            if !v_rendered.is_empty() {
                v_rendered.push('\n');
            }
            v_rendered.push_str(&candidates[vi].verbatim_span);
        }

        let s_declared_sum: usize = built_skeletons.iter().map(|s| s.token_cost).sum();
        let mut full_rendered = v_rendered.clone();
        for sk in &built_skeletons {
            if !full_rendered.is_empty() {
                full_rendered.push('\n');
            }
            full_rendered.push_str(&sk.rendered);
        }

        let full_real = if full_rendered.is_empty() {
            0
        } else {
            tokenizer.encode_text(&full_rendered).len()
        };

        let (v_toks, s_toks) = if v_declared_sum + s_declared_sum >= full_real {
            (v_declared_sum, s_declared_sum)
        } else if *num_verbatim == 0 {
            (0, full_real)
        } else if built_skeletons.is_empty() {
            (full_real, 0)
        } else {
            let v_real = if v_rendered.is_empty() {
                0
            } else {
                tokenizer.encode_text(&v_rendered).len()
            };
            let vt = v_declared_sum.max(v_real);
            let st = s_declared_sum.max(full_real.saturating_sub(vt));
            (vt, st)
        };

        let total = v_toks + s_toks;
        if total <= budget && full_real <= budget {
            break (v_toks, s_toks);
        }

        if *num_skeletons > 0 {
            *num_skeletons -= 1;
            built_skeletons.pop();
        } else if *num_verbatim > 0 {
            *num_verbatim -= 1;
        } else {
            break (0, 0);
        }
    };

    assemble_pack_outcome(
        modality,
        mask40,
        candidates,
        fast,
        diff_pairs,
        fw,
        &verbatim_picks[..*num_verbatim],
        &skeleton_picks[..*num_skeletons],
        built_skeletons,
        verbatim_tokens,
        skeleton_tokens,
    )
}

#[allow(clippy::too_many_arguments)]
fn assemble_pack_outcome(
    modality: QueryModality,
    mask40: u64,
    candidates: &[ModalCandidate],
    fast: &[FastCand; 128],
    diff_pairs: &[(usize, usize)],
    fw: &FastWeights,
    v_slice: &[usize],
    s_slice: &[usize],
    built_skeletons: Vec<TypedVerbatimSkeleton>,
    verbatim_tokens: usize,
    skeleton_tokens: usize,
) -> ModalPackResult {
    let mut packed_mask: u128 = 0;
    let mut covered_bloom: u64 = 0;
    let mut slot_counts = [0u16; 128];
    let mut src_counts = [0u16; 128];
    let mut obj = 0.0f64;

    let mut verbatim_fact_ids = Vec::with_capacity(v_slice.len());
    for &vi in v_slice {
        verbatim_fact_ids.push(candidates[vi].fact_id);
        let c = &fast[vi];
        obj += single_gain_raw(covered_bloom, &slot_counts, &src_counts, c, mask40, fw);
        covered_bloom |= c.bloom40;
        slot_counts[c.slot_idx as usize] += 1;
        src_counts[c.src_idx as usize] += 1;
        packed_mask |= 1u128 << vi;
    }

    for &si in s_slice {
        let c = &fast[si];
        obj += single_gain_raw(covered_bloom, &slot_counts, &src_counts, c, mask40, fw);
        covered_bloom |= c.bloom40;
        slot_counts[c.slot_idx as usize] += 1;
        src_counts[c.src_idx as usize] += 1;
        packed_mask |= 1u128 << si;
    }

    let mut diff_pairs_covered = Vec::new();
    for &(pi, ci) in diff_pairs {
        let both = (1u128 << pi) | (1u128 << ci);
        if (packed_mask & both) == both {
            diff_pairs_covered.push((candidates[pi].fact_id, candidates[ci].fact_id));
            obj += fw.diff_pair_bonus;
        }
    }

    ModalPackResult {
        modality,
        verbatim_fact_ids,
        skeletons: built_skeletons,
        diff_pairs_covered,
        verbatim_tokens,
        skeleton_tokens,
        total_tokens: verbatim_tokens + skeleton_tokens,
        covered_bloom40: covered_bloom,
        objective_value: obj,
    }
}

#[inline(always)]
fn newly_completed_pairs_count(
    diff_pairs: &[(usize, usize)],
    already_packed: u128,
    added_bits: u128,
) -> usize {
    let next_packed = already_packed | added_bits;
    let mut count = 0usize;
    for &(pi, ci) in diff_pairs {
        let both = (1u128 << pi) | (1u128 << ci);
        if (already_packed & both) != both && (next_packed & both) == both {
            count += 1;
        }
    }
    count
}

fn pack_general_large<T: Tokenizer + ?Sized>(
    modality: QueryModality,
    mask40: u64,
    candidates: &[ModalCandidate],
    cfg: &ModalPackerConfig,
    explicit_tokenizer: Option<&T>,
) -> ModalPackResult {
    let mut deduped: Vec<ModalCandidate> = Vec::with_capacity(candidates.len().min(256));
    let mut id_to_idx: std::collections::HashMap<FactId, usize> =
        std::collections::HashMap::with_capacity(candidates.len());
    for c in candidates {
        if let Some(&existing_idx) = id_to_idx.get(&c.fact_id) {
            if c.relevance > deduped[existing_idx].relevance {
                deduped[existing_idx] = c.clone();
            }
        } else {
            let idx = deduped.len();
            id_to_idx.insert(c.fact_id, idx);
            deduped.push(c.clone());
        }
    }

    if deduped.len() <= 128 {
        return pack_fast_128(modality, mask40, &deduped, cfg, explicit_tokenizer);
    }

    let m = deduped.len();
    let is_o200k = explicit_tokenizer.is_none_or(|t| t.id() == "o200k_base:1");

    let mut in_diff_pair = vec![false; m];
    let mut partners: Vec<Vec<usize>> = vec![Vec::new(); m];
    if modality == QueryModality::Diff {
        let all_pairs = discover_diff_pairs_general(&deduped, &id_to_idx);
        for (pi, ci) in all_pairs {
            in_diff_pair[pi] = true;
            in_diff_pair[ci] = true;
            if !partners[pi].contains(&ci) {
                partners[pi].push(ci);
            }
            if !partners[ci].contains(&pi) {
                partners[ci].push(pi);
            }
        }
    }

    let mut priorities = Vec::with_capacity(m);
    for (i, c) in deduped.iter().enumerate() {
        let modal_rel = adjust_relevance_for_modality(c, modality, in_diff_pair[i]);
        let q_bits = ((c.bloom40 & BLOOM40_MASK) & mask40).count_ones() as f64;
        let pair_boost = if in_diff_pair[i] {
            0.5 * cfg.diff_pair_bonus
        } else {
            0.0
        };
        let val =
            cfg.weight_relevance * modal_rel + cfg.weight_query_coverage * q_bits + pair_boost;
        let v_cost = c.verbatim_tokens.max(1) as f64;
        let s_cost = estimate_skeleton_tokens_fast_cand(c, is_o200k).max(1) as f64;
        let density = (val / v_cost).max(0.85 * val / s_cost);
        priorities.push((density, modal_rel));
    }

    let mut indices: Vec<usize> = (0..m).collect();
    indices.sort_unstable_by(|&a, &b| {
        priorities[b]
            .0
            .total_cmp(&priorities[a].0)
            .then_with(|| priorities[b].1.total_cmp(&priorities[a].1))
            .then_with(|| deduped[a].fact_id.cmp(&deduped[b].fact_id))
    });

    let mut selected = Vec::with_capacity(128);
    let mut taken = vec![false; m];
    for &idx in &indices {
        if selected.len() >= 128 {
            break;
        }
        if taken[idx] {
            continue;
        }
        taken[idx] = true;
        selected.push(idx);

        if modality == QueryModality::Diff {
            for &pt in &partners[idx] {
                if !taken[pt] && selected.len() < 128 {
                    taken[pt] = true;
                    selected.push(pt);
                }
            }
        }
    }

    let top_slice: Vec<ModalCandidate> = selected.into_iter().map(|i| deduped[i].clone()).collect();
    pack_fast_128(modality, mask40, &top_slice, cfg, explicit_tokenizer)
}

#[inline(always)]
fn single_gain_raw(
    covered_bloom: u64,
    slot_counts: &[u16; 128],
    src_counts: &[u16; 128],
    c: &FastCand,
    query_mask40: u64,
    fw: &FastWeights,
) -> f64 {
    let uncovered_cand = (!covered_bloom) & c.bloom40;
    let new_query_bits = (uncovered_cand & query_mask40).count_ones() as f64;
    let new_global_bits = uncovered_cand.count_ones() as f64;

    fw.w_rel * c.modal_rel
        + fw.w_cov * new_query_bits
        + fw.slot_gain(slot_counts[c.slot_idx as usize])
        + fw.w_fac_global_bit * new_global_bits
        + fw.src_gain(src_counts[c.src_idx as usize])
}

#[inline(always)]
fn pair_gain_raw(
    covered_bloom: u64,
    slot_counts: &[u16; 128],
    src_counts: &[u16; 128],
    a: &FastCand,
    b: &FastCand,
    query_mask40: u64,
    fw: &FastWeights,
) -> f64 {
    let g_a = single_gain_raw(covered_bloom, slot_counts, src_counts, a, query_mask40, fw);
    let cov_after_a = covered_bloom | a.bloom40;
    let uncovered_b = (!cov_after_a) & b.bloom40;
    let new_q_b = (uncovered_b & query_mask40).count_ones() as f64;
    let new_glob_b = uncovered_b.count_ones() as f64;

    let slot_k_b = slot_counts[b.slot_idx as usize] + u16::from(b.slot_idx == a.slot_idx);
    let src_k_b = src_counts[b.src_idx as usize] + u16::from(b.src_idx == a.src_idx);

    let g_b = fw.w_rel * b.modal_rel
        + fw.w_cov * new_q_b
        + fw.slot_gain(slot_k_b)
        + fw.w_fac_global_bit * new_glob_b
        + fw.src_gain(src_k_b);

    g_a + g_b + fw.diff_pair_bonus
}

#[inline(always)]
fn adjust_relevance_for_modality(
    c: &ModalCandidate,
    modality: QueryModality,
    in_diff_pair: bool,
) -> f64 {
    let base = if c.relevance > 0.0 { c.relevance } else { 0.0 };
    match modality {
        QueryModality::Current => {
            if c.is_superseded {
                base * 0.20
            } else {
                base
            }
        }
        QueryModality::AsOf(year) => {
            let after_start = match c.valid_from_year {
                Some(y) => year >= y,
                None => true,
            };
            let before_end = match c.valid_to_year {
                Some(y) => year <= y,
                None => true,
            };
            if after_start && before_end {
                base * 1.25
            } else {
                base * 0.15
            }
        }
        QueryModality::Diff => {
            if in_diff_pair || c.supersedes_fact_id.is_some() {
                base * 1.20
            } else {
                base * 0.85
            }
        }
        QueryModality::Aggregate => {
            if c.is_superseded {
                base * 0.25
            } else {
                base
            }
        }
    }
}

fn discover_diff_pairs_128(
    candidates: &[ModalCandidate],
    out: &mut [(usize, usize); 128],
) -> usize {
    let mut count = 0usize;
    let mut has_explicit_pred: u128 = 0;
    let mut implicit_paired: u128 = 0;

    for (curr_idx, curr) in candidates.iter().enumerate() {
        if count >= 128 {
            break;
        }
        if let Some(prev_fid) = curr.supersedes_fact_id {
            for (prev_idx, p) in candidates.iter().enumerate() {
                if prev_idx != curr_idx && p.fact_id == prev_fid {
                    let dup = out[..count].iter().any(|&(a, b)| {
                        (a == prev_idx && b == curr_idx) || (a == curr_idx && b == prev_idx)
                    });
                    if !dup {
                        out[count] = (prev_idx, curr_idx);
                        count += 1;
                        has_explicit_pred |= 1u128 << curr_idx;
                    }
                    break;
                }
            }
        }
    }

    for (curr_idx, curr) in candidates.iter().enumerate() {
        if count >= 128 {
            break;
        }
        if (has_explicit_pred & (1u128 << curr_idx)) != 0
            || curr.is_superseded
            || curr.subject.is_empty()
            || curr.attribute_key.is_empty()
        {
            continue;
        }
        for (pi, prev) in candidates.iter().enumerate() {
            if pi != curr_idx
                && (implicit_paired & (1u128 << pi)) == 0
                && prev.is_superseded
                && prev.subject.eq_ignore_ascii_case(&curr.subject)
                && prev.attribute_key.eq_ignore_ascii_case(&curr.attribute_key)
                && prev.value != curr.value
            {
                let dup = out[..count]
                    .iter()
                    .any(|&(a, b)| (a == pi && b == curr_idx) || (a == curr_idx && b == pi));
                if !dup {
                    implicit_paired |= (1u128 << pi) | (1u128 << curr_idx);
                    out[count] = (pi, curr_idx);
                    count += 1;
                }
                break;
            }
        }
    }

    count
}

fn discover_diff_pairs_general(
    candidates: &[ModalCandidate],
    id_to_idx: &std::collections::HashMap<FactId, usize>,
) -> Vec<(usize, usize)> {
    let m = candidates.len();
    let mut out = Vec::new();
    let mut has_explicit_pred = vec![false; m];
    let mut implicit_used = vec![false; m];

    for (curr_idx, curr) in candidates.iter().enumerate() {
        if let Some(prev_fid) = curr.supersedes_fact_id {
            if let Some(&prev_idx) = id_to_idx.get(&prev_fid) {
                if prev_idx != curr_idx
                    && !out.contains(&(prev_idx, curr_idx))
                    && !out.contains(&(curr_idx, prev_idx))
                {
                    out.push((prev_idx, curr_idx));
                    has_explicit_pred[curr_idx] = true;
                }
            }
        }
    }

    for (curr_idx, curr) in candidates.iter().enumerate() {
        if has_explicit_pred[curr_idx]
            || curr.is_superseded
            || curr.subject.is_empty()
            || curr.attribute_key.is_empty()
        {
            continue;
        }
        for (pi, prev) in candidates.iter().enumerate() {
            if pi != curr_idx
                && !implicit_used[pi]
                && prev.is_superseded
                && prev.subject.eq_ignore_ascii_case(&curr.subject)
                && prev.attribute_key.eq_ignore_ascii_case(&curr.attribute_key)
                && prev.value != curr.value
            {
                implicit_used[pi] = true;
                out.push((pi, curr_idx));
                break;
            }
        }
    }

    out
}

/// 8-byte SWAR case-folded slot hash (`O(len / 8)` word mix with zero per-byte function calls).
#[inline(always)]
fn compute_slot_hash_swar(subject: &str, attribute_key: &str, fact_id: FactId) -> u64 {
    let sb = subject.as_bytes();
    let ab = attribute_key.as_bytes();
    if sb.is_empty() && ab.is_empty() {
        return if fact_id == 0 { 1 } else { fact_id };
    }
    let h1 = fold_case_bytes_u64(sb, 0x9e37_79b9_7f4a_7c15);
    let h2 = fold_case_bytes_u64(ab, h1 ^ 0xbf58_476d_1ce4_e5b9);
    if h2 == 0 {
        1
    } else {
        h2
    }
}

#[inline(always)]
fn fold_case_bytes_u64(bytes: &[u8], mut acc: u64) -> u64 {
    let len = bytes.len();
    acc ^= len as u64;
    let mut off = 0usize;
    while off + 8 <= len {
        let mut chunk = [0u8; 8];
        chunk.copy_from_slice(&bytes[off..off + 8]);
        let w = u64::from_le_bytes(chunk) | 0x2020_2020_2020_2020;
        acc = (acc ^ w).wrapping_mul(0x94d0_49bb_1331_11eb);
        off += 8;
    }
    if off < len {
        let mut tail = 0u64;
        let mut shift = 0u32;
        while off < len {
            tail |= ((bytes[off] | 0x20) as u64) << shift;
            shift += 8;
            off += 1;
        }
        acc = (acc ^ tail).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    }
    acc ^ (acc >> 31)
}

fn push_u64_decimal(out: &mut String, mut v: u64) {
    if v == 0 {
        out.push('0');
        return;
    }
    let mut digits = [0u8; 20];
    let mut len = 0usize;
    while v > 0 {
        digits[len] = b'0' + (v % 10) as u8;
        v /= 10;
        len += 1;
    }
    while len > 0 {
        len -= 1;
        out.push(digits[len] as char);
    }
}

fn push_compact_clean(out: &mut String, raw: &str, max_chars: usize) {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        out.push('_');
        return;
    }
    if trimmed.is_ascii() {
        let bytes = trimmed.as_bytes();
        let start = out.len();
        let mut count = 0usize;
        let mut i = 0usize;
        while i < bytes.len() && count < max_chars {
            let b = bytes[i];
            if !b.is_ascii_whitespace() {
                out.push(b as char);
                count += 1;
            }
            i += 1;
        }
        if out.len() == start {
            out.push('_');
        }
        return;
    }
    let start_len = out.len();
    let mut count = 0usize;
    for ch in trimmed.chars() {
        if ch.is_whitespace() {
            continue;
        }
        if count >= max_chars {
            break;
        }
        out.push(ch);
        count += 1;
    }
    if out.len() == start_len {
        out.push('_');
    }
}

#[inline(always)]
fn o200k_u64_digit_tokens(v: u64) -> usize {
    if v < 1_000 {
        1
    } else if v < 1_000_000 {
        2
    } else if v < 1_000_000_000 {
        3
    } else if v < 1_000_000_000_000 {
        4
    } else if v < 1_000_000_000_000_000 {
        5
    } else if v < 1_000_000_000_000_000_000 {
        6
    } else {
        7
    }
}

#[allow(dead_code)]
#[inline(always)]
fn strict_o200k_skeleton_upper_bound_o1(cand: &ModalCandidate) -> usize {
    let id_toks = o200k_u64_digit_tokens(cand.fact_id);
    let ym_len = cand.year_month.len();
    let ym_ub = if ym_len == 0 || (ym_len == 7 && is_canonical_yyyy_mm(&cand.year_month)) {
        4
    } else {
        ym_len.clamp(1, 21)
    };
    let subj_ub = if cand.subject.is_ascii() {
        cand.subject.len().clamp(1, 12)
    } else {
        strict_non_ascii_piece_byte_ub(&cand.subject, 12)
    };
    let val_ub = if cand.value.is_ascii() {
        cand.value.len().clamp(1, 12)
    } else {
        strict_non_ascii_piece_byte_ub(&cand.value, 12)
    };
    let ub = 6 + id_toks + ym_ub + subj_ub + val_ub;
    match cand.skeleton_tokens {
        Some(explicit) => explicit.max(ub),
        None => ub,
    }
}

#[inline(always)]
fn is_canonical_yyyy_mm(s: &str) -> bool {
    let b = s.as_bytes();
    b.len() == 7
        && b[0].is_ascii_digit()
        && b[1].is_ascii_digit()
        && b[2].is_ascii_digit()
        && b[3].is_ascii_digit()
        && b[4] == b'-'
        && b[5].is_ascii_digit()
        && b[6].is_ascii_digit()
}

fn strict_non_ascii_piece_byte_ub(raw: &str, max_chars: usize) -> usize {
    let mut count = 0usize;
    let mut bytes = 0usize;
    for ch in raw.chars() {
        if ch.is_whitespace() {
            continue;
        }
        if count >= max_chars {
            break;
        }
        count += 1;
        bytes += ch.len_utf8();
    }
    bytes.max(1)
}

#[inline(always)]
fn estimate_skeleton_tokens_fast_cand(cand: &ModalCandidate, is_o200k: bool) -> usize {
    if !is_o200k {
        return cand.skeleton_tokens.unwrap_or(2).max(1);
    }
    let id_toks = o200k_u64_digit_tokens(cand.fact_id);
    let ym_raw = cand.year_month.trim();
    let ym_toks = if ym_raw.is_empty() || is_canonical_yyyy_mm(ym_raw) {
        4
    } else {
        ym_raw.len().clamp(1, 7)
    };
    let subj_toks = if cand.subject.is_ascii() {
        cand.subject.len().min(12).div_ceil(4).max(1)
    } else {
        cand.subject.chars().take(12).count().saturating_mul(2).max(1)
    };
    let val_toks = if cand.value.is_ascii() {
        cand.value.len().min(12).div_ceil(4).max(1)
    } else {
        cand.value.chars().take(12).count().saturating_mul(2).max(1)
    };
    let est = 6 + id_toks + ym_toks + subj_toks + val_toks;
    match cand.skeleton_tokens {
        Some(explicit) => explicit.max(est),
        None => est,
    }
}

fn extract_all_years(q_lower: &str) -> Vec<i32> {
    let bytes = q_lower.as_bytes();
    let mut years = Vec::new();
    if bytes.len() < 4 {
        return years;
    }
    let mut i = 0usize;
    while i + 4 <= bytes.len() {
        if bytes[i..i + 4].iter().all(|b| b.is_ascii_digit()) {
            let prev_digit = i > 0 && bytes[i - 1].is_ascii_digit();
            let next_digit = i + 4 < bytes.len() && bytes[i + 4].is_ascii_digit();
            if !prev_digit && !next_digit {
                if let Ok(s) = std::str::from_utf8(&bytes[i..i + 4]) {
                    if let Ok(y) = s.parse::<i32>() {
                        if (1800..=2200).contains(&y) && !years.contains(&y) {
                            years.push(y);
                        }
                    }
                }
            }
            i += 4;
        } else {
            i += 1;
        }
    }
    years
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::NaiveTokenizer;

    fn sample_cand(fact_id: FactId) -> ModalCandidate {
        ModalCandidate {
            fact_id,
            relevance: 5.0,
            bloom40: (1u64 << ((fact_id % 40) as u32)) & BLOOM40_MASK,
            verbatim_tokens: 30,
            skeleton_tokens: None,
            tier: 3,
            source_id: (fact_id % 8) as u32,
            subject: format!("Svc{fact_id}"),
            attribute_key: "timeout".to_string(),
            value: format!("{fact_id}ms"),
            verbatim_span: format!("Svc{fact_id} configures timeout to {fact_id}ms."),
            year_month: "2026-12".to_string(),
            valid_from_year: Some(2026),
            valid_to_year: None,
            is_superseded: false,
            supersedes_fact_id: None,
        }
    }

    #[test]
    fn classifies_modalities_across_en_ja_zh() {
        assert_eq!(
            classify_query_modality("What is the current port of BabeleaRPC?"),
            QueryModality::Current
        );
        assert_eq!(
            classify_query_modality("As of 2024, who led HeliosDB?"),
            QueryModality::AsOf(2024)
        );
        assert_eq!(
            classify_query_modality("2025年時点のBabeleaのバージョンは？"),
            QueryModality::AsOf(2025)
        );
        assert_eq!(
            classify_query_modality("截至2023年系统的默认端口是多少？"),
            QueryModality::AsOf(2023)
        );
        assert_eq!(
            classify_query_modality("How did the memory limit change between 2024 and 2026?"),
            QueryModality::Diff
        );
        assert_eq!(
            classify_query_modality("旧仕様と新仕様の差分を比較してください"),
            QueryModality::Diff
        );
        assert_eq!(
            classify_query_modality("比较新旧版本的配置差异"),
            QueryModality::Diff
        );
        assert_eq!(
            classify_query_modality("How many microservices are active in total?"),
            QueryModality::Aggregate
        );
        assert_eq!(
            classify_query_modality("有効なエンドポイントの総数と一覧を教えて"),
            QueryModality::Aggregate
        );
        assert_eq!(
            classify_query_modality("统计所有活跃节点的数量总计"),
            QueryModality::Aggregate
        );
    }

    #[test]
    fn lin_bilmes_singleton_fallback_beats_greedy_knapsack_trap() {
        let trap_small = ModalCandidate {
            fact_id: 1,
            relevance: 1.5,
            bloom40: 0b1,
            verbatim_tokens: 10,
            skeleton_tokens: Some(6),
            tier: 2,
            source_id: 1,
            subject: "Trap".to_string(),
            attribute_key: "note".to_string(),
            value: "x".to_string(),
            verbatim_span: "Short distractor note.".to_string(),
            year_month: "2026-12".to_string(),
            valid_from_year: Some(2026),
            valid_to_year: None,
            is_superseded: false,
            supersedes_fact_id: None,
        };
        let gold_large = ModalCandidate {
            fact_id: 2,
            relevance: 10.5,
            bloom40: 0x00ff_ffff,
            verbatim_tokens: 80,
            skeleton_tokens: Some(8),
            tier: 3,
            source_id: 2,
            subject: "GoldSpec".to_string(),
            attribute_key: "contract".to_string(),
            value: "v3".to_string(),
            verbatim_span:
                "Complete verified specification block covering 24 query Bloom features."
                    .to_string(),
            year_month: "2026-12".to_string(),
            valid_from_year: Some(2026),
            valid_to_year: None,
            is_superseded: false,
            supersedes_fact_id: None,
        };

        let cfg = ModalPackerConfig::with_budget(100);
        let cands = [trap_small, gold_large];
        let res = pack_modal_submodular(QueryModality::Current, 0x00ff_ffff, &cands, &cfg);
        assert_eq!(res.verbatim_fact_ids, vec![2]);
        assert_eq!(res.skeletons.len(), 1);
        assert_eq!(res.skeletons[0].fact_id, 1);
        assert!(res.total_tokens <= 100);
        let rendered = res.render_frame(&cands);
        assert!(default_o200k_tokenizer().encode_text(&rendered).len() <= 100);
    }

    #[test]
    fn packs_over_64_skeletons_without_panic_when_no_verbatim_fits() {
        let mut cands = Vec::with_capacity(75);
        for i in 1..=75u64 {
            let mut c = sample_cand(i);
            c.verbatim_tokens = 450;
            c.skeleton_tokens = Some(6);
            cands.push(c);
        }
        let cfg_500 = ModalPackerConfig::with_budget(500);
        let res_naive = pack_modal_submodular_with_tokenizer(
            QueryModality::Current,
            BLOOM40_MASK,
            &cands,
            &cfg_500,
            &NaiveTokenizer,
        );
        assert!(res_naive.verbatim_fact_ids.is_empty());
        assert!(res_naive.skeletons.len() >= 65);
        assert!(res_naive.total_tokens <= 500);

        let mut cands_o200k = cands;
        for c in &mut cands_o200k {
            c.verbatim_tokens = 1500;
            c.skeleton_tokens = None;
        }
        let cfg_1500 = ModalPackerConfig::with_budget(1500);
        let res_o200k =
            pack_modal_submodular(QueryModality::Current, BLOOM40_MASK, &cands_o200k, &cfg_1500);
        assert!(res_o200k.verbatim_fact_ids.is_empty());
        assert!(res_o200k.skeletons.len() >= 65);
        let rendered = res_o200k.render_frame(&cands_o200k);
        assert!(default_o200k_tokenizer().encode_text(&rendered).len() <= 1500);
    }

    #[test]
    fn strict_o200k_budget_compliance_with_20_digit_ids_and_newlines() {
        let mut big = sample_cand(1);
        big.verbatim_span = "Primary verified system configuration statement covering memory, network, ConsensusTimeout, and durability.".to_string();
        let tok = default_o200k_tokenizer();
        big.verbatim_tokens = tok.encode_text(&big.verbatim_span).len();

        let mut cands = vec![big];
        for k in 0..8u64 {
            let huge_id = 18_446_744_073_709_551_600 + k;
            let mut sk_cand = sample_cand(huge_id);
            sk_cand.verbatim_tokens = 95;
            sk_cand.subject = "ProductionWorker".to_string();
            sk_cand.value = "east-region-02".to_string();
            cands.push(sk_cand);
        }

        let cfg = ModalPackerConfig::with_budget(100);
        for res in [
            pack_for_query("ConsensusTimeout configuration", &cands, &cfg),
            pack_modal_submodular(QueryModality::Current, BLOOM40_MASK, &cands, &cfg),
        ] {
            let rendered = res.render_frame(&cands);
            let actual_tokens = tok.encode_text(&rendered).len();
            assert!(
                actual_tokens <= 100,
                "O200k rendered frame exceeded budget 100: got {actual_tokens} tokens:\n{rendered}"
            );
            assert!(res.total_tokens <= 100);
            assert!(actual_tokens <= res.total_tokens);
        }
    }

    #[test]
    fn query_bloom40_matches_stored_fact_meta_v2_including_digits_and_cross_script() {
        let stored_250 = crate::reasoning::compute_fact_content_bloom40("250");
        let query_250 = compute_content_bloom40_mask("250");
        assert_ne!(stored_250, 0);
        assert_eq!(stored_250 & query_250, stored_250);

        let stored_aurora =
            crate::reasoning::compute_fact_content_bloom40("Aurora listens on port 6380.");
        let query_katakana = compute_content_bloom40_mask("オーロラのポート");
        assert_ne!(
            stored_aurora & query_katakana,
            0,
            "expected cross-script phonetic Tag 5/6 overlap between stored Aurora and query オーロラ"
        );

        let mut irrelevant = sample_cand(1);
        irrelevant.relevance = 4.1;
        irrelevant.bloom40 = crate::reasoning::compute_fact_content_bloom40("unrelated filler");
        irrelevant.verbatim_tokens = 75;

        let mut matched = sample_cand(2);
        matched.relevance = 4.0;
        matched.bloom40 = stored_250;
        matched.verbatim_tokens = 75;

        let cfg = ModalPackerConfig::with_budget(100);
        let res = pack_for_query("250", &[irrelevant, matched], &cfg);
        assert_eq!(res.verbatim_fact_ids, vec![2]);
    }

    #[test]
    fn chained_diff_transitions_share_intermediate_endpoint_and_skeleton_pairs_co_survive() {
        let mut a = sample_cand(10);
        a.subject = "Timeout".to_string();
        a.attribute_key = "ms".to_string();
        a.value = "250ms".to_string();
        a.verbatim_span = "Timeout ms was 250ms.".to_string();
        a.verbatim_tokens = 12;
        a.is_superseded = true;

        let mut b = sample_cand(11);
        b.subject = "Timeout".to_string();
        b.attribute_key = "ms".to_string();
        b.value = "180ms".to_string();
        b.verbatim_span = "Timeout ms changed to 180ms.".to_string();
        b.verbatim_tokens = 12;
        b.is_superseded = true;
        b.supersedes_fact_id = Some(10);

        let mut c = sample_cand(12);
        c.subject = "Timeout".to_string();
        c.attribute_key = "ms".to_string();
        c.value = "120ms".to_string();
        c.verbatim_span = "Timeout ms changed to 120ms.".to_string();
        c.verbatim_tokens = 12;
        c.is_superseded = false;
        c.supersedes_fact_id = Some(11);

        let res = pack_for_query(
            "How did Timeout ms change across versions?",
            &[a.clone(), b.clone(), c.clone()],
            &ModalPackerConfig::with_budget(120),
        );
        assert!(res.diff_pairs_covered.contains(&(10, 11)));
        assert!(res.diff_pairs_covered.contains(&(11, 12)));
        assert_eq!(res.verbatim_fact_ids.len(), 3);

        let mut anchor_v = sample_cand(1);
        anchor_v.relevance = 12.0;
        anchor_v.verbatim_tokens = 80;

        let mut sk_prev = a;
        sk_prev.relevance = 2.0;
        sk_prev.verbatim_tokens = 98;

        let mut sk_curr = b;
        sk_curr.is_superseded = false;
        sk_curr.relevance = 3.5;
        sk_curr.verbatim_tokens = 98;

        let mut solo1 = sample_cand(20);
        solo1.relevance = 3.2;
        solo1.verbatim_tokens = 98;
        let mut solo2 = sample_cand(21);
        solo2.relevance = 3.1;
        solo2.verbatim_tokens = 98;

        let res_sk_pair = pack_for_query(
            "Compare Timeout ms difference",
            &[anchor_v, sk_prev, sk_curr, solo1, solo2],
            &ModalPackerConfig::with_budget(115),
        );
        assert!(
            res_sk_pair.diff_pairs_covered.contains(&(10, 11)),
            "expected [prev, curr] Diff pair (10, 11) to co-survive jointly in skeleton tier: {res_sk_pair:?}"
        );
    }

    #[test]
    fn prefilter_above_128_applies_as_of_modality_and_preserves_diff_partners() {
        let mut cands = Vec::with_capacity(130);
        for i in 0..128u64 {
            let mut c = sample_cand(1000 + i);
            c.relevance = 10.0;
            c.valid_from_year = Some(2026);
            c.valid_to_year = None;
            cands.push(c);
        }
        let mut target_2025 = sample_cand(2025);
        target_2025.relevance = 9.0;
        target_2025.valid_from_year = Some(2025);
        target_2025.valid_to_year = Some(2025);
        target_2025.is_superseded = true;
        cands.push(target_2025);

        let res = pack_modal_submodular(
            QueryModality::AsOf(2025),
            BLOOM40_MASK,
            &cands,
            &ModalPackerConfig::with_budget(120),
        );
        assert_eq!(
            res.verbatim_fact_ids.first().copied(),
            Some(2025),
            "129th candidate valid in 2025 must survive >128 pre-filtering and rank #1"
        );
    }
}
