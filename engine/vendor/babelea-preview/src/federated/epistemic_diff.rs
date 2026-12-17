//! Phase 8A (#33): $O(N)$ Streaming Epistemic `.bpack` Diff Engine (`babelea diff`).
//!
//! Performs an $O(N_{\text{old}} + N_{\text{new}})$ two-pointer merge scan across two
//! sorted `.bpack` snapshots (or sorted typed-record streams), decoding **only** changed
//! items when a [`Tokenizer`] is supplied (`0` BPE decodes on unchanged surviving facts).
//!
//! Classifies changes into five deterministic epistemic categories:
//! 1. [`AddedFact`] (`AddedFacts`)
//! 2. [`RetractedFact`] (`RetractedFacts`: newly tombstoned, superseded, or missing)
//! 3. [`ValueAndTemporalShift`] (`ValueAndTemporalShifts`: same subject/relation hash,
//!    semantic skeleton, or subject+predicate frame template where numeric value, token sequence,
//!    or `valid_from_day..valid_to_day` changed, e.g. `14.82 MPa -> 12.0 MPa`)
//! 4. [`TrustPromotion`] (`TrustPromotions`: e.g. `L0 -> L1` via multi-domain corroboration)
//! 5. [`ContradictionCandidate`] (`ContradictionCandidates`: MUC conflict pairs among
//!    simultaneously live facts with overlapping validity intervals)

use crate::bpack::{Bpack, FactMetaV2, Tombstone};
use crate::fact::{fnv1a, Day, FactId, TokenId};
use crate::tokenizer::Tokenizer;
use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

/// Sentinel stored in `FactMeta` / `FactMetaV2` when a `Day` bound is open (`None`).
const BPACK_DAY_NONE: i32 = i32::MIN;
/// Upper bound on unlabeled token-frame bucket fanout to prevent $O(M^2)$ pair storms on
/// multi-entity corpus templates while preserving $O(N)$ worst-case complexity.
const MAX_TOKEN_FRAME_BUCKET_FANOUT: usize = 32;
/// Upper bound on per-bucket pairwise expansion for semantic anchor buckets.
const MAX_SEMANTIC_BUCKET_FANOUT: usize = 64;
const U24_WORD_MASK: u32 = 0x00ff_ffff;

/// BMAN v3 Biba epistemic trust lattice (`ColdArchive < L0 < L1 < L2 < L3`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TrustTier {
    ColdArchive = 0,
    #[default]
    L0 = 1,
    L1 = 2,
    L2 = 3,
    L3 = 4,
}

impl TrustTier {
    #[inline]
    pub fn as_str(self) -> &'static str {
        match self {
            TrustTier::ColdArchive => "ColdArchive",
            TrustTier::L0 => "L0",
            TrustTier::L1 => "L1",
            TrustTier::L2 => "L2",
            TrustTier::L3 => "L3",
        }
    }

    #[inline]
    pub fn rank(self) -> u8 {
        self as u8
    }

    /// Auto-promote `L0 -> L1` when independent domain observations reach `popcnt >= 2`.
    #[inline]
    pub fn effective_with_domain_bloom(self, origin_domain_bloom: u64) -> Self {
        if self == TrustTier::L0 && origin_domain_bloom.count_ones() >= 2 {
            TrustTier::L1
        } else {
            self
        }
    }
}

/// Optional per-fact epistemic provenance, trust, and typed subject/relation sidecar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FactEpistemicSidecar {
    pub trust_tier: TrustTier,
    pub origin_domain_bloom: u64,
    pub subject_hash: Option<u64>,
    pub relation_hash: Option<u64>,
    pub single_valued: bool,
}

impl Default for FactEpistemicSidecar {
    fn default() -> Self {
        Self {
            trust_tier: TrustTier::L0,
            origin_domain_bloom: 0,
            subject_hash: None,
            relation_hash: None,
            single_valued: true,
        }
    }
}

impl FactEpistemicSidecar {
    #[inline]
    pub fn effective_trust_tier(&self) -> TrustTier {
        self.trust_tier
            .effective_with_domain_bloom(self.origin_domain_bloom)
    }

    #[inline]
    pub fn explicit_anchor_hash(&self) -> Option<u64> {
        match (self.subject_hash, self.relation_hash) {
            (Some(s), Some(r)) => Some(combine_u64_pair(0x5352_414e_4348_4f52, s, r)),
            (Some(s), None) => Some(combine_u64_pair(0x5355_424a_4f4e_4c59, s, 0)),
            _ => None,
        }
    }
}

/// Lookup map attaching optional epistemic trust and subject/relation metadata to `FactId`s.
pub type EpistemicSidecarMap = HashMap<FactId, FactEpistemicSidecar>;

/// Typed epistemic record for streaming diff over pre-extracted or external record streams.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TypedEpistemicRecord {
    pub fact_id: FactId,
    pub dense_id: u32,
    pub is_live: bool,
    pub is_superseded: bool,
    pub valid_from_day: Option<Day>,
    pub valid_to_day: Option<Day>,
    pub title: Option<String>,
    pub tokens: Vec<TokenId>,
    pub text: Option<String>,
    pub sidecar: FactEpistemicSidecar,
}

impl TypedEpistemicRecord {
    pub fn new_live(fact_id: FactId, dense_id: u32, tokens: Vec<TokenId>) -> Self {
        Self {
            fact_id,
            dense_id,
            is_live: true,
            is_superseded: false,
            valid_from_day: None,
            valid_to_day: None,
            title: None,
            tokens,
            text: None,
            sidecar: FactEpistemicSidecar::default(),
        }
    }
}

/// High-level epistemic diff classification categories.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DiffCategory {
    AddedFacts,
    RetractedFacts,
    ValueAndTemporalShifts,
    TrustPromotions,
    ContradictionCandidates,
}

/// Reason a previously live fact was retracted in the new snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RetractionKind {
    Tombstoned,
    Superseded,
    Missing,
}

impl RetractionKind {
    pub fn as_str(self) -> &'static str {
        match self {
            RetractionKind::Tombstoned => "tombstoned",
            RetractionKind::Superseded => "superseded",
            RetractionKind::Missing => "missing",
        }
    }
}

/// Dimension(s) along which an anchored fact shifted between snapshots.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ShiftKind {
    NumericAndTemporal,
    NumericValue,
    TemporalValidity,
    TokenAndTemporal,
    TokenSequence,
}

impl ShiftKind {
    pub fn as_str(self) -> &'static str {
        match self {
            ShiftKind::NumericAndTemporal => "numeric+temporal",
            ShiftKind::NumericValue => "numeric",
            ShiftKind::TemporalValidity => "temporal",
            ShiftKind::TokenAndTemporal => "token_sequence+temporal",
            ShiftKind::TokenSequence => "token_sequence",
        }
    }
}

/// MUC conflict mechanism detected between two simultaneously live facts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ContradictionKind {
    NumericValueConflict,
    NegationPolarityConflict,
    SingleValuedAnchorConflict,
}

impl ContradictionKind {
    pub fn as_str(self) -> &'static str {
        match self {
            ContradictionKind::NumericValueConflict => "numeric_value_conflict",
            ContradictionKind::NegationPolarityConflict => "negation_polarity_conflict",
            ContradictionKind::SingleValuedAnchorConflict => "single_valued_anchor_conflict",
        }
    }
}

/// (1) Newly added live fact in `new_pack` without a paired prior version in `old_pack`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AddedFact {
    pub fact_id: FactId,
    pub new_dense_id: u32,
    pub valid_from_day: Option<Day>,
    pub valid_to_day: Option<Day>,
    pub trust_tier: TrustTier,
    pub title: Option<String>,
    pub tokens: Vec<TokenId>,
    pub decoded_text: Option<String>,
}

/// (2) Previously live fact in `old_pack` that was tombstoned, superseded, or removed in `new_pack`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RetractedFact {
    pub fact_id: FactId,
    pub old_dense_id: u32,
    pub reason: RetractionKind,
    pub valid_from_day: Option<Day>,
    pub valid_to_day: Option<Day>,
    pub title: Option<String>,
    pub tokens: Vec<TokenId>,
    pub decoded_text: Option<String>,
}

/// (3) Fact sharing the same subject/relation hash, semantic skeleton, or subject+predicate
/// frame template whose value, token sequence, or `valid_from_day..valid_to_day` shifted across snapshots.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValueAndTemporalShift {
    pub anchor_hash: u64,
    pub shift_kind: ShiftKind,
    pub old_fact_id: FactId,
    pub new_fact_id: FactId,
    pub old_dense_id: u32,
    pub new_dense_id: u32,
    pub title: Option<String>,
    pub old_numeric_value: Option<String>,
    pub new_numeric_value: Option<String>,
    pub old_validity: (Option<Day>, Option<Day>),
    pub new_validity: (Option<Day>, Option<Day>),
    pub old_tokens: Vec<TokenId>,
    pub new_tokens: Vec<TokenId>,
    pub old_text: Option<String>,
    pub new_text: Option<String>,
}

impl ValueAndTemporalShift {
    /// Human-readable delta summary (e.g., `"14.82 MPa -> 12.0 MPa"`).
    pub fn delta_summary(&self) -> String {
        if let (Some(ref ov), Some(ref nv)) = (&self.old_numeric_value, &self.new_numeric_value) {
            if ov != nv {
                if self.old_validity != self.new_validity {
                    return format!(
                        "{ov} -> {nv} (validity {} -> {})",
                        format_validity(self.old_validity),
                        format_validity(self.new_validity)
                    );
                }
                return format!("{ov} -> {nv}");
            }
        }
        if self.old_validity != self.new_validity && self.old_tokens == self.new_tokens {
            return format!(
                "validity {} -> {}",
                format_validity(self.old_validity),
                format_validity(self.new_validity)
            );
        }
        format!(
            "tokens[{}] -> tokens[{}] (validity {} -> {})",
            self.old_tokens.len(),
            self.new_tokens.len(),
            format_validity(self.old_validity),
            format_validity(self.new_validity)
        )
    }
}

/// (4) Live fact whose effective Biba trust tier increased across snapshots (e.g. `L0 -> L1`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TrustPromotion {
    pub old_fact_id: FactId,
    pub new_fact_id: FactId,
    pub old_tier: TrustTier,
    pub new_tier: TrustTier,
    pub old_domain_bloom: u64,
    pub new_domain_bloom: u64,
    pub decoded_text: Option<String>,
}

/// (5) Minimal Unsatisfiable Core (MUC) contradiction pair among simultaneously live facts in `new_pack`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ContradictionCandidate {
    pub anchor_hash: u64,
    pub kind: ContradictionKind,
    pub left_fact_id: FactId,
    pub right_fact_id: FactId,
    pub left_dense_id: u32,
    pub right_dense_id: u32,
    pub overlap_validity: (Option<Day>, Option<Day>),
    pub left_value: Option<String>,
    pub right_value: Option<String>,
    pub left_text: Option<String>,
    pub right_text: Option<String>,
}

/// Execution telemetry proving $O(N)$ streaming scan and minimal changed-only BPE decodes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DiffExecutionStats {
    pub old_total_facts: usize,
    pub new_total_facts: usize,
    pub unchanged_live_facts: usize,
    pub bpe_decodes_performed: usize,
}

/// Deterministic epistemic diff report with CLI-ready Markdown and JSON formatters.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EpistemicDiffReport {
    pub added_facts: Vec<AddedFact>,
    pub retracted_facts: Vec<RetractedFact>,
    pub value_and_temporal_shifts: Vec<ValueAndTemporalShift>,
    pub trust_promotions: Vec<TrustPromotion>,
    pub contradiction_candidates: Vec<ContradictionCandidate>,
    pub stats: DiffExecutionStats,
}

impl EpistemicDiffReport {
    pub fn is_empty(&self) -> bool {
        self.added_facts.is_empty()
            && self.retracted_facts.is_empty()
            && self.value_and_temporal_shifts.is_empty()
            && self.trust_promotions.is_empty()
            && self.contradiction_candidates.is_empty()
    }

    pub fn total_changes(&self) -> usize {
        self.added_facts.len()
            + self.retracted_facts.len()
            + self.value_and_temporal_shifts.len()
            + self.trust_promotions.len()
            + self.contradiction_candidates.len()
    }

    /// Deterministic CLI-ready Markdown rendering of the epistemic diff report.
    pub fn to_markdown(&self) -> String {
        let mut out = String::new();
        out.push_str("# Epistemic Diff Report\n\n");
        out.push_str(&format!(
            "- Summary: +{} added, -{} retracted, ~{} shifts, ^{} trust promotions, !{} contradiction candidates (unchanged={}, bpe_decodes={})\n\n",
            self.added_facts.len(),
            self.retracted_facts.len(),
            self.value_and_temporal_shifts.len(),
            self.trust_promotions.len(),
            self.contradiction_candidates.len(),
            self.stats.unchanged_live_facts,
            self.stats.bpe_decodes_performed,
        ));

        out.push_str("## AddedFacts\n");
        if self.added_facts.is_empty() {
            out.push_str("- (none)\n");
        } else {
            for a in &self.added_facts {
                let preview = a
                    .decoded_text
                    .as_deref()
                    .unwrap_or("<token-space block>");
                out.push_str(&format!(
                    "- + [0x{:016x}] ({}, validity={}) {}\n",
                    a.fact_id,
                    a.trust_tier.as_str(),
                    format_validity((a.valid_from_day, a.valid_to_day)),
                    preview
                ));
            }
        }
        out.push('\n');

        out.push_str("## RetractedFacts\n");
        if self.retracted_facts.is_empty() {
            out.push_str("- (none)\n");
        } else {
            for r in &self.retracted_facts {
                let preview = r
                    .decoded_text
                    .as_deref()
                    .unwrap_or("<token-space block>");
                out.push_str(&format!(
                    "- - [0x{:016x}] (reason={}, validity={}) {}\n",
                    r.fact_id,
                    r.reason.as_str(),
                    format_validity((r.valid_from_day, r.valid_to_day)),
                    preview
                ));
            }
        }
        out.push('\n');

        out.push_str("## ValueAndTemporalShifts\n");
        if self.value_and_temporal_shifts.is_empty() {
            out.push_str("- (none)\n");
        } else {
            for s in &self.value_and_temporal_shifts {
                out.push_str(&format!(
                    "- ~ [0x{:016x} -> 0x{:016x}] ({}) {}\n",
                    s.old_fact_id,
                    s.new_fact_id,
                    s.shift_kind.as_str(),
                    s.delta_summary()
                ));
            }
        }
        out.push('\n');

        out.push_str("## TrustPromotions\n");
        if self.trust_promotions.is_empty() {
            out.push_str("- (none)\n");
        } else {
            for p in &self.trust_promotions {
                out.push_str(&format!(
                    "- ^ [0x{:016x} -> 0x{:016x}] {} -> {} (domains: {} -> {})\n",
                    p.old_fact_id,
                    p.new_fact_id,
                    p.old_tier.as_str(),
                    p.new_tier.as_str(),
                    p.old_domain_bloom.count_ones(),
                    p.new_domain_bloom.count_ones(),
                ));
            }
        }
        out.push('\n');

        out.push_str("## ContradictionCandidates\n");
        if self.contradiction_candidates.is_empty() {
            out.push_str("- (none)\n");
        } else {
            for c in &self.contradiction_candidates {
                let lv = c.left_value.as_deref().unwrap_or("?");
                let rv = c.right_value.as_deref().unwrap_or("?");
                out.push_str(&format!(
                    "- MUC [0x{:016x} vs 0x{:016x}] ({}, overlap={}) {} vs {}\n",
                    c.left_fact_id,
                    c.right_fact_id,
                    c.kind.as_str(),
                    format_validity(c.overlap_validity),
                    lv,
                    rv
                ));
            }
        }

        out
    }

    /// Deterministic zero-dependency JSON serialization of the epistemic diff report.
    pub fn to_json(&self) -> String {
        let mut out = String::from("{");
        out.push_str(&format!(
            "\"stats\":{{\"old_total_facts\":{},\"new_total_facts\":{},\"unchanged_live_facts\":{},\"bpe_decodes_performed\":{}}},",
            self.stats.old_total_facts,
            self.stats.new_total_facts,
            self.stats.unchanged_live_facts,
            self.stats.bpe_decodes_performed,
        ));

        out.push_str("\"added_facts\":[");
        for (idx, a) in self.added_facts.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push_str(&format!(
                "{{\"fact_id\":\"0x{:016x}\",\"new_dense_id\":{},\"trust_tier\":\"{}\",\"valid_from_day\":{},\"valid_to_day\":{},\"title\":{},\"token_len\":{},\"decoded_text\":{}}}",
                a.fact_id,
                a.new_dense_id,
                a.trust_tier.as_str(),
                opt_day_json(a.valid_from_day),
                opt_day_json(a.valid_to_day),
                opt_str_json(a.title.as_deref()),
                a.tokens.len(),
                opt_str_json(a.decoded_text.as_deref()),
            ));
        }
        out.push_str("],");

        out.push_str("\"retracted_facts\":[");
        for (idx, r) in self.retracted_facts.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push_str(&format!(
                "{{\"fact_id\":\"0x{:016x}\",\"old_dense_id\":{},\"reason\":\"{}\",\"valid_from_day\":{},\"valid_to_day\":{},\"title\":{},\"token_len\":{},\"decoded_text\":{}}}",
                r.fact_id,
                r.old_dense_id,
                r.reason.as_str(),
                opt_day_json(r.valid_from_day),
                opt_day_json(r.valid_to_day),
                opt_str_json(r.title.as_deref()),
                r.tokens.len(),
                opt_str_json(r.decoded_text.as_deref()),
            ));
        }
        out.push_str("],");

        out.push_str("\"value_and_temporal_shifts\":[");
        for (idx, s) in self.value_and_temporal_shifts.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push_str(&format!(
                "{{\"anchor_hash\":\"0x{:016x}\",\"shift_kind\":\"{}\",\"old_fact_id\":\"0x{:016x}\",\"new_fact_id\":\"0x{:016x}\",\"delta\":\"{}\",\"old_numeric_value\":{},\"new_numeric_value\":{},\"old_valid_from\":{},\"old_valid_to\":{},\"new_valid_from\":{},\"new_valid_to\":{},\"old_text\":{},\"new_text\":{}}}",
                s.anchor_hash,
                s.shift_kind.as_str(),
                s.old_fact_id,
                s.new_fact_id,
                json_escape(&s.delta_summary()),
                opt_str_json(s.old_numeric_value.as_deref()),
                opt_str_json(s.new_numeric_value.as_deref()),
                opt_day_json(s.old_validity.0),
                opt_day_json(s.old_validity.1),
                opt_day_json(s.new_validity.0),
                opt_day_json(s.new_validity.1),
                opt_str_json(s.old_text.as_deref()),
                opt_str_json(s.new_text.as_deref()),
            ));
        }
        out.push_str("],");

        out.push_str("\"trust_promotions\":[");
        for (idx, p) in self.trust_promotions.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push_str(&format!(
                "{{\"old_fact_id\":\"0x{:016x}\",\"new_fact_id\":\"0x{:016x}\",\"old_tier\":\"{}\",\"new_tier\":\"{}\",\"old_domain_popcnt\":{},\"new_domain_popcnt\":{},\"decoded_text\":{}}}",
                p.old_fact_id,
                p.new_fact_id,
                p.old_tier.as_str(),
                p.new_tier.as_str(),
                p.old_domain_bloom.count_ones(),
                p.new_domain_bloom.count_ones(),
                opt_str_json(p.decoded_text.as_deref()),
            ));
        }
        out.push_str("],");

        out.push_str("\"contradiction_candidates\":[");
        for (idx, c) in self.contradiction_candidates.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push_str(&format!(
                "{{\"anchor_hash\":\"0x{:016x}\",\"kind\":\"{}\",\"left_fact_id\":\"0x{:016x}\",\"right_fact_id\":\"0x{:016x}\",\"left_value\":{},\"right_value\":{},\"left_text\":{},\"right_text\":{}}}",
                c.anchor_hash,
                c.kind.as_str(),
                c.left_fact_id,
                c.right_fact_id,
                opt_str_json(c.left_value.as_deref()),
                opt_str_json(c.right_value.as_deref()),
                opt_str_json(c.left_text.as_deref()),
                opt_str_json(c.right_text.as_deref()),
            ));
        }
        out.push_str("]}");
        out
    }
}

/// Top-level $O(N)$ streaming `.bpack` epistemic diff (pure binary/token-space, `0` BPE decodes).
pub fn diff_bpacks(
    old_pack: &Bpack,
    old_tomb: Option<&Tombstone>,
    new_pack: &Bpack,
    new_tomb: Option<&Tombstone>,
) -> EpistemicDiffReport {
    EpistemicDiffEngine::new().diff_bpacks(old_pack, old_tomb, new_pack, new_tomb)
}

/// Convenience $O(N)$ streaming `.bpack` diff decoding **only** changed items via `tokenizer`.
pub fn diff_bpacks_with_tokenizer<T: Tokenizer>(
    old_pack: &Bpack,
    old_tomb: Option<&Tombstone>,
    new_pack: &Bpack,
    new_tomb: Option<&Tombstone>,
    tokenizer: &T,
) -> EpistemicDiffReport {
    EpistemicDiffEngine::new().diff_bpacks_with_tokenizer(
        old_pack,
        old_tomb,
        new_pack,
        new_tomb,
        Some(tokenizer),
    )
}

/// Configurable $O(N)$ streaming epistemic diff engine supporting `.bpack` snapshots,
/// optional trust/provenance sidecars, and typed-record streams.
#[derive(Clone, Copy, Default)]
pub struct EpistemicDiffEngine<'a> {
    old_sidecars: Option<&'a EpistemicSidecarMap>,
    new_sidecars: Option<&'a EpistemicSidecarMap>,
}

impl<'a> EpistemicDiffEngine<'a> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_sidecars(
        old_sidecars: Option<&'a EpistemicSidecarMap>,
        new_sidecars: Option<&'a EpistemicSidecarMap>,
    ) -> Self {
        Self {
            old_sidecars,
            new_sidecars,
        }
    }

    pub fn diff_bpacks(
        &self,
        old_pack: &Bpack,
        old_tomb: Option<&Tombstone>,
        new_pack: &Bpack,
        new_tomb: Option<&Tombstone>,
    ) -> EpistemicDiffReport {
        self.diff_bpacks_with_tokenizer::<crate::tokenizer::NaiveTokenizer>(
            old_pack,
            old_tomb,
            new_pack,
            new_tomb,
            None,
        )
    }

    /// $O(N_{\text{old}} + N_{\text{new}})$ two-pointer merge scan over sorted `TAG_FACT_META`.
    /// Unchanged live facts incur **zero** `TokenId` heap allocations and **zero** BPE `decode` calls.
    pub fn diff_bpacks_with_tokenizer<T: Tokenizer>(
        &self,
        old_pack: &Bpack,
        old_tomb: Option<&Tombstone>,
        new_pack: &Bpack,
        new_tomb: Option<&Tombstone>,
        tokenizer: Option<&T>,
    ) -> EpistemicDiffReport {
        let n_old = old_pack.num_facts();
        let n_new = new_pack.num_facts();
        let mut stats = DiffExecutionStats {
            old_total_facts: n_old as usize,
            new_total_facts: n_new as usize,
            unchanged_live_facts: 0,
            bpe_decodes_performed: 0,
        };

        let mut retracted_facts: Vec<RetractedFact> = Vec::new();
        let mut value_and_temporal_shifts: Vec<ValueAndTemporalShift> = Vec::new();
        let mut trust_promotions: Vec<TrustPromotion> = Vec::new();
        let mut unmatched_old: Vec<(u32, FactMetaV2, RetractionKind)> = Vec::new();
        let mut unmatched_new: Vec<(u32, FactMetaV2)> = Vec::new();
        let mut modified_live_new: Vec<AnalyzedFact> = Vec::new();

        let mut i = 0u32;
        let mut j = 0u32;

        while i < n_old && j < n_new {
            let Some(om) = old_pack.fact_meta_v2(i) else {
                i += 1;
                continue;
            };
            let Some(nm) = new_pack.fact_meta_v2(j) else {
                j += 1;
                continue;
            };

            match om.fact_id_hash.cmp(&nm.fact_id_hash) {
                std::cmp::Ordering::Equal => {
                    let old_live = is_bpack_fact_live(&om, old_tomb, i);
                    let new_dead_tomb = new_tomb.is_some_and(|t| t.is_dead(j));
                    let new_live = !nm.is_superseded() && !new_dead_tomb;

                    match (old_live, new_live) {
                        (false, false) => {}
                        (true, false) => {
                            let reason = if new_dead_tomb {
                                RetractionKind::Tombstoned
                            } else {
                                RetractionKind::Superseded
                            };
                            unmatched_old.push((i, om, reason));
                        }
                        (false, true) => {
                            unmatched_new.push((j, nm));
                        }
                        (true, true) => {
                            let old_sc = self.lookup_old_sidecar(om.fact_id_hash);
                            let new_sc = self.lookup_new_sidecar(nm.fact_id_hash);
                            let old_tier = old_sc.effective_trust_tier();
                            let new_tier = new_sc.effective_trust_tier();

                            let validity_eq =
                                om.valid_from == nm.valid_from && om.valid_to == nm.valid_to;
                            let tokens_eq =
                                raw_bpack_tokens_equal(old_pack, i, &om, new_pack, j, &nm);
                            let tier_promoted = new_tier > old_tier;

                            if validity_eq && tokens_eq && !tier_promoted {
                                // Fast path: 0 allocations, 0 BPE decodes!
                                stats.unchanged_live_facts += 1;
                            } else {
                                let mut cached_new_text: Option<String> = None;
                                if !validity_eq || !tokens_eq {
                                    let old_toks = old_pack.fact_tokens(i);
                                    let new_toks = new_pack.fact_tokens(j);
                                    let old_txt = tokenizer.map(|tok| {
                                        stats.bpe_decodes_performed += 1;
                                        tok.decode(&old_toks)
                                    });
                                    let new_txt = if tokens_eq {
                                        old_txt.clone()
                                    } else {
                                        tokenizer.map(|tok| {
                                            stats.bpe_decodes_performed += 1;
                                            tok.decode(&new_toks)
                                        })
                                    };
                                    cached_new_text = new_txt.clone();

                                    let old_num = old_txt
                                        .as_deref()
                                        .and_then(primary_numeric_mention_display);
                                    let new_num = new_txt
                                        .as_deref()
                                        .and_then(primary_numeric_mention_display);
                                    let shift_kind = classify_shift_kind(
                                        !tokens_eq,
                                        old_num.as_deref(),
                                        new_num.as_deref(),
                                        !validity_eq,
                                    );
                                    let anchor_hash = new_sc
                                        .explicit_anchor_hash()
                                        .or_else(|| old_sc.explicit_anchor_hash())
                                        .unwrap_or(om.fact_id_hash);
                                    let title = new_pack
                                        .fact_title(j)
                                        .or_else(|| old_pack.fact_title(i))
                                        .map(str::to_string);
                                    let new_validity = decode_meta_validity(&nm);
                                    value_and_temporal_shifts.push(ValueAndTemporalShift {
                                        anchor_hash,
                                        shift_kind,
                                        old_fact_id: om.fact_id_hash,
                                        new_fact_id: nm.fact_id_hash,
                                        old_dense_id: i,
                                        new_dense_id: j,
                                        title: title.clone(),
                                        old_numeric_value: old_num,
                                        new_numeric_value: new_num,
                                        old_validity: decode_meta_validity(&om),
                                        new_validity,
                                        old_tokens: old_toks,
                                        new_tokens: new_toks.clone(),
                                        old_text: old_txt,
                                        new_text: new_txt.clone(),
                                    });
                                    modified_live_new.push(AnalyzedFact::build(
                                        nm.fact_id_hash,
                                        j,
                                        new_validity,
                                        title,
                                        new_toks,
                                        new_txt,
                                        new_sc,
                                        None,
                                    ));
                                } else {
                                    stats.unchanged_live_facts += 1;
                                }

                                if tier_promoted {
                                    let txt = match cached_new_text {
                                        Some(t) => Some(t),
                                        None => tokenizer.map(|tok| {
                                            let new_toks = new_pack.fact_tokens(j);
                                            stats.bpe_decodes_performed += 1;
                                            tok.decode(&new_toks)
                                        }),
                                    };
                                    trust_promotions.push(TrustPromotion {
                                        old_fact_id: om.fact_id_hash,
                                        new_fact_id: nm.fact_id_hash,
                                        old_tier,
                                        new_tier,
                                        old_domain_bloom: old_sc.origin_domain_bloom,
                                        new_domain_bloom: new_sc.origin_domain_bloom,
                                        decoded_text: txt,
                                    });
                                }
                            }
                        }
                    }
                    i += 1;
                    j += 1;
                }
                std::cmp::Ordering::Less => {
                    if is_bpack_fact_live(&om, old_tomb, i) {
                        unmatched_old.push((i, om, RetractionKind::Missing));
                    }
                    i += 1;
                }
                std::cmp::Ordering::Greater => {
                    if is_bpack_fact_live(&nm, new_tomb, j) {
                        unmatched_new.push((j, nm));
                    }
                    j += 1;
                }
            }
        }

        while i < n_old {
            if let Some(om) = old_pack.fact_meta_v2(i) {
                if is_bpack_fact_live(&om, old_tomb, i) {
                    unmatched_old.push((i, om, RetractionKind::Missing));
                }
            }
            i += 1;
        }

        while j < n_new {
            if let Some(nm) = new_pack.fact_meta_v2(j) {
                if is_bpack_fact_live(&nm, new_tomb, j) {
                    unmatched_new.push((j, nm));
                }
            }
            j += 1;
        }

        // Materialize changed items ONLY (decoding strictly changed items when `tokenizer` is provided).
        let old_changed: Vec<AnalyzedFact> = unmatched_old
            .into_iter()
            .map(|(d, meta, reason)| {
                let tokens = old_pack.fact_tokens(d);
                let title = old_pack.fact_title(d).map(str::to_string);
                let text = tokenizer.map(|tok| {
                    stats.bpe_decodes_performed += 1;
                    tok.decode(&tokens)
                });
                let sidecar = self.lookup_old_sidecar(meta.fact_id_hash);
                AnalyzedFact::build(
                    meta.fact_id_hash,
                    d,
                    decode_meta_validity(&meta),
                    title,
                    tokens,
                    text,
                    sidecar,
                    Some(reason),
                )
            })
            .collect();

        let new_changed: Vec<AnalyzedFact> = unmatched_new
            .into_iter()
            .map(|(d, meta)| {
                let tokens = new_pack.fact_tokens(d);
                let title = new_pack.fact_title(d).map(str::to_string);
                let text = tokenizer.map(|tok| {
                    stats.bpe_decodes_performed += 1;
                    tok.decode(&tokens)
                });
                let sidecar = self.lookup_new_sidecar(meta.fact_id_hash);
                AnalyzedFact::build(
                    meta.fact_id_hash,
                    d,
                    decode_meta_validity(&meta),
                    title,
                    tokens,
                    text,
                    sidecar,
                    None,
                )
            })
            .collect();

        let mut report = EpistemicDiffReport {
            added_facts: Vec::new(),
            retracted_facts: Vec::new(),
            value_and_temporal_shifts,
            trust_promotions,
            contradiction_candidates: Vec::new(),
            stats,
        };

        classify_unmatched_and_contradictions(
            &old_changed,
            &new_changed,
            &modified_live_new,
            Some((new_pack, new_tomb, self.new_sidecars)),
            &mut report.added_facts,
            &mut report.retracted_facts,
            &mut report.value_and_temporal_shifts,
            &mut report.trust_promotions,
            &mut report.contradiction_candidates,
        );

        retracted_facts.append(&mut report.retracted_facts);
        report.retracted_facts = retracted_facts;
        sort_report_deterministically(&mut report);
        report
    }

    /// Streaming diff over typed epistemic record slices (auto-sorted by `fact_id` ascending if needed).
    pub fn diff_typed_records<T: Tokenizer>(
        &self,
        old_records: &[TypedEpistemicRecord],
        new_records: &[TypedEpistemicRecord],
        tokenizer: Option<&T>,
    ) -> EpistemicDiffReport {
        let mut old_sorted: Vec<&TypedEpistemicRecord> = old_records.iter().collect();
        let mut new_sorted: Vec<&TypedEpistemicRecord> = new_records.iter().collect();
        if !is_sorted_by_fact_id(&old_sorted) {
            old_sorted.sort_unstable_by_key(|r| r.fact_id);
        }
        if !is_sorted_by_fact_id(&new_sorted) {
            new_sorted.sort_unstable_by_key(|r| r.fact_id);
        }
        self.diff_typed_record_streams(old_sorted.into_iter(), new_sorted.into_iter(), tokenizer)
    }

    /// Single-pass $O(N_{\text{old}} + N_{\text{new}})$ streaming diff over two `FactId`-sorted iterators.
    pub fn diff_typed_record_streams<'r, IOld, INew, T>(
        &self,
        mut old_iter: IOld,
        mut new_iter: INew,
        tokenizer: Option<&T>,
    ) -> EpistemicDiffReport
    where
        IOld: Iterator<Item = &'r TypedEpistemicRecord>,
        INew: Iterator<Item = &'r TypedEpistemicRecord>,
        T: Tokenizer,
    {
        let mut stats = DiffExecutionStats::default();
        let mut value_and_temporal_shifts = Vec::new();
        let mut trust_promotions = Vec::new();
        let mut old_changed: Vec<AnalyzedFact> = Vec::new();
        let mut new_changed: Vec<AnalyzedFact> = Vec::new();
        let mut modified_live_new: Vec<AnalyzedFact> = Vec::new();
        let mut surviving_unchanged_raw: Vec<(&'r TypedEpistemicRecord, FactEpistemicSidecar)> =
            Vec::new();

        let mut cur_old = old_iter.next();
        let mut cur_new = new_iter.next();

        if cur_old.is_some() {
            stats.old_total_facts += 1;
        }
        if cur_new.is_some() {
            stats.new_total_facts += 1;
        }

        let mut advance_old = |stats: &mut DiffExecutionStats| -> Option<&'r TypedEpistemicRecord> {
            let nxt = old_iter.next();
            if nxt.is_some() {
                stats.old_total_facts += 1;
            }
            nxt
        };
        let mut advance_new = |stats: &mut DiffExecutionStats| -> Option<&'r TypedEpistemicRecord> {
            let nxt = new_iter.next();
            if nxt.is_some() {
                stats.new_total_facts += 1;
            }
            nxt
        };

        while let (Some(o), Some(n)) = (cur_old, cur_new) {
            match o.fact_id.cmp(&n.fact_id) {
                std::cmp::Ordering::Equal => {
                    let o_live = o.is_live && !o.is_superseded;
                    let n_live = n.is_live && !n.is_superseded;
                    match (o_live, n_live) {
                        (false, false) => {}
                        (true, false) => {
                            let reason = if n.is_superseded {
                                RetractionKind::Superseded
                            } else {
                                RetractionKind::Tombstoned
                            };
                            old_changed.push(analyze_typed_record(
                                o,
                                self.old_sidecars,
                                tokenizer,
                                &mut stats,
                                Some(reason),
                            ));
                        }
                        (false, true) => {
                            new_changed.push(analyze_typed_record(
                                n,
                                self.new_sidecars,
                                tokenizer,
                                &mut stats,
                                None,
                            ));
                        }
                        (true, true) => {
                            let osc = self
                                .old_sidecars
                                .and_then(|m| m.get(&o.fact_id).copied())
                                .unwrap_or(o.sidecar);
                            let nsc = self
                                .new_sidecars
                                .and_then(|m| m.get(&n.fact_id).copied())
                                .unwrap_or(n.sidecar);
                            let o_tier = osc.effective_trust_tier();
                            let n_tier = nsc.effective_trust_tier();
                            let o_val = (o.valid_from_day, o.valid_to_day);
                            let n_val = (n.valid_from_day, n.valid_to_day);
                            let toks_eq = o.tokens == n.tokens;
                            let val_eq = o_val == n_val;
                            let promoted = n_tier > o_tier;

                            if toks_eq && val_eq && !promoted {
                                stats.unchanged_live_facts += 1;
                                // Zero BPE decode and zero token-vec clone for unchanged surviving record!
                                surviving_unchanged_raw.push((n, nsc));
                            } else {
                                let o_txt = resolve_record_text(o, tokenizer, &mut stats);
                                let n_txt = if toks_eq && n.text.is_none() {
                                    o_txt.clone()
                                } else {
                                    resolve_record_text(n, tokenizer, &mut stats)
                                };
                                if !toks_eq || !val_eq {
                                    let old_num = o_txt
                                        .as_deref()
                                        .and_then(primary_numeric_mention_display);
                                    let new_num = n_txt
                                        .as_deref()
                                        .and_then(primary_numeric_mention_display);
                                    let shift_kind = classify_shift_kind(
                                        !toks_eq,
                                        old_num.as_deref(),
                                        new_num.as_deref(),
                                        !val_eq,
                                    );
                                    value_and_temporal_shifts.push(ValueAndTemporalShift {
                                        anchor_hash: nsc
                                            .explicit_anchor_hash()
                                            .or_else(|| osc.explicit_anchor_hash())
                                            .unwrap_or(o.fact_id),
                                        shift_kind,
                                        old_fact_id: o.fact_id,
                                        new_fact_id: n.fact_id,
                                        old_dense_id: o.dense_id,
                                        new_dense_id: n.dense_id,
                                        title: n.title.clone().or_else(|| o.title.clone()),
                                        old_numeric_value: old_num,
                                        new_numeric_value: new_num,
                                        old_validity: o_val,
                                        new_validity: n_val,
                                        old_tokens: o.tokens.clone(),
                                        new_tokens: n.tokens.clone(),
                                        old_text: o_txt,
                                        new_text: n_txt.clone(),
                                    });
                                    modified_live_new.push(AnalyzedFact::build(
                                        n.fact_id,
                                        n.dense_id,
                                        n_val,
                                        n.title.clone(),
                                        n.tokens.clone(),
                                        n_txt.clone(),
                                        nsc,
                                        None,
                                    ));
                                } else {
                                    stats.unchanged_live_facts += 1;
                                    surviving_unchanged_raw.push((n, nsc));
                                }
                                if promoted {
                                    trust_promotions.push(TrustPromotion {
                                        old_fact_id: o.fact_id,
                                        new_fact_id: n.fact_id,
                                        old_tier: o_tier,
                                        new_tier: n_tier,
                                        old_domain_bloom: osc.origin_domain_bloom,
                                        new_domain_bloom: nsc.origin_domain_bloom,
                                        decoded_text: n_txt,
                                    });
                                }
                            }
                        }
                    }
                    cur_old = advance_old(&mut stats);
                    cur_new = advance_new(&mut stats);
                }
                std::cmp::Ordering::Less => {
                    if o.is_live && !o.is_superseded {
                        old_changed.push(analyze_typed_record(
                            o,
                            self.old_sidecars,
                            tokenizer,
                            &mut stats,
                            Some(RetractionKind::Missing),
                        ));
                    }
                    cur_old = advance_old(&mut stats);
                }
                std::cmp::Ordering::Greater => {
                    if n.is_live && !n.is_superseded {
                        new_changed.push(analyze_typed_record(
                            n,
                            self.new_sidecars,
                            tokenizer,
                            &mut stats,
                            None,
                        ));
                    }
                    cur_new = advance_new(&mut stats);
                }
            }
        }

        while let Some(o) = cur_old {
            if o.is_live && !o.is_superseded {
                old_changed.push(analyze_typed_record(
                    o,
                    self.old_sidecars,
                    tokenizer,
                    &mut stats,
                    Some(RetractionKind::Missing),
                ));
            }
            cur_old = advance_old(&mut stats);
        }

        while let Some(n) = cur_new {
            if n.is_live && !n.is_superseded {
                new_changed.push(analyze_typed_record(
                    n,
                    self.new_sidecars,
                    tokenizer,
                    &mut stats,
                    None,
                ));
            }
            cur_new = advance_new(&mut stats);
        }

        let mut report = EpistemicDiffReport {
            added_facts: Vec::new(),
            retracted_facts: Vec::new(),
            value_and_temporal_shifts,
            trust_promotions,
            contradiction_candidates: Vec::new(),
            stats,
        };

        let mut seen_muc_pairs = classify_unmatched_and_contradictions(
            &old_changed,
            &new_changed,
            &modified_live_new,
            None,
            &mut report.added_facts,
            &mut report.retracted_facts,
            &mut report.value_and_temporal_shifts,
            &mut report.trust_promotions,
            &mut report.contradiction_candidates,
        );

        // $O(N)$ anchor-filtered contradiction check of newly added AND same-ID modified facts
        // against unchanged surviving typed records (with 0 BPE decodes on unchanged records!).
        if (!new_changed.is_empty() || !modified_live_new.is_empty())
            && !surviving_unchanged_raw.is_empty()
        {
            probe_typed_survivors_linear(
                &new_changed,
                &modified_live_new,
                &surviving_unchanged_raw,
                &mut seen_muc_pairs,
                &mut report.contradiction_candidates,
            );
        }

        sort_report_deterministically(&mut report);
        report
    }

    #[inline]
    fn lookup_old_sidecar(&self, fact_id: FactId) -> FactEpistemicSidecar {
        self.old_sidecars
            .and_then(|m| m.get(&fact_id).copied())
            .unwrap_or_default()
    }

    #[inline]
    fn lookup_new_sidecar(&self, fact_id: FactId) -> FactEpistemicSidecar {
        self.new_sidecars
            .and_then(|m| m.get(&fact_id).copied())
            .unwrap_or_default()
    }
}

// ============================================================================
// Shared Epistemic Semantic, Numeric, Negation & Token-Template Primitives
// ============================================================================

/// Structured numeric mention extracted from fact text (e.g., `"14.82 MPa"` -> `14.82`, `"MPa"`).
#[derive(Clone, Debug, PartialEq)]
pub struct NumericMention {
    pub raw: String,
    pub value: f64,
    pub unit: String,
}

#[derive(Clone, Debug)]
struct SpannedNumericMention {
    mention: NumericMention,
    byte_start: usize,
    byte_end: usize,
}

/// Scale-invariant floating-point comparison for numeric drift and contradiction checks
/// (handles arbitrary orders of magnitude from `1e-18` to `1e+24` without absolute-epsilon blindness).
#[inline]
pub fn numeric_values_approx_eq(a: f64, b: f64) -> bool {
    if a == b {
        return true;
    }
    if !a.is_finite() || !b.is_finite() {
        return false;
    }
    let scale = a.abs().max(b.abs());
    if scale == 0.0 {
        return true;
    }
    (a - b).abs() <= scale * 1e-12
}

#[inline]
fn can_precede_unary_sign(prev: Option<char>) -> bool {
    match prev {
        None => true,
        Some(ch) if ch.is_whitespace() => true,
        Some(
            '(' | '[' | '{' | '=' | ':' | ',' | ';' | '<' | '>' | '/' | '~' | '±' | '（' | '「'
            | '『' | '【' | '：' | '、' | '〜',
        ) => true,
        // Japanese Hiragana / Katakana / Kanji particles and words (e.g. `温度は-12 °C`, `閾値が-5 V`)
        Some(ch) if !ch.is_ascii() && !ch.is_numeric() && ch != '°' && ch != '%' => true,
        _ => false,
    }
}

/// Extract numeric quantities (including 3-digit comma groups like `12,345 kg`, UTF-8-preceded
/// negative values like `温度は-12 °C`, and scientific notation like `1e-3 A`, `2.5E+6 Pa`)
/// while skipping hyphenated/alphanumeric identifiers (`Valve-A1`, `pay-gw-02`, `0x1234`, `sha256`).
pub fn extract_numeric_mentions(text: &str) -> Vec<NumericMention> {
    extract_numeric_mentions_spanned(text)
        .into_iter()
        .map(|s| s.mention)
        .collect()
}

fn extract_numeric_mentions_spanned(text: &str) -> Vec<SpannedNumericMention> {
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut out = Vec::new();
    let mut idx = 0usize;

    while idx < len {
        let b = bytes[idx];

        // 1. Skip entire ASCII identifiers (including hyphenated/underscored suffixes like `pay-gw-02`, `Valve-A1`, `L0`).
        if b.is_ascii_alphabetic() || b == b'_' {
            idx += 1;
            while idx < len {
                let c = bytes[idx];
                if c.is_ascii_alphanumeric() || c == b'_' {
                    idx += 1;
                } else if c == b'-' && idx + 1 < len && (bytes[idx + 1].is_ascii_alphanumeric() || bytes[idx + 1] == b'_') {
                    idx += 2;
                } else {
                    break;
                }
            }
            continue;
        }

        // 2. Skip hex/binary/octal literals (`0xdead_beef`, `0b1010`, `0o755`).
        if b == b'0'
            && idx + 2 <= len
            && idx + 1 < len
            && matches!(bytes[idx + 1], b'x' | b'X' | b'b' | b'B' | b'o' | b'O')
        {
            idx += 2;
            while idx < len && (bytes[idx].is_ascii_hexdigit() || bytes[idx] == b'_') {
                idx += 1;
            }
            continue;
        }

        let prev_char = text[..idx].chars().next_back();
        let is_signed_num = (b == b'-' || b == b'+')
            && idx + 1 < len
            && bytes[idx + 1].is_ascii_digit()
            && can_precede_unary_sign(prev_char);

        if !b.is_ascii_digit() && !is_signed_num {
            let step = text[idx..].chars().next().map_or(1, char::len_utf8);
            idx += step;
            continue;
        }

        // Guard against digits glued immediately after an identifier/hyphen if reached directly.
        if b.is_ascii_digit()
            && matches!(prev_char, Some(c) if c.is_ascii_alphabetic() || c == '_')
        {
            while idx < len && (bytes[idx].is_ascii_alphanumeric() || bytes[idx] == b'_') {
                idx += 1;
            }
            continue;
        }

        let start = idx;
        if b == b'-' || b == b'+' {
            idx += 1;
        }

        let first_group_start = idx;
        while idx < len && bytes[idx].is_ascii_digit() {
            idx += 1;
        }
        let first_group_len = idx - first_group_start;

        // Consume canonical 3-digit thousands groups (`12,345`, `1,234,567`) without merging
        // ordinary comma-separated lists (`1, 2`, `12,34`, `1234,567`, `12,3456`).
        if (1..=3).contains(&first_group_len) {
            while idx + 4 <= len
                && bytes[idx] == b','
                && bytes[idx + 1].is_ascii_digit()
                && bytes[idx + 2].is_ascii_digit()
                && bytes[idx + 3].is_ascii_digit()
                && (idx + 4 == len || !bytes[idx + 4].is_ascii_digit())
            {
                idx += 4;
            }
        }

        // Optional fractional digits (`.82`).
        if idx + 1 < len && bytes[idx] == b'.' && bytes[idx + 1].is_ascii_digit() {
            idx += 1;
            while idx < len && bytes[idx].is_ascii_digit() {
                idx += 1;
            }
        }

        // Optional scientific/exponential notation (`1e-3`, `2.5E+6`, `1e3`).
        if idx < len && (bytes[idx] == b'e' || bytes[idx] == b'E') {
            let mut e_idx = idx + 1;
            let has_exp_sign = if e_idx < len && (bytes[e_idx] == b'+' || bytes[e_idx] == b'-') {
                e_idx += 1;
                true
            } else {
                false
            };
            let exp_digits_start = e_idx;
            while e_idx < len && bytes[e_idx].is_ascii_digit() {
                e_idx += 1;
            }
            if e_idx > exp_digits_start {
                let clean_boundary = has_exp_sign
                    || e_idx == len
                    || (!bytes[e_idx].is_ascii_alphanumeric() && bytes[e_idx] != b'_');
                if clean_boundary {
                    idx = e_idx;
                }
            }
        }

        let num_end = idx;
        // Skip digit-prefixed identifiers like `3d_model` or `2fa_token`.
        if num_end < len && bytes[num_end] == b'_' {
            idx = num_end + 1;
            while idx < len && (bytes[idx].is_ascii_alphanumeric() || bytes[idx] == b'_') {
                idx += 1;
            }
            continue;
        }

        let num_str = &text[start..num_end];
        let clean_num: Cow<'_, str> = if num_str.contains(',') {
            Cow::Owned(num_str.chars().filter(|&c| c != ',').collect())
        } else {
            Cow::Borrowed(num_str)
        };
        let Ok(value) = clean_num.parse::<f64>() else {
            continue;
        };

        // Parse optional measurement unit (`14.82 MPa`, `-12 °C`, `3000ms`, `99.9%`, `1e-3 A`),
        // strictly excluding trailing CJK/Japanese prose (`°Cです` -> unit `°C`).
        let mut unit_start = num_end;
        while unit_start < len && bytes[unit_start] == b' ' {
            unit_start += 1;
        }
        let mut unit_end = unit_start;
        if unit_start < len {
            if bytes[unit_start] == b'%' {
                unit_end = unit_start + 1;
            } else {
                let tail = &text[unit_start..];
                for ch in tail.chars() {
                    if ch.is_ascii_alphabetic()
                        || matches!(ch, '/' | '°' | 'μ' | 'µ' | 'Ω' | 'Ω' | '℃' | '℉')
                    {
                        unit_end += ch.len_utf8();
                    } else {
                        break;
                    }
                }
                // Do not treat the prefix of an identifier like `10 node_1` or `3d_model` as a unit.
                if unit_end < len
                    && (bytes[unit_end].is_ascii_digit() || bytes[unit_end] == b'_')
                {
                    if unit_start == num_end {
                        // Attached digit+letters+digit/underscore (`3d_model`, `12ab34`) -> skip whole token!
                        idx = unit_end + 1;
                        while idx < len
                            && (bytes[idx].is_ascii_alphanumeric() || bytes[idx] == b'_')
                        {
                            idx += 1;
                        }
                        continue;
                    }
                    unit_end = unit_start;
                }
            }
        }

        let candidate_unit = if unit_end > unit_start {
            let u = &text[unit_start..unit_end];
            if is_stopword_non_unit(u) {
                ""
            } else {
                u
            }
        } else {
            ""
        };

        let (raw, unit, final_end) = if !candidate_unit.is_empty() {
            idx = unit_end;
            (
                text[start..unit_end].trim().to_string(),
                candidate_unit.to_string(),
                unit_end,
            )
        } else {
            (num_str.to_string(), String::new(), num_end)
        };

        out.push(SpannedNumericMention {
            mention: NumericMention { raw, value, unit },
            byte_start: start,
            byte_end: final_end,
        });
    }
    out
}

fn is_stopword_non_unit(word: &str) -> bool {
    // Uppercase `A` is SI Ampere (`1e-3 A`, `312.5 A`), whereas lowercase `a` is the English article.
    if word == "A" {
        return false;
    }
    matches!(
        word.to_ascii_lowercase().as_str(),
        "is"
            | "are"
            | "was"
            | "were"
            | "and"
            | "or"
            | "to"
            | "from"
            | "in"
            | "on"
            | "at"
            | "by"
            | "of"
            | "for"
            | "with"
            | "than"
            | "per"
            | "a"
            | "an"
            | "the"
            | "not"
            | "no"
            | "under"
            | "over"
            | "while"
            | "during"
            | "days"
    )
}

pub fn primary_numeric_mention_display(text: &str) -> Option<String> {
    let mentions = extract_numeric_mentions(text);
    if mentions.is_empty() {
        None
    } else if mentions.len() == 1 {
        Some(mentions[0].raw.clone())
    } else {
        Some(
            mentions
                .iter()
                .map(|m| m.raw.as_str())
                .collect::<Vec<_>>()
                .join(", "),
        )
    }
}

/// Detect negation / prohibition polarity markers in English or Japanese fact statements.
pub fn has_negation_marker(text: &str) -> bool {
    for w in text.split(|c: char| !c.is_ascii_alphanumeric() && c != '\'') {
        if w.len() >= 2
            && (w.eq_ignore_ascii_case("not")
                || w.eq_ignore_ascii_case("never")
                || w.eq_ignore_ascii_case("no")
                || w.eq_ignore_ascii_case("none")
                || w.eq_ignore_ascii_case("cannot")
                || w.eq_ignore_ascii_case("can't")
                || w.eq_ignore_ascii_case("mustn't")
                || w.eq_ignore_ascii_case("shouldn't")
                || w.eq_ignore_ascii_case("won't")
                || w.eq_ignore_ascii_case("don't")
                || w.eq_ignore_ascii_case("doesn't")
                || w.eq_ignore_ascii_case("didn't")
                || w.eq_ignore_ascii_case("isn't")
                || w.eq_ignore_ascii_case("aren't")
                || w.eq_ignore_ascii_case("wasn't")
                || w.eq_ignore_ascii_case("weren't")
                || w.eq_ignore_ascii_case("prohibited")
                || w.eq_ignore_ascii_case("forbidden")
                || w.eq_ignore_ascii_case("disabled"))
        {
            return true;
        }
    }
    if !text.is_ascii() {
        for ja_neg in [
            "ではない",
            "でない",
            "ません",
            "禁止",
            "不可",
            "無効",
            "してはならない",
            "せず",
        ] {
            if text.contains(ja_neg) {
                return true;
            }
        }
    }
    false
}

/// Returns `true` iff two closed-open/inclusive day intervals `[a_from, a_to]` and `[b_from, b_to]` overlap.
#[inline]
pub fn intervals_overlap(a: (Option<Day>, Option<Day>), b: (Option<Day>, Option<Day>)) -> bool {
    let a_start = a.0.unwrap_or(Day::MIN);
    let a_end = a.1.unwrap_or(Day::MAX);
    let b_start = b.0.unwrap_or(Day::MIN);
    let b_end = b.1.unwrap_or(Day::MAX);
    a_start <= b_end && b_start <= a_end
}

#[inline]
pub fn intersect_intervals(
    a: (Option<Day>, Option<Day>),
    b: (Option<Day>, Option<Day>),
) -> (Option<Day>, Option<Day>) {
    let start = match (a.0, b.0) {
        (Some(x), Some(y)) => Some(x.max(y)),
        (Some(x), None) => Some(x),
        (None, Some(y)) => Some(y),
        (None, None) => None,
    };
    let end = match (a.1, b.1) {
        (Some(x), Some(y)) => Some(x.min(y)),
        (Some(x), None) => Some(x),
        (None, Some(y)) => Some(y),
        (None, None) => None,
    };
    (start, end)
}

/// Scope generic single-word section subjects (e.g. `"status"`, `"limit"`) to their document title,
/// while keeping self-identifying multi-word / entity subjects independent of filename revisions.
fn anchor_title_scope(title: Option<&str>, subject_norm: &str) -> String {
    let is_self_identifying = subject_norm.split_whitespace().count() >= 2
        || subject_norm.chars().any(|c| c.is_ascii_digit() || c == '-' || c == '_')
        || (!subject_norm.is_ascii() && subject_norm.chars().count() >= 2);
    if is_self_identifying {
        String::new()
    } else {
        title.unwrap_or("").trim().to_lowercase()
    }
}

/// Canonical semantic anchor skeleton computed from decoded fact text + optional title:
/// 1. `numeric_skeleton_hash`: statement with numbers/units normalized to `<num>` and negation tokens stripped.
/// 2. `lhs_copula_hash`: UTF-8-safe `(subject_lhs, relation_copula)` hash before ASCII copula markers
///    (located via 1-to-1 byte-preserving `to_ascii_lowercase()` so multi-byte casing like `'İ'`
///    never shifts UTF-8 slice boundaries!) or Japanese `'は'`.
#[derive(Clone, Debug)]
pub(crate) struct DecodedAnchorInfo {
    pub numeric_skeleton_hash: u64,
    pub lhs_copula_hash: Option<u64>,
    pub rhs_object: Option<String>,
    pub min_lhs_plus_copula_tokens: usize,
    pub rhs_has_numeric_or_negation: bool,
}

fn compute_decoded_anchors_with_spanned(
    title: Option<&str>,
    text: &str,
    spanned: &[SpannedNumericMention],
) -> DecodedAnchorInfo {
    // 1. UTF-8 safe LHS subject+relation copula split FIRST so numbers inside the LHS subject
    //    (e.g. `Valve 1`, `Commentary note 0`) are never erased into `<num>`!
    //    `to_ascii_lowercase()` preserves exact 1-to-1 UTF-8 byte lengths and char boundaries
    //    for all multi-byte codepoints (including Turkish `İ`, CJK, etc.).
    let is_ascii_text = text.is_ascii();
    let leading_ws = text.len() - text.trim_start().len();
    let clean = if is_ascii_text {
        text.trim().trim_end_matches(['.', '!', '?'])
    } else {
        text.trim().trim_end_matches(['.', '!', '?', '。'])
    };
    let ascii_low = clean.to_ascii_lowercase();
    let mut lhs_copula_hash = None;
    let mut rhs_object = None;
    let mut rhs_byte_start_in_text: usize = 0;
    let mut min_lhs_plus_copula_tokens: usize = 0;

    let has_is = ascii_low.contains(" is ");
    let has_was = ascii_low.contains(" was ");
    let has_has = ascii_low.contains(" has ");
    let has_routes = ascii_low.contains(" routes ");

    let candidate_markers: &[&str] = &[
        " is located in ",
        " was born in ",
        " died in ",
        " is headquartered in ",
        " is a citizen of ",
        " has capital ",
        " was created by ",
        " has country of origin ",
        " routes outbound traffic to ",
        " routes to ",
        " connects to ",
        " must not exceed ",
        " equals ",
        " costs ",
        " is ",
        " was ",
        " = ",
        " -> ",
        ": ",
    ];

    for &marker in candidate_markers {
        if (marker.starts_with(" is ") && !has_is)
            || (marker.starts_with(" was ") && !has_was)
            || (marker.starts_with(" has ") && !has_has)
            || (marker.starts_with(" routes ") && !has_routes)
        {
            continue;
        }
        if let Some(pos) = ascii_low.find(marker) {
            let raw_lhs = clean[..pos].trim();
            let rhs = clean[pos + marker.len()..].trim();
            if raw_lhs.chars().count() >= 2 && !rhs.is_empty() {
                let lhs_norm = if is_ascii_text {
                    ascii_low[..pos].trim().to_string()
                } else {
                    raw_lhs.to_lowercase()
                };
                let scope = anchor_title_scope(title, &lhs_norm);
                let lhs_key = format!("{scope}||{lhs_norm}||{}", marker.trim());
                lhs_copula_hash = Some(fnv1a(lhs_key.as_bytes()));
                rhs_object = Some(rhs.to_string());
                rhs_byte_start_in_text = leading_ws + pos + marker.len();
                let marker_words = marker.split_whitespace().count().max(1);
                min_lhs_plus_copula_tokens = raw_lhs.split_whitespace().count() + marker_words;
                break;
            }
        }
    }
    if !is_ascii_text && lhs_copula_hash.is_none() {
        if let Some(pos) = clean.find('は') {
            let raw_lhs = clean[..pos].trim();
            let rhs = clean[pos + 'は'.len_utf8()..]
                .trim()
                .trim_end_matches("である")
                .trim_end_matches("です")
                .trim();
            if raw_lhs.chars().count() >= 2 && !rhs.is_empty() {
                let lhs_norm = raw_lhs.to_lowercase();
                let scope = anchor_title_scope(title, &lhs_norm);
                let lhs_key = format!("{scope}||{lhs_norm}||は");
                lhs_copula_hash = Some(fnv1a(lhs_key.as_bytes()));
                rhs_object = Some(rhs.to_string());
                rhs_byte_start_in_text = leading_ws + pos + 'は'.len_utf8();
                min_lhs_plus_copula_tokens = 2;
            }
        }
    }

    // 2. Build `<num>` / negation-stripped skeleton in a single contiguous buffer (0 per-word String allocations!).
    let rhs_has_numeric = spanned
        .iter()
        .any(|sm| sm.byte_start >= rhs_byte_start_in_text);
    let rhs_has_neg = rhs_object.as_deref().is_some_and(has_negation_marker);

    let mut masked: Cow<'_, str> = if rhs_has_numeric {
        let mut s = text.to_string();
        for sm in spanned.iter().rev() {
            if sm.byte_start >= rhs_byte_start_in_text {
                s.replace_range(sm.byte_start..sm.byte_end, " <num> ");
            }
        }
        Cow::Owned(s)
    } else {
        Cow::Borrowed(text)
    };
    if !is_ascii_text {
        for ja_neg in ["してはならない", "ではない", "でない", "ません", "禁止", "不可", "せず"] {
            if masked.contains(ja_neg) {
                masked = Cow::Owned(masked.replace(ja_neg, " "));
            }
        }
    }

    let mut skel_body = String::with_capacity(masked.len());
    let mut word_count = 0usize;
    for raw_tok in masked.split(|c: char| {
        c.is_whitespace() || matches!(c, '.' | ',' | ';' | '!' | '?' | '。' | '、')
    }) {
        if raw_tok.is_empty() {
            continue;
        }
        if raw_tok.eq_ignore_ascii_case("not")
            || raw_tok.eq_ignore_ascii_case("never")
            || raw_tok.eq_ignore_ascii_case("no")
            || raw_tok.eq_ignore_ascii_case("cannot")
            || raw_tok.eq_ignore_ascii_case("isn't")
            || raw_tok.eq_ignore_ascii_case("aren't")
            || raw_tok.eq_ignore_ascii_case("wasn't")
            || raw_tok.eq_ignore_ascii_case("weren't")
            || raw_tok.eq_ignore_ascii_case("mustn't")
            || raw_tok.eq_ignore_ascii_case("don't")
            || raw_tok.eq_ignore_ascii_case("doesn't")
            || raw_tok.eq_ignore_ascii_case("didn't")
        {
            continue;
        }
        if word_count > 0 {
            skel_body.push(' ');
        }
        word_count += 1;
        if raw_tok.is_ascii() {
            for b in raw_tok.bytes() {
                skel_body.push(b.to_ascii_lowercase() as char);
            }
        } else {
            for ch in raw_tok.chars().flat_map(char::to_lowercase) {
                skel_body.push(ch);
            }
        }
    }

    let numeric_skeleton_hash = if word_count >= 4 {
        let mut h_buf = String::with_capacity(2 + skel_body.len());
        h_buf.push_str("||");
        h_buf.push_str(&skel_body);
        fnv1a(h_buf.as_bytes())
    } else {
        let skel_scope = title.unwrap_or("").trim().to_lowercase();
        let skel_joined = format!("{skel_scope}||{skel_body}");
        fnv1a(skel_joined.as_bytes())
    };

    DecodedAnchorInfo {
        numeric_skeleton_hash,
        lhs_copula_hash,
        rhs_object,
        min_lhs_plus_copula_tokens,
        rhs_has_numeric_or_negation: rhs_has_numeric || rhs_has_neg,
    }
}

/// Token-space Longest Common Prefix (`lcp`) and non-overlapping Longest Common Suffix (`lcs`).
#[inline]
pub(crate) fn token_lcp_lcs(a: &[TokenId], b: &[TokenId]) -> (usize, usize) {
    let min_len = a.len().min(b.len());
    let mut lcp = 0usize;
    while lcp < min_len && a[lcp] == b[lcp] {
        lcp += 1;
    }
    let rem = min_len - lcp;
    let mut lcs = 0usize;
    while lcs < rem && a[a.len() - 1 - lcs] == b[b.len() - 1 - lcs] {
        lcs += 1;
    }
    (lcp, lcs)
}

/// Returns `true` when two distinct token sequences share a dominant subject+frame template
/// around a non-empty localized interior value edit (enabling `0`-decode binary shift/conflict detection).
#[inline]
pub(crate) fn tokens_share_subject_frame_template(a: &[TokenId], b: &[TokenId]) -> bool {
    if a == b || a.len() < 4 || b.len() < 4 {
        return false;
    }
    let (lcp, lcs) = token_lcp_lcs(a, b);
    if lcp + lcs >= a.len() || lcp + lcs >= b.len() {
        return false;
    }
    let max_len = a.len().max(b.len());
    lcp >= 2 && (lcp + lcs) * 2 >= max_len && (lcp + lcs) >= 3
}

#[derive(Clone, Debug)]
pub(crate) struct AnalyzedFact {
    pub fact_id: FactId,
    pub dense_id: u32,
    pub validity: (Option<Day>, Option<Day>),
    pub title: Option<String>,
    pub title_hash: Option<u64>,
    pub tokens: Vec<TokenId>,
    pub text: Option<String>,
    pub numeric_display: Option<String>,
    pub numeric_mentions: Vec<NumericMention>,
    pub negated: bool,
    pub sidecar: FactEpistemicSidecar,
    pub explicit_anchor: Option<u64>,
    pub skeleton_anchor: Option<u64>,
    pub lhs_copula_anchor: Option<u64>,
    pub rhs_object: Option<String>,
    pub min_lhs_plus_copula_tokens: usize,
    pub rhs_has_numeric_or_negation: bool,
    pub retraction_reason: Option<RetractionKind>,
}

impl AnalyzedFact {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn build(
        fact_id: FactId,
        dense_id: u32,
        validity: (Option<Day>, Option<Day>),
        title: Option<String>,
        tokens: Vec<TokenId>,
        text: Option<String>,
        sidecar: FactEpistemicSidecar,
        retraction_reason: Option<RetractionKind>,
    ) -> Self {
        let title_hash = title
            .as_deref()
            .filter(|t| !t.trim().is_empty())
            .map(|t| fnv1a(t.trim().to_lowercase().as_bytes()));
        let explicit_anchor = sidecar.explicit_anchor_hash();
        let (
            numeric_mentions,
            numeric_display,
            negated,
            skeleton_anchor,
            lhs_copula_anchor,
            rhs_object,
            min_lhs_plus_copula_tokens,
            rhs_has_numeric_or_negation,
        ) = if let Some(ref txt) = text {
            let spanned = extract_numeric_mentions_spanned(txt);
            let info = compute_decoded_anchors_with_spanned(title.as_deref(), txt, &spanned);
            let mentions: Vec<NumericMention> = spanned.into_iter().map(|s| s.mention).collect();
            let num_disp = if mentions.is_empty() {
                None
            } else if mentions.len() == 1 {
                Some(mentions[0].raw.clone())
            } else {
                Some(
                    mentions
                        .iter()
                        .map(|m| m.raw.as_str())
                        .collect::<Vec<_>>()
                        .join(", "),
                )
            };
            let neg = has_negation_marker(txt);
            (
                mentions,
                num_disp,
                neg,
                Some(info.numeric_skeleton_hash),
                info.lhs_copula_hash,
                info.rhs_object,
                info.min_lhs_plus_copula_tokens,
                info.rhs_has_numeric_or_negation,
            )
        } else {
            (Vec::new(), None, false, None, None, None, 0, false)
        };

        Self {
            fact_id,
            dense_id,
            validity,
            title,
            title_hash,
            tokens,
            text,
            numeric_display,
            numeric_mentions,
            negated,
            sidecar,
            explicit_anchor,
            skeleton_anchor,
            lhs_copula_anchor,
            rhs_object,
            min_lhs_plus_copula_tokens,
            rhs_has_numeric_or_negation,
            retraction_reason,
        }
    }
}

fn ascii_digit_signature(s: &str) -> Vec<char> {
    s.chars().filter(|c| c.is_ascii_digit()).collect()
}

/// Score whether an unmatched `old` fact and an unmatched `new` fact represent the same
/// anchored subject+relation undergoing a `ValueAndTemporalShift`.
///
/// Document `title` is used ONLY as a tie-breaking corroborator — never as a standalone match,
/// and never overriding disagreeing explicit or decoded `(subject, relation)` anchors.
pub(crate) fn match_shift_anchor(old: &AnalyzedFact, new: &AnalyzedFact) -> Option<(u8, u64)> {
    if !old.sidecar.single_valued || !new.sidecar.single_valued {
        return None;
    }
    let same_title = match (old.title_hash, new.title_hash) {
        (Some(ot), Some(nt)) => ot == nt,
        _ => false,
    };

    // Tier 6 (strongest): explicit `(subject_hash, relation_hash)` sidecar match.
    // If both sides declare explicit anchors and they differ, veto weaker fallbacks immediately.
    match (old.explicit_anchor, new.explicit_anchor) {
        (Some(oa), Some(na)) if oa == na => return Some((6, oa)),
        (Some(_), Some(_)) => return None,
        _ => {}
    }

    // Tier 5/4: identical `<num>` / negation-stripped semantic skeleton hash.
    if let (Some(os), Some(ns)) = (old.skeleton_anchor, new.skeleton_anchor) {
        if os == ns {
            return Some((if same_title { 5 } else { 4 }, os));
        }
    }

    // Tier 3/2: identical `(subject_lhs, relation_copula)` anchor (e.g. `"The capital of X is Y"`).
    // If both sides parse explicit `(subject_lhs, copula)` and they disagree, do not fall back!
    match (old.lhs_copula_anchor, new.lhs_copula_anchor) {
        (Some(ol), Some(nl)) if ol == nl => {
            return Some((if same_title { 3 } else { 2 }, ol));
        }
        (Some(_), Some(_)) => return None,
        _ => {}
    }

    // Tier 1: token-space prefix+suffix subject-frame template (used primarily for binary 0-decode mode;
    // when both sides are decoded without copulas/numbers, guard against distinct entity IDs like `node_01` vs `node_02`).
    if tokens_share_subject_frame_template(&old.tokens, &new.tokens) {
        if let (Some(ref ot), Some(ref nt)) = (&old.text, &new.text) {
            if old.numeric_mentions.is_empty()
                && new.numeric_mentions.is_empty()
                && ascii_digit_signature(ot) != ascii_digit_signature(nt)
            {
                return None;
            }
        }
        let (lcp, _) = token_lcp_lcs(&old.tokens, &new.tokens);
        let mut buf = Vec::with_capacity(lcp * 4);
        for &t in &old.tokens[..lcp] {
            buf.extend_from_slice(&t.to_le_bytes());
        }
        return Some((if same_title { 2 } else { 1 }, fnv1a(&buf)));
    }
    None
}

/// Detect whether two **simultaneously live** facts form a MUC `ContradictionCandidate`.
pub(crate) fn detect_pair_contradiction(
    left: &AnalyzedFact,
    right: &AnalyzedFact,
) -> Option<ContradictionCandidate> {
    if left.fact_id == right.fact_id
        || !left.sidecar.single_valued
        || !right.sidecar.single_valued
        || !intervals_overlap(left.validity, right.validity)
    {
        return None;
    }

    let (a, b) = if left.fact_id < right.fact_id {
        (left, right)
    } else {
        (right, left)
    };
    let overlap = intersect_intervals(a.validity, b.validity);

    // 1. Explicit single-valued `(subject_hash, relation_hash)` sidecar collision.
    match (a.explicit_anchor, b.explicit_anchor) {
        (Some(la), Some(ra)) if la == ra => {
            if a.tokens != b.tokens {
                let kind = if a.negated != b.negated {
                    ContradictionKind::NegationPolarityConflict
                } else if a.numeric_display.is_some()
                    && b.numeric_display.is_some()
                    && a.numeric_display != b.numeric_display
                {
                    ContradictionKind::NumericValueConflict
                } else {
                    ContradictionKind::SingleValuedAnchorConflict
                };
                return Some(ContradictionCandidate {
                    anchor_hash: la,
                    kind,
                    left_fact_id: a.fact_id,
                    right_fact_id: b.fact_id,
                    left_dense_id: a.dense_id,
                    right_dense_id: b.dense_id,
                    overlap_validity: overlap,
                    left_value: a
                        .numeric_display
                        .clone()
                        .or_else(|| a.rhs_object.clone()),
                    right_value: b
                        .numeric_display
                        .clone()
                        .or_else(|| b.rhs_object.clone()),
                    left_text: a.text.clone(),
                    right_text: b.text.clone(),
                });
            }
            return None;
        }
        (Some(_), Some(_)) => return None,
        _ => {}
    }

    // Veto if both statements parsed explicit `(subject_lhs, copula)` anchors and they DISAGREE
    // (e.g. `Valve 1 pressure is 10 MPa` vs `Valve 2 pressure is 10 MPa`, or `Note 0: ...` vs `Note 1: ...`).
    if let (Some(ll), Some(rl)) = (a.lhs_copula_anchor, b.lhs_copula_anchor) {
        if ll != rl {
            return None;
        }
    }

    // 2. Decoded semantic skeleton collision (numeric value conflict or negation polarity conflict).
    if let (Some(ls), Some(rs)) = (a.skeleton_anchor, b.skeleton_anchor) {
        if ls == rs {
            if a.negated != b.negated {
                return Some(ContradictionCandidate {
                    anchor_hash: ls,
                    kind: ContradictionKind::NegationPolarityConflict,
                    left_fact_id: a.fact_id,
                    right_fact_id: b.fact_id,
                    left_dense_id: a.dense_id,
                    right_dense_id: b.dense_id,
                    overlap_validity: overlap,
                    left_value: Some(if a.negated { "negated" } else { "affirmed" }.to_string()),
                    right_value: Some(if b.negated { "negated" } else { "affirmed" }.to_string()),
                    left_text: a.text.clone(),
                    right_text: b.text.clone(),
                });
            }
            if !a.numeric_mentions.is_empty()
                && a.numeric_mentions.len() == b.numeric_mentions.len()
                && a.numeric_mentions
                    .iter()
                    .zip(b.numeric_mentions.iter())
                    .any(|(x, y)| !numeric_values_approx_eq(x.value, y.value) || x.unit != y.unit)
            {
                return Some(ContradictionCandidate {
                    anchor_hash: ls,
                    kind: ContradictionKind::NumericValueConflict,
                    left_fact_id: a.fact_id,
                    right_fact_id: b.fact_id,
                    left_dense_id: a.dense_id,
                    right_dense_id: b.dense_id,
                    overlap_validity: overlap,
                    left_value: a.numeric_display.clone(),
                    right_value: b.numeric_display.clone(),
                    left_text: a.text.clone(),
                    right_text: b.text.clone(),
                });
            }
        }
    }

    // 3. Decoded single-valued `(subject_lhs, copula)` object conflict.
    if let (Some(ll), Some(rl)) = (a.lhs_copula_anchor, b.lhs_copula_anchor) {
        if ll == rl {
            if let (Some(ref lo), Some(ref ro)) = (&a.rhs_object, &b.rhs_object) {
                if !lo.eq_ignore_ascii_case(ro) {
                    // Do not flag equivalent numeric representations (e.g. `12 MPa` vs `12.0 MPa` if identical text absent).
                    if !a.numeric_mentions.is_empty()
                        && a.numeric_mentions.len() == b.numeric_mentions.len()
                        && a.negated == b.negated
                        && a.numeric_mentions
                            .iter()
                            .zip(b.numeric_mentions.iter())
                            .all(|(x, y)| numeric_values_approx_eq(x.value, y.value) && x.unit == y.unit)
                        && lo.trim() == ro.trim()
                    {
                        return None;
                    }
                    let kind = if a.negated != b.negated {
                        ContradictionKind::NegationPolarityConflict
                    } else if a.numeric_display.is_some()
                        && b.numeric_display.is_some()
                        && a.numeric_display != b.numeric_display
                    {
                        ContradictionKind::NumericValueConflict
                    } else {
                        ContradictionKind::SingleValuedAnchorConflict
                    };
                    return Some(ContradictionCandidate {
                        anchor_hash: ll,
                        kind,
                        left_fact_id: a.fact_id,
                        right_fact_id: b.fact_id,
                        left_dense_id: a.dense_id,
                        right_dense_id: b.dense_id,
                        overlap_validity: overlap,
                        left_value: a.numeric_display.clone().or_else(|| Some(lo.clone())),
                        right_value: b.numeric_display.clone().or_else(|| Some(ro.clone())),
                        left_text: a.text.clone(),
                        right_text: b.text.clone(),
                    });
                }
            }
        }
    }

    // 4. Pure token-space template fallback (detects conflicts with 0 BPE decodes on surviving peers!).
    if (a.text.is_none() || b.text.is_none())
        && a.tokens != b.tokens
        && a.tokens.len() >= 3
        && b.tokens.len() >= 3
    {
        let (lcp, lcs) = token_lcp_lcs(&a.tokens, &b.tokens);
        let decoded_side = if a.text.is_some() {
            Some(a)
        } else if b.text.is_some() {
            Some(b)
        } else {
            None
        };
        if let Some(dec) = decoded_side {
            if dec.explicit_anchor.is_none()
                && dec.lhs_copula_anchor.is_none()
                && dec.numeric_mentions.is_empty()
                && !dec.negated
            {
                return None;
            }
            // Ensure the shared prefix `lcp` covers the entire decoded LHS subject + copula
            // (so differences inside the subject like `Commentary note 0: ...` vs `Commentary note 12: ...`
            // are never mistaken for conflicting RHS values!).
            if dec.min_lhs_plus_copula_tokens > 0 && lcp < dec.min_lhs_plus_copula_tokens {
                return None;
            }
            if let Some(ref rhs) = dec.rhs_object {
                let rhs_words = rhs.split_whitespace().count();
                if !dec.rhs_has_numeric_or_negation && rhs_words > 6 && lcs >= rhs_words {
                    return None;
                }
            }
        }

        let non_empty_mid = lcp + lcs < a.tokens.len() && lcp + lcs < b.tokens.len();
        let min_len = a.tokens.len().min(b.tokens.len());
        let max_len = a.tokens.len().max(b.tokens.len());
        let has_decoded_assertion = decoded_side.is_some_and(|d| {
            d.lhs_copula_anchor.is_some() || !d.numeric_mentions.is_empty() || d.negated
        });

        let frame_ok = non_empty_mid
            && ((lcp >= 3 && (lcp + lcs) * 2 >= max_len)
                || (lcp >= 4 && lcs >= 1 && lcp + lcs + 3 >= min_len && has_decoded_assertion)
                || (min_len == 3 && max_len == 3 && lcp == 2 && has_decoded_assertion));

        if frame_ok {
            let mut buf = Vec::with_capacity(lcp * 4);
            for &t in &a.tokens[..lcp] {
                buf.extend_from_slice(&t.to_le_bytes());
            }
            let anchor = fnv1a(&buf);
            let a_mid = &a.tokens[lcp..a.tokens.len().saturating_sub(lcs)];
            let b_mid = &b.tokens[lcp..b.tokens.len().saturating_sub(lcs)];
            return Some(ContradictionCandidate {
                anchor_hash: anchor,
                kind: ContradictionKind::SingleValuedAnchorConflict,
                left_fact_id: a.fact_id,
                right_fact_id: b.fact_id,
                left_dense_id: a.dense_id,
                right_dense_id: b.dense_id,
                overlap_validity: overlap,
                left_value: a
                    .numeric_display
                    .clone()
                    .or_else(|| Some(format!("tokens{a_mid:?}"))),
                right_value: b
                    .numeric_display
                    .clone()
                    .or_else(|| Some(format!("tokens{b_mid:?}"))),
                left_text: a.text.clone(),
                right_text: b.text.clone(),
            });
        }
    }

    None
}

// ============================================================================
// $O(N)$ Anchor Bucket Indexing for Shifts & Contradiction Probing
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum AnchorKey {
    Explicit(u64),
    Skeleton(u64),
    LhsCopula(u64),
    TokenPrefix3(TokenId, TokenId, TokenId),
    TokenPre2Suf1(TokenId, TokenId, TokenId),
    TokenShort3Pre2(TokenId, TokenId),
}

impl AnchorKey {
    #[inline]
    fn max_fanout(self) -> usize {
        match self {
            AnchorKey::Explicit(_) | AnchorKey::Skeleton(_) | AnchorKey::LhsCopula(_) => {
                MAX_SEMANTIC_BUCKET_FANOUT
            }
            AnchorKey::TokenPrefix3(..)
            | AnchorKey::TokenPre2Suf1(..)
            | AnchorKey::TokenShort3Pre2(..) => MAX_TOKEN_FRAME_BUCKET_FANOUT,
        }
    }
}

fn emit_anchor_keys(f: &AnalyzedFact, include_token_frames: bool, out: &mut Vec<AnchorKey>) {
    out.clear();
    if let Some(h) = f.explicit_anchor {
        out.push(AnchorKey::Explicit(h));
    }
    if let Some(h) = f.skeleton_anchor {
        out.push(AnchorKey::Skeleton(h));
    }
    if let Some(h) = f.lhs_copula_anchor {
        out.push(AnchorKey::LhsCopula(h));
    }
    if include_token_frames {
        if f.tokens.len() >= 4 {
            out.push(AnchorKey::TokenPrefix3(f.tokens[0], f.tokens[1], f.tokens[2]));
            let last = *f.tokens.last().unwrap();
            let k2 = AnchorKey::TokenPre2Suf1(f.tokens[0], f.tokens[1], last);
            out.push(k2);
        } else if f.tokens.len() == 3 {
            out.push(AnchorKey::TokenShort3Pre2(f.tokens[0], f.tokens[1]));
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn classify_unmatched_and_contradictions(
    old_changed: &[AnalyzedFact],
    new_changed: &[AnalyzedFact],
    modified_live_new: &[AnalyzedFact],
    surviving_bpack: Option<(&Bpack, Option<&Tombstone>, Option<&EpistemicSidecarMap>)>,
    added_out: &mut Vec<AddedFact>,
    retracted_out: &mut Vec<RetractedFact>,
    shifts_out: &mut Vec<ValueAndTemporalShift>,
    promotions_out: &mut Vec<TrustPromotion>,
    contradictions_out: &mut Vec<ContradictionCandidate>,
) -> HashSet<(FactId, FactId)> {
    let mut seen_muc_pairs: HashSet<(FactId, FactId)> = HashSet::new();
    let mut key_buf: Vec<AnchorKey> = Vec::with_capacity(6);

    // 1. $O(M)$ Anchor-bucketed intra-delta contradiction detection across `new_changed` and
    // `modified_live_new` (no $O(M^2)$ all-pairs scan!).
    let any_undecoded_delta = new_changed.iter().any(|f| f.text.is_none())
        || modified_live_new.iter().any(|f| f.text.is_none());
    let total_deltas = new_changed.len() + modified_live_new.len();
    if total_deltas >= 2 {
        let mut delta_buckets: HashMap<AnchorKey, Vec<usize>> =
            HashMap::with_capacity(total_deltas * 2);
        let get_delta = |idx: usize| -> &AnalyzedFact {
            if idx < new_changed.len() {
                &new_changed[idx]
            } else {
                &modified_live_new[idx - new_changed.len()]
            }
        };

        for idx in 0..total_deltas {
            emit_anchor_keys(get_delta(idx), any_undecoded_delta, &mut key_buf);
            for &k in &key_buf {
                let bucket = delta_buckets.entry(k).or_default();
                if bucket.len() < k.max_fanout() {
                    bucket.push(idx);
                } else if bucket.len() == k.max_fanout()
                    && matches!(
                        k,
                        AnchorKey::TokenPrefix3(..)
                            | AnchorKey::TokenPre2Suf1(..)
                            | AnchorKey::TokenShort3Pre2(..)
                    )
                {
                    // Sentinel marking overflowed unlabeled token-frame template bucket.
                    bucket.push(usize::MAX);
                }
            }
        }

        for (k, indices) in &delta_buckets {
            if indices.len() < 2 || indices.last() == Some(&usize::MAX) {
                continue;
            }
            let cap = indices.len().min(k.max_fanout());
            for a_pos in 0..cap {
                let fa = get_delta(indices[a_pos]);
                for &b_idx in &indices[(a_pos + 1)..cap] {
                    let fb = get_delta(b_idx);
                    if let Some(muc) = detect_pair_contradiction(fa, fb) {
                        push_unique_contradiction(contradictions_out, &mut seen_muc_pairs, muc);
                    }
                }
            }
        }
    }

    // 2. $O(M_{\text{old}} + M_{\text{new}})$ Anchor-bucketed greedy highest-tier 1-to-1 pairing
    // between `old_changed` and `new_changed` for `ValueAndTemporalShifts`.
    if !old_changed.is_empty() && !new_changed.is_empty() {
        let mut new_shift_buckets: HashMap<AnchorKey, Vec<usize>> =
            HashMap::with_capacity(new_changed.len() * 3);
        for (ni, n) in new_changed.iter().enumerate() {
            emit_anchor_keys(n, true, &mut key_buf);
            for &k in &key_buf {
                let bucket = new_shift_buckets.entry(k).or_default();
                if bucket.len() < k.max_fanout() {
                    bucket.push(ni);
                } else if bucket.len() == k.max_fanout()
                    && matches!(
                        k,
                        AnchorKey::TokenPrefix3(..)
                            | AnchorKey::TokenPre2Suf1(..)
                            | AnchorKey::TokenShort3Pre2(..)
                    )
                {
                    bucket.push(usize::MAX);
                }
            }
        }

        let mut candidate_pairs: Vec<(u8, usize, usize, u64)> = Vec::new();
        let mut visited_ni: HashSet<usize> = HashSet::new();
        for (oi, o) in old_changed.iter().enumerate() {
            visited_ni.clear();
            emit_anchor_keys(o, true, &mut key_buf);
            for &k in &key_buf {
                let Some(bucket) = new_shift_buckets.get(&k) else {
                    continue;
                };
                if bucket.last() == Some(&usize::MAX) {
                    continue;
                }
                for &ni in bucket {
                    if !visited_ni.insert(ni) {
                        continue;
                    }
                    if let Some((tier, anchor)) = match_shift_anchor(o, &new_changed[ni]) {
                        candidate_pairs.push((tier, oi, ni, anchor));
                    }
                }
            }
        }

        // Highest tier first, deterministic tie-break by (old_fact_id, new_fact_id).
        candidate_pairs.sort_by(|a, b| {
            b.0.cmp(&a.0)
                .then_with(|| old_changed[a.1].fact_id.cmp(&old_changed[b.1].fact_id))
                .then_with(|| new_changed[a.2].fact_id.cmp(&new_changed[b.2].fact_id))
        });

        let mut used_old = vec![false; old_changed.len()];
        let mut used_new = vec![false; new_changed.len()];

        for (_tier, oi, ni, anchor_hash) in candidate_pairs {
            if used_old[oi] || used_new[ni] {
                continue;
            }
            used_old[oi] = true;
            used_new[ni] = true;

            let o = &old_changed[oi];
            let n = &new_changed[ni];
            let val_changed = o.validity != n.validity;
            let tok_changed = o.tokens != n.tokens;
            let shift_kind = classify_shift_kind(
                tok_changed,
                o.numeric_display.as_deref(),
                n.numeric_display.as_deref(),
                val_changed,
            );

            shifts_out.push(ValueAndTemporalShift {
                anchor_hash,
                shift_kind,
                old_fact_id: o.fact_id,
                new_fact_id: n.fact_id,
                old_dense_id: o.dense_id,
                new_dense_id: n.dense_id,
                title: n.title.clone().or_else(|| o.title.clone()),
                old_numeric_value: o.numeric_display.clone(),
                new_numeric_value: n.numeric_display.clone(),
                old_validity: o.validity,
                new_validity: n.validity,
                old_tokens: o.tokens.clone(),
                new_tokens: n.tokens.clone(),
                old_text: o.text.clone(),
                new_text: n.text.clone(),
            });

            let o_tier = o.sidecar.effective_trust_tier();
            let n_tier = n.sidecar.effective_trust_tier();
            if n_tier > o_tier {
                promotions_out.push(TrustPromotion {
                    old_fact_id: o.fact_id,
                    new_fact_id: n.fact_id,
                    old_tier: o_tier,
                    new_tier: n_tier,
                    old_domain_bloom: o.sidecar.origin_domain_bloom,
                    new_domain_bloom: n.sidecar.origin_domain_bloom,
                    decoded_text: n.text.clone(),
                });
            }
        }

        // 3. Remaining unmatched `old_changed` -> `RetractedFacts`.
        for (oi, o) in old_changed.iter().enumerate() {
            if !used_old[oi] {
                retracted_out.push(RetractedFact {
                    fact_id: o.fact_id,
                    old_dense_id: o.dense_id,
                    reason: o.retraction_reason.unwrap_or(RetractionKind::Missing),
                    valid_from_day: o.validity.0,
                    valid_to_day: o.validity.1,
                    title: o.title.clone(),
                    tokens: o.tokens.clone(),
                    decoded_text: o.text.clone(),
                });
            }
        }

        // 4. Remaining unmatched `new_changed` -> `AddedFacts`.
        for (ni, n) in new_changed.iter().enumerate() {
            if !used_new[ni] {
                added_out.push(AddedFact {
                    fact_id: n.fact_id,
                    new_dense_id: n.dense_id,
                    valid_from_day: n.validity.0,
                    valid_to_day: n.validity.1,
                    trust_tier: n.sidecar.effective_trust_tier(),
                    title: n.title.clone(),
                    tokens: n.tokens.clone(),
                    decoded_text: n.text.clone(),
                });
            }
        }
    } else {
        for o in old_changed {
            retracted_out.push(RetractedFact {
                fact_id: o.fact_id,
                old_dense_id: o.dense_id,
                reason: o.retraction_reason.unwrap_or(RetractionKind::Missing),
                valid_from_day: o.validity.0,
                valid_to_day: o.validity.1,
                title: o.title.clone(),
                tokens: o.tokens.clone(),
                decoded_text: o.text.clone(),
            });
        }
        for n in new_changed {
            added_out.push(AddedFact {
                fact_id: n.fact_id,
                new_dense_id: n.dense_id,
                valid_from_day: n.validity.0,
                valid_to_day: n.validity.1,
                trust_tier: n.sidecar.effective_trust_tier(),
                title: n.title.clone(),
                tokens: n.tokens.clone(),
                decoded_text: n.text.clone(),
            });
        }
    }

    // 5. $O(N)$ Zero-Decode Survivor Contradiction Probe against unchanged surviving facts in `new_pack`
    // for BOTH `new_changed` AND same-ID `modified_live_new` (never truncated by fixed top-8 BM25 rank!).
    if let Some((new_pack, new_tomb, new_sidecars)) = surviving_bpack {
        if !new_changed.is_empty() || !modified_live_new.is_empty() {
            probe_bpack_survivors_zero_decode(
                new_pack,
                new_tomb,
                new_sidecars,
                new_changed,
                modified_live_new,
                &mut seen_muc_pairs,
                contradictions_out,
            );
        }
    }

    seen_muc_pairs
}

/// Fast zero-allocation read of the first two `TokenId`s (`(t0, t1)`) directly from `Bpack`'s raw `TokenArena`.
#[inline]
fn peek_bpack_first_two_tokens(pack: &Bpack, meta: &FactMetaV2) -> Option<(TokenId, TokenId)> {
    if meta.block_len < 2 {
        return None;
    }
    let off = usize::try_from(meta.block_offset()).ok()?;
    let arena = pack.raw_token_arena_slice();
    if pack.is_u24_arena() {
        let start = off.checked_mul(3)?;
        let end = start.checked_add(6)?;
        if end > arena.len() {
            return None;
        }
        let t0 = u32::from_le_bytes([arena[start], arena[start + 1], arena[start + 2], 0])
            & U24_WORD_MASK;
        let t1 = u32::from_le_bytes([arena[start + 3], arena[start + 4], arena[start + 5], 0])
            & U24_WORD_MASK;
        Some((t0, t1))
    } else {
        let start = off.checked_mul(4)?;
        let end = start.checked_add(8)?;
        if end > arena.len() {
            return None;
        }
        let t0 = u32::from_le_bytes([
            arena[start],
            arena[start + 1],
            arena[start + 2],
            arena[start + 3],
        ]);
        let t1 = u32::from_le_bytes([
            arena[start + 4],
            arena[start + 5],
            arena[start + 6],
            arena[start + 7],
        ]);
        Some((t0, t1))
    }
}

/// Exact $O(N)$ anchor-indexed probe of `new_changed` + `modified_live_new` against unchanged
/// surviving live facts in `new_pack` with **0 BPE decodes**, **0 `Vec` allocations** on
/// non-matching survivors, and **0 fixed-top-K BM25 truncation**.
fn probe_bpack_survivors_zero_decode(
    new_pack: &Bpack,
    new_tomb: Option<&Tombstone>,
    new_sidecars: Option<&EpistemicSidecarMap>,
    new_changed: &[AnalyzedFact],
    modified_live_new: &[AnalyzedFact],
    seen_muc_pairs: &mut HashSet<(FactId, FactId)>,
    contradictions_out: &mut Vec<ContradictionCandidate>,
) {
    let total_probes = new_changed.len() + modified_live_new.len();
    let mut delta_ids: HashSet<FactId> = HashSet::with_capacity(total_probes);
    let mut wanted_explicit: HashMap<u64, Vec<usize>> = HashMap::new();
    let mut wanted_pre2: HashMap<(TokenId, TokenId), Vec<usize>> = HashMap::new();

    let get_probe = |idx: usize| -> &AnalyzedFact {
        if idx < new_changed.len() {
            &new_changed[idx]
        } else {
            &modified_live_new[idx - new_changed.len()]
        }
    };

    for idx in 0..total_probes {
        let p = get_probe(idx);
        delta_ids.insert(p.fact_id);
        if !p.sidecar.single_valued {
            continue;
        }
        if let Some(ea) = p.explicit_anchor {
            let b = wanted_explicit.entry(ea).or_default();
            if b.len() < MAX_SEMANTIC_BUCKET_FANOUT {
                b.push(idx);
            }
        }
        if p.tokens.len() >= 3 {
            let b = wanted_pre2
                .entry((p.tokens[0], p.tokens[1]))
                .or_default();
            if b.len() < MAX_TOKEN_FRAME_BUCKET_FANOUT {
                b.push(idx);
            } else if b.len() == MAX_TOKEN_FRAME_BUCKET_FANOUT {
                b.push(usize::MAX);
            }
        }
    }

    if wanted_explicit.is_empty() && wanted_pre2.is_empty() {
        return;
    }

    let mut matched_probe_indices: Vec<usize> = Vec::new();
    for d in 0..new_pack.num_facts() {
        let Some(pmeta) = new_pack.fact_meta_v2(d) else {
            continue;
        };
        if !is_bpack_fact_live(&pmeta, new_tomb, d) || delta_ids.contains(&pmeta.fact_id_hash) {
            continue;
        }

        let peer_sc = new_sidecars
            .and_then(|m| m.get(&pmeta.fact_id_hash).copied())
            .unwrap_or_default();
        if !peer_sc.single_valued {
            continue;
        }

        matched_probe_indices.clear();
        if let Some(ea) = peer_sc.explicit_anchor_hash() {
            if let Some(list) = wanted_explicit.get(&ea) {
                matched_probe_indices.extend_from_slice(list);
            }
        }
        if pmeta.block_len >= 3 {
            if let Some(pre2) = peek_bpack_first_two_tokens(new_pack, &pmeta) {
                if let Some(list) = wanted_pre2.get(&pre2) {
                    if list.last() != Some(&usize::MAX) {
                        matched_probe_indices.extend_from_slice(list);
                    }
                }
            }
        }

        if matched_probe_indices.is_empty() {
            continue;
        }
        matched_probe_indices.sort_unstable();
        matched_probe_indices.dedup();

        let peer_validity = decode_meta_validity(&pmeta);
        if !matched_probe_indices
            .iter()
            .any(|&idx| intervals_overlap(peer_validity, get_probe(idx).validity))
        {
            continue;
        }

        // Materialize tokens ONLY for matching candidate survivors; `text = None` guarantees 0 BPE decodes!
        let peer = AnalyzedFact::build(
            pmeta.fact_id_hash,
            d,
            peer_validity,
            new_pack.fact_title(d).map(str::to_string),
            new_pack.fact_tokens(d),
            None,
            peer_sc,
            None,
        );
        for &idx in &matched_probe_indices {
            if let Some(muc) = detect_pair_contradiction(&peer, get_probe(idx)) {
                push_unique_contradiction(contradictions_out, seen_muc_pairs, muc);
            }
        }
    }
}

/// $O(N)$ anchor-indexed probe of `new_changed` + `modified_live_new` against unchanged surviving
/// typed records (with 0 BPE decodes and 0 `AnalyzedFact` builds on non-matching records).
fn probe_typed_survivors_linear(
    new_changed: &[AnalyzedFact],
    modified_live_new: &[AnalyzedFact],
    surviving_raw: &[(&TypedEpistemicRecord, FactEpistemicSidecar)],
    seen_muc_pairs: &mut HashSet<(FactId, FactId)>,
    contradictions_out: &mut Vec<ContradictionCandidate>,
) {
    let total_probes = new_changed.len() + modified_live_new.len();
    let get_probe = |idx: usize| -> &AnalyzedFact {
        if idx < new_changed.len() {
            &new_changed[idx]
        } else {
            &modified_live_new[idx - new_changed.len()]
        }
    };

    let mut probe_buckets: HashMap<AnchorKey, Vec<usize>> =
        HashMap::with_capacity(total_probes * 3);
    let mut probe_pre2: HashMap<(TokenId, TokenId), Vec<usize>> = HashMap::new();
    let mut key_buf: Vec<AnchorKey> = Vec::with_capacity(6);

    for idx in 0..total_probes {
        let p = get_probe(idx);
        if !p.sidecar.single_valued {
            continue;
        }
        emit_anchor_keys(p, true, &mut key_buf);
        for &k in &key_buf {
            let b = probe_buckets.entry(k).or_default();
            if b.len() < k.max_fanout() {
                b.push(idx);
            } else if b.len() == k.max_fanout()
                && matches!(
                    k,
                    AnchorKey::TokenPrefix3(..)
                        | AnchorKey::TokenPre2Suf1(..)
                        | AnchorKey::TokenShort3Pre2(..)
                )
            {
                b.push(usize::MAX);
            }
        }
        if p.tokens.len() >= 3 {
            let b = probe_pre2.entry((p.tokens[0], p.tokens[1])).or_default();
            if b.len() < MAX_TOKEN_FRAME_BUCKET_FANOUT {
                b.push(idx);
            } else if b.len() == MAX_TOKEN_FRAME_BUCKET_FANOUT {
                b.push(usize::MAX);
            }
        }
    }

    if probe_buckets.is_empty() && probe_pre2.is_empty() {
        return;
    }

    let mut matched: Vec<usize> = Vec::new();
    for &(rec, sc) in surviving_raw {
        if !sc.single_valued {
            continue;
        }
        matched.clear();
        if let Some(ea) = sc.explicit_anchor_hash() {
            if let Some(list) = probe_buckets.get(&AnchorKey::Explicit(ea)) {
                matched.extend_from_slice(list);
            }
        }
        if rec.tokens.len() >= 3 {
            if let Some(list) = probe_pre2.get(&(rec.tokens[0], rec.tokens[1])) {
                if list.last() != Some(&usize::MAX) {
                    matched.extend_from_slice(list);
                }
            }
        }
        // Only if the surviving record already carried pre-populated `.text` (0 BPE decodes!),
        // check decoded semantic skeleton/copula anchors too.
        let mut built_peer: Option<AnalyzedFact> = None;
        if rec.text.is_some() {
            let peer = AnalyzedFact::build(
                rec.fact_id,
                rec.dense_id,
                (rec.valid_from_day, rec.valid_to_day),
                rec.title.clone(),
                rec.tokens.clone(),
                rec.text.clone(),
                sc,
                None,
            );
            emit_anchor_keys(&peer, false, &mut key_buf);
            for &k in &key_buf {
                if let Some(list) = probe_buckets.get(&k) {
                    if list.last() != Some(&usize::MAX) {
                        matched.extend_from_slice(list);
                    }
                }
            }
            built_peer = Some(peer);
        }

        if matched.is_empty() {
            continue;
        }
        matched.sort_unstable();
        matched.dedup();

        let surv_val = (rec.valid_from_day, rec.valid_to_day);
        if !matched
            .iter()
            .any(|&idx| intervals_overlap(surv_val, get_probe(idx).validity))
        {
            continue;
        }

        let peer = built_peer.unwrap_or_else(|| {
            AnalyzedFact::build(
                rec.fact_id,
                rec.dense_id,
                surv_val,
                rec.title.clone(),
                rec.tokens.clone(),
                None,
                sc,
                None,
            )
        });
        for &idx in &matched {
            if let Some(muc) = detect_pair_contradiction(&peer, get_probe(idx)) {
                push_unique_contradiction(contradictions_out, seen_muc_pairs, muc);
            }
        }
    }
}

fn push_unique_contradiction(
    list: &mut Vec<ContradictionCandidate>,
    seen: &mut HashSet<(FactId, FactId)>,
    cand: ContradictionCandidate,
) {
    if seen.insert((cand.left_fact_id, cand.right_fact_id)) {
        list.push(cand);
    }
}

fn classify_shift_kind(
    tok_changed: bool,
    old_num: Option<&str>,
    new_num: Option<&str>,
    val_changed: bool,
) -> ShiftKind {
    let num_changed = match (old_num, new_num) {
        (Some(a), Some(b)) => a != b,
        (Some(_), None) | (None, Some(_)) => true,
        (None, None) => false,
    };
    match (num_changed, val_changed, tok_changed) {
        (true, true, _) => ShiftKind::NumericAndTemporal,
        (true, false, _) => ShiftKind::NumericValue,
        (false, true, false) => ShiftKind::TemporalValidity,
        (false, true, true) => ShiftKind::TokenAndTemporal,
        (false, false, _) => ShiftKind::TokenSequence,
    }
}

fn sort_report_deterministically(r: &mut EpistemicDiffReport) {
    r.added_facts.sort_by_key(|a| a.fact_id);
    r.retracted_facts.sort_by_key(|x| x.fact_id);
    r.value_and_temporal_shifts
        .sort_by_key(|s| (s.old_fact_id, s.new_fact_id));
    r.trust_promotions
        .sort_by_key(|p| (p.old_fact_id, p.new_fact_id));
    r.contradiction_candidates
        .sort_by_key(|c| (c.left_fact_id, c.right_fact_id));
}

#[inline]
pub(crate) fn is_bpack_fact_live(
    meta: &FactMetaV2,
    tomb: Option<&Tombstone>,
    dense_id: u32,
) -> bool {
    !meta.is_superseded() && !tomb.is_some_and(|t| t.is_dead(dense_id))
}

#[inline]
pub(crate) fn decode_meta_validity(meta: &FactMetaV2) -> (Option<Day>, Option<Day>) {
    let from = if meta.valid_from == BPACK_DAY_NONE {
        None
    } else {
        Some(meta.valid_from as Day)
    };
    let to = if meta.valid_to == BPACK_DAY_NONE {
        None
    } else {
        Some(meta.valid_to as Day)
    };
    (from, to)
}

/// Zero-allocation raw `TokenArena` comparison across two `.bpack` shards (`u24` or `u32`).
#[inline]
pub(crate) fn raw_bpack_tokens_equal(
    a_pack: &Bpack,
    a_dense: u32,
    a_meta: &FactMetaV2,
    b_pack: &Bpack,
    b_dense: u32,
    b_meta: &FactMetaV2,
) -> bool {
    if a_meta.block_len != b_meta.block_len {
        return false;
    }
    let count = a_meta.block_len as usize;
    if count == 0 {
        return true;
    }
    if a_pack.is_u24_arena() == b_pack.is_u24_arena() {
        let stride = if a_pack.is_u24_arena() { 3usize } else { 4usize };
        let a_arena = a_pack.raw_token_arena_slice();
        let b_arena = b_pack.raw_token_arena_slice();
        if let (Some(a_off), Some(b_off), Some(byte_len)) = (
            usize::try_from(a_meta.block_offset())
                .ok()
                .and_then(|o| o.checked_mul(stride)),
            usize::try_from(b_meta.block_offset())
                .ok()
                .and_then(|o| o.checked_mul(stride)),
            count.checked_mul(stride),
        ) {
            if let (Some(a_slice), Some(b_slice)) = (
                a_arena.get(a_off..a_off + byte_len),
                b_arena.get(b_off..b_off + byte_len),
            ) {
                return a_slice == b_slice;
            }
        }
    }
    a_pack.fact_tokens(a_dense) == b_pack.fact_tokens(b_dense)
}

fn is_sorted_by_fact_id(slice: &[&TypedEpistemicRecord]) -> bool {
    slice.windows(2).all(|w| w[0].fact_id <= w[1].fact_id)
}

fn resolve_record_text<T: Tokenizer>(
    rec: &TypedEpistemicRecord,
    tokenizer: Option<&T>,
    stats: &mut DiffExecutionStats,
) -> Option<String> {
    if let Some(ref s) = rec.text {
        Some(s.clone())
    } else {
        tokenizer.map(|tok| {
            stats.bpe_decodes_performed += 1;
            tok.decode(&rec.tokens)
        })
    }
}

fn analyze_typed_record<T: Tokenizer>(
    rec: &TypedEpistemicRecord,
    sidecars: Option<&EpistemicSidecarMap>,
    tokenizer: Option<&T>,
    stats: &mut DiffExecutionStats,
    retraction_reason: Option<RetractionKind>,
) -> AnalyzedFact {
    let sc = sidecars
        .and_then(|m| m.get(&rec.fact_id).copied())
        .unwrap_or(rec.sidecar);
    let txt = resolve_record_text(rec, tokenizer, stats);
    AnalyzedFact::build(
        rec.fact_id,
        rec.dense_id,
        (rec.valid_from_day, rec.valid_to_day),
        rec.title.clone(),
        rec.tokens.clone(),
        txt,
        sc,
        retraction_reason,
    )
}

#[inline]
pub(crate) fn combine_u64_pair(tag: u64, a: u64, b: u64) -> u64 {
    let mut buf = [0u8; 24];
    buf[0..8].copy_from_slice(&tag.to_le_bytes());
    buf[8..16].copy_from_slice(&a.to_le_bytes());
    buf[16..24].copy_from_slice(&b.to_le_bytes());
    fnv1a(&buf)
}

fn format_validity(v: (Option<Day>, Option<Day>)) -> String {
    let f = v
        .0
        .map(|d| d.to_string())
        .unwrap_or_else(|| "-inf".to_string());
    let t = v
        .1
        .map(|d| d.to_string())
        .unwrap_or_else(|| "+inf".to_string());
    format!("{f}..{t}")
}

pub(crate) fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn opt_str_json(s: Option<&str>) -> String {
    match s {
        Some(v) => format!("\"{}\"", json_escape(v)),
        None => "null".to_string(),
    }
}

fn opt_day_json(d: Option<Day>) -> String {
    match d {
        Some(v) => v.to_string(),
        None => "null".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bpack::{compile_to_bytes, BuildOptions};
    use crate::index::Index;
    use crate::ingest::{ingest_raw_facts, RawFact};
    use crate::store::Store;
    use crate::tokenizer::O200kTokenizer;

    fn build_test_bpack(tok: &O200kTokenizer, statements: &[(&str, Option<&str>)]) -> Bpack {
        let mut store = Store::new();
        let mut index = Index::new();
        let raws: Vec<RawFact> = statements
            .iter()
            .map(|(s, title)| RawFact {
                statement: (*s).to_string(),
                source_span: (0, s.len()),
                aliases: Vec::new(),
                title: title.map(str::to_string),
            })
            .collect();
        ingest_raw_facts(&mut store, &mut index, tok, &raws, "spec", 20000);
        let bytes = compile_to_bytes(&store, &index, tok, &BuildOptions::default());
        Bpack::from_bytes(bytes).unwrap()
    }

    #[test]
    fn numeric_mention_extraction_parses_mpa_and_skips_identifiers() {
        let mentions =
            extract_numeric_mentions("Valve-A1 maximum operating pressure is 14.82 MPa.");
        assert_eq!(mentions.len(), 1);
        assert_eq!(mentions[0].raw, "14.82 MPa");
        assert!((mentions[0].value - 14.82).abs() < 1e-9);
        assert_eq!(mentions[0].unit, "MPa");
    }

    #[test]
    fn numeric_extraction_handles_comma_groups_japanese_negatives_exponents_and_hyphen_ids() {
        // 3-digit comma groups vs non-3-digit comma lists
        let grouped = extract_numeric_mentions("Capacity is 12,345 kg.");
        assert_eq!(grouped.len(), 1);
        assert_eq!(grouped[0].raw, "12,345 kg");
        assert!((grouped[0].value - 12_345.0).abs() < 1e-9);
        assert_eq!(grouped[0].unit, "kg");

        let list = extract_numeric_mentions("Active channels are 1, 2.");
        assert_eq!(list.len(), 2);
        assert_eq!(list[0].value, 1.0);
        assert_eq!(list[1].value, 2.0);

        // Japanese particle + negative signed quantity + hyphenated ID exclusion
        let ja = extract_numeric_mentions("ゲートウェイ pay-gw-02 の冷却水の温度は-12 °Cです。");
        assert_eq!(ja.len(), 1);
        assert_eq!(ja[0].raw, "-12 °C");
        assert_eq!(ja[0].value, -12.0);
        assert_eq!(ja[0].unit, "°C");

        // Scientific / exponential notation
        let sci = extract_numeric_mentions("Leakage threshold is 1e-3 A under 2.5E+6 Pa.");
        assert_eq!(sci.len(), 2);
        assert_eq!(sci[0].raw, "1e-3 A");
        assert!(numeric_values_approx_eq(sci[0].value, 1e-3));
        assert_eq!(sci[0].unit, "A");
        assert_eq!(sci[1].raw, "2.5E+6 Pa");
        assert!(numeric_values_approx_eq(sci[1].value, 2.5e6));
        assert_eq!(sci[1].unit, "Pa");
    }

    #[test]
    fn unit_diff_bpacks_detects_numeric_shift_and_formats_markdown_and_json() {
        let tok = O200kTokenizer::new();
        let old_pack = build_test_bpack(
            &tok,
            &[
                ("Valve-A maximum operating pressure is 14.82 MPa.", None),
                ("Coolant loop beta remains active.", None),
            ],
        );
        let new_pack = build_test_bpack(
            &tok,
            &[
                ("Valve-A maximum operating pressure is 12.0 MPa.", None),
                ("Coolant loop beta remains active.", None),
            ],
        );

        let report = diff_bpacks_with_tokenizer(&old_pack, None, &new_pack, None, &tok);
        assert_eq!(report.stats.unchanged_live_facts, 1);
        assert_eq!(report.stats.bpe_decodes_performed, 2);
        assert_eq!(report.value_and_temporal_shifts.len(), 1);
        assert_eq!(
            report.value_and_temporal_shifts[0].delta_summary(),
            "14.82 MPa -> 12.0 MPa"
        );
        assert!(report.to_markdown().contains("14.82 MPa -> 12.0 MPa"));
        assert!(report.to_json().contains("14.82 MPa -> 12.0 MPa"));
    }
}
