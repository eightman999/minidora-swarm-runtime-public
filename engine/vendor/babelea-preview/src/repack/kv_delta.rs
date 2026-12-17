//! Phase 6B Sub-Issue #24: KV-Monotonic Prefix Pinning & Tail Δ-Frame.
//!
//! Eliminates multi-turn prefix KV-cache invalidations by sealing the Turn-1
//! packed frame inside [`KvMonotonicSessionLedger::pinned_prefix_bytes`] (`100%`
//! byte-identical across all turns $t \ge 2$) while maintaining:
//! - `pinned_fact_ids`: ordered ledger of all facts injected in $S_{1..t-1}$,
//! - `pinned_bloom40_union`: cumulative 40-bit Content Bloom union across actually
//!   emitted representations in prior turns,
//! - `fact_version_serials`: per-fact monotonic version serials + slot transition map,
//! - `fact_emitted_tiers`: per-fact [`EmittedTier`] (`Skeleton` vs `FullVerbatim`) so
//!   truncated 12-char skeletons can be promoted to full verbatim on follow-up queries.
//!
//! On Turn $t \ge 2$, [`KvMonotonicSessionLedger::advance_turn`] verifies every
//! prospective frame string against the active [`Tokenizer`] (default [`crate::tokenizer::O200kTokenizer`])
//! before committing items to the ledger, guaranteeing strict `<= turn1_prefix_budget`
//! and `<= delta_budget` compliance with zero Bloom-collision false drops.

use std::collections::{HashMap, HashSet};

use crate::fact::{fnv1a, FactId};
use crate::repack::modal_packer::{
    classify_query_modality, compute_content_bloom40_mask, default_o200k_tokenizer,
    pack_modal_submodular_with_tokenizer, ModalCandidate, ModalPackerConfig,
    TypedVerbatimSkeleton, BLOOM40_MASK,
};
use crate::tokenizer::Tokenizer;

/// Minimum nominal token overhead baseline for a `[PATCH #s{old}->#s{new}] ` header
/// (actual cost is always measured via [`Tokenizer::encode_text`] before admission).
pub const PATCH_HEADER_TOKENS: usize = 6;

/// Representation fidelity at which a `(FactId, version_serial)` has been emitted
/// into the session KV context.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EmittedTier {
    /// Compact `@s{id}[L{tier},{ym}]: {Subj12}->{Val12}` summary (omits `attribute_key`
    /// and truncates `subject`/`value` beyond 12 characters). Eligible for promotion to
    /// [`EmittedTier::FullVerbatim`] on a subsequent query targeting this fact.
    Skeleton,
    /// Complete verbatim span text (`verbatim_span`). Never redundantly re-emitted for
    /// the same `(fact_id, version_serial)`.
    FullVerbatim,
}

/// Candidate fact evaluated by [`KvMonotonicSessionLedger`] on Turn 1 or Turn $t \ge 2$.
#[derive(Clone, Debug)]
pub struct KvDeltaCandidate {
    pub fact_id: FactId,
    /// Monotonic version serial for this fact / state revision (default `1`).
    pub version_serial: u64,
    pub relevance: f64,
    pub bloom40: u64,
    pub verbatim_tokens: usize,
    pub skeleton_tokens: Option<usize>,
    pub tier: u8,
    pub source_id: u32,
    pub subject: String,
    pub attribute_key: String,
    pub value: String,
    pub verbatim_span: String,
    pub year_month: String,
    pub valid_from_year: Option<i32>,
    pub valid_to_year: Option<i32>,
    pub is_superseded: bool,
    /// Optional predecessor `fact_id` superseded by this revision (`[PATCH #s{old}->#s{new}]`).
    pub supersedes_fact_id: Option<FactId>,
}

impl KvDeltaCandidate {
    pub fn from_modal(c: &ModalCandidate, version_serial: u64) -> Self {
        Self {
            fact_id: c.fact_id,
            version_serial,
            relevance: c.relevance,
            bloom40: c.bloom40 & BLOOM40_MASK,
            verbatim_tokens: c.verbatim_tokens,
            skeleton_tokens: c.skeleton_tokens,
            tier: c.tier,
            source_id: c.source_id,
            subject: c.subject.clone(),
            attribute_key: c.attribute_key.clone(),
            value: c.value.clone(),
            verbatim_span: c.verbatim_span.clone(),
            year_month: c.year_month.clone(),
            valid_from_year: c.valid_from_year,
            valid_to_year: c.valid_to_year,
            is_superseded: c.is_superseded,
            supersedes_fact_id: c.supersedes_fact_id,
        }
    }

    pub fn to_modal(&self) -> ModalCandidate {
        ModalCandidate {
            fact_id: self.fact_id,
            relevance: self.relevance,
            bloom40: self.bloom40 & BLOOM40_MASK,
            verbatim_tokens: self.verbatim_tokens,
            skeleton_tokens: self.skeleton_tokens,
            tier: self.tier,
            source_id: self.source_id,
            subject: self.subject.clone(),
            attribute_key: self.attribute_key.clone(),
            value: self.value.clone(),
            verbatim_span: self.verbatim_span.clone(),
            year_month: self.year_month.clone(),
            valid_from_year: self.valid_from_year,
            valid_to_year: self.valid_to_year,
            is_superseded: self.is_superseded,
            supersedes_fact_id: self.supersedes_fact_id,
        }
    }
}

/// Configuration for Turn-1 prefix pinning and Turn-2+ tail Δ-Frame budgets.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct KvDeltaConfig {
    /// Turn-1 frozen prefix budget ($B_1 \in [100, 500]$, default `250`).
    pub turn1_prefix_budget: usize,
    /// Turn-$t \ge 2$ tail Δ-Frame token budget ($\Delta B \in [30, 80]$, default `64`).
    pub delta_budget: usize,
    /// Minimum conditional marginal gain $\Delta F(s \mid S_{1..t-1})$ required to admit a
    /// non-patch span on Turn $t \ge 2$. Queries already covered by `FullVerbatim` facts
    /// fall below this threshold and emit a `0`-token empty delta.
    pub min_conditional_gain: f64,
    /// Weight per uncovered query 40-bit Bloom feature bit in $\Delta F(s \mid S_{1..t-1})$.
    pub weight_new_query_bits: f64,
    /// Weight per uncovered global 40-bit Bloom feature bit in $\Delta F(s \mid S_{1..t-1})$.
    pub weight_new_global_bits: f64,
    /// Weight on base relevance for unemitted or skeleton-upgradable facts.
    pub weight_novel_relevance: f64,
}

impl Default for KvDeltaConfig {
    fn default() -> Self {
        Self {
            turn1_prefix_budget: 250,
            delta_budget: 64,
            min_conditional_gain: 1.50,
            weight_new_query_bits: 0.95,
            weight_new_global_bits: 0.25,
            weight_novel_relevance: 0.35,
        }
    }
}

/// Append-only state-transition patch overriding a previously pinned fact without mutating
/// the frozen prefix bytes (`[PATCH #s12->#s42] ...`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateTransitionPatch {
    pub old_fact_id: FactId,
    pub new_fact_id: FactId,
    pub new_version_serial: u64,
    pub rendered: String,
    pub token_cost: usize,
}

impl StateTransitionPatch {
    /// Returns the canonical patch marker `[PATCH #s{old}->#s{new}]`.
    pub fn header_tag(&self) -> String {
        format!("[PATCH #s{}->#s{}]", self.old_fact_id, self.new_fact_id)
    }
}

/// Per-turn output emitted by [`KvMonotonicSessionLedger::advance_turn`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KvTurnFrame {
    /// 1-indexed turn number (`1` = frozen prefix establishment; `>= 2` = tail Δ-Frame).
    pub turn: u32,
    /// `true` iff `pinned_prefix_bytes` remained 100% byte-identical to Turn 1 (`0` invalidations).
    pub prefix_byte_identical: bool,
    /// Token count of the Turn-1 frozen prefix (`<= turn1_prefix_budget`).
    pub prefix_tokens: usize,
    /// Appended tail Δ-Frame token count (`0` on Turn 1 or when already covered; `<= delta_budget` on Turn 2+).
    pub delta_tokens: usize,
    /// Fact IDs newly injected or upgraded to full verbatim in this turn.
    pub newly_emitted_fact_ids: Vec<FactId>,
    /// State-transition patches emitted in this turn's tail Δ-Frame.
    pub patches: Vec<StateTransitionPatch>,
    /// Serialized tail Δ-Frame text (`""` on Turn 1 or on a `0`-token covered turn).
    pub tail_delta_payload: String,
}

/// Session-scoped KV-Monotonic Ledger (`Frozen Prefix Pinning + Tail Δ-Frame`).
#[derive(Clone, Debug, Default)]
pub struct KvMonotonicSessionLedger {
    /// Immutable UTF-8 byte sequence of the Turn-1 prefix frame (`0` mutations on Turn 2+).
    pub pinned_prefix_bytes: Vec<u8>,
    /// Ordered list of all `FactId`s injected into the session context across turns $1 \dots t$.
    pub pinned_fact_ids: Vec<FactId>,
    /// Cumulative 40-bit Content Bloom union across actually sent representations in turns $1 \dots t$.
    pub pinned_bloom40_union: u64,
    /// Per-fact monotonic version serials recorded across turns $1 \dots t$.
    pub fact_version_serials: HashMap<FactId, u64>,
    /// Per-fact highest representation fidelity ([`EmittedTier::Skeleton`] vs [`EmittedTier::FullVerbatim`])
    /// emitted for the recorded `version_serial`.
    pub fact_emitted_tiers: HashMap<FactId, EmittedTier>,
    /// Number of facts belonging strictly to the frozen Turn-1 prefix.
    pub frozen_prefix_fact_count: usize,
    /// Token count consumed by the frozen Turn-1 prefix.
    pub pinned_prefix_tokens: usize,
    /// Current 1-indexed turn counter (`0` before Turn 1).
    pub turn_count: u32,
    /// Cumulative count of prefix KV-cache invalidations (invariant: always `0`).
    pub prefix_kv_invalidations: usize,
    pinned_prefix_digest: u64,
    /// Maps normalized `(subject, attribute_key)` slot hash -> `(active_fact_id, version_serial)`.
    slot_active_revision: HashMap<u64, (FactId, u64)>,
}

impl KvMonotonicSessionLedger {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the immutable Turn-1 prefix bytes as a `&[u8]` slice.
    #[inline]
    pub fn prefix_bytes(&self) -> &[u8] {
        &self.pinned_prefix_bytes
    }

    /// Returns the slice of `FactId`s frozen inside the Turn-1 prefix.
    #[inline]
    pub fn frozen_prefix_fact_ids(&self) -> &[FactId] {
        &self.pinned_fact_ids[..self.frozen_prefix_fact_count]
    }

    /// Verifies that `pinned_prefix_bytes` is 100% byte-identical to the digest sealed on Turn 1.
    #[inline]
    pub fn verify_prefix_integrity(&self) -> bool {
        if self.turn_count == 0 {
            self.pinned_prefix_bytes.is_empty()
        } else {
            fnv1a(&self.pinned_prefix_bytes) == self.pinned_prefix_digest
        }
    }

    /// Returns the currently recorded `(version_serial, EmittedTier)` for `fact_id`, if any.
    #[inline]
    pub fn emitted_record(&self, fact_id: FactId) -> Option<(u64, EmittedTier)> {
        let &ser = self.fact_version_serials.get(&fact_id)?;
        let tier = self
            .fact_emitted_tiers
            .get(&fact_id)
            .copied()
            .unwrap_or(EmittedTier::FullVerbatim);
        Some((ser, tier))
    }

    /// Evaluates conditional marginal gain $\Delta F(s \mid S_{1..t-1})$ using `(fact_id, version_serial, EmittedTier)`
    /// as the authoritative emission check and 40-bit Content Bloom novelty strictly as an additive ranking signal.
    ///
    /// - Facts already emitted at [`EmittedTier::FullVerbatim`] for `version_serial <= recorded_serial` return `0.0`.
    /// - Unemitted facts (and [`EmittedTier::Skeleton`] facts matching `query_mask40`) retain positive query-grounded
    ///   gain even when `new_global_bits == 0` (e.g. `"Gateway forwards requests to Router."` vs
    ///   `"Router forwards requests to Gateway."`, or 40-bit Bloom saturation in long sessions).
    pub fn conditional_marginal_gain(
        &self,
        cand: &KvDeltaCandidate,
        working_bloom40: u64,
        query_mask40: u64,
        cfg: &KvDeltaConfig,
    ) -> f64 {
        self.conditional_marginal_gain_for_query(None, cand, working_bloom40, query_mask40, cfg)
    }

    fn conditional_marginal_gain_for_query(
        &self,
        query_opt: Option<&str>,
        cand: &KvDeltaCandidate,
        working_bloom40: u64,
        query_mask40: u64,
        cfg: &KvDeltaConfig,
    ) -> f64 {
        if cand.is_superseded {
            return 0.0;
        }

        let mut is_skeleton_upgrade = false;
        if let Some((prev_serial, prev_tier)) = self.emitted_record(cand.fact_id) {
            if cand.version_serial <= prev_serial {
                match prev_tier {
                    EmittedTier::FullVerbatim => return 0.0,
                    EmittedTier::Skeleton => {
                        if !skeleton_omitted_details(cand) {
                            return 0.0;
                        }
                        is_skeleton_upgrade = true;
                    }
                }
            }
        }

        let cand_bloom = effective_full_bloom40(cand);
        let uncovered_global = (!working_bloom40) & cand_bloom;
        let new_global_bits = uncovered_global.count_ones();
        let new_query_bits = (uncovered_global & query_mask40).count_ones();

        let query_grounded = matches_current_query(query_opt, query_mask40, cand, cand_bloom);

        // A skeleton upgrade is only triggered when the follow-up query actually asks about this fact!
        if is_skeleton_upgrade && !query_grounded {
            return 0.0;
        }

        if new_global_bits > 0 && !is_skeleton_upgrade {
            return (cfg.weight_new_query_bits * (new_query_bits as f64))
                + (cfg.weight_new_global_bits * (new_global_bits as f64))
                + (cfg.weight_novel_relevance * cand.relevance.max(0.0));
        }

        // Either `new_global_bits == 0` on an UNSENT fact (unordered Bloom collision / saturated 40-bit union)
        // OR `is_skeleton_upgrade == true` on a query-targeted skeleton: admit whenever grounded in the query!
        if !query_grounded {
            return 0.0;
        }

        let matched_q_bits = if query_mask40 != 0 && query_mask40 != BLOOM40_MASK {
            (cand_bloom & query_mask40).count_ones().clamp(1, 4)
        } else {
            1
        };

        (cfg.weight_novel_relevance * cand.relevance.max(0.0))
            + (cfg.weight_new_query_bits * (new_query_bits as f64))
            + (cfg.weight_new_global_bits * (new_global_bits as f64))
            + (0.55 * cfg.weight_new_query_bits * (matched_q_bits as f64))
    }

    /// Advances the multi-turn session by one turn verified against the default [`crate::tokenizer::O200kTokenizer`]:
    /// - **Turn 1**: Packs the initial frame strictly within `cfg.turn1_prefix_budget` and seals
    ///   `pinned_prefix_bytes` permanently.
    /// - **Turn $t \ge 2$**: Preserves `pinned_prefix_bytes` untouched (`0` KV invalidations)
    ///   and packs state-transition patches (`[PATCH #s12->#s42]`), skeleton-to-verbatim promotions,
    ///   and genuinely unemitted spans strictly within `cfg.delta_budget`.
    pub fn advance_turn(
        &mut self,
        query: &str,
        candidates: &[KvDeltaCandidate],
        cfg: &KvDeltaConfig,
    ) -> KvTurnFrame {
        self.advance_turn_with_tokenizer(query, candidates, cfg, default_o200k_tokenizer())
    }

    /// Same as [`KvMonotonicSessionLedger::advance_turn`], measuring all Turn-1 prefix and
    /// Turn-2+ tail `Δ-Frame` strings directly against `tokenizer` before committing to the ledger.
    pub fn advance_turn_with_tokenizer<T: Tokenizer + ?Sized>(
        &mut self,
        query: &str,
        candidates: &[KvDeltaCandidate],
        cfg: &KvDeltaConfig,
        tokenizer: &T,
    ) -> KvTurnFrame {
        if self.turn_count == 0 {
            self.establish_turn1_prefix(query, candidates, cfg, tokenizer)
        } else {
            self.emit_tail_delta_turn(query, candidates, cfg, tokenizer)
        }
    }

    fn establish_turn1_prefix<T: Tokenizer + ?Sized>(
        &mut self,
        query: &str,
        candidates: &[KvDeltaCandidate],
        cfg: &KvDeltaConfig,
        tokenizer: &T,
    ) -> KvTurnFrame {
        let modal_cands: Vec<ModalCandidate> =
            candidates.iter().map(KvDeltaCandidate::to_modal).collect();
        let modality = classify_query_modality(query);
        let mask40 = {
            let m = compute_content_bloom40_mask(query);
            if m == 0 {
                BLOOM40_MASK
            } else {
                m
            }
        };
        let pack_cfg = ModalPackerConfig::with_budget(cfg.turn1_prefix_budget);
        let packed =
            pack_modal_submodular_with_tokenizer(modality, mask40, &modal_cands, &pack_cfg, tokenizer);
        let rendered = packed.render_frame(&modal_cands);
        let real_prefix_tokens = if rendered.is_empty() {
            0
        } else {
            tokenizer.encode_text(&rendered).len()
        };
        debug_assert!(real_prefix_tokens <= cfg.turn1_prefix_budget);

        self.pinned_prefix_bytes = rendered.into_bytes();
        self.pinned_prefix_digest = fnv1a(&self.pinned_prefix_bytes);
        self.pinned_prefix_tokens = packed.total_tokens.max(real_prefix_tokens);
        self.turn_count = 1;

        let mut emitted =
            Vec::with_capacity(packed.verbatim_fact_ids.len() + packed.skeletons.len());

        for &fid in &packed.verbatim_fact_ids {
            emitted.push(fid);
            if let Some(orig) = candidates.iter().find(|c| c.fact_id == fid) {
                let full_bloom = effective_full_bloom40(orig);
                self.record_injected_candidate(orig, EmittedTier::FullVerbatim, full_bloom);
            }
        }
        for sk in &packed.skeletons {
            if !emitted.contains(&sk.fact_id) {
                emitted.push(sk.fact_id);
                if let Some(orig) = candidates.iter().find(|c| c.fact_id == sk.fact_id) {
                    // Record ONLY the truncated skeleton's actually sent Bloom bits so omitted
                    // attributes/values remain uncovered for follow-up promotion!
                    let sk_bloom = compute_content_bloom40_mask(&sk.rendered);
                    self.record_injected_candidate(orig, EmittedTier::Skeleton, sk_bloom);
                }
            }
        }
        self.frozen_prefix_fact_count = self.pinned_fact_ids.len();

        KvTurnFrame {
            turn: 1,
            prefix_byte_identical: true,
            prefix_tokens: self.pinned_prefix_tokens,
            delta_tokens: 0,
            newly_emitted_fact_ids: emitted,
            patches: Vec::new(),
            tail_delta_payload: String::new(),
        }
    }

    fn emit_tail_delta_turn<T: Tokenizer + ?Sized>(
        &mut self,
        query: &str,
        candidates: &[KvDeltaCandidate],
        cfg: &KvDeltaConfig,
        tokenizer: &T,
    ) -> KvTurnFrame {
        let intact_before = self.verify_prefix_integrity();
        if !intact_before {
            self.prefix_kv_invalidations += 1;
        }

        self.turn_count = self.turn_count.saturating_add(1);
        let delta_budget = cfg.delta_budget;
        if delta_budget == 0 || candidates.is_empty() {
            return KvTurnFrame {
                turn: self.turn_count,
                prefix_byte_identical: intact_before && self.verify_prefix_integrity(),
                prefix_tokens: self.pinned_prefix_tokens,
                delta_tokens: 0,
                newly_emitted_fact_ids: Vec::new(),
                patches: Vec::new(),
                tail_delta_payload: String::new(),
            };
        }

        let raw_query_mask40 = compute_content_bloom40_mask(query);
        let query_mask40 = if raw_query_mask40 == 0 {
            BLOOM40_MASK
        } else {
            raw_query_mask40
        };

        let mut working_bloom40 = self.pinned_bloom40_union;
        let mut used_declared_tokens = 0usize;
        let mut verified_payload = String::new();
        let mut verified_tokens = 0usize;
        let mut emitted_ids: Vec<FactId> = Vec::new();
        let mut patches: Vec<StateTransitionPatch> = Vec::new();
        let mut handled = vec![false; candidates.len()];

        // ====================================================================
        // Phase A: State-Transition Patches (`[PATCH #s12->#s42]`)
        // Deduplicate per superseded `old_id` / slot keeping the newest serial,
        // and tokenize the joined payload BEFORE committing to the ledger!
        // ====================================================================
        let mut raw_patches: Vec<(usize, FactId)> = Vec::new();
        for (idx, c) in candidates.iter().enumerate() {
            if c.is_superseded {
                handled[idx] = true;
                continue;
            }
            if let Some((recorded_ser, recorded_tier)) = self.emitted_record(c.fact_id) {
                if c.version_serial <= recorded_ser && recorded_tier == EmittedTier::FullVerbatim {
                    handled[idx] = true;
                    continue;
                }
                if c.version_serial <= recorded_ser {
                    // Same serial at `EmittedTier::Skeleton` is handled in Phase B promotion, not Phase A patch.
                    continue;
                }
            }
            if let Some(old_id) = self.detect_superseded_pinned_fact(c) {
                raw_patches.push((idx, old_id));
            }
        }

        // Order by descending `version_serial`, then descending `relevance`, tie-breaking by `fact_id`.
        raw_patches.sort_unstable_by(|&(ia, _), &(ib, _)| {
            candidates[ib]
                .version_serial
                .cmp(&candidates[ia].version_serial)
                .then_with(|| candidates[ib].relevance.total_cmp(&candidates[ia].relevance))
                .then_with(|| candidates[ia].fact_id.cmp(&candidates[ib].fact_id))
        });

        let mut patched_old_ids: HashSet<FactId> = HashSet::new();
        let mut patched_slots: HashSet<u64> = HashSet::new();

        for (idx, old_id) in raw_patches {
            let c = &candidates[idx];
            if !patched_old_ids.insert(old_id) {
                handled[idx] = true;
                continue;
            }
            if !c.subject.is_empty() && !c.attribute_key.is_empty() {
                let sl = slot_key_hash(&c.subject, &c.attribute_key);
                if !patched_slots.insert(sl) {
                    handled[idx] = true;
                    continue;
                }
            }

            let modal_view = c.to_modal();
            let sk = TypedVerbatimSkeleton::from_candidate_with_tokenizer(&modal_view, tokenizer);

            let full_line = format!("[PATCH #s{}->#s{}] {}", old_id, c.fact_id, c.verbatim_span);
            let full_header = format!("[PATCH #s{}->#s{}] ", old_id, c.fact_id);
            let full_header_toks = tokenizer.encode_text(&full_header).len().max(PATCH_HEADER_TOKENS);
            let span_real_toks = if c.verbatim_span.is_empty() {
                0
            } else {
                tokenizer.encode_text(&c.verbatim_span).len()
            };
            let full_line_charge = full_header_toks + c.verbatim_tokens.max(span_real_toks).max(1);

            let compact_line = format!("[PATCH #s{}->#s{}] {}", old_id, c.fact_id, sk.rendered);
            let compact_line_real = tokenizer.encode_text(&compact_line).len();
            let compact_line_charge = compact_line_real.max(PATCH_HEADER_TOKENS + sk.token_cost);

            // Try full-verbatim patch first (when reasonably compact <= 42 tokens and fits delta_budget),
            // otherwise try compact-skeleton patch, verifying the joined payload against `tokenizer`!
            let mut committed: Option<(String, usize, usize, String, EmittedTier, u64)> = None;

            if full_line_charge <= 42 {
                if let Some((next_payload, next_total, line_cost)) = try_append_verified_line(
                    &verified_payload,
                    used_declared_tokens,
                    &full_line,
                    full_line_charge,
                    delta_budget,
                    tokenizer,
                ) {
                    committed = Some((
                        next_payload,
                        next_total,
                        line_cost,
                        full_line,
                        EmittedTier::FullVerbatim,
                        effective_full_bloom40(c),
                    ));
                }
            }

            if committed.is_none() {
                if let Some((next_payload, next_total, line_cost)) = try_append_verified_line(
                    &verified_payload,
                    used_declared_tokens,
                    &compact_line,
                    compact_line_charge,
                    delta_budget,
                    tokenizer,
                ) {
                    let sk_bloom = compute_content_bloom40_mask(&sk.rendered);
                    committed = Some((
                        next_payload,
                        next_total,
                        line_cost,
                        compact_line,
                        EmittedTier::Skeleton,
                        sk_bloom,
                    ));
                }
            }

            let Some((next_payload, next_total, line_cost, patch_line, tier, added_bloom)) =
                committed
            else {
                // Does NOT fit in this turn's `delta_budget`: leave uncommitted in ledger so a
                // future turn can still emit it!
                patched_old_ids.remove(&old_id);
                if !c.subject.is_empty() && !c.attribute_key.is_empty() {
                    patched_slots.remove(&slot_key_hash(&c.subject, &c.attribute_key));
                }
                continue;
            };

            verified_payload = next_payload;
            used_declared_tokens = next_total;
            verified_tokens = next_total;
            working_bloom40 |= added_bloom & BLOOM40_MASK;
            handled[idx] = true;
            emitted_ids.push(c.fact_id);
            patches.push(StateTransitionPatch {
                old_fact_id: old_id,
                new_fact_id: c.fact_id,
                new_version_serial: c.version_serial,
                rendered: patch_line,
                token_cost: line_cost,
            });
            self.record_injected_candidate(c, tier, added_bloom);
        }

        // ====================================================================
        // Phase B: Conditional Greedy over Unemitted Facts & Skeleton->Verbatim Promotions
        // ====================================================================
        loop {
            let rem = delta_budget.saturating_sub(verified_tokens);
            if rem == 0 {
                break;
            }

            let mut best_choice: Option<(usize, EmittedTier, String, String, usize, u64)> = None;
            let mut best_ratio = 0.0f64;

            for (idx, c) in candidates.iter().enumerate() {
                if handled[idx] || c.is_superseded {
                    continue;
                }

                let already_skeleton = matches!(
                    self.emitted_record(c.fact_id),
                    Some((ser, EmittedTier::Skeleton)) if c.version_serial <= ser
                );

                let gain = self.conditional_marginal_gain_for_query(
                    Some(query),
                    c,
                    working_bloom40,
                    query_mask40,
                    cfg,
                );
                if gain < cfg.min_conditional_gain {
                    continue;
                }

                // 1. Evaluate FullVerbatim admission (mandatory for Skeleton->FullVerbatim upgrades!).
                let span_real = if c.verbatim_span.is_empty() {
                    0
                } else {
                    tokenizer.encode_text(&c.verbatim_span).len()
                };
                let v_charge = c.verbatim_tokens.max(span_real).max(1);
                if v_charge <= rem {
                    if let Some((next_payload, next_total, step_cost)) = try_append_verified_line(
                        &verified_payload,
                        used_declared_tokens,
                        &c.verbatim_span,
                        v_charge,
                        delta_budget,
                        tokenizer,
                    ) {
                        let ratio = gain / (step_cost.max(1) as f64);
                        if ratio > best_ratio {
                            best_ratio = ratio;
                            best_choice = Some((
                                idx,
                                EmittedTier::FullVerbatim,
                                c.verbatim_span.clone(),
                                next_payload,
                                next_total,
                                effective_full_bloom40(c),
                            ));
                        }
                        continue;
                    }
                }

                // 2. Fallback to compact TypedVerbatimSkeleton ONLY for genuinely unemitted facts
                //    (never re-emit a duplicate skeleton for an already-emitted skeleton!).
                if !already_skeleton {
                    let sk =
                        TypedVerbatimSkeleton::from_candidate_with_tokenizer(&c.to_modal(), tokenizer);
                    if sk.token_cost <= rem {
                        let sk_gain = gain * 0.85;
                        if sk_gain >= cfg.min_conditional_gain {
                            if let Some((next_payload, next_total, step_cost)) =
                                try_append_verified_line(
                                    &verified_payload,
                                    used_declared_tokens,
                                    &sk.rendered,
                                    sk.token_cost,
                                    delta_budget,
                                    tokenizer,
                                )
                            {
                                let ratio = sk_gain / (step_cost.max(1) as f64);
                                if ratio > best_ratio {
                                    let sk_bloom = compute_content_bloom40_mask(&sk.rendered);
                                    best_ratio = ratio;
                                    best_choice = Some((
                                        idx,
                                        EmittedTier::Skeleton,
                                        sk.rendered,
                                        next_payload,
                                        next_total,
                                        sk_bloom,
                                    ));
                                }
                            }
                        }
                    }
                }
            }

            let Some((chosen_idx, tier, _line, next_payload, next_total, added_bloom)) =
                best_choice
            else {
                break;
            };

            let c = &candidates[chosen_idx];
            verified_payload = next_payload;
            used_declared_tokens = next_total;
            verified_tokens = next_total;
            working_bloom40 |= added_bloom & BLOOM40_MASK;
            handled[chosen_idx] = true;
            emitted_ids.push(c.fact_id);
            self.record_injected_candidate(c, tier, added_bloom);
        }

        self.pinned_bloom40_union = working_bloom40 & BLOOM40_MASK;
        let intact_after = self.verify_prefix_integrity();
        if !intact_after {
            self.prefix_kv_invalidations += 1;
        }

        KvTurnFrame {
            turn: self.turn_count,
            prefix_byte_identical: intact_before && intact_after,
            prefix_tokens: self.pinned_prefix_tokens,
            delta_tokens: verified_tokens,
            newly_emitted_fact_ids: emitted_ids,
            patches,
            tail_delta_payload: verified_payload,
        }
    }

    fn detect_superseded_pinned_fact(&self, cand: &KvDeltaCandidate) -> Option<FactId> {
        if let Some(old_id) = cand.supersedes_fact_id {
            if old_id != cand.fact_id && self.fact_version_serials.contains_key(&old_id) {
                return Some(old_id);
            }
        }
        if !cand.subject.is_empty() && !cand.attribute_key.is_empty() {
            let slot = slot_key_hash(&cand.subject, &cand.attribute_key);
            if let Some(&(old_id, old_serial)) = self.slot_active_revision.get(&slot) {
                if old_id != cand.fact_id && cand.version_serial > old_serial {
                    return Some(old_id);
                }
            }
        }
        None
    }

    fn record_injected_candidate(
        &mut self,
        cand: &KvDeltaCandidate,
        emitted_tier: EmittedTier,
        emitted_bloom40: u64,
    ) {
        if !self.fact_version_serials.contains_key(&cand.fact_id) {
            self.pinned_fact_ids.push(cand.fact_id);
        }

        let next_tier = match self.emitted_record(cand.fact_id) {
            Some((prev_ser, prev_tier)) if cand.version_serial == prev_ser => {
                prev_tier.max(emitted_tier)
            }
            _ => emitted_tier,
        };

        self.fact_version_serials
            .insert(cand.fact_id, cand.version_serial);
        self.fact_emitted_tiers.insert(cand.fact_id, next_tier);
        self.pinned_bloom40_union |= emitted_bloom40 & BLOOM40_MASK;

        if !cand.subject.is_empty() && !cand.attribute_key.is_empty() && !cand.is_superseded {
            let slot = slot_key_hash(&cand.subject, &cand.attribute_key);
            let should_update = self
                .slot_active_revision
                .get(&slot)
                .is_none_or(|&(_, prev_ser)| cand.version_serial >= prev_ser);
            if should_update {
                self.slot_active_revision
                    .insert(slot, (cand.fact_id, cand.version_serial));
            }
        }
    }
}

/// Appends `new_line` (with `\n` separator when `current_payload` is non-empty), tokenizes the
/// exact combined payload with `tokenizer`, and returns `Some((combined, next_total, step_cost))`
/// ONLY if BOTH `real_combined_tokens <= budget` and `next_declared_total <= budget`.
fn try_append_verified_line<T: Tokenizer + ?Sized>(
    current_payload: &str,
    current_declared_total: usize,
    new_line: &str,
    line_declared_charge: usize,
    budget: usize,
    tokenizer: &T,
) -> Option<(String, usize, usize)> {
    let combined = if current_payload.is_empty() {
        new_line.to_string()
    } else {
        let mut s = String::with_capacity(current_payload.len() + 1 + new_line.len());
        s.push_str(current_payload);
        s.push('\n');
        s.push_str(new_line);
        s
    };
    let real_combined_tokens = if combined.is_empty() {
        0
    } else {
        tokenizer.encode_text(&combined).len()
    };
    if real_combined_tokens > budget {
        return None;
    }
    let next_total = (current_declared_total + line_declared_charge).max(real_combined_tokens);
    if next_total > budget {
        return None;
    }
    let step_cost = next_total.saturating_sub(current_declared_total).max(1);
    Some((combined, next_total, step_cost))
}

fn effective_full_bloom40(cand: &KvDeltaCandidate) -> u64 {
    let explicit = cand.bloom40 & BLOOM40_MASK;
    if explicit != 0 {
        explicit
    } else {
        compute_content_bloom40_mask(&cand.verbatim_span)
    }
}

fn skeleton_omitted_details(cand: &KvDeltaCandidate) -> bool {
    !cand.verbatim_span.trim().is_empty()
        && (!cand.attribute_key.trim().is_empty()
            || cand.subject.chars().filter(|c| !c.is_whitespace()).count() > 12
            || cand.value.chars().filter(|c| !c.is_whitespace()).count() > 12
            || cand.verbatim_span.len() > cand.subject.len() + cand.value.len() + 4)
}

fn matches_current_query(
    query_opt: Option<&str>,
    query_mask40: u64,
    cand: &KvDeltaCandidate,
    cand_bloom: u64,
) -> bool {
    if let Some(q) = query_opt {
        if crate::reasoning::fact_has_content_match(q, &cand.verbatim_span) {
            return true;
        }
        let mut combined_fields = String::with_capacity(
            cand.subject.len() + cand.attribute_key.len() + cand.value.len() + 3,
        );
        combined_fields.push_str(&cand.subject);
        combined_fields.push(' ');
        combined_fields.push_str(&cand.attribute_key);
        combined_fields.push(' ');
        combined_fields.push_str(&cand.value);
        return crate::reasoning::fact_has_content_match(q, &combined_fields);
    }

    if query_mask40 != 0 && query_mask40 != BLOOM40_MASK {
        (cand_bloom & query_mask40) != 0
    } else {
        cand.relevance > 0.0
    }
}

fn slot_key_hash(subject: &str, attribute_key: &str) -> u64 {
    let mut buf = Vec::with_capacity(subject.len() + attribute_key.len() + 1);
    for b in subject.bytes() {
        buf.push(b.to_ascii_lowercase());
    }
    buf.push(b':');
    for b in attribute_key.bytes() {
        buf.push(b.to_ascii_lowercase());
    }
    fnv1a(&buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_cand(
        fact_id: FactId,
        version_serial: u64,
        slot: (&str, &str, &str),
        span: &str,
        bloom40: u64,
        tokens: usize,
        supersedes: Option<FactId>,
    ) -> KvDeltaCandidate {
        let (subject, attr, value) = slot;
        KvDeltaCandidate {
            fact_id,
            version_serial,
            relevance: 6.0,
            bloom40: bloom40 & BLOOM40_MASK,
            verbatim_tokens: tokens,
            skeleton_tokens: None,
            tier: 3,
            source_id: (fact_id as u32) % 8,
            subject: subject.to_string(),
            attribute_key: attr.to_string(),
            value: value.to_string(),
            verbatim_span: span.to_string(),
            year_month: "2026-12".to_string(),
            valid_from_year: Some(2026),
            valid_to_year: None,
            is_superseded: false,
            supersedes_fact_id: supersedes,
        }
    }

    #[test]
    fn turn1_freezes_prefix_and_turn2_emits_zero_delta_when_covered_then_patch_on_transition() {
        let mut ledger = KvMonotonicSessionLedger::new();
        let tok = default_o200k_tokenizer();
        let cfg = KvDeltaConfig {
            turn1_prefix_budget: 120,
            delta_budget: 60,
            ..KvDeltaConfig::default()
        };

        let f12 = mk_cand(
            12,
            1,
            ("Gateway", "port", "8080"),
            "Gateway listens on port 8080.",
            0b0001_1111,
            18,
            None,
        );
        let f15 = mk_cand(
            15,
            1,
            ("Gateway", "tls", "mTLS"),
            "Gateway enforces mTLS 1.3.",
            0b1110_0000,
            16,
            None,
        );

        let t1 = ledger.advance_turn(
            "What are the Gateway port and tls settings?",
            &[f12.clone(), f15.clone()],
            &cfg,
        );
        assert_eq!(t1.turn, 1);
        assert!(t1.prefix_byte_identical);
        assert_eq!(t1.delta_tokens, 0);
        let turn1_prefix_snapshot = ledger.pinned_prefix_bytes.clone();
        assert!(!turn1_prefix_snapshot.is_empty());
        assert!(
            tok.encode_text(std::str::from_utf8(&turn1_prefix_snapshot).unwrap())
                .len()
                <= cfg.turn1_prefix_budget
        );

        let t2 = ledger.advance_turn("Confirm Gateway port and mTLS.", &[f12, f15.clone()], &cfg);
        assert_eq!(t2.turn, 2);
        assert_eq!(t2.delta_tokens, 0);
        assert!(t2.tail_delta_payload.is_empty());
        assert_eq!(ledger.pinned_prefix_bytes, turn1_prefix_snapshot);

        let f42 = mk_cand(
            42,
            2,
            ("Gateway", "port", "9443"),
            "Gateway migrated to port 9443.",
            0b0001_0001_0000_0000,
            14,
            Some(12),
        );
        let f50 = mk_cand(
            50,
            1,
            ("RateLimiter", "burst", "500rps"),
            "RateLimiter allows 500rps burst.",
            0b1110_0000_0000_0000,
            16,
            None,
        );
        let t3 = ledger.advance_turn(
            "What changed on Gateway port and what is RateLimiter burst?",
            &[f15, f42, f50],
            &cfg,
        );
        assert_eq!(t3.turn, 3);
        assert!(t3.prefix_byte_identical);
        assert_eq!(ledger.pinned_prefix_bytes, turn1_prefix_snapshot);
        assert_eq!(ledger.prefix_kv_invalidations, 0);
        assert!(t3.delta_tokens > 0 && t3.delta_tokens <= 60);
        assert!(tok.encode_text(&t3.tail_delta_payload).len() <= 60);
        assert_eq!(t3.patches.len(), 1);
        assert!(t3.tail_delta_payload.contains("[PATCH #s12->#s42]"));
        assert!(t3.newly_emitted_fact_ids.contains(&42));
        assert!(t3.newly_emitted_fact_ids.contains(&50));
    }

    #[test]
    fn enforces_strict_o200k_budget_on_19_digit_id_patches_without_corrupting_ledger() {
        // Regression test for Devin #54-1: four 19-digit ID patches (~43 o200k tokens each)
        // under default `delta_budget = 64` must NEVER exceed 64 real O200k tokens, and
        // unemitted overflow patches must remain uncommitted so Turn 3 can emit the next patch!
        let mut ledger = KvMonotonicSessionLedger::new();
        let tok = default_o200k_tokenizer();
        let cfg = KvDeltaConfig {
            turn1_prefix_budget: 180,
            delta_budget: 64,
            ..KvDeltaConfig::default()
        };

        let mut turn1_cands = Vec::new();
        for k in 0..4u64 {
            let old_id = 1_000_000_000_000_000_001 + k;
            let span = format!("Shard{k} uses endpoint port {}.", 7000 + k);
            turn1_cands.push(mk_cand(
                old_id,
                1,
                (&format!("Shard{k}"), "port", &format!("{}", 7000 + k)),
                &span,
                compute_content_bloom40_mask(&span),
                tok.encode_text(&span).len(),
                None,
            ));
        }
        let t1 = ledger.advance_turn("Summarize all Shard ports.", &turn1_cands, &cfg);
        assert!(
            tok.encode_text(std::str::from_utf8(&ledger.pinned_prefix_bytes).unwrap())
                .len()
                <= 180
        );
        assert_eq!(t1.newly_emitted_fact_ids.len(), 4);

        let mut turn2_patches = Vec::new();
        for k in 0..4u64 {
            let old_id = 1_000_000_000_000_000_001 + k;
            let new_id = 2_000_000_000_000_000_001 + k;
            let span = format!(
                "Shard{k} migrated to high-throughput encrypted endpoint port {} across primary cluster.",
                8000 + k
            );
            turn2_patches.push(mk_cand(
                new_id,
                2,
                (&format!("Shard{k}"), "port", &format!("{}", 8000 + k)),
                &span,
                compute_content_bloom40_mask(&span),
                45,
                Some(old_id),
            ));
        }

        let t2 = ledger.advance_turn("What changed across Shard ports?", &turn2_patches, &cfg);
        let t2_real_toks = tok.encode_text(&t2.tail_delta_payload).len();
        assert!(
            t2_real_toks <= 64,
            "Turn 2 tail_delta_payload exceeded 64 tokens: got {t2_real_toks}:\n{}",
            t2.tail_delta_payload
        );
        assert!(t2.delta_tokens <= 64);
        assert_eq!(t2.patches.len(), 1);

        // Unfitted patches were NOT falsely committed to `fact_version_serials`, so Turn 3 emits the next one!
        let t3 = ledger.advance_turn("Continue Shard port updates.", &turn2_patches, &cfg);
        assert_eq!(t3.patches.len(), 1);
        assert_ne!(t3.patches[0].new_fact_id, t2.patches[0].new_fact_id);
        assert!(tok.encode_text(&t3.tail_delta_payload).len() <= 64);
    }

    #[test]
    fn emits_unsent_fact_even_when_unordered_bloom40_bits_match_prior_turn() {
        // Regression test for Devin #54-2:
        // Turn 1 pins `"Gateway forwards requests to Router."`
        // Turn 2 retrieves `"Router forwards requests to Gateway."` (identical unordered 40-bit Bloom!).
        let mut ledger = KvMonotonicSessionLedger::new();
        let cfg = KvDeltaConfig::default();

        let s1 = "Gateway forwards requests to Router.";
        let s2 = "Router forwards requests to Gateway.";
        let b1 = compute_content_bloom40_mask(s1);
        let b2 = compute_content_bloom40_mask(s2);
        assert_eq!(b1, b2, "unordered 40-bit Bloom masks intentionally collide");

        let f1 = mk_cand(101, 1, ("Gateway", "forwards_to", "Router"), s1, b1, 10, None);
        let f2 = mk_cand(102, 1, ("Router", "forwards_to", "Gateway"), s2, b2, 10, None);

        let t1 = ledger.advance_turn("Where does Gateway forward requests?", std::slice::from_ref(&f1), &cfg);
        assert_eq!(t1.newly_emitted_fact_ids, vec![101]);

        let t2 = ledger.advance_turn(
            "Where does Router forward requests?",
            &[f1.clone(), f2.clone()],
            &cfg,
        );
        assert_eq!(
            t2.newly_emitted_fact_ids,
            vec![102],
            "unsent fact #102 with colliding Bloom bits must NOT be dropped!"
        );
        assert!(t2.tail_delta_payload.contains(s2));

        // Turn 3: now BOTH #101 and #102 are emitted at FullVerbatim -> 0-token empty delta!
        let t3 = ledger.advance_turn("Where does Router forward requests?", &[f1, f2], &cfg);
        assert_eq!(t3.delta_tokens, 0);
        assert!(t3.tail_delta_payload.is_empty());
    }

    #[test]
    fn upgrades_turn1_truncated_skeleton_to_full_verbatim_on_followup_query() {
        // Regression test for Devin #54-3:
        // Fact #20 has value `"production-worker-east-2"` (truncated to `"production-w"` in Turn-1 skeleton
        // and omitting `attribute_key = "primary_node"`). Follow-up query must upgrade #20 to FullVerbatim!
        let mut ledger = KvMonotonicSessionLedger::new();
        let cfg = KvDeltaConfig {
            turn1_prefix_budget: 100,
            delta_budget: 64,
            ..KvDeltaConfig::default()
        };

        let anchor = mk_cand(
            1,
            1,
            ("ClusterSpec", "overview", "v3"),
            "ClusterSpec overview v3 defines primary quorum durability rules.",
            compute_content_bloom40_mask("ClusterSpec overview quorum durability"),
            78,
            None,
        );
        let mut worker = mk_cand(
            20,
            1,
            ("WorkerPool", "primary_node", "production-worker-east-2"),
            "WorkerPool primary_node is production-worker-east-2.",
            compute_content_bloom40_mask("WorkerPool primary_node production-worker-east-2"),
            90, // Too large for Turn-1 verbatim_budget=82, so packed as Skeleton on Turn 1!
            None,
        );
        worker.relevance = 5.5;

        let t1 = ledger.advance_turn(
            "Summarize ClusterSpec overview and WorkerPool.",
            &[anchor.clone(), worker.clone()],
            &cfg,
        );
        assert_eq!(ledger.emitted_record(1), Some((1, EmittedTier::FullVerbatim)));
        assert_eq!(ledger.emitted_record(20), Some((1, EmittedTier::Skeleton)));
        let prefix_str = std::str::from_utf8(&ledger.pinned_prefix_bytes).unwrap();
        assert!(prefix_str.contains("production-w"));
        assert!(!prefix_str.contains("production-worker-east-2"));
        let _ = t1;

        // Unrelated Turn-2 query about already-full ClusterSpec must still emit 0 tokens!
        worker.verbatim_tokens = 14;
        let t2 = ledger.advance_turn(
            "Confirm ClusterSpec quorum durability overview.",
            &[anchor.clone(), worker.clone()],
            &cfg,
        );
        assert_eq!(t2.delta_tokens, 0);

        // Turn-3 query asking for the full WorkerPool primary_node name upgrades #20 to FullVerbatim!
        let t3 = ledger.advance_turn(
            "What is the full primary_node name of WorkerPool?",
            &[anchor.clone(), worker.clone()],
            &cfg,
        );
        assert_eq!(t3.newly_emitted_fact_ids, vec![20]);
        assert!(t3
            .tail_delta_payload
            .contains("WorkerPool primary_node is production-worker-east-2."));
        assert_eq!(
            ledger.emitted_record(20),
            Some((1, EmittedTier::FullVerbatim))
        );

        // Turn-4 repeat query on WorkerPool now emits 0 tokens!
        let t4 = ledger.advance_turn(
            "What is the full primary_node name of WorkerPool?",
            &[anchor, worker],
            &cfg,
        );
        assert_eq!(t4.delta_tokens, 0);
    }
}
