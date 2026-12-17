//! Phase 6B Sub-Issue #21: 0-Token Certified Reflex Short-Circuit.
//!
//! Dual of Babelea's `0`-token no-match passthrough: when a single-attribute
//! factual query (`CURRENT` or exact single-year `AS_OF`) resolves to a verified
//! (`tier >= 3`), conflict-free (`disputed == false`), interrogative-, subject-,
//! and attribute-aligned top candidate exceeding the calibrated runner-up score
//! margin (`score_gap >= threshold`), `try_reflex_short_circuit` returns a
//! deterministic [`ReflexCertifiedAnswer`] in `< 200µs` without invoking an LLM
//! (`0` tokens consumed). Any ambiguity, active conflict, unsupported temporal
//! range/date qualifier, partial subject overlap, attribute mismatch, or
//! multi-attribute / multi-hop / comparative / aggregate composition falls back
//! safely to [`ReflexDecision::FallbackToFrame`].

use crate::fact::{fnv1a, Day, FactId};

/// Semantic category of an atomic fact's value slot, checked against the
/// query's interrogative frame before permitting a 0-token short-circuit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ReflexAttributeKind {
    /// Person or organization agent (`who`, `だれ`, `誰`, `谁`).
    Agent,
    /// Geographic location, region, or address (`where`, `どこ`, `哪里`).
    Location,
    /// Date, year, timestamp, or schedule point (`when`, `いつ`, `何时`).
    Temporal,
    /// Numeric quantity, port, price, or scalar metric (`how much`, `いくら`, `多少`).
    Numeric,
    /// General symbolic entity, status, version, identifier, or string value (`what`, `which`, `何`).
    EntityOrScalar,
}

/// Temporal modality permitted by the 0-token reflex gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReflexQueryWindow {
    /// Latest active non-superseded state (`CURRENT`), with zero historical/range qualifiers.
    Current { reference_day: Option<Day> },
    /// Exact single-year historical snapshot (`AS_OF`, e.g. `as of 2024`, `in 2024`, `2024年時点`).
    AsOfYear(i32),
}

/// Candidate fact evaluated by [`try_reflex_short_circuit`].
#[derive(Clone, Debug, PartialEq)]
pub struct ReflexCandidate {
    pub fact_id: FactId,
    pub score: f64,
    /// Biba trust-lattice tier (`0..=3`; verified short-circuit defaults to `tier >= 3`).
    pub tier: u8,
    /// `true` if `TAG_CONSTRAINT_ATOMS` / supersession audit detected an active conflict (`UNSAT > 0`).
    pub disputed: bool,
    /// `true` if superseded by a newer fact in `CURRENT` mode.
    pub is_superseded: bool,
    /// `true` if synthesized via multi-hop graph composition rather than a direct single-hop span.
    pub is_multi_hop: bool,
    /// Canonical subject surface (or `|`-separated canonical aliases) matched by the fact.
    pub subject: String,
    /// Canonical attribute / predicate key (e.g. `"capital"`, `"port"`, `"ceo"`, `"首都"`).
    pub attribute_key: String,
    /// Value-type category for interrogative alignment.
    pub attribute_kind: ReflexAttributeKind,
    /// Verbatim UTF-8 source span backing this fact.
    pub verbatim_span: String,
    /// Canonical normalized value extracted from the span.
    pub normalized_value: String,
    /// Optional start year (`YYYY`) for `AS_OF` validity checks.
    pub valid_from_year: Option<i32>,
    /// Optional inclusive end year (`YYYY`) for `AS_OF` validity checks (`None` = still open).
    pub valid_to_year: Option<i32>,
    /// Optional validity start day (Unix epoch days).
    pub valid_from_day: Option<Day>,
    /// Optional validity end day (Unix epoch days; `None` = open-ended).
    pub valid_to_day: Option<Day>,
    /// Source-page / provenance digest seed folded into `proof_digest`.
    pub source_hash: u64,
}

impl ReflexCandidate {
    #[inline]
    fn has_inverted_validity_bounds(&self) -> bool {
        if let (Some(from_y), Some(to_y)) = (self.valid_from_year, self.valid_to_year) {
            if from_y > to_y {
                return true;
            }
        }
        if let (Some(from_d), Some(to_d)) = (self.valid_from_day, self.valid_to_day) {
            if from_d > to_d {
                return true;
            }
        }
        false
    }

    #[inline]
    fn covers_window(&self, window: ReflexQueryWindow) -> bool {
        if self.has_inverted_validity_bounds() {
            return false;
        }
        match window {
            ReflexQueryWindow::Current { reference_day } => {
                if self.is_superseded {
                    return false;
                }
                if let Some(day) = reference_day {
                    if let Some(from) = self.valid_from_day {
                        if day < from {
                            return false;
                        }
                    }
                    if let Some(to) = self.valid_to_day {
                        if day > to {
                            return false;
                        }
                    }
                }
                true
            }
            ReflexQueryWindow::AsOfYear(year) => {
                if let Some(from) = self.valid_from_year {
                    if year < from {
                        return false;
                    }
                }
                if let Some(to) = self.valid_to_year {
                    if year > to {
                        return false;
                    }
                }
                !(self.is_superseded
                    && self.valid_from_year.is_none()
                    && self.valid_to_year.is_none())
            }
        }
    }
}

/// Configuration thresholds for the 0-token certified reflex gate.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReflexConfig {
    /// Minimum Biba trust tier required for short-circuiting (default: `3`).
    pub min_trust_tier: u8,
    /// Minimum absolute retrieval score for the top candidate.
    pub min_top_score: f64,
    /// Minimum calibrated score margin `top.score - runner_up.score` (`score_gap >= threshold`).
    pub score_gap_threshold: f64,
    /// Optional reference day for `CURRENT` temporal validity checks.
    pub reference_day: Option<Day>,
}

impl Default for ReflexConfig {
    fn default() -> Self {
        Self {
            min_trust_tier: 3,
            min_top_score: 1.0,
            score_gap_threshold: 0.75,
            reference_day: None,
        }
    }
}

/// Deterministic 0-token answer payload emitted when all reflex safety invariants hold.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReflexCertifiedAnswer {
    pub fact_id: FactId,
    pub verbatim_span: String,
    pub normalized_value: String,
    /// Deterministic 256-bit proof digest binding `fact_id`, `tier`, `source_hash`,
    /// `verbatim_span`, and `normalized_value`.
    pub proof_digest: [u8; 32],
}

impl ReflexCertifiedAnswer {
    /// Hex-encodes `proof_digest` as a lowercase 64-character string for wire transport.
    pub fn proof_digest_hex(&self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(64);
        for &b in &self.proof_digest {
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0f) as usize] as char);
        }
        out
    }
}

/// Outcome of the 0-token reflex gate.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReflexDecision {
    /// Certified deterministic answer returned in `< 200µs` with `0` LLM tokens.
    ShortCircuit(ReflexCertifiedAnswer),
    /// Any ambiguity, conflict, low trust, or compositional query safely defers to frame packing.
    FallbackToFrame,
}

/// Diagnostic reason when [`try_reflex_short_circuit_detailed`] falls back to the full frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReflexFallbackReason {
    EmptyQueryOrCandidates,
    NonSingleAttributeModality,
    UntrustedTier,
    ActiveConflict,
    MultiHopCandidate,
    TemporalMismatch,
    InterrogativeMismatch,
    InsufficientScoreMargin,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum InterrogativeExpectation {
    Agent,
    Location,
    Temporal,
    Numeric,
    NumericOrScalar,
    GeneralSingleAttribute,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ParsedSingleAttributeQuery {
    window: ReflexQueryWindow,
    core_lower: String,
    target_subject: String,
    target_attribute: String,
}

/// Attempt a `< 200µs`, `0`-token certified reflex short-circuit over scored candidates.
pub fn try_reflex_short_circuit(
    query: &str,
    candidates: &[ReflexCandidate],
    cfg: &ReflexConfig,
) -> ReflexDecision {
    try_reflex_short_circuit_detailed(query, candidates, cfg).0
}

/// Same as [`try_reflex_short_circuit`], additionally returning the exact fallback reason
/// whenever [`ReflexDecision::FallbackToFrame`] is chosen.
pub fn try_reflex_short_circuit_detailed(
    query: &str,
    candidates: &[ReflexCandidate],
    cfg: &ReflexConfig,
) -> (ReflexDecision, Option<ReflexFallbackReason>) {
    let trimmed = query.trim();
    if trimmed.is_empty() || candidates.is_empty() {
        return (
            ReflexDecision::FallbackToFrame,
            Some(ReflexFallbackReason::EmptyQueryOrCandidates),
        );
    }
    if cfg.min_top_score.is_nan() || cfg.score_gap_threshold.is_nan() {
        return (
            ReflexDecision::FallbackToFrame,
            Some(ReflexFallbackReason::InsufficientScoreMargin),
        );
    }

    // 0. Single O(N) linear scan to locate the top finite candidate without Vec allocation or O(N log N) sort.
    let mut top_opt: Option<(usize, &ReflexCandidate)> = None;
    for (idx, c) in candidates.iter().enumerate() {
        if !c.score.is_finite() {
            continue;
        }
        let better = match top_opt {
            None => true,
            Some((_, cur)) => {
                c.score
                    .total_cmp(&cur.score)
                    .then_with(|| cur.fact_id.cmp(&c.fact_id))
                    .is_gt()
            }
        };
        if better {
            top_opt = Some((idx, c));
        }
    }
    let Some((top_idx, top)) = top_opt else {
        return (
            ReflexDecision::FallbackToFrame,
            Some(ReflexFallbackReason::EmptyQueryOrCandidates),
        );
    };

    let q_lower = if trimmed.is_ascii() {
        trimmed.to_ascii_lowercase()
    } else {
        trimmed.to_lowercase()
    };

    // 1. Modality, temporal qualifier, & single-attribute structural guard (`CURRENT` / exact `AS_OF(year)` only).
    let Some((window, core_lower)) = classify_reflex_window_and_strip(&q_lower, cfg.reference_day)
    else {
        return (
            ReflexDecision::FallbackToFrame,
            Some(ReflexFallbackReason::NonSingleAttributeModality),
        );
    };

    let Some((target_subject, target_attribute)) =
        extract_target_subject_and_attribute(&core_lower)
    else {
        return (
            ReflexDecision::FallbackToFrame,
            Some(ReflexFallbackReason::NonSingleAttributeModality),
        );
    };

    if has_coordinate_or_ambiguous_phrase(&target_subject, &target_attribute) {
        return (
            ReflexDecision::FallbackToFrame,
            Some(ReflexFallbackReason::NonSingleAttributeModality),
        );
    }

    let parsed = ParsedSingleAttributeQuery {
        window,
        core_lower,
        target_subject,
        target_attribute,
    };

    // 2. Trust-lattice gate (`tier >= min_trust_tier`, default L3).
    if top.tier < cfg.min_trust_tier {
        return (
            ReflexDecision::FallbackToFrame,
            Some(ReflexFallbackReason::UntrustedTier),
        );
    }

    // 3. Multi-hop guard: reflex answers only single-hop verbatim facts with non-empty payload.
    if top.is_multi_hop
        || top.verbatim_span.trim().is_empty()
        || top.normalized_value.trim().is_empty()
    {
        return (
            ReflexDecision::FallbackToFrame,
            Some(ReflexFallbackReason::MultiHopCandidate),
        );
    }

    // 4. Temporal window validity (`CURRENT` vs `AS_OF`).
    if !top.covers_window(parsed.window) {
        return (
            ReflexDecision::FallbackToFrame,
            Some(ReflexFallbackReason::TemporalMismatch),
        );
    }

    // 5 & 7 prep: Single O(N) pass over remaining finite candidates checking slot conflicts and
    // finding the highest non-corroborated runner-up score with pre-normalized `top` keys.
    if top.disputed {
        return (
            ReflexDecision::FallbackToFrame,
            Some(ReflexFallbackReason::ActiveConflict),
        );
    }

    let top_has_slot = !top.subject.trim().is_empty() && !top.attribute_key.trim().is_empty();
    let top_val = top.normalized_value.trim();
    let top_plain_ascii = top_has_slot
        && top.subject.is_ascii()
        && !top.subject.contains('|')
        && top.attribute_key.is_ascii()
        && !top.attribute_key.contains('|');
    let top_norm_subj = normalize_subject_surface(&top.subject);
    let top_norm_attr = normalize_attribute_surface(&top.attribute_key);
    let top_attr_group = canonical_attribute_group(&top_norm_attr);

    let mut runner_up_score = 0.0f64;
    for (idx, cand) in candidates.iter().enumerate() {
        if idx == top_idx || !cand.score.is_finite() {
            continue;
        }
        let same_slot = if !top_has_slot
            || cand.subject.trim().is_empty()
            || cand.attribute_key.trim().is_empty()
        {
            false
        } else if top_plain_ascii
            && cand.subject.is_ascii()
            && !cand.subject.contains('|')
            && cand.attribute_key.is_ascii()
            && !cand.attribute_key.contains('|')
        {
            // Zero-allocation ASCII fast path for the 64+ candidate loop!
            let cs = strip_en_article(cand.subject.trim());
            cs.eq_ignore_ascii_case(&top_norm_subj)
                && ascii_attr_matches_top(&cand.attribute_key, &top_norm_attr, top_attr_group)
        } else {
            subjects_match_exact(&cand.subject, &top.subject)
                && attributes_match_exact(&cand.attribute_key, &top.attribute_key)
        };

        if same_slot {
            let same_val = !cand.disputed && cand.normalized_value.trim() == top_val;
            if cand.covers_window(parsed.window) && !same_val {
                return (
                    ReflexDecision::FallbackToFrame,
                    Some(ReflexFallbackReason::ActiveConflict),
                );
            }
            if same_val {
                // Corroborating duplicate claim does not penalize score_gap.
                continue;
            }
        }

        if cand.score > runner_up_score {
            runner_up_score = cand.score;
        }
    }

    // 6. Interrogative type, full target subject, AND explicit attribute/alias alignment guard.
    let expectation = detect_interrogative(&parsed.core_lower);
    if !satisfies_interrogative_subject_and_attribute(&parsed, expectation, top) {
        return (
            ReflexDecision::FallbackToFrame,
            Some(ReflexFallbackReason::InterrogativeMismatch),
        );
    }

    // 7. Calibrated score floor & runner-up score gap (`score_gap >= threshold`).
    if top.score < cfg.min_top_score {
        return (
            ReflexDecision::FallbackToFrame,
            Some(ReflexFallbackReason::InsufficientScoreMargin),
        );
    }
    let score_gap = top.score - runner_up_score;
    if score_gap < cfg.score_gap_threshold.max(0.0) {
        return (
            ReflexDecision::FallbackToFrame,
            Some(ReflexFallbackReason::InsufficientScoreMargin),
        );
    }

    let proof_digest = compute_proof_digest(top);
    (
        ReflexDecision::ShortCircuit(ReflexCertifiedAnswer {
            fact_id: top.fact_id,
            verbatim_span: top.verbatim_span.clone(),
            normalized_value: top.normalized_value.clone(),
            proof_digest,
        }),
        None,
    )
}

#[inline]
fn ascii_attr_matches_top(
    cand_attr_raw: &str,
    top_norm_attr: &str,
    top_attr_group: Option<&'static str>,
) -> bool {
    let trimmed = strip_en_attr_determiners(cand_attr_raw.trim());
    if !trimmed.contains(['_', '-']) && !trimmed.contains("  ") {
        if trimmed.eq_ignore_ascii_case(top_norm_attr) {
            return true;
        }
        if let Some(tg) = top_attr_group {
            // Stack-buffer lowercase lookup for short ASCII attribute names (`<= 32` bytes).
            if trimmed.len() <= 32 {
                let mut buf = [0u8; 32];
                for (d, &b) in buf.iter_mut().zip(trimmed.as_bytes()) {
                    *d = b.to_ascii_lowercase();
                }
                if let Ok(low_s) = std::str::from_utf8(&buf[..trimmed.len()]) {
                    if canonical_attribute_group(low_s) == Some(tg) {
                        return true;
                    }
                }
            }
        }
        return false;
    }
    let norm = normalize_attribute_surface(trimmed);
    norm == top_norm_attr
        || (top_attr_group.is_some() && canonical_attribute_group(&norm) == top_attr_group)
}

/// Validates that `q_lower` is a single-attribute `CURRENT` or exact single-year `AS_OF(YYYY)`
/// factual query, rejecting any comparative, aggregate, multi-attribute, negated/hypothetical,
/// sub-year date, or range/relative temporal qualifier (`before 2025`, `after`, `since`, `until`,
/// `より前`, `以前`, `以降`, etc.), and returns `(window, core_query_without_temporal_clause)`.
fn classify_reflex_window_and_strip(
    q_lower: &str,
    reference_day: Option<Day>,
) -> Option<(ReflexQueryWindow, String)> {
    let is_ascii = q_lower.is_ascii();
    let qmark_count = if is_ascii {
        q_lower.bytes().filter(|&b| b == b'?').count()
    } else {
        q_lower.chars().filter(|&c| c == '?' || c == '？').count()
    };
    if qmark_count > 1 {
        return None;
    }

    // Single-pass ASCII word scan covering comparative, aggregate, explanatory, negated,
    // multi-attribute conjunction, and unsupported range/relative temporal tokens in O(|q|).
    let mut has_en_month = false;
    let mut prev_tok = "";
    for tok in q_lower.split(|c: char| !c.is_ascii_alphanumeric() && c != '\'') {
        if tok.is_empty() {
            continue;
        }
        if matches!(
            tok,
            "compare"
                | "comparison"
                | "difference"
                | "diff"
                | "vs"
                | "versus"
                | "changed"
                | "transition"
                | "evolution"
                | "timeline"
                | "total"
                | "average"
                | "every"
                | "summarize"
                | "summary"
                | "why"
                | "explain"
                | "between"
                | "not"
                | "if"
                | "would"
                | "should"
                | "could"
                | "isn't"
                | "doesn't"
                | "wasn't"
                | "don't"
                | "aren't"
                | "and"
                | "or"
                | "both"
                | "plus"
                | "before"
                | "after"
                | "since"
                | "until"
                | "till"
                | "through"
                | "during"
                | "from"
                | "by"
                | "circa"
                | "around"
                | "former"
                | "previous"
                | "previously"
                | "prior"
                | "originally"
                | "initially"
                | "yesterday"
                | "tomorrow"
        ) {
            return None;
        }
        if matches!(
            (prev_tok, tok),
            ("how", "many")
                | ("how", "does")
                | ("how", "do")
                | ("sum", "of")
                | ("count", "of")
                | ("list", "all")
                | ("all", "the")
                | ("history", "of")
                | ("change", "from")
                | ("up", "to")
                | ("earlier", "than")
                | ("later", "than")
                | ("used", "to")
                | ("end", "of")
                | ("start", "of")
                | ("beginning", "of")
                | ("last", "week")
                | ("last", "month")
                | ("last", "year")
                | ("next", "year")
                | ("as", "well")
                | ("along", "with")
                | ("step", "by")
        ) {
            return None;
        }
        if matches!(
            tok,
            "january"
                | "february"
                | "march"
                | "april"
                | "may"
                | "june"
                | "july"
                | "august"
                | "september"
                | "october"
                | "november"
                | "december"
                | "jan"
                | "feb"
                | "mar"
                | "apr"
                | "jun"
                | "jul"
                | "aug"
                | "sep"
                | "sept"
                | "oct"
                | "nov"
                | "dec"
        ) {
            has_en_month = true;
        }
        prev_tok = tok;
    }

    if !is_ascii {
        const CJK_NON_REFLEX_CUES: &[&str] = &[
            "比較",
            "違い",
            "差分",
            "変遷",
            "推移",
            "履歴",
            "変更点",
            "どう変わ",
            "合計",
            "総数",
            "平均",
            "一覧",
            "すべて",
            "全て",
            "いくつ",
            "何件",
            "何人",
            "まとめ",
            "なぜ",
            "どうして",
            "理由",
            "仕組み",
            "説明して",
            "もし",
            "仮に",
            "ではない",
            "以外の",
            "および",
            "ならびに",
            "または",
            "もしくは",
            "あるいは",
            "両方",
            "それぞれ",
            "、",
            "・",
            "より前",
            "より後",
            "以前",
            "以降",
            "以後",
            "未満",
            "まで",
            "から",
            "先代",
            "前任",
            "かつて",
            "歴代",
            "その時点",
            "比较",
            "区别",
            "差异",
            "变化",
            "演变",
            "总计",
            "合计",
            "所有",
            "全部",
            "多少个",
            "汇总",
            "为什么",
            "原因",
            "解释",
            "如果",
            "以及",
            "或者",
            "之前",
            "之后",
            "以后",
            "以来",
            "直到",
            "曾经",
            "历任",
        ];
        if CJK_NON_REFLEX_CUES.iter().any(|cue| q_lower.contains(cue)) {
            return None;
        }
        if q_lower.contains("当時") && !q_lower.contains("年当時") {
            return None;
        }
        if has_cjk_coordination_or_month_day(q_lower) {
            return None;
        }
    }

    if has_ascii_sub_year_date(q_lower) {
        return None;
    }

    let years = find_all_four_digit_years(q_lower);
    if years.len() > 1 || (!years.is_empty() && has_en_month) {
        return None;
    }

    if let Some(&(y_start, y_end, year)) = years.first() {
        let core = strip_bound_as_of_clause(q_lower, y_start, y_end)?;
        if has_punctuation_coordination(&core) {
            return None;
        }
        return Some((ReflexQueryWindow::AsOfYear(year), core));
    }

    // Zero year tokens: reject unanchored past-tense queries (`"Who was..."`, `"だった"`, `"でした"`)
    // and dangling temporal phrases (`"as of ..."`) so historical questions never certify `Current`.
    const UNANCHORED_PAST_EN: &[&str] = &[
        "who was ",
        "what was ",
        "where was ",
        "when was ",
        "which was ",
        "how much was ",
        "who led ",
        "as of ",
    ];
    if UNANCHORED_PAST_EN.iter().any(|c| q_lower.contains(c)) {
        return None;
    }
    if !is_ascii
        && ["だった", "でした", "であった"]
            .iter()
            .any(|c| q_lower.contains(c))
    {
        return None;
    }

    if has_punctuation_coordination(q_lower) {
        return None;
    }

    Some((
        ReflexQueryWindow::Current { reference_day },
        q_lower.to_string(),
    ))
}

#[inline]
fn has_punctuation_coordination(s: &str) -> bool {
    s.bytes()
        .any(|b| matches!(b, b',' | b'/' | b'&' | b';' | b'+'))
}

#[inline]
fn is_ja_noun_char(c: char) -> bool {
    c.is_ascii_alphanumeric()
        || ('\u{30A0}'..='\u{30FF}').contains(&c)
        || ('\u{4E00}'..='\u{9FFF}').contains(&c)
}

/// Zero-allocation sliding-window CJK check for Japanese `AとB` / `AやB` noun coordination,
/// Chinese `A和B` / `A与B` / `A及B` / `A或B` coordination, and `<digit>月` / `<digit>日` sub-year dates.
fn has_cjk_coordination_or_month_day(q: &str) -> bool {
    let has_ja_kana = q
        .chars()
        .any(|c| ('\u{3040}'..='\u{30FF}').contains(&c));
    let mut prev2: Option<char> = None;
    let mut prev1: Option<char> = None;

    for cur in q.chars() {
        if let Some(p1) = prev1 {
            if (cur == '月' || cur == '日') && p1.is_ascii_digit() {
                return true;
            }
            if let Some(p2) = prev2 {
                if (p1 == 'と' || p1 == 'や') && is_ja_noun_char(p2) && is_ja_noun_char(cur) {
                    return true;
                }
                if !has_ja_kana
                    && matches!(p1, '和' | '与' | '及' | '或')
                    && is_ja_noun_char(p2)
                    && is_ja_noun_char(cur)
                {
                    return true;
                }
            }
        }
        prev2 = prev1;
        prev1 = Some(cur);
    }
    false
}

fn has_ascii_sub_year_date(q_lower: &str) -> bool {
    let bytes = q_lower.as_bytes();
    for i in 1..bytes.len().saturating_sub(1) {
        if (bytes[i] == b'-' || bytes[i] == b'/')
            && bytes[i - 1].is_ascii_digit()
            && bytes[i + 1].is_ascii_digit()
        {
            let left_digits = bytes[..i]
                .iter()
                .rev()
                .take_while(|b| b.is_ascii_digit())
                .count();
            let right_digits = bytes[i + 1..]
                .iter()
                .take_while(|b| b.is_ascii_digit())
                .count();
            if left_digits == 4 || right_digits == 4 {
                return true;
            }
        }
    }
    false
}

fn contains_ascii_word(haystack: &str, word: &str) -> bool {
    let hb = haystack.as_bytes();
    let wb = word.as_bytes();
    if wb.is_empty() || hb.len() < wb.len() {
        return false;
    }
    for i in 0..=hb.len() - wb.len() {
        if &hb[i..i + wb.len()] == wb {
            let left_ok = i == 0 || !hb[i - 1].is_ascii_alphanumeric();
            let right_ok =
                i + wb.len() == hb.len() || !hb[i + wb.len()].is_ascii_alphanumeric();
            if left_ok && right_ok {
                return true;
            }
        }
    }
    false
}

fn find_all_four_digit_years(s: &str) -> Vec<(usize, usize, i32)> {
    let bytes = s.as_bytes();
    let mut out = Vec::new();
    if bytes.len() < 4 {
        return out;
    }
    let mut i = 0usize;
    while i + 4 <= bytes.len() {
        if bytes[i..i + 4].iter().all(|b| b.is_ascii_digit()) {
            let prev_alnum = i > 0
                && (bytes[i - 1].is_ascii_alphanumeric()
                    || bytes[i - 1] == b'_'
                    || bytes[i - 1] == b'.');
            let next_alnum = i + 4 < bytes.len()
                && (bytes[i + 4].is_ascii_alphanumeric()
                    || bytes[i + 4] == b'_'
                    || bytes[i + 4] == b'.');
            if !prev_alnum && !next_alnum {
                if let Ok(year_str) = std::str::from_utf8(&bytes[i..i + 4]) {
                    if let Ok(year) = year_str.parse::<i32>() {
                        if (1800..=2200).contains(&year) {
                            out.push((i, i + 4, year));
                        }
                    }
                }
            }
            i += 4;
        } else {
            i += 1;
        }
    }
    out
}

/// Verifies that the single 4-digit year at `q[y_start..y_end]` is directly governed by a
/// supported exact-year `AS_OF` cue and returns `q` with that temporal clause cleanly excised.
fn strip_bound_as_of_clause(q: &str, y_start: usize, y_end: usize) -> Option<String> {
    let before = &q[..y_start];
    let after = &q[y_end..];

    const EN_PREFIXES: &[&str] = &["as of ", "in the year ", "in "];
    for &p in EN_PREFIXES {
        if before.ends_with(p) {
            let clause_start = y_start - p.len();
            if clause_start > 0 && q.as_bytes()[clause_start - 1].is_ascii_alphanumeric() {
                continue;
            }
            let left = q[..clause_start].trim();
            let mut right = after.trim_start();
            if left.is_empty() {
                if let Some(stripped) = right.strip_prefix(',') {
                    right = stripped.trim_start();
                }
                return if right.is_empty() {
                    None
                } else {
                    Some(right.to_string())
                };
            }
            if right.is_empty() || right == "?" || right == "？" || right == "." {
                return Some(format!("{left}{right}"));
            }
        }
    }

    const JA_SUFFIXES: &[&str] = &[
        "年時点における",
        "年時点での",
        "年時点の",
        "年時点で",
        "年時点",
        "年現在の",
        "年現在で",
        "年現在",
        "年当時の",
        "年当時で",
        "年当時",
        "年における",
        "年の",
    ];
    for &suf in JA_SUFFIXES {
        if let Some(rest_after) = after.strip_prefix(suf) {
            let rest_after = rest_after.trim_start_matches('、').trim_start();
            if before.trim().is_empty() {
                return if rest_after.is_empty() {
                    None
                } else {
                    Some(rest_after.to_string())
                };
            }
            if let Some(subj_prefix) = before.strip_suffix('の') {
                return Some(format!("{subj_prefix}の{rest_after}"));
            }
            if let Some(subj_prefix) = before.strip_suffix("における") {
                return Some(format!("{subj_prefix}の{rest_after}"));
            }
        }
    }

    const ZH_PREFIXES: &[&str] = &["截至", "在"];
    for &zp in ZH_PREFIXES {
        if before.ends_with(zp) {
            let clause_start = y_start - zp.len();
            if let Some(after_year) =
                after.strip_prefix("年的").or_else(|| after.strip_prefix('年'))
            {
                let left = q[..clause_start].trim();
                let right = after_year.trim_start_matches('，').trim_start();
                if left.is_empty() && !right.is_empty() {
                    return Some(right.to_string());
                }
            }
        }
    }
    if before.trim().is_empty() {
        if let Some(right) = after
            .strip_prefix("年时的")
            .or_else(|| after.strip_prefix("年时"))
        {
            let right = right.trim_start();
            if !right.is_empty() {
                return Some(right.to_string());
            }
        }
    }

    None
}

fn extract_target_subject_and_attribute(core_lower: &str) -> Option<(String, String)> {
    let cleaned = if core_lower.is_ascii() {
        core_lower.trim().trim_end_matches(['?', '.', '!']).trim()
    } else {
        core_lower
            .trim()
            .trim_end_matches(['?', '？', '.', '。', '!'])
            .trim()
    };
    if cleaned.is_empty() {
        return None;
    }

    if !cleaned.is_ascii() {
        if let Some(pair) = extract_ja_or_zh_subject_attribute(cleaned) {
            return Some(pair);
        }
    }

    extract_en_subject_attribute(cleaned)
}

fn extract_ja_or_zh_subject_attribute(cleaned: &str) -> Option<(String, String)> {
    const JA_LOC_TAILS: &[&str] = &[
        "はどこにありますか",
        "はどこですか",
        "はどこにある",
        "はどこ",
    ];
    if !cleaned.contains('の') {
        for &tail in JA_LOC_TAILS {
            if let Some(subj) = cleaned.strip_suffix(tail) {
                let s = subj.trim();
                if !s.is_empty() {
                    return Some((s.to_string(), "location".to_string()));
                }
            }
        }
    }

    const JA_TAILS: &[&str] = &[
        "は何ですか",
        "はなんですか",
        "は誰ですか",
        "はだれですか",
        "はどなたですか",
        "はどこですか",
        "はいつですか",
        "はいくらですか",
        "は何円ですか",
        "は何年ですか",
        "は何番ですか",
        "は何",
        "はなん",
        "は誰",
        "はだれ",
        "はどこ",
        "はいつ",
        "はいくら",
        "を教えてください",
        "を教えて",
        "ですか",
        "は",
    ];
    if cleaned.contains('の') {
        let mut stem = cleaned;
        for &tail in JA_TAILS {
            if let Some(stripped) = stem.strip_suffix(tail) {
                stem = stripped.trim();
                break;
            }
        }
        if let Some((raw_subj, raw_attr)) = stem.rsplit_once('の') {
            let subj = raw_subj.trim();
            let attr = raw_attr.trim();
            if !subj.is_empty() && !attr.is_empty() {
                return Some((subj.to_string(), attr.to_string()));
            }
        }
    }

    const ZH_TAILS: &[&str] = &[
        "是多少钱",
        "是多少",
        "是什么",
        "是谁",
        "在哪里",
        "在哪儿",
        "在哪",
        "是哪一年",
        "是哪年",
        "何时",
        "呢",
        "吗",
    ];
    if cleaned.contains('的') {
        let mut stem = cleaned;
        for &tail in ZH_TAILS {
            if let Some(stripped) = stem.strip_suffix(tail) {
                stem = stripped.trim();
                break;
            }
        }
        if let Some((raw_subj, raw_attr)) = stem.rsplit_once('的') {
            let subj = raw_subj.trim();
            let attr = raw_attr.trim();
            if !subj.is_empty() && !attr.is_empty() {
                return Some((subj.to_string(), attr.to_string()));
            }
        }
    }

    None
}

fn extract_en_subject_attribute(cleaned: &str) -> Option<(String, String)> {
    let norm = collapse_ascii_spaces(cleaned);

    const E1_PREFIXES: &[&str] = &[
        "what is ",
        "what was ",
        "what's ",
        "who is ",
        "who was ",
        "who's ",
        "where is ",
        "where was ",
        "when is ",
        "when was ",
        "which is ",
        "which was ",
        "how much is ",
        "how much was ",
    ];
    for &pref in E1_PREFIXES {
        if let Some(rest) = norm.strip_prefix(pref) {
            if pref.starts_with("where ") {
                if let Some(subj) = rest.strip_suffix(" located") {
                    let s = strip_en_article(subj);
                    if !s.is_empty() {
                        return Some((s.to_string(), "location".to_string()));
                    }
                }
            }
            if pref.starts_with("when ") {
                for verb in [" founded", " created", " released", " established", " launched"] {
                    if let Some(subj) = rest.strip_suffix(verb) {
                        let s = strip_en_article(subj);
                        if !s.is_empty() {
                            return Some((s.to_string(), verb.trim().to_string()));
                        }
                    }
                }
            }
            if let Some((raw_attr, raw_subj)) = rest.split_once(" of ") {
                let attr = strip_en_attr_determiners(raw_attr);
                let subj = strip_en_article(raw_subj);
                if !subj.is_empty() && !attr.is_empty() {
                    return Some((subj.to_string(), attr.to_string()));
                }
            }
            if let Some((raw_subj, raw_attr)) =
                rest.split_once("'s ").or_else(|| rest.split_once("’s "))
            {
                let subj = strip_en_article(raw_subj);
                let attr = strip_en_attr_determiners(raw_attr);
                if !subj.is_empty() && !attr.is_empty() {
                    return Some((subj.to_string(), attr.to_string()));
                }
            }
            return None;
        }
    }

    for &wh in &["what ", "which "] {
        if let Some(after_wh) = norm.strip_prefix(wh) {
            for aux in [" does ", " do ", " did "] {
                if let Some((raw_attr, rhs)) = after_wh.split_once(aux) {
                    let attr = strip_en_attr_determiners(raw_attr);
                    if attr.is_empty() {
                        return None;
                    }
                    const VERB_TAILS: &[&str] = &[
                        " listen on",
                        " listens on",
                        " run on",
                        " runs on",
                        " ship with",
                        " ships with",
                        " default to",
                        " defaults to",
                        " listen",
                        " use",
                        " uses",
                        " have",
                        " has",
                        " ship",
                        " ships",
                        " expose",
                        " exposes",
                        " support",
                        " supports",
                        " cost",
                        " costs",
                        " employ",
                        " employs",
                        " hold",
                        " holds",
                        " require",
                        " requires",
                    ];
                    for &vt in VERB_TAILS {
                        if let Some(raw_subj) = rhs.strip_suffix(vt) {
                            let subj = strip_en_article(raw_subj);
                            if !subj.is_empty() {
                                return Some((subj.to_string(), attr.to_string()));
                            }
                        }
                    }
                    return None;
                }
            }

            for cop in [" is ", " was "] {
                if let Some((raw_attr, rhs)) = after_wh.split_once(cop) {
                    let attr = strip_en_attr_determiners(raw_attr);
                    if attr.is_empty() {
                        return None;
                    }
                    let mut raw_subj = rhs.trim();
                    for trail in [
                        " distributed under",
                        " licensed under",
                        " listening on",
                        " running on",
                        " using",
                        " under",
                        " on",
                    ] {
                        if let Some(s) = raw_subj.strip_suffix(trail) {
                            raw_subj = s.trim();
                            break;
                        }
                    }
                    let subj = strip_en_article(raw_subj);
                    if !subj.is_empty() {
                        return Some((subj.to_string(), attr.to_string()));
                    }
                    return None;
                }
            }
        }
    }

    if let Some(after_who) = norm.strip_prefix("who ") {
        for (verb, canonical_attr) in [
            ("leads ", "ceo"),
            ("led ", "ceo"),
            ("heads ", "ceo"),
            ("headed ", "ceo"),
            ("founded ", "founder"),
            ("owns ", "owner"),
        ] {
            if let Some(raw_subj) = after_who.strip_prefix(verb) {
                let subj = strip_en_article(raw_subj);
                if !subj.is_empty() {
                    return Some((subj.to_string(), canonical_attr.to_string()));
                }
            }
        }
    }
    if let Some(rhs) = norm
        .strip_prefix("how much does ")
        .or_else(|| norm.strip_prefix("how much did "))
    {
        if let Some(raw_subj) = rhs.strip_suffix(" cost") {
            let subj = strip_en_article(raw_subj);
            if !subj.is_empty() {
                return Some((subj.to_string(), "price".to_string()));
            }
        }
    }

    None
}

fn has_coordinate_or_ambiguous_phrase(target_subject: &str, target_attribute: &str) -> bool {
    if target_subject.is_empty() || target_attribute.is_empty() {
        return true;
    }
    if !target_attribute.is_ascii()
        && (target_attribute.contains('と') || target_attribute.contains('や'))
    {
        return true;
    }
    for span in [target_subject, target_attribute] {
        if has_punctuation_coordination(span)
            || contains_ascii_word(span, "and")
            || contains_ascii_word(span, "or")
        {
            return true;
        }
    }
    false
}

fn collapse_ascii_spaces(s: &str) -> String {
    let t = s.trim();
    if t.is_ascii() && !t.as_bytes().windows(2).any(|w| w[0].is_ascii_whitespace() && w[1].is_ascii_whitespace()) && !t.bytes().any(|b| b.is_ascii_whitespace() && b != b' ') {
        return t.to_string();
    }
    let mut out = String::with_capacity(t.len());
    let mut prev_space = false;
    for ch in t.chars() {
        if ch.is_whitespace() {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    out
}

#[inline]
fn strip_en_article(s: &str) -> &str {
    let t = s.trim();
    t.strip_prefix("the ")
        .or_else(|| t.strip_prefix("a "))
        .or_else(|| t.strip_prefix("an "))
        .unwrap_or(t)
        .trim()
}

#[inline]
fn strip_en_attr_determiners(s: &str) -> &str {
    let mut cur = strip_en_article(s);
    for det in ["current ", "latest ", "active ", "現在の", "今の"] {
        if let Some(rest) = cur.strip_prefix(det) {
            cur = rest.trim();
        }
    }
    cur
}

fn detect_interrogative(q_lower: &str) -> InterrogativeExpectation {
    if q_lower.is_ascii() {
        if q_lower.starts_with("who ")
            || q_lower.starts_with("whom ")
            || q_lower.starts_with("whose ")
            || q_lower.contains(" who ")
        {
            return InterrogativeExpectation::Agent;
        }
        if q_lower.starts_with("where ")
            || q_lower.contains("which city")
            || q_lower.contains("which country")
            || q_lower.contains("located")
        {
            return InterrogativeExpectation::Location;
        }
        if q_lower.starts_with("when ")
            || q_lower.contains("what year")
            || q_lower.contains("what date")
            || q_lower.contains("what time")
        {
            return InterrogativeExpectation::Temporal;
        }
        if q_lower.starts_with("how much")
            || q_lower.starts_with("what port")
            || q_lower.starts_with("which port")
            || q_lower.contains("price of")
            || q_lower.contains("cost of")
        {
            return InterrogativeExpectation::Numeric;
        }
        if q_lower.starts_with("what version") || q_lower.starts_with("which version") {
            return InterrogativeExpectation::NumericOrScalar;
        }
        return InterrogativeExpectation::GeneralSingleAttribute;
    }

    const AGENT_CUES: &[&str] = &["who ", "whom ", "whose ", "だれ", "誰", "どなた", "谁"];
    const LOCATION_CUES: &[&str] = &[
        "where ",
        "which city",
        "which country",
        "located",
        "どこ",
        "どの都市",
        "どの国",
        "所在地",
        "場所",
        "哪里",
        "在哪",
        "哪个城市",
    ];
    const TEMPORAL_CUES: &[&str] = &[
        "when ",
        "what year",
        "what date",
        "what time",
        "いつ",
        "何年",
        "何月",
        "何日",
        "何时",
        "什么时候",
        "哪一年",
        "哪年",
    ];
    const STRICT_NUMERIC_CUES: &[&str] = &[
        "how much",
        "what port",
        "which port",
        "price of",
        "cost of",
        "いくら",
        "何円",
        "ポート番号",
        "価格",
        "料金",
        "多少钱",
        "多少",
        "端口号",
    ];
    const NUMERIC_OR_SCALAR_CUES: &[&str] = &["what version", "which version", "バージョン"];

    if AGENT_CUES
        .iter()
        .any(|c| q_lower.starts_with(c.trim()) || q_lower.contains(c))
    {
        InterrogativeExpectation::Agent
    } else if LOCATION_CUES
        .iter()
        .any(|c| q_lower.starts_with(c.trim()) || q_lower.contains(c))
    {
        InterrogativeExpectation::Location
    } else if TEMPORAL_CUES
        .iter()
        .any(|c| q_lower.starts_with(c.trim()) || q_lower.contains(c))
    {
        InterrogativeExpectation::Temporal
    } else if STRICT_NUMERIC_CUES
        .iter()
        .any(|c| q_lower.starts_with(c.trim()) || q_lower.contains(c))
    {
        InterrogativeExpectation::Numeric
    } else if NUMERIC_OR_SCALAR_CUES
        .iter()
        .any(|c| q_lower.starts_with(c.trim()) || q_lower.contains(c))
    {
        InterrogativeExpectation::NumericOrScalar
    } else {
        InterrogativeExpectation::GeneralSingleAttribute
    }
}

fn satisfies_interrogative_subject_and_attribute(
    parsed: &ParsedSingleAttributeQuery,
    expectation: InterrogativeExpectation,
    cand: &ReflexCandidate,
) -> bool {
    if cand.subject.trim().is_empty() || cand.attribute_key.trim().is_empty() {
        return false;
    }

    if !subjects_match_exact(&parsed.target_subject, &cand.subject) {
        return false;
    }

    let kind_ok = match expectation {
        InterrogativeExpectation::Agent => cand.attribute_kind == ReflexAttributeKind::Agent,
        InterrogativeExpectation::Location => cand.attribute_kind == ReflexAttributeKind::Location,
        InterrogativeExpectation::Temporal => cand.attribute_kind == ReflexAttributeKind::Temporal,
        InterrogativeExpectation::Numeric => cand.attribute_kind == ReflexAttributeKind::Numeric,
        InterrogativeExpectation::NumericOrScalar => matches!(
            cand.attribute_kind,
            ReflexAttributeKind::Numeric | ReflexAttributeKind::EntityOrScalar
        ),
        InterrogativeExpectation::GeneralSingleAttribute => true,
    };
    if !kind_ok {
        return false;
    }

    attributes_match_exact(&parsed.target_attribute, &cand.attribute_key)
}

fn normalize_subject_surface(raw: &str) -> String {
    let lower = if raw.is_ascii() {
        raw.trim().to_ascii_lowercase()
    } else {
        raw.trim().to_lowercase()
    };
    let collapsed = collapse_ascii_spaces(&lower);
    strip_en_article(&collapsed).to_string()
}

fn subjects_match_exact(a: &str, b: &str) -> bool {
    if a.is_ascii() && b.is_ascii() && !a.contains('|') && !b.contains('|') {
        let sa = strip_en_article(a.trim());
        let sb = strip_en_article(b.trim());
        if !sa.contains("  ") && !sb.contains("  ") {
            return !sa.is_empty() && sa.eq_ignore_ascii_case(sb);
        }
    }
    for sa in a.split('|').map(normalize_subject_surface) {
        if sa.is_empty() {
            continue;
        }
        for sb in b.split('|').map(normalize_subject_surface) {
            if !sb.is_empty() && sa == sb {
                return true;
            }
        }
    }
    false
}

fn normalize_attribute_surface(raw: &str) -> String {
    let lower = if raw.is_ascii() {
        raw.trim().to_ascii_lowercase()
    } else {
        raw.trim().to_lowercase()
    };
    let replaced = if lower.contains(['_', '-']) {
        lower.replace(['_', '-'], " ")
    } else {
        lower
    };
    let collapsed = collapse_ascii_spaces(&replaced);
    strip_en_attr_determiners(&collapsed).to_string()
}

fn canonical_attribute_group(norm_attr: &str) -> Option<&'static str> {
    match norm_attr {
        "port" | "port number" | "tcp port" | "ポート" | "ポート番号" | "端口" | "端口号" => {
            Some("port")
        }
        "timeout" | "time out" | "タイムアウト" | "超时" => Some("timeout"),
        "capital" | "capital city" | "首都" => Some("capital"),
        "ceo"
        | "chief executive officer"
        | "代表"
        | "代表取締役"
        | "最高経営責任者" => Some("ceo"),
        "version" | "release version" | "バージョン" | "版本" => Some("version"),
        "license" | "licence" | "ライセンス" | "许可证" => Some("license"),
        "location" | "located" | "headquarters" | "所在地" | "場所" | "位置" | "总部" => {
            Some("location")
        }
        "price" | "cost" | "価格" | "料金" | "价格" => Some("price"),
        "founder" | "創業者" | "設立者" | "创始人" => Some("founder"),
        "owner" | "所有者" | "オーナー" => Some("owner"),
        _ => None,
    }
}

fn attributes_match_exact(a: &str, b: &str) -> bool {
    for aa in a.split('|').map(normalize_attribute_surface) {
        if aa.is_empty() {
            continue;
        }
        let ga = canonical_attribute_group(&aa);
        for bb in b.split('|').map(normalize_attribute_surface) {
            if bb.is_empty() {
                continue;
            }
            if aa == bb {
                return true;
            }
            if let (Some(g1), Some(g2)) = (ga, canonical_attribute_group(&bb)) {
                if g1 == g2 {
                    return true;
                }
            }
        }
    }
    false
}

fn compute_proof_digest(cand: &ReflexCandidate) -> [u8; 32] {
    const DOMAINS: [u64; 4] = [
        0x5245_464c_4558_3031,
        0x4250_524f_4f46_3032,
        0x5349_474d_415f_3033,
        0x4249_4241_4c33_3034,
    ];

    let mut out = [0u8; 32];
    let mut buf = Vec::with_capacity(
        32 + cand.subject.len()
            + cand.attribute_key.len()
            + cand.verbatim_span.len()
            + cand.normalized_value.len(),
    );
    for (lane, &dom) in DOMAINS.iter().enumerate() {
        buf.clear();
        buf.extend_from_slice(&dom.to_le_bytes());
        buf.extend_from_slice(&cand.fact_id.to_le_bytes());
        buf.push(cand.tier);
        buf.extend_from_slice(&cand.source_hash.to_le_bytes());
        buf.extend_from_slice(cand.subject.as_bytes());
        buf.push(0xff);
        buf.extend_from_slice(cand.attribute_key.as_bytes());
        buf.push(0xff);
        buf.extend_from_slice(cand.verbatim_span.as_bytes());
        buf.push(0xff);
        buf.extend_from_slice(cand.normalized_value.as_bytes());

        let h = splitmix64(fnv1a(&buf) ^ dom.wrapping_mul((lane as u64) + 1));
        out[lane * 8..(lane + 1) * 8].copy_from_slice(&h.to_le_bytes());
    }
    out
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_candidate() -> ReflexCandidate {
        ReflexCandidate {
            fact_id: 42,
            score: 8.5,
            tier: 3,
            disputed: false,
            is_superseded: false,
            is_multi_hop: false,
            subject: "BabeleaRPC".to_string(),
            attribute_key: "port".to_string(),
            attribute_kind: ReflexAttributeKind::Numeric,
            verbatim_span: "BabeleaRPC listens on TCP port 9417 by default.".to_string(),
            normalized_value: "9417".to_string(),
            valid_from_year: Some(2026),
            valid_to_year: None,
            valid_from_day: None,
            valid_to_day: None,
            source_hash: 0xdead_beef_cafe_0001,
        }
    }

    #[test]
    fn short_circuits_verified_unambiguous_single_attribute_query() {
        let top = sample_candidate();
        let mut runner_up = sample_candidate();
        runner_up.fact_id = 99;
        runner_up.score = 3.2;
        runner_up.subject = "MetricsExporter".to_string();
        runner_up.normalized_value = "9100".to_string();

        let decision = try_reflex_short_circuit(
            "What port does BabeleaRPC listen on?",
            &[runner_up, top],
            &ReflexConfig::default(),
        );
        match decision {
            ReflexDecision::ShortCircuit(ans) => {
                assert_eq!(ans.fact_id, 42);
                assert_eq!(ans.normalized_value, "9417");
                assert!(ans.verbatim_span.contains("9417"));
                assert_ne!(ans.proof_digest, [0u8; 32]);
                assert_eq!(ans.proof_digest_hex().len(), 64);
            }
            ReflexDecision::FallbackToFrame => panic!("expected certified short-circuit"),
        }
    }

    #[test]
    fn falls_back_on_low_tier_conflict_margin_or_wrong_interrogative() {
        let cfg = ReflexConfig::default();

        let mut low_tier = sample_candidate();
        low_tier.tier = 2;
        assert_eq!(
            try_reflex_short_circuit("What is the port of BabeleaRPC?", &[low_tier], &cfg),
            ReflexDecision::FallbackToFrame
        );

        let mut disputed = sample_candidate();
        disputed.disputed = true;
        assert_eq!(
            try_reflex_short_circuit("What is the port of BabeleaRPC?", &[disputed], &cfg),
            ReflexDecision::FallbackToFrame
        );

        let numeric = sample_candidate();
        assert_eq!(
            try_reflex_short_circuit("Where is BabeleaRPC located?", &[numeric], &cfg),
            ReflexDecision::FallbackToFrame
        );

        let top = sample_candidate();
        let mut close_rival = sample_candidate();
        close_rival.fact_id = 43;
        close_rival.score = 8.1;
        close_rival.subject = "BabeleaRPC_Shadow".to_string();
        close_rival.normalized_value = "9418".to_string();
        assert_eq!(
            try_reflex_short_circuit("What port is BabeleaRPC?", &[top, close_rival], &cfg),
            ReflexDecision::FallbackToFrame
        );
    }

    #[test]
    fn rejects_same_type_wrong_attribute_and_empty_attribute_key() {
        let cfg = ReflexConfig::default();
        let mut timeout_cand = sample_candidate();
        timeout_cand.subject = "AuroraCache".to_string();
        timeout_cand.attribute_key = "timeout".to_string();
        timeout_cand.attribute_kind = ReflexAttributeKind::Numeric;
        timeout_cand.verbatim_span = "AuroraCache uses a 30 second timeout.".to_string();
        timeout_cand.normalized_value = "30".to_string();

        let (dec, reason) = try_reflex_short_circuit_detailed(
            "What port does AuroraCache use?",
            std::slice::from_ref(&timeout_cand),
            &cfg,
        );
        assert_eq!(dec, ReflexDecision::FallbackToFrame);
        assert_eq!(reason, Some(ReflexFallbackReason::InterrogativeMismatch));

        timeout_cand.attribute_key.clear();
        let (dec_empty, reason_empty) = try_reflex_short_circuit_detailed(
            "What port does AuroraCache use?",
            &[timeout_cand],
            &cfg,
        );
        assert_eq!(dec_empty, ReflexDecision::FallbackToFrame);
        assert_eq!(
            reason_empty,
            Some(ReflexFallbackReason::InterrogativeMismatch)
        );
    }

    #[test]
    fn rejects_unsupported_temporal_ranges_dates_and_unanchored_past() {
        let cfg = ReflexConfig::default();
        let mut current_ceo = sample_candidate();
        current_ceo.subject = "HeliosDB".to_string();
        current_ceo.attribute_key = "ceo".to_string();
        current_ceo.attribute_kind = ReflexAttributeKind::Agent;
        current_ceo.verbatim_span = "Misaki Takahashi became CEO of HeliosDB in 2025.".to_string();
        current_ceo.normalized_value = "Misaki Takahashi".to_string();
        current_ceo.valid_from_year = Some(2025);

        for unsupported_q in [
            "Who was the CEO of HeliosDB before 2025?",
            "Who was the CEO of HeliosDB after 2024?",
            "Who has been the CEO of HeliosDB since 2024?",
            "Who was the CEO of HeliosDB until 2025?",
            "2025年より前のHeliosDBの代表は誰ですか？",
            "2024年以前のHeliosDBの代表は誰ですか？",
            "2024年5月時点のHeliosDBの代表は誰ですか？",
            "As of 2025-03, who was the CEO of HeliosDB?",
            "As of March 2025, who was the CEO of HeliosDB?",
            "Who was the CEO of HeliosDB?",
        ] {
            let (dec, reason) = try_reflex_short_circuit_detailed(
                unsupported_q,
                std::slice::from_ref(&current_ceo),
                &cfg,
            );
            assert_eq!(
                dec,
                ReflexDecision::FallbackToFrame,
                "unsupported temporal query should fall back: {unsupported_q}"
            );
            assert_eq!(
                reason,
                Some(ReflexFallbackReason::NonSingleAttributeModality)
            );
        }

        let ok_dec = try_reflex_short_circuit(
            "As of 2025, who was the CEO of HeliosDB?",
            &[current_ceo],
            &cfg,
        );
        assert!(matches!(ok_dec, ReflexDecision::ShortCircuit(_)));
    }

    #[test]
    fn rejects_japanese_and_english_multi_attribute_conjunctions() {
        let cfg = ReflexConfig::default();
        let mut port_cand = sample_candidate();
        port_cand.subject = "AuroraCache".to_string();
        port_cand.attribute_key = "ポート番号".to_string();
        port_cand.normalized_value = "6380".to_string();
        port_cand.verbatim_span = "AuroraCacheのポート番号は6380です。".to_string();

        for multi_q in [
            "AuroraCacheのポート番号とタイムアウトは何ですか？",
            "AuroraCacheのポート番号やタイムアウトは何ですか？",
            "AuroraCacheのポート番号、タイムアウトは何ですか？",
            "What is the port, timeout of AuroraCache?",
            "What is the port/timeout of AuroraCache?",
        ] {
            let (dec, reason) = try_reflex_short_circuit_detailed(
                multi_q,
                std::slice::from_ref(&port_cand),
                &cfg,
            );
            assert_eq!(
                dec,
                ReflexDecision::FallbackToFrame,
                "multi-attribute query must fall back: {multi_q}"
            );
            assert_eq!(
                reason,
                Some(ReflexFallbackReason::NonSingleAttributeModality)
            );
        }
    }

    #[test]
    fn rejects_partial_subject_overlap_papua_new_guinea_vs_guinea() {
        let cfg = ReflexConfig::default();
        let mut guinea_cap = sample_candidate();
        guinea_cap.subject = "Guinea".to_string();
        guinea_cap.attribute_key = "capital".to_string();
        guinea_cap.attribute_kind = ReflexAttributeKind::Location;
        guinea_cap.verbatim_span = "Conakry is the capital of Guinea.".to_string();
        guinea_cap.normalized_value = "Conakry".to_string();

        let (dec, reason) = try_reflex_short_circuit_detailed(
            "What is the capital of Papua New Guinea?",
            std::slice::from_ref(&guinea_cap),
            &cfg,
        );
        assert_eq!(dec, ReflexDecision::FallbackToFrame);
        assert_eq!(reason, Some(ReflexFallbackReason::InterrogativeMismatch));

        let mut png_cap = guinea_cap;
        png_cap.fact_id = 109;
        png_cap.subject = "Papua New Guinea".to_string();
        png_cap.verbatim_span = "Port Moresby is the capital of Papua New Guinea.".to_string();
        png_cap.normalized_value = "Port Moresby".to_string();

        let dec_exact = try_reflex_short_circuit(
            "What is the capital of Papua New Guinea?",
            &[png_cap],
            &cfg,
        );
        match dec_exact {
            ReflexDecision::ShortCircuit(ans) => assert_eq!(ans.normalized_value, "Port Moresby"),
            ReflexDecision::FallbackToFrame => {
                panic!("expected exact Papua New Guinea match to short-circuit")
            }
        }
    }
}
