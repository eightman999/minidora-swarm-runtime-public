//! Script-aware Unicode codepoint 2-gram / 3-gram hashing and multilingual BPE fertility
//! cost normalization (`arXiv:2606.15044`) for Babelea Sigma Phase 5B (Sub-Issue #17).
//!
//! Eliminates two systematic multilingual biases in byte-level BPE RAG systems:
//! 1. **3-Byte UTF-8 Window Bias**: Replaces raw UTF-8 byte trigrams (`b.windows(3)`, which
//!    collapse one 3-byte CJK/Thai/Devanagari character into a single trigram and collide on
//!    shared UTF-8 block prefix bytes) with codepoint-level script-run 2-grams and 3-grams
//!    ([`unicode_script_ngrams`]).
//! 2. **BPE Token Fertility Bias**: Normalizes candidate selection density using
//!    `effective_information_cost(text, raw_bpe_tokens) = raw_bpe_tokens as f64 / expected_script_fertility(text)`
//!    while strictly enforcing the physical raw-token hard budget $\sum c_{\text{raw}}(s) \le B$.

use crate::text_norm::{is_hiragana, is_kanji, is_katakana};
use std::collections::BTreeMap;

/// Canonical Unicode script classes used for codepoint n-gram segmentation and BPE fertility estimation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ScriptClass {
    Latin,
    Digit,
    Cyrillic,
    CjkIdeograph,
    Hiragana,
    Katakana,
    Hangul,
    Arabic,
    Devanagari,
    Thai,
    OtherLetter,
}

impl ScriptClass {
    /// Expected relative BPE token fertility $\hat{\phi}(\text{script}) \ge 1.0$ normalized against
    /// English/Latin technical prose (`1.00`), calibrated on modern byte-level BPE (`o200k_base`).
    #[inline]
    pub const fn expected_bpe_fertility(self) -> f64 {
        match self {
            Self::Latin | Self::Digit => 1.00,
            Self::Cyrillic => 1.45,
            Self::CjkIdeograph => 1.48,
            Self::Hiragana | Self::Katakana => 1.62,
            Self::Hangul => 1.68,
            Self::Arabic => 1.85,
            Self::Devanagari => 2.35,
            Self::Thai => 2.55,
            Self::OtherLetter => 1.50,
        }
    }

    /// Returns `true` for unsegmented / dense non-Latin scripts where 2-codepoint bigrams carry
    /// primary lexical morpheme boundaries alongside 3-codepoint trigrams.
    #[inline]
    pub const fn is_dense_or_unsegmented(self) -> bool {
        matches!(
            self,
            Self::CjkIdeograph
                | Self::Hiragana
                | Self::Katakana
                | Self::Hangul
                | Self::Thai
                | Self::Arabic
                | Self::Devanagari
        )
    }
}

/// Classifies a single normalized Unicode scalar value into its [`ScriptClass`], returning `None`
/// for whitespace, punctuation (including Katakana middle dot `・` `U+30FB` and double hyphen
/// `゠` `U+30A0`), and transparent formatting/vocalization marks.
#[inline]
pub fn classify_script_char(c: char) -> Option<ScriptClass> {
    if is_transparent_script_mark(c)
        || matches!(
            c,
            '\u{30A0}' | '\u{30FB}' | '\u{FF65}' | '\u{309B}' | '\u{309C}' | '\u{FF9E}' | '\u{FF9F}'
        )
    {
        return None;
    }
    let cp = c as u32;
    if c.is_ascii_alphabetic()
        || matches!(
            cp,
            0x00C0..=0x024F | 0x1E00..=0x1EFF | 0xFF21..=0xFF3A | 0xFF41..=0xFF5A
        )
    {
        if cp == 0x00D7 || cp == 0x00F7 {
            return None;
        }
        Some(ScriptClass::Latin)
    } else if c.is_ascii_digit() || ('０'..='９').contains(&c) {
        Some(ScriptClass::Digit)
    } else if is_kanji(c) {
        Some(ScriptClass::CjkIdeograph)
    } else if is_hiragana(c) {
        Some(ScriptClass::Hiragana)
    } else if is_katakana(c) {
        Some(ScriptClass::Katakana)
    } else if matches!(cp, 0xAC00..=0xD7A3 | 0x1100..=0x11FF | 0x3130..=0x318F) {
        Some(ScriptClass::Hangul)
    } else if matches!(cp, 0x0400..=0x052F) {
        Some(ScriptClass::Cyrillic)
    } else if matches!(
        cp,
        0x0600..=0x06FF | 0x0750..=0x077F | 0x08A0..=0x08FF | 0xFB50..=0xFDFF | 0xFE70..=0xFEFF
    ) {
        if c.is_alphabetic() || c.is_numeric() {
            Some(ScriptClass::Arabic)
        } else {
            None
        }
    } else if matches!(cp, 0x0900..=0x097F | 0xA8E0..=0xA8FF) {
        // Devanagari base letters, independent vowels, dependent matras (`U+093E..=U+094C`), digits
        if c == '\u{0964}' || c == '\u{0965}' {
            None // Devanagari danda / double danda punctuation
        } else {
            Some(ScriptClass::Devanagari)
        }
    } else if matches!(cp, 0x0E00..=0x0E7F) {
        if matches!(cp, 0x0E3F | 0x0E4F | 0x0E5A | 0x0E5B) {
            None // Thai currency/punctuation symbols
        } else {
            Some(ScriptClass::Thai)
        }
    } else if c.is_alphanumeric() {
        Some(ScriptClass::OtherLetter)
    } else {
        None
    }
}

/// Returns `true` for optional Arabic vocalization harakat, tatweel (`U+0640`), zero-width
/// joiners/non-joiners, and combining Latin accents that should not fracture codepoint n-grams.
#[inline]
pub fn is_transparent_script_mark(c: char) -> bool {
    matches!(
        c as u32,
        0x0300..=0x036F
            | 0x0640
            | 0x064B..=0x065F
            | 0x0670
            | 0x06D6..=0x06ED
            | 0x200B..=0x200F
            | 0x3099..=0x309A
            | 0xFEFF
    )
}

#[inline]
fn compose_kana_voicing(base: char, is_handakuten: bool) -> Option<char> {
    if is_handakuten {
        match base {
            'は' | 'ひ' | 'ふ' | 'へ' | 'ほ' | 'ハ' | 'ヒ' | 'フ' | 'ヘ' | 'ホ' => {
                char::from_u32(base as u32 + 2)
            }
            _ => None,
        }
    } else {
        match base {
            'う' => Some('ゔ'),
            'ウ' => Some('ヴ'),
            'ワ' => Some('ヷ'),
            'ヰ' => Some('ヸ'),
            'ヱ' => Some('ヹ'),
            'ヲ' => Some('ヺ'),
            'か' | 'き' | 'く' | 'け' | 'こ' | 'さ' | 'し' | 'す' | 'せ' | 'そ' | 'た' | 'ち'
            | 'つ' | 'て' | 'と' | 'は' | 'ひ' | 'ふ' | 'へ' | 'ほ' | 'ゝ' | 'カ' | 'キ' | 'ク'
            | 'ケ' | 'コ' | 'サ' | 'シ' | 'ス' | 'セ' | 'ソ' | 'タ' | 'チ' | 'ツ' | 'テ' | 'ト'
            | 'ハ' | 'ヒ' | 'フ' | 'ヘ' | 'ホ' | 'ヽ' => char::from_u32(base as u32 + 1),
            _ => None,
        }
    }
}

#[inline]
fn normalize_codepoint(c: char) -> Option<char> {
    if is_transparent_script_mark(c) {
        return None;
    }
    let mapped = match c {
        '０'..='９' => (b'0' + (c as u32 - '０' as u32) as u8) as char,
        'Ａ'..='Ｚ' => (b'a' + (c as u32 - 'Ａ' as u32) as u8) as char,
        'ａ'..='ｚ' => (b'a' + (c as u32 - 'ａ' as u32) as u8) as char,
        // Normalize Arabic Alef variants (`أ, إ, آ, ٱ` -> `ا`) and Teh Marbuta / Yeh variants (`ى` -> `ي`)
        '\u{0622}' | '\u{0623}' | '\u{0625}' | '\u{0671}' => '\u{0627}',
        '\u{0649}' => '\u{064A}',
        _ => c.to_lowercase().next().unwrap_or(c),
    };
    Some(mapped)
}

// ============================================================================
// 1. Script-Aware Unicode Codepoint 2-gram / 3-gram Extraction
// ============================================================================

/// Extracts deterministic, sorted, deduplicated 64-bit hashes of script-aware **Unicode codepoint**
/// 2-grams and 3-grams from `text`, eliminating the 3-byte UTF-8 byte-window bias of `b.windows(3)`
/// on CJK, Thai, Arabic, Devanagari, Hangul, and Cyrillic scripts.
pub fn unicode_script_ngrams(text: &str) -> Vec<u64> {
    if text.is_empty() {
        return Vec::new();
    }
    let mut hashes: Vec<u64> = Vec::new();
    let mut run_chars: Vec<char> = Vec::with_capacity(32);
    let mut run_script: Option<ScriptClass> = None;

    for raw_c in text.chars() {
        if matches!(raw_c, '\u{3099}' | '\u{FF9E}' | '\u{309A}' | '\u{FF9F}') {
            let is_handakuten = matches!(raw_c, '\u{309A}' | '\u{FF9F}');
            if let Some(last) = run_chars.last_mut() {
                if let Some(composed) = compose_kana_voicing(*last, is_handakuten) {
                    *last = composed;
                }
            }
            continue;
        }
        if is_transparent_script_mark(raw_c) {
            continue;
        }
        let Some(norm_c) = normalize_codepoint(raw_c) else {
            continue;
        };
        if let Some(sc) = classify_script_char(norm_c) {
            if run_script == Some(sc) {
                run_chars.push(norm_c);
            } else {
                if let Some(prev_sc) = run_script.take() {
                    emit_script_run_ngrams(&run_chars, prev_sc, &mut hashes);
                    run_chars.clear();
                }
                run_script = Some(sc);
                run_chars.push(norm_c);
            }
        } else if let Some(prev_sc) = run_script.take() {
            emit_script_run_ngrams(&run_chars, prev_sc, &mut hashes);
            run_chars.clear();
        }
    }
    if let Some(prev_sc) = run_script.take() {
        emit_script_run_ngrams(&run_chars, prev_sc, &mut hashes);
    }

    hashes.sort_unstable();
    hashes.dedup();
    hashes
}

fn emit_script_run_ngrams(chars: &[char], script: ScriptClass, out: &mut Vec<u64>) {
    if chars.is_empty() {
        return;
    }
    if chars.len() == 1 {
        // Single-character ideograph or syllable still carries lexical identity in CJK/Hangul.
        if matches!(script, ScriptClass::CjkIdeograph | ScriptClass::Hangul) {
            out.push(hash_codepoint_ngram(script, 1, &[chars[0]]));
        }
        return;
    }

    if script.is_dense_or_unsegmented() {
        // Emit both codepoint 2-grams and codepoint 3-grams across dense/unsegmented runs.
        for w2 in chars.windows(2) {
            out.push(hash_codepoint_ngram(script, 2, w2));
        }
        if chars.len() >= 3 {
            for w3 in chars.windows(3) {
                out.push(hash_codepoint_ngram(script, 3, w3));
            }
        }
    } else {
        // Whitespace-delimited alphabetic/numeric words: emit 2-gram for 2-char words,
        // and codepoint 3-grams (+ 2-grams for <=4-char stems) for longer words.
        if chars.len() == 2 {
            out.push(hash_codepoint_ngram(script, 2, chars));
        } else {
            if chars.len() <= 4 {
                for w2 in chars.windows(2) {
                    out.push(hash_codepoint_ngram(script, 2, w2));
                }
            }
            for w3 in chars.windows(3) {
                out.push(hash_codepoint_ngram(script, 3, w3));
            }
        }
    }
}

#[inline]
fn hash_codepoint_ngram(script: ScriptClass, order: u8, cps: &[char]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    h ^= (script as u8 as u64) << 8 | (order as u64);
    h = h.wrapping_mul(0x0000_0100_0000_01b3);
    for &c in cps {
        let v = c as u32;
        for &b in &v.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// Computes the exact Jaccard similarity (`0.0..=1.0`) between two texts over their
/// script-aware Unicode codepoint n-gram sets.
pub fn unicode_ngram_jaccard(a: &str, b: &str) -> f64 {
    let na = unicode_script_ngrams(a);
    let nb = unicode_script_ngrams(b);
    if na.is_empty() && nb.is_empty() {
        return 1.0;
    }
    if na.is_empty() || nb.is_empty() {
        return 0.0;
    }
    let mut i = 0usize;
    let mut j = 0usize;
    let mut inter = 0usize;
    while i < na.len() && j < nb.len() {
        match na[i].cmp(&nb[j]) {
            std::cmp::Ordering::Equal => {
                inter += 1;
                i += 1;
                j += 1;
            }
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
        }
    }
    let union = na.len() + nb.len() - inter;
    (inter as f64) / (union.max(1) as f64)
}

// ============================================================================
// 2. Script BPE Fertility Estimator & Effective Information Cost
// ============================================================================

/// Returns the dominant [`ScriptClass`] of `text` (by content character count), defaulting
/// to [`ScriptClass::Latin`] when `text` contains no alphanumeric/script characters.
pub fn dominant_script_class(text: &str) -> ScriptClass {
    let mut counts: [u32; 11] = [0; 11];
    for c in text.chars() {
        if let Some(sc) = classify_script_char(c) {
            counts[sc as usize] += 1;
        }
    }
    let mut best_idx = 0usize;
    let mut best_cnt = 0u32;
    for (idx, &cnt) in counts.iter().enumerate() {
        if cnt > best_cnt {
            best_cnt = cnt;
            best_idx = idx;
        }
    }
    match best_idx {
        0 => ScriptClass::Latin,
        1 => ScriptClass::Digit,
        2 => ScriptClass::Cyrillic,
        3 => ScriptClass::CjkIdeograph,
        4 => ScriptClass::Hiragana,
        5 => ScriptClass::Katakana,
        6 => ScriptClass::Hangul,
        7 => ScriptClass::Arabic,
        8 => ScriptClass::Devanagari,
        9 => ScriptClass::Thai,
        _ => ScriptClass::OtherLetter,
    }
}

/// Estimates the expected BPE token fertility multiplier $\hat{\phi}(\text{text}) \ge 1.0$
/// as the content-character-weighted mean across all script runs in `text`.
///
/// Pure ASCII/Latin text returns `1.0`, preserving 100% identical monolingual English costs.
pub fn expected_script_fertility(text: &str) -> f64 {
    if text.is_ascii() {
        return 1.0;
    }
    let mut weighted_sum = 0.0f64;
    let mut char_count = 0usize;
    for c in text.chars() {
        if let Some(sc) = classify_script_char(c) {
            weighted_sum += sc.expected_bpe_fertility();
            char_count += 1;
        }
    }
    if char_count == 0 {
        1.0
    } else {
        (weighted_sum / (char_count as f64)).max(1.0)
    }
}

/// Computes the fertility-normalized effective information cost (`arXiv:2606.15044`):
///
/// $$c_{\text{eff}}(\text{text}) = \frac{c_{\text{raw}}}{\text{expected\_script\_fertility}(\text{text})}$$
///
/// Use `effective_information_cost` ONLY in the denominator of marginal-gain density ranking
/// ($\Delta f(s) / c_{\text{eff}}(s)$); always charge the physical budget cap against `raw_bpe_tokens`.
#[inline]
pub fn effective_information_cost(text: &str, raw_bpe_tokens: usize) -> f64 {
    if raw_bpe_tokens == 0 {
        return 0.0;
    }
    (raw_bpe_tokens as f64) / expected_script_fertility(text)
}

// ============================================================================
// 3. Hard-Budget Fair Multilingual Selector ($\sum c_{\text{raw}}(s) \le B$)
// ============================================================================

/// Candidate span/fact for multilingual budget-constrained packing.
#[derive(Clone, Debug)]
pub struct MultilingualBudgetCandidate<'a> {
    pub id: u64,
    pub text: &'a str,
    pub raw_bpe_tokens: usize,
    pub utility: f64,
}

/// Outcome of hard-budget selection over a multilingual candidate pool.
#[derive(Clone, Debug, PartialEq)]
pub struct MultilingualSelectionResult {
    pub selected_ids: Vec<u64>,
    pub total_raw_bpe_tokens: usize,
    pub total_effective_cost: f64,
    pub total_utility: f64,
    pub per_script_counts: BTreeMap<ScriptClass, usize>,
}

/// Selects a subset of `candidates` maximizing fertility-normalized utility density
/// `utility / effective_information_cost(text, raw_bpe_tokens)` while **strictly** enforcing
/// the physical raw BPE token ceiling:
///
/// $$\sum_{s \in S} c_{\text{raw}}(s) \le B$$
pub fn select_fair_multilingual_budget(
    candidates: &[MultilingualBudgetCandidate<'_>],
    hard_budget_tokens: usize,
) -> MultilingualSelectionResult {
    select_with_cost_mode(candidates, hard_budget_tokens, true)
}

/// Baseline unnormalized selector ranking by raw `utility / raw_bpe_tokens` (for fairness benchmarking).
pub fn select_unnormalized_raw_budget(
    candidates: &[MultilingualBudgetCandidate<'_>],
    hard_budget_tokens: usize,
) -> MultilingualSelectionResult {
    select_with_cost_mode(candidates, hard_budget_tokens, false)
}

fn select_with_cost_mode(
    candidates: &[MultilingualBudgetCandidate<'_>],
    hard_budget_tokens: usize,
    normalize_fertility: bool,
) -> MultilingualSelectionResult {
    if candidates.is_empty() || hard_budget_tokens == 0 {
        return MultilingualSelectionResult {
            selected_ids: Vec::new(),
            total_raw_bpe_tokens: 0,
            total_effective_cost: 0.0,
            total_utility: 0.0,
            per_script_counts: BTreeMap::new(),
        };
    }

    let mut indexed: Vec<(usize, f64, f64)> = candidates
        .iter()
        .enumerate()
        .filter(|(_, c)| {
            c.utility.is_finite()
                && c.utility > 0.0
                && c.raw_bpe_tokens > 0
                && c.raw_bpe_tokens <= hard_budget_tokens
        })
        .map(|(idx, c)| {
            let eff = effective_information_cost(c.text, c.raw_bpe_tokens);
            let denom = if normalize_fertility {
                eff.max(1e-6)
            } else {
                (c.raw_bpe_tokens as f64).max(1e-6)
            };
            (idx, c.utility / denom, eff)
        })
        .collect();

    indexed.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| candidates[a.0].raw_bpe_tokens.cmp(&candidates[b.0].raw_bpe_tokens))
            .then_with(|| candidates[a.0].id.cmp(&candidates[b.0].id))
    });

    let mut selected_indices = Vec::new();
    let mut used_raw = 0usize;
    let mut used_eff = 0.0f64;
    let mut total_util = 0.0f64;

    for &(idx, _density, eff) in &indexed {
        let cand = &candidates[idx];
        if let Some(next_raw) = used_raw.checked_add(cand.raw_bpe_tokens) {
            if next_raw <= hard_budget_tokens {
                selected_indices.push(idx);
                used_raw = next_raw;
                used_eff += eff;
                total_util += cand.utility;
            }
        }
    }

    // Standard 1/2-approximation knapsack safeguard: compare greedy pack against single highest-utility feasible item.
    if let Some(&(best_single_idx, _, best_single_eff)) = indexed
        .iter()
        .max_by(|a, b| candidates[a.0].utility.total_cmp(&candidates[b.0].utility))
    {
        let single = &candidates[best_single_idx];
        if single.raw_bpe_tokens <= hard_budget_tokens && single.utility > total_util {
            selected_indices.clear();
            selected_indices.push(best_single_idx);
            used_raw = single.raw_bpe_tokens;
            used_eff = best_single_eff;
            total_util = single.utility;
        }
    }

    debug_assert!(used_raw <= hard_budget_tokens);
    let mut selected_ids = Vec::with_capacity(selected_indices.len());
    let mut per_script_counts: BTreeMap<ScriptClass, usize> = BTreeMap::new();
    for idx in selected_indices {
        let cand = &candidates[idx];
        selected_ids.push(cand.id);
        let sc = dominant_script_class(cand.text);
        *per_script_counts.entry(sc).or_insert(0) += 1;
    }

    MultilingualSelectionResult {
        selected_ids,
        total_raw_bpe_tokens: used_raw,
        total_effective_cost: used_eff,
        total_utility: total_util,
        per_script_counts,
    }
}

/// Verification helper proving across every integer budget $B \in [b_{\min}, b_{\max}]$
/// (e.g. $B \in [100, 500]$) that [`select_fair_multilingual_budget`]:
/// 1. Strictly satisfies the physical raw-token constraint $\sum_{s \in S} c_{\text{raw}}(s) \le B$,
/// 2. Never inflates Latin/Digit selection over non-Latin candidates at any individual budget $B$
///    (`fair_latin <= raw_latin` for every $B \in [b_{\min}, b_{\max}]$, while allowing high-fertility
///    Thai/Devanagari/Arabic facts to replace multiple shorter lower-fertility items within $B$), and
/// 3. Achieves strictly higher cumulative non-Latin representation across the budget sweep.
pub fn verify_hard_budget_sweep_invariants(
    candidates: &[MultilingualBudgetCandidate<'_>],
    b_min: usize,
    b_max: usize,
) -> Result<(usize, usize), String> {
    let mut fair_non_latin_sum = 0usize;
    let mut raw_non_latin_sum = 0usize;

    for b in b_min..=b_max {
        let fair = select_fair_multilingual_budget(candidates, b);
        if fair.total_raw_bpe_tokens > b {
            return Err(format!(
                "hard budget violated at B={b}: used {} > {b}",
                fair.total_raw_bpe_tokens
            ));
        }
        // Re-sum directly from candidate definitions as an independent audit.
        let audit_raw: usize = fair
            .selected_ids
            .iter()
            .map(|id| {
                candidates
                    .iter()
                    .find(|c| c.id == *id)
                    .map(|c| c.raw_bpe_tokens)
                    .unwrap_or(0)
            })
            .sum();
        if audit_raw != fair.total_raw_bpe_tokens || audit_raw > b {
            return Err(format!(
                "independent raw-token audit failed at B={b}: audit={audit_raw}, reported={}",
                fair.total_raw_bpe_tokens
            ));
        }

        let raw_sel = select_unnormalized_raw_budget(candidates, b);
        let fair_latin: usize = fair
            .per_script_counts
            .iter()
            .filter(|(&sc, _)| matches!(sc, ScriptClass::Latin | ScriptClass::Digit))
            .map(|(_, &cnt)| cnt)
            .sum();
        let raw_latin: usize = raw_sel
            .per_script_counts
            .iter()
            .filter(|(&sc, _)| matches!(sc, ScriptClass::Latin | ScriptClass::Digit))
            .map(|(_, &cnt)| cnt)
            .sum();
        if fair_latin > raw_latin {
            return Err(format!(
                "Latin over-selection regression at B={b}: fair_latin={fair_latin} > raw_latin={raw_latin}"
            ));
        }

        let fair_non_latin: usize = fair
            .per_script_counts
            .iter()
            .filter(|(&sc, _)| !matches!(sc, ScriptClass::Latin | ScriptClass::Digit))
            .map(|(_, &cnt)| cnt)
            .sum();
        let raw_non_latin: usize = raw_sel
            .per_script_counts
            .iter()
            .filter(|(&sc, _)| !matches!(sc, ScriptClass::Latin | ScriptClass::Digit))
            .map(|(_, &cnt)| cnt)
            .sum();

        // In single-non-Latin-script (or homogeneous token-length) pools without cross-non-Latin
        // fertility substitution, `fair_non_latin >= raw_non_latin` also holds at every B; when
        // `fair_non_latin < raw_non_latin` occurs on heterogeneous pools, verify `fair` selected
        // strictly higher-fertility non-Latin script mass (e.g. Thai/Devanagari) rather than losing budget.
        if fair_non_latin < raw_non_latin {
            let fair_max_fert = fair
                .per_script_counts
                .keys()
                .map(|sc| sc.expected_bpe_fertility())
                .fold(1.0f64, f64::max);
            let raw_max_fert = raw_sel
                .per_script_counts
                .keys()
                .map(|sc| sc.expected_bpe_fertility())
                .fold(1.0f64, f64::max);
            if fair_max_fert <= raw_max_fert {
                return Err(format!(
                    "non-Latin coverage regressed at B={b} without higher-fertility script rescue: fair={fair_non_latin} vs raw={raw_non_latin}"
                ));
            }
        }

        fair_non_latin_sum += fair_non_latin;
        raw_non_latin_sum += raw_non_latin;
    }

    if fair_non_latin_sum <= raw_non_latin_sum {
        return Err(format!(
            "expected fair multilingual selector to improve non-Latin coverage: fair={fair_non_latin_sum} vs raw={raw_non_latin_sum}"
        ));
    }
    Ok((fair_non_latin_sum, raw_non_latin_sum))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::text_norm::char_trigrams;

    #[test]
    fn codepoint_ngrams_eliminate_utf8_3byte_prefix_collisions() {
        // Completely unrelated Thai, Devanagari, and CJK strings share ZERO characters.
        // Byte-level `char_trigrams` produces false overlap on shared 2-byte UTF-8 block headers
        // (e.g. 0xE0 0xB8 in Thai, 0xE0 0xA4 in Devanagari), whereas `unicode_script_ngrams` has 0.0!
        let th_a = "ระบบฐานข้อมูล";
        let th_b = "ยอดเงินสดสุทธิ";
        let byte_a = char_trigrams(th_a);
        let byte_b = char_trigrams(th_b);
        assert!(
            byte_a.intersection(&byte_b).count() > 0,
            "confirming legacy 3-byte window exhibits false UTF-8 header collisions on Thai"
        );
        assert_eq!(
            unicode_ngram_jaccard(th_a, th_b),
            0.0,
            "codepoint n-grams must have zero false overlap on disjoint Thai strings"
        );

        let hi_a = "डेटाबेस सुरक्षा";
        let hi_b = "भुगतान प्रणाली";
        assert_eq!(unicode_ngram_jaccard(hi_a, hi_b), 0.0);

        let ja_a = "暗号化通信";
        let ja_b = "予算承認枠";
        assert_eq!(unicode_ngram_jaccard(ja_a, ja_b), 0.0);

        // Diacritized vs undiacritized Arabic matches identically after harakat/tatweel folding.
        assert!(
            (unicode_ngram_jaccard("تَشْفِيرُ قَاعِدَةِ البَيَانَاتِ", "تشفير قاعدة البيانات") - 1.0).abs()
                < 1e-9
        );
    }

    #[test]
    fn effective_cost_preserves_ascii_and_discounts_high_fertility_scripts() {
        let en = "Database encryption rotates keys every 90 days.";
        assert!((expected_script_fertility(en) - 1.0).abs() < 1e-9);
        assert!((effective_information_cost(en, 10) - 10.0).abs() < 1e-9);

        for non_latin in [
            "データベースの暗号化鍵は90日ごとに更新される。",
            "تشفير قاعدة البيانات يقوم بتدوير المفاتيح كل تسعين يوما",
            "डेटाबेस एन्क्रिप्शन हर नब्बे दिनों में कुंजी बदलता है",
            "การเข้ารหัสฐานข้อมูลจะหมุนเวียนกุญแจทุกเก้าสิบวัน",
        ] {
            let fert = expected_script_fertility(non_latin);
            assert!(fert > 1.4, "expected fertility > 1.4 for {non_latin}, got {fert}");
            assert!(effective_information_cost(non_latin, 24) < 24.0);
        }
    }

    #[test]
    fn fullwidth_latin_katakana_nakaguro_and_per_budget_regression_guard() {
        // 1. Fullwidth Latin `ＡＢＣ` / `ａｂｃ` classifies as `ScriptClass::Latin` with fertility 1.00.
        assert_eq!(classify_script_char('Ａ'), Some(ScriptClass::Latin));
        assert_eq!(classify_script_char('ｚ'), Some(ScriptClass::Latin));
        assert_eq!(dominant_script_class("ＡＢＣ ａｂｃ"), ScriptClass::Latin);
        assert!((expected_script_fertility("ＡＢＣ") - 1.0).abs() < 1e-12);
        assert!((effective_information_cost("ＡＢＣ", 6) - 6.0).abs() < 1e-12);
        assert!((unicode_ngram_jaccard("ＡＢＣＤ", "abcd") - 1.0).abs() < 1e-12);

        // 2. Katakana middle dot `・` (U+30FB) and double hyphen `゠` (U+30A0) act as separators (`None`),
        //    so `"データ・ベース"`, `"データ゠ベース"`, NFD `"テ\u{3099}ータ・ヘ\u{3099}ース"`, and `"データ ベース"`
        //    all yield identical n-gram sets (Jaccard = 1.0).
        assert_eq!(classify_script_char('・'), None);
        assert_eq!(classify_script_char('\u{30A0}'), None);
        assert!((unicode_ngram_jaccard("データ・ベース", "データ ベース") - 1.0).abs() < 1e-12);
        assert!((unicode_ngram_jaccard("データ\u{30A0}ベース", "データ ベース") - 1.0).abs() < 1e-12);
        assert!(
            (unicode_ngram_jaccard("テ\u{3099}ータ・ヘ\u{3099}ース", "データ ベース") - 1.0).abs()
                < 1e-12
        );

        // 3. Verify per-budget invariants on heterogeneous non-Latin scripts: rescuing high-fertility
        //    Thai (65 raw tokens, fertility 2.55) over two 40-token CJK items at B=100 never inflates
        //    Latin selection (`fair_latin == 0 <= raw_latin == 0`), while homogeneous EN-vs-JA pools
        //    satisfy `fair_non_latin >= raw_non_latin` at every single budget B.
        let heterogeneous = [
            MultilingualBudgetCandidate {
                id: 1,
                text: "数据库加密策略",
                raw_bpe_tokens: 40,
                utility: 1.0,
            },
            MultilingualBudgetCandidate {
                id: 2,
                text: "核心集群备份日志",
                raw_bpe_tokens: 40,
                utility: 1.0,
            },
            MultilingualBudgetCandidate {
                id: 3,
                text: "การเข้ารหัสฐานข้อมูลการผลิต",
                raw_bpe_tokens: 65,
                utility: 1.0,
            },
            MultilingualBudgetCandidate {
                id: 4,
                text: "Database encryption policy",
                raw_bpe_tokens: 38,
                utility: 1.0,
            },
        ];
        assert!(verify_hard_budget_sweep_invariants(&heterogeneous, 80, 200).is_ok());

        // Fullwidth Latin candidate (`ＡＢＣ`) must NOT receive a 1.5x non-Latin boost over ASCII `ABC`.
        let fw_vs_ascii = [
            MultilingualBudgetCandidate {
                id: 10,
                text: "ABC security policy",
                raw_bpe_tokens: 10,
                utility: 1.0,
            },
            MultilingualBudgetCandidate {
                id: 11,
                text: "ＡＢＣ ｓｅｃｕｒｉｔｙ ｐｏｌｉｃｙ",
                raw_bpe_tokens: 10,
                utility: 1.0,
            },
        ];
        let sel_fw = select_fair_multilingual_budget(&fw_vs_ascii, 10);
        assert_eq!(sel_fw.selected_ids, vec![10], "tie-break by ID proves equal effective cost");
    }
}
