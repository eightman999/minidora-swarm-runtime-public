//! Bounded compaction-time Positive PMI co-occurrence sketch and `TAG_PPMI_CSR = 16`
//! zero-allocation PRF association CSR for Babelea Sigma Phase 5B (Sub-Issue #16).
//!
//! Accumulates intra-span, adjacent-sentence, and parenthetical bilingual/acronym
//! co-occurrences (e.g. `自己回帰 (Autoregressive)`, `状態空間モデル (SSM)`) across
//! 24-bit lexical term IDs and [`ConceptId`]s within a strictly bounded flat open-addressed
//! Misra-Gries decay table (`<= 16 MiB`), emitting Top-16 quantized Positive PMI rows
//! (`(assoc_id_u24, weight_q8)`, max 64 bytes/term) with streaming merge (`merge_ppmi_sketches`)
//! and $O(1)$ zero-allocation query expansion (`expand_query_terms`).

use crate::reasoning::concept_csr::{ConceptId, ConceptPivotFst, CONCEPT_ID_MAX};
use crate::text_norm::{is_hiragana, is_jp_stop_bigram, is_kanji, is_katakana, is_stopword, light_stem};
use std::collections::BTreeMap;
use std::fmt;
use std::mem::size_of;

/// `.bpack` Sigma section tag for the quantized Top-16 Positive PMI association CSR.
pub const TAG_PPMI_CSR: u32 = 16;

/// Hard upper bound (`16 MiB`) on [`BoundedPpmiSketch`] heap footprint.
pub const MAX_PPMI_SKETCH_BYTES: usize = 16 * 1024 * 1024;

/// Minimum allowed sketch memory budget (`16 KiB`).
pub const MIN_PPMI_SKETCH_BYTES: usize = 16 * 1024;

/// Default sketch memory budget (`4 MiB`, configurable up to `16 MiB`).
pub const DEFAULT_PPMI_SKETCH_BYTES: usize = 4 * 1024 * 1024;

/// Maximum number of associated entries emitted per term in `TAG_PPMI_CSR`.
pub const PPMI_TOP_K: usize = 16;

/// Maximum serialized association row footprint per term (`16 * 4 = 64` bytes).
pub const MAX_PPMI_ROW_BYTES: usize = PPMI_TOP_K * 4;

/// Bit 23 (`0x0080_0000`) distinguishes [`ConceptId`] pivots from lexical/phrase IDs
/// inside the shared 24-bit `assoc_id_u24` namespace (`0x0000_0001..=0x00FF_FFFF`).
pub const ASSOC_CONCEPT_BIT_U24: u32 = 0x0080_0000;

const ASSOC_PAYLOAD_MASK_U23: u32 = 0x007F_FFFF;
const PPMI_MAGIC: [u8; 4] = *b"BPPM";
const PPMI_VERSION: u32 = 1;
const EMPTY_HASH_SLOT: u32 = u32::MAX;

/// Fixed-point Q4 co-occurrence increment for terms appearing inside the same span.
const INTRA_SPAN_WEIGHT_Q4: u32 = 16;

/// Fixed-point Q4 co-occurrence increment across adjacent sentence boundaries (`0.5x`).
const ADJACENT_SPAN_WEIGHT_Q4: u32 = 8;

/// Amplified fixed-point Q4 increment (`6.0x`) for explicit parenthetical appositions
/// (`自己回帰 (Autoregressive)`, `State Space Model (SSM)`).
const PARENTHETICAL_APPOSITION_WEIGHT_Q4: u32 = 96;

/// Upper PPMI saturation ceiling mapped to `weight_q8 = 255`.
const MAX_PPMI_LOG_CEILING: f64 = 8.0;

/// Quantized 4-byte Positive PMI association entry (`24-bit ID + 8-bit quantized weight`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PpmiAssocEntry {
    pub assoc_id_u24: u32,
    pub weight_q8: u8,
}

impl PpmiAssocEntry {
    #[inline]
    pub const fn new(assoc_id_u24: u32, weight_q8: u8) -> Self {
        Self {
            assoc_id_u24: assoc_id_u24 & CONCEPT_ID_MAX,
            weight_q8,
        }
    }

    /// Encodes this entry into its exact 4-byte wire representation `[id_lo, id_mid, id_hi, weight_q8]`.
    #[inline]
    pub const fn to_wire_bytes(self) -> [u8; 4] {
        let id = self.assoc_id_u24 & CONCEPT_ID_MAX;
        [
            id as u8,
            (id >> 8) as u8,
            (id >> 16) as u8,
            self.weight_q8,
        ]
    }

    /// Decodes a 4-byte wire representation into a [`PpmiAssocEntry`].
    #[inline]
    pub const fn from_wire_bytes(b: [u8; 4]) -> Self {
        let id = (b[0] as u32) | ((b[1] as u32) << 8) | ((b[2] as u32) << 16);
        Self {
            assoc_id_u24: id,
            weight_q8: b[3],
        }
    }

    /// Dequantizes `weight_q8` (`1..=255`) back to an approximate Positive PMI score in `(0.0, 8.0]`.
    #[inline]
    pub fn ppmi_f32(self) -> f32 {
        (self.weight_q8 as f32 / 255.0) * (MAX_PPMI_LOG_CEILING as f32)
    }

    /// Returns `true` iff this 24-bit association ID encodes a [`ConceptId`].
    #[inline]
    pub const fn is_concept(self) -> bool {
        (self.assoc_id_u24 & ASSOC_CONCEPT_BIT_U24) != 0
    }
}

/// Deserialization error for `TAG_PPMI_CSR = 16`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PpmiCsrError {
    InvalidMagic,
    UnsupportedVersion(u32),
    UnexpectedTag(u32),
    TruncatedInput,
    ChecksumMismatch,
    RowExceedsTop16(u8),
    CorruptDictionary(&'static str),
}

impl fmt::Display for PpmiCsrError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMagic => write!(f, "invalid PPMI CSR magic"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported PPMI CSR version {v}"),
            Self::UnexpectedTag(t) => write!(f, "unexpected section tag {t} (expected {TAG_PPMI_CSR})"),
            Self::TruncatedInput => write!(f, "truncated PPMI CSR binary payload"),
            Self::ChecksumMismatch => write!(f, "PPMI CSR checksum mismatch"),
            Self::RowExceedsTop16(n) => write!(f, "PPMI row length {n} exceeds Top-16 (64B) limit"),
            Self::CorruptDictionary(msg) => write!(f, "corrupt PPMI CSR dictionary: {msg}"),
        }
    }
}

impl std::error::Error for PpmiCsrError {}

// ============================================================================
// 24-bit Unified Association ID Helpers (Lexical / BPE / Phrase / ConceptId)
// ============================================================================

/// Hashes a normalized surface term or phrase into a non-zero 23-bit lexical association ID
/// (`0x00_0001..=0x7F_FFFF`, with bit 23 = `0`).
#[inline]
pub fn term_assoc_id_u24(normalized_term: &str) -> u32 {
    let h = fnv1a64(normalized_term.as_bytes());
    let folded = ((h ^ (h >> 23) ^ (h >> 46)) as u32) & ASSOC_PAYLOAD_MASK_U23;
    if folded == 0 {
        1
    } else {
        folded
    }
}

/// Maps a raw BPE `TokenId` (`u32`) into a non-zero 23-bit lexical association ID (`bit 23 = 0`)
/// without decoding tokens back to UTF-8 strings (zero re-tokenization during K-way merge).
#[inline]
pub fn bpe_token_assoc_id_u24(token_id: u32) -> u32 {
    let mut x = token_id.wrapping_mul(0x9E37_79B9);
    x ^= x >> 15;
    let folded = x & ASSOC_PAYLOAD_MASK_U23;
    if folded == 0 {
        1
    } else {
        folded
    }
}

/// Maps a [`ConceptId`] into the upper half of the 24-bit association namespace (`bit 23 = 1`).
#[inline]
pub const fn concept_assoc_id_u24(concept_id: ConceptId) -> u32 {
    ASSOC_CONCEPT_BIT_U24 | (concept_id.raw() & ASSOC_PAYLOAD_MASK_U23)
}

/// Extracts high-information 24-bit lexical, CJK compound, acronym (including 2-character
/// lowercase query acronyms such as `"db"` matching indexed `"DB"`), and optional [`ConceptId`]
/// association IDs from `text` in a single pass.
pub fn extract_ppmi_term_ids(text: &str, fst: Option<&ConceptPivotFst>) -> Vec<u32> {
    let mut ids = Vec::new();
    collect_lexical_term_ids(text, true, &mut ids);
    if let Some(concept_fst) = fst {
        for m in concept_fst.resolve_text_concepts(text) {
            push_unique_u24(&mut ids, concept_assoc_id_u24(m.concept_id));
        }
    }
    ids
}

fn extract_doc_span_term_ids(text: &str, fst: Option<&ConceptPivotFst>) -> Vec<u32> {
    let mut ids = Vec::new();
    collect_lexical_term_ids(text, false, &mut ids);
    if let Some(concept_fst) = fst {
        for m in concept_fst.resolve_text_concepts(text) {
            push_unique_u24(&mut ids, concept_assoc_id_u24(m.concept_id));
        }
    }
    ids
}

#[inline]
fn is_short_2char_stopword(low: &str) -> bool {
    is_stopword(low)
        || matches!(
            low,
            "am" | "de" | "la" | "le" | "du" | "au" | "et" | "ou" | "un" | "el" | "en"
        )
}

fn collect_lexical_term_ids(text: &str, preserve_short_acronyms: bool, out: &mut Vec<u32>) {
    let mut idx = 0usize;
    while idx < text.len() {
        let ch = text[idx..].chars().next().unwrap();
        if ch.is_ascii_alphanumeric() {
            let start = idx;
            let mut end = idx + 1;
            while end < text.len() && text.as_bytes()[end].is_ascii_alphanumeric() {
                end += 1;
            }
            let raw = &text[start..end];
            let all_digits = raw.bytes().all(|b| b.is_ascii_digit());
            let is_upper_acr = raw.len() >= 2
                && raw.len() <= 8
                && raw.bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
                && raw.bytes().any(|b| b.is_ascii_uppercase());
            let low = raw.to_ascii_lowercase();
            let is_vowelless_acr = (3..=5).contains(&low.len())
                && !all_digits
                && !low
                    .bytes()
                    .any(|b| matches!(b, b'a' | b'e' | b'i' | b'o' | b'u' | b'y'));
            if is_upper_acr
                || is_vowelless_acr
                || (preserve_short_acronyms
                    && low.len() == 2
                    && !all_digits
                    && !is_short_2char_stopword(&low))
            {
                push_unique_u24(out, term_assoc_id_u24(&low));
            } else if low.len() >= 3 && !is_stopword(&low) && !all_digits {
                let stem = light_stem(&low);
                if stem.len() >= 2 {
                    push_unique_u24(out, term_assoc_id_u24(&stem));
                }
            }
            idx = end;
        } else if is_kanji(ch) || is_katakana(ch) {
            let is_kata = is_katakana(ch);
            let start = idx;
            let mut end = idx + ch.len_utf8();
            let mut chars = vec![ch];
            while end < text.len() {
                let nc = text[end..].chars().next().unwrap();
                let same = if is_kata {
                    is_katakana(nc)
                } else {
                    is_kanji(nc)
                };
                if same {
                    chars.push(nc);
                    end += nc.len_utf8();
                } else {
                    break;
                }
            }
            let whole = &text[start..end];
            if (2..=10).contains(&chars.len()) && !is_jp_stop_bigram(whole) {
                push_unique_u24(out, term_assoc_id_u24(whole));
            }
            if chars.len() >= 3 {
                for w in chars.windows(2) {
                    let mut bg = String::with_capacity(6);
                    bg.push(w[0]);
                    bg.push(w[1]);
                    if !is_jp_stop_bigram(&bg) {
                        push_unique_u24(out, term_assoc_id_u24(&bg));
                    }
                }
            }
            idx = end;
        } else if ch.is_alphabetic() && !is_hiragana(ch) {
            let start = idx;
            let mut end = idx + ch.len_utf8();
            while end < text.len() {
                let nc = text[end..].chars().next().unwrap();
                if nc.is_alphabetic() && !is_kanji(nc) && !is_katakana(nc) && !is_hiragana(nc) {
                    end += nc.len_utf8();
                } else {
                    break;
                }
            }
            let low = text[start..end].to_lowercase();
            if low.chars().count() >= 2 && !is_stopword(&low) {
                push_unique_u24(out, term_assoc_id_u24(&low));
            }
            idx = end;
        } else {
            idx += ch.len_utf8();
        }
    }
}

/// Discovers bilingual parenthetical appositions (`自己回帰 (Autoregressive)`,
/// `自己回帰（Autoregressive）`) and inline acronym definitions (`State Space Model (SSM)`,
/// `状態空間モデル (SSM)`), returning `(head_ids, gloss_ids)` pairs for high-salience binding.
pub fn extract_parenthetical_pairs(text: &str) -> Vec<(Vec<u32>, Vec<u32>)> {
    let mut pairs = Vec::new();
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let mut i = 0usize;
    while i < chars.len() {
        let (open_byte, ch) = chars[i];
        let close_target = match ch {
            '(' => Some(')'),
            '（' => Some('）'),
            '【' => Some('】'),
            _ => None,
        };
        let Some(close_ch) = close_target else {
            i += 1;
            continue;
        };
        let mut close_idx = None;
        for (j, &(_, c)) in chars.iter().enumerate().skip(i + 1) {
            if c == close_ch {
                close_idx = Some(j);
                break;
            }
            if matches!(c, '(' | '（' | '【' | '\n') || j - i > 64 {
                break;
            }
        }
        let Some(cj) = close_idx else {
            i += 1;
            continue;
        };
        let inner_start = open_byte + ch.len_utf8();
        let inner_end = chars[cj].0;
        let inner = text[inner_start..inner_end].trim();
        if !inner.is_empty() {
            let head_slice = extract_appositive_head_before(&text[..open_byte], inner);
            if !head_slice.is_empty() {
                let mut head_ids = Vec::new();
                collect_lexical_term_ids(head_slice, true, &mut head_ids);
                // If the head is a multi-word phrase for an acronym (e.g. "State Space Model" -> "SSM"),
                // also emit the joined multi-word phrase ID if needed alongside its content stems.
                let mut gloss_ids = Vec::new();
                collect_lexical_term_ids(inner, true, &mut gloss_ids);
                if !head_ids.is_empty() && !gloss_ids.is_empty() {
                    pairs.push((head_ids, gloss_ids));
                }
            }
        }
        i = cj + 1;
    }
    pairs
}

fn extract_appositive_head_before<'a>(prefix: &'a str, inner: &str) -> &'a str {
    let trimmed = prefix.trim_end();
    if trimmed.is_empty() {
        return "";
    }
    let is_ascii_acr = inner.len() >= 2
        && inner.len() <= 6
        && inner.bytes().all(|b| b.is_ascii_uppercase() || b.is_ascii_digit())
        && inner.bytes().any(|b| b.is_ascii_uppercase());

    // Check if the trailing characters of `trimmed` are CJK/Katakana: take the trailing contiguous
    // Kanji+Katakana span (up to 12 chars), stopping at Japanese particles/punctuation.
    if let Some(last_c) = trimmed.chars().next_back() {
        if is_kanji(last_c) || is_katakana(last_c) {
            let mut start_byte = trimmed.len();
            let mut count = 0usize;
            for (b_idx, c) in trimmed.char_indices().rev() {
                if (is_kanji(c) || is_katakana(c)) && count < 12 {
                    start_byte = b_idx;
                    count += 1;
                } else {
                    break;
                }
            }
            return &trimmed[start_byte..];
        }
    }

    // Otherwise take up to N trailing whitespace-separated words (matching acronym length if acronym, else up to 3 words).
    let max_words = if is_ascii_acr {
        inner.len().clamp(2, 6)
    } else {
        3
    };
    let mut word_count = 0usize;
    let mut start_byte = 0usize;
    let mut in_word = false;
    for (b_idx, c) in trimmed.char_indices().rev() {
        if c.is_alphanumeric() || c == '-' {
            in_word = true;
            start_byte = b_idx;
        } else if c.is_whitespace() {
            if in_word {
                word_count += 1;
                in_word = false;
                if word_count >= max_words {
                    start_byte = b_idx + c.len_utf8();
                    break;
                }
            }
        } else {
            // Stop at punctuation/clause delimiters.
            start_byte = b_idx + c.len_utf8();
            break;
        }
    }
    trimmed[start_byte..].trim()
}

#[inline]
fn push_unique_u24(vec: &mut Vec<u32>, val: u32) {
    let v = val & CONCEPT_ID_MAX;
    if v != 0 && !vec.contains(&v) {
        vec.push(v);
    }
}

// ============================================================================
// `BoundedPpmiSketch`: Strictly Capped (`<= 16 MiB`) Open-Addressed Decay Table
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct UnigramSlot {
    id_u24: u32, // 0 = empty
    count_q4: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
struct CoocSlot {
    pair_key: u64, // 0 = empty; canonical undirected ((min_u24 as u64) << 24) | (max_u24 as u64)
    weight_q4: u32,
    _reserved: u32,
}

/// Strictly memory-capped (`<= 16 MiB`) streaming co-occurrence sketch using flat
/// open-addressed linear-probing tables with Misra-Gries / exponential halving decay
/// on table saturation (zero dynamic rehashing or unbounded heap allocations).
#[derive(Clone, Debug)]
pub struct BoundedPpmiSketch {
    max_budget_bytes: usize,
    unigrams: Vec<UnigramSlot>,
    unigram_used: usize,
    coocs: Vec<CoocSlot>,
    cooc_used: usize,
    total_mass_q4: u64,
    decay_generations: u32,
}

impl Default for BoundedPpmiSketch {
    fn default() -> Self {
        Self::new(DEFAULT_PPMI_SKETCH_BYTES)
    }
}

impl BoundedPpmiSketch {
    /// Creates a new [`BoundedPpmiSketch`] whose total memory usage is strictly capped at
    /// `budget_bytes` (clamped into `MIN_PPMI_SKETCH_BYTES..=MAX_PPMI_SKETCH_BYTES`, i.e. `<= 16 MiB`).
    pub fn new(budget_bytes: usize) -> Self {
        let clamped = budget_bytes.clamp(MIN_PPMI_SKETCH_BYTES, MAX_PPMI_SKETCH_BYTES);
        let overhead = size_of::<Self>();
        let usable = clamped.saturating_sub(overhead);

        // Allocate ~20% to flat unigram table (8B/slot) and ~80% to flat pair table (16B/slot),
        // rounding down to powers of two so total footprint NEVER exceeds `clamped`.
        let uni_budget = usable / 5;
        let uni_slots_raw = (uni_budget / size_of::<UnigramSlot>()).max(64);
        let uni_cap = prev_power_of_two(uni_slots_raw);
        let uni_bytes = uni_cap * size_of::<UnigramSlot>();

        let cooc_budget = usable.saturating_sub(uni_bytes);
        let cooc_slots_raw = (cooc_budget / size_of::<CoocSlot>()).max(64);
        let cooc_cap = prev_power_of_two(cooc_slots_raw);

        let mut unigrams = Vec::new();
        unigrams.reserve_exact(uni_cap);
        unigrams.resize(uni_cap, UnigramSlot::default());

        let mut coocs = Vec::new();
        coocs.reserve_exact(cooc_cap);
        coocs.resize(cooc_cap, CoocSlot::default());

        let sketch = Self {
            max_budget_bytes: clamped,
            unigrams,
            unigram_used: 0,
            coocs,
            cooc_used: 0,
            total_mass_q4: 0,
            decay_generations: 0,
        };
        debug_assert!(sketch.memory_usage_bytes() <= clamped);
        sketch
    }

    /// Returns the configured memory ceiling in bytes (`<= 16 MiB`).
    #[inline]
    pub fn max_budget_bytes(&self) -> usize {
        self.max_budget_bytes
    }

    /// Returns the exact current struct + backing table allocation in bytes.
    #[inline]
    pub fn memory_usage_bytes(&self) -> usize {
        size_of::<Self>()
            + self.unigrams.capacity() * size_of::<UnigramSlot>()
            + self.coocs.capacity() * size_of::<CoocSlot>()
    }

    /// Returns the number of active unigram keys in the sketch.
    #[inline]
    pub fn active_unigrams(&self) -> usize {
        self.unigram_used
    }

    /// Returns the number of active co-occurrence pairs in the sketch.
    #[inline]
    pub fn active_pairs(&self) -> usize {
        self.cooc_used
    }

    /// Returns the number of Misra-Gries / halving decay sweeps triggered under heavy load.
    #[inline]
    pub fn decay_generations(&self) -> u32 {
        self.decay_generations
    }

    /// Observes pre-extracted 24-bit IDs within a single span (zero BPE re-encoding).
    pub fn observe_id_span(&mut self, ids_u24: &[u32]) {
        self.observe_weighted_clique(ids_u24, INTRA_SPAN_WEIGHT_Q4);
    }

    /// Observes cross-boundary co-occurrences between two adjacent sentence spans (`0.5x` weight).
    pub fn observe_adjacent_id_spans(&mut self, prev_ids_u24: &[u32], curr_ids_u24: &[u32]) {
        let cap_prev = prev_ids_u24.len().min(24);
        let cap_curr = curr_ids_u24.len().min(24);
        for &a_raw in &prev_ids_u24[..cap_prev] {
            let a = a_raw & CONCEPT_ID_MAX;
            if a == 0 {
                continue;
            }
            for &b_raw in &curr_ids_u24[..cap_curr] {
                let b = b_raw & CONCEPT_ID_MAX;
                if b == 0 || a == b {
                    continue;
                }
                self.add_unigram(a, ADJACENT_SPAN_WEIGHT_Q4 / 2);
                self.add_unigram(b, ADJACENT_SPAN_WEIGHT_Q4 / 2);
                self.add_pair(a, b, ADJACENT_SPAN_WEIGHT_Q4);
            }
        }
    }

    /// Observes a single UTF-8 text span, accumulating intra-span lexical & [`ConceptId`]
    /// co-occurrences AND automatically boosting bilingual parenthetical / acronym appositions.
    pub fn observe_text_span(&mut self, text: &str, fst: Option<&ConceptPivotFst>) -> Vec<u32> {
        let ids = extract_doc_span_term_ids(text, fst);
        self.observe_id_span(&ids);

        for (heads, glosses) in extract_parenthetical_pairs(text) {
            for &h in &heads {
                self.add_unigram(h, INTRA_SPAN_WEIGHT_Q4);
            }
            for &g in &glosses {
                self.add_unigram(g, INTRA_SPAN_WEIGHT_Q4);
            }
            for &h in &heads {
                for &g in &glosses {
                    if h != 0 && g != 0 && h != g {
                        self.add_pair(h, g, PARENTHETICAL_APPOSITION_WEIGHT_Q4);
                    }
                }
            }
        }
        ids
    }

    /// Observes an ordered sequence of adjacent sentences/spans from a document, capturing
    /// intra-span, adjacent-sentence, and parenthetical co-occurrences in one pass.
    pub fn observe_document_spans<S: AsRef<str>>(
        &mut self,
        spans: &[S],
        fst: Option<&ConceptPivotFst>,
    ) {
        let mut prev_ids: Vec<u32> = Vec::new();
        for span in spans {
            let cur_ids = self.observe_text_span(span.as_ref(), fst);
            if !prev_ids.is_empty() && !cur_ids.is_empty() {
                self.observe_adjacent_id_spans(&prev_ids, &cur_ids);
            }
            prev_ids = cur_ids;
        }
    }

    fn observe_weighted_clique(&mut self, ids_u24: &[u32], weight_q4: u32) {
        // Bound per-span clique degree to 32 unique IDs to guarantee O(1) per-span worst-case time.
        let mut uniq = [0u32; 32];
        let mut n = 0usize;
        for &raw in ids_u24 {
            let id = raw & CONCEPT_ID_MAX;
            if id == 0 {
                continue;
            }
            if !uniq[..n].contains(&id) {
                uniq[n] = id;
                n += 1;
                if n == uniq.len() {
                    break;
                }
            }
        }
        if n == 0 {
            return;
        }
        for &id in &uniq[..n] {
            self.add_unigram(id, weight_q4);
        }
        for i in 0..n {
            for j in (i + 1)..n {
                self.add_pair(uniq[i], uniq[j], weight_q4);
            }
        }
    }

    #[inline]
    fn add_unigram(&mut self, id_u24: u32, delta_q4: u32) {
        if id_u24 == 0 || delta_q4 == 0 {
            return;
        }
        if self.unigram_used * 4 >= self.unigrams.len() * 3 {
            self.decay_sketch_in_place();
        }
        let mask = self.unigrams.len() - 1;
        let mut idx = (mix_u32(id_u24) as usize) & mask;
        for _ in 0..self.unigrams.len() {
            let slot = &mut self.unigrams[idx];
            if slot.id_u24 == id_u24 {
                slot.count_q4 = slot.count_q4.saturating_add(delta_q4);
                self.total_mass_q4 = self.total_mass_q4.saturating_add(delta_q4 as u64);
                return;
            }
            if slot.id_u24 == 0 {
                slot.id_u24 = id_u24;
                slot.count_q4 = delta_q4;
                self.unigram_used += 1;
                self.total_mass_q4 = self.total_mass_q4.saturating_add(delta_q4 as u64);
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    #[inline]
    fn lookup_unigram(&self, id_u24: u32) -> u32 {
        let mask = self.unigrams.len() - 1;
        let mut idx = (mix_u32(id_u24) as usize) & mask;
        for _ in 0..self.unigrams.len() {
            let slot = self.unigrams[idx];
            if slot.id_u24 == id_u24 {
                return slot.count_q4;
            }
            if slot.id_u24 == 0 {
                return 0;
            }
            idx = (idx + 1) & mask;
        }
        0
    }

    #[inline]
    fn add_pair(&mut self, a_u24: u32, b_u24: u32, delta_q4: u32) {
        if a_u24 == 0 || b_u24 == 0 || a_u24 == b_u24 || delta_q4 == 0 {
            return;
        }
        if self.cooc_used * 4 >= self.coocs.len() * 3 {
            self.decay_sketch_in_place();
        }
        let (lo, hi) = if a_u24 < b_u24 {
            (a_u24 as u64, b_u24 as u64)
        } else {
            (b_u24 as u64, a_u24 as u64)
        };
        let key = (lo << 24) | hi;
        self.insert_raw_pair_key(key, delta_q4);
    }

    #[inline]
    fn insert_raw_pair_key(&mut self, key: u64, delta_q4: u32) {
        let mask = self.coocs.len() - 1;
        let mut idx = (mix_u64(key) as usize) & mask;
        for _ in 0..self.coocs.len() {
            let slot = &mut self.coocs[idx];
            if slot.pair_key == key {
                slot.weight_q4 = slot.weight_q4.saturating_add(delta_q4);
                return;
            }
            if slot.pair_key == 0 {
                slot.pair_key = key;
                slot.weight_q4 = delta_q4;
                self.cooc_used += 1;
                return;
            }
            idx = (idx + 1) & mask;
        }
    }

    /// Synchronized Misra-Gries / decayed-heavy-hitter compaction in-place across BOTH
    /// unigrams and co-occurrence pairs with zero new heap buffer, keeping pair counts
    /// and unigram marginals on the exact same decay scale while preserving circular
    /// wrap-around open-addressing probe chains.
    fn decay_sketch_in_place(&mut self) {
        self.decay_generations = self.decay_generations.saturating_add(1);

        let uni_mask = self.unigrams.len() - 1;
        let uni_pre_empty = self.unigrams.iter().position(|s| s.id_u24 == 0);
        let mut new_total = 0u64;
        for slot in &mut self.unigrams {
            if slot.id_u24 != 0 {
                let next = slot.count_q4.saturating_sub(8) >> 1;
                if next == 0 {
                    slot.id_u24 = 0;
                    slot.count_q4 = 0;
                } else {
                    slot.count_q4 = next;
                    new_total += next as u64;
                }
            }
        }
        self.total_mass_q4 = new_total;
        self.unigram_used = recluster_unigrams(&mut self.unigrams, uni_mask, uni_pre_empty);

        let cooc_mask = self.coocs.len() - 1;
        let cooc_pre_empty = self.coocs.iter().position(|s| s.pair_key == 0);
        for slot in &mut self.coocs {
            if slot.pair_key != 0 {
                let next = slot.weight_q4.saturating_sub(8) >> 1;
                if next == 0 {
                    slot.pair_key = 0;
                    slot.weight_q4 = 0;
                } else {
                    slot.weight_q4 = next;
                }
            }
        }
        self.cooc_used = recluster_coocs(&mut self.coocs, cooc_mask, cooc_pre_empty);
    }

    /// Finalizes the bounded sketch into a quantized Top-16 Positive PMI [`PpmiCsrIndex`]
    /// (`TAG_PPMI_CSR = 16`, max 64 bytes/term).
    pub fn build_csr(&self) -> PpmiCsrIndex {
        let mut rows: BTreeMap<u32, Vec<PpmiAssocEntry>> = BTreeMap::new();
        if self.cooc_used == 0 || self.total_mass_q4 == 0 {
            return PpmiCsrIndex::from_sorted_rows(&rows);
        }

        // Smooth total corpus mass so low-frequency terms yield calibrated Positive PMI.
        let total_n = (self.total_mass_q4 as f64).max(64.0) * 2.0;
        let smooth_k = 8.0f64;

        for slot in &self.coocs {
            if slot.pair_key == 0 || slot.weight_q4 == 0 {
                continue;
            }
            let a = ((slot.pair_key >> 24) & (CONCEPT_ID_MAX as u64)) as u32;
            let b = (slot.pair_key & (CONCEPT_ID_MAX as u64)) as u32;
            if a == 0 || b == 0 || a == b {
                continue;
            }
            let raw_ca = self.lookup_unigram(a);
            let raw_cb = self.lookup_unigram(b);
            // Skip stale pairs whose endpoint unigram marginals decayed to zero.
            if raw_ca == 0 || raw_cb == 0 {
                continue;
            }
            let ca = (raw_ca as f64) + smooth_k;
            let cb = (raw_cb as f64) + smooth_k;
            let cab = slot.weight_q4 as f64;

            let ratio = (cab * total_n) / (ca * cb);
            if ratio <= 1.0 {
                continue;
            }
            let ppmi = ratio.ln();
            if ppmi <= 0.05 {
                continue;
            }
            let q8 = quantize_ppmi_q8(ppmi);
            if q8 == 0 {
                continue;
            }
            rows.entry(a).or_default().push(PpmiAssocEntry::new(b, q8));
            rows.entry(b).or_default().push(PpmiAssocEntry::new(a, q8));
        }

        for list in rows.values_mut() {
            list.sort_by(|x, y| {
                y.weight_q8
                    .cmp(&x.weight_q8)
                    .then_with(|| x.assoc_id_u24.cmp(&y.assoc_id_u24))
            });
            list.dedup_by_key(|e| e.assoc_id_u24);
            if list.len() > PPMI_TOP_K {
                list.truncate(PPMI_TOP_K);
            }
        }

        PpmiCsrIndex::from_sorted_rows(&rows)
    }
}

/// Streaming merge combiner (`merge_ppmi_sketches`) aggregating multiple shard-level
/// [`BoundedPpmiSketch`]es into a single bounded sketch (`<= budget_bytes <= 16 MiB`)
/// with zero document re-tokenization.
pub fn merge_ppmi_sketches(
    sketches: &[&BoundedPpmiSketch],
    budget_bytes: usize,
) -> BoundedPpmiSketch {
    let mut merged = BoundedPpmiSketch::new(budget_bytes);
    for sk in sketches {
        for u in &sk.unigrams {
            if u.id_u24 != 0 && u.count_q4 != 0 {
                merged.add_unigram(u.id_u24, u.count_q4);
            }
        }
        for c in &sk.coocs {
            if c.pair_key != 0 && c.weight_q4 != 0 {
                if merged.cooc_used * 4 >= merged.coocs.len() * 3 {
                    merged.decay_sketch_in_place();
                }
                merged.insert_raw_pair_key(c.pair_key, c.weight_q4);
            }
        }
    }
    merged
}

fn recluster_unigrams(
    slots: &mut [UnigramSlot],
    mask: usize,
    pre_decay_empty: Option<usize>,
) -> usize {
    let cap = slots.len();
    let mut used = 0usize;
    for s in slots.iter() {
        if s.id_u24 != 0 {
            used += 1;
        }
    }
    if used == 0 || used == cap {
        return used;
    }
    // Cutting the circular ring at a slot that was already empty BEFORE decay guarantees
    // zero pre-decay probe chains crossed `anchor_empty`, unrolling the ring into a strictly
    // forward-ordered linear sequence `(anchor_empty + 1) & mask .. (anchor_empty + cap - 1) & mask`.
    let anchor_empty = pre_decay_empty
        .unwrap_or_else(|| slots.iter().position(|s| s.id_u24 == 0).unwrap_or(0));
    let passes = if pre_decay_empty.is_some() { 1 } else { 2 };
    for _ in 0..passes {
        for step in 1..cap {
            let i = (anchor_empty + step) & mask;
            if slots[i].id_u24 == 0 {
                continue;
            }
            let ideal = (mix_u32(slots[i].id_u24) as usize) & mask;
            if ideal == i {
                continue;
            }
            let item = slots[i];
            slots[i] = UnigramSlot::default();
            let mut dst = ideal;
            loop {
                if slots[dst].id_u24 == 0 {
                    slots[dst] = item;
                    break;
                }
                dst = (dst + 1) & mask;
            }
        }
    }
    debug_assert!(verify_unigram_probe_chains(slots, mask));
    used
}

fn recluster_coocs(
    slots: &mut [CoocSlot],
    mask: usize,
    pre_decay_empty: Option<usize>,
) -> usize {
    let cap = slots.len();
    let mut used = 0usize;
    for s in slots.iter() {
        if s.pair_key != 0 {
            used += 1;
        }
    }
    if used == 0 || used == cap {
        return used;
    }
    let anchor_empty = pre_decay_empty
        .unwrap_or_else(|| slots.iter().position(|s| s.pair_key == 0).unwrap_or(0));
    let passes = if pre_decay_empty.is_some() { 1 } else { 2 };
    for _ in 0..passes {
        for step in 1..cap {
            let i = (anchor_empty + step) & mask;
            if slots[i].pair_key == 0 {
                continue;
            }
            let ideal = (mix_u64(slots[i].pair_key) as usize) & mask;
            if ideal == i {
                continue;
            }
            let item = slots[i];
            slots[i] = CoocSlot::default();
            let mut dst = ideal;
            loop {
                if slots[dst].pair_key == 0 {
                    slots[dst] = item;
                    break;
                }
                dst = (dst + 1) & mask;
            }
        }
    }
    debug_assert!(verify_cooc_probe_chains(slots, mask));
    used
}

fn verify_unigram_probe_chains(slots: &[UnigramSlot], mask: usize) -> bool {
    for (pos, s) in slots.iter().enumerate() {
        if s.id_u24 == 0 {
            continue;
        }
        let mut cur = (mix_u32(s.id_u24) as usize) & mask;
        let mut found = false;
        for _ in 0..slots.len() {
            if slots[cur].id_u24 == 0 {
                return false;
            }
            if cur == pos && slots[cur].id_u24 == s.id_u24 {
                found = true;
                break;
            }
            cur = (cur + 1) & mask;
        }
        if !found {
            return false;
        }
    }
    true
}

fn verify_cooc_probe_chains(slots: &[CoocSlot], mask: usize) -> bool {
    for (pos, s) in slots.iter().enumerate() {
        if s.pair_key == 0 {
            continue;
        }
        let mut cur = (mix_u64(s.pair_key) as usize) & mask;
        let mut found = false;
        for _ in 0..slots.len() {
            if slots[cur].pair_key == 0 {
                return false;
            }
            if cur == pos && slots[cur].pair_key == s.pair_key {
                found = true;
                break;
            }
            cur = (cur + 1) & mask;
        }
        if !found {
            return false;
        }
    }
    true
}

#[inline]
fn quantize_ppmi_q8(ppmi: f64) -> u8 {
    if !ppmi.is_finite() || ppmi <= 0.0 {
        return 0;
    }
    let scaled = ((ppmi.min(MAX_PPMI_LOG_CEILING) / MAX_PPMI_LOG_CEILING) * 255.0).round();
    (scaled as u32).clamp(1, 255) as u8
}

// ============================================================================
// `TAG_PPMI_CSR = 16` Compact CSR & O(1) Zero-Allocation PRF Query Expansion
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PpmiDictEntry {
    term_id_u24: u32,
    row_offset: u32,
    row_len: u8,
}

/// Compact quantized Top-16 Positive PMI CSR (`TAG_PPMI_CSR = 16`, max 64 bytes/term)
/// with $O(1)$ open-addressed lookup directory and zero-allocation PRF query expansion.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PpmiCsrIndex {
    dict: Vec<PpmiDictEntry>,
    entries: Vec<PpmiAssocEntry>,
    hash_dir: Vec<u32>, // power-of-two open-addressed table mapping term_id_u24 -> dict index
}

impl PpmiCsrIndex {
    fn from_sorted_rows(rows: &BTreeMap<u32, Vec<PpmiAssocEntry>>) -> Self {
        let mut dict = Vec::with_capacity(rows.len());
        let mut entries = Vec::with_capacity(rows.len() * 4);

        for (&term_id, list) in rows {
            if term_id == 0 || list.is_empty() {
                continue;
            }
            let row_offset = entries.len() as u32;
            let take_n = list.len().min(PPMI_TOP_K);
            entries.extend_from_slice(&list[..take_n]);
            dict.push(PpmiDictEntry {
                term_id_u24: term_id & CONCEPT_ID_MAX,
                row_offset,
                row_len: take_n as u8,
            });
        }

        let hash_dir = build_hash_dir(&dict);
        Self {
            dict,
            entries,
            hash_dir,
        }
    }

    /// Returns the number of indexed head terms with non-empty PPMI rows.
    #[inline]
    pub fn num_terms(&self) -> usize {
        self.dict.len()
    }

    /// Returns the total number of 4-byte quantized PPMI association entries across all rows.
    #[inline]
    pub fn num_entries(&self) -> usize {
        self.entries.len()
    }

    /// $O(1)$ zero-allocation lookup returning the Top-16 (`<= 16`, max 64 bytes) quantized
    /// Positive PMI neighbors for `term_id_u24`.
    #[inline]
    pub fn associations_for(&self, term_id_u24: u32) -> &[PpmiAssocEntry] {
        let key = term_id_u24 & CONCEPT_ID_MAX;
        if key == 0 || self.hash_dir.is_empty() {
            return &[];
        }
        let mask = self.hash_dir.len() - 1;
        let mut slot = (mix_u32(key) as usize) & mask;
        for _ in 0..self.hash_dir.len() {
            let d_idx = self.hash_dir[slot];
            if d_idx == EMPTY_HASH_SLOT {
                return &[];
            }
            let d = self.dict[d_idx as usize];
            if d.term_id_u24 == key {
                let start = d.row_offset as usize;
                let end = start + (d.row_len as usize);
                return &self.entries[start..end];
            }
            slot = (slot + 1) & mask;
        }
        &[]
    }

    /// Extracts query association IDs from `text` and retains only IDs that appear as indexed
    /// head terms in this CSR (allowing lowercase 2-character acronym queries like `"db"` to
    /// match indexed `"DB"` while ignoring unindexed short tokens).
    pub fn extract_query_term_ids(
        &self,
        text: &str,
        fst: Option<&ConceptPivotFst>,
    ) -> Vec<u32> {
        let mut ids = extract_ppmi_term_ids(text, fst);
        ids.retain(|&id| !self.associations_for(id).is_empty());
        ids
    }

    /// $O(1)$ **zero-allocation**, **order-independent** Pseudo-Relevance Feedback (PRF) query
    /// expansion: aggregates multi-anchor weights across all unique query terms before buffer
    /// admission so small `out_buf` capacities never drop multi-term candidates regardless of
    /// input query term order.
    pub fn expand_query_terms(
        &self,
        query_ids_u24: &[u32],
        out_buf: &mut [PpmiAssocEntry],
    ) -> usize {
        if query_ids_u24.is_empty() || out_buf.is_empty() || self.dict.is_empty() {
            return 0;
        }
        let mut written = 0usize;

        for (qi, &raw_q) in query_ids_u24.iter().enumerate() {
            let qid = raw_q & CONCEPT_ID_MAX;
            if qid == 0 {
                continue;
            }
            // Ignore duplicate query IDs in `query_ids_u24`.
            if query_ids_u24[..qi]
                .iter()
                .any(|&prev| (prev & CONCEPT_ID_MAX) == qid)
            {
                continue;
            }

            let row = self.associations_for(qid);
            for &cand in row {
                let cid = cand.assoc_id_u24;
                if cid == 0 {
                    continue;
                }
                // Do not echo terms already present in the input query.
                if query_ids_u24
                    .iter()
                    .any(|&inp| (inp & CONCEPT_ID_MAX) == cid)
                {
                    continue;
                }
                // If an earlier unique query term already proposed `cid`, its full multi-anchor
                // score was already evaluated against `out_buf`.
                let mut seen_earlier = false;
                for (qj, &prev_raw) in query_ids_u24[..qi].iter().enumerate() {
                    let prev_qid = prev_raw & CONCEPT_ID_MAX;
                    if prev_qid == 0
                        || query_ids_u24[..qj]
                            .iter()
                            .any(|&p| (p & CONCEPT_ID_MAX) == prev_qid)
                    {
                        continue;
                    }
                    if self
                        .associations_for(prev_qid)
                        .iter()
                        .any(|e| e.assoc_id_u24 == cid)
                    {
                        seen_earlier = true;
                        break;
                    }
                }
                if seen_earlier {
                    continue;
                }

                // Aggregate symmetric multi-anchor resonance across all unique query terms:
                // `max_w + (sum_other_w / 4)` (exact match to `max + min / 4` for 2 anchors and
                // strictly associative/permutation-invariant across 3+ anchors).
                let mut max_w = cand.weight_q8;
                let mut sum_w = cand.weight_q8 as u32;
                for (qk, &next_raw) in query_ids_u24.iter().enumerate().skip(qi + 1) {
                    let next_qid = next_raw & CONCEPT_ID_MAX;
                    if next_qid == 0
                        || query_ids_u24[..qk]
                            .iter()
                            .any(|&p| (p & CONCEPT_ID_MAX) == next_qid)
                    {
                        continue;
                    }
                    if let Some(hit) = self
                        .associations_for(next_qid)
                        .iter()
                        .find(|e| e.assoc_id_u24 == cid)
                    {
                        if hit.weight_q8 > max_w {
                            max_w = hit.weight_q8;
                        }
                        sum_w += hit.weight_q8 as u32;
                    }
                }
                let combined_w = ((max_w as u32) + (sum_w - (max_w as u32)) / 4).min(255) as u8;
                let agg_entry = PpmiAssocEntry {
                    assoc_id_u24: cid,
                    weight_q8: combined_w,
                };

                if written < out_buf.len() {
                    out_buf[written] = agg_entry;
                    written += 1;
                } else {
                    // Find worst entry in `out_buf` (lowest `weight_q8`, highest `assoc_id_u24` on ties).
                    let mut worst_idx = 0usize;
                    for k in 1..written {
                        let cur = out_buf[k];
                        let worst = out_buf[worst_idx];
                        if cur.weight_q8 < worst.weight_q8
                            || (cur.weight_q8 == worst.weight_q8
                                && cur.assoc_id_u24 > worst.assoc_id_u24)
                        {
                            worst_idx = k;
                        }
                    }
                    let worst = out_buf[worst_idx];
                    if agg_entry.weight_q8 > worst.weight_q8
                        || (agg_entry.weight_q8 == worst.weight_q8
                            && agg_entry.assoc_id_u24 < worst.assoc_id_u24)
                    {
                        out_buf[worst_idx] = agg_entry;
                    }
                }
            }
        }

        // In-place insertion sort over `out_buf[..written]` (zero allocation, typically <= 32 items).
        for i in 1..written {
            let key = out_buf[i];
            let mut j = i;
            while j > 0
                && (out_buf[j - 1].weight_q8 < key.weight_q8
                    || (out_buf[j - 1].weight_q8 == key.weight_q8
                        && out_buf[j - 1].assoc_id_u24 > key.assoc_id_u24))
            {
                out_buf[j] = out_buf[j - 1];
                j -= 1;
            }
            out_buf[j] = key;
        }
        written
    }

    /// Serializes `TAG_PPMI_CSR = 16` into its compact binary CSR wire representation
    /// (8B dictionary entries + 4B quantized association entries, max 64B per term, + 8B checksum).
    pub fn to_bytes(&self) -> Vec<u8> {
        let total_len = 20 + (self.dict.len() * 8) + (self.entries.len() * 4) + 8;
        let mut buf = Vec::with_capacity(total_len);
        buf.extend_from_slice(&PPMI_MAGIC);
        buf.extend_from_slice(&PPMI_VERSION.to_le_bytes());
        buf.extend_from_slice(&TAG_PPMI_CSR.to_le_bytes());
        buf.extend_from_slice(&(self.dict.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(self.entries.len() as u32).to_le_bytes());

        for d in &self.dict {
            let packed_id_len = (d.term_id_u24 & CONCEPT_ID_MAX) | ((d.row_len as u32) << 24);
            buf.extend_from_slice(&packed_id_len.to_le_bytes());
            buf.extend_from_slice(&d.row_offset.to_le_bytes());
        }
        for e in &self.entries {
            buf.extend_from_slice(&e.to_wire_bytes());
        }

        let checksum = fnv1a64(&buf);
        buf.extend_from_slice(&checksum.to_le_bytes());
        buf
    }

    /// Deserializes and validates a `TAG_PPMI_CSR = 16` index from bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, PpmiCsrError> {
        if bytes.len() < 28 {
            return Err(PpmiCsrError::TruncatedInput);
        }
        if bytes[0..4] != PPMI_MAGIC {
            return Err(PpmiCsrError::InvalidMagic);
        }
        let version = read_u32_le(bytes, 4);
        if version != PPMI_VERSION {
            return Err(PpmiCsrError::UnsupportedVersion(version));
        }
        let tag = read_u32_le(bytes, 8);
        if tag != TAG_PPMI_CSR {
            return Err(PpmiCsrError::UnexpectedTag(tag));
        }
        let num_terms = read_u32_le(bytes, 12) as usize;
        let num_entries = read_u32_le(bytes, 16) as usize;

        let dict_bytes = num_terms
            .checked_mul(8)
            .ok_or(PpmiCsrError::TruncatedInput)?;
        let entry_bytes = num_entries
            .checked_mul(4)
            .ok_or(PpmiCsrError::TruncatedInput)?;
        let expected_len = 20usize
            .checked_add(dict_bytes)
            .and_then(|v| v.checked_add(entry_bytes))
            .and_then(|v| v.checked_add(8))
            .ok_or(PpmiCsrError::TruncatedInput)?;
        if bytes.len() != expected_len {
            return Err(PpmiCsrError::TruncatedInput);
        }

        let stored_checksum = read_u64_le(bytes, expected_len - 8);
        if stored_checksum != fnv1a64(&bytes[..expected_len - 8]) {
            return Err(PpmiCsrError::ChecksumMismatch);
        }

        let mut pos = 20usize;
        let mut dict = Vec::with_capacity(num_terms);
        let mut prev_term = 0u32;
        for i in 0..num_terms {
            let packed = read_u32_le(bytes, pos);
            let row_offset = read_u32_le(bytes, pos + 4);
            pos += 8;
            let term_id_u24 = packed & CONCEPT_ID_MAX;
            let row_len = (packed >> 24) as u8;
            if term_id_u24 == 0 {
                return Err(PpmiCsrError::CorruptDictionary("zero term_id_u24"));
            }
            if i > 0 && term_id_u24 <= prev_term {
                return Err(PpmiCsrError::CorruptDictionary("unsorted dictionary keys"));
            }
            prev_term = term_id_u24;
            if (row_len as usize) > PPMI_TOP_K {
                return Err(PpmiCsrError::RowExceedsTop16(row_len));
            }
            let end = (row_offset as usize)
                .checked_add(row_len as usize)
                .ok_or(PpmiCsrError::CorruptDictionary("row offset overflow"))?;
            if end > num_entries {
                return Err(PpmiCsrError::CorruptDictionary("row slice exceeds entries arena"));
            }
            dict.push(PpmiDictEntry {
                term_id_u24,
                row_offset,
                row_len,
            });
        }

        let mut entries = Vec::with_capacity(num_entries);
        for _ in 0..num_entries {
            let wire = [bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]];
            entries.push(PpmiAssocEntry::from_wire_bytes(wire));
            pos += 4;
        }

        let hash_dir = build_hash_dir(&dict);
        Ok(Self {
            dict,
            entries,
            hash_dir,
        })
    }
}

fn build_hash_dir(dict: &[PpmiDictEntry]) -> Vec<u32> {
    if dict.is_empty() {
        return Vec::new();
    }
    let cap = (dict.len() * 2).next_power_of_two().max(8);
    let mask = cap - 1;
    let mut dir = vec![EMPTY_HASH_SLOT; cap];
    for (idx, d) in dict.iter().enumerate() {
        let mut slot = (mix_u32(d.term_id_u24) as usize) & mask;
        loop {
            if dir[slot] == EMPTY_HASH_SLOT {
                dir[slot] = idx as u32;
                break;
            }
            slot = (slot + 1) & mask;
        }
    }
    dir
}

#[inline]
fn prev_power_of_two(n: usize) -> usize {
    if n <= 1 {
        1
    } else {
        1usize << (usize::BITS - 1 - n.leading_zeros())
    }
}

#[inline]
const fn mix_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7FEB_352D);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846C_A68B);
    x ^= x >> 16;
    x
}

#[inline]
const fn mix_u64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^= x >> 31;
    x
}

#[inline]
fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

#[inline]
fn read_u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

#[inline]
fn read_u64_le(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sketch_strictly_honors_memory_budget_under_heavy_stream() {
        let budget = 64 * 1024; // 64 KiB strict budget to force Misra-Gries decay sweeps
        let mut sketch = BoundedPpmiSketch::new(budget);
        assert!(sketch.memory_usage_bytes() <= budget);

        for i in 1..=8_000u32 {
            sketch.observe_id_span(&[i, i + 1, (i * 7) & 0x7F_FFFF]);
        }
        // Plant a recurring true signal after heavy noise.
        for _ in 0..80 {
            sketch.observe_id_span(&[0x12_3456, 0x65_4321]);
        }

        assert!(sketch.memory_usage_bytes() <= budget);
        assert!(sketch.decay_generations() > 0);
        let csr = sketch.build_csr();
        let row = csr.associations_for(0x12_3456);
        assert!(
            row.iter().any(|e| e.assoc_id_u24 == 0x65_4321),
            "recurring heavy-hitter pair must survive Misra-Gries decay: {row:?}"
        );
    }

    #[test]
    fn discovers_bilingual_parenthetical_and_acronym_pairs() {
        let fst = ConceptPivotFst::builtin();
        let mut sketch = BoundedPpmiSketch::new(256 * 1024);
        sketch.observe_document_spans(
            &[
                "自己回帰 (Autoregressive) 生成器の推論最適化を実装する。",
                "状態空間モデル（SSM）は長文脈でも線形計算量を維持する。",
                "データベースの暗号化設定を更新した。",
                "サーバーのバックアップスケジュールを確認した。",
            ],
            Some(&fst),
        );
        let csr = sketch.build_csr();

        let q_en = extract_ppmi_term_ids("Autoregressive", None);
        let target_ja = term_assoc_id_u24("自己回帰");
        let mut prf_buf = [PpmiAssocEntry::default(); 16];
        let n = csr.expand_query_terms(&q_en, &mut prf_buf);
        assert!(
            prf_buf[..n].iter().any(|e| e.assoc_id_u24 == target_ja),
            "monolingual 'Autoregressive' query must expand to '自己回帰' via PPMI CSR"
        );

        let q_acr = extract_ppmi_term_ids("SSM", None);
        let target_ssm_ja = term_assoc_id_u24("状態空間");
        let n_acr = csr.expand_query_terms(&q_acr, &mut prf_buf);
        assert!(
            prf_buf[..n_acr].iter().any(|e| e.assoc_id_u24 == target_ssm_ja),
            "acronym 'SSM' query must expand to '状態空間' via PPMI CSR"
        );
    }

    #[test]
    fn circular_wraparound_probe_chains_survive_decay_without_duplication_or_severing() {
        // Construct an explicit 256-slot unigram table with a probe chain wrapping across
        // slots 253, 254, 255 -> 0 (plus a multi-gap deletion at 250 and 253).
        let cap = 256usize;
        let mask = cap - 1;
        let keys_for_bucket = |target_bucket: usize, count: usize| -> Vec<u32> {
            let mut found = Vec::new();
            let mut k = 1u32;
            while found.len() < count {
                if ((mix_u32(k) as usize) & mask) == target_bucket {
                    found.push(k);
                }
                k += 1;
            }
            found
        };
        let b250 = keys_for_bucket(250, 2);
        let b252 = keys_for_bucket(252, 1);
        let b253 = keys_for_bucket(253, 2);
        let b254 = keys_for_bucket(254, 1);
        let b255 = keys_for_bucket(255, 1);

        let mut sketch = BoundedPpmiSketch::new(MIN_PPMI_SKETCH_BYTES);
        assert_eq!(sketch.unigrams.len(), 256);

        // Insert low-weight victims (count=16 -> decays to 4, then on 2nd decay to 0) and survivors (count=80).
        sketch.add_unigram(b250[0], 8); // slot 250 -> decays to 0!
        sketch.add_unigram(b250[1], 80); // slot 251 (ideal 250) -> survives!
        sketch.add_unigram(b252[0], 80); // slot 252 (ideal 252) -> survives!
        sketch.add_unigram(b253[0], 8); // slot 253 -> decays to 0!
        sketch.add_unigram(b253[1], 80); // slot 254 (ideal 253) -> survives!
        sketch.add_unigram(b255[0], 80); // slot 255 (ideal 255) -> survives!
        sketch.add_unigram(b254[0], 80); // wraps around to slot 0 (ideal 254) -> survives!

        sketch.decay_sketch_in_place();
        assert!(verify_unigram_probe_chains(&sketch.unigrams, mask));

        // Verify wrapped survivor `b254[0]` is still reachable and updates in place without duplicating!
        let before = sketch.lookup_unigram(b254[0]);
        assert_eq!(before, (80 - 8) >> 1);
        let used_before = sketch.active_unigrams();
        sketch.add_unigram(b254[0], 16);
        assert_eq!(sketch.active_unigrams(), used_before, "updating wrapped key must not duplicate slot");
        assert_eq!(sketch.lookup_unigram(b254[0]), before + 16);
    }

    #[test]
    fn decay_never_inflates_stale_pairs_over_fresh_observations() {
        // 16 KiB sketch: 256 unigram slots (75% = 192 -> decay fires on 97th disjoint 2-word span)
        // and 512 pair slots.
        let mut sketch = BoundedPpmiSketch::new(MIN_PPMI_SKETCH_BYTES);
        for i in 1..=96u32 {
            let a = i * 2;
            let b = i * 2 + 1;
            sketch.observe_id_span(&[a, b]);
        }
        assert_eq!(sketch.decay_generations(), 0);
        // 97th span triggers decay; fresh pair (5000, 5001) observed twice must outrank or tie
        // single-observation decayed pairs, and double-decayed zero-unigram pairs must vanish.
        sketch.observe_id_span(&[5_000, 5_001]);
        assert!(sketch.decay_generations() >= 1);

        let csr = sketch.build_csr();
        let w_old = csr
            .associations_for(2)
            .iter()
            .find(|e| e.assoc_id_u24 == 3)
            .map(|e| e.weight_q8)
            .unwrap_or(0);
        let w_new = csr
            .associations_for(5_000)
            .iter()
            .find(|e| e.assoc_id_u24 == 5_001)
            .map(|e| e.weight_q8)
            .unwrap_or(0);
        assert!(
            w_new >= w_old,
            "fresh pair weight ({w_new}) must not be undercut by decayed stale pair ({w_old})"
        );

        // Force a second decay so the initial single-observation spans decay to 0 and are evicted cleanly.
        for i in 200..=300u32 {
            sketch.observe_id_span(&[i * 2, i * 2 + 1]);
        }
        let csr2 = sketch.build_csr();
        assert!(
            csr2.associations_for(2).is_empty(),
            "evicted zero-marginal pair must not remain in PPMI CSR"
        );
    }

    #[test]
    fn expand_query_terms_is_order_independent_under_tight_output_buffer() {
        // Construct a CSR where query terms A(10) and B(20) both point to X(100) with weight 58
        // (combined = 58 + 58/4 = 72), while query term C(30) points to Y(200) with weight 65.
        let mut rows: BTreeMap<u32, Vec<PpmiAssocEntry>> = BTreeMap::new();
        rows.insert(10, vec![PpmiAssocEntry::new(100, 58)]);
        rows.insert(20, vec![PpmiAssocEntry::new(100, 58)]);
        rows.insert(30, vec![PpmiAssocEntry::new(200, 65)]);
        let csr = PpmiCsrIndex::from_sorted_rows(&rows);

        let permutations = [
            [10u32, 20, 30],
            [10, 30, 20],
            [20, 10, 30],
            [20, 30, 10],
            [30, 10, 20],
            [30, 20, 10],
        ];
        for perm in &permutations {
            let mut out = [PpmiAssocEntry::default(); 1];
            let n = csr.expand_query_terms(perm, &mut out);
            assert_eq!(n, 1);
            assert_eq!(
                out[0],
                PpmiAssocEntry::new(100, 72),
                "permutation {perm:?} failed to select multi-anchor winner X(100, 72)"
            );
        }
    }

    #[test]
    fn lowercase_two_char_acronym_queries_resolve_indexed_uppercase_acronyms() {
        let mut sketch = BoundedPpmiSketch::new(128 * 1024);
        sketch.observe_document_spans(
            &[
                "データベース (DB) のレプリケーション設定を監査する。",
                "This prose has in on at to of de la and other two letter stopwords.",
            ],
            None,
        );
        let csr = sketch.build_csr();

        let q_upper = extract_ppmi_term_ids("DB", None);
        let q_lower = extract_ppmi_term_ids("db", None);
        assert_eq!(q_upper, q_lower);
        assert!(!q_lower.is_empty());

        let mut buf_u = [PpmiAssocEntry::default(); 8];
        let mut buf_l = [PpmiAssocEntry::default(); 8];
        let nu = csr.expand_query_terms(&q_upper, &mut buf_u);
        let nl = csr.expand_query_terms(&q_lower, &mut buf_l);
        assert_eq!(&buf_u[..nu], &buf_l[..nl]);
        let ja_db = term_assoc_id_u24("データベース");
        assert!(buf_l[..nl].iter().any(|e| e.assoc_id_u24 == ja_db));

        // Common 2-char stopwords produce zero IDs and zero false expansions.
        assert!(extract_ppmi_term_ids("to in on at of be or", None).is_empty());
        assert!(csr.extract_query_term_ids("to in on uk", None).is_empty());
        assert_eq!(csr.extract_query_term_ids("db", None), q_lower);
    }
}
