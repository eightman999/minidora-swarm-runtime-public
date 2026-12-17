//! Static Double-Array Concept-Pivot FST and `TAG_CONCEPT_CSR = 17` Block-Max WAND
//! cross-lingual inverted index for Babelea Sigma Phase 5B (Sub-Issue #14).
//!
//! Resolves normalized surface tokens across 9+ languages (EN, JA, ZH, DE, FR, ES, KO, RU, AR)
//! into 24-bit language-neutral [`ConceptId`] pivots in $O(|w|)$ time (`< 50 µs` per query)
//! with zero external crates and zero neural weights, returning original-language verbatim
//! `.bsrc` spans without machine-translation loss.

use crate::text_norm::{bm25_term_score, is_kanji, is_katakana, light_stem};
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::fmt;

/// `.bpack` Sigma section tag for the Concept-Pivot Block-Max CSR inverted index.
pub const TAG_CONCEPT_CSR: u32 = 17;

/// Maximum 24-bit unsigned `ConceptId` value (`0x00FF_FFFF` = `16,777,215`).
pub const CONCEPT_ID_MAX: u32 = 0x00FF_FFFF;

/// Minimum allowed cross-lingual concept-pivot decay multiplier $\alpha_{\min}$.
pub const MIN_CONCEPT_PIVOT_DECAY: f32 = 0.55;

/// Maximum allowed cross-lingual concept-pivot decay multiplier $\alpha_{\max}$.
pub const MAX_CONCEPT_PIVOT_DECAY: f32 = 0.75;

/// Default primary concept-pivot decay multiplier $\alpha \in [0.55, 0.75]$.
pub const DEFAULT_PRIMARY_PIVOT_DECAY: f32 = 0.70;

/// Default secondary (polysemous) concept-pivot decay multiplier $\alpha \in [0.55, 0.75]$.
pub const DEFAULT_SECONDARY_PIVOT_DECAY: f32 = 0.58;

/// Byte length of the 64-Kbit (`65,536`-bit) `.bpack` v2 `TAG_SHARD_BLOOM` filter.
pub const SHARD_BLOOM_64K_BYTES: usize = 8192;

/// Domain discriminator used when folding [`ConceptId`]s into `TAG_SHARD_BLOOM`.
pub const SHARD_BLOOM_CONCEPT_DOMAIN: u8 = 7;

/// Domain discriminator used when folding [`ConceptId`]s into 40-bit `FactMetaV2::content_bloom40`.
pub const FACT_BLOOM40_CONCEPT_TAG: u8 = 7;

/// Block size (in postings) for Block-Max WAND skip headers in [`ConceptCsrIndex`].
pub const CONCEPT_WAND_BLOCK_SIZE: usize = 128;

const FST_MAGIC: [u8; 4] = *b"BCFS";
const FST_VERSION: u32 = 1;
const CSR_MAGIC: [u8; 4] = *b"BCCS";
const CSR_VERSION: u32 = 1;
const NO_TERMINAL: u32 = u32::MAX;
const BLOOM40_MASK: u64 = (1u64 << 40) - 1;

/// 24-bit language-neutral concept identifier (`0..=0x00FF_FFFF`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ConceptId(pub u32);

impl ConceptId {
    /// Constructs a validated 24-bit [`ConceptId`], returning `None` if `raw > 0x00FF_FFFF`.
    #[inline]
    pub const fn new(raw: u32) -> Option<Self> {
        if raw <= CONCEPT_ID_MAX {
            Some(Self(raw))
        } else {
            None
        }
    }

    /// Constructs a [`ConceptId`] by masking `raw` into the low 24 bits.
    #[inline]
    pub const fn new_masked(raw: u32) -> Self {
        Self(raw & CONCEPT_ID_MAX)
    }

    /// Returns the underlying 24-bit integer value.
    #[inline]
    pub const fn raw(self) -> u32 {
        self.0
    }

    /// Returns `true` iff the identifier fits within 24 unsigned bits.
    #[inline]
    pub const fn is_valid(self) -> bool {
        self.0 <= CONCEPT_ID_MAX
    }

    /// Encodes the 24-bit identifier into 3 little-endian bytes.
    #[inline]
    pub const fn to_u24_le_bytes(self) -> [u8; 3] {
        let v = self.0 & CONCEPT_ID_MAX;
        [v as u8, (v >> 8) as u8, (v >> 16) as u8]
    }

    /// Decodes a 24-bit identifier from 3 little-endian bytes.
    #[inline]
    pub const fn from_u24_le_bytes(b: [u8; 3]) -> Self {
        Self((b[0] as u32) | ((b[1] as u32) << 8) | ((b[2] as u32) << 16))
    }
}

/// Clamps a pivot decay factor $\alpha$ into the specification interval `[0.55, 0.75]`.
#[inline]
pub fn clamp_pivot_decay(alpha: f32) -> f32 {
    if alpha.is_finite() {
        alpha.clamp(MIN_CONCEPT_PIVOT_DECAY, MAX_CONCEPT_PIVOT_DECAY)
    } else {
        DEFAULT_PRIMARY_PIVOT_DECAY
    }
}

/// Single resolved concept pivot and its calibrated decay weight $\alpha \in [0.55, 0.75]$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConceptMatch {
    pub concept_id: ConceptId,
    pub decay_alpha: f32,
}

impl ConceptMatch {
    #[inline]
    pub fn new(concept_id: ConceptId, decay_alpha: f32) -> Self {
        Self {
            concept_id: ConceptId::new_masked(concept_id.0),
            decay_alpha: clamp_pivot_decay(decay_alpha),
        }
    }
}

/// Zero-allocation stack container holding up to 2 [`ConceptMatch`] pivots for a single token.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConceptLookupResult {
    entries: [ConceptMatch; 2],
    len: u8,
}

impl Default for ConceptLookupResult {
    fn default() -> Self {
        Self::empty()
    }
}

impl ConceptLookupResult {
    /// Returns an empty lookup result.
    #[inline]
    pub const fn empty() -> Self {
        let dummy = ConceptMatch {
            concept_id: ConceptId(0),
            decay_alpha: MIN_CONCEPT_PIVOT_DECAY,
        };
        Self {
            entries: [dummy, dummy],
            len: 0,
        }
    }

    #[inline]
    pub fn single(m: ConceptMatch) -> Self {
        let mut out = Self::empty();
        out.entries[0] = m;
        out.len = 1;
        out
    }

    #[inline]
    pub fn pair(primary: ConceptMatch, secondary: ConceptMatch) -> Self {
        if primary.concept_id == secondary.concept_id {
            return Self::single(ConceptMatch::new(
                primary.concept_id,
                primary.decay_alpha.max(secondary.decay_alpha),
            ));
        }
        Self {
            entries: [primary, secondary],
            len: 2,
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    pub fn as_slice(&self) -> &[ConceptMatch] {
        &self.entries[..self.len as usize]
    }
}

/// Deserialization and validation error for `ConceptPivotFst` and `ConceptCsrIndex`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConceptCsrError {
    InvalidMagic,
    UnsupportedVersion(u32),
    UnexpectedTag(u32),
    TruncatedInput,
    ChecksumMismatch,
    CorruptAutomaton(&'static str),
    OutOfRangeConceptId(u32),
}

impl fmt::Display for ConceptCsrError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMagic => write!(f, "invalid concept binary magic"),
            Self::UnsupportedVersion(v) => write!(f, "unsupported concept format version {v}"),
            Self::UnexpectedTag(t) => write!(f, "unexpected section tag {t} (expected {TAG_CONCEPT_CSR})"),
            Self::TruncatedInput => write!(f, "truncated concept binary payload"),
            Self::ChecksumMismatch => write!(f, "concept binary FNV-1a checksum mismatch"),
            Self::CorruptAutomaton(msg) => write!(f, "corrupt concept FST/CSR: {msg}"),
            Self::OutOfRangeConceptId(id) => write!(f, "concept ID {id:#x} exceeds 24-bit limit"),
        }
    }
}

impl std::error::Error for ConceptCsrError {}

/// Static multilingual synset definition used to compile a [`ConceptPivotFst`].
#[derive(Clone, Debug)]
pub struct ConceptSynset<'a> {
    pub concept_id: ConceptId,
    pub primary_alpha: f32,
    pub surfaces: &'a [&'a str],
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct TerminalPayload {
    primary_id: u32,
    primary_alpha: f32,
    secondary_id: u32, // u32::MAX if single-concept
    secondary_alpha: f32,
}

impl TerminalPayload {
    #[inline]
    fn to_lookup_result(self) -> ConceptLookupResult {
        let p = ConceptMatch::new(ConceptId(self.primary_id), self.primary_alpha);
        if self.secondary_id <= CONCEPT_ID_MAX {
            let s = ConceptMatch::new(ConceptId(self.secondary_id), self.secondary_alpha);
            ConceptLookupResult::pair(p, s)
        } else {
            ConceptLookupResult::single(p)
        }
    }
}

#[inline]
fn is_arabic_diacritic_or_tatweel(c: char) -> bool {
    matches!(c as u32, 0x0640 | 0x064B..=0x065F | 0x0670)
}

/// Normalizes a surface token for deterministic cross-lingual FST lookup:
/// - Folds fullwidth ASCII alphanumerics (`Ａ..Ｚ`, `ａ..ｚ`, `０..９`) to halfwidth
/// - Collapses contiguous Unicode whitespace runs (NBSP, tabs, newlines, ideographic spaces) to `' '`
/// - Lowercases all Unicode alphabetic characters
/// - Strips Arabic tatweel (`U+0640`), optional harakat, and surrounding non-alphanumeric punctuation
pub fn normalize_concept_surface(raw: &str) -> Cow<'_, str> {
    let trimmed = raw.trim_matches(|c: char| !c.is_alphanumeric());
    if trimmed.is_empty() {
        return Cow::Borrowed("");
    }
    let mut prev_ws = false;
    let mut needs_transform = false;
    for c in trimmed.chars() {
        if c.is_whitespace() {
            if c != ' ' || prev_ws {
                needs_transform = true;
                break;
            }
            prev_ws = true;
        } else {
            prev_ws = false;
            if c.is_uppercase()
                || matches!(c, '０'..='９' | 'Ａ'..='Ｚ' | 'ａ'..='ｚ')
                || is_arabic_diacritic_or_tatweel(c)
            {
                needs_transform = true;
                break;
            }
        }
    }
    if !needs_transform {
        return Cow::Borrowed(trimmed);
    }
    let mut out = String::with_capacity(trimmed.len());
    let mut last_was_space = false;
    for c in trimmed.chars() {
        if is_arabic_diacritic_or_tatweel(c) {
            continue;
        }
        if c.is_whitespace() {
            if !out.is_empty() && !last_was_space {
                out.push(' ');
                last_was_space = true;
            }
            continue;
        }
        last_was_space = false;
        match c {
            '０'..='９' => out.push((b'0' + (c as u32 - '０' as u32) as u8) as char),
            'Ａ'..='Ｚ' => out.push((b'a' + (c as u32 - 'Ａ' as u32) as u8) as char),
            'ａ'..='ｚ' => out.push((b'a' + (c as u32 - 'ａ' as u32) as u8) as char),
            _ => {
                for lc in c.to_lowercase() {
                    out.push(lc);
                }
            }
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    Cow::Owned(out)
}

/// Zero-dependency Double-Array Finite-State Transducer mapping UTF-8 surface forms in $O(|w|)$
/// to up to 2 24-bit [`ConceptId`] pivots with calibrated decay $\alpha \in [0.55, 0.75]$.
#[derive(Clone, Debug, PartialEq)]
pub struct ConceptPivotFst {
    base: Vec<i32>,
    check: Vec<i32>,
    term_idx: Vec<u32>,
    outputs: Vec<TerminalPayload>,
    num_surfaces: usize,
}

impl Default for ConceptPivotFst {
    fn default() -> Self {
        Self::builtin()
    }
}

impl ConceptPivotFst {
    /// Compiles the built-in static multilingual concept lexicon covering core technical,
    /// temporal, security, systems, storage, financial, and operational synsets across
    /// EN, JA, ZH, DE, FR, ES, KO, RU, and AR (including polysemous dual-concept terms).
    pub fn builtin() -> Self {
        Self::from_synsets(builtin_multilingual_synsets())
    }

    /// Compiles a deterministic Double-Array FST from multilingual synsets.
    ///
    /// When a surface form appears in multiple synsets (polysemy), the top 2 highest-weight
    /// [`ConceptId`]s are retained (primary + secondary decay $\alpha \in [0.55, 0.75]$).
    pub fn from_synsets(synsets: &[ConceptSynset<'_>]) -> Self {
        let mut surface_map: BTreeMap<String, Vec<ConceptMatch>> = BTreeMap::new();
        for syn in synsets {
            if !syn.concept_id.is_valid() {
                continue;
            }
            let alpha = clamp_pivot_decay(syn.primary_alpha);
            for &surf in syn.surfaces {
                let norm = normalize_concept_surface(surf);
                if norm.is_empty() {
                    continue;
                }
                Self::insert_surface_candidate(&mut surface_map, norm.into_owned(), syn.concept_id, alpha);
                // Also register ASCII morphological stem for English/Romance plural/inflected query tolerance
                // only when the surface is single-word ASCII >= 4 chars.
                let norm_ref = normalize_concept_surface(surf);
                if norm_ref.is_ascii()
                    && norm_ref.len() >= 4
                    && !norm_ref.contains(' ')
                    && norm_ref.bytes().all(|b| b.is_ascii_alphabetic())
                {
                    let stemmed = light_stem(&norm_ref);
                    if stemmed.len() >= 3 && stemmed != norm_ref.as_ref() {
                        let stem_alpha = clamp_pivot_decay((alpha - 0.03).max(MIN_CONCEPT_PIVOT_DECAY));
                        Self::insert_surface_candidate(
                            &mut surface_map,
                            stemmed,
                            syn.concept_id,
                            stem_alpha,
                        );
                    }
                }
            }
        }
        let entries: Vec<(String, ConceptLookupResult)> = surface_map
            .into_iter()
            .filter_map(|(k, mut list)| {
                if list.is_empty() {
                    return None;
                }
                list.sort_by(|a, b| {
                    b.decay_alpha
                        .total_cmp(&a.decay_alpha)
                        .then_with(|| a.concept_id.0.cmp(&b.concept_id.0))
                });
                let res = if list.len() >= 2 {
                    let sec_alpha = clamp_pivot_decay(
                        list[1]
                            .decay_alpha
                            .min((list[0].decay_alpha - 0.05).max(MIN_CONCEPT_PIVOT_DECAY)),
                    );
                    ConceptLookupResult::pair(
                        list[0],
                        ConceptMatch::new(list[1].concept_id, sec_alpha),
                    )
                } else {
                    ConceptLookupResult::single(list[0])
                };
                Some((k, res))
            })
            .collect();
        Self::from_sorted_entries(&entries)
    }

    fn insert_surface_candidate(
        map: &mut BTreeMap<String, Vec<ConceptMatch>>,
        key: String,
        cid: ConceptId,
        alpha: f32,
    ) {
        let slot = map.entry(key).or_default();
        if let Some(existing) = slot.iter_mut().find(|m| m.concept_id == cid) {
            if alpha > existing.decay_alpha {
                existing.decay_alpha = alpha;
            }
        } else {
            slot.push(ConceptMatch::new(cid, alpha));
        }
    }

    /// Compiles a Double-Array FST directly from arbitrary `(surface, ConceptLookupResult)` pairs.
    pub fn from_entries(entries: &[(&str, ConceptLookupResult)]) -> Self {
        let mut dedup: BTreeMap<String, ConceptLookupResult> = BTreeMap::new();
        for (surf, res) in entries {
            let norm = normalize_concept_surface(surf);
            if !norm.is_empty() && !res.is_empty() {
                dedup.insert(norm.into_owned(), *res);
            }
        }
        let sorted: Vec<(String, ConceptLookupResult)> = dedup.into_iter().collect();
        Self::from_sorted_entries(&sorted)
    }

    fn from_sorted_entries(sorted: &[(String, ConceptLookupResult)]) -> Self {
        let mut outputs = Vec::with_capacity(sorted.len());
        let mut keys: Vec<(&[u8], u32)> = Vec::with_capacity(sorted.len());
        for (k, res) in sorted {
            let slice = res.as_slice();
            if slice.is_empty() {
                continue;
            }
            let payload = if slice.len() >= 2 {
                TerminalPayload {
                    primary_id: slice[0].concept_id.0 & CONCEPT_ID_MAX,
                    primary_alpha: clamp_pivot_decay(slice[0].decay_alpha),
                    secondary_id: slice[1].concept_id.0 & CONCEPT_ID_MAX,
                    secondary_alpha: clamp_pivot_decay(slice[1].decay_alpha),
                }
            } else {
                TerminalPayload {
                    primary_id: slice[0].concept_id.0 & CONCEPT_ID_MAX,
                    primary_alpha: clamp_pivot_decay(slice[0].decay_alpha),
                    secondary_id: NO_TERMINAL,
                    secondary_alpha: MIN_CONCEPT_PIVOT_DECAY,
                }
            };
            let out_id = outputs.len() as u32;
            outputs.push(payload);
            keys.push((k.as_bytes(), out_id));
        }

        let init_cap = (keys.len() * 6).max(512);
        let mut da = DoubleArrayBuilder {
            base: vec![0i32; init_cap],
            check: vec![-1i32; init_cap],
            term_idx: vec![NO_TERMINAL; init_cap],
            next_check_pos: 1,
        };
        // Root state resides at index 0.
        da.check[0] = 0;
        if !keys.is_empty() {
            da.build_node(&keys, 0, 0);
        }

        // Trim trailing unused slots while keeping at least root node 0.
        let mut used_len = da.check.len();
        while used_len > 1 && da.check[used_len - 1] < 0 {
            used_len -= 1;
        }
        da.base.truncate(used_len);
        da.check.truncate(used_len);
        da.term_idx.truncate(used_len);

        Self {
            base: da.base,
            check: da.check,
            term_idx: da.term_idx,
            outputs,
            num_surfaces: keys.len(),
        }
    }

    /// Returns the number of distinct surface entries compiled into the FST.
    #[inline]
    pub fn num_surfaces(&self) -> usize {
        self.num_surfaces
    }

    /// Returns the number of Double-Array automaton states.
    #[inline]
    pub fn num_states(&self) -> usize {
        self.base.len()
    }

    /// Zero-allocation $O(|w|)$ exact lookup over an already-normalized UTF-8 surface string.
    #[inline]
    pub fn lookup_exact(&self, normalized_surface: &str) -> ConceptLookupResult {
        if normalized_surface.is_empty() || self.base.is_empty() {
            return ConceptLookupResult::empty();
        }
        let mut state = 0usize;
        for &b in normalized_surface.as_bytes() {
            let b_off = (self.base[state] as isize) + (b as isize) + 1;
            if b_off <= 0 {
                return ConceptLookupResult::empty();
            }
            let next = b_off as usize;
            if next >= self.check.len() || self.check[next] != state as i32 {
                return ConceptLookupResult::empty();
            }
            state = next;
        }
        let tid = self.term_idx[state];
        if (tid as usize) < self.outputs.len() {
            self.outputs[tid as usize].to_lookup_result()
        } else {
            ConceptLookupResult::empty()
        }
    }

    /// Resolves a raw token in $O(|w|)$ time, normalizing case/width/punctuation and falling back
    /// to deterministic light morphological stemming for inflected ASCII tokens.
    pub fn lookup_token(&self, raw_token: &str) -> ConceptLookupResult {
        let norm = normalize_concept_surface(raw_token);
        if norm.is_empty() {
            return ConceptLookupResult::empty();
        }
        let exact = self.lookup_exact(&norm);
        if !exact.is_empty() {
            return exact;
        }
        if norm.is_ascii() && norm.len() >= 4 && norm.bytes().all(|b| b.is_ascii_alphabetic()) {
            let stem = light_stem(&norm);
            let stemmed = self.lookup_exact(&stem);
            if !stemmed.is_empty() {
                return stemmed;
            }
        }
        // Basic European/Russian/Arabic inflection fallback (plural -s/-en/-es, Arabic definite/conjunction proclitics).
        for ar_pre in ["و", "ف", "ب", "ل", "ك", "ال", "وال", "بال", "فال", "كال", "لل"] {
            if let Some(stripped) = norm.strip_prefix(ar_pre) {
                if stripped.chars().count() >= 3 {
                    let ar = self.lookup_exact(stripped);
                    if !ar.is_empty() {
                        return ar;
                    }
                }
            }
        }
        for suf in ["en", "es", "er", "s", "а", "ы", "и", "ов", "들", "은", "는", "이", "가", "을", "를", "의", "에"] {
            if let Some(stem) = norm.strip_suffix(suf) {
                if stem.chars().count() >= 2 {
                    let hit = self.lookup_exact(stem);
                    if !hit.is_empty() {
                        return hit;
                    }
                }
            }
        }
        ConceptLookupResult::empty()
    }

    /// Scans arbitrary multilingual text (both whitespace-delimited EN/DE/FR/ES/RU/KO/AR and
    /// unsegmented JA/ZH runs + multi-word phrases like `"base de données"` / `"قاعدة البيانات"`)
    /// in linear $O(|T|)$ time, returning deduplicated [`ConceptMatch`]es sorted deterministically.
    pub fn resolve_text_concepts(&self, text: &str) -> Vec<ConceptMatch> {
        self.scan_text_concepts(text, true)
    }

    /// Scans document text in linear $O(|T|)$ time, preserving every matched token/compound
    /// occurrence so per-document BM25 term frequency (`tf`) reflects repeated mentions.
    pub fn resolve_document_concept_occurrences(&self, text: &str) -> Vec<ConceptMatch> {
        self.scan_text_concepts(text, false)
    }

    #[inline]
    fn longest_fst_prefix_match(
        &self,
        norm: &str,
        start_idx: usize,
        start_ch: char,
    ) -> Option<(usize, ConceptLookupResult)> {
        let bytes = norm.as_bytes();
        let mut state = 0usize;
        let mut longest: Option<(usize, ConceptLookupResult)> = None;
        let mut cur = start_idx;
        while cur < bytes.len() {
            let b = bytes[cur];
            let b_off = (self.base[state] as isize) + (b as isize) + 1;
            if b_off <= 0 {
                break;
            }
            let next = b_off as usize;
            if next >= self.check.len() || self.check[next] != state as i32 {
                break;
            }
            state = next;
            cur += 1;
            if norm.is_char_boundary(cur) {
                let tid = self.term_idx[state];
                if (tid as usize) < self.outputs.len() {
                    let end_is_cjk = if bytes[cur - 1] < 0x80 {
                        false
                    } else {
                        is_cjk_or_kana_char(norm[..cur].chars().next_back().unwrap_or(start_ch))
                    };
                    let next_is_non_cjk_word = if cur >= bytes.len() {
                        false
                    } else if bytes[cur] < 0x80 {
                        bytes[cur].is_ascii_alphanumeric()
                    } else {
                        norm[cur..].chars().next().is_some_and(is_word_char_non_cjk)
                    };
                    if end_is_cjk || !next_is_non_cjk_word {
                        let res = self.outputs[tid as usize].to_lookup_result();
                        longest = Some((cur, res));
                    }
                }
            }
        }
        longest
    }

    fn scan_text_concepts(&self, text: &str, deduplicate: bool) -> Vec<ConceptMatch> {
        if text.is_empty() || self.base.is_empty() {
            return Vec::new();
        }
        let norm = normalize_text_for_scan(text);
        let bytes = norm.as_bytes();
        let mut out: Vec<ConceptMatch> = Vec::with_capacity(8);

        let mut idx = 0usize;
        let mut prev_non_cjk_word = false;
        while idx < bytes.len() {
            let b0 = bytes[idx];
            let (ch, ch_len, is_cjk, is_alnum) = if b0 < 0x80 {
                let c = b0 as char;
                (c, 1usize, false, b0.is_ascii_alphanumeric())
            } else {
                let c = norm[idx..].chars().next().unwrap();
                let cl = c.len_utf8();
                let cjk = is_cjk_or_kana_char(c);
                (c, cl, cjk, cjk || c.is_alphanumeric())
            };
            let valid_start = is_cjk || (is_alnum && !prev_non_cjk_word);

            if valid_start {
                if let Some((end_pos, res)) = self.longest_fst_prefix_match(&norm, idx, ch) {
                    emit_lookup_matches(&mut out, res, deduplicate);
                    let next_idx = end_pos.max(idx + ch_len);
                    prev_non_cjk_word = false;
                    idx = next_idx;
                    continue;
                } else if !is_cjk && is_alnum {
                    // Find current non-CJK word boundary `[idx..w_end]`.
                    let mut w_end = idx + ch_len;
                    while w_end < bytes.len() {
                        if bytes[w_end] < 0x80 {
                            if bytes[w_end].is_ascii_alphanumeric() {
                                w_end += 1;
                            } else {
                                break;
                            }
                        } else {
                            let wc = norm[w_end..].chars().next().unwrap();
                            if is_word_char_non_cjk(wc) {
                                w_end += wc.len_utf8();
                            } else {
                                break;
                            }
                        }
                    }

                    // If the word carries an attached Arabic proclitic conjunction/preposition
                    // (e.g. `وقاعدة البيانات` -> `و` + `قاعدة البيانات`), re-run the multi-word
                    // FST prefix scan immediately after the proclitic so compounds match cleanly.
                    let word = &norm[idx..w_end];
                    if !word.is_ascii() {
                        let mut best_ar_compound: Option<(usize, ConceptLookupResult)> = None;
                        for ar_pre in ["و", "ف", "ب", "ل", "ك", "ال", "وال", "بال", "فال", "كال", "لل"] {
                            if let Some(rem_word) = word.strip_prefix(ar_pre) {
                                if rem_word.chars().count() >= 3 {
                                    let sub_idx = idx + ar_pre.len();
                                    let sub_ch = rem_word.chars().next().unwrap_or(ch);
                                    if let Some((end_pos, res)) =
                                        self.longest_fst_prefix_match(&norm, sub_idx, sub_ch)
                                    {
                                        if best_ar_compound.is_none_or(|(prev_end, _)| end_pos > prev_end) {
                                            best_ar_compound = Some((end_pos, res));
                                        }
                                    }
                                }
                            }
                        }
                        if let Some((end_pos, res)) = best_ar_compound {
                            emit_lookup_matches(&mut out, res, deduplicate);
                            prev_non_cjk_word = false;
                            idx = end_pos.max(w_end);
                            continue;
                        }
                    }

                    // Fallback single-word morphological / suffix lookup.
                    let res = self.lookup_token_normalized(word);
                    emit_lookup_matches(&mut out, res, deduplicate);
                    prev_non_cjk_word = false;
                    idx = w_end;
                    continue;
                }
            }

            prev_non_cjk_word = is_alnum && !is_cjk;
            idx += ch_len;
        }

        if deduplicate {
            out.sort_by(|a, b| {
                b.decay_alpha
                    .total_cmp(&a.decay_alpha)
                    .then_with(|| a.concept_id.0.cmp(&b.concept_id.0))
            });
        }
        out
    }

    /// Serializes the compiled Double-Array FST into a compact, self-verifying binary blob.
    pub fn to_bytes(&self) -> Vec<u8> {
        let num_states = self.base.len() as u32;
        let num_outputs = self.outputs.len() as u32;
        let num_surfaces = self.num_surfaces as u32;
        let payload_bytes = 28 + (self.base.len() * 12) + (self.outputs.len() * 16);
        let mut buf = Vec::with_capacity(payload_bytes);

        buf.extend_from_slice(&FST_MAGIC);
        buf.extend_from_slice(&FST_VERSION.to_le_bytes());
        buf.extend_from_slice(&num_states.to_le_bytes());
        buf.extend_from_slice(&num_outputs.to_le_bytes());
        buf.extend_from_slice(&num_surfaces.to_le_bytes());

        for &b in &self.base {
            buf.extend_from_slice(&b.to_le_bytes());
        }
        for &c in &self.check {
            buf.extend_from_slice(&c.to_le_bytes());
        }
        for &t in &self.term_idx {
            buf.extend_from_slice(&t.to_le_bytes());
        }
        for out in &self.outputs {
            buf.extend_from_slice(&out.primary_id.to_le_bytes());
            buf.extend_from_slice(&out.primary_alpha.to_bits().to_le_bytes());
            buf.extend_from_slice(&out.secondary_id.to_le_bytes());
            buf.extend_from_slice(&out.secondary_alpha.to_bits().to_le_bytes());
        }

        let checksum = fnv1a64(&buf);
        buf.extend_from_slice(&checksum.to_le_bytes());
        buf
    }

    /// Deserializes and validates a [`ConceptPivotFst`] from bytes produced by [`Self::to_bytes`].
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ConceptCsrError> {
        if bytes.len() < 28 {
            return Err(ConceptCsrError::TruncatedInput);
        }
        if bytes[0..4] != FST_MAGIC {
            return Err(ConceptCsrError::InvalidMagic);
        }
        let version = read_u32_le(bytes, 4);
        if version != FST_VERSION {
            return Err(ConceptCsrError::UnsupportedVersion(version));
        }
        let num_states = read_u32_le(bytes, 8) as usize;
        let num_outputs = read_u32_le(bytes, 12) as usize;
        let num_surfaces = read_u32_le(bytes, 16) as usize;

        let states_bytes = num_states
            .checked_mul(12)
            .ok_or(ConceptCsrError::TruncatedInput)?;
        let outputs_bytes = num_outputs
            .checked_mul(16)
            .ok_or(ConceptCsrError::TruncatedInput)?;
        let expected_len = 20usize
            .checked_add(states_bytes)
            .and_then(|v| v.checked_add(outputs_bytes))
            .and_then(|v| v.checked_add(8))
            .ok_or(ConceptCsrError::TruncatedInput)?;
        if bytes.len() != expected_len {
            return Err(ConceptCsrError::TruncatedInput);
        }

        let stored_checksum = read_u64_le(bytes, expected_len - 8);
        let actual_checksum = fnv1a64(&bytes[..expected_len - 8]);
        if stored_checksum != actual_checksum {
            return Err(ConceptCsrError::ChecksumMismatch);
        }
        if num_states == 0 {
            return Err(ConceptCsrError::CorruptAutomaton("num_states must be >= 1"));
        }

        let mut pos = 20usize;
        let mut base = Vec::with_capacity(num_states);
        for _ in 0..num_states {
            base.push(read_i32_le(bytes, pos));
            pos += 4;
        }
        let mut check = Vec::with_capacity(num_states);
        for _ in 0..num_states {
            let c = read_i32_le(bytes, pos);
            if c >= num_states as i32 {
                return Err(ConceptCsrError::CorruptAutomaton("check parent out of bounds"));
            }
            check.push(c);
            pos += 4;
        }
        let mut term_idx = Vec::with_capacity(num_states);
        for _ in 0..num_states {
            let t = read_u32_le(bytes, pos);
            if t != NO_TERMINAL && (t as usize) >= num_outputs {
                return Err(ConceptCsrError::CorruptAutomaton("terminal index out of bounds"));
            }
            term_idx.push(t);
            pos += 4;
        }
        let mut outputs = Vec::with_capacity(num_outputs);
        for _ in 0..num_outputs {
            let primary_id = read_u32_le(bytes, pos);
            let primary_alpha = f32::from_bits(read_u32_le(bytes, pos + 4));
            let secondary_id = read_u32_le(bytes, pos + 8);
            let secondary_alpha = f32::from_bits(read_u32_le(bytes, pos + 12));
            pos += 16;
            if primary_id > CONCEPT_ID_MAX {
                return Err(ConceptCsrError::OutOfRangeConceptId(primary_id));
            }
            if secondary_id != NO_TERMINAL && secondary_id > CONCEPT_ID_MAX {
                return Err(ConceptCsrError::OutOfRangeConceptId(secondary_id));
            }
            outputs.push(TerminalPayload {
                primary_id,
                primary_alpha: clamp_pivot_decay(primary_alpha),
                secondary_id,
                secondary_alpha: clamp_pivot_decay(secondary_alpha),
            });
        }

        Ok(Self {
            base,
            check,
            term_idx,
            outputs,
            num_surfaces,
        })
    }
}

struct DoubleArrayBuilder {
    base: Vec<i32>,
    check: Vec<i32>,
    term_idx: Vec<u32>,
    next_check_pos: usize,
}

impl DoubleArrayBuilder {
    fn ensure_len(&mut self, needed: usize) {
        if needed >= self.base.len() {
            let new_len = (needed + 512).max(self.base.len() * 2);
            self.base.resize(new_len, 0);
            self.check.resize(new_len, -1);
            self.term_idx.resize(new_len, NO_TERMINAL);
        }
    }

    fn build_node(&mut self, keys: &[(&[u8], u32)], depth: usize, state: usize) {
        let mut idx = 0usize;
        if keys[0].0.len() == depth {
            self.term_idx[state] = keys[0].1;
            idx = 1;
        }
        if idx >= keys.len() {
            return;
        }

        // Collect distinct transition bytes at `depth` from sorted `keys[idx..]`.
        let mut children: Vec<(u8, usize, usize)> = Vec::new();
        let mut seg_start = idx;
        while seg_start < keys.len() {
            let b = keys[seg_start].0[depth];
            let mut seg_end = seg_start + 1;
            while seg_end < keys.len() && keys[seg_end].0[depth] == b {
                seg_end += 1;
            }
            children.push((b, seg_start, seg_end));
            seg_start = seg_end;
        }

        let first_code = (children[0].0 as usize) + 1;
        let last_code = (children[children.len() - 1].0 as usize) + 1;

        // Advance `next_check_pos` past dense occupied regions so construction remains O(N).
        while self.next_check_pos < self.check.len() && self.check[self.next_check_pos] >= 0 {
            self.next_check_pos += 1;
        }

        let mut pos = self.next_check_pos.max(first_code);
        let base_val: i32 = loop {
            self.ensure_len(pos + last_code + 2);
            if self.check[pos] >= 0 {
                pos += 1;
                continue;
            }
            let cand_base = (pos as isize) - (first_code as isize);
            let mut fits = true;
            for &(b, _, _) in &children {
                let target = (cand_base + (b as isize) + 1) as usize;
                self.ensure_len(target + 1);
                if self.check[target] >= 0 {
                    fits = false;
                    break;
                }
            }
            if fits {
                break cand_base as i32;
            }
            pos += 1;
        };

        self.base[state] = base_val;
        let mut child_states = Vec::with_capacity(children.len());
        for &(b, s, e) in &children {
            let target = ((base_val as isize) + (b as isize) + 1) as usize;
            self.check[target] = state as i32;
            child_states.push((target, s, e));
        }

        for (child_state, s, e) in child_states {
            self.build_node(&keys[s..e], depth + 1, child_state);
        }
    }
}

impl ConceptPivotFst {
    #[inline]
    fn lookup_token_normalized(&self, norm: &str) -> ConceptLookupResult {
        if norm.is_empty() {
            return ConceptLookupResult::empty();
        }
        if norm.is_ascii() {
            if norm.len() >= 4 && norm.bytes().all(|b| b.is_ascii_alphabetic()) {
                let stem = light_stem(norm);
                let stemmed = self.lookup_exact(&stem);
                if !stemmed.is_empty() {
                    return stemmed;
                }
            }
            for suf in ["en", "es", "er", "s"] {
                if let Some(stem) = norm.strip_suffix(suf) {
                    if stem.len() >= 3 {
                        let hit = self.lookup_exact(stem);
                        if !hit.is_empty() {
                            return hit;
                        }
                    }
                }
            }
            return ConceptLookupResult::empty();
        }
        for ar_pre in ["و", "ف", "ب", "ل", "ك", "ال", "وال", "بال", "فال", "كال", "لل"] {
            if let Some(stripped) = norm.strip_prefix(ar_pre) {
                if stripped.chars().count() >= 3 {
                    let ar = self.lookup_exact(stripped);
                    if !ar.is_empty() {
                        return ar;
                    }
                }
            }
        }
        for suf in ["en", "es", "er", "s", "а", "ы", "и", "ов", "들", "은", "는", "이", "가", "을", "를", "의", "에"] {
            if let Some(stem) = norm.strip_suffix(suf) {
                if stem.chars().count() >= 2 {
                    let hit = self.lookup_exact(stem);
                    if !hit.is_empty() {
                        return hit;
                    }
                }
            }
        }
        ConceptLookupResult::empty()
    }
}

#[inline]
fn emit_lookup_matches(out: &mut Vec<ConceptMatch>, res: ConceptLookupResult, deduplicate: bool) {
    if deduplicate {
        record_lookup_matches_vec(out, res);
    } else {
        out.extend_from_slice(res.as_slice());
    }
}

#[inline]
fn record_lookup_matches_vec(out: &mut Vec<ConceptMatch>, res: ConceptLookupResult) {
    for &m in res.as_slice() {
        if let Some(existing) = out.iter_mut().find(|x| x.concept_id == m.concept_id) {
            if m.decay_alpha > existing.decay_alpha {
                existing.decay_alpha = m.decay_alpha;
            }
        } else {
            out.push(m);
        }
    }
}

#[inline]
fn is_cjk_or_kana_char(c: char) -> bool {
    is_kanji(c) || is_katakana(c) || ('\u{3040}'..='\u{309f}').contains(&c)
}

#[inline]
fn is_word_char_non_cjk(c: char) -> bool {
    c.is_alphanumeric() && !is_cjk_or_kana_char(c)
}

fn normalize_text_for_scan(text: &str) -> Cow<'_, str> {
    if text.is_ascii() {
        let bytes = text.as_bytes();
        let mut prev_space = false;
        let mut needs_ascii_norm = false;
        for &b in bytes {
            if b.is_ascii_uppercase()
                || matches!(b, b'\t' | b'\n' | b'\r' | 0x0B | 0x0C)
                || (b == b' ' && prev_space)
            {
                needs_ascii_norm = true;
                break;
            }
            prev_space = b == b' ';
        }
        if !needs_ascii_norm {
            return Cow::Borrowed(text);
        }
        let mut out = Vec::with_capacity(bytes.len());
        let mut last_space = false;
        for &b in bytes {
            if b.is_ascii_whitespace() {
                if !last_space {
                    out.push(b' ');
                    last_space = true;
                }
            } else {
                out.push(b.to_ascii_lowercase());
                last_space = false;
            }
        }
        return Cow::Owned(String::from_utf8(out).unwrap_or_default());
    }

    let mut prev_ws = false;
    let mut needs_norm = false;
    for c in text.chars() {
        if c.is_whitespace() {
            if c != ' ' || prev_ws {
                needs_norm = true;
                break;
            }
            prev_ws = true;
        } else {
            prev_ws = false;
            if c.is_uppercase()
                || matches!(c, '０'..='９' | 'Ａ'..='Ｚ' | 'ａ'..='ｚ')
                || is_arabic_diacritic_or_tatweel(c)
            {
                needs_norm = true;
                break;
            }
        }
    }
    if !needs_norm {
        return Cow::Borrowed(text);
    }
    let mut out = String::with_capacity(text.len());
    let mut last_space = false;
    for c in text.chars() {
        if is_arabic_diacritic_or_tatweel(c) {
            continue;
        }
        if c.is_whitespace() {
            if !last_space {
                out.push(' ');
                last_space = true;
            }
            continue;
        }
        last_space = false;
        match c {
            '０'..='９' => out.push((b'0' + (c as u32 - '０' as u32) as u8) as char),
            'Ａ'..='Ｚ' => out.push((b'a' + (c as u32 - 'Ａ' as u32) as u8) as char),
            'ａ'..='ｚ' => out.push((b'a' + (c as u32 - 'ａ' as u32) as u8) as char),
            _ => {
                for lc in c.to_lowercase() {
                    out.push(lc);
                }
            }
        }
    }
    Cow::Owned(out)
}

// ============================================================================
// 40-bit Fact Bloom (`FactMetaV2::content_bloom40`) & 64-Kbit Shard Bloom Helpers
// ============================================================================

/// Computes the single-bit 40-bit content-feature Bloom mask (`0..40`) for a [`ConceptId`],
/// compatible with `FactMetaV2::content_bloom40()`.
#[inline]
pub fn concept_bloom40_bit(concept: ConceptId) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    h ^= FACT_BLOOM40_CONCEPT_TAG as u64;
    h = h.wrapping_mul(0x0000_0100_0000_01b3);
    for &b in &concept.to_u24_le_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    1u64 << ((h % 40) as u32)
}

/// Folds a slice of [`ConceptId`]s into an existing 40-bit `FactMetaV2::content_bloom40` mask.
#[inline]
pub fn fold_concepts_into_bloom40(existing_bloom40: u64, concepts: &[ConceptId]) -> u64 {
    let mut mask = existing_bloom40 & BLOOM40_MASK;
    for &cid in concepts {
        mask |= concept_bloom40_bit(cid);
    }
    mask & BLOOM40_MASK
}

/// Packs a 40-bit Bloom mask and a 24-bit `.bsrc` byte length into `FactMetaV2::content_bloom_and_span_len`.
#[inline]
pub const fn pack_fact_meta_v2_bloom_and_span(bloom40: u64, span_len: u32) -> u64 {
    ((bloom40 & BLOOM40_MASK) << 24) | ((span_len & CONCEPT_ID_MAX) as u64)
}

/// Zero-false-negative check whether `fact_bloom40` may contain `concept`.
#[inline]
pub fn bloom40_may_contain_concept(fact_bloom40: u64, concept: ConceptId) -> bool {
    let bit = concept_bloom40_bit(concept);
    (fact_bloom40 & bit) == bit
}

/// Zero-false-negative check whether `fact_bloom40` may contain at least one concept in `concepts`.
#[inline]
pub fn bloom40_may_contain_any_concept(fact_bloom40: u64, concepts: &[ConceptId]) -> bool {
    let mut query_mask = 0u64;
    for &c in concepts {
        query_mask |= concept_bloom40_bit(c);
    }
    (fact_bloom40 & query_mask) != 0
}

/// Computes the 2 bit indices (`0..65536`) in the 64-Kbit `TAG_SHARD_BLOOM` filter for `concept`,
/// using the exact FNV-1a + rotate-right-17 golden-ratio double hash of `.bpack` v2.
#[inline]
pub fn shard_bloom64k_hashes(concept: ConceptId) -> (usize, usize) {
    let key = (concept.raw() & CONCEPT_ID_MAX) as u64;
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    h1 ^= SHARD_BLOOM_CONCEPT_DOMAIN as u64;
    h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
    for &b in &key.to_le_bytes() {
        h1 ^= b as u64;
        h1 = h1.wrapping_mul(0x0000_0100_0000_01b3);
    }
    let h2 = h1.rotate_right(17).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    ((h1 & 0xffff) as usize, (h2 & 0xffff) as usize)
}

/// Folds `concept` into a 64-Kbit (`8,192`-byte) `TAG_SHARD_BLOOM` buffer.
#[inline]
pub fn fold_concept_into_shard_bloom64k(bloom: &mut [u8], concept: ConceptId) {
    if bloom.len() < SHARD_BLOOM_64K_BYTES {
        return;
    }
    let (b1, b2) = shard_bloom64k_hashes(concept);
    bloom[b1 >> 3] |= 1u8 << (b1 & 7);
    bloom[b2 >> 3] |= 1u8 << (b2 & 7);
}

/// Zero-false-negative check whether a 64-Kbit `TAG_SHARD_BLOOM` buffer may contain `concept`.
#[inline]
pub fn shard_bloom64k_may_contain_concept(bloom: &[u8], concept: ConceptId) -> bool {
    if bloom.len() < SHARD_BLOOM_64K_BYTES {
        return true;
    }
    let (b1, b2) = shard_bloom64k_hashes(concept);
    ((bloom[b1 >> 3] >> (b1 & 7)) & 1) != 0 && ((bloom[b2 >> 3] >> (b2 & 7)) & 1) != 0
}

/// Zero-false-negative check whether a 64-Kbit `TAG_SHARD_BLOOM` buffer may contain any concept in `concepts`.
#[inline]
pub fn shard_bloom64k_may_contain_any(bloom: &[u8], concepts: &[ConceptId]) -> bool {
    if concepts.is_empty() {
        return false;
    }
    if bloom.len() < SHARD_BLOOM_64K_BYTES {
        return true;
    }
    concepts
        .iter()
        .any(|&c| shard_bloom64k_may_contain_concept(bloom, c))
}

// ============================================================================
// `TAG_CONCEPT_CSR = 17` Block-Max WAND Inverted Index
// ============================================================================

/// Original-language fact record stored in [`ConceptCsrIndex`] without translation loss.
#[derive(Clone, Debug, PartialEq)]
pub struct ConceptFactRecord {
    pub fact_id: u64,
    pub span_start: u64,
    pub span_len: u32,
    pub doc_len: u32,
    pub content_bloom40: u64,
    pub verbatim_text: String,
}

/// Cross-lingual search hit returning the original-language fact ID and verbatim `.bsrc` span.
#[derive(Clone, Debug, PartialEq)]
pub struct ConceptSearchHit {
    pub dense_doc_id: u32,
    pub fact_id: u64,
    pub score: f64,
    pub matched_concepts: Vec<ConceptId>,
    pub span_start: u64,
    pub span_len: u32,
}

/// Telemetry counters returned by Block-Max WAND execution on [`ConceptCsrIndex`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ConceptWandStats {
    pub shard_bloom_checked: bool,
    pub shard_bloom_passed: bool,
    pub blocks_skipped: usize,
    pub postings_evaluated: usize,
    pub bloom40_filtered: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct ConceptPosting {
    doc_id: u32,
    tf_weighted: f32,
    score: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct ConceptBlockSkip {
    max_doc_id: u32,
    max_score: f32,
    start_idx: u32,
    end_idx: u32,
}

#[derive(Clone, Debug, PartialEq)]
struct ConceptPostingList {
    concept_id: ConceptId,
    idf: f32,
    max_score: f32,
    blocks: Vec<ConceptBlockSkip>,
    postings: Vec<ConceptPosting>,
}

/// Block-Max WAND BM25 inverted index (`TAG_CONCEPT_CSR = 17`) keyed by 24-bit [`ConceptId`]s,
/// preserving 100% untranslated original-language fact IDs and `.bsrc` byte spans.
#[derive(Clone, Debug, PartialEq)]
pub struct ConceptCsrIndex {
    facts: Vec<ConceptFactRecord>,
    raw_tf: BTreeMap<ConceptId, Vec<(u32, f32)>>,
    lists: BTreeMap<ConceptId, ConceptPostingList>,
    shard_bloom: Vec<u8>,
    avgdl: f64,
    finalized: bool,
}

impl Default for ConceptCsrIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl ConceptCsrIndex {
    /// Creates an empty [`ConceptCsrIndex`].
    pub fn new() -> Self {
        Self {
            facts: Vec::new(),
            raw_tf: BTreeMap::new(),
            lists: BTreeMap::new(),
            shard_bloom: vec![0u8; SHARD_BLOOM_64K_BYTES],
            avgdl: 1.0,
            finalized: true,
        }
    }

    /// Indexes an original-language fact statement without translating or mutating its text.
    /// Returns the assigned dense document ID (`0..num_facts`).
    pub fn add_fact(
        &mut self,
        fact_id: u64,
        verbatim_text: &str,
        span_start: u64,
        span_len: u32,
        fst: &ConceptPivotFst,
    ) -> u32 {
        let matches = fst.resolve_document_concept_occurrences(verbatim_text);
        self.add_fact_with_concepts(fact_id, verbatim_text, span_start, span_len, &matches)
    }

    /// Indexes an original-language fact with pre-resolved [`ConceptMatch`] pivots.
    pub fn add_fact_with_concepts(
        &mut self,
        fact_id: u64,
        verbatim_text: &str,
        span_start: u64,
        span_len: u32,
        matches: &[ConceptMatch],
    ) -> u32 {
        let dense_id = self.facts.len() as u32;
        let doc_len = estimate_multilingual_unit_count(verbatim_text).max(1) as u32;
        let cids: Vec<ConceptId> = matches.iter().map(|m| m.concept_id).collect();
        let bloom40 = fold_concepts_into_bloom40(0, &cids);

        for m in matches {
            fold_concept_into_shard_bloom64k(&mut self.shard_bloom, m.concept_id);
            let list = self.raw_tf.entry(m.concept_id).or_default();
            if let Some(last) = list.last_mut().filter(|(d, _)| *d == dense_id) {
                last.1 += clamp_pivot_decay(m.decay_alpha);
            } else {
                list.push((dense_id, clamp_pivot_decay(m.decay_alpha)));
            }
        }

        self.facts.push(ConceptFactRecord {
            fact_id,
            span_start,
            span_len,
            doc_len,
            content_bloom40: bloom40,
            verbatim_text: verbatim_text.to_string(),
        });
        self.finalized = false;
        dense_id
    }

    /// Compiles per-concept Okapi BM25 scores and 128-posting Block-Max WAND skip headers.
    pub fn finalize(&mut self) {
        let n_docs = self.facts.len();
        if n_docs == 0 {
            self.lists.clear();
            self.avgdl = 1.0;
            self.finalized = true;
            return;
        }
        let total_len: u64 = self.facts.iter().map(|f| f.doc_len as u64).sum();
        self.avgdl = (total_len as f64 / n_docs as f64).max(1.0);

        self.lists.clear();
        let n_f = n_docs as f64;
        for (&cid, raw_postings) in &self.raw_tf {
            if raw_postings.is_empty() {
                continue;
            }
            let df = raw_postings.len() as f64;
            let idf = ((n_f - df + 0.5) / (df + 0.5) + 1.0).ln().max(0.05);

            let mut postings = Vec::with_capacity(raw_postings.len());
            let mut list_max_score = 0.0f32;
            for &(doc_id, tf_w) in raw_postings {
                let dl = self.facts[doc_id as usize].doc_len as f64;
                let s = bm25_term_score(tf_w as f64, dl, self.avgdl, idf, 1.2, 0.75) as f32;
                if s > list_max_score {
                    list_max_score = s;
                }
                postings.push(ConceptPosting {
                    doc_id,
                    tf_weighted: tf_w,
                    score: s,
                });
            }

            let mut blocks = Vec::with_capacity(postings.len().div_ceil(CONCEPT_WAND_BLOCK_SIZE));
            let mut start = 0usize;
            while start < postings.len() {
                let end = (start + CONCEPT_WAND_BLOCK_SIZE).min(postings.len());
                let max_doc_id = postings[end - 1].doc_id;
                let max_score = postings[start..end]
                    .iter()
                    .map(|p| p.score)
                    .fold(0.0f32, f32::max);
                blocks.push(ConceptBlockSkip {
                    max_doc_id,
                    max_score,
                    start_idx: start as u32,
                    end_idx: end as u32,
                });
                start = end;
            }

            self.lists.insert(
                cid,
                ConceptPostingList {
                    concept_id: cid,
                    idf: idf as f32,
                    max_score: list_max_score,
                    blocks,
                    postings,
                },
            );
        }
        self.finalized = true;
    }

    #[inline]
    pub fn num_facts(&self) -> usize {
        self.facts.len()
    }

    #[inline]
    pub fn num_concepts(&self) -> usize {
        if self.finalized {
            self.lists.len()
        } else {
            self.raw_tf.len()
        }
    }

    /// Returns a reference to the 64-Kbit (`8,192`-byte) shard Bloom filter.
    #[inline]
    pub fn shard_bloom_bytes(&self) -> &[u8] {
        &self.shard_bloom
    }

    /// Returns the original-language fact metadata for `dense_doc_id`.
    #[inline]
    pub fn fact_record(&self, dense_doc_id: u32) -> Option<&ConceptFactRecord> {
        self.facts.get(dense_doc_id as usize)
    }

    /// Returns the 100% untranslated original-language fact statement for `dense_doc_id`.
    #[inline]
    pub fn verbatim_fact_text(&self, dense_doc_id: u32) -> Option<&str> {
        self.facts
            .get(dense_doc_id as usize)
            .map(|r| r.verbatim_text.as_str())
    }

    /// Slices the exact untranslated original-language `.bsrc` byte span for `hit`.
    #[inline]
    pub fn extract_bsrc_span<'a>(&self, bsrc: &'a str, hit: &ConceptSearchHit) -> Option<&'a str> {
        let start = usize::try_from(hit.span_start).ok()?;
        let end = start.checked_add(hit.span_len as usize)?;
        if end <= bsrc.len() && bsrc.is_char_boundary(start) && bsrc.is_char_boundary(end) {
            Some(&bsrc[start..end])
        } else {
            None
        }
    }

    /// Resolves `query` via `fst` and executes Block-Max WAND retrieval over `TAG_CONCEPT_CSR`.
    /// Must call [`Self::finalize`] after adding facts (or use [`Self::search_concepts`]).
    pub fn search(
        &self,
        query: &str,
        fst: &ConceptPivotFst,
        top_k: usize,
    ) -> Vec<ConceptSearchHit> {
        let q_concepts = fst.resolve_text_concepts(query);
        self.search_concepts(&q_concepts, top_k).0
    }

    /// Executes Block-Max WAND retrieval over pre-resolved query [`ConceptMatch`] pivots,
    /// using the 64-Kbit shard Bloom filter and 40-bit per-fact Bloom filter as zero-false-negative prefilters.
    pub fn search_concepts(
        &self,
        query_concepts: &[ConceptMatch],
        top_k: usize,
    ) -> (Vec<ConceptSearchHit>, ConceptWandStats) {
        let mut stats = ConceptWandStats::default();
        if query_concepts.is_empty() || top_k == 0 || self.facts.is_empty() {
            return (Vec::new(), stats);
        }
        debug_assert!(self.finalized, "ConceptCsrIndex::finalize() must be called before search");

        // Deduplicate query concepts (retaining max decay_alpha per ConceptId).
        let mut dedup_q: Vec<ConceptMatch> = Vec::with_capacity(query_concepts.len());
        for qm in query_concepts {
            let clamped = clamp_pivot_decay(qm.decay_alpha);
            if let Some(existing) = dedup_q.iter_mut().find(|x| x.concept_id == qm.concept_id) {
                if clamped > existing.decay_alpha {
                    existing.decay_alpha = clamped;
                }
            } else {
                dedup_q.push(ConceptMatch {
                    concept_id: qm.concept_id,
                    decay_alpha: clamped,
                });
            }
        }

        let q_ids: Vec<ConceptId> = dedup_q.iter().map(|m| m.concept_id).collect();
        stats.shard_bloom_checked = true;
        if !shard_bloom64k_may_contain_any(&self.shard_bloom, &q_ids) {
            stats.shard_bloom_passed = false;
            return (Vec::new(), stats);
        }
        stats.shard_bloom_passed = true;

        struct WandCursor<'a> {
            list: &'a ConceptPostingList,
            q_weight: f64,
            upper_bound: f64,
            block_idx: usize,
            post_idx: usize,
            cur_doc: u32,
        }

        impl<'a> WandCursor<'a> {
            #[inline]
            fn advance_to(&mut self, target_doc: u32, stats: &mut ConceptWandStats) {
                if self.cur_doc >= target_doc {
                    return;
                }
                while self.block_idx < self.list.blocks.len()
                    && self.list.blocks[self.block_idx].max_doc_id < target_doc
                {
                    self.block_idx += 1;
                    stats.blocks_skipped += 1;
                }
                if self.block_idx >= self.list.blocks.len() {
                    self.cur_doc = u32::MAX;
                    return;
                }
                let blk = &self.list.blocks[self.block_idx];
                if self.post_idx < blk.start_idx as usize {
                    self.post_idx = blk.start_idx as usize;
                }
                let end = blk.end_idx as usize;
                while self.post_idx < end && self.list.postings[self.post_idx].doc_id < target_doc {
                    self.post_idx += 1;
                }
                if self.post_idx < self.list.postings.len() {
                    self.cur_doc = self.list.postings[self.post_idx].doc_id;
                    while self.block_idx < self.list.blocks.len()
                        && (self.post_idx as u32) >= self.list.blocks[self.block_idx].end_idx
                    {
                        self.block_idx += 1;
                    }
                } else {
                    self.cur_doc = u32::MAX;
                }
            }

            #[inline]
            fn step_next(&mut self) {
                self.post_idx += 1;
                if self.post_idx < self.list.postings.len() {
                    self.cur_doc = self.list.postings[self.post_idx].doc_id;
                    if self.block_idx < self.list.blocks.len()
                        && (self.post_idx as u32) >= self.list.blocks[self.block_idx].end_idx
                    {
                        self.block_idx += 1;
                    }
                } else {
                    self.cur_doc = u32::MAX;
                }
            }

            #[inline]
            fn current_block_upper_bound(&self) -> f64 {
                if self.block_idx < self.list.blocks.len() {
                    (self.list.blocks[self.block_idx].max_score as f64) * self.q_weight
                } else {
                    0.0
                }
            }
        }

        let mut cursors: Vec<WandCursor<'_>> = Vec::with_capacity(dedup_q.len());
        for qm in &dedup_q {
            if let Some(list) = self.lists.get(&qm.concept_id) {
                if !list.postings.is_empty() {
                    let qw = qm.decay_alpha as f64;
                    cursors.push(WandCursor {
                        list,
                        q_weight: qw,
                        upper_bound: (list.max_score as f64) * qw,
                        block_idx: 0,
                        post_idx: 0,
                        cur_doc: list.postings[0].doc_id,
                    });
                }
            }
        }
        if cursors.is_empty() {
            return (Vec::new(), stats);
        }

        let mut top_hits: Vec<(u32, f64, Vec<ConceptId>)> = Vec::with_capacity(top_k + 1);
        let mut threshold = 0.0f64;

        loop {
            cursors.sort_by_key(|c| (c.cur_doc, c.list.concept_id));
            if cursors[0].cur_doc == u32::MAX {
                break;
            }

            // Find WAND pivot cursor where cumulative list upper bounds surpass `threshold`.
            let mut cum_ub = 0.0f64;
            let mut pivot_idx = None;
            for (i, c) in cursors.iter().enumerate() {
                if c.cur_doc == u32::MAX {
                    break;
                }
                cum_ub += c.upper_bound;
                if top_hits.len() < top_k || cum_ub > threshold {
                    pivot_idx = Some(i);
                    break;
                }
            }
            let Some(p_idx) = pivot_idx else {
                break;
            };
            let pivot_doc = cursors[p_idx].cur_doc;

            if cursors[0].cur_doc == pivot_doc {
                // Check tighter Block-Max sum across all cursors positioned at `pivot_doc`.
                let mut block_ub = 0.0f64;
                let mut end_same = p_idx + 1;
                while end_same < cursors.len() && cursors[end_same].cur_doc == pivot_doc {
                    end_same += 1;
                }
                for c in &cursors[..end_same] {
                    block_ub += c.current_block_upper_bound();
                }

                if top_hits.len() >= top_k && block_ub <= threshold {
                    // Block-Max skip: clamp skip target by `next_cursor_doc` so skipping a
                    // non-competitive block never jumps over an intermediate doc where another
                    // concept cursor joins (`src/bpack.rs:3043` invariant).
                    let mut next_doc = u32::MAX;
                    for c in &cursors[..end_same] {
                        if c.block_idx < c.list.blocks.len() {
                            let cand = c.list.blocks[c.block_idx].max_doc_id.saturating_add(1);
                            if cand < next_doc {
                                next_doc = cand;
                            }
                        }
                    }
                    let next_cursor_doc = cursors.get(end_same).map_or(u32::MAX, |c| c.cur_doc);
                    let target = next_doc
                        .min(next_cursor_doc)
                        .max(pivot_doc.saturating_add(1));
                    for c in &mut cursors[..end_same] {
                        c.advance_to(target, &mut stats);
                    }
                    continue;
                }

                // Verify 40-bit per-fact Bloom filter before scoring.
                let fact = &self.facts[pivot_doc as usize];
                if !bloom40_may_contain_any_concept(fact.content_bloom40, &q_ids) {
                    stats.bloom40_filtered += 1;
                    for c in &mut cursors[..end_same] {
                        if c.cur_doc == pivot_doc {
                            c.step_next();
                        }
                    }
                    continue;
                }

                let mut score = 0.0f64;
                let mut matched = Vec::with_capacity(end_same);
                for c in &mut cursors[..end_same] {
                    if c.cur_doc == pivot_doc {
                        let posting = c.list.postings[c.post_idx];
                        score += (posting.score as f64) * c.q_weight;
                        matched.push(c.list.concept_id);
                        stats.postings_evaluated += 1;
                        c.step_next();
                    }
                }
                matched.sort_unstable();

                if top_hits.len() < top_k || score > threshold {
                    top_hits.push((pivot_doc, score, matched));
                    top_hits.sort_by(|a, b| {
                        b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0))
                    });
                    if top_hits.len() > top_k {
                        top_hits.truncate(top_k);
                    }
                    if top_hits.len() == top_k {
                        threshold = top_hits[top_k - 1].1;
                    }
                }
            } else {
                // Advance leading cursors directly to `pivot_doc`.
                for c in &mut cursors[..p_idx] {
                    c.advance_to(pivot_doc, &mut stats);
                }
            }
        }

        let results = top_hits
            .into_iter()
            .map(|(dense_doc_id, score, matched_concepts)| {
                let f = &self.facts[dense_doc_id as usize];
                ConceptSearchHit {
                    dense_doc_id,
                    fact_id: f.fact_id,
                    score,
                    matched_concepts,
                    span_start: f.span_start,
                    span_len: f.span_len,
                }
            })
            .collect();
        (results, stats)
    }

    /// Serializes this `TAG_CONCEPT_CSR = 17` Block-Max CSR section into a self-verifying binary payload.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut owned_copy;
        let idx_ref = if self.finalized {
            self
        } else {
            owned_copy = self.clone();
            owned_copy.finalize();
            &owned_copy
        };

        let mut buf = Vec::new();
        buf.extend_from_slice(&CSR_MAGIC);
        buf.extend_from_slice(&CSR_VERSION.to_le_bytes());
        buf.extend_from_slice(&TAG_CONCEPT_CSR.to_le_bytes());
        buf.extend_from_slice(&(idx_ref.facts.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(idx_ref.lists.len() as u32).to_le_bytes());
        buf.extend_from_slice(&idx_ref.avgdl.to_bits().to_le_bytes());
        buf.extend_from_slice(&idx_ref.shard_bloom);

        for f in &idx_ref.facts {
            buf.extend_from_slice(&f.fact_id.to_le_bytes());
            buf.extend_from_slice(&f.span_start.to_le_bytes());
            buf.extend_from_slice(&f.span_len.to_le_bytes());
            buf.extend_from_slice(&f.doc_len.to_le_bytes());
            buf.extend_from_slice(&f.content_bloom40.to_le_bytes());
            let tb = f.verbatim_text.as_bytes();
            buf.extend_from_slice(&(tb.len() as u32).to_le_bytes());
            buf.extend_from_slice(tb);
        }

        for list in idx_ref.lists.values() {
            buf.extend_from_slice(&list.concept_id.raw().to_le_bytes());
            buf.extend_from_slice(&list.idf.to_bits().to_le_bytes());
            buf.extend_from_slice(&list.max_score.to_bits().to_le_bytes());
            buf.extend_from_slice(&(list.blocks.len() as u32).to_le_bytes());
            buf.extend_from_slice(&(list.postings.len() as u32).to_le_bytes());
            for blk in &list.blocks {
                buf.extend_from_slice(&blk.max_doc_id.to_le_bytes());
                buf.extend_from_slice(&blk.max_score.to_bits().to_le_bytes());
                buf.extend_from_slice(&blk.start_idx.to_le_bytes());
                buf.extend_from_slice(&blk.end_idx.to_le_bytes());
            }
            for p in &list.postings {
                buf.extend_from_slice(&p.doc_id.to_le_bytes());
                buf.extend_from_slice(&p.tf_weighted.to_bits().to_le_bytes());
                buf.extend_from_slice(&p.score.to_bits().to_le_bytes());
            }
        }

        let checksum = fnv1a64(&buf);
        buf.extend_from_slice(&checksum.to_le_bytes());
        buf
    }

    /// Deserializes and validates a `TAG_CONCEPT_CSR = 17` index from bytes.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, ConceptCsrError> {
        let min_header = 28 + SHARD_BLOOM_64K_BYTES + 8;
        if bytes.len() < min_header {
            return Err(ConceptCsrError::TruncatedInput);
        }
        if bytes[0..4] != CSR_MAGIC {
            return Err(ConceptCsrError::InvalidMagic);
        }
        let version = read_u32_le(bytes, 4);
        if version != CSR_VERSION {
            return Err(ConceptCsrError::UnsupportedVersion(version));
        }
        let tag = read_u32_le(bytes, 8);
        if tag != TAG_CONCEPT_CSR {
            return Err(ConceptCsrError::UnexpectedTag(tag));
        }
        let stored_checksum = read_u64_le(bytes, bytes.len() - 8);
        let payload = &bytes[..bytes.len() - 8];
        if stored_checksum != fnv1a64(payload) {
            return Err(ConceptCsrError::ChecksumMismatch);
        }

        let num_facts = read_u32_le(payload, 12) as usize;
        let num_lists = read_u32_le(payload, 16) as usize;
        let avgdl = f64::from_bits(read_u64_le(payload, 20));
        let mut pos = 28usize;
        let shard_bloom = payload[pos..pos + SHARD_BLOOM_64K_BYTES].to_vec();
        pos += SHARD_BLOOM_64K_BYTES;

        let mut facts = Vec::with_capacity(num_facts.min(65_536));
        for _ in 0..num_facts {
            if pos.checked_add(36).is_none_or(|end| end > payload.len()) {
                return Err(ConceptCsrError::TruncatedInput);
            }
            let fact_id = read_u64_le(payload, pos);
            let span_start = read_u64_le(payload, pos + 8);
            let span_len = read_u32_le(payload, pos + 16);
            let doc_len = read_u32_le(payload, pos + 20);
            let content_bloom40 = read_u64_le(payload, pos + 24) & BLOOM40_MASK;
            let text_len = read_u32_le(payload, pos + 32) as usize;
            pos += 36;
            let text_end = pos
                .checked_add(text_len)
                .ok_or(ConceptCsrError::TruncatedInput)?;
            if text_end > payload.len() {
                return Err(ConceptCsrError::TruncatedInput);
            }
            let verbatim_text = std::str::from_utf8(&payload[pos..text_end])
                .map_err(|_| ConceptCsrError::CorruptAutomaton("invalid UTF-8 verbatim text"))?
                .to_string();
            pos = text_end;
            facts.push(ConceptFactRecord {
                fact_id,
                span_start,
                span_len,
                doc_len,
                content_bloom40,
                verbatim_text,
            });
        }

        let mut lists = BTreeMap::new();
        let mut raw_tf = BTreeMap::new();
        for _ in 0..num_lists {
            if pos.checked_add(20).is_none_or(|end| end > payload.len()) {
                return Err(ConceptCsrError::TruncatedInput);
            }
            let cid_raw = read_u32_le(payload, pos);
            let concept_id = ConceptId::new(cid_raw)
                .ok_or(ConceptCsrError::OutOfRangeConceptId(cid_raw))?;
            let idf = f32::from_bits(read_u32_le(payload, pos + 4));
            let max_score = f32::from_bits(read_u32_le(payload, pos + 8));
            let num_blocks = read_u32_le(payload, pos + 12) as usize;
            let num_postings = read_u32_le(payload, pos + 16) as usize;
            pos += 20;

            let blk_bytes = num_blocks
                .checked_mul(16)
                .ok_or(ConceptCsrError::TruncatedInput)?;
            let post_bytes = num_postings
                .checked_mul(12)
                .ok_or(ConceptCsrError::TruncatedInput)?;
            let list_end = pos
                .checked_add(blk_bytes)
                .and_then(|v| v.checked_add(post_bytes))
                .ok_or(ConceptCsrError::TruncatedInput)?;
            if list_end > payload.len() {
                return Err(ConceptCsrError::TruncatedInput);
            }

            let mut blocks = Vec::with_capacity(num_blocks);
            for _ in 0..num_blocks {
                let max_doc_id = read_u32_le(payload, pos);
                let blk_max_score = f32::from_bits(read_u32_le(payload, pos + 4));
                let start_idx = read_u32_le(payload, pos + 8);
                let end_idx = read_u32_le(payload, pos + 12);
                if start_idx > end_idx || (end_idx as usize) > num_postings {
                    return Err(ConceptCsrError::CorruptAutomaton("invalid block posting range"));
                }
                blocks.push(ConceptBlockSkip {
                    max_doc_id,
                    max_score: blk_max_score,
                    start_idx,
                    end_idx,
                });
                pos += 16;
            }

            let mut postings = Vec::with_capacity(num_postings);
            let mut tf_pairs = Vec::with_capacity(num_postings);
            for _ in 0..num_postings {
                let doc_id = read_u32_le(payload, pos);
                if (doc_id as usize) >= num_facts {
                    return Err(ConceptCsrError::CorruptAutomaton("posting doc_id out of bounds"));
                }
                let tf_weighted = f32::from_bits(read_u32_le(payload, pos + 4));
                let score = f32::from_bits(read_u32_le(payload, pos + 8));
                postings.push(ConceptPosting {
                    doc_id,
                    tf_weighted,
                    score,
                });
                tf_pairs.push((doc_id, tf_weighted));
                pos += 12;
            }

            raw_tf.insert(concept_id, tf_pairs);
            lists.insert(
                concept_id,
                ConceptPostingList {
                    concept_id,
                    idf,
                    max_score,
                    blocks,
                    postings,
                },
            );
        }

        if pos != payload.len() {
            return Err(ConceptCsrError::CorruptAutomaton("trailing unparsed bytes"));
        }

        Ok(Self {
            facts,
            raw_tf,
            lists,
            shard_bloom,
            avgdl,
            finalized: true,
        })
    }
}

fn estimate_multilingual_unit_count(text: &str) -> usize {
    let mut units = 0usize;
    let mut in_word = false;
    for c in text.chars() {
        if is_cjk_or_kana_char(c) {
            units += 1;
            in_word = false;
        } else if c.is_alphanumeric() {
            if !in_word {
                units += 1;
                in_word = true;
            }
        } else {
            in_word = false;
        }
    }
    units.max(1)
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
fn read_i32_le(b: &[u8], off: usize) -> i32 {
    i32::from_le_bytes(b[off..off + 4].try_into().unwrap())
}

#[inline]
fn read_u64_le(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(b[off..off + 8].try_into().unwrap())
}

// ============================================================================
// Built-in Multilingual Concept Synsets (EN, JA, ZH, DE, FR, ES, KO, RU, AR)
// ============================================================================

/// Well-known built-in 24-bit [`ConceptId`] constants for core cross-lingual technical & temporal concepts.
pub mod concepts {
    use super::ConceptId;

    pub const DATABASE: ConceptId = ConceptId(0x000101);
    pub const CACHE: ConceptId = ConceptId(0x000102);
    pub const MEMORY_STORAGE: ConceptId = ConceptId(0x000103);
    pub const ENCRYPTION: ConceptId = ConceptId(0x000104);
    pub const AUTHENTICATION: ConceptId = ConceptId(0x000105);
    pub const CRYPTO_KEY: ConceptId = ConceptId(0x000106);
    pub const INDEX_IDENTIFIER: ConceptId = ConceptId(0x000107);
    pub const AUTH_TOKEN: ConceptId = ConceptId(0x000108);
    pub const LEXICAL_TOKEN: ConceptId = ConceptId(0x000109);
    pub const LATENCY: ConceptId = ConceptId(0x00010A);
    pub const THROUGHPUT: ConceptId = ConceptId(0x00010B);
    pub const ALGORITHM: ConceptId = ConceptId(0x00010C);
    pub const NETWORK_PORT: ConceptId = ConceptId(0x00010D);
    pub const SERVER: ConceptId = ConceptId(0x00010E);
    pub const CONFIGURATION: ConceptId = ConceptId(0x00010F);
    pub const BACKUP: ConceptId = ConceptId(0x000110);
    pub const CONCURRENCY_LOCK: ConceptId = ConceptId(0x000111);
    pub const SECURITY_ACCESS: ConceptId = ConceptId(0x000112);
    pub const DEADLINE: ConceptId = ConceptId(0x000201);
    pub const SCHEDULE: ConceptId = ConceptId(0x000202);
    pub const EXPIRATION: ConceptId = ConceptId(0x000203);
    pub const BUDGET_COST: ConceptId = ConceptId(0x000301);
    pub const CONTRACT: ConceptId = ConceptId(0x000302);
    pub const INVOICE_PAYMENT: ConceptId = ConceptId(0x000303);
    pub const ERROR_FAILURE: ConceptId = ConceptId(0x000401);
    pub const RECOVERY_RETRY: ConceptId = ConceptId(0x000402);
    pub const LOG_AUDIT: ConceptId = ConceptId(0x000403);
    pub const PERMISSION: ConceptId = ConceptId(0x000404);
    pub const DEPLOYMENT: ConceptId = ConceptId(0x000405);
    pub const ARCHITECTURE: ConceptId = ConceptId(0x000406);
    pub const COMPRESSION: ConceptId = ConceptId(0x000407);
    pub const REPLICATION: ConceptId = ConceptId(0x000408);
}

fn builtin_multilingual_synsets() -> &'static [ConceptSynset<'static>] {
    use concepts::*;
    &[
        ConceptSynset {
            concept_id: DATABASE,
            primary_alpha: 0.72,
            surfaces: &[
                "database", "databases", "datastore",
                "データベース", "データストア",
                "数据库", "資料庫",
                "datenbank", "datenbanken",
                "base de données", "bases de données",
                "base de datos", "bases de datos",
                "데이터베이스",
                "база данных", "базы данных", "бд",
                "قاعدة البيانات", "قاعدة بيانات", "قواعد البيانات",
            ],
        },
        ConceptSynset {
            concept_id: CACHE,
            primary_alpha: 0.73,
            surfaces: &[
                "cache", "caching",
                "キャッシュ",
                "缓存", "快取",
                "zwischenspeicher",
                "mémoire cache",
                "caché",
                "캐시",
                "кэш", "кеш",
                "ذاكرة التخزين المؤقت", "التخزين المؤقت", "كاش",
            ],
        },
        ConceptSynset {
            concept_id: MEMORY_STORAGE,
            primary_alpha: 0.68,
            surfaces: &[
                "memory", "storage", "cache",
                "メモリ", "メモリー", "記憶領域", "ストレージ", "キャッシュ",
                "内存", "存储器", "存储", "缓存",
                "speicher", "arbeitsspeicher",
                "mémoire", "stockage",
                "memoria", "almacenamiento",
                "메모리", "저장소",
                "память", "хранилище",
                "ذاكرة", "تخزين",
            ],
        },
        ConceptSynset {
            concept_id: ENCRYPTION,
            primary_alpha: 0.74,
            surfaces: &[
                "encryption", "encrypted", "cipher", "cryptography",
                "暗号化", "暗号",
                "加密", "密码学",
                "verschlüsselung", "chiffrierung",
                "chiffrement", "cryptographie",
                "cifrado", "encriptación",
                "암호화",
                "шифрование", "криптография",
                "تشفير", "التشفير",
            ],
        },
        ConceptSynset {
            concept_id: AUTHENTICATION,
            primary_alpha: 0.73,
            surfaces: &[
                "authentication", "authenticate", "login", "verification",
                "認証", "本人確認", "ログイン",
                "身份验证", "认证", "登录",
                "authentifizierung", "anmeldung",
                "authentification", "connexion",
                "autenticación",
                "인증", "로그인",
                "аутентификация", "авторизация",
                "مصادقة", "المصادقة", "توثيق",
            ],
        },
        ConceptSynset {
            concept_id: CRYPTO_KEY,
            primary_alpha: 0.71,
            surfaces: &[
                "key", "keys", "secret key", "public key",
                "鍵", "暗号鍵", "秘密鍵", "公開鍵", "キー",
                "密钥", "公钥", "私钥",
                "schlüssel", "geheimschlüssel",
                "clé", "clef",
                "clave", "llave",
                "키", "암호키",
                "ключ", "ключи",
                "مفتاح", "مفاتيح",
            ],
        },
        ConceptSynset {
            concept_id: INDEX_IDENTIFIER,
            primary_alpha: 0.68,
            surfaces: &[
                "index", "indices", "identifier", "key",
                "インデックス", "索引", "識別子", "鍵", "キー",
                "索引", "标识符", "密钥",
                "index", "kennung", "schlüssel",
                "indice", "identifiant", "clé",
                "índice", "identificador", "clave",
                "인덱스", "색인", "식별자", "키",
                "индекс", "идентификатор", "ключ",
                "فهرس", "معرف", "مفتاح",
            ],
        },
        ConceptSynset {
            concept_id: AUTH_TOKEN,
            primary_alpha: 0.70,
            surfaces: &[
                "token", "bearer", "credential", "session token",
                "トークン", "認証トークン", "資格情報",
                "令牌", "凭证",
                "token", "zugangstoken",
                "jeton",
                "token", "credencial",
                "토큰", "인증토큰",
                "токен",
                "رمز", "توكن",
            ],
        },
        ConceptSynset {
            concept_id: LEXICAL_TOKEN,
            primary_alpha: 0.64,
            surfaces: &[
                "token", "subword", "vocabulary",
                "トークン", "語彙", "サブワード",
                "令牌", "词元", "词汇",
                "worttoken", "vokabular",
                "jeton", "vocabulaire",
                "vocabulario",
                "토큰", "어휘",
                "токен", "словарь",
                "رمز", "مفردات",
            ],
        },
        ConceptSynset {
            concept_id: LATENCY,
            primary_alpha: 0.72,
            surfaces: &[
                "latency", "delay", "response time",
                "レイテンシ", "遅延", "応答時間",
                "延迟", "时延", "响应时间",
                "latenz", "verzögerung", "antwortzeit",
                "latence", "délai",
                "latencia", "retardo",
                "지연", "레이턴시", "응답시간",
                "задержка", "латентность",
                "كمون", "تأخير", "زمن الاستجابة",
            ],
        },
        ConceptSynset {
            concept_id: THROUGHPUT,
            primary_alpha: 0.71,
            surfaces: &[
                "throughput", "bandwidth", "capacity",
                "スループット", "帯域幅", "処理能力",
                "吞吐量", "带宽",
                "durchsatz", "bandbreite",
                "débit", "bande passante",
                "rendimiento", "ancho de banda",
                "처리량", "대역폭",
                "пропускная способность",
                "إنتاجية", "عرض النطاق",
            ],
        },
        ConceptSynset {
            concept_id: ALGORITHM,
            primary_alpha: 0.73,
            surfaces: &[
                "algorithm", "algorithms",
                "アルゴリズム", "算法",
                "算法",
                "algorithmus", "algorithmen",
                "algorithme", "algorithmes",
                "algoritmo", "algoritmos",
                "알고리즘",
                "алгоритм", "алгоритмы",
                "خوارزمية", "الخوارزمية",
            ],
        },
        ConceptSynset {
            concept_id: NETWORK_PORT,
            primary_alpha: 0.70,
            surfaces: &[
                "port", "endpoint", "socket",
                "ポート", "エンドポイント", "ソケット",
                "端口", "端点", "套接字",
                "port", "endpunkt",
                "port", "point de terminaison",
                "puerto", "punto final",
                "포트", "소켓",
                "порт", "сокет",
                "منفذ", "مقبس",
            ],
        },
        ConceptSynset {
            concept_id: SERVER,
            primary_alpha: 0.69,
            surfaces: &[
                "server", "node", "cluster",
                "サーバー", "サーバ", "クラスタ", "ノード",
                "服务器", "集群", "节点",
                "server", "knoten",
                "serveur", "grappe",
                "servidor", "clúster",
                "서버", "클러스터", "노드",
                "сервер", "кластер", "узел",
                "خادم", "عنقود",
            ],
        },
        ConceptSynset {
            concept_id: CONFIGURATION,
            primary_alpha: 0.68,
            surfaces: &[
                "configuration", "config", "settings", "parameter",
                "設定", "構成", "パラメータ",
                "配置", "设置", "参数",
                "konfiguration", "einstellungen",
                "configuration", "paramètre",
                "configuración", "parámetro",
                "설정", "구성", "파라미터",
                "конфигурация", "настройки", "параметр",
                "تكوين", "إعدادات",
            ],
        },
        ConceptSynset {
            concept_id: BACKUP,
            primary_alpha: 0.72,
            surfaces: &[
                "backup", "snapshot", "archive",
                "バックアップ", "スナップショット", "アーカイブ",
                "备份", "快照", "归档",
                "sicherung", "datensicherung",
                "sauvegarde", "instantané",
                "copia de seguridad", "respaldo",
                "백업", "스냅샷",
                "резервная копия", "бэкап", "снимок",
                "نسخ احتياطي", "نسخة احتياطية", "النسخ الاحتياطي", "النسخة الاحتياطية",
            ],
        },
        ConceptSynset {
            concept_id: CONCURRENCY_LOCK,
            primary_alpha: 0.70,
            surfaces: &[
                "lock", "mutex", "semaphore",
                "ロック", "排他制御", "ミューテックス",
                "锁", "互斥锁",
                "sperre",
                "verrou", "verrouillage",
                "bloqueo", "cerrojo",
                "잠금", "뮤텍스",
                "блокировка", "мьютекс",
                "قفل",
            ],
        },
        ConceptSynset {
            concept_id: SECURITY_ACCESS,
            primary_alpha: 0.65,
            surfaces: &[
                "security", "firewall", "lock",
                "セキュリティ", "保安", "ファイアウォール", "ロック",
                "安全", "防火墙", "锁",
                "sicherheit", "sperre",
                "sécurité", "verrou",
                "seguridad", "bloqueo",
                "보안", "잠금",
                "безопасность", "блокировка",
                "أمان", "الأمن", "قفل",
            ],
        },
        ConceptSynset {
            concept_id: DEADLINE,
            primary_alpha: 0.72,
            surfaces: &[
                "deadline", "due date",
                "締切", "締め切り", "期限", "納期",
                "截止日期", "期限",
                "frist", "abgabetermin",
                "échéance", "date limite",
                "fecha límite", "plazo",
                "마감", "마감일", "기한",
                "срок", "дедлайн",
                "الموعد النهائي", "موعد نهائي", "مهلة",
            ],
        },
        ConceptSynset {
            concept_id: SCHEDULE,
            primary_alpha: 0.68,
            surfaces: &[
                "schedule", "timetable", "calendar", "meeting",
                "スケジュール", "予定", "日程", "会議",
                "日程", "时间表", "会议",
                "zeitplan", "termin", "besprechung",
                "calendrier", "réunion", "horaire",
                "horario", "calendario", "reunión",
                "일정", "스케줄", "회의",
                "расписание", "график", "встреча",
                "جدول", "موعد", "اجتماع",
            ],
        },
        ConceptSynset {
            concept_id: EXPIRATION,
            primary_alpha: 0.71,
            surfaces: &[
                "expiration", "expiry", "ttl", "timeout",
                "有効期限", "失効", "タイムアウト",
                "过期", "有效期", "超时",
                "ablauf", "zeitüberschreitung",
                "expiration", "délai d'attente",
                "caducidad", "vencimiento",
                "만료", "유효기간", "타임아웃",
                "истечение", "таймаут",
                "انتهاء الصلاحية", "مهلة",
            ],
        },
        ConceptSynset {
            concept_id: BUDGET_COST,
            primary_alpha: 0.72,
            surfaces: &[
                "budget", "cost", "expense", "price",
                "予算", "費用", "コスト", "価格",
                "预算", "成本", "费用", "价格",
                "budget", "kosten", "preis",
                "budget", "coût", "prix",
                "presupuesto", "costo", "precio",
                "예산", "비용", "가격",
                "бюджет", "стоимость", "расходы", "цена",
                "ميزانية", "تكلفة", "سعر",
            ],
        },
        ConceptSynset {
            concept_id: CONTRACT,
            primary_alpha: 0.72,
            surfaces: &[
                "contract", "agreement", "sla",
                "契約", "合意", "規約",
                "合同", "协议",
                "vertrag", "vereinbarung",
                "contrat", "accord",
                "contrato", "acuerdo",
                "계약", "협약",
                "контракт", "договор", "соглашение",
                "عقد", "اتفاقية",
            ],
        },
        ConceptSynset {
            concept_id: INVOICE_PAYMENT,
            primary_alpha: 0.71,
            surfaces: &[
                "invoice", "payment", "billing",
                "請求書", "支払い", "決済", "請求",
                "发票", "支付", "结算",
                "rechnung", "zahlung",
                "facture", "paiement",
                "factura", "pago",
                "청구서", "결제", "지불",
                "счет", "оплата", "платеж",
                "فاتورة", "دفع",
            ],
        },
        ConceptSynset {
            concept_id: ERROR_FAILURE,
            primary_alpha: 0.71,
            surfaces: &[
                "error", "failure", "outage", "fault", "exception",
                "エラー", "障害", "故障", "例外",
                "错误", "故障", "异常",
                "fehler", "ausfall", "störung",
                "erreur", "panne", "défaillance",
                "error", "fallo", "avería",
                "오류", "장애", "에러",
                "ошибка", "сбой", "отказ",
                "خطأ", "عطل", "فشل",
            ],
        },
        ConceptSynset {
            concept_id: RECOVERY_RETRY,
            primary_alpha: 0.70,
            surfaces: &[
                "recovery", "failover", "retry", "restore",
                "復旧", "フェイルオーバー", "再試行", "リストア",
                "恢复", "故障转移", "重试",
                "wiederherstellung",
                "récupération", "basculement",
                "recuperación", "reintento",
                "복구", "재시도",
                "восстановление", "повтор",
                "استعادة", "تعافي",
            ],
        },
        ConceptSynset {
            concept_id: LOG_AUDIT,
            primary_alpha: 0.69,
            surfaces: &[
                "audit", "telemetry", "metrics", "logging",
                "監査", "ログ", "メトリクス", "テレメトリ",
                "审计", "日志", "指标",
                "protokoll", "überwachung", "metriken",
                "journal", "audit", "métriques",
                "auditoría", "registro", "métricas",
                "감사", "로그", "메트릭",
                "аудит", "журнал", "метрики",
                "تدقيق", "سجل", "مقاييس",
            ],
        },
        ConceptSynset {
            concept_id: PERMISSION,
            primary_alpha: 0.71,
            surfaces: &[
                "permission", "privilege", "authorization", "role",
                "権限", "認可", "ロール", "許可",
                "权限", "授权", "角色",
                "berechtigung", "autorisierung", "rolle",
                "autorisation", "privilège", "rôle",
                "permiso", "autorización", "rol",
                "권한", "인가", "역할",
                "разрешение", "права", "роль",
                "صلاحية", "إذن", "تفويض",
            ],
        },
        ConceptSynset {
            concept_id: DEPLOYMENT,
            primary_alpha: 0.70,
            surfaces: &[
                "deployment", "release", "rollout",
                "デプロイ", "リリース", "配備",
                "部署", "发布",
                "bereitstellung", "veröffentlichung",
                "déploiement", "livraison",
                "despliegue", "lanzamiento",
                "배포", "릴리스",
                "развертывание", "релиз",
                "نشر", "إصدار",
            ],
        },
        ConceptSynset {
            concept_id: ARCHITECTURE,
            primary_alpha: 0.69,
            surfaces: &[
                "architecture", "specification", "protocol",
                "アーキテクチャ", "仕様", "設計", "プロトコル",
                "架构", "规范", "协议",
                "architektur", "spezifikation", "protokoll",
                "architecture", "spécification", "protocole",
                "arquitectura", "especificación", "protocolo",
                "아키텍처", "사양", "프로토콜",
                "архитектура", "спецификация", "протокол",
                "معمارية", "مواصفات", "بروتوكول",
            ],
        },
        ConceptSynset {
            concept_id: COMPRESSION,
            primary_alpha: 0.72,
            surfaces: &[
                "compression", "quantization",
                "圧縮", "量子化",
                "压缩", "量化",
                "komprimierung", "quantisierung",
                "compression", "quantification",
                "compresión", "cuantización",
                "압축", "양자화",
                "сжатие", "квантование",
                "ضغط", "تكميم",
            ],
        },
        ConceptSynset {
            concept_id: REPLICATION,
            primary_alpha: 0.72,
            surfaces: &[
                "replication", "synchronization", "consensus",
                "レプリケーション", "複製", "同期", "合意形成",
                "复制", "同步", "共识",
                "replikation", "synchronisierung",
                "réplication", "synchronisation",
                "replicación", "sincronización",
                "복제", "동기화",
                "репликация", "синхронизация",
                "نسخ متماثل", "النسخ المتماثل", "مزامنة",
            ],
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn concept_id_enforces_24_bit_bounds() {
        assert_eq!(ConceptId::new(0), Some(ConceptId(0)));
        assert_eq!(ConceptId::new(CONCEPT_ID_MAX), Some(ConceptId(CONCEPT_ID_MAX)));
        assert_eq!(ConceptId::new(CONCEPT_ID_MAX + 1), None);
        let id = ConceptId(0xAB_CDEF);
        assert_eq!(ConceptId::from_u24_le_bytes(id.to_u24_le_bytes()), id);
    }

    #[test]
    fn double_array_fst_resolves_9_languages_and_polysemy() {
        let fst = ConceptPivotFst::builtin();
        for w in [
            "encryption",
            "暗号化",
            "加密",
            "Verschlüsselung",
            "chiffrement",
            "cifrado",
            "암호화",
            "шифрование",
            "تشفير",
        ] {
            let hit = fst.lookup_token(w);
            assert!(
                hit.as_slice().iter().any(|m| m.concept_id == concepts::ENCRYPTION),
                "missing ENCRYPTION pivot for {w}: {hit:?}"
            );
            for m in hit.as_slice() {
                assert!(
                    (MIN_CONCEPT_PIVOT_DECAY..=MAX_CONCEPT_PIVOT_DECAY).contains(&m.decay_alpha),
                    "alpha out of [0.55, 0.75] for {w}: {}",
                    m.decay_alpha
                );
            }
        }

        // Polysemous surface "key" / "鍵" / "密钥" maps to 2 ConceptIds (CRYPTO_KEY + INDEX_IDENTIFIER).
        for poly in ["key", "鍵", "密钥", "Schlüssel", "clé", "clave", "키", "ключ", "مفتاح"] {
            let hit = fst.lookup_token(poly);
            assert_eq!(hit.len(), 2, "expected 2 concepts for polysemous {poly}: {hit:?}");
            let s = hit.as_slice();
            assert_eq!(s[0].concept_id, concepts::CRYPTO_KEY);
            assert_eq!(s[1].concept_id, concepts::INDEX_IDENTIFIER);
            assert!(s[0].decay_alpha > s[1].decay_alpha);
        }
    }

    #[test]
    fn fst_and_csr_roundtrip_bytes_and_reject_corruption() {
        let fst = ConceptPivotFst::builtin();
        let bytes = fst.to_bytes();
        let restored = ConceptPivotFst::from_bytes(&bytes).expect("valid FST bytes");
        assert_eq!(fst, restored);

        let mut bad = bytes.clone();
        let mid = bad.len() / 2;
        bad[mid] ^= 0x55;
        assert_eq!(ConceptPivotFst::from_bytes(&bad), Err(ConceptCsrError::ChecksumMismatch));
    }

    #[test]
    fn block_max_wand_never_skips_intermediate_joining_cursor_and_matches_exhaustive_bm25() {
        let fst = ConceptPivotFst::builtin();
        let mut csr = ConceptCsrIndex::new();

        // Doc 0: 5-word "server" doc establishing initial threshold (~0.59).
        csr.add_fact(10_000, "server alpha beta gamma delta", 0, 10, &fst);
        // Doc 1: 20-word "server" doc starting a low-max-score block.
        csr.add_fact(
            10_001,
            "server w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12 w13 w14 w15 w16 w17 w18 w19",
            0,
            10,
            &fst,
        );
        // Doc 2: 5-word doc matching BOTH "server" AND "database" (true top-1 hit!).
        csr.add_fact(10_002, "server database alpha beta gamma", 0, 10, &fst);
        // Docs 3..127: 20-word "server" docs filling out block 0.
        for i in 3..128u64 {
            csr.add_fact(
                10_000 + i,
                "server w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12 w13 w14 w15 w16 w17 w18 w19",
                0,
                10,
                &fst,
            );
        }
        // Doc 128: 1-word "server" doc in block 1.
        csr.add_fact(10_128, "server", 0, 6, &fst);
        // Docs 129..255: 20-word "database" docs.
        for i in 129..256u64 {
            csr.add_fact(
                10_000 + i,
                "database w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12 w13 w14 w15 w16 w17 w18 w19",
                0,
                10,
                &fst,
            );
        }
        csr.finalize();

        let hits = csr.search("server database", &fst, 1);
        assert_eq!(hits.len(), 1);
        assert_eq!(
            hits[0].fact_id, 10_002,
            "Block-Max WAND must not skip past intermediate multi-concept join doc 10_002"
        );
        assert_eq!(
            hits[0].matched_concepts,
            vec![concepts::DATABASE, concepts::SERVER]
        );

        // Verify exact Top-10 equivalence against exhaustive brute-force scoring over all docs.
        let q = fst.resolve_text_concepts("server database");
        let (wand_top10, _) = csr.search_concepts(&q, 10);
        let mut brute: Vec<(u32, f64)> = (0..csr.num_facts() as u32)
            .filter_map(|doc_id| {
                let mut s = 0.0f64;
                for qm in &q {
                    if let Some(list) = csr.lists.get(&qm.concept_id) {
                        if let Ok(idx) = list.postings.binary_search_by_key(&doc_id, |p| p.doc_id) {
                            s += (list.postings[idx].score as f64) * (qm.decay_alpha as f64);
                        }
                    }
                }
                (s > 0.0).then_some((doc_id, s))
            })
            .collect();
        brute.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        brute.truncate(10);
        let wand_pairs: Vec<(u32, f64)> = wand_top10
            .iter()
            .map(|h| (h.dense_doc_id, h.score))
            .collect();
        assert_eq!(wand_pairs.len(), brute.len());
        for ((wd, ws), (bd, bs)) in wand_pairs.iter().zip(brute.iter()) {
            assert_eq!(wd, bd);
            assert!((ws - bs).abs() < 1e-9);
        }
    }

    #[test]
    fn document_indexing_preserves_repeated_concept_term_frequency() {
        let fst = ConceptPivotFst::builtin();
        let mut csr = ConceptCsrIndex::new();
        csr.add_fact(1, "database cache cache", 0, 20, &fst);
        csr.add_fact(2, "database database cache", 0, 23, &fst);
        csr.finalize();

        let hits = csr.search("database", &fst, 2);
        assert_eq!(hits.len(), 2);
        assert_eq!(
            hits[0].fact_id, 2,
            "document with 2 occurrences of 'database' must outscore same-length doc with 1 occurrence"
        );
        assert!(hits[0].score > hits[1].score);
    }

    #[test]
    fn arabic_proclitics_and_unicode_whitespace_resolve_multi_word_compounds() {
        let fst = ConceptPivotFst::builtin();

        // Attached Arabic conjunction/preposition on multi-word compounds:
        for ar_query in [
            "وقاعدة البيانات",
            "بقاعدة البيانات",
            "فقاعدة البيانات",
            "لقاعدة البيانات",
            "قاعدة\u{00A0}البيانات",
        ] {
            let resolved = fst.resolve_text_concepts(ar_query);
            assert!(
                resolved.iter().any(|m| m.concept_id == concepts::DATABASE),
                "expected DATABASE from {ar_query:?}, got {resolved:?}"
            );
        }

        let ar_deadline = fst.resolve_text_concepts("والموعد النهائي");
        assert!(ar_deadline.iter().any(|m| m.concept_id == concepts::DEADLINE));

        // Unicode NBSP (U+00A0), newlines, tabs, and multiple spaces inside multi-word compounds:
        for fr_es in [
            "base de\u{00A0}données",
            "base\n  de\tdonnées",
            "base\u{202F}de\u{00A0}datos",
            "secret\r\n  key",
        ] {
            let resolved = fst.resolve_text_concepts(fr_es);
            assert!(
                !resolved.is_empty(),
                "expected multi-word concept match across Unicode whitespace for {fr_es:?}"
            );
        }
    }
}
