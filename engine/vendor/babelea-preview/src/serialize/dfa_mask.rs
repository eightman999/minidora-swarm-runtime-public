//! Phase 7B (Sub-Issue #30): Sub-15µs 25,000-Byte BPE Allowed-Vocab Bitmask DFA.
//!
//! Implements [`VocabBitmask200k`] (`[u64; 3125]` = 25,000 bytes covering all 200,000
//! `o200k_base` token IDs) and [`GroundedDecodingDfa`] (`arXiv:2509.25252v3`),
//! pre-indexing active evidence BPE token transitions, valid span IDs (`#s...`),
//! and grounded numeric/unit/date & technical identifier token sequences so
//! [`GroundedDecodingDfa::compute_allowed_vocab_bitmask`] populates the 25,000-byte
//! allowed vocabulary mask in `< 15µs` with `0.0%` ungrounded span IDs, numbers,
//! or identifiers in constrained slots.

use crate::bpack::Bpack;
use crate::fact::{FactId, TokenId};
use crate::store::Store;
use crate::tokenizer::Tokenizer;
use std::collections::{HashMap, HashSet};

/// Number of `u64` words required to cover all 200,000 `o200k_base` token IDs (`3125 * 64 = 200,000`).
pub const VOCAB_200K_WORDS: usize = 3_125;
/// Exact vocabulary capacity covered by [`VocabBitmask200k`].
pub const VOCAB_200K_SIZE: usize = 200_000;
/// Exact byte footprint of [`VocabBitmask200k`] (`3125 * 8 = 25,000` bytes).
pub const VOCAB_200K_BYTES: usize = 25_000;

const ARENA_SENTINEL: TokenId = u32::MAX;
const NO_POS: u32 = u32::MAX;
const HASH_BITS: u32 = 11;
const HASH_BUCKETS: usize = 1 << HASH_BITS; // 2,048 buckets
const HASH_MASK: usize = HASH_BUCKETS - 1;
const MAX_CHAIN_PROBES: usize = 4_096;

/// Fixed 25,000-byte bitmask (`[u64; 3125]`) covering all 200,000 `o200k_base` BPE token IDs.
#[repr(C)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VocabBitmask200k {
    pub words: [u64; VOCAB_200K_WORDS],
}

impl Default for VocabBitmask200k {
    fn default() -> Self {
        Self::new_empty()
    }
}

impl VocabBitmask200k {
    /// Zeroed bitmask (`0` tokens allowed).
    #[inline]
    pub const fn new_empty() -> Self {
        Self {
            words: [0u64; VOCAB_200K_WORDS],
        }
    }

    /// Saturated bitmask (`200,000` tokens allowed).
    #[inline]
    pub const fn new_all_allowed() -> Self {
        Self {
            words: [u64::MAX; VOCAB_200K_WORDS],
        }
    }

    /// Clear all 200,000 bits in `< 0.5µs`.
    #[inline]
    pub fn clear(&mut self) {
        self.words = [0u64; VOCAB_200K_WORDS];
    }

    /// Allow all 200,000 bits in `< 0.5µs`.
    #[inline]
    pub fn allow_all(&mut self) {
        self.words = [u64::MAX; VOCAB_200K_WORDS];
    }

    /// Fast bulk copy from a precomputed bitmask in `< 0.5µs`.
    #[inline]
    pub fn copy_from(&mut self, src: &Self) {
        self.words.copy_from_slice(&src.words);
    }

    /// Set the bit for `token` if `token < 200,000`.
    #[inline]
    pub fn allow(&mut self, token: TokenId) {
        let idx = token as usize;
        if idx < VOCAB_200K_SIZE {
            self.words[idx >> 6] |= 1u64 << (idx & 63);
        }
    }

    /// Clear the bit for `token` if `token < 200,000`.
    #[inline]
    pub fn disallow(&mut self, token: TokenId) {
        let idx = token as usize;
        if idx < VOCAB_200K_SIZE {
            self.words[idx >> 6] &= !(1u64 << (idx & 63));
        }
    }

    /// O(1) membership test for `token`.
    #[inline]
    pub fn is_allowed(&self, token: TokenId) -> bool {
        let idx = token as usize;
        if idx >= VOCAB_200K_SIZE {
            return false;
        }
        (self.words[idx >> 6] & (1u64 << (idx & 63))) != 0
    }

    /// Hardware-popcnt total number of allowed tokens.
    #[inline]
    pub fn count_allowed(&self) -> usize {
        self.words.iter().map(|w| w.count_ones() as usize).sum()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.words.iter().all(|&w| w == 0)
    }

    #[inline]
    pub const fn byte_len(&self) -> usize {
        VOCAB_200K_BYTES
    }

    #[inline]
    pub fn bitor_assign(&mut self, other: &Self) {
        for (dst, &src) in self.words.iter_mut().zip(other.words.iter()) {
            *dst |= src;
        }
    }

    #[inline]
    pub fn bitand_assign(&mut self, other: &Self) {
        for (dst, &src) in self.words.iter_mut().zip(other.words.iter()) {
            *dst &= src;
        }
    }
}

/// Constrained decoding DFA slot states (`arXiv:2509.25252v3`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum DfaState {
    /// Unconstrained prose generation outside factual slots (pack delimiter suppressed).
    FreeProse,
    /// Constrained span citation tag slot (`[#s0]`, `#s12`, etc.).
    SpanTagCitation,
    /// Verbatim source excerpt quote slot (`"..."` / `「...」`).
    VerbatimQuote,
    /// Grounded numeric/unit/date literal or technical identifier slot.
    GroundedNumericOrIdentifier,
}

pub use DfaState::{FreeProse, GroundedNumericOrIdentifier, SpanTagCitation, VerbatimQuote};

/// Input descriptor for one active evidence span indexed into [`GroundedDecodingDfa`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroundedSpanInput {
    /// Canonical span identifier (e.g. `"#s0"` or `"s0"`, normalized to `"#s0"`).
    pub span_id: String,
    /// Pre-encoded BPE token sequence of the verbatim evidence span.
    pub tokens: Vec<TokenId>,
    /// Decoded or `.bsrc` verbatim UTF-8 text of the span.
    pub verbatim_text: String,
}

impl GroundedSpanInput {
    pub fn new(
        span_id: impl Into<String>,
        tokens: Vec<TokenId>,
        verbatim_text: impl Into<String>,
    ) -> Self {
        Self {
            span_id: normalize_span_id(&span_id.into()),
            tokens,
            verbatim_text: verbatim_text.into(),
        }
    }
}

/// Normalize `"0"`, `"s0"`, or `"#s0"` into canonical `"#s0"` format.
pub fn normalize_span_id(raw: &str) -> String {
    let trimmed = raw
        .trim()
        .trim_start_matches(['[', '('])
        .trim_end_matches([']', ')'])
        .trim();
    if let Some(rest) = trimmed.strip_prefix("#s") {
        format!("#s{rest}")
    } else if let Some(rest) = trimmed.strip_prefix('s') {
        if !rest.is_empty() && rest.chars().all(|c| c.is_ascii_alphanumeric() || c == '_') {
            format!("#s{rest}")
        } else {
            format!("#s{trimmed}")
        }
    } else if let Some(rest) = trimmed.strip_prefix('#') {
        if rest.starts_with('s') {
            format!("#{rest}")
        } else {
            format!("#s{rest}")
        }
    } else {
        format!("#s{trimmed}")
    }
}

#[derive(Clone, Copy, Debug)]
struct FlatTrieNode {
    edge_start: u32,
    edge_len: u16,
    is_terminal: bool,
}

/// Contiguous CSR-packed token trie for O(depth * log(branch)) bitmask emission.
#[derive(Clone, Debug)]
struct FlatTokenTrie {
    nodes: Vec<FlatTrieNode>,
    edges: Vec<(TokenId, u32)>,
    max_depth: usize,
}

impl FlatTokenTrie {
    fn build(sequences: &[Vec<TokenId>]) -> Self {
        #[derive(Default)]
        struct BuildNode {
            children: Vec<(TokenId, u32)>,
            is_terminal: bool,
        }

        let mut build_nodes = vec![BuildNode::default()];
        let mut max_depth = 0usize;

        for seq in sequences {
            if seq.is_empty() {
                continue;
            }
            if seq.len() > max_depth {
                max_depth = seq.len();
            }
            let mut cur = 0usize;
            for &tok in seq {
                if tok as usize >= VOCAB_200K_SIZE {
                    continue;
                }
                let next = match build_nodes[cur]
                    .children
                    .iter()
                    .find(|&&(t, _)| t == tok)
                    .map(|&(_, child)| child as usize)
                {
                    Some(existing) => existing,
                    None => {
                        let id = build_nodes.len();
                        build_nodes.push(BuildNode::default());
                        build_nodes[cur].children.push((tok, id as u32));
                        id
                    }
                };
                cur = next;
            }
            if cur != 0 {
                build_nodes[cur].is_terminal = true;
            }
        }

        let total_edges: usize = build_nodes.iter().map(|n| n.children.len()).sum();
        let mut nodes = Vec::with_capacity(build_nodes.len());
        let mut edges = Vec::with_capacity(total_edges);

        for mut bn in build_nodes {
            bn.children.sort_unstable_by_key(|&(tok, _)| tok);
            let edge_start = edges.len() as u32;
            let edge_len = bn.children.len().min(u16::MAX as usize) as u16;
            edges.extend_from_slice(&bn.children[..edge_len as usize]);
            nodes.push(FlatTrieNode {
                edge_start,
                edge_len,
                is_terminal: bn.is_terminal,
            });
        }

        Self {
            nodes,
            edges,
            max_depth,
        }
    }

    #[inline]
    fn root_edges(&self) -> &[(TokenId, u32)] {
        let Some(root) = self.nodes.first() else {
            return &[];
        };
        let start = root.edge_start as usize;
        &self.edges[start..start + root.edge_len as usize]
    }

    #[inline]
    fn step(&self, node_idx: usize, tok: TokenId) -> Option<usize> {
        let node = self.nodes.get(node_idx)?;
        let start = node.edge_start as usize;
        let slice = &self.edges[start..start + node.edge_len as usize];
        slice
            .binary_search_by_key(&tok, |&(t, _)| t)
            .ok()
            .map(|pos| slice[pos].1 as usize)
    }

    #[inline]
    fn allow_children_of(&self, node_idx: usize, out_mask: &mut VocabBitmask200k) -> usize {
        let Some(node) = self.nodes.get(node_idx) else {
            return 0;
        };
        let start = node.edge_start as usize;
        let slice = &self.edges[start..start + node.edge_len as usize];
        for &(tok, _) in slice {
            out_mask.allow(tok);
        }
        slice.len()
    }

    /// Match the strictly longest boundary-valid suffix of `recent_tokens` from the trie root
    /// using zero-hashing O(1) bitmask checks.
    #[inline]
    fn match_longest_suffix(
        &self,
        recent_tokens: &[TokenId],
        root_mask: &VocabBitmask200k,
        boundary_guard: Option<(&VocabBitmask200k, &VocabBitmask200k)>,
    ) -> Option<(usize, usize)> {
        if recent_tokens.is_empty() || self.max_depth == 0 || self.nodes.len() <= 1 {
            return None;
        }
        let rlen = recent_tokens.len();
        let max_k = self.max_depth.min(rlen);

        for k in (1..=max_k).rev() {
            let start_idx = rlen - k;
            let first_tok = recent_tokens[start_idx];
            if !root_mask.is_allowed(first_tok) {
                continue;
            }
            if let Some((spaced_roots, mid_literal_toks)) = boundary_guard {
                if start_idx > 0
                    && !spaced_roots.is_allowed(first_tok)
                    && mid_literal_toks.is_allowed(recent_tokens[start_idx - 1])
                {
                    continue;
                }
            }

            let suffix = &recent_tokens[start_idx..];
            let mut cur = 0usize;
            let mut ok = true;
            for &tok in suffix {
                match self.step(cur, tok) {
                    Some(nxt) => cur = nxt,
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok && cur != 0 {
                return Some((cur, k));
            }
        }
        None
    }
}

#[inline]
fn hash_bigram(t0: TokenId, t1: TokenId) -> usize {
    let combined = ((t0 as u64) << 32) | (t1 as u64);
    let mixed = combined.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    ((mixed >> (64 - HASH_BITS)) as usize) & HASH_MASK
}

fn normalize_unit_suffix(raw_unit: &str) -> String {
    let trimmed = raw_unit.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let lower = trimmed.to_lowercase();
    match lower.as_str() {
        "µs" | "μs" | "us" | "microsecond" | "microseconds" => "us".to_string(),
        "ms" | "millisecond" | "milliseconds" => "ms".to_string(),
        "ns" | "nanosecond" | "nanoseconds" => "ns".to_string(),
        "s" | "sec" | "secs" | "second" | "seconds" | "秒" => "s".to_string(),
        "min" | "mins" | "minute" | "minutes" | "分" => "min".to_string(),
        "h" | "hr" | "hrs" | "hour" | "hours" | "時間" => "h".to_string(),
        "b" | "byte" | "bytes" => "bytes".to_string(),
        "kb" => "kb".to_string(),
        "kib" => "kib".to_string(),
        "mb" => "mb".to_string(),
        "mib" => "mib".to_string(),
        "gb" => "gb".to_string(),
        "gib" => "gib".to_string(),
        "tok" | "toks" | "token" | "tokens" => "tokens".to_string(),
        "%" | "percent" => "%".to_string(),
        "x" | "倍" => "x".to_string(),
        "円" | "jpy" | "yen" => "jpy".to_string(),
        "$" | "usd" | "dollar" | "dollars" => "usd".to_string(),
        _ => lower,
    }
}

fn is_standalone_unit_word(word: &str) -> bool {
    let clean =
        word.trim_matches(|c: char| !c.is_alphanumeric() && c != '%' && c != 'µ' && c != 'μ');
    if clean.is_empty() {
        return false;
    }
    matches!(
        clean.to_lowercase().as_str(),
        "us" | "µs"
            | "μs"
            | "microsecond"
            | "microseconds"
            | "ms"
            | "millisecond"
            | "milliseconds"
            | "ns"
            | "nanosecond"
            | "nanoseconds"
            | "sec"
            | "secs"
            | "second"
            | "seconds"
            | "minute"
            | "minutes"
            | "hour"
            | "hours"
            | "byte"
            | "bytes"
            | "kb"
            | "kib"
            | "mb"
            | "mib"
            | "gb"
            | "gib"
            | "token"
            | "tokens"
            | "percent"
            | "usd"
            | "dollars"
            | "dollar"
            | "jpy"
            | "yen"
    )
}

fn parse_currency_prefix(text: &str, pos: usize) -> Option<(&'static str, usize)> {
    let bytes = text.as_bytes();
    if pos >= bytes.len() {
        return None;
    }
    if bytes[pos] == b'$' {
        Some(("usd", 1))
    } else if text[pos..].starts_with('¥') || text[pos..].starts_with('￥') {
        let clen = text[pos..].chars().next().map_or(1, char::len_utf8);
        Some(("jpy", clen))
    } else {
        None
    }
}

fn is_preceded_by_identifier(
    text: &str,
    start: usize,
    last_numeric_end: Option<usize>,
) -> bool {
    if start == 0 {
        return false;
    }
    let bytes = text.as_bytes();
    let prev = bytes[start - 1];
    if prev.is_ascii_alphabetic() || prev == b'_' {
        return true;
    }
    if start >= 2 && bytes[start - 2].is_ascii_alphabetic() {
        if prev == b'-' {
            return last_numeric_end != Some(start - 1);
        }
        if prev == b'.' {
            return true;
        }
        if prev == b':' {
            let mut w = start - 2;
            while w > 0 && bytes[w - 1].is_ascii_alphabetic() {
                w -= 1;
            }
            let prefix = &text[w..start - 1];
            return prefix.eq_ignore_ascii_case("arxiv")
                || prefix.chars().all(|c| c.is_ascii_uppercase());
        }
    }
    false
}

/// Extract canonicalized numeric, unit, percentage, and date literals from `text`
/// (preserving leading unary minus signs `-5`, `-$50`, `-20.5%` while distinguishing
/// date/range hyphens `2026-12-16`, `10-20` and excluding `#s<ID>` span tags and
/// digits embedded inside technical identifiers like `SHA-256` or `VocabBitmask200k`).
pub fn extract_numeric_literals_with_keys(text: &str) -> Vec<(String, String)> {
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut out: Vec<(String, String)> = Vec::new();
    let mut i = 0usize;
    let mut last_numeric_end: Option<usize> = None;

    while i < len {
        if bytes[i] == b'#' && i + 1 < len && (bytes[i + 1] == b's' || bytes[i + 1] == b'S') {
            i += 2;
            while i < len
                && (bytes[i].is_ascii_alphanumeric()
                    || matches!(bytes[i], b'_' | b'<' | b'>' | b'!' | b'?'))
            {
                i += 1;
            }
            continue;
        }

        let start = i;
        let mut is_negative = false;
        let mut prefix_currency = "";

        let can_start_unary_minus = start == 0
            || (!bytes[start - 1].is_ascii_alphanumeric()
                && !matches!(bytes[start - 1], b'_' | b')' | b']' | b'%'));

        if bytes[i] == b'-' && can_start_unary_minus {
            if i + 1 < len && bytes[i + 1].is_ascii_digit() {
                is_negative = true;
                i += 1;
            } else if let Some((curr, clen)) = parse_currency_prefix(text, i + 1) {
                if i + 1 + clen < len && bytes[i + 1 + clen].is_ascii_digit() {
                    is_negative = true;
                    prefix_currency = curr;
                    i += 1 + clen;
                }
            }
        } else if let Some((curr, clen)) = parse_currency_prefix(text, i) {
            if i + clen < len && bytes[i + clen].is_ascii_digit() {
                prefix_currency = curr;
                i += clen;
            } else if i + clen + 1 < len
                && bytes[i + clen] == b'-'
                && bytes[i + clen + 1].is_ascii_digit()
                && can_start_unary_minus
            {
                is_negative = true;
                prefix_currency = curr;
                i += clen + 1;
            }
        }

        if i < len && bytes[i].is_ascii_digit() {
            if is_preceded_by_identifier(text, start, last_numeric_end) {
                while i < len
                    && (bytes[i].is_ascii_alphanumeric()
                        || matches!(bytes[i], b'_' | b'.' | b'-'))
                {
                    i += 1;
                }
                continue;
            }

            let num_start = i;
            while i < len {
                let b = bytes[i];
                if b.is_ascii_digit()
                    || (matches!(b, b',' | b'.' | b'-' | b'/' | b':')
                        && i + 1 < len
                        && bytes[i + 1].is_ascii_digit())
                {
                    i += 1;
                } else {
                    break;
                }
            }
            let num_raw = &text[num_start..i];
            let abs_clean: String = num_raw.chars().filter(|&c| c != ',').collect();
            let num_clean = if is_negative {
                format!("-{abs_clean}")
            } else {
                abs_clean
            };

            let unit_start = i;
            if i < len && bytes[i] == b'%' {
                i += 1;
            } else {
                for ch in text[i..].chars() {
                    if ch.is_ascii_alphabetic()
                        || matches!(
                            ch,
                            'µ' | 'μ' | '秒' | '分' | '日' | '年' | '月' | '円' | '倍' | '件'
                        )
                    {
                        i += ch.len_utf8();
                        if text[unit_start..i] == *"時" && text[i..].starts_with('間') {
                            i += '間'.len_utf8();
                            break;
                        }
                    } else {
                        break;
                    }
                }
            }
            let inline_unit = &text[unit_start..i];

            let (raw_surface, unit_norm) = if !inline_unit.is_empty() {
                (&text[start..i], normalize_unit_suffix(inline_unit))
            } else {
                let mut ws = i;
                while ws < len && bytes[ws] == b' ' {
                    ws += 1;
                }
                let word_start = ws;
                while ws < len && (bytes[ws].is_ascii_alphabetic() || bytes[ws] == b'%') {
                    ws += 1;
                }
                let next_word = &text[word_start..ws];
                if ws > i && is_standalone_unit_word(next_word) {
                    i = ws;
                    (&text[start..i], normalize_unit_suffix(next_word))
                } else {
                    (&text[start..i], prefix_currency.to_string())
                }
            };

            last_numeric_end = Some(i);
            let canonical = if unit_norm.is_empty() {
                num_clean
            } else {
                format!("{num_clean}{unit_norm}")
            };
            out.push((raw_surface.to_string(), canonical));
            continue;
        }

        let ch_len = text[start..].chars().next().map_or(1, char::len_utf8);
        i = start + ch_len;
    }

    out
}

/// Extract canonical normalized numeric/unit/date keys from `text`.
pub fn extract_numeric_literals(text: &str) -> Vec<String> {
    let mut keys = Vec::new();
    for (_, k) in extract_numeric_literals_with_keys(text) {
        if !keys.contains(&k) {
            keys.push(k);
        }
    }
    keys
}

/// Extract technical identifiers (CamelCase, SCREAMING_SNAKE / UPPER acronyms,
/// snake_case / `::` paths, and alphanumeric model/version identifiers like
/// `SHA-256`, `v0.2.0`, `arXiv:2509.25252v3`, `o200k_base`, `VocabBitmask200k`)
/// while excluding citation span tags (`#s0`) and ordinary prose words.
pub fn extract_technical_identifiers(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    while i < len {
        if bytes[i] == b'#' && i + 1 < len && (bytes[i + 1] == b's' || bytes[i + 1] == b'S') {
            i += 2;
            while i < len
                && (bytes[i].is_ascii_alphanumeric()
                    || matches!(bytes[i], b'_' | b'<' | b'>' | b'!' | b'?'))
            {
                i += 1;
            }
            continue;
        }

        if bytes[i].is_ascii_alphabetic() {
            let start = i;
            i += 1;
            while i < len {
                let b = bytes[i];
                if b.is_ascii_alphanumeric() || b == b'_' {
                    i += 1;
                } else if b == b':' && i + 1 < len && bytes[i + 1] == b':' {
                    if i + 2 < len && (bytes[i + 2].is_ascii_alphabetic() || bytes[i + 2] == b'_') {
                        i += 2;
                    } else {
                        break;
                    }
                } else if matches!(b, b':' | b'-' | b'.')
                    && i + 1 < len
                    && bytes[i + 1].is_ascii_alphanumeric()
                {
                    let prefix = &text[start..i];
                    let allow_punct = if b == b':' {
                        prefix.eq_ignore_ascii_case("arxiv")
                            || prefix.chars().all(|c| c.is_ascii_uppercase())
                    } else if b == b'.' {
                        bytes[i + 1].is_ascii_digit()
                    } else {
                        bytes[i + 1].is_ascii_digit()
                            || prefix.chars().any(|c| c.is_ascii_digit())
                    };
                    if allow_punct {
                        i += 1;
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }

            let candidate = text[start..i].trim_end_matches(['.', ':', '-']);
            if is_technical_identifier(candidate) && !out.iter().any(|x| x == candidate) {
                out.push(candidate.to_string());
            }
            continue;
        }

        let ch_len = text[i..].chars().next().map_or(1, char::len_utf8);
        i += ch_len;
    }

    out
}

/// True iff `token` exhibits structural code/spec identifier morphology rather than plain prose.
pub fn is_technical_identifier(token: &str) -> bool {
    if token.len() < 2 || token.starts_with("#s") {
        return false;
    }
    if token.contains('_') || token.contains("::") {
        return token.chars().any(|c| c.is_ascii_alphabetic());
    }

    let has_digit = token.chars().any(|c| c.is_ascii_digit());
    let has_lower = token.chars().any(|c| c.is_ascii_lowercase());
    let upper_count = token.chars().filter(|c| c.is_ascii_uppercase()).count();
    let has_internal_upper = token
        .char_indices()
        .any(|(idx, c)| idx > 0 && c.is_ascii_uppercase());

    if has_lower && has_internal_upper {
        return true;
    }
    if !has_lower
        && upper_count >= 2
        && token.chars().all(|c| c.is_ascii_uppercase() || c == '-')
    {
        return true;
    }
    if has_digit && token.chars().next().is_some_and(|c| c.is_ascii_alphabetic()) {
        return true;
    }
    false
}

/// Space-stripped mid-sentence quote entry path bridging cleanly into `evidence_tokens[join_pos..span_end]`.
#[derive(Clone, Debug, PartialEq, Eq)]
struct AltQuoteStart {
    prefix_tokens: Vec<TokenId>,
    join_pos: u32,
    span_end: u32,
}

#[allow(clippy::too_many_arguments)]
fn push_primary_span_block(
    block: &[TokenId],
    delimiter_token: TokenId,
    evidence_tokens: &mut Vec<TokenId>,
    span_end_by_pos: &mut Vec<u32>,
    next_pos: &mut Vec<u32>,
    head: &mut [u32],
    tail: &mut [u32],
    vocab_set: &mut HashSet<TokenId>,
    unigram_positions: &mut HashMap<TokenId, Vec<u32>>,
) -> (usize, usize) {
    if block.is_empty() {
        let cur = evidence_tokens.len();
        return (cur, cur);
    }
    if !evidence_tokens.is_empty() {
        evidence_tokens.push(ARENA_SENTINEL);
        span_end_by_pos.push(0);
        next_pos.push(NO_POS);
    }
    let start = evidence_tokens.len();
    for &t in block {
        let safe_t = if t == ARENA_SENTINEL {
            ARENA_SENTINEL - 1
        } else {
            t
        };
        evidence_tokens.push(safe_t);
        span_end_by_pos.push(0);
        next_pos.push(NO_POS);
        if (safe_t as usize) < VOCAB_200K_SIZE && safe_t != delimiter_token {
            vocab_set.insert(safe_t);
        }
    }
    let end = evidence_tokens.len();
    let end_u32 = end as u32;
    for slot in &mut span_end_by_pos[start..end] {
        *slot = end_u32;
    }
    for (i, &t0) in evidence_tokens.iter().enumerate().take(end).skip(start) {
        unigram_positions.entry(t0).or_default().push(i as u32);
    }
    if end.saturating_sub(start) >= 2 {
        for i in start..(end - 1) {
            let b = hash_bigram(evidence_tokens[i], evidence_tokens[i + 1]);
            let pos_u32 = i as u32;
            if head[b] == NO_POS {
                head[b] = pos_u32;
                tail[b] = pos_u32;
            } else {
                let prev_tail = tail[b] as usize;
                next_pos[prev_tail] = pos_u32;
                tail[b] = pos_u32;
            }
        }
    }
    (start, end)
}

fn extract_signed_bare_number(raw_surf: &str, norm_key: &str) -> String {
    let is_neg = norm_key.starts_with('-')
        || raw_surf.starts_with('-')
        || raw_surf.starts_with("$-")
        || raw_surf.starts_with("¥-")
        || raw_surf.starts_with("￥-");
    let digits_part: String = raw_surf
        .chars()
        .skip_while(|c| !c.is_ascii_digit())
        .take_while(|c| c.is_ascii_digit() || matches!(c, ',' | '.' | '-' | '/' | ':'))
        .filter(|&c| c != ',')
        .collect();
    if digits_part.is_empty() {
        String::new()
    } else if is_neg {
        format!("-{digits_part}")
    } else {
        digits_part
    }
}

/// Pre-indexed sub-15µs allowed-vocabulary bitmask DFA over active evidence spans.
#[derive(Clone, Debug)]
pub struct GroundedDecodingDfa {
    delimiter_token: TokenId,
    span_ids: Vec<String>,
    span_id_set: HashSet<String>,
    span_trie: FlatTokenTrie,
    span_root_mask: Box<VocabBitmask200k>,
    citation_marker_mask: Box<VocabBitmask200k>,
    citation_close_tokens: Vec<TokenId>,

    literal_trie: FlatTokenTrie,
    literal_root_mask: Box<VocabBitmask200k>,
    spaced_literal_roots_mask: Box<VocabBitmask200k>,
    mid_literal_tokens_mask: Box<VocabBitmask200k>,
    slot_exit_tokens: Vec<TokenId>,

    evidence_tokens: Vec<TokenId>,
    span_end_by_pos: Vec<u32>,
    next_pos: Vec<u32>,
    head: Vec<u32>,
    has_evidence_vocab: bool,
    evidence_vocab_mask: Box<VocabBitmask200k>,
    unigram_positions: Vec<(TokenId, Vec<u32>)>,
    alt_starts_trigger_mask: Box<VocabBitmask200k>,
    alt_starts_by_tok: Vec<(TokenId, Vec<AltQuoteStart>)>,
    merged_punct_trigger_mask: Box<VocabBitmask200k>,
    merged_punct_close_by_tok: Vec<(TokenId, Vec<TokenId>)>,
    quote_open_mask: Box<VocabBitmask200k>,
    quote_close_tokens: Vec<TokenId>,

    global_numbers: HashSet<String>,
    global_raw_numbers: HashSet<String>,
    global_identifiers: HashSet<String>,
    per_span_numbers: HashMap<String, HashSet<String>>,
    per_span_raw_numbers: HashMap<String, HashSet<String>>,
    per_span_identifiers: HashMap<String, HashSet<String>>,
}

impl GroundedDecodingDfa {
    /// Build a [`GroundedDecodingDfa`] from active [`GroundedSpanInput`] items.
    pub fn build<T: Tokenizer>(tokenizer: &T, spans: &[GroundedSpanInput]) -> Self {
        let delimiter_token = tokenizer.delimiter();

        let mut span_ids = Vec::with_capacity(spans.len());
        let mut span_id_set = HashSet::with_capacity(spans.len());
        let mut span_seqs: Vec<Vec<TokenId>> = Vec::new();

        let mut literal_seqs: Vec<Vec<TokenId>> = Vec::new();
        let mut global_numbers = HashSet::new();
        let mut global_raw_numbers = HashSet::new();
        let mut global_identifiers = HashSet::new();
        let mut per_span_numbers: HashMap<String, HashSet<String>> = HashMap::new();
        let mut per_span_raw_numbers: HashMap<String, HashSet<String>> = HashMap::new();
        let mut per_span_identifiers: HashMap<String, HashSet<String>> = HashMap::new();

        let total_toks: usize = spans.iter().map(|s| s.tokens.len() + 2).sum();
        let mut evidence_tokens = Vec::with_capacity(total_toks.max(64));
        let mut span_end_by_pos = Vec::with_capacity(total_toks.max(64));
        let mut next_pos = Vec::with_capacity(total_toks.max(64));
        let mut head = vec![NO_POS; HASH_BUCKETS];
        let mut tail_heads = vec![NO_POS; HASH_BUCKETS];
        let mut vocab_set: HashSet<TokenId> = HashSet::new();
        let mut unigram_positions_map: HashMap<TokenId, Vec<u32>> = HashMap::new();
        let mut alt_starts_map: HashMap<TokenId, Vec<AltQuoteStart>> = HashMap::new();

        for span in spans {
            let sid = normalize_span_id(&span.span_id);
            if span_id_set.insert(sid.clone()) {
                span_ids.push(sid.clone());
                for surface in [
                    sid.clone(),
                    format!(" {sid}"),
                    format!("[{sid}]"),
                    format!(" [{sid}]"),
                    format!("({sid})"),
                    format!(" ({sid})"),
                ] {
                    let enc = tokenizer.encode_text(&surface);
                    if !enc.is_empty() {
                        span_seqs.push(enc);
                    }
                }
            }

            let (_span_start, span_end) = push_primary_span_block(
                &span.tokens,
                delimiter_token,
                &mut evidence_tokens,
                &mut span_end_by_pos,
                &mut next_pos,
                &mut head,
                &mut tail_heads,
                &mut vocab_set,
                &mut unigram_positions_map,
            );

            let mut prev_was_ws = false;
            for (byte_idx, ch) in span.verbatim_text.char_indices() {
                let is_ws = ch.is_whitespace();
                if prev_was_ws && !is_ws && byte_idx > 0 && span_end > 0 {
                    let tail_str = &span.verbatim_text[byte_idx..];
                    let tail_toks = tokenizer.encode_text(tail_str);
                    if !tail_toks.is_empty() {
                        for &t in &tail_toks {
                            if (t as usize) < VOCAB_200K_SIZE && t != delimiter_token {
                                vocab_set.insert(t);
                            }
                        }
                        let common_suffix = tail_toks
                            .iter()
                            .rev()
                            .zip(span.tokens.iter().rev())
                            .take_while(|(a, b)| a == b)
                            .count();
                        if common_suffix < tail_toks.len() {
                            let prefix_tokens: Vec<TokenId> = tail_toks
                                [..tail_toks.len() - common_suffix]
                                .iter()
                                .map(|&t| {
                                    if t == ARENA_SENTINEL {
                                        ARENA_SENTINEL - 1
                                    } else {
                                        t
                                    }
                                })
                                .collect();
                            let first_tok = prefix_tokens[0];
                            let alt = AltQuoteStart {
                                prefix_tokens,
                                join_pos: (span_end - common_suffix) as u32,
                                span_end: span_end as u32,
                            };
                            let bucket_list = alt_starts_map.entry(first_tok).or_default();
                            if !bucket_list.contains(&alt) {
                                bucket_list.push(alt);
                            }
                        }
                    }
                }
                prev_was_ws = is_ws;
            }

            let span_num_entry = per_span_numbers.entry(sid.clone()).or_default();
            let span_raw_num_entry = per_span_raw_numbers.entry(sid.clone()).or_default();
            for (raw_surf, norm_key) in extract_numeric_literals_with_keys(&span.verbatim_text) {
                let bare_digits = extract_signed_bare_number(&raw_surf, &norm_key);
                if !bare_digits.is_empty() {
                    global_raw_numbers.insert(bare_digits.clone());
                    span_raw_num_entry.insert(bare_digits);
                }
                global_numbers.insert(norm_key.clone());
                span_num_entry.insert(norm_key);

                let clean_no_comma: String = raw_surf.chars().filter(|&c| c != ',').collect();
                for form in [
                    raw_surf.clone(),
                    format!(" {raw_surf}"),
                    clean_no_comma.clone(),
                    format!(" {clean_no_comma}"),
                ] {
                    let enc = tokenizer.encode_text(&form);
                    if !enc.is_empty() {
                        literal_seqs.push(enc);
                    }
                }
                if let Some((pre_space, _)) = raw_surf.split_once(' ') {
                    let pre_clean: String = pre_space.chars().filter(|&c| c != ',').collect();
                    for form in [
                        pre_space.to_string(),
                        format!(" {pre_space}"),
                        pre_clean.clone(),
                        format!(" {pre_clean}"),
                    ] {
                        let enc = tokenizer.encode_text(&form);
                        if !enc.is_empty() {
                            literal_seqs.push(enc);
                        }
                    }
                }
            }

            let span_id_entry = per_span_identifiers.entry(sid).or_default();
            for ident in extract_technical_identifiers(&span.verbatim_text) {
                global_identifiers.insert(ident.clone());
                span_id_entry.insert(ident.clone());
                for form in [ident.clone(), format!(" {ident}")] {
                    let enc = tokenizer.encode_text(&form);
                    if !enc.is_empty() {
                        literal_seqs.push(enc);
                    }
                }
                if ident.contains("::") {
                    for part in ident.split("::") {
                        if is_technical_identifier(part) {
                            global_identifiers.insert(part.to_string());
                            span_id_entry.insert(part.to_string());
                            for form in [part.to_string(), format!(" {part}")] {
                                let enc = tokenizer.encode_text(&form);
                                if !enc.is_empty() {
                                    literal_seqs.push(enc);
                                }
                            }
                        }
                    }
                }
            }
        }

        let has_evidence_vocab = !vocab_set.is_empty();
        let mut evidence_vocab_mask = Box::new(VocabBitmask200k::new_empty());
        for t in vocab_set {
            evidence_vocab_mask.allow(t);
        }
        evidence_vocab_mask.disallow(delimiter_token);

        let collect_all_tokens = |surfaces: &[&str]| -> Vec<TokenId> {
            let mut toks = Vec::new();
            for s in surfaces {
                for t in tokenizer.encode_text(s) {
                    if (t as usize) < VOCAB_200K_SIZE
                        && t != delimiter_token
                        && !toks.contains(&t)
                    {
                        toks.push(t);
                    }
                }
            }
            toks
        };

        let mut citation_marker_mask = Box::new(VocabBitmask200k::new_empty());
        for s in ["#", " #", "[#", " [#", "(#", " (#", "#s", " #s", "[#s", " [#s"] {
            for t in tokenizer.encode_text(s) {
                if (t as usize) < VOCAB_200K_SIZE
                    && t != delimiter_token
                    && tokenizer.decode(&[t]).contains('#')
                {
                    citation_marker_mask.allow(t);
                }
            }
        }

        let citation_close_tokens =
            collect_all_tokens(&["]", "].", "],", "] ", ")", ").", ", "]);
        let slot_exit_tokens =
            collect_all_tokens(&[" ", ".", ",", ";", ":", ")", "]", "\n"]);

        let mut quote_open_mask = Box::new(VocabBitmask200k::new_empty());
        for s in [
            "\"", " \"", "(\"", " (\"", ":\"", ": \"", "[\"", " [\"", "=\"", "\n\"", "「",
            " 「", "『", " 『",
        ] {
            if let Some(&last_t) = tokenizer.encode_text(s).last() {
                if (last_t as usize) < VOCAB_200K_SIZE
                    && last_t != delimiter_token
                    && tokenizer
                        .decode(&[last_t])
                        .ends_with(['"', '「', '『'])
                {
                    quote_open_mask.allow(last_t);
                }
            }
        }

        let mut quote_close_tokens = Vec::new();
        for s in [
            "\"", "\".", "\",", "\")", "\"]", "\";", "\":", "\"\n", "」", "」。", "」、",
            "』", "』。"]
        {
            if let Some(&first_t) = tokenizer.encode_text(s).first() {
                if (first_t as usize) < VOCAB_200K_SIZE
                    && first_t != delimiter_token
                    && !quote_close_tokens.contains(&first_t)
                {
                    quote_close_tokens.push(first_t);
                }
            }
        }

        // Map trailing punctuation tokens (e.g. `.`, `,`, `!`, `?`, `。`) to single BPE tokens
        // that merge that exact punctuation with a closing quote (e.g. `."`, `,"`, `!"`, `?"`, `。」`).
        let mut merged_punct_map: HashMap<TokenId, Vec<TokenId>> = HashMap::new();
        for (punct, merged_forms) in [
            (".", &[".\"", ".\"\n", ".\")", ".\","][..]),
            (",", &[",\"", ",\" "][..]),
            ("!", &["!\"", "!\"\n"][..]),
            ("?", &["?\"", "?\"\n"][..]),
            (";", &[";\""][..]),
            ("。", &["。」", "。『", "。」\n"][..]),
        ] {
            let p_toks = tokenizer.encode_text(punct);
            if p_toks.len() == 1 {
                let p_tok = p_toks[0];
                for mf in merged_forms {
                    if let Some(&first_m) = tokenizer.encode_text(mf).first() {
                        if first_m != p_tok
                            && (first_m as usize) < VOCAB_200K_SIZE
                            && first_m != delimiter_token
                        {
                            let dec = tokenizer.decode(&[first_m]);
                            if dec.starts_with(punct)
                                && (dec.contains('"') || dec.contains('」') || dec.contains('』'))
                            {
                                let entry =
                                    merged_punct_map.entry(p_tok).or_default();
                                if !entry.contains(&first_m) {
                                    entry.push(first_m);
                                }
                            }
                        }
                    }
                }
            }
        }

        let span_trie = FlatTokenTrie::build(&span_seqs);
        let mut span_root_mask = Box::new(VocabBitmask200k::new_empty());
        span_trie.allow_children_of(0, &mut span_root_mask);
        span_root_mask.disallow(delimiter_token);

        let literal_trie = FlatTokenTrie::build(&literal_seqs);
        let mut literal_root_mask = Box::new(VocabBitmask200k::new_empty());
        literal_trie.allow_children_of(0, &mut literal_root_mask);
        literal_root_mask.disallow(delimiter_token);

        let mut spaced_literal_roots_mask = Box::new(VocabBitmask200k::new_empty());
        for &(tok, _) in literal_trie.root_edges() {
            if (tok as usize) < VOCAB_200K_SIZE
                && tok != delimiter_token
                && tokenizer
                    .decode(&[tok])
                    .chars()
                    .next()
                    .is_some_and(char::is_whitespace)
            {
                spaced_literal_roots_mask.allow(tok);
            }
        }

        let mut unigram_positions: Vec<(TokenId, Vec<u32>)> = unigram_positions_map.into_iter().collect();
        unigram_positions.sort_unstable_by_key(|(k, _)| *k);

        let mut alt_starts_trigger_mask = Box::new(VocabBitmask200k::new_empty());
        let mut alt_starts_by_tok: Vec<(TokenId, Vec<AltQuoteStart>)> = alt_starts_map.into_iter().collect();
        alt_starts_by_tok.sort_unstable_by_key(|(k, _)| *k);
        for &(k, _) in &alt_starts_by_tok {
            alt_starts_trigger_mask.allow(k);
        }

        let mut merged_punct_trigger_mask = Box::new(VocabBitmask200k::new_empty());
        let mut merged_punct_close_by_tok: Vec<(TokenId, Vec<TokenId>)> = merged_punct_map.into_iter().collect();
        merged_punct_close_by_tok.sort_unstable_by_key(|(k, _)| *k);
        for &(k, _) in &merged_punct_close_by_tok {
            merged_punct_trigger_mask.allow(k);
        }

        let mut unique_lit_toks: HashSet<TokenId> = HashSet::new();
        for seq in &literal_seqs {
            for &t in seq {
                if (t as usize) < VOCAB_200K_SIZE {
                    unique_lit_toks.insert(t);
                }
            }
        }
        let mut mid_literal_tokens_mask = Box::new(VocabBitmask200k::new_empty());
        for t in unique_lit_toks {
            let dec = tokenizer.decode(&[t]);
            if !dec.is_empty() && !dec.chars().all(char::is_whitespace) {
                mid_literal_tokens_mask.allow(t);
            }
        }

        Self {
            delimiter_token,
            span_ids,
            span_id_set,
            span_trie,
            span_root_mask,
            citation_marker_mask,
            citation_close_tokens,
            literal_trie,
            literal_root_mask,
            spaced_literal_roots_mask,
            mid_literal_tokens_mask,
            slot_exit_tokens,
            evidence_tokens,
            span_end_by_pos,
            next_pos,
            head,
            has_evidence_vocab,
            evidence_vocab_mask,
            unigram_positions,
            alt_starts_trigger_mask,
            alt_starts_by_tok,
            merged_punct_trigger_mask,
            merged_punct_close_by_tok,
            quote_open_mask,
            quote_close_tokens,
            global_numbers,
            global_raw_numbers,
            global_identifiers,
            per_span_numbers,
            per_span_raw_numbers,
            per_span_identifiers,
        }
    }

    /// Build directly from active [`Store`] facts (`#s0`, `#s1`, ... in `fact_ids` order).
    pub fn from_store_facts<T: Tokenizer>(
        tokenizer: &T,
        store: &Store,
        fact_ids: &[FactId],
    ) -> Self {
        let mut inputs = Vec::with_capacity(fact_ids.len());
        for (idx, &fid) in fact_ids.iter().enumerate() {
            if let Some(fact) = store.get(fid) {
                let text = tokenizer.decode(&fact.block.tokens);
                inputs.push(GroundedSpanInput::new(
                    format!("#s{idx}"),
                    fact.block.tokens.clone(),
                    text,
                ));
            }
        }
        Self::build(tokenizer, &inputs)
    }

    /// Build directly from `.bpack` `TokenArena` dense IDs via [`Bpack::fact_tokens_into`].
    pub fn from_bpack<T: Tokenizer>(tokenizer: &T, bpack: &Bpack, dense_ids: &[u32]) -> Self {
        let mut inputs = Vec::with_capacity(dense_ids.len());
        let mut scratch = Vec::with_capacity(128);
        for (idx, &dense_id) in dense_ids.iter().enumerate() {
            bpack.fact_tokens_into(dense_id, &mut scratch);
            if !scratch.is_empty() {
                let text = tokenizer.decode(&scratch);
                inputs.push(GroundedSpanInput::new(
                    format!("#s{idx}"),
                    scratch.clone(),
                    text,
                ));
            }
        }
        Self::build(tokenizer, &inputs)
    }

    #[inline]
    pub fn valid_span_ids(&self) -> &[String] {
        &self.span_ids
    }

    #[inline]
    pub fn contains_span_id(&self, span_id: &str) -> bool {
        self.span_id_set.contains(&normalize_span_id(span_id))
    }

    pub fn is_number_grounded_in_span(&self, span_id: &str, norm_num: &str) -> bool {
        let sid = normalize_span_id(span_id);
        if self
            .per_span_numbers
            .get(&sid)
            .is_some_and(|set| set.contains(norm_num))
        {
            return true;
        }
        let claim_is_unitless = !norm_num.is_empty()
            && norm_num
                .chars()
                .all(|c| c.is_ascii_digit() || matches!(c, '.' | '-' | '/' | ':'));
        claim_is_unitless
            && self
                .per_span_raw_numbers
                .get(&sid)
                .is_some_and(|set| set.contains(norm_num))
    }

    pub fn is_number_grounded_globally(&self, norm_num: &str) -> bool {
        if self.global_numbers.contains(norm_num) {
            return true;
        }
        let claim_is_unitless = !norm_num.is_empty()
            && norm_num
                .chars()
                .all(|c| c.is_ascii_digit() || matches!(c, '.' | '-' | '/' | ':'));
        claim_is_unitless && self.global_raw_numbers.contains(norm_num)
    }

    pub fn is_identifier_grounded_in_span(&self, span_id: &str, ident: &str) -> bool {
        let sid = normalize_span_id(span_id);
        self.per_span_identifiers
            .get(&sid)
            .is_some_and(|set| set.contains(ident))
    }

    #[inline]
    pub fn is_identifier_grounded_globally(&self, ident: &str) -> bool {
        self.global_identifiers.contains(ident)
    }

    /// Step-by-step verification helper: returns `true` iff every token in `candidate_tokens`
    /// is permitted consecutively by [`Self::compute_allowed_vocab_bitmask`] in `state`
    /// starting from `initial_recent`.
    pub fn accepts_token_sequence(
        &self,
        state: DfaState,
        initial_recent: &[TokenId],
        candidate_tokens: &[TokenId],
    ) -> bool {
        if candidate_tokens.is_empty() {
            return false;
        }
        let mut mask = VocabBitmask200k::new_empty();
        let mut history = Vec::with_capacity(initial_recent.len() + candidate_tokens.len());
        history.extend_from_slice(initial_recent);
        for &tok in candidate_tokens {
            self.compute_allowed_vocab_bitmask(state, &history, &mut mask);
            if !mask.is_allowed(tok) {
                return false;
            }
            history.push(tok);
        }
        true
    }

    #[inline]
    fn allow_quote_next_token(&self, nxt: TokenId, out_mask: &mut VocabBitmask200k) {
        if nxt != ARENA_SENTINEL && (nxt as usize) < VOCAB_200K_SIZE {
            out_mask.allow(nxt);
            if self.merged_punct_trigger_mask.is_allowed(nxt) {
                if let Ok(pos) = self.merged_punct_close_by_tok.binary_search_by_key(&nxt, |(k, _)| *k) {
                    for &mc in &self.merged_punct_close_by_tok[pos].1 {
                        out_mask.allow(mc);
                    }
                }
            }
        }
    }

    /// Match a complete active quote slice from its opening token along a single contiguous
    /// evidence span (including space-stripped mid-sentence `AltQuoteStart` bridges),
    /// allowing the next token in that same span and/or closing quote tokens when matched.
    fn allow_contiguous_quote_continuations(
        &self,
        quote_slice: &[TokenId],
        out_mask: &mut VocabBitmask200k,
    ) -> bool {
        let qlen = quote_slice.len();
        if qlen == 0 {
            return false;
        }
        let mut matched_any = false;

        if qlen == 1 {
            if let Ok(upos) = self.unigram_positions.binary_search_by_key(&quote_slice[0], |(k, _)| *k) {
                for &p0 in &self.unigram_positions[upos].1 {
                    matched_any = true;
                    let idx = p0 as usize;
                    let se = self.span_end_by_pos[idx] as usize;
                    if idx + 1 < se {
                        self.allow_quote_next_token(self.evidence_tokens[idx + 1], out_mask);
                    }
                }
            }
        } else {
            let q0 = quote_slice[0];
            let q1 = quote_slice[1];
            let bucket = hash_bigram(q0, q1);
            let mut cur = self.head[bucket];
            let mut probes = 0usize;
            while cur != NO_POS && probes < MAX_CHAIN_PROBES {
                probes += 1;
                let pos = cur as usize;
                cur = self.next_pos[pos];
                if self.evidence_tokens[pos] != q0 || self.evidence_tokens[pos + 1] != q1 {
                    continue;
                }
                let se = self.span_end_by_pos[pos] as usize;
                if pos + qlen > se {
                    continue;
                }
                if self.evidence_tokens[pos + 2..pos + qlen] != quote_slice[2..qlen] {
                    continue;
                }
                matched_any = true;
                if pos + qlen < se {
                    self.allow_quote_next_token(self.evidence_tokens[pos + qlen], out_mask);
                }
            }
        }

        if self.alt_starts_trigger_mask.is_allowed(quote_slice[0]) {
            if let Ok(apos) = self.alt_starts_by_tok.binary_search_by_key(&quote_slice[0], |(k, _)| *k) {
            for alt in &self.alt_starts_by_tok[apos].1 {
                let plen = alt.prefix_tokens.len();
                if qlen <= plen {
                    if alt.prefix_tokens[..qlen] == *quote_slice {
                        matched_any = true;
                        if qlen < plen {
                            self.allow_quote_next_token(alt.prefix_tokens[qlen], out_mask);
                        } else {
                            let jp = alt.join_pos as usize;
                            let se = alt.span_end as usize;
                            if jp < se {
                                self.allow_quote_next_token(self.evidence_tokens[jp], out_mask);
                            }
                        }
                    }
                } else if alt.prefix_tokens[..] == quote_slice[..plen] {
                    let rem = qlen - plen;
                    let jp = alt.join_pos as usize;
                    let se = alt.span_end as usize;
                    if jp + rem <= se
                        && self.evidence_tokens[jp..jp + rem] == quote_slice[plen..]
                    {
                        matched_any = true;
                        if jp + rem < se {
                            self.allow_quote_next_token(self.evidence_tokens[jp + rem], out_mask);
                        }
                    }
                }
            }
            }
        }

        if matched_any {
            for &close_t in &self.quote_close_tokens {
                out_mask.allow(close_t);
            }
        }
        matched_any
    }

    /// Compute the 25,000-byte allowed BPE vocabulary bitmask for `(state, recent_tokens)` in `< 15µs`.
    pub fn compute_allowed_vocab_bitmask(
        &self,
        state: DfaState,
        recent_tokens: &[TokenId],
        out_mask: &mut VocabBitmask200k,
    ) {
        match state {
            DfaState::FreeProse => {
                out_mask.allow_all();
                out_mask.disallow(self.delimiter_token);
            }
            DfaState::SpanTagCitation => {
                if self.span_ids.is_empty() {
                    out_mask.clear();
                    return;
                }
                if let Some((node_idx, _matched_len)) = self.span_trie.match_longest_suffix(
                    recent_tokens,
                    &self.span_root_mask,
                    None,
                ) {
                    out_mask.clear();
                    let added = self.span_trie.allow_children_of(node_idx, out_mask);
                    if self.span_trie.nodes[node_idx].is_terminal || added == 0 {
                        for &t in &self.citation_close_tokens {
                            out_mask.allow(t);
                        }
                    }
                    out_mask.disallow(self.delimiter_token);
                } else {
                    let tail_window = &recent_tokens[recent_tokens.len().saturating_sub(4)..];
                    let has_dangling_marker = tail_window
                        .iter()
                        .any(|&t| self.citation_marker_mask.is_allowed(t));
                    if has_dangling_marker {
                        out_mask.clear();
                    } else {
                        out_mask.copy_from(&self.span_root_mask);
                    }
                }
            }
            DfaState::VerbatimQuote => {
                if !self.has_evidence_vocab {
                    out_mask.clear();
                    return;
                }
                if recent_tokens.is_empty()
                    || recent_tokens
                        .last()
                        .is_some_and(|&t| self.quote_open_mask.is_allowed(t))
                {
                    out_mask.copy_from(&self.evidence_vocab_mask);
                    return;
                }

                out_mask.clear();
                if let Some(open_idx) = recent_tokens
                    .iter()
                    .rposition(|&t| self.quote_open_mask.is_allowed(t))
                {
                    let quote_slice = &recent_tokens[open_idx + 1..];
                    if quote_slice.is_empty() {
                        out_mask.copy_from(&self.evidence_vocab_mask);
                        return;
                    }
                    self.allow_contiguous_quote_continuations(quote_slice, out_mask);
                } else if !self.allow_contiguous_quote_continuations(recent_tokens, out_mask) {
                    let max_try = recent_tokens.len().min(32);
                    for k in (1..max_try).rev() {
                        let tail_slice = &recent_tokens[recent_tokens.len() - k..];
                        if self.allow_contiguous_quote_continuations(tail_slice, out_mask) {
                            break;
                        }
                    }
                }
                out_mask.disallow(self.delimiter_token);
            }
            DfaState::GroundedNumericOrIdentifier => {
                if self.literal_trie.nodes.len() <= 1 {
                    out_mask.clear();
                    return;
                }
                let guard = (
                    &*self.spaced_literal_roots_mask,
                    &*self.mid_literal_tokens_mask,
                );
                if let Some((node_idx, _matched_len)) = self.literal_trie.match_longest_suffix(
                    recent_tokens,
                    &self.literal_root_mask,
                    Some(guard),
                ) {
                    out_mask.clear();
                    let added = self.literal_trie.allow_children_of(node_idx, out_mask);
                    if self.literal_trie.nodes[node_idx].is_terminal || added == 0 {
                        for &t in &self.slot_exit_tokens {
                            out_mask.allow(t);
                        }
                    }
                    out_mask.disallow(self.delimiter_token);
                } else if recent_tokens
                    .last()
                    .is_some_and(|&t| self.mid_literal_tokens_mask.is_allowed(t))
                {
                    out_mask.copy_from(&self.spaced_literal_roots_mask);
                } else {
                    out_mask.copy_from(&self.literal_root_mask);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::O200kTokenizer;

    #[test]
    fn vocab_bitmask_200k_layout_is_exact_25000_bytes() {
        assert_eq!(std::mem::size_of::<VocabBitmask200k>(), 25_000);
        let mut mask = VocabBitmask200k::new_empty();
        assert_eq!(mask.count_allowed(), 0);
        mask.allow(0);
        mask.allow(199_999);
        mask.allow(200_000);
        assert!(mask.is_allowed(0));
        assert!(mask.is_allowed(199_999));
        assert!(!mask.is_allowed(200_000));
        assert_eq!(mask.count_allowed(), 2);
    }

    #[test]
    fn dfa_blocks_ungrounded_spans_numbers_and_identifiers() {
        let tok = O200kTokenizer::new();
        let text = "Struct VocabBitmask200k enforces max_connections = 4096 in 15µs.";
        let spans = vec![GroundedSpanInput::new("#s0", tok.encode_text(text), text)];
        let dfa = GroundedDecodingDfa::build(&tok, &spans);
        let mut mask = VocabBitmask200k::new_empty();

        let cite_prefix = tok.encode_text("Reference [#s");
        dfa.compute_allowed_vocab_bitmask(DfaState::SpanTagCitation, &cite_prefix, &mut mask);
        assert!(mask.is_allowed(tok.encode_text("0")[0]));
        assert!(!mask.is_allowed(tok.encode_text("1")[0]));
        assert!(!mask.is_allowed(tok.encode_text("99")[0]));

        let num_prefix = tok.encode_text("Limit is");
        assert!(dfa.accepts_token_sequence(
            DfaState::GroundedNumericOrIdentifier,
            &num_prefix,
            &tok.encode_text(" 4096")
        ));
        assert!(!dfa.accepts_token_sequence(
            DfaState::GroundedNumericOrIdentifier,
            &num_prefix,
            &tok.encode_text(" 4097")
        ));
        assert!(!dfa.accepts_token_sequence(
            DfaState::GroundedNumericOrIdentifier,
            &num_prefix,
            &tok.encode_text(" 8192")
        ));
    }

    #[test]
    fn numeric_slot_never_splices_overlapping_digit_chunks() {
        let tok = O200kTokenizer::new();
        let text = "Primary ID is 123456 and secondary ID is 456789.";
        let spans = vec![GroundedSpanInput::new("#s0", tok.encode_text(text), text)];
        let dfa = GroundedDecodingDfa::build(&tok, &spans);

        let ctx = tok.encode_text("ID:");
        assert!(dfa.accepts_token_sequence(
            DfaState::GroundedNumericOrIdentifier,
            &ctx,
            &tok.encode_text(" 123456.")
        ));
        assert!(dfa.accepts_token_sequence(
            DfaState::GroundedNumericOrIdentifier,
            &ctx,
            &tok.encode_text(" 456789.")
        ));
        assert!(
            !dfa.accepts_token_sequence(
                DfaState::GroundedNumericOrIdentifier,
                &ctx,
                &tok.encode_text(" 123456789")
            ),
            "must never splice 123456 + 456789 into 123456789"
        );
        assert!(
            !dfa.accepts_token_sequence(
                DfaState::GroundedNumericOrIdentifier,
                &[],
                &tok.encode_text("123456789")
            ),
            "unspaced 123456789 splice must also be rejected"
        );
    }

    #[test]
    fn verbatim_quote_blocks_cross_span_splicing_allows_end_close_and_mid_sentence_continuation() {
        let tok = O200kTokenizer::new();
        let s0 = "Cats are really fond of milk";
        let s1 = "Dogs are really fond of milk and cheese.";
        let s2 = "Hello world.";
        let s3 = "The quick brown fox jumps over the lazy dog.";
        let spans = vec![
            GroundedSpanInput::new("#s0", tok.encode_text(s0), s0),
            GroundedSpanInput::new("#s1", tok.encode_text(s1), s1),
            GroundedSpanInput::new("#s2", tok.encode_text(s2), s2),
            GroundedSpanInput::new("#s3", tok.encode_text(s3), s3),
        ];
        let dfa = GroundedDecodingDfa::build(&tok, &spans);

        let open_ctx = tok.encode_text("Excerpt: \"");

        assert!(dfa.accepts_token_sequence(
            DfaState::VerbatimQuote,
            &open_ctx,
            &tok.encode_text("Cats are really fond of milk\"")
        ));
        assert!(dfa.accepts_token_sequence(
            DfaState::VerbatimQuote,
            &open_ctx,
            &tok.encode_text("Dogs are really fond of milk and cheese.\"")
        ));
        assert!(
            !dfa.accepts_token_sequence(
                DfaState::VerbatimQuote,
                &open_ctx,
                &tok.encode_text("Cats are really fond of milk and cheese")
            ),
            "cross-span verbatim quote splicing must be rejected"
        );

        // Step-by-step separate `.` + `"` AND BPE-merged `."` must both succeed at span end!
        let mut step_quote = Vec::new();
        step_quote.extend_from_slice(&tok.encode_text("Hello world."));
        step_quote.extend_from_slice(&tok.encode_text("\""));
        assert!(
            dfa.accepts_token_sequence(DfaState::VerbatimQuote, &open_ctx, &step_quote),
            "step-by-step end-of-span quote close must succeed"
        );
        assert!(
            dfa.accepts_token_sequence(
                DfaState::VerbatimQuote,
                &open_ctx,
                &tok.encode_text("Hello world.\"")
            ),
            "BPE-merged end-of-span quote close must succeed"
        );

        assert!(
            dfa.accepts_token_sequence(
                DfaState::VerbatimQuote,
                &open_ctx,
                &tok.encode_text("quick brown fox jumps over the lazy dog.\"")
            ),
            "mid-sentence space-stripped quote must continue seamlessly past word 3"
        );
    }

    #[test]
    fn negative_numbers_preserve_unary_minus_and_reject_positive_flip() {
        let tok = O200kTokenizer::new();
        let text = "Temperature: -5 degrees on 2026-12-16 with range 10-20 under SHA-256.";
        assert_eq!(
            extract_numeric_literals(text),
            vec![
                "-5".to_string(),
                "2026-12-16".to_string(),
                "10-20".to_string()
            ]
        );

        let only_neg = "Temperature: -5 degrees.";
        let spans = vec![GroundedSpanInput::new(
            "#s0",
            tok.encode_text(only_neg),
            only_neg,
        )];
        let dfa = GroundedDecodingDfa::build(&tok, &spans);
        assert!(dfa.is_number_grounded_in_span("#s0", "-5"));
        assert!(!dfa.is_number_grounded_in_span("#s0", "5"));

        let ctx = tok.encode_text("Temp is");
        assert!(dfa.accepts_token_sequence(
            DfaState::GroundedNumericOrIdentifier,
            &ctx,
            &tok.encode_text(" -5")
        ));
        assert!(
            !dfa.accepts_token_sequence(
                DfaState::GroundedNumericOrIdentifier,
                &ctx,
                &tok.encode_text(" 5")
            ),
            "positive 5 must never be permitted when evidence only has -5"
        );
    }
}
