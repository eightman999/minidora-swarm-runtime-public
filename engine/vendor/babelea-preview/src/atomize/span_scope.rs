//! `TAG_SPAN_SCOPE = 15` — 16-byte fixed-width scope & guard metadata section
//! (`dense_id` 1-to-1 aligned) and zero-LLM $O(|s|)$ multilingual negation,
//! conditional, temporal-bound, and parent-heading extractor (Phase 5A, Sub-Issue #12).
//!
//! Each [`SpanScopeRecord`] occupies exactly 16 bytes in little-endian wire layout:
//! - `0..4`: `heading_rel_back_off: u32` (`fact_span.0 - heading_span.0`; `0` if none)
//! - `4..8`: `subj_entity_hash32: u32` (32-bit FNV-1a subject entity signature)
//! - `8..10`: `heading_span_len: u16` (byte length of verbatim parent heading in `.bsrc`)
//! - `10..12`: `guard_rel_off: u16` (`guard_span.0 - fact_span.0` within the fact span)
//! - `12..14`: `guard_byte_len: u16` (byte length of verbatim guard clause in `.bsrc`,
//!   guaranteed `<= MAX_GUARD_SPAN_BYTES` (`96`) whenever non-zero; `0` when no guard
//!   is present or when dispersed mandatory markers require full-span / multi-clause fallback)
//! - `14..16`: `scope_flags: u16` (`SCOPE_NEGATED`, `SCOPE_CONDITIONAL`,
//!   `SCOPE_TEMPORAL_BOUND`, `SCOPE_DEPRECATED`, `SCOPE_DATA_ONLY_ATTR`)
//!
//! Because both `heading_rel_back_off` and `guard_rel_off` are relative to `fact_span.0`,
//! records are translation-invariant across K-way `.bpack` / `.bsrc` binary merges and
//! stream across compactions with zero BPE re-encoding.

use crate::fact::fnv1a;
use std::io;

/// `.bpack` v2+ section directory tag for the 16-byte `SpanScopeRecord[]` array.
pub const TAG_SPAN_SCOPE: u32 = 15;
/// Fixed byte stride of one [`SpanScopeRecord`].
pub const SPAN_SCOPE_RECORD_BYTES: usize = 16;
/// Strict upper bound (`<= 96` bytes) on any single contiguous `guard_span` stored in a [`SpanScopeRecord`].
pub const MAX_GUARD_SPAN_BYTES: usize = 96;

/// Statement contains an explicit negation or prohibition (`not`, `never`, `禁止`, `ない`, etc.).
pub const SCOPE_NEGATED: u16 = 1 << 0;
/// Statement is gated by an exception or condition (`unless`, `except`, `ただし`, `除く`, etc.).
pub const SCOPE_CONDITIONAL: u16 = 1 << 1;
/// Statement is bounded in time or version (`prior to`, `until`, `以前`, `まで`, etc.).
pub const SCOPE_TEMPORAL_BOUND: u16 = 1 << 2;
/// Statement describes deprecated, obsolete, or superseded behavior.
pub const SCOPE_DEPRECATED: u16 = 1 << 3;
/// Statement is a pure structured key-value, table, or data-only attribute record.
pub const SCOPE_DATA_ONLY_ATTR: u16 = 1 << 4;

/// Bitmask of mandatory scope qualifiers that must never be dropped during verbatim projection.
pub const MANDATORY_GUARD_FLAGS: u16 =
    SCOPE_NEGATED | SCOPE_CONDITIONAL | SCOPE_TEMPORAL_BOUND;

/// Fixed 16-byte `dense_id`-aligned scope & guard descriptor (`TAG_SPAN_SCOPE = 15`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpanScopeRecord {
    pub heading_rel_back_off: u32,
    pub subj_entity_hash32: u32,
    pub heading_span_len: u16,
    pub guard_rel_off: u16,
    pub guard_byte_len: u16,
    pub scope_flags: u16,
}

const _: () = assert!(std::mem::size_of::<SpanScopeRecord>() == SPAN_SCOPE_RECORD_BYTES);

impl SpanScopeRecord {
    /// Encode into 16 little-endian bytes.
    #[inline]
    pub fn to_le_bytes(&self) -> [u8; SPAN_SCOPE_RECORD_BYTES] {
        let mut out = [0u8; SPAN_SCOPE_RECORD_BYTES];
        out[0..4].copy_from_slice(&self.heading_rel_back_off.to_le_bytes());
        out[4..8].copy_from_slice(&self.subj_entity_hash32.to_le_bytes());
        out[8..10].copy_from_slice(&self.heading_span_len.to_le_bytes());
        out[10..12].copy_from_slice(&self.guard_rel_off.to_le_bytes());
        out[12..14].copy_from_slice(&self.guard_byte_len.to_le_bytes());
        out[14..16].copy_from_slice(&self.scope_flags.to_le_bytes());
        out
    }

    /// Decode from 16 little-endian bytes.
    #[inline]
    pub fn from_le_bytes(buf: [u8; SPAN_SCOPE_RECORD_BYTES]) -> Self {
        Self {
            heading_rel_back_off: u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]),
            subj_entity_hash32: u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]),
            heading_span_len: u16::from_le_bytes([buf[8], buf[9]]),
            guard_rel_off: u16::from_le_bytes([buf[10], buf[11]]),
            guard_byte_len: u16::from_le_bytes([buf[12], buf[13]]),
            scope_flags: u16::from_le_bytes([buf[14], buf[15]]),
        }
    }

    /// Whether any mandatory guard flag (`NEGATED | CONDITIONAL | TEMPORAL_BOUND`) is set.
    #[inline]
    pub fn has_mandatory_guard_flag(&self) -> bool {
        (self.scope_flags & MANDATORY_GUARD_FLAGS) != 0
    }

    /// Whether mandatory guard flags are present (`NEGATED | CONDITIONAL | TEMPORAL_BOUND`)
    /// while no single `<= 96B` contiguous guard slice sufficed (`guard_byte_len == 0`),
    /// signaling that callers must preserve the full statement span (or extract multi-guard slices)
    /// rather than relying on a single `<= 96B` window.
    #[inline]
    pub fn requires_full_span_guard_fallback(&self) -> bool {
        self.has_mandatory_guard_flag() && self.guard_byte_len == 0
    }

    /// Resolve the absolute `.bsrc` byte span `(start, end)` of the parent heading
    /// relative to `fact_span_start`.
    #[inline]
    pub fn heading_span(&self, fact_span_start: usize) -> Option<(usize, usize)> {
        if self.heading_rel_back_off == 0 || self.heading_span_len == 0 {
            return None;
        }
        let start = fact_span_start.checked_sub(self.heading_rel_back_off as usize)?;
        let end = start.checked_add(self.heading_span_len as usize)?;
        if start < end && end <= fact_span_start {
            Some((start, end))
        } else {
            None
        }
    }

    /// Resolve the absolute `.bsrc` byte span `(start, end)` of the compact (`<= 96B`) guard
    /// clause inside `fact_span`. Returns `None` when no guard is active or when
    /// [`Self::requires_full_span_guard_fallback`] signals full-span / multi-guard handling.
    #[inline]
    pub fn guard_span(&self, fact_span: (usize, usize)) -> Option<(usize, usize)> {
        if self.guard_byte_len == 0 || (self.guard_byte_len as usize) > MAX_GUARD_SPAN_BYTES {
            return None;
        }
        let start = fact_span.0.checked_add(self.guard_rel_off as usize)?;
        let end = start.checked_add(self.guard_byte_len as usize)?;
        if start < end && end <= fact_span.1 {
            Some((start, end))
        } else {
            None
        }
    }

    /// Resolve either the compact `<= 96B` [`Self::guard_span`] or, when dispersed mandatory
    /// markers exceeded `96` bytes (`requires_full_span_guard_fallback()`), the full `fact_span`.
    #[inline]
    pub fn effective_guard_or_full_span(&self, fact_span: (usize, usize)) -> Option<(usize, usize)> {
        if let Some(g) = self.guard_span(fact_span) {
            Some(g)
        } else if self.requires_full_span_guard_fallback() && fact_span.0 < fact_span.1 {
            Some(fact_span)
        } else {
            None
        }
    }
}

/// Encode a `dense_id`-indexed slice of [`SpanScopeRecord`]s into a `TAG_SPAN_SCOPE` section payload.
pub fn encode_scope_section(records: &[SpanScopeRecord]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(records.len() * SPAN_SCOPE_RECORD_BYTES);
    for rec in records {
        buf.extend_from_slice(&rec.to_le_bytes());
    }
    buf
}

/// Decode a `TAG_SPAN_SCOPE` section payload back into [`SpanScopeRecord`]s.
///
/// An empty byte slice (`&[]`, e.g. from legacy `.bpack` v1/v2 shards without `TAG_SPAN_SCOPE`)
/// decodes cleanly to an empty vector for 100% backward compatibility.
pub fn decode_scope_section(bytes: &[u8]) -> io::Result<Vec<SpanScopeRecord>> {
    if bytes.is_empty() {
        return Ok(Vec::new());
    }
    if bytes.len() % SPAN_SCOPE_RECORD_BYTES != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "TAG_SPAN_SCOPE payload length is not a multiple of 16 bytes",
        ));
    }
    let count = bytes.len() / SPAN_SCOPE_RECORD_BYTES;
    let mut out = Vec::with_capacity(count);
    for chunk in bytes.chunks_exact(SPAN_SCOPE_RECORD_BYTES) {
        let arr: [u8; SPAN_SCOPE_RECORD_BYTES] = chunk.try_into().unwrap();
        out.push(SpanScopeRecord::from_le_bytes(arr));
    }
    Ok(out)
}

/// Zero-heap $O(1)$ record read from an `mmap`ped `TAG_SPAN_SCOPE` section slice.
/// Returns `None` if the shard lacks `TAG_SPAN_SCOPE` or `dense_id` is out of bounds.
#[inline]
pub fn decode_scope_record_at(section_bytes: &[u8], dense_id: u32) -> Option<SpanScopeRecord> {
    let start = (dense_id as usize).checked_mul(SPAN_SCOPE_RECORD_BYTES)?;
    let end = start.checked_add(SPAN_SCOPE_RECORD_BYTES)?;
    if end > section_bytes.len() {
        return None;
    }
    let arr: [u8; SPAN_SCOPE_RECORD_BYTES] = section_bytes[start..end].try_into().unwrap();
    Some(SpanScopeRecord::from_le_bytes(arr))
}

/// Remap per-shard [`SpanScopeRecord`] slices according to a deterministic K-way merge
/// permutation `merge_plan` (`&(src_shard_idx, old_dense_id)` per output `new_dense_id`),
/// performing zero BPE re-encoding and filling `SpanScopeRecord::default()` for legacy
/// v1/v2 shards that do not carry `TAG_SPAN_SCOPE`.
pub fn remap_scope_records_for_merge(
    shard_records: &[&[SpanScopeRecord]],
    merge_plan: &[(usize, u32)],
) -> Vec<SpanScopeRecord> {
    let mut out = Vec::with_capacity(merge_plan.len());
    for &(shard_idx, old_dense_id) in merge_plan {
        let rec = shard_records
            .get(shard_idx)
            .and_then(|records| records.get(old_dense_id as usize))
            .copied()
            .unwrap_or_default();
        out.push(rec);
    }
    out
}

/// Stream-transfer raw 16-byte `TAG_SPAN_SCOPE` sections across a K-way merge plan
/// without intermediate struct materialization or BPE tokenization.
pub fn remap_raw_scope_sections_for_merge(
    shard_sections: &[&[u8]],
    merge_plan: &[(usize, u32)],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(merge_plan.len() * SPAN_SCOPE_RECORD_BYTES);
    let zero_rec = [0u8; SPAN_SCOPE_RECORD_BYTES];
    for &(shard_idx, old_dense_id) in merge_plan {
        let copied = shard_sections.get(shard_idx).and_then(|sec| {
            let s = (old_dense_id as usize).checked_mul(SPAN_SCOPE_RECORD_BYTES)?;
            let e = s.checked_add(SPAN_SCOPE_RECORD_BYTES)?;
            sec.get(s..e)
        });
        match copied {
            Some(bytes) => out.extend_from_slice(bytes),
            None => out.extend_from_slice(&zero_rec),
        }
    }
    out
}

#[inline]
pub fn fnv1a_hash32(bytes: &[u8]) -> u32 {
    let h64 = fnv1a(bytes);
    let folded = ((h64 >> 32) as u32) ^ (h64 as u32);
    if folded == 0 {
        1
    } else {
        folded
    }
}

// ============================================================================
// Zero-LLM O(|s|) UTF-8 Boundary-Safe Multilingual Scope & Heading Extractor
// ============================================================================

const ASCII_NEG_WORDS: &[&str] = &[
    "not",
    "never",
    "cannot",
    "can't",
    "won't",
    "mustn't",
    "shouldn't",
    "doesn't",
    "don't",
    "didn't",
    "isn't",
    "aren't",
    "wasn't",
    "weren't",
    "neither",
    "nor",
    "none",
    "no",
    "prohibited",
    "forbidden",
    "disallowed",
    "unsupported",
    "nicht",
    "niemals",
    "kein",
    "keine",
    "verboten",
    "jamais",
    "interdit",
    "nunca",
    "prohibido",
];

const ASCII_COND_PHRASES: &[&str] = &[
    "provided that",
    "only if",
    "only when",
    "in case",
    "subject to",
    "contingent on",
    "a menos que",
];

const ASCII_COND_WORDS: &[&str] = &[
    "unless",
    "except",
    "if",
    "when",
    "whenever",
    "assuming",
    "sofern",
    "falls",
    "wenn",
    "sauf",
    "excepto",
    "salvo",
];

const ASCII_TEMP_PHRASES: &[&str] = &[
    "prior to",
    "no later than",
    "as of",
    "antes de",
];

const ASCII_TEMP_WORDS: &[&str] = &[
    "until",
    "before",
    "after",
    "since",
    "effective",
    "expires",
    "expired",
    "vor",
    "bis",
    "seit",
    "avant",
    "depuis",
    "hasta",
    "desde",
];

const ASCII_DEPR_WORDS: &[&str] = &[
    "deprecated",
    "obsolete",
    "superseded",
    "legacy",
    "retired",
    "end-of-life",
    "veraltet",
    "obsoleto",
];

const CJK_EU_SUBSTR_MARKERS: &[(&str, u16)] = &[
    // Japanese negations
    ("してはならない", SCOPE_NEGATED),
    ("できません", SCOPE_NEGATED),
    ("ません", SCOPE_NEGATED),
    ("ない", SCOPE_NEGATED),
    ("せず", SCOPE_NEGATED),
    ("禁止", SCOPE_NEGATED),
    ("不可", SCOPE_NEGATED),
    ("無効", SCOPE_NEGATED),
    ("非対応", SCOPE_NEGATED),
    // Japanese conditionals
    ("でない限り", SCOPE_NEGATED | SCOPE_CONDITIONAL),
    ("ただし", SCOPE_CONDITIONAL),
    ("但し", SCOPE_CONDITIONAL),
    ("除く", SCOPE_CONDITIONAL),
    ("除き", SCOPE_CONDITIONAL),
    ("場合", SCOPE_CONDITIONAL),
    ("限り", SCOPE_CONDITIONAL),
    ("ならば", SCOPE_CONDITIONAL),
    ("であれば", SCOPE_CONDITIONAL),
    // Japanese temporal bounds
    ("以前", SCOPE_TEMPORAL_BOUND),
    ("以降", SCOPE_TEMPORAL_BOUND),
    ("期限", SCOPE_TEMPORAL_BOUND),
    ("有効期間", SCOPE_TEMPORAL_BOUND),
    ("失効", SCOPE_TEMPORAL_BOUND),
    ("まで", SCOPE_TEMPORAL_BOUND),
    // Japanese deprecation
    ("非推奨", SCOPE_DEPRECATED),
    ("廃止", SCOPE_DEPRECATED),
    ("旧仕様", SCOPE_DEPRECATED),
    // Chinese negations / conditionals / temporal / deprecation
    ("不得", SCOPE_NEGATED),
    ("严禁", SCOPE_NEGATED),
    ("除非", SCOPE_CONDITIONAL),
    ("除外", SCOPE_CONDITIONAL),
    ("如果", SCOPE_CONDITIONAL),
    ("仅当", SCOPE_CONDITIONAL),
    ("之前", SCOPE_TEMPORAL_BOUND),
    ("之后", SCOPE_TEMPORAL_BOUND),
    ("截至", SCOPE_TEMPORAL_BOUND),
    ("直到", SCOPE_TEMPORAL_BOUND),
    ("已弃用", SCOPE_DEPRECATED),
    ("废弃", SCOPE_DEPRECATED),
    // Non-ASCII European markers
    ("außer", SCOPE_CONDITIONAL),
    ("à moins que", SCOPE_CONDITIONAL),
    ("jusqu'à", SCOPE_TEMPORAL_BOUND),
    ("jamás", SCOPE_NEGATED),
    ("obsolète", SCOPE_DEPRECATED),
];

#[inline]
fn is_ascii_word_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'\'' || b == b'-'
}

fn find_all_ascii_phrases_ci(
    haystack_lower: &[u8],
    phrase: &[u8],
    mut on_hit: impl FnMut(usize, usize),
) {
    if phrase.is_empty() || phrase.len() > haystack_lower.len() {
        return;
    }
    let last_start = haystack_lower.len() - phrase.len();
    let mut i = 0usize;
    while i <= last_start {
        if &haystack_lower[i..i + phrase.len()] == phrase {
            let left_ok = i == 0 || !is_ascii_word_byte(haystack_lower[i - 1]);
            let end = i + phrase.len();
            let right_ok =
                end == haystack_lower.len() || !is_ascii_word_byte(haystack_lower[end]);
            if left_ok && right_ok {
                on_hit(i, end);
                i = end;
                continue;
            }
        }
        i += 1;
    }
}

/// Detect all `(rel_start, rel_end, flag)` guard triggers inside a UTF-8 statement `stmt`.
pub(crate) fn scan_guard_triggers(stmt: &str) -> (u16, Vec<(usize, usize, u16)>) {
    let mut flags = 0u16;
    let mut hits: Vec<(usize, usize, u16)> = Vec::new();

    // 1. Single-pass ASCII case-folded word & multi-word phrase scan (preserves exact byte offsets
    // because `to_ascii_lowercase` is 1-to-1 per byte).
    let lower_bytes: Vec<u8> = stmt.bytes().map(|b| b.to_ascii_lowercase()).collect();

    for &phrase in ASCII_COND_PHRASES {
        find_all_ascii_phrases_ci(&lower_bytes, phrase.as_bytes(), |s, e| {
            if stmt.is_char_boundary(s) && stmt.is_char_boundary(e) {
                flags |= SCOPE_CONDITIONAL;
                hits.push((s, e, SCOPE_CONDITIONAL));
            }
        });
    }
    for &phrase in ASCII_TEMP_PHRASES {
        find_all_ascii_phrases_ci(&lower_bytes, phrase.as_bytes(), |s, e| {
            if stmt.is_char_boundary(s) && stmt.is_char_boundary(e) {
                flags |= SCOPE_TEMPORAL_BOUND;
                hits.push((s, e, SCOPE_TEMPORAL_BOUND));
            }
        });
    }
    find_all_ascii_phrases_ci(&lower_bytes, b"ne pas", |s, e| {
        if stmt.is_char_boundary(s) && stmt.is_char_boundary(e) {
            flags |= SCOPE_NEGATED;
            hits.push((s, e, SCOPE_NEGATED));
        }
    });

    // Tokenize ASCII word runs in O(|stmt|) for exact boundary matching (`not` != `note`).
    let mut i = 0usize;
    while i < lower_bytes.len() {
        if is_ascii_word_byte(lower_bytes[i]) {
            let start = i;
            while i < lower_bytes.len() && is_ascii_word_byte(lower_bytes[i]) {
                i += 1;
            }
            // Trim leading/trailing punctuation hyphens/apostrophes.
            let mut ws = start;
            let mut we = i;
            while ws < we && matches!(lower_bytes[ws], b'\'' | b'-') {
                ws += 1;
            }
            while we > ws && matches!(lower_bytes[we - 1], b'\'' | b'-') {
                we -= 1;
            }
            if ws < we && stmt.is_char_boundary(ws) && stmt.is_char_boundary(we) {
                if let Ok(word) = std::str::from_utf8(&lower_bytes[ws..we]) {
                    if ASCII_NEG_WORDS.contains(&word) {
                        flags |= SCOPE_NEGATED;
                        hits.push((ws, we, SCOPE_NEGATED));
                    }
                    if ASCII_COND_WORDS.contains(&word) {
                        flags |= SCOPE_CONDITIONAL;
                        hits.push((ws, we, SCOPE_CONDITIONAL));
                    }
                    if ASCII_TEMP_WORDS.contains(&word) {
                        flags |= SCOPE_TEMPORAL_BOUND;
                        hits.push((ws, we, SCOPE_TEMPORAL_BOUND));
                    }
                    if ASCII_DEPR_WORDS.contains(&word) {
                        flags |= SCOPE_DEPRECATED;
                        hits.push((ws, we, SCOPE_DEPRECATED));
                    }
                }
            }
        } else {
            i += 1;
        }
    }

    // 2. Multilingual CJK / European UTF-8 marker scan.
    for &(pat, bit) in CJK_EU_SUBSTR_MARKERS {
        for (pos, _) in stmt.match_indices(pat) {
            let end = pos + pat.len();
            flags |= bit;
            hits.push((pos, end, bit));
        }
    }

    // 3. Data-only attribute line heuristic (Markdown table row or `key = value` / `key: value`
    // without narrative sentence punctuation).
    let trimmed = stmt.trim();
    if !trimmed.is_empty() {
        let is_md_table = trimmed.starts_with('|') && trimmed.ends_with('|') && trimmed.len() >= 5;
        let is_kv_attr = !trimmed.ends_with('.')
            && !trimmed.ends_with('。')
            && trimmed.split_whitespace().count() <= 8
            && (trimmed.contains(" = ") || trimmed.contains(": "))
            && trimmed
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
        if is_md_table || is_kv_attr {
            flags |= SCOPE_DATA_ONLY_ATTR;
        }
    }

    hits.sort_unstable_by_key(|&(s, e, _)| (s, e));
    (flags, hits)
}

#[inline]
pub(crate) fn is_clause_delimiter(c: char) -> bool {
    matches!(
        c,
        ',' | ';' | ':' | '(' | ')' | '—' | '–' | '、' | '，' | '；' | '：' | '\n'
    )
}

pub(crate) fn trim_slice_bounds(stmt: &str, mut s: usize, mut e: usize) -> (usize, usize) {
    s = s.min(stmt.len());
    e = e.min(stmt.len());
    while s < e && !stmt.is_char_boundary(s) {
        s += 1;
    }
    while e > s && !stmt.is_char_boundary(e) {
        e -= 1;
    }
    while s < e {
        let ch = stmt[s..e].chars().next().unwrap();
        if ch.is_whitespace() || matches!(ch, ',' | ';' | ':' | '、' | '，') {
            s += ch.len_utf8();
        } else {
            break;
        }
    }
    while e > s {
        let ch = stmt[s..e].chars().next_back().unwrap();
        if ch.is_whitespace() {
            e -= ch.len_utf8();
        } else {
            break;
        }
    }
    (s, e)
}

/// Clamp an oversized unpunctuated guard clause around `[hit_s, hit_e]` on clean UTF-8 / word
/// boundaries so the extracted guard slice is strictly `<= max_bytes`.
///
/// Returns `None` if `[hit_s, hit_e]` itself exceeds `max_bytes` (so callers never emit an
/// oversized slice violating the `<= 96B` contract or silently truncate a mandatory marker).
pub(crate) fn clamp_guard_window(
    stmt: &str,
    clause_s: usize,
    clause_e: usize,
    hit_s: usize,
    hit_e: usize,
    max_bytes: usize,
) -> Option<(usize, usize)> {
    let (ts_clause, te_clause) = trim_slice_bounds(stmt, clause_s, clause_e);
    if ts_clause < te_clause && te_clause - ts_clause <= max_bytes {
        return Some((ts_clause, te_clause));
    }
    let core_len = hit_e.saturating_sub(hit_s);
    if core_len > max_bytes {
        return None;
    }
    if core_len == max_bytes {
        let (ts, te) = trim_slice_bounds(stmt, hit_s, hit_e);
        return (ts < te && te - ts <= max_bytes).then_some((ts, te));
    }
    let pad = (max_bytes - core_len) / 2;
    let mut left = hit_s.saturating_sub(pad / 2).max(clause_s);
    while left < hit_s && !stmt.is_char_boundary(left) {
        left += 1;
    }
    // Snap `left` forward to whitespace boundary if ASCII word was split.
    if left > clause_s
        && left < hit_s
        && stmt.as_bytes()[left].is_ascii_alphanumeric()
        && stmt.as_bytes()[left - 1].is_ascii_alphanumeric()
    {
        if let Some(rel_ws) = stmt[left..hit_s].find(char::is_whitespace) {
            left += rel_ws + 1;
        }
    }

    let mut right = (left + max_bytes).min(clause_e).max(hit_e);
    if right.saturating_sub(left) > max_bytes {
        left = right.saturating_sub(max_bytes).min(hit_s);
        while left < hit_s && !stmt.is_char_boundary(left) {
            left += 1;
        }
    }
    while right > hit_e && !stmt.is_char_boundary(right) {
        right -= 1;
    }
    if right < clause_e
        && right > hit_e
        && stmt.as_bytes()[right - 1].is_ascii_alphanumeric()
        && stmt.as_bytes()[right].is_ascii_alphanumeric()
    {
        if let Some(rel_ws) = stmt[hit_e..right].rfind(char::is_whitespace) {
            right = hit_e + rel_ws;
        }
    }
    let (ts, te) = trim_slice_bounds(stmt, left, right);
    (ts < te && te - ts <= max_bytes).then_some((ts, te))
}

/// Split `stmt` into trimmed punctuation-delimited clauses `(clause_start, clause_end)`,
/// preserving timestamps (`09:00`), Rust paths (`::`), and URL schemes (`://`) intact.
pub(crate) fn split_statement_clauses(stmt: &str) -> Vec<(usize, usize)> {
    let bytes = stmt.as_bytes();
    let mut clauses: Vec<(usize, usize)> = Vec::new();
    let mut cur_start = 0usize;
    for (idx, ch) in stmt.char_indices() {
        let is_delim = if ch == ':' {
            let prev_b = idx.checked_sub(1).and_then(|p| bytes.get(p)).copied();
            let next_b = bytes.get(idx + 1).copied();
            let is_time_or_ratio =
                prev_b.is_some_and(|b| b.is_ascii_digit()) && next_b.is_some_and(|b| b.is_ascii_digit());
            let is_double_colon = prev_b == Some(b':') || next_b == Some(b':');
            let is_url_scheme = stmt[idx..].starts_with("://");
            !is_time_or_ratio && !is_double_colon && !is_url_scheme
        } else {
            is_clause_delimiter(ch)
        };
        if is_delim {
            let (ts, te) = trim_slice_bounds(stmt, cur_start, idx);
            if ts < te {
                clauses.push((ts, te));
            }
            cur_start = idx + ch.len_utf8();
        }
    }
    let (ts, te) = trim_slice_bounds(stmt, cur_start, stmt.len());
    if ts < te {
        clauses.push((ts, te));
    }
    if clauses.is_empty() && !stmt.is_empty() {
        clauses.push((0, stmt.len()));
    }
    clauses
}

/// Select the tightest high-priority verbatim guard clause `(rel_off, byte_len)` inside `stmt`
/// subject to the strict `byte_len <= MAX_GUARD_SPAN_BYTES` (`96` bytes) contract.
///
/// When a clause's mandatory markers span `> 96` bytes (e.g., an unpunctuated sentence with both
/// a leading conditional and a trailing prohibition `> 96` bytes apart), returns `None` so
/// `SpanScopeRecord` leaves `scope_flags` intact and signals `requires_full_span_guard_fallback()`.
fn select_guard_clause(stmt: &str, hits: &[(usize, usize, u16)]) -> Option<(u16, u16)> {
    if hits.is_empty() || stmt.is_empty() {
        return None;
    }
    let clauses = split_statement_clauses(stmt);

    #[derive(Clone, Copy)]
    struct ScoredClause {
        score: u32,
        cs: usize,
        ce: usize,
        first_hs: usize,
        last_he: usize,
        first_mand_hs: usize,
        last_mand_he: usize,
        first_single_he: usize,
    }

    // Score each clause by mandatory qualifier density (NEGATED & CONDITIONAL weighted highest).
    let mut best: Option<ScoredClause> = None;
    for &(cs, ce) in &clauses {
        let mut clause_score = 0u32;
        let mut first_hs = usize::MAX;
        let mut first_single_he = 0usize;
        let mut last_he = 0usize;
        let mut first_mand_hs = usize::MAX;
        let mut last_mand_he = 0usize;

        for &(hs, he, bit) in hits {
            if hs >= cs && he <= ce {
                let w = if (bit & SCOPE_NEGATED) != 0 {
                    8
                } else if (bit & SCOPE_CONDITIONAL) != 0 {
                    7
                } else if (bit & SCOPE_TEMPORAL_BOUND) != 0 {
                    5
                } else {
                    2
                };
                clause_score += w;
                if hs < first_hs {
                    first_hs = hs;
                    first_single_he = he;
                }
                last_he = last_he.max(he);
                if (bit & MANDATORY_GUARD_FLAGS) != 0 {
                    first_mand_hs = first_mand_hs.min(hs);
                    last_mand_he = last_mand_he.max(he);
                }
            }
        }
        if clause_score > 0 {
            let cand = ScoredClause {
                score: clause_score,
                cs,
                ce,
                first_hs,
                last_he,
                first_mand_hs,
                last_mand_he,
                first_single_he,
            };
            if best.is_none_or(|b| cand.score > b.score) {
                best = Some(cand);
            }
        }
    }

    let (gs, ge) = if let Some(b) = best {
        if b.first_mand_hs < b.last_mand_he {
            // Mandatory markers present in winning clause: all mandatory markers in this clause
            // must fit inside `MAX_GUARD_SPAN_BYTES`, otherwise signal full-span/multi-guard fallback!
            clamp_guard_window(
                stmt,
                b.cs,
                b.ce,
                b.first_mand_hs,
                b.last_mand_he,
                MAX_GUARD_SPAN_BYTES,
            )?
        } else {
            // Only non-mandatory markers (e.g. `SCOPE_DEPRECATED`): clamp around all or first marker.
            clamp_guard_window(stmt, b.cs, b.ce, b.first_hs, b.last_he, MAX_GUARD_SPAN_BYTES)
                .or_else(|| {
                    clamp_guard_window(
                        stmt,
                        b.cs,
                        b.ce,
                        b.first_hs,
                        b.first_single_he,
                        MAX_GUARD_SPAN_BYTES,
                    )
                })?
        }
    } else {
        let (hs, he, bit) = hits[0];
        if (bit & MANDATORY_GUARD_FLAGS) != 0 && he.saturating_sub(hs) > MAX_GUARD_SPAN_BYTES {
            return None;
        }
        clamp_guard_window(stmt, 0, stmt.len(), hs, he, MAX_GUARD_SPAN_BYTES)?
    };

    if gs < ge && (ge - gs) <= MAX_GUARD_SPAN_BYTES {
        if let (Ok(off), Ok(len)) = (u16::try_from(gs), u16::try_from(ge - gs)) {
            return Some((off, len));
        }
    }
    None
}

fn infer_subject_hash32(stmt: &str, subject_hint: Option<&str>) -> u32 {
    if let Some(s) = subject_hint {
        let trimmed = s.trim();
        if !trimmed.is_empty() {
            return fnv1a_hash32(trimmed.to_lowercase().as_bytes());
        }
    }
    // Japanese topic/subject marker (`は` / `が`) extraction.
    for marker in ["は", "が"] {
        if let Some(pos) = stmt.find(marker) {
            let prefix = stmt[..pos].trim_matches(|c: char| {
                c.is_whitespace() || matches!(c, '「' | '『' | '#' | '*' | '-')
            });
            let cand = prefix
                .rsplit(['、', '，', '。', ' '])
                .next()
                .unwrap_or(prefix)
                .trim();
            if !cand.is_empty() && cand.chars().count() <= 24 {
                return fnv1a_hash32(cand.to_lowercase().as_bytes());
            }
        }
    }
    // First non-stopword alphanumeric / identifier token.
    for tok in stmt.split(|c: char| c.is_whitespace() || matches!(c, ',' | ';' | ':' | '(' | ')')) {
        let clean = tok.trim_matches(|c: char| !c.is_alphanumeric() && c != '_' && c != '-');
        if clean.len() >= 2 {
            let low = clean.to_lowercase();
            if !matches!(
                low.as_str(),
                "the" | "a" | "an" | "if" | "when" | "unless" | "except" | "prior" | "until"
            ) {
                return fnv1a_hash32(low.as_bytes());
            }
        }
    }
    0
}

/// Parse a line of `source_text` to check whether it is a Markdown or numbered section heading,
/// returning the verbatim trimmed byte span `(h_start, h_end)` inside `source_text`.
fn parse_heading_line(
    source_text: &str,
    line_start: usize,
    line_end: usize,
) -> Option<(usize, usize)> {
    let line = &source_text[line_start..line_end];
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lead_ws = line.len() - line.trim_start().len();
    let abs_start = line_start + lead_ws;
    let abs_end = abs_start + trimmed.len();

    // 1. Markdown ATX heading: `# Heading`, `## Section 2`, etc.
    if trimmed.starts_with('#') {
        let hashes = trimmed.bytes().take_while(|&b| b == b'#').count();
        if (1..=6).contains(&hashes) && trimmed.as_bytes().get(hashes) == Some(&b' ') {
            let inner = trimmed[hashes..].trim_start();
            let inner_trimmed = inner.trim_end_matches('#').trim_end();
            if !inner_trimmed.is_empty() {
                let offset_in_trimmed = trimmed.len() - trimmed[hashes..].len()
                    + (trimmed[hashes..].len() - inner.len());
                let hs = abs_start + offset_in_trimmed;
                let he = hs + inner_trimmed.len();
                if source_text.is_char_boundary(hs) && source_text.is_char_boundary(he) && hs < he {
                    return Some((hs, he));
                }
            }
        }
    }

    // 2. Legal / technical section header lines (`Section 4.2 ...`, `第3条 ...`, `[Section]`)
    // that do not end with normal sentence periods.
    let is_bracket_hdr =
        trimmed.starts_with('[') && trimmed.ends_with(']') && trimmed.len() <= 80;
    let is_legal_article = (trimmed.starts_with("Section ")
        || trimmed.starts_with("SECTION ")
        || (trimmed.starts_with('第') && (trimmed.contains('条') || trimmed.contains('章'))))
        && trimmed.len() <= 96
        && !trimmed.ends_with('.')
        && !trimmed.ends_with('。');

    if is_bracket_hdr || is_legal_article {
        return Some((abs_start, abs_end));
    }
    None
}

/// Check if a standalone decoded line is a heading and return its relative byte span `(hs, he)`.
#[inline]
pub(crate) fn parse_heading_line_rel(line: &str) -> Option<(usize, usize)> {
    parse_heading_line(line, 0, line.len())
}

/// Build a [`SpanScopeRecord`] from an already-decoded `.bpack` fact statement when compiling
/// a `.bpack` v2 shard from `Store` without an explicit raw `.bsrc` buffer.
///
/// Relative byte offsets (`guard_rel_off`, `guard_byte_len`, `heading_rel_back_off`, `heading_span_len`)
/// are populated whenever `fact_span` is non-empty and `decoded_stmt.len() == fact_span.1 - fact_span.0`
/// (guaranteeing 1-to-1 `.bsrc` UTF-8 byte alignment), while `scope_flags` and `subj_entity_hash32`
/// are always populated.
pub(crate) fn build_scope_record_from_decoded_fact(
    decoded_stmt: &str,
    fact_span: (usize, usize),
    pack_headings: Option<&[(usize, usize)]>,
    subject_hint: Option<&str>,
) -> SpanScopeRecord {
    if decoded_stmt.is_empty() {
        return SpanScopeRecord::default();
    }
    let (scope_flags, hits) = scan_guard_triggers(decoded_stmt);
    let subj_entity_hash32 = infer_subject_hash32(decoded_stmt, subject_hint);

    let (s, e) = fact_span;
    let byte_aligned_with_span = s < e && decoded_stmt.len() == e - s;
    let (guard_rel_off, guard_byte_len) = if byte_aligned_with_span {
        select_guard_clause(decoded_stmt, &hits).unwrap_or((0, 0))
    } else {
        (0, 0)
    };

    let (heading_rel_back_off, heading_span_len) = if byte_aligned_with_span {
        if let Some(headings) = pack_headings {
            let h_idx = headings.partition_point(|&(_, he)| he <= s);
            if h_idx > 0 {
                let (hs, he) = headings[h_idx - 1];
                if hs < he && he <= s {
                    match (u32::try_from(s - hs), u16::try_from(he - hs)) {
                        (Ok(bo), Ok(hl)) if bo > 0 && hl > 0 => (bo, hl),
                        _ => (0, 0),
                    }
                } else {
                    (0, 0)
                }
            } else {
                (0, 0)
            }
        } else {
            (0, 0)
        }
    } else {
        (0, 0)
    };

    SpanScopeRecord {
        heading_rel_back_off,
        subj_entity_hash32,
        heading_span_len,
        guard_rel_off,
        guard_byte_len,
        scope_flags,
    }
}

fn collect_headings(source_text: &str) -> Vec<(usize, usize)> {
    let mut headings = Vec::new();
    let mut line_start = 0usize;
    for (idx, b) in source_text.bytes().enumerate() {
        if b == b'\n' {
            if let Some(h) = parse_heading_line(source_text, line_start, idx) {
                headings.push(h);
            }
            line_start = idx + 1;
        }
    }
    if line_start < source_text.len() {
        if let Some(h) = parse_heading_line(source_text, line_start, source_text.len()) {
            headings.push(h);
        }
    }
    headings
}

fn build_record_with_headings(
    source_text: &str,
    headings: &[(usize, usize)],
    span: (usize, usize),
    subject_hint: Option<&str>,
) -> SpanScopeRecord {
    let (s, e) = span;
    if s >= e
        || e > source_text.len()
        || !source_text.is_char_boundary(s)
        || !source_text.is_char_boundary(e)
    {
        return SpanScopeRecord::default();
    }
    let stmt = &source_text[s..e];

    // Nearest preceding heading strictly before `span.0` via binary search.
    let h_idx = headings.partition_point(|&(_, he)| he <= s);
    let (heading_rel_back_off, heading_span_len) = if h_idx > 0 {
        let (hs, he) = headings[h_idx - 1];
        let back_off = s - hs;
        let h_len = he - hs;
        match (u32::try_from(back_off), u16::try_from(h_len)) {
            (Ok(bo), Ok(hl)) if bo > 0 && hl > 0 => (bo, hl),
            _ => (0, 0),
        }
    } else {
        (0, 0)
    };

    let (scope_flags, hits) = scan_guard_triggers(stmt);
    let (guard_rel_off, guard_byte_len) = select_guard_clause(stmt, &hits).unwrap_or((0, 0));
    let subj_entity_hash32 = infer_subject_hash32(stmt, subject_hint);

    SpanScopeRecord {
        heading_rel_back_off,
        subj_entity_hash32,
        heading_span_len,
        guard_rel_off,
        guard_byte_len,
        scope_flags,
    }
}

/// Extract a single 16-byte [`SpanScopeRecord`] for `span` inside `source_text` with zero LLM calls.
pub fn extract_span_scope(
    source_text: &str,
    span: (usize, usize),
    subject_hint: Option<&str>,
) -> SpanScopeRecord {
    let prefix_end = span.0.min(source_text.len());
    let safe_end = {
        let mut p = prefix_end;
        while p > 0 && !source_text.is_char_boundary(p) {
            p -= 1;
        }
        p
    };
    let headings = collect_headings(&source_text[..safe_end]);
    build_record_with_headings(source_text, &headings, span, subject_hint)
}

/// Batch-extract `dense_id`-aligned [`SpanScopeRecord`]s for all `spans` in `source_text`
/// in a single $O(|S|)$ document heading pass.
pub fn extract_span_scopes_batch(
    source_text: &str,
    spans: &[(usize, usize)],
    subjects: Option<&[Option<&str>]>,
) -> Vec<SpanScopeRecord> {
    let headings = collect_headings(source_text);
    spans
        .iter()
        .enumerate()
        .map(|(i, &sp)| {
            let subj = subjects.and_then(|s| s.get(i)).copied().flatten();
            build_record_with_headings(source_text, &headings, sp, subj)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn span_scope_record_is_16_bytes_and_roundtrips_le() {
        assert_eq!(std::mem::size_of::<SpanScopeRecord>(), 16);
        let rec = SpanScopeRecord {
            heading_rel_back_off: 128,
            heading_span_len: 24,
            subj_entity_hash32: 0xDEAD_BEEF,
            guard_rel_off: 4,
            guard_byte_len: 38,
            scope_flags: SCOPE_NEGATED | SCOPE_CONDITIONAL | SCOPE_TEMPORAL_BOUND,
        };
        let encoded = encode_scope_section(&[rec]);
        assert_eq!(encoded.len(), 16);
        let decoded = decode_scope_section(&encoded).unwrap();
        assert_eq!(decoded, vec![rec]);
        assert_eq!(decode_scope_record_at(&encoded, 0), Some(rec));
        assert_eq!(decode_scope_record_at(&encoded, 1), None);
    }

    #[test]
    fn ascii_word_boundaries_do_not_false_trigger_on_note_or_knot() {
        let doc = "## Release Notes\nPlease note that the silk knot holds 45 kg.";
        let stmt_start = doc.find("Please").unwrap();
        let rec = extract_span_scope(doc, (stmt_start, doc.len()), None);
        assert_eq!(rec.scope_flags & SCOPE_NEGATED, 0);
        let h_span = rec.heading_span(stmt_start).unwrap();
        assert_eq!(&doc[h_span.0..h_span.1], "Release Notes");
    }

    #[test]
    fn repeated_ascii_phrases_and_96b_guard_contract_enforced() {
        // Repeated multi-word phrase `"prior to"` in second clause must boost second clause (`8 + 5 = 13 > 5`).
        let multi = "Backup rotates prior to 04:00, whereas primary link must never drop prior to 09:00.";
        let rec = extract_span_scope(multi, (0, multi.len()), None);
        let g = rec.guard_span((0, multi.len())).unwrap();
        assert!(g.1 - g.0 <= MAX_GUARD_SPAN_BYTES);
        assert!(multi[g.0..g.1].contains("never") && multi[g.0..g.1].contains("prior to 09:00"));

        // Dispersed mandatory markers > 96B in a single unpunctuated clause must NOT emit > 96B guard_span:
        let ja = "ただし緊急冷却モードを除く通常運転時は2026年以前のプロトコルを使用してはならない。";
        assert!(ja.len() > MAX_GUARD_SPAN_BYTES);
        let ja_rec = extract_span_scope(ja, (0, ja.len()), None);
        assert!(ja_rec.has_mandatory_guard_flag());
        assert_eq!(ja_rec.guard_span((0, ja.len())), None);
        assert!(ja_rec.requires_full_span_guard_fallback());
        assert_eq!(
            ja_rec.effective_guard_or_full_span((0, ja.len())),
            Some((0, ja.len()))
        );
    }
}
