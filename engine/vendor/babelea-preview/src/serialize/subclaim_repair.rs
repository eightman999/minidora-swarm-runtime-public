//! Phase 7B (Sub-Issue #32): Sub-500µs Text-Mode `SubClaimRepair` Verifier & Repairer.
//!
//! Applies the same pre-indexed literal, identifier, and citation tables from
//! [`GroundedDecodingDfa`] alongside [`EvidenceFrame`] epistemic policies in
//! text response verification mode (`arXiv:2609.38222`), executing in `< 500µs` per response:
//! 1. Splits draft responses into atomic sub-claims + `[#sID]` span bindings.
//! 2. Checks signed numeric/unit/date fidelity against the cited `.bsrc` verbatim excerpt
//!    (including claims inside mixed parentheticals like `(999ms [#s0])`).
//! 3. Checks CamelCase / UPPER / snake_case / model-number technical identifier grounding.
//! 4. Checks `SCOPE_NEGATED` negation polarity alignment (`not`/`never`/`ない`/`不可`) bound
//!    directly to the specific cited span(s) grounding each asserted number/identifier.
//! 5. Enforces mandatory `[未検証外部情報]` provenance annotation on `L0Unverified` claims
//!    (both explicitly cited and uncited claims backed solely by `L0Unverified` evidence).
//! 6. Selectively prunes or replaces ungrounded clauses with exact `.bsrc` verbatim excerpts
//!    while preserving valid clauses untouched.

use crate::serialize::dfa_mask::{
    extract_numeric_literals, extract_numeric_literals_with_keys, extract_technical_identifiers,
    is_technical_identifier, GroundedDecodingDfa,
};
use crate::serialize::evidence_frame::{EvidenceEntry, EvidenceFrame, FrameStatus, TrustTier};
use crate::tokenizer::Tokenizer;

/// Mandatory provenance tag required on any sub-claim backed by `FrameStatus::L0Unverified`.
pub const L0_UNVERIFIED_PREFIX: &str = "[未検証外部情報]";

/// Repair policy applied to sub-claims that fail grounding verification.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RepairMode {
    /// Replace corrupted cited sub-claims with exact `.bsrc` verbatim excerpts when a certified
    /// span target exists; prune clauses bound to unknown/UNSAT spans or uncited hallucinations.
    #[default]
    ReplaceWithBsrcOrPrune,
    /// Prune any factually ungrounded sub-claim (still prepending `[未検証外部情報]` when an L0
    /// sub-claim is factually grounded and only lacks its provenance prefix).
    PruneOnly,
}

/// Specific grounding violation detected on an atomic sub-claim.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SubClaimViolation {
    /// Numeric, percentage, date, or unit expression absent from cited `.bsrc` excerpt.
    UngroundedNumericOrUnit { literal: String },
    /// CamelCase, UPPER, snake_case, or model/version identifier absent from cited `.bsrc` excerpt.
    UngroundedIdentifier { identifier: String },
    /// Negation polarity (`not`/`never`/`ない`/`不可`) contradicts source `negated` flag.
    NegationPolarityMismatch {
        span_id: String,
        expected_negated: bool,
        found_negated: bool,
    },
    /// Claim relies on an `L0Unverified` span without the mandatory `[未検証外部情報]` prefix.
    MissingL0UnverifiedPrefix { span_id: String },
    /// Claim cites a stale superseded span `#s{old}` instead of `#s{winner}`.
    SupersededSpan {
        cited_span_id: String,
        winner_span_id: String,
    },
    /// Claim cites a non-existent `#sID` or an unresolved `UnsatConflict` span.
    InvalidOrConflictedSpan { span_id: String },
}

/// Disposition of an individual atomic sub-claim after verification & repair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClauseDisposition {
    /// Clause passed all grounding checks and was retained verbatim.
    Preserved,
    /// Factually valid L0 clause received the mandatory `[未検証外部情報]` prefix.
    PrefixedL0,
    /// Corrupted clause was replaced with the cited (or superseding) exact `.bsrc` excerpt.
    ReplacedWithVerbatim,
    /// Unrepairable or uncited hallucinated clause was pruned.
    Pruned,
}

/// Audit record for one inspected sub-claim.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AuditedSubClaim {
    pub original_text: String,
    pub cited_span_ids: Vec<String>,
    pub violations: Vec<SubClaimViolation>,
    pub disposition: ClauseDisposition,
    pub emitted_text: Option<String>,
}

/// Complete verification and repair report returned by [`SubClaimRepair::verify_and_repair`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SubClaimRepairReport {
    /// Repaired response text with valid clauses preserved and invalid clauses repaired or pruned.
    pub repaired_text: String,
    /// Per-clause audit trail.
    pub clauses: Vec<AuditedSubClaim>,
    pub preserved_count: usize,
    pub replaced_count: usize,
    pub prefixed_l0_count: usize,
    pub pruned_count: usize,
    pub total_violations: usize,
}

impl SubClaimRepairReport {
    #[inline]
    pub fn is_clean(&self) -> bool {
        self.total_violations == 0
    }
}

#[inline]
fn utf8_char_width(lead: u8) -> usize {
    if lead < 0x80 {
        1
    } else if lead < 0xE0 {
        2
    } else if lead < 0xF0 {
        3
    } else {
        4
    }
}

/// True iff `inner` (the content inside `[...]` or `(...)`) consists strictly of one or more
/// `#s<ID>` citation markers separated only by whitespace or list separators (`,`, `;`, `/`, `、`).
#[inline]
fn is_pure_citation_group(inner: &str) -> bool {
    let bytes = inner.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut saw_cite = false;

    while i < len {
        let b = bytes[i];
        if matches!(b, b' ' | b'\t' | b',' | b';' | b'/') {
            i += 1;
            continue;
        }
        if b == 0xE3 && i + 3 <= len && bytes[i + 1] == 0x80 && bytes[i + 2] == 0x81 {
            // UTF-8 `'、'`
            i += 3;
            continue;
        }
        if b == b'#'
            && i + 2 < len
            && (bytes[i + 1] == b's' || bytes[i + 1] == b'S')
            && (bytes[i + 2].is_ascii_alphanumeric() || bytes[i + 2] == b'_')
        {
            i += 2;
            while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            saw_cite = true;
            continue;
        }
        return false;
    }
    saw_cite
}

/// Find the matching non-nested close bracket `close_ch` starting from `start` in `bytes`.
#[inline]
fn find_flat_close_bracket(bytes: &[u8], start: usize, close_ch: u8) -> Option<usize> {
    let len = bytes.len();
    let mut k = start;
    while k < len {
        let b = bytes[k];
        if b == close_ch {
            return Some(k);
        }
        if b == b'[' || b == b'(' {
            return None;
        }
        k += 1;
    }
    None
}

/// Extract all canonical `#s<ID>` span bindings referenced inside `clause`.
pub fn extract_citation_span_ids(clause: &str) -> Vec<String> {
    let bytes = clause.as_bytes();
    let len = bytes.len();
    let mut out: Vec<String> = Vec::new();
    let mut i = 0usize;

    while i + 2 < len {
        if bytes[i] == b'#' && (bytes[i + 1] == b's' || bytes[i + 1] == b'S') {
            let id_start = i + 2;
            let mut j = id_start;
            while j < len && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_') {
                j += 1;
            }
            if j > id_start {
                let id_slice = &clause[id_start..j];
                let mut dup = false;
                for existing in &out {
                    if existing.len() == id_slice.len() + 2 && &existing[2..] == id_slice {
                        dup = true;
                        break;
                    }
                }
                if !dup {
                    let mut s = String::with_capacity(2 + id_slice.len());
                    s.push_str("#s");
                    s.push_str(id_slice);
                    out.push(s);
                }
                i = j;
                continue;
            }
        }
        i += 1;
    }
    out
}

/// Strip pure `[#s...]` / `(#s...)` citation groups, bare `#s<ID>` tags, and the
/// `[未検証外部情報]` prefix from `clause`, while preserving all non-citation words,
/// numbers, identifiers, and negation markers inside mixed parentheticals like `(999ms [#s0])`.
fn strip_citations_and_l0_tag(clause: &str) -> String {
    let mut cleaned = clause.trim();
    let stripped_bullet = cleaned.trim_start_matches(['-', '*', ' ']);
    if let Some(rest) = stripped_bullet.strip_prefix(L0_UNVERIFIED_PREFIX) {
        cleaned = rest.trim_start();
    } else if let Some(rest) = cleaned.strip_prefix(L0_UNVERIFIED_PREFIX) {
        cleaned = rest.trim_start();
    }

    let bytes = cleaned.as_bytes();
    let len = bytes.len();
    let mut out: Vec<u8> = Vec::with_capacity(len);
    let mut i = 0usize;

    while i < len {
        let b = bytes[i];
        if b == b'[' || b == b'(' {
            let close_ch = if b == b'[' { b']' } else { b')' };
            if let Some(close_idx) = find_flat_close_bracket(bytes, i + 1, close_ch) {
                if is_pure_citation_group(&cleaned[i + 1..close_idx]) {
                    i = close_idx + 1;
                    continue;
                }
            }
        }
        if b == b'#'
            && i + 2 < len
            && (bytes[i + 1] == b's' || bytes[i + 1] == b'S')
            && bytes[i + 2].is_ascii_alphanumeric()
        {
            i += 2;
            while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            continue;
        }
        if b < 0x80 {
            out.push(b);
            i += 1;
        } else {
            let w = utf8_char_width(b).min(len - i);
            out.extend_from_slice(&bytes[i..i + w]);
            i += w;
        }
    }
    // `out` only skipped valid ASCII/UTF-8 character boundaries from valid `&str` `cleaned`.
    String::from_utf8(out).unwrap_or_default()
}

#[inline]
fn is_attribution_lead_in_only(segment: &str) -> bool {
    let head = match segment.find(['[', '(', '#']) {
        Some(idx) => segment[..idx].trim(),
        None => segment.trim(),
    };
    if head.is_empty() {
        return true;
    }
    if head.len() <= 16 && head.is_ascii() {
        return head.eq_ignore_ascii_case("according to")
            || head.eq_ignore_ascii_case("per")
            || head.eq_ignore_ascii_case("in")
            || head.eq_ignore_ascii_case("from")
            || head.eq_ignore_ascii_case("under")
            || head.eq_ignore_ascii_case("by")
            || head.eq_ignore_ascii_case("see")
            || head.eq_ignore_ascii_case("based on")
            || head.eq_ignore_ascii_case("as stated in")
            || head.eq_ignore_ascii_case("as shown in");
    }
    head.ends_with("によれば") || head.ends_with("によると")
}

/// Split `draft_text` into atomic sub-claims while keeping decimal numbers (`99.95%`),
/// version/spec strings (`v0.2.0`, `arXiv:2609.38222`, `.bsrc`), mixed parentheticals
/// (`(999ms [#s0])`), and post-period pure citations (`"Fact. [#s0]"`) intact, and splitting
/// coordinated multi-citation clauses (`"Clause A [#s0], and Clause B [#s1]."`).
pub fn split_into_subclaims(draft_text: &str) -> Vec<String> {
    split_into_subclaim_slices(draft_text)
        .into_iter()
        .map(str::to_string)
        .collect()
}

fn split_into_subclaim_slices(draft_text: &str) -> Vec<&str> {
    let mut out: Vec<&str> = Vec::with_capacity(12);
    let bytes = draft_text.as_bytes();
    let len = bytes.len();
    let mut start = 0usize;
    let mut i = 0usize;
    let mut bracket_depth = 0usize;
    let mut top_open_idx = 0usize;

    fn push_trimmed<'s>(s: &'s str, dst: &mut Vec<&'s str>) {
        let t = s.trim();
        if !t.is_empty() {
            dst.push(t);
        }
    }

    while i < len {
        let b = bytes[i];
        if b == b'[' || b == b'(' {
            if bracket_depth == 0 {
                top_open_idx = i;
            }
            bracket_depth += 1;
            i += 1;
            continue;
        }
        if b == b']' || b == b')' {
            let was_pure_cite_close = bracket_depth == 1
                && top_open_idx >= start
                && is_pure_citation_group(&draft_text[top_open_idx + 1..i]);
            bracket_depth = bracket_depth.saturating_sub(1);
            i += 1;

            if was_pure_cite_close && i < len {
                let mut p = i;
                while p < len && bytes[p] == b' ' {
                    p += 1;
                }
                let comma_len = if p < len && bytes[p] == b',' {
                    Some(1usize)
                } else if p + 3 <= len
                    && bytes[p] == 0xE3
                    && bytes[p + 1] == 0x80
                    && bytes[p + 2] == 0x81
                {
                    Some(3usize)
                } else {
                    None
                };
                if let Some(clen) = comma_len {
                    let mut after_comma = p + clen;
                    while after_comma < len && bytes[after_comma] == b' ' {
                        after_comma += 1;
                    }
                    let next_is_immediate_cite = after_comma + 2 < len
                        && ((matches!(bytes[after_comma], b'[' | b'(')
                            && bytes[after_comma + 1] == b'#')
                            || (bytes[after_comma] == b'#'
                                && (bytes[after_comma + 1] == b's'
                                    || bytes[after_comma + 1] == b'S')));
                    if !next_is_immediate_cite
                        && after_comma < len
                        && !is_attribution_lead_in_only(&draft_text[start..p])
                    {
                        push_trimmed(&draft_text[start..p], &mut out);
                        start = after_comma;
                        i = after_comma;
                        continue;
                    }
                }
            }
            continue;
        }

        if b == b'\n' {
            push_trimmed(&draft_text[start..i], &mut out);
            i += 1;
            start = i;
            bracket_depth = 0;
            continue;
        }

        if bracket_depth == 0 {
            if b >= 0x80 {
                // Fast UTF-8 byte match for Japanese sentence terminators:
                // `'。'` = E3 80 82, `'！'` = EF BC 81, `'？'` = EF BC 9F
                let is_ja_term = i + 3 <= len
                    && ((b == 0xE3 && bytes[i + 1] == 0x80 && bytes[i + 2] == 0x82)
                        || (b == 0xEF
                            && bytes[i + 1] == 0xBC
                            && (bytes[i + 2] == 0x81 || bytes[i + 2] == 0x9F)));
                if is_ja_term {
                    let end = absorb_post_terminator_citations(draft_text, i + 3);
                    push_trimmed(&draft_text[start..end], &mut out);
                    i = end;
                    start = end;
                    continue;
                }
                let w = utf8_char_width(b).min(len - i);
                i += w;
                continue;
            }

            if matches!(b, b';' | b'!' | b'?' | b'.') {
                let is_non_boundary_dot = b == b'.' && {
                    let prev_digit = i > 0 && bytes[i - 1].is_ascii_digit();
                    let next_digit = i + 1 < len && bytes[i + 1].is_ascii_digit();
                    let next_ident_ext = i + 1 < len
                        && bytes[i + 1].is_ascii_alphabetic()
                        && (i == start || bytes[i - 1] == b' ');
                    (prev_digit && next_digit) || next_ident_ext
                };
                if !is_non_boundary_dot {
                    let end = absorb_post_terminator_citations(draft_text, i + 1);
                    push_trimmed(&draft_text[start..end], &mut out);
                    i = end;
                    start = end;
                    continue;
                }
            }
            i += 1;
            continue;
        }

        i += utf8_char_width(b).min(len - i);
    }

    if start < len {
        push_trimmed(&draft_text[start..len], &mut out);
    }
    out
}

/// Absorb immediate post-period PURE citation brackets like `"Sentence. [#s0]"` into the preceding
/// sentence, without absorbing subsequent parenthetical claims like `"(999ms [#s0])"`.
#[inline]
fn absorb_post_terminator_citations(text: &str, mut pos: usize) -> usize {
    let bytes = text.as_bytes();
    let len = bytes.len();
    loop {
        let mut p = pos;
        while p < len && bytes[p] == b' ' {
            p += 1;
        }
        if p < len && matches!(bytes[p], b'[' | b'(') {
            let close_ch = if bytes[p] == b'[' { b']' } else { b')' };
            if let Some(close_idx) = find_flat_close_bracket(bytes, p + 1, close_ch) {
                if is_pure_citation_group(&text[p + 1..close_idx]) {
                    pos = close_idx + 1;
                    if pos < len && bytes[pos] == b'.' {
                        pos += 1;
                    }
                    continue;
                }
            }
        }
        break;
    }
    pos
}

/// Single-pass zero-allocation ASCII technical identifier morphology check.
#[inline]
fn is_tech_ident_ascii(tok: &[u8]) -> bool {
    let len = tok.len();
    if len < 2 || (tok[0] == b'#' && (tok[1] == b's' || tok[1] == b'S')) {
        return false;
    }
    let mut has_alpha = false;
    let mut has_digit = false;
    let mut has_lower = false;
    let mut has_underscore = false;
    let mut has_double_colon = false;
    let mut upper_count = 0usize;
    let mut has_internal_upper = false;
    let mut all_upper_or_dash = true;

    let mut idx = 0usize;
    while idx < len {
        let b = tok[idx];
        if b.is_ascii_lowercase() {
            has_alpha = true;
            has_lower = true;
            all_upper_or_dash = false;
        } else if b.is_ascii_uppercase() {
            has_alpha = true;
            upper_count += 1;
            if idx > 0 {
                has_internal_upper = true;
            }
        } else if b.is_ascii_digit() {
            has_digit = true;
            all_upper_or_dash = false;
        } else if b == b'_' {
            has_underscore = true;
            all_upper_or_dash = false;
        } else if b == b':' && idx + 1 < len && tok[idx + 1] == b':' {
            has_double_colon = true;
            all_upper_or_dash = false;
        } else if b != b'-' {
            all_upper_or_dash = false;
        }
        idx += 1;
    }

    if has_underscore || has_double_colon {
        return has_alpha;
    }
    if has_lower && has_internal_upper {
        return true;
    }
    if !has_lower && upper_count >= 2 && all_upper_or_dash {
        return true;
    }
    if has_digit && tok[0].is_ascii_alphabetic() {
        return true;
    }
    false
}

/// Single-pass byte-level technical identifier extractor equivalent to [`extract_technical_identifiers`].
fn fast_extract_identifiers(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;

    while i < len {
        let b0 = bytes[i];
        if b0 >= 0x80 {
            i += utf8_char_width(b0).min(len - i);
            continue;
        }
        if b0 == b'#' && i + 1 < len && (bytes[i + 1] == b's' || bytes[i + 1] == b'S') {
            i += 2;
            while i < len
                && (bytes[i].is_ascii_alphanumeric()
                    || matches!(bytes[i], b'_' | b'<' | b'>' | b'!' | b'?'))
            {
                i += 1;
            }
            continue;
        }

        if b0.is_ascii_alphabetic() {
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
                    let prefix = &bytes[start..i];
                    let allow_punct = if b == b':' {
                        prefix.eq_ignore_ascii_case(b"arxiv")
                            || prefix.iter().all(|c| c.is_ascii_uppercase())
                    } else if b == b'.' {
                        bytes[i + 1].is_ascii_digit()
                    } else {
                        bytes[i + 1].is_ascii_digit()
                            || prefix.iter().any(|c| c.is_ascii_digit())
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

            let mut end = i;
            while end > start && matches!(bytes[end - 1], b'.' | b':' | b'-') {
                end -= 1;
            }
            let cand_bytes = &bytes[start..end];
            if is_tech_ident_ascii(cand_bytes) {
                let cand_str = &text[start..end];
                if !out.iter().any(|x| x == cand_str) {
                    out.push(cand_str.to_string());
                }
            }
            continue;
        }

        i += 1;
    }
    out
}

#[inline]
fn fast_detect_negation(text: &str) -> bool {
    if !text.is_ascii() {
        for ja_neg in [
            "ない",
            "ません",
            "不可",
            "禁止",
            "不能",
            "非対応",
            "無効",
            "できず",
            "できない",
            "ありません",
        ] {
            if text.contains(ja_neg) {
                return true;
            }
        }
    }
    let bytes = text.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    while i < len {
        let b = bytes[i];
        if b < 0x80 && (b.is_ascii_alphanumeric() || b == b'\'') {
            let mut ws = i;
            i += 1;
            while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'\'') {
                i += 1;
            }
            let mut we = i;
            while ws < we && bytes[ws] == b'\'' {
                ws += 1;
            }
            while we > ws && bytes[we - 1] == b'\'' {
                we -= 1;
            }
            let w = &bytes[ws..we];
            let matched = match w.len() {
                2 => w.eq_ignore_ascii_case(b"no"),
                3 => w.eq_ignore_ascii_case(b"not") || w.eq_ignore_ascii_case(b"nor"),
                4 => w.eq_ignore_ascii_case(b"none"),
                5 => {
                    w.eq_ignore_ascii_case(b"never")
                        || w.eq_ignore_ascii_case(b"can't")
                        || w.eq_ignore_ascii_case(b"won't")
                        || w.eq_ignore_ascii_case(b"don't")
                        || w.eq_ignore_ascii_case(b"isn't")
                }
                6 => {
                    w.eq_ignore_ascii_case(b"cannot")
                        || w.eq_ignore_ascii_case(b"aren't")
                        || w.eq_ignore_ascii_case(b"wasn't")
                }
                7 => {
                    w.eq_ignore_ascii_case(b"neither")
                        || w.eq_ignore_ascii_case(b"without")
                        || w.eq_ignore_ascii_case(b"doesn't")
                        || w.eq_ignore_ascii_case(b"weren't")
                        || w.eq_ignore_ascii_case(b"mustn't")
                }
                8 => w.eq_ignore_ascii_case(b"disabled"),
                9 => w.eq_ignore_ascii_case(b"forbidden") || w.eq_ignore_ascii_case(b"shouldn't"),
                10 => {
                    w.eq_ignore_ascii_case(b"prohibited") || w.eq_ignore_ascii_case(b"disallowed")
                }
                11 => w.eq_ignore_ascii_case(b"unsupported"),
                _ => false,
            };
            if matched {
                return true;
            }
        } else {
            i += utf8_char_width(b).min(len - i);
        }
    }
    false
}

fn is_english_stopword(w: &str) -> bool {
    matches!(
        w,
        "the"
            | "and"
            | "for"
            | "with"
            | "that"
            | "this"
            | "from"
            | "into"
            | "are"
            | "was"
            | "were"
            | "been"
            | "being"
            | "have"
            | "has"
            | "had"
            | "not"
            | "never"
            | "cannot"
            | "without"
    )
}

fn content_lexical_overlap(a: &str, b: &str) -> usize {
    let mut score = 0usize;
    let b_lower = b.to_ascii_lowercase();
    for raw in a.split(|c: char| !c.is_ascii_alphanumeric()) {
        if raw.len() >= 3 {
            let wl = raw.to_ascii_lowercase();
            if !is_english_stopword(&wl) && b_lower.contains(&wl) {
                score += 1;
            }
        }
    }

    let a_cjk: Vec<char> = a
        .chars()
        .filter(|c| !c.is_ascii() && !c.is_whitespace() && !matches!(c, '。' | '、' | '！' | '？'))
        .collect();
    if a_cjk.len() >= 2 {
        for win in a_cjk.windows(2) {
            let mut bg = String::with_capacity(8);
            bg.push(win[0]);
            bg.push(win[1]);
            if b.contains(&bg) {
                score += 1;
            }
        }
    }
    score
}

fn attach_citation_to_uncited_clause(trimmed_clause: &str, span_id: &str) -> String {
    for term in ["。", "！", "？", ".", "!", "?"] {
        if let Some(stem) = trimmed_clause.strip_suffix(term) {
            if term.is_ascii() {
                return format!("{} [{span_id}]{term}", stem.trim_end());
            } else {
                return format!("{} [{span_id}]{term}", stem);
            }
        }
    }
    format!("{trimmed_clause} [{span_id}]")
}

#[inline]
fn is_unitless_number_key(norm_num: &str) -> bool {
    !norm_num.is_empty()
        && norm_num
            .bytes()
            .all(|b| b.is_ascii_digit() || matches!(b, b'.' | b'-' | b'/' | b':'))
}

#[derive(Clone, Debug)]
struct PreIndexedSpan<'a> {
    entry: &'a EvidenceEntry,
    numbers: Vec<String>,
    raw_numbers: Vec<String>,
    identifiers: Vec<String>,
}

impl<'a> PreIndexedSpan<'a> {
    #[inline]
    fn has_number(&self, norm_num: &str) -> bool {
        if self.numbers.iter().any(|n| n == norm_num) {
            return true;
        }
        is_unitless_number_key(norm_num) && self.raw_numbers.iter().any(|n| n == norm_num)
    }

    #[inline]
    fn has_identifier(&self, ident: &str) -> bool {
        self.identifiers.iter().any(|x| x == ident)
    }
}

/// Text-mode sub-claim verifier & repair engine (`arXiv:2609.38222`), reusing
/// [`EvidenceFrame`] epistemic statuses and [`GroundedDecodingDfa`] literal/identifier tables.
#[derive(Clone, Debug)]
pub struct SubClaimRepair<'a> {
    frame: &'a EvidenceFrame,
    dfa: &'a GroundedDecodingDfa,
    mode: RepairMode,
    indexed_spans: Vec<PreIndexedSpan<'a>>,
    dense_by_num: Vec<Option<usize>>,
}

impl<'a> SubClaimRepair<'a> {
    /// Create a verifier sharing existing [`EvidenceFrame`] and [`GroundedDecodingDfa`] tables.
    pub fn new(frame: &'a EvidenceFrame, dfa: &'a GroundedDecodingDfa) -> Self {
        let mut indexed_spans = Vec::with_capacity(frame.entries.len());
        let max_num = frame
            .entries
            .iter()
            .map(|e| e.span_num as usize)
            .max()
            .unwrap_or(0);
        let dense_cap = if max_num < 1024 { max_num + 1 } else { 0 };
        let mut dense_by_num = vec![None; dense_cap];

        for entry in &frame.entries {
            let mut numbers = Vec::new();
            let mut raw_numbers = Vec::new();
            let mut identifiers = Vec::new();

            if dfa.contains_span_id(&entry.span_id) {
                for (raw_surf, norm_key) in extract_numeric_literals_with_keys(&entry.verbatim_text)
                {
                    if dfa.is_number_grounded_in_span(&entry.span_id, &norm_key)
                        && !numbers.contains(&norm_key)
                    {
                        numbers.push(norm_key.clone());
                    }
                    let is_neg = norm_key.starts_with('-')
                        || raw_surf.starts_with('-')
                        || raw_surf.starts_with("$-")
                        || raw_surf.starts_with("¥-")
                        || raw_surf.starts_with("￥-");
                    let digits_part: String = raw_surf
                        .chars()
                        .skip_while(|c| !c.is_ascii_digit())
                        .take_while(|c| {
                            c.is_ascii_digit() || matches!(c, ',' | '.' | '-' | '/' | ':')
                        })
                        .filter(|&c| c != ',')
                        .collect();
                    if !digits_part.is_empty() {
                        let bare = if is_neg {
                            format!("-{digits_part}")
                        } else {
                            digits_part
                        };
                        if dfa.is_number_grounded_in_span(&entry.span_id, &bare)
                            && !raw_numbers.contains(&bare)
                        {
                            raw_numbers.push(bare);
                        }
                    }
                }

                for ident in extract_technical_identifiers(&entry.verbatim_text) {
                    if dfa.is_identifier_grounded_in_span(&entry.span_id, &ident)
                        && !identifiers.contains(&ident)
                    {
                        identifiers.push(ident.clone());
                    }
                    if ident.contains("::") {
                        for part in ident.split("::") {
                            if is_technical_identifier(part)
                                && dfa.is_identifier_grounded_in_span(&entry.span_id, part)
                                && !identifiers.iter().any(|x| x == part)
                            {
                                identifiers.push(part.to_string());
                            }
                        }
                    }
                }
            }

            let slot_idx = indexed_spans.len();
            if (entry.span_num as usize) < dense_by_num.len() {
                dense_by_num[entry.span_num as usize] = Some(slot_idx);
            }
            indexed_spans.push(PreIndexedSpan {
                entry,
                numbers,
                raw_numbers,
                identifiers,
            });
        }

        Self {
            frame,
            dfa,
            mode: RepairMode::ReplaceWithBsrcOrPrune,
            indexed_spans,
            dense_by_num,
        }
    }

    pub fn with_mode(mut self, mode: RepairMode) -> Self {
        self.mode = mode;
        self
    }

    /// Convenience helper building [`GroundedDecodingDfa`] from `frame.to_dfa_spans()`.
    pub fn build_dfa_for_frame<T: Tokenizer>(
        tokenizer: &T,
        frame: &EvidenceFrame,
    ) -> GroundedDecodingDfa {
        GroundedDecodingDfa::build(tokenizer, &frame.to_dfa_spans())
    }

    #[inline]
    fn lookup_indexed_span(&self, sid: &str) -> Option<&PreIndexedSpan<'a>> {
        if let Some(num_str) = sid.strip_prefix("#s") {
            let bytes = num_str.as_bytes();
            if !bytes.is_empty() && bytes.len() <= 4 && bytes.iter().all(|b| b.is_ascii_digit()) {
                let mut n = 0usize;
                for &b in bytes {
                    n = n * 10 + (b - b'0') as usize;
                }
                if let Some(&Some(idx)) = self.dense_by_num.get(n) {
                    return Some(&self.indexed_spans[idx]);
                }
            }
        }
        let e = self.frame.entry_by_span_id(sid)?;
        self.indexed_spans
            .iter()
            .find(|sp| sp.entry.span_id == e.span_id)
    }

    #[inline]
    fn lookup_indexed_by_num(&self, num: u32) -> Option<&PreIndexedSpan<'a>> {
        if let Some(&Some(idx)) = self.dense_by_num.get(num as usize) {
            return Some(&self.indexed_spans[idx]);
        }
        self.indexed_spans.iter().find(|sp| sp.entry.span_num == num)
    }

    /// Verify and repair `draft_text` in `< 500µs`.
    pub fn verify_and_repair(&self, draft_text: &str) -> SubClaimRepairReport {
        let raw_clauses = split_into_subclaim_slices(draft_text);
        let mut clauses = Vec::with_capacity(raw_clauses.len());
        let mut emitted_segments: Vec<String> = Vec::with_capacity(raw_clauses.len());
        let mut preserved_count = 0usize;
        let mut replaced_count = 0usize;
        let mut prefixed_l0_count = 0usize;
        let mut pruned_count = 0usize;
        let mut total_violations = 0usize;

        for clause in raw_clauses {
            let audited = self.audit_single_clause(clause);
            total_violations += audited.violations.len();
            match audited.disposition {
                ClauseDisposition::Preserved => preserved_count += 1,
                ClauseDisposition::PrefixedL0 => prefixed_l0_count += 1,
                ClauseDisposition::ReplacedWithVerbatim => replaced_count += 1,
                ClauseDisposition::Pruned => pruned_count += 1,
            }
            if let Some(emitted) = &audited.emitted_text {
                if !emitted.is_empty() {
                    emitted_segments.push(emitted.clone());
                }
            }
            clauses.push(audited);
        }

        let repaired_text = join_repaired_clauses(&emitted_segments);
        SubClaimRepairReport {
            repaired_text,
            clauses,
            preserved_count,
            replaced_count,
            prefixed_l0_count,
            pruned_count,
            total_violations,
        }
    }

    fn audit_uncited_clause(
        &self,
        trimmed: &str,
        has_l0_prefix: bool,
        proposition: &str,
    ) -> AuditedSubClaim {
        let cited_span_ids = Vec::new();
        let mut violations: Vec<SubClaimViolation> = Vec::new();
        let claim_negated = fast_detect_negation(proposition);
        let nums = if proposition.bytes().any(|b| b.is_ascii_digit()) {
            extract_numeric_literals(proposition)
        } else {
            Vec::new()
        };
        let idents = if proposition.bytes().any(|b| b.is_ascii_alphabetic()) {
            fast_extract_identifiers(proposition)
        } else {
            Vec::new()
        };

        let verified_spans: Vec<&PreIndexedSpan<'a>> = self
            .indexed_spans
            .iter()
            .filter(|sp| {
                sp.entry.status == FrameStatus::Active && sp.entry.trust != TrustTier::L0Unverified
            })
            .collect();
        let l0_spans: Vec<&PreIndexedSpan<'a>> = self
            .indexed_spans
            .iter()
            .filter(|sp| {
                sp.entry.status == FrameStatus::L0Unverified
                    || (sp.entry.status == FrameStatus::Active
                        && sp.entry.trust == TrustTier::L0Unverified)
            })
            .collect();

        let mut l0_only_nums: Vec<String> = Vec::new();
        let mut l0_only_idents: Vec<String> = Vec::new();
        let mut verified_polarity_bad: Option<&'a EvidenceEntry> = None;

        for num in &nums {
            let mut first_v: Option<&'a EvidenceEntry> = None;
            let mut v_pol_ok = false;
            for &sp in &verified_spans {
                if sp.has_number(num) {
                    if first_v.is_none() {
                        first_v = Some(sp.entry);
                    }
                    if sp.entry.negated == claim_negated {
                        v_pol_ok = true;
                        break;
                    }
                }
            }
            if let Some(fv) = first_v {
                if !v_pol_ok {
                    let l0_ok = l0_spans
                        .iter()
                        .any(|sp| sp.has_number(num) && sp.entry.negated == claim_negated);
                    if l0_ok {
                        l0_only_nums.push(num.clone());
                    } else if verified_polarity_bad.is_none() {
                        verified_polarity_bad = Some(fv);
                    }
                }
            } else if l0_spans.iter().any(|sp| sp.has_number(num)) {
                l0_only_nums.push(num.clone());
            } else if self.dfa.is_number_grounded_globally(num) {
                // Fallback if DFA had spans outside `frame.entries`
            } else {
                violations.push(SubClaimViolation::UngroundedNumericOrUnit {
                    literal: num.clone(),
                });
            }
        }

        for ident in &idents {
            let mut first_v: Option<&'a EvidenceEntry> = None;
            let mut v_pol_ok = false;
            for &sp in &verified_spans {
                if sp.has_identifier(ident) {
                    if first_v.is_none() {
                        first_v = Some(sp.entry);
                    }
                    if sp.entry.negated == claim_negated {
                        v_pol_ok = true;
                        break;
                    }
                }
            }
            if let Some(fv) = first_v {
                if !v_pol_ok {
                    let l0_ok = l0_spans
                        .iter()
                        .any(|sp| sp.has_identifier(ident) && sp.entry.negated == claim_negated);
                    if l0_ok {
                        l0_only_idents.push(ident.clone());
                    } else if verified_polarity_bad.is_none() {
                        verified_polarity_bad = Some(fv);
                    }
                }
            } else if l0_spans.iter().any(|sp| sp.has_identifier(ident)) {
                l0_only_idents.push(ident.clone());
            } else if self.dfa.is_identifier_grounded_globally(ident) {
                // Fallback if DFA had spans outside `frame.entries`
            } else {
                violations.push(SubClaimViolation::UngroundedIdentifier {
                    identifier: ident.clone(),
                });
            }
        }

        if !violations.is_empty() {
            return AuditedSubClaim {
                original_text: trimmed.to_string(),
                cited_span_ids,
                violations,
                disposition: ClauseDisposition::Pruned,
                emitted_text: None,
            };
        }

        if let Some(bad_v) = verified_polarity_bad {
            violations.push(SubClaimViolation::NegationPolarityMismatch {
                span_id: bad_v.span_id.clone(),
                expected_negated: bad_v.negated,
                found_negated: claim_negated,
            });
            if self.mode == RepairMode::ReplaceWithBsrcOrPrune {
                let replacement = format!("{} [{}]", bad_v.verbatim_text.trim(), bad_v.span_id);
                return AuditedSubClaim {
                    original_text: trimmed.to_string(),
                    cited_span_ids,
                    violations,
                    disposition: ClauseDisposition::ReplacedWithVerbatim,
                    emitted_text: Some(replacement),
                };
            }
            return AuditedSubClaim {
                original_text: trimmed.to_string(),
                cited_span_ids,
                violations,
                disposition: ClauseDisposition::Pruned,
                emitted_text: None,
            };
        }

        let mut prose_l0_match: Option<&PreIndexedSpan<'a>> = None;
        if l0_only_nums.is_empty()
            && l0_only_idents.is_empty()
            && nums.is_empty()
            && idents.is_empty()
            && !l0_spans.is_empty()
        {
            let norm_prop = proposition
                .trim()
                .trim_end_matches(['.', '!', '?', '。', '！', '？'])
                .trim()
                .to_ascii_lowercase();
            if norm_prop.len() >= 10 {
                let matches_verified = verified_spans.iter().any(|sp| {
                    let nv = sp
                        .entry
                        .verbatim_text
                        .trim()
                        .trim_end_matches(['.', '!', '?', '。', '！', '？'])
                        .trim()
                        .to_ascii_lowercase();
                    nv == norm_prop
                        || content_lexical_overlap(proposition, &sp.entry.verbatim_text) >= 3
                });
                if !matches_verified {
                    prose_l0_match = l0_spans.iter().copied().find(|sp| {
                        let nl = sp
                            .entry
                            .verbatim_text
                            .trim()
                            .trim_end_matches(['.', '!', '?', '。', '！', '？'])
                            .trim()
                            .to_ascii_lowercase();
                        nl == norm_prop
                    });
                }
            }
        }

        let relies_on_l0 =
            !l0_only_nums.is_empty() || !l0_only_idents.is_empty() || prose_l0_match.is_some();

        if relies_on_l0 {
            let attributable_l0: Vec<&PreIndexedSpan<'a>> = if let Some(pm) = prose_l0_match {
                vec![pm]
            } else {
                l0_spans
                    .iter()
                    .copied()
                    .filter(|sp| {
                        l0_only_nums.iter().all(|n| sp.has_number(n))
                            && l0_only_idents.iter().all(|id| sp.has_identifier(id))
                    })
                    .collect()
            };

            if attributable_l0.is_empty() {
                violations.push(SubClaimViolation::MissingL0UnverifiedPrefix {
                    span_id: String::new(),
                });
                return AuditedSubClaim {
                    original_text: trimmed.to_string(),
                    cited_span_ids,
                    violations,
                    disposition: ClauseDisposition::Pruned,
                    emitted_text: None,
                };
            }

            let polarity_ok_l0: Vec<&PreIndexedSpan<'a>> = attributable_l0
                .iter()
                .copied()
                .filter(|sp| sp.entry.negated == claim_negated)
                .collect();

            if polarity_ok_l0.is_empty() {
                let target = attributable_l0[0].entry;
                if !has_l0_prefix {
                    violations.push(SubClaimViolation::MissingL0UnverifiedPrefix {
                        span_id: target.span_id.clone(),
                    });
                }
                violations.push(SubClaimViolation::NegationPolarityMismatch {
                    span_id: target.span_id.clone(),
                    expected_negated: target.negated,
                    found_negated: claim_negated,
                });
                if self.mode == RepairMode::ReplaceWithBsrcOrPrune && attributable_l0.len() == 1 {
                    let replacement = format!(
                        "{L0_UNVERIFIED_PREFIX} {} [{}]",
                        target.verbatim_text.trim(),
                        target.span_id
                    );
                    return AuditedSubClaim {
                        original_text: trimmed.to_string(),
                        cited_span_ids,
                        violations,
                        disposition: ClauseDisposition::ReplacedWithVerbatim,
                        emitted_text: Some(replacement),
                    };
                }
                return AuditedSubClaim {
                    original_text: trimmed.to_string(),
                    cited_span_ids,
                    violations,
                    disposition: ClauseDisposition::Pruned,
                    emitted_text: None,
                };
            }

            let best_l0 = polarity_ok_l0
                .iter()
                .max_by_key(|sp| content_lexical_overlap(proposition, &sp.entry.verbatim_text))
                .unwrap_or(&polarity_ok_l0[0])
                .entry;

            if has_l0_prefix {
                return AuditedSubClaim {
                    original_text: trimmed.to_string(),
                    cited_span_ids,
                    violations,
                    disposition: ClauseDisposition::Preserved,
                    emitted_text: Some(trimmed.to_string()),
                };
            }

            violations.push(SubClaimViolation::MissingL0UnverifiedPrefix {
                span_id: best_l0.span_id.clone(),
            });
            let with_cite = attach_citation_to_uncited_clause(trimmed, &best_l0.span_id);
            let prefixed = format!("{L0_UNVERIFIED_PREFIX} {with_cite}");
            return AuditedSubClaim {
                original_text: trimmed.to_string(),
                cited_span_ids,
                violations,
                disposition: ClauseDisposition::PrefixedL0,
                emitted_text: Some(prefixed),
            };
        }

        AuditedSubClaim {
            original_text: trimmed.to_string(),
            cited_span_ids,
            violations,
            disposition: ClauseDisposition::Preserved,
            emitted_text: Some(trimmed.to_string()),
        }
    }

    fn audit_single_clause(&self, clause: &str) -> AuditedSubClaim {
        let trimmed = clause.trim();
        let cited_span_ids = extract_citation_span_ids(trimmed);
        let stripped_bullet = trimmed.trim_start_matches(['-', '*', ' ']);
        let has_l0_prefix = stripped_bullet.starts_with(L0_UNVERIFIED_PREFIX);
        let proposition = strip_citations_and_l0_tag(trimmed);

        if cited_span_ids.is_empty() {
            return self.audit_uncited_clause(trimmed, has_l0_prefix, &proposition);
        }

        let mut violations: Vec<SubClaimViolation> = Vec::new();
        let mut valid_spans: Vec<&PreIndexedSpan<'a>> = Vec::with_capacity(cited_span_ids.len());
        let mut repair_target: Option<&'a EvidenceEntry> = None;

        let mut requires_l0_tag = false;
        let mut l0_trigger_span = String::new();

        for sid in &cited_span_ids {
            match self.lookup_indexed_span(sid) {
                Some(sp) => {
                    let entry = sp.entry;
                    match entry.status {
                        FrameStatus::Active => {
                            valid_spans.push(sp);
                            if repair_target.is_none() {
                                repair_target = Some(entry);
                            }
                        }
                        FrameStatus::L0Unverified => {
                            valid_spans.push(sp);
                            requires_l0_tag = true;
                            if l0_trigger_span.is_empty() {
                                l0_trigger_span.clone_from(&entry.span_id);
                            }
                            if repair_target.is_none() {
                                repair_target = Some(entry);
                            }
                        }
                        FrameStatus::PrevSupersededBy(winner_num) => {
                            let winner_id = format!("#s{winner_num}");
                            violations.push(SubClaimViolation::SupersededSpan {
                                cited_span_id: sid.clone(),
                                winner_span_id: winner_id,
                            });
                            if repair_target.is_none() {
                                if let Some(w_sp) = self.lookup_indexed_by_num(winner_num) {
                                    if matches!(
                                        w_sp.entry.status,
                                        FrameStatus::Active | FrameStatus::L0Unverified
                                    ) {
                                        repair_target = Some(w_sp.entry);
                                    }
                                }
                            }
                        }
                        FrameStatus::UnsatConflict(_) => {
                            violations.push(SubClaimViolation::InvalidOrConflictedSpan {
                                span_id: sid.clone(),
                            });
                        }
                    }
                }
                None => {
                    violations.push(SubClaimViolation::InvalidOrConflictedSpan {
                        span_id: sid.clone(),
                    });
                }
            }
        }

        // Check (4): Mandatory `[未検証外部情報]` prefix on L0Unverified-backed claims.
        if (requires_l0_tag
            || valid_spans
                .iter()
                .any(|sp| sp.entry.trust == TrustTier::L0Unverified))
            && !has_l0_prefix
        {
            violations.push(SubClaimViolation::MissingL0UnverifiedPrefix {
                span_id: l0_trigger_span,
            });
        }

        if !valid_spans.is_empty() {
            let claim_negated = fast_detect_negation(&proposition);
            let mut has_digit = false;
            let mut has_alpha = false;
            for &b in proposition.as_bytes() {
                if b.is_ascii_digit() {
                    has_digit = true;
                } else if b.is_ascii_alphabetic() {
                    has_alpha = true;
                }
                if has_digit && has_alpha {
                    break;
                }
            }

            let nums = if has_digit {
                extract_numeric_literals(&proposition)
            } else {
                Vec::new()
            };
            let idents = if has_alpha {
                fast_extract_identifiers(&proposition)
            } else {
                Vec::new()
            };
            let has_nums_or_idents = !nums.is_empty() || !idents.is_empty();
            let mut emitted_polarity_mismatch = false;

            // Check (1) + Coupled Polarity:
            for num in nums {
                let mut first_sup: Option<&'a EvidenceEntry> = None;
                let mut pol_ok = false;
                for &sp in &valid_spans {
                    if sp.has_number(&num)
                        || self.dfa.is_number_grounded_in_span(&sp.entry.span_id, &num)
                    {
                        if first_sup.is_none() {
                            first_sup = Some(sp.entry);
                        }
                        if sp.entry.negated == claim_negated {
                            pol_ok = true;
                            break;
                        }
                    }
                }
                match first_sup {
                    None => violations.push(SubClaimViolation::UngroundedNumericOrUnit {
                        literal: num,
                    }),
                    Some(bad) if !pol_ok && !emitted_polarity_mismatch => {
                        emitted_polarity_mismatch = true;
                        repair_target = Some(bad);
                        violations.push(SubClaimViolation::NegationPolarityMismatch {
                            span_id: bad.span_id.clone(),
                            expected_negated: bad.negated,
                            found_negated: claim_negated,
                        });
                    }
                    _ => {}
                }
            }

            // Check (2) + Coupled Polarity:
            for ident in idents {
                let mut first_sup: Option<&'a EvidenceEntry> = None;
                let mut pol_ok = false;
                for &sp in &valid_spans {
                    if sp.has_identifier(&ident)
                        || self
                            .dfa
                            .is_identifier_grounded_in_span(&sp.entry.span_id, &ident)
                    {
                        if first_sup.is_none() {
                            first_sup = Some(sp.entry);
                        }
                        if sp.entry.negated == claim_negated {
                            pol_ok = true;
                            break;
                        }
                    }
                }
                match first_sup {
                    None => violations.push(SubClaimViolation::UngroundedIdentifier {
                        identifier: ident,
                    }),
                    Some(bad) if !pol_ok && !emitted_polarity_mismatch => {
                        emitted_polarity_mismatch = true;
                        repair_target = Some(bad);
                        violations.push(SubClaimViolation::NegationPolarityMismatch {
                            span_id: bad.span_id.clone(),
                            expected_negated: bad.negated,
                            found_negated: claim_negated,
                        });
                    }
                    _ => {}
                }
            }

            // Check (3): Clause-level negation polarity check.
            if !emitted_polarity_mismatch {
                if !valid_spans.iter().any(|sp| sp.entry.negated == claim_negated) {
                    let primary = valid_spans[0].entry;
                    repair_target = Some(primary);
                    violations.push(SubClaimViolation::NegationPolarityMismatch {
                        span_id: primary.span_id.clone(),
                        expected_negated: primary.negated,
                        found_negated: claim_negated,
                    });
                } else if !has_nums_or_idents && valid_spans.len() >= 2 {
                    let overlaps: Vec<(&'a EvidenceEntry, usize)> = valid_spans
                        .iter()
                        .map(|&sp| {
                            (
                                sp.entry,
                                content_lexical_overlap(&proposition, &sp.entry.verbatim_text),
                            )
                        })
                        .collect();
                    let max_ov = overlaps.iter().map(|&(_, ov)| ov).max().unwrap_or(0);
                    if max_ov > 0 {
                        for &(e, ov) in &overlaps {
                            if ov == max_ov && e.negated != claim_negated {
                                repair_target = Some(e);
                                violations.push(SubClaimViolation::NegationPolarityMismatch {
                                    span_id: e.span_id.clone(),
                                    expected_negated: e.negated,
                                    found_negated: claim_negated,
                                });
                                break;
                            }
                        }
                    }
                }
            }
        }

        if violations.is_empty() {
            return AuditedSubClaim {
                original_text: trimmed.to_string(),
                cited_span_ids,
                violations,
                disposition: ClauseDisposition::Preserved,
                emitted_text: Some(trimmed.to_string()),
            };
        }

        let only_missing_l0 = violations
            .iter()
            .all(|v| matches!(v, SubClaimViolation::MissingL0UnverifiedPrefix { .. }));
        if only_missing_l0 {
            let prefixed = format!("{L0_UNVERIFIED_PREFIX} {trimmed}");
            return AuditedSubClaim {
                original_text: trimmed.to_string(),
                cited_span_ids,
                violations,
                disposition: ClauseDisposition::PrefixedL0,
                emitted_text: Some(prefixed),
            };
        }

        if self.mode == RepairMode::ReplaceWithBsrcOrPrune {
            if let Some(target) = repair_target {
                let bsrc = target.verbatim_text.trim();
                let replacement = if target.status == FrameStatus::L0Unverified
                    || target.trust == TrustTier::L0Unverified
                {
                    format!("{L0_UNVERIFIED_PREFIX} {bsrc} [{}]", target.span_id)
                } else {
                    format!("{bsrc} [{}]", target.span_id)
                };
                return AuditedSubClaim {
                    original_text: trimmed.to_string(),
                    cited_span_ids,
                    violations,
                    disposition: ClauseDisposition::ReplacedWithVerbatim,
                    emitted_text: Some(replacement),
                };
            }
        }

        AuditedSubClaim {
            original_text: trimmed.to_string(),
            cited_span_ids,
            violations,
            disposition: ClauseDisposition::Pruned,
            emitted_text: None,
        }
    }
}

fn join_repaired_clauses(segments: &[String]) -> String {
    if segments.is_empty() {
        return String::new();
    }
    let total_cap: usize = segments.iter().map(|s| s.len() + 2).sum();
    let mut out = String::with_capacity(total_cap);
    for seg in segments {
        if !out.is_empty() && !out.ends_with('。') {
            out.push(' ');
        }
        let s = seg.trim();
        out.push_str(s);
        if !s.ends_with(['.', '!', '?', '。', '！', '？', ']']) {
            out.push('.');
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serialize::evidence_frame::EvidenceCandidate;
    use crate::tokenizer::O200kTokenizer;

    #[test]
    fn catches_all_four_violation_classes_and_preserves_valid_clauses() {
        let tok = O200kTokenizer::new();
        let c0 = EvidenceCandidate::new(
            0,
            tok.encode_text("Max connections is 4096 on 2026-12-16."),
            "Max connections is 4096 on 2026-12-16.",
        );
        let c1 = EvidenceCandidate::new(
            1,
            tok.encode_text("External network access is not allowed in GroundedDecodingDfa."),
            "External network access is not allowed in GroundedDecodingDfa.",
        )
        .with_negated(true);
        let c2 = EvidenceCandidate::new(
            2,
            tok.encode_text("Community benchmark reports 2.1x speedup."),
            "Community benchmark reports 2.1x speedup.",
        )
        .with_trust(TrustTier::L0Unverified);

        let frame = EvidenceFrame::resolve(vec![c0, c1, c2]);
        let dfa = SubClaimRepair::build_dfa_for_frame(&tok, &frame);
        let verifier = SubClaimRepair::new(&frame, &dfa);

        let draft = "Max connections is 4096 on 2026-12-16 [#s0]. \
                     Max connections is 8192 [#s0]. \
                     QuantumEngine runs inside GroundedDecodingDfa [#s1]. \
                     External network access is allowed in GroundedDecodingDfa [#s1]. \
                     Community benchmark reports 2.1x speedup [#s2].";

        let report = verifier.verify_and_repair(draft);
        assert_eq!(report.preserved_count, 1);
        assert_eq!(report.prefixed_l0_count, 1);
        assert_eq!(report.replaced_count, 3);
        assert!(report.repaired_text.contains("[未検証外部情報] Community benchmark reports 2.1x speedup [#s2]."));
        assert!(!report.repaired_text.contains("8192"));
        assert!(!report.repaired_text.contains("QuantumEngine"));

        let second_pass = verifier.verify_and_repair(&report.repaired_text);
        assert!(
            second_pass.is_clean(),
            "repaired output failed idempotency check: {:?}",
            second_pass.clauses
        );
    }

    #[test]
    fn mixed_parenthetical_citations_do_not_hide_ungrounded_numbers_or_identifiers() {
        let tok = O200kTokenizer::new();
        let c0 = EvidenceCandidate::new(
            0,
            tok.encode_text("The timeout is 250ms."),
            "The timeout is 250ms.",
        );
        let frame = EvidenceFrame::resolve(vec![c0]);
        let dfa = SubClaimRepair::build_dfa_for_frame(&tok, &frame);
        let verifier = SubClaimRepair::new(&frame, &dfa);

        let bad_draft = "The timeout (999ms [#s0]) is configurable.";
        let rep = verifier.verify_and_repair(bad_draft);
        assert_eq!(rep.total_violations, 1);
        assert!(matches!(
            &rep.clauses[0].violations[0],
            SubClaimViolation::UngroundedNumericOrUnit { literal } if literal == "999ms"
        ));
        assert!(!rep.repaired_text.contains("999ms"));

        let good_draft = "The timeout (250ms [#s0]) is fixed.";
        let good_rep = verifier.verify_and_repair(good_draft);
        assert!(good_rep.is_clean());
    }

    #[test]
    fn signed_numeric_flip_and_multi_citation_polarity_masking_are_caught() {
        let tok = O200kTokenizer::new();
        let c0 = EvidenceCandidate::new(
            0,
            tok.encode_text("Outbound connections are not allowed on port 8443."),
            "Outbound connections are not allowed on port 8443.",
        )
        .with_negated(true);
        let c1 = EvidenceCandidate::new(
            1,
            tok.encode_text("Outbound connections are allowed on port 443."),
            "Outbound connections are allowed on port 443.",
        );
        let c2 = EvidenceCandidate::new(
            2,
            tok.encode_text("The minimum temperature is -20 degrees."),
            "The minimum temperature is -20 degrees.",
        );

        let frame = EvidenceFrame::resolve(vec![c0, c1, c2]);
        let dfa = SubClaimRepair::build_dfa_for_frame(&tok, &frame);
        let verifier = SubClaimRepair::new(&frame, &dfa);

        let sign_rep = verifier.verify_and_repair("The minimum temperature is 20 degrees [#s2].");
        assert!(!sign_rep.is_clean());
        assert!(sign_rep.clauses[0]
            .violations
            .iter()
            .any(|v| matches!(v, SubClaimViolation::UngroundedNumericOrUnit { literal } if literal == "20")));
        assert!(sign_rep.repaired_text.contains("-20 degrees"));

        let multi_rep =
            verifier.verify_and_repair("Outbound connections are allowed on port 8443 [#s0, #s1].");
        assert!(!multi_rep.is_clean());
        assert!(multi_rep.clauses[0].violations.iter().any(|v| matches!(
            v,
            SubClaimViolation::NegationPolarityMismatch { span_id, expected_negated: true, found_negated: false }
                if span_id == "#s0"
        )));
        assert!(multi_rep
            .repaired_text
            .contains("Outbound connections are not allowed on port 8443. [#s0]"));
    }

    #[test]
    fn uncited_claims_backed_only_by_l0_require_unverified_provenance_annotation() {
        let tok = O200kTokenizer::new();
        let c0 = EvidenceCandidate::new(
            0,
            tok.encode_text("The benchmark reports 2.1x speedup."),
            "The benchmark reports 2.1x speedup.",
        )
        .with_trust(TrustTier::L0Unverified);
        let c1 = EvidenceCandidate::new(
            1,
            tok.encode_text("Verified latency is 15µs."),
            "Verified latency is 15µs.",
        );

        let frame = EvidenceFrame::resolve(vec![c0, c1]);
        let dfa = SubClaimRepair::build_dfa_for_frame(&tok, &frame);
        let verifier = SubClaimRepair::new(&frame, &dfa);

        let rep = verifier.verify_and_repair(
            "Verified latency is 15µs. The benchmark reports 2.1x speedup.",
        );
        assert_eq!(rep.preserved_count, 1);
        assert_eq!(rep.prefixed_l0_count, 1);
        assert!(rep
            .repaired_text
            .contains("[未検証外部情報] The benchmark reports 2.1x speedup [#s0]."));

        let second = verifier.verify_and_repair(&rep.repaired_text);
        assert!(second.is_clean(), "expected idempotent clean pass, got {:?}", second.clauses);
    }
}
