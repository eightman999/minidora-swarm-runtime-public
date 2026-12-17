//! Scope-Coupled Discontiguous Verbatim Projection (Phase 5A, Sub-Issue #13).
//!
//! Projects long conditional or technical sentences (`> 120` tokens) into unmodified
//! `.bsrc` byte intervals `(H, G_1..G_k, C)`:
//! - `H`: Optional parent section/Markdown heading anchor slice (`SpanScopeRecord::heading_span`),
//!   budgeted strictly **after** mandatory guard clauses and queried core evidence
//! - `G_1..G_k`: All mandatory negation / conditional / temporal-bound guard slices across the
//!   sentence, **never** dropped when `SCOPE_NEGATED | SCOPE_CONDITIONAL | SCOPE_TEMPORAL_BOUND`
//!   is active (failing closed with `None` if `max_tokens` cannot accommodate every mandatory guard)
//! - `C`: Query-centered core evidence slice inside the fact span complementing `G_1..G_k`
//!
//! Adjacent or overlapping slices separated by `gap <= 12` bytes are merged into a single
//! contiguous `.bsrc` slice, while disjoint slices (`gap > 12` bytes) are joined by
//! [`DISCONTIGUOUS_JOINER`] (`" … "`). Zero LLM calls or generative rewrites occur: every
//! emitted segment is guaranteed to be a 100% verbatim substring of `.bsrc` within `max_tokens`.

use crate::atomize::span_scope::{
    scan_guard_triggers, split_statement_clauses, SpanScopeRecord, MANDATORY_GUARD_FLAGS,
};
use crate::bpack::BsrcStore;
use crate::fact::TokenId;
use crate::tokenizer::Tokenizer;

/// Maximum byte gap (`<= 12` bytes) between two `.bsrc` slices that triggers contiguous merging.
pub const MAX_CONTIGUOUS_MERGE_GAP_BYTES: usize = 12;

/// Single-ellipsis joiner separating disjoint verbatim `.bsrc` slices (`gap > 12` bytes).
pub const DISCONTIGUOUS_JOINER: &str = " … ";

/// Merge sorted/unsorted non-empty `.bsrc` byte intervals whenever `next.0 <= cur.1 + 12`,
/// returning strictly disjoint verbatim `.bsrc` intervals in ascending document order.
pub fn merge_adjacent_bsrc_intervals(
    full_bsrc: &str,
    raw_intervals: &[(usize, usize)],
) -> Vec<(usize, usize)> {
    let mut valid: Vec<(usize, usize)> = raw_intervals
        .iter()
        .copied()
        .filter(|&(s, e)| {
            s < e
                && e <= full_bsrc.len()
                && full_bsrc.is_char_boundary(s)
                && full_bsrc.is_char_boundary(e)
        })
        .collect();
    if valid.is_empty() {
        return Vec::new();
    }
    valid.sort_unstable_by_key(|&(s, e)| (s, e));

    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(valid.len());
    let mut cur = valid[0];
    for &(ns, ne) in &valid[1..] {
        if ns <= cur.1.saturating_add(MAX_CONTIGUOUS_MERGE_GAP_BYTES) {
            cur.1 = cur.1.max(ne);
        } else {
            merged.push(cur);
            cur = (ns, ne);
        }
    }
    merged.push(cur);
    merged
}

/// Render merged `.bsrc` intervals by joining disjoint slices with [`DISCONTIGUOUS_JOINER`].
pub fn render_bsrc_intervals(full_bsrc: &str, intervals: &[(usize, usize)]) -> String {
    let merged = merge_adjacent_bsrc_intervals(full_bsrc, intervals);
    if merged.is_empty() {
        return String::new();
    }
    if merged.len() == 1 {
        let (s, e) = merged[0];
        return full_bsrc[s..e].to_string();
    }
    let total_bytes: usize = merged.iter().map(|&(s, e)| e - s).sum::<usize>()
        + (merged.len() - 1) * DISCONTIGUOUS_JOINER.len();
    let mut out = String::with_capacity(total_bytes);
    for (idx, &(s, e)) in merged.iter().enumerate() {
        if idx > 0 {
            out.push_str(DISCONTIGUOUS_JOINER);
        }
        out.push_str(&full_bsrc[s..e]);
    }
    out
}

/// Keep identifiers, hyphenated codes (`R-804`, `2027-03-01`), decimals (`648.5`), and units (`L/min`) intact.
#[inline]
fn is_ascii_ident_continue(bytes: &[u8], idx: usize) -> bool {
    let b = bytes[idx];
    if b.is_ascii_alphanumeric() || b == b'_' {
        return true;
    }
    if matches!(b, b'-' | b'/' | b'.') {
        let prev_ok = idx > 0 && bytes[idx - 1].is_ascii_alphanumeric();
        let next_ok = idx + 1 < bytes.len() && bytes[idx + 1].is_ascii_alphanumeric();
        return prev_ok && next_ok;
    }
    false
}

#[inline]
fn snap_left_word_boundary(
    text: &str,
    min_bound: usize,
    max_bound: usize,
    mut pos: usize,
) -> usize {
    pos = pos.clamp(min_bound, max_bound);
    while pos < max_bound && !text.is_char_boundary(pos) {
        pos += 1;
    }
    let bytes = text.as_bytes();
    if pos > min_bound
        && pos < max_bound
        && is_ascii_ident_continue(bytes, pos)
        && is_ascii_ident_continue(bytes, pos - 1)
    {
        let mut right = pos;
        while right < max_bound && is_ascii_ident_continue(bytes, right) {
            right += 1;
        }
        while right < max_bound && bytes[right].is_ascii_whitespace() {
            right += 1;
        }
        if right < max_bound && text.is_char_boundary(right) {
            pos = right;
        } else {
            while pos > min_bound && is_ascii_ident_continue(bytes, pos - 1) {
                pos -= 1;
            }
        }
    }
    while pos < max_bound {
        let ch = text[pos..max_bound].chars().next().unwrap();
        if ch.is_whitespace() || matches!(ch, ',' | ';' | '、' | '，') {
            pos += ch.len_utf8();
        } else {
            break;
        }
    }
    pos
}

#[inline]
fn snap_right_word_boundary(
    text: &str,
    min_bound: usize,
    max_bound: usize,
    mut pos: usize,
) -> usize {
    pos = pos.clamp(min_bound, max_bound);
    while pos > min_bound && !text.is_char_boundary(pos) {
        pos -= 1;
    }
    let bytes = text.as_bytes();
    if pos > min_bound
        && pos < max_bound
        && is_ascii_ident_continue(bytes, pos - 1)
        && is_ascii_ident_continue(bytes, pos)
    {
        let mut left = pos;
        while left > min_bound && is_ascii_ident_continue(bytes, left - 1) {
            left -= 1;
        }
        if left > min_bound && text.is_char_boundary(left) {
            pos = left;
        } else {
            while pos < max_bound && is_ascii_ident_continue(bytes, pos) {
                pos += 1;
            }
        }
    }
    while pos > min_bound {
        let ch = text[min_bound..pos].chars().next_back().unwrap();
        if ch.is_whitespace() || matches!(ch, ',' | ';' | '、' | '，') {
            pos -= ch.len_utf8();
        } else {
            break;
        }
    }
    pos
}

#[derive(Clone, Copy, Debug)]
struct MandatoryTriggerSpan {
    /// Raw trigger keyword span `(ts, te)` (e.g. `"never"`, `"prior to"`, `"してはならない"`).
    raw: (usize, usize),
    /// Irreducible semantic trigger span `(core_s, core_e)` binding an ASCII prefix keyword to its
    /// immediate right-hand argument (`"never disable"`, `"prior to 2027-03-01"`, `"Unless emergency"`).
    bound_core: (usize, usize),
}

#[derive(Clone, Debug)]
struct MandatoryGuardClause {
    /// Absolute `.bsrc` byte bounds `(cs, ce)` of this punctuation-delimited clause.
    abs_clause: (usize, usize),
    /// Non-overlapping mandatory trigger intervals inside `abs_clause`.
    triggers: Vec<MandatoryTriggerSpan>,
}

/// Bind an ASCII prefix trigger (`"prior to"`, `"never"`, `"not"`, `"unless"`, `"until"`, etc.)
/// to its immediate right-hand argument token (`"prior to 2027-03-01"`, `"never disable"`) when
/// present inside `bound_end`, so tight budgets never emit dangling prepositions or bare `"not"`.
fn bind_trigger_immediate_arg(
    full_bsrc: &str,
    trig: (usize, usize),
    bound_end: usize,
) -> (usize, usize) {
    let (ts, te) = trig;
    if !full_bsrc[ts..te].is_ascii() || te >= bound_end {
        return (ts, te);
    }
    let rest = &full_bsrc[te..bound_end];
    let ws_len = rest.len() - rest.trim_start_matches(' ').len();
    if ws_len == 0 || te + ws_len >= bound_end {
        return (ts, te);
    }
    let arg_start = te + ws_len;
    let mut arg_end = arg_start;
    for (rel, ch) in full_bsrc[arg_start..bound_end].char_indices() {
        if ch.is_whitespace() || matches!(ch, ',' | ';' | '(' | ')') {
            break;
        }
        arg_end = arg_start + rel + ch.len_utf8();
        if arg_end - arg_start >= 24 {
            break;
        }
    }
    if arg_end > arg_start && full_bsrc.is_char_boundary(arg_end) {
        (ts, arg_end)
    } else {
        (ts, te)
    }
}

/// Identify all clauses in `span` that carry mandatory guard triggers (`NEGATED | CONDITIONAL | TEMPORAL_BOUND`).
fn collect_mandatory_guard_clauses(
    full_bsrc: &str,
    span: (usize, usize),
    scope: &SpanScopeRecord,
) -> Vec<MandatoryGuardClause> {
    let required_flags = scope.scope_flags & MANDATORY_GUARD_FLAGS;
    if required_flags == 0 {
        return Vec::new();
    }
    let stmt = &full_bsrc[span.0..span.1];
    let (_, raw_hits) = scan_guard_triggers(stmt);

    let mut mand_hits: Vec<(usize, usize, u16)> = raw_hits
        .into_iter()
        .filter_map(|(s, e, b)| {
            let mb = b & MANDATORY_GUARD_FLAGS;
            (mb != 0 && s < e).then_some((s, e, mb))
        })
        .collect();
    mand_hits.sort_unstable_by_key(|&(s, e, _)| (s, std::cmp::Reverse(e)));

    let mut merged_trigs: Vec<(usize, usize, u16)> = Vec::with_capacity(mand_hits.len());
    for (s, e, b) in mand_hits {
        if let Some(last) = merged_trigs.last_mut() {
            if s < last.1 {
                last.1 = last.1.max(e);
                last.2 |= b;
                continue;
            }
        }
        merged_trigs.push((s, e, b));
    }

    if merged_trigs.is_empty() {
        if let Some((gs, ge)) = scope.guard_span(span) {
            if gs < ge && ge <= span.1 {
                return vec![MandatoryGuardClause {
                    abs_clause: (gs, ge),
                    triggers: vec![MandatoryTriggerSpan {
                        raw: (gs, ge),
                        bound_core: (gs, ge),
                    }],
                }];
            }
        }
        return Vec::new();
    }

    let rel_clauses = split_statement_clauses(stmt);
    let mut out: Vec<MandatoryGuardClause> = Vec::new();
    for (cs, ce) in rel_clauses {
        let abs_ce = span.0 + ce;
        let in_clause: Vec<(usize, usize)> = merged_trigs
            .iter()
            .filter_map(|&(ts, te, _)| (ts >= cs && te <= ce).then_some((span.0 + ts, span.0 + te)))
            .collect();
        if !in_clause.is_empty() {
            let mut triggers = Vec::with_capacity(in_clause.len());
            for (idx, &raw_t) in in_clause.iter().enumerate() {
                let next_limit = in_clause.get(idx + 1).map_or(abs_ce, |&(ns, _)| ns);
                let bound_core = bind_trigger_immediate_arg(full_bsrc, raw_t, next_limit);
                triggers.push(MandatoryTriggerSpan {
                    raw: raw_t,
                    bound_core,
                });
            }
            out.push(MandatoryGuardClause {
                abs_clause: (span.0 + cs, abs_ce),
                triggers,
            });
        }
    }

    for &(ts, te, _) in &merged_trigs {
        let abs_t = (span.0 + ts, span.0 + te);
        let covered = out
            .iter()
            .any(|c| c.abs_clause.0 <= abs_t.0 && abs_t.1 <= c.abs_clause.1);
        if !covered {
            out.push(MandatoryGuardClause {
                abs_clause: abs_t,
                triggers: vec![MandatoryTriggerSpan {
                    raw: abs_t,
                    bound_core: abs_t,
                }],
            });
        }
    }
    out.sort_unstable_by_key(|c| c.abs_clause);
    out
}

/// Binary-search maximum word-aligned expansion of `[core_s, core_e]` within `[bound_s, bound_e]`
/// that encodes to `<= budget` tokens.
fn expand_window_within_budget<T: Tokenizer>(
    full_bsrc: &str,
    bounds: (usize, usize),
    core: (usize, usize),
    tokenizer: &T,
    budget: usize,
) -> Option<(usize, usize)> {
    let (bs, be) = bounds;
    let (cs, ce) = core;
    if cs >= ce || bs > cs || ce > be {
        return None;
    }
    if tokenizer.encode_text(&full_bsrc[bs..be]).len() <= budget {
        return Some((bs, be));
    }
    if tokenizer.encode_text(&full_bsrc[cs..ce]).len() > budget {
        return None;
    }
    let max_rad = (cs - bs).max(be - ce);
    let mut lo = 0usize;
    let mut hi = max_rad;
    let mut best = (cs, ce);
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        let cand_s = snap_left_word_boundary(full_bsrc, bs, cs, cs.saturating_sub(mid));
        let cand_e = snap_right_word_boundary(full_bsrc, ce, be, (ce + mid).min(be));
        if cand_s <= cs
            && ce <= cand_e
            && tokenizer.encode_text(&full_bsrc[cand_s..cand_e]).len() <= budget
        {
            best = (cand_s, cand_e);
            lo = mid + 1;
        } else {
            if mid == 0 {
                break;
            }
            hi = mid - 1;
        }
    }
    Some(best)
}

/// Fit one [`MandatoryGuardClause`] into `<= clause_budget` tokens while preserving **all**
/// mandatory trigger bound-cores inside the clause (splitting out middle filler if needed).
fn fit_mandatory_clause_within_budget<T: Tokenizer>(
    full_bsrc: &str,
    clause: &MandatoryGuardClause,
    tokenizer: &T,
    clause_budget: usize,
) -> Option<Vec<(usize, usize)>> {
    if clause_budget == 0 {
        return None;
    }
    let (cs, ce) = clause.abs_clause;
    if tokenizer.encode_text(&full_bsrc[cs..ce]).len() <= clause_budget {
        return Some(vec![(cs, ce)]);
    }

    let first_t = clause.triggers.first()?;
    let last_t = clause.triggers.last()?;
    if let Some(single) = expand_window_within_budget(
        full_bsrc,
        (cs, ce),
        (first_t.bound_core.0, last_t.bound_core.1),
        tokenizer,
        clause_budget,
    ) {
        return Some(vec![single]);
    }

    // If `clause` contains multiple dispersed triggers separated by long filler (e.g., an
    // unpunctuated mega-clause > 96B, or `Unless ... [long noun phrase] ... prior to 2027-03-01`),
    // fit a compact verbatim sub-window around each trigger's `bound_core`!
    if clause.triggers.len() > 1 {
        let k = clause.triggers.len();
        let joiner_reserve = k.saturating_sub(1);
        let per_trig_budget = clause_budget.saturating_sub(joiner_reserve) / k;
        if per_trig_budget > 0 {
            let mut sub_windows = Vec::with_capacity(k);
            let mut all_ok = true;
            for (idx, trig) in clause.triggers.iter().enumerate() {
                let b_lo = if idx == 0 {
                    cs
                } else {
                    clause.triggers[idx - 1].bound_core.1
                };
                let b_hi = if idx + 1 < k {
                    clause.triggers[idx + 1].bound_core.0
                } else {
                    ce
                };
                if let Some(win) = expand_window_within_budget(
                    full_bsrc,
                    (b_lo, b_hi),
                    trig.bound_core,
                    tokenizer,
                    per_trig_budget,
                ) {
                    sub_windows.push(win);
                } else {
                    all_ok = false;
                    break;
                }
            }
            if all_ok {
                let merged = merge_adjacent_bsrc_intervals(full_bsrc, &sub_windows);
                let rendered = render_bsrc_intervals(full_bsrc, &merged);
                if !rendered.is_empty() && tokenizer.encode_text(&rendered).len() <= clause_budget {
                    return Some(merged);
                }
            }
        }

        // Minimal bound_core fallback across triggers in this clause.
        let minimal: Vec<(usize, usize)> = clause.triggers.iter().map(|t| t.bound_core).collect();
        let rendered_min = render_bsrc_intervals(full_bsrc, &minimal);
        if !rendered_min.is_empty() && tokenizer.encode_text(&rendered_min).len() <= clause_budget {
            return Some(merge_adjacent_bsrc_intervals(full_bsrc, &minimal));
        }
    }

    None
}

/// Fit ALL [`MandatoryGuardClause`]s jointly within `total_guard_budget` tokens using water-filling.
fn fit_all_mandatory_clauses<T: Tokenizer>(
    full_bsrc: &str,
    clauses: &[MandatoryGuardClause],
    tokenizer: &T,
    total_guard_budget: usize,
) -> Option<Vec<(usize, usize)>> {
    if clauses.is_empty() {
        return Some(Vec::new());
    }
    if total_guard_budget == 0 {
        return None;
    }
    let k = clauses.len();

    // Try with exact joiner-aware water-filling; if BPE boundary merges add 1 extra joiner token,
    // step down effective pool by 1..=2 tokens so `rendered <= total_guard_budget` always holds.
    for pad_adjust in 0..=2usize {
        let eff_budget = total_guard_budget.saturating_sub(pad_adjust);
        if eff_budget == 0 {
            break;
        }
        let mut all_slices: Vec<(usize, usize)> = Vec::with_capacity(k * 2);
        let mut ok = true;
        for (idx, clause) in clauses.iter().enumerate() {
            let used_so_far = if all_slices.is_empty() {
                0
            } else {
                tokenizer
                    .encode_text(&render_bsrc_intervals(full_bsrc, &all_slices))
                    .len()
                    + 1
            };
            let clauses_left = k - idx;
            let rem = eff_budget.saturating_sub(used_so_far);
            if rem == 0 {
                ok = false;
                break;
            }
            let future_reserve = clauses_left.saturating_sub(1) * 2;
            let share = (rem.saturating_sub(future_reserve) / clauses_left).max(1);
            let max_borrow = rem.saturating_sub(clauses_left.saturating_sub(1));
            let fitted = fit_mandatory_clause_within_budget(full_bsrc, clause, tokenizer, share)
                .or_else(|| {
                    (max_borrow > share).then(|| {
                        fit_mandatory_clause_within_budget(full_bsrc, clause, tokenizer, max_borrow)
                    })?
                });
            match fitted {
                Some(f) => all_slices.extend(f),
                None => {
                    ok = false;
                    break;
                }
            }
        }
        if ok {
            let merged = merge_adjacent_bsrc_intervals(full_bsrc, &all_slices);
            let rendered = render_bsrc_intervals(full_bsrc, &merged);
            if !rendered.is_empty()
                && tokenizer.encode_text(&rendered).len() <= total_guard_budget
            {
                return Some(merged);
            }
        }
    }
    None
}

/// Trim a heading slice `(hs, he)` from the right on word/UTF-8 boundaries to fit `max_h_tokens`.
fn fit_heading_within_cap<T: Tokenizer>(
    full_bsrc: &str,
    h_span: (usize, usize),
    tokenizer: &T,
    max_h_tokens: usize,
) -> Option<(usize, usize)> {
    if max_h_tokens == 0 {
        return None;
    }
    let (hs, he) = h_span;
    if tokenizer.encode_text(&full_bsrc[hs..he]).len() <= max_h_tokens {
        return Some((hs, he));
    }
    let mut lo = 1usize;
    let mut hi = he - hs;
    let mut best: Option<(usize, usize)> = None;
    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        let cand_e = snap_right_word_boundary(full_bsrc, hs, he, hs + mid);
        if cand_e > hs && tokenizer.encode_text(&full_bsrc[hs..cand_e]).len() <= max_h_tokens {
            best = Some((hs, cand_e));
            lo = mid + 1;
        } else {
            if mid == 0 {
                break;
            }
            hi = mid - 1;
        }
    }
    best
}

#[inline]
fn interval_contained_in_any(inner: (usize, usize), guards: &[(usize, usize)]) -> bool {
    guards
        .iter()
        .any(|&(gs, ge)| gs <= inner.0 && inner.1 <= ge)
}

#[inline]
fn non_guard_envelope_multi(
    span: (usize, usize),
    guards: &[(usize, usize)],
    cs: usize,
    ce: usize,
) -> (usize, usize) {
    let mut lo = span.0;
    let mut hi = span.1;
    for &(gs, ge) in guards {
        if ge <= cs && ge > lo {
            lo = ge;
        }
        if gs >= ce && gs < hi {
            hi = gs;
        }
    }
    if lo < hi {
        (lo, hi)
    } else {
        span
    }
}

#[inline]
fn expand_to_full_word_left(text: &str, min_bound: usize, mut pos: usize) -> usize {
    let bytes = text.as_bytes();
    while pos > min_bound && is_ascii_ident_continue(bytes, pos - 1) {
        pos -= 1;
    }
    while pos < text.len() && !text.is_char_boundary(pos) {
        pos += 1;
    }
    pos.max(min_bound)
}

#[inline]
fn expand_to_full_word_right(text: &str, max_bound: usize, mut pos: usize) -> usize {
    pos = pos.min(max_bound);
    while pos < max_bound && !text.is_char_boundary(pos) {
        pos += 1;
    }
    let bytes = text.as_bytes();
    while pos < max_bound && is_ascii_ident_continue(bytes, pos) {
        pos += 1;
    }
    pos.min(max_bound)
}

/// Locate `(cluster_seed, peak_hit)` inside `span` outside `guard_slices`, where `peak_hit` is the
/// highest-specificity individual query match (`"648.5 C"`, `"4.18 ms"`, `"70.2MPa"`) inside `cluster_seed`.
fn select_query_core_seed<T: Tokenizer>(
    full_bsrc: &str,
    span: (usize, usize),
    guard_slices: &[(usize, usize)],
    query_tokens: &[TokenId],
    tokenizer: &T,
) -> Option<((usize, usize), (usize, usize))> {
    let (s_start, s_end) = span;
    let stmt = &full_bsrc[s_start..s_end];
    let delim = tokenizer.delimiter();

    let clean_q: Vec<TokenId> = query_tokens
        .iter()
        .copied()
        .filter(|&qt| qt != delim)
        .collect();

    let mut hits: Vec<(usize, usize, usize, f64)> = Vec::new();
    let mut phrase_id = 0usize;

    let max_ngram = 5.min(clean_q.len());
    for n in 1..=max_ngram {
        for win in clean_q.windows(n) {
            let decoded = tokenizer.decode(win);
            if decoded.contains('\u{FFFD}')
                || decoded.starts_with("<tok:")
                || decoded.contains("<delimiter>")
            {
                continue;
            }
            for sub in decoded.split_whitespace() {
                let trimmed = sub.trim_matches(|c: char| matches!(c, ',' | ';' | ':' | '(' | ')'));
                if trimmed.is_empty() {
                    continue;
                }
                let char_cnt = trimmed.chars().count();
                if char_cnt == 1
                    && trimmed.is_ascii()
                    && !trimmed.chars().all(|c| c.is_ascii_digit())
                {
                    continue;
                }
                let has_digit = trimmed.chars().any(|c| c.is_ascii_digit());
                let digit_mult = if has_digit { 3.2 } else { 1.0 };
                let weight = (char_cnt as f64).powf(1.35) * digit_mult;
                let pid = phrase_id;
                phrase_id += 1;

                for (rel_pos, _) in stmt.match_indices(trimmed) {
                    let abs_s = s_start + rel_pos;
                    let abs_e = abs_s + trimmed.len();
                    if !interval_contained_in_any((abs_s, abs_e), guard_slices) {
                        hits.push((abs_s, abs_e, pid, weight));
                    }
                }
            }
            let whole = decoded.trim();
            if whole.contains(' ') && whole.len() >= 3 {
                let has_digit = whole.chars().any(|c| c.is_ascii_digit());
                let digit_mult = if has_digit { 4.5 } else { 1.2 };
                let weight = (whole.chars().count() as f64).powf(1.4) * digit_mult;
                let pid = phrase_id;
                phrase_id += 1;
                for (rel_pos, _) in stmt.match_indices(whole) {
                    let abs_s = s_start + rel_pos;
                    let abs_e = abs_s + whole.len();
                    if !interval_contained_in_any((abs_s, abs_e), guard_slices) {
                        hits.push((abs_s, abs_e, pid, weight));
                    }
                }
            }
        }
    }

    let mut word_start: Option<usize> = None;
    for (rel_idx, ch) in stmt.char_indices() {
        if ch.is_whitespace() || matches!(ch, ',' | ';' | ':' | '(' | ')' | '.' | '。' | '、') {
            if let Some(ws) = word_start.take() {
                if ws < rel_idx {
                    let abs_s = s_start + ws;
                    let abs_e = s_start + rel_idx;
                    if !interval_contained_in_any((abs_s, abs_e), guard_slices) {
                        let w_toks = tokenizer.encode_text(&stmt[ws..rel_idx]);
                        for &qt in &clean_q {
                            if w_toks.contains(&qt) {
                                let pid = phrase_id;
                                phrase_id += 1;
                                let w = ((rel_idx - ws) as f64).sqrt().max(1.5);
                                hits.push((abs_s, abs_e, pid, w));
                            }
                        }
                    }
                }
            }
        } else if word_start.is_none() {
            word_start = Some(rel_idx);
        }
    }
    if let Some(ws) = word_start.take() {
        let abs_s = s_start + ws;
        let abs_e = s_end;
        if !interval_contained_in_any((abs_s, abs_e), guard_slices) {
            let w_toks = tokenizer.encode_text(&stmt[ws..]);
            for &qt in &clean_q {
                if w_toks.contains(&qt) {
                    let pid = phrase_id;
                    phrase_id += 1;
                    let w = ((stmt.len() - ws) as f64).sqrt().max(1.5);
                    hits.push((abs_s, abs_e, pid, w));
                }
            }
        }
    }

    if !hits.is_empty() {
        hits.sort_unstable_by_key(|&(s, e, p, _)| (s, e, p));
        // `(cluster_score, cs, ce, peak_s, peak_e)`
        let mut best_cluster: Option<(f64, usize, usize, usize, usize)> = None;
        for i in 0..hits.len() {
            let win_s = hits[i].0;
            let win_limit = (win_s + 56).min(s_end);
            let mut score = 0.0f64;
            let mut cluster_e = hits[i].1;
            let mut last_covered_end = 0usize;
            let peak_score_fn = |a: usize, b: usize, w: f64| -> f64 {
                if full_bsrc[a..b].bytes().any(|ch| ch.is_ascii_digit()) {
                    w * 10.0
                } else {
                    w
                }
            };
            let mut peak_w = peak_score_fn(hits[i].0, hits[i].1, hits[i].3);
            let mut peak_span = (hits[i].0, hits[i].1);

            for &(hs, he, _pid, w) in &hits[i..] {
                if hs > win_limit {
                    break;
                }
                if guard_slices.iter().any(|&(gs, ge)| win_s < gs && he > ge) {
                    continue;
                }
                if he <= win_limit + 16 {
                    if he > last_covered_end {
                        score += w;
                        last_covered_end = he;
                    } else {
                        score += w * 0.1;
                    }
                    cluster_e = cluster_e.max(he);
                    let pw = peak_score_fn(hs, he, w);
                    if pw > peak_w {
                        peak_w = pw;
                        peak_span = (hs, he);
                    }
                }
            }
            if best_cluster.is_none_or(|b| score > b.0) {
                best_cluster = Some((score, win_s, cluster_e, peak_span.0, peak_span.1));
            }
        }
        if let Some((_, cs, ce, ps, pe)) = best_cluster {
            let (bound_lo, bound_hi) = non_guard_envelope_multi(span, guard_slices, cs, ce);
            let ws = expand_to_full_word_left(full_bsrc, bound_lo, cs);
            let we = expand_to_full_word_right(full_bsrc, bound_hi, ce);
            let pws = expand_to_full_word_left(full_bsrc, ws, ps);
            let pwe = expand_to_full_word_right(full_bsrc, we, pe);
            if ws < we {
                let peak = if pws < pwe { (pws, pwe) } else { (ws, we) };
                return Some(((ws, we), peak));
            }
        }
    }

    let mut gaps: Vec<(usize, usize)> = Vec::new();
    let mut cur = s_start;
    for &(gs, ge) in guard_slices {
        if gs > cur {
            gaps.push((cur, gs));
        }
        cur = cur.max(ge);
    }
    if cur < s_end {
        gaps.push((cur, s_end));
    }
    let &(region_s, region_e) = gaps.iter().max_by_key(|&&(a, b)| b.saturating_sub(a))?;
    let clean_s = snap_left_word_boundary(full_bsrc, region_s, region_e, region_s);
    if clean_s >= region_e {
        return None;
    }
    let seed_end_target = (clean_s + 24).min(region_e);
    let mut clean_e = expand_to_full_word_right(full_bsrc, region_e, seed_end_target);
    if clean_e <= clean_s {
        let ch = full_bsrc[clean_s..region_e].chars().next()?;
        clean_e = clean_s + ch.len_utf8();
    }
    Some(((clean_s, clean_e), (clean_s, clean_e)))
}

/// Binary-search maximum symmetric byte expansion of `core_seed` within `core_bounds` such that
/// the rendered `(opt_h, guard_slices, core)` projection encodes to `<= max_tokens` tokens.
fn expand_core_to_budget<T: Tokenizer>(
    full_bsrc: &str,
    opt_h: Option<(usize, usize)>,
    guard_slices: &[(usize, usize)],
    core_seed: (usize, usize),
    core_bounds: (usize, usize),
    tokenizer: &T,
    max_tokens: usize,
) -> Option<String> {
    let assemble = |c_span: (usize, usize)| -> String {
        let mut parts = Vec::with_capacity(guard_slices.len() + 2);
        if let Some(h) = opt_h {
            parts.push(h);
        }
        parts.extend_from_slice(guard_slices);
        parts.push(c_span);
        render_bsrc_intervals(full_bsrc, &parts)
    };

    let seed_rendered = assemble(core_seed);
    if seed_rendered.is_empty() || tokenizer.encode_text(&seed_rendered).len() > max_tokens {
        return None;
    }

    let (b_lo, b_hi) = core_bounds;
    let max_rad = core_seed
        .0
        .saturating_sub(b_lo)
        .max(b_hi.saturating_sub(core_seed.1));
    let mut lo = 0usize;
    let mut hi = max_rad;
    let mut best = seed_rendered;

    while lo <= hi {
        let mid = lo + (hi - lo) / 2;
        let cand_s = snap_left_word_boundary(
            full_bsrc,
            b_lo,
            core_seed.0,
            core_seed.0.saturating_sub(mid),
        );
        let cand_e = snap_right_word_boundary(
            full_bsrc,
            core_seed.1,
            b_hi,
            (core_seed.1 + mid).min(b_hi),
        );
        let cand_str = assemble((cand_s, cand_e));
        let tok_len = tokenizer.encode_text(&cand_str).len();
        if tok_len <= max_tokens {
            best = cand_str;
            lo = mid + 1;
        } else {
            if mid == 0 {
                break;
            }
            hi = mid - 1;
        }
    }
    Some(best)
}

/// Verify that `projected` preserves all active `required_flags` and every mandatory guard clause's
/// bound trigger cores, failing closed (`false`) if any mandatory qualifier was lost.
fn mandatory_guards_satisfied(
    full_bsrc: &str,
    projected: &str,
    required_flags: u16,
    guard_clauses: &[MandatoryGuardClause],
) -> bool {
    if required_flags == 0 {
        return true;
    }
    if guard_clauses.is_empty() {
        return false;
    }
    for clause in guard_clauses {
        for trig in &clause.triggers {
            let core_text = &full_bsrc[trig.bound_core.0..trig.bound_core.1];
            if !projected.contains(core_text) {
                return false;
            }
        }
    }
    let (proj_flags, _) = scan_guard_triggers(projected);
    let scanned_all = (proj_flags & required_flags) == required_flags;
    let custom_single = guard_clauses.len() == 1
        && guard_clauses[0].triggers.len() == 1
        && guard_clauses[0].abs_clause == guard_clauses[0].triggers[0].raw;
    scanned_all || custom_single
}

/// Project a `.bsrc` fact span into a discontiguous verbatim `(H, G_1..G_k, C)` excerpt within `max_tokens`.
///
/// Guarantees:
/// 1. Every segment separated by `" … "` is a 100% unmodified UTF-8 substring of `bsrc.as_str()`.
/// 2. Adjacent slices (`gap <= 12` bytes) merge seamlessly into one contiguous `.bsrc` slice.
/// 3. **All** mandatory guard clauses (`SCOPE_NEGATED | SCOPE_CONDITIONAL | SCOPE_TEMPORAL_BOUND`)
///    across the entire sentence are budgeted ahead of headings and supplementary context (`0.0%`
///    guard drop rate), failing closed (`None`) if `max_tokens` cannot hold all mandatory guards.
/// 4. `tokenizer.encode_text(&result).len() <= max_tokens`.
pub fn project_discontiguous_verbatim<T: Tokenizer>(
    bsrc: &BsrcStore,
    span: (usize, usize),
    scope: &SpanScopeRecord,
    query_tokens: &[TokenId],
    tokenizer: &T,
    max_tokens: usize,
) -> Option<String> {
    if max_tokens == 0 {
        return None;
    }
    let stmt = bsrc.excerpt(span)?;
    let full_bsrc = bsrc.as_str();

    let raw_h = scope
        .heading_span(span.0)
        .filter(|&hs| bsrc.excerpt(hs).is_some());

    // Fast path: if `[H] + full span` or `full span` already fits in `max_tokens`, emit unmodified `stmt`.
    if let Some(hs) = raw_h {
        let full_with_h = render_bsrc_intervals(full_bsrc, &[hs, span]);
        if !full_with_h.is_empty() && tokenizer.encode_text(&full_with_h).len() <= max_tokens {
            return Some(full_with_h);
        }
    }
    let stmt_toks = tokenizer.encode_text(stmt).len();
    if stmt_toks <= max_tokens {
        if let Some(hs) = raw_h {
            let rem = max_tokens.saturating_sub(stmt_toks + 1);
            if let Some(fh) = fit_heading_within_cap(full_bsrc, hs, tokenizer, rem) {
                let with_fh = render_bsrc_intervals(full_bsrc, &[fh, span]);
                if !with_fh.is_empty() && tokenizer.encode_text(&with_fh).len() <= max_tokens {
                    return Some(with_fh);
                }
            }
        }
        return Some(stmt.to_string());
    }

    // 1. Resolve ALL Mandatory Guard Clauses `G_1..G_k` (budgeted strictly ahead of `H` and optional padding).
    let required_flags = scope.scope_flags & MANDATORY_GUARD_FLAGS;
    let mandatory = required_flags != 0;
    let guard_clauses = if mandatory {
        let clauses = collect_mandatory_guard_clauses(full_bsrc, span, scope);
        if clauses.is_empty() {
            return None;
        }
        clauses
    } else {
        Vec::new()
    };

    let guard_slices: Vec<(usize, usize)> = if mandatory {
        let k = guard_clauses.len();
        let target_g_cap = if max_tokens >= 25 {
            if k == 1 {
                ((max_tokens * 2) / 5).max(11)
            } else {
                let core_reserve = (max_tokens / 4).clamp(9, 13);
                max_tokens.saturating_sub(core_reserve).max(12)
            }
        } else {
            max_tokens
        };

        fit_all_mandatory_clauses(full_bsrc, &guard_clauses, tokenizer, target_g_cap)
            .or_else(|| fit_all_mandatory_clauses(full_bsrc, &guard_clauses, tokenizer, max_tokens))?
    } else if let Some(non_mand_g) = scope
        .guard_span(span)
        .filter(|&gs| bsrc.excerpt(gs).is_some())
    {
        let cap = ((max_tokens * 2) / 5).max(8).min(max_tokens);
        expand_window_within_budget(full_bsrc, non_mand_g, non_mand_g, tokenizer, cap)
            .into_iter()
            .collect()
    } else {
        Vec::new()
    };

    // 2. Cap Optional Header `H` (`3..8` tokens) — strictly dropped whenever `(G_1..G_k, C)` needs the budget.
    let h_cap = (max_tokens / 6).clamp(3, 8);
    let opt_h = raw_h.and_then(|hs| fit_heading_within_cap(full_bsrc, hs, tokenizer, h_cap));

    // 3. Locate query-centered Core `C` (`(core_seed, peak_hit)`) outside `guard_slices`.
    let opt_core =
        select_query_core_seed(full_bsrc, span, &guard_slices, query_tokens, tokenizer);

    // 4. Try full `core_seed` first (`(H, G, core_seed)` -> `(G, core_seed)` -> `(tighter_G, core_seed)`),
    // and only if `core_seed` still cannot fit, repeat on the irreducible `peak_hit`.
    if let Some((core_seed, peak_hit)) = opt_core {
        let core_bounds =
            non_guard_envelope_multi(span, &guard_slices, core_seed.0, core_seed.1);
        for seed in [core_seed, peak_hit] {
            if opt_h.is_some() {
                if let Some(projected) = expand_core_to_budget(
                    full_bsrc,
                    opt_h,
                    &guard_slices,
                    seed,
                    core_bounds,
                    tokenizer,
                    max_tokens,
                ) {
                    if mandatory_guards_satisfied(
                        full_bsrc,
                        &projected,
                        required_flags,
                        &guard_clauses,
                    ) {
                        return Some(projected);
                    }
                }
            }
            if let Some(projected) = expand_core_to_budget(
                full_bsrc,
                None,
                &guard_slices,
                seed,
                core_bounds,
                tokenizer,
                max_tokens,
            ) {
                if mandatory_guards_satisfied(
                    full_bsrc,
                    &projected,
                    required_flags,
                    &guard_clauses,
                ) {
                    return Some(projected);
                }
            }
            if mandatory {
                let seed_cost = tokenizer
                    .encode_text(&full_bsrc[seed.0..seed.1])
                    .len()
                    + 2;
                if max_tokens > seed_cost {
                    if let Some(tighter_guards) = fit_all_mandatory_clauses(
                        full_bsrc,
                        &guard_clauses,
                        tokenizer,
                        max_tokens - seed_cost,
                    ) {
                        let tight_bounds =
                            non_guard_envelope_multi(span, &tighter_guards, seed.0, seed.1);
                        if let Some(projected) = expand_core_to_budget(
                            full_bsrc,
                            None,
                            &tighter_guards,
                            seed,
                            tight_bounds,
                            tokenizer,
                            max_tokens,
                        ) {
                            if mandatory_guards_satisfied(
                                full_bsrc,
                                &projected,
                                required_flags,
                                &guard_clauses,
                            ) {
                                return Some(projected);
                            }
                        }
                    }
                }
            }
        }
    }

    // 5. Fallback when budget can only hold `(G_1..G_k)` (with or without `H`), still verifying 100% of mandatory guards.
    if !guard_slices.is_empty() {
        if let Some(h) = opt_h {
            let mut hg_parts = Vec::with_capacity(guard_slices.len() + 1);
            hg_parts.push(h);
            hg_parts.extend_from_slice(&guard_slices);
            let hg = render_bsrc_intervals(full_bsrc, &hg_parts);
            if !hg.is_empty()
                && tokenizer.encode_text(&hg).len() <= max_tokens
                && mandatory_guards_satisfied(full_bsrc, &hg, required_flags, &guard_clauses)
            {
                return Some(hg);
            }
        }
        let g_only = render_bsrc_intervals(full_bsrc, &guard_slices);
        if !g_only.is_empty()
            && tokenizer.encode_text(&g_only).len() <= max_tokens
            && mandatory_guards_satisfied(full_bsrc, &g_only, required_flags, &guard_clauses)
        {
            return Some(g_only);
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atomize::span_scope::extract_span_scope;
    use crate::tokenizer::O200kTokenizer;

    #[test]
    fn adjacent_intervals_within_12_bytes_merge_contiguously() {
        let src = "Alpha guard, beta core, and distant omega value.";
        let omega_s = src.find("omega").unwrap();
        let rendered = render_bsrc_intervals(src, &[(0, 11), (13, 22), (omega_s, src.len())]);
        assert_eq!(rendered, "Alpha guard, beta core … omega value.");
        for seg in rendered.split(DISCONTIGUOUS_JOINER) {
            assert!(src.contains(seg), "non-verbatim segment: {seg:?}");
        }
    }

    #[test]
    fn never_drops_any_clause_when_condition_and_prohibition_span_separate_clauses() {
        let tok = O200kTokenizer::new();
        let doc = concat!(
            "## Cryogenic Pump Interlock Specification\n",
            "Unless manual maintenance bypass key K-99 is inserted prior to cooldown phase 2, ",
            "the auxiliary helium compressor must never exceed 18.4 MPa while continuous background ",
            "vibration diagnostics, acoustic Fourier telemetry buffers, bearing temperature histograms, ",
            "rotor harmonic envelopes, seal differential monitors, oil viscosity estimators, ",
            "redundant PLC heartbeat watchdogs, magnetic flux phase comparators, cryogenic solenoid current limiters, ",
            "manifold pressure relief transducers, vacuum jacket pirani gauges, turbo-expander tachometer counters, ",
            "helium purity mass-spectrometer samplers, and secondary SCADA telemetry concentrators stream 100 Hz packets to archive storage node S-14, ",
            "whereas steady-state outlet flow stabilizes at 412.6 L/min under nominal cryogenic load."
        );

        let dir = std::env::temp_dir().join(format!("babelea_vproj_unit_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let bsrc_path = dir.join("unit.bsrc");
        BsrcStore::write(&bsrc_path, doc).unwrap();
        let bsrc = BsrcStore::open(&bsrc_path).unwrap();

        let stmt_s = doc.find("Unless manual").unwrap();
        let span = (stmt_s, doc.len());
        assert!(tok.encode_text(&doc[span.0..span.1]).len() > 125);

        let scope = extract_span_scope(doc, span, None);
        let q_toks = tok.encode_text("steady-state outlet flow L/min");
        let proj = project_discontiguous_verbatim(&bsrc, span, &scope, &q_toks, &tok, 45).unwrap();

        let tok_len = tok.encode_text(&proj).len();
        assert!(tok_len <= 45, "exceeded 45 tokens: {tok_len} ({proj})");
        assert!(
            proj.contains("412.6 L/min"),
            "missing queried core value: {proj}"
        );
        assert!(proj.contains("Unless"), "missing conditional clause: {proj}");
        assert!(proj.contains("prior to"), "missing temporal bound: {proj}");
        assert!(proj.contains("never"), "missing prohibition clause: {proj}");
        for seg in proj.split(DISCONTIGUOUS_JOINER) {
            assert!(
                bsrc.as_str().contains(seg),
                "segment is not 100% verbatim .bsrc substring: {seg:?}"
            );
        }

        // Impossible tiny budget (`max_tokens = 3`) must fail closed (`None`) rather than returning
        // a partial or vacuous excerpt!
        assert_eq!(
            project_discontiguous_verbatim(&bsrc, span, &scope, &q_toks, &tok, 3),
            None
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
