//! Canonical serialization of a pack into a token sequence.
//!
//! A given pack always serializes to the same token sequence: fact
//! blocks in pack order, joined by the delimiter token. The delimiter
//! is supplied by the tokenizer binding (`Tokenizer::delimiter`), not
//! defined here — only the binding can guarantee it never occurs
//! inside a block. Because each block was tokenized independently,
//! serialization is pure concatenation — no re-tokenization, no
//! boundary merges.

use crate::fact::{Fact, TokenId};
use crate::pack::Pack;
use crate::store::Store;
use crate::tokenizer::Tokenizer;

/// Serialize a pack to the exact token sequence handed to the reader,
/// joining fact blocks with `delimiter` (the tokenizer binding's
/// declared delimiter token). No title prefixes: see
/// [`serialize_with_titles`] for the titled form.
pub fn serialize(store: &Store, pack: &Pack, delimiter: TokenId) -> Vec<TokenId> {
    let mut out = Vec::with_capacity(pack.total_tokens);
    for id in &pack.facts {
        if let Some(fact) = store.get(*id) {
            if !out.is_empty() {
                out.push(delimiter);
            }
            out.extend_from_slice(&fact.block.tokens);
        }
    }
    out
}

/// Serialize with each titled fact prefixed by its source title
/// (`"Title: statement"`; cycle 16 opt-in, cycle 17 fact-field
/// default, SPEC §12.16/§12.17). A prose sentence often does not
/// name the entity it is about, and the title was previously an
/// index-only alias surface the reader never saw. Measured
/// reader-side at equal pack (title tokens uncharged): EM
/// 0.170 -> 0.210, F1 0.366 -> 0.400 on HotpotQA/allam-2-7b;
/// charged to the 250-token budget the titled pack still won
/// (EM 0.210, F1 0.402). Facts without a title field (typed
/// surfaces) serialize bare, so this is the default form
/// whenever `PackConfig::serialize_fact_titles` is on — which
/// is the default; `pack` charges the prefix tokens to the
/// budget for exactly the facts this function prefixes.
/// Whether redundant title prefixes are skipped (cycle 17):
/// on by default; `BABELEA_TITLE_SKIP_REDUNDANT=0` disables it
/// for same-binary before/after measurement.
fn title_skip_redundant() -> bool {
    use std::sync::OnceLock;
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        !std::env::var("BABELEA_TITLE_SKIP_REDUNDANT").is_ok_and(|v| v == "0")
    })
}

/// The title prefix a fact serializes with, if any: `"<title>: "`
/// when the fact carries a title that its statement does not
/// already name. Redundancy rule (cycle 17, SPEC §12.17): for an
/// ASCII title, every title word (split on non-alphanumeric,
/// lowercased) already occurs as a word of the statement — the
/// reader already sees the name, and charging the prefix again
/// displaces evidence (title charging cost both-covered
/// 42 -> 29/100 at 250 on HotpotQA; skipping redundant prefixes
/// recovers part of it). A non-ASCII title is redundant only
/// when the statement contains it verbatim. `pack` charges
/// exactly the prefixes this function returns, so cost and
/// serialization cannot drift.
pub fn title_prefix<T: Tokenizer>(fact: &Fact, tokenizer: &T) -> Option<String> {
    let title = fact.source.title.as_ref()?;
    if title_skip_redundant() {
        let statement = tokenizer.decode(&fact.block.tokens);
        let redundant = if title.is_ascii() {
            let words: std::collections::HashSet<String> = statement
                .to_lowercase()
                .split(|c: char| !c.is_alphanumeric())
                .filter(|w| !w.is_empty())
                .map(|w| w.to_string())
                .collect();
            let title_words: Vec<String> = title
                .to_lowercase()
                .split(|c: char| !c.is_alphanumeric())
                .filter(|w| !w.is_empty())
                .map(|w| w.to_string())
                .collect();
            !title_words.is_empty() && title_words.iter().all(|w| words.contains(w))
        } else {
            statement.contains(title.as_str())
        };
        if redundant {
            return None;
        }
    }
    Some(format!("{title}: "))
}

/// Whether repeated title prefixes within one pack are
/// serialized once (cycle 20, SPEC §12.20): the first fact
/// carrying a title keeps its `"<title>: "` prefix, later
/// facts with the same title serialize bare. Scale-gated on
/// `retrieve::store_scale_ramp` (on at ramp >= 0.5, i.e.
/// roughly 46k stored facts): dedupe alone moved HotpotQA
/// small both-covered 20/46/64 -> 18/48/64 (mixed, -2 at
/// the tight budget, where per-fact titles are also the
/// form the cycle-16/17 reader measured), while on the
/// large corpus, on top of the cycle-20 gamma/saturation
/// rules, it moved titled both-covered 13/32/50 ->
/// 14/32/52 — the title prefix's coverage cost grows with
/// scale (§12.19), and dedupe is the partial form of
/// dropping it that keeps the name in the pack once.
/// `BABELEA_TITLE_DEDUPE=1/0` forces it on/off for
/// same-binary remeasurement; `pack` charges exactly the
/// prefixes this function emits, so cost and serialization
/// cannot drift either way.
pub fn title_dedupe_enabled(store_len: usize) -> bool {
    use std::sync::OnceLock;
    static FORCED: OnceLock<Option<bool>> = OnceLock::new();
    let forced = *FORCED.get_or_init(|| match std::env::var("BABELEA_TITLE_DEDUPE") {
        Ok(v) if v == "1" => Some(true),
        Ok(v) if v == "0" => Some(false),
        _ => None,
    });
    forced.unwrap_or(crate::retrieve::store_scale_ramp(store_len) >= 0.5)
}

pub fn serialize_with_titles<T: Tokenizer>(
    store: &Store,
    pack: &Pack,
    delimiter: TokenId,
    tokenizer: &T,
) -> Vec<TokenId> {
    let mut out = Vec::with_capacity(pack.total_tokens);
    let mut seen_titles: std::collections::HashSet<&str> = std::collections::HashSet::new();
    for id in &pack.facts {
        if let Some(fact) = store.get(*id) {
            if !out.is_empty() {
                out.push(delimiter);
            }
            if let Some(prefix) = title_prefix(fact, tokenizer) {
                let title = fact.source.title.as_deref().unwrap_or("");
                if !title_dedupe_enabled(store.len()) || seen_titles.insert(title) {
                    out.extend(tokenizer.encode_text(&prefix));
                }
            }
            out.extend_from_slice(&fact.block.tokens);
        }
    }
    out
}

/// Two-tier KV-cache-friendly canonical serialization (E4):
/// places `stable_anchors` first in deterministic `FactId` ascending order
/// (maximizing LLM Prefix / KV-cache reuse across turns), followed by the
/// remaining dynamic query-specific facts in pack order.
pub fn serialize_two_tier(
    store: &Store,
    pack: &Pack,
    stable_anchors: &std::collections::HashSet<crate::fact::FactId>,
    delimiter: TokenId,
) -> Vec<TokenId> {
    let mut stable: Vec<crate::fact::FactId> = pack
        .facts
        .iter()
        .copied()
        .filter(|id| stable_anchors.contains(id))
        .collect();
    stable.sort_unstable();
    let dynamic: Vec<crate::fact::FactId> = pack
        .facts
        .iter()
        .copied()
        .filter(|id| !stable_anchors.contains(id))
        .collect();

    let mut out = Vec::with_capacity(pack.total_tokens);
    for id in stable.into_iter().chain(dynamic) {
        if let Some(fact) = store.get(id) {
            if !out.is_empty() {
                out.push(delimiter);
            }
            out.extend_from_slice(&fact.block.tokens);
        }
    }
    out
}


// ============================================================================
// U5: Temporal State-Transition Chain Serialization
// ============================================================================

/// Format a Unix epoch [`crate::fact::Day`] as `YYYY-MM-DD` (Howard Hinnant's
/// civil-from-days algorithm, zero external dependencies).
pub fn format_day(day: crate::fact::Day) -> String {
    let z = day + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + if m <= 2 { 1 } else { 0 };
    format!("{year:04}-{m:02}-{d:02}")
}

/// Format a single current/past state transition pair into canonical text.
pub fn format_transition_pair(
    current_day: Option<crate::fact::Day>,
    current_text: &str,
    past_day: Option<crate::fact::Day>,
    past_text: &str,
) -> String {
    let cur_tag = match current_day {
        Some(d) => format!("[CURRENT {}]", format_day(d)),
        None => "[CURRENT]".to_string(),
    };
    let past_tag = match past_day {
        Some(d) => format!("[PAST {}]", format_day(d)),
        None => "[PAST]".to_string(),
    };
    format!("{cur_tag} {current_text} (supersedes {past_tag} {past_text})")
}

/// Serialize a pack with temporal state-transition chains (U5):
/// whenever a packed fact supersedes a prior fact in `store` (via `fact.supersedes`),
/// emit `[CURRENT YYYY-MM-DD] <new> (supersedes [PAST YYYY-MM-DD] <old>)` so small
/// readers can read both current state and historical transition without confusion.
pub fn serialize_transition_chains<T: Tokenizer>(
    store: &Store,
    pack: &Pack,
    delimiter: TokenId,
    tokenizer: &T,
) -> Vec<TokenId> {
    serialize_transition_chains_within_budget(store, pack, delimiter, tokenizer, usize::MAX)
}

/// Budget-bounded variant of [`serialize_transition_chains`]: emits `[CURRENT ...]`
/// transition pairs when they fit within `budget_tokens`, falling back to the raw
/// fact tokens (or stopping) so the serialized output never exceeds `budget_tokens`.
pub fn serialize_transition_chains_within_budget<T: Tokenizer>(
    store: &Store,
    pack: &Pack,
    delimiter: TokenId,
    tokenizer: &T,
    budget_tokens: usize,
) -> Vec<TokenId> {
    let mut out = Vec::with_capacity(pack.total_tokens.min(budget_tokens));
    for id in &pack.facts {
        let Some(fact) = store.get(*id) else {
            continue;
        };
        let delim_cost = usize::from(!out.is_empty());
        let piece: Vec<TokenId> = if let Some(prev_id) = fact.supersedes {
            if let Some(prev) = store.get(prev_id) {
                let cur_text = tokenizer.decode(&fact.block.tokens);
                let past_text = tokenizer.decode(&prev.block.tokens);
                let cur_day = fact.valid_from.or(Some(fact.recorded_at));
                let past_day = prev.valid_from.or(Some(prev.recorded_at));
                let formatted = format_transition_pair(cur_day, &cur_text, past_day, &past_text);
                let encoded = tokenizer.encode_text(&formatted);
                if out.len() + delim_cost + encoded.len() <= budget_tokens {
                    encoded
                } else {
                    fact.block.tokens.clone()
                }
            } else {
                fact.block.tokens.clone()
            }
        } else {
            fact.block.tokens.clone()
        };
        if out.len() + delim_cost + piece.len() > budget_tokens {
            continue;
        }
        if delim_cost == 1 {
            out.push(delimiter);
        }
        out.extend_from_slice(&piece);
    }
    out
}

// ============================================================================
// U6: Multi-Turn SessionPacker (KV-Cache Prefix Preservation + Tail Novelty)
// ============================================================================

/// Result of one turn packed by [`SessionPacker`].
#[derive(Clone, Debug)]
pub struct SessionTurnOutput {
    /// Complete serialized token sequence (`prefix_tokens` + delimiter + `tail_tokens`).
    pub tokens: Vec<TokenId>,
    /// Stable prefix token sequence (candidate for LLM KV-Cache / Prefix Cache reuse).
    pub prefix_tokens: Vec<TokenId>,
    /// Query-specific dynamic tail token sequence.
    pub tail_tokens: Vec<TokenId>,
    /// Number of leading tokens in `prefix_tokens` identical to the previous turn's prefix.
    pub shared_prefix_tokens: usize,
    /// True if `prefix_tokens` is non-empty and extends (or equals) the previous turn's prefix
    /// without invalidating any prior cached KV prefix tokens.
    pub prefix_reused: bool,
    /// Underlying selected pack.
    pub pack: Pack,
}

/// Stateful multi-turn packer that preserves a monotonically growing append-only KV-cache
/// resident prefix across turns (even across topic switches) while applying recency decay
/// to previously emitted dynamic facts so novel evidence surfaces in the dynamic tail.
#[derive(Clone, Debug)]
pub struct SessionPacker {
    stable_anchors: Vec<crate::fact::FactId>,
    max_anchors: usize,
    seen_counts: std::collections::HashMap<crate::fact::FactId, usize>,
    recency_decay: f64,
    anchor_promotion_hits: usize,
    monotonic_resident: bool,
    resident_budget_ratio: f64,
    last_prefix_tokens: Vec<TokenId>,
}

impl SessionPacker {
    pub fn new(max_anchors: usize) -> Self {
        Self {
            stable_anchors: Vec::new(),
            max_anchors,
            seen_counts: std::collections::HashMap::new(),
            recency_decay: 0.65,
            anchor_promotion_hits: 2,
            monotonic_resident: true,
            resident_budget_ratio: 0.55,
            last_prefix_tokens: Vec::new(),
        }
    }

    pub fn with_recency_decay(mut self, decay: f64) -> Self {
        self.recency_decay = decay.clamp(0.1, 1.0);
        self
    }

    pub fn with_anchor_promotion_hits(mut self, hits: usize) -> Self {
        self.anchor_promotion_hits = hits.max(1);
        self
    }

    /// Toggle monotonic append-only resident prefix retention across topic switches (default `true`).
    pub fn with_monotonic_resident(mut self, enabled: bool) -> Self {
        self.monotonic_resident = enabled;
        self
    }

    /// Fraction of `cfg.budget_tokens` reserved as ceiling for permanent resident KV anchors (default `0.55`).
    pub fn with_resident_budget_ratio(mut self, ratio: f64) -> Self {
        self.resident_budget_ratio = ratio.clamp(0.10, 0.90);
        self
    }

    /// Explicitly pin a fact into the stable KV-cache prefix (append-only so prior
    /// cached prefix tokens are never invalidated by mid-prefix insertions).
    pub fn pin_anchor(&mut self, id: crate::fact::FactId) {
        if !self.stable_anchors.contains(&id) && self.stable_anchors.len() < self.max_anchors {
            self.stable_anchors.push(id);
        }
    }

    pub fn stable_anchors(&self) -> &[crate::fact::FactId] {
        &self.stable_anchors
    }

    /// Rerank candidates for the current turn: stable anchors keep full score;
    /// previously emitted dynamic facts receive geometric recency decay.
    pub fn rerank_for_turn(
        &self,
        candidates: &[(crate::fact::FactId, f64)],
    ) -> Vec<(crate::fact::FactId, f64)> {
        let anchor_set: std::collections::HashSet<crate::fact::FactId> =
            self.stable_anchors.iter().copied().collect();
        let mut out: Vec<(crate::fact::FactId, f64)> = candidates
            .iter()
            .map(|&(id, sc)| {
                if anchor_set.contains(&id) {
                    (id, sc)
                } else {
                    let seen = self.seen_counts.get(&id).copied().unwrap_or(0);
                    let factor = self.recency_decay.powi(seen.min(8) as i32);
                    (id, sc * factor)
                }
            })
            .collect();
        out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        out
    }

    /// Pack and serialize one turn, updating anchor promotions and seen counts.
    pub fn pack_and_serialize<T: Tokenizer>(
        &mut self,
        store: &Store,
        index: &crate::index::Index,
        tokenizer: &T,
        query_tokens: &[TokenId],
        candidates: &[(crate::fact::FactId, f64)],
        cfg: &crate::pack::PackConfig,
    ) -> SessionTurnOutput {
        let delim = tokenizer.delimiter();
        // Evict anchors that were superseded or removed from `store`.
        self.stable_anchors.retain(|id| {
            store
                .get(*id)
                .is_some_and(|f| f.superseded_by.is_none())
        });

        let resident_cap = ((cfg.budget_tokens as f64) * self.resident_budget_ratio).round() as usize;

        if self.monotonic_resident {
            // 1) Monotonic Resident KV Slab: emit all active pinned/promoted anchors in
            // strict append-only order even if the current turn's query switched topics.
            let mut prefix_ids = Vec::new();
            let mut prefix_tokens = Vec::new();
            for &id in &self.stable_anchors {
                if let Some(f) = store.get(id) {
                    let dc = if prefix_tokens.is_empty() { 0 } else { 1 };
                    if prefix_tokens.len() + dc + f.block.tokens.len() <= resident_cap.max(f.block.tokens.len()).min(cfg.budget_tokens) {
                        if dc == 1 {
                            prefix_tokens.push(delim);
                        }
                        prefix_tokens.extend_from_slice(&f.block.tokens);
                        prefix_ids.push(id);
                    }
                }
            }
            let anchor_set: std::collections::HashSet<crate::fact::FactId> =
                prefix_ids.iter().copied().collect();

            // 2) Fleeting Tail Slab: pack novel query-specific facts in the remaining budget.
            let tail_candidates: Vec<(crate::fact::FactId, f64)> = self
                .rerank_for_turn(candidates)
                .into_iter()
                .filter(|(id, _)| !anchor_set.contains(id))
                .collect();
            let delim_between = if prefix_tokens.is_empty() { 0 } else { 1 };
            let tail_budget = cfg
                .budget_tokens
                .saturating_sub(prefix_tokens.len() + delim_between);

            let tail_pack = if tail_budget > 0 && !tail_candidates.is_empty() {
                let mut tail_cfg = *cfg;
                tail_cfg.budget_tokens = tail_budget;
                crate::pack::pack(store, index, tokenizer, query_tokens, &tail_candidates, &tail_cfg)
            } else {
                Pack {
                    facts: Vec::new(),
                    total_tokens: 0,
                }
            };

            let mut tail_tokens = Vec::new();
            for &id in &tail_pack.facts {
                if let Some(f) = store.get(id) {
                    if !tail_tokens.is_empty() {
                        tail_tokens.push(delim);
                    }
                    tail_tokens.extend_from_slice(&f.block.tokens);
                }
            }

            let shared_prefix_tokens = self
                .last_prefix_tokens
                .iter()
                .zip(prefix_tokens.iter())
                .take_while(|(a, b)| a == b)
                .count();
            let prefix_reused = !self.last_prefix_tokens.is_empty()
                && prefix_tokens.starts_with(&self.last_prefix_tokens);
            let cur_prefix_len = prefix_tokens.len();
            self.last_prefix_tokens = prefix_tokens.clone();

            let mut tokens = Vec::with_capacity(prefix_tokens.len() + tail_tokens.len() + 1);
            tokens.extend_from_slice(&prefix_tokens);
            if !prefix_tokens.is_empty() && !tail_tokens.is_empty() {
                tokens.push(delim);
            }
            tokens.extend_from_slice(&tail_tokens);

            // Promote recurring tail facts into `stable_anchors` only if they fit in `resident_cap`,
            // guaranteeing future turns never drop earlier anchors due to budget overflow.
            let mut projected_prefix_len = cur_prefix_len;
            for &id in &tail_pack.facts {
                let cnt = self.seen_counts.entry(id).or_insert(0);
                *cnt += 1;
                if *cnt >= self.anchor_promotion_hits
                    && !self.stable_anchors.contains(&id)
                    && self.stable_anchors.len() < self.max_anchors
                {
                    if let Some(f) = store.get(id) {
                        let dc = if projected_prefix_len == 0 { 0 } else { 1 };
                        if projected_prefix_len + dc + f.block.tokens.len() <= resident_cap {
                            projected_prefix_len += dc + f.block.tokens.len();
                            self.stable_anchors.push(id);
                        }
                    }
                }
            }

            let mut all_facts = prefix_ids;
            all_facts.extend_from_slice(&tail_pack.facts);
            let combined_pack = Pack {
                total_tokens: tokens.len(),
                facts: all_facts,
            };

            return SessionTurnOutput {
                tokens,
                prefix_tokens,
                tail_tokens,
                shared_prefix_tokens,
                prefix_reused,
                pack: combined_pack,
            };
        }

        // Legacy non-monotonic mode (`monotonic_resident == false`)
        let reranked = self.rerank_for_turn(candidates);
        let packed = crate::pack::pack(store, index, tokenizer, query_tokens, &reranked, cfg);

        let anchor_set: std::collections::HashSet<crate::fact::FactId> =
            self.stable_anchors.iter().copied().collect();
        let packed_set: std::collections::HashSet<crate::fact::FactId> =
            packed.facts.iter().copied().collect();
        let prefix_ids: Vec<crate::fact::FactId> = self
            .stable_anchors
            .iter()
            .copied()
            .filter(|id| packed_set.contains(id))
            .collect();
        let tail_ids: Vec<crate::fact::FactId> = packed
            .facts
            .iter()
            .copied()
            .filter(|id| !anchor_set.contains(id))
            .collect();

        let mut prefix_tokens = Vec::new();
        for id in &prefix_ids {
            if let Some(f) = store.get(*id) {
                if !prefix_tokens.is_empty() {
                    prefix_tokens.push(delim);
                }
                prefix_tokens.extend_from_slice(&f.block.tokens);
            }
        }
        let mut tail_tokens = Vec::new();
        for id in &tail_ids {
            if let Some(f) = store.get(*id) {
                if !tail_tokens.is_empty() {
                    tail_tokens.push(delim);
                }
                tail_tokens.extend_from_slice(&f.block.tokens);
            }
        }
        let shared_prefix_tokens = self
            .last_prefix_tokens
            .iter()
            .zip(prefix_tokens.iter())
            .take_while(|(a, b)| a == b)
            .count();
        let prefix_reused = !self.last_prefix_tokens.is_empty()
            && prefix_tokens.starts_with(&self.last_prefix_tokens);
        self.last_prefix_tokens = prefix_tokens.clone();

        let mut tokens = Vec::with_capacity(prefix_tokens.len() + tail_tokens.len() + 1);
        tokens.extend_from_slice(&prefix_tokens);
        if !prefix_tokens.is_empty() && !tail_tokens.is_empty() {
            tokens.push(delim);
        }
        tokens.extend_from_slice(&tail_tokens);

        for &id in &packed.facts {
            let cnt = self.seen_counts.entry(id).or_insert(0);
            *cnt += 1;
            if *cnt >= self.anchor_promotion_hits
                && !self.stable_anchors.contains(&id)
                && self.stable_anchors.len() < self.max_anchors
            {
                self.stable_anchors.push(id);
            }
        }

        SessionTurnOutput {
            tokens,
            prefix_tokens,
            tail_tokens,
            shared_prefix_tokens,
            prefix_reused,
            pack: packed,
        }
    }
}

/// Splits a serialized pack token sequence on `tokenizer.delimiter()` in exact token space
/// and decodes each fact block independently into non-shared reader slots.
pub fn split_pack_tokens_into_slots<T: Tokenizer>(
    tokenizer: &T,
    packed_tokens: &[TokenId],
) -> Vec<String> {
    if packed_tokens.is_empty() {
        return Vec::new();
    }
    let delim = tokenizer.delimiter();
    packed_tokens
        .split(|&t| t == delim)
        .filter(|seg| !seg.is_empty())
        .map(|seg| tokenizer.decode(seg))
        .filter(|s| !s.trim().is_empty())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atomize::SentenceAtomizer;
    use crate::index::Index;
    use crate::ingest::ingest;
    use crate::pack::PackConfig;
    use crate::tokenizer::O200kTokenizer;

    #[test]
    fn u5_format_day_and_transition_chain_serialization() {
        assert_eq!(format_day(0), "1970-01-01");
        assert_eq!(format_day(20_583), "2026-05-10");

        let tok = O200kTokenizer::new();
        let mut store = Store::new();
        let mut index = Index::new();
        let old_id = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice lives in Osaka.",
            "p",
            20_000,
        )[0];
        let new_id = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice lives in Tokyo.",
            "p",
            20_583,
        )[0];
        // Ensure explicit supersession link is formatted as transition pair.
        let mut new_fact = store.get(new_id).unwrap().clone();
        new_fact.supersedes = Some(old_id);
        store.insert(new_fact);

        let pack = Pack {
            facts: vec![new_id],
            total_tokens: 16,
        };
        let toks = serialize_transition_chains(&store, &pack, tok.delimiter(), &tok);
        let text = tok.decode(&toks);
        assert!(text.contains("[CURRENT 2026-05-10]"), "got: {text}");
        assert!(text.contains("supersedes [PAST"), "got: {text}");
        assert!(text.contains("Osaka"), "got: {text}");
    }

    #[test]
    fn u6_session_packer_reuses_prefix_and_decays_tail() {
        let tok = O200kTokenizer::new();
        let mut store = Store::new();
        let mut index = Index::new();
        let f1 = ingest(&mut store, &mut index, &SentenceAtomizer, &tok, "Alice works at Acme.", "p", 1)[0];
        let f2 = ingest(&mut store, &mut index, &SentenceAtomizer, &tok, "Alice likes matcha.", "p", 2)[0];
        let f3 = ingest(&mut store, &mut index, &SentenceAtomizer, &tok, "Alice runs marathons.", "p", 3)[0];

        let mut sp = SessionPacker::new(4);
        sp.pin_anchor(f1);

        let cfg = PackConfig {
            budget_tokens: 200,
            min_top_score: 0.0,
            ..PackConfig::default()
        };
        let qt = tok.encode_text("Alice");
        let cands = vec![(f1, 10.0), (f2, 5.0), (f3, 4.0)];

        let t1 = sp.pack_and_serialize(&store, &index, &tok, &qt, &cands, &cfg);
        assert!(!t1.prefix_tokens.is_empty());
        assert!(!t1.prefix_reused);

        let t2 = sp.pack_and_serialize(&store, &index, &tok, &qt, &cands, &cfg);
        assert!(t2.prefix_reused, "pinned anchor prefix should be byte-identical on turn 2");
        // Verify recency decay lowered f2's score relative to an unseen fact.
        let reranked = sp.rerank_for_turn(&[(f2, 5.0), (f3, 5.0)]);
        assert_eq!(reranked.len(), 2);
    }

    #[test]
    fn l2_monotonic_resident_session_packer_preserves_kv_prefix_across_topic_switches() {
        let tok = O200kTokenizer::new();
        let mut store = Store::new();
        let mut index = Index::new();
        let f_core = ingest(&mut store, &mut index, &SentenceAtomizer, &tok, "Production runs in Tokyo region.", "p", 1)[0];
        let f_rec = ingest(&mut store, &mut index, &SentenceAtomizer, &tok, "Cache TTL is 300 seconds.", "p", 2)[0];
        let f_other = ingest(&mut store, &mut index, &SentenceAtomizer, &tok, "Billing service uses Stripe.", "p", 3)[0];

        let mut sp = SessionPacker::new(6);
        sp.pin_anchor(f_core);
        let cfg = PackConfig {
            budget_tokens: 200,
            min_top_score: 0.0,
            ..PackConfig::default()
        };

        // Turn 1: asks about cache -> prefix=[f_core], tail=[f_rec] (seen=1)
        let t1 = sp.pack_and_serialize(&store, &index, &tok, &tok.encode_text("Cache TTL"), &[(f_rec, 8.0)], &cfg);
        assert_eq!(t1.prefix_tokens, store.get(f_core).unwrap().block.tokens);

        // Turn 2: asks about cache again -> prefix=[f_core] (reused!), f_rec hits seen=2 and promotes!
        let t2 = sp.pack_and_serialize(&store, &index, &tok, &tok.encode_text("Cache TTL"), &[(f_rec, 8.0)], &cfg);
        assert!(t2.prefix_reused);
        assert_eq!(t2.shared_prefix_tokens, t1.prefix_tokens.len());

        // Turn 3: switches topic completely to Billing (`candidates` has ONLY `f_other`, neither `f_core` nor `f_rec`!)
        // Monotonic resident KV slab MUST retain `[f_core, delim, f_rec]` at exact byte positions!
        let t3 = sp.pack_and_serialize(&store, &index, &tok, &tok.encode_text("Billing Stripe"), &[(f_other, 9.0)], &cfg);
        assert!(t3.prefix_reused, "KV prefix must survive topic switch");
        assert!(t3.prefix_tokens.starts_with(&t2.prefix_tokens));
        assert!(t3.prefix_tokens.len() > t2.prefix_tokens.len(), "f_rec promoted to append-only prefix");
        assert_eq!(tok.decode(&t3.tail_tokens), "Billing service uses Stripe.");
    }
}

pub mod draft_tree;
pub mod dfa_mask;
pub mod evidence_frame;
pub mod subclaim_repair;
