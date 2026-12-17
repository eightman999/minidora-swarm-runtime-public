//! Checkpoint repacking (SPEC §8).
//!
//! A pack built from the initial request alone cannot contain facts
//! that only become necessary later — the name of a function the
//! reader has just written, the concept behind a compiler error, the
//! next step of a multi-stage task. The reader never searches, so the
//! structure re-packs at checkpoints it defines: stage boundaries,
//! turn boundaries, and error events.
//!
//! The repack query is built deterministically from the current state,
//! never from the reader's intent or judgement:
//!
//!   query = original request
//!         + identifier keys mechanically extracted from state texts
//!           (code written so far, error logs, tool output)
//!         + the next task item, verbatim
//!
//! Key extraction is a fixed character-level rule (see
//! [`extract_keys`]): identifier runs, snake_case / camelCase
//! decomposition, a closed keyword list. No model is consulted.
//! Each repack pins a fresh store snapshot, like any other query
//! (SPEC §2.5), and the relevance gate applies unchanged: a state
//! text with no real relation to the store produces an empty pack.

use crate::index::Index;
use crate::pack::{pack, Pack, PackConfig};
use crate::retrieve::{candidates_for_query, fact_matches_anchor_texts};
use crate::store::Store;
use crate::tokenizer::Tokenizer;

/// Why the structure is re-packing. The kind is recorded for
/// inspection; the packing procedure itself is identical for all
/// kinds — the checkpoint schedule belongs to the harness, not to
/// the reader.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Checkpoint {
    /// A stage of a multi-stage task finished; the next stage begins.
    StageBoundary,
    /// A new conversational turn started.
    TurnBoundary,
    /// A tool reported an error (compiler, test runner, runtime).
    OnError,
}

/// One checkpoint repack request.
#[derive(Clone, Debug)]
pub struct RepackRequest {
    /// The task's original request, verbatim.
    pub original_request: String,
    /// Current-state texts: code written so far, error logs, tool
    /// output. Only mechanically extracted identifier keys are taken
    /// from these; the texts themselves are never used as a query.
    pub state_texts: Vec<String>,
    /// Spec-source texts: the artefact the task is defined by,
    /// when the harness has one distinct from the reader's
    /// current state — for a fix task, the original broken code.
    /// Their structured identifiers anchor the repack and their
    /// keys join the query (deduplicated against the state
    /// keys), so the spec's vocabulary survives a reader attempt
    /// that abandons it: measured cycle 8, a hand-rolled attempt
    /// with no library identifiers collapsed the stage-2 repack
    /// to one distractor fact (fix2-quantize-swap, 1 fact /
    /// 17 tok), because the state text held nothing true to
    /// anchor on. Empty when there is no separate spec source.
    pub spec_texts: Vec<String>,
    /// The next task item, verbatim, if the harness has one.
    pub next_task: Option<String>,
    pub checkpoint: Checkpoint,
}

impl RepackRequest {
    /// The deterministic repack query: original request, then the
    /// extracted keys of each state text in order, then the next
    /// task item. Identical inputs produce identical queries.
    pub fn query_text(&self) -> String {
        let mut parts: Vec<String> = vec![self.original_request.clone()];
        let mut state_keys: Vec<String> = Vec::new();
        for state in &self.state_texts {
            let keys = extract_keys(state);
            state_keys.extend(keys.iter().cloned());
            if !keys.is_empty() {
                parts.push(keys.join(" "));
            }
        }
        // Spec-source keys the state no longer carries (see
        // `spec_texts`): only the missing ones join, so a reader
        // attempt that kept the spec vocabulary produces the
        // identical query — and pack — as before.
        let spec_keys: Vec<String> = self
            .spec_texts
            .iter()
            .flat_map(|t| extract_keys(t))
            .filter(|k| !state_keys.contains(k))
            .collect();
        if !spec_keys.is_empty() {
            parts.push(spec_keys.join(" "));
        }
        if let Some(next) = &self.next_task {
            parts.push(next.clone());
        }
        parts.join(" ")
    }
}

/// Closed list of language keywords (Rust / C-family / Python /
/// JavaScript common core). Identifiers in this list are syntax, not
/// knowledge keys, and are never extracted. The list is closed-class
/// by design: it does not grow with vocabulary.
const KEYWORDS: [&str; 63] = [
    "fn", "let", "mut", "pub", "struct", "impl", "enum", "match", "if", "else", "for", "while",
    "loop", "return", "break", "continue", "const", "static", "use", "mod", "ref", "move", "async",
    "await", "dyn", "trait", "type", "where", "crate", "self", "Self", "true", "false", "None",
    "Some", "Ok", "Err", "function", "var", "class", "extends", "new", "this", "import", "from",
    "export", "default", "void", "int", "float", "bool", "str", "def", "pass", "True", "False",
    "print", "println", "in", "of", "is", "as", "do",
];

fn is_ident_start(c: char) -> bool {
    c.is_ascii_alphabetic() || c == '_'
}

fn is_ident_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || c == '_'
}

/// Split one identifier into parts: snake_case segments, then
/// camelCase / PascalCase boundaries within each segment
/// (`velocityY` -> `velocity`, `Y`; `AabbTree` -> `Aabb`, `Tree`).
/// Acronym runs stay together except for a trailing capital that
/// opens a new word (`AABBTree` -> `AABB`, `Tree`).
fn split_identifier(ident: &str) -> Vec<String> {
    let mut parts = Vec::new();
    for segment in ident.split('_') {
        if segment.is_empty() {
            continue;
        }
        let chars: Vec<char> = segment.chars().collect();
        let mut start = 0usize;
        for i in 1..chars.len() {
            let prev = chars[i - 1];
            let cur = chars[i];
            let next_is_lower = chars
                .get(i + 1)
                .map(|c| c.is_ascii_lowercase())
                .unwrap_or(false);
            let boundary = (prev.is_ascii_lowercase() && cur.is_ascii_uppercase())
                || (prev.is_ascii_digit() != cur.is_ascii_digit())
                || (prev.is_ascii_uppercase() && cur.is_ascii_uppercase() && next_is_lower);
            if boundary {
                parts.push(chars[start..i].iter().collect());
                start = i;
            }
        }
        parts.push(chars[start..].iter().collect());
    }
    parts
}

fn push_key(out: &mut Vec<String>, seen: &mut std::collections::HashSet<String>, key: &str) {
    if seen.insert(key.to_string()) {
        out.push(key.to_string());
    }
}

/// Mechanically extract retrieval keys from a state text.
///
/// For each identifier run (`[A-Za-z_][A-Za-z0-9_]*`), in first
/// appearance order, deduplicated:
///
/// - the whole identifier, unless it is a keyword or shorter than
///   3 chars with no digit (error codes like `E0382` qualify via
///   the digit rule);
/// - a lowercase form of the whole identifier, when it differs
///   (facts are usually written in lowercase prose);
/// - its snake_case / camelCase parts of length >= 3, in original
///   and lowercase form, keywords excluded.
///
/// Everything is a fixed character rule — the same text always
/// yields the same keys, and no entity judgement is involved beyond
/// the closed keyword list.
pub fn extract_keys(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        if !is_ident_start(chars[i]) {
            i += 1;
            continue;
        }
        let start = i;
        while i < chars.len() && is_ident_char(chars[i]) {
            i += 1;
        }
        let ident: String = chars[start..i].iter().collect();
        if KEYWORDS.contains(&ident.as_str()) {
            continue;
        }
        let has_digit = ident.chars().any(|c| c.is_ascii_digit());
        if ident.len() >= 3 || has_digit {
            push_key(&mut out, &mut seen, &ident);
            let lower = ident.to_lowercase();
            if lower != ident {
                push_key(&mut out, &mut seen, &lower);
            }
        }
        for part in split_identifier(&ident) {
            if part.len() < 3 || KEYWORDS.contains(&part.as_str()) {
                continue;
            }
            push_key(&mut out, &mut seen, &part);
            let lower = part.to_lowercase();
            if lower != part {
                push_key(&mut out, &mut seen, &lower);
            }
        }
    }
    out
}

/// Whole identifiers mechanically extracted from a state text, in
/// first-appearance order, deduplicated: the same identifier runs
/// and keyword/length rule as [`extract_keys`], but without the
/// snake_case / camelCase decomposition, and restricted to
/// identifiers with internal structure — an underscore, a digit,
/// or a camelCase boundary. These are the repack's anchors
/// (SPEC §12.5): a fact mentioning `qv_window` whole is evidence
/// about the code's actual call, while a fact sharing only the
/// part `window` ("The braskel window function keeps the final
/// partial window…") is a distractor the anchor weighting must
/// not reward. Plain lowercase words (`state`, `value`, `solve`,
/// the library name itself) are domain vocabulary, already query
/// keys; anchoring them too was measured to stack bonuses on
/// generic facts until the pack collapsed to 1–2 facts.
pub fn extract_anchor_identifiers(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        if !is_ident_start(chars[i]) {
            i += 1;
            continue;
        }
        let start = i;
        while i < chars.len() && is_ident_char(chars[i]) {
            i += 1;
        }
        let ident: String = chars[start..i].iter().collect();
        if KEYWORDS.contains(&ident.as_str()) {
            continue;
        }
        let has_digit = ident.chars().any(|c| c.is_ascii_digit());
        let structured = ident.contains('_')
            || has_digit
            || ident
                .chars()
                .zip(ident.chars().skip(1))
                .any(|(a, b)| a.is_ascii_lowercase() && b.is_ascii_uppercase());
        if structured && (ident.len() >= 3 || has_digit) {
            push_key(&mut out, &mut seen, &ident);
        }
    }
    out
}

/// Content words of a next-task item, for anchoring (see
/// `RepackRequest::anchor_texts`): lowercase word runs of at least
/// three characters containing a letter, minus the closed keyword
/// and function-word lists. Pure numbers are not anchors (a shared
/// number is weak evidence, the same rule query anchors apply to
/// date/number entities).
pub fn extract_next_task_words(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for word in text.split(|c: char| !c.is_ascii_alphanumeric() && c != '_') {
        let w = word.to_lowercase();
        if w.len() >= 3
            && w.chars().any(|c| c.is_ascii_alphabetic())
            && !KEYWORDS.contains(&w.as_str())
            && !crate::retrieve::is_function_word(&w)
            && !out.contains(&w)
        {
            out.push(w);
        }
    }
    out
}

impl RepackRequest {
    /// Anchor texts for anchor-weighted retrieval: the whole
    /// structured identifiers of every state text, plus the next
    /// task item's structured identifiers and content words,
    /// deduplicated in order.
    ///
    /// The next task is where a stage-2 function is first named —
    /// in prose, in the coding bench ("seal the packet with a key
    /// state primed with seed 42"), never as a structured
    /// identifier, and never in the state code. Anchoring only
    /// state identifiers therefore left the stage-2 gold facts at
    /// plain query-word weight against the stage-1 function's
    /// anchor bonus, and the pack's relative floor cut them
    /// (multi-seal, SPEC §12.5: a 3-fact pack of qv_rank facts,
    /// qv_seal below the floor). The next task item is the
    /// checkpoint's one piece of new specification, short and
    /// deliberate, so its content words anchor; the original
    /// request's words do not (they were stage 1's evidence), and
    /// plain state words do not (anchoring those collapsed packs,
    /// §12.5). Measured on the coding bench: stage-2 gold
    /// functions present 1/5 multi tasks -> 5/5, stage-1 packs
    /// byte-identical (106 facts).
    pub fn anchor_texts(&self) -> Vec<String> {
        let mut out = self.state_anchor_texts();
        for text in self.next_task_anchor_texts() {
            if !out.contains(&text) {
                out.push(text);
            }
        }
        out
    }

    /// Anchors from the current state and the spec source: whole
    /// structured identifiers only.
    pub fn state_anchor_texts(&self) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for state in self.state_texts.iter().chain(self.spec_texts.iter()) {
            for ident in extract_anchor_identifiers(state) {
                if !out.contains(&ident) {
                    out.push(ident);
                }
            }
        }
        out
    }

    /// Anchors from the next task item: its structured
    /// identifiers plus its content words.
    pub fn next_task_anchor_texts(&self) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        if let Some(next) = &self.next_task {
            for ident in extract_anchor_identifiers(next) {
                if !out.contains(&ident) {
                    out.push(ident);
                }
            }
            for word in extract_next_task_words(next) {
                if !out.contains(&word) {
                    out.push(word);
                }
            }
        }
        out
    }
}

/// Presentation order over a merged fact set: the ordinary
/// pack's selection order (top-scored fact first, the rest by
/// gain per token, second pick moved last), not reserve-first:
/// measured cycle 9, reserve-first ordering changed no fact
/// set on multi-window/clamp/seal yet flipped multi-window's
/// reader from keep='first' to keep=True — presentation order
/// is reader-visible, so a set-changing rule must not
/// gratuitously reorder facts the ordinary pack already
/// selected. Gain-per-token ordering reproduces the ordinary
/// pack's order on the packs whose set is unchanged.
fn order_facts(
    store: &Store,
    score_of: &std::collections::HashMap<crate::fact::FactId, f64>,
    ids: &[crate::fact::FactId],
) -> Vec<crate::fact::FactId> {
    let gain_per_token = |id: &crate::fact::FactId| {
        let cost = store.get(*id).map(|f| f.token_len() + 1).unwrap_or(1);
        score_of[id] / cost as f64
    };
    let mut merged: Vec<crate::fact::FactId> = ids.to_vec();
    merged.sort_by(|a, b| {
        score_of[b]
            .partial_cmp(&score_of[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(b))
    });
    let mut facts: Vec<crate::fact::FactId> = Vec::new();
    if let Some(top_id) = merged.first() {
        facts.push(*top_id);
    }
    let mut rest_ordered: Vec<crate::fact::FactId> =
        merged.iter().skip(1).copied().collect();
    rest_ordered.sort_by(|a, b| {
        gain_per_token(b)
            .partial_cmp(&gain_per_token(a))
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(b))
    });
    facts.extend(rest_ordered);
    if facts.len() >= 3 {
        let second = facts.remove(1);
        facts.push(second);
    }
    facts
}

/// Structured identifiers a fact's text names, decoded
/// through the tokenizer (the store keeps tokens, not text).
fn fact_identifiers<T: Tokenizer>(
    store: &Store,
    tokenizer: &T,
    id: crate::fact::FactId,
) -> Vec<String> {
    store
        .get(id)
        .map(|f| extract_anchor_identifiers(&tokenizer.decode(&f.block.tokens)))
        .unwrap_or_default()
}

/// Whether a candidate fact introduces a rival identifier: a
/// structured name sharing a name part (length >= 3) with a
/// different structured name already in the reference set —
/// `sunder_dedup` against the pack's `qv_dedup`, `orvane_fold`
/// against `qv_fold`. Retention and the at-risk reserve fill
/// evidence gaps; measured cycle 12, letting them introduce a
/// rival name for an already-named operation flips the reader
/// to the rival (main multi-window called `quorvex.sunder_dedup`
/// once the occurrence-word retention admitted its fact, and
/// the unknown-name check cannot flag a name the pack itself
/// supplied). A genuinely new name whose parts collide with
/// nothing packed (`qv_read` beside `qv_fold`) is not a rival.
fn introduces_rival(candidate: &[String], reference: &[String]) -> bool {
    let parts = |ident: &str| -> Vec<String> {
        split_identifier(ident)
            .iter()
            .map(|p| p.to_lowercase())
            .filter(|p| p.len() >= 3)
            .collect()
    };
    candidate.iter().any(|x| {
        // A name already established is not a rival, even when
        // a distractor sharing its part is also packed
        // (`qv_window` beside `nexal_window`).
        !reference.contains(x)
            && reference.iter().any(|y| {
                x != y && parts(x).iter().any(|p| parts(y).contains(p))
            })
    })
}

/// Return verbs marking a shape fact (cycle 14, SPEC
/// §12.14): a candidate fact matching a named anchor whose
/// text carries one of these states what the anchor returns
/// — its result shape. Closed list, like the keyword list:
/// API prose states result shape with a return verb, and a
/// fact merely mentioning the anchor (signature, argument
/// order, error code) does not. `returned` is excluded: "the
/// caller must keep the returned state" names no shape.
const SHAPE_VERBS: [&str; 2] = ["returns", "yields"];

fn is_shape_fact<T: Tokenizer>(
    store: &Store,
    tokenizer: &T,
    id: crate::fact::FactId,
) -> bool {
    store.get(id).is_some_and(|f| {
        tokenizer
            .decode(&f.block.tokens)
            .split(|c: char| !c.is_ascii_alphabetic())
            .any(|w| SHAPE_VERBS.contains(&w.to_lowercase().as_str()))
    })
}

/// Anchor-band retention (cycle 12, SPEC §12.12; see
/// `PackConfig::anchor_retention_floor_ratio`): every anchor
/// the artefact names keeps at least one packed fact. Anchors
/// are the named structured identifiers (state + spec texts)
/// first, then — when configured — the next-task anchors.
/// For an anchor with no packed fact matching it, retain its
/// best-scoring candidate at or above the retention floor,
/// exempt from the relative/marginal floors that dropped the
/// whole band; make budget room by evicting the lowest
/// gain-per-token packed facts that are neither the top fact
/// nor a sole anchor representative. A pack needing no
/// retention is returned byte-identical.
///
/// Shape-fact retention (cycle 14, SPEC §12.14; see
/// `PackConfig::anchor_shape_retention`) adds a second
/// requirement per named anchor: when a candidate fact states
/// the anchor's return shape (`is_shape_fact`) at or above
/// the shape floor, one such fact is packed — even when the
/// band requirement is already met by a signature or
/// argument-order fact. Shape facts already packed, and ones
/// retained here, are protected from eviction by later
/// retentions: evicting the shape fact to retain another
/// anchor's band would reopen the gap this rule closes.
fn retain_anchor_bands<T: Tokenizer>(
    store: &Store,
    tokenizer: &T,
    request: &RepackRequest,
    cfg: &PackConfig,
    scored: &[(crate::fact::FactId, f64)],
    base: Pack,
) -> Pack {
    if (cfg.anchor_retention_floor_ratio <= 0.0 && !cfg.anchor_shape_retention)
        || scored.is_empty()
        || base.facts.is_empty()
    {
        return base;
    }
    let top = scored.iter().map(|(_, s)| *s).fold(0.0f64, f64::max);
    let floor = top * cfg.anchor_retention_floor_ratio;
    let shape_floor = top * cfg.anchor_shape_retention_floor_ratio;
    let mut anchors = request.state_anchor_texts();
    let named_count = anchors.len();
    if cfg.anchor_retention_next_task || cfg.anchor_shape_retention_next_task {
        for a in request.next_task_anchor_texts() {
            if !anchors.contains(&a) {
                anchors.push(a);
            }
        }
    }
    if anchors.is_empty() {
        return base;
    }
    // Which anchors each candidate matches, computed once.
    let matches: std::collections::HashMap<crate::fact::FactId, Vec<usize>> = scored
        .iter()
        .filter_map(|(id, _)| {
            store.get(*id).map(|f| {
                (
                    *id,
                    anchors
                        .iter()
                        .enumerate()
                        .filter(|(_, a)| {
                            fact_matches_anchor_texts(
                                tokenizer,
                                f,
                                std::slice::from_ref(a),
                            )
                        })
                        .map(|(i, _)| i)
                        .collect::<Vec<usize>>(),
                )
            })
        })
        .collect();
    let shape: std::collections::HashSet<crate::fact::FactId> = if cfg.anchor_shape_retention {
        scored
            .iter()
            .map(|(id, _)| *id)
            .filter(|id| is_shape_fact(store, tokenizer, *id))
            .collect()
    } else {
        std::collections::HashSet::new()
    };
    let score_of: std::collections::HashMap<crate::fact::FactId, f64> =
        scored.iter().copied().collect();
    let dedupe_titles =
        cfg.serialize_fact_titles && crate::serialize::title_dedupe_enabled(store.len());
    let title_prefix_len: std::collections::HashMap<crate::fact::FactId, usize> =
        if cfg.serialize_fact_titles {
            scored
                .iter()
                .map(|(id, _)| *id)
                .chain(base.facts.iter().copied())
                .filter_map(|id| {
                    let f = store.get(id)?;
                    let len = crate::serialize::title_prefix(f, tokenizer)
                        .map(|p| tokenizer.encode_text(&p).len())
                        .unwrap_or(0);
                    Some((id, len))
                })
                .collect()
        } else {
            std::collections::HashMap::new()
        };
    let pack_cost = |pack_facts: &[crate::fact::FactId]| -> usize {
        let mut total = 0usize;
        let mut seen_titles: std::collections::HashSet<&str> = std::collections::HashSet::new();
        for id in pack_facts {
            let Some(f) = store.get(*id) else {
                total += 1;
                continue;
            };
            total += f.token_len() + 1;
            if cfg.serialize_fact_titles {
                let extra = title_prefix_len.get(id).copied().unwrap_or(0);
                if extra > 0 {
                    let title = f.source.title.as_deref().unwrap_or("");
                    if !dedupe_titles || seen_titles.insert(title) {
                        total += extra;
                    }
                }
            }
        }
        total
    };
    let eviction_cost = |id: &crate::fact::FactId, pack_facts: &[crate::fact::FactId]| -> usize {
        let Some(f) = store.get(*id) else {
            return 1;
        };
        let mut c = f.token_len() + 1;
        if cfg.serialize_fact_titles {
            let extra = title_prefix_len.get(id).copied().unwrap_or(0);
            if extra > 0 {
                let charge_title = if !dedupe_titles {
                    true
                } else {
                    let title = f.source.title.as_deref().unwrap_or("");
                    pack_facts
                        .iter()
                        .filter(|other| {
                            *other != id
                                && store.get(**other).is_some_and(|of| {
                                    of.source.title.as_deref().unwrap_or("") == title
                                        && title_prefix_len.get(other).copied().unwrap_or(0) > 0
                                })
                        })
                        .count()
                        == 0
                };
                if charge_title {
                    c += extra;
                }
            }
        }
        c.max(1)
    };
    let mut facts: Vec<crate::fact::FactId> = base.facts.clone();
    let mut used = pack_cost(&facts);
    let mut changed = false;
    // Rival reference: identifiers the base pack and the named
    // anchors already establish, plus each retained fact's.
    let mut reference: Vec<String> = request.state_anchor_texts();
    for id in &facts {
        for ident in fact_identifiers(store, tokenizer, *id) {
            if !reference.contains(&ident) {
                reference.push(ident);
            }
        }
    }
    // Shape facts of eligible anchors already in the pack are
    // never evicted to make room for a retention.
    let shape_eligible = |ai: usize| {
        ai < named_count || cfg.anchor_shape_retention_next_task
    };
    let mut protected: std::collections::HashSet<crate::fact::FactId> = facts
        .iter()
        .copied()
        .filter(|id| {
            shape.contains(id)
                && matches
                    .get(id)
                    .is_some_and(|m| m.iter().any(|ai| shape_eligible(*ai)))
        })
        .collect();
    // Retain one candidate: make budget room by evicting band
    // duplicates, lowest gain/token first, never the
    // top-scored fact, never a sole anchor representative,
    // never a protected shape fact. Returns whether the
    // candidate was packed.
    let retain_one = |best: crate::fact::FactId,
                          facts: &mut Vec<crate::fact::FactId>,
                          used: &mut usize,
                          changed: &mut bool,
                          reference: &mut Vec<String>,
                          protected: &std::collections::HashSet<crate::fact::FactId>|
     -> bool {
        let top_id = *facts
            .iter()
            .max_by(|a, b| {
                score_of[a]
                    .partial_cmp(&score_of[b])
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .expect("base pack non-empty");
        let mut trial_facts = facts.clone();
        let mut trial_with_best = trial_facts.clone();
        trial_with_best.push(best);
        while pack_cost(&trial_with_best) > cfg.budget_tokens {
            let sole: std::collections::HashSet<crate::fact::FactId> = (0..anchors.len())
                .filter_map(|i| {
                    let reps: Vec<crate::fact::FactId> = trial_facts
                        .iter()
                        .copied()
                        .filter(|id| {
                            matches.get(id).is_some_and(|m| m.contains(&i))
                        })
                        .collect();
                    if reps.len() == 1 {
                        Some(reps[0])
                    } else {
                        None
                    }
                })
                .collect();
            let evict = trial_facts
                .iter()
                .copied()
                .filter(|id| {
                    *id != top_id && !sole.contains(id) && !protected.contains(id)
                })
                .min_by(|a, b| {
                    (score_of[a] / eviction_cost(a, &trial_facts) as f64)
                        .partial_cmp(&(score_of[b] / eviction_cost(b, &trial_facts) as f64))
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then(b.cmp(a))
                });
            let Some(evict) = evict else { break };
            trial_facts.retain(|id| *id != evict);
            trial_with_best.retain(|id| *id != evict);
        }
        let final_used = pack_cost(&trial_with_best);
        if final_used <= cfg.budget_tokens {
            *facts = trial_with_best;
            *used = final_used;
            *changed = true;
            for ident in fact_identifiers(store, tokenizer, best) {
                if !reference.contains(&ident) {
                    reference.push(ident);
                }
            }
            true
        } else {
            false
        }
    };
    // The anchor's best candidate at or above `min_score`
    // matching `ai` (and, when `shape_only`, stating its
    // return shape) that introduces no rival identifier.
    let best_candidate = |ai: usize,
                          min_score: f64,
                          shape_only: bool,
                          facts: &[crate::fact::FactId],
                          reference: &[String]|
     -> Option<crate::fact::FactId> {
        let mut ranked: Vec<(crate::fact::FactId, f64)> = scored
            .iter()
            .copied()
            .filter(|(id, s)| {
                *s >= min_score
                    && !facts.contains(id)
                    && (!shape_only || shape.contains(id))
                    && matches.get(id).is_some_and(|m| m.contains(&ai))
            })
            .collect();
        ranked.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.0.cmp(&b.0))
        });
        ranked.iter().map(|(id, _)| *id).find(|id| {
            !introduces_rival(&fact_identifiers(store, tokenizer, *id), reference)
        })
    };
    for ai in 0..anchors.len() {
        // Band requirement (cycle 12): at least one fact.
        // Next-task anchors join only when configured; the
        // anchor list may also carry them for shape retention.
        let band_eligible = ai < named_count || cfg.anchor_retention_next_task;
        if band_eligible
            && cfg.anchor_retention_floor_ratio > 0.0
            && !facts
                .iter()
                .any(|id| matches.get(id).is_some_and(|m| m.contains(&ai)))
        {
            if let Some(best) = best_candidate(ai, floor, false, &facts, &reference) {
                retain_one(
                    best,
                    &mut facts,
                    &mut used,
                    &mut changed,
                    &mut reference,
                    &protected,
                );
            }
        }
        // Shape requirement (cycle 14): the anchor's
        // return-shape fact, when a candidate states one.
        if cfg.anchor_shape_retention
            && shape_eligible(ai)
            && !facts.iter().any(|id| {
                shape.contains(id)
                    && matches.get(id).is_some_and(|m| m.contains(&ai))
            })
        {
            if let Some(best) =
                best_candidate(ai, shape_floor, true, &facts, &reference)
            {
                if retain_one(
                    best,
                    &mut facts,
                    &mut used,
                    &mut changed,
                    &mut reference,
                    &protected,
                ) {
                    protected.insert(best);
                }
            }
        }
    }
    if !changed {
        return base;
    }
    Pack {
        facts: order_facts(store, &score_of, &facts),
        total_tokens: used,
    }
}

/// Run one checkpoint repack: build the deterministic query from the
/// request, retrieve with anchor weighting (whole state identifiers
/// as anchors), bridge-expand one specificity-scored round, and
/// pack under `cfg` — relevance gate included. Returns an empty
/// pack when nothing in the store is actually related to the
/// request plus current state.
pub fn repack<T: Tokenizer>(
    store: &Store,
    index: &Index,
    tokenizer: &T,
    request: &RepackRequest,
    cfg: &PackConfig,
) -> Pack {
    let _snapshot = store.snapshot();
    let query = request.query_text();
    let query_tokens = tokenizer.encode_text(&query);
    let (scored, _seeds) = candidates_for_query(
        store,
        index,
        tokenizer,
        &query,
        &request.anchor_texts(),
        64,
    );
    let base = repack_base(store, index, tokenizer, request, cfg, &query_tokens, &scored);
    retain_anchor_bands(store, tokenizer, request, cfg, &scored, base)
}

/// The repack pack before anchor-band retention: the ordinary
/// pack, with the stage-boundary budget reserve when it
/// applies.
fn repack_base<T: Tokenizer>(
    store: &Store,
    index: &Index,
    tokenizer: &T,
    request: &RepackRequest,
    cfg: &PackConfig,
    query_tokens: &[crate::fact::TokenId],
    scored: &[(crate::fact::FactId, f64)],
) -> Pack {
    // Stage-boundary budget reserve (cycle 9, SPEC §12.9): a
    // stage-2 pack serves two evidence sources — the previous
    // stage's state/error band and the next task's new spec —
    // and one greedy over one budget lets the older, louder band
    // spend the whole budget first (multi-read: the ZV-114 lane
    // band filled 244 of 250 tokens; the qv_read signature fact
    // sat at 0.532x top under the 0.55 relative floor and its
    // width fact above the floor was cut by exhaustion). Reserve
    // a fixed fraction of the budget for candidates anchored by
    // the next task but by no state/spec identifier — new-spec
    // evidence only — above a lower relative floor, then fill
    // the rest of the budget from everything else under the
    // ordinary floors (kept absolute against the global top
    // score, so the second phase is the pre-reserve pack minus
    // the reserve's spend). Error/turn checkpoints have no new
    // spec item to reserve for and pack exactly as before.
    let reserve_fraction = cfg.next_task_reserve_fraction;
    if request.checkpoint != Checkpoint::StageBoundary
        || reserve_fraction <= 0.0
        || request.next_task.is_none()
        || scored.is_empty()
    {
        return pack(store, index, tokenizer, query_tokens, scored, cfg);
    }
    let top = scored.iter().map(|(_, s)| *s).fold(0.0f64, f64::max);
    let state_anchors = request.state_anchor_texts();
    let next_anchors = request.next_task_anchor_texts();
    let reserve_floor = top * cfg.next_task_reserve_floor_ratio;
    // Rival reference for the at-risk reserve: the named
    // anchors plus identifiers of candidates that clear the
    // ordinary floor (the safe band the rest phase packs).
    let reserve_reference: Vec<String> = if cfg.next_task_reserve_at_risk_only {
        let mut reference = state_anchors.clone();
        for (id, s) in scored {
            if cfg.min_relative_score <= 0.0 || *s >= top * cfg.min_relative_score {
                for ident in fact_identifiers(store, tokenizer, *id) {
                    if !reference.contains(&ident) {
                        reference.push(ident);
                    }
                }
            }
        }
        reference
    } else {
        Vec::new()
    };
    let reserved: Vec<(crate::fact::FactId, f64)> = scored
        .iter()
        .copied()
        .filter(|(id, s)| {
            *s >= reserve_floor
                // Cycle 12 (SPEC §12.12): optionally spend the
                // reserve only on at-risk candidates, below the
                // ordinary relative floor — the ones the
                // ordinary pack would drop. Safe new-spec facts
                // are packed by the rest phase anyway; letting
                // them pre-spend the reserve starves exactly
                // the at-risk shape facts the reserve exists
                // for.
                && (!cfg.next_task_reserve_at_risk_only
                    || cfg.min_relative_score <= 0.0
                    || *s < top * cfg.min_relative_score)
                && (!cfg.next_task_reserve_at_risk_only
                    || !introduces_rival(
                        &fact_identifiers(store, tokenizer, *id),
                        &reserve_reference,
                    ))
                && store.get(*id).is_some_and(|f| {
                    fact_matches_anchor_texts(tokenizer, f, &next_anchors)
                        && !fact_matches_anchor_texts(tokenizer, f, &state_anchors)
                })
        })
        .collect();
    if reserved.is_empty() {
        return pack(store, index, tokenizer, query_tokens, scored, cfg);
    }
    let reserve_budget =
        ((cfg.budget_tokens as f64) * reserve_fraction.clamp(0.0, 1.0)).round() as usize;
    let reserve_cfg = PackConfig {
        budget_tokens: reserve_budget,
        // The reserve floor was applied absolutely above; the
        // phase pack must not re-floor against its own top.
        min_relative_score: 0.0,
        min_marginal_gain_ratio: 0.0,
        ..*cfg
    };
    let reserve_pack = pack(store, index, tokenizer, query_tokens, &reserved, &reserve_cfg);
    if reserve_pack.facts.is_empty() {
        return pack(store, index, tokenizer, query_tokens, scored, cfg);
    }
    let rest: Vec<(crate::fact::FactId, f64)> = scored
        .iter()
        .copied()
        .filter(|(id, s)| {
            !reserve_pack.facts.contains(id)
                && (cfg.min_relative_score <= 0.0 || *s >= top * cfg.min_relative_score)
        })
        .collect();
    let rest_top = rest.iter().map(|(_, s)| *s).fold(0.0f64, f64::max);
    let rest_cfg = PackConfig {
        budget_tokens: cfg.budget_tokens.saturating_sub(reserve_pack.total_tokens),
        min_relative_score: 0.0,
        // Keep the marginal-gain floor absolute against the
        // global top, not the rest phase's own top.
        min_marginal_gain_ratio: if rest_top > 0.0 {
            cfg.min_marginal_gain_ratio * top / rest_top
        } else {
            0.0
        },
        ..*cfg
    };
    let rest_pack = pack(store, index, tokenizer, query_tokens, &rest, &rest_cfg);
    let score_of: std::collections::HashMap<crate::fact::FactId, f64> =
        scored.iter().copied().collect();
    let merged: Vec<crate::fact::FactId> = reserve_pack
        .facts
        .iter()
        .chain(rest_pack.facts.iter())
        .copied()
        .collect();
    Pack {
        facts: order_facts(store, &score_of, &merged),
        total_tokens: reserve_pack.total_tokens + rest_pack.total_tokens,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extract_keys_snake_case_whole_and_parts() {
        let keys = extract_keys("if check_aabb_collision(player, enemy) { hit(); }");
        assert_eq!(
            keys,
            vec![
                "check_aabb_collision",
                "check",
                "aabb",
                "collision",
                "player",
                "enemy",
                "hit"
            ]
        );
    }

    #[test]
    fn extract_keys_camel_and_pascal() {
        let keys = extract_keys("let v = velocityY + maxFallSpeed;");
        assert!(keys.contains(&"velocityY".to_string()));
        assert!(keys.contains(&"velocityy".to_string()));
        assert!(keys.contains(&"velocity".to_string()));
        assert!(keys.contains(&"maxFallSpeed".to_string()));
        assert!(keys.contains(&"max".to_string()));
        assert!(keys.contains(&"Fall".to_string()));
        assert!(keys.contains(&"fall".to_string()));
        assert!(keys.contains(&"Speed".to_string()));
        // "let" is a keyword, "v" is too short: neither is a key.
        assert!(!keys.contains(&"let".to_string()));
        assert!(!keys.contains(&"v".to_string()));
    }

    #[test]
    fn extract_keys_error_codes_and_keywords() {
        let keys = extract_keys("error[E0382]: borrow of moved value: `velocity_y`");
        assert!(keys.contains(&"E0382".to_string()));
        assert!(keys.contains(&"e0382".to_string()));
        assert!(keys.contains(&"velocity_y".to_string()));
        assert!(keys.contains(&"velocity".to_string()));
        assert!(keys.contains(&"borrow".to_string()));
        // "of" is on the keyword stop list.
        assert!(!keys.contains(&"of".to_string()));
    }

    #[test]
    fn extract_keys_dedup_and_determinism() {
        let text = "spawn_particles(x); spawn_particles(y); take_damage(1);";
        let a = extract_keys(text);
        let b = extract_keys(text);
        assert_eq!(a, b);
        assert_eq!(
            a.iter().filter(|k| *k == "spawn_particles").count(),
            1,
            "keys are deduplicated in first-appearance order"
        );
        assert!(a.contains(&"take_damage".to_string()));
    }

    #[test]
    fn anchor_identifiers_need_internal_structure() {
        // Anchors are structured identifiers only (SPEC §12.5):
        // plain lowercase words are query keys, not anchors.
        let anchors = extract_anchor_identifiers(
            "state = quorvex.qv_prime(99, 4); state = quorvex.qv_fold(value, state, north);              error ZV-209 velocityY solve",
        );
        assert!(anchors.contains(&"qv_prime".to_string()));
        assert!(anchors.contains(&"qv_fold".to_string()));
        assert!(anchors.contains(&"velocityY".to_string()));
        for plain in ["state", "value", "north", "quorvex", "solve", "error"] {
            assert!(
                !anchors.contains(&plain.to_string()),
                "{plain} must not be an anchor"
            );
        }
    }

    #[test]
    fn next_task_words_and_identifiers_anchor() {
        // The stage-2 function is first named in the next task item,
        // in prose (multi-seal shape, SPEC §12.5/§11.7): its content
        // words anchor, function words and pure numbers do not, and
        // a structured identifier named there anchors whole.
        let req = RepackRequest {
            original_request: "Rank the records.".into(),
            state_texts: vec!["ranked = quorvex.qv_rank(records, 1, False)".into()],
            next_task: Some(
                "Seal the packet with a key state primed with seed 42 and 3 rounds,                  then call qv_seal for the tag."
                    .into(),
            ),
            checkpoint: Checkpoint::StageBoundary,
            spec_texts: Vec::new(),
        };
        let anchors = req.anchor_texts();
        for want in ["qv_rank", "qv_seal", "seal", "packet", "primed", "tag"] {
            assert!(anchors.contains(&want.to_string()), "{want} in {anchors:?}");
        }
        for plain in ["the", "with", "42", "3", "then", "for"] {
            assert!(
                !anchors.contains(&plain.to_string()),
                "{plain} must not anchor: {anchors:?}"
            );
        }
    }

    #[test]
    fn query_text_is_request_keys_next_task() {
        let req = RepackRequest {
            original_request: "make a game".to_string(),
            state_texts: vec!["check_aabb_collision(a, b);".to_string()],
            next_task: Some("add enemy damage".to_string()),
            checkpoint: Checkpoint::StageBoundary,
            spec_texts: Vec::new(),
        };
        assert_eq!(
            req.query_text(),
            "make a game check_aabb_collision check aabb collision add enemy damage"
        );
    }

    #[test]
    fn spec_texts_retain_identifiers_the_state_dropped() {
        // Cycle 9 (SPEC §12.9): the broken code is the spec
        // source; a reader attempt that hand-rolls the operation
        // without the library vocabulary must not lose the spec
        // identifiers from the repack query/anchors.
        let req = RepackRequest {
            original_request: "fix solve".into(),
            state_texts: vec!["rem = v % 10; q = v - rem".into()],
            spec_texts: vec!["return quorvex.qv_quantize(v, 3, 10)".into()],
            next_task: Some("fix solve".into()),
            checkpoint: Checkpoint::OnError,
        };
        assert!(req.query_text().contains("qv_quantize"));
        assert!(req.anchor_texts().contains(&"qv_quantize".to_string()));
        // When the state kept the vocabulary, the spec adds
        // nothing: identical query to the no-spec request.
        let kept = RepackRequest {
            state_texts: vec!["return quorvex.qv_quantize(v, 10, 3)".into()],
            ..req.clone()
        };
        let no_spec = RepackRequest {
            spec_texts: Vec::new(),
            ..kept.clone()
        };
        assert_eq!(kept.query_text(), no_spec.query_text());
        assert_eq!(kept.anchor_texts(), no_spec.anchor_texts());
    }

    #[test]
    fn retain_anchor_bands_rolls_back_evictions_when_candidate_cannot_fit() {
        use crate::ingest::{ingest_raw_facts, RawFact};
        use crate::tokenizer::O200kTokenizer;

        let tok = O200kTokenizer::new();
        let mut store = Store::new();
        let mut index = Index::new();
        let raw = |statement: &str| RawFact {
            statement: statement.into(),
            source_span: (0, 0),
            aliases: Vec::new(),
            title: None,
        };
        ingest_raw_facts(
            &mut store,
            &mut index,
            &tok,
            &[
                raw("alpha_fn handles primary input."),
                raw("alpha_fn supports secondary option."),
                raw("beta_fn computes a very long detailed explanation that definitely exceeds the tiny token budget available after retaining the top scored alpha fact in the pack."),
            ],
            "test",
            0,
        );
        let find_fact = |needle: &str| {
            store
                .active_facts()
                .find(|f| tok.decode(&f.block.tokens).contains(needle))
                .expect("expected fact")
                .id
        };
        let f_top = find_fact("primary input");
        let f_evictable = find_fact("secondary option");
        let f_huge_beta = find_fact("beta_fn computes");

        let top_cost = store.get(f_top).unwrap().token_len() + 1;
        let evict_cost = store.get(f_evictable).unwrap().token_len() + 1;
        let huge_cost = store.get(f_huge_beta).unwrap().token_len() + 1;
        // Budget fits top + evictable, but NOT top + huge_beta even if evictable is removed.
        let budget = top_cost + evict_cost;
        assert!(top_cost + huge_cost > budget);

        let scored = vec![(f_top, 10.0), (f_evictable, 5.0), (f_huge_beta, 4.0)];
        let base = Pack {
            facts: vec![f_top, f_evictable],
            total_tokens: budget,
        };
        let req = RepackRequest {
            original_request: "use alpha_fn and beta_fn".into(),
            state_texts: vec!["alpha_fn(); beta_fn();".into()],
            next_task: None,
            checkpoint: Checkpoint::StageBoundary,
            spec_texts: Vec::new(),
        };
        let cfg = PackConfig {
            budget_tokens: budget,
            anchor_retention_floor_ratio: 0.1,
            serialize_fact_titles: false,
            ..PackConfig::default()
        };

        let out = retain_anchor_bands(&store, &tok, &req, &cfg, &scored, base);
        // Because f_huge_beta could not fit, f_evictable must be rolled back (not lost).
        assert_eq!(out.facts.len(), 2);
        assert!(out.facts.contains(&f_top));
        assert!(out.facts.contains(&f_evictable));
        assert_eq!(out.total_tokens, budget);
    }

    #[test]
    fn retain_anchor_bands_respects_budget_with_duplicate_titles() {
        use crate::ingest::{ingest_raw_facts, RawFact};
        use crate::tokenizer::O200kTokenizer;

        let tok = O200kTokenizer::new();
        let mut store = Store::new();
        let mut index = Index::new();
        let shared_title = "VeryLongSharedDocumentTitleForBudgetAccountingTest".to_string();
        let raw = |statement: &str| RawFact {
            statement: statement.into(),
            source_span: (0, 0),
            aliases: Vec::new(),
            title: Some(shared_title.clone()),
        };
        ingest_raw_facts(
            &mut store,
            &mut index,
            &tok,
            &[
                raw("alpha_fn handles primary input."),
                raw("alpha_fn note one."),
                raw("alpha_fn note two."),
                raw("beta_fn handles output."),
            ],
            "test",
            0,
        );
        let find_fact = |needle: &str| {
            store
                .active_facts()
                .find(|f| tok.decode(&f.block.tokens).contains(needle))
                .expect("expected fact")
                .id
        };
        let f0 = find_fact("primary input");
        let f1 = find_fact("note one");
        let f2 = find_fact("note two");
        let f3 = find_fact("beta_fn handles");
        let scored = vec![(f0, 10.0), (f1, 6.0), (f2, 5.0), (f3, 4.0)];

        // Compute true starting cost via base pack with a tight budget forcing eviction.
        let req = RepackRequest {
            original_request: "use alpha_fn and beta_fn".into(),
            state_texts: vec!["alpha_fn(); beta_fn();".into()],
            next_task: None,
            checkpoint: Checkpoint::StageBoundary,
            spec_texts: Vec::new(),
        };
        let cfg = PackConfig {
            budget_tokens: 45,
            anchor_retention_floor_ratio: 0.1,
            serialize_fact_titles: true,
            ..PackConfig::default()
        };
        let base = Pack {
            facts: vec![f0, f1, f2],
            total_tokens: 40,
        };
        let out = retain_anchor_bands(&store, &tok, &req, &cfg, &scored, base);
        assert!(out.total_tokens <= cfg.budget_tokens);
    }
}

pub mod reflex;
pub mod chase_dp;
pub mod modal_packer;
pub mod kv_delta;
