//! Deterministic retrieval: surprisal scoring and bridge expansion.
//!
//! Identical inputs produce identical candidate rankings: scores are
//! sorted by (score descending, fact id ascending), never by hash order
//! or floating-point noise from iteration order.

use crate::fact::{Fact, FactId, FactKind, TokenId};
use crate::index::Index;
use crate::store::Store;
use crate::tokenizer::Tokenizer;

/// Weight multiplier per fact kind (typed-term weighting).
pub fn kind_weight(kind: FactKind) -> f64 {
    match kind {
        FactKind::Event => 1.2,
        FactKind::Assertion => 1.0,
        FactKind::Preference => 1.0,
        FactKind::Instruction => 1.1,
    }
}

/// Score one fact against a query in token space: sum of surprisal over
/// shared surface tokens, weighted by fact kind.
pub fn score(index: &Index, fact: &Fact, query_tokens: &[TokenId]) -> f64 {
    let query_set: std::collections::HashSet<TokenId> = query_tokens.iter().copied().collect();
    score_set(index, fact, &query_set)
}

/// [`score`] with the query set precomputed (cycle 20): retrieval
/// scores every candidate fact against one query, and rebuilding
/// the query hash set per fact dominated large-store retrieval.
/// Identical arithmetic.
fn score_set(
    index: &Index,
    fact: &Fact,
    query_set: &std::collections::HashSet<TokenId>,
) -> f64 {
    let mut total = 0.0;
    let mut seen: Vec<TokenId> = Vec::new();
    for &t in &fact.surface_tokens {
        if query_set.contains(&t) && !seen.contains(&t) {
            seen.push(t);
            total += index.surprisal(t);
        }
    }
    total * kind_weight(fact.kind)
}

/// Closed-class English function words (lowercase): articles,
/// pronouns, prepositions, auxiliaries, conjunctions, and
/// interrogatives. A shared token in this class is grammatical
/// glue, not evidence that a fact is about the query. The list is
/// closed-class by design: it does not grow with vocabulary.
pub fn is_function_word(w: &str) -> bool {
    FUNCTION_WORDS.contains(&w)
}

const FUNCTION_WORDS: [&str; 75] = [
    "the", "a", "an", "this", "that", "these", "those", "it", "its", "he", "she", "they", "we",
    "you", "i", "his", "her", "their", "our", "my", "your", "in", "on", "at", "by", "for", "with",
    "from", "to", "of", "and", "but", "or", "if", "when", "while", "as", "after", "before",
    "during", "however", "then", "there", "here", "not", "no", "do", "does", "did", "is", "are",
    "was", "were", "be", "been", "has", "have", "had", "will", "would", "can", "could", "may",
    "might", "must", "shall", "should", "how", "what", "where", "who", "whom", "whose", "why",
    "which",
];

/// Closed-class Japanese function tokens: particles, sentence-final
/// particles, and orthographic fragments (middle dot, long-vowel
/// mark, small tsu) that o200k emits as standalone tokens. The
/// Japanese counterpart of [`FUNCTION_WORDS`]: the CJK script rule
/// in [`is_content_token`] makes every single kana/kanji a content
/// unit, which would count は/の/を — grammatical glue present in
/// nearly every Japanese query and alias surface — as evidence.
/// Measured on the batch-3 alias store (SPEC §11.7): particles
/// appear in the shared-token set of almost every Japanese query,
/// relevant or not, inflating shared counts and content scores on
/// both sides. The list is closed-class by design.
const JA_FUNCTION_TOKENS: [&str; 30] = [
    "は", "が", "を", "に", "の", "へ", "で", "と", "も", "か", "ね", "よ", "や", "わ", "さ",
    "ぞ", "ぜ", "な", "から", "まで", "より", "だけ", "しか", "ほど", "など", "って", "には",
    "では", "・", "ー",
];

/// Whether one token is a *content* token for relevance-gate
/// purposes: its decoded text, trimmed and lowercased, is not a
/// closed-class function word, and either has at least two
/// characters or is a single CJK character.
///
/// This is the gate's defence against single-token accidents: a
/// one-character Latin token (" I", " a") can be arbitrarily rare
/// in a store — and so carry maximal surprisal — without making
/// any fact about the query. Function words fail the same way at
/// any length (" the", " with"). A tokenizer binding whose
/// encoding is not invertible (the naive test tokenizer) decodes
/// to placeholders of length >= 2 that are not function words, so
/// every token counts as content there and the gate reduces to
/// its pre-existing score-only behaviour on synthetic corpora.
///
/// The CJK exception (SPEC §11.7): o200k tokenizes many Japanese
/// words into single kana/kanji tokens (ドイツ -> ド/イ/ツ,
/// オリッサ -> オ/リ/ッ/サ), so a length floor discards exactly
/// the tokens a Japanese query shares with an alias surface. A
/// single CJK character is a content unit in a way a single Latin
/// letter is not; script, not length, is the mechanical line.
pub fn is_content_token<T: Tokenizer>(tokenizer: &T, token: TokenId) -> bool {
    let text = tokenizer.decode(&[token]);
    let word = text.trim().to_lowercase();
    if FUNCTION_WORDS.contains(&word.as_str()) || JA_FUNCTION_TOKENS.contains(&word.as_str()) {
        return false;
    }
    if !word.chars().any(char::is_alphanumeric) {
        return false;
    }
    let mut chars = word.chars();
    match (chars.next(), chars.next()) {
        (Some(_), Some(_)) => true,
        (Some(c), None) => is_cjk_char(c),
        _ => false,
    }
}

/// Whether a character is in a CJK script range (Hiragana,
/// Katakana, Han ideographs incl. extensions and compatibility).
fn is_cjk_char(c: char) -> bool {
    matches!(c,
        '\u{3040}'..='\u{30FF}'
        | '\u{3400}'..='\u{4DBF}'
        | '\u{4E00}'..='\u{9FFF}'
        | '\u{F900}'..='\u{FAFF}')
}

/// The subset of query tokens that are content tokens (see
/// [`is_content_token`]). Classify once per query, not once per fact.
pub fn content_query_tokens<T: Tokenizer>(
    tokenizer: &T,
    query_tokens: &[TokenId],
) -> std::collections::HashSet<TokenId> {
    query_tokens
        .iter()
        .copied()
        .filter(|&t| is_content_token(tokenizer, t))
        .collect()
}

/// Score one fact against a query counting only content tokens:
/// sum of surprisal over shared tokens that are in `content_query`,
/// weighted by fact kind. This is the relevance gate's evidence
/// measure (SPEC §8.2): a fact whose entire overlap with the query
/// is function words and one-character tokens scores 0 here,
/// however high its full [`score`] is.
pub fn content_score(
    index: &Index,
    fact: &Fact,
    content_query: &std::collections::HashSet<TokenId>,
) -> f64 {
    let mut total = 0.0;
    let mut seen = std::collections::HashSet::new();
    for &t in &fact.surface_tokens {
        if content_query.contains(&t) && seen.insert(t) {
            total += index.surprisal(t);
        }
    }
    total * kind_weight(fact.kind)
}

/// Interrogative-to-property correspondence (SPEC §11.7, cycle 4):
/// closed classes of Japanese interrogative / relation-class
/// expressions, each mapped to the structured property ids whose
/// values are of the answer type the expression asks for. A
/// relevant Japanese query often names no registered predicate
/// word — フランスの言語は？ (the registered word is 公用語),
/// パリはどこにある？, アインシュタインが亡くなったのはいつ？,
/// ウィキペディアは誰が作った？ — and the cycle-3 predicate-word
/// gate emptied its pack (measured 0/22 packs on the
/// predicate-word-less relevant set, `examples/japanese_gate.rs`).
/// The interrogative still carries relation evidence, at the
/// answer-type level: どこ asks for a place-valued relation, いつ
/// for a date-valued one, 誰 for a person-valued one, 何語/言語 for
/// the language relation. The table is the whole rule — patterns
/// are closed-class expressions, property ids are grouped by
/// value type, and nothing is keyed to an individual query or
/// entity. Deliberately absent: bare 何 (何がいい/何を食べればいい
/// are advice shapes, not relation questions), どう (procedure),
/// and 何人 (count vs nationality is ambiguous). English rows
/// exist for the pack's predicate-evidence exemption, not the
/// gate: the English gate has no predicate-word condition and
/// the English predicate-less control set packs 6/6 without an
/// interrogative route (measured, cycle 4), but "Where is
/// Paris?" still needs its gold fact marked as relation
/// evidence or per-entity volume rules close on the Paris band
/// before reaching it.
const INTERROGATIVE_PROPERTIES: &[(&[&str], &[&str])] = &[
    // Place-valued: place of birth/death, capital, located in,
    // country, headquarters location, country of origin.
    (
        &["どこ", "どちら", "どの場所"],
        &["P19", "P20", "P36", "P131", "P17", "P159", "P495"],
    ),
    // Date-valued: date of birth/death, inception, publication.
    (
        &["いつ", "何月何日", "何年に", "何年の"],
        &["P569", "P570", "P571", "P577"],
    ),
    // Person-valued: author, creator.
    (&["誰", "だれ", "どなた"], &["P50", "P170"]),
    // Language: official language. 言語 is the hypernym of the
    // registered 公用語, the relation-class noun a query uses when
    // it does not name the property label itself.
    (&["何語", "言語"], &["P37"]),
    // Occupation asked as activity, without 職業/仕事.
    (&["何をしていた", "何をしている"], &["P106"]),
    // Country of a person: citizenship, country.
    (&["どこの国", "どこの出身"], &["P27", "P17", "P19"]),
    // English counterparts. The English gate needs no
    // interrogative route (measured 6/6 packs without one), but
    // the same answer-type evidence marks predicate-evidence
    // facts for the pack's volume rules (cycle 4): "Where is
    // Paris?" names no frame word of "Paris is located in
    // France", so without this row the gold fact is an
    // indistinguishable band member and any per-entity volume
    // rule can close on the band before reaching it.
    (
        &["where"],
        &["P19", "P20", "P36", "P131", "P17", "P159", "P495"],
    ),
    (&["when"], &["P569", "P570", "P571", "P577"]),
    (&["who"], &["P50", "P170"]),
    (&["language"], &["P37"]),
    (&["for a living"], &["P106"]),
    (&["which country", "what country"], &["P27", "P17", "P131"]),
];

/// Property ids whose answer type matches an interrogative
/// expression in `query_text` (see `INTERROGATIVE_PROPERTIES`).
/// Empty when the query carries no mapped expression.
fn contains_ascii_phrase(haystack: &str, needle: &str) -> bool {
    let h = haystack.as_bytes();
    let n = needle.as_bytes();
    if n.is_empty() || n.len() > h.len() {
        return false;
    }
    let mut start = 0;
    while let Some(rel) = haystack[start..].find(needle) {
        let idx = start + rel;
        let end = idx + n.len();
        let left_ok = idx == 0 || !h[idx - 1].is_ascii_alphanumeric();
        let right_ok = end == h.len() || !h[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        start = idx + 1;
    }
    false
}

pub fn interrogative_properties(query_text: &str) -> Vec<&'static str> {
    // Lowercased for the English patterns; Japanese patterns are
    // caseless and unaffected.
    let query_text = &query_text.to_lowercase();
    let mut out: Vec<&'static str> = Vec::new();
    for (patterns, properties) in INTERROGATIVE_PROPERTIES {
        if patterns.iter().any(|p| {
            if p.is_ascii() {
                contains_ascii_phrase(query_text, p)
            } else {
                query_text.contains(p)
            }
        }) {
            for id in *properties {
                if !out.contains(id) {
                    out.push(id);
                }
            }
        }
    }
    out
}

/// Gate evidence for one fact against a query: its content score,
/// how many distinct content tokens it shares with the query, and
/// whether any shared content token belongs to one of the fact's
/// typed entities (by token id, or by decoded word matching an
/// entity surface word — BPE boundary effects make the first token
/// of a surface differ between standalone and in-context encoding,
/// so both routes are checked).
#[derive(Clone, Copy, Debug)]
pub struct GateEvidence {
    pub content_score: f64,
    pub shared_content: usize,
    pub entity_shared: bool,
    /// Whether the fact carries registered predicate surfaces in a
    /// CJK script (see `Fact::predicate_token_seqs`), so the
    /// predicate-word evidence condition applies to it for a CJK
    /// query. Facts without registered predicate structure are
    /// judged by token evidence alone, as before.
    pub predicate_applicable: bool,
    /// Whether one of the fact's registered predicate words occurs
    /// in the query as a whole token sequence （首都 in
    /// フランスの首都は？, 生まれ in 生まれた). Whole-word, not
    /// fragment: single shared kana from a predicate label
    /// （ター from クリエイター in a guitar how-to) are the
    /// Japanese form of the §8.2 single-token accident.
    pub predicate_word_shared: bool,
    /// Whether the fact's registered property id is one the
    /// query's interrogative expression asks for (see
    /// [`interrogative_properties`]): relation evidence at the
    /// answer-type level, for queries naming no predicate word.
    pub interrogative_shared: bool,
    /// Whether a whole registered alias of one of the fact's
    /// entities occurs in the query as a contiguous token
    /// sequence （フランス in フランスの言語は？, 自由の女神像 in
    /// 自由の女神像は誰が作った？). Stronger than `entity_shared`,
    /// which fires on a single shared alias token: the
    /// interrogative route requires it because answer-type
    /// evidence is weaker than a named predicate word, and the
    /// measured leak shape — 近くのコンビニはどこにある？, where
    /// コンビニ is a fragment of a registered alias
    /// （コンビニエンスストア) but no whole alias — must stay
    /// blocked. Aliases shorter than two characters do not count.
    pub whole_entity_shared: bool,
}

/// Compute the gate evidence for one fact (see [`GateEvidence`]).
/// `query_tokens` is the full query token sequence, needed for the
/// whole-word predicate match.
/// Whether `needle` occurs in `haystack` (both already
/// lowercased) at a word boundary: flanked by non-alphanumeric
/// characters or the string ends, so "paris" does not match
/// inside "parish" and "napoleon" matches in "...country
/// napoleon is...".
pub(crate) fn contains_at_word_boundary(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    let mut start = 0usize;
    while let Some(pos) = haystack[start..].find(needle) {
        let begin = start + pos;
        let end = begin + needle.len();
        let before_ok = haystack[..begin]
            .chars()
            .next_back()
            .map(|c| !c.is_alphanumeric())
            .unwrap_or(true);
        let after_ok = haystack[end..]
            .chars()
            .next()
            .map(|c| !c.is_alphanumeric())
            .unwrap_or(true);
        if before_ok && after_ok {
            return true;
        }
        start = begin + needle.chars().next().map(|c| c.len_utf8()).unwrap_or(1);
    }
    false
}

pub fn gate_evidence<T: Tokenizer>(
    index: &Index,
    fact: &Fact,
    content_query: &std::collections::HashSet<TokenId>,
    query_tokens: &[TokenId],
    tokenizer: &T,
) -> GateEvidence {
    let mut total = 0.0;
    let mut seen = std::collections::HashSet::new();
    let mut shared: Vec<TokenId> = Vec::new();
    for &t in &fact.surface_tokens {
        // Folded word forms are ranking normalisation, not gate
        // evidence (see Fact::folded_tokens), unless the same
        // token also occurs naturally in the block.
        if fact.folded_tokens.contains(&t) && !fact.block.tokens.contains(&t) {
            continue;
        }
        if content_query.contains(&t) && seen.insert(t) {
            total += index.surprisal(t);
            shared.push(t);
        }
    }
    let entity_ids: std::collections::HashSet<TokenId> = fact
        .entities
        .iter()
        .flat_map(|e| e.token_ids.iter().copied())
        .collect();
    let entity_words: std::collections::HashSet<String> = fact
        .entities
        .iter()
        .flat_map(|e| {
            e.surface
                .to_lowercase()
                .split_whitespace()
                .map(|w| {
                    w.trim_matches(|c: char| !c.is_alphanumeric())
                        .to_string()
                })
                .collect::<Vec<_>>()
        })
        .collect();
    // BPE boundary: a sentence-initial entity in the fact
    // ("Napoleon is a citizen of France.") tokenizes differently
    // from the same name mid-query ("...country Napoleon is a
    // citizen of?"), so no token is shared although the query
    // names the entity whole — measured, that emptied the pack
    // for the Napoleon two-hop query while its gold fact was the
    // top seed at 48.65 (SPEC §9.5). Anchor matching already
    // handles both forms for ranking; gate evidence checks the
    // decoded query for the entity surface at a word boundary.
    let query_text = tokenizer.decode(query_tokens).to_lowercase();
    let entity_named_in_query = fact.entities.iter().any(|e| {
        let surface = e.surface.to_lowercase();
        surface.chars().count() >= 2
            && !FUNCTION_WORDS.contains(&surface.as_str())
            && contains_at_word_boundary(&query_text, &surface)
    });
    let entity_shared = entity_named_in_query
        || shared.iter().any(|t| {
            entity_ids.contains(t)
                || entity_words.contains(tokenizer.decode(&[*t]).trim().to_lowercase().as_str())
        });
    let predicate_applicable = fact.predicate_token_seqs.iter().any(|seq| {
        seq.iter()
            .any(|t| tokenizer.decode(&[*t]).chars().any(is_cjk_char))
    });
    let predicate_word_shared = fact
        .predicate_token_seqs
        .iter()
        .any(|seq| contains_sequence(query_tokens, seq));
    let interrogative_shared = !fact.predicate_ids.is_empty() && {
        let wanted = interrogative_properties(&tokenizer.decode(query_tokens));
        fact.predicate_ids
            .iter()
            .any(|id| wanted.contains(&id.as_str()))
    };
    let whole_entity_shared = fact
        .entities
        .iter()
        .flat_map(|e| e.alias_token_seqs.iter())
        .any(|seq| {
            contains_sequence(query_tokens, seq)
                && tokenizer.decode(seq).chars().count() >= 2
        });
    GateEvidence {
        content_score: total * kind_weight(fact.kind),
        shared_content: shared.len(),
        entity_shared,
        predicate_applicable,
        predicate_word_shared,
        interrogative_shared,
        whole_entity_shared,
    }
}

/// Whether case-folded word-form surface expansion is in force
/// (cycle 16, SPEC §12.16). On by default;
/// `BABELEA_SURFACE_FOLD=0` disables it for same-binary
/// before/after measurement (with the query-side expansion in
/// [`candidates_for_query`]).
pub fn surface_fold_enabled() -> bool {
    use std::sync::OnceLock;
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| !std::env::var("BABELEA_SURFACE_FOLD").is_ok_and(|v| v == "0"))
}

/// Query tokens minus sub-two-character non-CJK tokens
/// (cycle 62; see the filter in
/// [`candidates_for_query_params`]). A single CJK character
/// is a content unit (see [`is_content_token`]) and stays.
fn drop_short_tokens<T: Tokenizer>(tokenizer: &T, query_tokens: &[TokenId]) -> Vec<TokenId> {
    query_tokens
        .iter()
        .copied()
        .filter(|&t| {
            let text = tokenizer.decode(&[t]);
            let word = text.trim();
            let mut chars = word.chars();
            match (chars.next(), chars.next()) {
                (Some(_), Some(_)) => true,
                (Some(c), None) => is_cjk_char(c),
                _ => false,
            }
        })
        .collect()
}

/// Content-only seed scoring mode (cycle 62, SPEC §12.62;
/// see the filter in [`candidates_for_query_params`]). The
/// adopted default is mode 3 (sub-two-character non-CJK
/// drop gated on code-shaped seeds);
/// `BABELEA_CONTENT_SCORE=0` reproduces the pre-cycle-62
/// ranking, `=1` drops every non-content query token and
/// `=2` drops short tokens ungated, the two rejected forms
/// kept for same-binary before/after measurement.
fn content_score_mode() -> u8 {
    use std::sync::OnceLock;
    static MODE: OnceLock<u8> = OnceLock::new();
    *MODE.get_or_init(|| {
        std::env::var("BABELEA_CONTENT_SCORE")
            .ok()
            .and_then(|v| v.parse::<u8>().ok())
            .unwrap_or(3)
    })
}

/// Case-folded word-form tokens of a text: for each ASCII word
/// (split on non-alphanumeric, so identifiers split at `_`), the
/// tokens of `" word"` lowercased. Added to a fact's index
/// surface at write time and to the query token set at read
/// time, so a word matches regardless of the case and BPE
/// boundary form it took in the statement versus the query
/// (sentence-initial "Director" against query "director", a
/// possessive or punctuation-attached form against the bare
/// word). Measured motivation (cycle 16): on long prose
/// sentences, exact BPE-token matching loses to word-level
/// matching by a wide margin (both-supporting-covered 18 vs 30
/// at equal budget), while tf saturation, length normalisation
/// and idf form each move it by ~1 — the loss is token-form
/// mismatch, not scoring shape. Non-ASCII words are excluded:
/// CJK text has no case or word-boundary forms to fold, and
/// its token matching is already calibrated.
pub fn folded_word_tokens<T: Tokenizer>(tokenizer: &T, text: &str) -> Vec<TokenId> {
    folded_word_tokens_excluding(tokenizer, text, &std::collections::HashSet::new())
}

/// [`folded_word_tokens`] skipping words in `exclude` (lowercase).
pub fn folded_word_tokens_excluding<T: Tokenizer>(
    tokenizer: &T,
    text: &str,
    exclude: &std::collections::HashSet<String>,
) -> Vec<TokenId> {
    let mut out: Vec<TokenId> = Vec::new();
    for word in text.split(|c: char| !c.is_alphanumeric()) {
        if word.is_empty() || !word.is_ascii() {
            continue;
        }
        if exclude.contains(&word.to_lowercase()) {
            continue;
        }
        for t in tokenizer.encode_text(&format!(" {}", word.to_lowercase())) {
            if !out.contains(&t) {
                out.push(t);
            }
        }
    }
    out
}

/// Retrieve the top-`k` active facts for a query, deterministically.
pub fn retrieve(
    index: &Index,
    store: &Store,
    query_tokens: &[TokenId],
    k: usize,
) -> Vec<(FactId, f64)> {
    let mut scored: Vec<(FactId, f64)> = index
        .candidates(query_tokens)
        .into_iter()
        .filter_map(|id| store.get(id))
        .filter(|f| f.superseded_by.is_none())
        .map(|f| (f.id, score(index, f, query_tokens)))
        .filter(|(_, s)| *s > 0.0)
        .collect();
    scored.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.0.cmp(&b.0))
    });
    scored.truncate(k);
    scored
}

/// Weight of a full anchor match in [`score_with_anchors`]: an
/// anchor (a query entity, or a whole identifier from checkpoint
/// state) that appears in a fact as an exact token sequence counts
/// its tokens' surprisal this many times instead of once. Measured
/// motivation (SPEC §12.5): without it, a template band of facts
/// sharing only frame words ("the official language of … is",
/// 10.93 on the batch-3 store) scores within a factor ~1.6 of the
/// gold fact that also shares the entity (17.77), and the band's
/// shorter facts win the gain-per-token packing race outright —
/// the gold fact fell out of its own pack. A distractor-library
/// fact sharing only an identifier *part* ("braskel window …",
/// 18.91) likewise sat within a factor 1.7 of the top repack seed.
/// Tripling the anchor's contribution separates both bands from
/// their gold facts by a factor the pack's relative floor can cut
/// (at weight 2 the braskel fact still cleared a 0.5 floor; at 3
/// it does not, and gold-fact retention on both measured surfaces
/// rose — SPEC §12.5).
pub const ANCHOR_WEIGHT: f64 = 3.0;

/// Discount on a bridge fact's introducing seed score in
/// [`expand_bridge_scored`], before the entity-specificity factor:
/// a fact reached through one entity hop is evidence about the
/// query at one remove, so it enters below its seed even when the
/// bridge entity is maximally specific. It must stay above the
/// pack's relative floor (`pack::DEFAULT_MIN_RELATIVE_SCORE`):
/// at 0.5 with a 0.5 floor, specificity (< 1 for any entity
/// mentioned more than once) pushed every bridge fact under the
/// floor and probe bridge recall collapsed 0.562 -> 0.000
/// (measured, SPEC §12.5); the specificity factor is what prices
/// the hop, this discount is only the residual.
pub const BRIDGE_DISCOUNT: f64 = 0.65;

/// Bridge discount in the prose regime or on code-shaped seed
/// surfaces (cycle 42, SPEC §12.42): 0.50 instead of
/// [`BRIDGE_DISCOUNT`]. Diagnosis on the cycle-41 sealed fresh
/// set (56 symptom queries, alone): bridge-only gold 27/56,
/// of which 0 packed — 25 sat below the 0.35 prose floor
/// (median score ratio to top 0.06-0.30 by language, median
/// candidate rank in the hundreds to thousands), so the
/// bridge tail contributes noise facts above the floor, not
/// gold. Raising the discount (0.75/0.85/1.0/1.3) and
/// specificity sharpening (gamma 1.5-3 with renormalised
/// discount) both lowered fresh and in-set reach monotonically
/// (flood). Suppressing to 0.50, chosen on that set and priced
/// on the cycle-42 sealed fresh set: reach unchanged alone
/// (19/56) and full-mix (10/56), in-set full-mix 115 -> 116/168,
/// mean pack tokens -29 alone / -32 full-mix on fresh,
/// HotpotQA
/// small both-covered 20/46/64 -> 20/48/67 at 100/250/500.
/// Typed non-code surfaces keep 0.65: there the bridge fact
/// is the designed second hop and must clear the 0.55 typed
/// floor (probe bridge recall, §12.5). `BABELEA_BRIDGE_DISCOUNT=<f>`
/// overrides the prose/code value for same-binary before/after
/// (0.65 reproduces the pre-cycle-42 rule everywhere).
pub const PROSE_CODE_BRIDGE_DISCOUNT: f64 = 0.50;

fn prose_code_bridge_discount() -> f64 {
    use std::sync::OnceLock;
    static DISCOUNT: OnceLock<f64> = OnceLock::new();
    *DISCOUNT.get_or_init(|| {
        std::env::var("BABELEA_BRIDGE_DISCOUNT")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(PROSE_CODE_BRIDGE_DISCOUNT)
    })
}

/// Bridge-candidate subject-name rescoring on code-shaped seed
/// surfaces (cycle 43, SPEC §12.43): the top
/// [`BRIDGE_SUBJECT_TOPK`] bridge-tail facts by subject-name
/// word overlap with the query (distinct subject words, word
/// surprisal, normalised by the best seed's subject score,
/// capped at 1) are raised to at least
/// `BRIDGE_SUBJECT_ALPHA * ratio * top_seed_score` when that
/// beats their bridge-path score. Diagnosis: bridge-only gold
/// on sealed symptom sets sits deep in the entity-hop flood
/// and its own purpose/BPE/word content does not separate it
/// from sibling APIs (median 93-3,386 tail facts score above
/// it on own word content), but symptom words matching the
/// API's own name components do: alpha 0.65 top-16 raised
/// sealed fresh reach alone 12 -> 13/56 (cycle-41 set) and
/// 19 -> 20/56 (cycle-42 set), full-mix fresh 10 -> 10/56,
/// in-set alone 122 -> 125/168 and full-mix 116 -> 117/168,
/// at mean precision -0.003 alone / -0.002 full-mix in-set.
/// Ungated and alpha-0.80 forms gained more reach on the
/// selection set but flooded full-mix foreign counts and
/// lost confirmation reach; own-word max at alpha 1.0 gained
/// fresh reach but collapsed in-set precision
/// (0.231 -> 0.188 alone). Scoped to code-shaped seeds:
/// unscoped, production precision fell 0.991 -> 0.970 and
/// HotpotQA small both-covered moved 20/48/67 -> 19/49/67.
/// `BABELEA_BRIDGE_SUBJECT_ALPHA=<f>` overrides (0 reproduces
/// the pre-cycle-43 rule).
pub const BRIDGE_SUBJECT_ALPHA: f64 = 0.65;
pub const BRIDGE_SUBJECT_TOPK: usize = 16;

fn bridge_subject_alpha() -> f64 {
    use std::sync::OnceLock;
    static ALPHA: OnceLock<f64> = OnceLock::new();
    *ALPHA.get_or_init(|| {
        std::env::var("BABELEA_BRIDGE_SUBJECT_ALPHA")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(BRIDGE_SUBJECT_ALPHA)
    })
}

/// Seed subject cap (cycle 77, SPEC §12.77): at most this many
/// typed seeds per subject key enter the seed list; the typed
/// retrieval pool widens 4x and lower-ranked seeds of other
/// subjects refill the list to `k`. Seed-diversity axis for
/// the coding-mix tax: in a multi-patch store one subject's
/// fact band (kind/signature/purpose/member facts of a single
/// API) can fill the top-64 seeds, so the gold subject never
/// becomes a seed and reaches the pack only through the
/// bridge tail, if at all. Default 0 = off (byte-identical
/// to cycle 76); `BABELEA_SEED_SUBJECT_CAP=<n>` prices it.
/// Facts without a subject key are never capped. The
/// prose-regime re-retrieval replaces the seed list wholesale
/// and is not capped, so prose surfaces are unchanged. The
/// ungated form priced first destroyed production gold
/// (15/16 -> 7/16 at cap 2: a production subject's fact band
/// is the gold evidence itself), so the cap is gated on
/// code-shaped seeds like the cycle-40/43/62 rules, leaving
/// production unchanged by construction (measured seed code
/// fraction 0.000).
fn seed_subject_cap() -> usize {
    use std::sync::OnceLock;
    static CAP: OnceLock<usize> = OnceLock::new();
    *CAP.get_or_init(|| {
        std::env::var("BABELEA_SEED_SUBJECT_CAP")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(0)
    })
}

fn cap_seeds_by_subject(
    store: &Store,
    scored: Vec<(FactId, f64)>,
    k: usize,
    cap: usize,
) -> Vec<(FactId, f64)> {
    if cap == 0 {
        return scored.into_iter().take(k).collect();
    }
    let mut counts: std::collections::HashMap<String, usize> =
        std::collections::HashMap::new();
    let mut out: Vec<(FactId, f64)> = Vec::new();
    for (id, s) in scored {
        if out.len() >= k {
            break;
        }
        if let Some(subject) = store.get(id).and_then(|f| f.subject.clone()) {
            let n = counts.entry(subject).or_insert(0);
            if *n >= cap {
                continue;
            }
            *n += 1;
        }
        out.push((id, s));
    }
    out
}

/// Subject-name word-overlap score of one fact against the
/// query word hashes: sum of word surprisal over distinct
/// subject words the query also names. The subject key's
/// qualified-name components (`owner::name`, dotted, snake)
/// split on non-alphanumerics, as in [`crate::fact::word_hashes`].
fn subject_word_score(
    index: &Index,
    fact: &Fact,
    qhashes: &std::collections::HashSet<u64>,
) -> f64 {
    let Some(subject) = fact.subject.as_deref() else {
        return 0.0;
    };
    let mut seen: Vec<u64> = Vec::new();
    let mut total = 0.0;
    for word in subject.split(|c: char| !c.is_alphanumeric()) {
        if word.is_empty() || !word.is_ascii() {
            continue;
        }
        let h = crate::fact::fnv1a(word.to_lowercase().as_bytes());
        if qhashes.contains(&h) && !seen.contains(&h) {
            seen.push(h);
            total += index.word_surprisal(h);
        }
    }
    total
}

/// Discount on a derived fact's seed score in
/// [`score_with_anchors`] (cycle 7, SPEC §9.7). A write-time
/// conclusion is second-hand evidence — it restates its
/// premises — and its template mentions the intermediate and
/// conclusion entities mid-sentence, so on a capital query the
/// citizen∘capital conclusions of that country score in the
/// gold fact's band (26.28 against gold 28.48 on batch 3) and
/// fill the pack. The discount prices the derivation hop in
/// the same currency as [`BRIDGE_DISCOUNT`] prices the bridge
/// hop: a direct fact outranks a conclusion restating it,
/// while a conclusion that uniquely matches the query (the
/// two-hop answer facts) still leads its pack. Calibration
/// (with anchor parity and subject-scoped exemption): the
/// plateau is 0.65–0.75 (production average 185–186 tok,
/// capital average 187–191 tok, every gold set unchanged);
/// at 0.60 a two-hop answer falls under the relative floor
/// (reach 19/20) and at 0.50 most do (4/20), because the
/// answer fact's undiscounted score is near the top score and
/// the floor is 0.55 of it — the discount must stay above the
/// floor with margin. 0.70 is the plateau's centre.
/// `BABELEA_DERIVED_DISCOUNT=<f>` overrides it for same-binary
/// before/after measurement (1.0 reproduces cycle-6 ranking).
pub const DERIVED_SCORE_DISCOUNT: f64 = 0.70;

fn derived_score_discount() -> f64 {
    use std::sync::OnceLock;
    static DISCOUNT: OnceLock<f64> = OnceLock::new();
    *DISCOUNT.get_or_init(|| {
        std::env::var("BABELEA_DERIVED_DISCOUNT")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(DERIVED_SCORE_DISCOUNT)
    })
}

/// Whether `needle` occurs as a contiguous subsequence of `haystack`.
pub(crate) fn contains_sequence(haystack: &[TokenId], needle: &[TokenId]) -> bool {
    !needle.is_empty()
        && needle.len() <= haystack.len()
        && haystack.windows(needle.len()).any(|w| w == needle)
}

/// Score one fact against a query with anchor weighting: the plain
/// [`score`], plus, for each anchor that matches the fact
/// structurally, an extra `(ANCHOR_WEIGHT - 1)` times the anchor
/// tokens' surprisal. A structural match is a contiguous occurrence
/// in the statement block, or equality with a whole registered
/// alias sequence (entity alias or predicate surface). The index
/// surface bag is deliberately not sequence-matched: it is a
/// deduplicated token set, so contiguity there is an artefact of
/// append order — measured, it made フランス contiguous inside
/// Paris's descriptive alias フランスの首都 and tied 60+ Paris
/// facts with the France-capital gold fact (SPEC §11.7). Partial
/// anchor overlap (one token of a multi-token identifier, a shared
/// name part) earns no bonus — the anchor is the whole entity /
/// whole identifier, not its pieces.
/// Whether anchor scoring uses BPE-boundary parity (cycle 7):
/// a matched anchor's tokens count [`ANCHOR_WEIGHT`] times in
/// total, whether or not the plain score already counted them
/// once. Without parity, a sentence-initial subject fact
/// ("Paris is located in France.") earns only the
/// `(ANCHOR_WEIGHT - 1)` bonus — the query's mid-sentence token
/// form (" Paris") is not in its block, so the plain score
/// counted the anchor zero times — while an object-mention fact
/// ("X died in Paris.") earns plain + bonus = `ANCHOR_WEIGHT`
/// times. Measured on batch 3, that put 31 derived conclusions
/// mentioning Paris at 24.72 above the direct subject band at
/// ~16.6, crowding the gold fact out of the top-64 seeds
/// (SPEC §9.7). `BABELEA_ANCHOR_PARITY=0` reproduces the
/// pre-cycle-7 scoring for same-binary before/after.
fn anchor_parity() -> bool {
    use std::sync::OnceLock;
    static PARITY: OnceLock<bool> = OnceLock::new();
    *PARITY.get_or_init(|| !std::env::var("BABELEA_ANCHOR_PARITY").is_ok_and(|v| v == "0"))
}

/// Anchor weight in force: `BABELEA_ANCHOR_WEIGHT=<f>` overrides
/// [`ANCHOR_WEIGHT`] for same-binary before/after measurement
/// (cycle 16, SPEC §12.16: the weight calibrated for typed-band
/// separation measured harmful on long prose sentences).
fn anchor_weight() -> f64 {
    use std::sync::OnceLock;
    static WEIGHT: OnceLock<f64> = OnceLock::new();
    *WEIGHT.get_or_init(|| {
        std::env::var("BABELEA_ANCHOR_WEIGHT")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(ANCHOR_WEIGHT)
    })
}

pub fn score_with_anchors(
    index: &Index,
    fact: &Fact,
    query_tokens: &[TokenId],
    anchors: &[Vec<Vec<TokenId>>],
) -> f64 {
    let query_set: std::collections::HashSet<TokenId> = query_tokens.iter().copied().collect();
    score_with_anchor_weight(index, fact, &query_set, anchors, anchor_weight())
}

/// [`score_with_anchors`] at an explicit anchor weight (cycle 17
/// prose-regime anchor weight; see [`candidates_for_query`]).
fn score_with_anchor_weight(
    index: &Index,
    fact: &Fact,
    query_set: &std::collections::HashSet<TokenId>,
    anchors: &[Vec<Vec<TokenId>>],
    weight: f64,
) -> f64 {
    let mut total = score_set(index, fact, query_set);
    for variants in anchors {
        // One bonus per anchor, from the first variant that matches.
        if let Some(anchor) = variants.iter().find(|v| {
            contains_sequence(&fact.block.tokens, v)
                || fact
                    .entities
                    .iter()
                    .flat_map(|e| e.alias_token_seqs.iter())
                    .any(|seq| seq == *v)
                || fact.predicate_token_seqs.iter().any(|seq| seq == *v)
        }) {
            let anchor_surprisal: f64 = anchor.iter().map(|t| index.surprisal(*t)).sum();
            // What the plain score already counted of this anchor:
            // its distinct tokens present in both query and fact
            // surface. Parity tops the anchor up to ANCHOR_WEIGHT
            // times its surprisal; without it the bonus is the
            // flat (ANCHOR_WEIGHT - 1) times, whatever the plain
            // score counted.
            let plain_counted: f64 = if anchor_parity() {
                let mut seen = std::collections::HashSet::new();
                anchor
                    .iter()
                    .filter(|t| {
                        query_set.contains(t)
                            && fact.surface_tokens.contains(t)
                            && seen.insert(**t)
                    })
                    .map(|t| index.surprisal(*t))
                    .sum()
            } else {
                anchor_surprisal
            };
            let bonus = (weight * anchor_surprisal - plain_counted).max(0.0);
            total += bonus * kind_weight(fact.kind);
        }
    }
    if fact.derived_from.is_empty() {
        total
    } else {
        total * derived_score_discount()
    }
}

/// Whether a fact structurally matches any of the given anchor
/// texts — the same whole-sequence / whole-alias / whole-predicate
/// match [`score_with_anchors`] bonuses, exposed so checkpoint
/// repacking can tell which evidence source (state identifiers vs
/// next-task words) a candidate is anchored by (cycle 9 budget
/// reserve, SPEC §12.9).
pub fn fact_matches_anchor_texts<T: Tokenizer>(
    tokenizer: &T,
    fact: &Fact,
    anchor_texts: &[String],
) -> bool {
    anchor_texts.iter().any(|text| {
        anchor_variants(tokenizer, text).iter().any(|v| {
            contains_sequence(&fact.block.tokens, v)
                || fact
                    .entities
                    .iter()
                    .flat_map(|e| e.alias_token_seqs.iter())
                    .any(|seq| seq == v)
                || fact.predicate_token_seqs.iter().any(|seq| seq == v)
        })
    })
}

/// Token-sequence variants of one anchor text: standalone and
/// space-prefixed. BPE boundary effects make the first token of a
/// surface differ between sentence-initial and mid-sentence
/// position ("France" vs " France", "qv_window" vs " qv_window"),
/// so an anchor must match either form or it misses exactly the
/// mid-sentence mentions that carry the gold facts (measured:
/// "The capital of France is Paris" earned no anchor bonus from
/// the query entity France until the prefixed variant existed).
fn anchor_variants<T: Tokenizer>(tokenizer: &T, text: &str) -> Vec<Vec<TokenId>> {
    let mut out = Vec::new();
    for form in [text.to_string(), format!(" {text}")] {
        let seq = tokenizer.encode_text(&form);
        if !seq.is_empty() && !out.contains(&seq) {
            out.push(seq);
        }
    }
    out
}

/// Katakana runs in a query text (at least two characters, middle
/// dot and long-vowel mark allowed inside, trailing dot trimmed).
/// In Japanese text a katakana run is predominantly a foreign
/// proper name or loanword — フランス, アインシュタイン,
/// カール・マルクス — the entity-like part of the query, while
/// kanji runs are common nouns including the predicate words
/// （首都, 公用語) whose anchoring would boost the whole template
/// band and compress the gold fact's separation. The entity rules
/// extract no Japanese name without a suffix pattern, so without
/// this script rule anchor weighting never reached Japanese
/// queries at all (measured: 0 anchors on all 30 relevant
/// Japanese queries, SPEC §11.7).
fn katakana_runs(text: &str) -> Vec<String> {
    // Katakana runs (proper names) and kanji runs (entity names
    // like 日本/韓国/アメリカ合衆国 and predicate words like
    // 首都/公用語/職業). Kanji anchors are safe against template
    // bands because anchor matching is structural (whole alias /
    // whole predicate sequence): a predicate anchor bonuses the
    // facts asserted through that relation, not every fact whose
    // alias bag contains the characters.
    let is_katakana = |c: char| {
        ('\u{30A0}'..='\u{30FF}').contains(&c) || ('\u{4E00}'..='\u{9FFF}').contains(&c)
    };
    let mut out = Vec::new();
    let mut run = String::new();
    for c in text.chars() {
        if is_katakana(c) {
            run.push(c);
        } else {
            if run.trim_matches('・').chars().count() >= 2 {
                out.push(run.trim_matches('・').to_string());
            }
            run.clear();
        }
    }
    if run.trim_matches('・').chars().count() >= 2 {
        out.push(run.trim_matches('・').to_string());
    }
    out
}

/// Anchors mechanically derived from a query text: the typed
/// entities the entity rules find in it (the same rules ingest
/// applies to statements), plus katakana runs (see
/// `katakana_runs`), each as its token-sequence variants.
/// A query naming no entity yields no anchors and plain scoring.
pub fn query_anchors<T: Tokenizer>(
    tokenizer: &T,
    query_text: &str,
) -> Vec<Vec<Vec<TokenId>>> {
    let mut out: Vec<Vec<Vec<TokenId>>> = Vec::new();
    for run in katakana_runs(query_text) {
        let variants = anchor_variants(tokenizer, &run);
        if !variants.is_empty() && !out.contains(&variants) {
            out.push(variants);
        }
    }
    for e in crate::entities::extract_entities(query_text, tokenizer) {
        // Dates and numbers are not anchors (a shared year is weak
        // evidence), and neither are function-word surfaces the
        // entity rules let through mid-sentence ("I" in "How do I
        // bake…?" earned a full anchor bonus against "World War I"
        // facts — the §8.2 single-token accident, amplified).
        if matches!(e.kind, crate::fact::EntityKind::Date | crate::fact::EntityKind::Number)
            || e.surface.chars().count() < 2
            || FUNCTION_WORDS.contains(&e.surface.to_lowercase().as_str())
        {
            continue;
        }
        let variants = anchor_variants(tokenizer, &e.surface);
        if !variants.is_empty() && !out.contains(&variants) {
            out.push(variants);
        }
    }
    out
}

/// Retrieve the top-`k` active facts with anchor weighting
/// (see [`score_with_anchors`]), deterministically.
pub fn retrieve_with_anchors(
    index: &Index,
    store: &Store,
    query_tokens: &[TokenId],
    anchors: &[Vec<Vec<TokenId>>],
    k: usize,
) -> Vec<(FactId, f64)> {
    retrieve_with_anchor_weight(index, store, query_tokens, anchors, k, anchor_weight())
}

fn retrieve_with_anchor_weight(
    index: &Index,
    store: &Store,
    query_tokens: &[TokenId],
    anchors: &[Vec<Vec<TokenId>>],
    k: usize,
    weight: f64,
) -> Vec<(FactId, f64)> {
    let query_set: std::collections::HashSet<TokenId> = query_tokens.iter().copied().collect();
    let mut scored: Vec<(FactId, f64)> = index
        .candidates(query_tokens)
        .into_iter()
        .filter_map(|id| store.get(id))
        .filter(|f| f.superseded_by.is_none())
        .map(|f| (f.id, score_with_anchor_weight(index, f, &query_set, anchors, weight)))
        .filter(|(_, s)| *s > 0.0)
        .collect();
    scored.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.0.cmp(&b.0))
    });
    scored.truncate(k);
    scored
}

/// One round of bridge expansion with per-fact scores: active facts
/// sharing an entity surface with a seed fact, scored by the best
/// introducing path — `seed_score * BRIDGE_DISCOUNT * specificity`,
/// where specificity is the bridge entity's normalized surprisal
/// over the store, `log2(N / degree) / log2(N)` with degree the
/// number of active facts mentioning the entity.
///
/// Measured motivation (SPEC §12.5): the previous flat rule (every
/// bridge fact at half the lowest seed score) made a fact reached
/// through a hub entity ("… is located in India", degree in the
/// hundreds) indistinguishable from one reached through the query's
/// own subject, and the short hub facts won the gain-per-token race:
/// 44 of 61 facts in one production pack were bridge facts, 28 of
/// them "is located in …". Specificity prices the hop by how much
/// the bridge entity narrows the store, the same surprisal currency
/// as seed scoring. Sorted score desc, id asc.
pub fn expand_bridge_scored(store: &Store, seeds: &[(FactId, f64)]) -> Vec<(FactId, f64)> {
    let seed_ids: std::collections::HashSet<FactId> = seeds.iter().map(|(id, _)| *id).collect();
    let mut out: Vec<(FactId, f64)> = bridge_path_scores(store, seeds)
        .into_iter()
        .filter(|(id, _)| !seed_ids.contains(id))
        .collect();
    out.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.0.cmp(&b.0))
    });
    out
}

/// Whether bridge-max seed raising is in force in
/// [`candidates_for_query`] (cycle 16, SPEC §12.16). On by
/// default; `BABELEA_BRIDGE_MAX=0` disables it for same-binary
/// before/after measurement.
fn bridge_max_enabled() -> bool {
    use std::sync::OnceLock;
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| !std::env::var("BABELEA_BRIDGE_MAX").is_ok_and(|v| v == "0"))
}

/// Best bridge-path score per fact reachable in one entity hop
/// from the seeds, seeds included (a seed never introduces
/// itself). The scoring core of [`expand_bridge_scored`].
fn bridge_path_scores(
    store: &Store,
    seeds: &[(FactId, f64)],
) -> std::collections::HashMap<FactId, f64> {
    // Entity degree over active facts, and facts per entity surface.
    let mut degree: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
    let mut by_surface: std::collections::HashMap<&str, Vec<FactId>> =
        std::collections::HashMap::new();
    let mut n_active = 0usize;
    for f in store.active_facts() {
        n_active += 1;
        let mut seen = std::collections::HashSet::new();
        for e in &f.entities {
            if seen.insert(e.surface.as_str()) {
                *degree.entry(e.surface.as_str()).or_insert(0) += 1;
                by_surface.entry(e.surface.as_str()).or_default().push(f.id);
            }
        }
    }
    if n_active <= 1 {
        return std::collections::HashMap::new();
    }
    let log_n = (n_active as f64).log2();
    let mut best: std::collections::HashMap<FactId, f64> = std::collections::HashMap::new();
    for (seed_id, seed_score) in seeds {
        let Some(seed) = store.get(*seed_id) else {
            continue;
        };
        let mut seen = std::collections::HashSet::new();
        for e in &seed.entities {
            if !seen.insert(e.surface.as_str()) {
                continue;
            }
            let deg = degree.get(e.surface.as_str()).copied().unwrap_or(0);
            if deg == 0 {
                continue;
            }
            let specificity = ((n_active as f64 / deg as f64).log2() / log_n).clamp(0.0, 1.0);
            let bridge_score = seed_score * BRIDGE_DISCOUNT * specificity;
            if bridge_score <= 0.0 {
                continue;
            }
            if let Some(ids) = by_surface.get(e.surface.as_str()) {
                for id in ids {
                    if id == seed_id {
                        continue;
                    }
                    let entry = best.entry(*id).or_insert(0.0);
                    if bridge_score > *entry {
                        *entry = bridge_score;
                    }
                }
            }
        }
    }
    best
}

/// [`bridge_path_scores`] over the index's entity postings
/// (cycle 20): identical scores, without rebuilding an entity
/// map over the whole store per query. Degrees count active
/// facts only, as the rebuilt map did; superseded facts in the
/// postings are filtered out. `gamma` is the specificity
/// exponent (1.0 = the pre-cycle-20 rule).
fn bridge_path_scores_indexed(
    store: &Store,
    index: &Index,
    seeds: &[(FactId, f64)],
    gamma: f64,
) -> std::collections::HashMap<FactId, f64> {
    let n_active = store.active_facts().count();
    if n_active <= 1 {
        return std::collections::HashMap::new();
    }
    let log_n = (n_active as f64).log2();
    let mut best: std::collections::HashMap<FactId, f64> = std::collections::HashMap::new();
    // Active posting lists per seed entity surface, computed once
    // per surface however many seeds mention it.
    let mut active_lists: std::collections::HashMap<&str, Vec<FactId>> =
        std::collections::HashMap::new();
    for (seed_id, seed_score) in seeds {
        let Some(seed) = store.get(*seed_id) else {
            continue;
        };
        let mut seen = std::collections::HashSet::new();
        for e in &seed.entities {
            if !seen.insert(e.surface.as_str()) {
                continue;
            }
            let ids = active_lists.entry(e.surface.as_str()).or_insert_with(|| {
                index
                    .entity_postings
                    .get(e.surface.as_str())
                    .map(|list| {
                        list.iter()
                            .copied()
                            .filter(|id| {
                                store
                                    .get(*id)
                                    .map(|f| f.superseded_by.is_none())
                                    .unwrap_or(false)
                            })
                            .collect()
                    })
                    .unwrap_or_default()
            });
            let deg = ids.len();
            if deg == 0 {
                continue;
            }
            let specificity =
                ((n_active as f64 / deg as f64).log2() / log_n).clamp(0.0, 1.0);
            let bridge_score = seed_score * BRIDGE_DISCOUNT * specificity.powf(gamma);
            if bridge_score <= 0.0 {
                continue;
            }
            for id in ids.iter() {
                if id == seed_id {
                    continue;
                }
                let entry = best.entry(*id).or_insert(0.0);
                if bridge_score > *entry {
                    *entry = bridge_score;
                }
            }
        }
    }
    best
}

/// Prose-regime anchor weight (cycle 17, SPEC §12.17): when the
/// median fact length among the top-64 seeds reaches
/// [`PROSE_ANCHOR_MEDIAN_LEN`] tokens — the same regime
/// discriminator as the pack's prose floor (cycle 16) — seeds are
/// re-retrieved at this anchor weight instead of
/// [`ANCHOR_WEIGHT`]. The 3x weight separates a gold fact from
/// its template band on typed surfaces, but on long prose
/// sentences it inflates every fact mentioning a query entity
/// and the pack floor then cuts the second hop, which mentions
/// the bridge entity instead (diagnosed cycle 16; lowering the
/// weight globally was rejected there on internal evidence).
/// Regime-gating keeps typed surfaces at 3x by construction:
/// measured median top-64 lengths are HotpotQA prose 31, coding
/// spec 20, production/Japanese 10, two-hop 11.5, probe 5.5.
/// `BABELEA_PROSE_ANCHOR_WEIGHT=<f>` and
/// `BABELEA_PROSE_ANCHOR_LEN=<n>` (0 disables) override for
/// same-binary before/after measurement.
pub const PROSE_ANCHOR_WEIGHT: f64 = 1.25;
pub const PROSE_ANCHOR_MEDIAN_LEN: usize = 22;

fn prose_anchor_weight() -> f64 {
    use std::sync::OnceLock;
    static WEIGHT: OnceLock<f64> = OnceLock::new();
    *WEIGHT.get_or_init(|| {
        std::env::var("BABELEA_PROSE_ANCHOR_WEIGHT")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(PROSE_ANCHOR_WEIGHT)
    })
}

/// Word-channel hybrid weight (cycle 17, SPEC §12.17): in the
/// prose regime, seed ranking is the max of the top-normalised
/// BPE/anchor channel and this weight times the top-normalised
/// word channel (distinct-word surprisal over statement, title,
/// and alias words; see `fact::word_hashes`). Word-level matching
/// is the measured BM25 advantage on prose (cycle 16 diagnosis:
/// word-surprisal both-covered 30 vs base 18 at equal budget,
/// before surface folding); folding recovered part of it in
/// token space, and the hybrid recovers the rest that entity
/// exclusion and multi-token words leave. Prose-gated with the
/// anchor weight, so Japanese/coding typed surfaces rank
/// exactly as before. `BABELEA_WORD_HYBRID_WEIGHT=<f>`
/// overrides (0 disables) for same-binary before/after.
pub const WORD_HYBRID_WEIGHT: f64 = 0.75;

/// Word-channel hybrid weight on code-shaped seed surfaces
/// (cycle 40, SPEC §12.40): when at least half of the typed
/// seeds are code-shaped (subject or entity surface carrying
/// the qualified-name `::` convention every coding atomizer
/// emits), the word channel fuses at this weight instead of
/// [`WORD_HYBRID_WEIGHT`]. Priced on sealed fresh symptom sets
/// (old + cycle-40 sealed, 112 queries, seven coding patches):
/// raising the weight globally to 1.25 gained coding fresh
/// reach alone 28 -> 35/112 and full-mix 19 -> 30/112 with
/// production gold unchanged, but lost HotpotQA small
/// both-covered at every budget (20/46/64 -> 12/43/62), so the
/// global raise was rejected. The seed-shape discriminator
/// separates the surfaces exactly on the measured sets: every
/// coding query set (in-set and fresh, all seven patches) has
/// seed code fraction >= 0.5 for every query (medians
/// 0.75-1.00), production and HotpotQA small have 0.000 for
/// every query. Forcing the prose regime on typed surfaces
/// gained a few more fresh queries but collapsed pack
/// precision and production precision, and was rejected; this
/// weight applies only inside the existing prose regime.
/// `BABELEA_CODE_WORD_HYBRID_WEIGHT=<f>` overrides for
/// same-binary before/after (0.75 reproduces pre-cycle-40).
pub const CODE_WORD_HYBRID_WEIGHT: f64 = 1.25;

fn code_word_hybrid_weight() -> f64 {
    use std::sync::OnceLock;
    static WEIGHT: OnceLock<f64> = OnceLock::new();
    *WEIGHT.get_or_init(|| {
        std::env::var("BABELEA_CODE_WORD_HYBRID_WEIGHT")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(CODE_WORD_HYBRID_WEIGHT)
    })
}

/// Whether a seed set is code-shaped (cycle 40): at least half
/// of the seeds carry the qualified-name `::` convention in
/// their subject key or an entity surface. Read off the typed
/// seeds before prose re-retrieval, like the seed-length
/// median that triggers the prose regime itself.
pub fn code_shaped_seeds(store: &Store, seeds: &[(FactId, f64)]) -> bool {
    let seeds = &seeds[..seeds.len().min(64)];
    if seeds.is_empty() {
        return false;
    }
    let code = seeds
        .iter()
        .filter(|(id, _)| {
            store.get(*id).is_some_and(|f| {
                f.subject.as_deref().is_some_and(|s| s.contains("::"))
                    || f.entities.iter().any(|e| e.surface.contains("::"))
            })
        })
        .count();
    code * 2 >= seeds.len()
}

fn word_hybrid_weight() -> f64 {
    use std::sync::OnceLock;
    static WEIGHT: OnceLock<f64> = OnceLock::new();
    *WEIGHT.get_or_init(|| {
        std::env::var("BABELEA_WORD_HYBRID_WEIGHT")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(WORD_HYBRID_WEIGHT)
    })
}

/// Top-`k` facts by word-channel score: sum of word surprisal
/// over distinct query words the fact contains.
fn word_channel_top(
    index: &Index,
    store: &Store,
    query_text: &str,
    extra_anchor_texts: &[String],
    k: usize,
) -> Vec<(FactId, f64)> {
    let mut hashes = crate::fact::word_hashes(query_text);
    for text in extra_anchor_texts {
        for h in crate::fact::word_hashes(text) {
            if !hashes.contains(&h) {
                hashes.push(h);
            }
        }
    }
    let mut scores: std::collections::HashMap<FactId, f64> = std::collections::HashMap::new();
    for h in hashes {
        if let Some(ids) = index.word_postings.get(&h) {
            let w = index.word_surprisal(h);
            for id in ids {
                *scores.entry(*id).or_insert(0.0) += w;
            }
        }
    }
    let mut scored: Vec<(FactId, f64)> = scores
        .into_iter()
        .filter(|(id, s)| {
            *s > 0.0
                && store
                    .get(*id)
                    .map(|f| f.superseded_by.is_none())
                    .unwrap_or(false)
        })
        .collect();
    scored.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.0.cmp(&b.0))
    });
    scored.truncate(k);
    scored
}

/// Store-scale ramp (cycle 20, SPEC §12.20): 0 at or below
/// 8,192 stored facts, 1 at or above 262,144 (32x growth),
/// linear in log2 between. The cycle-20 selection rules
/// (bridge specificity exponent here, prose saturation floor
/// in `pack`) each measured as a gain on the 291,731-fact
/// HotpotQA large corpus and a loss at the 100-token budget
/// on the 4,812-fact small corpus, so both scale with store
/// size instead of switching on the prose regime alone. The
/// ramp endpoints are the measured points; the middle is
/// unmeasured interpolation, recorded as such in §12.20.
pub fn store_scale_ramp(store_len: usize) -> f64 {
    if store_len <= 8192 {
        0.0
    } else {
        ((store_len as f64 / 8192.0).log2() / 5.0).clamp(0.0, 1.0)
    }
}

/// Prose-regime bridge specificity exponent (cycle 20,
/// SPEC §12.20): in the prose regime the bridge score prices
/// entity specificity as `specificity^gamma` instead of
/// `specificity`, with gamma ramping 1 -> 2 with store scale
/// (endpoints revised cycle 33, below). Prose sentences mention many
/// entities, so the bridge graph is dense and hub entities
/// (degree in the thousands at large-corpus scale) introduce
/// candidate floods whose linear specificity price is too
/// weak: at specificity 0.7 the linear price keeps 0.70 of
/// the discount, gamma 2 keeps 0.49, while a specific entity
/// at 0.93 keeps 0.86. Swept pack-level on HotpotQA
/// small+large corpora (gamma 1/1.5/2/2.5/3/4): at large,
/// gamma 2 alone moved both-covered 14/31/47 -> 14/32/51
/// (100/250/500); at small the same gamma 2 cost
/// 20/46/64 -> 17/45/65, which is what the scale ramp
/// avoids. Typed surfaces keep gamma 1 by construction (the
/// regime discriminator is the cycle-17 seed-length
/// median), so probe bridge recall and production packs are
/// unchanged. `BABELEA_PROSE_BRIDGE_GAMMA=<f>` overrides the
/// ramp with a fixed gamma (1.0 reproduces the pre-cycle-20
/// rule) for same-binary before/after.
///
/// Cycle 33 (SPEC §12.33): the gamma ramp is decoupled from
/// [`store_scale_ramp`] (which still drives the saturation
/// floor and title dedupe). On the 74,825-fact mixed store
/// (production + coding patches) the shared ramp gave
/// gamma ~1.64 and taxed production packs (precision
/// 0.985 -> 0.938, 13 foreign facts, all in one query whose
/// seeds cross the prose trigger); gamma 1.15 already
/// reproduced the full tax, gamma 1.0 removed it, and coding
/// reach was unchanged at gamma 1.0. Gamma's benefit is
/// measured only at the 291,731-fact HotpotQA large corpus,
/// so its ramp now runs over the last doubling below that
/// scale: gamma 1 at or below 131,072 stored facts, 2 at or
/// above 262,144. Both HotpotQA endpoints (4,812 / 291,731)
/// keep their measured gamma exactly; the interpolation
/// between 131k and 262k remains unmeasured.
pub const PROSE_BRIDGE_GAMMA: f64 = 2.0;

fn prose_bridge_gamma_fixed() -> Option<f64> {
    use std::sync::OnceLock;
    static GAMMA: OnceLock<Option<f64>> = OnceLock::new();
    *GAMMA.get_or_init(|| {
        std::env::var("BABELEA_PROSE_BRIDGE_GAMMA")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
    })
}

fn prose_bridge_gamma_ramp(store_len: usize) -> f64 {
    // Cycle 33: gamma-specific ramp, 0 at <= 131,072 facts,
    // 1 at >= 262,144 (see PROSE_BRIDGE_GAMMA docs).
    let ramp = if store_len <= 131_072 {
        0.0
    } else {
        (store_len as f64 / 131_072.0).log2().clamp(0.0, 1.0)
    };
    1.0 + (PROSE_BRIDGE_GAMMA - 1.0) * ramp
}

fn prose_anchor_median_len() -> usize {
    use std::sync::OnceLock;
    static LEN: OnceLock<usize> = OnceLock::new();
    *LEN.get_or_init(|| {
        std::env::var("BABELEA_PROSE_ANCHOR_LEN")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(PROSE_ANCHOR_MEDIAN_LEN)
    })
}

/// Typed-evidence veto on the prose regime (cycle 36, SPEC
/// §12.36): the seed-length median reads the *tail* of the seed
/// set, so in a mixed store long foreign facts matching one
/// query word can push a typed query over the prose trigger
/// (cycle 35: "capital of Odisha" in the 147k full mix, median
/// 28-31 from coding purpose facts, while its best evidence is
/// a short typed capital fact; the prose re-retrieval then
/// admitted 13 foreign facts). The veto reads the query's best
/// evidence instead: the prose regime does not trigger when
/// (a) a relation-typed fact among the top-16 seeds matches the
/// query on both an entity and at least two shared content
/// tokens — the gate's strong-evidence shape, through a typed
/// relation — and (b) the median length of the top-8 seeds is
/// below the same trigger length, i.e. the best evidence is
/// short typed facts even though the seed tail is long.
/// Measured separation on triggered queries (median >= 22):
/// production full-mix 2/2 vetoed (the Odisha query and one
/// already-clean query), coding full-mix 0/103, HotpotQA small
/// 0/98, SWE code sample 0/6 — prose and code surfaces keep the
/// regime by construction on those sets, and surfaces that
/// never trigger are untouched. `BABELEA_TYPED_VETO=0`
/// disables it for same-binary before/after measurement.
pub fn typed_evidence_veto<T: Tokenizer>(
    store: &Store,
    index: &Index,
    tokenizer: &T,
    query_tokens: &[TokenId],
    scored: &[(FactId, f64)],
    trigger_median_len: usize,
) -> bool {
    if trigger_median_len == 0 || scored.is_empty() {
        return false;
    }
    let mut top8_lens: Vec<usize> = scored
        .iter()
        .take(8)
        .filter_map(|(id, _)| store.get(*id))
        .map(|f| f.token_len())
        .collect();
    if top8_lens.is_empty() {
        return false;
    }
    top8_lens.sort_unstable();
    if top8_lens[top8_lens.len() / 2] >= trigger_median_len {
        return false;
    }
    let content_query = content_query_tokens(tokenizer, query_tokens);
    scored.iter().take(16).any(|(id, _)| {
        store.get(*id).is_some_and(|f| {
            f.relation.is_some() && {
                let ev = gate_evidence(index, f, &content_query, query_tokens, tokenizer);
                ev.entity_shared && ev.shared_content >= 2
            }
        })
    })
}

fn typed_veto_enabled() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var("BABELEA_TYPED_VETO").is_ok_and(|v| v == "0"))
}

/// The standard candidate set for one query: anchor-weighted seeds
/// (top `k`; anchors from the query's typed entities plus any
/// `extra_anchor_texts`, e.g. whole identifiers from checkpoint
/// state) followed by specificity-scored bridge facts. Returns the
/// scored candidates and the seed count (the rest are bridge
/// facts). This is the one pipeline every caller shares —
/// `answer_query`, checkpoint repack, the CLI, and the measurement
/// examples — so a scoring change cannot drift between surfaces.
pub fn candidates_for_query<T: Tokenizer>(
    store: &Store,
    index: &Index,
    tokenizer: &T,
    query_text: &str,
    extra_anchor_texts: &[String],
    k: usize,
) -> (Vec<(FactId, f64)>, usize) {
    candidates_for_query_params(
        store,
        index,
        tokenizer,
        query_text,
        extra_anchor_texts,
        k,
        &RegimeParams::from_env(),
    )
}

/// Prose-regime components as explicit parameters (cycle 28,
/// SPEC §12.28): the bundle that triggers on long-seed corpora
/// — prose anchor weight, word-channel hybrid weight, bridge
/// specificity gamma — priced component by component on code
/// corpora. `candidates_for_query` is this function with
/// [`RegimeParams::from_env`]; measurement code passes explicit
/// params so one ingest prices every variant in-process
/// instead of one env-gated process per variant.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RegimeParams {
    /// Median top-64 seed length at/above which the prose
    /// regime triggers; 0 disables the regime entirely.
    pub trigger_median_len: usize,
    /// Anchor weight for the initial (typed) retrieval.
    pub typed_anchor_weight: f64,
    /// Anchor weight for the prose-regime re-retrieval.
    pub prose_anchor_weight: f64,
    /// Word-channel hybrid weight; 0 disables the channel.
    pub word_hybrid_weight: f64,
    /// Word-channel hybrid weight on code-shaped seed surfaces
    /// (cycle 40, see [`CODE_WORD_HYBRID_WEIGHT`]); replaces
    /// `word_hybrid_weight` when [`code_shaped_seeds`] fires.
    pub code_word_hybrid_weight: f64,
    /// Fixed bridge gamma in the prose regime; `None` is the
    /// store-scale ramp (1 -> [`PROSE_BRIDGE_GAMMA`]).
    pub bridge_gamma: Option<f64>,
    /// Typed-evidence veto (cycle 36, see
    /// [`typed_evidence_veto`]): strong typed evidence among
    /// the best seeds keeps the typed regime even when the
    /// seed-length median crosses the prose trigger.
    pub typed_evidence_veto: bool,
    /// Bridge discount in the prose regime or on code-shaped
    /// seed surfaces (cycle 42, see
    /// [`PROSE_CODE_BRIDGE_DISCOUNT`]); typed non-code
    /// surfaces keep [`BRIDGE_DISCOUNT`].
    pub bridge_discount: f64,
    /// Bridge subject-name rescoring alpha on code-shaped
    /// seed surfaces (cycle 43, see [`BRIDGE_SUBJECT_ALPHA`]);
    /// 0 disables it.
    pub bridge_subject_alpha: f64,
}

impl RegimeParams {
    /// The adopted defaults, no env overrides.
    pub fn adopted() -> Self {
        RegimeParams {
            trigger_median_len: PROSE_ANCHOR_MEDIAN_LEN,
            typed_anchor_weight: ANCHOR_WEIGHT,
            prose_anchor_weight: PROSE_ANCHOR_WEIGHT,
            word_hybrid_weight: WORD_HYBRID_WEIGHT,
            code_word_hybrid_weight: CODE_WORD_HYBRID_WEIGHT,
            bridge_gamma: None,
            typed_evidence_veto: true,
            bridge_discount: PROSE_CODE_BRIDGE_DISCOUNT,
            bridge_subject_alpha: BRIDGE_SUBJECT_ALPHA,
        }
    }

    /// Adopted defaults with the measurement env overrides
    /// (`BABELEA_PROSE_ANCHOR_LEN`, `BABELEA_ANCHOR_WEIGHT`,
    /// `BABELEA_PROSE_ANCHOR_WEIGHT`,
    /// `BABELEA_WORD_HYBRID_WEIGHT`, `BABELEA_PROSE_BRIDGE_GAMMA`,
    /// `BABELEA_TYPED_VETO`, `BABELEA_BRIDGE_DISCOUNT`,
    /// `BABELEA_BRIDGE_SUBJECT_ALPHA`).
    pub fn from_env() -> Self {
        RegimeParams {
            trigger_median_len: prose_anchor_median_len(),
            typed_anchor_weight: anchor_weight(),
            prose_anchor_weight: prose_anchor_weight(),
            word_hybrid_weight: word_hybrid_weight(),
            code_word_hybrid_weight: code_word_hybrid_weight(),
            bridge_gamma: prose_bridge_gamma_fixed(),
            typed_evidence_veto: typed_veto_enabled(),
            bridge_discount: prose_code_bridge_discount(),
            bridge_subject_alpha: bridge_subject_alpha(),
        }
    }
}

/// [`candidates_for_query`] with explicit regime parameters.
pub fn candidates_for_query_params<T: Tokenizer>(
    store: &Store,
    index: &Index,
    tokenizer: &T,
    query_text: &str,
    extra_anchor_texts: &[String],
    k: usize,
    params: &RegimeParams,
) -> (Vec<(FactId, f64)>, usize) {
    let raw_query_tokens = tokenizer.encode_text(query_text);
    let mut query_tokens = raw_query_tokens.clone();
    if surface_fold_enabled() {
        for t in folded_word_tokens(tokenizer, query_text) {
            if !query_tokens.contains(&t) {
                query_tokens.push(t);
            }
        }
        for text in extra_anchor_texts {
            for t in folded_word_tokens(tokenizer, text) {
                if !query_tokens.contains(&t) {
                    query_tokens.push(t);
                }
            }
        }
    }
    let mut anchors = query_anchors(tokenizer, query_text);
    for text in extra_anchor_texts {
        let variants = anchor_variants(tokenizer, text);
        if !variants.is_empty() && !anchors.contains(&variants) {
            anchors.push(variants);
        }
    }
    // Content-only seed scoring (cycle 62, SPEC §12.62): the
    // ranking score sums surprisal over every shared token,
    // including closed-class function words and one-character
    // Latin tokens, while the relevance gate deliberately
    // ignores the ranking score for exactly that reason (a
    // single rare function token can top the list: "World War
    // I" at 11.66 through " I"). On the coding corpus the same
    // shape sets the pack's relative floor: junk tops such as
    // `cpio::C_ISVTX` (matching only "C"/"is"/"a"/"in") and
    // `stropts::I_FIND` (matching "I") price the floor, and
    // each added purpose-gloss tranche accumulates more
    // mid-band facts sharing generic vocabulary until gold
    // falls under the floor or the marginal-gain cut (the
    // broad-dilution pattern of §12.59-§12.61: C remainder
    // gloss in-set alone 23/24 -> 21/24, Java reflect
    // 22/24 -> 18/24, both with packs well under budget).
    // Filtering the seed query to content tokens (the gate's
    // own classification, [`is_content_token`]) aligns the
    // ranking currency with the gate evidence; anchors are
    // unchanged, and a query with no content token at all
    // keeps its full token list so the gate, not an empty
    // seed set, decides. The cycle-62 pricing rejected the
    // full content-only form and the ungated short-token
    // drop, and adopted the short-token drop gated on
    // code-shaped seeds (mode 3, the default; see
    // [`content_score_mode`]).
    match content_score_mode() {
        1 => {
            let content: Vec<TokenId> = query_tokens
                .iter()
                .copied()
                .filter(|&t| is_content_token(tokenizer, t))
                .collect();
            if !content.is_empty() {
                query_tokens = content;
            }
        }
        // Bounded form priced in the same cycle: drop only
        // sub-two-character non-CJK tokens (the junk-top shape
        // proper: "C", "I"), keep closed-class function words,
        // whose removal cost in-set reach on six of eight
        // coding patches alone (162 -> 155) while gaining in
        // the full mix (144 -> 148). Globally this form still
        // costs HotpotQA small both-covered 20/48/67 ->
        // 16/47/66 at budgets 100/250/500 (one-character
        // tokens are meaningful in prose questions), so the
        // adopted candidate is mode 3 below: the same drop,
        // gated on code-shaped seeds like the cycle-40 word
        // weight and cycle-43 bridge rescoring, leaving prose
        // and production surfaces unchanged by construction
        // (their measured seed code fraction is 0.000).
        2 => {
            let kept = drop_short_tokens(tokenizer, &query_tokens);
            if !kept.is_empty() {
                query_tokens = kept;
            }
        }
        _ => {}
    }
    let seed_cap = seed_subject_cap();
    let seed_pool_k = if seed_cap > 0 { k.saturating_mul(4) } else { k };
    let mut scored = retrieve_with_anchor_weight(
        index,
        store,
        &query_tokens,
        &anchors,
        seed_pool_k,
        params.typed_anchor_weight,
    );
    if content_score_mode() == 3 && code_shaped_seeds(store, &scored) {
        let kept = drop_short_tokens(tokenizer, &query_tokens);
        if !kept.is_empty() && kept.len() < query_tokens.len() {
            query_tokens = kept;
            scored = retrieve_with_anchor_weight(
                index,
                store,
                &query_tokens,
                &anchors,
                seed_pool_k,
                params.typed_anchor_weight,
            );
        }
    }
    if seed_cap > 0 {
        scored = if code_shaped_seeds(store, &scored) {
            cap_seeds_by_subject(store, scored, k, seed_cap)
        } else {
            scored.into_iter().take(k).collect()
        };
    }
    // Prose-regime anchor weight (cycle 17; see
    // PROSE_ANCHOR_WEIGHT): the regime is read off the first
    // retrieval's seed lengths, then seeds are re-retrieved at
    // the prose weight. Typed surfaces never trigger it, so
    // their candidate sets are unchanged by construction.
    let regime_len = params.trigger_median_len;
    let mut prose_regime = false;
    if regime_len > 0 && !scored.is_empty() {
        let mut lens: Vec<usize> = scored
            .iter()
            .take(64)
            .filter_map(|(id, _)| store.get(*id))
            .map(|f| f.token_len())
            .collect();
        lens.sort_unstable();
        let median = if lens.is_empty() {
            0
        } else {
            lens[lens.len() / 2]
        };
        // Cycle 36: strong typed evidence among the best seeds
        // vetoes the regime the polluted seed tail triggered
        // (see typed_evidence_veto).
        let vetoed = params.typed_evidence_veto
            && typed_evidence_veto(
                store,
                index,
                tokenizer,
                &raw_query_tokens,
                &scored,
                regime_len,
            );
        if median >= regime_len && !vetoed {
            prose_regime = true;
            // Prose regime: re-retrieve at the prose anchor
            // weight over a wider pool, then fuse with the word
            // channel by top-normalised max (cycle 17).
            let pool_k = k.max(256);
            let bpe_pool = retrieve_with_anchor_weight(
                index,
                store,
                &query_tokens,
                &anchors,
                pool_k,
                params.prose_anchor_weight,
            );
            // Cycle 40: code-shaped seed surfaces fuse the word
            // channel at the code weight (see
            // CODE_WORD_HYBRID_WEIGHT); every other surface
            // keeps the prose weight exactly.
            let was_code_shaped = code_shaped_seeds(store, &scored);
            let hybrid_w = if was_code_shaped {
                params.code_word_hybrid_weight
            } else {
                params.word_hybrid_weight
            };
            let prose_candidates = if hybrid_w > 0.0 {
                let word_pool =
                    word_channel_top(index, store, query_text, extra_anchor_texts, pool_k);
                let bpe_top = bpe_pool.first().map(|(_, s)| *s).unwrap_or(1.0).max(1e-9);
                let word_top = word_pool.first().map(|(_, s)| *s).unwrap_or(1.0).max(1e-9);
                let bpe_map: std::collections::HashMap<FactId, f64> =
                    bpe_pool.iter().copied().collect();
                let word_map: std::collections::HashMap<FactId, f64> =
                    word_pool.iter().copied().collect();
                let mut ids: std::collections::HashSet<FactId> =
                    bpe_map.keys().copied().collect();
                ids.extend(word_map.keys().copied());
                let mut fused: Vec<(FactId, f64)> = ids
                    .into_iter()
                    .map(|fid| {
                        let b = bpe_map.get(&fid).copied().unwrap_or(0.0) / bpe_top;
                        let w = word_map.get(&fid).copied().unwrap_or(0.0) / word_top;
                        (fid, b.max(hybrid_w * w) * bpe_top)
                    })
                    .filter(|(_, s)| *s > 0.0)
                    .collect();
                fused.sort_by(|a, b| {
                    b.1.partial_cmp(&a.1)
                        .unwrap_or(std::cmp::Ordering::Equal)
                        .then(a.0.cmp(&b.0))
                });
                fused
            } else {
                bpe_pool
            };
            scored = if seed_cap > 0
                && (was_code_shaped || code_shaped_seeds(store, &prose_candidates))
            {
                cap_seeds_by_subject(store, prose_candidates, k, seed_cap)
            } else {
                prose_candidates.into_iter().take(k).collect()
            };
        }
    }
    let seed_count = scored.len();
    // Bridge paths computed once, over the index's entity
    // postings (cycle 20); the bridge list and bridge-max both
    // read this map. Previously each rebuilt an entity map over
    // the whole store.
    let gamma = if prose_regime {
        params
            .bridge_gamma
            .unwrap_or_else(|| prose_bridge_gamma_ramp(store.len()))
    } else {
        1.0
    };
    let paths = bridge_path_scores_indexed(store, index, &scored, gamma);
    let seed_ids: std::collections::HashSet<FactId> = scored.iter().map(|(id, _)| *id).collect();
    // Cycle 42: the prose/code bridge discount rescales the
    // bridge tail only. Bridge-max seed raising below keeps
    // the 0.65 path score: suppressing it too cost HotpotQA
    // small both-covered 20/46/64 -> 17/44/65 in the first
    // adoption form, while tail-only suppression measured
    // 20/48/67 (SPEC §12.42).
    let tail_factor = if prose_regime || code_shaped_seeds(store, &scored) {
        params.bridge_discount / BRIDGE_DISCOUNT
    } else {
        1.0
    };
    let mut bridge: Vec<(FactId, f64)> = paths
        .iter()
        .filter(|(id, _)| !seed_ids.contains(id))
        .map(|(id, s)| (*id, *s * tail_factor))
        .collect();
    bridge.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.0.cmp(&b.0))
    });
    if bridge_max_enabled() {
        // Bridge-max (cycle 16, SPEC §12.16): a seed that is also
        // reachable in one entity hop from another seed keeps the
        // better of its seed score and its bridge-path score.
        // Without it, a second-hop supporting fact that happens to
        // share a stray query token enters as a weak seed and the
        // pack's relative floor cuts it, while the same fact
        // reached only through the bridge would score higher.
        for (id, s) in scored.iter_mut() {
            if let Some(p) = paths.get(id) {
                if *p > *s {
                    *s = *p;
                }
            }
        }
    }
    // Cycle 43: subject-name rescoring of the bridge tail on
    // code-shaped surfaces (see BRIDGE_SUBJECT_ALPHA). Only
    // the top-K tail facts by subject ratio are raised, so
    // the raise cannot flood the pack beyond its fact count.
    if params.bridge_subject_alpha > 0.0 && code_shaped_seeds(store, &scored) {
        let qhashes: std::collections::HashSet<u64> =
            crate::fact::word_hashes(query_text).into_iter().collect();
        if !qhashes.is_empty() {
            let subj_top = scored
                .iter()
                .filter_map(|(id, _)| store.get(*id))
                .map(|f| subject_word_score(index, f, &qhashes))
                .fold(0.0f64, f64::max);
            let top = scored.first().map(|(_, s)| *s).unwrap_or(1.0).max(1e-9);
            let mut raw_scores: Vec<(FactId, f64)> = bridge
                .iter()
                .filter_map(|(id, _)| {
                    store
                        .get(*id)
                        .map(|f| (*id, subject_word_score(index, f, &qhashes)))
                })
                .filter(|(_, s)| *s > 0.0)
                .collect();
            let bridge_subj_top = raw_scores
                .iter()
                .map(|(_, s)| *s)
                .fold(0.0f64, f64::max);
            let denom = subj_top.max(bridge_subj_top).max(1e-9);
            raw_scores.sort_by(|a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.0.cmp(&b.0))
            });
            let raised: std::collections::HashMap<FactId, f64> = raw_scores
                .into_iter()
                .take(BRIDGE_SUBJECT_TOPK)
                .map(|(id, s)| (id, params.bridge_subject_alpha * (s / denom).min(1.0) * top))
                .collect();
            for (id, sc) in bridge.iter_mut() {
                if let Some(floor) = raised.get(id) {
                    if *floor > *sc {
                        *sc = *floor;
                    }
                }
            }
            bridge.sort_by(|a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.0.cmp(&b.0))
            });
        }
    }
    scored.extend(bridge);
    // Cycle 82 seed-side title inheritance pricing toggle
    // (SPEC §12.82): the defining purpose fact of a glossed
    // family sits at 0.45-0.49x top while member facts of the
    // same owner pack; companion (gain/floor-exempt),
    // purpose-score boost forms bought no sealed reach. This
    // seed-side form raises a defining candidate (purpose
    // predicate, subject last component = capitalised title
    // file stem, the class-file convention of §12.80) to
    // `BABELEA_SEED_TITLE_ALPHA` times the best other
    // candidate score sharing its source title, before the
    // pack floor and gain race see it, on code-shaped
    // surfaces only. Default 0 = off.
    let title_alpha: f64 = std::env::var("BABELEA_SEED_TITLE_ALPHA")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0.0);
    if title_alpha > 0.0 && code_shaped_seeds(store, &scored) {
        // Best and second-best score per title, so a defining
        // fact never inherits from itself.
        let mut best: std::collections::HashMap<String, (FactId, f64, f64)> =
            std::collections::HashMap::new();
        for (id, s) in &scored {
            if let Some(title) = store
                .get(*id)
                .and_then(|f| f.source.title.clone())
            {
                let e = best.entry(title).or_insert((*id, 0.0, 0.0));
                if *s > e.1 {
                    e.2 = e.1;
                    e.0 = *id;
                    e.1 = *s;
                } else if *s > e.2 {
                    e.2 = *s;
                }
            }
        }
        for (id, score) in scored.iter_mut() {
            let Some(f) = store.get(*id) else { continue };
            let defining = f.predicate.as_deref().is_some_and(|p| {
                p.split(' ').any(|w| w == "purpose")
            }) && match (&f.subject, &f.source.title) {
                (Some(subj), Some(title)) => {
                    let stem = title
                        .rsplit('/')
                        .next()
                        .unwrap_or(title)
                        .split('.')
                        .next()
                        .unwrap_or("");
                    stem.chars()
                        .next()
                        .is_some_and(|c| c.is_ascii_uppercase())
                        && subj.rsplit("::").next() == Some(stem)
                }
                _ => false,
            };
            if defining {
                if let Some(title) = &f.source.title {
                    if let Some((best_id, best_s, second_s)) =
                        best.get(title)
                    {
                        let other = if *best_id == *id {
                            *second_s
                        } else {
                            *best_s
                        };
                        let raised = title_alpha * other;
                        if raised > *score {
                            *score = raised;
                        }
                    }
                }
            }
        }
    }
    (scored, seed_count)
}

/// One round of bridge expansion: active facts that share an entity
/// surface with any seed fact but were not themselves retrieved.
/// Round count is fixed by the structure, not decided by the reader.
///
/// Historical flat form, kept for the recorded bench exports that
/// reproduce earlier packs exactly; new callers use
/// [`expand_bridge_scored`] via [`candidates_for_query`].
pub fn expand_bridge(store: &Store, seeds: &[(FactId, f64)]) -> Vec<FactId> {
    let seed_ids: std::collections::HashSet<FactId> = seeds.iter().map(|(id, _)| *id).collect();
    let mut bridge_surfaces = std::collections::HashSet::new();
    for (id, _) in seeds {
        if let Some(f) = store.get(*id) {
            for e in &f.entities {
                bridge_surfaces.insert(e.surface.clone());
            }
        }
    }
    if bridge_surfaces.is_empty() {
        return Vec::new();
    }
    let mut out: Vec<FactId> = store
        .active_facts()
        .filter(|f| !seed_ids.contains(&f.id))
        .filter(|f| f.entities.iter().any(|e| bridge_surfaces.contains(&e.surface)))
        .map(|f| f.id)
        .collect();
    out.sort_unstable();
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::O200kTokenizer;

    #[test]
    fn content_token_classification_by_script() {
        let tok = O200kTokenizer::new();
        let one = |s: &str| tok.encode_text(s)[0];
        // Single Latin letters and digits stay non-content (the
        // " I" / " a" accident class the gate was built against).
        assert!(!is_content_token(&tok, one("I")));
        assert!(!is_content_token(&tok, one("a")));
        assert!(!is_content_token(&tok, one("5")));
        // Function words at any length stay non-content.
        assert!(!is_content_token(&tok, one("the")));
        // Single CJK characters are content units: o200k splits
        // ドイツ into ド/イ/ツ and オリッサ into オ/リ/ッ/サ.
        for s in ["ド", "州", "首", "都"] {
            assert!(is_content_token(&tok, one(s)), "{s} must be content");
        }
        // Multi-character tokens are content in either script.
        assert!(is_content_token(&tok, one("capital")));
        assert!(is_content_token(&tok, one("首都")));
        // Japanese particles and orthographic fragments are
        // function tokens, not evidence (SPEC §11.7).
        for p in ["は", "が", "を", "に", "の", "へ", "で", "と", "も", "か", "・", "ー"] {
            assert!(!is_content_token(&tok, one(p)), "{p} must not be content");
        }
    }

    #[test]
    fn interrogative_properties_by_answer_type() {
        // Cycle 4: interrogative expressions map to property ids
        // by answer type; advice/procedure shapes map to nothing.
        assert!(interrogative_properties("パリはどこにある？").contains(&"P131"));
        assert!(interrogative_properties("フランスの中心都市はどこ？").contains(&"P36"));
        assert!(interrogative_properties("亡くなったのはいつ？").contains(&"P570"));
        assert!(interrogative_properties("ウィキペディアは誰が作った？").contains(&"P170"));
        assert_eq!(interrogative_properties("フランスの言語は？"), vec!["P37"]);
        assert_eq!(interrogative_properties("何語が話されている？"), vec!["P37"]);
        assert!(interrogative_properties("ニュートンは何をしていた人？").contains(&"P106"));
        assert!(interrogative_properties("どこの国の人？").contains(&"P27"));
        // Bare 何 and どう are advice/procedure, not relation asks.
        assert!(interrogative_properties("今日の晩ご飯は何がいい？").is_empty());
        assert!(interrogative_properties("何を食べればいい？").is_empty());
        assert!(interrogative_properties("どうやって交換する？").is_empty());
        assert!(interrogative_properties("チョコレートケーキの作り方は？").is_empty());
        // English rows (exemption evidence, not gate evidence).
        assert!(interrogative_properties("Where is Paris?").contains(&"P131"));
        assert!(interrogative_properties("Who created Wikipedia?").contains(&"P170"));
        assert!(interrogative_properties("How do I bake a cake?").is_empty());
    }

    #[test]
    fn japanese_query_anchors_are_katakana_and_kanji_runs() {
        // Anchor weighting reached no Japanese query before the
        // script rule: the entity rules extract no suffix-less
        // Japanese name (SPEC §11.7).
        let tok = O200kTokenizer::new();
        let anchors = query_anchors(&tok, "フランスの首都は？");
        let texts: Vec<String> = anchors
            .iter()
            .map(|variants| tok.decode(&variants[0]))
            .collect();
        assert!(texts.contains(&"フランス".to_string()), "{texts:?}");
        assert!(texts.contains(&"首都".to_string()), "{texts:?}");
        let anchors = query_anchors(&tok, "カール・マルクスはどこで生まれた？");
        let texts: Vec<String> = anchors
            .iter()
            .map(|variants| tok.decode(&variants[0]))
            .collect();
        assert!(texts.contains(&"カール・マルクス".to_string()), "{texts:?}");
    }

    #[test]
    fn gate_entity_evidence_survives_bpe_boundary() {
        // Regression (SPEC §9.5): the sentence-initial entity of
        // the gold fact tokenizes differently mid-query, so token
        // overlap alone showed one shared content token and no
        // entity evidence, and the gate emptied the pack although
        // the gold fact was the top seed.
        let mut lines: Vec<String> = (0..40)
            .map(|i| format!("the topic{i} and the summary{i} cover the agenda{i}"))
            .collect();
        lines.push("Napoleon is a citizen of France.".into());
        lines.push("The capital of France is Paris.".into());
        let refs: Vec<&str> = lines.iter().map(|s| s.as_str()).collect();
        let (store, index, tok) = store_with(&refs);
        let query = "What is the capital of the country Napoleon is a citizen of?";
        let qt = tok.encode_text(query);
        let cq = content_query_tokens(&tok, &qt);
        let gold = store
            .active_facts()
            .find(|f| tok.decode(&f.block.tokens).starts_with("Napoleon is a citizen"))
            .expect("gold fact");
        let ev = gate_evidence(&index, gold, &cq, &qt, &tok);
        assert!(ev.entity_shared, "query names Napoleon whole: {ev:?}");
        let (scored, _) = candidates_for_query(&store, &index, &tok, query, &[], 64);
        let packed = crate::pack::pack(
            &store,
            &index,
            &tok,
            &qt,
            &scored,
            &crate::pack::PackConfig::default(),
        );
        assert!(
            packed.facts.contains(&gold.id),
            "gold fact must pack, pack={:?}",
            packed
                .facts
                .iter()
                .map(|id| tok.decode(&store.get(*id).unwrap().block.tokens))
                .collect::<Vec<_>>()
        );
    }

    fn store_with(lines: &[&str]) -> (Store, Index, O200kTokenizer) {
        let tok = O200kTokenizer::new();
        let mut store = Store::new();
        let mut index = Index::new();
        for line in lines {
            crate::ingest::ingest(
                &mut store,
                &mut index,
                &crate::atomize::SentenceAtomizer,
                &tok,
                line,
                "test",
                0,
            );
        }
        (store, index, tok)
    }

    #[test]
    fn anchor_bonus_needs_whole_identifier_not_part() {
        // Coding-bench distractor shape (SPEC §12.5): the braskel
        // fact shares the identifier part "window" with the state
        // identifier qv_window; only the fact mentioning qv_window
        // whole earns the anchor bonus.
        let mut lines: Vec<String> = (0..40)
            .map(|i| format!("the topic{i} and the summary{i} cover the agenda{i}"))
            .collect();
        lines.push("qv_window(seq, size, stride) cuts a sequence into windows.".into());
        lines.push("The braskel window function keeps the final partial window.".into());
        let refs: Vec<&str> = lines.iter().map(|s| s.as_str()).collect();
        let (store, index, tok) = store_with(&refs);
        let query = "qv_window window seq size stride";
        let (scored, seeds) =
            candidates_for_query(&store, &index, &tok, query, &["qv_window".to_string()], 64);
        assert!(seeds >= 2);
        let text = |id: FactId| tok.decode(&store.get(id).unwrap().block.tokens);
        let gold = scored.iter().find(|(id, _)| text(*id).starts_with("qv_window"));
        let distractor = scored.iter().find(|(id, _)| text(*id).contains("braskel"));
        let (gold, distractor) = (gold.expect("gold seed"), distractor.expect("distractor seed"));
        assert!(
            gold.1 > distractor.1 * 1.5,
            "whole-identifier fact {} must separate from part-only distractor {}",
            gold.1,
            distractor.1
        );
    }

    #[test]
    fn anchor_bonus_matches_mid_sentence_entity() {
        // BPE boundary: the query entity "France" tokenizes
        // differently from mid-sentence " France" in the gold fact;
        // the anchor variants must still match (SPEC §12.5).
        let mut lines: Vec<String> = (0..40)
            .map(|i| format!("the topic{i} and the summary{i} cover the agenda{i}"))
            .collect();
        lines.extend((0..10).map(|i| format!("The capital of Land{i} is City{i}.")));
        lines.push("The capital of France is Paris.".into());
        let refs: Vec<&str> = lines.iter().map(|s| s.as_str()).collect();
        let (store, index, tok) = store_with(&refs);
        let (scored, _) =
            candidates_for_query(&store, &index, &tok, "What is the capital of France?", &[], 64);
        let top_text = tok.decode(&store.get(scored[0].0).unwrap().block.tokens);
        assert!(
            top_text.contains("Paris"),
            "gold capital fact must be the top seed, got: {top_text}"
        );
        let band = scored
            .iter()
            .filter(|(id, _)| {
                tok.decode(&store.get(*id).unwrap().block.tokens).contains("Land")
            })
            .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap())
            .expect("band seed");
        assert!(
            scored[0].1 > band.1 * 1.5,
            "gold {} must separate from template band {}",
            scored[0].1,
            band.1
        );
    }

    #[test]
    fn bridge_score_prices_hub_entities_down() {
        // A bridge fact reached through a hub entity (mentioned by
        // many facts) scores far below one reached through a
        // specific entity, from the same seed score (SPEC §12.5).
        let mut lines: Vec<String> = vec![
            "Odisha is located in India.".into(),
            "The capital of Odisha is Bhubaneswar.".into(),
        ];
        for i in 0..60 {
            lines.push(format!("Town{i} is located in India."));
        }
        for i in 0..40 {
            lines.push(format!("the topic{i} and the summary{i} cover the agenda{i}"));
        }
        let refs: Vec<&str> = lines.iter().map(|s| s.as_str()).collect();
        let (store, index, tok) = store_with(&refs);
        let seed_id = store
            .active_facts()
            .find(|f| tok.decode(&f.block.tokens).starts_with("Odisha is located"))
            .map(|f| f.id)
            .expect("seed fact");
        let bridge = expand_bridge_scored(&store, &[(seed_id, 20.0)]);
        let text = |id: FactId| tok.decode(&store.get(id).unwrap().block.tokens);
        let specific = bridge
            .iter()
            .find(|(id, _)| text(*id).contains("Bhubaneswar"))
            .expect("specific bridge fact");
        let hub = bridge
            .iter()
            .find(|(id, _)| text(*id).starts_with("Town1 "))
            .expect("hub bridge fact");
        assert!(
            specific.1 > hub.1 * 2.0,
            "specific-entity bridge {} must dominate hub bridge {}",
            specific.1,
            hub.1
        );
        let _ = index;
    }

    #[test]
    fn anchor_parity_sentence_initial_subject_not_underpriced() {
        // Cycle 7 (SPEC §9.7): "Paris is located in France."
        // mentions the query entity sentence-initially, where
        // BPE gives it a different token from the query's
        // mid-sentence form, so the plain score counts the
        // anchor zero times. Parity tops the anchor up to
        // ANCHOR_WEIGHT times its surprisal, putting the direct
        // subject fact in the same band as object-mention facts
        // ("Victor Hugo died in Paris.") instead of a third
        // below it — the gap that crowded the Paris gold fact
        // out of the top-64 seeds behind derived conclusions.
        let mut lines: Vec<String> = (0..40)
            .map(|i| format!("the topic{i} and the summary{i} cover the agenda{i}"))
            .collect();
        lines.push("Paris is located in France.".into());
        lines.push("Victor Hugo died in Paris.".into());
        lines.push("The capital of France is Paris.".into());
        for i in 0..10 {
            lines.push(format!("Person{i} is a citizen of France."));
        }
        let refs: Vec<&str> = lines.iter().map(|s| s.as_str()).collect();
        let (store, index, tok) = store_with(&refs);
        let (scored, _) = candidates_for_query(&store, &index, &tok, "Where is Paris?", &[], 64);
        let text = |id: FactId| tok.decode(&store.get(id).unwrap().block.tokens);
        let gold = scored
            .iter()
            .find(|(id, _)| text(*id).starts_with("Paris is located"))
            .expect("gold seed");
        let object = scored
            .iter()
            .find(|(id, _)| text(*id).contains("died in Paris"))
            .expect("object-mention seed");
        assert!(
            gold.1 > object.1 * 0.9,
            "subject fact {} must sit in the object-mention band {}",
            gold.1,
            object.1
        );
        // Derived conclusions mentioning Paris are discounted
        // below the direct subject fact.
        let derived = scored
            .iter()
            .find(|(id, _)| text(*id).contains("whose capital is Paris"))
            .expect("derived seed");
        assert!(
            derived.1 < gold.1,
            "derived conclusion {} must rank below direct gold {}",
            derived.1,
            gold.1
        );
    }
    #[test]
    fn surface_fold_matches_sentence_initial_word() {
        // Cycle 16 (SPEC §12.16): a sentence-initial capitalised
        // word folds to its lowercase word form in the index
        // surface, so the query's lowercase form matches it.
        let (store, index, tok) = store_with(&[
            "The fishing fleet stayed in port through the season (winter storms) while the harbour remained closed to traffic.",
            "The committee approved the budget and published the annual report for the members.",
        ]);
        let fact = store
            .active_facts()
            .find(|f| tok.decode(&f.block.tokens).contains("winter storms"))
            .expect("winter fact");
        let folded = tok.encode_text(" winter");
        assert!(
            folded.iter().all(|t| fact.surface_tokens.contains(t)),
            "folded form of the sentence-initial word is in the surface"
        );
        let (scored, _) =
            candidates_for_query(&store, &index, &tok, "What did winter storms close?", &[], 64);
        assert!(
            scored.iter().any(|(id, _)| *id == fact.id),
            "folded match retrieves the fact"
        );
    }

    #[test]
    fn bridge_max_raises_weak_seed_reachable_by_bridge() {
        // Cycle 16 (SPEC §12.16): a seed that is also reachable
        // in one entity hop from a stronger seed keeps the
        // better bridge-path score.
        let mut lines: Vec<String> = (0..40)
            .map(|i| format!("the topic{i} and the summary{i} cover the agenda{i}"))
            .collect();
        lines.push("Alice founded the Acme Corporation in Springfield.".into());
        lines.push("The Acme Corporation headquarters building stands beside the river.".into());
        let refs: Vec<&str> = lines.iter().map(|s| s.as_str()).collect();
        let (store, index, tok) = store_with(&refs);
        let query = "Who founded the Acme Corporation?";
        let qt = tok.encode_text(query);
        let anchors = query_anchors(&tok, query);
        let seeds = retrieve_with_anchors(&index, &store, &qt, &anchors, 64);
        let hq = store
            .active_facts()
            .find(|f| tok.decode(&f.block.tokens).contains("headquarters"))
            .expect("hq fact");
        let (scored, _) = candidates_for_query(&store, &index, &tok, query, &[], 64);
        let raised = scored
            .iter()
            .find(|(id, _)| *id == hq.id)
            .map(|(_, s)| *s)
            .expect("hq candidate");
        if let Some((_, seed_score)) = seeds.iter().find(|(id, _)| *id == hq.id) {
            assert!(
                raised >= *seed_score,
                "bridge-max never lowers a seed score ({raised} vs {seed_score})"
            );
        }
        assert!(raised > 0.0);
    }

    #[test]
    fn store_scale_ramp_endpoints() {
        // Cycle 20 (§12.20): measured endpoints are the
        // 4,812-fact small corpus (ramp 0, pre-cycle-20 rules)
        // and the 291,731-fact large corpus (ramp 1).
        assert_eq!(store_scale_ramp(0), 0.0);
        assert_eq!(store_scale_ramp(4812), 0.0);
        assert_eq!(store_scale_ramp(8192), 0.0);
        assert!((store_scale_ramp(65536) - 0.6).abs() < 1e-9);
        assert_eq!(store_scale_ramp(262144), 1.0);
        assert_eq!(store_scale_ramp(291731), 1.0);
    }

    #[test]
    fn typed_evidence_veto_reads_best_evidence_not_seed_tail() {
        // Cycle 36 (SPEC §12.36): short relation-typed evidence
        // at the top of the seed list vetoes the prose regime
        // even when the seed tail is long foreign facts; long
        // best evidence, or no relation-typed match, does not.
        let long = "The committee published a lengthy report describing how the \
                    capital expenditure programme would reshape the regional \
                    transport network over the coming decade and beyond.";
        let mut lines: Vec<String> = vec![
            "The capital of Odisha is Bhubaneswar.".into(),
            "The capital of France is Paris.".into(),
            "The capital of Germany is Berlin.".into(),
            "The capital of Japan is Tokyo.".into(),
            "The capital of Italy is Rome.".into(),
            "The capital of Spain is Madrid.".into(),
            "The capital of Norway is Oslo.".into(),
            "The capital of Sweden is Stockholm.".into(),
        ];
        for i in 0..24 {
            lines.push(long.replace("committee", &format!("committee{i}")));
        }
        let refs: Vec<&str> = lines.iter().map(|s| s.as_str()).collect();
        let (store, index, tok) = store_with(&refs);
        let query = "What is the capital of Odisha?";
        let qt = tok.encode_text(query);
        let find = |needle: &str| {
            store
                .active_facts()
                .find(|f| tok.decode(&f.block.tokens).contains(needle))
                .map(|f| f.id)
                .expect(needle)
        };
        let typed: Vec<(FactId, f64)> = [
            "Odisha",
            "France",
            "Germany",
            "Japan",
            "Italy",
            "Spain",
            "Norway",
            "Sweden",
        ]
        .iter()
        .map(|n| (find(n), 10.0))
        .collect();
        let longs: Vec<(FactId, f64)> = store
            .active_facts()
            .filter(|f| tok.decode(&f.block.tokens).contains("committee"))
            .map(|f| (f.id, 1.0))
            .collect();
        assert!(longs.len() >= 16, "long foreign facts present");
        // Typed best evidence + long tail: veto.
        let mut scored = typed.clone();
        scored.extend(longs.iter().copied());
        assert!(typed_evidence_veto(&store, &index, &tok, &qt, &scored, 22));
        // Long best evidence (prose shape): no veto, even with a
        // typed fact further down the list.
        let mut scored = longs.clone();
        scored.extend(typed.iter().copied());
        assert!(!typed_evidence_veto(&store, &index, &tok, &qt, &scored, 22));
        // Short best evidence but the query shares only the
        // entity with the typed facts, not the relation: no veto.
        let qt2 = tok.encode_text("What is the weather in Odisha?");
        assert!(!typed_evidence_veto(&store, &index, &tok, &qt2, &typed, 22));
    }

    #[test]
    fn prose_bridge_gamma_ramp_endpoints() {
        // Cycle 33 (§12.33): gamma 1 through the mixed-store
        // scale where the tax was measured (74,825 facts),
        // gamma 2 at the HotpotQA large scale (291,731).
        assert_eq!(prose_bridge_gamma_ramp(4812), 1.0);
        assert_eq!(prose_bridge_gamma_ramp(74825), 1.0);
        assert_eq!(prose_bridge_gamma_ramp(131072), 1.0);
        assert!((prose_bridge_gamma_ramp(185364) - 1.5).abs() < 0.01);
        assert_eq!(prose_bridge_gamma_ramp(262144), 2.0);
        assert_eq!(prose_bridge_gamma_ramp(291731), 2.0);
    }

    #[test]
    fn code_shaped_seeds_discriminates_qualified_names() {
        // Cycle 40 (§12.40): at least half of the seeds carrying
        // the qualified-name `::` convention marks a code surface;
        // prose seeds never fire, and empty seeds never fire.
        use crate::ingest::{ingest_raw_facts, RawFact};
        let tok = O200kTokenizer::new();
        let mut store = Store::new();
        let mut index = Index::new();
        let raw = |statement: &str| RawFact {
            statement: statement.into(),
            source_span: (0, 0),
            aliases: Vec::new(),
            title: None,
        };
        ingest_raw_facts(&mut store, &mut index, &tok, &[
            raw("strings::Join purpose: Join concatenates the elements of its first argument to create a single string."),
            raw("strings::Split purpose: Split slices a string into all substrings separated by a separator."),
            raw("Paris is the capital of France."),
            raw("Berlin is the capital of Germany."),
        ], "test", 0);
        let ids: Vec<(FactId, f64)> = store.active_facts().map(|f| (f.id, 1.0)).collect();
        assert_eq!(ids.len(), 4);
        let code: Vec<_> = ids.iter().copied().filter(|(id, _)| {
            store.get(*id).is_some_and(|f| {
                f.subject.as_deref().is_some_and(|s| s.contains("::"))
            })
        }).collect();
        let prose: Vec<_> = ids.iter().copied()
            .filter(|id| !code.contains(id)).collect();
        assert_eq!(code.len(), 2, "qualified subjects ingested: {code:?}");
        assert!(code_shaped_seeds(&store, &code));
        assert!(!code_shaped_seeds(&store, &prose));
        // Half code is the threshold: 2 code + 2 prose fires,
        // 1 code + 2 prose does not.
        assert!(code_shaped_seeds(&store, &ids));
        let mut mixed = prose.clone();
        mixed.push(code[0]);
        assert!(!code_shaped_seeds(&store, &mixed));
        assert!(!code_shaped_seeds(&store, &[]));
    }

    #[test]
    fn bridge_subject_rescoring_raises_name_matching_tail_fact() {
        // Cycle 43 (§12.43): on code-shaped seeds, a bridge-tail
        // fact whose subject name the query names is raised
        // toward alpha * top; alpha 0 reproduces the old score.
        use crate::ingest::{ingest_raw_facts, RawFact};
        let tok = O200kTokenizer::new();
        let mut store = Store::new();
        let mut index = Index::new();
        let raw = |statement: &str, subject: &str| RawFact {
            statement: statement.into(),
            source_span: (0, 0),
            aliases: vec![(subject.into(), "strings".into())],
            title: None,
        };
        ingest_raw_facts(&mut store, &mut index, &tok, &[
            raw("strings::Split purpose: Split slices a string into substrings separated by a separator; strings::Join is the inverse operation.", "strings::Split"),
            raw("strings::Fields purpose: Fields splits a string around each run of whitespace.", "strings::Fields"),
            raw("strings::Join purpose: Join concatenates the elements with glue between them.", "strings::Join"),
            raw("bytes::Buffer purpose: Buffer is a variable-sized buffer of bytes.", "bytes::Buffer"),
            raw("bytes::Reader purpose: Reader reads from a byte slice.", "bytes::Reader"),
            raw("sort::Slice purpose: Slice sorts the provided slice.", "sort::Slice"),
            raw("strings::Split is a function in package strings.", "strings::Split"),
            raw("strings::Fields is a function in package strings.", "strings::Fields"),
            raw("strings::Join is a function in package strings.", "strings::Join"),
        ], "test", 0);
        let gold = store.active_facts()
            .find(|f| f.subject.as_deref() == Some("strings::Join")
                && tok.decode(&f.block.tokens).contains("is a function"))
            .expect("gold fact").id;
        let score_of = |alpha: f64| {
            let params = RegimeParams { bridge_subject_alpha: alpha, ..RegimeParams::adopted() };
            let (scored, seed_count) = candidates_for_query_params(
                &store, &index, &tok, "split a string by separator then join the pieces",
                &[], 2, &params);
            assert!(scored.iter().skip(seed_count).any(|(id, _)| *id == gold),
                    "gold must be bridge tail: {scored:?}");
            scored.iter().find(|(id, _)| *id == gold).map(|(_, s)| *s).unwrap()
        };
        assert!(score_of(BRIDGE_SUBJECT_ALPHA) > score_of(0.0),
                "subject rescoring must raise the name-matching tail fact");
    }

    #[test]
    fn drop_short_tokens_keeps_content_and_cjk() {
        // Cycle 62: the code-shaped seed filter drops
        // sub-two-character non-CJK query tokens ("C", "I")
        // and keeps content words, function words, and
        // single CJK characters.
        let tok = O200kTokenizer::new();
        let qt = tok.encode_text("How do I find the length in C? \u{6771}");
        let kept = drop_short_tokens(&tok, &qt);
        let text = tok.decode(&kept);
        assert!(!text.contains(" I"), "{text}");
        assert!(!text.contains(" C"), "{text}");
        assert!(text.contains("find"), "{text}");
        assert!(text.contains("the"), "{text}");
        assert!(text.contains('\u{6771}'), "{text}");
    }

    #[test]
    fn interrogative_properties_enforces_ascii_word_boundaries() {
        assert!(interrogative_properties("Tell me the whole story.").is_empty());
        assert!(interrogative_properties("There is nowhere left to go.").is_empty());
        assert!(interrogative_properties("Call whenever you are ready.").is_empty());
        assert!(!interrogative_properties("Who wrote Hamlet?").is_empty());
        assert!(!interrogative_properties("Where is Paris?").is_empty());
        assert!(!interrogative_properties("When was it founded?").is_empty());
        assert!(!interrogative_properties("パリはどこにある？").is_empty());
    }

    #[test]
    fn is_content_token_rejects_pure_punctuation_tokens() {
        let tok = O200kTokenizer::new();
        for sym in ["::", "->", "==", "()", "..."] {
            for t in tok.encode_text(sym) {
                assert!(
                    !is_content_token(&tok, t),
                    "punctuation token {sym:?} decoded as {:?} must not be content",
                    tok.decode(&[t])
                );
            }
        }
    }

    #[test]
    fn score_with_anchor_weight_never_penalizes_below_one() {
        use crate::ingest::{ingest_raw_facts, RawFact};
        let tok = O200kTokenizer::new();
        let mut store = Store::new();
        let mut index = Index::new();
        ingest_raw_facts(
            &mut store,
            &mut index,
            &tok,
            &[RawFact {
                statement: "quorvex::qv_seal computes the authentication tag.".into(),
                source_span: (0, 0),
                aliases: Vec::new(),
                title: None,
            }],
            "test",
            0,
        );
        let fact = store.active_facts().next().unwrap();
        let qtokens = tok.encode_text("quorvex::qv_seal authentication tag");
        let qset: std::collections::HashSet<TokenId> = qtokens.iter().copied().collect();
        let anchors = vec![anchor_variants(&tok, "quorvex::qv_seal")];
        let plain = score_set(&index, fact, &qset);
        let weighted_zero = score_with_anchor_weight(&index, fact, &qset, &anchors, 0.0);
        let weighted_half = score_with_anchor_weight(&index, fact, &qset, &anchors, 0.5);
        assert!(
            weighted_zero >= plain - 1e-9,
            "weight 0.0 must not penalize anchor match: {weighted_zero} < {plain}"
        );
        assert!(
            weighted_half >= plain - 1e-9,
            "weight 0.5 must not penalize anchor match: {weighted_half} < {plain}"
        );
    }

    #[test]
    fn bridge_subject_alpha_preserves_ranking_when_seeds_lack_subject_match() {
        use crate::ingest::{ingest_raw_facts, RawFact};
        let tok = O200kTokenizer::new();
        let mut store = Store::new();
        let mut index = Index::new();
        let raw = |statement: &str, subject: &str| RawFact {
            statement: statement.into(),
            source_span: (0, 0),
            aliases: vec![(subject.into(), "bridge_hub".into())],
            title: None,
        };
        // Seed facts match "alpha pipeline" in body and mention pkg::Join and pkg::Join_Rarewidget
        // so both enter the bridge tail, while seed subjects ("core::SeedOne", "core::SeedTwo")
        // share NO word with the query -> subj_top == 0.
        ingest_raw_facts(
            &mut store,
            &mut index,
            &tok,
            &[
                raw("core::SeedOne runs alpha pipeline and delegates to pkg::Join and pkg::Join_Rarewidget.", "core::SeedOne"),
                raw("core::SeedTwo runs alpha pipeline and coordinates pkg::Join with pkg::Join_Rarewidget.", "core::SeedTwo"),
                raw("pkg::Join is a utility function in module pkg.", "pkg::Join"),
                raw("pkg::Join_Rarewidget is a utility function in module pkg.", "pkg::Join_Rarewidget"),
                raw("misc::NoiseA mentions join only.", "misc::NoiseA"),
                raw("misc::NoiseB mentions join only.", "misc::NoiseB"),
                raw("misc::NoiseC mentions join only.", "misc::NoiseC"),
            ],
            "test",
            0,
        );
        let weak_id = store
            .active_facts()
            .find(|f| f.subject.as_deref() == Some("pkg::Join"))
            .unwrap()
            .id;
        let strong_id = store
            .active_facts()
            .find(|f| f.subject.as_deref() == Some("pkg::Join_Rarewidget"))
            .unwrap()
            .id;
        assert_ne!(weak_id, strong_id);

        let params = RegimeParams {
            bridge_subject_alpha: BRIDGE_SUBJECT_ALPHA,
            ..RegimeParams::adopted()
        };
        let (scored, _) = candidates_for_query_params(
            &store,
            &index,
            &tok,
            "alpha pipeline join rarewidget",
            &[],
            2,
            &params,
        );
        let weak_score = scored.iter().find(|(id, _)| *id == weak_id).map(|(_, s)| *s).unwrap();
        let strong_score = scored.iter().find(|(id, _)| *id == strong_id).map(|(_, s)| *s).unwrap();
        assert!(
            strong_score > weak_score,
            "stronger subject match must outrank weaker match even when seeds have subj_top == 0: strong={strong_score}, weak={weak_score}"
        );
    }
}
