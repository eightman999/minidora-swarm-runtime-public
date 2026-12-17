//! Rule-based entity typing, v1.
//!
//! Deterministic surface rules only — no model, no dictionary files:
//!
//! - **Dates**: spans found by [`crate::resolve::find_dates`].
//! - **Numbers**: digit runs, including comma-grouped and decimal forms.
//! - **English proper nouns**: runs of capitalized words. Runs of 2+
//!   count anywhere. A single capitalized word counts when it is not
//!   sentence-initial, and also at sentence start unless it is a
//!   closed-class function word (determiner, pronoun, preposition,
//!   auxiliary, conjunction — see `FUNCTION_WORDS`): in
//!   fact-style statements a sentence-initial content word that is
//!   capitalized is a proper noun, while ordinary sentence starts
//!   are overwhelmingly function words (draft rule). Runs containing
//!   an organization word (University, Inc, ...) are Organizations,
//!   otherwise Persons. Month names are excluded (they belong to
//!   dates).
//! - **Qualified code paths**: `module::symbol` / `Type::method`
//!   identifier paths (cycle 21, SPEC §12.21) are entities of kind
//!   `Other`, so AST facts about one symbol bridge to each other
//!   through the symbol surface and an issue naming the qualified
//!   symbol anchors. A bare snake_case identifier is not an entity:
//!   prose and the coding-spec surface use those as ordinary words,
//!   and typing them would re-key subject/predicate derivation
//!   there. The `::` separator is what marks a name as qualified.
//! - **Japanese suffix patterns**: a CJK run before さん/氏/先生 is a
//!   Person (surface excludes the honorific); before 県/市/区/町/村/駅
//!   a Place (suffix included); before 株式会社/大学/学校 an
//!   Organization (suffix included); 株式会社 as a prefix also starts
//!   an Organization. The run is the maximal CJK sequence before the
//!   suffix, at most `MAX_RUN` chars, and stops at particle characters
//!   (は/が/を/に/の/も/と/へ/で), which act as boundaries (draft rule).
//!
//! Overlaps resolve in favour of the earliest, then longest, span.
//! Results are in text order, deduplicated by (surface, kind).

use crate::fact::{Entity, EntityKind};
use crate::resolve::find_dates;
use crate::tokenizer::Tokenizer;

/// Maximum CJK run length taken as an entity stem (draft rule).
const MAX_RUN: usize = 12;

const PARTICLES: [char; 9] = ['は', 'が', 'を', 'に', 'の', 'も', 'と', 'へ', 'で'];

const ORG_WORDS: [&str; 10] = [
    "University",
    "Inc",
    "Corp",
    "Corporation",
    "Company",
    "Institute",
    "School",
    "College",
    "Labs",
    "Systems",
];

/// Closed-class English function words. A lone sentence-initial
/// capitalized word in this set is an ordinary sentence start, not a
/// proper noun (draft rule, see module docs). Content words are
/// deliberately absent: the set is closed-class only, so it does not
/// grow with vocabulary.
const FUNCTION_WORDS: [&str; 74] = [
    "The", "A", "An", "This", "That", "These", "Those", "It", "Its",
    "He", "She", "They", "We", "You", "His", "Her", "Their", "Our",
    "My", "Your", "In", "On", "At", "By", "For", "With", "From", "To",
    "Of", "And", "But", "Or", "If", "When", "While", "As", "After",
    "Before", "During", "However", "Then", "There", "Here", "Not",
    "No", "Do", "Does", "Did", "Is", "Are", "Was", "Were", "Be",
    "Been", "Has", "Have", "Had", "Will", "Would", "Can", "Could",
    "May", "Might", "Must", "Shall", "Should",
    // Interrogatives (cycle 18): "Who is taller…", "How many…"
    // opened entity runs and anchored nothing.
    "Who", "Whom", "Whose", "What", "Where", "Why", "How", "Which",
];

/// Function words that can open a capitalized run without being
/// part of the name ("Is Carol here?", "The Kyoto University ..."):
/// leading occurrences are trimmed from a run before typing. Words
/// that are also common name components ("Will", "May") are
/// deliberately absent, so names like "Will Smith" stay intact.
const RUN_TRIM_WORDS: [&str; 36] = [
    "The", "A", "An", "This", "That", "It", "He", "She", "They", "We",
    "Is", "Are", "Was", "Were", "Do", "Does", "Did", "Has", "Have",
    "Had", "Been",
    // Modals and interrogatives opening a question run (cycle
    // 18: "Can Corridge Ithford be satisfied?" typed the whole
    // run as one entity). "Will"/"May" stay absent (name
    // components), as above.
    "Can", "Could", "Would", "Should", "Must", "Might", "Shall",
    "Who", "Whom", "Whose", "What", "Where", "Why", "How", "Which",
];

const MONTH_WORDS: [&str; 23] = [
    "Jan", "January", "Feb", "February", "Mar", "March", "Apr", "April", "May", "Jun", "June",
    "Jul", "July", "Aug", "August", "Sep", "September", "Oct", "October", "Nov", "November",
    "Dec", "December",
];

fn is_cjk(c: char) -> bool {
    matches!(c,
        '\u{3040}'..='\u{30FF}'   // hiragana + katakana
        | '\u{4E00}'..='\u{9FFF}' // kanji
        | '\u{FF66}'..='\u{FF9D}' // halfwidth katakana
    )
}

struct Candidate {
    start: usize,
    end: usize,
    surface: String,
    kind: EntityKind,
}

/// Char-index table for `text`: (byte position, char) in order.
fn char_table(text: &str) -> Vec<(usize, char)> {
    text.char_indices().collect()
}

fn hits_barrier(barriers: &[(usize, usize)], start: usize, end: usize) -> bool {
    barriers.iter().any(|(s, e)| start < *e && end > *s)
}

/// Maximal CJK run ending just before byte `end` (exclusive), walking
/// backwards; stops at particles, non-CJK, and already-claimed entity
/// spans (`barriers`), and caps at MAX_RUN chars.
/// Returns (start byte, surface).
fn cjk_run_before(
    chars: &[(usize, char)],
    text: &str,
    end: usize,
    barriers: &[(usize, usize)],
) -> Option<(usize, String)> {
    // Index of the last char starting before `end`.
    let mut idx = chars.iter().rposition(|(b, _)| *b < end)?;
    let mut start = end;
    let mut count = 0;
    loop {
        let (b, c) = chars[idx];
        if !is_cjk(c)
            || PARTICLES.contains(&c)
            || count >= MAX_RUN
            || hits_barrier(barriers, b, b + c.len_utf8())
        {
            break;
        }
        start = b;
        count += 1;
        if idx == 0 {
            break;
        }
        idx -= 1;
    }
    if count == 0 {
        return None;
    }
    Some((start, text[start..end].to_string()))
}

/// Maximal CJK run starting at byte `start`; stops at particles,
/// non-CJK, and already-claimed spans, caps at MAX_RUN chars.
/// Returns (end byte, surface).
fn cjk_run_after(
    chars: &[(usize, char)],
    text: &str,
    start: usize,
    barriers: &[(usize, usize)],
) -> Option<(usize, String)> {
    let idx = chars.iter().position(|(b, _)| *b == start)?;
    let mut end = start;
    let mut count = 0;
    for &(b, c) in &chars[idx..] {
        if !is_cjk(c)
            || PARTICLES.contains(&c)
            || count >= MAX_RUN
            || hits_barrier(barriers, b, b + c.len_utf8())
        {
            break;
        }
        end = b + c.len_utf8();
        count += 1;
    }
    if count == 0 {
        return None;
    }
    Some((end, text[start..end].to_string()))
}

fn japanese_candidates(text: &str) -> Vec<Candidate> {
    let chars = char_table(text);
    let mut out = Vec::new();

    // Suffix rules: (suffix, kind, include suffix in surface).
    const SUFFIXES: [(&str, EntityKind, bool); 15] = [
        ("さん", EntityKind::Person, false),
        ("先生", EntityKind::Person, false),
        ("氏", EntityKind::Person, false),
        ("都", EntityKind::Place, true),
        ("道", EntityKind::Place, true),
        ("府", EntityKind::Place, true),
        ("県", EntityKind::Place, true),
        ("市", EntityKind::Place, true),
        ("区", EntityKind::Place, true),
        ("町", EntityKind::Place, true),
        ("村", EntityKind::Place, true),
        ("駅", EntityKind::Place, true),
        ("株式会社", EntityKind::Organization, true),
        ("大学", EntityKind::Organization, true),
        ("学校", EntityKind::Organization, true),
    ];
    // Process occurrences in text order; each accepted candidate's full
    // span (stem + suffix) becomes a barrier so a later suffix's stem
    // cannot swallow an earlier entity (e.g. 田中氏は東京大学: the stem
    // of 大学 stops at the claimed 田中氏 span).
    let mut occurrences: Vec<(usize, &str, EntityKind, bool)> = Vec::new();
    for (suffix, kind, include) in SUFFIXES {
        for (pos, _) in text.match_indices(suffix) {
            occurrences.push((pos, suffix, kind, include));
        }
    }
    occurrences.sort_by_key(|(pos, _, _, _)| *pos);

    let mut barriers: Vec<(usize, usize)> = Vec::new();
    for (pos, suffix, kind, include) in occurrences {
        let full_end = pos + suffix.len();
        if hits_barrier(&barriers, pos, full_end) {
            continue;
        }
        // Right-boundary check: prevent splitting inside Kanji compounds (e.g. "東京市場" -> "東京市").
        if suffix.chars().last().is_some_and(crate::text_norm::is_kanji)
            && text[full_end..]
                .chars()
                .next()
                .is_some_and(crate::text_norm::is_kanji)
        {
            continue;
        }
        if let Some((start, stem)) = cjk_run_before(&chars, text, pos, &barriers) {
            barriers.push((start, full_end));
            if include {
                out.push(Candidate {
                    start,
                    end: full_end,
                    surface: format!("{stem}{suffix}"),
                    kind,
                });
            } else {
                out.push(Candidate {
                    start,
                    end: full_end,
                    surface: stem,
                    kind,
                });
            }
        }
    }

    // 株式会社 as a prefix: 株式会社 + following CJK run.
    for (pos, _) in text.match_indices("株式会社") {
        let after = pos + "株式会社".len();
        if hits_barrier(&barriers, pos, after) {
            continue;
        }
        if let Some((end, run)) = cjk_run_after(&chars, text, after, &barriers) {
            barriers.push((pos, end));
            out.push(Candidate {
                start: pos,
                end,
                surface: format!("株式会社{run}"),
                kind: EntityKind::Organization,
            });
        }
    }

    out
}

fn number_candidates(text: &str, taken: &[(usize, usize)]) -> Vec<Candidate> {
    let bytes = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i].is_ascii_digit() {
            let start = i;
            let mut seen_dot = false;
            while i < bytes.len()
                && (bytes[i].is_ascii_digit()
                    || bytes[i] == b','
                    || (bytes[i] == b'.' && !seen_dot))
            {
                if bytes[i] == b'.' {
                    seen_dot = true;
                }
                i += 1;
            }
            // Trim trailing separators so "123." at sentence end is "123".
            let mut end = i;
            while end > start && (bytes[end - 1] == b',' || bytes[end - 1] == b'.') {
                end -= 1;
            }
            if end > start && !taken.iter().any(|(s, e)| start < *e && end > *s) {
                out.push(Candidate {
                    start,
                    end,
                    surface: text[start..end].to_string(),
                    kind: EntityKind::Number,
                });
            }
        } else {
            i += 1;
        }
    }
    out
}

/// One whitespace-delimited word.
struct Word {
    /// Byte offset of the word's first char.
    start: usize,
    text: String,
}

fn words_of(text: &str) -> Vec<Word> {
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut start: Option<usize> = None;
    for (b, c) in text.char_indices() {
        if c.is_whitespace() {
            if let Some(s) = start.take() {
                spans.push((s, b));
            }
        } else if start.is_none() {
            start = Some(b);
        }
    }
    if let Some(s) = start.take() {
        spans.push((s, text.len()));
    }
    spans
        .into_iter()
        .map(|(s, e)| Word {
            start: s,
            text: text[s..e].to_string(),
        })
        .collect()
}

fn english_candidates(text: &str) -> Vec<Candidate> {
    let words = words_of(text);
    // Qualify each word as a capitalized proper-noun component.
    let qualifies: Vec<Option<String>> = words
        .iter()
        .map(|w| {
            let core = w
                .text
                .trim_end_matches(['.', ',', ';', ':', '!', '?', ')', '"']);
            // Possessive: "Newton's occupation" names the entity
            // Newton, not a distinct entity "Newton's" — without
            // this, alias registration keyed by the plain surface
            // never attaches to possessive-mention facts (measured:
            // every occupation fact in the production store, SPEC
            // §11.7).
            let core = core
                .strip_suffix("'s")
                .or_else(|| core.strip_suffix("\u{2019}s"))
                .unwrap_or(core);
            if core.len() >= 2
                && core.chars().next().map(|c| c.is_ascii_uppercase()).unwrap_or(false)
                && core.chars().any(|c| c.is_ascii_alphabetic())
                && core
                    .chars()
                    .all(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '\'' | '\u{2019}'))
                && !MONTH_WORDS.contains(&core)
            {
                Some(core.to_string())
            } else {
                None
            }
        })
        .collect();

    let mut out = Vec::new();
    let mut i = 0usize;
    while i < words.len() {
        if qualifies[i].is_none() {
            i += 1;
            continue;
        }
        let mut j = i;
        // A list separator or sentence terminator ends the run:
        // "Caslith Drafield, Solfield Varcrest, and Yorford
        // Gormore" names three entities, not one four-word
        // entity (cycle 18: the merged surface matched no fact,
        // so multi-entity questions anchored only their last
        // named entity and the other premises never became
        // candidates; likewise "…Mirridge? Answer" merged the
        // next sentence's first word into the name).
        while j + 1 < words.len()
            && qualifies[j + 1].is_some()
            && !words[j].text.ends_with([',', ';', '.', '!', '?'])
        {
            j += 1;
        }
        // Trim leading run-opener function words ("Is Carol" -> the
        // entity is "Carol"); a run of nothing but openers is dropped.
        let mut start = i;
        while start < j
            && RUN_TRIM_WORDS
                .contains(&qualifies[start].as_deref().unwrap_or(""))
        {
            start += 1;
        }
        let run_len = j - start + 1;
        // Accept a run of 2+ as-is. A lone word counts anywhere —
        // including sentence-initially — unless it is itself a
        // closed-class function word (an ordinary sentence start).
        // "Will" is exempt: it is a common name component, and as a
        // lone word it is far more often a name than a modal in
        // fact-style statements (draft rule).
        let first = qualifies[start].as_deref().unwrap_or("");
        let lone_ok = first == "Will" || !FUNCTION_WORDS.contains(&first);
        if run_len >= 2 || lone_ok {
            let parts: Vec<String> = (start..=j).map(|k| qualifies[k].clone().unwrap()).collect();
            let kind = if parts.iter().any(|p| ORG_WORDS.contains(&p.as_str())) {
                EntityKind::Organization
            } else {
                EntityKind::Person
            };
            out.push(Candidate {
                start: words[start].start,
                end: words[j].start + parts[run_len - 1].len(),
                surface: parts.join(" "),
                kind,
            });
        }
        i = j + 1;
    }
    out
}


/// Qualified code paths (`module::symbol`, `Type::method`,
/// `crate::pack::PackConfig`) as entities (cycle 21). Segments are
/// ASCII identifiers; at least one `::` separator is required, and
/// the path must not be glued to a preceding identifier character
/// (so `xmodule::symbol` scans from its true start, and a longer
/// path is one candidate, not a suffix of itself).
fn path_candidates(text: &str) -> Vec<Candidate> {
    let bytes = text.as_bytes();
    let is_ident_start = |b: u8| b.is_ascii_alphabetic() || b == b'_';
    let is_ident = |b: u8| b.is_ascii_alphanumeric() || b == b'_';
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        if !is_ident_start(bytes[i]) || (i > 0 && (is_ident(bytes[i - 1]) || bytes[i - 1] == b':')) {
            i += 1;
            continue;
        }
        let start = i;
        let mut segments = 0usize;
        loop {
            while i < bytes.len() && is_ident(bytes[i]) {
                i += 1;
            }
            segments += 1;
            // A further segment needs `::` followed by an identifier.
            if i + 2 < bytes.len()
                && bytes[i] == b':'
                && bytes[i + 1] == b':'
                && is_ident_start(bytes[i + 2])
            {
                i += 2;
                continue;
            }
            break;
        }
        if segments >= 2 {
            out.push(Candidate {
                start,
                end: i,
                surface: text[start..i].to_string(),
                kind: EntityKind::Other,
            });
        }
    }
    out
}

/// Accepted entity candidates for `text`, in text order, before
/// surface deduplication. Shared by [`extract_entities`] and
/// [`extract_entities_with_spans`] so both see identical spans.
fn accepted_candidates(text: &str) -> Vec<Candidate> {
    let mut candidates: Vec<Candidate> = Vec::new();

    // Dates first: their spans are reserved.
    let mut taken: Vec<(usize, usize)> = Vec::new();
    for m in find_dates(text, 0) {
        taken.push((m.start, m.end));
        candidates.push(Candidate {
            start: m.start,
            end: m.end,
            surface: text[m.start..m.end].to_string(),
            kind: EntityKind::Date,
        });
    }

    candidates.extend(japanese_candidates(text));
    candidates.extend(number_candidates(text, &taken));
    // Path candidates before English ones: at an identical span
    // ("Store::insert") the qualified-path typing wins over the
    // capitalized-word typing in the overlap resolution below.
    candidates.extend(path_candidates(text));
    candidates.extend(english_candidates(text));

    // Resolve overlaps: earliest start wins, then longest span.
    candidates.sort_by(|a, b| a.start.cmp(&b.start).then(b.end.cmp(&a.end)));
    let mut accepted: Vec<Candidate> = Vec::new();
    for c in candidates {
        if accepted
            .iter()
            .any(|a: &Candidate| c.start < a.end && c.end > a.start)
        {
            continue;
        }
        accepted.push(c);
    }
    accepted.sort_by_key(|c| c.start);
    accepted
}

/// Extract typed entities from statement text (post-normalization).
pub fn extract_entities<T: Tokenizer>(text: &str, tokenizer: &T) -> Vec<Entity> {
    extract_entities_with_spans(text, tokenizer)
        .into_iter()
        .map(|(e, _)| e)
        .collect()
}

/// Extract typed entities together with the byte span each surface
/// was matched at (the span may cover more than the surface: a
/// Japanese person span includes the honorific suffix). Same
/// extraction and (surface, kind) deduplication as
/// [`extract_entities`]; the span is that of the kept occurrence.
pub fn extract_entities_with_spans<T: Tokenizer>(
    text: &str,
    tokenizer: &T,
) -> Vec<(Entity, (usize, usize))> {
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for c in accepted_candidates(text) {
        if seen.insert((c.surface.clone(), c.kind)) {
            let span = (c.start, c.end);
            out.push((
                Entity {
                    token_ids: tokenizer.encode_text(&c.surface),
                    alias_token_seqs: Vec::new(),
                    surface: c.surface,
                    kind: c.kind,
                },
                span,
            ));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::NaiveTokenizer;

    fn kinds(entities: &[Entity]) -> Vec<(&str, EntityKind)> {
        entities.iter().map(|e| (e.surface.as_str(), e.kind)).collect()
    }

    #[test]
    fn english_person_sequence() {
        let tok = NaiveTokenizer;
        let es = extract_entities("Alice Smith met Bob Jones in the park.", &tok);
        assert!(kinds(&es).contains(&("Alice Smith", EntityKind::Person)));
        assert!(kinds(&es).contains(&("Bob Jones", EntityKind::Person)));
    }

    #[test]
    fn english_single_mid_sentence_and_org() {
        let tok = NaiveTokenizer;
        let es = extract_entities("the report cites Carol and Kyoto University.", &tok);
        assert!(kinds(&es).contains(&("Carol", EntityKind::Person)));
        assert!(kinds(&es).contains(&("Kyoto University", EntityKind::Organization)));
    }

    #[test]
    fn english_date_and_number() {
        let tok = NaiveTokenizer;
        let es = extract_entities("On 2026-12-09 the price was 12,345 yen.", &tok);
        assert!(kinds(&es).contains(&("2026-12-09", EntityKind::Date)));
        assert!(kinds(&es).contains(&("12,345", EntityKind::Number)));
    }

    #[test]
    fn sentence_initial_single_name_population() {
        // Population matrix: position (initial / mid) x run length
        // (1 / 2 words) x role, plus ordinary sentence starts that
        // must NOT become entities.
        let tok = NaiveTokenizer;
        let cases: &[(&str, &[&str], &[&str])] = &[
            // initial, 1 word, person name -> entity
            ("Aria likes tea.", &["Aria"], &[]),
            ("Zorba sells clocks.", &["Zorba"], &[]),
            // initial, 1 word, after a sentence boundary -> entity
            ("Bob left early. Aria stayed late.", &["Aria"], &[]),
            // initial, 2 words -> entity (unchanged)
            ("Alice Smith met Bob.", &["Alice Smith"], &[]),
            // mid-sentence, 1 word -> entity (unchanged)
            ("the report cites Carol today.", &["Carol"], &[]),
            // initial function words -> NOT entities
            ("The chef serves tea.", &[], &["The"]),
            ("It rained yesterday.", &[], &["It"]),
            ("In spring the park opens.", &[], &["In"]),
            ("After lunch we left.", &[], &["After"]),
            ("Is Carol here?", &["Carol"], &["Is"]),
            // initial month name -> NOT an entity (dates own it)
            ("May was warm this year.", &[], &["May"]),
            // initial, 2 words with org word -> Organization
            (
                "Kyoto University announced results.",
                &["Kyoto University"],
                &[],
            ),
            // run-opener trimming must not break name components
            ("Will Smith spoke first.", &["Will Smith"], &[]),
            (
                "The Kyoto University team won.",
                &["Kyoto University"],
                &["The"],
            ),
        ];
        for (text, want, unwanted) in cases {
            let es = extract_entities(text, &tok);
            let surfaces: Vec<&str> = es.iter().map(|e| e.surface.as_str()).collect();
            for w in *want {
                assert!(
                    surfaces.contains(w),
                    "{text:?}: expected entity {w:?}, got {surfaces:?}"
                );
            }
            for u in *unwanted {
                assert!(
                    !surfaces.contains(u),
                    "{text:?}: unexpected entity {u:?}, got {surfaces:?}"
                );
            }
        }
        // The initial 1-word name is typed Person.
        let es = extract_entities("Aria likes tea.", &tok);
        assert!(kinds(&es).contains(&("Aria", EntityKind::Person)));
    }

    #[test]
    fn japanese_person_and_place() {
        let tok = NaiveTokenizer;
        let es = extract_entities("田中さんは京都市に行った", &tok);
        assert!(kinds(&es).contains(&("田中", EntityKind::Person)));
        assert!(kinds(&es).contains(&("京都市", EntityKind::Place)));
    }

    #[test]
    fn japanese_org_suffix_and_prefix() {
        let tok = NaiveTokenizer;
        let es = extract_entities("田中氏は東京大学の教授だ", &tok);
        assert!(kinds(&es).contains(&("田中", EntityKind::Person)));
        assert!(kinds(&es).contains(&("東京大学", EntityKind::Organization)));

        let es2 = extract_entities("株式会社トヨタが発表した", &tok);
        assert!(kinds(&es2).contains(&("株式会社トヨタ", EntityKind::Organization)));
    }

    #[test]
    fn japanese_station_place() {
        let tok = NaiveTokenizer;
        let es = extract_entities("私は東京駅で降りた", &tok);
        assert!(kinds(&es).contains(&("東京駅", EntityKind::Place)));
    }
    #[test]
    fn comma_list_names_each_entity() {
        // Cycle 18: a comma-separated list is several entities,
        // not one merged run; a question opener is not part of
        // the first name, and a sentence terminator ends a run.
        let tok = NaiveTokenizer;
        let es = extract_entities(
            "How many tokens do Caslith Drafield, Solfield Varcrest, and Yorford Gormore contain?",
            &tok,
        );
        let ks = kinds(&es);
        assert!(ks.contains(&("Caslith Drafield", EntityKind::Person)), "{ks:?}");
        assert!(ks.contains(&("Solfield Varcrest", EntityKind::Person)), "{ks:?}");
        assert!(ks.contains(&("Yorford Gormore", EntityKind::Person)), "{ks:?}");
        let es = extract_entities("Can Corridge Ithford be satisfied?", &tok);
        assert!(
            kinds(&es).contains(&("Corridge Ithford", EntityKind::Person)),
            "{:?}",
            kinds(&es)
        );
        let es = extract_entities("Is Xanridge Zanlith a member? Answer yes or no.", &tok);
        assert!(
            kinds(&es).contains(&("Xanridge Zanlith", EntityKind::Person)),
            "{:?}",
            kinds(&es)
        );
    }

    #[test]
    fn qualified_code_path_is_an_entity() {
        let tok = NaiveTokenizer;
        let es = extract_entities(
            "retrieve::candidates_for_query calls pack::pack and Store::insert.",
            &tok,
        );
        let ks = kinds(&es);
        assert!(
            ks.contains(&("retrieve::candidates_for_query", EntityKind::Other)),
            "{ks:?}"
        );
        assert!(ks.contains(&("pack::pack", EntityKind::Other)), "{ks:?}");
        assert!(ks.contains(&("Store::insert", EntityKind::Other)), "{ks:?}");
        // A bare snake_case identifier is not an entity, and a
        // sentence-initial qualified path still is.
        let es = extract_entities("candidates_for_query is slow.", &tok);
        assert!(es.is_empty(), "{es:?}");
        let es = extract_entities("pack::pack fills the budget.", &tok);
        assert!(kinds(&es).contains(&("pack::pack", EntityKind::Other)));
    }

    #[test]
    fn possessive_mention_names_the_plain_entity() {
        // "Newton's occupation" must extract Isaac Newton, not a
        // distinct "Isaac Newton's": alias registration is keyed by
        // the plain surface (SPEC §11.7).
        let tok = NaiveTokenizer;
        let es = extract_entities("Isaac Newton's occupation is physicist.", &tok);
        assert!(kinds(&es).contains(&("Isaac Newton", EntityKind::Person)));
    }

    #[test]
    fn issue_74_mixed_en_ja_does_not_swallow_japanese_entities_and_prefectures_work() {
        let tok = NaiveTokenizer;
        // Mixed English-Japanese without spaces must not swallow the whole sentence as one Person.
        let es = extract_entities("APIの担当者は高橋さんである。", &tok);
        let ks = kinds(&es);
        assert!(
            ks.contains(&("高橋", EntityKind::Person)),
            "expected 高橋 Person, got: {ks:?}"
        );
        assert!(
            !ks.iter().any(|(s, _)| s.contains("APIの担当者")),
            "mixed sentence must not be swallowed as English Person: {ks:?}"
        );

        // 都 / 道 / 府 place suffixes must be recognized.
        let es_pref = extract_entities("東京都と北海道と大阪府を訪れた。", &tok);
        let ks_pref = kinds(&es_pref);
        assert!(ks_pref.contains(&("東京都", EntityKind::Place)), "{ks_pref:?}");
        assert!(ks_pref.contains(&("北海道", EntityKind::Place)), "{ks_pref:?}");
        assert!(ks_pref.contains(&("大阪府", EntityKind::Place)), "{ks_pref:?}");

        // Kanji compound right-boundary check: "東京市場" must NOT yield "東京市".
        let es_mkt = extract_entities("東京市場の株価が上昇した。", &tok);
        let ks_mkt = kinds(&es_mkt);
        assert!(
            !ks_mkt.contains(&("東京市", EntityKind::Place)),
            "compound 東京市場 must not falsely emit 東京市: {ks_mkt:?}"
        );
    }
}
