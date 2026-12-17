//! Shared deterministic text normalization, morphological stemming, CJK script-boundary
//! tokenization, CamelCase identifier decomposition, single-digit/identifier preservation,
//! digit- & negation-guarded near-duplicate signatures, BM25 term scoring, and submodular
//! marginal gain primitives.
//!
//! Used across `MemoryIndex`, `OverlayEngine`, `FederatedMount`, `neveremem`, and AST/fact
//! retrieval paths so lexical normalization, conflict-safe deduplication, and submodular
//! scoring remain consistent across the entire crate with zero external dependencies.

use std::collections::{BTreeSet, HashSet};

/// Common English function words excluded from content stems.
pub fn is_stopword(w: &str) -> bool {
    matches!(
        w,
        "a" | "an" | "the" | "is" | "are" | "was" | "were" | "be" | "been" | "being"
            | "have" | "has" | "had" | "do" | "does" | "did" | "will" | "would" | "could"
            | "should" | "can" | "may" | "might" | "to" | "of" | "in" | "for" | "on" | "at"
            | "by" | "with" | "from" | "as" | "into" | "about" | "that" | "this" | "these"
            | "those" | "it" | "its" | "and" | "or" | "but" | "if" | "so" | "not" | "no"
            | "yes" | "what" | "when" | "where" | "who" | "whom" | "which" | "why" | "how"
            | "i" | "you" | "he" | "she" | "we" | "they" | "me" | "him" | "her" | "us"
            | "them" | "my" | "your" | "his" | "our" | "their" | "there" | "here" | "just"
            | "very" | "really" | "also" | "too" | "some" | "any" | "all" | "both" | "each"
            | "get" | "got" | "like" | "know" | "think" | "going" | "went" | "go" | "one"
            | "two" | "much" | "many" | "more" | "most" | "other" | "out" | "up" | "down"
            | "over" | "after" | "before" | "then" | "than" | "now" | "well" | "oh" | "hey"
            | "hi" | "yeah" | "wow" | "thanks" | "thank" | "sure" | "okay" | "ok"
    )
}

/// Core English irregular verb and noun lemmatization table.
pub fn irregular_lemma(w: &str) -> Option<&'static str> {
    Some(match w {
        "broke" | "broken" => "break",
        "bought" => "buy",
        "ate" | "eaten" => "eat",
        "saw" | "seen" => "see",
        "took" | "taken" => "tak",
        "gave" | "given" => "giv",
        "made" => "mak",
        "ran" => "run",
        "swam" | "swum" => "swim",
        "wrote" | "written" => "writ",
        "drove" | "driven" => "driv",
        "flew" | "flown" => "fly",
        "found" => "find",
        "won" => "win",
        "met" => "meet",
        "spent" => "spend",
        "built" => "build",
        "grew" | "grown" => "grow",
        "held" => "hold",
        "kept" => "keep",
        "left" => "leav",
        "lost" => "los",
        "paid" => "pay",
        "sent" => "send",
        "sold" => "sell",
        "taught" => "teach",
        "wore" | "worn" => "wear",
        "sang" | "sung" => "sing",
        "chose" | "chosen" => "choos",
        "spoke" | "spoken" => "speak",
        "fell" | "fallen" => "fall",
        "felt" => "feel",
        "children" => "child",
        "mice" => "mous",
        "teeth" => "tooth",
        "feet" => "foot",
        _ => return None,
    })
}

/// 4-pass deterministic morphological stemmer:
/// 1. Plural `-ies/-es/-s`
/// 2. Inflectional `-ied/-ing/-ed` followed by derivational suffixes
/// 3. Doubled final consonant collapse (`jogg -> jog`, `runn -> run`)
/// 4. Trailing silent `-e` strip and trailing `-y -> -i` normalization
pub fn light_stem(w: &str) -> String {
    let mut s = w.to_ascii_lowercase();
    if let Some(lem) = irregular_lemma(&s) {
        return lem.to_string();
    }
    if s.len() >= 5 && s.ends_with("ies") {
        s.truncate(s.len() - 3);
        s.push('i');
    } else if s.len() >= 4 && s.ends_with("es") && !s.ends_with("ss") {
        s.truncate(s.len() - 2);
    } else if s.len() >= 4
        && s.ends_with('s')
        && !s.ends_with("ss")
        && !s.ends_with("us")
        && !s.ends_with("is")
    {
        s.truncate(s.len() - 1);
    }
    if let Some(lem) = irregular_lemma(&s) {
        return lem.to_string();
    }

    let mut stripped_doubleable = false;
    if s.len() >= 5 && s.ends_with("ied") {
        s.truncate(s.len() - 3);
        s.push('i');
    } else if s.len() >= 5 && s.ends_with("ing") {
        s.truncate(s.len() - 3);
        stripped_doubleable = true;
    } else if s.len() >= 4 && s.ends_with("ed") {
        s.truncate(s.len() - 2);
        stripped_doubleable = true;
    }

    for (suf, rep, min_len, doubleable) in [
        ("ational", "ate", 9, false),
        ("tional", "tion", 8, false),
        ("ization", "ize", 9, false),
        ("fulness", "ful", 9, false),
        ("iveness", "ive", 9, false),
        ("ousness", "ous", 9, false),
        ("ologist", "olog", 9, false),
        ("ology", "olog", 7, false),
        ("grapher", "graph", 9, false),
        ("graphy", "graph", 8, false),
        ("ically", "ic", 8, false),
        ("ement", "", 7, false),
        ("ation", "", 7, false),
        ("ition", "", 7, false),
        ("hood", "", 7, false),
        ("ship", "", 7, false),
        ("ment", "", 6, false),
        ("ness", "", 6, false),
        ("able", "", 6, false),
        ("ible", "", 6, false),
        ("ance", "", 6, false),
        ("ence", "", 6, false),
        ("ical", "", 6, false),
        ("ious", "", 6, false),
        ("tion", "", 6, false),
        ("sion", "", 6, false),
        ("ist", "", 5, false),
        ("ism", "", 5, false),
        ("ity", "", 5, false),
        ("ive", "", 5, false),
        ("ous", "", 5, false),
        ("ly", "", 5, false),
        ("er", "", 5, true),
        ("or", "", 5, false),
        ("al", "", 5, false),
        ("ic", "", 5, false),
    ] {
        if s.len() >= min_len && s.ends_with(suf) {
            s.truncate(s.len() - suf.len());
            s.push_str(rep);
            if doubleable {
                stripped_doubleable = true;
            }
            break;
        }
    }

    if stripped_doubleable && s.len() >= 4 {
        let b = s.as_bytes();
        let last = b[b.len() - 1];
        if last == b[b.len() - 2]
            && matches!(last, b'b' | b'd' | b'f' | b'g' | b'm' | b'n' | b'p' | b'r' | b't')
        {
            s.pop();
        }
    }

    if s.len() >= 4
        && s.ends_with('e')
        && !s.ends_with("ee")
        && !s.ends_with("oe")
        && !s.ends_with("ye")
    {
        s.pop();
    }
    if s.len() >= 4 && s.ends_with('y') {
        s.pop();
        s.push('i');
    }

    s
}

/// Splits an ASCII alphanumeric identifier on `camelCase` / `PascalCase` / acronym boundaries
/// (`getUserById` -> `["get", "User", "By", "Id"]`, `HTTPServer` -> `["HTTP", "Server"]`).
pub fn split_camel_case(s: &str) -> Vec<&str> {
    let bytes = s.as_bytes();
    if bytes.len() <= 1 {
        return vec![s];
    }
    let mut parts = Vec::new();
    let mut start = 0;
    for i in 1..bytes.len() {
        let prev = bytes[i - 1];
        let curr = bytes[i];
        let next = bytes.get(i + 1).copied();
        let is_boundary = ((prev.is_ascii_lowercase() || prev.is_ascii_digit())
            && curr.is_ascii_uppercase())
            || (prev.is_ascii_uppercase()
                && curr.is_ascii_uppercase()
                && next.is_some_and(|n| n.is_ascii_lowercase()));
        if is_boundary {
            parts.push(&s[start..i]);
            start = i;
        }
    }
    parts.push(&s[start..]);
    parts
}

#[inline]
pub fn is_kanji(c: char) -> bool {
    ('\u{4e00}'..='\u{9fff}').contains(&c)
        || ('\u{3400}'..='\u{4dbf}').contains(&c)
        || ('\u{f900}'..='\u{faff}').contains(&c)
        || c == '々'
}

#[inline]
fn is_latin_alnum(c: char) -> bool {
    c.is_ascii_alphanumeric()
        || (c.is_alphabetic() && matches!(c as u32, 0x00C0..=0x024F | 0x1E00..=0x1EFF))
}

#[inline]
pub fn is_katakana(c: char) -> bool {
    ('\u{30a0}'..='\u{30ff}').contains(&c) || ('\u{ff66}'..='\u{ff9f}').contains(&c)
}

#[inline]
pub fn is_hiragana(c: char) -> bool {
    ('\u{3040}'..='\u{309f}').contains(&c)
}

#[inline]
pub fn is_jp_stop_bigram(bi: &str) -> bool {
    matches!(bi, "こと" | "もの" | "ため" | "これ" | "それ" | "よう")
}

#[inline]
fn is_jp_particle_char(c: char) -> bool {
    matches!(
        c,
        'の' | 'に' | 'を' | 'は' | 'が' | 'で' | 'と' | 'も' | 'へ' | 'や' | 'か' | 'ね' | 'よ' | 'な'
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum NonAsciiScript {
    Kanji,
    Katakana,
    Hiragana,
    Other,
}

fn classify_non_ascii_script(c: char) -> NonAsciiScript {
    if is_kanji(c) {
        NonAsciiScript::Kanji
    } else if is_katakana(c) {
        NonAsciiScript::Katakana
    } else if is_hiragana(c) {
        NonAsciiScript::Hiragana
    } else {
        NonAsciiScript::Other
    }
}

fn emit_non_ascii_run(chars: &[char], script: NonAsciiScript, out: &mut Vec<String>) {
    if chars.is_empty() {
        return;
    }
    if chars.len() == 1 {
        let c = chars[0];
        if !(script == NonAsciiScript::Hiragana && is_jp_particle_char(c)) {
            out.push(c.to_string());
        }
        return;
    }
    for w in chars.windows(2) {
        let mut bg = String::with_capacity(8);
        bg.push(w[0]);
        bg.push(w[1]);
        if !is_jp_stop_bigram(&bg) {
            out.push(bg);
        }
    }
    if script == NonAsciiScript::Kanji {
        for &ch in chars {
            out.push(ch.to_string());
        }
    }
}

/// Extract content stems:
/// - ASCII morphological stems + hyphen-joined compounds + `CamelCase` decomposition
/// - Unicode Latin words (e.g. `résumé`, `München`) kept intact rather than split on accents
/// - Single-digit numbers (`"0"`..=`"9"`) and standalone single-character identifiers (`"C"`, `"R"`)
///   preserved without leaking apostrophe contraction suffixes (`'s`, `'t`, `'m`)
/// - Non-ASCII / CJK script-boundary runs (`Kanji`, `Katakana`, `Hiragana`) with Japanese
///   functional stop-bigram filtering and single-Kanji character emission.
fn compose_nfd_kana(base: char, mark: char) -> Option<char> {
    match mark {
        '\u{3099}' => match base {
            'う' => Some('ゔ'),
            'か' | 'き' | 'く' | 'け' | 'こ'
            | 'さ' | 'し' | 'す' | 'せ' | 'そ'
            | 'た' | 'ち' | 'つ' | 'て' | 'と'
            | 'は' | 'ひ' | 'ふ' | 'へ' | 'ほ'
            | 'ゝ'
            | 'カ' | 'キ' | 'ク' | 'ケ' | 'コ'
            | 'サ' | 'シ' | 'ス' | 'セ' | 'ソ'
            | 'タ' | 'チ' | 'ツ' | 'テ' | 'ト'
            | 'ハ' | 'ヒ' | 'フ' | 'ヘ' | 'ホ'
            | 'ヽ' => char::from_u32(base as u32 + 1),
            'ウ' => Some('ヴ'),
            'ワ' => Some('ヷ'),
            'ヰ' => Some('ヸ'),
            'ヱ' => Some('ヹ'),
            'ヲ' => Some('ヺ'),
            _ => None,
        },
        '\u{309A}' => match base {
            'は' | 'ひ' | 'ふ' | 'へ' | 'ほ'
            | 'ハ' | 'ヒ' | 'フ' | 'ヘ' | 'ホ' => char::from_u32(base as u32 + 2),
            _ => None,
        },
        _ => None,
    }
}

fn normalize_for_stems(text: &str) -> std::borrow::Cow<'_, str> {
    let needs_norm = text.chars().any(|c| {
        matches!(c, '０'..='９' | 'Ａ'..='Ｚ' | 'ａ'..='ｚ' | '　' | '\u{3099}' | '\u{309A}')
    });
    if !needs_norm {
        return std::borrow::Cow::Borrowed(text);
    }
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '０'..='９' => out.push((b'0' + (c as u32 - '０' as u32) as u8) as char),
            'Ａ'..='Ｚ' => out.push((b'A' + (c as u32 - 'Ａ' as u32) as u8) as char),
            'ａ'..='ｚ' => out.push((b'a' + (c as u32 - 'ａ' as u32) as u8) as char),
            '　' => out.push(' '),
            '\u{3099}' | '\u{309A}' => {
                if let Some(prev) = out.pop() {
                    if let Some(composed) = compose_nfd_kana(prev, c) {
                        out.push(composed);
                    } else {
                        out.push(prev);
                        out.push(c);
                    }
                }
            }
            _ => out.push(c),
        }
    }
    std::borrow::Cow::Owned(out)
}

pub fn content_stems(text: &str) -> Vec<String> {
    let norm = normalize_for_stems(text);
    let mut out = Vec::new();
    for raw in norm.split_whitespace() {
        let has_apostrophe = raw.contains('\'') || raw.contains('’');
        let trimmed = raw.trim_matches(|c: char| !c.is_alphanumeric());
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.contains('-') {
            let joined: String = trimmed
                .chars()
                .filter(|c| c.is_alphanumeric())
                .flat_map(|c| c.to_lowercase())
                .collect();
            if joined.chars().count() >= 3 && !is_stopword(&joined) {
                if joined.is_ascii() {
                    out.push(light_stem(&joined));
                } else {
                    out.push(joined);
                }
            }
        }
        let is_standalone_one = trimmed.chars().count() == 1 && !has_apostrophe;
        for tok in trimmed.split(|c: char| !c.is_alphanumeric()) {
            if tok.is_empty() {
                continue;
            }
            if tok.is_ascii() {
                if tok.len() == 1 {
                    let b = tok.as_bytes()[0];
                    if b.is_ascii_digit() {
                        out.push(tok.to_string());
                    } else if (is_standalone_one || (!has_apostrophe && b.is_ascii_uppercase()))
                        && b.is_ascii_alphabetic()
                    {
                        let low = tok.to_ascii_lowercase();
                        if !is_stopword(&low) {
                            out.push(low);
                        }
                    }
                    continue;
                }
                let parts = split_camel_case(tok);
                if parts.len() > 1 {
                    for p in &parts {
                        if p.len() == 1 {
                            if p.as_bytes()[0].is_ascii_digit() {
                                out.push((*p).to_string());
                            }
                        } else {
                            let plow = p.to_ascii_lowercase();
                            if !is_stopword(&plow) {
                                out.push(light_stem(&plow));
                            }
                        }
                    }
                }
                let low = tok.to_ascii_lowercase();
                if !is_stopword(&low) {
                    out.push(light_stem(&low));
                }
            } else {
                let mut latin_buf = String::new();
                let mut cjk_buf: Vec<char> = Vec::new();
                let mut cur_script: Option<NonAsciiScript> = None;

                let flush_latin = |lbuf: &mut String, out: &mut Vec<String>| {
                    if lbuf.is_empty() {
                        return;
                    }
                    if lbuf.is_ascii() {
                        if lbuf.len() == 1 {
                            let b = lbuf.as_bytes()[0];
                            if b.is_ascii_digit() {
                                out.push(lbuf.clone());
                            } else if !has_apostrophe && b.is_ascii_alphabetic() {
                                let low = lbuf.to_ascii_lowercase();
                                if !is_stopword(&low) {
                                    out.push(low);
                                }
                            }
                        } else {
                            let parts = split_camel_case(lbuf);
                            if parts.len() > 1 {
                                for p in &parts {
                                    if p.len() >= 2 {
                                        let plow = p.to_ascii_lowercase();
                                        if !is_stopword(&plow) {
                                            out.push(light_stem(&plow));
                                        }
                                    }
                                }
                            }
                            let low = lbuf.to_ascii_lowercase();
                            if !is_stopword(&low) {
                                out.push(light_stem(&low));
                            }
                        }
                    } else {
                        let low = lbuf.to_lowercase();
                        if low.chars().count() >= 2 && !is_stopword(&low) {
                            out.push(low);
                        }
                    }
                    lbuf.clear();
                };

                for ch in tok.chars() {
                    if is_latin_alnum(ch) {
                        if let Some(sc) = cur_script.take() {
                            emit_non_ascii_run(&cjk_buf, sc, &mut out);
                            cjk_buf.clear();
                        }
                        latin_buf.push(ch);
                    } else {
                        flush_latin(&mut latin_buf, &mut out);
                        for low_c in ch.to_lowercase() {
                            let sc = classify_non_ascii_script(low_c);
                            if let Some(prev_sc) = cur_script {
                                if prev_sc != sc {
                                    emit_non_ascii_run(&cjk_buf, prev_sc, &mut out);
                                    cjk_buf.clear();
                                }
                            }
                            cur_script = Some(sc);
                            cjk_buf.push(low_c);
                        }
                    }
                }
                flush_latin(&mut latin_buf, &mut out);
                if let Some(sc) = cur_script.take() {
                    emit_non_ascii_run(&cjk_buf, sc, &mut out);
                }
            }
        }
    }
    out
}

/// Default stem-overlap ratio threshold for [`DedupSignature`] near-duplicate suppression.
pub const DEFAULT_DEDUP_THRESHOLD: f64 = 0.88;

/// Conflict-aware near-duplicate signature preserving numeric values and EN/JA negation polarity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DedupSignature {
    pub stems: BTreeSet<String>,
    pub digits: BTreeSet<String>,
    pub negations: BTreeSet<String>,
}

fn to_half_digit(ch: char) -> Option<char> {
    if ('０'..='９').contains(&ch) {
        Some((b'0' + (ch as u32 - '０' as u32) as u8) as char)
    } else if ch.is_ascii_digit() {
        Some(ch)
    } else {
        None
    }
}

impl DedupSignature {
    pub fn from_text(s: &str) -> Self {
        let mut stems: BTreeSet<String> = content_stems(s).into_iter().collect();
        if stems.is_empty() {
            let fallback = s.trim().to_ascii_lowercase();
            if !fallback.is_empty() {
                stems.insert(fallback);
            }
        }

        let mut digits = BTreeSet::new();
        let chars: Vec<char> = s.chars().collect();
        let mut cur_num = String::new();
        for (i, &ch) in chars.iter().enumerate() {
            if let Some(d) = to_half_digit(ch) {
                cur_num.push(d);
            } else if matches!(ch, '-' | '−' | '－')
                && cur_num.is_empty()
                && chars.get(i + 1).and_then(|&c| to_half_digit(c)).is_some()
                && (i == 0
                    || !(chars[i - 1].is_ascii_alphanumeric()
                        || to_half_digit(chars[i - 1]).is_some()))
            {
                cur_num.push('-');
            } else if matches!(ch, '.' | '．')
                && !cur_num.is_empty()
                && cur_num != "-"
                && !cur_num.contains('.')
                && chars.get(i + 1).and_then(|&c| to_half_digit(c)).is_some()
            {
                cur_num.push('.');
            } else if ch == ',' && !cur_num.is_empty() && cur_num != "-" && !cur_num.contains('.') {
                // Only treat `,` as a thousands separator when followed by exactly 3 digits
                // (e.g. `1,000` -> `1000`), not comma-separated lists like `1,2,3`.
                let next3_digits = chars.get(i + 1).and_then(|&c| to_half_digit(c)).is_some()
                    && chars.get(i + 2).and_then(|&c| to_half_digit(c)).is_some()
                    && chars.get(i + 3).and_then(|&c| to_half_digit(c)).is_some();
                let fourth_not_digit = chars.get(i + 4).and_then(|&c| to_half_digit(c)).is_none();
                if next3_digits && fourth_not_digit {
                    continue;
                }
                digits.insert(std::mem::take(&mut cur_num));
            } else if !cur_num.is_empty() {
                if cur_num != "-" {
                    digits.insert(std::mem::take(&mut cur_num));
                } else {
                    cur_num.clear();
                }
            }
        }
        if !cur_num.is_empty() && cur_num != "-" {
            digits.insert(cur_num);
        }

        let mut negations = BTreeSet::new();
        for raw in s.split(|c: char| !c.is_ascii_alphanumeric() && c != '\'' && c != '’') {
            if raw.is_empty() {
                continue;
            }
            let low = raw.to_ascii_lowercase().replace('’', "'");
            let norm_neg = match low.as_str() {
                "not" | "no" | "never" | "none" | "neither" | "nor" | "without" | "cannot" => {
                    Some(low)
                }
                w if w.ends_with("n't") => Some("not".to_string()),
                _ => None,
            };
            if let Some(n) = norm_neg {
                negations.insert(n);
            }
        }
        for pat in ["ない", "ません", "ず", "未", "非", "不", "無"] {
            if s.contains(pat) {
                negations.insert(pat.to_string());
            }
        }

        Self {
            stems,
            digits,
            negations,
        }
    }

    pub fn is_near_duplicate_of(&self, pool: &[DedupSignature], threshold: f64) -> bool {
        let thresh = threshold.clamp(0.5, 1.0);
        for prev in pool {
            if (!self.digits.is_empty() || !prev.digits.is_empty()) && self.digits != prev.digits {
                continue;
            }
            if self.negations != prev.negations {
                continue;
            }
            if self.stems.is_empty() || prev.stems.is_empty() {
                if self.stems == prev.stems {
                    return true;
                }
                continue;
            }
            let inter = self.stems.intersection(&prev.stems).count();
            let denom = self.stems.len().min(prev.stems.len()).max(1);
            if (inter as f64) / (denom as f64) >= thresh {
                return true;
            }
        }
        false
    }
}

pub fn is_near_duplicate(cand: &DedupSignature, pool: &[DedupSignature]) -> bool {
    cand.is_near_duplicate_of(pool, DEFAULT_DEDUP_THRESHOLD)
}

pub fn dedup_preserving_conflicts<S: AsRef<str>>(items: &[S], threshold: f64) -> Vec<String> {
    let mut kept = Vec::new();
    let mut pool = Vec::new();
    for item in items {
        let s = item.as_ref();
        if s.trim().is_empty() {
            continue;
        }
        let sig = DedupSignature::from_text(s);
        if !sig.is_near_duplicate_of(&pool, threshold) {
            pool.push(sig);
            kept.push(s.to_string());
        }
    }
    kept
}

/// ASCII character trigrams for OOV fuzzy matching.
pub fn char_trigrams(s: &str) -> HashSet<[u8; 3]> {
    let b = s.as_bytes();
    let mut out = HashSet::new();
    for w in b.windows(3) {
        out.insert([w[0], w[1], w[2]]);
    }
    out
}

/// Standard Okapi BM25 single-term contribution.
#[inline]
pub fn bm25_term_score(tf: f64, dl: f64, avgdl: f64, idf: f64, k1: f64, b: f64) -> f64 {
    idf * (tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * dl / avgdl.max(1.0)))
}

/// Submodular diminishing-returns marginal coverage gain for one candidate.
#[inline]
pub fn submodular_marginal_gain(
    term_idfs: &[f64],
    matched_indices: &[usize],
    covered: &[u32],
    gamma: f64,
) -> f64 {
    let mut cov = 0.0f64;
    for &qi in matched_indices {
        cov += term_idfs[qi] * gamma.powi(covered[qi] as i32);
    }
    cov
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shared_stemmer_and_submodular_primitives_work() {
        assert_eq!(light_stem("volunteering"), light_stem("volunteer"));
        assert_eq!(light_stem("jogging"), light_stem("jog"));
        let ja = content_stems("名古屋駅で打ち合わせ");
        assert!(ja.contains(&"名古".to_string()));
        assert!(ja.contains(&"古屋".to_string()));
        assert!(!ja.contains(&"駅で".to_string()));
        assert!(!ja.contains(&"で".to_string()));

        let idfs = [3.0, 2.0];
        let g0 = submodular_marginal_gain(&idfs, &[0, 1], &[0, 0], 0.2);
        let g1 = submodular_marginal_gain(&idfs, &[0, 1], &[1, 0], 0.2);
        assert!(g0 > g1);
    }

    #[test]
    fn script_boundaries_camelcase_and_single_char_identifiers_preserved() {
        let mixed_ja = content_stems("食べる メモリ検索 青い傘");
        assert!(mixed_ja.contains(&"食".to_string()));
        assert!(mixed_ja.contains(&"べる".to_string()));
        assert!(mixed_ja.contains(&"メモ".to_string()));
        assert!(mixed_ja.contains(&"モリ".to_string()));
        assert!(mixed_ja.contains(&"検索".to_string()));
        assert!(mixed_ja.contains(&"青".to_string()));
        assert!(mixed_ja.contains(&"傘".to_string()));
        assert!(!mixed_ja.contains(&"リ検".to_string()));

        let camel = content_stems("getUserById HTTPServer C++ tier 8 Melanie's don't");
        assert!(camel.contains(&"user".to_string()));
        assert!(camel.contains(&"id".to_string()));
        assert!(camel.contains(&"http".to_string()));
        assert!(camel.contains(&"c".to_string()));
        assert!(camel.contains(&"8".to_string()));
        assert!(!camel.contains(&"s".to_string()));
        assert!(!camel.contains(&"t".to_string()));
    }

    #[test]
    fn dedup_signature_protects_digits_and_negations() {
        let items = [
            "The API plan costs 4 dollars per month.",
            "The API plan costs 4 dollars a month.",
            "The API plan costs 8 dollars per month.",
            "The API plan does not cost 4 dollars per month.",
            "玄関に青い傘がある。",
            "玄関に青い傘がない。",
        ];
        let kept = dedup_preserving_conflicts(&items, DEFAULT_DEDUP_THRESHOLD);
        assert_eq!(kept.len(), 5);
        assert!(kept.contains(&"The API plan costs 4 dollars per month.".to_string()));
        assert!(kept.contains(&"The API plan costs 8 dollars per month.".to_string()));
        assert!(kept.contains(&"The API plan does not cost 4 dollars per month.".to_string()));
        assert!(kept.contains(&"玄関に青い傘がある。".to_string()));
        assert!(kept.contains(&"玄関に青い傘がない。".to_string()));
    }

    #[test]
    fn issue_74_dedup_preserves_decimals_and_negative_signs_and_stems_normalize_fw_nfd() {
        let s1 = DedupSignature::from_text("Latency is 3.5 ms.");
        let s2 = DedupSignature::from_text("Latency is 5.3 ms.");
        assert_ne!(s1.digits, s2.digits);
        assert!(
            !s2.is_near_duplicate_of(&[s1], DEFAULT_DEDUP_THRESHOLD),
            "3.5 ms and 5.3 ms must not be deduplicated"
        );

        let n1 = DedupSignature::from_text("Temperature offset is -5 degrees.");
        let n2 = DedupSignature::from_text("Temperature offset is 5 degrees.");
        assert_ne!(n1.digits, n2.digits);
        assert!(
            !n2.is_near_duplicate_of(&[n1], DEFAULT_DEDUP_THRESHOLD),
            "-5 and 5 must not be deduplicated"
        );

        // Fullwidth alphanumerics normalize to ASCII stems.
        assert_eq!(content_stems("ＡＰＩ ３００"), content_stems("API 300"));

        // NFD combining dakuten/handakuten compose cleanly with NFC.
        assert_eq!(
            content_stems("カ\u{3099}ス ハ\u{309A}イフ\u{309A}"),
            content_stems("ガス パイプ")
        );
    }
}
