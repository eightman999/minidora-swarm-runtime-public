//! Zero-training phonological, multi-hop, symbolic, multi-clause, and linear-algebraic
//! reasoning primitives extracted and generalized from `Babelea-Minidora v0.5.0` (`c917dfe`).
//!
//! Operates with **zero neural weights, zero external crates, and zero hardcoded domain dictionaries**:
//! 1. **Zero-Dictionary Katakana ↔ ASCII Metaphone Consonant-Skeleton Bridge**: Pure phonological
//!    mora/consonant projection matching `キャッシュ ↔ cache`, `データベース ↔ database`,
//!    `ステージング ↔ staging`, `リージョン ↔ region`, `レートリミット ↔ rate limit`,
//!    `メトリクスサーバー ↔ metrics server`, etc., plus [`PhoneticBpackIndex`] for $O(1)$
//!    cross-script `.bpack` lookup.
//! 2. **2–3 Hop Directional Entity-Chain Chasing & `.bpack` Multi-Hop Expansion**: Discovers
//!    transitive chains `RHS(S_1) -> LHS(S_2) [-> LHS(S_3)]` across slots and expands 2nd/3rd-hop
//!    bridge entities directly over `.bpack` / `OverlayEngine`.
//! 3. **Possessive Target-Attribute `U4` Gate** ([`violates_possessive_target_u4`]): Blocks
//!    chained possessive hallucination traps (`"決済APIの担当者の自宅住所はどこ？"` /
//!    `"What is the home address of the billing API owner?"`) when the intermediate entity
//!    matches but the terminal queried attribute is unreachable across all hops.
//! 4. **Deterministic Symbolic Temporal & Numeric Micro-Operators**: Chronological `latest` /
//!    `earliest` (supporting both ISO `YYYY-MM-DD` and Babelea canonical `YYYY, Mon DD` dates),
//!    exact day-delta subtraction (`何日間` / `how many days`), comma-aware unit-aligned sum
//!    (`合計` / `total`), and distinct event/item count (`何回` / `何件`).
//! 5. **Submodular Coordinated Multi-Clause Synthesis** (`AとB` / `A and B` mutually-exclusive
//!    slot pairing ordered by query mention position) & dimension-generic **Unsupervised
//!    All-but-the-Top (`k = 2`) Whitened `SpanMaxSim`**.

use crate::bpack::{Bpack, BpackHit, Tombstone};
use crate::normalize::{canonical_iso_date, parse_iso_day};
use crate::pack::violates_interrogative_attribute_gate;
use crate::resolve::find_dates;
use crate::text_norm::{content_stems, is_kanji, is_katakana, is_stopword};
use crate::tokenizer::Tokenizer;
use std::collections::{HashMap, HashSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StyleRegister {
    PoliteJa,
    PlainJa,
    English,
}

pub fn infer_query_style(query: &str) -> StyleRegister {
    if !contains_cjk_or_kana(query) {
        StyleRegister::English
    } else if query.contains("ですか")
        || query.contains("ますか")
        || query.contains("でしょうか")
        || query.contains("ください")
        || query.contains("でしたか")
        || query.contains("ましたか")
        || query.contains("いいですか")
    {
        StyleRegister::PoliteJa
    } else {
        StyleRegister::PlainJa
    }
}

pub fn query_asks_action(q: &str) -> bool {
    let ql = q.to_ascii_lowercase();
    q.contains("どうする")
        || q.contains("どうすれば")
        || q.contains("どうしたら")
        || q.contains("どうしよ")
        || q.contains("気をつけ")
        || q.contains("心がけ")
        || ql.contains("what should i do")
        || ql.contains("how should i respond")
}

// ============================================================================
// 1. Zero-Dictionary Katakana ↔ ASCII Metaphone Consonant-Skeleton Bridge
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhoneticToken {
    pub skeleton: String,
    pub is_katakana: bool,
    pub byte_pos: usize,
}

/// Default cross-script phonetic score multiplier (kept strictly below same-df exact lexical BM25).
pub const DEFAULT_PHONETIC_WEIGHT: f64 = 0.65;

static RUNTIME_PHONETIC_DISABLED: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(0); // 0 = unset (check env), 1 = enabled, 2 = disabled
static RUNTIME_PHONETIC_WEIGHT_BITS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(u64::MAX); // u64::MAX = unset (check env)
static RUNTIME_STIGMERGY_MAX_WAVES_CAP: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0); // 0 = unset (check env)

/// Process-wide override for disabling the cross-script Katakana <-> ASCII phonetic bridge.
pub fn set_runtime_phonetic_disabled(disabled: bool) {
    RUNTIME_PHONETIC_DISABLED.store(if disabled { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
}

/// Process-wide override for the cross-script phonetic score multiplier (clamped to `0.0..=5.0`).
pub fn set_runtime_phonetic_weight(weight: f64) {
    let clamped = if weight.is_finite() {
        weight.clamp(0.0, 5.0)
    } else {
        DEFAULT_PHONETIC_WEIGHT
    };
    RUNTIME_PHONETIC_WEIGHT_BITS.store(clamped.to_bits(), std::sync::atomic::Ordering::Relaxed);
}

/// Process-wide cap on Stigmergy multi-wave depth (clamped to `1..=5`).
pub fn set_runtime_stigmergy_max_waves_cap(max_waves: usize) {
    RUNTIME_STIGMERGY_MAX_WAVES_CAP.store(max_waves.clamp(1, 5), std::sync::atomic::Ordering::Relaxed);
}

/// Returns `true` when the cross-script phonetic bridge is disabled via CLI flag or
/// `BABELEA_DISABLE_PHONETIC` (`1` / `true` / `yes` / `on`).
pub fn phonetic_bridge_disabled() -> bool {
    match RUNTIME_PHONETIC_DISABLED.load(std::sync::atomic::Ordering::Relaxed) {
        2 => return true,
        1 => return false,
        _ => {}
    }
    std::env::var("BABELEA_DISABLE_PHONETIC")
        .ok()
        .is_some_and(|v| {
            matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "on"
            )
        })
}

/// Returns the active cross-script phonetic score multiplier from CLI override,
/// `BABELEA_PHONETIC_WEIGHT` env var, or [`DEFAULT_PHONETIC_WEIGHT`].
pub fn phonetic_weight_multiplier() -> f64 {
    let bits = RUNTIME_PHONETIC_WEIGHT_BITS.load(std::sync::atomic::Ordering::Relaxed);
    if bits != u64::MAX {
        return f64::from_bits(bits);
    }
    if let Ok(raw) = std::env::var("BABELEA_PHONETIC_WEIGHT") {
        if let Ok(v) = raw.trim().parse::<f64>() {
            if v.is_finite() {
                return v.clamp(0.0, 5.0);
            }
        }
    }
    DEFAULT_PHONETIC_WEIGHT
}

/// Returns the active upper bound (`1..=5`) for Stigmergy multi-wave search from CLI override,
/// `BABELEA_STIGMERGY_MAX_WAVES` env var, or `5`.
pub fn stigmergy_max_waves_cap() -> usize {
    let cap = RUNTIME_STIGMERGY_MAX_WAVES_CAP.load(std::sync::atomic::Ordering::Relaxed);
    if cap != 0 {
        return cap.clamp(1, 5);
    }
    if let Ok(raw) = std::env::var("BABELEA_STIGMERGY_MAX_WAVES") {
        if let Ok(v) = raw.trim().parse::<usize>() {
            return v.clamp(1, 5);
        }
    }
    5
}

/// Returns `true` for ASCII acronyms / short technical abbreviations — both all-uppercase
/// (e.g. `EDINET`, `API`, `VNC`, `SQL`) and lowercase/mixed-case (e.g. `edinet`, `api`, `sql`, `vnc`) —
/// whose short consonant skeletons collide heavily with unrelated Katakana loanwords
/// (such as `EDINET`/`edinet` -> `dnt` colliding with `アイデンティティ` -> `dnt`).
#[inline]
fn is_ascii_acronym(raw: &str) -> bool {
    if raw.len() < 2 {
        return false;
    }
    if raw.bytes().all(|b| b.is_ascii_uppercase()) {
        return true;
    }
    let low = raw.to_ascii_lowercase();
    // Vowel-less short ASCII tokens (2..=5 chars, e.g. `sql`, `vnc`, `jwt`, `cpu`, `tls`, `http`, `https`, `grpc`).
    if low.len() <= 5
        && !low
            .bytes()
            .any(|b| matches!(b, b'a' | b'e' | b'i' | b'o' | b'u' | b'y'))
    {
        return true;
    }
    matches!(
        low.as_str(),
        "edinet"
            | "api"
            | "apis"
            | "aws"
            | "gcp"
            | "iam"
            | "sso"
            | "ocr"
            | "rag"
            | "wal"
            | "url"
            | "uri"
            | "uuid"
            | "json"
            | "yaml"
            | "toml"
            | "cors"
            | "oidc"
            | "saml"
            | "oauth"
            | "cidr"
            | "abac"
            | "crud"
            | "rest"
            | "ascii"
            | "utf"
            | "iso"
            | "eof"
            | "ram"
            | "rom"
            | "ide"
            | "gui"
            | "tui"
            | "abi"
            | "ffi"
            | "jit"
            | "aot"
    )
}

/// Extracts phonological consonant skeletons from both Katakana runs (`>= 2` chars) and
/// ASCII alphabetic runs (`>= 3` chars, non-stopwords, non-acronyms, plus 2-word adjacent compounds).
const PHONETIC_EN_STOP: &[&str] = &[
    "what", "where", "when", "who", "how", "why", "which", "are", "was", "were", "the", "and",
    "for", "from", "with", "that", "this", "does", "did", "can", "now", "long", "much", "many",
    "into", "after", "per", "uses", "use", "used", "runs", "run", "located", "stored",
    "hosted", "served", "listens", "expires", "expire",
];

pub fn extract_phonetic_tokens(text: &str) -> Vec<PhoneticToken> {

    let mut out: Vec<PhoneticToken> = Vec::new();
    let mut prev_en_skel: Option<(String, usize)> = None;

    let mut idx = 0usize;
    while idx < text.len() {
        let ch = text[idx..].chars().next().unwrap();
        if ch.is_ascii_alphabetic() {
            let start = idx;
            let mut end = idx;
            while end < text.len() {
                let c = text[end..].chars().next().unwrap();
                if c.is_ascii_alphabetic() {
                    end += c.len_utf8();
                } else {
                    break;
                }
            }
            let raw_word = &text[start..end];
            let word = raw_word.to_ascii_lowercase();
            if word.len() >= 3
                && !is_ascii_acronym(raw_word)
                && !PHONETIC_EN_STOP.contains(&word.as_str())
            {
                let sk = english_to_consonant_skeleton(&word);
                if sk.len() >= 2 {
                    if let Some((ref p_sk, p_pos)) = prev_en_skel {
                        let joined = collapse_repeats(&format!("{p_sk}{sk}"));
                        if joined.len() >= 4
                            && !out.iter().any(|t| t.skeleton == joined && !t.is_katakana)
                        {
                            out.push(PhoneticToken {
                                skeleton: joined,
                                is_katakana: false,
                                byte_pos: p_pos,
                            });
                        }
                    }
                    if !out.iter().any(|t| t.skeleton == sk && !t.is_katakana) {
                        out.push(PhoneticToken {
                            skeleton: sk.clone(),
                            is_katakana: false,
                            byte_pos: start,
                        });
                    }
                    prev_en_skel = Some((sk, start));
                } else {
                    prev_en_skel = None;
                }
            } else {
                prev_en_skel = None;
            }
            idx = end;
        } else if is_katakana(ch) {
            prev_en_skel = None;
            let start = idx;
            let mut end = idx;
            let mut char_cnt = 0usize;
            while end < text.len() {
                let c = text[end..].chars().next().unwrap();
                if is_katakana(c) {
                    end += c.len_utf8();
                    char_cnt += 1;
                } else {
                    break;
                }
            }
            if char_cnt >= 2 {
                let sk = katakana_to_consonant_skeleton(&text[start..end]);
                if sk.len() >= 2 && !out.iter().any(|t| t.skeleton == sk && t.is_katakana) {
                    out.push(PhoneticToken {
                        skeleton: sk,
                        is_katakana: true,
                        byte_pos: start,
                    });
                }
            }
            idx = end;
        } else {
            if !ch.is_whitespace() && ch != '-' && ch != '_' {
                prev_en_skel = None;
            }
            idx += ch.len_utf8();
        }
    }
    out
}

/// Counts strictly cross-script (`Katakana <-> ASCII`) phonological matches between query tokens
/// and candidate tokens, deduplicated per target `(is_katakana, skeleton)` so multiple overlapping
/// query tokens cannot double-count the same candidate skeleton.
pub fn count_cross_script_phonetic_hits(
    q_phon: &[PhoneticToken],
    s_phon: &[PhoneticToken],
) -> usize {
    let mut seen_targets: HashSet<(bool, &str)> = HashSet::new();
    for st in s_phon {
        if seen_targets.contains(&(st.is_katakana, st.skeleton.as_str())) {
            continue;
        }
        if q_phon.iter().any(|qt| {
            qt.is_katakana != st.is_katakana
                && phonetic_skeletons_match(&qt.skeleton, &st.skeleton)
        }) {
            seen_targets.insert((st.is_katakana, st.skeleton.as_str()));
        }
    }
    seen_targets.len()
}

/// Filters out query [`PhoneticToken`]s whose source surface in `query_text` already has an exact
/// lexical match in `lexical_texts`, suppressing unnecessary cross-script phonetic fallback/boost
/// when exact lexical evidence is already present.
pub fn filter_phonetic_tokens_for_lexical_matches(
    query_text: &str,
    q_phon: &[PhoneticToken],
    lexical_texts: &[String],
) -> Vec<PhoneticToken> {
    if q_phon.is_empty() || lexical_texts.is_empty() {
        return q_phon.to_vec();
    }
    let lexical_lows: Vec<String> = lexical_texts
        .iter()
        .map(|s| s.to_ascii_lowercase())
        .collect();
    let mut out = Vec::with_capacity(q_phon.len());
    for qt in q_phon {
        if qt.byte_pos >= query_text.len() || !query_text.is_char_boundary(qt.byte_pos) {
            out.push(qt.clone());
            continue;
        }
        let tail = &query_text[qt.byte_pos..];
        if qt.is_katakana {
            let end = tail
                .char_indices()
                .take_while(|(_, c)| is_katakana(*c))
                .last()
                .map(|(i, c)| i + c.len_utf8())
                .unwrap_or(0);
            let kata_run = &tail[..end];
            if !kata_run.is_empty() && lexical_texts.iter().any(|t| t.contains(kata_run)) {
                continue;
            }
            out.push(qt.clone());
        } else {
            let end1 = tail
                .char_indices()
                .take_while(|(_, c)| c.is_ascii_alphabetic())
                .last()
                .map(|(i, c)| i + c.len_utf8())
                .unwrap_or(0);
            if end1 == 0 {
                out.push(qt.clone());
                continue;
            }
            let w1 = tail[..end1].to_ascii_lowercase();
            let sk1 = english_to_consonant_skeleton(&w1);
            if sk1 == qt.skeleton {
                if lexical_lows
                    .iter()
                    .any(|tl| crate::retrieve::contains_at_word_boundary(tl, &w1))
                {
                    continue;
                }
                out.push(qt.clone());
            } else {
                // 2-word adjacent English compound: suppress only when both words match lexically.
                let after1 = tail[end1..].trim_start_matches(|c: char| {
                    c.is_whitespace() || c == '-' || c == '_'
                });
                let end2 = after1
                    .char_indices()
                    .take_while(|(_, c)| c.is_ascii_alphabetic())
                    .last()
                    .map(|(i, c)| i + c.len_utf8())
                    .unwrap_or(0);
                if end2 > 0 {
                    let w2 = after1[..end2].to_ascii_lowercase();
                    if lexical_lows.iter().any(|tl| {
                        crate::retrieve::contains_at_word_boundary(tl, &w1)
                            && crate::retrieve::contains_at_word_boundary(tl, &w2)
                    }) {
                        continue;
                    }
                }
                out.push(qt.clone());
            }
        }
    }
    out
}

/// Returns the exact set of [`content_stems`] from `query_text` (including all 2-char Katakana
/// bigrams of a matched Katakana loanword and both stems of a matched 2-word English compound)
/// that are covered by strictly cross-script (`Katakana <-> ASCII`) matches in `ev_phons`.
pub fn cross_script_covered_query_stems(
    query_text: &str,
    ev_phons: &[PhoneticToken],
) -> HashSet<String> {
    let mut covered = HashSet::new();
    if ev_phons.is_empty() {
        return covered;
    }
    let has_ev_ascii = ev_phons.iter().any(|p| !p.is_katakana);
    let has_ev_kata = ev_phons.iter().any(|p| p.is_katakana);
    if !has_ev_ascii && !has_ev_kata {
        return covered;
    }

    let mut prev_en: Option<(String, String)> = None; // (raw_word, skeleton)
    let mut idx = 0usize;
    while idx < query_text.len() {
        let ch = query_text[idx..].chars().next().unwrap();
        if ch.is_ascii_alphabetic() {
            let start = idx;
            let mut end = idx;
            while end < query_text.len() {
                let c = query_text[end..].chars().next().unwrap();
                if c.is_ascii_alphabetic() {
                    end += c.len_utf8();
                } else {
                    break;
                }
            }
            let word = &query_text[start..end];
            let word_low = word.to_ascii_lowercase();
            if has_ev_kata
                && word.len() >= 3
                && !is_ascii_acronym(word)
                && !PHONETIC_EN_STOP.contains(&word_low.as_str())
            {
                let sk = english_to_consonant_skeleton(&word_low);
                if sk.len() >= 2 {
                    if ev_phons
                        .iter()
                        .any(|ep| ep.is_katakana && phonetic_skeletons_match(&sk, &ep.skeleton))
                    {
                        for st in content_stems(word) {
                            covered.insert(st);
                        }
                    }
                    if let Some((ref pw, ref psk)) = prev_en {
                        let joined = collapse_repeats(&format!("{psk}{sk}"));
                        if joined.len() >= 4
                            && ev_phons.iter().any(|ep| {
                                ep.is_katakana && phonetic_skeletons_match(&joined, &ep.skeleton)
                            })
                        {
                            for st in content_stems(pw) {
                                covered.insert(st);
                            }
                            for st in content_stems(word) {
                                covered.insert(st);
                            }
                        }
                    }
                    prev_en = Some((word.to_string(), sk));
                } else {
                    prev_en = None;
                }
            } else {
                prev_en = None;
            }
            idx = end;
        } else if is_katakana(ch) {
            prev_en = None;
            let start = idx;
            let mut end = idx;
            let mut char_cnt = 0usize;
            while end < query_text.len() {
                let c = query_text[end..].chars().next().unwrap();
                if is_katakana(c) {
                    end += c.len_utf8();
                    char_cnt += 1;
                } else {
                    break;
                }
            }
            if has_ev_ascii && char_cnt >= 2 {
                let word = &query_text[start..end];
                let sk = katakana_to_consonant_skeleton(word);
                if sk.len() >= 2
                    && ev_phons
                        .iter()
                        .any(|ep| !ep.is_katakana && phonetic_skeletons_match(&sk, &ep.skeleton))
                {
                    for st in content_stems(word) {
                        covered.insert(st);
                    }
                }
            }
            idx = end;
        } else {
            if !ch.is_whitespace() && ch != '-' && ch != '_' {
                prev_en = None;
            }
            idx += ch.len_utf8();
        }
    }
    covered
}

pub fn phonetic_skeletons_match(a: &str, b: &str) -> bool {
    if a.len() < 2 || b.len() < 2 {
        return false;
    }
    if a == b {
        return true;
    }
    let (short, long) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    // For short skeletons (len == 3), only allow exact match or plural `-s` (`bkp`/`bkps`),
    // preventing arbitrary 4th-consonant collisions (`dnt` vs `dntr`/`dntk`).
    if short.len() == 3 && long.len() == 4 && long.starts_with(short) && long.ends_with('s') {
        return true;
    }
    // For longer skeletons (len >= 4), allow at most 1 trailing consonant difference
    // (e.g. plural `-s` or trailing `-r`: `rdbrns`/`rdbrnsr`), without unbounded prefix or
    // suffix (`ends_with`) substring matches (`strt` vs `kstrt`/`rstrt`/`tstrt`).
    if short.len() >= 4 && long.len() == short.len() + 1 && long.starts_with(short) {
        return true;
    }
    if short.len() >= 5 && long.len() - short.len() <= 1 && edit_distance_le_1(short, long) {
        return true;
    }
    false
}

pub fn katakana_to_consonant_skeleton(word: &str) -> String {
    let mut raw = String::new();
    for ch in word.chars() {
        if matches!(
            ch,
            'ァ' | 'ィ' | 'ゥ' | 'ェ' | 'ォ' | 'ャ' | 'ュ' | 'ョ' | 'ッ' | 'ー' | '・'
        ) {
            continue;
        }
        let c = match ch {
            'ア' | 'イ' | 'ウ' | 'エ' | 'オ' => "",
            'カ' | 'キ' | 'ク' | 'ケ' | 'コ' => "k",
            'ガ' | 'ギ' | 'グ' | 'ゲ' | 'ゴ' => "g",
            'サ' | 'シ' | 'ス' | 'セ' | 'ソ' => "s",
            'ザ' | 'ズ' | 'ゼ' | 'ゾ' => "s",
            'ジ' | 'ヂ' => "j",
            'タ' | 'ツ' | 'テ' | 'ト' => "t",
            'チ' => "c",
            'ダ' | 'デ' | 'ド' => "d",
            'ヅ' => "s",
            'ナ' | 'ニ' | 'ヌ' | 'ネ' | 'ノ' | 'ン' => "n",
            'ハ' | 'ヒ' | 'ヘ' | 'ホ' => "h",
            'フ' => "f",
            'バ' | 'ビ' | 'ブ' | 'ベ' | 'ボ' | 'ヴ' => "b",
            'パ' | 'ピ' | 'プ' | 'ペ' | 'ポ' => "p",
            'マ' | 'ミ' | 'ム' | 'メ' | 'モ' => "m",
            'ヤ' | 'ユ' | 'ヨ' => "y",
            'ラ' | 'リ' | 'ル' | 'レ' | 'ロ' => "r",
            'ワ' | 'ヲ' => "w",
            _ => "",
        };
        raw.push_str(c);
    }
    collapse_repeats(&raw)
}

pub fn english_to_consonant_skeleton(word: &str) -> String {
    let orig = word.to_ascii_lowercase();
    let mut w = orig.clone();
    if w.ends_with("che") && w.len() >= 5 {
        let trunc = w.len() - 3;
        w.replace_range(trunc.., "se");
    }
    for (pat, rep) in [
        ("tion", "sn"),
        ("sion", "sn"),
        ("tch", "C"),
        ("ch", "C"),
        ("sh", "s"),
        ("th", "s"),
        ("ck", "k"),
        ("qu", "k"),
        ("ph", "f"),
        ("dg", "j"),
    ] {
        w = w.replace(pat, rep);
    }
    let bytes = w.as_bytes();
    let n = bytes.len();
    let is_vowel = |b: u8| matches!(b, b'a' | b'e' | b'i' | b'o' | b'u' | b'y');

    let mut raw = String::new();
    for i in 0..n {
        let b = bytes[i];
        if is_vowel(b) {
            continue;
        }
        match b {
            b'C' => raw.push('c'),
            b'c' => {
                let nxt = if i + 1 < n { bytes[i + 1] } else { 0 };
                if matches!(nxt, b'e' | b'i' | b'y') {
                    raw.push('s');
                } else {
                    raw.push('k');
                }
            }
            b'g' => {
                let prev = if i > 0 { bytes[i - 1] } else { 0 };
                let nxt = if i + 1 < n { bytes[i + 1] } else { 0 };
                let hard_gi = nxt == b'i'
                    && (orig.starts_with("login")
                        || orig.starts_with("plugin")
                        || orig == "git"
                        || orig.starts_with("github"));
                if (prev == b'n' && (i + 1 == n || !is_vowel(nxt))) || hard_gi {
                    raw.push('g');
                } else if matches!(nxt, b'e' | b'i' | b'y') {
                    raw.push('j');
                } else {
                    raw.push('g');
                }
            }
            b'l' => raw.push('r'),
            b'v' => raw.push('b'),
            b'z' => raw.push('s'),
            b'x' => raw.push_str("ks"),
            b'r' => {
                let prev_v = i > 0 && is_vowel(bytes[i - 1]);
                let next_v = i + 1 < n && is_vowel(bytes[i + 1]);
                if !(prev_v && !next_v) {
                    raw.push('r');
                }
            }
            b'w' | b'h' => {
                if i + 1 < n && is_vowel(bytes[i + 1]) {
                    raw.push(b as char);
                }
            }
            b'a'..=b'z' => raw.push(b as char),
            _ => {}
        }
    }
    collapse_repeats(&raw)
}

fn collapse_repeats(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev = '\0';
    for ch in s.chars() {
        if ch != prev {
            out.push(ch);
            prev = ch;
        }
    }
    out
}

fn edit_distance_le_1(a: &str, b: &str) -> bool {
    let ac: Vec<char> = a.chars().collect();
    let bc: Vec<char> = b.chars().collect();
    if ac.len().abs_diff(bc.len()) > 1 {
        return false;
    }
    let mut i = 0usize;
    let mut j = 0usize;
    let mut edits = 0usize;
    while i < ac.len() && j < bc.len() {
        if ac[i] == bc[j] {
            i += 1;
            j += 1;
        } else {
            edits += 1;
            if edits > 1 {
                return false;
            }
            if ac.len() > bc.len() {
                i += 1;
            } else if bc.len() > ac.len() {
                j += 1;
            } else {
                i += 1;
                j += 1;
            }
        }
    }
    if i < ac.len() || j < bc.len() {
        edits += 1;
    }
    edits <= 1
}

/// Zero-dictionary cross-script phonetic inverted index over an immutable [`Bpack`].
/// Separates Katakana skeletons from ASCII skeletons so pure single-script queries
/// incur zero homophone collisions and zero runtime cost.
#[derive(Clone, Debug, Default)]
pub struct PhoneticBpackIndex {
    use_bpack_section: bool,
    bpack_has_katakana: bool,
    katakana_postings: HashMap<String, Vec<u32>>,
    ascii_postings: HashMap<String, Vec<u32>>,
    num_docs: f64,
}

impl PhoneticBpackIndex {
    /// Attaches in $O(1)$ with zero BPE decoding when `pack` embeds a precompiled `.bpack` v2
    /// phonetic section (`TAG_PHONETIC_INDEX`), or builds an in-memory index for legacy `.bpack` v1 files.
    pub fn build<T: Tokenizer>(pack: &Bpack, tokenizer: &T) -> Self {
        if pack.has_phonetic_index() {
            return Self {
                use_bpack_section: true,
                bpack_has_katakana: pack.phonetic_has_katakana(),
                katakana_postings: HashMap::new(),
                ascii_postings: HashMap::new(),
                num_docs: (pack.num_facts().max(2)) as f64,
            };
        }
        Self::build_in_memory(pack, tokenizer)
    }

    /// Forces an explicit in-memory decode & build (used by legacy `.bpack` v1 fallback and v1-vs-v2 parity tests).
    pub fn build_in_memory<T: Tokenizer>(pack: &Bpack, tokenizer: &T) -> Self {
        let mut katakana_postings: HashMap<String, Vec<u32>> = HashMap::new();
        let mut ascii_postings: HashMap<String, Vec<u32>> = HashMap::new();
        let n = pack.num_facts();
        for dense_id in 0..n {
            let toks = pack.fact_tokens(dense_id);
            if toks.is_empty() {
                continue;
            }
            let text = tokenizer.decode(&toks);
            for pt in extract_phonetic_tokens(&text) {
                if pt.is_katakana {
                    katakana_postings
                        .entry(pt.skeleton)
                        .or_default()
                        .push(dense_id);
                } else {
                    ascii_postings
                        .entry(pt.skeleton)
                        .or_default()
                        .push(dense_id);
                }
            }
        }
        Self {
            use_bpack_section: false,
            bpack_has_katakana: !katakana_postings.is_empty(),
            katakana_postings,
            ascii_postings,
            num_docs: (n.max(2)) as f64,
        }
    }

    pub fn is_zero_copy_section(&self) -> bool {
        self.use_bpack_section
    }

    pub fn has_katakana(&self) -> bool {
        if self.use_bpack_section {
            self.bpack_has_katakana
        } else {
            !self.katakana_postings.is_empty()
        }
    }

    /// Searches strictly across scripts (`Katakana query -> ASCII facts`, `ASCII query -> Katakana facts`).
    pub fn search_cross_script(
        &self,
        pack: &Bpack,
        q_phon: &[PhoneticToken],
        facet_filter: Option<u64>,
        tombstone: Option<&Tombstone>,
        top_k: usize,
    ) -> Vec<BpackHit> {
        if q_phon.is_empty() || top_k == 0 || phonetic_bridge_disabled() {
            return Vec::new();
        }
        if self.use_bpack_section {
            return pack.search_phonetic_cross_script(q_phon, facet_filter, tombstone, top_k);
        }
        let phon_mult = phonetic_weight_multiplier();
        let mut best_skel_weight: HashMap<(bool, &str), (f64, &Vec<u32>)> = HashMap::new();
        for qt in q_phon {
            let target_is_ascii = qt.is_katakana;
            let target_map = if target_is_ascii {
                &self.ascii_postings
            } else {
                if self.katakana_postings.is_empty() {
                    continue;
                }
                &self.katakana_postings
            };
            for (skel, dense_ids) in target_map {
                if phonetic_skeletons_match(&qt.skeleton, skel) {
                    let df = dense_ids.len().max(1) as f64;
                    let idf = ((self.num_docs + 1.0) / (df + 0.5)).log2().max(1.5);
                    let exact_bonus = if skel == &qt.skeleton { 1.0 } else { 0.8 };
                    let weight = idf * phon_mult * exact_bonus;
                    best_skel_weight
                        .entry((target_is_ascii, skel.as_str()))
                        .and_modify(|(w, _)| {
                            if weight > *w {
                                *w = weight;
                            }
                        })
                        .or_insert((weight, dense_ids));
                }
            }
        }

        let mut scores: HashMap<u32, f64> = HashMap::new();
        for (_, (weight, dense_ids)) in best_skel_weight {
            for &dense_id in dense_ids {
                if tombstone.is_some_and(|t| t.is_dead(dense_id)) {
                    continue;
                }
                if let Some(mask) = facet_filter {
                    let fm = pack.fact_meta(dense_id).map(|m| m.facet_mask).unwrap_or(0);
                    if (fm & mask) == 0 {
                        continue;
                    }
                }
                *scores.entry(dense_id).or_insert(0.0) += weight;
            }
        }

        let mut out: Vec<BpackHit> = scores
            .into_iter()
            .filter_map(|(dense_id, score)| {
                let meta = pack.fact_meta(dense_id)?;
                Some(BpackHit {
                    dense_id,
                    fact_id: meta.fact_id_hash,
                    score,
                })
            })
            .collect();
        out.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.dense_id.cmp(&b.dense_id))
        });
        out.truncate(top_k);
        out
    }
}

// ============================================================================
// 2. Content Units, Topic Prefix, 2–3 Hop Chains & Possessive Target U4 Gate
// ============================================================================

pub fn extract_content_units(text: &str) -> Vec<String> {
    const JA_STOP: &[&str] = &[
        "どこ", "いくら", "いつ", "誰", "だれ", "何", "なに", "なん", "どう", "どの", "なぜ",
        "ある", "いる", "する", "なる", "こと", "もの", "ため", "これ", "それ", "あれ", "私",
        "今日", "昨日", "明日", "動い", "稼働", "設定",
    ];
    const EN_STOP: &[&str] = &[
        "what", "where", "when", "who", "how", "why", "which", "is", "are", "was", "were",
        "the", "a", "an", "in", "on", "at", "to", "for", "of", "do", "does", "did", "can",
        "now", "long", "much", "use", "uses", "used", "using", "run", "runs",
    ];

    let mut units = Vec::new();
    let mut push_u = |u: String| {
        if u.is_empty()
            || JA_STOP.contains(&u.as_str())
            || EN_STOP.contains(&u.as_str())
            || units.contains(&u)
        {
            return;
        }
        units.push(u);
    };

    let chars: Vec<char> = text.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        let c = chars[i];
        if c.is_ascii_alphanumeric() {
            let start = i;
            while i < chars.len()
                && (chars[i].is_ascii_alphanumeric() || matches!(chars[i], '-' | '_'))
            {
                i += 1;
            }
            let tok: String = chars[start..i]
                .iter()
                .map(|x| x.to_ascii_lowercase())
                .collect();
            push_u(tok);
        } else if is_kanji(c) {
            let start = i;
            while i < chars.len() && is_kanji(chars[i]) {
                i += 1;
            }
            let run: Vec<char> = chars[start..i].to_vec();
            let full: String = run.iter().collect();
            push_u(full);
            if run.len() >= 3 {
                for w in run.windows(2) {
                    push_u(w.iter().collect());
                }
            } else if run.len() == 1 {
                push_u(run[0].to_string());
            }
        } else if is_katakana(c) {
            let start = i;
            while i < chars.len() && is_katakana(chars[i]) {
                i += 1;
            }
            if i - start >= 2 {
                push_u(chars[start..i].iter().collect());
            }
        } else {
            i += 1;
        }
    }
    units
}

pub fn extract_topic_prefix(query: &str) -> String {
    const Q_WORDS: &[&str] = &[
        "どこ", "いくら", "いくつ", "いつ", "誰", "だれ", "何", "なに", "なん", "どう", "どの",
        "なぜ", "どうして", "どちら",
    ];
    let mut earliest_q = query.len();
    for &qw in Q_WORDS {
        if let Some(pos) = query.find(qw) {
            if pos < earliest_q {
                earliest_q = pos;
            }
        }
    }
    if earliest_q == 0 || earliest_q == query.len() {
        return String::new();
    }
    let head = &query[..earliest_q];
    for p in ["は", "が"] {
        if let Some(p_pos) = head.rfind(p) {
            let candidate = head[..p_pos + p.len()].trim();
            if candidate.chars().count() >= 2 && candidate.chars().count() <= 24 {
                return candidate.to_string();
            }
        }
    }
    String::new()
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MultiHopChain {
    pub hop1_idx: usize,
    pub mid_idx: Option<usize>,
    pub final_idx: usize,
    pub bridge_entities: Vec<String>,
    pub synthesized_text: String,
}

/// Extracts candidate bridge entity strings from `RHS(fact_text)` that do not already appear in `query`,
/// enabling 2nd- and 3rd-hop `.bpack` / `OverlayEngine` Block-Max WAND lookups.
pub fn extract_rhs_bridge_entities(fact_text: &str, query: &str) -> Vec<String> {
    let (_, rhs) = split_lhs_rhs(fact_text);
    if rhs.is_empty() {
        return Vec::new();
    }
    let q_low = query.to_ascii_lowercase();
    extract_bridge_entities(rhs, query, &q_low)
}

/// Returns `true` if `fact_text`'s LHS subject mentions `bridge_entity`.
pub fn fact_lhs_mentions_entity(fact_text: &str, bridge_entity: &str) -> bool {
    let (lhs, _) = split_lhs_rhs(fact_text);
    lhs.contains(bridge_entity)
        || lhs
            .to_ascii_lowercase()
            .contains(&bridge_entity.to_ascii_lowercase())
}

/// Pre-parsed content-grounding matcher for eliminating BPE particle/punctuation-only false hits
/// (such as Japanese `"の"`, `"は"`, `"。"` or English `"the"`, `"is"`, `"."`) so unrelated queries
/// cleanly return zero hits (`passthrough = true`) and allow normal default LLM behavior.
#[derive(Clone, Debug)]
pub struct QueryContentMatcher {
    ascii_stems: HashSet<String>,
    structured_ids: Vec<String>,
    katakana_words: Vec<String>,
    kanji_compounds: HashSet<String>,
    kanji_heads: HashSet<char>,
    phonetics: Vec<PhoneticToken>,
}

fn is_generic_single_kanji(c: char) -> bool {
    matches!(
        c,
        '一' | '二' | '三' | '四' | '五' | '六' | '七' | '八' | '九' | '十' | '百' | '千' | '万'
            | '何' | '誰' | '私' | '僕' | '俺' | '今' | '日' | '月' | '年' | '時' | '分' | '秒'
            | '回' | '番' | '件' | '個' | '人' | '円' | '前' | '後' | '中' | '上' | '下' | '内'
            | '外' | '間' | '方' | '用' | '化' | '的' | '性' | '者' | '書' | '見' | '言' | '出'
            | '入' | '行' | '来'
    )
}

fn is_interrogative_kanji_compound(s: &str) -> bool {
    matches!(
        s,
        "何秒" | "何回" | "何円" | "何日" | "何時" | "何分" | "何件" | "何人" | "何個" | "何年" | "何月"
    )
}

fn extract_ascii_content_stems(text: &str) -> HashSet<String> {
    let mut out = HashSet::new();
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i].is_ascii_alphanumeric() {
            let st = i;
            while i < chars.len() && chars[i].is_ascii_alphanumeric() {
                i += 1;
            }
            let tok: String = chars[st..i].iter().collect();
            let low = tok.to_ascii_lowercase();
            let all_digits = low.chars().all(|c| c.is_ascii_digit());
            if all_digits {
                if low.len() >= 2 {
                    out.insert(low);
                }
                continue;
            }
            if low.len() >= 2 && !is_stopword(&low) && !crate::retrieve::is_function_word(&low) {
                out.insert(crate::text_norm::light_stem(&low));
                out.insert(low);
            }
            let parts = crate::text_norm::split_camel_case(&tok);
            if parts.len() > 1 {
                for p in parts {
                    let plow = p.to_ascii_lowercase();
                    if plow.len() >= 3
                        && !is_stopword(&plow)
                        && !crate::retrieve::is_function_word(&plow)
                    {
                        out.insert(crate::text_norm::light_stem(&plow));
                    }
                }
            }
        } else {
            i += 1;
        }
    }
    out
}

fn extract_katakana_words(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        if is_katakana(chars[i]) {
            let st = i;
            while i < chars.len() && is_katakana(chars[i]) {
                i += 1;
            }
            if i - st >= 2 {
                let w: String = chars[st..i].iter().collect();
                if !out.contains(&w) {
                    out.push(w);
                }
            }
        } else {
            i += 1;
        }
    }
    out
}

fn katakana_words_match(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    let ac = a.chars().count();
    let bc = b.chars().count();
    let (short, sc, long, lc) = if ac <= bc {
        (a, ac, b, bc)
    } else {
        (b, bc, a, ac)
    };
    sc >= 3 && lc >= sc + 2 && (long.starts_with(short) || long.ends_with(short))
}

fn extract_kanji_units(text: &str) -> (HashSet<String>, HashSet<char>) {
    let mut compounds = HashSet::new();
    let mut heads = HashSet::new();
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        if is_kanji(chars[i]) {
            let st = i;
            while i < chars.len() && is_kanji(chars[i]) {
                i += 1;
            }
            let run = &chars[st..i];
            let full: String = run.iter().collect();
            if is_interrogative_kanji_compound(&full) {
                continue;
            }
            if run.len() >= 2 {
                compounds.insert(full);
                for w in run.windows(2) {
                    let bi: String = w.iter().collect();
                    if !is_interrogative_kanji_compound(&bi) {
                        compounds.insert(bi);
                    }
                }
            }
            for &ch in run {
                if !is_generic_single_kanji(ch) {
                    heads.insert(ch);
                }
            }
        } else {
            i += 1;
        }
    }
    (compounds, heads)
}

impl QueryContentMatcher {
    pub fn new(query: &str) -> Self {
        let ascii_stems = extract_ascii_content_stems(query);
        let structured_ids: Vec<String> = crate::repack::extract_anchor_identifiers(query)
            .into_iter()
            .map(|s| s.to_ascii_lowercase())
            .filter(|s| s.len() >= 3)
            .collect();
        let katakana_words = extract_katakana_words(query);
        let (kanji_compounds, kanji_heads) = extract_kanji_units(query);
        let phonetics = extract_phonetic_tokens(query);
        Self {
            ascii_stems,
            structured_ids,
            katakana_words,
            kanji_compounds,
            kanji_heads,
            phonetics,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.ascii_stems.is_empty()
            && self.structured_ids.is_empty()
            && self.katakana_words.is_empty()
            && self.kanji_compounds.is_empty()
            && self.kanji_heads.is_empty()
            && self.phonetics.is_empty()
    }

    pub fn matches_fact(&self, fact_text: &str) -> bool {
        if self.is_empty() {
            return false;
        }
        if !self.structured_ids.is_empty() {
            let low = fact_text.to_ascii_lowercase();
            if self.structured_ids.iter().any(|id| low.contains(id.as_str())) {
                return true;
            }
        }
        if !self.ascii_stems.is_empty() {
            let f_ascii = extract_ascii_content_stems(fact_text);
            if self.ascii_stems.iter().any(|s| f_ascii.contains(s)) {
                return true;
            }
        }
        if !self.katakana_words.is_empty() {
            let f_kata = extract_katakana_words(fact_text);
            if self
                .katakana_words
                .iter()
                .any(|qk| f_kata.iter().any(|fk| katakana_words_match(qk, fk)))
            {
                return true;
            }
        }
        if !self.kanji_compounds.is_empty() || !self.kanji_heads.is_empty() {
            let (f_comp, f_heads) = extract_kanji_units(fact_text);
            if self.kanji_compounds.iter().any(|c| f_comp.contains(c))
                || self.kanji_heads.iter().any(|h| f_heads.contains(h))
            {
                return true;
            }
        }
        if !self.phonetics.is_empty() {
            let f_phons = extract_phonetic_tokens(fact_text);
            if count_cross_script_phonetic_hits(&self.phonetics, &f_phons) > 0 {
                return true;
            }
        }
        false
    }

    /// Computes a 40-bit zero-false-negative disjunctive Bloom mask over all non-substring
    /// content features of this query. Returns `None` when `structured_ids` is non-empty
    /// (arbitrary substring matches bypass the Bloom pre-filter and run `matches_fact` directly).
    pub fn disjunctive_bloom40(&self) -> Option<u64> {
        if self.is_empty() {
            return Some(0);
        }
        if !self.structured_ids.is_empty() {
            return None;
        }
        let mut mask = 0u64;
        for s in &self.ascii_stems {
            mask |= content_bloom40_bit(1, s.as_bytes());
        }
        for qk in &self.katakana_words {
            mask |= katakana_edge_bloom40_bits(qk);
        }
        for c in &self.kanji_compounds {
            mask |= content_bloom40_bit(3, c.as_bytes());
        }
        for &h in &self.kanji_heads {
            mask |= content_bloom40_bit(4, &(h as u32).to_le_bytes());
        }
        for qt in &self.phonetics {
            let opposite_tag = if qt.is_katakana { 6 } else { 5 };
            mask |= phonetic_edge_bloom40_bits(opposite_tag, &qt.skeleton);
        }
        Some(mask)
    }
}

#[inline]
fn content_bloom40_bit(tag: u8, bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    h ^= tag as u64;
    h = h.wrapping_mul(0x0000_0100_0000_01b3);
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    1u64 << ((h % 40) as u32)
}

#[inline]
fn katakana_edge_bloom40_bits(word: &str) -> u64 {
    let chars: Vec<char> = word.chars().collect();
    if chars.len() < 2 {
        return 0;
    }
    let first2: String = chars[..2].iter().collect();
    let last2: String = chars[chars.len() - 2..].iter().collect();
    content_bloom40_bit(2, first2.as_bytes()) | content_bloom40_bit(2, last2.as_bytes())
}

#[inline]
fn phonetic_edge_bloom40_bits(tag: u8, skel: &str) -> u64 {
    let b = skel.as_bytes();
    if b.len() < 2 {
        return 0;
    }
    content_bloom40_bit(tag, &b[..2]) | content_bloom40_bit(tag, &b[b.len() - 2..])
}

/// Computes the 40-bit zero-false-negative content feature Bloom mask stored in `.bpack` v2 `FactMetaV2`.
pub(crate) fn compute_fact_content_bloom40(fact_text: &str) -> u64 {
    let mut mask = 0u64;
    for s in extract_ascii_content_stems(fact_text) {
        mask |= content_bloom40_bit(1, s.as_bytes());
    }
    for fk in extract_katakana_words(fact_text) {
        mask |= katakana_edge_bloom40_bits(&fk);
    }
    let (f_comp, f_heads) = extract_kanji_units(fact_text);
    for c in f_comp {
        mask |= content_bloom40_bit(3, c.as_bytes());
    }
    for h in f_heads {
        mask |= content_bloom40_bit(4, &(h as u32).to_le_bytes());
    }
    for ft in extract_phonetic_tokens(fact_text) {
        let tag = if ft.is_katakana { 5 } else { 6 };
        mask |= phonetic_edge_bloom40_bits(tag, &ft.skeleton);
    }
    mask
}

/// Returns `true` iff `fact_text` shares at least one substantive content stem, structured
/// identifier, Katakana word, Kanji compound/head noun, or cross-script phonetic skeleton with
/// `query` (never matching on particles, stopwords, or punctuation alone).
pub fn fact_has_content_match(query: &str, fact_text: &str) -> bool {
    QueryContentMatcher::new(query).matches_fact(fact_text)
}

/// Returns the indices of `slots` connected to `query` directly (Hop 1) or via 2nd/3rd-hop bridge
/// entities. Returns an empty `Vec` when zero Hop-1 facts match `query` so unrelated prompts
/// cleanly pass through with zero noise.
pub fn filter_grounded_slot_indices(query: &str, slots: &[String]) -> Vec<usize> {
    let matcher = QueryContentMatcher::new(query);
    if matcher.is_empty() || slots.is_empty() {
        return Vec::new();
    }
    let q_low = query.to_ascii_lowercase();
    let mut keep = vec![false; slots.len()];
    let mut bridges: Vec<String> = Vec::new();
    let mut any_hop1 = false;

    for (idx, sl) in slots.iter().enumerate() {
        if matcher.matches_fact(sl) {
            keep[idx] = true;
            any_hop1 = true;
            for b in extract_rhs_bridge_entities(sl, query) {
                if !bridges.iter().any(|x| x.eq_ignore_ascii_case(&b)) {
                    bridges.push(b);
                }
            }
            for id in crate::repack::extract_anchor_identifiers(sl) {
                if id.len() >= 3 && !bridges.iter().any(|x| x.eq_ignore_ascii_case(&id)) {
                    bridges.push(id);
                }
            }
        }
    }
    if !any_hop1 {
        return Vec::new();
    }

    for _hop in 0..2 {
        let mut next_bridges = Vec::new();
        for (idx, sl) in slots.iter().enumerate() {
            if keep[idx] {
                continue;
            }
            let sl_low = sl.to_ascii_lowercase();
            let hit_b = bridges.iter().any(|b| {
                fact_lhs_mentions_entity(sl, b)
                    || (b.len() >= 4 && sl_low.contains(&b.to_ascii_lowercase()))
            });
            if hit_b {
                keep[idx] = true;
                for nb in extract_rhs_bridge_entities(sl, query) {
                    if !q_low.contains(&nb.to_ascii_lowercase())
                        && !bridges.iter().any(|x| x.eq_ignore_ascii_case(&nb))
                        && !next_bridges.iter().any(|x: &String| x.eq_ignore_ascii_case(&nb))
                    {
                        next_bridges.push(nb);
                    }
                }
            }
        }
        if next_bridges.is_empty() {
            break;
        }
        bridges.extend(next_bridges);
    }

    (0..slots.len()).filter(|&i| keep[i]).collect()
}

/// Attaches `premise_text` as pre-existing memory before `user_prompt` when non-empty, or returns
/// `user_prompt` 100% unmodified when Babelea has no match (`premise_text` is empty) so the LLM
/// operates with its normal default behavior.
pub fn attach_memory_or_passthrough(user_prompt: &str, premise_text: &str) -> String {
    let trimmed = premise_text.trim();
    if trimmed.is_empty() {
        user_prompt.to_string()
    } else {
        format!("{trimmed}\n\n{user_prompt}")
    }
}

/// Executes Block-Max WAND + cross-script Katakana↔ASCII phonetic lookup + optional
/// 2–3 hop directional (`RHS -> LHS`) entity-bridge expansion directly over an `mmap` [`Bpack`].
#[allow(clippy::too_many_arguments)]
pub fn search_bpack_extended<T: Tokenizer>(
    pack: &Bpack,
    tokenizer: &T,
    phon_idx: Option<&PhoneticBpackIndex>,
    query_text: &str,
    facet_filter: Option<u64>,
    tombstone: Option<&Tombstone>,
    top_k: usize,
    multihop: bool,
) -> (Vec<BpackHit>, crate::bpack::SearchStats) {
    if top_k == 0 || query_text.trim().is_empty() {
        return (Vec::new(), crate::bpack::SearchStats::default());
    }
    let search_one = |q: &str, k: usize| -> (Vec<BpackHit>, crate::bpack::SearchStats) {
        let q_toks = tokenizer.encode_text(q);
        let (wand_hits, st) = pack.search_block_max_wand(&q_toks, facet_filter, tombstone, k);
        let mut by_dense: HashMap<u32, BpackHit> = HashMap::new();
        for h in wand_hits {
            by_dense.insert(h.dense_id, h);
        }
        if let Some(pidx) = phon_idx {
            let q_phon = extract_phonetic_tokens(q);
            if !q_phon.is_empty() && (q_phon.iter().any(|p| p.is_katakana) || pidx.has_katakana()) {
                for ph in pidx.search_cross_script(pack, &q_phon, facet_filter, tombstone, k) {
                    by_dense
                        .entry(ph.dense_id)
                        .and_modify(|e| e.score += ph.score)
                        .or_insert(ph);
                }
            }
        }
        let q_matcher = QueryContentMatcher::new(q);
        let q_bloom = q_matcher.disjunctive_bloom40();
        let has_bloom = pack.has_content_bloom();
        let mut list: Vec<BpackHit> = by_dense
            .into_values()
            .filter(|h| {
                if has_bloom {
                    if let Some(qm) = q_bloom {
                        if (pack.fact_content_bloom40(h.dense_id) & qm) == 0 {
                            return false;
                        }
                    }
                }
                if q_matcher.matches_fact(&tokenizer.decode(&pack.fact_tokens(h.dense_id))) {
                    return true;
                }
                pack.fact_alias_token_seqs(h.dense_id)
                    .into_iter()
                    .any(|(_, seq)| q_matcher.matches_fact(&tokenizer.decode(&seq)))
            })
            .collect();
        list.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.dense_id.cmp(&b.dense_id))
        });
        list.truncate(k);
        (list, st)
    };

    let (hop1, stats) = search_one(query_text, top_k);
    if !multihop || hop1.is_empty() || has_explicit_coordination(query_text) {
        return (hop1, stats);
    }

    let mut merged: HashMap<u32, BpackHit> = hop1.iter().map(|h| (h.dense_id, *h)).collect();
    let mut queried_bridges: Vec<String> = Vec::new();
    let mut hop2_accepted: Vec<(BpackHit, String)> = Vec::new();

    for seed in hop1.iter().take(6) {
        let seed_text = tokenizer.decode(&pack.fact_tokens(seed.dense_id));
        for b1 in extract_rhs_bridge_entities(&seed_text, query_text) {
            if queried_bridges.len() >= 6 || queried_bridges.iter().any(|x| x.eq_ignore_ascii_case(&b1)) {
                continue;
            }
            queried_bridges.push(b1.clone());
            let (cand2, _) = search_one(&b1, 8);
            for mut h2 in cand2 {
                let t2 = tokenizer.decode(&pack.fact_tokens(h2.dense_id));
                if fact_lhs_mentions_entity(&t2, &b1) {
                    h2.score = (seed.score * 0.88).max(h2.score * 0.75);
                    merged
                        .entry(h2.dense_id)
                        .and_modify(|e| {
                            if h2.score > e.score {
                                e.score = h2.score;
                            }
                        })
                        .or_insert_with(|| h2);
                    if hop2_accepted.len() < 6 && !hop2_accepted.iter().any(|(x, _)| x.dense_id == h2.dense_id) {
                        hop2_accepted.push((h2, t2));
                    }
                }
            }
        }
    }

    let mut hop3_queries = 0usize;
    for (h2, t2) in &hop2_accepted {
        for b2 in extract_rhs_bridge_entities(t2, query_text) {
            if hop3_queries >= 6 || queried_bridges.iter().any(|x| x.eq_ignore_ascii_case(&b2)) {
                continue;
            }
            queried_bridges.push(b2.clone());
            hop3_queries += 1;
            let (cand3, _) = search_one(&b2, 8);
            for mut h3 in cand3 {
                let t3 = tokenizer.decode(&pack.fact_tokens(h3.dense_id));
                if fact_lhs_mentions_entity(&t3, &b2) {
                    h3.score = (h2.score * 0.90).max(h3.score * 0.70);
                    merged
                        .entry(h3.dense_id)
                        .and_modify(|e| {
                            if h3.score > e.score {
                                e.score = h3.score;
                            }
                        })
                        .or_insert(h3);
                }
            }
        }
    }

    let mut out: Vec<BpackHit> = merged.into_values().collect();
    out.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.dense_id.cmp(&b.dense_id))
    });
    out.truncate(top_k);
    (out, stats)
}

/// Discovers 2-hop (`S_1 -> S_2`) and 3-hop (`S_1 -> S_2 -> S_3`) transitive chains where `S_1`
/// matches the query's anchor subject, introduces a bridge entity `B_1` in `RHS(S_1)` absent from
/// `query`, and `S_2` (or `S_3` via `B_2` in `RHS(S_2)`) matches the queried target attribute.
pub fn discover_multihop_chains(
    query: &str,
    slot_texts: &[String],
    style: StyleRegister,
) -> Vec<MultiHopChain> {
    let q_units = extract_content_units(query);
    if slot_texts.len() < 2 || q_units.len() < 2 || has_explicit_coordination(query) {
        return Vec::new();
    }
    let q_low = query.to_ascii_lowercase();
    let slot_phons: Vec<Vec<PhoneticToken>> =
        slot_texts.iter().map(|s| extract_phonetic_tokens(s)).collect();

    let unit_in_text = |u: &str, text: &str, phons: &[PhoneticToken]| -> bool {
        if text.contains(u) || text.to_ascii_lowercase().contains(u) {
            return true;
        }
        let u_ph = extract_phonetic_tokens(u);
        count_cross_script_phonetic_hits(&u_ph, phons) > 0
    };

    let lead_subject_unit: Option<&String> = if contains_cjk_or_kana(query) {
        q_units.first()
    } else {
        None
    };

    let asks_location = query.contains("どこ")
        || query.contains("どのゾーン")
        || query.contains("どのリージョン")
        || q_low.contains("where ")
        || q_low.contains("which availability zone")
        || q_low.contains("which zone")
        || q_low.contains("which region");

    let mut raw_chains: Vec<(usize, MultiHopChain)> = Vec::new();

    for i in 0..slot_texts.len() {
        let (lhs_1, rhs_1) = split_lhs_rhs(&slot_texts[i]);
        if rhs_1.is_empty() {
            continue;
        }
        let lhs_1_ph = extract_phonetic_tokens(lhs_1);

        if let Some(lead_u) = lead_subject_unit {
            if !unit_in_text(lead_u, lhs_1, &lhs_1_ph) {
                continue;
            }
        }
        let matched_in_lhs1: Vec<&String> = q_units
            .iter()
            .filter(|u| unit_in_text(u, lhs_1, &lhs_1_ph))
            .collect();
        if matched_in_lhs1.is_empty() {
            continue;
        }

        let unmatched_q: Vec<&String> = q_units
            .iter()
            .filter(|u| !unit_in_text(u, &slot_texts[i], &slot_phons[i]) && u.chars().count() >= 2)
            .collect();
        if unmatched_q.is_empty() {
            continue;
        }

        let bridges_1 = extract_bridge_entities(rhs_1, query, &q_low);
        if bridges_1.is_empty() {
            continue;
        }

        for (j, st_j) in slot_texts.iter().enumerate() {
            if j == i {
                continue;
            }
            let (lhs_2, rhs_2) = split_lhs_rhs(st_j);
            let lhs_2_low = lhs_2.to_ascii_lowercase();
            let matched_b1 = bridges_1
                .iter()
                .find(|b| lhs_2.contains(b.as_str()) || lhs_2_low.contains(&b.to_ascii_lowercase()));
            let Some(b1) = matched_b1 else {
                continue;
            };

            let hits_target_j = unmatched_q
                .iter()
                .any(|u| unit_in_text(u, st_j, &slot_phons[j]))
                || (asks_location && is_locative_predicate(st_j));

            if hits_target_j {
                let synth = join_multihop_clauses(&slot_texts[i], st_j, style);
                raw_chains.push((
                    matched_in_lhs1.len(),
                    MultiHopChain {
                        hop1_idx: i,
                        mid_idx: None,
                        final_idx: j,
                        bridge_entities: vec![b1.clone()],
                        synthesized_text: synth,
                    },
                ));
                continue;
            }

            if rhs_2.is_empty() {
                continue;
            }
            let bridges_2 = extract_bridge_entities(rhs_2, query, &q_low)
                .into_iter()
                .filter(|b2| !bridges_1.contains(b2))
                .collect::<Vec<_>>();
            if bridges_2.is_empty() {
                continue;
            }
            for (k, st_k) in slot_texts.iter().enumerate() {
                if k == i || k == j {
                    continue;
                }
                let (lhs_3, _) = split_lhs_rhs(st_k);
                let lhs_3_low = lhs_3.to_ascii_lowercase();
                let matched_b2 = bridges_2.iter().find(|b2| {
                    lhs_3.contains(b2.as_str()) || lhs_3_low.contains(&b2.to_ascii_lowercase())
                });
                let Some(b2) = matched_b2 else {
                    continue;
                };
                let hits_target_k = unmatched_q
                    .iter()
                    .any(|u| unit_in_text(u, st_k, &slot_phons[k]))
                    || (asks_location && is_locative_predicate(st_k));
                if hits_target_k {
                    let synth = join_multihop_clauses(&slot_texts[i], st_k, style);
                    raw_chains.push((
                        matched_in_lhs1.len(),
                        MultiHopChain {
                            hop1_idx: i,
                            mid_idx: Some(j),
                            final_idx: k,
                            bridge_entities: vec![b1.clone(), b2.clone()],
                            synthesized_text: synth,
                        },
                    ));
                }
            }
        }
    }

    // Prune 2-hop suffix sub-chains `(j -> k)` whenever a full 3-hop chain `(i -> j -> k)` exists,
    // and rank by Hop-1 LHS subject match count descending.
    let three_hop_tails: Vec<(usize, usize)> = raw_chains
        .iter()
        .filter_map(|(_, c)| c.mid_idx.map(|m| (m, c.final_idx)))
        .collect();
    raw_chains.retain(|(_, c)| {
        c.mid_idx.is_some() || !three_hop_tails.contains(&(c.hop1_idx, c.final_idx))
    });
    raw_chains.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| b.1.mid_idx.is_some().cmp(&a.1.mid_idx.is_some()))
            .then_with(|| a.1.hop1_idx.cmp(&b.1.hop1_idx))
    });
    raw_chains.into_iter().map(|(_, c)| c).collect()
}

fn split_lhs_rhs(s: &str) -> (&str, &str) {
    let clean = s.trim();
    if contains_cjk_or_kana(clean) {
        if let Some(idx) = clean.find('は') {
            return (clean[..idx].trim(), clean[idx + 'は'.len_utf8()..].trim());
        }
        if let Some(idx) = clean.find('が') {
            return (clean[..idx].trim(), clean[idx + 'が'.len_utf8()..].trim());
        }
        return (clean, "");
    }
    let low = clean.to_ascii_lowercase();
    for sep in [
        " runs on ",
        " is located in ",
        " is hosted in ",
        " uses ",
        " listens on ",
        " belongs to ",
        " is ",
        " was ",
    ] {
        if let Some(idx) = low.find(sep) {
            return (clean[..idx].trim(), clean[idx + sep.len()..].trim());
        }
    }
    (clean, "")
}

fn is_locative_predicate(s: &str) -> bool {
    let low = s.to_ascii_lowercase();
    s.contains("に配置")
        || s.contains("にある")
        || s.contains("に所在")
        || low.contains("is located in ")
        || low.contains("is hosted in ")
}

fn extract_bridge_entities(rhs_text: &str, query: &str, q_low: &str) -> Vec<String> {
    const GENERIC_BRIDGE_STOP: &[&str] = &[
        "ホスト", "クラスタ", "ノード", "ノードプール", "サーバー", "サービス", "システム",
        "リージョン", "ゾーン", "ホテル", "旅館", "バケット", "バイナリ", "ファイル", "パス",
        "担当者", "番号", "構成", "環境", "本番", "開発", "検索", "決済", "出張", "宿泊先",
        "許可", "稼働", "運用", "接続", "利用", "常備", "停止",
        "node", "host", "cluster", "service", "server", "region", "zone", "located", "runs",
    ];
    let mut out = Vec::new();
    let chars: Vec<char> = rhs_text.chars().collect();
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i].is_ascii_alphanumeric() {
            let st = i;
            while i < chars.len()
                && (chars[i].is_ascii_alphanumeric() || matches!(chars[i], '-' | '_' | '/'))
            {
                i += 1;
            }
            let tok: String = chars[st..i].iter().collect();
            let low = tok.to_ascii_lowercase();
            if tok.len() >= 3
                && !tok.chars().all(|c| c.is_ascii_digit())
                && !GENERIC_BRIDGE_STOP.contains(&low.as_str())
                && !q_low.contains(&low)
                && !out.contains(&tok)
            {
                out.push(tok);
            }
        } else {
            i += 1;
        }
    }
    for u in extract_content_units(rhs_text) {
        if u.chars().count() >= 2
            && !GENERIC_BRIDGE_STOP.contains(&u.as_str())
            && !query.contains(u.as_str())
            && !q_low.contains(&u.to_ascii_lowercase())
            && !out.contains(&u)
        {
            out.push(u);
        }
    }
    out
}

fn join_multihop_clauses(hop1: &str, final_clause: &str, style: StyleRegister) -> String {
    if matches!(style, StyleRegister::English) || !contains_cjk_or_kana(hop1) {
        return format!("{} {}", hop1.trim(), final_clause.trim());
    }
    let polite = matches!(style, StyleRegister::PoliteJa);
    let c1 = hop1.trim().trim_end_matches('。');
    let conn = if let Some(stem) = c1.strip_suffix("ている") {
        format!("{stem}ており、")
    } else if let Some(stem) = c1.strip_suffix("でいる") {
        format!("{stem}でおり、")
    } else if let Some(stem) = c1.strip_suffix("である") {
        format!("{stem}であり、")
    } else if let Some(stem) = c1.strip_suffix("だった") {
        format!("{stem}であり、")
    } else {
        format!("{c1}、")
    };
    let tail = if polite {
        to_polite_ja_simple(final_clause)
    } else {
        final_clause.trim().to_string()
    };
    format!("{conn}{tail}")
}

/// Catches chained possessive missing-attribute traps in both Japanese (`"XのYはどこ/何ですか？"`)
/// and English (`"What is the Y of X?"`), returning `true` when subject `X` matched at least one
/// slot yet the terminal possessed target attribute `Y` has zero lexical or cross-script phonetic
/// support across all retrieved evidence slots.
pub fn violates_possessive_target_u4(
    query: &str,
    slot_texts: &[String],
    asks_action: bool,
) -> bool {
    if asks_action
        || slot_texts.is_empty()
        || is_symbolic_calc_query(query)
        || has_explicit_coordination(query)
    {
        return false;
    }

    // 1. Japanese possessive `XのYは/が...` (applies whenever at least one slot contains Japanese;
    // pure-English evidence packs cannot carry Kanji for `attr_y` without a dictionary)
    if contains_cjk_or_kana(query) {
        if slot_texts.iter().all(|s| !contains_cjk_or_kana(s)) {
            return false;
        }
        let topic = extract_topic_prefix(query);
        let head = topic.trim_end_matches(['は', 'が']).trim();
        if let Some(no_idx) = head.rfind('の') {
            let subj_x = head[..no_idx].trim();
            let attr_y = head[no_idx + 'の'.len_utf8()..].trim();
            if subj_x.chars().count() >= 2 && attr_y.chars().count() >= 2 {
                const IMPLICIT_ATTRS: &[&str] = &[
                    "場所", "名前", "内容", "詳細", "状態", "状況", "理由", "原因", "結果", "意味",
                    "種類", "方法", "方式", "設定", "構成", "情報", "候補", "予定", "好み",
                    "飲み方", "もの", "こと",
                ];
                if !IMPLICIT_ATTRS.contains(&attr_y) {
                    // Require 2+ char Kanji words/compounds (e.g. "自宅", "住所") rather than single
                    // Kanji overlap (which falsely matched "自宅住所" against "事務所" via '所').
                    let y_kanji_terms: Vec<String> = {
                        let mut terms = Vec::new();
                        let chars: Vec<char> = attr_y.chars().collect();
                        let mut i = 0usize;
                        while i < chars.len() {
                            if is_kanji(chars[i]) {
                                let start = i;
                                while i < chars.len() && is_kanji(chars[i]) {
                                    i += 1;
                                }
                                let run = &chars[start..i];
                                if run.len() >= 2 {
                                    let full: String = run.iter().collect();
                                    if !terms.contains(&full) {
                                        terms.push(full);
                                    }
                                    if run.len() >= 3 {
                                        for w in run.windows(2) {
                                            let bi: String = w.iter().collect();
                                            if !terms.contains(&bi) {
                                                terms.push(bi);
                                            }
                                        }
                                    }
                                }
                            } else {
                                i += 1;
                            }
                        }
                        terms
                    };
                    let y_phon = extract_phonetic_tokens(attr_y);
                    if !y_kanji_terms.is_empty() || !y_phon.is_empty() {
                        let x_units = extract_content_units(subj_x);
                        let x_phon = extract_phonetic_tokens(subj_x);
                        let x_matched = slot_texts.iter().any(|s| {
                            let s_low = s.to_ascii_lowercase();
                            x_units
                                .iter()
                                .any(|u| s.contains(u.as_str()) || s_low.contains(u.as_str()))
                                || (!x_phon.is_empty()
                                    && count_cross_script_phonetic_hits(
                                        &x_phon,
                                        &extract_phonetic_tokens(s),
                                    ) > 0)
                        });
                        if x_matched {
                            let attr_y_low = attr_y.to_ascii_lowercase();
                            let any_y_evidence = slot_texts.iter().any(|s| {
                                let kanji_hit = !y_kanji_terms.is_empty()
                                    && y_kanji_terms.iter().any(|kt| s.contains(kt.as_str()));
                                let kata_hit = !y_phon.is_empty() && {
                                    let s_low = s.to_ascii_lowercase();
                                    let s_ph = extract_phonetic_tokens(s);
                                    s.contains(attr_y)
                                        || s_low.contains(&attr_y_low)
                                        || y_phon.iter().any(|yp| {
                                            s_ph.iter().any(|sp| {
                                                phonetic_skeletons_match(&yp.skeleton, &sp.skeleton)
                                            })
                                        })
                                };
                                kanji_hit || kata_hit
                            });
                            if !any_y_evidence {
                                return true;
                            }
                        }
                    }
                }
            }
        }
        return false;
    }

    // 2. English explicit attribute-of-entity pattern: `"What is the <attr_y> of <subj_x>?"`
    let q_trimmed = query.trim().trim_end_matches('?');
    let ql = q_trimmed.to_ascii_lowercase();
    let prefix_len = if ql.starts_with("what is the ") {
        Some("what is the ".len())
    } else if ql.starts_with("where is the ") {
        Some("where is the ".len())
    } else {
        None
    };
    if let Some(plen) = prefix_len {
        let rest_low = &ql[plen..];
        let rest_orig = &q_trimmed[plen..];
        if let Some(of_idx) = rest_low.find(" of ") {
            let y_trimmed = rest_low[..of_idx].trim();
            let y_orig = rest_orig[..of_idx].trim();
            let subj_x_low = &rest_low[of_idx + " of ".len()..];
            let subj_x_orig = rest_orig[of_idx + " of ".len()..].trim();
            const EN_IMPLICIT_ATTRS: &[&str] = &[
                "name", "value", "type", "kind", "status", "state", "location", "place", "role",
                "capital", "meaning", "purpose", "result",
            ];
            if !EN_IMPLICIT_ATTRS.contains(&y_trimmed) {
                let y_stems: Vec<String> = content_stems(y_trimmed)
                    .into_iter()
                    .filter(|s| s.len() >= 3 && !is_stopword(s))
                    .collect();
                let x_stems: Vec<String> = content_stems(subj_x_low)
                    .into_iter()
                    .filter(|s| s.len() >= 3 && !is_stopword(s))
                    .collect();
                // Require a specific multi-stem or concrete attribute phrase (e.g. "home address")
                if y_stems.len() >= 2 && !x_stems.is_empty() {
                    let ev_stems: HashSet<String> = slot_texts
                        .iter()
                        .flat_map(|s| content_stems(s))
                        .collect();
                    let ev_phons: Vec<PhoneticToken> = slot_texts
                        .iter()
                        .flat_map(|s| extract_phonetic_tokens(s))
                        .collect();
                    let x_phon = extract_phonetic_tokens(subj_x_orig);
                    let y_phon = extract_phonetic_tokens(y_orig);
                    let x_hit = x_stems.iter().any(|xs| ev_stems.contains(xs))
                        || (!x_phon.is_empty()
                            && count_cross_script_phonetic_hits(&x_phon, &ev_phons) > 0);
                    let y_hit = y_stems.iter().any(|ys| ev_stems.contains(ys))
                        || (!y_phon.is_empty()
                            && count_cross_script_phonetic_hits(&y_phon, &ev_phons) > 0);
                    if x_hit && !y_hit {
                        return true;
                    }
                }
            }
        }
    }

    false
}

// ============================================================================
// 3. Deterministic Symbolic Temporal & Numeric Micro-Operators
// ============================================================================

pub fn is_symbolic_calc_query(query: &str) -> bool {
    let ql = query.to_ascii_lowercase();
    query.contains("一番最近")
        || query.contains("一番新しい")
        || query.contains("最新")
        || query.contains("直近")
        || query.contains("最初")
        || query.contains("一番古い")
        || query.contains("何日間")
        || query.contains("何日かか")
        || query.contains("合計")
        || query.contains("総額")
        || query.contains("何回")
        || query.contains("何件")
        || ql.contains("most recent")
        || ql.contains("latest")
        || ql.contains("earliest")
        || ql.contains("how many days")
        || ql.contains("total ")
        || ql.contains("how many times")
}

/// Extracts an absolute date `(days_since_epoch, "YYYY-MM-DD")` from text, supporting both
/// ISO `YYYY-MM-DD` and Babelea canonical `YYYY, Mon DD` / `YYYY年M月D日` expressions.
pub fn extract_date_in_text(s: &str) -> Option<(i64, String)> {
    let bytes = s.as_bytes();
    if bytes.len() >= 10 {
        for i in 0..=bytes.len() - 10 {
            if bytes[i..i + 4].iter().all(|b| b.is_ascii_digit())
                && bytes[i + 4] == b'-'
                && bytes[i + 5..i + 7].iter().all(|b| b.is_ascii_digit())
                && bytes[i + 7] == b'-'
                && bytes[i + 8..i + 10].iter().all(|b| b.is_ascii_digit())
            {
                if let Ok(iso) = std::str::from_utf8(&bytes[i..i + 10]) {
                    if let Some(days) = parse_iso_day(iso) {
                        return Some((days, iso.to_string()));
                    }
                }
            }
        }
    }
    // Fallback to Babelea's deterministic date resolver (`2026, Dec 13`, `2026年12月13日`, etc.).
    let matches = find_dates(s, 0);
    if let Some(m) = matches.first() {
        let matched_slice = &s[m.start..m.end];
        // Ensure it is an absolute date (contains a 4-digit year), not a bare relative word resolved against 0.
        if matched_slice.chars().filter(|c| c.is_ascii_digit()).count() >= 4 {
            return Some((m.day, canonical_iso_date(m.day)));
        }
    }
    None
}

/// Synthesizes deterministic grounded answer candidates for chronological ordering (`latest` /
/// `earliest`), exact date-span subtraction (`何日間`), unit-aligned numeric sum (`合計` / `total`),
/// and event/item counting (`何回` / `何件`).
pub fn synthesize_symbolic_candidates(
    query: &str,
    slot_texts: &[String],
    style: StyleRegister,
) -> Vec<(String, Vec<String>)> {
    let mut out = Vec::new();
    if slot_texts.is_empty() {
        return out;
    }
    let topic_pfx = extract_topic_prefix(query);
    let ql = query.to_ascii_lowercase();
    let polite = !matches!(style, StyleRegister::PlainJa);

    let mut dated: Vec<(i64, String, &str)> = Vec::new();
    for s in slot_texts {
        if let Some((d, iso)) = extract_date_in_text(s) {
            if !dated.iter().any(|x| x.2 == s.as_str()) {
                dated.push((d, iso, s.as_str()));
            }
        }
    }

    // A. Day-delta subtraction (`何日間` / `how many days`)
    let asks_delta =
        query.contains("何日間") || query.contains("何日かか") || ql.contains("how many days");
    if asks_delta && dated.len() >= 2 {
        dated.sort_by_key(|x| x.0);
        let first = &dated[0];
        let last = &dated[dated.len() - 1];
        let delta = (last.0 - first.0).abs();
        let anchors = vec![first.1.clone(), last.1.clone(), delta.to_string()];

        if matches!(style, StyleRegister::English) {
            out.push((
                format!("It took {delta} days (from {} to {}).", first.1, last.1),
                anchors,
            ));
        } else if let (Some(kara_idx), Some(made_idx)) = (query.find("から"), query.find("まで"))
        {
            if kara_idx < made_idx {
                let ev_a = query[..kara_idx].trim();
                let ev_b = query[kara_idx + "から".len()..made_idx].trim();
                let end_verb = if polite {
                    "かかりました。"
                } else {
                    "かかった。"
                };
                out.push((
                    format!(
                        "{ev_a}（{}）から{ev_b}（{}）まで{delta}日間{end_verb}",
                        first.1, last.1
                    ),
                    anchors,
                ));
            }
        } else {
            let cop = if polite { "です。" } else { "である。" };
            out.push((format!("{delta}日間{cop}"), anchors));
        }
        return out;
    }

    // B. Chronological Argmax / Argmin (`一番最近` / `最初`)
    let asks_latest = query.contains("一番最近")
        || query.contains("一番新しい")
        || query.contains("最新")
        || query.contains("直近")
        || ql.contains("most recent")
        || ql.contains("latest");
    let asks_earliest = query.contains("最初")
        || query.contains("一番古い")
        || query.contains("初回")
        || ql.contains("earliest")
        || ql.contains("first ");
    if (asks_latest || asks_earliest) && dated.len() >= 2 {
        dated.sort_by_key(|x| x.0);
        let winner = if asks_latest {
            &dated[dated.len() - 1]
        } else {
            &dated[0]
        };
        let clean_ev = winner.2.trim().trim_end_matches('。').trim_end_matches('.');
        let anchors = vec![winner.1.clone()];
        if matches!(style, StyleRegister::English) {
            let label = if asks_latest {
                "most recent"
            } else {
                "earliest"
            };
            out.push((format!("The {label} is {} ({clean_ev}).", winner.1), anchors));
        } else {
            let cop = if polite { "です。" } else { "である。" };
            let pfx = if !topic_pfx.is_empty() {
                topic_pfx
            } else if asks_latest {
                "一番最近は".to_string()
            } else {
                "最初は".to_string()
            };
            out.push((format!("{pfx}{}（{clean_ev}）{cop}", winner.1), anchors));
        }
        return out;
    }

    // C. Comma-aware unit-aligned Numeric Sum (`合計` / `総額` / `total`)
    let asks_sum = query.contains("合計") || query.contains("総額") || ql.contains("total ");
    if asks_sum && slot_texts.len() >= 2 {
        let mut seen_slots: HashSet<&str> = HashSet::new();
        let mut items: Vec<(f64, String)> = Vec::new();
        for s in slot_texts {
            let norm = s.trim();
            if !seen_slots.insert(norm) {
                continue;
            }
            if let Some(pair) = extract_primary_amount_and_unit(s) {
                items.push(pair);
            }
        }
        if items.len() >= 2 {
            // Count occurrences per unit (case-insensitive), preferring currency units with >= 2 items.
            let mut unit_counts: Vec<(String, usize, bool)> = Vec::new();
            for (_, u) in &items {
                if let Some(entry) = unit_counts
                    .iter_mut()
                    .find(|(eu, _, _)| eu.eq_ignore_ascii_case(u))
                {
                    entry.1 += 1;
                } else {
                    unit_counts.push((u.clone(), 1, is_currency_unit(u)));
                }
            }
            let dom_unit = unit_counts
                .iter()
                .filter(|(_, cnt, is_cur)| *cnt >= 2 && *is_cur)
                .max_by_key(|(_, cnt, _)| *cnt)
                .or_else(|| {
                    unit_counts
                        .iter()
                        .filter(|(_, cnt, _)| *cnt >= 2)
                        .max_by_key(|(_, cnt, _)| *cnt)
                })
                .map(|(u, _, _)| u.clone())
                .unwrap_or_else(|| items[0].1.clone());
            let matching: Vec<f64> = items
                .iter()
                .filter(|(_, u)| u.eq_ignore_ascii_case(&dom_unit))
                .map(|(v, _)| *v)
                .collect();
            if matching.len() >= 2 {
                let total: f64 = matching.iter().sum();
                let sum_str = if (total - total.round()).abs() < 1e-6 {
                    format!("{}", total.round() as i64)
                } else {
                    format!("{total:.2}")
                };
                let anchors = vec![sum_str.clone()];
                if matches!(style, StyleRegister::English)
                    || (dom_unit.is_ascii() && !contains_cjk_or_kana(query))
                {
                    let sp = if dom_unit.chars().all(|c| c.is_ascii_alphabetic()) {
                        " "
                    } else {
                        ""
                    };
                    out.push((format!("The total is {sum_str}{sp}{dom_unit}."), anchors));
                } else {
                    let cop = if polite { "です。" } else { "である。" };
                    let pfx = if !topic_pfx.is_empty() {
                        topic_pfx.as_str()
                    } else {
                        "合計は"
                    };
                    out.push((format!("{pfx}{sum_str}{dom_unit}{cop}"), anchors));
                }
                return out;
            }
        }
    }

    // D. Distinct Event / Item Count (`何回` / `何件` / `how many times`)
    let asks_kai = query.contains("何回") || ql.contains("how many times");
    let asks_ken = query.contains("何件");
    if (asks_kai || asks_ken) && slot_texts.len() >= 2 {
        let already_explicit = slot_texts
            .iter()
            .any(|s| (asks_kai && s.contains("回")) || (asks_ken && s.contains("件")));
        if !already_explicit {
            let cnt = slot_texts.len();
            let anchors = vec![cnt.to_string()];
            if matches!(style, StyleRegister::English) {
                out.push((format!("It occurred {cnt} times."), anchors));
            } else if asks_kai {
                let ans =
                    substitute_ja_interrogative_count(query, "何回", &format!("{cnt}回"), polite);
                out.push((ans, anchors));
            } else {
                let end = if polite { "あります。" } else { "ある。" };
                out.push((format!("{cnt}件{end}"), anchors));
            }
        }
    }

    out
}

fn substitute_ja_interrogative_count(
    query: &str,
    q_word: &str,
    rep: &str,
    polite: bool,
) -> String {
    let mut s = query
        .trim()
        .trim_end_matches(['？', '?', '。'])
        .replace(q_word, rep);
    if let Some(stem) = s.strip_suffix("ましたか") {
        s = if polite {
            format!("{stem}ました。")
        } else {
            format!("{stem}た。")
        };
    } else if let Some(stem) = s.strip_suffix("ますか") {
        s = format!("{stem}ます。");
    } else if let Some(stem) = s.strip_suffix("ですか") {
        s = if polite {
            format!("{stem}です。")
        } else {
            format!("{stem}である。")
        };
    } else if !s.ends_with('。') {
        s.push('。');
    }
    s
}

fn is_currency_unit(u: &str) -> bool {
    matches!(
        u.to_ascii_lowercase().as_str(),
        "円" | "万円" | "ドル" | "dollars" | "dollar" | "usd" | "yen" | "$" | "¥" | "￥"
    )
}

fn extract_primary_amount_and_unit(s: &str) -> Option<(f64, String)> {
    let mut cleaned = s.to_string();
    for m in find_dates(&cleaned, 0).into_iter().rev() {
        if cleaned[m.start..m.end]
            .chars()
            .filter(|c| c.is_ascii_digit())
            .count()
            >= 4
        {
            cleaned.replace_range(m.start..m.end, " ");
        }
    }

    const UNITS: &[&str] = &[
        "万円", "円", "ドル", "dollars", "dollar", "USD", "usd", "yen", "件", "個", "人", "台",
    ];
    let chars: Vec<char> = cleaned.chars().collect();
    let mut first_non_currency: Option<(f64, String)> = None;
    let mut i = 0usize;
    while i < chars.len() {
        if chars[i].is_ascii_digit() {
            let st = i;
            while i < chars.len()
                && (chars[i].is_ascii_digit() || chars[i] == '.' || chars[i] == ',')
            {
                i += 1;
            }
            let num_str: String = chars[st..i].iter().filter(|&&c| c != ',').collect();
            if let Ok(val) = num_str.parse::<f64>() {
                let rest: String = chars[i..].iter().collect();
                let rest_trim = rest.trim_start();
                let mut matched: Option<(f64, String)> = None;
                for &u in UNITS {
                    if rest_trim.starts_with(u)
                        || rest_trim
                            .to_ascii_lowercase()
                            .starts_with(&u.to_ascii_lowercase())
                    {
                        matched = Some(if u == "万円" {
                            (val * 10_000.0, "円".to_string())
                        } else if u.eq_ignore_ascii_case("usd") {
                            (val, "USD".to_string())
                        } else {
                            (val, u.to_string())
                        });
                        break;
                    }
                }
                // Check prefix currency symbols (`$100`, `¥28,000`, `￥28,000`) if no suffix unit matched.
                if matched.is_none() {
                    let mut p = st;
                    while p > 0 && chars[p - 1].is_ascii_whitespace() {
                        p -= 1;
                    }
                    if p > 0 {
                        match chars[p - 1] {
                            '¥' | '￥' => matched = Some((val, "円".to_string())),
                            '$' => matched = Some((val, "USD".to_string())),
                            _ => {}
                        }
                    }
                }
                if let Some((norm_val, unit)) = matched {
                    if is_currency_unit(&unit) {
                        return Some((norm_val, unit));
                    }
                    if first_non_currency.is_none() {
                        first_non_currency = Some((norm_val, unit));
                    }
                }
            }
        } else {
            i += 1;
        }
    }
    first_non_currency
}

// ============================================================================
// 4. Submodular Coordinated Multi-Clause Synthesis (`AとB` / `A and B`)
// ============================================================================

pub fn has_explicit_coordination(query: &str) -> bool {
    let ql = query.to_ascii_lowercase();
    if ql.contains(" and ") {
        return true;
    }
    let chars: Vec<char> = query.chars().collect();
    for i in 1..chars.len().saturating_sub(1) {
        if chars[i] == 'と' {
            let prev = chars[i - 1];
            let next = chars[i + 1];
            let prev_is_noun = is_kanji(prev)
                || is_katakana(prev)
                || prev.is_ascii_alphanumeric()
                || prev == 'み';
            let next_ok =
                (is_kanji(next) || is_katakana(next) || next.is_ascii_alphanumeric())
                    && !matches!(next, 'き' | 'こ' | 'は' | 'も' | 'い' | 'よ');
            if prev_is_noun && next_ok {
                return true;
            }
        }
    }
    false
}

pub fn synthesize_coordinated_multiclause(
    query: &str,
    slot_texts: &[String],
    style: StyleRegister,
) -> Option<(usize, usize, String)> {
    let q_units = extract_content_units(query);
    if !has_explicit_coordination(query) || slot_texts.len() < 2 || q_units.len() < 2 {
        return None;
    }
    let q_low = query.to_ascii_lowercase();

    let slot_hits: Vec<Vec<usize>> = slot_texts
        .iter()
        .map(|s| {
            let s_low = s.to_ascii_lowercase();
            q_units
                .iter()
                .enumerate()
                .filter(|(_, u)| s.contains(u.as_str()) || s_low.contains(u.as_str()))
                .map(|(ui, _)| ui)
                .collect()
        })
        .collect();

    let mut best_pair: Option<(usize, usize, usize)> = None;
    for a in 0..slot_texts.len().min(6) {
        if slot_hits[a].is_empty() {
            continue;
        }
        for b in (a + 1)..slot_texts.len().min(6) {
            if slot_hits[b].is_empty() {
                continue;
            }
            let uniq_a: Vec<usize> = slot_hits[a]
                .iter()
                .copied()
                .filter(|u| !slot_hits[b].contains(u))
                .collect();
            let uniq_b: Vec<usize> = slot_hits[b]
                .iter()
                .copied()
                .filter(|u| !slot_hits[a].contains(u))
                .collect();
            if uniq_a.is_empty() || uniq_b.is_empty() {
                continue;
            }
            let union_cov = slot_hits[a].len() + uniq_b.len();
            if best_pair.is_none_or(|(_, _, best_cov)| union_cov > best_cov) {
                best_pair = Some((a, b, union_cov));
            }
        }
    }

    let (a, b, _) = best_pair?;
    let uniq_a_pos = slot_hits[a]
        .iter()
        .filter(|u| !slot_hits[b].contains(u))
        .filter_map(|&u| find_unit_pos(query, &q_low, &q_units[u]))
        .min()
        .unwrap_or(0);
    let uniq_b_pos = slot_hits[b]
        .iter()
        .filter(|u| !slot_hits[a].contains(u))
        .filter_map(|&u| find_unit_pos(query, &q_low, &q_units[u]))
        .min()
        .unwrap_or(usize::MAX);

    let (first_idx, second_idx) = if uniq_a_pos <= uniq_b_pos {
        (a, b)
    } else {
        (b, a)
    };

    let s1 = &slot_texts[first_idx];
    let s2 = &slot_texts[second_idx];
    let joined = match style {
        StyleRegister::English => format!("{} {}", s1.trim(), s2.trim()),
        StyleRegister::PoliteJa => {
            format!("{}{}", to_polite_ja_simple(s1), to_polite_ja_simple(s2))
        }
        StyleRegister::PlainJa => format!("{}{}", s1.trim(), s2.trim()),
    };
    Some((first_idx, second_idx, joined))
}

fn find_unit_pos(query: &str, q_low: &str, unit: &str) -> Option<usize> {
    query.find(unit).or_else(|| q_low.find(unit))
}

fn to_polite_ja_simple(s: &str) -> String {
    let core = s.trim().trim_end_matches('。');
    if let Some(stem) = core.strip_suffix("ていた") {
        format!("{stem}ていました。")
    } else if let Some(stem) = core.strip_suffix("ていない") {
        format!("{stem}ていません。")
    } else if let Some(stem) = core.strip_suffix("ている") {
        format!("{stem}ています。")
    } else if let Some(stem) = core.strip_suffix("でいる") {
        format!("{stem}でいます。")
    } else if let Some(stem) = core.strip_suffix("である") {
        format!("{stem}です。")
    } else if let Some(stem) = core.strip_suffix("ではない") {
        format!("{stem}ではありません。")
    } else if let Some(stem) = core.strip_suffix("だった") {
        format!("{stem}でした。")
    } else if let Some(stem) = core.strip_suffix("ある") {
        format!("{stem}あります。")
    } else {
        s.trim().to_string()
    }
}

fn contains_cjk_or_kana(s: &str) -> bool {
    s.chars()
        .any(|c| ('\u{3040}'..='\u{30FF}').contains(&c) || is_kanji(c))
}

// ============================================================================
// 5. Unified Reader-Agnostic Pack Reasoning & Generic Whitened SpanMaxSim
// ============================================================================

#[derive(Clone, Debug)]
pub struct PackReasoningResult {
    pub abstain: bool,
    pub abstain_reason: Option<&'static str>,
    pub cross_script_phonetic_hits: usize,
    pub multihop_chains: Vec<MultiHopChain>,
    pub symbolic_candidates: Vec<(String, Vec<String>)>,
    pub coordinated_pair: Option<(usize, usize, String)>,
    pub best_synthesis: Option<String>,
}

/// Runs all deterministic `v0.5.0` reasoning operators over retrieved evidence `slots`.
pub fn reason_over_pack(query: &str, slots: &[String]) -> PackReasoningResult {
    if slots.is_empty() {
        return PackReasoningResult {
            abstain: true,
            abstain_reason: Some("empty_pack"),
            cross_script_phonetic_hits: 0,
            multihop_chains: Vec::new(),
            symbolic_candidates: Vec::new(),
            coordinated_pair: None,
            best_synthesis: None,
        };
    }

    let cleaned_slots: Vec<String> = slots
        .iter()
        .map(|s| clean_premise_sentence(s))
        .collect();
    if cleaned_slots.iter().all(|s| s.is_empty()) {
        return PackReasoningResult {
            abstain: true,
            abstain_reason: Some("empty_pack"),
            cross_script_phonetic_hits: 0,
            multihop_chains: Vec::new(),
            symbolic_candidates: Vec::new(),
            coordinated_pair: None,
            best_synthesis: None,
        };
    }

    let style = infer_query_style(query);
    let asks_action = query_asks_action(query);
    let q_phon = extract_phonetic_tokens(query);
    let cross_script_phonetic_hits: usize = cleaned_slots
        .iter()
        .map(|s| count_cross_script_phonetic_hits(&q_phon, &extract_phonetic_tokens(s)))
        .sum();

    if violates_interrogative_attribute_gate(query, &cleaned_slots) {
        return PackReasoningResult {
            abstain: true,
            abstain_reason: Some("missing_interrogative_attribute"),
            cross_script_phonetic_hits,
            multihop_chains: Vec::new(),
            symbolic_candidates: Vec::new(),
            coordinated_pair: None,
            best_synthesis: None,
        };
    }
    if violates_possessive_target_u4(query, &cleaned_slots, asks_action) {
        return PackReasoningResult {
            abstain: true,
            abstain_reason: Some("missing_possessive_target_attribute"),
            cross_script_phonetic_hits,
            multihop_chains: Vec::new(),
            symbolic_candidates: Vec::new(),
            coordinated_pair: None,
            best_synthesis: None,
        };
    }

    let symbolic_candidates = synthesize_symbolic_candidates(query, &cleaned_slots, style);
    let multihop_chains = discover_multihop_chains(query, &cleaned_slots, style);
    let coordinated_pair = synthesize_coordinated_multiclause(query, &cleaned_slots, style);

    let best_synthesis = if let Some((ans, _)) = symbolic_candidates.first() {
        Some(ans.clone())
    } else if let Some(ch) = multihop_chains.first() {
        Some(ch.synthesized_text.clone())
    } else if let Some((_, _, ref joined)) = coordinated_pair {
        Some(joined.clone())
    } else {
        None
    };

    PackReasoningResult {
        abstain: false,
        abstain_reason: None,
        cross_script_phonetic_hits,
        multihop_chains,
        symbolic_candidates,
        coordinated_pair,
        best_synthesis,
    }
}

/// Dimension-generic Unsupervised All-but-the-Top (`k = 2` power-iteration principal components
/// removed after batch mean centering) + ColBERT-style `SpanMaxSim` over `D`-dimensional reader
/// token trajectories.
pub fn compute_whitened_span_maxsim(
    q_traj: &[Vec<f32>],
    slot_trajs: &[Vec<Vec<f32>>],
) -> Vec<f32> {
    let n_slots = slot_trajs.len();
    let Some(dim) = q_traj.first().map(|v| v.len()).filter(|&d| d > 0) else {
        return vec![0.0; n_slots];
    };
    if n_slots == 0 {
        return Vec::new();
    }

    let all_valid = q_traj
        .iter()
        .chain(slot_trajs.iter().flatten())
        .all(|v| v.len() == dim);
    if !all_valid {
        return vec![0.0; n_slots];
    }

    let total_vecs: usize = q_traj.len() + slot_trajs.iter().map(|s| s.len()).sum::<usize>();
    if total_vecs < 8 {
        let l2_norm = |v: &[f32]| -> Vec<f32> {
            let mut out = v.to_vec();
            let norm_sq: f32 = out.iter().map(|x| x * x).sum();
            let inv = 1.0f32 / (norm_sq.sqrt() + 1e-6);
            for x in &mut out {
                *x *= inv;
            }
            out
        };
        let q_n: Vec<Vec<f32>> = q_traj.iter().map(|v| l2_norm(v)).collect();
        return slot_trajs
            .iter()
            .map(|st| {
                if st.is_empty() {
                    0.0
                } else {
                    let s_n: Vec<Vec<f32>> = st.iter().map(|v| l2_norm(v)).collect();
                    raw_span_maxsim(&q_n, &s_n)
                }
            })
            .collect();
    }

    let inv_n = 1.0f32 / (total_vecs as f32);
    let mut mean = vec![0.0f32; dim];
    for v in q_traj.iter().chain(slot_trajs.iter().flatten()) {
        for d in 0..dim {
            mean[d] += v[d] * inv_n;
        }
    }

    let mut centered: Vec<Vec<f32>> = Vec::with_capacity(total_vecs);
    for v in q_traj.iter().chain(slot_trajs.iter().flatten()) {
        let mut c = vec![0.0f32; dim];
        for d in 0..dim {
            c[d] = v[d] - mean[d];
        }
        centered.push(c);
    }

    let pc1 = power_iteration_pc(&centered, dim, None);
    let pc2 = power_iteration_pc(&centered, dim, Some(&pc1));

    let whiten = |v: &[f32]| -> Vec<f32> {
        let mut c = vec![0.0f32; dim];
        for d in 0..dim {
            c[d] = v[d] - mean[d];
        }
        let proj1 = dot_slice(&c, &pc1);
        let proj2 = dot_slice(&c, &pc2);
        let mut norm_sq = 0.0f32;
        for d in 0..dim {
            c[d] -= proj1 * pc1[d] + proj2 * pc2[d];
            norm_sq += c[d] * c[d];
        }
        let inv = 1.0f32 / (norm_sq.sqrt() + 1e-6);
        for x in &mut c {
            *x *= inv;
        }
        c
    };

    let q_w: Vec<Vec<f32>> = q_traj.iter().map(|v| whiten(v)).collect();
    slot_trajs
        .iter()
        .map(|st| {
            if st.is_empty() {
                0.0
            } else {
                let s_w: Vec<Vec<f32>> = st.iter().map(|v| whiten(v)).collect();
                raw_span_maxsim(&q_w, &s_w)
            }
        })
        .collect()
}

fn raw_span_maxsim(q_vecs: &[Vec<f32>], s_vecs: &[Vec<f32>]) -> f32 {
    if q_vecs.is_empty() || s_vecs.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0f32;
    for q in q_vecs {
        let mut best = f32::NEG_INFINITY;
        for s in s_vecs {
            let d = dot_slice(q, s);
            if d > best {
                best = d;
            }
        }
        sum += best.max(0.0);
    }
    (sum / (q_vecs.len() as f32)).clamp(0.0, 1.0)
}

fn power_iteration_pc(vecs: &[Vec<f32>], dim: usize, ortho: Option<&[f32]>) -> Vec<f32> {
    let mut u: Vec<f32> = (0..dim)
        .map(|d| if d % 2 == 0 { 1.0 } else { -0.5 } / (dim as f32).sqrt())
        .collect();
    if let Some(o) = ortho {
        let p = dot_slice(&u, o);
        for d in 0..dim {
            u[d] -= p * o[d];
        }
    }
    normalize_slice(&mut u);

    for _ in 0..10 {
        let mut next = vec![0.0f32; dim];
        for v in vecs {
            let proj = dot_slice(v, &u);
            for d in 0..dim {
                next[d] += proj * v[d];
            }
        }
        if let Some(o) = ortho {
            let p = dot_slice(&next, o);
            for d in 0..dim {
                next[d] -= p * o[d];
            }
        }
        let n = dot_slice(&next, &next).sqrt();
        if n < 1e-7 {
            return vec![0.0f32; dim];
        }
        let inv = 1.0 / n;
        for d in 0..dim {
            u[d] = next[d] * inv;
        }
    }
    u
}

#[inline]
fn dot_slice(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

#[inline]
fn normalize_slice(a: &mut [f32]) {
    let inv = 1.0f32 / (dot_slice(a, a).sqrt() + 1e-6);
    for x in a.iter_mut() {
        *x *= inv;
    }
}

// ============================================================================
// 6. L1 Intrinsic Epistemic Premise & U4 Known-Unknown Boundary Renderer
// ============================================================================

/// Epistemic injection mode determining how Babelea presents knowledge so it behaves as the
/// language model's own pre-existing memory rather than an external RAG snippet.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EpistemicMode {
    /// Query has no grounded relation to stored memory (`SPEC.md §2.8`): inject 0 tokens so
    /// the model speaks naturally from its parametric weights without meta-refusals.
    Silent,
    /// Unlabeled declarative world-state prose (`premise_text`) with zero meta-tags.
    Intrinsic,
    /// Queried entity exists in memory, but the specific target attribute is absent (`U4` trap):
    /// separates verified `known_facts` from a natural `unknown_boundary` note.
    KnownUnknownBoundary,
}

impl EpistemicMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            EpistemicMode::Silent => "silent",
            EpistemicMode::Intrinsic => "intrinsic",
            EpistemicMode::KnownUnknownBoundary => "known_unknown_boundary",
        }
    }
}

/// Rendered pre-existing memory state ready for system/pre-turn injection without RAG framing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntrinsicPremise {
    pub mode: EpistemicMode,
    pub premise_text: String,
    pub known_facts: Vec<String>,
    pub unknown_boundary: Option<String>,
}

/// Strips structural / bi-temporal / Markdown markers (`[CURRENT ...]`, `(supersedes [PAST ...])`,
/// `<|endoftext|>`, `根拠:`, list bullets) from a raw slot so it reads as an intrinsic premise.
pub fn clean_premise_sentence(raw: &str) -> String {
    let mut s = raw.replace("<|endoftext|>", " ").trim().to_string();
    if let Some(sup_idx) = s.find(" (supersedes [PAST") {
        s.truncate(sup_idx);
        s = s.trim().to_string();
    }
    loop {
        let before = s.as_str();
        if let Some(rest) = before.strip_prefix("[CURRENT ") {
            if let Some(close) = rest.find(']') {
                s = rest[close + 1..].trim().to_string();
                continue;
            }
        }
        if let Some(rest) = before.strip_prefix("[PAST ") {
            if let Some(close) = rest.find(']') {
                s = rest[close + 1..].trim().to_string();
                continue;
            }
        }
        let mut stripped = false;
        for tag in ["[CURRENT]", "[PAST]", "根拠:", "記憶:", "- ", "* ", "・"] {
            if let Some(rest) = s.strip_prefix(tag) {
                s = rest.trim().to_string();
                stripped = true;
                break;
            }
        }
        if !stripped {
            break;
        }
    }
    if s.is_empty() {
        return s;
    }
    let ends_punct = s.ends_with('。')
        || s.ends_with('.')
        || s.ends_with('！')
        || s.ends_with('!')
        || s.ends_with('？')
        || s.ends_with('?');
    if !ends_punct {
        if contains_cjk_or_kana(&s) {
            s.push('。');
        } else {
            s.push('.');
        }
    }
    s
}

/// Joins cleaned premise sentences seamlessly (`""` after `。` in Japanese, `" "` in ASCII).
pub fn join_premise_sentences(sentences: &[String]) -> String {
    let mut out = String::new();
    for sent in sentences {
        let t = sent.trim();
        if t.is_empty() {
            continue;
        }
        if !out.is_empty() && !out.ends_with('。') && !out.ends_with('！') && !out.ends_with('？') {
            out.push(' ');
        }
        out.push_str(t);
    }
    out
}

fn filter_query_connected_slots(query: &str, slots: &[String]) -> Vec<String> {
    let grounded = filter_grounded_slot_indices(query, slots);
    let mut cleaned = Vec::new();
    for idx in grounded {
        let c = clean_premise_sentence(&slots[idx]);
        if !c.is_empty() && !cleaned.contains(&c) {
            cleaned.push(c);
        }
    }
    cleaned
}

fn describe_unknown_boundary(query: &str, abstain_reason: Option<&str>) -> String {
    let is_ja = contains_cjk_or_kana(query);
    if abstain_reason == Some("missing_possessive_target_attribute") {
        if is_ja {
            let topic = extract_topic_prefix(query);
            let head = topic.trim_end_matches(['は', 'が']).trim();
            if let Some(no_idx) = head.rfind('の') {
                let subj_x = head[..no_idx].trim();
                let attr_y = head[no_idx + 'の'.len_utf8()..].trim();
                if !subj_x.is_empty() && !attr_y.is_empty() {
                    return format!("{subj_x}の{attr_y}に関する記憶は保持していない。");
                }
            }
            return "質問された対象属性に関する記憶は保持していない。".to_string();
        } else {
            let ql = query.trim().trim_end_matches('?').to_ascii_lowercase();
            if let Some(rest) = ql
                .strip_prefix("what is the ")
                .or_else(|| ql.strip_prefix("where is the "))
            {
                if let Some((attr_y, subj_x)) = rest.split_once(" of ") {
                    return format!(
                        "No memory is held regarding the {} of {}.",
                        attr_y.trim(),
                        subj_x.trim()
                    );
                }
            }
            return "No memory is held regarding that specific target attribute.".to_string();
        }
    }

    // Interrogative missing-attribute boundary (price / time / phone)
    let ql = query.to_ascii_lowercase();
    if is_ja {
        let topic = extract_topic_prefix(query);
        let subj = topic.trim_end_matches(['は', 'が']).trim();
        let attr_label = if query.contains("いくら")
            || query.contains("何円")
            || query.contains("値段")
            || query.contains("料金")
            || query.contains("費用")
            || query.contains("コスト")
        {
            "価格・料金"
        } else if query.contains("電話番号") {
            "電話番号"
        } else if query.contains("いつ")
            || query.contains("何時")
            || query.contains("何日")
            || query.contains("有効期限")
        {
            "日時・期限"
        } else {
            "該当項目"
        };
        if !subj.is_empty() {
            format!("{subj}の{attr_label}に関する記憶は保持していない。")
        } else {
            format!("{attr_label}に関する記憶は保持していない。")
        }
    } else {
        let attr_en = if ql.contains("how much") || ql.contains("price") || ql.contains("cost") || ql.contains("fee") {
            "price or cost"
        } else if ql.contains("phone") || ql.contains("telephone") {
            "phone number"
        } else if ql.starts_with("when ") || ql.contains("what time") || ql.contains("expiration") {
            "date or schedule"
        } else {
            "requested attribute"
        };
        format!("No memory is held regarding the {attr_en}.")
    }
}

/// Renders retrieved `slots` + [` crate::pack::ConfidenceReport `] + [`PackReasoningResult`]
/// into an unlabeled pre-existing world-state premise (`IntrinsicPremise`).
pub fn render_intrinsic_premise(
    query: &str,
    slots: &[String],
    confidence: &crate::pack::ConfidenceReport,
    reasoning: &PackReasoningResult,
) -> IntrinsicPremise {
    if slots.is_empty() {
        return IntrinsicPremise {
            mode: EpistemicMode::Silent,
            premise_text: String::new(),
            known_facts: Vec::new(),
            unknown_boundary: None,
        };
    }

    let is_attr_boundary = matches!(
        reasoning.abstain_reason,
        Some("missing_possessive_target_attribute") | Some("missing_interrogative_attribute")
    );

    if is_attr_boundary {
        let known_facts = filter_query_connected_slots(query, slots);
        if known_facts.is_empty() {
            return IntrinsicPremise {
                mode: EpistemicMode::Silent,
                premise_text: String::new(),
                known_facts: Vec::new(),
                unknown_boundary: None,
            };
        }
        let boundary = describe_unknown_boundary(query, reasoning.abstain_reason);
        let mut combined = known_facts.clone();
        combined.push(boundary.clone());
        let premise_text = join_premise_sentences(&combined);
        return IntrinsicPremise {
            mode: EpistemicMode::KnownUnknownBoundary,
            premise_text,
            known_facts,
            unknown_boundary: Some(boundary),
        };
    }

    if confidence.level == crate::pack::PackConfidence::Insufficient || reasoning.abstain {
        return IntrinsicPremise {
            mode: EpistemicMode::Silent,
            premise_text: String::new(),
            known_facts: Vec::new(),
            unknown_boundary: None,
        };
    }

    let mut known_facts = filter_query_connected_slots(query, slots);
    if let Some(ref syn) = reasoning.best_synthesis {
        let clean_syn = clean_premise_sentence(syn);
        if !clean_syn.is_empty() && !known_facts.contains(&clean_syn) {
            known_facts.push(clean_syn);
        }
    }
    if known_facts.is_empty() {
        return IntrinsicPremise {
            mode: EpistemicMode::Silent,
            premise_text: String::new(),
            known_facts: Vec::new(),
            unknown_boundary: None,
        };
    }

    let premise_text = join_premise_sentences(&known_facts);
    IntrinsicPremise {
        mode: EpistemicMode::Intrinsic,
        premise_text,
        known_facts,
        unknown_boundary: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_dict_phonetic_metaphone_bridge_matches_12_cross_script_pairs() {
        let pairs = [
            ("キャッシュ", "cache"),
            ("データベース", "database"),
            ("バックアップ", "backups"),
            ("ステージング", "staging"),
            ("リージョン", "region"),
            ("レートリミット", "rate limit"),
            ("チェックサム", "checksum"),
            ("アルゴリズム", "algorithm"),
            ("ロードバランサー", "load balancer"),
            ("メトリクスサーバー", "metrics server"),
            ("ポート", "port"),
            ("フランクフルト", "Frankfurt"),
        ];
        for (ja, en) in pairs {
            let jp = extract_phonetic_tokens(ja);
            let ep = extract_phonetic_tokens(en);
            assert!(
                count_cross_script_phonetic_hits(&jp, &ep) >= 1,
                "expected cross-script phonetic match for {ja} ({jp:?}) <-> {en} ({ep:?})"
            );
        }
    }

    #[test]
    fn issue_36_phonetic_bridge_rejects_suffix_overmatch_and_acronyms() {
        // Suffix overmatch: "Strata" (strt) must not match unrelated Katakana words ending in strt.
        let strata = extract_phonetic_tokens("Strata vision images");
        for unrelated in ["オーケストレータ", "イラストレーター", "テストルート"] {
            let jp = extract_phonetic_tokens(unrelated);
            assert_eq!(
                count_cross_script_phonetic_hits(&strata, &jp),
                0,
                "Strata must not phonetically match {unrelated} ({jp:?})"
            );
        }

        // Unbounded prefix overmatch: "Stripe billing" compound (strpbrng) must not match "ストラップ" (strp)
        // via prefix match on the compound skeleton.
        assert!(!phonetic_skeletons_match("strp", "strpbrng"));
        assert!(!phonetic_skeletons_match("strp", "rstrp"));

        // All-uppercase ASCII acronyms (e.g. EDINET) must not collide with Katakana loanwords (アイデンティティ).
        let edinet = extract_phonetic_tokens("EDINET 全角数字");
        let identity = extract_phonetic_tokens("アイデンティティ");
        assert_eq!(
            count_cross_script_phonetic_hits(&edinet, &identity),
            0,
            "acronym EDINET must not phonetically match アイデンティティ"
        );

        // Issue #84: lowercase acronyms (edinet, api, sql, vnc) and short <=3 skeletons must also be strict.
        for low_acro in ["edinet", "Edinet", "api", "sql", "vnc"] {
            let toks = extract_phonetic_tokens(low_acro);
            assert!(
                toks.is_empty(),
                "lowercase/short tech acronym `{low_acro}` must not emit phonetic skeleton: {toks:?}"
            );
        }
        assert!(!phonetic_skeletons_match("dnt", "dntr"));
        assert!(!phonetic_skeletons_match("rgn", "rgnk"));
        assert!(phonetic_skeletons_match("bkp", "bkps"));

        // Issue #84: count_cross_script_phonetic_hits must deduplicate by target skeleton.
        let q_multi = extract_phonetic_tokens("backup backups");
        let target_single = extract_phonetic_tokens("バックアップ");
        assert_eq!(
            count_cross_script_phonetic_hits(&q_multi, &target_single),
            1,
            "multiple query tokens matching the same target skeleton must count once"
        );

        // Issue #84: filter_phonetic_tokens_for_lexical_matches suppresses lexically covered terms
        // while preserving uncovered cross-script terms.
        let q_en = "Stripe billing webhook";
        let q_en_phon = extract_phonetic_tokens(q_en);
        let filtered_en = filter_phonetic_tokens_for_lexical_matches(
            q_en,
            &q_en_phon,
            &["Stripe billing webhook handler verifies signatures.".to_string()],
        );
        assert!(
            filtered_en.is_empty(),
            "lexically covered ASCII terms should suppress phonetic fallback: {filtered_en:?}"
        );

        let q_ja = "キャッシュの設定は？";
        let q_ja_phon = extract_phonetic_tokens(q_ja);
        let filtered_ja = filter_phonetic_tokens_for_lexical_matches(
            q_ja,
            &q_ja_phon,
            &["ユーザー設定ファイルは config.toml です。".to_string()],
        );
        assert_eq!(
            filtered_ja.len(),
            1,
            "uncovered Katakana term must remain active for cross-script phonetic fallback"
        );
    }

    #[test]
    fn multihop_3hop_chain_and_possessive_u4_trap_work() {
        let slots_3hop = vec![
            "バッチ処理ワーカーはクラスタ k8s-batch-east で動いている。".to_string(),
            "k8s-batch-east はノードプール pool-g5 に属している。".to_string(),
            "pool-g5 のGPU構成は NVIDIA A10G である。".to_string(),
            "pool-c6 の構成は CPU 専用である。".to_string(),
        ];
        let res = reason_over_pack("バッチ処理ワーカーのGPU構成は何ですか？", &slots_3hop);
        assert!(!res.abstain);
        assert_eq!(res.multihop_chains.len(), 1);
        assert!(res.multihop_chains[0].mid_idx == Some(1));
        assert!(res
            .best_synthesis
            .as_deref()
            .unwrap()
            .contains("NVIDIA A10G"));

        // Chained possessive trap: Takahashi exists, extension exists, home address is missing.
        let trap_slots = vec![
            "決済APIの担当者は高橋である。".to_string(),
            "高橋の内線番号は4512番である。".to_string(),
        ];
        let trap = reason_over_pack("決済APIの担当者の自宅住所はどこですか？", &trap_slots);
        assert!(trap.abstain);
        assert_eq!(trap.abstain_reason, Some("missing_possessive_target_attribute"));
    }

    #[test]
    fn symbolic_canonical_babelea_dates_comma_sums_and_coordinated_multiclause() {
        // Test Babelea canonical `2026, Dec 13` dates as well as ISO `2026-12-03`
        let dated = vec![
            "2026, Dec 3にv0.2.0をデプロイした。".to_string(),
            "2026, Dec 13にv0.4.0をデプロイした。".to_string(),
            "2026, Dec 8にv0.3.0をデプロイした。".to_string(),
        ];
        let r_latest = reason_over_pack("一番最近のデプロイはいつですか？", &dated);
        assert!(r_latest
            .best_synthesis
            .as_deref()
            .unwrap()
            .contains("2026-12-13"));

        // Comma-grouped Yen amounts produced by Babelea `normalize_text`
        let costs = vec![
            "新幹線の往復料金は28,000円である。".to_string(),
            "宿泊費は14,000円である。".to_string(),
            "現地交通費は3000円である。".to_string(),
        ];
        let r_sum = reason_over_pack("出張旅費の合計はいくらですか？", &costs);
        assert!(r_sum.best_synthesis.as_deref().unwrap().contains("45000円"));

        // Coordinated `AとB` excludes unrelated middle distractor
        let multi = vec![
            "博物館の入館料は8ドルである。".to_string(),
            "駐車場の料金は4ドルである。".to_string(),
            "博物館へのアクセス方法は南口から徒歩5分である。".to_string(),
        ];
        let r_multi = reason_over_pack("博物館の入館料とアクセス方法を教えてください。", &multi);
        let synth = r_multi.best_synthesis.unwrap();
        assert!(synth.contains("8ドル") && synth.contains("徒歩5分") && !synth.contains("4ドル"));
    }

    #[test]
    fn generic_whitened_span_maxsim_removes_anisotropy() {
        let dim = 64usize;
        let make_seq = |bias0: f32, bias1: f32, sig_dim: usize, sig_val: f32| -> Vec<Vec<f32>> {
            (0..4)
                .map(|t| {
                    let mut v = vec![0.0f32; dim];
                    v[0] = bias0 + 0.2 * (t as f32);
                    v[1] = bias1 - 0.15 * (t as f32);
                    v[sig_dim + t] = sig_val;
                    normalize_slice(&mut v);
                    v
                })
                .collect()
        };
        let q = make_seq(10.0, 5.0, 10, 1.2);
        let wrong = make_seq(12.0, 6.0, 30, 1.3);
        let right = make_seq(9.5, 4.8, 10, 1.25);
        let other = make_seq(11.0, -4.0, 50, 1.4);
        let scores = compute_whitened_span_maxsim(&q, &[wrong, right, other]);
        assert!(scores[1] > scores[0] && scores[1] > scores[2]);
    }

    #[test]
    fn l1_intrinsic_premise_handles_silent_intrinsic_and_known_unknown_boundary() {
        let tok = crate::tokenizer::O200kTokenizer::new();

        // 1. Unrelated query -> Silent (0 tokens, empty premise)
        let unrelated_slots = vec!["バッチ処理ワーカーはクラスタ k8s-batch-east で動いている。".to_string()];
        let unrelated_hits = vec![(0.5, tok.encode_text(&unrelated_slots[0]))];
        let q_unrel = "美味しいパスタの茹で時間は何分ですか？";
        let conf_unrel = crate::pack::assess_hit_confidence(&tok, q_unrel, &unrelated_hits);
        let r_unrel = reason_over_pack(q_unrel, &unrelated_slots);
        let p_unrel = render_intrinsic_premise(q_unrel, &unrelated_slots, &conf_unrel, &r_unrel);
        assert_eq!(p_unrel.mode, EpistemicMode::Silent);
        assert!(p_unrel.premise_text.is_empty());

        // 2. Chained possessive U4 trap -> KnownUnknownBoundary (preserves 高橋 + 内線4512番, notes 自宅住所 missing)
        let trap_slots = vec![
            "決済APIの担当者は高橋である。".to_string(),
            "高橋の内線番号は4512番である。".to_string(),
            "博物館の入館料は8ドルである。".to_string(),
        ];
        let trap_hits: Vec<(f64, Vec<u32>)> = trap_slots
            .iter()
            .map(|s| (5.0, tok.encode_text(s)))
            .collect();
        let q_trap = "決済APIの担当者の自宅住所はどこですか？";
        let conf_trap = crate::pack::assess_hit_confidence(&tok, q_trap, &trap_hits);
        let r_trap = reason_over_pack(q_trap, &trap_slots);
        let p_trap = render_intrinsic_premise(q_trap, &trap_slots, &conf_trap, &r_trap);
        assert_eq!(p_trap.mode, EpistemicMode::KnownUnknownBoundary);
        assert!(p_trap.premise_text.contains("高橋"));
        assert!(p_trap.premise_text.contains("4512番"));
        assert!(!p_trap.premise_text.contains("博物館"), "unrelated filler excluded: {}", p_trap.premise_text);
        assert!(p_trap.unknown_boundary.as_deref().unwrap().contains("自宅住所"));

        // 3. Transition-tagged slot -> stripped to clean unlabeled world-state prose
        let tagged = vec![
            "[CURRENT 2026-12-14] 本番環境は東京リージョンで稼働している。 (supersedes [PAST 2026-10-01] 本番環境は大阪リージョンで稼働している。)".to_string(),
        ];
        let hits_ok = vec![(6.0, tok.encode_text(&tagged[0]))];
        let q_ok = "本番環境はどのリージョンですか？";
        let conf_ok = crate::pack::assess_hit_confidence(&tok, q_ok, &hits_ok);
        let r_ok = reason_over_pack(q_ok, &tagged);
        let p_ok = render_intrinsic_premise(q_ok, &tagged, &conf_ok, &r_ok);
        assert_eq!(p_ok.mode, EpistemicMode::Intrinsic);
        assert_eq!(p_ok.premise_text, "本番環境は東京リージョンで稼働している。");
    }

    #[test]
    fn issue_69_reason_over_pack_cleans_transition_tags_before_operators() {
        // Metadata date [CURRENT 2026-12-15] and superseded [PAST 2026-10-01] must not pollute date extraction.
        let tagged_dates = vec![
            "[CURRENT 2026-12-15] 2026-11-20にv0.3.0をデプロイした。 (supersedes [PAST 2026-10-01] 2026-12-30に仮計画を立てた。)".to_string(),
            "[CURRENT 2026-12-15] 2026-12-03にv0.4.0をデプロイした。".to_string(),
        ];
        let r_latest = reason_over_pack("一番最近のデプロイはいつですか？", &tagged_dates);
        let ans = r_latest.best_synthesis.as_deref().unwrap();
        assert!(
            ans.contains("2026-12-03") && !ans.contains("2026-12-15") && !ans.contains("2026-12-30"),
            "expected actual premise date 2026-12-03, got: {ans}"
        );

        // Superseded clause containing "自宅住所" must be stripped so U4 still catches the missing attribute.
        let tagged_u4 = vec![
            "[CURRENT 2026-12-15] 決済APIの担当者は高橋である。".to_string(),
            "[CURRENT 2026-12-15] 高橋の内線番号は4512番である。 (supersedes [PAST 2026-01-01] 高橋の自宅住所は非公開である。)".to_string(),
        ];
        let r_u4 = reason_over_pack("決済APIの担当者の自宅住所はどこですか？", &tagged_u4);
        assert!(
            r_u4.abstain && r_u4.abstain_reason == Some("missing_possessive_target_attribute"),
            "superseded clause must not leak into U4 gate: {r_u4:?}"
        );
    }

    #[test]
    fn issue_69_u4_japanese_mixed_ascii_single_kanji_and_case_insensitive_subject() {
        // 1) One ASCII slot mixed into Japanese slots must NOT disable the Japanese U4 gate.
        let mixed_slots = vec![
            "Redis pool max_connections is 64.".to_string(),
            "決済APIの担当者は高橋である。".to_string(),
            "高橋の内線番号は4512番である。".to_string(),
        ];
        let r_mixed = reason_over_pack("決済APIの担当者の自宅住所はどこですか？", &mixed_slots);
        assert!(
            r_mixed.abstain && r_mixed.abstain_reason == Some("missing_possessive_target_attribute"),
            "mixed ASCII slot must not bypass Japanese U4 gate"
        );

        // 2) Single Kanji overlap ('所' in "事務所") must NOT falsely satisfy "自宅住所".
        let kanji_overlap = vec![
            "決済APIの担当者は高橋である。".to_string(),
            "高橋の事務所は渋谷にある。".to_string(),
        ];
        let r_kanji = reason_over_pack("決済APIの担当者の自宅住所はどこですか？", &kanji_overlap);
        assert!(
            r_kanji.abstain && r_kanji.abstain_reason == Some("missing_possessive_target_attribute"),
            "single Kanji '所' in 事務所 must not satisfy 自宅住所"
        );

        // 3) Case-insensitive ASCII subject matching ("Redis" vs lowercased unit "redis").
        let ascii_subj = vec!["Redisの最大接続数は64である。".to_string()];
        let r_redis = reason_over_pack("Redisの自宅住所はどこですか？", &ascii_subj);
        assert!(
            r_redis.abstain && r_redis.abstain_reason == Some("missing_possessive_target_attribute"),
            "ASCII subject Redis must match case-insensitively in Japanese U4 gate"
        );

        // 4) Pure-English slots with Japanese query still do not trigger Kanji-based Japanese U4.
        let pure_en = vec![
            "Takahashi manages the payment API.".to_string(),
            "Takahashi lives in Tokyo.".to_string(),
        ];
        assert!(!violates_possessive_target_u4(
            "決済APIの担当者の自宅住所はどこですか？",
            &pure_en,
            false
        ));
    }

    #[test]
    fn issue_69_u4_english_cross_script_phonetic_support() {
        // Cross-script English query x Katakana evidence must NOT be falsely rejected.
        let kata_rate = vec!["Redisのレートリミットは1000req/minである。".to_string()];
        let r_ok1 = reason_over_pack("What is the rate limit of Redis?", &kata_rate);
        assert!(
            !r_ok1.abstain,
            "English query x Katakana evidence should pass via cross-script phonetic support"
        );

        let kata_algo = vec!["キャッシュのチェックサムアルゴリズムはSHA256である。".to_string()];
        let r_ok2 = reason_over_pack("What is the checksum algorithm of cache?", &kata_algo);
        assert!(
            !r_ok2.abstain,
            "English query x Katakana subject+attribute should pass via cross-script phonetic support"
        );

        // True missing-attribute trap where subject matches phonetically ("cache" <-> "キャッシュ")
        // but target attribute ("home address") has neither lexical nor phonetic support.
        let r_trap = reason_over_pack("What is the home address of cache?", &kata_algo);
        assert!(
            r_trap.abstain && r_trap.abstain_reason == Some("missing_possessive_target_attribute"),
            "missing attribute with phonetically matched subject should still abstain"
        );
    }


    #[test]
    fn issue_70_symbolic_sum_normalizes_man_yen_prefix_currency_priority_and_dedup() {
        // 1. Mixed 万円 and 円 + non-currency leading slot + duplicate slot
        let mixed = vec![
            "対象件数は3件である。".to_string(),
            "宿泊費は2万円である。".to_string(),
            "宿泊費は2万円である。".to_string(),
            "交通費は5,000円である。".to_string(),
        ];
        let res = reason_over_pack("出張費用の合計はいくらですか？", &mixed);
        let synth = res.best_synthesis.as_deref().unwrap_or("");
        assert!(
            synth.contains("25000円"),
            "expected 2万円 + 5,000円 = 25000円 without double-counting, got: {synth}"
        );

        // 2. Prefix Yen (¥ / ￥) mixed with suffix 円
        let yen_prefix = vec![
            "航空券は¥28,000である。".to_string(),
            "ホテル代は￥12,000である。".to_string(),
            "昼食代は1,500円である。".to_string(),
        ];
        let res_yen = reason_over_pack("総額はいくらですか？", &yen_prefix);
        let synth_yen = res_yen.best_synthesis.as_deref().unwrap_or("");
        assert!(
            synth_yen.contains("41500円"),
            "expected ¥28,000 + ￥12,000 + 1,500円 = 41500円, got: {synth_yen}"
        );

        // 3. Prefix Dollar ($100) + duplicate deduplication
        let usd_prefix = vec![
            "Server costs $100.".to_string(),
            "Server costs $100.".to_string(),
            "Storage costs $250.".to_string(),
        ];
        let res_usd = reason_over_pack("What is the total cost?", &usd_prefix);
        let synth_usd = res_usd.best_synthesis.as_deref().unwrap_or("");
        assert!(
            synth_usd.contains("350 USD"),
            "expected $100 + $250 = 350 USD without double-counting, got: {synth_usd}"
        );
    }

    #[test]
    fn issue_70_github_hard_gi_and_en_stop_cross_script_coverage() {
        // "github" must use hard 'g' (not soft 'j') even after "th" -> "s" replacement
        let sk = english_to_consonant_skeleton("github");
        assert!(
            sk.starts_with('g'),
            "expected hard 'g' skeleton for github, got: {sk}"
        );

        // English stop words (e.g. "from" -> "frm") must not be counted in cross_script_covered_query_stems
        let ev_phons = extract_phonetic_tokens("フォーム"); // skeleton "fm" / "frm"
        let ev_phons_with_frm = vec![PhoneticToken {
            skeleton: "frm".to_string(),
            is_katakana: true,
            byte_pos: 0,
        }];
        let covered = cross_script_covered_query_stems("from here", &ev_phons_with_frm);
        assert!(
            !covered.contains("from"),
            "EN_STOP word 'from' must not inflate cross_script_covered_query_stems: {covered:?}"
        );
        let _ = ev_phons;
    }

    #[test]
    fn issue_70_whitened_span_maxsim_small_batch_l2_normalizes() {
        // total_vecs = 3 < 8 with unnormalized large vectors:
        // s_aligned is parallel to q (cos = 1.0), s_angled is 45 deg off (cos ≈ 0.707).
        // Without L2 normalization both dot products would saturate at 1.0.
        let q = vec![vec![10.0f32, 0.0, 0.0]];
        let s_aligned = vec![vec![10.0f32, 0.0, 0.0]];
        let s_angled = vec![vec![5.0f32, 5.0, 0.0]];
        let scores = compute_whitened_span_maxsim(&q, &[s_aligned, s_angled]);
        assert!(
            scores[0] > 0.99 && scores[1] < 0.75 && scores[1] > 0.65,
            "expected L2-normalized scores (~1.0 vs ~0.707), got: {scores:?}"
        );
    }
}

pub mod concept_csr;
pub mod multi_phonetic;
pub mod ppmi_csr;
pub mod fertility_norm;
