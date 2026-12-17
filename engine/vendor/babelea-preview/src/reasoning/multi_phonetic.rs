//! Universal zero-allocation multi-script phonetic skeletonization for Babelea Sigma Phase 5B
//! (Sub-Issue #15, extending `TAG_PHONETIC_INDEX = 13`).
//!
//! Projects Katakana (`ァ..ヶ` / halfwidth / NFD dakuten), Latin + Latin Extended diacritics
//! (`U+00C0..=U+024F`, `U+1E00..=U+1EFF`), Cyrillic (`U+0400..=U+04FF` via a 64-entry constant
//! sound table), and Hangul syllables (`U+AC00..=U+D7A3` via arithmetic initial/medial/final
//! Jamo decomposition) onto a unified coarse articulatory consonant skeleton with zero heap
//! allocations, zero external crates, zero hardcoded dictionaries, and a minimum 3-phoneme
//! guard preventing short-token false positives.

/// `.bpack` section tag for cross-script phonetic inverted index (`TAG_PHONETIC_INDEX = 13`).
pub const TAG_PHONETIC_INDEX: u32 = 13;

/// Minimum coarse consonant phoneme count required to emit a cross-script skeleton.
pub const MIN_PHONETIC_SKELETON_LEN: usize = 3;

/// Maximum stack-buffered consonant phoneme count per word.
pub const MAX_PHONETIC_SKELETON_LEN: usize = 32;

/// 64-entry constant phonological projection table for core Cyrillic `U+0410..=U+044F`
/// (`0..32` = `А..Я`, `32..64` = `а..я`).
///
/// Value `0` denotes vowels and hard/soft signs (`А, Е, И, Й, О, У, Ъ, Ы, Ь, Э, Ю, Я`);
/// non-zero ASCII bytes denote coarse articulatory consonant classes:
/// - `b'b'`: labial obstruents (`Б, В, П, Ф`)
/// - `b'k'`: dorsal/velar stops (`Г, К`)
/// - `b't'`: coronal stops (`Д, Т`)
/// - `b's'`: coronal sibilants and affricates (`Ж, З, С, Ц, Ч, Ш, Щ`)
/// - `b'm'`: bilabial nasal (`М`)
/// - `b'n'`: coronal nasal (`Н`)
/// - `b'r'`: liquids (`Л, Р`)
/// - `b'h'`: dorsal/glottal fricative (`Х`)
pub const CYRILLIC_SOUND_TABLE_64: [u8; 64] = [
    // U+0410..=U+042F (А..Я)
    0,    // А
    b'b', // Б
    b'b', // В
    b'k', // Г
    b't', // Д
    0,    // Е
    b's', // Ж
    b's', // З
    0,    // И
    0,    // Й
    b'k', // К
    b'r', // Л
    b'm', // М
    b'n', // Н
    0,    // О
    b'b', // П
    b'r', // Р
    b's', // С
    b't', // Т
    0,    // У
    b'b', // Ф
    b'h', // Х
    b's', // Ц
    b's', // Ч
    b's', // Ш
    b's', // Щ
    0,    // Ъ
    0,    // Ы
    0,    // Ь
    0,    // Э
    0,    // Ю
    0,    // Я
    // U+0430..=U+044F (а..я)
    0,    // а
    b'b', // б
    b'b', // в
    b'k', // г
    b't', // д
    0,    // е
    b's', // ж
    b's', // з
    0,    // и
    0,    // й
    b'k', // к
    b'r', // л
    b'm', // м
    b'n', // н
    0,    // о
    b'b', // п
    b'r', // р
    b's', // с
    b't', // т
    0,    // у
    b'b', // ф
    b'h', // х
    b's', // ц
    b's', // ч
    b's', // ш
    b's', // щ
    0,    // ъ
    0,    // ы
    0,    // ь
    0,    // э
    0,    // ю
    0,    // я
];

/// 19-entry Hangul initial Jamo (`Choseong`, `(code - 0xAC00) / 588`) consonant table.
const HANGUL_INITIAL_TABLE: [u8; 19] = [
    b'k', // 0: ㄱ
    b'k', // 1: ㄲ
    b'n', // 2: ㄴ
    b't', // 3: ㄷ
    b't', // 4: ㄸ
    b'r', // 5: ㄹ
    b'm', // 6: ㅁ
    b'b', // 7: ㅂ
    b'b', // 8: ㅃ
    b's', // 9: ㅅ
    b's', // 10: ㅆ
    0,    // 11: ㅇ (null onset)
    b's', // 12: ㅈ
    b's', // 13: ㅉ
    b's', // 14: ㅊ
    b'k', // 15: ㅋ
    b't', // 16: ㅌ
    b'b', // 17: ㅍ
    b'h', // 18: ㅎ
];

/// 28-entry Hangul final Jamo (`Jongseong`, `(code - 0xAC00) % 28`) consonant table,
/// incorporating Korean syllable-final batchim stop neutralization (`ㅅ,ㅆ,ㅈ,ㅊ,ㅌ,ㅎ -> t`)
/// and 2-consonant batchim clusters (`ㄳ, ㄵ, ㄺ, ㄻ, ㄼ, ㄽ, ㄾ, ㄿ, ㅄ`).
const HANGUL_FINAL_TABLE: [[u8; 2]; 28] = [
    [0, 0],       // 0: (none)
    [b'k', 0],    // 1: ㄱ
    [b'k', 0],    // 2: ㄲ
    *b"ks", // 3: ㄳ
    [b'n', 0],    // 4: ㄴ
    *b"ns", // 5: ㄵ
    [b'n', 0],    // 6: ㄶ
    [b't', 0],    // 7: ㄷ
    [b'r', 0],    // 8: ㄹ
    *b"rk", // 9: ㄺ
    *b"rm", // 10: ㄻ
    *b"rb", // 11: ㄼ
    *b"rs", // 12: ㄽ
    *b"rt", // 13: ㄾ
    *b"rb", // 14: ㄿ
    [b'r', 0],    // 15: ㅀ
    [b'm', 0],    // 16: ㅁ
    [b'b', 0],    // 17: ㅂ
    *b"bs", // 18: ㅄ
    [b't', 0],    // 19: ㅅ (batchim neutralization -> [t])
    [b't', 0],    // 20: ㅆ (batchim neutralization -> [t])
    [b'n', 0],    // 21: ㅇ ([ŋ] -> nasal 'n')
    [b't', 0],    // 22: ㅈ (batchim neutralization -> [t])
    [b't', 0],    // 23: ㅊ (batchim neutralization -> [t])
    [b'k', 0],    // 24: ㅋ
    [b't', 0],    // 25: ㅌ
    [b'b', 0],    // 26: ㅍ
    [b't', 0],    // 27: ㅎ
];

/// Script family tag of an extracted multi-script phonetic token.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PhoneticScript {
    Latin,
    Katakana,
    Cyrillic,
    Hangul,
    Mixed,
}

/// Zero-allocation stack-resident coarse consonant skeleton (`3..=32` ASCII phoneme bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PhoneticSkeletonBuf {
    bytes: [u8; MAX_PHONETIC_SKELETON_LEN],
    len: u8,
}

impl PhoneticSkeletonBuf {
    #[inline]
    const fn new() -> Self {
        Self {
            bytes: [0u8; MAX_PHONETIC_SKELETON_LEN],
            len: 0,
        }
    }

    #[inline]
    fn push_dedup(&mut self, ph: u8) {
        if ph == 0 {
            return;
        }
        let n = self.len as usize;
        if n > 0 && self.bytes[n - 1] == ph {
            return;
        }
        if n < MAX_PHONETIC_SKELETON_LEN {
            self.bytes[n] = ph;
            self.len += 1;
        }
    }

    /// Returns the skeleton length in phonemes (`>= 3` when returned from `universal_phonetic_skeleton_buf`).
    #[inline]
    pub const fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Returns the raw ASCII consonant phoneme bytes.
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.bytes[..self.len as usize]
    }

    /// Views the skeleton as a `&str` without heap allocation.
    #[inline]
    pub fn as_str(&self) -> &str {
        // Every byte pushed into `self.bytes` is a guaranteed 7-bit ASCII phoneme letter.
        std::str::from_utf8(self.as_bytes()).unwrap_or("")
    }

    /// Encodes the skeleton deterministically into a non-zero 64-bit integer code:
    /// - Packs up to 14 4-bit phoneme nibbles losslessly into bits `0..56` with length in bits `56..63`,
    ///   and folds any tail phonemes (`15..=32`) with FNV-1a mixing so all lengths remain collision-resistant.
    #[inline]
    pub const fn to_code_u64(&self) -> u64 {
        let n = self.len as usize;
        let mut packed: u64 = ((n as u64) & 0x7F) << 56;
        let inline_n = if n < 14 { n } else { 14 };
        let mut i = 0usize;
        while i < inline_n {
            let nib = phoneme_nibble(self.bytes[i]) as u64;
            packed |= nib << (i * 4);
            i += 1;
        }
        if n > 14 {
            let mut tail_hash: u64 = 0xcbf2_9ce4_8422_2325;
            let mut j = 14usize;
            while j < n {
                tail_hash ^= self.bytes[j] as u64;
                tail_hash = tail_hash.wrapping_mul(0x0000_0100_0000_01b3);
                j += 1;
            }
            packed ^= tail_hash & 0x00FF_FFFF_FFFF_FFFF;
            packed |= 1u64 << 63;
        }
        packed
    }
}

#[inline]
const fn phoneme_nibble(b: u8) -> u8 {
    match b {
        b'b' => 1,
        b'k' => 2,
        b't' => 3,
        b's' => 4,
        b'm' => 5,
        b'n' => 6,
        b'r' => 7,
        b'h' => 8,
        b'w' => 9,
        b'y' => 10,
        _ => 15,
    }
}

/// Extracted phonetic token from multi-script running text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MultiScriptPhoneticToken {
    pub code: u64,
    pub skeleton: PhoneticSkeletonBuf,
    pub script: PhoneticScript,
    pub byte_pos: usize,
}

/// Computes the zero-allocation 64-bit cross-script coarse consonant skeleton for `word`,
/// returning `None` if `word` has fewer than 3 consonant phonemes or is a short vowel-less acronym.
///
/// Converges cognate proper nouns and technical loanwords across Katakana, Latin (+ Extended
/// diacritics), Cyrillic, and Hangul — e.g. `"アルゴリズム"`, `"algorithm"`, `"алгоритм"`,
/// and `"알고리즘"` all produce the identical `Some(u64)` skeleton (`"rkrsm"`).
#[inline]
pub fn universal_phonetic_skeleton(word: &str) -> Option<u64> {
    universal_phonetic_skeleton_buf(word).map(|buf| buf.to_code_u64())
}

/// Computes the zero-allocation stack-buffered [`PhoneticSkeletonBuf`] for `word`
/// (enforcing the minimum 3-phoneme guard).
pub fn universal_phonetic_skeleton_buf(word: &str) -> Option<PhoneticSkeletonBuf> {
    let trimmed = word.trim_matches(|c: char| !is_supported_phonetic_char(c));
    if trimmed.is_empty() {
        return None;
    }
    if is_short_vowelless_ascii_acronym(trimmed) {
        return None;
    }

    let script = classify_word_script(trimmed);
    let mut out = PhoneticSkeletonBuf::new();

    match script {
        PhoneticScript::Latin => project_latin_word(trimmed, &mut out),
        PhoneticScript::Katakana => project_katakana_word(trimmed, &mut out),
        PhoneticScript::Cyrillic => project_cyrillic_word(trimmed, &mut out),
        PhoneticScript::Hangul => project_hangul_word(trimmed, &mut out),
        PhoneticScript::Mixed => project_mixed_word(trimmed, &mut out),
    }

    if out.len() >= MIN_PHONETIC_SKELETON_LEN {
        Some(out)
    } else {
        None
    }
}

/// Convenience helper returning the coarse consonant skeleton as a `String` (`len >= 3`).
pub fn universal_phonetic_skeleton_str(word: &str) -> Option<String> {
    universal_phonetic_skeleton_buf(word).map(|b| b.as_str().to_string())
}

/// Extracts all cross-script phonetic tokens (`>= 3` phonemes) from arbitrary multilingual text,
/// tracking each token's originating [`PhoneticScript`] and UTF-8 byte offset.
pub fn extract_multi_script_phonetics(text: &str) -> Vec<MultiScriptPhoneticToken> {
    let mut out = Vec::new();
    let mut idx = 0usize;
    while idx < text.len() {
        let ch = text[idx..].chars().next().unwrap();
        let Some(sc) = classify_single_char_script(ch) else {
            idx += ch.len_utf8();
            continue;
        };
        let start = idx;
        let mut end = idx + ch.len_utf8();
        while end < text.len() {
            let next_c = text[end..].chars().next().unwrap();
            if is_combining_mark(next_c) || classify_single_char_script(next_c) == Some(sc) {
                end += next_c.len_utf8();
            } else {
                break;
            }
        }
        let token_slice = &text[start..end];
        if let Some(skel) = universal_phonetic_skeleton_buf(token_slice) {
            let code = skel.to_code_u64();
            if !out.iter().any(|t: &MultiScriptPhoneticToken| t.code == code && t.script == sc) {
                out.push(MultiScriptPhoneticToken {
                    code,
                    skeleton: skel,
                    script: sc,
                    byte_pos: start,
                });
            }
        }
        idx = end;
    }
    out
}

/// Checks whether two coarse consonant skeletons match (exact match, or for `>= 4`-phoneme
/// skeletons, tolerating a single trailing rhotic/inflectional consonant difference such as
/// Cyrillic rhotic `"транзистор"` `trnstr` vs non-rhotic `"トランジスタ"`/`"트랜지스터"` `trnst`).
pub fn multi_phonetic_skeletons_match(a: &PhoneticSkeletonBuf, b: &PhoneticSkeletonBuf) -> bool {
    if a.len() < MIN_PHONETIC_SKELETON_LEN || b.len() < MIN_PHONETIC_SKELETON_LEN {
        return false;
    }
    if a.as_bytes() == b.as_bytes() {
        return true;
    }
    let (short, long) = if a.len() <= b.len() {
        (a.as_bytes(), b.as_bytes())
    } else {
        (b.as_bytes(), a.as_bytes())
    };
    if short.len() >= 4 && long.len() == short.len() + 1 && long.starts_with(short) {
        return matches!(long[long.len() - 1], b'r' | b's');
    }
    false
}

// ============================================================================
// Script Classification & Acronym Guard
// ============================================================================

#[inline]
fn is_combining_mark(c: char) -> bool {
    matches!(
        c as u32,
        0x0300..=0x036F | 0x3099 | 0x309A
    )
}

#[inline]
fn classify_single_char_script(c: char) -> Option<PhoneticScript> {
    let cp = c as u32;
    if c.is_ascii_alphabetic()
        || matches!(
            cp,
            0x00C0..=0x024F | 0x1E00..=0x1EFF | 0xFF21..=0xFF3A | 0xFF41..=0xFF5A
        )
    {
        if cp == 0x00D7 || cp == 0x00F7 {
            return None; // × and ÷ inside Latin-1 Supplement
        }
        Some(PhoneticScript::Latin)
    } else if matches!(cp, 0x30A1..=0x30FA | 0x30FC | 0xFF66..=0xFF9F) {
        Some(PhoneticScript::Katakana)
    } else if matches!(cp, 0x0400..=0x04FF) {
        Some(PhoneticScript::Cyrillic)
    } else if matches!(cp, 0xAC00..=0xD7A3 | 0x3131..=0x314E | 0x1100..=0x11FF) {
        Some(PhoneticScript::Hangul)
    } else {
        None
    }
}

#[inline]
fn is_supported_phonetic_char(c: char) -> bool {
    is_combining_mark(c) || classify_single_char_script(c).is_some()
}

fn classify_word_script(word: &str) -> PhoneticScript {
    let mut found: Option<PhoneticScript> = None;
    for c in word.chars() {
        if is_combining_mark(c) {
            continue;
        }
        if let Some(sc) = classify_single_char_script(c) {
            match found {
                None => found = Some(sc),
                Some(prev) if prev == sc => {}
                Some(_) => return PhoneticScript::Mixed,
            }
        }
    }
    found.unwrap_or(PhoneticScript::Latin)
}

#[inline]
fn is_short_vowelless_ascii_acronym(word: &str) -> bool {
    if !word.is_ascii() {
        return false;
    }
    let bytes = word.as_bytes();
    bytes.len() <= 5
        && !bytes
            .iter()
            .any(|b| matches!(b.to_ascii_lowercase(), b'a' | b'e' | b'i' | b'o' | b'u' | b'y'))
}

// ============================================================================
// 1. Katakana Phonetic Projection (`U+30A1..=U+30FA`, halfwidth, NFD dakuten)
// ============================================================================

fn project_katakana_word(word: &str, out: &mut PhoneticSkeletonBuf) {
    // Decode up to 64 normalized fullwidth Katakana codepoints on the stack (handling NFD
    // combining dakuten/handakuten U+3099/U+309A and halfwidth Katakana U+FF66..=U+FF9F).
    let mut buf = ['\0'; 64];
    let mut len = 0usize;
    for ch in word.chars() {
        if ch == '\u{3099}' || ch == '\u{FF9E}' {
            if len > 0 {
                if let Some(voiced) = apply_dakuten(buf[len - 1]) {
                    buf[len - 1] = voiced;
                }
            }
            continue;
        }
        if ch == '\u{309A}' || ch == '\u{FF9F}' {
            if len > 0 {
                if let Some(semi) = apply_handakuten(buf[len - 1]) {
                    buf[len - 1] = semi;
                }
            }
            continue;
        }
        let norm_c = halfwidth_katakana_to_fullwidth(ch);
        if len < buf.len() {
            buf[len] = norm_c;
            len += 1;
        }
    }

    let mut i = 0usize;
    while i < len {
        let ch = buf[i];
        let next = if i + 1 < len { buf[i + 1] } else { '\0' };
        // `ツ` followed by small vowel `ァ/ィ/ェ/ォ` represents affricate [ts] -> `s`.
        if ch == 'ツ' && matches!(next, 'ァ' | 'ィ' | 'ェ' | 'ォ') {
            out.push_dedup(b's');
            i += 2;
            continue;
        }
        let ph = katakana_char_phoneme(ch);
        out.push_dedup(ph);
        i += 1;
    }
}

#[inline]
const fn katakana_char_phoneme(ch: char) -> u8 {
    match ch {
        // Vowels, small vowels/yoon, sokuon, prolonged mark
        'ァ' | 'ア' | 'ィ' | 'イ' | 'ゥ' | 'ウ' | 'ェ' | 'エ' | 'ォ' | 'オ' | 'ャ' | 'ュ'
        | 'ョ' | 'ッ' | 'ー' | 'ヮ' => 0,
        // Velars
        'カ' | 'キ' | 'ク' | 'ケ' | 'コ' | 'ヵ' | 'ヶ' | 'ガ' | 'ギ' | 'グ' | 'ゲ' | 'ゴ' => {
            b'k'
        }
        // Sibilants & affricates
        'サ' | 'シ' | 'ス' | 'セ' | 'ソ' | 'ザ' | 'ジ' | 'ズ' | 'ゼ' | 'ゾ' | 'チ' | 'ヂ'
        | 'ヅ' => b's',
        // Coronal stops
        'タ' | 'ツ' | 'テ' | 'ト' | 'ダ' | 'デ' | 'ド' => b't',
        // Coronal/moraic nasal
        'ナ' | 'ニ' | 'ヌ' | 'ネ' | 'ノ' | 'ン' => b'n',
        // Glottal/dorsal fricative
        'ハ' | 'ヒ' | 'ヘ' | 'ホ' => b'h',
        // Labials (`フ` / `バ行` / `パ行` / `ヴ` / `ヷ..ヺ`)
        'フ' | 'バ' | 'ビ' | 'ブ' | 'ベ' | 'ボ' | 'パ' | 'ピ' | 'プ' | 'ペ' | 'ポ' | 'ヴ'
        | 'ヷ' | 'ヸ' | 'ヹ' | 'ヺ' => b'b',
        // Bilabial nasal
        'マ' | 'ミ' | 'ム' | 'メ' | 'モ' => b'm',
        // Liquids
        'ラ' | 'リ' | 'ル' | 'レ' | 'ロ' => b'r',
        // Glides treated as vocalic onsets in cross-script loanwords
        'ヤ' | 'ユ' | 'ヨ' | 'ワ' | 'ヰ' | 'ヱ' | 'ヲ' => 0,
        _ => 0,
    }
}

#[inline]
const fn apply_dakuten(base: char) -> Option<char> {
    match base {
        'ウ' => Some('ヴ'),
        'ワ' => Some('ヷ'),
        'ヰ' => Some('ヸ'),
        'ヱ' => Some('ヹ'),
        'ヲ' => Some('ヺ'),
        'カ' | 'キ' | 'ク' | 'ケ' | 'コ' | 'サ' | 'シ' | 'ス' | 'セ' | 'ソ' | 'タ' | 'チ'
        | 'ツ' | 'テ' | 'ト' | 'ハ' | 'ヒ' | 'フ' | 'ヘ' | 'ホ' => {
            char::from_u32(base as u32 + 1)
        }
        _ => None,
    }
}

#[inline]
const fn apply_handakuten(base: char) -> Option<char> {
    match base {
        'ハ' | 'ヒ' | 'フ' | 'ヘ' | 'ホ' => char::from_u32(base as u32 + 2),
        _ => None,
    }
}

#[inline]
const fn halfwidth_katakana_to_fullwidth(ch: char) -> char {
    match ch {
        'ｦ' => 'ヲ',
        'ｧ' => 'ァ',
        'ｨ' => 'ィ',
        'ｩ' => 'ゥ',
        'ｪ' => 'ェ',
        'ｫ' => 'ォ',
        'ｬ' => 'ャ',
        'ｭ' => 'ュ',
        'ｮ' => 'ョ',
        'ｯ' => 'ッ',
        'ｰ' => 'ー',
        'ｱ' => 'ア',
        'ｲ' => 'イ',
        'ｳ' => 'ウ',
        'ｴ' => 'エ',
        'ｵ' => 'オ',
        'ｶ' => 'カ',
        'ｷ' => 'キ',
        'ｸ' => 'ク',
        'ｹ' => 'ケ',
        'ｺ' => 'コ',
        'ｻ' => 'サ',
        'ｼ' => 'シ',
        'ｽ' => 'ス',
        'ｾ' => 'セ',
        'ｿ' => 'ソ',
        'ﾀ' => 'タ',
        'ﾁ' => 'チ',
        'ﾂ' => 'ツ',
        'ﾃ' => 'テ',
        'ﾄ' => 'ト',
        'ﾅ' => 'ナ',
        'ﾆ' => 'ニ',
        'ﾇ' => 'ヌ',
        'ﾈ' => 'ネ',
        'ﾉ' => 'ノ',
        'ﾊ' => 'ハ',
        'ﾋ' => 'ヒ',
        'ﾌ' => 'フ',
        'ﾍ' => 'ヘ',
        'ﾎ' => 'ホ',
        'ﾏ' => 'マ',
        'ﾐ' => 'ミ',
        'ﾑ' => 'ム',
        'ﾒ' => 'メ',
        'ﾓ' => 'モ',
        'ﾔ' => 'ヤ',
        'ﾕ' => 'ユ',
        'ﾖ' => 'ヨ',
        'ﾗ' => 'ラ',
        'ﾘ' => 'リ',
        'ﾙ' => 'ル',
        'ﾚ' => 'レ',
        'ﾛ' => 'ロ',
        'ﾜ' => 'ワ',
        'ﾝ' => 'ン',
        _ => ch,
    }
}

// ============================================================================
// 2. Latin & Latin Extended Diacritic Folding (`U+00C0..=U+024F`, `U+1E00..=U+1EFF`)
// ============================================================================

/// Folds a single Latin or Latin-Extended character (`U+0041..=U+007A`, `U+00C0..=U+024F`,
/// `U+1E00..=U+1EFF`) into 1–2 lowercase ASCII bytes without heap allocation, plus a boolean
/// indicating whether a front-rounded/umlaut diacritic (`ä, ö, ü`) was present.
#[inline]
pub const fn fold_latin_extended_char(c: char) -> ([u8; 2], u8, bool) {
    if c.is_ascii_alphabetic() {
        return ([c.to_ascii_lowercase() as u8, 0], 1, false);
    }
    let cp = c as u32;
    if cp >= 0xFF21 && cp <= 0xFF3A {
        return ([(b'a' + (cp - 0xFF21) as u8), 0], 1, false);
    }
    if cp >= 0xFF41 && cp <= 0xFF5A {
        return ([(b'a' + (cp - 0xFF41) as u8), 0], 1, false);
    }
    if cp >= 0x0300 && cp <= 0x036F {
        // Combining diaeresis U+0308 / double acute U+030B marks NFD front-rounded umlaut (`u\u{0308}` -> `ü`, `u\u{030B}` -> `ű`).
        return ([0, 0], 0, cp == 0x0308 || cp == 0x030B);
    }
    // Latin-1 Supplement (U+00C0..=U+00FF)
    if cp >= 0x00C0 && cp <= 0x00FF {
        let is_umlaut = matches!(
            cp,
            0x00C4 | 0x00D6 | 0x00DC | 0x00E4 | 0x00F6 | 0x00FC
        );
        return match cp {
            0x00C0..=0x00C5 | 0x00E0..=0x00E5 => ([b'a', 0], 1, is_umlaut),
            0x00C6 | 0x00E6 => (*b"ae", 2, false),
            0x00C7 | 0x00E7 => ([b's', 0], 1, false), // ç -> soft sibilant 's'
            0x00C8..=0x00CB | 0x00E8..=0x00EB => ([b'e', 0], 1, false),
            0x00CC..=0x00CF | 0x00EC..=0x00EF => ([b'i', 0], 1, false),
            0x00D0 | 0x00F0 => ([b'd', 0], 1, false), // Ð / ð
            0x00D1 | 0x00F1 => ([b'n', 0], 1, false), // Ñ / ñ
            0x00D2..=0x00D6 | 0x00D8 | 0x00F2..=0x00F6 | 0x00F8 => ([b'o', 0], 1, is_umlaut),
            0x00D9..=0x00DC | 0x00F9..=0x00FC => ([b'u', 0], 1, is_umlaut),
            0x00DD | 0x00FD | 0x00FF => ([b'y', 0], 1, false),
            0x00DE | 0x00FE => (*b"th", 2, false), // Þ / þ
            0x00DF => (*b"ss", 2, false),          // ß
            _ => ([0, 0], 0, false),
        };
    }
    // Latin Extended-A (U+0100..=U+017F)
    if cp >= 0x0100 && cp <= 0x017F {
        return match cp {
            0x0100..=0x0105 => ([b'a', 0], 1, false),
            0x0106..=0x010D => ([b's', 0], 1, false), // Ć/ć/Ĉ/ĉ/Ċ/ċ/Č/č (Slavic/Romance affricate/sibilant)
            0x010E..=0x0111 => ([b'd', 0], 1, false),
            0x0112..=0x011B => ([b'e', 0], 1, false),
            0x011C..=0x0123 => ([b'g', 0], 1, false),
            0x0124..=0x0127 => ([b'h', 0], 1, false),
            0x0128..=0x0131 => ([b'i', 0], 1, false),
            0x0132..=0x0133 => (*b"ij", 2, false),
            0x0134..=0x0135 => ([b'j', 0], 1, false),
            0x0136..=0x0138 => ([b'k', 0], 1, false),
            0x0139..=0x0142 => ([b'l', 0], 1, false), // includes Ł / ł
            0x0143..=0x0149 => ([b'n', 0], 1, false),
            0x014A..=0x014B => (*b"ng", 2, false), // Ŋ / ŋ
            0x014C..=0x0151 => ([b'o', 0], 1, cp == 0x0150 || cp == 0x0151),
            0x0152..=0x0153 => (*b"oe", 2, false), // Œ / œ
            0x0154..=0x0159 => ([b'r', 0], 1, false),
            0x015A..=0x0161 => ([b's', 0], 1, false), // Ś..š
            0x0162..=0x0167 => ([b't', 0], 1, false),
            0x0168..=0x0173 => ([b'u', 0], 1, cp == 0x0170 || cp == 0x0171),
            0x0174..=0x0175 => ([b'w', 0], 1, false),
            0x0176..=0x0178 => ([b'y', 0], 1, false),
            0x0179..=0x017E => ([b'z', 0], 1, false), // Ź..ž
            0x017F => ([b's', 0], 1, false),          // ſ
            _ => ([0, 0], 0, false),
        };
    }
    // Latin Extended-B (U+0180..=U+024F, including Pinyin caron/diaeresis vowels ǎ, ě, ǐ, ǒ, ǔ, ǖ..ǜ)
    if cp >= 0x0180 && cp <= 0x024F {
        return match cp {
            0x0180..=0x0185 => ([b'b', 0], 1, false),
            0x0186 | 0x019F..=0x01A1 | 0x01D1..=0x01D2 | 0x01EA..=0x01ED | 0x020C..=0x020F
            | 0x022A..=0x0231 => ([b'o', 0], 1, false),
            0x0187..=0x0188 | 0x023B..=0x023C => ([b'c', 0], 1, false),
            0x0189..=0x018C | 0x0221 => ([b'd', 0], 1, false),
            0x018E..=0x0190 | 0x0204..=0x0207 | 0x0228..=0x0229 | 0x0246..=0x0247 => {
                ([b'e', 0], 1, false)
            }
            0x0191..=0x0192 => ([b'f', 0], 1, false),
            0x0193..=0x0194 | 0x01E4..=0x01E7 | 0x01F4..=0x01F5 => ([b'g', 0], 1, false),
            0x0195 => (*b"hv", 2, false),
            0x0196..=0x0197 | 0x01CF..=0x01D0 | 0x0208..=0x020B => ([b'i', 0], 1, false),
            0x0198..=0x0199 | 0x01E8..=0x01E9 => ([b'k', 0], 1, false),
            0x019A | 0x0234 | 0x023D => ([b'l', 0], 1, false),
            0x019D..=0x019E | 0x01F8..=0x01F9 | 0x0220 | 0x0235 => ([b'n', 0], 1, false),
            0x01A4..=0x01A5 => ([b'p', 0], 1, false),
            0x01AB..=0x01AE | 0x021A..=0x021B | 0x0236 | 0x023E => ([b't', 0], 1, false),
            0x01AF..=0x01B0 | 0x01D3..=0x01DC | 0x0214..=0x0217 | 0x0244 => {
                ([b'u', 0], 1, cp >= 0x01D5 && cp <= 0x01DC)
            }
            0x01B2 => ([b'v', 0], 1, false),
            0x01B3..=0x01B4 | 0x0232..=0x0233 | 0x024E..=0x024F => ([b'y', 0], 1, false),
            0x01B5..=0x01B6 | 0x0224..=0x0225 | 0x023F..=0x0240 => ([b'z', 0], 1, false),
            0x01CD..=0x01CE | 0x01DE..=0x01E1 | 0x01FA..=0x01FB | 0x0200..=0x0203
            | 0x0226..=0x0227 | 0x023A => ([b'a', 0], 1, false),
            0x0210..=0x0213 | 0x024C..=0x024D => ([b'r', 0], 1, false),
            0x0218..=0x0219 => ([b's', 0], 1, false), // Ș / ș
            0x0237 | 0x0248..=0x0249 => ([b'j', 0], 1, false),
            0x024A..=0x024B => ([b'q', 0], 1, false),
            _ => ([0, 0], 0, false),
        };
    }
    // Latin Extended Additional (U+1E00..=U+1EFF)
    if cp >= 0x1E00 && cp <= 0x1EFF {
        return match cp {
            0x1E00..=0x1E01 | 0x1E9A | 0x1EA0..=0x1EB7 => ([b'a', 0], 1, false),
            0x1E02..=0x1E07 => ([b'b', 0], 1, false),
            0x1E08..=0x1E09 => ([b's', 0], 1, false), // Ḉ / ḉ (c with cedilla + acute)
            0x1E0A..=0x1E13 => ([b'd', 0], 1, false),
            0x1E14..=0x1E1D | 0x1EB8..=0x1EC7 => ([b'e', 0], 1, false),
            0x1E1E..=0x1E1F => ([b'f', 0], 1, false),
            0x1E20..=0x1E21 => ([b'g', 0], 1, false),
            0x1E22..=0x1E2B | 0x1E96 => ([b'h', 0], 1, cp == 0x1E26 || cp == 0x1E27),
            0x1E2C..=0x1E31 | 0x1EC8..=0x1ECB => ([b'i', 0], 1, false),
            0x1E32..=0x1E37 => ([b'k', 0], 1, false),
            0x1E38..=0x1E3F => ([b'l', 0], 1, false),
            0x1E40..=0x1E43 => ([b'm', 0], 1, false),
            0x1E44..=0x1E4B => ([b'n', 0], 1, false),
            0x1E4C..=0x1E53 | 0x1ECC..=0x1EDF => ([b'o', 0], 1, false),
            0x1E54..=0x1E57 => ([b'p', 0], 1, false),
            0x1E58..=0x1E5F => ([b'r', 0], 1, false),
            0x1E60..=0x1E69 | 0x1E9B | 0x1E9E => ([b's', 0], 1, false), // includes ẞ
            0x1E6A..=0x1E71 | 0x1E97 => ([b't', 0], 1, false),
            0x1E72..=0x1E7B | 0x1EE4..=0x1EF1 => ([b'u', 0], 1, false),
            0x1E7C..=0x1E7F => ([b'v', 0], 1, false),
            0x1E80..=0x1E89 | 0x1E98 => ([b'w', 0], 1, false),
            0x1E8A..=0x1E8D => ([b'x', 0], 1, false),
            0x1E8E..=0x1E8F | 0x1E99 | 0x1EF2..=0x1EFF => ([b'y', 0], 1, false),
            0x1E90..=0x1E95 => ([b'z', 0], 1, false),
            _ => ([0, 0], 0, false),
        };
    }
    ([0, 0], 0, false)
}

#[inline]
const fn is_ascii_vowel(b: u8) -> bool {
    matches!(b, b'a' | b'e' | b'i' | b'o' | b'u' | b'y')
}

fn project_latin_word(word: &str, out: &mut PhoneticSkeletonBuf) {
    let mut folded = [0u8; 96];
    let mut n = 0usize;
    let mut has_umlaut = false;
    let mut last_base_was_c = false;

    for ch in word.chars() {
        let cp = ch as u32;
        if (0x0300..=0x036F).contains(&cp) {
            if cp == 0x0308 || cp == 0x030B {
                has_umlaut = true;
            }
            // Decomposed combining cedilla (`c\u{0327}` -> `ç`) and Slavic/Romance palatalized
            // `c` marks (`ć, ĉ, ċ, č` -> `U+0301, U+0302, U+0307, U+030C`) map `c -> s`,
            // preserving exact NFC == NFD equivalence (e.g. `François` == `Franc\u{0327}ois`).
            if last_base_was_c
                && n > 0
                && matches!(cp, 0x0327 | 0x0301 | 0x0302 | 0x0307 | 0x030C)
            {
                folded[n - 1] = b's';
            }
            continue;
        }
        let (pair, cnt, uml) = fold_latin_extended_char(ch);
        if uml {
            has_umlaut = true;
        }
        for &b in &pair[..cnt as usize] {
            if n < folded.len() {
                folded[n] = b;
                n += 1;
            }
        }
        last_base_was_c = cnt == 1 && pair[0] == b'c';
    }
    if n == 0 {
        return;
    }
    project_folded_latin_slice(&folded[..n], has_umlaut, out);
}

fn project_folded_latin_slice(bytes: &[u8], has_umlaut: bool, out: &mut PhoneticSkeletonBuf) {
    let n = bytes.len();
    let mut i = 0usize;
    while i < n {
        let rem = &bytes[i..];

        // 4-byte patterns: "-tion" / "-sion" -> "sn"; Greek "-ithm" / "-ythm" -> "sm"
        if rem.len() >= 4 {
            if rem.starts_with(b"tion") || rem.starts_with(b"sion") {
                out.push_dedup(b's');
                out.push_dedup(b'n');
                i += 4;
                continue;
            }
            if rem.starts_with(b"ithm") || rem.starts_with(b"ythm") {
                out.push_dedup(b's');
                out.push_dedup(b'm');
                i += 4;
                continue;
            }
        }
        // 3-byte patterns: "-itm" / "-ytm" (Romance/Germanic Greek loanwords e.g. algoritmo) -> "sm", "tch" -> "s"
        if rem.len() >= 3 {
            if rem.starts_with(b"itm") || rem.starts_with(b"ytm") {
                out.push_dedup(b's');
                out.push_dedup(b'm');
                i += 3;
                continue;
            }
            if rem.starts_with(b"tch") {
                out.push_dedup(b's');
                i += 3;
                continue;
            }
        }
        // 2-byte digraphs
        if rem.len() >= 2 {
            if rem.starts_with(b"ch") {
                // German *Ich-Laut* [ç] -> 'h' (e.g. München -> mnhn, Zürich -> srh);
                // Greek technical stems (arch, tech, mech, chron, chrom, schem) -> 'k';
                // otherwise palato-alveolar [tʃ] -> 's'.
                let prev = if i > 0 { bytes[i - 1] } else { 0 };
                if has_umlaut && matches!(prev, b'i' | b'e' | b'n' | b'r' | b'l') {
                    out.push_dedup(b'h');
                } else if bytes.starts_with(b"arch")
                    || bytes.starts_with(b"tech")
                    || bytes.starts_with(b"mech")
                    || bytes.starts_with(b"chron")
                    || bytes.starts_with(b"chrom")
                    || bytes.starts_with(b"schem")
                {
                    out.push_dedup(b'k');
                } else {
                    out.push_dedup(b's');
                }
                i += 2;
                continue;
            }
            if rem.starts_with(b"sh") || rem.starts_with(b"th") || rem.starts_with(b"dg") {
                out.push_dedup(b's');
                i += 2;
                continue;
            }
            if rem.starts_with(b"ph") {
                out.push_dedup(b'b');
                i += 2;
                continue;
            }
            if rem.starts_with(b"ck") || rem.starts_with(b"qu") {
                out.push_dedup(b'k');
                i += 2;
                continue;
            }
        }

        let b = bytes[i];
        if is_ascii_vowel(b) {
            i += 1;
            continue;
        }

        match b {
            b'b' | b'p' | b'f' | b'v' => out.push_dedup(b'b'),
            b'k' | b'q' => out.push_dedup(b'k'),
            b'c' => {
                let nxt = if i + 1 < n { bytes[i + 1] } else { 0 };
                if matches!(nxt, b'e' | b'i' | b'y') {
                    out.push_dedup(b's');
                } else {
                    out.push_dedup(b'k');
                }
            }
            b'g' => {
                // Word-final `-ge` (`package`, `storage`) or `gi`+vowel (`region`) -> soft sibilant 's';
                // otherwise velar 'k' (`algorithm`, `graph`, `program`, `git`, `target`, `login`).
                let rem_after = &bytes[i + 1..];
                let soft_ge_end = rem_after == b"e" && i >= 2;
                let soft_gio = rem_after.len() >= 2
                    && rem_after[0] == b'i'
                    && matches!(rem_after[1], b'o' | b'a' | b'u');
                if soft_ge_end || soft_gio {
                    out.push_dedup(b's');
                } else {
                    out.push_dedup(b'k');
                }
            }
            b'd' | b't' => out.push_dedup(b't'),
            b's' | b'z' | b'j' => out.push_dedup(b's'),
            b'x' => {
                out.push_dedup(b'k');
                out.push_dedup(b's');
            }
            b'm' => out.push_dedup(b'm'),
            b'n' => out.push_dedup(b'n'),
            b'l' => out.push_dedup(b'r'),
            b'r' => {
                // Non-rhotic coda suppression: post-vocalic `r` not followed by a vowel is absorbed
                // into vowel length in Katakana/Hangul loanwords (`kernel` -> `knr`, `filter` -> `brt`,
                // `transistor` -> `trnst`, `Berlin` -> `brn`), while prevocalic and onset `r` is kept
                // (`algorithm` -> `rkrsm`, `protocol` -> `brtkr`, `program` -> `brkrm`, `Zürich` -> `srh`).
                let prev_v = i > 0 && is_ascii_vowel(bytes[i - 1]);
                let next_v = i + 1 < n && is_ascii_vowel(bytes[i + 1]);
                if !(prev_v && !next_v) {
                    out.push_dedup(b'r');
                }
            }
            b'h' if i + 1 < n && is_ascii_vowel(bytes[i + 1]) => {
                out.push_dedup(b'h');
            }
            _ => {}
        }
        i += 1;
    }
}

// ============================================================================
// 3. Cyrillic Phonetic Projection (`U+0400..=U+04FF` via 64-entry Constant Table)
// ============================================================================

/// Maps any Cyrillic codepoint in `U+0400..=U+04FF` to its coarse phoneme byte via
/// [`CYRILLIC_SOUND_TABLE_64`].
#[inline]
pub const fn cyrillic_char_phoneme(c: char) -> u8 {
    let cp = c as u32;
    if cp >= 0x0410 && cp <= 0x044F {
        return CYRILLIC_SOUND_TABLE_64[(cp - 0x0410) as usize];
    }
    // Fold extended Cyrillic pre/post subranges (U+0400..=U+040F, U+0450..=U+04FF)
    // onto their canonical index in the 64-entry constant sound table.
    let idx: usize = match cp {
        // Ѐ/ѐ, Ё/ё, Є/є -> Е (5)
        0x0400 | 0x0401 | 0x0404 | 0x0450 | 0x0451 | 0x0454 => 5,
        // Ђ/ђ, Ћ/ћ, Ҵ/ҵ, Ҷ/ҷ, Ҹ/ҹ, Ҽ/ҽ, Ҿ/ҿ, Ӌ/ӌ, Ӵ/ӵ -> Ч/Ц (23 -> b's')
        0x0402
        | 0x040B
        | 0x0452
        | 0x045B
        | 0x04B4..=0x04B9
        | 0x04BC..=0x04BF
        | 0x04CB..=0x04CC
        | 0x04F4..=0x04F5 => 23,
        // Ѓ/ѓ, Ќ/ќ, Ҁ/ҁ, Ґ/ґ, Ғ/ғ, Ҕ/ҕ, Қ/қ, Ҝ/ҝ, Ҟ/ҟ, Ҡ/ҡ, Ӄ/ӄ, Ӷ/ӷ, Ӻ/ӻ -> Г/К (10 -> b'k')
        0x0403
        | 0x040C
        | 0x0453
        | 0x045C
        | 0x0480..=0x0481
        | 0x0490..=0x0495
        | 0x049A..=0x04A1
        | 0x04C3..=0x04C4
        | 0x04F6..=0x04F7
        | 0x04FA..=0x04FB => 10,
        // Ѕ/ѕ, Џ/џ, Ѯ/ѯ, Җ/җ, Ҙ/ҙ, Ҫ/ҫ (Bashkir/Chuvash), Ӂ/ӂ (Moldovan), Ӝ/ӝ, Ӟ/ӟ, Ӡ/ӡ -> З/Ж/С (7 -> b's')
        0x0405
        | 0x040F
        | 0x0455
        | 0x045F
        | 0x046E..=0x046F
        | 0x0496..=0x0499
        | 0x04AA..=0x04AB
        | 0x04C1..=0x04C2
        | 0x04DC..=0x04E1 => 7,
        // І/і, Ї/ї, Ј/ј, Ѝ/ѝ, Ҋ/ҋ -> И (8 -> 0)
        0x0406..=0x0408 | 0x040D | 0x0456..=0x0458 | 0x045D | 0x048A..=0x048B => 8,
        // Љ/љ, Ӆ/ӆ -> Л (11 -> b'r')
        0x0409 | 0x0459 | 0x04C5..=0x04C6 => 11,
        // Ҏ/ҏ -> Р (16 -> b'r')
        0x048E..=0x048F => 16,
        // Ӎ/ӎ -> М (12 -> b'm')
        0x04CD..=0x04CE => 12,
        // Њ/њ, Ң/ң, Ҥ/ҥ, Ӈ/ӈ, Ӊ/ӊ -> Н (13 -> b'n')
        0x040A | 0x045A | 0x04A2..=0x04A5 | 0x04C7..=0x04CA => 13,
        // Ў/ў, Ѱ/ѱ, Ѳ/ѳ, Ҧ/ҧ -> В/П/Ф (2 -> b'b')
        0x040E | 0x045E | 0x0470..=0x0473 | 0x04A6..=0x04A7 => 2,
        // Ҭ/ҭ -> Т (18 -> b't')
        0x04AC..=0x04AD => 18,
        // Ү/ү, Ұ/ұ -> У (19 -> 0)
        0x04AE..=0x04B1 => 19,
        // Ҳ/ҳ, Һ/һ, Ӽ/ӽ, Ӿ/ӿ -> Х (21 -> b'h')
        0x04B2..=0x04B3 | 0x04BA..=0x04BB | 0x04FC..=0x04FF => 21,
        _ => return 0,
    };
    CYRILLIC_SOUND_TABLE_64[idx]
}

fn project_cyrillic_word(word: &str, out: &mut PhoneticSkeletonBuf) {
    let mut chars = ['\0'; 64];
    let mut len = 0usize;
    for ch in word.chars() {
        if ch == '\u{0306}' && len > 0 {
            // Recompose NFD breve on Cyrillic `У/у` -> `Ў/ў` (`b'b'`) and `Ж/ж` -> `Ӂ/ӂ` (`b's'`).
            match chars[len - 1] {
                'У' => chars[len - 1] = 'Ў',
                'у' => chars[len - 1] = 'ў',
                'Ж' => chars[len - 1] = 'Ӂ',
                'ж' => chars[len - 1] = 'ӂ',
                _ => {}
            }
            continue;
        }
        if (0x0400..=0x04FF).contains(&(ch as u32)) && len < chars.len() {
            chars[len] = ch;
            len += 1;
        }
    }
    let mut i = 0usize;
    while i < len {
        // Greek `-итм` / `-ИТМ` cluster (e.g. `алгоритм`, `ритм`) assimilates coronal `т` -> `s` before `м`.
        if i + 2 < len
            && matches!(chars[i], 'и' | 'И' | 'ы' | 'Ы')
            && matches!(chars[i + 1], 'т' | 'Т')
            && matches!(chars[i + 2], 'м' | 'М')
        {
            out.push_dedup(b's');
            out.push_dedup(b'm');
            i += 3;
            continue;
        }
        out.push_dedup(cyrillic_char_phoneme(chars[i]));
        i += 1;
    }
}

// ============================================================================
// 4. Hangul Arithmetic Jamo Decomposition (`U+AC00..=U+D7A3`, NFD `U+1100..=U+11FF`)
// ============================================================================

/// Arithmetic decomposition of a precomposed Hangul syllable `U+AC00..=U+D7A3`
/// into `(initial_index: 0..19, medial_index: 0..21, final_index: 0..28)`.
#[inline]
pub const fn decompose_hangul_syllable(ch: char) -> Option<(u8, u8, u8)> {
    let cp = ch as u32;
    if cp < 0xAC00 || cp > 0xD7A3 {
        return None;
    }
    let offset = cp - 0xAC00;
    let initial = (offset / 588) as u8;
    let medial = ((offset % 588) / 28) as u8;
    let final_jamo = (offset % 28) as u8;
    Some((initial, medial, final_jamo))
}

fn project_hangul_word(word: &str, out: &mut PhoneticSkeletonBuf) {
    for ch in word.chars() {
        let cp = ch as u32;
        if let Some((init, _med, fin)) = decompose_hangul_syllable(ch) {
            out.push_dedup(HANGUL_INITIAL_TABLE[init as usize]);
            let fin_pair = HANGUL_FINAL_TABLE[fin as usize];
            out.push_dedup(fin_pair[0]);
            out.push_dedup(fin_pair[1]);
        } else if (0x1100..=0x1112).contains(&cp) {
            // NFD conjoining Hangul Choseong (initial Jamo).
            out.push_dedup(HANGUL_INITIAL_TABLE[(cp - 0x1100) as usize]);
        } else if (0x11A8..=0x11C2).contains(&cp) {
            // NFD conjoining Hangul Jongseong (final batchim Jamo).
            let fin_pair = HANGUL_FINAL_TABLE[(cp - 0x11A7) as usize];
            out.push_dedup(fin_pair[0]);
            out.push_dedup(fin_pair[1]);
        } else {
            // Standalone compatibility Jamo (`ㄱ..ㅎ` U+3131..=U+314E)
            let ph = match ch {
                'ㄱ' | 'ㄲ' | 'ㅋ' => b'k',
                'ㄴ' => b'n',
                'ㄷ' | 'ㄸ' | 'ㅌ' => b't',
                'ㄹ' => b'r',
                'ㅁ' => b'm',
                'ㅂ' | 'ㅃ' | 'ㅍ' => b'b',
                'ㅅ' | 'ㅆ' | 'ㅈ' | 'ㅉ' | 'ㅊ' => b's',
                'ㅎ' => b'h',
                _ => 0,
            };
            out.push_dedup(ph);
        }
    }
}

#[inline]
fn dispatch_script_run(script: PhoneticScript, slice: &str, out: &mut PhoneticSkeletonBuf) {
    match script {
        PhoneticScript::Latin => project_latin_word(slice, out),
        PhoneticScript::Katakana => project_katakana_word(slice, out),
        PhoneticScript::Cyrillic => project_cyrillic_word(slice, out),
        PhoneticScript::Hangul => project_hangul_word(slice, out),
        PhoneticScript::Mixed => {}
    }
}

fn project_mixed_word(word: &str, out: &mut PhoneticSkeletonBuf) {
    // Partition `word` into contiguous per-script `&str` slices (zero heap allocation),
    // keeping combining diacritics (`U+0300..=U+036F`, `U+3099`, `U+309A`) and halfwidth
    // dakuten/handakuten (`U+FF9E`, `U+FF9F`) attached to their preceding base run so
    // NFC, NFD, and NFKC/halfwidth mixed-script words produce identical skeletons.
    let mut run_script: Option<PhoneticScript> = None;
    let mut run_start = 0usize;

    for (byte_idx, ch) in word.char_indices() {
        if is_combining_mark(ch) {
            continue;
        }
        match classify_single_char_script(ch) {
            Some(sc) => match run_script {
                None => {
                    run_script = Some(sc);
                    run_start = byte_idx;
                }
                Some(prev) if prev == sc => {}
                Some(prev) => {
                    dispatch_script_run(prev, &word[run_start..byte_idx], out);
                    run_script = Some(sc);
                    run_start = byte_idx;
                }
            },
            None => {
                if let Some(prev) = run_script.take() {
                    dispatch_script_run(prev, &word[run_start..byte_idx], out);
                }
            }
        }
    }
    if let Some(prev) = run_script {
        dispatch_script_run(prev, &word[run_start..], out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn four_script_convergence_for_algorithm_and_cognates() {
        let cases: &[(&str, [&str; 4])] = &[
            ("rkrsm", ["アルゴリズム", "algorithm", "алгоритм", "알고리즘"]),
            ("brtkr", ["プロトコル", "protocol", "протокол", "프로토콜"]),
            ("brn", ["ベルリン", "Berlin", "Берлин", "베를린"]),
            ("tkn", ["トークン", "token", "токен", "토큰"]),
            ("stm", ["システム", "system", "система", "시스템"]),
            ("krnk", ["クリニック", "clinic", "клиника", "클리닉"]),
            ("brkrm", ["プログラム", "program", "программа", "프로그램"]),
            ("mtrks", ["マトリックス", "matrix", "матрикс", "매트릭스"]),
            ("krb", ["グラフ", "graph", "граф", "그래프"]),
            ("mnhn", ["ミュンヘン", "München", "Мюнхен", "뮌헨"]),
            ("srh", ["チューリッヒ", "Zürich", "Цюрих", "취리히"]),
        ];

        for (expected_str, quad) in cases {
            let base_u64 = universal_phonetic_skeleton(quad[0])
                .unwrap_or_else(|| panic!("expected Some(u64) for {}", quad[0]));
            for &word in quad {
                let sk_str = universal_phonetic_skeleton_str(word);
                assert_eq!(
                    sk_str.as_deref(),
                    Some(*expected_str),
                    "mismatch on {word}: got {sk_str:?}, expected {expected_str}"
                );
                assert_eq!(
                    universal_phonetic_skeleton(word),
                    Some(base_u64),
                    "u64 skeleton code mismatch for {word}"
                );
            }
        }
    }

    #[test]
    fn min_three_phoneme_guard_blocks_short_tokens_and_acronyms() {
        for short_or_acronym in [
            "a", "to", "go", "is", "AI", "API", "SQL", "JWT", "TLS", "HTTP", "キー", "キャッシュ",
            "코드", "키", "он", "да",
        ] {
            assert_eq!(
                universal_phonetic_skeleton(short_or_acronym),
                None,
                "3-phoneme guard should reject short/acronym token {short_or_acronym:?}"
            );
        }
    }

    #[test]
    fn nfc_nfd_halfwidth_parity_for_french_cedilla_extended_cyrillic_katakana_va_and_mixed_words() {
        // 1. French cedilla (`François` vs NFD `Franc\u{0327}ois` -> `"brns"`):
        assert_eq!(
            universal_phonetic_skeleton_str("François").as_deref(),
            Some("brns")
        );
        assert_eq!(
            universal_phonetic_skeleton("Franc\u{0327}ois"),
            universal_phonetic_skeleton("François")
        );
        assert_eq!(
            universal_phonetic_skeleton("C\u{030C}apek"),
            universal_phonetic_skeleton("Čapek")
        );

        // 2. Extended Cyrillic Bashkir `Аҫҡын` == Russian `Аскино` (`"skn"`), plus `Ӂ/ӂ` & `Ў/ў` NFD parity:
        assert_eq!(
            universal_phonetic_skeleton_str("Аҫҡын").as_deref(),
            Some("skn")
        );
        assert_eq!(
            universal_phonetic_skeleton("Аҫҡын"),
            universal_phonetic_skeleton("Аскино")
        );
        assert_eq!(cyrillic_char_phoneme('Ҫ'), b's');
        assert_eq!(cyrillic_char_phoneme('ҫ'), b's');
        assert_eq!(cyrillic_char_phoneme('Ӂ'), b's');
        assert_eq!(cyrillic_char_phoneme('ӂ'), b's');
        assert_eq!(
            universal_phonetic_skeleton("ӂемчуг"),
            universal_phonetic_skeleton("ж\u{0306}емчуг")
        );
        assert_eq!(
            universal_phonetic_skeleton("Ўзбекистон"),
            universal_phonetic_skeleton("У\u{0306}збекистон")
        );

        // 3. Mixed-script Latin+Katakana NFC / NFD / halfwidth dakuten & handakuten parity:
        assert_eq!(universal_phonetic_skeleton("Webページ"), None);
        assert_eq!(universal_phonetic_skeleton("Webヘ\u{309A}ーシ\u{3099}"), None);
        assert_eq!(universal_phonetic_skeleton("Webﾍﾟｰｼﾞ"), None);

        let web_srv = universal_phonetic_skeleton("Webサーバー");
        assert_eq!(
            universal_phonetic_skeleton_str("Webサーバー").as_deref(),
            Some("bsb")
        );
        assert_eq!(universal_phonetic_skeleton("Webサーハ\u{3099}ー"), web_srv);
        assert_eq!(universal_phonetic_skeleton("Webｻｰﾊﾞｰ"), web_srv);
        assert_eq!(
            universal_phonetic_skeleton("Franc\u{0327}oisアルコ\u{3099}リス\u{3099}ム"),
            universal_phonetic_skeleton("Françoisアルゴリズム")
        );

        // 4. Voiced Wa-row Katakana (`ヷ/ヸ/ヹ/ヺ` vs NFD `ワ\u{3099}`..`ヲ\u{3099}`):
        assert_eq!(
            universal_phonetic_skeleton_str("ヷイオリン").as_deref(),
            Some("brn")
        );
        assert_eq!(
            universal_phonetic_skeleton("ワ\u{3099}イオリン"),
            universal_phonetic_skeleton("ヷイオリン")
        );
        assert_eq!(
            universal_phonetic_skeleton("ﾜﾞｲｵﾘﾝ"),
            universal_phonetic_skeleton("ヷイオリン")
        );
        for (pre, base) in [('ヷ', 'ワ'), ('ヸ', 'ヰ'), ('ヹ', 'ヱ'), ('ヺ', 'ヲ')] {
            let nfc = format!("{pre}イオリン");
            let nfd = format!("{base}\u{3099}イオリン");
            assert_eq!(universal_phonetic_skeleton(&nfd), universal_phonetic_skeleton(&nfc));
        }

        // 5. NFD conjoining Hangul Jamo (`알고리즘` decomposed -> `"rkrsm"`):
        assert_eq!(
            universal_phonetic_skeleton("\u{110B}\u{1161}\u{11AF}\u{1100}\u{1169}\u{1105}\u{1175}\u{110C}\u{1173}\u{11B7}"),
            universal_phonetic_skeleton("알고리즘")
        );
    }
}
