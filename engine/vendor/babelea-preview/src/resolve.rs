//! Deterministic date resolution at the ingest boundary.
//!
//! Absolute date expressions (ISO, `YYYY/MM/DD`, `YYYY年M月D日`,
//! `Dec 9, 2026`, and the canonical `2026, Dec 9` produced by
//! [`crate::normalize`]) and relative expressions (今日/昨日/明日/一昨日/
//! 明後日/先週/先月/去年/来年/N日前/N日後, today/yesterday/tomorrow) are
//! resolved to absolute [`Day`] values against a base day. Relative
//! dates never enter the store unresolved.
//!
//! Calendar arithmetic uses Howard Hinnant's days-from-civil algorithm,
//! so results are exact for any proleptic Gregorian date.

use crate::fact::Day;

/// Days from the civil date (Hinnant's algorithm). 1970-01-01 is 0.
pub fn days_from_civil(y: i64, m: u32, d: u32) -> Day {
    let y_adj = if m <= 2 { y - 1 } else { y };
    let era = if y_adj >= 0 { y_adj } else { y_adj - 399 } / 400;
    let yoe = y_adj - era * 400; // [0, 399]
    let mp = ((m + 9) % 12) as i64; // [0, 11]
    let doy = (153 * mp + 2) / 5 + d as i64 - 1; // [0, 365]
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy; // [0, 146096]
    era * 146_097 + doe - 719_468
}

/// Inverse of [`days_from_civil`]: day number -> (year, month, day).
pub fn civil_from_days(z: Day) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = z - era * 146_097; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = doy - (153 * mp + 2) / 5 + 1; // [1, 31]
    let m = if mp < 10 { mp + 3 } else { mp - 9 }; // [1, 12]
    (if m <= 2 { y + 1 } else { y }, m as u32, d as u32)
}

fn is_leap(y: i64) -> bool {
    (y % 4 == 0 && y % 100 != 0) || y % 400 == 0
}

fn days_in_month(y: i64, m: u32) -> u32 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => {
            if is_leap(y) {
                29
            } else {
                28
            }
        }
        _ => 0,
    }
}

pub(crate) fn valid_ymd(y: i64, m: u32, d: u32) -> Option<Day> {
    if !(1..=12).contains(&m) || d == 0 || d > days_in_month(y, m) {
        return None;
    }
    Some(days_from_civil(y, m, d))
}

/// Shift a day by whole months, clamping the day of month
/// (e.g. Mar 31 - 1 month = Feb 28/29). Draft rule for 先月/来月.
pub(crate) fn shift_months(base: Day, months: i64) -> Day {
    let (y, m, d) = civil_from_days(base);
    let total = y * 12 + (m as i64 - 1) + months;
    let ny = total.div_euclid(12);
    let nm = (total.rem_euclid(12) + 1) as u32;
    let nd = d.min(days_in_month(ny, nm));
    days_from_civil(ny, nm, nd)
}

/// Shift a day by whole years, clamping Feb 29 to Feb 28. Draft rule
/// for 去年/来年.
pub(crate) fn shift_years(base: Day, years: i64) -> Day {
    let (y, m, d) = civil_from_days(base);
    let ny = y + years;
    let nd = d.min(days_in_month(ny, m));
    days_from_civil(ny, m, nd)
}

/// Month names (abbreviation, full name), January first.
const MONTHS: [(&str, &str); 12] = [
    ("Jan", "January"),
    ("Feb", "February"),
    ("Mar", "March"),
    ("Apr", "April"),
    ("May", "May"),
    ("Jun", "June"),
    ("Jul", "July"),
    ("Aug", "August"),
    ("Sep", "September"),
    ("Oct", "October"),
    ("Nov", "November"),
    ("Dec", "December"),
];

/// Three-letter month abbreviation for month `m` (1-based).
pub fn month_abbr(m: u32) -> &'static str {
    MONTHS[(m - 1) as usize].0
}

pub(crate) fn month_from_name(s: &str) -> Option<u32> {
    MONTHS
        .iter()
        .position(|(abbr, full)| *abbr == s || *full == s)
        .map(|i| i as u32 + 1)
}

/// A date expression found in text: byte span and resolved day.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DateMatch {
    pub start: usize,
    pub end: usize,
    pub day: Day,
}

/// Parse ASCII digits starting at byte `pos`. Returns (value, end).
fn parse_uint(text: &str, pos: usize) -> Option<(i64, usize)> {
    let bytes = text.as_bytes();
    let mut end = pos;
    while end < bytes.len() && bytes[end].is_ascii_digit() {
        end += 1;
    }
    if end == pos || end - pos > 10 {
        return None;
    }
    text[pos..end].parse::<i64>().ok().map(|v| (v, end))
}

fn starts_with_at(text: &str, pos: usize, pat: &str) -> bool {
    text[pos..].starts_with(pat)
}

fn valid_ymd_i64(year: i64, month: i64, day: i64) -> Option<Day> {
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    valid_ymd(year, month as u32, day as u32)
}

/// Try to match an absolute date at byte `pos`.
/// Returns (day, end) on success.
fn match_absolute_at(text: &str, pos: usize) -> Option<(Day, usize)> {
    let bytes = text.as_bytes();
    let prev_is_alnum = pos > 0 && bytes[pos - 1].is_ascii_alphanumeric();

    // Numeric forms: YYYY-MM-DD, YYYY/MM/DD, YYYY年M月D日.
    if !prev_is_alnum {
        if let Some((year, p1)) = parse_uint(text, pos) {
            if (1000..=9999).contains(&year) {
                for sep in ["-", "/"] {
                    if starts_with_at(text, p1, sep) {
                        if let Some((month, p2)) = parse_uint(text, p1 + 1) {
                            if starts_with_at(text, p2, sep) {
                                if let Some((day, p3)) = parse_uint(text, p2 + 1) {
                                    // Do not tear ISO-8601 timestamps like `2026-12-09T10:30:00Z`.
                                    let is_iso_timestamp = matches!(
                                        bytes.get(p3),
                                        Some(b'T' | b't')
                                    ) && bytes
                                        .get(p3 + 1)
                                        .is_some_and(|b| b.is_ascii_digit());
                                    let trailing_digit = bytes
                                        .get(p3)
                                        .is_some_and(|b| b.is_ascii_digit());
                                    if !is_iso_timestamp && !trailing_digit {
                                        if let Some(d) = valid_ymd_i64(year, month, day) {
                                            return Some((d, p3));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                // YYYY年M月D日
                if starts_with_at(text, p1, "年") {
                    if let Some((month, p2)) = parse_uint(text, p1 + "年".len()) {
                        if starts_with_at(text, p2, "月") {
                            if let Some((day, p3)) = parse_uint(text, p2 + "月".len()) {
                                if starts_with_at(text, p3, "日") {
                                    if let Some(d) = valid_ymd_i64(year, month, day) {
                                        return Some((d, p3 + "日".len()));
                                    }
                                }
                            }
                        }
                    }
                }
                // Canonical form produced by normalize: "YYYY, Mon D".
                if starts_with_at(text, p1, ", ") {
                    let rest = &text[p1 + 2..];
                    if let Some(sp) = rest.find(' ') {
                        if let Some(month) = month_from_name(&rest[..sp]) {
                            let day_pos = p1 + 2 + sp + 1;
                            if let Some((day, p2)) = parse_uint(text, day_pos) {
                                if let Some(d) = valid_ymd_i64(year, month as i64, day) {
                                    return Some((d, p2));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // English month-name forms: "Dec 9, 2026", "December 9 2026",
    // "9 Dec 2026". The month word must start at `pos`.
    if !prev_is_alnum {
        let rest = &text[pos..];
        let word_end = rest
            .find(|c: char| !c.is_ascii_alphabetic())
            .unwrap_or(rest.len());
        if word_end > 0 {
            if let Some(month) = month_from_name(&rest[..word_end]) {
                // "Mon D[,] YYYY"
                let mut p = pos + word_end;
                if bytes.get(p) == Some(&b' ') {
                    p += 1;
                    if let Some((day, p2)) = parse_uint(text, p) {
                        let mut p3 = p2;
                        if starts_with_at(text, p3, ",") {
                            p3 += 1;
                        }
                        if bytes.get(p3) == Some(&b' ') {
                            p3 += 1;
                            if let Some((year, p4)) = parse_uint(text, p3) {
                                if (1000..=9999).contains(&year) {
                                    if let Some(d) = valid_ymd_i64(year, month as i64, day) {
                                        return Some((d, p4));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        // "D Mon YYYY"
        if let Some((day, p1)) = parse_uint(text, pos) {
            if day <= 31 && bytes.get(p1) == Some(&b' ') {
                let rest2 = &text[p1 + 1..];
                let wend = rest2
                    .find(|c: char| !c.is_ascii_alphabetic())
                    .unwrap_or(rest2.len());
                if wend > 0 {
                    if let Some(month) = month_from_name(&rest2[..wend]) {
                        let mut p2 = p1 + 1 + wend;
                        if starts_with_at(text, p2, ",") {
                            p2 += 1;
                        }
                        if bytes.get(p2) == Some(&b' ') {
                            p2 += 1;
                            if let Some((year, p3)) = parse_uint(text, p2) {
                                if (1000..=9999).contains(&year) {
                                    if let Some(d) = valid_ymd_i64(year, month as i64, day) {
                                        return Some((d, p3));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    None
}

/// Try to match a relative date expression at byte `pos` against `base`.
/// Returns (day, end) on success.
fn match_relative_at(text: &str, pos: usize, base: Day) -> Option<(Day, usize)> {
    // Japanese fixed expressions, longest first so 一昨日 wins over 昨日.
    const FIXED: [(&str, i64); 5] = [
        ("一昨日", -2),
        ("明後日", 2),
        ("今日", 0),
        ("昨日", -1),
        ("明日", 1),
    ];
    for (pat, delta) in FIXED {
        if starts_with_at(text, pos, pat) {
            return Some((base + delta, pos + pat.len()));
        }
    }
    if starts_with_at(text, pos, "先週") {
        return Some((base - 7, pos + "先週".len()));
    }
    if starts_with_at(text, pos, "先月") {
        return Some((shift_months(base, -1), pos + "先月".len()));
    }
    if starts_with_at(text, pos, "去年") {
        return Some((shift_years(base, -1), pos + "去年".len()));
    }
    if starts_with_at(text, pos, "来年") {
        return Some((shift_years(base, 1), pos + "来年".len()));
    }
    // N日前 / N日後 (half- or full-width digits already normalized to
    // ASCII by the caller when going through normalize; parse_uint only
    // accepts ASCII, which is the draft rule).
    if pos == 0 || !text.as_bytes()[pos - 1].is_ascii_digit() {
        if let Some((n, p1)) = parse_uint(text, pos) {
            if starts_with_at(text, p1, "日前") {
                return Some((base - n, p1 + "日前".len()));
            }
            if starts_with_at(text, p1, "日後") {
                return Some((base + n, p1 + "日後".len()));
            }
        }
    }
    // English fixed expressions, case-insensitive, word-bounded on BOTH sides.
    let bytes = text.as_bytes();
    let leading_ok = pos == 0 || !bytes[pos - 1].is_ascii_alphabetic();
    if leading_ok {
        let rem = &bytes[pos..];
        for (pat, delta) in [
            (b"today".as_slice(), 0i64),
            (b"yesterday".as_slice(), -1),
            (b"tomorrow".as_slice(), 1),
        ] {
            if rem.len() >= pat.len() && rem[..pat.len()].eq_ignore_ascii_case(pat) {
                let after = pos + pat.len();
                let boundary_ok = bytes
                    .get(after)
                    .map(|b| !b.is_ascii_alphabetic())
                    .unwrap_or(true);
                if boundary_ok {
                    return Some((base + delta, after));
                }
            }
        }
    }
    None
}

/// Find all date expressions in `text`, resolved against `base`.
/// Matches are non-overlapping and in text order.
pub fn find_dates(text: &str, base: Day) -> Vec<DateMatch> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < text.len() {
        if !text.is_char_boundary(pos) {
            pos += 1;
            continue;
        }
        if let Some((day, end)) = match_absolute_at(text, pos) {
            out.push(DateMatch {
                start: pos,
                end,
                day,
            });
            pos = end;
            continue;
        }
        if let Some((day, end)) = match_relative_at(text, pos, base) {
            out.push(DateMatch {
                start: pos,
                end,
                day,
            });
            pos = end;
            continue;
        }
        // Advance one full char (Japanese text is multi-byte).
        pos += text[pos..].chars().next().map(|c| c.len_utf8()).unwrap_or(1);
    }
    out
}

/// Resolve a whole string that is exactly one date expression
/// (surrounding whitespace ignored).
pub fn resolve_date(text: &str, base: Day) -> Option<Day> {
    let t = text.trim();
    if t.is_empty() {
        return None;
    }
    if let Some((day, end)) = match_absolute_at(t, 0) {
        if end == t.len() {
            return Some(day);
        }
    }
    if let Some((day, end)) = match_relative_at(t, 0, base) {
        if end == t.len() {
            return Some(day);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn epoch_is_zero() {
        assert_eq!(days_from_civil(1970, 1, 1), 0);
        assert_eq!(civil_from_days(0), (1970, 1, 1));
    }

    #[test]
    fn known_day_2026_12_09() {
        // Independently computed: 56 years (14 leap days) to 2026-01-01
        // is 20454, plus 342 days to Dec 9 in a non-leap year.
        assert_eq!(days_from_civil(2026, 12, 9), 20_796);
        assert_eq!(civil_from_days(20_796), (2026, 12, 9));
    }

    #[test]
    fn civil_roundtrip() {
        for z in [-719_468, -1, 0, 1, 20_796, 100_000, 2_000_000] {
            let (y, m, d) = civil_from_days(z);
            assert_eq!(days_from_civil(y, m, d), z, "roundtrip failed for {z}");
        }
    }

    #[test]
    fn absolute_formats_agree() {
        let want = days_from_civil(2026, 12, 9);
        for s in [
            "2026-12-09",
            "2026/12/9",
            "2026年12月9日",
            "Dec 9, 2026",
            "December 9, 2026",
            "9 Dec 2026",
            "2026, Dec 9",
        ] {
            assert_eq!(resolve_date(s, 0), Some(want), "format {s}");
        }
    }

    #[test]
    fn invalid_dates_rejected() {
        assert_eq!(resolve_date("2026-13-01", 0), None);
        assert_eq!(resolve_date("2026-02-30", 0), None);
        assert_eq!(resolve_date("2023-02-29", 0), None);
        assert_eq!(resolve_date("2024-02-29", 0), Some(days_from_civil(2024, 2, 29)));
    }

    #[test]
    fn relative_roundtrip() {
        let base = days_from_civil(2026, 12, 9);
        assert_eq!(resolve_date("今日", base), Some(base));
        assert_eq!(resolve_date("昨日", base), Some(base - 1));
        assert_eq!(resolve_date("明日", base), Some(base + 1));
        assert_eq!(resolve_date("一昨日", base), Some(base - 2));
        assert_eq!(resolve_date("明後日", base), Some(base + 2));
        assert_eq!(resolve_date("先週", base), Some(base - 7));
        assert_eq!(resolve_date("3日前", base), Some(base - 3));
        assert_eq!(resolve_date("10日後", base), Some(base + 10));
        assert_eq!(resolve_date("today", base), Some(base));
        assert_eq!(resolve_date("Yesterday", base), Some(base - 1));
        assert_eq!(resolve_date("tomorrow", base), Some(base + 1));
        // Resolving back: base as seen from 昨日's perspective.
        let yesterday = base - 1;
        assert_eq!(resolve_date("明日", yesterday), Some(base));
        assert_eq!(resolve_date("一昨日", base + 2), Some(base));
    }

    #[test]
    fn relative_month_year_clamp() {
        // Mar 31 minus one month clamps to Feb 28 (2026 is not leap).
        let base = days_from_civil(2026, 3, 31);
        assert_eq!(
            resolve_date("先月", base),
            Some(days_from_civil(2026, 2, 28))
        );
        // Feb 29 minus one year clamps to Feb 28.
        let leap = days_from_civil(2024, 2, 29);
        assert_eq!(
            resolve_date("去年", leap),
            Some(days_from_civil(2023, 2, 28))
        );
        assert_eq!(
            resolve_date("来年", leap),
            Some(days_from_civil(2025, 2, 28))
        );
    }

    #[test]
    fn find_dates_in_text() {
        let base = days_from_civil(2026, 12, 9);
        let text = "会議は2026-12-10で、昨日は休みだった";
        let found = find_dates(text, base);
        assert_eq!(found.len(), 2);
        assert_eq!(found[0].day, days_from_civil(2026, 12, 10));
        assert_eq!(&text[found[0].start..found[0].end], "2026-12-10");
        assert_eq!(found[1].day, base - 1);
        assert_eq!(&text[found[1].start..found[1].end], "昨日");
    }

    #[test]
    fn issue_74_rejects_u32_truncation_in_absolute_dates() {
        // 4294967297 == 2^32 + 1, 4294967305 == 2^32 + 9; must not truncate to 2026-01-09.
        assert_eq!(resolve_date("2026-4294967297-4294967305", 0), None);
        assert_eq!(resolve_date("2026/4294967297/4294967305", 0), None);
        assert_eq!(resolve_date("2026年4294967297月4294967305日", 0), None);
        assert_eq!(resolve_date("2026, Jan 4294967305", 0), None);
        assert_eq!(resolve_date("Jan 4294967305, 2026", 0), None);
        assert!(find_dates("bad 2026-4294967297-4294967305 date", 0).is_empty());
    }

    #[test]
    fn issue_74_find_dates_linear_on_large_japanese_text() {
        let base = days_from_civil(2026, 12, 9);
        let mut big = "あいうえお漢字テスト文章".repeat(3000);
        big.push_str(" Yesterday ");
        big.push_str(&"かきくけこ".repeat(1000));
        let matches = find_dates(&big, base);
        assert_eq!(matches.len(), 1);
        assert_eq!(matches[0].day, base - 1);
    }
}
