//! Persistent zero-dependency JSON-RPC 2.0 / MCP stdio server (`babelea serve`).
//!
//! Keeps an [`OverlayEngine`] (`mmap` `.bpack` base + `.btomb` tombstones +
//! live delta layer) resident in memory so coding agents and harnesses can
//! trigger sub-millisecond queries, checkpoint repacks, live upserts,
//! tombstoning, and compaction over stdio with zero cold-start overhead.
//!
//! Supported JSON-RPC 2.0 methods:
//! - MCP lifecycle: `initialize`, `notifications/initialized`, `ping`,
//!   `tools/list`, `tools/call`
//! - Direct RPC shortcuts: `babelea/query`, `babelea/repack`,
//!   `babelea/upsert`, `babelea/tombstone`, `babelea/compact`, `babelea/stats`

use crate::memory::MemoryConfig;
use crate::neveremem::{
    apply_deterministic_decay, ingest_raw_text_to_repo, inject_within_budget_with_tokenizer,
    load_memory_repo, refresh_repository_index_after_decay, IngestOptions,
    DEFAULT_NEVEREMEM_BUDGET,
};
use crate::normalize::canonical_iso_date;
use crate::overlay::{OverlayEngine, OverlaySource};
use crate::pack::{
    assess_hit_confidence, gate_pack_text, PackConfidence, INSUFFICIENT_EVIDENCE_SENTINEL,
};
use crate::reasoning::{reason_over_pack, render_intrinsic_premise};
use crate::repack::{Checkpoint, RepackRequest};
use crate::serialize::split_pack_tokens_into_slots;
use crate::text_norm::DEFAULT_DEDUP_THRESHOLD;
use crate::tokenizer::Tokenizer;
use std::collections::BTreeMap;
use std::io::{self, BufRead, Write};
use std::path::Path;

// ---------------------------------------------------------------------------
// Minimal zero-dependency JSON value, parser, and serializer
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub enum JsonVal {
    Null,
    Bool(bool),
    UInt(u64),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(BTreeMap<String, JsonVal>),
}

impl JsonVal {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            JsonVal::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            JsonVal::UInt(u) => Some(*u),
            JsonVal::Num(n) if n.is_finite() && *n >= 0.0 && *n <= (u64::MAX as f64) => {
                Some(*n as u64)
            }
            JsonVal::Str(s) => s.parse::<u64>().ok(),
            _ => None,
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        self.as_u64().and_then(|v| usize::try_from(v).ok())
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            JsonVal::Num(n) if n.is_finite() => Some(*n),
            JsonVal::UInt(u) => Some(*u as f64),
            JsonVal::Str(s) => s.parse::<f64>().ok().filter(|n| n.is_finite()),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            JsonVal::Bool(b) => Some(*b),
            JsonVal::Str(s) if s.eq_ignore_ascii_case("true") => Some(true),
            JsonVal::Str(s) if s.eq_ignore_ascii_case("false") => Some(false),
            _ => None,
        }
    }

    pub fn as_obj(&self) -> Option<&BTreeMap<String, JsonVal>> {
        match self {
            JsonVal::Obj(m) => Some(m),
            _ => None,
        }
    }

    pub fn as_arr(&self) -> Option<&[JsonVal]> {
        match self {
            JsonVal::Arr(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn get(&self, key: &str) -> Option<&JsonVal> {
        self.as_obj()?.get(key)
    }

    pub fn to_json_string(&self) -> String {
        let mut out = String::new();
        self.write_json(&mut out);
        out
    }

    fn write_json(&self, out: &mut String) {
        match self {
            JsonVal::Null => out.push_str("null"),
            JsonVal::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            JsonVal::UInt(u) => out.push_str(&u.to_string()),
            JsonVal::Num(n) => {
                if n.is_finite() {
                    if n.fract() == 0.0 && n.abs() < 9_007_199_254_740_992.0 {
                        out.push_str(&format!("{}", *n as i64));
                    } else {
                        out.push_str(&format!("{n}"));
                    }
                } else {
                    out.push_str("null");
                }
            }
            JsonVal::Str(s) => write_json_str(s, out),
            JsonVal::Arr(arr) => {
                out.push('[');
                for (i, v) in arr.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    v.write_json(out);
                }
                out.push(']');
            }
            JsonVal::Obj(map) => {
                out.push('{');
                for (i, (k, v)) in map.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write_json_str(k, out);
                    out.push(':');
                    v.write_json(out);
                }
                out.push('}');
            }
        }
    }
}

fn write_json_str(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

const MAX_JSON_DEPTH: usize = 128;
const MAX_RPC_LINE_BYTES: usize = 16 * 1024 * 1024;
const MAX_TOP_K: usize = 4096;
const MAX_BUDGET_TOKENS: usize = 131_072;
const MAX_STR_LIST_ITEMS: usize = 256;
const MIN_UNIX_DAY: i64 = -3_652_425;
const MAX_UNIX_DAY: i64 = 3_652_425;
const MIN_SALIENCE: i32 = 1;
const MAX_SALIENCE: i32 = 5;

struct JsonParser<'a> {
    input: &'a str,
    bytes: &'a [u8],
    pos: usize,
    depth: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            input,
            bytes: input.as_bytes(),
            pos: 0,
            depth: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn parse_val(&mut self) -> Result<JsonVal, String> {
        let b = self.peek().ok_or_else(|| "unexpected EOF".to_string())?;
        match b {
            b'n' => self.parse_lit(b"null", JsonVal::Null),
            b't' => self.parse_lit(b"true", JsonVal::Bool(true)),
            b'f' => self.parse_lit(b"false", JsonVal::Bool(false)),
            b'"' => self.parse_str().map(JsonVal::Str),
            b'[' => self.parse_arr(),
            b'{' => self.parse_obj(),
            b'-' | b'0'..=b'9' => self.parse_num(),
            _ => Err(format!("unexpected byte '{}' at {}", b as char, self.pos)),
        }
    }

    fn parse_lit(&mut self, lit: &[u8], val: JsonVal) -> Result<JsonVal, String> {
        if self.bytes[self.pos..].starts_with(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(format!("invalid literal at {}", self.pos))
        }
    }

    fn parse_str(&mut self) -> Result<String, String> {
        if self.bytes.get(self.pos) != Some(&b'"') {
            return Err("expected '\"'".to_string());
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b < 0x20 {
                return Err(format!(
                    "unescaped control character 0x{b:02x} in string at {}",
                    self.pos
                ));
            }
            if b == b'\\' {
                self.pos += 1;
                if self.pos >= self.bytes.len() {
                    return Err("unterminated escape".to_string());
                }
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                return Err(format!(
                                    "unpaired high UTF-16 surrogate \\u{code:04x} at {}",
                                    self.pos
                                ));
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(format!(
                                    "invalid low UTF-16 surrogate \\u{low:04x} after \\u{code:04x}"
                                ));
                            }
                            let cp = 0x10000
                                + ((((code as u32) - 0xD800) << 10) | ((low as u32) - 0xDC00));
                            let ch = char::from_u32(cp)
                                .ok_or_else(|| "invalid Unicode scalar value".to_string())?;
                            out.push(ch);
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return Err(format!(
                                "unpaired low UTF-16 surrogate \\u{code:04x} at {}",
                                self.pos
                            ));
                        } else if let Some(ch) = char::from_u32(code as u32) {
                            out.push(ch);
                        } else {
                            return Err(format!("invalid Unicode escape \\u{code:04x}"));
                        }
                    }
                    other => return Err(format!("invalid escape \\{}", other as char)),
                }
            } else if b < 0x80 {
                // Fast-path contiguous ASCII span.
                let start = self.pos;
                self.pos += 1;
                while self.pos < self.bytes.len() {
                    let nb = self.bytes[self.pos];
                    if nb < 0x20 || nb == b'"' || nb == b'\\' || nb >= 0x80 {
                        break;
                    }
                    self.pos += 1;
                }
                out.push_str(&self.input[start..self.pos]);
            } else {
                // O(1) char decode directly from the validated &str slice.
                let ch = self.input[self.pos..]
                    .chars()
                    .next()
                    .ok_or_else(|| "EOF in string".to_string())?;
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err("unterminated string".to_string())
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.pos + 4 > self.bytes.len() {
            return Err("truncated \\uXXXX".to_string());
        }
        let slice = &self.bytes[self.pos..self.pos + 4];
        if !slice.iter().all(|b| b.is_ascii_hexdigit()) {
            return Err("invalid hex".to_string());
        }
        let s = std::str::from_utf8(slice).map_err(|_| "invalid hex".to_string())?;
        let val = u16::from_str_radix(s, 16).map_err(|_| "invalid hex".to_string())?;
        self.pos += 4;
        Ok(val)
    }

    fn parse_num(&mut self) -> Result<JsonVal, String> {
        let start = self.pos;
        if self.bytes.get(self.pos) == Some(&b'-') {
            self.pos += 1;
        }
        let int_start = self.pos;
        match self.bytes.get(self.pos) {
            Some(&b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                    self.pos += 1;
                }
            }
            _ => return Err(format!("invalid number at {start}")),
        }
        if self.pos == int_start {
            return Err(format!("invalid number at {start}"));
        }
        let mut is_float = false;
        if self.bytes.get(self.pos) == Some(&b'.') {
            is_float = true;
            self.pos += 1;
            let frac_start = self.pos;
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
            if self.pos == frac_start {
                return Err(format!("invalid fractional number at {start}"));
            }
        }
        if matches!(self.bytes.get(self.pos), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.bytes.get(self.pos), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
                self.pos += 1;
            }
            if self.pos == exp_start {
                return Err(format!("invalid exponent in number at {start}"));
            }
        }
        let s = &self.input[start..self.pos];
        if !is_float && !s.starts_with('-') {
            if let Ok(u) = s.parse::<u64>() {
                return Ok(JsonVal::UInt(u));
            }
        }
        let n: f64 = s.parse().map_err(|_| format!("invalid number '{s}'"))?;
        if !n.is_finite() {
            return Err(format!("non-finite number '{s}'"));
        }
        Ok(JsonVal::Num(n))
    }

    fn parse_arr(&mut self) -> Result<JsonVal, String> {
        self.depth += 1;
        if self.depth > MAX_JSON_DEPTH {
            return Err("JSON nesting depth limit exceeded".to_string());
        }
        self.pos += 1; // '['
        let mut items = Vec::new();
        let res = if self.peek() == Some(b']') {
            self.pos += 1;
            Ok(JsonVal::Arr(items))
        } else {
            loop {
                items.push(self.parse_val()?);
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b']') => {
                        self.pos += 1;
                        break Ok(JsonVal::Arr(items));
                    }
                    _ => break Err(format!("expected ',' or ']' at {}", self.pos)),
                }
            }
        };
        self.depth -= 1;
        res
    }

    fn parse_obj(&mut self) -> Result<JsonVal, String> {
        self.depth += 1;
        if self.depth > MAX_JSON_DEPTH {
            return Err("JSON nesting depth limit exceeded".to_string());
        }
        self.pos += 1; // '{'
        let mut map = BTreeMap::new();
        let res = if self.peek() == Some(b'}') {
            self.pos += 1;
            Ok(JsonVal::Obj(map))
        } else {
            loop {
                self.skip_ws();
                let k = self.parse_str()?;
                if self.peek() != Some(b':') {
                    break Err(format!("expected ':' at {}", self.pos));
                }
                self.pos += 1;
                let v = self.parse_val()?;
                map.insert(k, v);
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b'}') => {
                        self.pos += 1;
                        break Ok(JsonVal::Obj(map));
                    }
                    _ => break Err(format!("expected ',' or '}}' at {}", self.pos)),
                }
            }
        };
        self.depth -= 1;
        res
    }
}

pub fn parse_json(input: &str) -> Result<JsonVal, String> {
    let mut p = JsonParser::new(input);
    let val = p.parse_val()?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err(format!("trailing characters at byte {}", p.pos));
    }
    Ok(val)
}

fn obj(pairs: Vec<(&str, JsonVal)>) -> JsonVal {
    let mut m = BTreeMap::new();
    for (k, v) in pairs {
        m.insert(k.to_string(), v);
    }
    JsonVal::Obj(m)
}

fn str_list(val: Option<&JsonVal>) -> Vec<String> {
    val.and_then(JsonVal::as_arr)
        .map(|arr| {
            arr.iter()
                .take(MAX_STR_LIST_ITEMS)
                .filter_map(|v| v.as_str().map(str::to_string))
                .collect()
        })
        .unwrap_or_default()
}

fn parse_optional_day_arg(args: &JsonVal, field: &str) -> Result<Option<i64>, String> {
    let Some(val) = args.get(field) else {
        return Ok(None);
    };
    if matches!(val, JsonVal::Null) {
        return Ok(None);
    }
    let parsed = match val {
        JsonVal::UInt(u) => i64::try_from(*u).ok(),
        JsonVal::Num(n) if n.is_finite() && n.fract() == 0.0 => {
            if *n >= (MIN_UNIX_DAY as f64) && *n <= (MAX_UNIX_DAY as f64) {
                Some(*n as i64)
            } else {
                None
            }
        }
        JsonVal::Str(s) => s.trim().parse::<i64>().ok(),
        _ => None,
    };
    match parsed {
        Some(d) if (MIN_UNIX_DAY..=MAX_UNIX_DAY).contains(&d) => Ok(Some(d)),
        _ => Err(format!(
            "invalid '{field}': expected integer Unix day in {MIN_UNIX_DAY}..={MAX_UNIX_DAY}"
        )),
    }
}

fn parse_optional_salience_arg(args: &JsonVal, field: &str) -> Result<Option<i32>, String> {
    let Some(val) = args.get(field) else {
        return Ok(None);
    };
    if matches!(val, JsonVal::Null) {
        return Ok(None);
    }
    let parsed = match val {
        JsonVal::UInt(u) => i32::try_from(*u).ok(),
        JsonVal::Num(n) if n.is_finite() && n.fract() == 0.0 => {
            if *n >= (MIN_SALIENCE as f64) && *n <= (MAX_SALIENCE as f64) {
                Some(*n as i32)
            } else {
                None
            }
        }
        JsonVal::Str(s) => s.trim().parse::<i32>().ok(),
        _ => None,
    };
    match parsed {
        Some(v) if (MIN_SALIENCE..=MAX_SALIENCE).contains(&v) => Ok(Some(v)),
        _ => Err(format!(
            "invalid '{field}': expected integer in {MIN_SALIENCE}..={MAX_SALIENCE}"
        )),
    }
}

fn parse_fact_id_val(val: &JsonVal, field: &str) -> Result<u64, String> {
    match val {
        JsonVal::UInt(u) => Ok(*u),
        JsonVal::Str(s) => {
            if !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit()) {
                s.parse::<u64>()
                    .map_err(|_| format!("invalid 64-bit integer for '{field}'"))
            } else {
                Err(format!(
                    "invalid '{field}': expected unsigned 64-bit integer or decimal string"
                ))
            }
        }
        _ => Err(format!(
            "invalid '{field}': expected unsigned 64-bit integer or decimal string"
        )),
    }
}

fn parse_optional_fact_id_arg(
    args: &JsonVal,
    field: &str,
) -> Result<Option<u64>, String> {
    match args.get(field) {
        None | Some(JsonVal::Null) => Ok(None),
        Some(v) => parse_fact_id_val(v, field).map(Some),
    }
}

// ---------------------------------------------------------------------------
// JSON-RPC 2.0 / MCP request dispatcher
// ---------------------------------------------------------------------------

fn ok_response(id: JsonVal, result: JsonVal) -> JsonVal {
    obj(vec![
        ("jsonrpc", JsonVal::Str("2.0".to_string())),
        ("id", id),
        ("result", result),
    ])
}

fn err_response(id: JsonVal, code: i64, message: &str) -> JsonVal {
    obj(vec![
        ("jsonrpc", JsonVal::Str("2.0".to_string())),
        ("id", id),
        (
            "error",
            obj(vec![
                ("code", JsonVal::Num(code as f64)),
                ("message", JsonVal::Str(message.to_string())),
            ]),
        ),
    ])
}

fn tool_schema(
    name: &str,
    description: &str,
    props: Vec<(&str, &str, &str)>,
    required: &[&str],
) -> JsonVal {
    let mut prop_map = BTreeMap::new();
    for (pname, ptype, pdesc) in props {
        let mut fields = vec![
            ("type", JsonVal::Str(ptype.to_string())),
            ("description", JsonVal::Str(pdesc.to_string())),
        ];
        if ptype == "array" {
            fields.push((
                "items",
                obj(vec![("type", JsonVal::Str("string".to_string()))]),
            ));
        }
        prop_map.insert(pname.to_string(), obj(fields));
    }
    obj(vec![
        ("name", JsonVal::Str(name.to_string())),
        ("description", JsonVal::Str(description.to_string())),
        (
            "inputSchema",
            obj(vec![
                ("type", JsonVal::Str("object".to_string())),
                ("properties", JsonVal::Obj(prop_map)),
                (
                    "required",
                    JsonVal::Arr(required.iter().map(|s| JsonVal::Str((*s).to_string())).collect()),
                ),
            ]),
        ),
    ])
}

fn tools_list_result() -> JsonVal {
    obj(vec![(
        "tools",
        JsonVal::Arr(vec![
            tool_schema(
                "babelea_query",
                "Run deterministic Block-Max WAND + cross-script Katakana<->ASCII Metaphone + delta overlay retrieval over the resident .bpack (with optional 2-3 hop bridge expansion, conflict-safe DedupSignature, attribute/possessive U4 gate, non-shared slot output, and deterministic reasoning).",
                vec![
                    ("query", "string", "Search query text."),
                    ("top_k", "integer", "Max hits to return (default 16, max 4096)."),
                    ("budget_tokens", "integer", "Token budget for packed context (default 256, max 131072)."),
                    ("facet", "string", "Optional pack/facet name filter."),
                    ("anchors", "array", "Optional anchor phrases to boost during retrieval."),
                    ("multihop", "boolean", "Expand 2-3 hop directional entity bridges (RHS -> LHS) across .bpack + delta (default false, or true when 'reason' is true)."),
                    ("reason", "boolean", "Run deterministic v0.5.0 symbolic/multi-hop/multi-clause reasoning and possessive U4 audit over packed slots (default false)."),
                    ("dedup", "boolean", "Suppress near-duplicate paraphrases while preserving numeric and negation contrasts (default false)."),
                    ("dedup_threshold", "number", "Stem-overlap threshold for conflict-safe DedupSignature (0.5..1.0, default 0.88)."),
                    ("gate", "boolean", "Apply attribute & possessive U4 confidence gate ([EVIDENCE: INSUFFICIENT]) when ungrounded (default false)."),
                    ("emit_slots", "boolean", "Include token-space delimiter-split 'slots' array for non-shared reader contexts (default false)."),
                ],
                &["query"],
            ),
            tool_schema(
                "babelea_reason",
                "Retrieve (Block-Max WAND + zero-dict Katakana<->ASCII Metaphone + 2-3 hop RHS->LHS bridge expansion + conflict-safe DedupSignature) and execute deterministic v0.5.0 reasoning (2-3 hop chain synthesis, symbolic date/math operators, coordinated multi-clause pairing, and possessive target-attribute U4 abstention).",
                vec![
                    ("query", "string", "Question or task query text."),
                    ("top_k", "integer", "Max candidate hits after multi-hop expansion (default 24, max 4096)."),
                    ("budget_tokens", "integer", "Exact token budget for packed slots (default 256, max 131072)."),
                    ("facet", "string", "Optional pack/facet name filter."),
                    ("anchors", "array", "Optional anchor phrases to boost during retrieval."),
                    ("multihop", "boolean", "Enable 2-3 hop directional RHS->LHS bridge expansion (default true)."),
                    ("dedup", "boolean", "Enable conflict-safe DedupSignature near-duplicate suppression (default true)."),
                    ("dedup_threshold", "number", "Stem-overlap threshold for DedupSignature (0.5..1.0, default 0.88)."),
                    ("gate", "boolean", "Force strict abstention sentinel even when zero facts match (default false)."),
                ],
                &["query"],
            ),
            tool_schema(
                "babelea_repack",
                "Run a deterministic checkpoint repack (StageBoundary / TurnBoundary / OnError) over the 2-layer engine.",
                vec![
                    ("original_request", "string", "Original task prompt."),
                    ("state_texts", "array", "Current code, logs, or error strings."),
                    ("spec_texts", "array", "Optional spec source texts for anchor preservation."),
                    ("next_task", "string", "Optional next task item."),
                    ("checkpoint", "string", "StageBoundary | TurnBoundary | OnError."),
                    ("budget_tokens", "integer", "Exact token budget (default 256, max 131072)."),
                    ("top_k", "integer", "Candidate hit pool size (default 32, max 4096)."),
                    ("facet", "string", "Optional pack/facet name filter."),
                ],
                &["original_request"],
            ),
            tool_schema(
                "babelea_upsert",
                "Insert a live fact into the in-memory delta overlay (optionally superseding a base fact ID in .btomb).",
                vec![
                    ("text", "string", "Atomic fact text."),
                    ("pack", "string", "Pack/facet name (default 'live')."),
                    ("title", "string", "Optional fact title."),
                    ("supersede_fact_id", "string", "Optional 64-bit base FactId (decimal string; integer also accepted) to mark dead in .btomb."),
                    ("auto_supersede", "boolean", "Automatically supersede conflicting older facts in the same subject/predicate (default false)."),
                ],
                &["text"],
            ),
            tool_schema(
                "babelea_tombstone",
                "Mark a fact ID dead in .btomb (or remove it from the live delta layer).",
                vec![("fact_id", "string", "64-bit FactId to tombstone (decimal string; integer also accepted).")],
                &["fact_id"],
            ),
            tool_schema(
                "babelea_compact",
                "Compact base .bpack + live delta - tombstones into the server's bound .bpack file and hot-swap mmap.",
                vec![("out_path", "string", "Optional output .bpack path (defaults to the server's bound .bpack path; external path overrides are rejected).")],
                &[],
            ),
            tool_schema(
                "babelea_memory_append",
                "Append a conversational turn into the resident episodic MemoryIndex (persisted to .bwal if attached).",
                vec![
                    ("session_id", "string", "Conversation session identifier."),
                    ("turn_id", "string", "Unique turn identifier."),
                    ("day", "integer", "Unix day number (defaults to current UTC day)."),
                    ("text", "string", "Turn text (optional 'Speaker: body' prefix)."),
                ],
                &["session_id", "turn_id", "text"],
            ),
            tool_schema(
                "babelea_memory_pack",
                "Retrieve and pack conversational memory turns within an exact token budget.",
                vec![
                    ("query", "string", "Query text."),
                    ("query_day", "integer", "Optional Unix day anchor for relative dates."),
                    ("budget_tokens", "integer", "Exact token budget (default 500, max 131072)."),
                    ("max_excerpt_tokens", "integer", "Max tokens per turn excerpt (default 8)."),
                ],
                &["query"],
            ),
            tool_schema(
                "babelea_hybrid_pack",
                "Unified semantic (.bpack + delta) + episodic (MemoryIndex) pack within one exact token budget (with optional conflict-safe DedupSignature).",
                vec![
                    ("query", "string", "Query text."),
                    ("query_day", "integer", "Optional Unix day anchor."),
                    ("budget_tokens", "integer", "Total token budget (default 500, max 131072)."),
                    ("memory_ratio", "number", "Fraction of budget allocated to episodic memory (0.0..1.0, default 0.5)."),
                    ("facet", "string", "Optional pack/facet name filter."),
                    ("anchors", "array", "Optional anchor phrases to boost during retrieval."),
                    ("dedup", "boolean", "Suppress near-duplicate knowledge facts while preserving numeric and negation contrasts (default false)."),
                    ("dedup_threshold", "number", "Stem-overlap threshold for conflict-safe DedupSignature (0.5..1.0, default 0.88)."),
                ],
                &["query"],
            ),
            tool_schema(
                "babelea_neveremem_ingest",
                "Distill raw conversation turns or notes into a 3-layer Neveremem Markdown memory repo (<repo_dir>/entries/*.md) with zero LLM calls, additive [YYYY-MM-DD] relative-date grounding, duplicate confirmation, automatic surface->settled temporal supersession, 1-hop related linking, and INDEX.md/index.json rebuild.",
                vec![
                    ("text", "string", "Raw utterance, conversation turn, or note text to distill."),
                    ("repo_dir", "string", "Path to Neveremem repository directory (must match --mem-repo bound on babelea serve)."),
                    ("today", "string", "Reference ISO date YYYY-MM-DD for relative-date grounding (defaults to current UTC date)."),
                    ("subject", "string", "Optional subject override (self | counterpart | world | auto)."),
                    ("salience", "integer", "Optional salience override (1..5)."),
                    ("audience", "string", "Optional 'for' audience tag."),
                    ("force_core", "boolean", "Force entry depth to 'core' (locked environmental premise)."),
                    ("pin", "boolean", "Pin entry in the always-on layer."),
                ],
                &["text"],
            ),
            tool_schema(
                "babelea_neveremem_inject",
                "Retrieve and pack 3-layer Neveremem structural memories (core fused premise + relevant BM25/1-hop graph + pinned/intentions) under an exact token budget (default 100 tokens) with digit- and negation-safe deduplication and frontmatter stripping.",
                vec![
                    ("query", "string", "Query text for relevant memory selection."),
                    ("repo_dir", "string", "Path to Neveremem repository directory (must match --mem-repo bound on babelea serve)."),
                    ("budget_tokens", "integer", "Strict token budget (default 100, max 131072)."),
                    ("today", "string", "Optional ISO date YYYY-MM-DD for TTL filtering."),
                    ("audience", "string", "Optional 'for' audience filter."),
                    ("max_slots", "integer", "Max non-shared reader context slots to partition into (default 8)."),
                ],
                &["query"],
            ),
            tool_schema(
                "babelea_neveremem_decay",
                "Run deterministic Neveremem lifecycle maintenance (30d episode/surface->settled sinking, 90d fact decay, expired TTL and done/dropped archiving) and rebuild INDEX.md + index.json.",
                vec![
                    ("repo_dir", "string", "Path to Neveremem repository directory (must match --mem-repo bound on babelea serve)."),
                    ("today", "string", "Reference ISO date YYYY-MM-DD (defaults to current UTC date)."),
                ],
                &[],
            ),
            tool_schema(
                "babelea_session_turn",
                "Execute a stateful session turn combining a monotonically growing append-only Resident KV Prefix (preserving 100% LLM KV-cache reuse across topic switches) with an unlabeled first-person Epistemic Premise and natural U4 Known-Unknown memory boundaries.",
                vec![
                    ("query", "string", "User message or turn query text."),
                    ("session_id", "string", "Conversation session identifier (default 'default')."),
                    ("budget_tokens", "integer", "Total token budget across resident KV prefix + fleeting tail (default 256, max 131072)."),
                    ("resident_ratio", "number", "Fraction of budget reserved for permanent append-only KV anchors (0.1..0.85, default 0.55)."),
                    ("top_k", "integer", "Candidate pool size (default 24, max 4096)."),
                    ("pin_fact_id", "string", "Optional 64-bit FactId (decimal string; integer also accepted) to pin immediately into the session's monotonic resident KV prefix."),
                ],
                &["query"],
            ),
            tool_schema(
                "babelea_preconscious",
                "Sub-conscious stream & mid-thought delta repack: inspect live partial user keystrokes or model <think>/code generation tokens, detect newly surfaced symbols/entities, run 2-3 hop + cross-script recall, and return ONLY unseen delta memories as unlabeled intrinsic prose.",
                vec![
                    ("stream_text", "string", "Live input chunk, mid-generation thought stream, or partial code fragment."),
                    ("session_id", "string", "Conversation session identifier (default 'default')."),
                    ("task_context", "string", "Optional original task prompt for disambiguation."),
                    ("budget_tokens", "integer", "Delta token budget for newly surfaced facts (default 128, max 131072)."),
                    ("top_k", "integer", "Candidate pool size (default 16, max 4096)."),
                ],
                &["stream_text"],
            ),
            tool_schema(
                "babelea_stigmergy",
                "Multi-Wave Stigmergic Blackboard associative recall across mounted .bpack shards (Memory -> Code -> Knowledge) and domains, posting Wave-1 callees/identifiers/RHS entities onto a shared blackboard to wake dormant downstream shards.",
                vec![
                    ("query", "string", "Query text."),
                    ("budget_tokens", "integer", "Exact token budget (default 256, max 131072)."),
                    ("top_k", "integer", "Max candidate pool per wave (default 24, max 4096)."),
                    ("max_waves", "integer", "Maximum Stigmergic relay waves (1..5, default 3)."),
                    ("anchors", "array", "Optional anchor phrases to seed Wave-1 retrieval."),
                ],
                &["query"],
            ),
            tool_schema(
                "babelea_stats",
                "Return base/delta/tombstone/memory counts for the resident engine.",
                vec![],
                &[],
            ),
        ]),
    )])
}

#[derive(Debug)]
enum DispatchError {
    UnknownTool(String),
    InvalidParams(String),
}

impl DispatchError {
    fn into_message(self) -> String {
        match self {
            DispatchError::UnknownTool(s) | DispatchError::InvalidParams(s) => s,
        }
    }
}

impl From<String> for DispatchError {
    fn from(s: String) -> Self {
        DispatchError::InvalidParams(s)
    }
}

/// Resolve an optional `"facet"` filter argument fail-closed:
/// - omitted / `null` / empty string `""` => `Ok(None)` (unfiltered)
/// - known non-empty facet name => `Ok(Some(mask))`
/// - unknown or uncompacted non-empty facet name => `Ok(Some(0))` (fail-closed: 0 hits)
/// - non-string JSON value => `Err(DispatchError::InvalidParams(...))`
fn resolve_facet_mask(engine: &OverlayEngine, args: &JsonVal) -> Result<Option<u64>, DispatchError> {
    match args.get("facet") {
        None | Some(JsonVal::Null) => Ok(None),
        Some(JsonVal::Str(f)) if f.is_empty() => Ok(None),
        Some(JsonVal::Str(f)) => Ok(Some(engine.facet_mask_for_pack(f).unwrap_or(0))),
        Some(_) => Err(DispatchError::InvalidParams(
            "optional field 'facet' must be a string".to_string(),
        )),
    }
}

fn dispatch_tool<T: Tokenizer>(
    engine: &mut OverlayEngine,
    tokenizer: &T,
    tool_name: &str,
    args: &JsonVal,
) -> Result<JsonVal, DispatchError> {
    let _ = engine.sync_external_changes(tokenizer);
    match tool_name {
        "babelea_query" | "babelea/query" => {
            let query = args
                .get("query")
                .and_then(JsonVal::as_str)
                .ok_or_else(|| "missing required string 'query'".to_string())?;
            let top_k = args
                .get("top_k")
                .and_then(JsonVal::as_usize)
                .unwrap_or(16)
                .min(MAX_TOP_K);
            let budget = args
                .get("budget_tokens")
                .and_then(JsonVal::as_usize)
                .unwrap_or(256)
                .min(MAX_BUDGET_TOKENS);
            let facet_mask = resolve_facet_mask(engine, args)?;
            let anchors = str_list(args.get("anchors"));

            let reason = args.get("reason").and_then(JsonVal::as_bool).unwrap_or(false);
            let multihop = args
                .get("multihop")
                .and_then(JsonVal::as_bool)
                .unwrap_or(reason);
            let dedup = args.get("dedup").and_then(JsonVal::as_bool).unwrap_or(false);
            let dedup_threshold = args
                .get("dedup_threshold")
                .and_then(JsonVal::as_f64)
                .unwrap_or(DEFAULT_DEDUP_THRESHOLD);
            let gate = args.get("gate").and_then(JsonVal::as_bool).unwrap_or(false);
            let emit_slots = args
                .get("emit_slots")
                .and_then(JsonVal::as_bool)
                .unwrap_or(false);

            let (hits, stats) = if multihop {
                engine.search_multihop(tokenizer, query, &anchors, facet_mask, top_k)
            } else {
                engine.search(tokenizer, query, &anchors, facet_mask, top_k)
            };
            let packed = if dedup {
                engine.pack_hits_dedup(tokenizer, &hits, budget, 0.0, dedup_threshold, stats)
            } else {
                engine.pack_hits(tokenizer, &hits, budget, 0.0, stats)
            };

            let scored_items: Vec<(f64, Vec<u32>)> = packed
                .hits
                .iter()
                .take(8)
                .map(|h| (h.score, engine.hit_tokens(h)))
                .collect();
            let conf = assess_hit_confidence(tokenizer, query, &scored_items);
            let raw_slots = split_pack_tokens_into_slots(tokenizer, &packed.tokens);
            let reasoning_opt = if reason {
                Some(reason_over_pack(query, &raw_slots))
            } else {
                None
            };
            let reason_abstain = reasoning_opt.as_ref().is_some_and(|r| r.abstain);
            let is_gated =
                gate && (conf.level == PackConfidence::Insufficient || reason_abstain);
            let passthrough = !gate
                && (packed.total_tokens == 0
                    || (anchors.is_empty() && conf.query_coverage == 0.0));
            let final_pack_text = if passthrough {
                String::new()
            } else if is_gated {
                INSUFFICIENT_EVIDENCE_SENTINEL.to_string()
            } else if gate {
                gate_pack_text(&conf, &packed.text)
            } else {
                packed.text.clone()
            };

            let hits_json: Vec<JsonVal> = if passthrough {
                Vec::new()
            } else {
                packed
                    .hits
                    .iter()
                    .map(|h| {
                        let src = match h.source {
                            OverlaySource::Base { .. } | OverlaySource::Shard { .. } => "base",
                            OverlaySource::Delta => "delta",
                        };
                        obj(vec![
                            ("fact_id", JsonVal::Str(h.fact_id.to_string())),
                            ("source", JsonVal::Str(src.to_string())),
                            ("score", JsonVal::Num((h.score * 1000.0).round() / 1000.0)),
                            ("text", JsonVal::Str(engine.hit_text(tokenizer, h))),
                        ])
                    })
                    .collect()
            };

            let out_tokens = if passthrough { 0 } else { packed.total_tokens };
            let out_base_hits = if passthrough { 0 } else { packed.base_hits };
            let out_delta_hits = if passthrough { 0 } else { packed.delta_hits };
            let mut fields = vec![
                ("passthrough", JsonVal::Bool(passthrough)),
                ("pack_text", JsonVal::Str(final_pack_text)),
                ("total_tokens", JsonVal::Num(out_tokens as f64)),
                ("base_hits", JsonVal::Num(out_base_hits as f64)),
                ("delta_hits", JsonVal::Num(out_delta_hits as f64)),
                ("dedup", JsonVal::Bool(dedup)),
                ("confidence", JsonVal::Str(conf.level.as_str().to_string())),
                (
                    "query_coverage",
                    JsonVal::Num((conf.query_coverage * 1000.0).round() / 1000.0),
                ),
                ("gated", JsonVal::Bool(is_gated)),
                ("elapsed_us", JsonVal::Num(packed.stats.elapsed_us as f64)),
                (
                    "blocks_skipped",
                    JsonVal::Num(packed.stats.base_stats.blocks_skipped as f64),
                ),
                ("hits", JsonVal::Arr(hits_json)),
            ];
            if emit_slots {
                let slot_vals: Vec<JsonVal> = if is_gated || passthrough {
                    Vec::new()
                } else {
                    raw_slots.into_iter().map(JsonVal::Str).collect()
                };
                fields.push(("slots", JsonVal::Arr(slot_vals)));
            }
            if let Some(r) = reasoning_opt {
                let eff_abstain = if passthrough {
                    false
                } else {
                    r.abstain || conf.level == PackConfidence::Insufficient
                };
                fields.push(("abstain", JsonVal::Bool(eff_abstain)));
                fields.push((
                    "abstain_reason",
                    if !eff_abstain {
                        JsonVal::Null
                    } else {
                        match r.abstain_reason {
                            Some(msg) => JsonVal::Str(msg.to_string()),
                            None if conf.level == PackConfidence::Insufficient => {
                                JsonVal::Str("insufficient_pack_confidence".to_string())
                            }
                            None => JsonVal::Null,
                        }
                    },
                ));
                fields.push((
                    "cross_script_phonetic_hits",
                    JsonVal::Num(if passthrough {
                        0.0
                    } else {
                        r.cross_script_phonetic_hits as f64
                    }),
                ));
                fields.push((
                    "best_synthesis",
                    if eff_abstain || passthrough {
                        JsonVal::Null
                    } else {
                        r.best_synthesis.map(JsonVal::Str).unwrap_or(JsonVal::Null)
                    },
                ));
            }
            Ok(obj(fields))
        }
        "babelea_reason" | "babelea/reason" => {
            let query = args
                .get("query")
                .and_then(JsonVal::as_str)
                .ok_or_else(|| "missing required string 'query'".to_string())?;
            let top_k = args
                .get("top_k")
                .and_then(JsonVal::as_usize)
                .unwrap_or(24)
                .min(MAX_TOP_K);
            let budget = args
                .get("budget_tokens")
                .and_then(JsonVal::as_usize)
                .unwrap_or(256)
                .min(MAX_BUDGET_TOKENS);
            let facet_mask = resolve_facet_mask(engine, args)?;
            let anchors = str_list(args.get("anchors"));
            let multihop = args.get("multihop").and_then(JsonVal::as_bool).unwrap_or(true);
            let dedup = args.get("dedup").and_then(JsonVal::as_bool).unwrap_or(true);
            let dedup_threshold = args
                .get("dedup_threshold")
                .and_then(JsonVal::as_f64)
                .unwrap_or(DEFAULT_DEDUP_THRESHOLD);
            let gate = args.get("gate").and_then(JsonVal::as_bool).unwrap_or(false);

            let (hits, stats) = if multihop {
                engine.search_multihop(tokenizer, query, &anchors, facet_mask, top_k)
            } else {
                engine.search(tokenizer, query, &anchors, facet_mask, top_k)
            };
            let packed = if dedup {
                engine.pack_hits_dedup(tokenizer, &hits, budget, 0.0, dedup_threshold, stats)
            } else {
                engine.pack_hits(tokenizer, &hits, budget, 0.0, stats)
            };

            let scored_items: Vec<(f64, Vec<u32>)> = packed
                .hits
                .iter()
                .take(8)
                .map(|h| (h.score, engine.hit_tokens(h)))
                .collect();
            let conf = assess_hit_confidence(tokenizer, query, &scored_items);
            let slots = split_pack_tokens_into_slots(tokenizer, &packed.tokens);
            let r = reason_over_pack(query, &slots);
            let premise = render_intrinsic_premise(query, &slots, &conf, &r);
            // When zero facts in Babelea match the query (and strict `gate: true` was not requested),
            // cleanly pass through (`passthrough: true`, `abstain: false`, `pack_text: ""`) so the
            // LLM responds normally with zero refusal sentinel; entity-matched U4 attribute traps
            // (`!slots.is_empty() && r.abstain`) continue to abstain with `[EVIDENCE: INSUFFICIENT]`.
            let passthrough = premise.mode == crate::reasoning::EpistemicMode::Silent && !gate;
            let abstain = if passthrough {
                false
            } else {
                r.abstain || conf.level == PackConfidence::Insufficient
            };
            let abstain_reason = if !abstain {
                JsonVal::Null
            } else {
                match r.abstain_reason {
                    Some(msg) => JsonVal::Str(msg.to_string()),
                    None if conf.level == PackConfidence::Insufficient => {
                        JsonVal::Str("insufficient_pack_confidence".to_string())
                    }
                    None => JsonVal::Null,
                }
            };
            let pack_text = if passthrough {
                String::new()
            } else if abstain {
                INSUFFICIENT_EVIDENCE_SENTINEL.to_string()
            } else {
                packed.text
            };
            let hits_json: Vec<JsonVal> = if passthrough {
                Vec::new()
            } else {
                packed
                    .hits
                    .iter()
                    .map(|h| {
                        let src = match h.source {
                            OverlaySource::Base { .. } | OverlaySource::Shard { .. } => "base",
                            OverlaySource::Delta => "delta",
                        };
                        obj(vec![
                            ("fact_id", JsonVal::Str(h.fact_id.to_string())),
                            ("source", JsonVal::Str(src.to_string())),
                            ("score", JsonVal::Num((h.score * 1000.0).round() / 1000.0)),
                            ("text", JsonVal::Str(engine.hit_text(tokenizer, h))),
                        ])
                    })
                    .collect()
            };
            let suppress_reasoning = abstain || passthrough;
            let chains_json: Vec<JsonVal> = if suppress_reasoning {
                Vec::new()
            } else {
                r.multihop_chains
                    .into_iter()
                    .map(|c| {
                        obj(vec![
                            ("hop1_idx", JsonVal::UInt(c.hop1_idx as u64)),
                            (
                                "mid_idx",
                                c.mid_idx
                                    .map(|m| JsonVal::UInt(m as u64))
                                    .unwrap_or(JsonVal::Null),
                            ),
                            ("final_idx", JsonVal::UInt(c.final_idx as u64)),
                            (
                                "bridge_entities",
                                JsonVal::Arr(
                                    c.bridge_entities.into_iter().map(JsonVal::Str).collect(),
                                ),
                            ),
                            ("synthesized_text", JsonVal::Str(c.synthesized_text)),
                        ])
                    })
                    .collect()
            };
            let sym_json: Vec<JsonVal> = if suppress_reasoning {
                Vec::new()
            } else {
                r.symbolic_candidates
                    .into_iter()
                    .map(|(ans, ev)| {
                        obj(vec![
                            ("answer", JsonVal::Str(ans)),
                            (
                                "evidence",
                                JsonVal::Arr(ev.into_iter().map(JsonVal::Str).collect()),
                            ),
                        ])
                    })
                    .collect()
            };
            let coord_json = if suppress_reasoning {
                JsonVal::Null
            } else {
                match r.coordinated_pair {
                    Some((i1, i2, txt)) => obj(vec![
                        ("first_idx", JsonVal::UInt(i1 as u64)),
                        ("second_idx", JsonVal::UInt(i2 as u64)),
                        ("synthesized_text", JsonVal::Str(txt)),
                    ]),
                    None => JsonVal::Null,
                }
            };
            let out_slots: Vec<JsonVal> = if suppress_reasoning {
                Vec::new()
            } else {
                slots.into_iter().map(JsonVal::Str).collect()
            };
            let reason_tokens = if passthrough { 0 } else { packed.total_tokens };

            Ok(obj(vec![
                ("passthrough", JsonVal::Bool(passthrough)),
                ("pack_text", JsonVal::Str(pack_text)),
                ("total_tokens", JsonVal::Num(reason_tokens as f64)),
                ("confidence", JsonVal::Str(conf.level.as_str().to_string())),
                (
                    "query_coverage",
                    JsonVal::Num((conf.query_coverage * 1000.0).round() / 1000.0),
                ),
                ("abstain", JsonVal::Bool(abstain)),
                ("abstain_reason", abstain_reason),
                (
                    "cross_script_phonetic_hits",
                    JsonVal::Num(if passthrough {
                        0.0
                    } else {
                        r.cross_script_phonetic_hits as f64
                    }),
                ),
                (
                    "best_synthesis",
                    if suppress_reasoning {
                        JsonVal::Null
                    } else {
                        r.best_synthesis.map(JsonVal::Str).unwrap_or(JsonVal::Null)
                    },
                ),
                (
                    "epistemic_mode",
                    JsonVal::Str(premise.mode.as_str().to_string()),
                ),
                ("intrinsic_premise", JsonVal::Str(premise.premise_text)),
                (
                    "known_facts",
                    JsonVal::Arr(premise.known_facts.into_iter().map(JsonVal::Str).collect()),
                ),
                (
                    "unknown_boundary",
                    premise
                        .unknown_boundary
                        .map(JsonVal::Str)
                        .unwrap_or(JsonVal::Null),
                ),
                ("hits", JsonVal::Arr(hits_json)),
                ("slots", JsonVal::Arr(out_slots)),
                ("multihop_chains", JsonVal::Arr(chains_json)),
                ("symbolic_candidates", JsonVal::Arr(sym_json)),
                ("coordinated_pair", coord_json),
                ("elapsed_us", JsonVal::Num(packed.stats.elapsed_us as f64)),
            ]))
        }
        "babelea_repack" | "babelea/repack" => {
            let original_request = args
                .get("original_request")
                .and_then(JsonVal::as_str)
                .ok_or_else(|| "missing required string 'original_request'".to_string())?
                .to_string();
            let state_texts = str_list(args.get("state_texts"));
            let spec_texts = str_list(args.get("spec_texts"));
            let next_task = args
                .get("next_task")
                .and_then(JsonVal::as_str)
                .map(str::to_string);
            let checkpoint = match args.get("checkpoint").and_then(JsonVal::as_str) {
                Some("OnError") => Checkpoint::OnError,
                Some("TurnBoundary") => Checkpoint::TurnBoundary,
                _ => Checkpoint::StageBoundary,
            };
            let budget = args
                .get("budget_tokens")
                .and_then(JsonVal::as_usize)
                .unwrap_or(256)
                .min(MAX_BUDGET_TOKENS);
            let top_k = args
                .get("top_k")
                .and_then(JsonVal::as_usize)
                .unwrap_or(32)
                .min(MAX_TOP_K);
            let facet_mask = resolve_facet_mask(engine, args)?;

            let req = RepackRequest {
                original_request,
                state_texts,
                spec_texts,
                next_task,
                checkpoint,
            };
            let packed = engine.repack(tokenizer, &req, budget, facet_mask, top_k);

            Ok(obj(vec![
                ("passthrough", JsonVal::Bool(packed.gated_empty)),
                ("pack_text", JsonVal::Str(packed.text)),
                ("total_tokens", JsonVal::Num(packed.total_tokens as f64)),
                ("gated_empty", JsonVal::Bool(packed.gated_empty)),
                ("base_hits", JsonVal::Num(packed.base_hits as f64)),
                ("delta_hits", JsonVal::Num(packed.delta_hits as f64)),
                ("elapsed_us", JsonVal::Num(packed.stats.elapsed_us as f64)),
            ]))
        }
        "babelea_upsert" | "babelea/upsert" => {
            let text = args
                .get("text")
                .and_then(JsonVal::as_str)
                .ok_or_else(|| "missing required string 'text'".to_string())?;
            let pack = args
                .get("pack")
                .and_then(JsonVal::as_str)
                .unwrap_or("live");
            let title = args.get("title").and_then(JsonVal::as_str);
            let supersede_id = parse_optional_fact_id_arg(args, "supersede_fact_id")?;
            let auto_super = args
                .get("auto_supersede")
                .and_then(JsonVal::as_bool)
                .unwrap_or(false);
            let (ids, auto_superseded) = if auto_super && supersede_id.is_none() {
                engine
                    .upsert_fact_auto_supersede(tokenizer, text, pack, title, Vec::new())
                    .map_err(|e| e.to_string())?
            } else {
                let ids = engine
                    .upsert_fact(tokenizer, text, pack, title, Vec::new(), supersede_id)
                    .map_err(|e| e.to_string())?;
                (ids, Vec::new())
            };
            Ok(obj(vec![
                (
                    "fact_ids",
                    JsonVal::Arr(
                        ids.into_iter()
                            .map(|id| JsonVal::Str(id.to_string()))
                            .collect(),
                    ),
                ),
                (
                    "superseded_ids",
                    JsonVal::Arr(
                        auto_superseded
                            .into_iter()
                            .map(|id| JsonVal::Str(id.to_string()))
                            .collect(),
                    ),
                ),
                ("delta_facts", JsonVal::Num(engine.stats().delta_facts as f64)),
            ]))
        }
        "babelea_tombstone" | "babelea/tombstone" => {
            let fact_id = match args.get("fact_id") {
                Some(v) => parse_fact_id_val(v, "fact_id")?,
                None => return Err(DispatchError::InvalidParams("missing required integer/string 'fact_id'".to_string())),
            };
            let removed = engine
                .tombstone_fact_synced(tokenizer, fact_id)
                .map_err(|e| e.to_string())?;
            Ok(obj(vec![
                ("fact_id", JsonVal::Str(fact_id.to_string())),
                ("tombstoned", JsonVal::Bool(removed)),
                ("base_dead", JsonVal::Num(engine.stats().base_dead as f64)),
            ]))
        }
        "babelea_compact" | "babelea/compact" => {
            let target_path = resolve_compact_out_path(engine, args)?;
            let st = engine
                .compact_to_path(tokenizer, &target_path)
                .map_err(|e| e.to_string())?;
            Ok(obj(vec![
                (
                    "out_path",
                    JsonVal::Str(target_path.to_string_lossy().into_owned()),
                ),
                ("base_facts", JsonVal::Num(st.base_facts as f64)),
                ("delta_facts", JsonVal::Num(st.delta_facts as f64)),
                ("base_dead", JsonVal::Num(st.base_dead as f64)),
            ]))
        }
        "babelea_memory_append" | "babelea/memory_append" => {
            let session_id = args
                .get("session_id")
                .and_then(JsonVal::as_str)
                .ok_or_else(|| "missing required string 'session_id'".to_string())?;
            let turn_id = args
                .get("turn_id")
                .and_then(JsonVal::as_str)
                .ok_or_else(|| "missing required string 'turn_id'".to_string())?;
            let text = args
                .get("text")
                .and_then(JsonVal::as_str)
                .ok_or_else(|| "missing required string 'text'".to_string())?;
            let day = parse_optional_day_arg(args, "day")?.unwrap_or_else(current_utc_day);
            let idx = engine
                .append_memory_turn(tokenizer, session_id, turn_id, day, text)
                .map_err(|e| e.to_string())?;
            Ok(obj(vec![
                ("turn_index", JsonVal::Num(idx as f64)),
                ("memory_turns", JsonVal::Num(engine.stats().memory_turns as f64)),
            ]))
        }
        "babelea_memory_pack" | "babelea/memory_pack" => {
            let query = args
                .get("query")
                .and_then(JsonVal::as_str)
                .ok_or_else(|| "missing required string 'query'".to_string())?;
            let query_day = parse_optional_day_arg(args, "query_day")?;
            let mut cfg = MemoryConfig::default();
            if let Some(b) = args.get("budget_tokens").and_then(JsonVal::as_usize) {
                cfg.budget_tokens = b.min(MAX_BUDGET_TOKENS);
            }
            if let Some(m) = args.get("max_excerpt_tokens").and_then(JsonVal::as_usize) {
                cfg.max_excerpt_tokens = m.min(MAX_BUDGET_TOKENS);
            }
            let pack = engine.memory_pack(tokenizer, query, query_day, &cfg);
            let hits_json: Vec<JsonVal> = pack
                .hits
                .iter()
                .map(|h| {
                    obj(vec![
                        ("session_id", JsonVal::Str(h.session_id.clone())),
                        ("turn_id", JsonVal::Str(h.turn_id.clone())),
                        ("score", JsonVal::Num((h.score * 1000.0).round() / 1000.0)),
                    ])
                })
                .collect();
            Ok(obj(vec![
                ("pack_text", JsonVal::Str(tokenizer.decode(&pack.tokens))),
                ("total_tokens", JsonVal::Num(pack.total_tokens as f64)),
                ("hits", JsonVal::Arr(hits_json)),
            ]))
        }
        "babelea_hybrid_pack" | "babelea/hybrid_pack" => {
            let query = args
                .get("query")
                .and_then(JsonVal::as_str)
                .ok_or_else(|| "missing required string 'query'".to_string())?;
            let query_day = parse_optional_day_arg(args, "query_day")?;
            let budget = args
                .get("budget_tokens")
                .and_then(JsonVal::as_usize)
                .unwrap_or(500)
                .min(MAX_BUDGET_TOKENS);
            let memory_ratio = args
                .get("memory_ratio")
                .and_then(JsonVal::as_f64)
                .unwrap_or(0.5);
            let facet_mask = resolve_facet_mask(engine, args)?;
            let anchors = str_list(args.get("anchors"));
            let dedup = args.get("dedup").and_then(JsonVal::as_bool).unwrap_or(false);
            let dedup_threshold = args
                .get("dedup_threshold")
                .and_then(JsonVal::as_f64)
                .unwrap_or(DEFAULT_DEDUP_THRESHOLD);
            let hp = if dedup {
                engine.hybrid_pack_dedup(
                    tokenizer,
                    query,
                    query_day,
                    &anchors,
                    facet_mask,
                    budget,
                    memory_ratio,
                    dedup_threshold,
                )
            } else {
                engine.hybrid_pack(
                    tokenizer,
                    query,
                    query_day,
                    &anchors,
                    facet_mask,
                    budget,
                    memory_ratio,
                )
            };
            Ok(obj(vec![
                ("pack_text", JsonVal::Str(hp.text)),
                ("total_tokens", JsonVal::Num(hp.total_tokens as f64)),
                ("knowledge_tokens", JsonVal::Num(hp.knowledge_pack.total_tokens as f64)),
                ("memory_tokens", JsonVal::Num(hp.memory_pack.total_tokens as f64)),
                ("knowledge_hits", JsonVal::Num(hp.knowledge_pack.hits.len() as f64)),
                ("memory_hits", JsonVal::Num(hp.memory_pack.hits.len() as f64)),
                ("dedup", JsonVal::Bool(dedup)),
            ]))
        }
        "babelea_neveremem_ingest"
        | "babelea/neveremem_ingest"
        | "babelea_mem_ingest"
        | "babelea/mem_ingest" => {
            let text = args
                .get("text")
                .and_then(JsonVal::as_str)
                .ok_or_else(|| "missing required string 'text'".to_string())?;
            let repo_path = resolve_mem_repo_arg(engine, args)?;
            let today_iso = args
                .get("today")
                .and_then(JsonVal::as_str)
                .map(str::to_string)
                .unwrap_or_else(current_utc_iso);
            let opts = IngestOptions {
                today_iso,
                subject_override: args
                    .get("subject")
                    .and_then(JsonVal::as_str)
                    .map(str::to_string),
                salience_override: parse_optional_salience_arg(args, "salience")?,
                audience: args
                    .get("audience")
                    .and_then(JsonVal::as_str)
                    .map(str::to_string),
                force_core: args
                    .get("force_core")
                    .and_then(JsonVal::as_bool)
                    .unwrap_or(false),
                pin: args.get("pin").and_then(JsonVal::as_bool).unwrap_or(false),
            };
            let rep = ingest_raw_text_to_repo(&repo_path, text, &opts)?;
            Ok(obj(vec![
                (
                    "repo_dir",
                    JsonVal::Str(repo_path.to_string_lossy().into_owned()),
                ),
                (
                    "created_ids",
                    JsonVal::Arr(rep.created_ids.into_iter().map(JsonVal::Str).collect()),
                ),
                (
                    "updated_ids",
                    JsonVal::Arr(rep.updated_ids.into_iter().map(JsonVal::Str).collect()),
                ),
                (
                    "superseded_ids",
                    JsonVal::Arr(rep.superseded_ids.into_iter().map(JsonVal::Str).collect()),
                ),
                ("total_active", JsonVal::Num(rep.total_active as f64)),
            ]))
        }
        "babelea_neveremem_inject"
        | "babelea/neveremem_inject"
        | "babelea_mem_inject"
        | "babelea/mem_inject" => {
            let query = args
                .get("query")
                .and_then(JsonVal::as_str)
                .ok_or_else(|| "missing required string 'query'".to_string())?;
            let repo_path = resolve_mem_repo_arg(engine, args)?;
            let budget = args
                .get("budget_tokens")
                .and_then(JsonVal::as_usize)
                .unwrap_or(DEFAULT_NEVEREMEM_BUDGET)
                .min(MAX_BUDGET_TOKENS);
            let today_opt = args.get("today").and_then(JsonVal::as_str);
            let audience_opt = args.get("audience").and_then(JsonVal::as_str);
            let max_slots = args
                .get("max_slots")
                .and_then(JsonVal::as_usize)
                .unwrap_or(8)
                .min(256);

            let entries = if repo_path.exists() {
                load_memory_repo(&repo_path)?
            } else {
                Vec::new()
            };
            let inj = inject_within_budget_with_tokenizer(
                tokenizer,
                &entries,
                query,
                budget,
                today_opt,
                audience_opt,
            );
            let pack_text = inj.to_unlabeled_prose();
            let slots = inj.to_non_shared_slots(max_slots);
            let grounded_items: Vec<String> = inj
                .items
                .iter()
                .filter(|it| crate::reasoning::fact_has_content_match(query, it))
                .cloned()
                .collect();
            let nv_passthrough = grounded_items.is_empty();
            Ok(obj(vec![
                ("passthrough", JsonVal::Bool(nv_passthrough)),
                ("pack_text", JsonVal::Str(pack_text)),
                ("core_fused", JsonVal::Str(inj.core_fused)),
                (
                    "items",
                    JsonVal::Arr(inj.items.into_iter().map(JsonVal::Str).collect()),
                ),
                (
                    "grounded_items",
                    JsonVal::Arr(grounded_items.into_iter().map(JsonVal::Str).collect()),
                ),
                (
                    "slots",
                    JsonVal::Arr(slots.into_iter().map(JsonVal::Str).collect()),
                ),
                (
                    "settled_flags",
                    JsonVal::Arr(inj.settled_flags.into_iter().map(JsonVal::Bool).collect()),
                ),
                ("used_tokens", JsonVal::Num(inj.used_tokens as f64)),
                (
                    "selected_ids",
                    JsonVal::Arr(inj.selected_ids.into_iter().map(JsonVal::Str).collect()),
                ),
            ]))
        }
        "babelea_neveremem_decay"
        | "babelea/neveremem_decay"
        | "babelea_mem_decay"
        | "babelea/mem_decay" => {
            let repo_path = resolve_mem_repo_arg(engine, args)?;
            let today_iso = args
                .get("today")
                .and_then(JsonVal::as_str)
                .map(str::to_string)
                .unwrap_or_else(current_utc_iso);
            let (updated_count, archived_count) =
                apply_deterministic_decay(&repo_path, &today_iso)?;
            let total_active = refresh_repository_index_after_decay(
                &repo_path,
                updated_count,
                archived_count,
            )?;
            Ok(obj(vec![
                (
                    "repo_dir",
                    JsonVal::Str(repo_path.to_string_lossy().into_owned()),
                ),
                ("updated_count", JsonVal::Num(updated_count as f64)),
                ("archived_count", JsonVal::Num(archived_count as f64)),
                ("total_active", JsonVal::Num(total_active as f64)),
            ]))
        }
        "babelea_session_turn" | "babelea/session_turn" => {
            let query = args
                .get("query")
                .and_then(JsonVal::as_str)
                .ok_or_else(|| "missing required string 'query'".to_string())?;
            let session_id = args
                .get("session_id")
                .and_then(JsonVal::as_str)
                .unwrap_or("default");
            let budget = args
                .get("budget_tokens")
                .and_then(JsonVal::as_usize)
                .unwrap_or(256)
                .min(MAX_BUDGET_TOKENS);
            let resident_ratio = args
                .get("resident_ratio")
                .and_then(JsonVal::as_f64)
                .unwrap_or(0.55);
            let top_k = args
                .get("top_k")
                .and_then(JsonVal::as_usize)
                .unwrap_or(24)
                .min(MAX_TOP_K);
            if let Some(pin_id) = parse_optional_fact_id_arg(args, "pin_fact_id")? {
                engine.pin_session_anchor(session_id, pin_id);
            }
            let res =
                engine.session_turn(tokenizer, session_id, query, budget, resident_ratio, top_k);
            Ok(obj(vec![
                ("session_id", JsonVal::Str(res.session_id)),
                ("passthrough", JsonVal::Bool(res.passthrough)),
                (
                    "epistemic_mode",
                    JsonVal::Str(res.premise.mode.as_str().to_string()),
                ),
                ("premise_text", JsonVal::Str(res.premise.premise_text)),
                (
                    "resident_prefix_text",
                    JsonVal::Str(res.resident_prefix_text),
                ),
                ("fleeting_tail_text", JsonVal::Str(res.fleeting_tail_text)),
                (
                    "prefix_tokens",
                    JsonVal::Num(res.resident_prefix_tokens.len() as f64),
                ),
                (
                    "tail_tokens",
                    JsonVal::Num(res.fleeting_tail_tokens.len() as f64),
                ),
                (
                    "shared_prefix_tokens",
                    JsonVal::Num(res.shared_prefix_tokens as f64),
                ),
                ("prefix_reused", JsonVal::Bool(res.prefix_reused)),
                (
                    "known_facts",
                    JsonVal::Arr(
                        res.premise
                            .known_facts
                            .into_iter()
                            .map(JsonVal::Str)
                            .collect(),
                    ),
                ),
                (
                    "unknown_boundary",
                    res.premise
                        .unknown_boundary
                        .map(JsonVal::Str)
                        .unwrap_or(JsonVal::Null),
                ),
                (
                    "best_synthesis",
                    res.best_synthesis.map(JsonVal::Str).unwrap_or(JsonVal::Null),
                ),
                ("elapsed_us", JsonVal::Num(res.elapsed_us as f64)),
            ]))
        }
        "babelea_preconscious"
        | "babelea/preconscious"
        | "babela_preconscious"
        | "babela/preconscious" => {
            let stream_text = args
                .get("stream_text")
                .or_else(|| args.get("text"))
                .and_then(JsonVal::as_str)
                .ok_or_else(|| "missing required string 'stream_text'".to_string())?;
            let session_id = args
                .get("session_id")
                .and_then(JsonVal::as_str)
                .unwrap_or("default");
            let task_context = args.get("task_context").and_then(JsonVal::as_str);
            let budget = args
                .get("budget_tokens")
                .and_then(JsonVal::as_usize)
                .unwrap_or(128)
                .min(MAX_BUDGET_TOKENS);
            let top_k = args
                .get("top_k")
                .and_then(JsonVal::as_usize)
                .unwrap_or(16)
                .min(MAX_TOP_K);

            let res = engine.preconscious_delta_repack(
                tokenizer,
                session_id,
                stream_text,
                task_context,
                budget,
                top_k,
            );
            Ok(obj(vec![
                ("session_id", JsonVal::Str(res.session_id)),
                ("passthrough", JsonVal::Bool(!res.triggered)),
                ("triggered", JsonVal::Bool(res.triggered)),
                (
                    "novel_triggers",
                    JsonVal::Arr(res.novel_triggers.into_iter().map(JsonVal::Str).collect()),
                ),
                ("delta_premise", JsonVal::Str(res.delta_premise)),
                (
                    "delta_slots",
                    JsonVal::Arr(res.delta_slots.into_iter().map(JsonVal::Str).collect()),
                ),
                ("delta_tokens", JsonVal::Num(res.delta_tokens as f64)),
                (
                    "resident_prefix_tokens",
                    JsonVal::Num(res.resident_prefix_tokens as f64),
                ),
                ("elapsed_us", JsonVal::Num(res.elapsed_us as f64)),
            ]))
        }
        "babelea_stigmergy" | "babelea/stigmergy" => {
            let query = args
                .get("query")
                .and_then(JsonVal::as_str)
                .ok_or_else(|| "missing required string 'query'".to_string())?;
            let budget = args
                .get("budget_tokens")
                .and_then(JsonVal::as_usize)
                .unwrap_or(256)
                .min(MAX_BUDGET_TOKENS);
            let top_k = args
                .get("top_k")
                .and_then(JsonVal::as_usize)
                .unwrap_or(24)
                .min(MAX_TOP_K);
            let max_waves = args
                .get("max_waves")
                .and_then(JsonVal::as_usize)
                .unwrap_or(3)
                .clamp(1, 5);
            let anchors = str_list(args.get("anchors"));

            let res = engine.stigmergic_pack(tokenizer, query, &anchors, budget, top_k, max_waves);
            let shards_json: Vec<JsonVal> = res
                .activated_shards
                .into_iter()
                .map(|(name, wave, sc)| {
                    obj(vec![
                        ("shard", JsonVal::Str(name)),
                        ("wave", JsonVal::UInt(wave as u64)),
                        ("top_score", JsonVal::Num((sc * 1000.0).round() / 1000.0)),
                    ])
                })
                .collect();
            Ok(obj(vec![
                ("passthrough", JsonVal::Bool(res.passthrough)),
                ("waves_fired", JsonVal::UInt(res.waves_fired as u64)),
                ("activated_shards", JsonVal::Arr(shards_json)),
                (
                    "blackboard_symbols",
                    JsonVal::Arr(
                        res.blackboard_symbols
                            .into_iter()
                            .map(JsonVal::Str)
                            .collect(),
                    ),
                ),
                ("intrinsic_premise", JsonVal::Str(res.intrinsic_premise)),
                (
                    "slots",
                    JsonVal::Arr(res.slots.into_iter().map(JsonVal::Str).collect()),
                ),
                ("total_tokens", JsonVal::Num(res.total_tokens as f64)),
                ("elapsed_us", JsonVal::Num(res.elapsed_us as f64)),
            ]))
        }
        "babelea_stats" | "babelea/stats" => {
            let st = engine.stats();
            Ok(obj(vec![
                ("base_facts", JsonVal::Num(st.base_facts as f64)),
                ("base_dead", JsonVal::Num(st.base_dead as f64)),
                ("base_live", JsonVal::Num(st.base_live as f64)),
                ("delta_facts", JsonVal::Num(st.delta_facts as f64)),
                ("total_live", JsonVal::Num(st.total_live as f64)),
                ("memory_turns", JsonVal::Num(st.memory_turns as f64)),
                ("base_shards", JsonVal::Num(engine.num_shards() as f64)),
                ("memory_shards", JsonVal::Num(engine.num_memory_shards() as f64)),
            ]))
        }
        other => match sigma_rpc::try_dispatch_sigma_tool(engine, tokenizer, other, args) {
            Some(Ok(val)) => Ok(val),
            Some(Err(msg)) => Err(DispatchError::InvalidParams(msg)),
            None => Err(DispatchError::UnknownTool(format!(
                "unknown tool '{other}'"
            ))),
        },
    }
}

fn normalize_for_compare(path: &Path) -> Option<std::path::PathBuf> {
    if let Ok(c) = std::fs::canonicalize(path) {
        return Some(c);
    }
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().ok()?.join(path)
    };
    let mut cur = abs.as_path();
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    while !cur.exists() {
        let name = cur.file_name()?;
        tail.push(name.to_os_string());
        cur = cur.parent()?;
    }
    let mut resolved = std::fs::canonicalize(cur).ok()?;
    for seg in tail.into_iter().rev() {
        if seg == "." {
            continue;
        }
        if seg == ".." {
            return None;
        }
        resolved.push(seg);
    }
    Some(resolved)
}

fn same_target_path(a: &Path, b: &Path) -> bool {
    if a == b {
        return true;
    }
    match (normalize_for_compare(a), normalize_for_compare(b)) {
        (Some(ca), Some(cb)) => ca == cb,
        _ => false,
    }
}

fn resolve_compact_out_path(
    engine: &OverlayEngine,
    args: &JsonVal,
) -> Result<std::path::PathBuf, String> {
    let requested = args
        .get("out_path")
        .and_then(JsonVal::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let Some(bound) = engine.bpack_path() else {
        return Err(
            "server is not bound to a .bpack path; refusing unbound 'babelea_compact' filesystem write"
                .to_string(),
        );
    };
    if let Some(req) = requested {
        let req_p = Path::new(req);
        if !same_target_path(req_p, bound) {
            return Err(format!(
                "refusing 'out_path' outside server's bound .bpack ({})",
                bound.display()
            ));
        }
    }
    Ok(bound.to_path_buf())
}

fn resolve_mem_repo_arg(
    engine: &OverlayEngine,
    args: &JsonVal,
) -> Result<std::path::PathBuf, String> {
    let requested = args
        .get("repo_dir")
        .and_then(JsonVal::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let Some(bound) = engine.mem_repo() else {
        return Err(
            "server was not started with --mem-repo; refusing unbound 'repo_dir' filesystem access"
                .to_string(),
        );
    };
    if let Some(req) = requested {
        let req_p = Path::new(req);
        if !same_target_path(req_p, bound) {
            return Err(format!(
                "refusing 'repo_dir' override outside server's bound --mem-repo ({})",
                bound.display()
            ));
        }
    }
    Ok(bound.to_path_buf())
}

fn current_utc_day() -> i64 {
    (std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
        / 86_400) as i64
}

fn current_utc_iso() -> String {
    canonical_iso_date(current_utc_day())
}

/// Handle one newline-delimited JSON-RPC 2.0 request. Returns `None` for
/// notifications (requests without an `id`).
pub fn handle_rpc_line<T: Tokenizer>(
    engine: &mut OverlayEngine,
    tokenizer: &T,
    line: &str,
) -> Option<String> {
    if line.len() > MAX_RPC_LINE_BYTES {
        return Some(
            err_response(
                JsonVal::Null,
                -32600,
                "invalid request: line exceeds maximum size",
            )
            .to_json_string(),
        );
    }
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }
    let req = match parse_json(trimmed) {
        Ok(v) => v,
        Err(e) => {
            return Some(
                err_response(JsonVal::Null, -32700, &format!("parse error: {e}")).to_json_string(),
            )
        }
    };

    if !matches!(req, JsonVal::Obj(_)) {
        return Some(
            err_response(
                JsonVal::Null,
                -32600,
                "invalid request: expected JSON object",
            )
            .to_json_string(),
        );
    }

    let id = req.get("id").cloned();
    let Some(method) = req.get("method").and_then(JsonVal::as_str) else {
        return Some(
            err_response(
                id.unwrap_or(JsonVal::Null),
                -32600,
                "invalid request: missing string 'method'",
            )
            .to_json_string(),
        );
    };
    let params = req
        .get("params")
        .cloned()
        .unwrap_or_else(|| JsonVal::Obj(BTreeMap::new()));

    // Notifications (no `id`) produce no response.
    let id_val = id?;

    let resp = match method {
        "initialize" => ok_response(
            id_val,
            obj(vec![
                ("protocolVersion", JsonVal::Str("2024-11-05".to_string())),
                ("capabilities", obj(vec![("tools", obj(vec![]))])),
                (
                    "serverInfo",
                    obj(vec![
                        ("name", JsonVal::Str("babelea".to_string())),
                        ("version", JsonVal::Str(env!("CARGO_PKG_VERSION").to_string())),
                    ]),
                ),
            ]),
        ),
        "ping" => ok_response(id_val, obj(vec![])),
        "tools/list" => ok_response(id_val, tools_list_result()),
        "tools/call" => {
            let tool_name = params.get("name").and_then(JsonVal::as_str).unwrap_or("");
            let args = params
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| JsonVal::Obj(BTreeMap::new()));
            match dispatch_tool(engine, tokenizer, tool_name, &args) {
                Ok(payload) => {
                    let text_repr = payload.to_json_string();
                    ok_response(
                        id_val,
                        obj(vec![
                            (
                                "content",
                                JsonVal::Arr(vec![obj(vec![
                                    ("type", JsonVal::Str("text".to_string())),
                                    ("text", JsonVal::Str(text_repr)),
                                ])]),
                            ),
                            ("structuredContent", payload),
                            ("isError", JsonVal::Bool(false)),
                        ]),
                    )
                }
                Err(err) => ok_response(
                    id_val,
                    obj(vec![
                        (
                            "content",
                            JsonVal::Arr(vec![obj(vec![
                                ("type", JsonVal::Str("text".to_string())),
                                ("text", JsonVal::Str(err.into_message())),
                            ])]),
                        ),
                        ("isError", JsonVal::Bool(true)),
                    ]),
                ),
            }
        }
        m if m.starts_with("babelea/") || sigma_rpc::is_sigma_rpc_method(m) => {
            match dispatch_tool(engine, tokenizer, m, &params) {
                Ok(payload) => ok_response(id_val, payload),
                Err(DispatchError::UnknownTool(msg)) => err_response(id_val, -32601, &msg),
                Err(DispatchError::InvalidParams(msg)) => err_response(id_val, -32602, &msg),
            }
        }
        other => err_response(id_val, -32601, &format!("method not found: {other}")),
    };

    Some(resp.to_json_string())
}

fn read_bounded_rpc_line<R: BufRead>(
    reader: &mut R,
    buf: &mut Vec<u8>,
) -> io::Result<Option<Result<String, (i64, String)>>> {
    buf.clear();
    let limit = (MAX_RPC_LINE_BYTES + 1) as u64;
    let n = {
        let mut limited = io::Read::take(reader.by_ref(), limit);
        limited.read_until(b'\n', buf)?
    };
    if n == 0 {
        return Ok(None);
    }
    if buf.len() > MAX_RPC_LINE_BYTES && !buf.ends_with(b"\n") {
        // Drain remaining bytes of the oversized line until '\n' or EOF.
        loop {
            let chunk = reader.fill_buf()?;
            if chunk.is_empty() {
                break;
            }
            if let Some(pos) = chunk.iter().position(|&b| b == b'\n') {
                reader.consume(pos + 1);
                break;
            }
            let len = chunk.len();
            reader.consume(len);
        }
        return Ok(Some(Err((
            -32600,
            "invalid request: line exceeds maximum size".to_string(),
        ))));
    }
    while matches!(buf.last(), Some(b'\n' | b'\r')) {
        buf.pop();
    }
    match std::str::from_utf8(buf) {
        Ok(s) => Ok(Some(Ok(s.to_string()))),
        Err(_) => Ok(Some(Err((-32700, "parse error: invalid UTF-8".to_string())))),
    }
}

/// Serve newline-delimited JSON-RPC 2.0 / MCP over `reader` -> `writer` until EOF.
pub fn serve_stdio<T: Tokenizer, R: BufRead, W: Write>(
    engine: &mut OverlayEngine,
    tokenizer: &T,
    mut reader: R,
    mut writer: W,
) -> io::Result<()> {
    let mut buf = Vec::new();
    while let Some(item) = read_bounded_rpc_line(&mut reader, &mut buf)? {
        let resp_opt = match item {
            Ok(line) => handle_rpc_line(engine, tokenizer, &line),
            Err((code, msg)) => Some(err_response(JsonVal::Null, code, &msg).to_json_string()),
        };
        if let Some(resp) = resp_opt {
            writeln!(writer, "{resp}")?;
            writer.flush()?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::NaiveTokenizer;

    fn temp_engine_with_facts(tag: &str, texts: &[&str]) -> (OverlayEngine, std::path::PathBuf) {
        let dir = std::env::temp_dir().join(format!(
            "babelea_serve_test_{tag}_{}",
            std::process::id()
        ));
        let _ = std::fs::create_dir_all(&dir);
        let bpack_path = dir.join("test.bpack");
        let _ = std::fs::remove_file(&bpack_path);
        let tok = NaiveTokenizer;
        let mut eng =
            OverlayEngine::open_or_create_with_wal(&bpack_path, None, None, &tok).expect("open");
        for (i, t) in texts.iter().enumerate() {
            let args = obj(vec![
                ("text", JsonVal::Str((*t).to_string())),
                ("pack", JsonVal::Str("test".to_string())),
                ("title", JsonVal::Str(format!("f{i}"))),
            ]);
            dispatch_tool(&mut eng, &tok, "babelea_upsert", &args).expect("upsert");
        }
        (eng, dir)
    }

    #[test]
    fn parse_optional_day_arg_validates_bounds() {
        let ok_pos = parse_json(r#"{"day": 20000}"#).unwrap();
        assert_eq!(parse_optional_day_arg(&ok_pos, "day").unwrap(), Some(20000));

        let ok_neg = parse_json(r#"{"day": -100}"#).unwrap();
        assert_eq!(parse_optional_day_arg(&ok_neg, "day").unwrap(), Some(-100));

        let ok_none = parse_json(r#"{}"#).unwrap();
        assert_eq!(parse_optional_day_arg(&ok_none, "day").unwrap(), None);

        let too_large = parse_json(r#"{"day": 18446744073709551615}"#).unwrap();
        assert!(parse_optional_day_arg(&too_large, "day").is_err());

        let too_small = parse_json(r#"{"day": -999999999}"#).unwrap();
        assert!(parse_optional_day_arg(&too_small, "day").is_err());

        let frac = parse_json(r#"{"day": 12.5}"#).unwrap();
        assert!(parse_optional_day_arg(&frac, "day").is_err());
    }

    #[test]
    fn parse_optional_salience_arg_validates_range() {
        for v in 1..=5 {
            let j = parse_json(&format!(r#"{{"salience": {v}}}"#)).unwrap();
            assert_eq!(parse_optional_salience_arg(&j, "salience").unwrap(), Some(v));
        }
        for bad in ["0", "6", "9999999999999999999", "-1", "2.5", r#""abc""#] {
            let j = parse_json(&format!(r#"{{"salience": {bad}}}"#)).unwrap();
            assert!(
                parse_optional_salience_arg(&j, "salience").is_err(),
                "expected error for salience={bad}"
            );
        }
    }

    #[test]
    fn str_list_caps_array_length() {
        let items: Vec<JsonVal> = (0..(MAX_STR_LIST_ITEMS + 50))
            .map(|i| JsonVal::Str(format!("item-{i}")))
            .collect();
        let arr = JsonVal::Arr(items);
        let out = str_list(Some(&arr));
        assert_eq!(out.len(), MAX_STR_LIST_ITEMS);
        assert_eq!(out[0], "item-0");
        assert_eq!(
            out[MAX_STR_LIST_ITEMS - 1],
            format!("item-{}", MAX_STR_LIST_ITEMS - 1)
        );
    }

    #[test]
    fn memory_tools_reject_extreme_day_without_panicking() {
        let tok = NaiveTokenizer;
        let (mut eng, dir) = temp_engine_with_facts("day_bounds", &["Alice likes Rust."]);
        let append_args = parse_json(
            r#"{"session_id":"s1","turn_id":"t1","day":18446744073709551615,"text":"hello"}"#,
        )
        .unwrap();
        assert!(dispatch_tool(&mut eng, &tok, "babelea_memory_append", &append_args).is_err());

        let pack_args =
            parse_json(r#"{"query":"hello","query_day":18446744073709551615}"#).unwrap();
        assert!(dispatch_tool(&mut eng, &tok, "babelea_memory_pack", &pack_args).is_err());

        let hybrid_args =
            parse_json(r#"{"query":"hello","query_day":18446744073709551615}"#).unwrap();
        assert!(dispatch_tool(&mut eng, &tok, "babelea_hybrid_pack", &hybrid_args).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn passthrough_clears_reasoning_fields_in_query_and_reason() {
        let tok = NaiveTokenizer;
        let (mut eng, dir) = temp_engine_with_facts(
            "passthrough_clear",
            &["Project Alpha launched in 2024 with budget 100."],
        );

        let q_args = parse_json(r#"{"query":"zzzz_unmatched_xyz","reason":true}"#).unwrap();
        let q_res = dispatch_tool(&mut eng, &tok, "babelea_query", &q_args).unwrap();
        assert_eq!(q_res.get("passthrough").and_then(JsonVal::as_bool), Some(true));
        assert_eq!(q_res.get("best_synthesis"), Some(&JsonVal::Null));
        assert_eq!(
            q_res
                .get("cross_script_phonetic_hits")
                .and_then(JsonVal::as_f64),
            Some(0.0)
        );

        let r_args = parse_json(r#"{"query":"zzzz_unmatched_xyz"}"#).unwrap();
        let r_res = dispatch_tool(&mut eng, &tok, "babelea_reason", &r_args).unwrap();
        assert_eq!(r_res.get("passthrough").and_then(JsonVal::as_bool), Some(true));
        assert_eq!(r_res.get("best_synthesis"), Some(&JsonVal::Null));
        assert_eq!(
            r_res
                .get("multihop_chains")
                .and_then(JsonVal::as_arr)
                .map(|a| a.len()),
            Some(0)
        );
        assert_eq!(
            r_res
                .get("symbolic_candidates")
                .and_then(JsonVal::as_arr)
                .map(|a| a.len()),
            Some(0)
        );
        assert_eq!(r_res.get("coordinated_pair"), Some(&JsonVal::Null));
        assert_eq!(
            r_res
                .get("cross_script_phonetic_hits")
                .and_then(JsonVal::as_f64),
            Some(0.0)
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    use crate::bpack::{compile_to_bytes, Bpack, BuildOptions};
    use crate::ingest::{ingest_raw_facts, RawFact};
    use crate::index::Index;
    use crate::store::Store;
    use crate::tokenizer::O200kTokenizer;

    fn build_two_facet_engine() -> (O200kTokenizer, OverlayEngine) {
        let tok = O200kTokenizer::new();
        let mut store = Store::new();
        let mut index = Index::new();
        let raw_alpha = [RawFact {
            statement: "Alpha secret launch code is ORION-99.".into(),
            source_span: (0, 37),
            title: None,
            aliases: vec![],
        }];
        let raw_beta = [RawFact {
            statement: "Beta secret launch code is VEGA-42.".into(),
            source_span: (0, 35),
            title: None,
            aliases: vec![],
        }];
        ingest_raw_facts(&mut store, &mut index, &tok, &raw_alpha, "alpha", 20_000);
        ingest_raw_facts(&mut store, &mut index, &tok, &raw_beta, "beta", 20_000);
        let bytes = compile_to_bytes(&store, &index, &tok, &BuildOptions::default());
        let eng = OverlayEngine::from_bpack(Bpack::from_bytes(bytes).unwrap());
        (tok, eng)
    }

    #[test]
    fn issue_75_unknown_facet_is_fail_closed_across_all_mcp_search_tools() {
        let (tok, mut eng) = build_two_facet_engine();

        // Sanity check: known facet "alpha" returns alpha only.
        let ok_resp = handle_rpc_line(
            &mut eng,
            &tok,
            r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"babelea_query","arguments":{"query":"secret launch code","facet":"alpha"}}}"#,
        )
        .unwrap();
        assert!(ok_resp.contains("ORION-99"), "known facet should return alpha: {ok_resp}");
        assert!(!ok_resp.contains("VEGA-42"), "known facet must not leak beta: {ok_resp}");

        // Unknown facet must fail-closed (0 hits, no cross-facet leakage) on all 4 search tools.
        let cases = [
            (
                "babelea_query",
                r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"babelea_query","arguments":{"query":"secret launch code","facet":"nonexistent"}}}"#,
            ),
            (
                "babelea_reason",
                r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"babelea_reason","arguments":{"query":"secret launch code","facet":"nonexistent"}}}"#,
            ),
            (
                "babelea_repack",
                r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"babelea_repack","arguments":{"original_request":"secret launch code","facet":"nonexistent"}}}"#,
            ),
            (
                "babelea_hybrid_pack",
                r#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"babelea_hybrid_pack","arguments":{"query":"secret launch code","facet":"nonexistent"}}}"#,
            ),
        ];
        for (name, req) in cases {
            let resp = handle_rpc_line(&mut eng, &tok, req).unwrap();
            assert!(!resp.contains("ORION-99"), "{name} leaked alpha on unknown facet: {resp}");
            assert!(!resp.contains("VEGA-42"), "{name} leaked beta on unknown facet: {resp}");
            assert!(!resp.contains(r#""isError":true"#), "{name} should return empty result: {resp}");
        }

        // Uncompacted delta pack must also fail-closed rather than leaking other facets.
        eng.upsert_fact(&tok, "Gamma uncompacted delta secret ZETA-7.", "gamma", None, vec![], None)
            .unwrap();
        let delta_resp = handle_rpc_line(
            &mut eng,
            &tok,
            r#"{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"babelea_query","arguments":{"query":"secret","facet":"gamma"}}}"#,
        )
        .unwrap();
        assert!(!delta_resp.contains("ORION-99"), "uncompacted facet leaked alpha: {delta_resp}");
        assert!(!delta_resp.contains("VEGA-42"), "uncompacted facet leaked beta: {delta_resp}");

        // Empty string facet remains unfiltered (equivalent to omitted).
        let empty_facet_resp = handle_rpc_line(
            &mut eng,
            &tok,
            r#"{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"babelea_query","arguments":{"query":"secret launch code","facet":""}}}"#,
        )
        .unwrap();
        assert!(empty_facet_resp.contains("ORION-99") && empty_facet_resp.contains("VEGA-42"));

        // Non-string facet must be rejected instead of silently failing open.
        let bad_type_resp = handle_rpc_line(
            &mut eng,
            &tok,
            r#"{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"babelea_query","arguments":{"query":"secret launch code","facet":123}}}"#,
        )
        .unwrap();
        assert!(bad_type_resp.contains(r#""isError":true"#), "non-string facet must fail: {bad_type_resp}");
    }
}

pub mod bproof;
pub mod sigma_rpc;
pub mod sigma_bench;
