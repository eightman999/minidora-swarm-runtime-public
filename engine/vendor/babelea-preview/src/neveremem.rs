//! Built-in **Neveremem** 3-layer deterministic structural memory engine & zero-LLM write-time distiller.

use crate::normalize::{canonical_iso_date, parse_iso_day, resolve_relative_date_additive};
use crate::text_norm::{
    bm25_term_score, content_stems, is_kanji, is_katakana, is_near_duplicate, DedupSignature,
};
use crate::tokenizer::Tokenizer;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

pub const DEFAULT_NEVEREMEM_BUDGET: usize = 100;
pub const INDEX_TOKEN_BUDGET: usize = 2_000;
pub const MAX_CORE: usize = 10;
pub const MAX_RELATED: usize = 10;
pub const MAX_PINNED: usize = 5;
pub const MAX_INTENTIONS: usize = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EntryType {
    Fact,
    Episode,
    Intention,
}

impl EntryType {
    pub fn parse(s: &str) -> Self {
        match s.trim() {
            "episode" => Self::Episode,
            "intention" => Self::Intention,
            _ => Self::Fact,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Fact => "fact",
            Self::Episode => "episode",
            Self::Intention => "intention",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Depth {
    Core = 0,
    Surface = 1,
    Settled = 2,
}

impl Depth {
    pub fn parse(s: &str) -> Self {
        match s.trim() {
            "core" => Self::Core,
            "settled" => Self::Settled,
            _ => Self::Surface,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Core => "core",
            Self::Surface => "surface",
            Self::Settled => "settled",
        }
    }
}

#[derive(Clone, Debug)]
pub struct MemoryEntry {
    pub id: String,
    pub path: PathBuf,
    pub etype: EntryType,
    pub subject: String,
    pub updated: String,
    pub event_date: String,
    pub decayed: String,
    pub salience: i32,
    pub status: String,
    pub related: Vec<String>,
    pub parent: String,
    pub keywords: Vec<String>,
    pub audience: String,
    pub depth: Depth,
    pub pin: bool,
    pub ttl_days: Option<i64>,
    pub locked: bool,
    pub body: String,
}

#[derive(Clone, Debug)]
pub struct InjectionPack {
    pub core_fused: String,
    pub items: Vec<String>,
    pub typed_items: Vec<(String, EntryType)>,
    pub settled_flags: Vec<bool>,
    pub used_tokens: usize,
    pub selected_ids: Vec<String>,
}

impl InjectionPack {
    pub fn to_unlabeled_prose(&self) -> String {
        let mut parts = Vec::with_capacity(self.items.len() + 1);
        if !self.core_fused.is_empty() {
            parts.push(self.core_fused.as_str());
        }
        for it in &self.items {
            parts.push(it.as_str());
        }
        parts.join("\n")
    }

    pub fn to_non_shared_slots(&self, max_slots: usize) -> Vec<String> {
        let cap = max_slots.max(1);
        if self.items.is_empty() {
            return if self.core_fused.is_empty() {
                Vec::new()
            } else {
                vec![self.core_fused.clone()]
            };
        }
        let mut buckets: Vec<Vec<&str>> = vec![Vec::new(); self.items.len().min(cap)];
        for (i, item) in self.items.iter().enumerate() {
            let b = i % buckets.len();
            buckets[b].push(item.as_str());
        }
        buckets
            .into_iter()
            .map(|b| {
                if self.core_fused.is_empty() {
                    b.join("\n")
                } else {
                    format!("{}\n{}", self.core_fused, b.join("\n"))
                }
            })
            .collect()
    }
}

pub fn estimate_o200k_tokens(text: &str) -> usize {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return 0;
    }
    let mut tokens = 0usize;
    let mut ascii_run = 0usize;
    let mut cjk_kana_run = 0usize;

    let flush_runs = |a: &mut usize, c: &mut usize, tok: &mut usize| {
        if *a > 0 {
            *tok += (*a).div_ceil(4);
            *a = 0;
        }
        if *c > 0 {
            *tok += (*c * 11).div_ceil(10);
            *c = 0;
        }
    };

    for ch in trimmed.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            if cjk_kana_run > 0 {
                flush_runs(&mut ascii_run, &mut cjk_kana_run, &mut tokens);
            }
            ascii_run += 1;
        } else if ('\u{3040}'..='\u{30ff}').contains(&ch) || is_kanji(ch) {
            if ascii_run > 0 {
                flush_runs(&mut ascii_run, &mut cjk_kana_run, &mut tokens);
            }
            cjk_kana_run += 1;
        } else if ch.is_whitespace() {
            flush_runs(&mut ascii_run, &mut cjk_kana_run, &mut tokens);
        } else {
            flush_runs(&mut ascii_run, &mut cjk_kana_run, &mut tokens);
            tokens += 1;
        }
    }
    flush_runs(&mut ascii_run, &mut cjk_kana_run, &mut tokens);
    tokens.max(1)
}

fn split_frontmatter(raw: &str) -> Option<(&str, &str)> {
    let raw = raw.strip_prefix('\u{FEFF}').unwrap_or(raw);
    let first_end = raw.find('\n').map(|nl| nl + 1)?;
    let first_line = raw[..first_end]
        .trim_end_matches('\n')
        .trim_end_matches('\r')
        .trim_end();
    if first_line != "---" {
        return None;
    }
    let fm_start = first_end;
    let mut offset = fm_start;
    while offset < raw.len() {
        let rem = &raw[offset..];
        let (line, line_end) = match rem.find('\n') {
            Some(nl) => (&rem[..nl], offset + nl + 1),
            None => (rem, raw.len()),
        };
        if line.trim_end_matches('\r').trim_end() == "---" {
            return Some((&raw[fm_start..offset], &raw[line_end..]));
        }
        offset = line_end;
    }
    None
}

pub fn parse_entry_markdown(raw: &str, path: &Path) -> Result<MemoryEntry, String> {
    let (fm_text, body_raw) = split_frontmatter(raw)
        .ok_or_else(|| format!("missing valid frontmatter delimiters in {}", path.display()))?;

    let mut kv: HashMap<String, String> = HashMap::new();
    for line in fm_text.lines() {
        let l = line.trim();
        if l.is_empty() || l.starts_with('#') {
            continue;
        }
        if let Some((k, v)) = l.split_once(':') {
            kv.insert(k.trim().to_string(), unquote(v.trim()));
        }
    }

    let fallback_id = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("entry")
        .to_string();
    let id = kv.remove("id").unwrap_or(fallback_id);
    let etype = EntryType::parse(kv.get("type").map(String::as_str).unwrap_or("fact"));
    let subject = kv.remove("subject").unwrap_or_else(|| "self".to_string());
    let updated = kv.remove("updated").unwrap_or_default();
    let event_date = kv.remove("event_date").unwrap_or_default();
    let decayed = kv.remove("decayed").unwrap_or_default();
    let salience = kv
        .get("salience")
        .and_then(|s| s.parse::<i32>().ok())
        .unwrap_or(3)
        .clamp(0, 5);
    let status = kv.remove("status").unwrap_or_else(|| "active".to_string());
    let related = kv
        .get("related")
        .map(|s| parse_bracket_list(s))
        .unwrap_or_default();
    let parent = kv.remove("parent").unwrap_or_default();
    let keywords = kv
        .get("keywords")
        .map(|s| parse_bracket_list(s))
        .unwrap_or_default();
    let audience = kv.remove("for").unwrap_or_default();
    let depth = Depth::parse(kv.get("depth").map(String::as_str).unwrap_or("surface"));
    let pin = kv
        .get("pin")
        .map(|s| s.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    let ttl_days = kv.get("ttl_days").and_then(|s| s.parse::<i64>().ok());
    let locked = kv
        .get("locked")
        .map(|s| s.eq_ignore_ascii_case("true"))
        .unwrap_or(false);

    let body = strip_headings_and_clean_body(body_raw, &event_date);

    Ok(MemoryEntry {
        id,
        path: path.to_path_buf(),
        etype,
        subject,
        updated,
        event_date,
        decayed,
        salience,
        status,
        related,
        parent,
        keywords,
        audience,
        depth,
        pin,
        ttl_days,
        locked,
        body,
    })
}

const NEVEREMEM_FRONTMATTER_KEYS: &[&str] = &[
    "id",
    "type",
    "subject",
    "updated",
    "event_date",
    "decayed",
    "salience",
    "status",
    "related",
    "parent",
    "keywords",
    "for",
    "depth",
    "pin",
    "ttl_days",
    "locked",
];

/// Returns `true` iff `repo_dir` has an initialized `entries/` subdirectory (or is itself named `entries`).
pub fn is_initialized_memory_repo(repo_dir: &Path) -> bool {
    repo_dir.join("entries").is_dir()
        || (repo_dir.is_dir() && repo_dir.file_name().and_then(|s| s.to_str()) == Some("entries"))
}

/// Returns `true` iff `raw` carries an explicit Neveremem frontmatter block (`id` + valid `type`
/// in `{"fact", "episode", "intention"}` and zero unrecognized frontmatter keys), ensuring general
/// Obsidian / Hugo / Jekyll Markdown notes are never mistaken for mutable Neveremem entries.
pub fn is_neveremem_entry_markdown(raw: &str) -> bool {
    let Some((fm_text, _)) = split_frontmatter(raw) else {
        return false;
    };
    let mut has_id = false;
    let mut has_valid_type = false;
    for line in fm_text.lines() {
        let l = line.trim();
        if l.is_empty() || l.starts_with('#') {
            continue;
        }
        let Some((k, v)) = l.split_once(':') else {
            return false;
        };
        let key = k.trim();
        if !NEVEREMEM_FRONTMATTER_KEYS.contains(&key) {
            return false;
        }
        let val = unquote(v.trim());
        match key {
            "id" if !val.is_empty() => has_id = true,
            "type" if matches!(val.as_str(), "fact" | "episode" | "intention") => {
                has_valid_type = true;
            }
            _ => {}
        }
    }
    has_id && has_valid_type
}

fn extract_raw_markdown_body(raw: &str) -> Option<&str> {
    split_frontmatter(raw).map(|(_, body)| body)
}

fn sanitize_frontmatter_scalar(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_space = false;
    for ch in s.chars() {
        if matches!(ch, '\n' | '\r' | '\t') || (ch as u32) < 0x20 {
            if !prev_space && !out.is_empty() {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = ch == ' ';
        }
    }
    out.trim().to_string()
}

fn write_neveremem_atomic(path: &Path, content: &str) -> Result<(), String> {
    if let Ok(meta) = fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() {
            return Err(format!(
                "refusing to write through symlink {}",
                path.display()
            ));
        }
    }
    crate::bpack::write_atomic_bytes(path, content.as_bytes()).map_err(|e| e.to_string())
}

fn serialize_entry_frontmatter(e: &MemoryEntry) -> String {
    let mut out = String::from("---\n");
    out.push_str(&format!("id: {}\n", sanitize_frontmatter_scalar(&e.id)));
    out.push_str(&format!("type: {}\n", e.etype.as_str()));
    let subj = sanitize_frontmatter_scalar(&e.subject);
    out.push_str(&format!(
        "subject: {}\n",
        if subj.is_empty() { "self" } else { &subj }
    ));
    let updated = sanitize_frontmatter_scalar(&e.updated);
    if !updated.is_empty() {
        out.push_str(&format!("updated: {updated}\n"));
    }
    let event_date = sanitize_frontmatter_scalar(&e.event_date);
    if !event_date.is_empty() {
        out.push_str(&format!("event_date: {event_date}\n"));
    }
    let decayed = sanitize_frontmatter_scalar(&e.decayed);
    if !decayed.is_empty() {
        out.push_str(&format!("decayed: {decayed}\n"));
    }
    out.push_str(&format!("salience: {}\n", e.salience));
    let status = sanitize_frontmatter_scalar(&e.status);
    out.push_str(&format!(
        "status: {}\n",
        if status.is_empty() { "active" } else { &status }
    ));
    let rels: Vec<String> = e
        .related
        .iter()
        .map(|r| sanitize_frontmatter_scalar(r).replace([',', '[', ']'], " "))
        .filter(|r| !r.is_empty())
        .collect();
    out.push_str(&format!("related: [{}]\n", rels.join(", ")));
    let parent = sanitize_frontmatter_scalar(&e.parent);
    if !parent.is_empty() {
        out.push_str(&format!("parent: {parent}\n"));
    }
    if !e.keywords.is_empty() {
        let kws: Vec<String> = e
            .keywords
            .iter()
            .map(|k| sanitize_frontmatter_scalar(k).replace([',', '[', ']'], " "))
            .filter(|k| !k.is_empty())
            .collect();
        if !kws.is_empty() {
            out.push_str(&format!("keywords: [{}]\n", kws.join(", ")));
        }
    }
    let audience = sanitize_frontmatter_scalar(&e.audience);
    if !audience.is_empty() {
        out.push_str(&format!("for: {audience}\n"));
    }
    if e.depth != Depth::Surface {
        out.push_str(&format!("depth: {}\n", e.depth.as_str()));
    }
    if e.pin {
        out.push_str("pin: true\n");
    }
    if let Some(ttl) = e.ttl_days {
        out.push_str(&format!("ttl_days: {ttl}\n"));
    }
    if e.locked {
        out.push_str("locked: true\n");
    }
    out.push_str("---\n\n");
    out
}

pub fn serialize_entry_markdown(e: &MemoryEntry) -> String {
    let mut out = serialize_entry_frontmatter(e);
    out.push_str(e.body.trim());
    out.push('\n');
    out
}

fn serialize_entry_preserving_disk_body(e: &MemoryEntry) -> String {
    if let Ok(existing_raw) = fs::read_to_string(&e.path) {
        if let Some(raw_body) = extract_raw_markdown_body(&existing_raw) {
            let trimmed = raw_body.trim();
            if !trimmed.is_empty() {
                let mut out = serialize_entry_frontmatter(e);
                out.push_str(trimmed);
                out.push('\n');
                return out;
            }
        }
    }
    serialize_entry_markdown(e)
}

pub fn load_memory_repo(repo_dir: &Path) -> Result<Vec<MemoryEntry>, String> {
    let entries_dir = if repo_dir.join("entries").is_dir() {
        repo_dir.join("entries")
    } else if repo_dir.is_dir() {
        repo_dir.to_path_buf()
    } else {
        return Ok(Vec::new());
    };
    let rd = fs::read_dir(&entries_dir)
        .map_err(|e| format!("cannot read entries dir {}: {e}", entries_dir.display()))?;
    let mut paths: Vec<PathBuf> = rd
        .filter_map(|r| r.ok().map(|e| e.path()))
        .filter(|p| {
            fs::symlink_metadata(p)
                .map(|m| !m.file_type().is_symlink() && m.file_type().is_file())
                .unwrap_or(false)
        })
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("md"))
        .filter(|p| p.file_name().and_then(|s| s.to_str()) != Some("INDEX.md"))
        .collect();
    paths.sort();

    let mut entries = Vec::with_capacity(paths.len());
    for p in paths {
        let raw =
            fs::read_to_string(&p).map_err(|e| format!("failed to read {}: {e}", p.display()))?;
        if is_neveremem_entry_markdown(&raw) {
            entries.push(parse_entry_markdown(&raw, &p)?);
        }
    }
    Ok(entries)
}

pub fn inject_within_budget_with_tokenizer<T: Tokenizer>(
    tokenizer: &T,
    entries: &[MemoryEntry],
    query: &str,
    budget_tokens: usize,
    today_iso: Option<&str>,
    audience_filter: Option<&str>,
) -> InjectionPack {
    inject_within_budget_impl(entries, query, budget_tokens, today_iso, audience_filter, |s| {
        tokenizer.encode_text(s).len().max(1)
    })
}

pub fn inject_within_budget(
    entries: &[MemoryEntry],
    query: &str,
    budget_tokens: usize,
    today_iso: Option<&str>,
    audience_filter: Option<&str>,
) -> InjectionPack {
    inject_within_budget_impl(
        entries,
        query,
        budget_tokens,
        today_iso,
        audience_filter,
        estimate_o200k_tokens,
    )
}

fn inject_within_budget_impl<F: Fn(&str) -> usize>(
    entries: &[MemoryEntry],
    query: &str,
    budget_tokens: usize,
    today_iso: Option<&str>,
    audience_filter: Option<&str>,
    count_tokens: F,
) -> InjectionPack {
    if budget_tokens == 0 {
        return InjectionPack {
            core_fused: String::new(),
            items: Vec::new(),
            typed_items: Vec::new(),
            settled_flags: Vec::new(),
            used_tokens: 0,
            selected_ids: Vec::new(),
        };
    }
    let budget = budget_tokens;
    let today_days = today_iso.and_then(parse_iso_day);

    let active: Vec<&MemoryEntry> = entries
        .iter()
        .filter(|e| e.status == "active" && !e.body.is_empty())
        .filter(|e| {
            if let Some(aud) = audience_filter {
                e.audience.is_empty() || e.audience == aud
            } else {
                true
            }
        })
        .filter(|e| {
            if let (Some(ttl), Some(now_d), Some(upd_d)) =
                (e.ttl_days, today_days, parse_iso_day(&e.updated))
            {
                now_d - upd_d <= ttl
            } else {
                true
            }
        })
        .collect();

    let mut used_tokens = 0usize;
    let mut selected_ids = Vec::new();
    let mut dedup_pool: Vec<DedupSignature> = Vec::new();

    let mut core_entries: Vec<&MemoryEntry> = active
        .iter()
        .copied()
        .filter(|e| e.depth == Depth::Core)
        .collect();
    core_entries.sort_by(|a, b| b.salience.cmp(&a.salience).then_with(|| a.id.cmp(&b.id)));
    core_entries.truncate(MAX_CORE);

    let mut core_sentences = Vec::new();
    for ce in core_entries {
        for sent in split_clean_sentences(&ce.body) {
            let cost = count_tokens(&sent);
            if used_tokens + cost <= budget {
                let sig = DedupSignature::from_text(&sent);
                if !is_near_duplicate(&sig, &dedup_pool) {
                    used_tokens += cost;
                    dedup_pool.push(sig);
                    core_sentences.push(sent);
                    if !selected_ids.contains(&ce.id) {
                        selected_ids.push(ce.id.clone());
                    }
                }
            }
        }
    }
    let mut core_fused = String::new();
    for s in &core_sentences {
        if !core_fused.is_empty() {
            let prev_cjk = core_fused
                .chars()
                .last()
                .is_some_and(|c| matches!(c, '。' | '！' | '？') || ('\u{3040}'..='\u{30ff}').contains(&c) || is_kanji(c));
            if !prev_cjk {
                core_fused.push(' ');
            }
        }
        core_fused.push_str(s);
    }

    let non_core: Vec<&MemoryEntry> = active
        .iter()
        .copied()
        .filter(|e| e.depth != Depth::Core)
        .collect();
    let bm25_map = score_entries_bm25(&non_core, query);

    let mut pinned: Vec<&MemoryEntry> = non_core.iter().copied().filter(|e| e.pin).collect();
    pinned.sort_by(|a, b| b.salience.cmp(&a.salience).then_with(|| a.id.cmp(&b.id)));
    pinned.truncate(MAX_PINNED);

    let mut intentions: Vec<&MemoryEntry> = non_core
        .iter()
        .copied()
        .filter(|e| e.etype == EntryType::Intention && !e.pin)
        .collect();
    intentions.sort_by(|a, b| {
        let sa = bm25_map.get(&a.id).copied().unwrap_or(0.0);
        let sb = bm25_map.get(&b.id).copied().unwrap_or(0.0);
        sb.total_cmp(&sa)
            .then_with(|| b.salience.cmp(&a.salience))
            .then_with(|| a.id.cmp(&b.id))
    });
    intentions.truncate(MAX_INTENTIONS);

    let mut relevant: Vec<(&MemoryEntry, f64)> = non_core
        .iter()
        .copied()
        .filter(|e| !e.pin && e.etype != EntryType::Intention)
        .filter_map(|e| {
            let s = bm25_map.get(&e.id).copied().unwrap_or(0.0);
            if s > 0.0 {
                let depth_mult = if e.depth == Depth::Surface {
                    1.20
                } else {
                    0.90
                };
                let sal_mult = 1.0 + 0.06 * (e.salience as f64);
                Some((e, s * depth_mult * sal_mult))
            } else {
                None
            }
        })
        .collect();
    relevant.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| a.0.depth.cmp(&b.0.depth))
            .then_with(|| a.0.id.cmp(&b.0.id))
    });
    relevant.truncate(MAX_RELATED);

    let mut ordered_candidates: Vec<&MemoryEntry> = Vec::new();
    for p in &pinned {
        ordered_candidates.push(p);
    }
    for (re, _) in &relevant {
        if !ordered_candidates.iter().any(|x| x.id == re.id) {
            ordered_candidates.push(re);
        }
    }
    for it in &intentions {
        if !ordered_candidates.iter().any(|x| x.id == it.id) {
            ordered_candidates.push(it);
        }
    }

    let q_terms = content_stems(query);
    let mut items = Vec::new();
    let mut typed_items = Vec::new();
    let mut settled_flags = Vec::new();

    for cand in ordered_candidates {
        if used_tokens >= budget {
            break;
        }
        let mut sents = split_clean_sentences(&cand.body);
        if sents.len() > 1 && !q_terms.is_empty() {
            sents.sort_by(|a, b| {
                let oa = sentence_overlap_score(a, query, &q_terms);
                let ob = sentence_overlap_score(b, query, &q_terms);
                ob.total_cmp(&oa)
            });
        }
        for sent in sents {
            let cost = count_tokens(&sent);
            if used_tokens + cost > budget {
                continue;
            }
            let sig = DedupSignature::from_text(&sent);
            if is_near_duplicate(&sig, &dedup_pool) {
                continue;
            }
            used_tokens += cost;
            dedup_pool.push(sig);
            typed_items.push((sent.clone(), cand.etype));
            settled_flags.push(cand.depth == Depth::Settled);
            items.push(sent);
            if !selected_ids.contains(&cand.id) {
                selected_ids.push(cand.id.clone());
            }
        }
    }

    InjectionPack {
        core_fused,
        items,
        typed_items,
        settled_flags,
        used_tokens,
        selected_ids,
    }
}

pub fn compress_pack_to_budget_with_tokenizer<T: Tokenizer>(
    tokenizer: &T,
    raw_pack: &str,
    query: &str,
    budget_tokens: usize,
) -> InjectionPack {
    compress_raw_pack_impl(raw_pack, query, budget_tokens, |s| {
        tokenizer.encode_text(s).len().max(1)
    })
}

pub fn compress_raw_pack_to_budget(
    raw_pack: &str,
    query: &str,
    budget_tokens: usize,
) -> InjectionPack {
    compress_raw_pack_impl(raw_pack, query, budget_tokens, estimate_o200k_tokens)
}

fn compress_raw_pack_impl<F: Fn(&str) -> usize>(
    raw_pack: &str,
    query: &str,
    budget_tokens: usize,
    count_tokens: F,
) -> InjectionPack {
    if budget_tokens == 0 {
        return InjectionPack {
            core_fused: String::new(),
            items: Vec::new(),
            typed_items: Vec::new(),
            settled_flags: Vec::new(),
            used_tokens: 0,
            selected_ids: Vec::new(),
        };
    }
    let budget = budget_tokens;
    let q_terms = content_stems(query);

    let mut candidates: Vec<(f64, usize, String)> = Vec::new();
    let normalized_pack = raw_pack.replace("<|endoftext|>", "\n");
    for (ord, chunk) in normalized_pack
        .split('\n')
        .flat_map(|l| l.split(" | "))
        .enumerate()
    {
        let mut s = chunk.trim();
        for tag in ["[CURRENT]", "[PAST]", "根拠:", "記憶:"] {
            if let Some(rest) = s.strip_prefix(tag) {
                s = rest.trim();
            }
        }
        if s.is_empty() || s.starts_with('#') || s == "---" {
            continue;
        }
        let is_current = chunk.contains("[CURRENT]");
        for sent in split_clean_sentences(s) {
            let base = sentence_overlap_score(&sent, query, &q_terms)
                + if is_current { 0.35 } else { 0.0 };
            candidates.push((base, ord, sent));
        }
    }

    candidates.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

    let mut used_tokens = 0usize;
    let mut items = Vec::new();
    let mut typed_items = Vec::new();
    let mut dedup_pool = Vec::new();

    for (_, _, sent) in candidates {
        let cost = count_tokens(&sent);
        if used_tokens + cost > budget {
            continue;
        }
        let sig = DedupSignature::from_text(&sent);
        if is_near_duplicate(&sig, &dedup_pool) {
            continue;
        }
        used_tokens += cost;
        dedup_pool.push(sig);
        typed_items.push((sent.clone(), EntryType::Fact));
        items.push(sent);
    }

    let settled_flags = vec![false; items.len()];
    InjectionPack {
        core_fused: String::new(),
        items,
        typed_items,
        settled_flags,
        used_tokens,
        selected_ids: Vec::new(),
    }
}

pub fn apply_deterministic_decay(
    repo_dir: &Path,
    today_iso: &str,
) -> Result<(usize, usize), String> {
    let now_days = parse_iso_day(today_iso)
        .ok_or_else(|| format!("invalid ISO date '{today_iso}' (expected YYYY-MM-DD)"))?;
    if !is_initialized_memory_repo(repo_dir) {
        return Ok((0, 0));
    }
    let root_dir = repo_root_dir(repo_dir);
    let _lock = NeverememLockGuard::acquire(root_dir)?;
    let archive_dir = root_dir.join("archive");
    let entries = load_memory_repo(root_dir)?;

    let mut updated_count = 0usize;
    let mut archived_count = 0usize;

    for mut e in entries {
        if e.locked {
            continue;
        }
        let ref_date = if !e.decayed.is_empty() {
            &e.decayed
        } else {
            &e.updated
        };
        let elapsed_since_upd = parse_iso_day(&e.updated)
            .map(|d| now_days - d)
            .unwrap_or(0);
        let ref_day_opt = parse_iso_day(ref_date);
        let elapsed_since_dec = ref_day_opt.map(|d| now_days - d).unwrap_or(0);

        let mut should_archive = false;
        if e.etype == EntryType::Intention && matches!(e.status.as_str(), "done" | "dropped") {
            should_archive = true;
        }
        if let Some(ttl) = e.ttl_days {
            if elapsed_since_upd > ttl {
                should_archive = true;
            }
        }

        let mut changed = false;
        if !should_archive {
            if matches!(e.etype, EntryType::Fact | EntryType::Episode)
                && e.depth == Depth::Surface
                && elapsed_since_upd >= 30
            {
                e.depth = Depth::Settled;
                changed = true;
            }
            match e.etype {
                EntryType::Episode if elapsed_since_dec >= 30 => {
                    let steps = (elapsed_since_dec / 30) as i32;
                    e.salience = (e.salience - steps).max(0);
                    let next_dec_day = ref_day_opt
                        .map(|d| d + (steps as i64) * 30)
                        .unwrap_or(now_days);
                    e.decayed = canonical_iso_date(next_dec_day);
                    changed = true;
                    if e.salience == 0 {
                        should_archive = true;
                    }
                }
                EntryType::Fact if elapsed_since_dec >= 90 => {
                    let steps = (elapsed_since_dec / 90) as i32;
                    e.salience = (e.salience - steps).max(1);
                    let next_dec_day = ref_day_opt
                        .map(|d| d + (steps as i64) * 90)
                        .unwrap_or(now_days);
                    e.decayed = canonical_iso_date(next_dec_day);
                    changed = true;
                }
                _ => {}
            }
        }

        if should_archive {
            fs::create_dir_all(&archive_dir).map_err(|err| err.to_string())?;
            let fname = e
                .path
                .file_name()
                .ok_or_else(|| "invalid entry filename".to_string())?;
            let stem = Path::new(fname)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("entry");
            let ext = Path::new(fname).extension().and_then(|s| s.to_str());
            let rendered = serialize_entry_preserving_disk_body(&e);
            write_archive_entry_exclusive(&archive_dir, fname, stem, ext, &rendered)?;
            fs::remove_file(&e.path).map_err(|err| err.to_string())?;
            archived_count += 1;
        } else if changed {
            let rendered = serialize_entry_preserving_disk_body(&e);
            write_neveremem_atomic(&e.path, &rendered)?;
            updated_count += 1;
        }
    }

    Ok((updated_count, archived_count))
}

struct NeverememLockGuard {
    #[cfg(unix)]
    _file: fs::File,
    #[cfg(not(unix))]
    lock_path: PathBuf,
}

impl NeverememLockGuard {
    fn acquire(root_dir: &Path) -> Result<Self, String> {
        fs::create_dir_all(root_dir)
            .map_err(|e| format!("failed to create {}: {e}", root_dir.display()))?;
        let lock_path = root_dir.join(".neveremem.lock");
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            const LOCK_EX: i32 = 2;
            extern "C" {
                fn flock(fd: i32, operation: i32) -> i32;
            }
            let f = fs::OpenOptions::new()
                .create(true)
                .truncate(false)
                .read(true)
                .write(true)
                .open(&lock_path)
                .map_err(|e| format!("failed to open {}: {e}", lock_path.display()))?;
            loop {
                let rc = unsafe { flock(f.as_raw_fd(), LOCK_EX) };
                if rc == 0 {
                    break;
                }
                let err = std::io::Error::last_os_error();
                if err.kind() != std::io::ErrorKind::Interrupted {
                    return Err(format!("failed to lock {}: {err}", lock_path.display()));
                }
            }
            Ok(Self { _file: f })
        }
        #[cfg(not(unix))]
        {
            for _ in 0..200 {
                match fs::OpenOptions::new()
                    .write(true)
                    .create_new(true)
                    .open(&lock_path)
                {
                    Ok(_) => return Ok(Self { lock_path }),
                    Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                        std::thread::sleep(std::time::Duration::from_millis(10));
                    }
                    Err(e) => return Err(format!("failed to lock {}: {e}", lock_path.display())),
                }
            }
            Err(format!("timed out waiting for lock {}", lock_path.display()))
        }
    }
}

#[cfg(not(unix))]
impl Drop for NeverememLockGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.lock_path);
    }
}

fn write_archive_entry_exclusive(
    archive_dir: &Path,
    fname: &std::ffi::OsStr,
    stem: &str,
    ext: Option<&str>,
    content: &str,
) -> Result<PathBuf, String> {
    use std::io::Write as _;
    let mut suffix = 1usize;
    loop {
        let dst = if suffix == 1 {
            archive_dir.join(fname)
        } else {
            let cand_name = match ext {
                Some(ex) if !ex.is_empty() => format!("{stem}-{suffix}.{ex}"),
                _ => format!("{stem}-{suffix}"),
            };
            archive_dir.join(cand_name)
        };
        match fs::OpenOptions::new().write(true).create_new(true).open(&dst) {
            Ok(mut f) => {
                if let Err(e) = f.write_all(content.as_bytes()).and_then(|_| f.sync_all()) {
                    drop(f);
                    let _ = fs::remove_file(&dst);
                    return Err(format!("failed to write archive {}: {e}", dst.display()));
                }
                return Ok(dst);
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                suffix = suffix.saturating_add(1);
            }
            Err(e) => {
                return Err(format!("failed to create archive {}: {e}", dst.display()));
            }
        }
    }
}

fn repo_root_dir(repo_dir: &Path) -> &Path {
    if repo_dir.file_name().and_then(|s| s.to_str()) == Some("entries") {
        repo_dir.parent().unwrap_or(repo_dir)
    } else {
        repo_dir
    }
}

fn is_babelea_owned_index_md(raw: &str) -> bool {
    let norm = raw.replace("\r\n", "\n");
    let Some(rest) = norm.strip_prefix("# INDEX\n") else {
        return false;
    };
    for line in rest.lines() {
        let t = line.trim();
        if t.is_empty() {
            continue;
        }
        if !(t.starts_with("- `") && t.contains(") — ")) {
            return false;
        }
    }
    true
}

fn is_babelea_owned_index_json(raw: &str) -> bool {
    let trimmed = raw.trim();
    if !(trimmed.starts_with('[') && trimmed.ends_with(']')) {
        return false;
    }
    let inner = trimmed[1..trimmed.len() - 1].trim();
    if inner.is_empty() {
        return true;
    }
    for line in inner.lines() {
        let row = line.trim().trim_end_matches(',');
        if row.is_empty() {
            continue;
        }
        let valid = row.starts_with("{\"id\":\"")
            && row.contains("\",\"type\":\"")
            && row.contains("\",\"subject\":\"")
            && row.contains("\",\"salience\":")
            && row.contains(",\"depth\":\"")
            && row.contains("\",\"status\":\"")
            && row.contains("\",\"pin\":")
            && row.ends_with('}');
        if !valid {
            return false;
        }
    }
    true
}

fn ensure_index_destinations_safe(root_dir: &Path) -> Result<(), String> {
    if !root_dir.is_dir() {
        return Ok(());
    }
    let rd = fs::read_dir(root_dir)
        .map_err(|e| format!("cannot inspect repo dir {}: {e}", root_dir.display()))?;
    for item in rd.flatten() {
        let fname_os = item.file_name();
        let fname = fname_os.to_string_lossy();
        let p = item.path();
        if fname.eq_ignore_ascii_case("index.md") {
            let meta = fs::symlink_metadata(&p)
                .map_err(|e| format!("cannot inspect {}: {e}", p.display()))?;
            if fname != "INDEX.md" || meta.file_type().is_symlink() || !meta.is_file() {
                return Err(format!(
                    "refusing to overwrite non-Babelea index file {}",
                    p.display()
                ));
            }
            let raw = fs::read_to_string(&p)
                .map_err(|e| format!("cannot read {}: {e}", p.display()))?;
            if !is_babelea_owned_index_md(&raw) {
                return Err(format!(
                    "refusing to overwrite non-Babelea INDEX.md at {}",
                    p.display()
                ));
            }
        } else if fname.eq_ignore_ascii_case("index.json") {
            let meta = fs::symlink_metadata(&p)
                .map_err(|e| format!("cannot inspect {}: {e}", p.display()))?;
            if fname != "index.json" || meta.file_type().is_symlink() || !meta.is_file() {
                return Err(format!(
                    "refusing to overwrite non-Babelea index file {}",
                    p.display()
                ));
            }
            let raw = fs::read_to_string(&p)
                .map_err(|e| format!("cannot read {}: {e}", p.display()))?;
            if !is_babelea_owned_index_json(&raw) {
                return Err(format!(
                    "refusing to overwrite non-Babelea index.json at {}",
                    p.display()
                ));
            }
        }
    }
    Ok(())
}

fn dir_contains_neveremem_entry(dir: &Path) -> bool {
    let Ok(rd) = fs::read_dir(dir) else {
        return false;
    };
    for item in rd.flatten() {
        let p = item.path();
        let Ok(meta) = fs::symlink_metadata(&p) else {
            continue;
        };
        if meta.file_type().is_symlink() || !meta.is_file() {
            continue;
        }
        if p.extension().and_then(|s| s.to_str()) == Some("md") {
            if let Ok(raw) = fs::read_to_string(&p) {
                if is_neveremem_entry_markdown(&raw) {
                    return true;
                }
            }
        }
    }
    false
}

fn has_babelea_owned_index_pair(root_dir: &Path) -> bool {
    if ensure_index_destinations_safe(root_dir).is_err() {
        return false;
    }
    let Ok(rd) = fs::read_dir(root_dir) else {
        return false;
    };
    let mut saw_md = false;
    let mut saw_json = false;
    for item in rd.flatten() {
        let fname = item.file_name();
        let s = fname.to_string_lossy();
        let p = item.path();
        let Ok(meta) = fs::symlink_metadata(&p) else {
            continue;
        };
        if meta.file_type().is_symlink() || !meta.is_file() {
            continue;
        }
        if s == "INDEX.md" {
            saw_md = true;
        } else if s == "index.json" {
            saw_json = true;
        }
    }
    saw_md || saw_json
}

/// Safely refresh `INDEX.md` and `index.json` after `apply_deterministic_decay`:
/// skips unrelated directories that merely happen to contain an empty `entries/` folder
/// (leaving any foreign `INDEX.md`, `index.md`, or `index.json` untouched), while still
/// refreshing genuine Babelea stores—including when the last active entry was just archived.
pub fn refresh_repository_index_after_decay(
    repo_dir: &Path,
    updated_count: usize,
    archived_count: usize,
) -> Result<usize, String> {
    if !is_initialized_memory_repo(repo_dir) {
        return Ok(0);
    }
    let root = repo_root_dir(repo_dir);
    let entries_dir = if root.join("entries").is_dir() {
        root.join("entries")
    } else {
        repo_dir.to_path_buf()
    };
    let has_store_evidence = updated_count > 0
        || archived_count > 0
        || dir_contains_neveremem_entry(&entries_dir)
        || dir_contains_neveremem_entry(&root.join("archive"))
        || has_babelea_owned_index_pair(root);
    if !has_store_evidence {
        return Ok(0);
    }
    ensure_index_destinations_safe(root)?;
    build_repository_index(root)
}

pub fn build_repository_index(repo_dir: &Path) -> Result<usize, String> {
    let root_dir = repo_root_dir(repo_dir);
    ensure_index_destinations_safe(root_dir)?;
    let mut entries = load_memory_repo(root_dir)?;
    entries.sort_by(|a, b| b.salience.cmp(&a.salience).then_with(|| a.id.cmp(&b.id)));

    let mut index_md = String::from("# INDEX\n\n");
    let mut used = estimate_o200k_tokens(&index_md);
    let mut by_subject: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut by_parent: BTreeMap<String, Vec<String>> = BTreeMap::new();

    let mut json_rows = Vec::with_capacity(entries.len());
    for e in &entries {
        let title = sanitize_frontmatter_scalar(&first_summary_line(&e.body));
        let safe_id = sanitize_frontmatter_scalar(&e.id);
        let safe_subject = sanitize_frontmatter_scalar(&e.subject);
        let line = format!(
            "- `{}` ({} / {}) — {}\n",
            safe_id,
            e.etype.as_str(),
            safe_subject,
            title
        );
        let c = estimate_o200k_tokens(&line);
        if used + c <= INDEX_TOKEN_BUDGET {
            index_md.push_str(&line);
            used += c;
        } else {
            by_subject
                .entry(e.subject.clone())
                .or_default()
                .push(line.clone());
        }
        if !e.parent.is_empty() {
            by_parent.entry(e.parent.clone()).or_default().push(line);
        }
        json_rows.push(format!(
            "  {{\"id\":\"{}\",\"type\":\"{}\",\"subject\":\"{}\",\"salience\":{},\"depth\":\"{}\",\"status\":\"{}\",\"pin\":{}}}",
            json_str_inner(&e.id),
            e.etype.as_str(),
            json_str_inner(&e.subject),
            e.salience,
            e.depth.as_str(),
            json_str_inner(&e.status),
            e.pin
        ));
    }

    write_neveremem_atomic(&root_dir.join("INDEX.md"), &index_md)?;
    let index_json = format!("[\n{}\n]\n", json_rows.join(",\n"));
    write_neveremem_atomic(&root_dir.join("index.json"), &index_json)?;

    if !by_subject.is_empty() || !by_parent.is_empty() {
        let sub_root = root_dir.join("index");
        fs::create_dir_all(&sub_root).map_err(|e| e.to_string())?;
        for (subj, lines) in by_subject {
            let safe = sanitize_rel_path(&subj);
            let p = sub_root.join(format!("subject-{safe}.md"));
            if let Some(parent_dir) = p.parent() {
                fs::create_dir_all(parent_dir).map_err(|e| e.to_string())?;
            }
            write_neveremem_atomic(&p, &lines.concat())?;
        }
        for (par, lines) in by_parent {
            let rel = sanitize_rel_path(&par);
            let p = sub_root.join(format!("{rel}.md"));
            if let Some(parent_dir) = p.parent() {
                fs::create_dir_all(parent_dir).map_err(|e| e.to_string())?;
            }
            write_neveremem_atomic(&p, &lines.concat())?;
        }
    }

    Ok(entries.len())
}

#[derive(Clone, Debug)]
pub struct IngestOptions {
    pub today_iso: String,
    pub subject_override: Option<String>,
    pub salience_override: Option<i32>,
    pub audience: Option<String>,
    pub force_core: bool,
    pub pin: bool,
}

impl Default for IngestOptions {
    fn default() -> Self {
        Self {
            today_iso: "2026-12-14".to_string(),
            subject_override: None,
            salience_override: None,
            audience: None,
            force_core: false,
            pin: false,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct IngestReport {
    pub created_ids: Vec<String>,
    pub updated_ids: Vec<String>,
    pub superseded_ids: Vec<String>,
    pub total_active: usize,
}

pub fn ingest_raw_text_to_repo(
    repo_dir: &Path,
    raw_text: &str,
    opts: &IngestOptions,
) -> Result<IngestReport, String> {
    let root_dir = repo_root_dir(repo_dir);
    let _lock = NeverememLockGuard::acquire(root_dir)?;
    let entries_dir = root_dir.join("entries");
    fs::create_dir_all(&entries_dir)
        .map_err(|e| format!("failed to create {}: {e}", entries_dir.display()))?;

    let mut existing = load_memory_repo(root_dir)?;
    let mut report = IngestReport::default();
    let base_day = parse_iso_day(&opts.today_iso);

    let statements = extract_ingest_statements(raw_text);
    for stmt in statements {
        let etype = classify_ingest_type(&stmt);
        let subject = match opts.subject_override.as_deref() {
            Some(s) if !s.is_empty() && s != "auto" => s.to_string(),
            _ => classify_ingest_subject(&stmt, etype).to_string(),
        };
        let depth = if opts.force_core || is_core_persona_statement(&stmt, &subject) {
            Depth::Core
        } else {
            Depth::Surface
        };
        let salience = opts
            .salience_override
            .unwrap_or_else(|| score_ingest_salience(&stmt, etype, depth))
            .clamp(1, 5);

        let grounded_preview = if let Some(day) = base_day {
            resolve_relative_date_additive(&stmt, day)
        } else {
            stmt.clone()
        };
        let new_sig = DedupSignature::from_text(&grounded_preview);

        let mut confirmed_idx = None;
        for (idx, old) in existing.iter().enumerate() {
            let old_sig = DedupSignature::from_text(&old.body);
            if is_near_duplicate(&new_sig, std::slice::from_ref(&old_sig)) {
                confirmed_idx = Some(idx);
                break;
            }
        }
        if let Some(idx) = confirmed_idx {
            let old = &mut existing[idx];
            old.updated = opts.today_iso.clone();
            old.salience = old.salience.max(salience);
            if old.status != "active" {
                old.status = "active".to_string();
            }
            if old.depth == Depth::Settled && depth == Depth::Surface {
                old.depth = Depth::Surface;
            }
            if opts.pin {
                old.pin = true;
            }
            write_neveremem_atomic(&old.path, &serialize_entry_preserving_disk_body(old))?;
            if !report.updated_ids.contains(&old.id) {
                report.updated_ids.push(old.id.clone());
            }
            continue;
        }

        let keywords = extract_ingest_keywords(&stmt);
        let new_id = generate_deterministic_entry_id(etype, &stmt, &existing);
        let new_topic = extract_statement_topic_head(&stmt);

        let mut related_ids: Vec<String> = Vec::new();
        for old in &mut existing {
            let mut linked = false;
            if etype != EntryType::Intention
                && old.etype != EntryType::Intention
                && old.depth == Depth::Surface
                && !old.locked
                && !new_topic.is_empty()
            {
                let old_topic = extract_statement_topic_head(&old.body);
                if old_topic == new_topic && is_superseding_conflict(&old.body, &grounded_preview) {
                    old.depth = Depth::Settled;
                    old.salience = (old.salience - 1).max(1);
                    if !old.related.contains(&new_id) && old.related.len() < MAX_RELATED {
                        old.related.push(new_id.clone());
                    }
                    write_neveremem_atomic(&old.path, &serialize_entry_preserving_disk_body(old))?;
                    if !report.superseded_ids.contains(&old.id) {
                        report.superseded_ids.push(old.id.clone());
                    }
                    linked = true;
                }
            }

            if !linked && shares_strong_keyword_bridge(&keywords, &old.keywords, &old.body) {
                if !old.related.contains(&new_id) && old.related.len() < MAX_RELATED {
                    old.related.push(new_id.clone());
                    write_neveremem_atomic(&old.path, &serialize_entry_preserving_disk_body(old))?;
                }
                linked = true;
            }

            if linked && !related_ids.contains(&old.id) && related_ids.len() < MAX_RELATED {
                related_ids.push(old.id.clone());
            }
        }

        let path = entries_dir.join(format!("{new_id}.md"));
        let entry = MemoryEntry {
            id: new_id.clone(),
            path: path.clone(),
            etype,
            subject,
            updated: opts.today_iso.clone(),
            event_date: if has_relative_date_token(&stmt) || etype == EntryType::Episode {
                opts.today_iso.clone()
            } else {
                String::new()
            },
            decayed: String::new(),
            salience,
            status: "active".to_string(),
            related: related_ids,
            parent: String::new(),
            keywords,
            audience: opts.audience.clone().unwrap_or_default(),
            depth,
            pin: opts.pin,
            ttl_days: None,
            locked: depth == Depth::Core,
            body: grounded_preview,
        };
        write_neveremem_atomic(&path, &serialize_entry_markdown(&entry))?;
        report.created_ids.push(new_id);
        existing.push(entry);
    }

    report.total_active = build_repository_index(root_dir)?;
    Ok(report)
}

fn score_entries_bm25(entries: &[&MemoryEntry], query: &str) -> HashMap<String, f64> {
    let mut scores = HashMap::new();
    let q_terms = content_stems(query);
    let q_phon = crate::reasoning::extract_phonetic_tokens(query);
    if entries.is_empty() || (q_terms.is_empty() && q_phon.is_empty()) {
        return scores;
    }

    let n_docs = entries.len() as f64;
    let mut doc_tfs: Vec<HashMap<String, usize>> = Vec::with_capacity(entries.len());
    let mut doc_phons: Vec<Vec<crate::reasoning::PhoneticToken>> =
        Vec::with_capacity(if q_phon.is_empty() { 0 } else { entries.len() });
    let mut doc_lens: Vec<usize> = Vec::with_capacity(entries.len());
    let mut df: HashMap<String, usize> = HashMap::new();

    for e in entries {
        let mut combined = e.body.clone();
        for kw in &e.keywords {
            combined.push(' ');
            combined.push_str(kw);
        }
        if !e.event_date.is_empty() {
            combined.push(' ');
            combined.push_str(&e.event_date);
        }
        if !q_phon.is_empty() {
            doc_phons.push(crate::reasoning::extract_phonetic_tokens(&combined));
        }
        let toks = content_stems(&combined);
        doc_lens.push(toks.len().max(1));
        let mut tf = HashMap::new();
        let mut seen = HashSet::new();
        for t in toks {
            *tf.entry(t.clone()).or_insert(0) += 1;
            if seen.insert(t.clone()) {
                *df.entry(t).or_insert(0) += 1;
            }
        }
        doc_tfs.push(tf);
    }

    let avgdl = (doc_lens.iter().sum::<usize>() as f64 / n_docs).max(1.0);
    let mut base_scores = vec![0.0f64; entries.len()];
    for (idx, tf_map) in doc_tfs.iter().enumerate() {
        let dl = doc_lens[idx] as f64;
        let mut s = 0.0f64;
        for qt in &q_terms {
            if let Some(&f) = tf_map.get(qt) {
                let doc_freq = df.get(qt).copied().unwrap_or(1) as f64;
                let idf = ((n_docs - doc_freq + 0.5) / (doc_freq + 0.5) + 1.0).ln();
                s += bm25_term_score(f as f64, dl, avgdl, idf, 1.2, 0.75);
            }
        }
        if !q_phon.is_empty() {
            let xhits =
                crate::reasoning::count_cross_script_phonetic_hits(&q_phon, &doc_phons[idx]);
            if xhits > 0 {
                s += (xhits as f64) * 2.4;
            }
        }
        base_scores[idx] = s;
    }

    let id_to_idx: HashMap<&str, usize> = entries
        .iter()
        .enumerate()
        .map(|(i, e)| (e.id.as_str(), i))
        .collect();
    let mut final_scores = base_scores.clone();
    for (idx, e) in entries.iter().enumerate() {
        if base_scores[idx] > 0.0 {
            for rel_id in &e.related {
                if let Some(&target_i) = id_to_idx.get(rel_id.as_str()) {
                    final_scores[target_i] += 0.25 * base_scores[idx];
                }
            }
        }
    }

    for (idx, e) in entries.iter().enumerate() {
        if final_scores[idx] > 0.0 {
            scores.insert(e.id.clone(), final_scores[idx]);
        }
    }
    scores
}

fn sentence_overlap_score(sent: &str, query: &str, q_terms: &[String]) -> f64 {
    if q_terms.is_empty() {
        return 1.0;
    }
    let s_terms: HashSet<String> = content_stems(sent).into_iter().collect();
    let s_phon = crate::reasoning::extract_phonetic_tokens(sent);
    let xscript_stems = crate::reasoning::cross_script_covered_query_stems(query, &s_phon);
    let hits = q_terms
        .iter()
        .filter(|qt| s_terms.contains(*qt) || xscript_stems.contains(*qt))
        .count();
    hits as f64 / (q_terms.len() as f64)
}

fn is_sentence_period_abbreviation(cur_with_dot: &str) -> bool {
    let without_dot = cur_with_dot.strip_suffix('.').unwrap_or(cur_with_dot);
    let token = without_dot
        .rsplit(|c: char| c.is_whitespace() || matches!(c, '(' | '[' | '"' | '\'' | '—' | '–'))
        .next()
        .unwrap_or("");
    if token.is_empty() {
        return true;
    }
    // Single-letter initials (e.g., "J.") or multi-dot abbreviations (e.g., "e.g.", "i.e.", "U.S.").
    if token.len() == 1 && token.bytes().all(|b| b.is_ascii_alphabetic()) {
        return true;
    }
    if token.contains('.') {
        return true;
    }
    matches!(
        token.to_ascii_lowercase().as_str(),
        "mr" | "mrs" | "ms" | "dr" | "prof" | "sr" | "jr" | "st" | "vs" | "etc" | "eg" | "ie"
            | "fig" | "no" | "vol" | "inc" | "ltd" | "co"
    )
}

fn split_clean_sentences(body: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut chars = body.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\n' {
            let t = cur.trim();
            if !t.is_empty() {
                out.push(t.to_string());
            }
            cur.clear();
            continue;
        }
        cur.push(ch);
        let next_is_boundary = chars
            .peek()
            .is_none_or(|c| c.is_whitespace() || matches!(c, ')' | ']' | '"' | '\'' | '”' | '’'));
        let is_sentence_end = matches!(ch, '。' | '！' | '？' | '!' | '?')
            || (ch == '.' && next_is_boundary && !is_sentence_period_abbreviation(&cur));
        if is_sentence_end {
            let t = cur.trim();
            if !t.is_empty() {
                out.push(t.to_string());
            }
            cur.clear();
        }
    }
    let tail = cur.trim();
    if !tail.is_empty() {
        out.push(tail.to_string());
    }
    out
}

fn strip_headings_and_clean_body(body_raw: &str, event_date: &str) -> String {
    let base_day = parse_iso_day(event_date);
    let mut lines = Vec::new();
    for line in body_raw.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        let cleaned = t.strip_prefix("- ").unwrap_or(t).trim();
        if !cleaned.is_empty() {
            if let Some(day) = base_day {
                lines.push(resolve_relative_date_additive(cleaned, day));
            } else {
                lines.push(cleaned.to_string());
            }
        }
    }
    lines.join("\n")
}

fn unquote(s: &str) -> String {
    if s.len() >= 2
        && ((s.starts_with('"') && s.ends_with('"')) || (s.starts_with('\'') && s.ends_with('\'')))
    {
        s[1..s.len() - 1].to_string()
    } else {
        s.to_string()
    }
}

fn parse_bracket_list(s: &str) -> Vec<String> {
    let inner = s
        .trim()
        .strip_prefix('[')
        .and_then(|x| x.strip_suffix(']'))
        .unwrap_or(s);
    inner
        .split(',')
        .map(|item| unquote(item.trim()))
        .filter(|item| !item.is_empty())
        .collect()
}

fn first_summary_line(body: &str) -> String {
    let line = body.lines().next().unwrap_or("").trim();
    let chars: Vec<char> = line.chars().collect();
    if chars.len() > 40 {
        let head: String = chars[..40].iter().collect();
        format!("{head}…")
    } else {
        line.to_string()
    }
}

fn sanitize_rel_path(s: &str) -> String {
    let mut segments = Vec::new();
    for raw_seg in s.split(['/', '\\']) {
        let mut cleaned: String = raw_seg
            .chars()
            .map(|c| {
                if c.is_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '-'
                }
            })
            .collect();
        cleaned = cleaned.trim_matches('-').to_string();
        if !cleaned.is_empty() {
            segments.push(cleaned);
        }
    }
    if segments.is_empty() {
        "unnamed".to_string()
    } else {
        segments.join("/")
    }
}

fn json_str_inner(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\x08' => out.push_str("\\b"),
            '\x0c' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write as _;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

fn extract_ingest_statements(raw: &str) -> Vec<String> {
    let mut out = Vec::new();
    for line in raw.replace("<|endoftext|>", "\n").lines() {
        let mut t = line.trim();
        if t.is_empty() || t.starts_with('#') || t == "---" {
            continue;
        }
        for pfx in [
            "- ",
            "* ",
            "・",
            "User:",
            "Assistant:",
            "ユーザー:",
            "アシスタント:",
        ] {
            if let Some(rest) = t.strip_prefix(pfx) {
                t = rest.trim();
            }
        }
        for tag in ["[CURRENT]", "[PAST]", "根拠:", "記憶:"] {
            if let Some(rest) = t.strip_prefix(tag) {
                t = rest.trim();
            }
        }
        for sent in split_clean_sentences(t) {
            let clean = sent.trim();
            if clean.chars().count() < 4 || is_trivial_greeting(clean) {
                continue;
            }
            out.push(clean.to_string());
        }
    }
    out
}

fn is_trivial_greeting(s: &str) -> bool {
    let core = s.trim_end_matches(['。', '！', '!', '.']);
    matches!(
        core,
        "こんにちは"
            | "こんばんは"
            | "おはよう"
            | "ありがとう"
            | "ありがとうございます"
            | "了解"
            | "了解です"
    )
}

fn classify_ingest_type(s: &str) -> EntryType {
    let t = s.trim_end_matches('。').trim_end_matches('.').trim();
    let low = t.to_ascii_lowercase();
    if t.ends_with("つもりだ")
        || t.ends_with("つもりです")
        || t.ends_with("予定だ")
        || t.ends_with("予定です")
        || t.ends_with("よう気にかける")
        || t.ends_with("ようにする")
        || t.ends_with("ことにする")
        || t.ends_with("しようと思う")
        || low.contains("intend to ")
        || low.contains("plan to ")
    {
        return EntryType::Intention;
    }
    if has_relative_date_token(t)
        || t.ends_with("予約した")
        || t.ends_with("移行した")
        || t.ends_with("完了した")
        || t.ends_with("直した")
        || t.ends_with("変更した")
        || t.ends_with("購入した")
    {
        return EntryType::Episode;
    }
    EntryType::Fact
}

fn classify_ingest_subject(s: &str, etype: EntryType) -> &'static str {
    if etype == EntryType::Intention
        || s.contains("私は")
        || s.contains("僕は")
        || s.contains("自分の")
        || s.contains("口調で話")
        || s.starts_with("I ")
    {
        "self"
    } else if s.contains("相手")
        || s.contains("ユーザー")
        || s.contains("あなた")
        || s.contains("顧客")
        || s.to_ascii_lowercase().contains("user ")
    {
        "counterpart"
    } else {
        "world"
    }
}

fn is_core_persona_statement(s: &str, subject: &str) -> bool {
    subject == "self" && (s.contains("口調") || s.contains("話し方") || s.contains("日本語で話"))
}

fn score_ingest_salience(s: &str, etype: EntryType, depth: Depth) -> i32 {
    let mut sc = 3;
    if etype == EntryType::Intention
        || depth == Depth::Core
        || s.chars().any(|c| c.is_ascii_digit())
    {
        sc += 1;
    }
    if s.contains("本番")
        || s.contains("上限")
        || s.contains("禁止")
        || s.contains("常備")
        || s.contains("必須")
        || s.contains("ではない")
        || s.contains("第一候補")
    {
        sc += 1;
    }
    sc.clamp(1, 5)
}

fn has_relative_date_token(s: &str) -> bool {
    let low = s.to_ascii_lowercase();
    s.contains("昨日")
        || s.contains("一昨日")
        || s.contains("明日")
        || s.contains("明後日")
        || s.contains("今日")
        || s.contains("本日")
        || s.contains("先週")
        || s.contains("来週")
        || s.contains("日前")
        || s.contains("日後")
        || low.contains("yesterday")
        || low.contains("tomorrow")
        || low.contains("days ago")
        || low.contains("last week")
}

fn is_en_ingest_stopword(low: &str) -> bool {
    matches!(
        low,
        "the"
            | "and"
            | "for"
            | "with"
            | "that"
            | "this"
            | "from"
            | "are"
            | "was"
            | "were"
            | "is"
            | "be"
            | "been"
            | "being"
            | "have"
            | "has"
            | "had"
            | "do"
            | "does"
            | "did"
            | "not"
            | "but"
            | "or"
            | "as"
            | "at"
            | "by"
            | "in"
            | "of"
            | "on"
            | "to"
            | "an"
            | "it"
            | "its"
            | "we"
            | "our"
            | "you"
            | "your"
            | "they"
            | "their"
            | "he"
            | "she"
            | "his"
            | "her"
            | "my"
            | "me"
            | "us"
            | "will"
            | "would"
            | "can"
            | "could"
            | "should"
            | "may"
            | "might"
            | "must"
            | "about"
            | "into"
            | "over"
            | "after"
            | "before"
            | "then"
            | "than"
            | "also"
            | "just"
            | "very"
            | "more"
            | "most"
            | "some"
            | "any"
            | "all"
            | "no"
            | "so"
            | "up"
            | "out"
            | "if"
            | "when"
            | "where"
            | "which"
            | "who"
            | "what"
            | "how"
            | "why"
            | "there"
            | "here"
            | "today"
            | "yesterday"
            | "tomorrow"
    )
}

fn extract_ingest_keywords(s: &str) -> Vec<String> {
    let mut kws = Vec::new();
    let chars: Vec<char> = s.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        if chars[i].is_ascii_alphanumeric() {
            let st = i;
            while i < chars.len()
                && (chars[i].is_ascii_alphanumeric() || matches!(chars[i], '-' | '_'))
            {
                i += 1;
            }
            if i - st >= 2 {
                let w: String = chars[st..i].iter().collect();
                let low = w.to_ascii_lowercase();
                if !is_en_ingest_stopword(&low)
                    && !kws.iter().any(|k: &String| k.eq_ignore_ascii_case(&w))
                {
                    kws.push(w);
                }
            }
        } else if is_kanji(chars[i]) {
            let st = i;
            while i < chars.len() && is_kanji(chars[i]) {
                i += 1;
            }
            let w: String = chars[st..i].iter().collect();
            if !matches!(w.as_str(), "私" | "相手" | "今日" | "昨日" | "明日")
                && !kws.contains(&w)
            {
                kws.push(w);
            }
        } else if is_katakana(chars[i]) {
            let st = i;
            while i < chars.len() && is_katakana(chars[i]) {
                i += 1;
            }
            if i - st >= 2 {
                let w: String = chars[st..i].iter().collect();
                if !kws.contains(&w) {
                    kws.push(w);
                }
            }
        } else {
            i += 1;
        }
        if kws.len() >= 6 {
            break;
        }
    }
    kws
}

fn extract_statement_topic_head(s: &str) -> String {
    let mut clean = s.trim();
    if let Some(b_idx) = clean.rfind(" [") {
        if clean.ends_with(']') && clean.len() - b_idx <= 14 {
            clean = clean[..b_idx].trim();
        }
    }
    if let Some(idx) = clean.find('は') {
        let before_wa = clean[..idx].trim();
        let clause = before_wa
            .rsplit(['、', '，', ','])
            .next()
            .unwrap_or(before_wa)
            .trim();
        let stripped = clause
            .trim_start_matches("現在の")
            .trim_start_matches("以前の")
            .trim_start_matches("今の")
            .trim_start_matches("現在")
            .trim_start_matches("以前")
            .trim_start_matches("旧")
            .trim();
        if stripped.chars().count() >= 2 && stripped.chars().count() <= 18 {
            return stripped.to_string();
        }
    }
    let low = clean.to_ascii_lowercase();
    for sep in [
        " is ", " was ", " uses ", " used ", " runs ", " ran ", " migrated ",
    ] {
        if let Some(idx) = low.find(sep) {
            let before = low[..idx].trim();
            let clause = before.rsplit(',').next().unwrap_or(before).trim();
            let head = clause
                .trim_start_matches("currently ")
                .trim_start_matches("previously ")
                .trim_start_matches("formerly ")
                .trim_start_matches("now ")
                .trim_start_matches("the ")
                .trim();
            if head.len() >= 3 && head.len() <= 32 {
                return head.to_string();
            }
        }
    }
    String::new()
}

fn is_superseding_conflict(old_body: &str, new_body: &str) -> bool {
    if old_body.trim() == new_body.trim() {
        return false;
    }
    let old_sig = DedupSignature::from_text(old_body);
    let new_sig = DedupSignature::from_text(new_body);
    if !old_sig.digits.is_empty() && !new_sig.digits.is_empty() && old_sig.digits != new_sig.digits
    {
        return true;
    }
    if old_sig.negations != new_sig.negations {
        return true;
    }
    for domain in [
        "リージョン",
        "曜日",
        "ポート",
        "ホテル",
        "旅館",
        "hosted in",
        "database",
    ] {
        if old_body.to_ascii_lowercase().contains(domain)
            && new_body.to_ascii_lowercase().contains(domain)
        {
            return true;
        }
    }
    false
}

fn shares_strong_keyword_bridge(
    new_kws: &[String],
    old_kws: &[String],
    old_body: &str,
) -> bool {
    let mut hits = 0usize;
    for kw in new_kws {
        if old_kws.contains(kw) || old_body.contains(kw.as_str()) {
            if kw.chars().count() >= 3 {
                return true;
            }
            hits += 1;
        }
    }
    hits >= 2
}

fn generate_deterministic_entry_id(
    etype: EntryType,
    stmt: &str,
    existing: &[MemoryEntry],
) -> String {
    let mut hash: u32 = 0x811c_9dc5;
    for &b in stmt.as_bytes() {
        hash ^= b as u32;
        hash = hash.wrapping_mul(0x0100_0193);
    }
    let ascii_slug: String = stmt
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == ' ')
        .collect::<String>()
        .split_whitespace()
        .take(2)
        .map(|w| w.to_ascii_lowercase())
        .collect::<Vec<_>>()
        .join("-");

    let prefix = if ascii_slug.len() >= 3 {
        ascii_slug
    } else {
        etype.as_str().to_string()
    };

    let mut candidate = format!("{prefix}-{:06x}", hash & 0x00ff_ffff);
    let mut salt = 1u32;
    while existing.iter().any(|e| e.id == candidate) {
        candidate = format!("{prefix}-{:06x}", (hash.wrapping_add(salt)) & 0x00ff_ffff);
        salt += 1;
    }
    candidate
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::O200kTokenizer;

    #[test]
    fn neveremem_ingest_supersedes_packs_within_exact_budget_and_decays() {
        let tmp = std::env::temp_dir().join(format!(
            "babelea_general_neveremem_test_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&tmp);

        let opts1 = IngestOptions {
            today_iso: "2026-10-01".to_string(),
            ..Default::default()
        };
        let rep1 = ingest_raw_text_to_repo(
            &tmp,
            "私は丁寧な日本語で話す。本番環境は大阪リージョンで稼働している。玄関の傘立てに青い折りたたみ傘を常備している。",
            &opts1,
        )
        .unwrap();
        assert_eq!(rep1.created_ids.len(), 3);

        let opts2 = IngestOptions {
            today_iso: "2026-12-14".to_string(),
            ..Default::default()
        };
        let rep2 = ingest_raw_text_to_repo(
            &tmp,
            "昨日、本番環境は東京リージョンへ移行した。雨の話題が出たら折りたたみ傘を持っていくよう気にかけるつもりだ。",
            &opts2,
        )
        .unwrap();
        assert_eq!(rep2.created_ids.len(), 2);
        assert_eq!(rep2.superseded_ids.len(), 1);

        let entries = load_memory_repo(&tmp).unwrap();
        let tok = O200kTokenizer::new();
        let inj = inject_within_budget_with_tokenizer(
            &tok,
            &entries,
            "本番環境はどのリージョンですか？",
            64,
            Some("2026-12-14"),
            None,
        );
        assert!(inj.used_tokens <= 64);
        assert!(!inj.core_fused.is_empty());
        assert!(inj.items.first().is_some_and(|s| s.contains("東京リージョン")));
        assert!(tmp.join("INDEX.md").is_file());
        assert!(tmp.join("index.json").is_file());

        let (updated, _archived) = apply_deterministic_decay(&tmp, "2027-01-25").unwrap();
        assert!(updated >= 1);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn compress_pack_strips_markers_and_guards_numeric_conflicts() {
        let tok = O200kTokenizer::new();
        let raw = "[CURRENT] API cost is 8 dollars per month.<|endoftext|>[PAST] API cost is 4 dollars per month.<|endoftext|>API cost is 8 dollars a month.";
        let compressed = compress_pack_to_budget_with_tokenizer(&tok, raw, "API cost", 40);
        assert!(compressed.used_tokens <= 40);
        assert_eq!(compressed.items.len(), 2);
        assert!(!compressed.to_unlabeled_prose().contains("[CURRENT]"));
    }

    #[test]
    fn mem_decay_leaves_unrelated_markdown_untouched_outside_and_inside_entries() {
        let base = std::env::temp_dir().join(format!(
            "babelea_issue1_neveremem_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);

        // 1. Exact Issue #1 case: directory without `entries/` containing a normal Markdown note
        let sample = base.join("sample");
        fs::create_dir_all(&sample).unwrap();
        let note_content = "---
updated: 2026-01-01
tags: [garden]
---
# Garden plan

- Plant basil
";
        let sample_note = sample.join("note.md");
        fs::write(&sample_note, note_content).unwrap();

        let (upd, arch) = apply_deterministic_decay(&sample, "2026-02-01").unwrap();
        assert_eq!((upd, arch), (0, 0));
        assert_eq!(fs::read_to_string(&sample_note).unwrap(), note_content);
        assert!(!sample.join("archive").exists());
        assert!(!sample.join("INDEX.md").exists());

        // 2. Unrelated Markdown note dropped directly inside `repo/entries/` + valid entry with Markdown formatting
        let repo = base.join("repo");
        let entries_dir = repo.join("entries");
        fs::create_dir_all(&entries_dir).unwrap();
        let foreign_note = entries_dir.join("note.md");
        fs::write(&foreign_note, note_content).unwrap();

        let valid_formatted = "---
id: garden-01
type: fact
subject: garden
updated: 2026-01-01
salience: 3
status: active
related: []
---

# Garden plan

- Plant basil
";
        let valid_path = entries_dir.join("garden-01.md");
        fs::write(&valid_path, valid_formatted).unwrap();

        let (upd2, arch2) = apply_deterministic_decay(&repo, "2026-02-01").unwrap();
        assert_eq!((upd2, arch2), (1, 0));
        assert_eq!(
            fs::read_to_string(&foreign_note).unwrap(),
            note_content,
            "unrecognized Markdown note inside entries/ must remain byte-for-byte untouched"
        );
        let decayed_valid = fs::read_to_string(&valid_path).unwrap();
        assert!(decayed_valid.contains("depth: settled
"));
        assert!(
            decayed_valid.contains("# Garden plan

- Plant basil
"),
            "valid Neveremem entry must preserve headings and list markers in disk body: {decayed_valid}"
        );

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn sanitize_rel_path_blocks_leading_slash_and_traversal_in_index_generation() {
        assert_eq!(sanitize_rel_path("/tmp/escaped"), "tmp/escaped");
        assert_eq!(sanitize_rel_path("///../etc//passwd"), "etc/passwd");
        assert_eq!(sanitize_rel_path("...///"), "unnamed");
    }

    #[test]
    fn issue3_empty_entries_dir_preserves_foreign_indexes_while_genuine_store_refreshes_last_archived_entry() {
        let base = std::env::temp_dir().join(format!(
            "babelea_issue3_neveremem_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);

        // 1. Disposable directory with empty `entries/` + unrelated `INDEX.md` and `index.json`
        let sample = base.join("sample");
        fs::create_dir_all(sample.join("entries")).unwrap();
        let orig_md = "# Project guide\n";
        let orig_json = "{\"keep\":true}\n";
        fs::write(sample.join("INDEX.md"), orig_md).unwrap();
        fs::write(sample.join("index.json"), orig_json).unwrap();

        let (upd, arch) = apply_deterministic_decay(&sample, "2026-02-01").unwrap();
        assert_eq!((upd, arch), (0, 0));
        let active = refresh_repository_index_after_decay(&sample, upd, arch).unwrap();
        assert_eq!(active, 0);
        assert_eq!(fs::read_to_string(sample.join("INDEX.md")).unwrap(), orig_md);
        assert_eq!(fs::read_to_string(sample.join("index.json")).unwrap(), orig_json);
        // Even direct build_repository_index must refuse to clobber foreign index files
        assert!(build_repository_index(&sample).is_err());

        // 1b. Lowercase `index.md` collision guard (case-insensitive filesystem safety)
        let sample_ci = base.join("sample_ci");
        fs::create_dir_all(sample_ci.join("entries")).unwrap();
        fs::write(sample_ci.join("index.md"), "# Lowercase guide\n").unwrap();
        let (u_ci, a_ci) = apply_deterministic_decay(&sample_ci, "2026-02-01").unwrap();
        assert_eq!(refresh_repository_index_after_decay(&sample_ci, u_ci, a_ci).unwrap(), 0);
        assert_eq!(
            fs::read_to_string(sample_ci.join("index.md")).unwrap(),
            "# Lowercase guide\n"
        );
        assert!(build_repository_index(&sample_ci).is_err());

        // 2. Genuine store that archives its very last active entry MUST refresh its own indexes
        let genuine = base.join("genuine");
        let rep = ingest_raw_text_to_repo(
            &genuine,
            "昨日、テスト用の仮サーバーを一時起動した。",
            &IngestOptions {
                today_iso: "2026-01-01".to_string(),
                salience_override: Some(1),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(rep.created_ids.len(), 1);
        assert!(fs::read_to_string(genuine.join("INDEX.md")).unwrap().contains(&rep.created_ids[0]));
        assert!(fs::read_to_string(genuine.join("index.json")).unwrap().contains(&rep.created_ids[0]));

        // 45 days later, the sole salience=1 episode decays to 0 and is archived
        let (g_upd, g_arch) = apply_deterministic_decay(&genuine, "2026-02-15").unwrap();
        assert_eq!((g_upd, g_arch), (0, 1));
        let g_active = refresh_repository_index_after_decay(&genuine, g_upd, g_arch).unwrap();
        assert_eq!(g_active, 0);
        assert_eq!(fs::read_to_string(genuine.join("INDEX.md")).unwrap(), "# INDEX\n\n");
        assert_eq!(fs::read_to_string(genuine.join("index.json")).unwrap(), "[\n\n]\n");

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn issue80_frontmatter_handles_bom_trailing_spaces_and_body_hr() {
        let raw = "\u{FEFF}---  \nid: bom-01\ntype: fact\nsubject: parser\nupdated: 2026-01-01\nsalience: 3\nstatus: active\nrelated: []\n---   \n\nFirst paragraph.\n\n---\n\nSecond paragraph after hr.\n";
        assert!(is_neveremem_entry_markdown(raw));
        let entry = parse_entry_markdown(raw, Path::new("bom-01.md")).unwrap();
        assert_eq!(entry.id, "bom-01");
        assert!(entry.body.contains("First paragraph."));
        assert!(entry.body.contains("Second paragraph after hr."));
        assert!(extract_raw_markdown_body(raw).unwrap().contains("First paragraph."));

        let empty_fm = "---\n---\nBody before hr\n---\nBody after hr\n";
        let (fm, body) = split_frontmatter(empty_fm).unwrap();
        assert_eq!(fm, "");
        assert!(body.starts_with("Body before hr"));
        assert!(!is_neveremem_entry_markdown(empty_fm));
    }

    #[test]
    fn issue80_japanese_subject_and_nested_subject_do_not_collide() {
        assert_eq!(sanitize_rel_path("日本語プロジェクト"), "日本語プロジェクト");
        assert_ne!(sanitize_rel_path("プロジェクトA"), sanitize_rel_path("プロジェクトB"));
        assert_eq!(sanitize_rel_path("仕事/設計"), "仕事/設計");

        let base = std::env::temp_dir().join(format!("babelea_issue80_subj_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let entries_dir = base.join("entries");
        fs::create_dir_all(&entries_dir).unwrap();

        // Populate enough entries to overflow INDEX_TOKEN_BUDGET and trigger both by_parent and by_subject
        for i in 0..160 {
            let (subj, par) = if i % 2 == 0 {
                ("仕事/設計", "仕事/設計")
            } else {
                ("趣味/料理", "趣味/料理")
            };
            let md = format!(
                "---\nid: ja-{i:03}\ntype: fact\nsubject: {subj}\nparent: {par}\nupdated: 2026-01-01\nsalience: 3\nstatus: active\nrelated: []\n---\n\n日本語エントリ本文 {i} の詳細なメモ内容です。\n"
            );
            fs::write(entries_dir.join(format!("ja-{i:03}.md")), md).unwrap();
        }

        assert_eq!(build_repository_index(&base).unwrap(), 160);
        assert!(base.join("index").join("仕事/設計.md").is_file());
        assert!(base.join("index").join("趣味/料理.md").is_file());
        assert!(base.join("index").join("subject-仕事/設計.md").is_file());
        assert!(base.join("index").join("subject-趣味/料理.md").is_file());

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn issue80_ingest_normalizes_entries_dir_and_filters_english_stopwords() {
        let kws = extract_ingest_keywords("The deployment for the Redis cluster and PostgreSQL replica");
        assert!(!kws.iter().any(|k| k.eq_ignore_ascii_case("the")));
        assert!(!kws.iter().any(|k| k.eq_ignore_ascii_case("for")));
        assert!(!kws.iter().any(|k| k.eq_ignore_ascii_case("and")));
        assert!(kws.iter().any(|k| k == "Redis"));
        assert!(kws.iter().any(|k| k == "PostgreSQL"));

        let base = std::env::temp_dir().join(format!("babelea_issue80_ingest_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let entries_dir = base.join("entries");
        fs::create_dir_all(&entries_dir).unwrap();

        let rep = ingest_raw_text_to_repo(
            &entries_dir,
            "The production cache uses Valkey 8.",
            &IngestOptions::default(),
        )
        .unwrap();
        assert_eq!(rep.created_ids.len(), 1);
        assert!(!entries_dir.join("entries").exists(), "must not create nested entries/entries");
        assert!(entries_dir.join(format!("{}.md", rep.created_ids[0])).is_file());

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn issue80_decay_preserves_fractional_days_and_atomic_archive() {
        let base = std::env::temp_dir().join(format!("babelea_issue80_decay_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let entries_dir = base.join("entries");
        fs::create_dir_all(&entries_dir).unwrap();

        let ep = "---\nid: ep-01\ntype: episode\nsubject: test\nupdated: 2026-01-01\nsalience: 3\nstatus: active\nrelated: []\n---\n\nEpisode content.\n";
        fs::write(entries_dir.join("ep-01.md"), ep).unwrap();

        // Run decay at +45 days (2026-02-15): salience 3 -> 2, decayed = 2026-01-31 (+30d)
        let (u1, a1) = apply_deterministic_decay(&base, "2026-02-15").unwrap();
        assert_eq!((u1, a1), (1, 0));
        let after1 = parse_entry_markdown(
            &fs::read_to_string(entries_dir.join("ep-01.md")).unwrap(),
            &entries_dir.join("ep-01.md"),
        )
        .unwrap();
        assert_eq!(after1.salience, 2);
        assert_eq!(after1.decayed, "2026-01-31");

        // Run decay 15 days later at +60 days (2026-03-02): salience 2 -> 1
        let (u2, a2) = apply_deterministic_decay(&base, "2026-03-02").unwrap();
        assert_eq!((u2, a2), (1, 0));
        let after2 = parse_entry_markdown(
            &fs::read_to_string(entries_dir.join("ep-01.md")).unwrap(),
            &entries_dir.join("ep-01.md"),
        )
        .unwrap();
        assert_eq!(after2.salience, 1);
        assert_eq!(after2.decayed, "2026-03-02");

        // Pre-populate archive/ep-01.md to verify create_new picks ep-01-2.md without overwriting
        fs::create_dir_all(base.join("archive")).unwrap();
        fs::write(base.join("archive").join("ep-01.md"), "existing archive\n").unwrap();
        let (u3, a3) = apply_deterministic_decay(&base, "2026-04-01").unwrap();
        assert_eq!((u3, a3), (0, 1));
        assert_eq!(
            fs::read_to_string(base.join("archive").join("ep-01.md")).unwrap(),
            "existing archive\n"
        );
        assert!(base.join("archive").join("ep-01-2.md").is_file());
        assert!(!entries_dir.join("ep-01.md").exists());

        let _ = fs::remove_dir_all(&base);
    }
}
