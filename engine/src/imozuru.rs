//! Imozuru research workspace manager:
//! - Immutable un-summarized raw `sources/`
//! - `map.md` (question, research points, terms, people, venues, sources table, next leads)
//! - `queries.jsonl`, `fetch-log.jsonl`, `log.md`
//! - Mechanical quote verification (`line ± 2`, whitespace-normalized)
//! - Evidence-based stopping check (coverage / 70% saturation / round limit)

use crate::json::{parse_json, JsonValue};
use crate::safety::{
    detect_wall_or_challenge, sha256_hex, utc_now, validate_slug, validate_source_filename,
    write_atomic,
};
use std::collections::HashSet;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::PathBuf;

pub const MIN_HTML_CHARS: usize = 1000;
pub const ALLOWED_SOURCE_TAGS: [&str; 5] = ["論文", "本人", "公式", "観察", "まとめ"];

pub struct ImozuruWorkspace {
    pub root: PathBuf,
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct SavedSource {
    pub file: String,
    pub path: PathBuf,
    pub sha256: String,
    pub chars: usize,
    pub lines: usize,
}

#[derive(Clone, Debug)]
#[allow(dead_code)]
pub struct QuoteCheckItem {
    pub file: String,
    pub line: usize,
    pub quote: String,
    pub ok: bool,
    pub matched_line: Option<usize>,
    pub reason: String,
}

impl ImozuruWorkspace {
    pub fn new(root: PathBuf) -> Self {
        Self { root }
    }

    pub fn topic_dir(&self, topic: &str) -> Result<PathBuf, String> {
        let slug = validate_slug(topic, "topic")?;
        Ok(self.root.join(slug))
    }

    pub fn list_topics(&self) -> Vec<String> {
        let Ok(entries) = fs::read_dir(&self.root) else {
            return Vec::new();
        };
        let mut out = Vec::new();
        for entry in entries.flatten() {
            if entry.path().is_dir() && entry.path().join("map.md").exists() {
                if let Some(name) = entry.file_name().to_str() {
                    out.push(name.to_owned());
                }
            }
        }
        out.sort();
        out
    }

    pub fn init_topic(
        &self,
        topic: &str,
        question: &str,
        title: Option<&str>,
        first_query: Option<&str>,
        points: &[String],
    ) -> Result<JsonValue, String> {
        let dir = self.topic_dir(topic)?;
        fs::create_dir_all(dir.join("sources")).map_err(|e| e.to_string())?;
        let map_path = dir.join("map.md");
        let created = !map_path.exists();
        if created {
            let short_title = title.unwrap_or(topic);
            let mut body = String::new();
            body.push_str(&format!("# map: {topic}\n\n"));
            body.push_str(&format!("問い: {question}\n"));
            body.push_str(&format!("題: {short_title}\n"));
            body.push_str(&format!("最初の検索語: {}\n\n", first_query.unwrap_or("")));
            body.push_str("## 調査の論点\n");
            if points.is_empty() {
                body.push_str("- [ ] この分野の知見はどこに集まっているか（媒体・言語圏） — \n");
            } else {
                for p in points {
                    body.push_str(&format!("- [ ] {p} — \n"));
                }
            }
            body.push_str("\n## 用語\n\n## 人\n\n## 媒体\n\n## 原文（sources/）\n");
            body.push_str("| 論文・資料 | ファイル | 元の URL | どこから来たか（周・動き） |\n");
            body.push_str("|---|---|---|---|\n\n");
            body.push_str("## 次の手がかり\n");
            write_atomic(&map_path, body.as_bytes()).map_err(|e| e.to_string())?;
            let (ts, _) = utc_now();
            let log_init = format!("# log: {topic}\n\n- {ts}: initialized workspace\n");
            write_atomic(&dir.join("log.md"), log_init.as_bytes()).map_err(|e| e.to_string())?;
        }
        Ok(JsonValue::object([
            ("topic", JsonValue::from(topic)),
            ("created", JsonValue::from(created)),
            ("dir", JsonValue::from(dir.display().to_string())),
            ("map_path", JsonValue::from(map_path.display().to_string())),
        ]))
    }

    pub fn append_log(&self, topic: &str, entry: &str) -> Result<(), String> {
        let dir = self.topic_dir(topic)?;
        fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let (ts, _) = utc_now();
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(dir.join("log.md"))
            .map_err(|e| e.to_string())?;
        writeln!(f, "- {ts}: {entry}").map_err(|e| e.to_string())
    }

    pub fn append_source_row(
        &self,
        topic: &str,
        tag: &str,
        title: &str,
        file: &str,
        url: &str,
        provenance: &str,
    ) -> Result<(), String> {
        if !ALLOWED_SOURCE_TAGS.contains(&tag) {
            return Err(format!(
                "source_tag must be one of {:?}",
                ALLOWED_SOURCE_TAGS
            ));
        }
        let dir = self.topic_dir(topic)?;
        let map_path = dir.join("map.md");
        if !map_path.exists() {
            return Err(format!("topic '{topic}' is not initialized (missing map.md)"));
        }
        let content = fs::read_to_string(&map_path).map_err(|e| e.to_string())?;
        let safe_title = title.replace('|', "／").replace('\n', " ");
        let row = format!("| 〔{tag}〕{safe_title} | sources/{file} | {url} | {provenance} |");
        if content.contains(&format!("| sources/{file} |")) {
            return Ok(());
        }
        let anchor = "\n## 次の手がかり";
        let updated = if let Some(idx) = content.find(anchor) {
            format!("{}{row}\n{}", &content[..idx], &content[idx..])
        } else {
            format!("{content}\n{row}\n")
        };
        write_atomic(&map_path, updated.as_bytes()).map_err(|e| e.to_string())
    }

    pub fn append_query_record(
        &self,
        topic: &str,
        round: u64,
        by: &str,
        query: &str,
        method: &str,
        hits: Vec<JsonValue>,
    ) -> Result<usize, String> {
        let dir = self.topic_dir(topic)?;
        fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let (ts, _) = utc_now();
        let rec = JsonValue::object([
            ("ts", JsonValue::from(ts)),
            ("round", JsonValue::from(round)),
            ("by", JsonValue::from(by)),
            ("query", JsonValue::from(query)),
            ("method", JsonValue::from(method)),
            ("hits", JsonValue::array(hits)),
        ]);
        let path = dir.join("queries.jsonl");
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .map_err(|e| e.to_string())?;
        writeln!(f, "{}", rec.to_json_string()).map_err(|e| e.to_string())?;
        let line_count = fs::read_to_string(&path)
            .map(|s| s.lines().count())
            .unwrap_or(1);
        Ok(line_count)
    }

    pub fn append_fetch_log(
        &self,
        topic: &str,
        url: &str,
        resolved_url: &str,
        status: &str,
        via: &str,
        file: Option<&str>,
        chars: usize,
        sha256: Option<&str>,
        reason: Option<&str>,
    ) -> Result<(), String> {
        let dir = self.topic_dir(topic)?;
        fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        let (ts, _) = utc_now();
        let rec = JsonValue::object([
            ("ts", JsonValue::from(ts)),
            ("url", JsonValue::from(url)),
            ("resolved_url", JsonValue::from(resolved_url)),
            ("status", JsonValue::from(status)),
            ("via", JsonValue::from(via)),
            (
                "file",
                file.map(JsonValue::from).unwrap_or(JsonValue::Null),
            ),
            ("chars", JsonValue::from(chars)),
            (
                "sha256",
                sha256.map(JsonValue::from).unwrap_or(JsonValue::Null),
            ),
            (
                "reason",
                reason.map(JsonValue::from).unwrap_or(JsonValue::Null),
            ),
        ]);
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(dir.join("fetch-log.jsonl"))
            .map_err(|e| e.to_string())?;
        writeln!(f, "{}", rec.to_json_string()).map_err(|e| e.to_string())
    }

    /// Validate and save immutable raw content under `sources/<name>.md`.
    pub fn save_raw_source(
        &self,
        topic: &str,
        name: &str,
        url: &str,
        resolved_url: &str,
        title: &str,
        raw_text: &str,
        via: &str,
        short_ok: bool,
        overwrite: bool,
    ) -> Result<SavedSource, String> {
        let dir = self.topic_dir(topic)?;
        let sources_dir = dir.join("sources");
        fs::create_dir_all(&sources_dir).map_err(|e| e.to_string())?;

        let filename = if name.ends_with(".md") || name.ends_with(".txt") {
            validate_source_filename(name)?
        } else {
            validate_source_filename(&format!("{name}.md"))?
        };

        let normalized = raw_text.replace("\r\n", "\n").replace('\r', "\n");
        let char_count = normalized.chars().count();

        if let Some(wall) = detect_wall_or_challenge(title, &normalized) {
            let _ = self.append_fetch_log(
                topic,
                url,
                resolved_url,
                "FAIL",
                via,
                None,
                char_count,
                None,
                Some(wall),
            );
            return Err(format!("FAIL({wall}): page gated by wall/login/challenge; use user browser + ingest"));
        }
        if !short_ok && char_count < MIN_HTML_CHARS {
            let _ = self.append_fetch_log(
                topic,
                url,
                resolved_url,
                "FAIL",
                via,
                None,
                char_count,
                None,
                Some("too_short"),
            );
            return Err(format!(
                "FAIL(too_short): extracted {char_count} chars < {MIN_HTML_CHARS} (pass short_ok=true if genuinely a short primary source)"
            ));
        }

        let target = sources_dir.join(&filename);
        if target.exists() && !overwrite {
            let existing = fs::read(&target).map_err(|e| e.to_string())?;
            let existing_str = String::from_utf8_lossy(&existing);
            return Ok(SavedSource {
                file: filename,
                path: target,
                sha256: sha256_hex(&existing),
                chars: existing_str.chars().count(),
                lines: existing_str.lines().count(),
            });
        }

        let sha = sha256_hex(normalized.as_bytes());
        write_atomic(&target, normalized.as_bytes()).map_err(|e| e.to_string())?;
        self.append_fetch_log(
            topic,
            url,
            resolved_url,
            "OK",
            via,
            Some(&filename),
            char_count,
            Some(&sha),
            None,
        )?;
        Ok(SavedSource {
            file: filename,
            path: target,
            sha256: sha,
            chars: char_count,
            lines: normalized.lines().count(),
        })
    }

    /// Mechanical quote verification: checks each quote exists literally in `sources/<file>`
    /// within `[line - 2, line + 2]` after collapsing runs of whitespace.
    pub fn verify_quotes(
        &self,
        topic: &str,
        checks: &[(String, usize, String)],
    ) -> Result<Vec<QuoteCheckItem>, String> {
        let dir = self.topic_dir(topic)?;
        let sources_dir = dir.join("sources");
        let mut results = Vec::with_capacity(checks.len());
        for (file, line, quote) in checks {
            let rel = file.strip_prefix("sources/").unwrap_or(file);
            let safe = match validate_source_filename(rel) {
                Ok(s) => s,
                Err(e) => {
                    results.push(QuoteCheckItem {
                        file: file.clone(),
                        line: *line,
                        quote: quote.clone(),
                        ok: false,
                        matched_line: None,
                        reason: e,
                    });
                    continue;
                }
            };
            let path = sources_dir.join(&safe);
            let Ok(text) = fs::read_to_string(&path) else {
                results.push(QuoteCheckItem {
                    file: safe,
                    line: *line,
                    quote: quote.clone(),
                    ok: false,
                    matched_line: None,
                    reason: "source file not found".to_owned(),
                });
                continue;
            };
            let needle = normalize_ws(quote);
            if needle.is_empty() {
                results.push(QuoteCheckItem {
                    file: safe,
                    line: *line,
                    quote: quote.clone(),
                    ok: false,
                    matched_line: None,
                    reason: "empty quote".to_owned(),
                });
                continue;
            }
            let lines: Vec<&str> = text.lines().collect();
            if *line == 0 || *line > lines.len() {
                results.push(QuoteCheckItem {
                    file: safe,
                    line: *line,
                    quote: quote.clone(),
                    ok: false,
                    matched_line: None,
                    reason: format!("line {} out of range (1..={})", line, lines.len()),
                });
                continue;
            }
            let lo = line.saturating_sub(3); // 0-based inclusive for line-2
            let hi = (*line + 2).min(lines.len()); // 0-based exclusive for line+2
            let mut matched_line = None;
            for idx in lo..hi {
                if normalize_ws(lines[idx]).contains(&needle) {
                    matched_line = Some(idx + 1);
                    break;
                }
            }
            if matched_line.is_none() {
                let window = normalize_ws(&lines[lo..hi].join(" "));
                if window.contains(&needle) {
                    matched_line = Some(*line);
                }
            }
            let ok = matched_line.is_some();
            results.push(QuoteCheckItem {
                file: safe,
                line: *line,
                quote: quote.clone(),
                ok,
                matched_line,
                reason: if ok {
                    "verified".to_owned()
                } else {
                    format!("quote not found in lines {}..={}", lo + 1, hi)
                },
            });
        }
        Ok(results)
    }

    /// Evidence-based stopping criteria matching Imozuru SKILL.md:
    /// - all research points checked (`[x]`) AND round >= 1
    /// - saturation >= 70% known URLs in latest round (for round >= 1)
    /// - round >= 4
    pub fn stop_check(&self, topic: &str) -> Result<JsonValue, String> {
        let dir = self.topic_dir(topic)?;
        let map_text = fs::read_to_string(dir.join("map.md"))
            .map_err(|_| format!("topic '{topic}' map.md not found"))?;

        let mut total_points = 0usize;
        let mut covered_points = 0usize;
        let mut in_points = false;
        for line in map_text.lines() {
            let t = line.trim();
            if t.starts_with("## 調査の論点") {
                in_points = true;
                continue;
            }
            if in_points && t.starts_with("## ") {
                break;
            }
            if in_points {
                if t.starts_with("- [x]") || t.starts_with("- [X]") {
                    total_points += 1;
                    covered_points += 1;
                } else if t.starts_with("- [ ]") {
                    total_points += 1;
                }
            }
        }

        let mut max_round = 0u64;
        let mut prior_urls: HashSet<String> = HashSet::new();
        let mut latest_urls: Vec<String> = Vec::new();
        let mut round_urls: Vec<(u64, Vec<String>)> = Vec::new();

        if let Ok(qtext) = fs::read_to_string(dir.join("queries.jsonl")) {
            for line in qtext.lines().filter(|l| !l.trim().is_empty()) {
                if let Ok(v) = parse_json(line) {
                    let r = v.get_u64("round").unwrap_or(0);
                    max_round = max_round.max(r);
                    let urls: Vec<String> = v
                        .get("hits")
                        .and_then(|h| h.as_array())
                        .map(|arr| {
                            arr.iter()
                                .filter_map(|x| x.get_str("url").map(ToOwned::to_owned))
                                .collect()
                        })
                        .unwrap_or_default();
                    round_urls.push((r, urls));
                }
            }
        }
        for (r, urls) in &round_urls {
            if *r < max_round {
                for u in urls {
                    prior_urls.insert(u.clone());
                }
            } else if *r == max_round {
                latest_urls.extend(urls.iter().cloned());
            }
        }
        let latest_unique: HashSet<&str> = latest_urls.iter().map(String::as_str).collect();
        let known_in_latest = latest_unique
            .iter()
            .filter(|u| prior_urls.contains(**u))
            .count();
        let latest_total = latest_unique.len();
        let saturation = if latest_total > 0 && max_round >= 1 {
            known_in_latest as f64 / latest_total as f64
        } else {
            0.0
        };

        let source_count = fs::read_dir(dir.join("sources"))
            .map(|rd| rd.flatten().filter(|e| e.path().is_file()).count())
            .unwrap_or(0);

        let decision = if max_round == 0 {
            "continue_need_round1"
        } else if total_points > 0 && covered_points == total_points {
            "stop_all_points_covered"
        } else if latest_total >= 5 && saturation >= 0.70 {
            "stop_saturated"
        } else if max_round >= 4 {
            "stop_max_rounds"
        } else {
            "continue"
        };

        Ok(JsonValue::object([
            ("topic", JsonValue::from(topic)),
            ("decision", JsonValue::from(decision)),
            ("round", JsonValue::from(max_round)),
            ("points_covered", JsonValue::from(covered_points)),
            ("points_total", JsonValue::from(total_points)),
            ("sources_saved", JsonValue::from(source_count)),
            ("saturation_known", JsonValue::from(known_in_latest)),
            ("saturation_total", JsonValue::from(latest_total)),
            ("saturation_ratio", JsonValue::from(saturation)),
        ]))
    }
}

fn normalize_ws(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_space = false;
    for ch in s.trim().chars() {
        if ch.is_whitespace() || ch == '\u{3000}' {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quote_verification_and_stop_check() {
        let tmp = std::env::temp_dir().join(format!("imozuru-test-{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        let ws = ImozuruWorkspace::new(tmp.clone());
        ws.init_topic(
            "rust-search",
            "How does RustXNG work?",
            Some("RustXNG"),
            Some("RustXNG"),
            &["Architecture".to_owned()],
        )
        .unwrap();
        let body = "Line one header\nLine two detail with   spaces\nLine three fact\n".repeat(40);
        let saved = ws
            .save_raw_source(
                "rust-search",
                "rustxng-readme",
                "https://example.org/readme",
                "https://example.org/readme",
                "RustXNG",
                &body,
                "rustscrapling:http",
                false,
                true,
            )
            .unwrap();
        assert_eq!(saved.file, "rustxng-readme.md");

        let res = ws
            .verify_quotes(
                "rust-search",
                &[
                    (
                        "rustxng-readme.md".to_owned(),
                        2,
                        "detail with spaces".to_owned(),
                    ),
                    ("rustxng-readme.md".to_owned(), 2, "hallucinated text".to_owned()),
                ],
            )
            .unwrap();
        assert!(res[0].ok);
        assert!(!res[1].ok);

        let stop = ws.stop_check("rust-search").unwrap();
        assert_eq!(stop.get_str("decision"), Some("continue_need_round1"));
        let _ = fs::remove_dir_all(&tmp);
    }
}
