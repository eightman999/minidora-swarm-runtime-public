//! Babelea CLI.
//!
//! Subcommands:
//! - `babelea run <file> <query> [--budget N] [--show-pack]`
//! - `babelea export <input.bfacts|input.txt> <out.bpack> [--pack NAME]`
//! - `babelea inspect <file.bpack>`
//! - `babelea query-pack <file.bpack> <query> [--top-k N] [--budget N] [--facet NAME] [--tombstone FILE] [--dedup] [--multihop] [--reason] [--profile FILE] [--show-pack]`
//! - `babelea serve <file.bpack> [--tombstone FILE] [--wal FILE] [--auto-compact N] [--mem-repo DIR] [--mount [domain:]name=FILE]`
//! - `babelea pipe <file.bpack> [--budget N] [--top-k N] [--bsrc FILE] [--gate] [--dedup] [--multihop] [--reason] [--emit-slots] [--profile FILE]`
//! - `babelea sync <dir> <file.bpack> [--manifest FILE]`
//! - `babelea tune <file.bpack> --queries <bench.jsonl> [--budget N] [--rounds R] [-o|--out tuning.json]`
//! - `babelea bench [<file.bpack>...] [--synthetic N] [--queries FILE] [--iters N] [--budget N] [--top-k N] [--profile FILE]`
//! - `babelea mem-ingest <repo_dir> [<input_file_or_text>] [--today YYYY-MM-DD] [--subject S] [--core] [--pin]`
//! - `babelea mem-decay <repo_dir> [--today YYYY-MM-DD]`
//! - `babelea mem-index <repo_dir>`

use babelea::atomize::SentenceAtomizer;
use babelea::bpack::{write_bpack, Bpack, BsrcStore, BuildOptions, Tombstone};
use babelea::code::{
    atomize_source_auto, call_edges_to_raw_facts, extract_call_edges, SyncManifest,
};
use babelea::fact::{Day, TokenId};
use babelea::index::Index;
use babelea::ingest::{ingest, ingest_raw_facts, RawFact};
use babelea::ingest::Atomizer;
use babelea::neveremem::{
    apply_deterministic_decay, build_repository_index, ingest_raw_text_to_repo,
    inject_within_budget_with_tokenizer, load_memory_repo, refresh_repository_index_after_decay,
    IngestOptions,
};
use babelea::normalize::canonical_iso_date;
use babelea::overlay::OverlayEngine;
use babelea::pack::{
    assess_hit_confidence, gate_pack_text, pack, PackConfig, INSUFFICIENT_EVIDENCE_SENTINEL,
};
use babelea::reasoning::{
    extract_phonetic_tokens, reason_over_pack, search_bpack_extended, PackReasoningResult,
    PhoneticBpackIndex,
};
use babelea::retrieve::candidates_for_query;
use babelea::serialize::{serialize, split_pack_tokens_into_slots};
use babelea::serve::{parse_json, serve_stdio};
use babelea::store::Store;
use babelea::text_norm::{DedupSignature, DEFAULT_DEDUP_THRESHOLD};
use babelea::tokenizer::{NaiveTokenizer, O200kTokenizer, Tokenizer};
use babelea::tune::{
    build_synthetic_bpack, load_qa_tune_jsonl, pack_bpack_with_profile, run_bpack_benchmark,
    tune_bpack_profile, BpackTuningProfile,
};
use std::collections::BTreeMap;
use std::path::Path;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

fn today() -> Day {
    (SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
        / 86_400) as Day
}

fn expand_tilde_path(raw: &str) -> String {
    if raw == "~" {
        if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
            return Path::new(&home).to_string_lossy().into_owned();
        }
    } else if let Some(rest) = raw.strip_prefix("~/").or_else(|| raw.strip_prefix("~\\")) {
        if let Some(home) = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE")) {
            return Path::new(&home).join(rest).to_string_lossy().into_owned();
        }
    }
    raw.to_string()
}

fn unescape_tsv(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('t') => out.push('\t'),
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('\\') => out.push('\\'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => out.push('\\'),
            }
        } else {
            out.push(c);
        }
    }
    out
}

fn run<T: Tokenizer>(tok: &T, path: &str, query: &str, budget: usize, show_pack: bool, note: &str) {
    let text = std::fs::read_to_string(path).unwrap_or_else(|e| {
        eprintln!("cannot read {path}: {e}");
        std::process::exit(1);
    });
    let mut store = Store::new();
    let mut index = Index::new();
    let ids = ingest(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        tok,
        &text,
        path,
        today(),
    );

    let query_tokens = tok.encode_text(query);
    let (scored, _seeds) = candidates_for_query(&store, &index, tok, query, &[], 64);
    let cfg = PackConfig {
        budget_tokens: budget,
        ..PackConfig::default()
    };
    let packed = pack(&store, &index, tok, &query_tokens, &scored, &cfg);
    let tokens = serialize(&store, &packed, tok.delimiter());

    println!("tokenizer: {}{}", tok.id(), note);
    println!("facts: {}", ids.len());
    println!("pack facts: {}", packed.facts.len());
    println!("pack tokens: {} (budget {})", tokens.len(), budget);
    if show_pack {
        println!("pack text:");
        println!("{}", tok.decode(&tokens));
    }
}

fn export_pack<T: Tokenizer>(
    tok: &T,
    input_path: &str,
    out_path: &str,
    default_pack: &str,
    note: &str,
) {
    let t0 = Instant::now();
    let text = std::fs::read_to_string(input_path).unwrap_or_else(|e| {
        eprintln!("cannot read {input_path}: {e}");
        std::process::exit(1);
    });
    let mut store = Store::new();
    let mut index = Index::new();
    let rec_day = today();

    if input_path.ends_with(".bfacts") || input_path.ends_with(".tsv") {
        let mut by_pack: BTreeMap<String, Vec<RawFact>> = BTreeMap::new();
        for (line_no, line) in text.lines().enumerate() {
            if line.trim().is_empty() || line.starts_with('#') {
                continue;
            }
            let cols: Vec<&str> = line.split('\t').collect();
            if cols.len() < 5 {
                eprintln!(
                    "warning: skipping malformed line {} (<5 columns)",
                    line_no + 1
                );
                continue;
            }
            let pack_name = if cols[0].is_empty() {
                default_pack.to_string()
            } else {
                unescape_tsv(cols[0])
            };
            let title = if cols[1].is_empty() {
                None
            } else {
                Some(unescape_tsv(cols[1]))
            };
            let span_start = cols[2].parse::<usize>().unwrap_or(0);
            let span_end = cols[3].parse::<usize>().unwrap_or(0);
            let statement = unescape_tsv(cols[4]);
            let mut aliases = Vec::new();
            if cols.len() >= 6 && !cols[5].is_empty() {
                for pair in cols[5].split("||") {
                    if let Some((surf, alias)) = pair.split_once("::") {
                        let s = unescape_tsv(surf);
                        let a = unescape_tsv(alias);
                        if !s.is_empty() && !a.is_empty() {
                            aliases.push((s, a));
                        }
                    }
                }
            }
            by_pack.entry(pack_name).or_default().push(RawFact {
                statement,
                source_span: (span_start, span_end),
                aliases,
                title,
            });
        }
        for (pack_name, raws) in by_pack {
            ingest_raw_facts(&mut store, &mut index, tok, &raws, &pack_name, rec_day);
        }
    } else {
        ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            tok,
            &text,
            default_pack,
            rec_day,
        );
    }

    let written = write_bpack(
        Path::new(out_path),
        &store,
        &index,
        tok,
        &BuildOptions::default(),
    )
    .unwrap_or_else(|e| {
        eprintln!("cannot write {out_path}: {e}");
        std::process::exit(1);
    });

    println!("tokenizer: {}{}", tok.id(), note);
    println!("facts compiled: {}", store.len());
    println!("output: {} ({} bytes)", out_path, written);
    println!("elapsed_ms: {:.2}", t0.elapsed().as_secs_f64() * 1000.0);
}

fn inspect_pack(path: &str) {
    let t0 = Instant::now();
    let pack = Bpack::open(Path::new(path)).unwrap_or_else(|e| {
        eprintln!("cannot open {path}: {e}");
        std::process::exit(1);
    });
    let h = pack.header();
    println!("file: {path}");
    println!("open_us: {}", t0.elapsed().as_micros());
    println!("version: {}", h.version);
    println!("tokenizer_hash: 0x{:016x}", h.tokenizer_hash);
    println!("num_facts: {}", h.num_facts);
    println!("num_entities: {}", h.num_entities);
    println!("doc_count: {}", h.doc_count);
    println!("checksum: 0x{:016x}", h.checksum);
    println!("facets ({}):", pack.facet_names().len());
    for (bit, name) in pack.facet_names() {
        println!("  bit {bit:2} (0x{:016x}): {name}", 1u64 << (*bit & 63));
    }
}

fn pack_hits_with_dedup<T: Tokenizer>(
    pack: &Bpack,
    tok: &T,
    hits: &[babelea::bpack::BpackHit],
    budget: usize,
) -> (Vec<u32>, Vec<TokenId>) {
    let delim = tok.delimiter();
    let mut selected = Vec::new();
    let mut out_tokens = Vec::new();
    let mut dedup_pool: Vec<DedupSignature> = Vec::new();
    for h in hits {
        let toks = pack.fact_tokens(h.dense_id);
        if toks.is_empty() {
            continue;
        }
        let delim_cost = if selected.is_empty() { 0 } else { 1 };
        if out_tokens.len() + delim_cost + toks.len() > budget {
            continue;
        }
        let decoded = tok.decode(&toks);
        let sig = DedupSignature::from_text(&decoded);
        if sig.is_near_duplicate_of(&dedup_pool, DEFAULT_DEDUP_THRESHOLD) {
            continue;
        }
        dedup_pool.push(sig);
        if delim_cost == 1 {
            out_tokens.push(delim);
        }
        out_tokens.extend_from_slice(&toks);
        selected.push(h.dense_id);
    }
    (selected, out_tokens)
}

#[allow(clippy::too_many_arguments)]
fn query_pack<T: Tokenizer>(
    tok: &T,
    pack_path: &str,
    query: &str,
    top_k: usize,
    budget: usize,
    facet: Option<&str>,
    tomb_path: Option<&str>,
    dedup: bool,
    multihop: bool,
    reason: bool,
    profile_path: Option<&str>,
    show_pack: bool,
    note: &str,
) {
    let t_open = Instant::now();
    let pack = Bpack::open(Path::new(pack_path)).unwrap_or_else(|e| {
        eprintln!("cannot open {pack_path}: {e}");
        std::process::exit(1);
    });
    let open_us = t_open.elapsed().as_micros();

    if !pack.verify_tokenizer(tok) {
        eprintln!(
            "warning: tokenizer '{}' does not match pack header hash",
            tok.id()
        );
    }

    let facet_filter = facet.map(|name| {
        pack.facet_mask_for_pack(name).unwrap_or_else(|| {
            eprintln!("unknown facet '{name}'");
            std::process::exit(2);
        })
    });
    let tomb = tomb_path.map(|tp| {
        Tombstone::load_from_path(Path::new(tp)).unwrap_or_else(|e| {
            eprintln!("cannot load tombstone {tp}: {e}");
            std::process::exit(1);
        })
    });
    let profile = profile_path.map(|pp| {
        BpackTuningProfile::load_json(Path::new(pp)).unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(1);
        })
    });

    let t_q = Instant::now();
    let (hits_len, packed_count, packed_tokens, stats_opt) = if let Some(prof) = &profile {
        let out = pack_bpack_with_profile(
            &pack,
            tok,
            query,
            budget,
            facet_filter,
            tomb.as_ref(),
            None,
            prof,
            false,
        );
        let slot_cnt = split_pack_tokens_into_slots(tok, &out.tokens).len();
        (out.hit_count, slot_cnt, out.tokens, None)
    } else {
        let need_phon = !extract_phonetic_tokens(query).is_empty() || multihop || reason;
        let phon_idx = if need_phon {
            Some(PhoneticBpackIndex::build(&pack, tok))
        } else {
            None
        };
        let (hits, stats) = search_bpack_extended(
            &pack,
            tok,
            phon_idx.as_ref(),
            query,
            facet_filter,
            tomb.as_ref(),
            top_k,
            multihop || reason,
        );
        let (selected, packed_tokens) = if dedup {
            pack_hits_with_dedup(&pack, tok, &hits, budget)
        } else {
            pack.pack_tokens_within_budget(&hits, tok.delimiter(), budget)
        };
        (hits.len(), selected.len(), packed_tokens, Some(stats))
    };
    let query_us = t_q.elapsed().as_micros();

    println!("tokenizer: {}{}", tok.id(), note);
    println!("mmap_open_us: {open_us}");
    println!("query_us: {query_us}");
    if let Some(stats) = stats_opt {
        println!(
            "wand_stats: docs_scored={} blocks_skipped={} blocks_decoded={}",
            stats.docs_scored, stats.blocks_skipped, stats.blocks_decoded
        );
    }
    println!("hits: {}, packed: {}", hits_len, packed_count);
    println!("pack_tokens: {} (budget {})", packed_tokens.len(), budget);
    if reason {
        let slots = split_pack_tokens_into_slots(tok, &packed_tokens);
        if slots.is_empty() {
            println!("passthrough: true");
            println!("reasoning_abstain: false");
        } else {
            let r = reason_over_pack(query, &slots);
            println!("passthrough: false");
            println!("reasoning_abstain: {}", r.abstain);
            if let Some(ar) = r.abstain_reason {
                println!("abstain_reason: {ar}");
            }
            if let Some(syn) = r.best_synthesis {
                println!("synthesized: {syn}");
            }
        }
    }
    if show_pack {
        println!("pack text:");
        println!("{}", tok.decode(&packed_tokens));
    }
}

fn parse_mount_spec(spec: &str) -> (String, babelea::federated::PackDomain, String) {
    use babelea::federated::PackDomain;
    let Some((lhs, path)) = spec.split_once('=') else {
        eprintln!("invalid --mount '{spec}' (expected [domain:]name=path.bpack)");
        std::process::exit(2);
    };
    let expanded = expand_tilde_path(path);
    if let Some((dom_s, name)) = lhs.split_once(':') {
        let dom = match dom_s.to_ascii_lowercase().as_str() {
            "code" => PackDomain::Code,
            "memory" | "mem" => PackDomain::Memory,
            "knowledge" | "know" => PackDomain::Knowledge,
            _ => PackDomain::General,
        };
        (name.to_string(), dom, expanded)
    } else {
        (lhs.to_string(), PackDomain::General, expanded)
    }
}


fn eval_smoke_pack<T: Tokenizer>(
    tok: &T,
    pack_path: &str,
    cases_path: &str,
    peer_mounts: &[String],
    budget_tokens: usize,
    top_k: usize,
) {
    let mut engine = OverlayEngine::open(Path::new(pack_path), None).unwrap_or_else(|e| {
        eprintln!("error: failed to open {pack_path}: {e}");
        std::process::exit(1);
    });
    for mspec in peer_mounts {
        let (mname, mdom, mpath) = parse_mount_spec(mspec);
        let expanded = expand_tilde_path(&mpath);
        let peer_eng = OverlayEngine::open(Path::new(&expanded), None).unwrap_or_else(|e| {
            eprintln!("error: failed to open mount {mname}={expanded}: {e}");
            std::process::exit(1);
        });
        engine.add_peer_mount(mname, mdom, peer_eng);
    }

    let raw = std::fs::read_to_string(cases_path).unwrap_or_else(|e| {
        eprintln!("error: failed to read cases file {cases_path}: {e}");
        std::process::exit(1);
    });

    let mut total = 0usize;
    let mut passed = 0usize;
    for (line_idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        total += 1;
        let val = match babelea::serve::parse_json(trimmed) {
            Ok(v) => v,
            Err(e) => {
                eprintln!("FAIL line {}: invalid JSON: {e}", line_idx + 1);
                continue;
            }
        };
        let Some(query) = val.get("query").and_then(|v| v.as_str()) else {
            eprintln!("FAIL line {}: missing string field 'query'", line_idx + 1);
            continue;
        };
        let mode = val
            .get("mode")
            .and_then(|v| v.as_str())
            .unwrap_or("query");
        let expect_top = val.get("expect_top_contains").and_then(|v| v.as_str());
        let forbid_top = val.get("forbid_top_contains").and_then(|v| v.as_str());
        let expect_pt = val.get("expect_passthrough").and_then(|v| v.as_bool());
        if expect_top.is_none() && forbid_top.is_none() && expect_pt.is_none() {
            eprintln!(
                "FAIL line {} ({query:?}): no assertion fields specified (set expect_top_contains, forbid_top_contains, or expect_passthrough)",
                line_idx + 1
            );
            continue;
        }
        let max_waves = val
            .get("max_waves")
            .and_then(|v| v.as_usize())
            .unwrap_or(3);

        let (passthrough, top_text) = match mode {
            "stigmergy" => {
                let res = engine.stigmergic_pack(tok, query, &[], budget_tokens, top_k, max_waves);
                let top = res
                    .slots
                    .first()
                    .cloned()
                    .unwrap_or_else(|| res.intrinsic_premise.clone());
                (res.passthrough, top)
            }
            "query" => {
                let (hits, _) = engine.search(tok, query, &[], None, top_k);
                let top = hits
                    .first()
                    .map(|h| engine.hit_text(tok, h))
                    .unwrap_or_default();
                (hits.is_empty(), top)
            }
            other => {
                eprintln!(
                    "FAIL line {} ({query:?}): unsupported mode {other:?} (expected 'query' or 'stigmergy')",
                    line_idx + 1
                );
                continue;
            }
        };

        let mut errs: Vec<String> = Vec::new();
        if let Some(exp_pt) = expect_pt {
            if passthrough != exp_pt {
                errs.push(format!(
                    "expected passthrough={exp_pt}, got passthrough={passthrough} (top={top_text:?})"
                ));
            }
        }
        if let Some(needle) = expect_top {
            if !top_text.contains(needle) {
                errs.push(format!(
                    "expected top to contain {needle:?}, got {top_text:?}"
                ));
            }
        }
        if let Some(needle) = forbid_top {
            if top_text.contains(needle) {
                errs.push(format!(
                    "forbidden substring {needle:?} found in top {top_text:?}"
                ));
            }
        }

        if errs.is_empty() {
            passed += 1;
        } else {
            eprintln!("FAIL line {} ({query:?}): {}", line_idx + 1, errs.join("; "));
        }
    }

    if total == 0 {
        eprintln!("error: no smoke cases found in {cases_path}");
        std::process::exit(1);
    }
    if passed == total {
        println!("eval-smoke: PASS ({passed}/{total})");
    } else {
        eprintln!("eval-smoke: FAIL ({passed}/{total})");
        std::process::exit(1);
    }
}

fn serve_pack<T: Tokenizer>(
    tok: &T,
    pack_path: &str,
    tomb_path: Option<&str>,
    wal_path: Option<&str>,
    auto_compact: Option<usize>,
    mem_repo: Option<&str>,
    peer_mounts: &[String],
) {
    let mut engine = OverlayEngine::open_or_create_with_wal(
        Path::new(pack_path),
        tomb_path.map(Path::new),
        wal_path.map(Path::new),
        tok,
    )
    .unwrap_or_else(|e| {
        eprintln!("cannot open or initialize {pack_path}: {e}");
        std::process::exit(1);
    });
    if let Some(threshold) = auto_compact {
        engine.set_auto_compact(threshold, Path::new(pack_path).to_path_buf());
    }
    if let Some(mr) = mem_repo {
        engine.set_mem_repo(Path::new(mr).to_path_buf());
    }
    for mspec in peer_mounts {
        let (mname, mdom, mpath) = parse_mount_spec(mspec);
        let peer_eng = OverlayEngine::open(Path::new(&mpath), None).unwrap_or_else(|e| {
            eprintln!("cannot open peer mount {mpath}: {e}");
            std::process::exit(1);
        });
        engine.add_peer_mount(mname, mdom, peer_eng);
    }
    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    if let Err(e) = serve_stdio(&mut engine, tok, stdin.lock(), stdout.lock()) {
        eprintln!("serve error: {e}");
        std::process::exit(1);
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

#[allow(clippy::too_many_arguments)]
fn format_pipe_jsonl_record(
    id_str: &str,
    query: &str,
    final_text: &str,
    token_len: usize,
    hits_len: usize,
    passthrough: bool,
    confidence: &str,
    coverage: f64,
    latency_us: u128,
    slots: Option<&[String]>,
    reasoning: Option<&PackReasoningResult>,
) -> String {
    let mut rec = format!(
        "{{\"id\":{},\"query\":{},\"passthrough\":{},\"pack\":{},\"tokens\":{},\"hits\":{},\"confidence\":{},\"coverage\":{:.3},\"latency_us\":{}",
        json_escape(id_str),
        json_escape(query),
        passthrough,
        json_escape(final_text),
        token_len,
        hits_len,
        json_escape(confidence),
        coverage,
        latency_us
    );
    if let Some(sl) = slots {
        rec.push_str(",\"slots\":[");
        for (i, item) in sl.iter().enumerate() {
            if i > 0 {
                rec.push(',');
            }
            rec.push_str(&json_escape(item));
        }
        rec.push(']');
    }
    if let Some(r) = reasoning {
        let eff_abstain = if passthrough {
            false
        } else {
            r.abstain || confidence == "insufficient"
        };
        rec.push_str(&format!(",\"abstain\":{eff_abstain}"));
        if !eff_abstain {
            rec.push_str(",\"abstain_reason\":null");
        } else {
            match r.abstain_reason {
                Some(ar) => rec.push_str(&format!(",\"abstain_reason\":{}", json_escape(ar))),
                None if confidence == "insufficient" => {
                    rec.push_str(",\"abstain_reason\":\"insufficient_pack_confidence\"");
                }
                None => rec.push_str(",\"abstain_reason\":null"),
            }
        }
        match &r.best_synthesis {
            Some(syn) if !eff_abstain && !passthrough => {
                rec.push_str(&format!(",\"synthesized\":{}", json_escape(syn)));
            }
            _ => rec.push_str(",\"synthesized\":null"),
        }
    }
    rec.push('}');
    rec
}

/// U7 + PR #6 backport: High-throughput single-process JSONL batch stream (`babelea pipe`)
/// with native `"query"` passthrough, optional `--emit-slots`, `--dedup`, and `--profile`.
#[allow(clippy::too_many_arguments)]
fn pipe_pack<T: Tokenizer>(
    tok: &T,
    pack_path: &str,
    default_budget: usize,
    default_top_k: usize,
    bsrc_path: Option<&str>,
    gate_insufficient: bool,
    dedup: bool,
    default_multihop: bool,
    default_reason: bool,
    emit_slots: bool,
    profile_path: Option<&str>,
) {
    use std::io::{BufRead, Write};
    let pack = Bpack::open(Path::new(pack_path)).unwrap_or_else(|e| {
        eprintln!("cannot open {pack_path}: {e}");
        std::process::exit(1);
    });
    let bsrc = bsrc_path.map(|p| {
        BsrcStore::open(Path::new(p)).unwrap_or_else(|e| {
            eprintln!("cannot open .bsrc {p}: {e}");
            std::process::exit(1);
        })
    });
    let profile = profile_path.map(|pp| {
        BpackTuningProfile::load_json(Path::new(pp)).unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(1);
        })
    });
    let phon_idx = PhoneticBpackIndex::build(&pack, tok);

    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut out = std::io::BufWriter::new(stdout.lock());

    for (line_idx, line_res) in stdin.lock().lines().enumerate() {
        let Ok(line) = line_res else { break };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (id_str, query, budget, top_k, facet_mask, line_multihop, line_reason) =
            if trimmed.starts_with('{') {
                match parse_json(trimmed) {
                    Ok(v) => {
                        let id = v
                            .get("id")
                            .and_then(|x| {
                                x.as_str()
                                    .map(str::to_string)
                                    .or_else(|| x.as_u64().map(|n| n.to_string()))
                            })
                            .unwrap_or_else(|| line_idx.to_string());
                        let q = v
                            .get("query")
                            .and_then(|x| x.as_str())
                            .unwrap_or("")
                            .to_string();
                        let b = v
                            .get("budget")
                            .and_then(|x| x.as_usize())
                            .unwrap_or(default_budget);
                        let k = v
                            .get("top_k")
                            .and_then(|x| x.as_usize())
                            .unwrap_or(default_top_k);
                        // Fail-closed facet resolution: non-empty unknown or non-string facet => Some(0).
                        let fm = match v.get("facet") {
                            None | Some(babelea::serve::JsonVal::Null) => None,
                            Some(babelea::serve::JsonVal::Str(f)) if f.is_empty() => None,
                            Some(babelea::serve::JsonVal::Str(f)) => {
                                Some(pack.facet_mask_for_pack(f).unwrap_or(0))
                            }
                            Some(_) => Some(0),
                        };
                        let r = v
                            .get("reason")
                            .and_then(|x| x.as_bool())
                            .unwrap_or(default_reason);
                        let mh = v
                            .get("multihop")
                            .and_then(|x| x.as_bool())
                            .unwrap_or(default_multihop || r);
                        (id, q, b, k, fm, mh, r)
                    }
                    Err(_) => (
                        line_idx.to_string(),
                        trimmed.to_string(),
                        default_budget,
                        default_top_k,
                        None,
                        default_multihop || default_reason,
                        default_reason,
                    ),
                }
            } else {
                (
                    line_idx.to_string(),
                    trimmed.to_string(),
                    default_budget,
                    default_top_k,
                    None,
                    default_multihop || default_reason,
                    default_reason,
                )
            };

        let t0 = Instant::now();

        let (packed_tokens, final_text, hits_len, conf_str, coverage, gated) =
            if let Some(prof) = &profile {
                let mut eff_prof = prof.clone();
                if top_k != default_top_k {
                    eff_prof.top_k = top_k;
                }
                let res = pack_bpack_with_profile(
                    &pack,
                    tok,
                    &query,
                    budget,
                    facet_mask,
                    None,
                    bsrc.as_ref(),
                    &eff_prof,
                    gate_insufficient,
                );
                let c_str = res.confidence.level.as_str();
                let cov = res.confidence.query_coverage;
                (
                    res.tokens,
                    res.text,
                    res.hit_count,
                    c_str,
                    cov,
                    gate_insufficient && res.gated,
                )
            } else {
                let (hits, _stats) = search_bpack_extended(
                    &pack,
                    tok,
                    Some(&phon_idx),
                    &query,
                    facet_mask,
                    None,
                    top_k,
                    line_multihop,
                );

                let packed_tokens = if bsrc.is_some() {
                    pack.pack_with_verbatim_promotion(tok, &hits, budget, bsrc.as_ref(), 1)
                } else if dedup {
                    pack_hits_with_dedup(&pack, tok, &hits, budget).1
                } else {
                    pack.pack_tokens_within_budget(&hits, tok.delimiter(), budget)
                        .1
                };

                let scored_items: Vec<(f64, Vec<u32>)> = hits
                    .iter()
                    .take(8)
                    .map(|h| (h.score, pack.fact_tokens(h.dense_id)))
                    .collect();
                let conf = assess_hit_confidence(tok, &query, &scored_items);
                let raw_text = tok.decode(&packed_tokens);
                let is_gated =
                    gate_insufficient && conf.level == babelea::pack::PackConfidence::Insufficient;
                let final_text = if gate_insufficient {
                    gate_pack_text(&conf, &raw_text)
                } else {
                    raw_text
                };
                (
                    packed_tokens,
                    final_text,
                    hits.len(),
                    conf.level.as_str(),
                    conf.query_coverage,
                    is_gated,
                )
            };
        let latency_us = t0.elapsed().as_micros();

        let raw_slots = if emit_slots || line_reason {
            split_pack_tokens_into_slots(tok, &packed_tokens)
        } else {
            Vec::new()
        };
        let reasoning_opt = if line_reason {
            Some(reason_over_pack(&query, &raw_slots))
        } else {
            None
        };
        let eff_gated = gated
            || (gate_insufficient && reasoning_opt.as_ref().is_some_and(|r| r.abstain));
        let eff_final_text = if eff_gated {
            INSUFFICIENT_EVIDENCE_SENTINEL.to_string()
        } else {
            final_text
        };
        let slot_vec = if emit_slots {
            if eff_gated {
                Some(Vec::new())
            } else {
                Some(raw_slots)
            }
        } else {
            None
        };

        let passthrough = !eff_gated && packed_tokens.is_empty();
        let rec = format_pipe_jsonl_record(
            &id_str,
            &query,
            &eff_final_text,
            packed_tokens.len(),
            hits_len,
            passthrough,
            conf_str,
            coverage,
            latency_us,
            slot_vec.as_deref(),
            reasoning_opt.as_ref(),
        );
        if let Err(e) = writeln!(out, "{rec}").and_then(|_| out.flush()) {
            if e.kind() == std::io::ErrorKind::BrokenPipe {
                break;
            }
            eprintln!("pipe write error: {e}");
            std::process::exit(1);
        }
    }
}

fn collect_file_symbols_for_sync(rel: &str, content: &str, out: &mut std::collections::HashSet<String>) {
    for raw_line in content.lines() {
        let trimmed = raw_line.trim();
        let name = if rel.ends_with(".rs") {
            trimmed.find("fn ").map(|pos| {
                trimmed[pos + 3..]
                    .trim_start()
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect::<String>()
            })
        } else if rel.ends_with(".py") {
            trimmed.find("def ").map(|pos| {
                trimmed[pos + 4..]
                    .trim_start()
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect::<String>()
            })
        } else if rel.ends_with(".ts")
            || rel.ends_with(".tsx")
            || rel.ends_with(".js")
            || rel.ends_with(".jsx")
        {
            trimmed.find("function ").map(|pos| {
                trimmed[pos + 9..]
                    .trim_start()
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect::<String>()
            })
        } else if rel.ends_with(".go") {
            trimmed.strip_prefix("func ").map(|rest| {
                let r = rest.trim_start();
                let after = if r.starts_with('(') {
                    r.find(')').map(|i| r[i + 1..].trim_start()).unwrap_or(r)
                } else {
                    r
                };
                after
                    .chars()
                    .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
                    .collect::<String>()
            })
        } else {
            None
        };
        if let Some(ident) = name {
            if ident.len() >= 2 {
                out.insert(ident);
            }
        }
    }
}

/// U8: Incremental directory sync with cross-language AST + Call-Graph extraction (`babelea sync`).
fn sync_dir_inner<T: Tokenizer>(
    tok: &T,
    dir_path: &str,
    pack_path: &str,
    manifest_path: &str,
) -> Result<(usize, usize, usize, usize), String> {
    let root = Path::new(dir_path);
    let manifest_p = Path::new(manifest_path);
    let old_manifest = match SyncManifest::load(manifest_p) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => SyncManifest::default(),
        Err(e) => return Err(format!("cannot load manifest {manifest_path}: {e}")),
    };
    let (diff, new_manifest) = old_manifest
        .diff_directory(root)
        .map_err(|e| format!("cannot scan {dir_path}: {e}"))?;

    let pack_p = Path::new(pack_path);
    let rec_day = today();

    let needs_ingest = !pack_p.exists() || !diff.added.is_empty() || !diff.modified.is_empty();
    let mut known = std::collections::HashSet::new();
    if needs_ingest {
        for rel in new_manifest.files.keys() {
            let full = root.join(rel);
            let content = std::fs::read_to_string(&full)
                .map_err(|e| format!("cannot read {}: {e}", full.display()))?;
            collect_file_symbols_for_sync(rel, &content, &mut known);
        }
    }

    if !pack_p.exists() {
        let mut store = Store::new();
        let mut index = Index::new();
        for rel in new_manifest.files.keys() {
            let full = root.join(rel);
            let content = std::fs::read_to_string(&full)
                .map_err(|e| format!("cannot read {}: {e}", full.display()))?;
            let mut raws = atomize_source_auto(rel, &content);
            let edges = extract_call_edges(rel, &content, &known);
            raws.extend(call_edges_to_raw_facts(&edges));
            if raws.is_empty() {
                raws = SentenceAtomizer.atomize(&content);
            }
            for raw in &mut raws {
                if raw.title.is_none() {
                    raw.title = Some(rel.clone());
                }
            }
            ingest_raw_facts(&mut store, &mut index, tok, &raws, rel, rec_day);
        }
        write_bpack(pack_p, &store, &index, tok, &BuildOptions::default())
            .map_err(|e| format!("cannot write {pack_path}: {e}"))?;
    } else if !diff.added.is_empty() || !diff.modified.is_empty() || !diff.deleted.is_empty() {
        let auto_tomb = pack_p.with_extension("btomb");
        let auto_wal = pack_p.with_extension("bwal");
        let tomb_opt = if auto_tomb.exists() {
            Some(auto_tomb.as_path())
        } else {
            None
        };
        let wal_opt = if auto_wal.exists() {
            Some(auto_wal.as_path())
        } else {
            None
        };
        let mut eng = OverlayEngine::open_with_wal(pack_p, tomb_opt, wal_opt, tok)
            .map_err(|e| format!("cannot open {pack_path}: {e}"))?;
        for rel in &diff.deleted {
            eng.refresh_file_raw_facts(tok, rel, rel, &[])
                .map_err(|e| format!("cannot remove facts for {rel}: {e}"))?;
        }
        for rel in diff.added.iter().chain(diff.modified.iter()) {
            let full = root.join(rel);
            let content = std::fs::read_to_string(&full)
                .map_err(|e| format!("cannot read {}: {e}", full.display()))?;
            let mut raws = atomize_source_auto(rel, &content);
            let edges = extract_call_edges(rel, &content, &known);
            raws.extend(call_edges_to_raw_facts(&edges));
            if raws.is_empty() {
                raws = SentenceAtomizer.atomize(&content);
            }
            for raw in &mut raws {
                if raw.title.is_none() {
                    raw.title = Some(rel.clone());
                }
            }
            eng.refresh_file_raw_facts(tok, rel, rel, &raws)
                .map_err(|e| format!("cannot refresh facts for {rel}: {e}"))?;
        }
        eng.compact_to_path(tok, pack_p)
            .map_err(|e| format!("cannot compact {pack_path}: {e}"))?;
    }

    new_manifest
        .save(manifest_p)
        .map_err(|e| format!("cannot save manifest {manifest_path}: {e}"))?;
    Ok((
        diff.added.len(),
        diff.modified.len(),
        diff.deleted.len(),
        new_manifest.files.len(),
    ))
}

fn sync_dir<T: Tokenizer>(tok: &T, dir_path: &str, pack_path: &str, manifest_path: &str) {
    let t0 = Instant::now();
    let (added, modified, deleted, total_files) =
        sync_dir_inner(tok, dir_path, pack_path, manifest_path).unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(1);
        });
    println!(
        "sync complete: added={added} modified={modified} deleted={deleted} total_files={total_files} elapsed_ms={:.2}",
        t0.elapsed().as_secs_f64() * 1000.0
    );
}

fn run_tune_cmd<T: Tokenizer>(
    tok: &T,
    pack_path: &str,
    queries_path: &str,
    budget: usize,
    rounds: usize,
    out_path: Option<&str>,
) {
    let t0 = Instant::now();
    let pack = Bpack::open(Path::new(pack_path)).unwrap_or_else(|e| {
        eprintln!("cannot open {pack_path}: {e}");
        std::process::exit(1);
    });
    let cases = load_qa_tune_jsonl(Path::new(queries_path)).unwrap_or_else(|e| {
        eprintln!("{e}");
        std::process::exit(1);
    });
    let rep = tune_bpack_profile(
        &pack,
        tok,
        &cases,
        budget,
        BpackTuningProfile::default(),
        rounds,
    );
    if let Some(op) = out_path {
        rep.best_profile
            .save_json(Path::new(op))
            .unwrap_or_else(|e| {
                eprintln!("{e}");
                std::process::exit(1);
            });
        println!("saved_profile: {op}");
    }
    println!(
        "tune_complete: cases={} initial_score={:.4} final_score={:.4} elapsed_ms={:.2}",
        rep.cases,
        rep.initial_score,
        rep.final_score,
        t0.elapsed().as_secs_f64() * 1000.0
    );
    print!("{}", rep.best_profile.to_json_pretty());
}

fn load_bench_queries(path: &Path) -> Vec<String> {
    let raw = std::fs::read_to_string(path).unwrap_or_else(|e| {
        eprintln!("cannot read {}: {e}", path.display());
        std::process::exit(1);
    });
    let mut out = Vec::new();
    for line in raw.lines() {
        let t = line.trim();
        if t.is_empty() || t.starts_with('#') {
            continue;
        }
        if t.starts_with('{') {
            if let Ok(v) = parse_json(t) {
                if let Some(q) = v.get("query").and_then(|x| x.as_str()) {
                    if !q.trim().is_empty() {
                        out.push(q.trim().to_string());
                    }
                }
            }
        } else {
            out.push(t.to_string());
        }
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn run_bench_cmd<T: Tokenizer + Sync>(
    tok: &T,
    pack_paths: &[String],
    synthetic_facts: Option<usize>,
    queries_path: Option<&str>,
    iters: usize,
    budget: usize,
    top_k: usize,
    profile_path: Option<&str>,
) {
    let packs: Vec<Bpack> = if !pack_paths.is_empty() {
        pack_paths
            .iter()
            .map(|p| {
                Bpack::open(Path::new(p)).unwrap_or_else(|e| {
                    eprintln!("cannot open {p}: {e}");
                    std::process::exit(1);
                })
            })
            .collect()
    } else {
        let n = synthetic_facts.unwrap_or(1_000);
        vec![build_synthetic_bpack(tok, n)]
    };

    let queries = queries_path
        .map(|p| load_bench_queries(Path::new(p)))
        .unwrap_or_default();
    let profile = profile_path.map(|pp| {
        BpackTuningProfile::load_json(Path::new(pp)).unwrap_or_else(|e| {
            eprintln!("{e}");
            std::process::exit(1);
        })
    });
    if profile.is_some() && packs.len() > 1 {
        let ignored = ignored_profile_flags("bench", false, false, false, true);
        if !ignored.is_empty() {
            eprintln!(
                "warning: bench with {} shards ignores: {}",
                packs.len(),
                ignored.join(", ")
            );
        }
    }

    let rep = run_bpack_benchmark(
        packs,
        tok,
        &queries,
        iters,
        budget,
        top_k,
        profile.as_ref(),
    );
    println!(
        "babelea bench: shards={} total_facts={} queries={} budget={} top_k={}",
        rep.shards, rep.total_facts, rep.queries_executed, rep.budget_tokens, rep.top_k
    );
    println!(
        "throughput: {:.1} queries/sec (elapsed {:.2} ms)",
        rep.qps, rep.elapsed_ms
    );
    println!(
        "latency_us: mean={:.1} p50={} p95={} p99={}",
        rep.mean_us, rep.p50_us, rep.p95_us, rep.p99_us
    );
    println!(
        "efficiency: avg_packed_tokens={:.1} wand_block_skip={:.1}%",
        rep.avg_packed_tokens,
        rep.wand_skip_ratio * 100.0
    );
}

fn extract_text_from_json_content(val: &babelea::serve::JsonVal) -> Option<String> {
    if let Some(s) = val.as_str() {
        let t = s.trim();
        return if t.is_empty() {
            None
        } else {
            Some(t.to_string())
        };
    }
    if let Some(arr) = val.as_arr() {
        let mut parts = Vec::new();
        for item in arr {
            if let Some(s) = item.as_str() {
                if !s.trim().is_empty() {
                    parts.push(s.trim().to_string());
                }
            } else if item.get("type").and_then(|x| x.as_str()) == Some("text")
                || item.get("text").is_some()
            {
                if let Some(t) = item.get("text").and_then(|x| x.as_str()) {
                    if !t.trim().is_empty() {
                        parts.push(t.trim().to_string());
                    }
                }
            }
        }
        if !parts.is_empty() {
            return Some(parts.join("\n"));
        }
    }
    None
}

fn extract_from_transcript_jsonl(path: &str) -> Option<String> {
    let expanded = expand_tilde_path(path);
    let raw = std::fs::read_to_string(&expanded).ok()?;
    let lines: Vec<&str> = raw.lines().filter(|l| !l.trim().is_empty()).collect();
    let mut parts = Vec::new();
    for line in lines.iter().rev().take(16).rev() {
        let Ok(v) = parse_json(line) else { continue };
        let msg = v.get("message").unwrap_or(&v);
        if let Some(content) = msg.get("content").and_then(extract_text_from_json_content) {
            parts.push(content);
        } else if let Some(text) = v.get("text").and_then(|x| x.as_str()) {
            let t = text.trim();
            if !t.is_empty() {
                parts.push(t.to_string());
            }
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("\n"))
    }
}

fn extract_hook_payload(raw_stdin: &str) -> (String, Option<String>) {
    let trimmed = raw_stdin.trim();
    if trimmed.is_empty() {
        return (String::new(), None);
    }
    if trimmed.starts_with('{') {
        if let Ok(v) = parse_json(trimmed) {
            let sid = v
                .get("session_id")
                .or_else(|| v.get("sessionId"))
                .and_then(|x| x.as_str())
                .map(str::to_string);
            for key in [
                "prompt",
                "user_prompt",
                "query",
                "message",
                "text",
                "content",
                "last_assistant_message",
            ] {
                if let Some(mut out) = v.get(key).and_then(extract_text_from_json_content) {
                    for rkey in [
                        "response",
                        "assistant_response",
                        "assistant",
                        "output",
                        "last_assistant_message",
                    ] {
                        if rkey == key {
                            continue;
                        }
                        if let Some(r) = v.get(rkey).and_then(extract_text_from_json_content) {
                            out.push('\n');
                            out.push_str(&r);
                            break;
                        }
                    }
                    return (out, sid);
                }
            }
            if let Some(msgs) = v.get("messages").and_then(|x| x.as_arr()) {
                let mut parts = Vec::new();
                for m in msgs.iter().rev().take(6).rev() {
                    if let Some(c) = m.get("content").and_then(extract_text_from_json_content) {
                        parts.push(c);
                    }
                }
                if !parts.is_empty() {
                    return (parts.join("\n"), sid);
                }
            }
            if let Some(tp) = v.get("transcript_path").and_then(|x| x.as_str()) {
                if let Some(txt) = extract_from_transcript_jsonl(tp) {
                    return (txt, sid);
                }
            }
            // Valid JSON hook envelope with no extractable text: do NOT ingest raw JSON metadata.
            return (String::new(), sid);
        }
    }
    (trimmed.to_string(), None)
}

#[allow(clippy::too_many_arguments)]
fn run_hook_prefetch<T: Tokenizer>(
    tok: &T,
    pack_path: &str,
    explicit_query: Option<&str>,
    tomb_path: Option<&str>,
    wal_path: Option<&str>,
    mem_repo: Option<&str>,
    peer_mounts: &[String],
    session_id_opt: Option<&str>,
    budget: usize,
) {
    use std::io::Read;
    let (query, stdin_sid) = if let Some(q) = explicit_query {
        (q.trim().to_string(), None)
    } else {
        let mut buf = String::new();
        let _ = std::io::stdin().read_to_string(&mut buf);
        extract_hook_payload(&buf)
    };
    if query.is_empty() || budget == 0 {
        return;
    }
    let session_id = session_id_opt
        .or(stdin_sid.as_deref())
        .unwrap_or("agent-hook");

    let mut engine = OverlayEngine::open_or_create_with_wal(
        Path::new(pack_path),
        tomb_path.map(Path::new),
        wal_path.map(Path::new),
        tok,
    )
    .unwrap_or_else(|e| {
        eprintln!("cannot open {pack_path}: {e}");
        std::process::exit(1);
    });
    for mspec in peer_mounts {
        let (mname, mdom, mpath) = parse_mount_spec(mspec);
        if Path::new(&mpath).exists() {
            if let Ok(peer_eng) = OverlayEngine::open(Path::new(&mpath), None) {
                engine.add_peer_mount(mname, mdom, peer_eng);
            }
        }
    }

    let mut out_parts: Vec<String> = Vec::new();
    let nv_budget = if mem_repo.is_some() { budget / 3 } else { 0 };
    let mut nv_used = 0usize;

    if let Some(mr) = mem_repo {
        let mr_path = Path::new(mr);
        if nv_budget > 0 && mr_path.exists() {
            if let Ok(entries) = load_memory_repo(mr_path) {
                let inj = inject_within_budget_with_tokenizer(
                    tok,
                    &entries,
                    &query,
                    nv_budget,
                    None,
                    None,
                );
                let grounded: Vec<String> = inj
                    .items
                    .iter()
                    .filter(|it| babelea::reasoning::fact_has_content_match(&query, it))
                    .map(|it| babelea::reasoning::clean_premise_sentence(it))
                    .filter(|it| !it.is_empty())
                    .collect();
                if !grounded.is_empty() {
                    if !inj.core_fused.trim().is_empty() {
                        let cf = babelea::reasoning::clean_premise_sentence(&inj.core_fused);
                        if !cf.is_empty() {
                            out_parts.push(cf);
                        }
                    }
                    out_parts.push(babelea::reasoning::join_premise_sentences(&grounded));
                    nv_used = inj.used_tokens.min(nv_budget);
                }
            }
        }
    }

    let pack_budget = budget.saturating_sub(nv_used);
    if pack_budget > 0 {
        if !peer_mounts.is_empty() {
            let stig = engine.stigmergic_pack(tok, &query, &[], pack_budget, 24, 3);
            if !stig.passthrough && !stig.intrinsic_premise.trim().is_empty() {
                out_parts.push(stig.intrinsic_premise.trim().to_string());
            }
        } else {
            let turn = engine.session_turn(tok, session_id, &query, pack_budget, 0.55, 24);
            if !turn.passthrough && !turn.premise.premise_text.trim().is_empty() {
                out_parts.push(turn.premise.premise_text.trim().to_string());
            }
        }
    }

    if !out_parts.is_empty() {
        println!("{}", out_parts.join(" "));
    }
}

#[allow(clippy::too_many_arguments)]
fn run_hook_ingest_inner<T: Tokenizer>(
    tok: &T,
    pack_path: &str,
    explicit_text: Option<&str>,
    tomb_path: Option<&str>,
    wal_path: Option<&str>,
    mem_repo: Option<&str>,
    session_id_opt: Option<&str>,
    pack_name: &str,
    auto_compact: Option<usize>,
) -> Result<(), String> {
    use std::io::Read;
    let (raw_text, stdin_sid) = if let Some(t) = explicit_text {
        (t.trim().to_string(), None)
    } else {
        let mut buf = String::new();
        std::io::stdin()
            .read_to_string(&mut buf)
            .map_err(|e| format!("cannot read stdin: {e}"))?;
        extract_hook_payload(&buf)
    };
    if raw_text.is_empty() {
        return Ok(());
    }
    let session_id = session_id_opt
        .or(stdin_sid.as_deref())
        .unwrap_or("agent-hook");

    let pack_p = Path::new(pack_path);
    let mut engine = OverlayEngine::open_or_create_with_wal(
        pack_p,
        tomb_path.map(Path::new),
        wal_path.map(Path::new),
        tok,
    )
    .map_err(|e| format!("cannot open {pack_path}: {e}"))?;
    if let Some(threshold) = auto_compact {
        engine.set_auto_compact(threshold, pack_p.to_path_buf());
    }

    let rec_day = today();
    let turn_id = format!(
        "t{}",
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0)
    );
    engine
        .append_memory_turn(tok, session_id, &turn_id, rec_day, &raw_text)
        .map_err(|e| format!("cannot append memory turn to {pack_path}: {e}"))?;

    for raw in SentenceAtomizer.atomize(&raw_text) {
        let st = raw.statement.trim();
        if st.chars().count() >= 6 && !st.ends_with('?') && !st.ends_with('？') {
            engine
                .upsert_fact_auto_supersede(tok, st, pack_name, None, Vec::new())
                .map_err(|e| format!("cannot upsert fact into {pack_path}: {e}"))?;
        }
    }

    if wal_path.is_none() {
        engine
            .compact_to_path(tok, pack_p)
            .map_err(|e| format!("cannot persist {pack_path}: {e}"))?;
    }

    if let Some(mr) = mem_repo {
        let opts = IngestOptions {
            today_iso: canonical_iso_date(rec_day),
            subject_override: None,
            salience_override: None,
            audience: None,
            force_core: false,
            pin: false,
        };
        ingest_raw_text_to_repo(Path::new(mr), &raw_text, &opts)
            .map_err(|e| format!("cannot ingest into memory repo {mr}: {e}"))?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_hook_ingest<T: Tokenizer>(
    tok: &T,
    pack_path: &str,
    explicit_text: Option<&str>,
    tomb_path: Option<&str>,
    wal_path: Option<&str>,
    mem_repo: Option<&str>,
    session_id_opt: Option<&str>,
    pack_name: &str,
    auto_compact: Option<usize>,
) {
    if let Err(e) = run_hook_ingest_inner(
        tok,
        pack_path,
        explicit_text,
        tomb_path,
        wal_path,
        mem_repo,
        session_id_opt,
        pack_name,
        auto_compact,
    ) {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

const USAGE_TEXT: &str = "usage:\n  \
     babelea --version | -V\n  \
     babelea --help | -h\n  \
     babelea init <out.bpack>\n  \
     babelea run <file> <query> [--budget N] [--show-pack]\n  \
     babelea export <input.bfacts|input.txt> <out.bpack> [--pack NAME]\n  \
     babelea inspect <file.bpack>\n  \
     babelea query-pack <file.bpack> <query> [--top-k N] [--budget N] [--facet NAME] [--tombstone FILE] [--dedup] [--multihop] [--reason] [--profile FILE] [--show-pack]\n  \
     babelea serve <file.bpack> [--tombstone FILE] [--wal FILE] [--auto-compact N] [--mem-repo DIR] [--mount [domain:]name=FILE] [--no-phonetic] [--phonetic-weight F] [--stigmergy-max-waves N]\n  \
     babelea eval-smoke <file.bpack> <cases.jsonl> [--mount [domain:]name=FILE] [--budget N] [--top-k N]\n  \
     babelea hook prefetch <file.bpack> [<query>] [--wal FILE] [--tombstone FILE] [--mem-repo DIR] [--mount [domain:]name=FILE] [--session S] [--budget N]\n  \
     babelea hook ingest <file.bpack> [<text>] [--wal FILE] [--tombstone FILE] [--mem-repo DIR] [--session S] [--pack NAME] [--auto-compact N]\n  \
     babelea pipe <file.bpack> [--budget N] [--top-k N] [--bsrc FILE] [--gate] [--dedup] [--multihop] [--reason] [--emit-slots] [--profile FILE]\n  \
     babelea sync <dir> <file.bpack> [--manifest FILE]\n  \
     babelea tune <file.bpack> --queries <bench.jsonl> [--budget N] [--rounds R] [-o|--out tuning.json]\n  \
     babelea bench [<file.bpack>...] [--synthetic N] [--queries FILE] [--iters N] [--budget N] [--top-k N] [--profile FILE]\n  \
     babelea mem-ingest <repo_dir> [<input_file_or_text>] [--today YYYY-MM-DD] [--subject S] [--core] [--pin]\n  \
     babelea mem-decay <repo_dir> [--today YYYY-MM-DD]\n  \
     babelea mem-index <repo_dir>";

fn usage() -> ! {
    eprintln!("{USAGE_TEXT}");
    std::process::exit(2);
}

fn require_flag_value(args: &[String], i: usize) -> &str {
    let Some(val) = args.get(i + 1) else {
        usage();
    };
    if val.starts_with('-') {
        usage();
    }
    val.as_str()
}

fn validate_positional_arg(arg: &str) -> Result<&str, String> {
    if arg.is_empty() || arg.starts_with('-') {
        Err(format!(
            "invalid positional argument '{arg}': expected a value, not a flag"
        ))
    } else {
        Ok(arg)
    }
}

fn require_positional(args: &[String], idx: usize) -> &str {
    let Some(val) = args.get(idx) else {
        usage();
    };
    match validate_positional_arg(val) {
        Ok(s) => s,
        Err(msg) => {
            eprintln!("error: {msg}");
            usage();
        }
    }
}

fn hook_mismatched_flags(
    sub: &str,
    used_mount: bool,
    used_budget: bool,
    used_pack: bool,
    used_auto_compact: bool,
) -> Vec<&'static str> {
    let mut mismatched = Vec::new();
    match sub {
        "prefetch" => {
            if used_pack {
                mismatched.push("--pack");
            }
            if used_auto_compact {
                mismatched.push("--auto-compact");
            }
        }
        "ingest" => {
            if used_mount {
                mismatched.push("--mount");
            }
            if used_budget {
                mismatched.push("--budget");
            }
        }
        _ => {}
    }
    mismatched
}

fn ignored_profile_flags(
    cmd: &str,
    top_k_explicit: bool,
    dedup: bool,
    multihop: bool,
    multi_shard: bool,
) -> Vec<&'static str> {
    let mut ignored = Vec::new();
    match cmd {
        "query-pack" => {
            if top_k_explicit {
                ignored.push("--top-k");
            }
            if dedup {
                ignored.push("--dedup");
            }
            if multihop {
                ignored.push("--multihop");
            }
        }
        "pipe" => {
            if dedup {
                ignored.push("--dedup");
            }
            if multihop {
                ignored.push("--multihop");
            }
        }
        "bench" if multi_shard => {
            ignored.push("--profile");
        }
        _ => {}
    }
    ignored
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() {
        usage();
    }
    if matches!(args[0].as_str(), "-V" | "--version") {
        println!("babelea {}", env!("CARGO_PKG_VERSION"));
        return;
    }
    if matches!(args[0].as_str(), "-h" | "--help" | "help")
        || args[1..].iter().any(|a| a == "-h" || a == "--help")
    {
        println!("{USAGE_TEXT}");
        return;
    }
    match args[0].as_str() {
        "init" => {
            if args.len() != 2 {
                usage();
            }
            let expanded = expand_tilde_path(require_positional(&args, 1));
            let out_path = Path::new(&expanded);
            let created = match O200kTokenizer::try_new() {
                Some(tok) => OverlayEngine::ensure_bpack_exists(out_path, &tok),
                None => OverlayEngine::ensure_bpack_exists(out_path, &NaiveTokenizer),
            }
            .unwrap_or_else(|e| {
                eprintln!("cannot initialize {expanded}: {e}");
                std::process::exit(1);
            });
            println!(
                "babelea init: {} ({})",
                expanded,
                if created { "created" } else { "already_exists" }
            );
        }
        "hook" => {
            if args.len() < 3 {
                usage();
            }
            let sub = require_positional(&args, 1);
            if !matches!(sub, "prefetch" | "ingest") {
                eprintln!("error: unknown hook subcommand '{sub}' (expected 'prefetch' or 'ingest')");
                usage();
            }
            let pack_path = expand_tilde_path(require_positional(&args, 2));
            let mut positional: Option<String> = None;
            let mut tomb: Option<String> = None;
            let mut wal: Option<String> = None;
            let mut mem_repo: Option<String> = None;
            let mut mounts: Vec<String> = Vec::new();
            let mut session: Option<String> = None;
            let mut pack_name = "agent".to_string();
            let mut budget = 256usize;
            let mut auto_compact: Option<usize> = None;
            let mut used_budget = false;
            let mut used_pack = false;
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--tombstone" => {
                        tomb = Some(expand_tilde_path(require_flag_value(&args, i)));
                        i += 2;
                    }
                    "--wal" => {
                        wal = Some(expand_tilde_path(require_flag_value(&args, i)));
                        i += 2;
                    }
                    "--mem-repo" => {
                        mem_repo = Some(expand_tilde_path(require_flag_value(&args, i)));
                        i += 2;
                    }
                    "--mount" => {
                        mounts.push(require_flag_value(&args, i).to_string());
                        i += 2;
                    }
                    "--session" => {
                        session = Some(require_flag_value(&args, i).to_string());
                        i += 2;
                    }
                    "--pack" => {
                        pack_name = require_flag_value(&args, i).to_string();
                        used_pack = true;
                        i += 2;
                    }
                    "--budget" => {
                        budget = require_flag_value(&args, i)
                            .parse()
                            .unwrap_or_else(|_| usage());
                        used_budget = true;
                        i += 2;
                    }
                    "--auto-compact" => {
                        auto_compact = Some(
                            require_flag_value(&args, i)
                                .parse()
                                .unwrap_or_else(|_| usage()),
                        );
                        i += 2;
                    }
                    s if !s.starts_with('-') && positional.is_none() => {
                        positional = Some(s.to_string());
                        i += 1;
                    }
                    _ => usage(),
                }
            }
            let mismatched = hook_mismatched_flags(
                sub,
                !mounts.is_empty(),
                used_budget,
                used_pack,
                auto_compact.is_some(),
            );
            if !mismatched.is_empty() {
                eprintln!(
                    "warning: 'hook {sub}' ignores unsupported flags: {}",
                    mismatched.join(", ")
                );
            }
            match sub {
                "prefetch" => match O200kTokenizer::try_new() {
                    Some(tok) => run_hook_prefetch(
                        &tok,
                        &pack_path,
                        positional.as_deref(),
                        tomb.as_deref(),
                        wal.as_deref(),
                        mem_repo.as_deref(),
                        &mounts,
                        session.as_deref(),
                        budget,
                    ),
                    None => run_hook_prefetch(
                        &NaiveTokenizer,
                        &pack_path,
                        positional.as_deref(),
                        tomb.as_deref(),
                        wal.as_deref(),
                        mem_repo.as_deref(),
                        &mounts,
                        session.as_deref(),
                        budget,
                    ),
                },
                "ingest" => match O200kTokenizer::try_new() {
                    Some(tok) => run_hook_ingest(
                        &tok,
                        &pack_path,
                        positional.as_deref(),
                        tomb.as_deref(),
                        wal.as_deref(),
                        mem_repo.as_deref(),
                        session.as_deref(),
                        &pack_name,
                        auto_compact,
                    ),
                    None => run_hook_ingest(
                        &NaiveTokenizer,
                        &pack_path,
                        positional.as_deref(),
                        tomb.as_deref(),
                        wal.as_deref(),
                        mem_repo.as_deref(),
                        session.as_deref(),
                        &pack_name,
                        auto_compact,
                    ),
                },
                _ => usage(),
            }
        }
        "inspect" => {
            if args.len() != 2 {
                usage();
            }
            inspect_pack(&expand_tilde_path(require_positional(&args, 1)));
        }
        "export" => {
            if args.len() < 3 {
                usage();
            }
            let input_path = expand_tilde_path(require_positional(&args, 1));
            let out_path = expand_tilde_path(require_positional(&args, 2));
            let mut default_pack = input_path.clone();
            let mut i = 3;
            while i < args.len() {
                if args[i] == "--pack" {
                    default_pack = require_flag_value(&args, i).to_string();
                    i += 2;
                } else {
                    usage();
                }
            }
            match O200kTokenizer::try_new() {
                Some(tok) => export_pack(&tok, &input_path, &out_path, &default_pack, ""),
                None => {
                    eprintln!("warning: o200k_base failed to load; falling back to NaiveTokenizer");
                    export_pack(
                        &NaiveTokenizer,
                        &input_path,
                        &out_path,
                        &default_pack,
                        " (fallback)",
                    );
                }
            }
        }
        "query-pack" => {
            if args.len() < 3 {
                usage();
            }
            let pack_path = expand_tilde_path(require_positional(&args, 1));
            let query = require_positional(&args, 2).to_string();
            let mut top_k = 32usize;
            let mut top_k_explicit = false;
            let mut budget = 500usize;
            let mut facet: Option<String> = None;
            let mut tomb: Option<String> = None;
            let mut dedup = false;
            let mut multihop = false;
            let mut reason = false;
            let mut profile: Option<String> = None;
            let mut show_pack = false;
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--top-k" => {
                        top_k = require_flag_value(&args, i)
                            .parse()
                            .unwrap_or_else(|_| usage());
                        top_k_explicit = true;
                        i += 2;
                    }
                    "--budget" => {
                        budget = require_flag_value(&args, i)
                            .parse()
                            .unwrap_or_else(|_| usage());
                        i += 2;
                    }
                    "--facet" => {
                        facet = Some(require_flag_value(&args, i).to_string());
                        i += 2;
                    }
                    "--tombstone" => {
                        tomb = Some(expand_tilde_path(require_flag_value(&args, i)));
                        i += 2;
                    }
                    "--dedup" => {
                        dedup = true;
                        i += 1;
                    }
                    "--multihop" => {
                        multihop = true;
                        i += 1;
                    }
                    "--reason" => {
                        reason = true;
                        i += 1;
                    }
                    "--profile" => {
                        profile = Some(expand_tilde_path(require_flag_value(&args, i)));
                        i += 2;
                    }
                    "--show-pack" => {
                        show_pack = true;
                        i += 1;
                    }
                    _ => usage(),
                }
            }
            if profile.is_some() {
                let ignored = ignored_profile_flags("query-pack", top_k_explicit, dedup, multihop, false);
                if !ignored.is_empty() {
                    eprintln!(
                        "warning: query-pack with --profile ignores: {}",
                        ignored.join(", ")
                    );
                }
            }
            match O200kTokenizer::try_new() {
                Some(tok) => query_pack(
                    &tok,
                    &pack_path,
                    &query,
                    top_k,
                    budget,
                    facet.as_deref(),
                    tomb.as_deref(),
                    dedup,
                    multihop,
                    reason,
                    profile.as_deref(),
                    show_pack,
                    "",
                ),
                None => {
                    eprintln!("warning: o200k_base failed to load; falling back to NaiveTokenizer");
                    query_pack(
                        &NaiveTokenizer,
                        &pack_path,
                        &query,
                        top_k,
                        budget,
                        facet.as_deref(),
                        tomb.as_deref(),
                        dedup,
                        multihop,
                        reason,
                        profile.as_deref(),
                        show_pack,
                        " (fallback)",
                    );
                }
            }
        }
        "eval-smoke" => {
            if args.len() < 3 {
                usage();
            }
            let pack_path = expand_tilde_path(require_positional(&args, 1));
            let cases_path = expand_tilde_path(require_positional(&args, 2));
            let mut peer_mounts: Vec<String> = Vec::new();
            let mut budget_tokens: usize = 256;
            let mut top_k: usize = 24;
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--mount" => {
                        peer_mounts.push(require_flag_value(&args, i).to_string());
                        i += 2;
                    }
                    "--budget" => {
                        budget_tokens = require_flag_value(&args, i)
                            .parse()
                            .unwrap_or_else(|_| usage());
                        i += 2;
                    }
                    "--top-k" => {
                        top_k = require_flag_value(&args, i)
                            .parse()
                            .unwrap_or_else(|_| usage());
                        i += 2;
                    }
                    _ => usage(),
                }
            }
            match O200kTokenizer::try_new() {
                Some(tok) => eval_smoke_pack(
                    &tok,
                    &pack_path,
                    &cases_path,
                    &peer_mounts,
                    budget_tokens,
                    top_k,
                ),
                None => eval_smoke_pack(
                    &NaiveTokenizer,
                    &pack_path,
                    &cases_path,
                    &peer_mounts,
                    budget_tokens,
                    top_k,
                ),
            }
        }
        "serve" => {
            if args.len() < 2 {
                usage();
            }
            let pack_path = expand_tilde_path(require_positional(&args, 1));
            let mut tomb: Option<String> = None;
            let mut wal: Option<String> = None;
            let mut auto_compact: Option<usize> = None;
            let mut mem_repo: Option<String> = None;
            let mut peer_mounts: Vec<String> = Vec::new();
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--tombstone" => {
                        tomb = Some(expand_tilde_path(require_flag_value(&args, i)));
                        i += 2;
                    }
                    "--wal" => {
                        wal = Some(expand_tilde_path(require_flag_value(&args, i)));
                        i += 2;
                    }
                    "--auto-compact" => {
                        auto_compact = Some(
                            require_flag_value(&args, i)
                                .parse()
                                .unwrap_or_else(|_| usage()),
                        );
                        i += 2;
                    }
                    "--mem-repo" => {
                        mem_repo = Some(expand_tilde_path(require_flag_value(&args, i)));
                        i += 2;
                    }
                    "--mount" => {
                        peer_mounts.push(require_flag_value(&args, i).to_string());
                        i += 2;
                    }
                    "--no-phonetic" => {
                        babelea::reasoning::set_runtime_phonetic_disabled(true);
                        i += 1;
                    }
                    "--phonetic-weight" => {
                        let w: f64 = require_flag_value(&args, i)
                            .parse()
                            .unwrap_or_else(|_| usage());
                        babelea::reasoning::set_runtime_phonetic_weight(w);
                        i += 2;
                    }
                    "--stigmergy-max-waves" => {
                        let n: usize = require_flag_value(&args, i)
                            .parse()
                            .unwrap_or_else(|_| usage());
                        babelea::reasoning::set_runtime_stigmergy_max_waves_cap(n);
                        i += 2;
                    }
                    _ => usage(),
                }
            }
            match O200kTokenizer::try_new() {
                Some(tok) => serve_pack(
                    &tok,
                    &pack_path,
                    tomb.as_deref(),
                    wal.as_deref(),
                    auto_compact,
                    mem_repo.as_deref(),
                    &peer_mounts,
                ),
                None => {
                    eprintln!("warning: o200k_base failed to load; falling back to NaiveTokenizer");
                    serve_pack(
                        &NaiveTokenizer,
                        &pack_path,
                        tomb.as_deref(),
                        wal.as_deref(),
                        auto_compact,
                        mem_repo.as_deref(),
                        &peer_mounts,
                    );
                }
            }
        }
        "pipe" => {
            if args.len() < 2 {
                usage();
            }
            let pack_path = expand_tilde_path(require_positional(&args, 1));
            let mut budget = 500usize;
            let mut top_k = 32usize;
            let mut bsrc: Option<String> = None;
            let mut gate = false;
            let mut dedup = false;
            let mut multihop = false;
            let mut reason = false;
            let mut emit_slots = false;
            let mut profile: Option<String> = None;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--budget" => {
                        budget = require_flag_value(&args, i)
                            .parse()
                            .unwrap_or_else(|_| usage());
                        i += 2;
                    }
                    "--top-k" => {
                        top_k = require_flag_value(&args, i)
                            .parse()
                            .unwrap_or_else(|_| usage());
                        i += 2;
                    }
                    "--bsrc" => {
                        bsrc = Some(expand_tilde_path(require_flag_value(&args, i)));
                        i += 2;
                    }
                    "--gate" => {
                        gate = true;
                        i += 1;
                    }
                    "--dedup" => {
                        dedup = true;
                        i += 1;
                    }
                    "--multihop" => {
                        multihop = true;
                        i += 1;
                    }
                    "--reason" => {
                        reason = true;
                        i += 1;
                    }
                    "--emit-slots" => {
                        emit_slots = true;
                        i += 1;
                    }
                    "--profile" => {
                        profile = Some(expand_tilde_path(require_flag_value(&args, i)));
                        i += 2;
                    }
                    _ => usage(),
                }
            }
            if profile.is_some() {
                let ignored = ignored_profile_flags("pipe", false, dedup, multihop, false);
                if !ignored.is_empty() {
                    eprintln!(
                        "warning: pipe with --profile ignores: {}",
                        ignored.join(", ")
                    );
                }
            }
            match O200kTokenizer::try_new() {
                Some(tok) => pipe_pack(
                    &tok,
                    &pack_path,
                    budget,
                    top_k,
                    bsrc.as_deref(),
                    gate,
                    dedup,
                    multihop,
                    reason,
                    emit_slots,
                    profile.as_deref(),
                ),
                None => pipe_pack(
                    &NaiveTokenizer,
                    &pack_path,
                    budget,
                    top_k,
                    bsrc.as_deref(),
                    gate,
                    dedup,
                    multihop,
                    reason,
                    emit_slots,
                    profile.as_deref(),
                ),
            }
        }
        "sync" => {
            if args.len() < 3 {
                usage();
            }
            let dir_path = expand_tilde_path(require_positional(&args, 1));
            let pack_path = expand_tilde_path(require_positional(&args, 2));
            let mut manifest = format!("{pack_path}.bsync");
            let mut i = 3;
            while i < args.len() {
                if args[i] == "--manifest" {
                    manifest = expand_tilde_path(require_flag_value(&args, i));
                    i += 2;
                } else {
                    usage();
                }
            }
            match O200kTokenizer::try_new() {
                Some(tok) => sync_dir(&tok, &dir_path, &pack_path, &manifest),
                None => sync_dir(&NaiveTokenizer, &dir_path, &pack_path, &manifest),
            }
        }
        "tune" => {
            if args.len() < 4 {
                usage();
            }
            let pack_path = expand_tilde_path(require_positional(&args, 1));
            let mut queries_path: Option<String> = None;
            let mut budget = 500usize;
            let mut rounds = 3usize;
            let mut out_path: Option<String> = None;
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--queries" | "--qa" => {
                        queries_path = Some(expand_tilde_path(require_flag_value(&args, i)));
                        i += 2;
                    }
                    "--budget" => {
                        budget = require_flag_value(&args, i)
                            .parse()
                            .unwrap_or_else(|_| usage());
                        i += 2;
                    }
                    "--rounds" => {
                        rounds = require_flag_value(&args, i)
                            .parse()
                            .unwrap_or_else(|_| usage());
                        i += 2;
                    }
                    "-o" | "--out" => {
                        out_path = Some(expand_tilde_path(require_flag_value(&args, i)));
                        i += 2;
                    }
                    _ => usage(),
                }
            }
            let Some(qp) = queries_path else {
                usage();
            };
            match O200kTokenizer::try_new() {
                Some(tok) => {
                    run_tune_cmd(&tok, &pack_path, &qp, budget, rounds, out_path.as_deref())
                }
                None => run_tune_cmd(
                    &NaiveTokenizer,
                    &pack_path,
                    &qp,
                    budget,
                    rounds,
                    out_path.as_deref(),
                ),
            }
        }
        "bench" => {
            let mut pack_paths: Vec<String> = Vec::new();
            let mut synthetic_facts: Option<usize> = None;
            let mut queries_path: Option<String> = None;
            let mut iters = 200usize;
            let mut budget = 500usize;
            let mut top_k = 32usize;
            let mut profile: Option<String> = None;
            let mut i = 1;
            while i < args.len() {
                match args[i].as_str() {
                    "--synthetic" => {
                        synthetic_facts = Some(
                            require_flag_value(&args, i)
                                .parse()
                                .unwrap_or_else(|_| usage()),
                        );
                        i += 2;
                    }
                    "--queries" => {
                        queries_path = Some(expand_tilde_path(require_flag_value(&args, i)));
                        i += 2;
                    }
                    "--iters" => {
                        iters = require_flag_value(&args, i)
                            .parse()
                            .unwrap_or_else(|_| usage());
                        i += 2;
                    }
                    "--budget" => {
                        budget = require_flag_value(&args, i)
                            .parse()
                            .unwrap_or_else(|_| usage());
                        i += 2;
                    }
                    "--top-k" => {
                        top_k = require_flag_value(&args, i)
                            .parse()
                            .unwrap_or_else(|_| usage());
                        i += 2;
                    }
                    "--profile" => {
                        profile = Some(expand_tilde_path(require_flag_value(&args, i)));
                        i += 2;
                    }
                    arg if !arg.starts_with('-') => {
                        pack_paths.push(expand_tilde_path(arg));
                        i += 1;
                    }
                    _ => usage(),
                }
            }
            match O200kTokenizer::try_new() {
                Some(tok) => run_bench_cmd(
                    &tok,
                    &pack_paths,
                    synthetic_facts,
                    queries_path.as_deref(),
                    iters,
                    budget,
                    top_k,
                    profile.as_deref(),
                ),
                None => run_bench_cmd(
                    &NaiveTokenizer,
                    &pack_paths,
                    synthetic_facts,
                    queries_path.as_deref(),
                    iters,
                    budget,
                    top_k,
                    profile.as_deref(),
                ),
            }
        }
        "mem-ingest" => {
            if args.len() < 2 {
                usage();
            }
            let repo_dir = expand_tilde_path(require_positional(&args, 1));
            let mut raw_arg: Option<String> = None;
            let mut opts = IngestOptions {
                today_iso: canonical_iso_date(today()),
                ..IngestOptions::default()
            };
            let mut i = 2;
            while i < args.len() {
                match args[i].as_str() {
                    "--today" => {
                        opts.today_iso = require_flag_value(&args, i).to_string();
                        i += 2;
                    }
                    "--subject" => {
                        opts.subject_override = Some(require_flag_value(&args, i).to_string());
                        i += 2;
                    }
                    "--core" => {
                        opts.force_core = true;
                        i += 1;
                    }
                    "--pin" => {
                        opts.pin = true;
                        i += 1;
                    }
                    arg if !arg.starts_with('-') && raw_arg.is_none() => {
                        raw_arg = Some(arg.to_string());
                        i += 1;
                    }
                    _ => usage(),
                }
            }
            let raw_text = match raw_arg {
                Some(a) => {
                    let expanded = expand_tilde_path(&a);
                    if Path::new(&expanded).is_file() {
                        std::fs::read_to_string(&expanded).unwrap_or_else(|e| {
                            eprintln!("cannot read {expanded}: {e}");
                            std::process::exit(1);
                        })
                    } else {
                        a
                    }
                }
                None => {
                    use std::io::Read;
                    let mut buf = String::new();
                    std::io::stdin().read_to_string(&mut buf).unwrap_or_default();
                    buf
                }
            };
            let rep = ingest_raw_text_to_repo(Path::new(&repo_dir), &raw_text, &opts)
                .unwrap_or_else(|e| {
                    eprintln!("mem-ingest error: {e}");
                    std::process::exit(1);
                });
            println!(
                "mem-ingest complete: created={} updated={} superseded={} total_active={}",
                rep.created_ids.len(),
                rep.updated_ids.len(),
                rep.superseded_ids.len(),
                rep.total_active
            );
        }
        "mem-decay" => {
            if args.len() < 2 {
                usage();
            }
            let repo_dir = expand_tilde_path(require_positional(&args, 1));
            let mut today_iso = canonical_iso_date(today());
            let mut i = 2;
            while i < args.len() {
                if args[i] == "--today" {
                    today_iso = require_flag_value(&args, i).to_string();
                    i += 2;
                } else {
                    usage();
                }
            }
            let repo_p = Path::new(&repo_dir);
            let (updated, archived) =
                apply_deterministic_decay(repo_p, &today_iso).unwrap_or_else(|e| {
                    eprintln!("mem-decay error: {e}");
                    std::process::exit(1);
                });
            let active = refresh_repository_index_after_decay(repo_p, updated, archived)
                .unwrap_or_else(|e| {
                    eprintln!("mem-decay error: {e}");
                    std::process::exit(1);
                });
            println!(
                "mem-decay complete: updated={updated} archived={archived} total_active={active}"
            );
        }
        "mem-index" => {
            if args.len() != 2 {
                usage();
            }
            let repo_dir = expand_tilde_path(require_positional(&args, 1));
            let count = build_repository_index(Path::new(&repo_dir)).unwrap_or_else(|e| {
                eprintln!("mem-index error: {e}");
                std::process::exit(1);
            });
            println!("mem-index complete: active_entries={count}");
        }
        "run" => {
            if args.len() < 3 {
                usage();
            }
            let path = expand_tilde_path(require_positional(&args, 1));
            let query = require_positional(&args, 2).to_string();
            let mut budget = 500usize;
            let mut show_pack = false;
            let mut i = 3;
            while i < args.len() {
                if args[i] == "--budget" {
                    budget = require_flag_value(&args, i)
                        .parse()
                        .unwrap_or_else(|_| usage());
                    i += 2;
                } else if args[i] == "--show-pack" {
                    show_pack = true;
                    i += 1;
                } else {
                    usage();
                }
            }
            match O200kTokenizer::try_new() {
                Some(tok) => run(&tok, &path, &query, budget, show_pack, ""),
                None => {
                    eprintln!("warning: o200k_base failed to load; falling back to NaiveTokenizer");
                    run(
                        &NaiveTokenizer,
                        &path,
                        &query,
                        budget,
                        show_pack,
                        " (fallback)",
                    );
                }
            }
        }
        _ => usage(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pipe_jsonl_record_includes_query_and_optional_slots() {
        let rec = format_pipe_jsonl_record(
            "q1",
            "Where is the umbrella?",
            "Blue umbrella in stand.",
            6,
            1,
            false,
            "grounded",
            0.75,
            42,
            Some(&["Blue umbrella in stand.".to_string()]),
            None,
        );
        let parsed = parse_json(&rec).unwrap();
        assert_eq!(parsed.get("id").and_then(|v| v.as_str()), Some("q1"));
        assert_eq!(
            parsed.get("query").and_then(|v| v.as_str()),
            Some("Where is the umbrella?")
        );
        assert_eq!(
            parsed.get("pack").and_then(|v| v.as_str()),
            Some("Blue umbrella in stand.")
        );
        assert!(parsed.get("slots").is_some());
    }

    #[test]
    fn pipe_jsonl_record_clears_synthesized_on_passthrough() {
        let r = PackReasoningResult {
            abstain: false,
            abstain_reason: None,
            cross_script_phonetic_hits: 0,
            multihop_chains: Vec::new(),
            symbolic_candidates: Vec::new(),
            coordinated_pair: None,
            best_synthesis: Some("leaked synthesis".to_string()),
        };
        let rec = format_pipe_jsonl_record(
            "q2",
            "unmatched",
            "",
            0,
            0,
            true,
            "insufficient",
            0.0,
            10,
            None,
            Some(&r),
        );
        let parsed = parse_json(&rec).unwrap();
        assert_eq!(parsed.get("passthrough").and_then(|v| v.as_bool()), Some(true));
        assert_eq!(parsed.get("abstain").and_then(|v| v.as_bool()), Some(false));
        assert_eq!(parsed.get("synthesized"), Some(&babelea::serve::JsonVal::Null));
    }

    #[test]
    fn validate_positional_arg_rejects_flags_and_empty() {
        assert_eq!(validate_positional_arg("pack.bpack").unwrap(), "pack.bpack");
        assert!(validate_positional_arg("").is_err());
        assert!(validate_positional_arg("-").is_err());
        assert!(validate_positional_arg("--budget").is_err());
    }

    #[test]
    fn hook_mismatched_flags_detects_cross_subcommand_flags() {
        assert_eq!(
            hook_mismatched_flags("prefetch", true, true, true, true),
            vec!["--pack", "--auto-compact"]
        );
        assert_eq!(
            hook_mismatched_flags("ingest", true, true, true, true),
            vec!["--mount", "--budget"]
        );
        assert!(hook_mismatched_flags("prefetch", true, true, false, false).is_empty());
        assert!(hook_mismatched_flags("ingest", false, false, true, true).is_empty());
    }

    #[test]
    fn ignored_profile_flags_reports_overridden_options() {
        assert_eq!(
            ignored_profile_flags("query-pack", true, true, true, false),
            vec!["--top-k", "--dedup", "--multihop"]
        );
        assert_eq!(
            ignored_profile_flags("pipe", true, true, true, false),
            vec!["--dedup", "--multihop"]
        );
        assert_eq!(
            ignored_profile_flags("bench", false, false, false, true),
            vec!["--profile"]
        );
        assert!(ignored_profile_flags("bench", false, false, false, false).is_empty());
    }


    fn temp_test_dir(tag: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "babelea_issue76_{tag}_{}_{}",
            std::process::id(),
            nanos
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn hook_ingest_persists_facts_and_turns_without_wal() {
        let tok = O200kTokenizer::new();
        let dir = temp_test_dir("hook_no_wal");
        let pack_p = dir.join("mem.bpack");
        let pack_str = pack_p.to_str().unwrap();

        run_hook_ingest_inner(
            &tok,
            pack_str,
            Some("Alice works at Acme Corp in Osaka."),
            None,
            None,
            None,
            Some("sess-1"),
            "agent",
            Some(100), // not reached; must still persist when --wal is omitted
        )
        .expect("hook ingest without --wal should succeed");

        let reopened =
            OverlayEngine::open_with_wal(&pack_p, None, None, &tok).unwrap();
        let (hits, _) = reopened.search(&tok, "Alice Acme Osaka", &[], None, 8);
        assert!(
            !hits.is_empty(),
            "fact ingested without --wal must be persisted in .bpack"
        );
        assert!(
            reopened.total_memory_turns() >= 1,
            "memory turn ingested without --wal must be persisted in .bmem"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn hook_ingest_surfaces_write_errors() {
        let tok = O200kTokenizer::new();
        let dir = temp_test_dir("hook_err");
        let pack_p = dir.join("mem.bpack");
        let pack_str = pack_p.to_str().unwrap();
        // Passing a directory path as --wal causes WAL append to fail with IsADirectory.
        let bad_wal = dir.join("wal_is_dir");
        std::fs::create_dir_all(&bad_wal).unwrap();

        let res = run_hook_ingest_inner(
            &tok,
            pack_str,
            Some("Bob manages the Kyoto datacenter."),
            None,
            Some(bad_wal.to_str().unwrap()),
            None,
            Some("sess-err"),
            "agent",
            None,
        );
        assert!(
            res.is_err(),
            "hook ingest must surface WAL write errors instead of ignoring them"
        );

        // Passing a regular file as --mem-repo must also return Err.
        let bad_repo = dir.join("not_a_dir");
        std::fs::write(&bad_repo, "file").unwrap();
        let res_repo = run_hook_ingest_inner(
            &tok,
            pack_str,
            Some("Bob manages the Kyoto datacenter."),
            None,
            None,
            Some(bad_repo.to_str().unwrap()),
            Some("sess-err2"),
            "agent",
            None,
        );
        assert!(
            res_repo.is_err(),
            "hook ingest must surface mem-repo errors instead of ignoring them"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sync_dir_preserves_aliases_and_title_on_incremental_update() {
        let tok = O200kTokenizer::new();
        let dir = temp_test_dir("sync_meta");
        let src_dir = dir.join("repo");
        std::fs::create_dir_all(src_dir.join("src")).unwrap();
        let file_p = src_dir.join("src/alpha.rs");
        std::fs::write(
            &file_p,
            "pub fn compute_total_price(x: usize) -> usize { x + 1 }
",
        )
        .unwrap();

        let pack_p = dir.join("repo.bpack");
        let manifest_p = dir.join("repo.bsync");

        sync_dir_inner(
            &tok,
            src_dir.to_str().unwrap(),
            pack_p.to_str().unwrap(),
            manifest_p.to_str().unwrap(),
        )
        .expect("initial sync should succeed");

        // Modify src/alpha.rs to trigger incremental refresh_file_raw_facts path.
        std::fs::write(
            &file_p,
            "pub fn compute_total_price(x: usize) -> usize { x + 1 }
             pub fn render_invoice_summary(y: usize) -> usize { compute_total_price(y) }
",
        )
        .unwrap();

        sync_dir_inner(
            &tok,
            src_dir.to_str().unwrap(),
            pack_p.to_str().unwrap(),
            manifest_p.to_str().unwrap(),
        )
        .expect("incremental sync should succeed");

        let bp = Bpack::open(&pack_p).unwrap();
        assert!(bp.num_facts() > 0);
        let mut saw_title = false;
        for d in 0..bp.num_facts() {
            if bp.fact_title(d).map(|t| t.replace('\\', "/")).as_deref() == Some("src/alpha.rs") {
                saw_title = true;
            }
        }
        assert!(
            saw_title,
            "incremental sync must preserve fact title for src/alpha.rs"
        );

        // Search using spaced alias tokens generated by atomize_rust ("render invoice summary")
        // which do not appear verbatim in the snake_case statement.
        let reopened =
            OverlayEngine::open_with_wal(&pack_p, None, None, &tok).unwrap();
        let (hits, _) = reopened.search(&tok, "render invoice summary", &[], None, 8);
        assert!(
            hits.iter()
                .any(|h| reopened.hit_text(&tok, h).contains("render_invoice_summary")),
            "incremental sync must preserve aliases so spaced alias queries match"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn sync_dir_fails_on_unreadable_file_without_updating_manifest() {
        let tok = O200kTokenizer::new();
        let dir = temp_test_dir("sync_err");
        let src_dir = dir.join("repo");
        std::fs::create_dir_all(&src_dir).unwrap();
        std::fs::write(src_dir.join("ok.txt"), "Osaka is in Kansai.
").unwrap();

        let pack_p = dir.join("repo.bpack");
        let manifest_p = dir.join("repo.bsync");

        sync_dir_inner(
            &tok,
            src_dir.to_str().unwrap(),
            pack_p.to_str().unwrap(),
            manifest_p.to_str().unwrap(),
        )
        .expect("initial sync should succeed");
        let manifest_before = std::fs::read_to_string(&manifest_p).unwrap();

        // Add an invalid UTF-8 .txt file so fs::read in diff_directory succeeds
        // but fs::read_to_string in sync_dir_inner fails.
        std::fs::write(src_dir.join("bad.txt"), [0xffu8, 0xfe, 0xfd]).unwrap();

        let res = sync_dir_inner(
            &tok,
            src_dir.to_str().unwrap(),
            pack_p.to_str().unwrap(),
            manifest_p.to_str().unwrap(),
        );
        assert!(
            res.is_err(),
            "sync must return an error when a file cannot be read as UTF-8"
        );
        let manifest_after = std::fs::read_to_string(&manifest_p).unwrap();
        assert_eq!(
            manifest_before, manifest_after,
            "manifest must not be updated when sync fails"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
