//! Comprehensive regression tests for OSS hardening fixes across storage,
//! overlay/WAL/compaction, MCP/JSON-RPC, Neveremem, CLI, tokenizer, code AST,
//! date normalization, derivation retraction, text normalization, and federated pools.

use babelea::atomize::SentenceAtomizer;
use babelea::bpack::{merge_bpacks, write_bpack, Bpack, BsrcStore, BuildOptions};
use babelea::code::{atomize_python, atomize_rust, atomize_typescript, extract_call_edges, CodeFactOptions};
use babelea::derive::retract_derived;
use babelea::fact::{fact_id_for, Fact, FactKind, SourceRef, TokenBlock, TokenId};
use babelea::federated::{FederatedMount, PackDomain};
use babelea::index::Index;
use babelea::ingest::{ingest, ingest_raw_facts, RawFact};
use babelea::memory::{MappedMemoryPack, MemoryIndex};
use babelea::neveremem::{
    apply_deterministic_decay, build_repository_index, ingest_raw_text_to_repo,
    inject_within_budget_with_tokenizer, load_memory_repo, IngestOptions,
};
use babelea::normalize::{normalize_text, parse_iso_day, resolve_relative_date_additive};
use babelea::overlay::OverlayEngine;
use babelea::pack::Pack;
use babelea::resolve::days_from_civil;
use babelea::serialize::serialize_transition_chains_within_budget;
use babelea::serve::{handle_rpc_line, parse_json, serve_stdio};
use babelea::store::Store;
use babelea::text_norm::{content_stems, DedupSignature};
use babelea::tokenizer::{O200kTokenizer, PluggableBpeTokenizer, Tokenizer};
use std::collections::HashSet;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDirGuard(PathBuf);

impl TempDirGuard {
    fn new(tag: &str) -> Self {
        let seq = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "babelea_hardening_{tag}_{}_{}",
            std::process::id(),
            seq
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn bsrc_store_invalid_utf8_returns_empty_safely() {
    let tmp = TempDirGuard::new("bsrc_utf8");
    let p = tmp.path().join("ok.bsrc");
    BsrcStore::write(&p, "hello world").unwrap();

    let store = BsrcStore::open(&p).unwrap();
    assert_eq!(store.as_str(), "hello world");
    assert_eq!(store.excerpt((0, 5)), Some("hello"));
    assert_eq!(store.excerpt((100, 110)), None);

    // Simulate external corruption of the mapped payload into invalid UTF-8.
    {
        use std::io::{Seek, SeekFrom, Write};
        let mut f = std::fs::OpenOptions::new().write(true).open(&p).unwrap();
        f.seek(SeekFrom::Start(24)).unwrap();
        f.write_all(&[0xFF, 0xFE, 0xFD, 0x80]).unwrap();
    }
    // On Linux, clean MAP_PRIVATE pages observe page-cache updates immediately,
    // so as_str() must detect invalid UTF-8 without UB and return "".
    #[cfg(target_os = "linux")]
    {
        assert_eq!(store.as_str(), "");
        assert_eq!(store.excerpt((0, 4)), None);
    }
    // On non-Linux Unix (e.g. macOS/XNU), an already-faulted MAP_PRIVATE page
    // may retain its private copy; either way, reading must remain safe (no UB).
    #[cfg(all(unix, not(target_os = "linux")))]
    {
        let s = store.as_str();
        assert!(s.is_empty() || s == "hello world", "unexpected text: {s:?}");
        if s.is_empty() {
            assert_eq!(store.excerpt((0, 4)), None);
        }
    }
    drop(store);
    // Reopening the corrupted file must fail cleanly on all platforms.
    assert!(BsrcStore::open(&p).is_err());

    // Also verify from_bytes rejects invalid UTF-8 deterministically on all platforms.
    let corrupted = std::fs::read(&p).unwrap();
    assert!(BsrcStore::from_bytes(corrupted).is_err());
}

#[test]
fn bmem_rejects_crafted_headers_and_oversized_counts() {
    let tok = O200kTokenizer::new();
    let mut bad_idx = Vec::new();
    bad_idx.extend_from_slice(b"BMEM");
    bad_idx.extend_from_slice(&1u32.to_le_bytes());
    bad_idx.extend_from_slice(&0u32.to_le_bytes()); // num_turns
    bad_idx.extend_from_slice(&0u32.to_le_bytes()); // str_pool_len
    bad_idx.extend_from_slice(&u32::MAX.to_le_bytes()); // n_exp huge
    assert!(MemoryIndex::from_bytes(&bad_idx, &tok).is_err());

    let mut bad_mapped = Vec::new();
    bad_mapped.extend_from_slice(b"BMEM");
    bad_mapped.extend_from_slice(&1u32.to_le_bytes());
    bad_mapped.extend_from_slice(&5u32.to_le_bytes()); // num_turns = 5
    bad_mapped.extend_from_slice(&0u32.to_le_bytes()); // str_pool_len = 0
    bad_mapped.extend_from_slice(&0u32.to_le_bytes()); // n_exp = 0
    bad_mapped.extend_from_slice(&0u32.to_le_bytes()); // num_postings = 0
    // Truncated turn metadata -> must return Err, never panic.
    assert!(MappedMemoryPack::from_bytes(bad_mapped).is_err());
}

#[test]
fn bpack_merge_isolates_facets_and_lsm_shadows_tombstones() {
    let tmp = TempDirGuard::new("merge_lsm");
    let tok = O200kTokenizer::new();
    let p1 = tmp.path().join("s1.bpack");
    let p2 = tmp.path().join("s2.bpack");
    let out = tmp.path().join("merged.bpack");

    // Shard 1: pack "alpha" has two facts.
    let mut s1 = Store::new();
    let mut i1 = Index::new();
    let ids1 = ingest(
        &mut s1,
        &mut i1,
        &SentenceAtomizer,
        &tok,
        "Alpha service runs on port 8081. Alpha fallback runs on port 8082.",
        "alpha",
        20_000,
    );
    write_bpack(&p1, &s1, &i1, &tok, &BuildOptions::default()).unwrap();

    // Shard 2: pack "beta" has one new fact + a superseded copy of shard 1's first fact (same pack "alpha" -> same FactId).
    let mut s2 = Store::new();
    let mut i2 = Index::new();
    ingest(
        &mut s2,
        &mut i2,
        &SentenceAtomizer,
        &tok,
        "Alpha service runs on port 8081.",
        "alpha",
        20_001,
    );
    ingest(
        &mut s2,
        &mut i2,
        &SentenceAtomizer,
        &tok,
        "Beta service runs on port 9090.",
        "beta",
        20_001,
    );
    // Mark shard 2's copy of ids1[0] as superseded so newer shard shadows shard 1.
    let beta_id = s2
        .active_facts()
        .find(|f| f.id != ids1[0])
        .map(|f| f.id)
        .unwrap();
    s2.apply_supersession(beta_id, ids1[0]);
    write_bpack(&p2, &s2, &i2, &tok, &BuildOptions::default()).unwrap();

    let bp1 = Bpack::open(&p1).unwrap();
    let bp2 = Bpack::open(&p2).unwrap();
    merge_bpacks(&[(&bp1, None), (&bp2, None)], &out, &BuildOptions::default()).unwrap();

    let merged = Bpack::open(&out).unwrap();
    // Both facets must have distinct bit positions (no collision on bit 0).
    let mask_a = merged.facet_mask_for_pack("alpha").expect("alpha facet");
    let mask_b = merged.facet_mask_for_pack("beta").expect("beta facet");
    assert_ne!(mask_a, mask_b, "shard facets must not collide onto the same bit");

    // Newer shard's superseded fact must NOT be resurrected by older shard 1.
    let qt = tok.encode_text("Alpha service port 8081");
    let (hits, _) = merged.search_block_max_wand(&qt, None, None, 16);
    assert!(
        hits.iter().all(|h| h.fact_id != ids1[0]),
        "superseded fact from newer shard must shadow older shard copy"
    );
}

#[test]
fn wal_torn_tail_truncates_and_subsequent_appends_survive_reopen() {
    let tmp = TempDirGuard::new("wal_torn");
    let tok = O200kTokenizer::new();
    let bp = tmp.path().join("mem.bpack");
    let tomb = tmp.path().join("mem.btomb");
    let wal = tmp.path().join("mem.bwal");

    {
        let mut eng = OverlayEngine::open_or_create_with_wal(&bp, Some(&tomb), Some(&wal), &tok).unwrap();
        eng.upsert_fact(&tok, "First durable fact alpha.", "notes", None, vec![], None)
            .unwrap();
    }
    // Simulate crash leaving 7 torn trailing bytes at EOF of WAL.
    {
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new().append(true).open(&wal).unwrap();
        f.write_all(&[0xDE, 0xAD, 0xBE, 0xEF, 0x01, 0x02, 0x03]).unwrap();
    }
    // Reopen (truncates torn tail) and append a second fact.
    {
        let mut eng = OverlayEngine::open_or_create_with_wal(&bp, Some(&tomb), Some(&wal), &tok).unwrap();
        assert_eq!(eng.stats().delta_facts, 1);
        eng.upsert_fact(&tok, "Second durable fact beta.", "notes", None, vec![], None)
            .unwrap();
    }
    // Reopen again: both facts must survive!
    {
        let eng = OverlayEngine::open_or_create_with_wal(&bp, Some(&tomb), Some(&wal), &tok).unwrap();
        assert_eq!(eng.stats().delta_facts, 2);
    }
}

#[test]
fn async_compaction_preserves_concurrent_refresh_and_wal_only_tombstones() {
    let tmp = TempDirGuard::new("async_compact");
    let tok = O200kTokenizer::new();
    let bp = tmp.path().join("code.bpack");
    let wal = tmp.path().join("code.bwal");

    // WAL-only engine (no .btomb sidecar file).
    let mut eng = OverlayEngine::open_or_create_with_wal(&bp, None, Some(&wal), &tok).unwrap();
    let base_ids = eng
        .upsert_fact(&tok, "Legacy module uses MD5 hashing.", "legacy.rs", Some("legacy.rs"), vec![], None)
        .unwrap();
    eng.upsert_fact(&tok, "Auth handler checks JWT.", "auth.rs", Some("auth.rs"), vec![], None)
        .unwrap();
    eng.compact_to_path(&tok, &bp).unwrap();

    // Add a delta fact, start async compaction, concurrently tombstone base_ids[0] AND refresh auth.rs
    // with the exact same statement (tombstone + re-upsert race).
    eng.upsert_fact(&tok, "Cache layer uses Valkey.", "cache.rs", Some("cache.rs"), vec![], None)
        .unwrap();
    eng.start_async_compaction(Arc::new(O200kTokenizer::new()), bp.clone())
        .unwrap();
    eng.tombstone_fact(base_ids[0]).unwrap();
    eng.refresh_file_facts(
        &tok,
        "auth.rs",
        "auth.rs",
        &["Auth handler checks JWT.".to_string()],
    )
    .unwrap();
    eng.wait_compaction().unwrap();

    // Verify in-memory AND after reopen from disk.
    let (legacy_hits, _) = eng.search(&tok, "Legacy module MD5", &[], None, 8);
    assert!(
        legacy_hits.iter().all(|h| h.fact_id != base_ids[0]),
        "WAL-only tombstone during async compaction must stay dead"
    );
    let (auth_hits, _) = eng.search(&tok, "Auth handler checks JWT", &[], None, 8);
    assert!(
        !auth_hits.is_empty(),
        "concurrent refresh_file_facts re-insert must not be tombstoned"
    );

    let reopened = OverlayEngine::open_or_create_with_wal(&bp, None, Some(&wal), &tok).unwrap();
    let (re_legacy, _) = reopened.search(&tok, "Legacy module MD5", &[], None, 8);
    assert!(
        re_legacy.iter().all(|h| h.fact_id != base_ids[0]),
        "WAL-only tombstone must persist across reopen"
    );
    let (re_auth, _) = reopened.search(&tok, "Auth handler checks JWT", &[], None, 8);
    assert!(!re_auth.is_empty());
}

#[test]
fn session_turn_respects_exact_budget_for_resident_plus_tail() {
    let tmp = TempDirGuard::new("session_budget");
    let tok = O200kTokenizer::new();
    let bp = tmp.path().join("sess.bpack");
    let mut eng = OverlayEngine::open_or_create_with_wal(&bp, None, None, &tok).unwrap();
    for i in 0..12 {
        eng.upsert_fact(
            &tok,
            &format!("Service worker {i} processes payment batch queue with timeout {} ms.", 100 + i),
            "ops",
            None,
            vec![],
            None,
        )
        .unwrap();
    }
    let budget = 24;
    let res = eng.session_turn(&tok, "s1", "Service worker payment batch queue", budget, 0.5, 16);
    assert!(
        res.resident_prefix_tokens.len() + res.fleeting_tail_tokens.len() <= budget,
        "resident ({}) + tail ({}) exceeded budget ({budget})",
        res.resident_prefix_tokens.len(),
        res.fleeting_tail_tokens.len()
    );
}

#[test]
fn json_parser_and_mcp_hardening_checks() {
    // 1. Deep nesting rejected cleanly.
    let deep = format!("{}{}", "[".repeat(200), "]".repeat(200));
    assert!(parse_json(&deep).is_err());

    // 2. Unpaired / malformed UTF-16 surrogates rejected without panic; valid pair decodes.
    assert!(parse_json(r#""\uD83D""#).is_err());
    assert!(parse_json(r#""\uD83D\u0041""#).is_err());
    assert!(parse_json(r#""\uDC00""#).is_err());
    assert_eq!(
        parse_json(r#""\uD83D\uDE00""#).unwrap().as_str(),
        Some("😀")
    );

    // 3. Unescaped control chars, trailing garbage, and non-finite numbers rejected.
    assert!(parse_json("\"hello\nworld\"").is_err());
    assert!(parse_json("{\"a\":1} trailing").is_err());
    assert!(parse_json("1e500").is_err());

    // 4. MCP protocol, schema array items, string fact_id, and unbound confinement.
    let tmp = TempDirGuard::new("mcp_hardening");
    let tok = O200kTokenizer::new();
    let bp = tmp.path().join("mcp.bpack");
    let mut eng = OverlayEngine::open_or_create_with_wal(&bp, None, None, &tok).unwrap();

    // Non-object JSON -> -32600.
    let arr_resp = parse_json(&handle_rpc_line(&mut eng, &tok, "[1,2,3]").unwrap()).unwrap();
    assert_eq!(
        arr_resp.get("error").and_then(|e| e.get("code")).and_then(|c| c.as_f64()),
        Some(-32600.0)
    );

    // Unknown babelea/* direct RPC -> -32601.
    let unk_resp = parse_json(
        &handle_rpc_line(&mut eng, &tok, r#"{"jsonrpc":"2.0","id":1,"method":"babelea/nope"}"#)
            .unwrap(),
    )
    .unwrap();
    assert_eq!(
        unk_resp.get("error").and_then(|e| e.get("code")).and_then(|c| c.as_f64()),
        Some(-32601.0)
    );

    // tools/list: every array property must have items.type == "string".
    let list_resp = parse_json(
        &handle_rpc_line(&mut eng, &tok, r#"{"jsonrpc":"2.0","id":2,"method":"tools/list"}"#)
            .unwrap(),
    )
    .unwrap();
    let tools = list_resp
        .get("result")
        .and_then(|r| r.get("tools"))
        .and_then(|t| t.as_arr())
        .unwrap();
    let mut saw_array_prop = false;
    for tool in tools {
        if let Some(props) = tool
            .get("inputSchema")
            .and_then(|s| s.get("properties"))
            .and_then(|p| p.as_obj())
        {
            for schema in props.values() {
                if schema.get("type").and_then(|t| t.as_str()) == Some("array") {
                    saw_array_prop = true;
                    assert_eq!(
                        schema
                            .get("items")
                            .and_then(|i| i.get("type"))
                            .and_then(|t| t.as_str()),
                        Some("string")
                    );
                }
            }
        }
    }
    assert!(saw_array_prop);

    // Unbound --mem-repo refuses arbitrary repo_dir.
    let outside_json = tmp
        .path()
        .join("outside")
        .to_string_lossy()
        .replace('\\', "\\\\");
    let req = format!(
        "{{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{{\"name\":\"babelea_neveremem_ingest\",\"arguments\":{{\"repo_dir\":\"{}\",\"text\":\"hello\"}}}}}}\n",
        outside_json
    );
    let mut out = Vec::new();
    serve_stdio(&mut eng, &tok, Cursor::new(req.as_bytes()), &mut out).unwrap();
    let resp = parse_json(std::str::from_utf8(&out).unwrap().trim()).unwrap();
    assert_eq!(
        resp.get("result").and_then(|r| r.get("isError")).and_then(|v| v.as_bool()),
        Some(true)
    );

    // Upsert returns decimal string fact_ids (V8 safe).
    let up = parse_json(
        &handle_rpc_line(
            &mut eng,
            &tok,
            r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"babelea_upsert","arguments":{"text":"Billing API runs on port 8443."}}}"#,
        )
        .unwrap(),
    )
    .unwrap();
    let fids = up
        .get("result")
        .and_then(|r| r.get("structuredContent"))
        .and_then(|sc| sc.get("fact_ids"))
        .and_then(|v| v.as_arr())
        .unwrap();
    assert!(fids[0].as_str().is_some(), "fact_id must be emitted as JSON string");
}

#[test]
fn neveremem_control_chars_zero_budget_english_periods_and_archive_collision() {
    let tmp = TempDirGuard::new("neveremem_hardening");
    let repo = tmp.path().join("repo");
    let tok = O200kTokenizer::new();

    // Control characters and newlines in subject override must not corrupt index.json or lock out rebuilds.
    let opts = IngestOptions {
        today_iso: "2026-10-01".to_string(),
        subject_override: Some("world\t\"bad\"\nline".to_string()),
        ..IngestOptions::default()
    };
    ingest_raw_text_to_repo(
        &repo,
        "Database runs PostgreSQL v16.2. Backup runs at 03:00 UTC.",
        &opts,
    )
    .unwrap();
    // Re-running build_repository_index must succeed (no self-lockout) and produce valid JSON.
    let n = build_repository_index(&repo).unwrap();
    assert!(n >= 1);
    let idx_json = std::fs::read_to_string(repo.join("index.json")).unwrap();
    assert!(parse_json(&idx_json).is_ok(), "index.json must remain valid JSON: {idx_json}");

    // budget == 0 returns empty pack.
    let entries = load_memory_repo(&repo).unwrap();
    let empty_inj = inject_within_budget_with_tokenizer(&tok, &entries, "PostgreSQL", 0, None, None);
    assert_eq!(empty_inj.used_tokens, 0);
    assert!(empty_inj.items.is_empty());

    // English period splitting separates sentences while preserving version `v16.2`.
    let inj = inject_within_budget_with_tokenizer(&tok, &entries, "PostgreSQL v16.2", 100, None, None);
    assert!(
        inj.items.iter().any(|s| s.contains("v16.2")),
        "version number must not be split: {:?}",
        inj.items
    );

    // Archive filename collision must preserve existing archived file.
    let arch_dir = repo.join("archive");
    std::fs::create_dir_all(&arch_dir).unwrap();
    let entry_path = repo.join("entries").join("ep-collision.md");
    std::fs::write(
        &entry_path,
        "---\nid: ep-collision\ntype: episode\nsubject: world\nupdated: 2026-01-01\nsalience: 1\nstatus: active\ndepth: surface\n---\nOld episode.\n",
    )
    .unwrap();
    std::fs::write(arch_dir.join("ep-collision.md"), "EXISTING ARCHIVE").unwrap();

    let (_upd, archived) = apply_deterministic_decay(&repo, "2026-06-01").unwrap();
    assert_eq!(archived, 1);
    assert_eq!(
        std::fs::read_to_string(arch_dir.join("ep-collision.md")).unwrap(),
        "EXISTING ARCHIVE"
    );
    assert!(arch_dir.join("ep-collision-2.md").is_file());
}

#[test]
fn tokenizer_lossy_decode_preserves_kanji_and_emoji_around_truncated_utf8() {
    let tok = O200kTokenizer::new();
    let mut seq = tok.encode_text("東京🚀");
    // Grab a single-byte non-ASCII token from an emoji split by taking only the first token of "😀".
    let emoji_toks = tok.encode_text("😀");
    if emoji_toks.len() >= 2 {
        seq.push(emoji_toks[0]); // dangling invalid UTF-8 lead byte
    }
    seq.extend(tok.encode_text("テスト"));
    let decoded = tok.decode(&seq);
    assert!(decoded.contains("東京"), "decoded lost 東京: {decoded:?}");
    assert!(decoded.contains("🚀"), "decoded lost 🚀: {decoded:?}");
    assert!(decoded.contains("テスト"), "decoded lost テスト: {decoded:?}");

    let cl = PluggableBpeTokenizer::cl100k_base().unwrap();
    let mut seq2 = cl.encode_text("日本語🎉");
    let e2 = cl.encode_text("😀");
    if e2.len() >= 2 {
        seq2.push(e2[0]);
    }
    seq2.extend(cl.encode_text("完了"));
    let d2 = cl.decode(&seq2);
    assert!(d2.contains("日本語"), "cl100k decoded lost 日本語: {d2:?}");
    assert!(d2.contains("完了"), "cl100k decoded lost 完了: {d2:?}");

    // Reject malformed Base64 in from_tiktoken_str.
    assert!(PluggableBpeTokenizer::from_tiktoken_str("bad", "A=B= 0\n", "<|sep|>", r"\S+").is_err());
}

#[test]
fn code_atomizers_and_call_edges_handle_docstrings_unsafe_impl_and_single_line_fns() {
    let py = r#"
def real_caller():
    """
    def fake_in_docstring():
        fake_call()
    """
    return real_callee()

def real_callee(): return 1
"#;
    let py_facts = atomize_python(&[("app.py".to_string(), py.to_string())]);
    assert!(py_facts.iter().all(|f| !f.statement.contains("fake_in_docstring")));
    let py_edges = extract_call_edges("app.py", py, &HashSet::new());
    assert!(py_edges.iter().any(|e| e.caller == "real_caller" && e.callee == "real_callee"));
    assert!(py_edges.iter().all(|e| e.caller != "fake_in_docstring"));

    let ts = "/*\nfunction commentedOut() {}\n*/\nexport function liveFn() { helperFn(); }\nfunction helperFn() {}\n";
    let ts_facts = atomize_typescript(&[("app.ts".to_string(), ts.to_string())]);
    assert!(ts_facts.iter().all(|f| !f.statement.contains("commentedOut")));
    let ts_edges = extract_call_edges("app.ts", ts, &HashSet::new());
    assert!(ts_edges.iter().any(|e| e.caller == "liveFn" && e.callee == "helperFn"));

    let rs = "pub struct Handle;\nunsafe impl Send for Handle {}\npub fn alpha() { beta(); }\npub fn beta() {}\n";
    let rs_facts = atomize_rust(&[("lib.rs".to_string(), rs.to_string())], CodeFactOptions::default());
    assert!(
        rs_facts
            .raws
            .iter()
            .any(|f| f.statement.contains("Handle") && f.statement.contains("Send")),
        "unsafe impl should be parsed: {:?}",
        rs_facts.raws.iter().map(|r| &r.statement).collect::<Vec<_>>()
    );
    let rs_edges = extract_call_edges("lib.rs", rs, &HashSet::new());
    assert!(rs_edges.iter().any(|e| e.caller == "alpha" && e.callee == "beta"));
}

#[test]
fn dates_and_text_norm_and_memory_hardening() {
    assert!(parse_iso_day("2026-02-31").is_none());
    assert!(parse_iso_day("2026-01-01abc").is_none());
    let base = days_from_civil(2026, 3, 31);
    assert_eq!(parse_iso_day("2026-03-31"), Some(base));

    // ISO-8601 timestamp and word-internal "today" are preserved.
    let norm = normalize_text("Event at 2026-12-09T10:30:00Z via usatoday.com", base);
    assert!(norm.contains("2026-12-09T10:30:00Z"), "timestamp mangled: {norm}");
    assert!(norm.contains("usatoday.com"), "domain mangled: {norm}");

    // Additive relative date: calendar-exact last month (Mar 31 -> Feb 28), non-date `[TAG]` allowed,
    // and multiple `"in "` occurrences handled.
    let lm = resolve_relative_date_additive("[OPS] reviewed last month", base);
    assert!(lm.ends_with("[2026-02-28]"), "got: {lm}");
    let multi_in = resolve_relative_date_additive("We live in Tokyo and deploy in 3 days", base);
    assert!(multi_in.ends_with("[2026-04-03]"), "got: {multi_in}");

    // Text normalization: Unicode Latin + '々' + comma-separated digit lists + symmetric digits.
    let stems = content_stems("résumé München 人々");
    assert!(stems.contains(&"résumé".to_string()), "{stems:?}");
    assert!(stems.contains(&"münchen".to_string()), "{stems:?}");
    assert!(stems.contains(&"人々".to_string()), "{stems:?}");

    let sig_list = DedupSignature::from_text("ports 1,2,3");
    let sig_num = DedupSignature::from_text("ports 123");
    assert_ne!(sig_list.digits, sig_num.digits);
    let sig_with_num = DedupSignature::from_text("Cache TTL is 300 seconds.");
    let sig_no_num = DedupSignature::from_text("Cache TTL is seconds.");
    assert!(!sig_no_num.is_near_duplicate_of(&[sig_with_num], 0.5));

    // MemoryIndex Unicode speaker + (session_id, turn_id) dedup.
    let tok = O200kTokenizer::new();
    let mut mem = MemoryIndex::new();
    let idx1 = mem.add_turn(&tok, "s1", "t1", 20_000, "太郎：大阪オフィスへ移動しました。");
    let idx2 = mem.add_turn(&tok, "s1", "t1", 20_000, "太郎：大阪オフィスへ移動しました。");
    assert_eq!(idx1, idx2);
    assert_eq!(mem.len(), 1);
}

#[test]
fn derive_retracts_cyclic_provenance_without_base_support() {
    let tok = O200kTokenizer::new();
    let mut store = Store::new();
    let mut index = Index::new();

    let make_fact = |text: &str, derived_from: Vec<Vec<u64>>| {
        let block = tok.encode_fact(text);
        let id = fact_id_for(&block);
        Fact {
            id,
            surface_tokens: block.tokens.clone(),
            folded_tokens: Vec::new(),
            word_hashes: Vec::new(),
            block,
            entities: Vec::new(),
            kind: FactKind::Assertion,
            valid_from: None,
            valid_to: None,
            validity_explicit: false,
            recorded_at: 0,
            supersedes: None,
            superseded_by: None,
            subject: None,
            predicate: None,
            predicate_token_seqs: Vec::new(),
            predicate_ids: Vec::new(),
            source: SourceRef {
                pack: "p".to_string(),
                span: (0, 0),
                title: None,
            },
            relation: None,
            derived_from,
            derivation_depth: 1,
        }
    };

    let base = make_fact("Base premise P.", vec![]);
    let a_id = fact_id_for(&tok.encode_fact("Derived A."));
    let b_id = fact_id_for(&tok.encode_fact("Derived B."));
    let fa = make_fact("Derived A.", vec![vec![base.id], vec![b_id]]);
    let fb = make_fact("Derived B.", vec![vec![a_id]]);

    index.add(&base);
    store.insert(base.clone());
    index.add(&fa);
    store.insert(fa);
    index.add(&fb);
    store.insert(fb);

    // Remove the base premise: A <-> B cycle has no well-founded support and BOTH must retract.
    store.remove(base.id);
    index.remove(&base);
    let mut dead = HashSet::new();
    dead.insert(base.id);
    let retracted = retract_derived(&mut store, &mut index, &dead);
    assert_eq!(retracted, 2);
    assert!(store.get(a_id).is_none());
    assert!(store.get(b_id).is_none());
}

#[test]
fn transition_chains_within_budget_never_exceeds_budget() {
    let tok = O200kTokenizer::new();
    let mut store = Store::new();
    let mut index = Index::new();
    let raws = vec![
        RawFact {
            statement: "Cache TTL is 60 seconds.".to_string(),
            source_span: (0, 0),
            aliases: vec![],
            title: None,
        },
        RawFact {
            statement: "Cache TTL is 600 seconds.".to_string(),
            source_span: (0, 0),
            aliases: vec![],
            title: None,
        },
    ];
    let ids = ingest_raw_facts(&mut store, &mut index, &tok, &raws, "ops", 20_000);
    store.apply_supersession(ids[1], ids[0]);
    let pack = Pack {
        facts: vec![ids[1]],
        total_tokens: 10,
    };
    let budget = 10;
    let out = serialize_transition_chains_within_budget(&store, &pack, tok.delimiter(), &tok, budget);
    assert!(out.len() <= budget, "exceeded budget: {} > {budget}", out.len());
}

#[test]
fn federated_worker_panic_does_not_poison_pool() {
    struct PanicOnceTokenizer {
        inner: O200kTokenizer,
        should_panic: std::sync::atomic::AtomicBool,
    }
    impl Tokenizer for PanicOnceTokenizer {
        fn id(&self) -> &str {
            self.inner.id()
        }
        fn encode_fact(&self, text: &str) -> TokenBlock {
            self.inner.encode_fact(text)
        }
        fn encode_text(&self, text: &str) -> Vec<TokenId> {
            if self.should_panic.load(Ordering::Acquire) {
                panic!("simulated tokenizer panic in worker");
            }
            self.inner.encode_text(text)
        }
        fn decode(&self, tokens: &[TokenId]) -> String {
            self.inner.decode(tokens)
        }
        fn delimiter(&self) -> TokenId {
            self.inner.delimiter()
        }
    }

    let tmp = TempDirGuard::new("fed_panic");
    let tok = O200kTokenizer::new();
    let mut fed = FederatedMount::new();
    for idx in 0..2 {
        let p = tmp.path().join(format!("s{idx}.bpack"));
        let mut eng = OverlayEngine::open_or_create_with_wal(&p, None, None, &tok).unwrap();
        eng.upsert_fact(
            &tok,
            &format!("Shard {idx} hosts payment router service."),
            "ops",
            None,
            vec![],
            None,
        )
        .unwrap();
        eng.compact_to_path(&tok, &p).unwrap();
        fed.mount(format!("s{idx}"), PackDomain::General, eng);
    }

    let panic_tok = PanicOnceTokenizer {
        inner: O200kTokenizer::new(),
        should_panic: std::sync::atomic::AtomicBool::new(true),
    };
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        fed.search(&panic_tok, "payment router", &[], 8)
    }));
    assert!(res.is_err());

    // Subsequent search must succeed cleanly (pool Mutex was NOT poisoned).
    panic_tok.should_panic.store(false, Ordering::Release);
    let hits = fed.search(&panic_tok, "payment router", &[], 8);
    assert!(!hits.is_empty());
}

#[test]
fn cli_help_version_and_claude_code_hook_json() {
    let bin = env!("CARGO_BIN_EXE_babelea");
    let tmp = TempDirGuard::new("cli_hardening");

    let ver = Command::new(bin).arg("--version").output().unwrap();
    assert!(ver.status.success());
    assert!(String::from_utf8_lossy(&ver.stdout).contains("babelea "));

    // `babelea init --help` must exit 0 and MUST NOT create a `./--help` file.
    let help = Command::new(bin)
        .args(["init", "--help"])
        .current_dir(tmp.path())
        .output()
        .unwrap();
    assert!(help.status.success());
    assert!(!tmp.path().join("--help").exists());

    // Claude Code Stop hook JSON with transcript_path.
    let transcript = tmp.path().join("transcript.jsonl");
    std::fs::write(
        &transcript,
        "{\"message\":{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"Production Redis runs in Osaka.\"}]}}\n",
    )
    .unwrap();
    let bp = tmp.path().join("hook.bpack");
    let wal = tmp.path().join("hook.bwal");
    let transcript_json = transcript.to_string_lossy().replace('\\', "\\\\");
    let hook_json = format!(
        "{{\"session_id\":\"cc-1\",\"transcript_path\":\"{}\"}}",
        transcript_json
    );
    let mut child = Command::new(bin)
        .args([
            "hook",
            "ingest",
            bp.to_str().unwrap(),
            "--wal",
            wal.to_str().unwrap(),
        ])
        .stdin(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    {
        use std::io::Write;
        child.stdin.as_mut().unwrap().write_all(hook_json.as_bytes()).unwrap();
    }
    assert!(child.wait().unwrap().success());

    let pref = Command::new(bin)
        .args([
            "hook",
            "prefetch",
            bp.to_str().unwrap(),
            "Where does Production Redis run?",
            "--wal",
            wal.to_str().unwrap(),
            "--budget",
            "64",
        ])
        .output()
        .unwrap();
    assert!(pref.status.success());
    let stdout = String::from_utf8_lossy(&pref.stdout);
    assert!(stdout.contains("Osaka"), "expected Osaka in hook prefetch: {stdout:?}");
}

#[test]
fn issue5_neveremem_decay_preserves_body_with_crlf_frontmatter_and_lf_hr() {
    let cases = [
        (
            "mixed_crlf_fm_lf_hr",
            "---\r\nid: garden-01\r\ntype: fact\r\nupdated: 2026-01-01\r\n---\r\n# Garden plan\n\n- Plant basil\n\n---\n\nWater weekly.\n",
        ),
        (
            "all_lf",
            "---\nid: garden-01\ntype: fact\nupdated: 2026-01-01\n---\n# Garden plan\n\n- Plant basil\n\n---\n\nWater weekly.\n",
        ),
        (
            "all_crlf",
            "---\r\nid: garden-01\r\ntype: fact\r\nupdated: 2026-01-01\r\n---\r\n# Garden plan\r\n\r\n- Plant basil\r\n\r\n---\r\n\r\nWater weekly.\r\n",
        ),
    ];
    for (label, raw) in cases {
        let tmp = TempDirGuard::new(&format!("issue5_{label}"));
        let entries = tmp.path().join("entries");
        std::fs::create_dir_all(&entries).unwrap();
        let note = entries.join("garden.md");
        std::fs::write(&note, raw.as_bytes()).unwrap();

        let (updated, archived) = apply_deterministic_decay(tmp.path(), "2026-02-01")
            .expect("apply_deterministic_decay should succeed");
        assert_eq!(updated, 1, "{label}: expected 1 updated entry");
        assert_eq!(archived, 0, "{label}: expected 0 archived entries");

        let saved = std::fs::read_to_string(&note).unwrap();
        let h = saved
            .find("# Garden plan")
            .unwrap_or_else(|| panic!("{label}: missing heading in {saved:?}"));
        let b = saved
            .find("- Plant basil")
            .unwrap_or_else(|| panic!("{label}: missing basil item in {saved:?}"));
        let hr = saved[b..]
            .find("---")
            .map(|p| b + p)
            .unwrap_or_else(|| panic!("{label}: missing horizontal rule in {saved:?}"));
        let w = saved
            .find("Water weekly.")
            .unwrap_or_else(|| panic!("{label}: missing final sentence in {saved:?}"));
        assert!(
            h < b && b < hr && hr < w,
            "{label}: body order corrupted: {saved:?}"
        );
    }
}

#[test]
fn json_parser_rejects_signed_unicode_hex_escape() {
    assert!(babelea::serve::parse_json(r#""\u+001""#).is_err());
    assert!(babelea::serve::parse_json(r#""\u-001""#).is_err());
    assert_eq!(
        babelea::serve::parse_json(r#""\u0041""#)
            .unwrap()
            .as_str(),
        Some("A")
    );
}

#[test]
fn mcp_rejects_float_or_malformed_fact_ids() {
    let tok = O200kTokenizer::new();
    let mut store = Store::new();
    let mut index = Index::new();
    let raw = [RawFact {
        statement: "Staging runs in Tokyo.".into(),
        source_span: (0, 22),
        title: None,
        aliases: vec![],
    }];
    ingest_raw_facts(&mut store, &mut index, &tok, &raw, "ops", 20_000);
    let bytes = babelea::bpack::compile_to_bytes(&store, &index, &tok, &BuildOptions::default());
    let mut eng = OverlayEngine::from_bpack(Bpack::from_bytes(bytes).unwrap());

    // Float literal on babelea_tombstone must fail instead of truncating.
    let resp = babelea::serve::handle_rpc_line(
        &mut eng,
        &tok,
        r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"babelea_tombstone","arguments":{"fact_id":1.5}}}"#,
    )
    .unwrap();
    assert!(resp.contains("\"isError\":true") || resp.contains("\"error\""), "resp={resp}");

    // Malformed optional supersede_fact_id must fail instead of being silently ignored.
    let resp = babelea::serve::handle_rpc_line(
        &mut eng,
        &tok,
        r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"babelea_upsert","arguments":{"text":"Staging runs in Osaka.","supersede_fact_id":"not-a-number"}}}"#,
    )
    .unwrap();
    assert!(resp.contains("\"isError\":true") || resp.contains("\"error\""), "resp={resp}");

    // Float optional pin_fact_id must fail instead of being silently ignored.
    let resp = babelea::serve::handle_rpc_line(
        &mut eng,
        &tok,
        r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"babelea_session_turn","arguments":{"session_id":"s1","query":"Staging","pin_fact_id":1e20}}}"#,
    )
    .unwrap();
    assert!(resp.contains("\"isError\":true") || resp.contains("\"error\""), "resp={resp}");
}

#[test]
fn issue_43_runtime_kill_switches_disable_phonetic_and_cap_stigmergy_waves() {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let tok = O200kTokenizer::new();
    let mut store = Store::new();
    let mut index = Index::new();
    ingest(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        &tok,
        "カメラのストラップを新しいものに交換しました。",
        "docs",
        20_100,
    );
    let bp = std::env::temp_dir().join(format!("babelea_issue43_ks_{}.bpack", std::process::id()));
    write_bpack(&bp, &store, &index, &tok, &BuildOptions::default()).unwrap();

    let bin = env!("CARGO_BIN_EXE_babelea");
    let query_req = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{\"name\":\"babelea_query\",\"arguments\":{\"query\":\"Stripe\",\"top_k\":5}}}\n";

    // 1) Default (phonetic enabled): "Stripe" hits "ストラップ" via cross-script phonetic bridge.
    let mut child_on = Command::new(bin)
        .args(["serve", bp.to_str().unwrap()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child_on.stdin.as_mut().unwrap().write_all(query_req.as_bytes()).unwrap();
    let out_on = child_on.wait_with_output().unwrap();
    assert!(out_on.status.success());
    let s_on = String::from_utf8(out_on.stdout).unwrap();
    assert!(s_on.contains("ストラップ"), "default serve should match phonetically: {s_on}");

    // 2) CLI flag `--no-phonetic` disables cross-script phonetic matching.
    let mut child_off = Command::new(bin)
        .args(["serve", bp.to_str().unwrap(), "--no-phonetic"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child_off.stdin.as_mut().unwrap().write_all(query_req.as_bytes()).unwrap();
    let out_off = child_off.wait_with_output().unwrap();
    assert!(out_off.status.success());
    let s_off = String::from_utf8(out_off.stdout).unwrap();
    assert!(!s_off.contains("ストラップ"), "--no-phonetic must suppress phonetic hit: {s_off}");

    // 3) Env var `BABELEA_DISABLE_PHONETIC=1` also disables phonetic matching.
    let mut child_env = Command::new(bin)
        .args(["serve", bp.to_str().unwrap()])
        .env("BABELEA_DISABLE_PHONETIC", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child_env.stdin.as_mut().unwrap().write_all(query_req.as_bytes()).unwrap();
    let out_env = child_env.wait_with_output().unwrap();
    assert!(out_env.status.success());
    let s_env = String::from_utf8(out_env.stdout).unwrap();
    assert!(!s_env.contains("ストラップ"), "BABELEA_DISABLE_PHONETIC=1 must suppress phonetic hit: {s_env}");

    // 4) `--stigmergy-max-waves 1` caps Stigmergy to 1 wave even when max_waves=3 is requested.
    let stig_req = "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{\"name\":\"babelea_stigmergy\",\"arguments\":{\"query\":\"ストラップ\",\"max_waves\":3}}}\n";
    let mut child_w1 = Command::new(bin)
        .args(["serve", bp.to_str().unwrap(), "--stigmergy-max-waves", "1"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child_w1.stdin.as_mut().unwrap().write_all(stig_req.as_bytes()).unwrap();
    let out_w1 = child_w1.wait_with_output().unwrap();
    assert!(out_w1.status.success());
    let s_w1 = String::from_utf8(out_w1.stdout).unwrap();
    assert!(s_w1.contains("\"waves_fired\":1"), "expected waves_fired capped at 1: {s_w1}");

    let _ = std::fs::remove_file(&bp);
}

#[test]
fn issue_45_eval_smoke_passes_and_blocks_regressions() {
    use std::process::Command;

    let tok = O200kTokenizer::new();
    let mut store = Store::new();
    let mut index = Index::new();
    for stmt in [
        "Strata vision images are stored in the primary asset bucket.",
        "EDINET 全角数字の正規化は UTF-8 パイプラインで実施する。",
        "カメラのストレート撮影とアイデンティティ管理のメモ。",
    ] {
        ingest(&mut store, &mut index, &SentenceAtomizer, &tok, stmt, "docs", 20_100);
    }
    let bp = std::env::temp_dir().join(format!("babelea_issue45_{}.bpack", std::process::id()));
    write_bpack(&bp, &store, &index, &tok, &BuildOptions::default()).unwrap();

    let cases_ok = std::env::temp_dir().join(format!("babelea_issue45_ok_{}.jsonl", std::process::id()));
    std::fs::write(
        &cases_ok,
        concat!(
            "{\"query\":\"Strata vision images\",\"expect_top_contains\":\"Strata vision images\",\"forbid_top_contains\":\"ストレート\"}\n",
            "{\"query\":\"EDINET 全角数字\",\"expect_top_contains\":\"EDINET\",\"forbid_top_contains\":\"アイデンティティ\"}\n",
            "{\"query\":\"今日は夕飯なに作ろうかな\",\"mode\":\"stigmergy\",\"expect_passthrough\":true}\n"
        ),
    )
    .unwrap();

    let bin = env!("CARGO_BIN_EXE_babelea");
    let out_ok = Command::new(bin)
        .args(["eval-smoke", bp.to_str().unwrap(), cases_ok.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(
        out_ok.status.success(),
        "expected eval-smoke PASS, stdout={} stderr={}",
        String::from_utf8_lossy(&out_ok.stdout),
        String::from_utf8_lossy(&out_ok.stderr)
    );
    assert!(String::from_utf8_lossy(&out_ok.stdout).contains("PASS (3/3)"));

    // Regression failure & missing-assertion-field guard
    let cases_fail = std::env::temp_dir().join(format!("babelea_issue45_fail_{}.jsonl", std::process::id()));
    std::fs::write(
        &cases_fail,
        concat!(
            "{\"query\":\"Strata vision images\",\"expect_top_contains\":\"NON_EXISTENT_NEEDLE\"}\n",
            "{\"query\":\"Strata vision images\"}\n"
        ),
    )
    .unwrap();
    let out_fail = Command::new(bin)
        .args(["eval-smoke", bp.to_str().unwrap(), cases_fail.to_str().unwrap()])
        .output()
        .unwrap();
    assert!(!out_fail.status.success(), "expected eval-smoke to fail on regression");
    let fail_err = String::from_utf8_lossy(&out_fail.stderr);
    assert!(fail_err.contains("FAIL (0/2)"), "stderr={fail_err}");
    assert!(fail_err.contains("no assertion fields specified"), "stderr={fail_err}");

    let _ = std::fs::remove_file(&bp);
    let _ = std::fs::remove_file(&cases_ok);
    let _ = std::fs::remove_file(&cases_fail);
}

#[test]
fn issue_75_pipe_and_mcp_unknown_facet_fail_closed() {
    use std::io::Write;
    use std::process::{Command, Stdio};

    let tok = O200kTokenizer::new();
    let mut store = Store::new();
    let mut index = Index::new();
    ingest(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        &tok,
        "Tenant alpha secret token is ALPHA-SECRET-75.",
        "alpha",
        20_100,
    );
    ingest(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        &tok,
        "Tenant beta secret token is BETA-SECRET-75.",
        "beta",
        20_100,
    );

    let bp = std::env::temp_dir().join(format!("babelea_issue75_{}.bpack", std::process::id()));
    write_bpack(&bp, &store, &index, &tok, &BuildOptions::default()).unwrap();

    // 1) CLI `babelea pipe`: unknown facet and non-string facet must return 0 hits (fail-closed),
    //    while known facet returns only its own data and empty facet returns unfiltered hits.
    let bin = env!("CARGO_BIN_EXE_babelea");
    let mut child = Command::new(bin)
        .args(["pipe", bp.to_str().unwrap()])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    {
        let stdin = child.stdin.as_mut().unwrap();
        writeln!(stdin, r#"{{"id":"known","query":"secret token","facet":"alpha"}}"#).unwrap();
        writeln!(stdin, r#"{{"id":"unknown","query":"secret token","facet":"does-not-exist"}}"#).unwrap();
        writeln!(stdin, r#"{{"id":"badtype","query":"secret token","facet":42}}"#).unwrap();
        writeln!(stdin, r#"{{"id":"empty","query":"secret token","facet":""}}"#).unwrap();
    }
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "babelea pipe failed: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    let lines: Vec<&str> = stdout.lines().collect();
    assert_eq!(lines.len(), 4, "expected 4 NDJSON responses, got stdout={stdout}");

    assert!(lines[0].contains("ALPHA-SECRET-75") && !lines[0].contains("BETA-SECRET-75"), "known={}", lines[0]);
    assert!(
        !lines[1].contains("ALPHA-SECRET-75") && !lines[1].contains("BETA-SECRET-75") && lines[1].contains(r#""hits":0"#),
        "unknown facet must fail-closed in pipe: {}",
        lines[1]
    );
    assert!(
        !lines[2].contains("ALPHA-SECRET-75") && !lines[2].contains("BETA-SECRET-75") && lines[2].contains(r#""hits":0"#),
        "non-string facet must fail-closed in pipe: {}",
        lines[2]
    );
    assert!(lines[3].contains("ALPHA-SECRET-75") && lines[3].contains("BETA-SECRET-75"), "empty={}", lines[3]);

    // 2) MCP serve: unknown facet fails closed on query/reason/repack/hybrid_pack.
    let mut eng = OverlayEngine::from_bpack(Bpack::open(&bp).unwrap());
    for (tool, args_json) in [
        ("babelea_query", r#"{"query":"secret token","facet":"ghost"}"#),
        ("babelea_reason", r#"{"query":"secret token","facet":"ghost"}"#),
        ("babelea_repack", r#"{"original_request":"secret token","facet":"ghost"}"#),
        ("babelea_hybrid_pack", r#"{"query":"secret token","facet":"ghost"}"#),
    ] {
        let req = format!(
            r#"{{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{{"name":"{tool}","arguments":{args_json}}}}}"#
        );
        let resp = babelea::serve::handle_rpc_line(&mut eng, &tok, &req).unwrap();
        assert!(!resp.contains("ALPHA-SECRET-75"), "{tool} leaked alpha: {resp}");
        assert!(!resp.contains("BETA-SECRET-75"), "{tool} leaked beta: {resp}");
    }

    let _ = std::fs::remove_file(&bp);
}
