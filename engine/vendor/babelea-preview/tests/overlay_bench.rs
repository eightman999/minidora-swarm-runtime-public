use babelea::bpack::{write_bpack, BuildOptions};
use babelea::index::Index;
use babelea::ingest::{ingest_raw_facts, RawFact};
use babelea::overlay::{OverlayEngine, OverlaySource};
use babelea::repack::{Checkpoint, RepackRequest};
use babelea::serve::{parse_json, serve_stdio};
use babelea::store::Store;
use babelea::tokenizer::O200kTokenizer;
use std::collections::HashMap;
use std::io::Cursor;
use std::path::PathBuf;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

fn temp_path(tag: &str, ext: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!("babelea_{tag}_{nanos}.{ext}"))
}

fn raw(text: &str) -> RawFact {
    RawFact {
        statement: text.to_string(),
        source_span: (0, text.len()),
        aliases: Vec::new(),
        title: None,
    }
}

#[test]
fn overlay_upsert_tombstone_repack_and_compact() {
    let tok = O200kTokenizer::try_new().expect("o200k tokenizer");
    let mut store = Store::new();
    let mut index = Index::new();
    let auth_ids = ingest_raw_facts(
        &mut store,
        &mut index,
        &tok,
        &[
            raw("verify_jwt validates RS256 signatures and checks token expiry."),
            raw("legacy_auth_port is 8080 on staging."),
        ],
        "auth",
        20000,
    );
    let _net_ids = ingest_raw_facts(
        &mut store,
        &mut index,
        &tok,
        &[raw("retry_backoff uses exponential delay starting at 100ms.")],
        "net",
        20000,
    );

    let bpack_path = temp_path("overlay_base", "bpack");
    let tomb_path = temp_path("overlay_base", "btomb");
    let compact_path = temp_path("overlay_compact", "bpack");

    let mut facets = HashMap::new();
    facets.insert("auth".to_string(), 0);
    facets.insert("net".to_string(), 1);
    write_bpack(
        &bpack_path,
        &store,
        &index,
        &tok,
        &BuildOptions {
            pack_facets: facets,
        },
    )
    .unwrap();

    let mut engine = OverlayEngine::open(&bpack_path, Some(&tomb_path)).unwrap();
    assert_eq!(engine.stats().base_facts, 3);
    assert_eq!(engine.stats().delta_facts, 0);

    // Supersede legacy_auth_port (auth_ids[1]) with a live delta fact.
    let new_ids = engine
        .upsert_fact(
            &tok,
            "legacy_auth_port is 9443 with TLS enabled on staging.",
            "auth",
            Some("port-update"),
            Vec::new(),
            Some(auth_ids[1]),
        )
        .unwrap();
    assert_eq!(new_ids.len(), 1);
    assert_eq!(engine.stats().base_dead, 1);
    assert_eq!(engine.stats().delta_facts, 1);

    // Query should return the new delta fact (9443), not the tombstoned base fact (8080).
    let (hits, _) = engine.search(&tok, "legacy_auth_port staging", &[], None, 8);
    assert!(!hits.is_empty());
    let top_text = engine.hit_text(&tok, &hits[0]);
    assert!(top_text.contains("9443"), "expected delta fact, got: {top_text}");
    assert_eq!(hits[0].source, OverlaySource::Delta);
    for h in &hits {
        assert!(!engine.hit_text(&tok, h).contains("8080"));
    }

    // Checkpoint repack (OnError) with spec_texts anchor preservation.
    let req = RepackRequest {
        original_request: "Fix token expiry validation failure".to_string(),
        state_texts: vec!["error[E0308]: mismatched types in handler".to_string()],
        spec_texts: vec!["fn check() { verify_jwt(token) }".to_string()],
        next_task: None,
        checkpoint: Checkpoint::OnError,
    };
    let pack = engine.repack(&tok, &req, 128, None, 16);
    assert!(!pack.gated_empty);
    assert!(pack.text.contains("verify_jwt"), "pack text: {}", pack.text);

    // Unrelated query should be gated empty.
    let unrelated = RepackRequest {
        original_request: "xylophone quantum banana".to_string(),
        state_texts: Vec::new(),
        spec_texts: Vec::new(),
        next_task: None,
        checkpoint: Checkpoint::TurnBoundary,
    };
    let empty_pack = engine.repack(&tok, &unrelated, 128, None, 16);
    assert!(empty_pack.gated_empty);
    assert_eq!(empty_pack.total_tokens, 0);

    // Compact base + delta - tombstone into a fresh .bpack.
    let st = engine.compact_to_path(&tok, &compact_path).unwrap();
    assert_eq!(st.base_facts, 3);
    assert_eq!(st.base_dead, 0);
    assert_eq!(st.delta_facts, 0);

    let (hits_after, _) = engine.search(&tok, "legacy_auth_port staging", &[], None, 8);
    assert!(!hits_after.is_empty());
    assert!(engine.hit_text(&tok, &hits_after[0]).contains("9443"));
    assert!(matches!(hits_after[0].source, OverlaySource::Base { .. }));

    let _ = std::fs::remove_file(&bpack_path);
    let _ = std::fs::remove_file(&tomb_path);
    let _ = std::fs::remove_file(&compact_path);
}

#[test]
fn mcp_jsonrpc_serve_stdio_end_to_end() {
    let tok = O200kTokenizer::try_new().expect("o200k tokenizer");
    let mut store = Store::new();
    let mut index = Index::new();
    let _auth_ids = ingest_raw_facts(
        &mut store,
        &mut index,
        &tok,
        &[raw("verify_jwt checks RS256 signatures for API auth.")],
        "auth",
        20000,
    );
    let cache_ids = ingest_raw_facts(
        &mut store,
        &mut index,
        &tok,
        &[raw("cache_ttl_sec defaults to 300 seconds in redis.")],
        "cache",
        20000,
    );

    let bpack_path = temp_path("mcp_serve", "bpack");
    write_bpack(&bpack_path, &store, &index, &tok, &BuildOptions::default()).unwrap();
    let mut engine = OverlayEngine::open(&bpack_path, None).unwrap();

    let input = format!(
        concat!(
            "{{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{{}}}}\n",
            "{{\"jsonrpc\":\"2.0\",\"method\":\"notifications/initialized\"}}\n",
            "{{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/list\"}}\n",
            "{{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{{\"name\":\"babelea_query\",\"arguments\":{{\"query\":\"verify_jwt RS256\",\"top_k\":4}}}}}}\n",
            "{{\"jsonrpc\":\"2.0\",\"id\":4,\"method\":\"tools/call\",\"params\":{{\"name\":\"babelea_upsert\",\"arguments\":{{\"text\":\"cache_ttl_sec is now 600 seconds in redis.\",\"pack\":\"cache\",\"supersede_fact_id\":{}}}}}}}\n",
            "{{\"jsonrpc\":\"2.0\",\"id\":5,\"method\":\"tools/call\",\"params\":{{\"name\":\"babelea_repack\",\"arguments\":{{\"original_request\":\"Check redis cache ttl\",\"state_texts\":[\"cache_ttl_sec\"],\"checkpoint\":\"OnError\",\"budget_tokens\":128}}}}}}\n",
            "{{\"jsonrpc\":\"2.0\",\"id\":6,\"method\":\"babelea/stats\",\"params\":{{}}}}\n"
        ),
        cache_ids[0]
    );

    let mut out = Vec::new();
    serve_stdio(&mut engine, &tok, Cursor::new(input.as_bytes()), &mut out).unwrap();
    let out_str = String::from_utf8(out).unwrap();
    let lines: Vec<&str> = out_str.lines().collect();
    assert_eq!(lines.len(), 6, "output:\n{out_str}");

    let r1 = parse_json(lines[0]).unwrap();
    assert_eq!(
        r1.get("result")
            .and_then(|r| r.get("serverInfo"))
            .and_then(|s| s.get("name"))
            .and_then(|v| v.as_str()),
        Some("babelea")
    );

    let r2 = parse_json(lines[1]).unwrap();
    let tools = r2
        .get("result")
        .and_then(|r| r.get("tools"))
        .and_then(|t| t.as_arr())
        .unwrap();
    assert_eq!(tools.len(), 16);

    let r3 = parse_json(lines[2]).unwrap();
    let q_text = r3
        .get("result")
        .and_then(|r| r.get("structuredContent"))
        .and_then(|s| s.get("pack_text"))
        .and_then(|v| v.as_str())
        .unwrap();
    assert!(q_text.contains("verify_jwt"), "query pack: {q_text}");

    let r5 = parse_json(lines[4]).unwrap();
    let repack_text = r5
        .get("result")
        .and_then(|r| r.get("structuredContent"))
        .and_then(|s| s.get("pack_text"))
        .and_then(|v| v.as_str())
        .unwrap();
    assert!(repack_text.contains("600"), "expected updated delta fact in repack: {repack_text}");
    assert!(!repack_text.contains("300"), "tombstoned fact leaked: {repack_text}");

    let r6 = parse_json(lines[5]).unwrap();
    assert_eq!(
        r6.get("result")
            .and_then(|r| r.get("delta_facts"))
            .and_then(|v| v.as_u64()),
        Some(1)
    );
    assert_eq!(
        r6.get("result")
            .and_then(|r| r.get("base_dead"))
            .and_then(|v| v.as_u64()),
        Some(1)
    );

    let _ = std::fs::remove_file(&bpack_path);
}

#[test]
fn overlay_5000_fact_latency_benchmark() {
    let tok = O200kTokenizer::try_new().expect("o200k tokenizer");
    let mut store = Store::new();
    let mut index = Index::new();

    let mut by_pack: [Vec<RawFact>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let pack_names = ["auth", "storage", "network", "billing"];
    for i in 0..5000 {
        let text = if i == 4321 {
            "verify_jwt enforces RS256 signature verification and 900s leeway for auth_gateway.".to_string()
        } else {
            format!(
                "service_{i} in module_{} handles workload_{} with shard_{} and retry_{}.",
                i % 97,
                i % 251,
                i % 31,
                i % 13
            )
        };
        by_pack[i % 4].push(raw(&text));
    }
    for (p, facts) in pack_names.iter().zip(by_pack.iter()) {
        ingest_raw_facts(&mut store, &mut index, &tok, facts, p, 20000);
    }

    let bpack_path = temp_path("bench_5k", "bpack");
    let mut facets = HashMap::new();
    facets.insert("auth".to_string(), 0);
    facets.insert("storage".to_string(), 1);
    facets.insert("network".to_string(), 2);
    facets.insert("billing".to_string(), 3);
    write_bpack(
        &bpack_path,
        &store,
        &index,
        &tok,
        &BuildOptions {
            pack_facets: facets,
        },
    )
    .unwrap();

    // Measure cold-start mmap open.
    let t_open = Instant::now();
    let mut engine = OverlayEngine::open(&bpack_path, None).unwrap();
    let open_us = t_open.elapsed().as_micros();

    // Add 10 live delta facts.
    for j in 0..10 {
        engine
            .upsert_fact(
                &tok,
                &format!("live_patch_{j} updates auth_gateway rate_limit to {} rps.", 100 + j),
                "auth",
                None,
                Vec::new(),
                None,
            )
            .unwrap();
    }

    // Measure 50 merged queries + repacks.
    let mut query_us = Vec::with_capacity(50);
    let mut repack_us = Vec::with_capacity(50);
    let mut skipped_total = 0usize;

    let req = RepackRequest {
        original_request: "Debug auth_gateway RS256 verification and rate_limit".to_string(),
        state_texts: vec!["auth_gateway failed at verify_jwt".to_string()],
        spec_texts: Vec::new(),
        next_task: None,
        checkpoint: Checkpoint::OnError,
    };

    for _ in 0..50 {
        let (hits, st) = engine.search(&tok, "verify_jwt RS256 auth_gateway rate_limit", &[], None, 10);
        assert!(!hits.is_empty());
        query_us.push(st.elapsed_us);
        skipped_total += st.base_stats.blocks_skipped;

        let t_r = Instant::now();
        let pack = engine.repack(&tok, &req, 256, None, 16);
        repack_us.push(t_r.elapsed().as_micros());
        assert!(!pack.gated_empty);
        assert!(pack.text.contains("verify_jwt"));
    }

    query_us.sort_unstable();
    repack_us.sort_unstable();
    let q_p50 = query_us[query_us.len() / 2];
    let q_p95 = query_us[(query_us.len() * 95) / 100];
    let r_p50 = repack_us[repack_us.len() / 2];
    let r_p95 = repack_us[(repack_us.len() * 95) / 100];

    println!(
        "BENCH_5K: open_us={open_us} query_p50_us={q_p50} query_p95_us={q_p95} repack_p50_us={r_p50} repack_p95_us={r_p95} blocks_skipped_total={skipped_total}"
    );

    let _ = std::fs::remove_file(&bpack_path);
}

#[test]
fn mcp_dedup_query_and_neveremem_ingest_inject_decay_end_to_end() {
    let tok = O200kTokenizer::try_new().expect("o200k tokenizer");
    let mut store = Store::new();
    let mut index = Index::new();
    ingest_raw_facts(
        &mut store,
        &mut index,
        &tok,
        &[
            raw("Pro plan subscription costs 8 dollars per month."),
            raw("Pro plan subscription costs 8 dollars a month."),
            raw("Starter plan subscription costs 4 dollars per month."),
        ],
        "billing",
        20000,
    );

    let bpack_path = temp_path("mcp_dedup_nv", "bpack");
    write_bpack(&bpack_path, &store, &index, &tok, &BuildOptions::default()).unwrap();
    let mem_repo = temp_path("mcp_nv_repo", "dir");
    let _ = std::fs::remove_dir_all(&mem_repo);

    let mut engine = OverlayEngine::open(&bpack_path, None).unwrap();
    engine.set_mem_repo(mem_repo.clone());

    let input = [
        r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"babelea_query","arguments":{"query":"subscription costs dollars month","dedup":true,"emit_slots":true,"top_k":8,"budget_tokens":128}}}"#,
        r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"babelea_neveremem_ingest","arguments":{"text":"私は丁寧な日本語で話す。本番環境は大阪リージョンで稼働している。","today":"2026-10-01"}}}"#,
        r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"babelea_neveremem_ingest","arguments":{"text":"昨日、本番環境は東京リージョンへ移行した。","today":"2026-12-14"}}}"#,
        r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"babelea_neveremem_inject","arguments":{"query":"本番環境はどのリージョンですか？","budget_tokens":64,"today":"2026-12-14"}}}"#,
        r#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"babelea_neveremem_decay","arguments":{"today":"2027-01-25"}}}"#,
    ]
    .join("\n")
        + "\n";

    let mut out = Vec::new();
    serve_stdio(&mut engine, &tok, Cursor::new(input.as_bytes()), &mut out).unwrap();
    let out_str = String::from_utf8(out).unwrap();
    let lines: Vec<&str> = out_str.lines().collect();
    assert_eq!(lines.len(), 5, "output:\n{out_str}");

    let r1 = parse_json(lines[0]).unwrap();
    let sc1 = r1.get("result").and_then(|r| r.get("structuredContent")).unwrap();
    let slots1 = sc1.get("slots").and_then(|s| s.as_arr()).unwrap();
    assert_eq!(slots1.len(), 2, "expected 2 conflict-distinct slots, got: {sc1:?}");

    let r3 = parse_json(lines[2]).unwrap();
    let sup = r3
        .get("result")
        .and_then(|r| r.get("structuredContent"))
        .and_then(|s| s.get("superseded_ids"))
        .and_then(|a| a.as_arr())
        .unwrap();
    assert_eq!(sup.len(), 1);

    let r4 = parse_json(lines[3]).unwrap();
    let sc4 = r4.get("result").and_then(|r| r.get("structuredContent")).unwrap();
    let pack4 = sc4.get("pack_text").and_then(|v| v.as_str()).unwrap();
    let used4 = sc4.get("used_tokens").and_then(|v| v.as_u64()).unwrap();
    assert!(used4 <= 64);
    assert!(pack4.contains("丁寧な日本語"));
    assert!(pack4.contains("東京リージョン"));

    let r5 = parse_json(lines[4]).unwrap();
    let upd5 = r5
        .get("result")
        .and_then(|r| r.get("structuredContent"))
        .and_then(|s| s.get("updated_count"))
        .and_then(|v| v.as_u64())
        .unwrap();
    assert!(upd5 >= 1);

    let _ = std::fs::remove_file(&bpack_path);
    let _ = std::fs::remove_dir_all(&mem_repo);
}

#[test]
fn v050_cross_script_phonetics_3hop_possessive_u4_and_mcp_reason_end_to_end() {
    let tok = O200kTokenizer::try_new().expect("o200k tokenizer");
    let mut store = Store::new();
    let mut index = Index::new();
    ingest_raw_facts(
        &mut store,
        &mut index,
        &tok,
        &[
            // Cross-script English facts queried in Japanese Katakana (zero dictionary)
            raw("User profile cache expires in 300 seconds."),
            raw("The API gateway enforces a rate limit of 500 requests per minute."),
            // 3-hop chain where Hop 2 shares zero tokens with the query + distractor
            raw("バッチ処理ワーカーはクラスタ k8s-batch-east で動いている。"),
            raw("k8s-batch-east はノードプール pool-g5 に属している。"),
            raw("pool-g5 のGPU構成は NVIDIA A10G である。"),
            raw("pool-c6 の構成は CPU 専用である。"),
            // Chained possessive missing-attribute trap
            raw("決済APIの担当者は高橋である。"),
            raw("高橋の内線番号は4512番である。"),
            // Symbolic date & sum facts
            raw("2026-12-03にv0.2.0をデプロイした。"),
            raw("2026-12-13にv0.4.0をデプロイした。"),
            raw("2026-12-08にv0.3.0をデプロイした。"),
            raw("新幹線の往復料金は28000円である。"),
            raw("宿泊費は14000円である。"),
            raw("現地交通費は3000円である。"),
            // Distractors
            raw("社内ポータルは東京リージョンで稼働している。"),
            raw("監査ログの保存期間は90日間である。"),
        ],
        "ops",
        20000,
    );

    let bpack_path = temp_path("mcp_v050", "bpack");
    write_bpack(&bpack_path, &store, &index, &tok, &BuildOptions::default()).unwrap();
    let mem_repo = temp_path("mcp_v050_nv", "dir");
    let _ = std::fs::remove_dir_all(&mem_repo);

    let mut engine = OverlayEngine::open(&bpack_path, None).unwrap();
    engine.set_mem_repo(mem_repo.clone());
    engine
        .append_memory_turn(
            &tok,
            "s1",
            "t1",
            20000,
            "Ops: Primary database replicas run in Frankfurt.",
        )
        .unwrap();

    let input = [
        // 1. Cross-script Katakana -> English .bpack lookup (cache <-> キャッシュ)
        r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"babelea_reason","arguments":{"query":"キャッシュの有効期間は何秒ですか？"}}}"#,
        // 2. Cross-script 2-word compound (rate limit <-> レートリミット)
        r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"babelea_query","arguments":{"query":"レートリミットは毎分何回ですか？","gate":true}}}"#,
        // 3. 3-hop chain retrieval + synthesis across .bpack (バッチ処理ワーカー -> k8s-batch-east -> pool-g5 -> NVIDIA A10G)
        r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"babelea_reason","arguments":{"query":"バッチ処理ワーカーのGPU構成は何ですか？"}}}"#,
        // 4. Chained possessive missing-attribute U4 gate (高橋 found, 内線番号 found, 自宅住所 missing -> abstain!)
        r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"babelea_reason","arguments":{"query":"決済APIの担当者の自宅住所はどこですか？"}}}"#,
        // 5. Symbolic chronological latest deploy
        r#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"babelea_reason","arguments":{"query":"一番最近のデプロイはいつですか？"}}}"#,
        // 6. Symbolic numeric unit-aligned sum
        r#"{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"babelea_reason","arguments":{"query":"出張旅費の料金の合計はいくらですか？"}}}"#,
        // 7. Cross-script MemoryIndex episodic turn lookup (データベース <-> database)
        r#"{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"babelea_memory_pack","arguments":{"query":"データベースはどこですか？","budget_tokens":64}}}"#,
        // 8. Cross-script Neveremem ingest + inject (ステージング <-> Staging)
        r#"{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"babelea_neveremem_ingest","arguments":{"text":"Staging cluster runs in Oregon us-west-2.","today":"2026-12-14"}}}"#,
        r#"{"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"babelea_neveremem_inject","arguments":{"query":"ステージング環境はどこですか？","budget_tokens":64}}}"#,
    ]
    .join("
")
        + "
";

    let mut out = Vec::new();
    serve_stdio(&mut engine, &tok, Cursor::new(input.as_bytes()), &mut out).unwrap();
    let out_str = String::from_utf8(out).unwrap();
    let lines: Vec<&str> = out_str.lines().collect();
    assert_eq!(lines.len(), 9, "output:
{out_str}");

    let sc = |idx: usize| -> babelea::serve::JsonVal {
        parse_json(lines[idx])
            .unwrap()
            .get("result")
            .and_then(|r| r.get("structuredContent"))
            .unwrap()
            .clone()
    };

    // 1. Cross-script cache hit
    let s1 = sc(0);
    assert_eq!(s1.get("abstain").and_then(|v| v.as_bool()), Some(false), "s1: {s1:?}");
    assert!(s1.get("pack_text").and_then(|v| v.as_str()).unwrap().contains("300 seconds"));
    assert!(s1.get("cross_script_phonetic_hits").and_then(|v| v.as_u64()).unwrap() >= 1);

    // 2. Cross-script rate limit compound hit passes U4 gate
    let s2 = sc(1);
    assert_eq!(s2.get("gated").and_then(|v| v.as_bool()), Some(false), "s2: {s2:?}");
    assert!(s2.get("pack_text").and_then(|v| v.as_str()).unwrap().contains("500 requests"));

    // 3. 3-hop chain expansion & synthesis
    let s3 = sc(2);
    assert_eq!(s3.get("abstain").and_then(|v| v.as_bool()), Some(false), "s3: {s3:?}");
    let syn3 = s3.get("best_synthesis").and_then(|v| v.as_str()).unwrap();
    assert!(syn3.contains("NVIDIA A10G"), "expected 3-hop NVIDIA A10G synthesis, got: {syn3}");

    // 4. Possessive target U4 abstention
    let s4 = sc(3);
    assert_eq!(s4.get("abstain").and_then(|v| v.as_bool()), Some(true), "s4: {s4:?}");
    assert_eq!(
        s4.get("abstain_reason").and_then(|v| v.as_str()),
        Some("missing_possessive_target_attribute")
    );
    assert_eq!(
        s4.get("pack_text").and_then(|v| v.as_str()),
        Some("[EVIDENCE: INSUFFICIENT]")
    );

    // 5. Symbolic latest date
    let s5 = sc(4);
    let syn5 = s5.get("best_synthesis").and_then(|v| v.as_str()).unwrap();
    assert!(syn5.contains("2026-12-13"), "expected 2026-12-13, got: {syn5}");

    // 6. Symbolic sum (28000 + 14000 + 3000 = 45000円)
    let s6 = sc(5);
    let syn6 = s6.get("best_synthesis").and_then(|v| v.as_str()).unwrap();
    assert!(syn6.contains("45000円"), "expected 45000円, got: {syn6}");

    // 7. Cross-script MemoryIndex
    let s7 = sc(6);
    assert!(
        s7.get("pack_text").and_then(|v| v.as_str()).unwrap().contains("Frankfurt"),
        "s7: {s7:?}"
    );

    // 8-9. Cross-script Neveremem
    let s9 = sc(8);
    assert!(
        s9.get("pack_text").and_then(|v| v.as_str()).unwrap().contains("Oregon"),
        "s9: {s9:?}"
    );

    let _ = std::fs::remove_file(&bpack_path);
    let _ = std::fs::remove_dir_all(&mem_repo);
}

#[test]
fn preexisting_memory_l1_l2_l3_and_stigmergy_mcp_end_to_end() {
    use babelea::federated::PackDomain;

    let tok = O200kTokenizer::try_new().expect("o200k tokenizer");

    let mut store_ops = Store::new();
    let mut index_ops = Index::new();
    ingest_raw_facts(
        &mut store_ops,
        &mut index_ops,
        &tok,
        &[
            raw("本番環境は東京リージョン ap-northeast-1 で稼働している。"),
            raw("User profile cache expires in 300 seconds."),
            raw("決済APIの担当者は高橋である。"),
            raw("高橋の内線番号は4512番である。"),
            raw("charge_stripe_gateway routes outbound traffic to pay-gw-02 with a 3000ms deadline."),
        ],
        "ops",
        20000,
    );
    let p_ops = temp_path("l1234_ops", "bpack");
    write_bpack(&p_ops, &store_ops, &index_ops, &tok, &BuildOptions::default()).unwrap();

    let mut store_code = Store::new();
    let mut index_code = Index::new();
    ingest_raw_facts(
        &mut store_code,
        &mut index_code,
        &tok,
        &[
            raw("fn handle_checkout calls charge_stripe_gateway and write_audit_log."),
            raw("fn verify_jwt enforces RS256 signature check."),
        ],
        "code",
        20000,
    );
    let p_code = temp_path("l1234_code", "bpack");
    write_bpack(&p_code, &store_code, &index_code, &tok, &BuildOptions::default()).unwrap();

    let mut store_inc = Store::new();
    let mut index_inc = Index::new();
    ingest_raw_facts(
        &mut store_inc,
        &mut index_inc,
        &tok,
        &[raw("昨日の深夜障害で handle_checkout がタイムアウトエラーを出した。")],
        "incidents",
        20000,
    );
    let p_inc = temp_path("l1234_inc", "bpack");
    write_bpack(&p_inc, &store_inc, &index_inc, &tok, &BuildOptions::default()).unwrap();

    let mut engine = OverlayEngine::open(&p_ops, None).unwrap();
    engine.add_peer_mount(
        "code_ast",
        PackDomain::Code,
        OverlayEngine::open(&p_code, None).unwrap(),
    );
    engine.add_peer_mount(
        "incidents",
        PackDomain::Memory,
        OverlayEngine::open(&p_inc, None).unwrap(),
    );

    let input = [
        // Turn 1 (L1+L2): Ask about 本番環境 -> seen=1
        r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"babelea_session_turn","arguments":{"session_id":"u1","query":"本番環境はどのリージョンですか？"}}}"#,
        // Turn 2 (L1+L2): Ask about 本番環境 again -> seen=2 -> promotes to Monotonic Resident KV Prefix!
        r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"babelea_session_turn","arguments":{"session_id":"u1","query":"本番環境の稼働リージョンを教えて"}}}"#,
        // Turn 3 (L1+L2): Unrelated topic -> tail is Silent (0 tail tokens), YET Resident KV Prefix stays 100% intact!
        r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"babelea_session_turn","arguments":{"session_id":"u1","query":"美味しいコーヒーの淹れ方は？"}}}"#,
        // Turn 4 (L1+L2): Chained possessive U4 trap -> KnownUnknownBoundary (preserves Resident KV Prefix + 高橋/4512番 + boundary note!)
        r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"babelea_session_turn","arguments":{"session_id":"u1","query":"決済APIの担当者の自宅住所はどこですか？"}}}"#,
        // Call 5 (L3): Pre-conscious mid-thought stream mentions `cache` -> surfaces unseen 300 seconds fact (via babela_preconscious alias too)!
        r#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"babela_preconscious","arguments":{"session_id":"u1","stream_text":"<think>Let me check user profile cache expiration policy..."}}}"#,
        // Call 6 (L3): Duplicate thought chunk -> triggered=false, 0 delta tokens!
        r#"{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"babelea_preconscious","arguments":{"session_id":"u1","stream_text":"<think>Let me check user profile cache expiration policy..."}}}"#,
        // Call 7 (Item 4): Multi-Wave Stigmergic Blackboard relays incidents (`handle_checkout`) -> code_ast (`charge_stripe_gateway`) -> primary ops (`pay-gw-02`, `3000ms`)!
        r#"{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"babelea_stigmergy","arguments":{"query":"昨日の深夜障害の接続先ノードと制限時間は？","max_waves":3}}}"#,
    ]
    .join("
")
        + "
";

    let mut out = Vec::new();
    serve_stdio(&mut engine, &tok, Cursor::new(input.as_bytes()), &mut out).unwrap();
    let out_str = String::from_utf8(out).unwrap();
    let lines: Vec<&str> = out_str.lines().collect();
    assert_eq!(lines.len(), 7, "output:
{out_str}");

    let sc = |idx: usize| -> babelea::serve::JsonVal {
        parse_json(lines[idx])
            .unwrap()
            .get("result")
            .and_then(|r| r.get("structuredContent"))
            .unwrap()
            .clone()
    };

    let s1 = sc(0);
    assert_eq!(s1.get("epistemic_mode").and_then(|v| v.as_str()), Some("intrinsic"));
    assert!(s1
        .get("premise_text")
        .and_then(|v| v.as_str())
        .unwrap()
        .contains("東京リージョン"));

    let s3 = sc(2);
    assert_eq!(
        s3.get("epistemic_mode").and_then(|v| v.as_str()),
        Some("silent"),
        "s3: {s3:?}"
    );
    assert_eq!(s3.get("passthrough").and_then(|v| v.as_bool()), Some(true));
    assert_eq!(
        s3.get("premise_text").and_then(|v| v.as_str()),
        Some(""),
        "unmatched query must emit empty premise_text for clean normal LLM passthrough: {s3:?}"
    );
    assert_eq!(s3.get("fleeting_tail_text").and_then(|v| v.as_str()), Some(""));
    assert!(
        s3.get("resident_prefix_text")
            .and_then(|v| v.as_str())
            .unwrap()
            .contains("東京リージョン"),
        "resident KV prefix must survive unrelated topic switch: {s3:?}"
    );

    let s4 = sc(3);
    assert_eq!(
        s4.get("epistemic_mode").and_then(|v| v.as_str()),
        Some("known_unknown_boundary"),
        "s4: {s4:?}"
    );
    assert_eq!(s4.get("prefix_reused").and_then(|v| v.as_bool()), Some(true));
    let p4 = s4.get("premise_text").and_then(|v| v.as_str()).unwrap();
    assert!(
        p4.contains("東京リージョン")
            && p4.contains("高橋")
            && p4.contains("4512番")
            && p4.contains("自宅住所"),
        "p4: {p4}"
    );

    let s5 = sc(4);
    assert_eq!(
        s5.get("triggered").and_then(|v| v.as_bool()),
        Some(true),
        "s5: {s5:?}"
    );
    assert!(s5
        .get("delta_premise")
        .and_then(|v| v.as_str())
        .unwrap()
        .contains("300 seconds"));

    let s6 = sc(5);
    assert_eq!(
        s6.get("triggered").and_then(|v| v.as_bool()),
        Some(false),
        "s6: {s6:?}"
    );
    assert_eq!(s6.get("delta_tokens").and_then(|v| v.as_u64()), Some(0));

    let s7 = sc(6);
    assert_eq!(
        s7.get("waves_fired").and_then(|v| v.as_u64()),
        Some(3),
        "s7: {s7:?}"
    );
    let prem7 = s7.get("intrinsic_premise").and_then(|v| v.as_str()).unwrap();
    assert!(
        prem7.contains("handle_checkout")
            && prem7.contains("charge_stripe_gateway")
            && prem7.contains("pay-gw-02")
            && prem7.contains("3000ms"),
        "prem7: {prem7}"
    );

    let _ = std::fs::remove_file(&p_ops);
    let _ = std::fs::remove_file(&p_code);
    let _ = std::fs::remove_file(&p_inc);
}

#[test]
fn unmatched_queries_passthrough_cleanly_without_particle_noise_or_refusal() {
    use babelea::federated::PackDomain;
    use babelea::reasoning::attach_memory_or_passthrough;

    let tok = O200kTokenizer::try_new().expect("o200k tokenizer");
    let mut store = Store::new();
    let mut index = Index::new();
    ingest_raw_facts(
        &mut store,
        &mut index,
        &tok,
        &[
            raw("新幹線の往復料金は28,000円である。"),
            raw("監査ログの保存期間は90日間である。"),
            raw("k8s-batch-east はノードプール pool-g5 に属している。"),
            raw("高橋の内線番号は4512番である。"),
            raw("本番環境は東京リージョン ap-northeast-1 で稼働している。"),
            raw("The API gateway enforces a rate limit of 500 requests per minute."),
        ],
        "ops",
        20000,
    );
    let p_ops = temp_path("passthrough_ops", "bpack");
    write_bpack(&p_ops, &store, &index, &tok, &BuildOptions::default()).unwrap();

    let mut store_code = Store::new();
    let mut index_code = Index::new();
    ingest_raw_facts(
        &mut store_code,
        &mut index_code,
        &tok,
        &[raw("fn verify_jwt enforces RS256 signature check.")],
        "code",
        20000,
    );
    let p_code = temp_path("passthrough_code", "bpack");
    write_bpack(&p_code, &store_code, &index_code, &tok, &BuildOptions::default()).unwrap();

    let mut engine = OverlayEngine::open(&p_ops, None).unwrap();
    engine.add_peer_mount(
        "code_ast",
        PackDomain::Code,
        OverlayEngine::open(&p_code, None).unwrap(),
    );

    // Promote an ops fact into session "u_html" resident KV prefix first (2 domain hits),
    // then switch to unrelated HTML coding prompts containing particles "の", "を", "。"
    // and Katakana "ログイン" / "コード" (which must NOT collide with "ログ" or "ノードプール").
    let input = [
        r#"{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"babelea_session_turn","arguments":{"session_id":"u_html","query":"本番環境はどのリージョンですか？"}}}"#,
        r#"{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"babelea_session_turn","arguments":{"session_id":"u_html","query":"本番環境のリージョンを教えて"}}}"#,
        r#"{"jsonrpc":"2.0","id":3,"method":"tools/call","params":{"name":"babelea_query","arguments":{"query":"HTMLのログイン画面のコードを書いてください。"}}}"#,
        r#"{"jsonrpc":"2.0","id":4,"method":"tools/call","params":{"name":"babelea_reason","arguments":{"query":"HTMLのログイン画面のコードを書いてください。"}}}"#,
        r#"{"jsonrpc":"2.0","id":5,"method":"tools/call","params":{"name":"babelea_session_turn","arguments":{"session_id":"u_html","query":"HTMLのログイン画面のコードを書いてください。"}}}"#,
        r#"{"jsonrpc":"2.0","id":6,"method":"tools/call","params":{"name":"babelea_stigmergy","arguments":{"query":"HTMLのログイン画面のコードを書いてください。"}}}"#,
        r#"{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"babelea_reason","arguments":{"query":"Write an HTML login page in dark mode."}}}"#,
        r#"{"jsonrpc":"2.0","id":8,"method":"tools/call","params":{"name":"babelea_session_turn","arguments":{"session_id":"u_html","query":"本番環境はどこで稼働していますか？"}}}"#,
    ]
    .join("\n")
        + "\n";

    let mut out = Vec::new();
    serve_stdio(&mut engine, &tok, Cursor::new(input.as_bytes()), &mut out).unwrap();
    let out_str = String::from_utf8(out).unwrap();
    let lines: Vec<&str> = out_str.lines().collect();
    assert_eq!(lines.len(), 8, "output:\n{out_str}");

    let sc = |idx: usize| -> babelea::serve::JsonVal {
        parse_json(lines[idx])
            .unwrap()
            .get("result")
            .and_then(|r| r.get("structuredContent"))
            .unwrap()
            .clone()
    };

    // Call 3: babelea_query -> passthrough=true, pack_text="", total_tokens=0 (zero particle noise!)
    let q_res = sc(2);
    assert_eq!(q_res.get("passthrough").and_then(|v| v.as_bool()), Some(true), "q_res: {q_res:?}");
    assert_eq!(q_res.get("pack_text").and_then(|v| v.as_str()), Some(""));
    assert_eq!(q_res.get("total_tokens").and_then(|v| v.as_u64()), Some(0));

    // Call 4: babelea_reason -> passthrough=true, abstain=false, pack_text="", intrinsic_premise=""
    let r_res = sc(3);
    assert_eq!(r_res.get("passthrough").and_then(|v| v.as_bool()), Some(true), "r_res: {r_res:?}");
    assert_eq!(r_res.get("abstain").and_then(|v| v.as_bool()), Some(false), "r_res: {r_res:?}");
    assert_eq!(r_res.get("pack_text").and_then(|v| v.as_str()), Some(""));
    assert_eq!(r_res.get("intrinsic_premise").and_then(|v| v.as_str()), Some(""));
    assert_eq!(r_res.get("epistemic_mode").and_then(|v| v.as_str()), Some("silent"));

    // Call 5: mid-session babelea_session_turn -> passthrough=true, premise_text="" (zero ops leak!),
    // while resident_prefix_text remains preserved internally for Call 8!
    let st_res = sc(4);
    assert_eq!(st_res.get("passthrough").and_then(|v| v.as_bool()), Some(true), "st_res: {st_res:?}");
    assert_eq!(st_res.get("epistemic_mode").and_then(|v| v.as_str()), Some("silent"));
    assert_eq!(st_res.get("premise_text").and_then(|v| v.as_str()), Some(""));
    assert_eq!(
        attach_memory_or_passthrough(
            "HTMLのログイン画面のコードを書いてください。",
            st_res.get("premise_text").and_then(|v| v.as_str()).unwrap()
        ),
        "HTMLのログイン画面のコードを書いてください。"
    );

    // Call 6: babelea_stigmergy -> passthrough=true, waves_fired=0, intrinsic_premise=""
    let sg_res = sc(5);
    assert_eq!(sg_res.get("passthrough").and_then(|v| v.as_bool()), Some(true), "sg_res: {sg_res:?}");
    assert_eq!(sg_res.get("waves_fired").and_then(|v| v.as_u64()), Some(0));
    assert_eq!(sg_res.get("intrinsic_premise").and_then(|v| v.as_str()), Some(""));

    // Call 7: English unmatched prompt -> passthrough=true, abstain=false, pack_text=""
    let en_res = sc(6);
    assert_eq!(en_res.get("passthrough").and_then(|v| v.as_bool()), Some(true), "en_res: {en_res:?}");
    assert_eq!(en_res.get("abstain").and_then(|v| v.as_bool()), Some(false));
    assert_eq!(en_res.get("pack_text").and_then(|v| v.as_str()), Some(""));

    // Call 8: Returning to ops domain reuses the preserved resident KV prefix seamlessly!
    let back_res = sc(7);
    assert_eq!(back_res.get("passthrough").and_then(|v| v.as_bool()), Some(false), "back_res: {back_res:?}");
    assert_eq!(back_res.get("prefix_reused").and_then(|v| v.as_bool()), Some(true));
    assert!(back_res
        .get("premise_text")
        .and_then(|v| v.as_str())
        .unwrap()
        .contains("東京リージョン"));

    let _ = std::fs::remove_file(&p_ops);
    let _ = std::fs::remove_file(&p_code);
}

#[test]
fn open_or_create_with_wal_auto_initializes_missing_bpack_for_zero_friction_agent_boot() {
    let tok = O200kTokenizer::try_new().expect("o200k tokenizer");
    let base_dir = temp_path("auto_init_agent", "dir");
    let _ = std::fs::remove_dir_all(&base_dir);
    let bpack_p = base_dir.join("nested").join("memory.bpack");
    let tomb_p = base_dir.join("nested").join("memory.btomb");
    let wal_p = base_dir.join("nested").join("memory.bwal");

    assert!(!bpack_p.exists());
    {
        let mut eng =
            OverlayEngine::open_or_create_with_wal(&bpack_p, Some(&tomb_p), Some(&wal_p), &tok)
                .expect("auto-init empty .bpack");
        assert!(bpack_p.exists());
        assert_eq!(eng.stats().base_facts, 0);

        // Empty store must passthrough cleanly on any query
        let t0 = eng.session_turn(&tok, "s1", "HTMLコード書いて", 256, 0.55, 16);
        assert!(t0.passthrough);
        assert!(t0.premise.premise_text.is_empty());

        // Upsert a fact into WAL on the auto-initialized empty .bpack
        eng.upsert_fact_auto_supersede(
            &tok,
            "Production Redis listens on port 6380 in ap-northeast-1.",
            "agent",
            None,
            Vec::new(),
        )
        .unwrap();
    }

    // Reopen and verify WAL replay works over the auto-initialized empty .bpack
    let mut eng2 =
        OverlayEngine::open_or_create_with_wal(&bpack_p, Some(&tomb_p), Some(&wal_p), &tok)
            .unwrap();
    let t1 = eng2.session_turn(&tok, "s2", "Production Redis port?", 256, 0.55, 16);
    assert!(!t1.passthrough);
    assert!(t1.premise.premise_text.contains("6380"));

    let _ = std::fs::remove_dir_all(&base_dir);
}


#[test]
fn mcp_rejects_out_of_bounds_compact_and_mem_repo_path_overrides() {
    let tok = O200kTokenizer::try_new().expect("o200k tokenizer");
    let bpack_path = temp_path("mcp_bound_sec", "bpack");
    let mem_repo = temp_path("mcp_bound_nv", "dir");
    let evil_target = temp_path("mcp_evil_clobber", "txt");
    let evil_repo = temp_path("mcp_evil_repo", "dir");
    std::fs::write(&evil_target, "DO_NOT_CLOBBER").unwrap();

    let mut engine = OverlayEngine::open_or_create_with_wal(&bpack_path, None, None, &tok).unwrap();
    engine.set_mem_repo(mem_repo.clone());

    let evil_target_json = evil_target.to_string_lossy().replace('\\', "\\\\");
    let evil_repo_json = evil_repo.to_string_lossy().replace('\\', "\\\\");
    let reqs = format!(
        concat!(
            "{{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{{\"name\":\"babelea_compact\",\"arguments\":{{\"out_path\":\"{}\"}}}}}}\n",
            "{{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"tools/call\",\"params\":{{\"name\":\"babelea_neveremem_ingest\",\"arguments\":{{\"repo_dir\":\"{}\",\"text\":\"Injected fact.\"}}}}}}\n",
            "{{\"jsonrpc\":\"2.0\",\"id\":3,\"method\":\"tools/call\",\"params\":{{\"name\":\"babelea_compact\",\"arguments\":{{}}}}}}\n"
        ),
        evil_target_json,
        evil_repo_json
    );
    let mut out = Vec::new();
    serve_stdio(&mut engine, &tok, Cursor::new(reqs.as_bytes()), &mut out).unwrap();
    let out_str = String::from_utf8(out).unwrap();
    let lines: Vec<&str> = out_str.lines().collect();
    assert_eq!(lines.len(), 3);

    let r1 = parse_json(lines[0]).unwrap();
    assert_eq!(
        r1.get("result").and_then(|r| r.get("isError")).and_then(|v| v.as_bool()),
        Some(true),
        "arbitrary out_path must be rejected: {}",
        lines[0]
    );
    assert_eq!(std::fs::read_to_string(&evil_target).unwrap(), "DO_NOT_CLOBBER");

    let r2 = parse_json(lines[1]).unwrap();
    assert_eq!(
        r2.get("result").and_then(|r| r.get("isError")).and_then(|v| v.as_bool()),
        Some(true),
        "arbitrary repo_dir override must be rejected: {}",
        lines[1]
    );
    assert!(!evil_repo.exists());

    let r3 = parse_json(lines[2]).unwrap();
    assert_ne!(
        r3.get("result").and_then(|r| r.get("isError")).and_then(|v| v.as_bool()),
        Some(true),
        "default bound babelea_compact should succeed: {}",
        lines[2]
    );

    let _ = std::fs::remove_file(&bpack_path);
    let _ = std::fs::remove_file(format!("{}.lock", bpack_path.display()));
    let _ = std::fs::remove_file(&evil_target);
    let _ = std::fs::remove_dir_all(&mem_repo);
}

#[test]
fn mcp_neveremem_decay_preserves_foreign_index_files_when_entries_dir_is_empty() {
    let tok = O200kTokenizer::try_new().expect("o200k tokenizer");
    let bpack_path = temp_path("mcp_issue3_bp", "bpack");
    let sample_dir = temp_path("mcp_issue3_sample", "dir");
    let _ = std::fs::remove_dir_all(&sample_dir);
    std::fs::create_dir_all(sample_dir.join("entries")).unwrap();
    let orig_md = "# Project guide\n";
    let orig_json = "{\"keep\":true}\n";
    std::fs::write(sample_dir.join("INDEX.md"), orig_md).unwrap();
    std::fs::write(sample_dir.join("index.json"), orig_json).unwrap();

    let mut engine = OverlayEngine::open_or_create_with_wal(&bpack_path, None, None, &tok).unwrap();
    engine.set_mem_repo(sample_dir.clone());
    let sample_dir_json = sample_dir.to_string_lossy().replace('\\', "\\\\");
    let req = format!(
        "{{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"tools/call\",\"params\":{{\"name\":\"babelea_neveremem_decay\",\"arguments\":{{\"repo_dir\":\"{}\",\"today\":\"2026-02-01\"}}}}}}\n",
        sample_dir_json
    );
    let mut out = Vec::new();
    serve_stdio(&mut engine, &tok, Cursor::new(req.as_bytes()), &mut out).unwrap();
    let out_str = String::from_utf8(out).unwrap();
    let resp = parse_json(out_str.trim()).unwrap();
    assert_eq!(
        resp.get("result").and_then(|r| r.get("isError")).and_then(|v| v.as_bool()),
        Some(false),
        "unexpected response: {out_str}"
    );
    assert_eq!(std::fs::read_to_string(sample_dir.join("INDEX.md")).unwrap(), orig_md);
    assert_eq!(std::fs::read_to_string(sample_dir.join("index.json")).unwrap(), orig_json);

    let _ = std::fs::remove_file(&bpack_path);
    let _ = std::fs::remove_file(format!("{}.lock", bpack_path.display()));
    let _ = std::fs::remove_dir_all(&sample_dir);
}

#[test]
fn issue_37_stigmergy_confidence_gate_passes_through_unrelated_japanese_queries() {
    use babelea::atomize::SentenceAtomizer;
    use babelea::federated::PackDomain;
    use babelea::ingest::ingest;

    let tok = O200kTokenizer::new();
    let mut store = Store::new();
    let mut index = Index::new();
    ingest(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        &tok,
        "本番ゲートウェイは東京リージョンの pay-gw-02 でポート 8080 にて稼働している。",
        "ops",
        20_100,
    );
    let p_main = temp_path("issue37_main", "bpack");
    write_bpack(&p_main, &store, &index, &tok, &BuildOptions::default()).unwrap();

    let mut sk_store = Store::new();
    let mut sk_index = Index::new();
    for stmt in [
        "vuln-discovery-engine は静的解析とファジングで脆弱性を自動探索するスキルである。",
        "プロンプト設計ガイド: システム指示は簡潔に構造化して記述すること。",
        "Docker sidecar コンテナは localhost:5900 で VNC 接続を待ち受ける。",
    ] {
        ingest(
            &mut sk_store,
            &mut sk_index,
            &SentenceAtomizer,
            &tok,
            stmt,
            "skills",
            20_100,
        );
    }
    let p_skills = temp_path("issue37_skills", "bpack");
    write_bpack(&p_skills, &sk_store, &sk_index, &tok, &BuildOptions::default()).unwrap();

    let mut engine = OverlayEngine::open(&p_main, None).unwrap();
    engine.add_peer_mount(
        "skills",
        PackDomain::General,
        OverlayEngine::open(&p_skills, None).unwrap(),
    );

    // Unrelated casual Japanese prompts must cleanly passthrough without firing Wave 2-3 or injecting skills.
    for casual in [
        "今日は夕飯なに作ろうかな",
        "美味しいコーヒーの淹れ方を教えて",
    ] {
        let res = engine.stigmergic_pack(&tok, casual, &[], 256, 24, 3);
        assert!(
            res.passthrough,
            "casual query {casual:?} must passthrough, got slots={:?}",
            res.slots
        );
        assert_eq!(res.waves_fired, 0, "casual query {casual:?} must not trigger waves");
        assert!(res.slots.is_empty());
        assert!(res.intrinsic_premise.is_empty());
    }

    // Genuine technical query targeting mounted skills must still retrieve accurately.
    let hit = engine.stigmergic_pack(&tok, "Docker sidecar の VNC ポートは？", &[], 256, 24, 3);
    assert!(!hit.passthrough, "genuine query should retrieve mounted skill fact");
    assert!(
        hit.intrinsic_premise.contains("5900"),
        "expected sidecar port 5900 in premise, got: {}",
        hit.intrinsic_premise
    );

    let _ = std::fs::remove_file(&p_main);
    let _ = std::fs::remove_file(&p_skills);
}
