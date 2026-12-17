//! End-to-end demonstration of Babelea's Pre-Existing Cognitive State (`L1 + L2`),
//! zero-dictionary cross-script Katakana <-> ASCII phonetics, clean no-match LLM passthrough,
//! and multi-wave Stigmergic Blackboard recall across `.bpack` shards.
//!
//! Run:
//!   `cargo run --example cognitive_memory_demo`

use babelea::bpack::{write_bpack, BuildOptions};
use babelea::federated::PackDomain;
use babelea::index::Index;
use babelea::ingest::{ingest_raw_facts, RawFact};
use babelea::overlay::OverlayEngine;
use babelea::reasoning::attach_memory_or_passthrough;
use babelea::store::Store;
use babelea::tokenizer::O200kTokenizer;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

fn raw(statement: &str) -> RawFact {
    RawFact {
        statement: statement.to_string(),
        source_span: (0, statement.len()),
        aliases: Vec::new(),
        title: None,
    }
}

fn temp_bpack(tag: &str, tok: &O200kTokenizer, pack_name: &str, facts: &[&str]) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!("babelea_demo_{tag}_{nanos}.bpack"));
    let mut store = Store::new();
    let mut index = Index::new();
    let raws: Vec<RawFact> = facts.iter().map(|s| raw(s)).collect();
    ingest_raw_facts(&mut store, &mut index, tok, &raws, pack_name, 20_000);
    write_bpack(&path, &store, &index, tok, &BuildOptions::default()).unwrap();
    path
}

fn main() {
    let tok = O200kTokenizer::new();

    let p_ops = temp_bpack(
        "ops",
        &tok,
        "ops",
        &[
            "本番環境は東京リージョン ap-northeast-1 で稼働している。",
            "User profile cache expires in 300 seconds.",
            "決済APIの担当者は高橋である。",
            "高橋の内線番号は4512番である。",
            "charge_stripe_gateway routes outbound traffic to pay-gw-02 with a 3000ms deadline.",
        ],
    );
    let p_code = temp_bpack(
        "code",
        &tok,
        "code",
        &["fn handle_checkout calls charge_stripe_gateway and write_audit_log."],
    );
    let p_inc = temp_bpack(
        "incidents",
        &tok,
        "incidents",
        &["昨日の深夜障害で handle_checkout がタイムアウトエラーを出した。"],
    );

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

    // 1. Domain turn + cross-script Katakana <-> English memory match
    let _ = engine.session_turn(&tok, "demo", "本番環境はどのリージョンですか？", 256, 0.55, 16);
    let t2 = engine.session_turn(
        &tok,
        "demo",
        "キャッシュの有効期間は何秒ですか？",
        256,
        0.55,
        16,
    );
    println!(
        "[Matched Cross-Script Turn] mode={} passthrough={} premise={}",
        t2.premise.mode.as_str(),
        t2.passthrough,
        t2.premise.premise_text
    );

    // 2. Unrelated coding request -> 100% clean passthrough (0 injected tokens, unmodified prompt)
    let user_html = "HTMLのログイン画面のコードを書いてください。";
    let t_unmatched = engine.session_turn(&tok, "demo", user_html, 256, 0.55, 16);
    let final_llm_input =
        attach_memory_or_passthrough(user_html, &t_unmatched.premise.premise_text);
    println!(
        "[Unmatched Passthrough Turn] mode={} passthrough={} llm_input={:?}",
        t_unmatched.premise.mode.as_str(),
        t_unmatched.passthrough,
        final_llm_input
    );
    assert!(t_unmatched.passthrough);
    assert_eq!(final_llm_input, user_html);

    // 3. Entity-matched U4 Known-Unknown Boundary
    let t_u4 = engine.session_turn(
        &tok,
        "demo",
        "決済APIの担当者の自宅住所はどこですか？",
        256,
        0.55,
        16,
    );
    println!(
        "[U4 Known-Unknown Boundary] mode={} premise={}",
        t_u4.premise.mode.as_str(),
        t_u4.premise.premise_text
    );

    // 4. Multi-Wave Stigmergic Blackboard Relay (incidents -> code_ast -> ops)
    let stig = engine.stigmergic_pack(
        &tok,
        "昨日の深夜障害の接続先ノードと制限時間は？",
        &[],
        256,
        16,
        3,
    );
    println!(
        "[3-Wave Stigmergy] waves={} symbols={:?} premise={}",
        stig.waves_fired, stig.blackboard_symbols, stig.intrinsic_premise
    );

    let _ = std::fs::remove_file(&p_ops);
    let _ = std::fs::remove_file(&p_code);
    let _ = std::fs::remove_file(&p_inc);
}
