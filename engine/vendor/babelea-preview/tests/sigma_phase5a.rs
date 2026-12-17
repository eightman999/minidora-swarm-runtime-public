//! Integration tests for Babelea Σ Phase 5A (Parent Epic #1: Sub-Issues #10..#13).

use babelea::atomize::bfmi::{
    crc64_ecma, BfmiError, BfmiIndex, BFMI_HEADER_LEN, BFMI_MAGIC, DEFAULT_ISA_SAMPLE_RATE,
    DEFAULT_SA_SAMPLE_RATE,
};
use babelea::atomize::SentenceAtomizer;
use babelea::bpack::{write_bpack, Bpack, BsrcStore, BuildOptions};
use babelea::fact::fnv1a;
use babelea::index::Index;
use babelea::ingest::{ingest, Atomizer};
use babelea::store::Store;
use babelea::tokenizer::{O200kTokenizer, Tokenizer};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(label: &str) -> Self {
        let id = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "babelea_sigma_5a_{label}_{}_{}",
            std::process::id(),
            id
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");
        Self(dir)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn issue_10_bfmi_mmap_roundtrip_cross_bpe_recall_and_isa_reconstruction() {
    let tok = O200kTokenizer::new();
    // Standard non-reflected CRC-64/ECMA-182 known test vector check.
    assert_eq!(crc64_ecma(b"123456789"), 0x6C40_DF5F_0B49_7347);

    // Includes BPE-boundary-straddling substrings (`ERR_0x7F3A_TIMEOUT`, CamelCase,
    // Japanese compound nouns, chemical formulas, and embedded version literals).
    let corpus = concat!(
        "Reactor-7 coolant valve telemetry raised ERR_0x7F3A_TIMEOUT during startup. ",
        "次世代非同期ランタイムはゼロコピーmmap検索でBPE境界横断クエリを高速解決する。",
        "Cathode synthesis combines LiFePO4 nanocrystals with C6H12O6 carbon precursor. ",
        "Sub-module WatchdogTimerV2 retries ERR_0x7F3A_TIMEOUT up to 3 times before trip."
    );

    let raw_facts = SentenceAtomizer.atomize(corpus);
    assert_eq!(raw_facts.len(), 4);

    let mut store = Store::new();
    let mut index = Index::new();
    ingest(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        &tok,
        corpus,
        "phase5a-pack",
        20_800,
    );

    let tmp = TempDir::new("issue10_mmap");
    let bpack_path = tmp.0.join("shard.bpack");
    let bsrc_path = tmp.0.join("shard.bsrc");
    let bfmi_path = tmp.0.join("shard.bfmi");

    write_bpack(&bpack_path, &store, &index, &tok, &BuildOptions::default()).unwrap();
    BsrcStore::write(&bsrc_path, corpus).unwrap();

    let pack = Bpack::open(&bpack_path).unwrap();
    let bsrc = BsrcStore::open(&bsrc_path).unwrap();
    let spans: Vec<(usize, usize)> = (0..pack.num_facts())
        .map(|d| pack.fact_span(d).unwrap_or((0, 0)))
        .collect();

    let written = BfmiIndex::write_to_path(&bfmi_path, bsrc.as_str(), &spans).unwrap();
    assert!(written > BFMI_HEADER_LEN);

    // Verify on-disk .bfmi header & payload CRCs against independent bitwise ECMA-182 calculation.
    let raw_bfmi_bytes = std::fs::read(&bfmi_path).unwrap();
    let bitwise_ecma182 = |data: &[u8]| -> u64 {
        let mut crc = 0u64;
        for &b in data {
            crc ^= (b as u64) << 56;
            for _ in 0..8 {
                if (crc & (1u64 << 63)) != 0 {
                    crc = (crc << 1) ^ 0x42F0_E1EB_A9EA_3693;
                } else {
                    crc <<= 1;
                }
            }
        }
        crc
    };
    let disk_pay_crc = u64::from_le_bytes(raw_bfmi_bytes[48..56].try_into().unwrap());
    let disk_hdr_crc = u64::from_le_bytes(raw_bfmi_bytes[56..64].try_into().unwrap());
    assert_eq!(disk_pay_crc, bitwise_ecma182(&raw_bfmi_bytes[64..]));
    assert_eq!(disk_hdr_crc, bitwise_ecma182(&raw_bfmi_bytes[0..56]));

    let bfmi = BfmiIndex::open(&bfmi_path).unwrap();
    assert_eq!(bfmi.header().magic, BFMI_MAGIC);
    assert_eq!(bfmi.header().sa_sample_rate, DEFAULT_SA_SAMPLE_RATE);
    assert_eq!(bfmi.header().isa_sample_rate, DEFAULT_ISA_SAMPLE_RATE);
    assert_eq!(bfmi.bsrc_text_len(), corpus.len() as u64);
    assert_eq!(bfmi.bsrc_fnv1a(), fnv1a(corpus.as_bytes()));
    assert!(bfmi.verify_bsrc(&bsrc).is_ok());

    // BPE-straddling substring queries achieve 100% exact count + locate + dense_id recall.
    let probes = [
        "0x7F3A_TIME",
        "ゼロコピーmmap検索",
        "FePO4 nanocrystals with C6H12",
        "chdogTimerV2",
        "ERR_0x7F3A_TIMEOUT",
    ];
    for probe in probes {
        let expected_positions: Vec<usize> =
            corpus.match_indices(probe).map(|(pos, _)| pos).collect();
        assert!(!expected_positions.is_empty(), "probe missing: {probe}");
        assert_eq!(bfmi.count(probe.as_bytes()), expected_positions.len());
        assert_eq!(bfmi.locate(probe.as_bytes(), 64), expected_positions);

        let dense_ids_fast = bfmi.locate_fact_dense_ids(probe, 16);
        let dense_ids = bfmi.locate_fact_dense_ids_in_bsrc(&bsrc, probe, 16).unwrap();
        assert_eq!(dense_ids_fast, dense_ids);

        let mut expected_dense: Vec<u32> = Vec::new();
        for pos in &expected_positions {
            for (d, &(s, e)) in spans.iter().enumerate() {
                if s <= *pos && *pos + probe.len() <= e && !expected_dense.contains(&(d as u32)) {
                    expected_dense.push(d as u32);
                }
            }
        }
        let mut got_sorted = dense_ids.clone();
        got_sorted.sort_unstable();
        expected_dense.sort_unstable();
        assert_eq!(got_sorted, expected_dense, "dense_id mismatch for {probe}");
    }

    // Verify sampled ISA reconstructs arbitrary UTF-8 ranges across 64-byte ISA sample boundaries.
    let reconstructed = bfmi.reconstruct_slice(0, corpus.len()).unwrap();
    assert_eq!(reconstructed, corpus.as_bytes());
}

#[test]
fn issue_10_bfmi_intra_fact_repetition_never_starves_distinct_fact_hits() {
    // Fact 0 repeats `"timeout at "` 24 times (`"timeout at ..."` sorts lexicographically BEFORE
    // `"timeout while ..."` in Fact 1, occupying the first 24 rows of the `"timeout"` BWT interval).
    let fact0 = format!("{}final.", "timeout at ".repeat(24));
    let fact1 = "Secondary node hit timeout while draining connections.";
    let corpus = format!("{fact0} {fact1}");
    let spans = [(0, fact0.len()), (fact0.len() + 1, corpus.len())];

    let tmp = TempDir::new("issue10_rep");
    let bsrc_path = tmp.0.join("rep.bsrc");
    BsrcStore::write(&bsrc_path, &corpus).unwrap();
    let bsrc = BsrcStore::open(&bsrc_path).unwrap();

    let bfmi = BfmiIndex::from_bytes(BfmiIndex::compile_to_bytes(&corpus, &spans)).unwrap();
    assert_eq!(bfmi.count(b"timeout"), 25);

    // Requesting `max_hits = 2` distinct facts must return BOTH Fact 0 and Fact 1!
    let mut fast_hits = bfmi.locate_fact_dense_ids("timeout", 2);
    let mut verified_hits = bfmi
        .locate_fact_dense_ids_in_bsrc(&bsrc, "timeout", 2)
        .unwrap();
    assert_eq!(fast_hits, verified_hits);
    fast_hits.sort_unstable();
    verified_hits.sort_unstable();
    assert_eq!(fast_hits, vec![0, 1]);

    // Meanwhile `locate_interval_dense_ids` preserves its explicit `max_row_probes` cap.
    let (sp, ep) = bfmi.search_interval(b"timeout");
    assert_eq!(ep - sp, 25);
    let capped_4_rows = bfmi.locate_interval_dense_ids(sp, ep, "timeout".len(), 4);
    assert_eq!(capped_4_rows, vec![0]);
    let full_25_rows = bfmi.locate_interval_dense_ids(sp, ep, "timeout".len(), 25);
    assert_eq!(full_25_rows, vec![0, 1]);
}

#[test]
fn issue_10_bfmi_detects_bsrc_fnv1a_mismatch_and_allows_wand_fallback() {
    let tok = O200kTokenizer::new();
    let v1_source = "Primary database endpoint db-prod-01 listens on port 5432.";
    let v2_source = concat!(
        "Primary database endpoint db-prod-02 listens on port 6432. ",
        "Secondary cache node redis-01 listens on port 6379."
    );

    let mut store = Store::new();
    let mut index = Index::new();
    ingest(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        &tok,
        v2_source,
        "db-pack",
        20_801,
    );

    let tmp = TempDir::new("issue10_mismatch");
    let bpack_path = tmp.0.join("db.bpack");
    let bsrc_path = tmp.0.join("db.bsrc");

    write_bpack(&bpack_path, &store, &index, &tok, &BuildOptions::default()).unwrap();
    BsrcStore::write(&bsrc_path, v2_source).unwrap();

    // Stale .bfmi compiled from v1_source paired with updated v2 .bsrc/.bpack:
    let stale_bfmi = BfmiIndex::from_bytes(BfmiIndex::compile_to_bytes(
        v1_source,
        &[(0, v1_source.len())],
    ))
    .unwrap();
    let live_bsrc = BsrcStore::open(&bsrc_path).unwrap();
    let live_pack = Bpack::open(&bpack_path).unwrap();

    let err = stale_bfmi
        .locate_fact_dense_ids_in_bsrc(&live_bsrc, "db-prod", 8)
        .expect_err("must detect stale .bfmi vs updated .bsrc");
    assert!(matches!(err, BfmiError::BsrcGenerationMismatch { .. }));

    // Graceful fallback to token-space Block-Max WAND succeeds without panic.
    let q_tokens = tok.encode_text("Primary database endpoint port 6432");
    let (wand_hits, _) = live_pack.search_block_max_wand(&q_tokens, None, None, 4);
    assert!(!wand_hits.is_empty());
    let top_excerpt = live_pack
        .verbatim_excerpt(wand_hits[0].dense_id, live_bsrc.as_str())
        .unwrap();
    assert!(top_excerpt.contains("db-prod-02") && top_excerpt.contains("6432"));
}

#[test]
fn issue_11_bwt_mem_multilingual_arabic_thai_japanese_rust_chem_sub_millisecond() {
    use babelea::atomize::bwt_mem::{
        extract_bwt_mems, fuse_wand_and_bwt_mem_hits, query_bwt_mem_surprisal,
        rank_dense_ids_bwt_mem, BwtMemConfig,
    };

    // Mixed script corpus with zero spaces in JA/TH, RTL Arabic morphology, Rust generics, and chemical stoichiometry:
    let facts_list = [
        "京都大学の触媒研究班はLiFePO4正極とNa3V2(PO4)3固体電解質の界面抵抗を0.42Ωcm2に低減した。",
        "تعتمد خوارزمية الضغط الكمومي في مختبر الرياض على مصفوفة التحويل المويجي بدون تجزئة معجمية.",
        "ระบบค้นหาข้อมูลความเร็วสูงของกรุงเทพใช้โครงสร้างดัชนีหน่วยความจำร่วมโดยไม่ต้องตัดคำภาษาไทย",
        "impl<'a, T: Send + Sync> LockFreeRing<'a, T> { pub fn try_enqueue_SpinWait(&self, item: T) -> Result<(), RingFullError> { Ok(()) } }",
        " Hydrothermal synthesis of CsPbBr3 perovskite quantum dots yields photoluminescence at 518.4 nm under argon purge.",
        "Generic background telemetry heartbeat logged status OK across 128 worker nodes.",
    ];

    let mut corpus = String::new();
    let mut spans = Vec::with_capacity(facts_list.len());
    for stmt in &facts_list {
        if !corpus.is_empty() {
            corpus.push('\n');
        }
        let s = corpus.len();
        corpus.push_str(stmt);
        let e = corpus.len();
        spans.push((s, e));
    }

    let bfmi = BfmiIndex::from_bytes(BfmiIndex::compile_to_bytes(&corpus, &spans)).unwrap();
    let cfg = BwtMemConfig::default();

    let test_queries: &[(&str, u32)] = &[
        ("Na3V2(PO4)3固体電解質の界面抵抗", 0),
        ("مصفوفة التحويل المويجي بدون تجزئة", 1),
        ("โครงสร้างดัชนีหน่วยความจำร่วมโดยไม่ต้องตัดคำ", 2),
        ("LockFreeRing::try_enqueue_SpinWait RingFullError", 3),
        ("CsPbBr3 perovskite 518.4 nm", 4),
    ];

    for &(query, expected_dense_id) in test_queries {
        let mems = extract_bwt_mems(&bfmi, query, &cfg);
        assert!(!mems.is_empty(), "expected MEMs for {query}");
        // Verify strict maximality: no MEM byte_range may contain another MEM byte_range.
        for (idx_a, a) in mems.iter().enumerate() {
            assert_eq!(a.corpus_freq, a.ep - a.sp + 1);
            for (idx_b, b) in mems.iter().enumerate() {
                if idx_a != idx_b {
                    assert!(
                        !(a.byte_range.0 <= b.byte_range.0 && b.byte_range.1 <= a.byte_range.1),
                        "non-maximal MEM leaked: {:?} contains {:?}",
                        a.byte_range,
                        b.byte_range
                    );
                }
            }
        }
        assert!(query_bwt_mem_surprisal(&bfmi, query, &cfg) > 10.0);

        let hits = rank_dense_ids_bwt_mem(&bfmi, query, &cfg, 5);
        assert!(!hits.is_empty(), "no ranked hits for {query}");
        assert_eq!(
            hits[0].dense_id, expected_dense_id,
            "wrong top dense_id for {query}: {hits:?}"
        );
    }

    // Measure best-of-5 single-query ranking latency (eliminating scheduler spikes on shared CI/VM).
    let mut best_avg_us = f64::MAX;
    for _ in 0..5 {
        let t0 = std::time::Instant::now();
        for &(query, expected_dense_id) in test_queries {
            let hits = rank_dense_ids_bwt_mem(&bfmi, query, &cfg, 5);
            assert_eq!(hits[0].dense_id, expected_dense_id);
        }
        let avg_us = t0.elapsed().as_micros() as f64 / (test_queries.len() as f64);
        if avg_us < best_avg_us {
            best_avg_us = avg_us;
        }
    }
    assert!(
        best_avg_us < 1_000.0,
        "expected < 1000 us per query, measured {best_avg_us:.1} us"
    );

    // Verify WAND + BWT-MEM score fusion promotes exact BPE-straddling identifier hit.
    let wand_stub = [
        babelea::bpack::BpackHit {
            dense_id: 5,
            fact_id: 105,
            score: 4.0,
        },
        babelea::bpack::BpackHit {
            dense_id: 3,
            fact_id: 103,
            score: 3.6,
        },
    ];
    let rust_mem_hits = rank_dense_ids_bwt_mem(&bfmi, "enqueue_SpinWait", &cfg, 4);
    let fused = fuse_wand_and_bwt_mem_hits(&wand_stub, &rust_mem_hits, 0.75, 4);
    assert_eq!(fused[0].0, 3);
}

#[test]
fn issue_11_bwt_mem_fact_level_maximality_survives_whitespace_cross_fact_and_nonfact_quotes() {
    use babelea::atomize::bwt_mem::{rank_dense_ids_bwt_mem, BwtMemConfig};

    // 1. Devin exact reproducer: SentenceAtomizer trims inter-fact whitespace out of fact spans.
    let corpus = "Alice likes tea. Bob works hard! Carol studies rust.";
    let raw_facts = SentenceAtomizer.atomize(corpus);
    assert_eq!(raw_facts.len(), 3);
    let spans: Vec<(usize, usize)> = raw_facts.iter().map(|f| f.source_span).collect();
    let bfmi = BfmiIndex::from_bytes(BfmiIndex::compile_to_bytes(corpus, &spans)).unwrap();
    let cfg = BwtMemConfig::default();

    // Leading/trailing whitespace copied from raw source must NOT wipe out single-fact recall.
    let clean_bob = rank_dense_ids_bwt_mem(&bfmi, "Bob works hard!", &cfg, 5);
    let lead_ws_bob = rank_dense_ids_bwt_mem(&bfmi, " Bob works hard!", &cfg, 5);
    let both_ws_bob = rank_dense_ids_bwt_mem(&bfmi, " Bob works hard! ", &cfg, 5);
    assert_eq!(clean_bob.len(), 1);
    assert_eq!(clean_bob[0].dense_id, 1);
    assert_eq!(lead_ws_bob, clean_bob);
    assert_eq!(both_ws_bob, clean_bob);

    // Multi-fact quote spanning across Fact 0 and Fact 1 must recall BOTH facts without dropping either,
    // and each fact must score strictly its own maximal in-fact match (zero double-counting).
    let cross_hits = rank_dense_ids_bwt_mem(&bfmi, "Alice likes tea. Bob works hard!", &cfg, 5);
    let hit_ids: Vec<u32> = cross_hits.iter().map(|h| h.dense_id).collect();
    assert!(hit_ids.contains(&0) && hit_ids.contains(&1), "cross_hits = {cross_hits:?}");
    let bob_in_cross = cross_hits.iter().find(|h| h.dense_id == 1).unwrap();
    assert_eq!(bob_in_cross.matched_mems, 1);
    assert_eq!(bob_in_cross.matched_chars, "Bob works hard!".chars().count());

    // 2. Adversarial cross-boundary partial shadow: `"Hi. Bob!\nBob"` where `" Bob"` occurs ONLY
    // across the inter-fact space before Fact 1, while Fact 2 (`"Bob"`) is preceded by `'\n'`.
    let shadow_corpus = "Hi. Bob!\nBob";
    let shadow_facts = SentenceAtomizer.atomize(shadow_corpus);
    assert_eq!(shadow_facts.len(), 3);
    let shadow_spans: Vec<(usize, usize)> = shadow_facts.iter().map(|f| f.source_span).collect();
    let shadow_bfmi =
        BfmiIndex::from_bytes(BfmiIndex::compile_to_bytes(shadow_corpus, &shadow_spans)).unwrap();
    let shadow_cfg = BwtMemConfig {
        tau: 0.0,
        ..BwtMemConfig::default()
    };
    let shadow_hits = rank_dense_ids_bwt_mem(&shadow_bfmi, " Bob", &shadow_cfg, 5);
    let mut shadow_ids: Vec<u32> = shadow_hits.iter().map(|h| h.dense_id).collect();
    shadow_ids.sort_unstable();
    assert_eq!(shadow_ids, vec![1, 2], "must recall both Bob! and Bob: {shadow_hits:?}");

    // 3. Adversarial unindexed header region in .bsrc: `"## Reactor Policy\n"` is outside `spans`,
    // while Fact 0 (`"Reactor Policy applies strictly."`) is inside `spans`.
    let hdr_doc = "## Reactor Policy\nReactor Policy applies strictly.";
    let f0_start = hdr_doc.find("Reactor Policy applies").unwrap();
    let hdr_bfmi = BfmiIndex::from_bytes(BfmiIndex::compile_to_bytes(
        hdr_doc,
        &[(f0_start, hdr_doc.len())],
    ))
    .unwrap();
    let hdr_hits = rank_dense_ids_bwt_mem(&hdr_bfmi, "## Reactor Policy\n", &cfg, 5);
    assert_eq!(hdr_hits.len(), 1);
    assert_eq!(hdr_hits[0].dense_id, 0);
}

#[test]
fn issue_12_tag_span_scope_16b_multilingual_guards_and_kway_merge_compat() {
    use babelea::atomize::span_scope::{
        decode_scope_record_at, decode_scope_section, encode_scope_section,
        extract_span_scopes_batch, remap_raw_scope_sections_for_merge,
        remap_scope_records_for_merge, SpanScopeRecord, MAX_GUARD_SPAN_BYTES, SCOPE_CONDITIONAL,
        SCOPE_DEPRECATED, SCOPE_NEGATED, SCOPE_TEMPORAL_BOUND, TAG_SPAN_SCOPE,
    };

    assert_eq!(TAG_SPAN_SCOPE, 15);
    assert_eq!(std::mem::size_of::<SpanScopeRecord>(), 16);

    let doc = concat!(
        "## Reactor-7 Thermal Interlock Policy\n",
        "Unless emergency maintenance override is engaged prior to 2027-01, operators must never bypass sensor T-409.\n",
        "### 日本語運用規定\n",
        "ただし緊急冷却モードを除く通常運転時は2026年以前のプロトコルを使用してはならない。\n",
        "Legacy v1 telemetry frames are deprecated except when replaying historical archives."
    );

    let s0_start = doc.find("Unless emergency").unwrap();
    let s0_end = doc[s0_start..].find('\n').unwrap() + s0_start;
    let s1_start = doc.find("ただし緊急").unwrap();
    let s1_end = doc[s1_start..].find('\n').unwrap() + s1_start;
    let s2_start = doc.find("Legacy v1").unwrap();
    let s2_end = doc.len();

    let spans = [(s0_start, s0_end), (s1_start, s1_end), (s2_start, s2_end)];
    let records = extract_span_scopes_batch(doc, &spans, None);
    assert_eq!(records.len(), 3);

    // Record 0: EN conditional + temporal + negated under "Reactor-7 Thermal Interlock Policy".
    let r0 = records[0];
    assert_ne!(r0.scope_flags & SCOPE_CONDITIONAL, 0);
    assert_ne!(r0.scope_flags & SCOPE_TEMPORAL_BOUND, 0);
    assert_ne!(r0.scope_flags & SCOPE_NEGATED, 0);
    let h0 = r0.heading_span(s0_start).unwrap();
    assert_eq!(&doc[h0.0..h0.1], "Reactor-7 Thermal Interlock Policy");
    let g0 = r0.guard_span(spans[0]).unwrap();
    assert!(doc.is_char_boundary(g0.0) && doc.is_char_boundary(g0.1));
    assert!(!doc[g0.0..g0.1].is_empty());
    assert!(
        g0.1 - g0.0 <= MAX_GUARD_SPAN_BYTES,
        "guard span exceeded 96B: {}",
        g0.1 - g0.0
    );

    // Record 1: JA conditional (`ただし`, `除く`) + temporal (`以前`) + negated (`してはならない`) under "日本語運用規定".
    // Because `"ただし"` (byte 0) through `"してはならない"` (byte 118) spans 118B > 96B in one unpunctuated
    // clause, `guard_span` MUST return `None` (never violating the <= 96B contract) while signaling
    // `requires_full_span_guard_fallback()` and preserving all mandatory scope_flags!
    let r1 = records[1];
    assert_ne!(r1.scope_flags & SCOPE_CONDITIONAL, 0);
    assert_ne!(r1.scope_flags & SCOPE_TEMPORAL_BOUND, 0);
    assert_ne!(r1.scope_flags & SCOPE_NEGATED, 0);
    let h1 = r1.heading_span(s1_start).unwrap();
    assert_eq!(&doc[h1.0..h1.1], "日本語運用規定");
    assert_eq!(r1.guard_span(spans[1]), None);
    assert!(r1.requires_full_span_guard_fallback());
    let fb1 = r1.effective_guard_or_full_span(spans[1]).unwrap();
    assert_eq!(fb1, spans[1]);
    assert!(doc.is_char_boundary(fb1.0) && doc.is_char_boundary(fb1.1));

    // Record 2: Deprecated + conditional (`except when`).
    let r2 = records[2];
    assert_ne!(r2.scope_flags & SCOPE_DEPRECATED, 0);
    assert_ne!(r2.scope_flags & SCOPE_CONDITIONAL, 0);

    // Legacy v1/v2 backward compatibility: empty TAG_SPAN_SCOPE slice decodes cleanly.
    assert!(decode_scope_section(&[]).unwrap().is_empty());
    assert_eq!(decode_scope_record_at(&[], 0), None);

    // K-way merge permutation across Shard 0 (has TAG_SPAN_SCOPE) and Shard 1 (legacy v2 without TAG_SPAN_SCOPE):
    let shard0_bytes = encode_scope_section(&records);
    let shard1_bytes: &[u8] = &[];
    let merge_plan = [(0usize, 2u32), (1usize, 0u32), (0usize, 0u32), (0usize, 1u32)];

    let remapped_structs =
        remap_scope_records_for_merge(&[&records, &[]], &merge_plan);
    let remapped_raw =
        remap_raw_scope_sections_for_merge(&[&shard0_bytes, shard1_bytes], &merge_plan);
    assert_eq!(encode_scope_section(&remapped_structs), remapped_raw);
    assert_eq!(
        remapped_structs,
        vec![r2, SpanScopeRecord::default(), r0, r1]
    );
}

#[test]
fn issue_12_bpack_write_open_and_merge_persists_and_remaps_tag_span_scope() {
    use babelea::atomize::span_scope::{
        SpanScopeRecord, MAX_GUARD_SPAN_BYTES, SCOPE_CONDITIONAL, SCOPE_DEPRECATED, SCOPE_NEGATED,
        SCOPE_TEMPORAL_BOUND, SPAN_SCOPE_RECORD_BYTES,
    };
    use babelea::bpack::{
        merge_bpacks, write_bpack, write_bpack_v1, write_bpack_with_source, BpackView, Tombstone,
    };

    let tok = O200kTokenizer::new();
    let doc_a = concat!(
        "## Reactor-7 Thermal Interlock Policy\n",
        "Unless emergency maintenance override is engaged prior to 2027-01, operators must never bypass sensor T-409.\n",
        "Legacy v1 telemetry frames are deprecated except when replaying historical archives."
    );

    let mut store_a = Store::new();
    let mut index_a = Index::new();
    ingest(
        &mut store_a,
        &mut index_a,
        &SentenceAtomizer,
        &tok,
        doc_a,
        "pack-a",
        20_810,
    );

    let tmp = TempDir::new("issue12_bpack_tag15");
    let p_export = tmp.0.join("export_v2.bpack");
    let p_with_src = tmp.0.join("with_src_v2.bpack");
    let p_v1 = tmp.0.join("legacy_v1.bpack");
    let p_merged = tmp.0.join("merged_v2.bpack");

    // 1. Standard `write_bpack` (`babelea export` path) writes TAG_SPAN_SCOPE (tag 15) automatically.
    write_bpack(&p_export, &store_a, &index_a, &tok, &BuildOptions::default()).unwrap();
    write_bpack_with_source(
        &p_with_src,
        &store_a,
        &index_a,
        &tok,
        &BuildOptions::default(),
        doc_a,
    )
    .unwrap();

    // Measure < 50us mmap cold-open latency on TAG_SPAN_SCOPE-enabled v2 pack (best of 5 runs).
    let mut best_open_us = u128::MAX;
    for _ in 0..5 {
        let t0 = std::time::Instant::now();
        let opened = BpackView::open(&p_export).unwrap();
        let us = t0.elapsed().as_micros();
        assert!(opened.has_span_scope());
        if us < best_open_us {
            best_open_us = us;
        }
    }
    assert!(
        best_open_us < 50,
        "expected < 50 us mmap open latency, got {best_open_us} us"
    );

    let pack_export = Bpack::open(&p_export).unwrap();
    let pack_src = Bpack::open(&p_with_src).unwrap();
    pack_export.verify_integrity().unwrap();
    pack_src.verify_integrity().unwrap();
    assert!(pack_export.has_span_scope());
    assert_eq!(
        pack_export.raw_span_scope_slice().len(),
        pack_export.num_facts() as usize * SPAN_SCOPE_RECORD_BYTES
    );

    // Find the conditional/negated interlock fact and verify both `write_bpack` and `write_bpack_with_source`
    // persisted its parent heading + <= 96B guard span + scope flags in TAG_SPAN_SCOPE.
    let mut interlock_dense = None;
    let mut deprec_dense = None;
    for d in 0..pack_export.num_facts() {
        let excerpt = pack_export.verbatim_excerpt(d, doc_a).unwrap();
        let rec_exp = pack_export.fact_span_scope(d).unwrap();
        let rec_src = pack_src.fact_span_scope(d).unwrap();
        assert_eq!(rec_exp, rec_src);
        if let Some(g) = rec_exp.guard_span(pack_export.fact_span(d).unwrap()) {
            assert!(g.1 - g.0 <= MAX_GUARD_SPAN_BYTES);
        }
        if excerpt.starts_with("Unless emergency") {
            interlock_dense = Some((d, rec_exp));
            assert_ne!(
                rec_exp.scope_flags & (SCOPE_CONDITIONAL | SCOPE_TEMPORAL_BOUND | SCOPE_NEGATED),
                0
            );
            let f_span = pack_export.fact_span(d).unwrap();
            let h_span = rec_exp.heading_span(f_span.0).unwrap();
            assert_eq!(&doc_a[h_span.0..h_span.1], "Reactor-7 Thermal Interlock Policy");
        } else if excerpt.starts_with("Legacy v1") {
            deprec_dense = Some((d, rec_exp));
            assert_ne!(rec_exp.scope_flags & (SCOPE_DEPRECATED | SCOPE_CONDITIONAL), 0);
        }
    }
    let (interlock_d, interlock_rec) = interlock_dense.expect("interlock fact present");
    let (deprec_d, _deprec_rec) = deprec_dense.expect("deprecated fact present");

    // 2. Legacy v1 shard lacks TAG_SPAN_SCOPE; merging (v1 + tombstoned v2) must remap surviving
    // TAG_SPAN_SCOPE records accurately and fill SpanScopeRecord::default() for the legacy v1 fact.
    let mut store_v1 = Store::new();
    let mut index_v1 = Index::new();
    ingest(
        &mut store_v1,
        &mut index_v1,
        &SentenceAtomizer,
        &tok,
        "Plain baseline coolant flow settles at 120 L/min.",
        "pack-legacy-v1",
        20_811,
    );
    write_bpack_v1(&p_v1, &store_v1, &index_v1, &tok, &BuildOptions::default()).unwrap();
    let pack_v1 = Bpack::open(&p_v1).unwrap();
    assert!(!pack_v1.has_span_scope());
    assert_eq!(pack_v1.fact_span_scope(0), None);
    assert_eq!(pack_v1.fact_span_scope_or_default(0), SpanScopeRecord::default());

    let mut tomb_a = Tombstone::new(pack_export.num_facts());
    tomb_a.mark_dead(deprec_d);

    merge_bpacks(
        &[(&pack_v1, None), (&pack_export, Some(&tomb_a))],
        &p_merged,
        &BuildOptions::default(),
    )
    .unwrap();

    let merged = Bpack::open(&p_merged).unwrap();
    merged.verify_integrity().unwrap();
    assert!(merged.has_span_scope());
    assert_eq!(
        merged.raw_span_scope_slice().len(),
        merged.num_facts() as usize * SPAN_SCOPE_RECORD_BYTES
    );
    assert_eq!(
        merged.num_facts(),
        pack_v1.num_facts() + pack_export.num_facts() - 1
    );

    let interlock_fact_id = pack_export.fact_meta_v2(interlock_d).unwrap().fact_id_hash;
    let v1_fact_id = pack_v1.fact_meta_v2(0).unwrap().fact_id_hash;
    let mut saw_interlock = false;
    let mut saw_v1 = false;
    for md in 0..merged.num_facts() {
        let fh = merged.fact_meta_v2(md).unwrap().fact_id_hash;
        let m_rec = merged.fact_span_scope(md).unwrap();
        if fh == interlock_fact_id {
            assert_eq!(m_rec, interlock_rec);
            saw_interlock = true;
        } else if fh == v1_fact_id {
            assert_eq!(m_rec, SpanScopeRecord::default());
            saw_v1 = true;
        }
    }
    assert!(saw_interlock && saw_v1);
}

#[test]
fn issue_13_discontiguous_verbatim_projection_over_150_tokens_zero_guard_drop() {
    use babelea::atomize::span_scope::{
        extract_span_scope, SCOPE_CONDITIONAL, SCOPE_NEGATED, SCOPE_TEMPORAL_BOUND,
    };
    use babelea::atomize::verbatim_proj::{
        project_discontiguous_verbatim, DISCONTIGUOUS_JOINER,
    };

    let tok = O200kTokenizer::new();

    // Case 1: >150-token English conditional/negated/temporal specification with front guard + tail core.
    let long_en_stmt = concat!(
        "Unless emergency containment override latch L-77 is manually engaged prior to 2027-03-01, ",
        "primary molten-salt circulation loop P-12 must never disable neutron flux trip relay R-804, ",
        "even while secondary heat-exchanger telemetry collectors, ultrasonic flow-meter multiplexers, ",
        "redundant thermocouple calibration sweeps, axial vibration spectrum analyzers, ",
        "graphite moderator creep monitors, off-gas krypton scintillation counters, ",
        "auxiliary freeze-valve current regulators, harmonic power-factor compensators, ",
        "distributed Modbus-TCP diagnostic ring buffers, asynchronous audit ring writers, ",
        "periodic hash-chain checkpoint verifiers, Hastelloy-N corrosion coupon impedance analyzers, ",
        "helium cover-gas mass-flow controllers, primary pump shaft orbit proximity probes, ",
        "emergency drain-tank freeze-plug heaters, and tertiary containment sump leakage detectors ",
        "continuously record 250 Hz diagnostic frames across sixteen isolated instrument cabinets, ",
        "maintaining nominal core outlet temperature at 648.5 C with 0.03 MPa loop pressure."
    );

    // Case 2: >150-token English sentence with TAIL-positioned negation/exception guard + front/mid core.
    let tail_guard_stmt = concat!(
        "Autonomous geo-replicated consensus coordinator RaftGrid-9 commits cross-region state snapshots ",
        "at 99.995% durability with p99 commit latency of 4.18 ms across Tokyo, Frankfurt, and Virginia ",
        "availability zones while background compaction workers, bloom-filter rebuild threads, ",
        "erasure-coded segment scrubbers, adaptive congestion window estimators, TLS session ticket rotators, ",
        "incremental Merkle tree verifiers, gossip heartbeat coalescers, write-ahead log segment preallocators, ",
        "snapshot streaming throttlers, read-index batch multiplexers, deterministic lease-clock drift monitors, ",
        "asymmetric network partition probes, CRC64 page checksum scrubbers, dynamic quorum weight balancers, ",
        "cross-rack RDMA ring allocators, and asynchronous follower catch-up replication pipelines ",
        "operate concurrently on NVMe storage pools, ",
        "except when split-brain quorum fencing is triggered or witness lease renewal fails."
    );

    // Case 3: >150-token Japanese conditional/prohibition policy sentence.
    let long_ja_stmt = concat!(
        "ただし緊急縮退運転モードが発令された2026年以前の旧型制御基板を除く通常稼働環境においては、",
        "高圧水素供給バルブV-302の自動遮断インターロックを決して解除してはならないものとし、",
        "付随する配管歪みゲージの周期サンプリング処理や赤外線分光リーク監視テレメトリの集約キュー、",
        "多段コンプレッサ軸受温度の移動平均フィルタ、冗長系CANバス通信フレームの巡回冗長検査ログ、",
        "蓄圧タンク圧力脈動の高速フーリエ変換スペクトル記録、冷却水導電率センサの自動ゼロ点補正処理、",
        "非常用バッテリセル電圧バランサの診断パケット送信、液体窒素予冷熱交換器の差圧トレンド収集、",
        "防爆エリア内水素濃度触媒センサの二重化投票ロジック検証、および遠隔監視コンソール向け暗号化監査証跡の非同期書込が",
        "毎秒500フレームで並列実行されている状況下であっても定格供給圧力は70.2MPaに厳密制御される。"
    );

    let full_doc = format!(
        "## Section 4.1 Molten-Salt Loop Safety\n{long_en_stmt}\n\
         ## Section 5.3 Distributed Consensus SLA\n{tail_guard_stmt}\n\
         ## 第8条 水素供給インターロック規定\n{long_ja_stmt}"
    );

    let en1_s = full_doc.find(long_en_stmt).unwrap();
    let en1_span = (en1_s, en1_s + long_en_stmt.len());
    let en2_s = full_doc.find(tail_guard_stmt).unwrap();
    let en2_span = (en2_s, en2_s + tail_guard_stmt.len());
    let ja_s = full_doc.find(long_ja_stmt).unwrap();
    let ja_span = (ja_s, ja_s + long_ja_stmt.len());

    // Confirm all three source sentences exceed 150 BPE tokens in o200k_base.
    assert!(
        tok.encode_text(long_en_stmt).len() > 150,
        "en1 tokens = {}",
        tok.encode_text(long_en_stmt).len()
    );
    assert!(
        tok.encode_text(tail_guard_stmt).len() > 150,
        "en2 tokens = {}",
        tok.encode_text(tail_guard_stmt).len()
    );
    assert!(
        tok.encode_text(long_ja_stmt).len() > 150,
        "ja tokens = {}",
        tok.encode_text(long_ja_stmt).len()
    );

    let tmp = TempDir::new("issue13_vproj");
    let bsrc_path = tmp.0.join("long_policy.bsrc");
    BsrcStore::write(&bsrc_path, &full_doc).unwrap();
    let bsrc = BsrcStore::open(&bsrc_path).unwrap();

    // Verify budgets across 35..=50 tokens preserve 100% of mandatory guards (0.0% drop rate)
    // and 100% verbatim `.bsrc` slice fidelity.
    for budget in [35usize, 42, 50] {
        // --- Case 1 ---
        let scope1 = extract_span_scope(&full_doc, en1_span, None);
        assert_ne!(scope1.scope_flags & SCOPE_CONDITIONAL, 0);
        assert_ne!(scope1.scope_flags & SCOPE_NEGATED, 0);
        assert_ne!(scope1.scope_flags & SCOPE_TEMPORAL_BOUND, 0);

        let q1 = tok.encode_text("nominal core outlet temperature 648.5 C");
        let p1 =
            project_discontiguous_verbatim(&bsrc, en1_span, &scope1, &q1, &tok, budget).unwrap();
        let p1_toks = tok.encode_text(&p1).len();
        assert!(p1_toks <= budget, "Case 1 exceeded {budget}: {p1_toks} ({p1})");
        // EVERY mandatory guard clause (Clause 1 `Unless` + `prior to` AND Clause 2 `never`) must survive!
        assert!(
            p1.contains("Unless"),
            "Case 1 dropped conditional guard at budget {budget}: {p1}"
        );
        assert!(
            p1.contains("prior to"),
            "Case 1 dropped temporal bound at budget {budget}: {p1}"
        );
        assert!(
            p1.contains("never"),
            "Case 1 dropped prohibition guard at budget {budget}: {p1}"
        );
        assert!(
            p1.contains("648.5 C"),
            "Case 1 missed queried core at budget {budget}: {p1}"
        );
        for seg in p1.split(DISCONTIGUOUS_JOINER) {
            assert!(
                full_doc.contains(seg),
                "Case 1 non-verbatim segment: {seg:?}"
            );
        }

        // --- Case 2 ---
        let scope2 = extract_span_scope(&full_doc, en2_span, None);
        assert_ne!(scope2.scope_flags & SCOPE_CONDITIONAL, 0);
        let q2 = tok.encode_text("p99 commit latency 4.18 ms");
        let p2 =
            project_discontiguous_verbatim(&bsrc, en2_span, &scope2, &q2, &tok, budget).unwrap();
        let p2_toks = tok.encode_text(&p2).len();
        assert!(p2_toks <= budget, "Case 2 exceeded {budget}: {p2_toks} ({p2})");
        assert!(
            p2.contains("except when"),
            "Case 2 dropped tail conditional guard at budget {budget}: {p2}"
        );
        assert!(
            p2.contains("4.18 ms"),
            "Case 2 missed queried core at budget {budget}: {p2}"
        );
        for seg in p2.split(DISCONTIGUOUS_JOINER) {
            assert!(
                full_doc.contains(seg),
                "Case 2 non-verbatim segment: {seg:?}"
            );
        }

        // --- Case 3 ---
        let scope3 = extract_span_scope(&full_doc, ja_span, None);
        assert_ne!(scope3.scope_flags & (SCOPE_NEGATED | SCOPE_CONDITIONAL), 0);
        let q3 = tok.encode_text("定格供給圧力 70.2MPa");
        let p3 =
            project_discontiguous_verbatim(&bsrc, ja_span, &scope3, &q3, &tok, budget).unwrap();
        let p3_toks = tok.encode_text(&p3).len();
        assert!(p3_toks <= budget, "Case 3 exceeded {budget}: {p3_toks} ({p3})");
        // EVERY Japanese mandatory guard clause (`ただし`, `以前`, `除く`, AND `してはならない`) must survive!
        assert!(
            p3.contains("ただし") && p3.contains("除く"),
            "Case 3 dropped Japanese conditional guard at budget {budget}: {p3}"
        );
        assert!(
            p3.contains("以前"),
            "Case 3 dropped Japanese temporal bound at budget {budget}: {p3}"
        );
        assert!(
            p3.contains("してはならない"),
            "Case 3 dropped Japanese prohibition guard at budget {budget}: {p3}"
        );
        assert!(
            p3.contains("70.2MPa"),
            "Case 3 missed Japanese queried core at budget {budget}: {p3}"
        );
        for seg in p3.split(DISCONTIGUOUS_JOINER) {
            assert!(
                full_doc.contains(seg),
                "Case 3 non-verbatim segment: {seg:?}"
            );
        }
    }
}

#[test]
fn issue_13_multi_prohibition_unpunctuated_fallback_and_fail_closed() {
    use babelea::atomize::span_scope::extract_span_scope;
    use babelea::atomize::verbatim_proj::{
        project_discontiguous_verbatim, DISCONTIGUOUS_JOINER,
    };

    let tok = O200kTokenizer::new();

    // 1. Two separate prohibition clauses (`must not` + `must never`) + >150-token filler + tail metric.
    let double_neg = concat!(
        "Operators must not open relief valve V-101, ",
        "and field technicians must never disable emergency trip relay R-804, ",
        "even while background ultrasonic flow multiplexers, redundant thermocouple calibration sweeps, ",
        "axial vibration spectrum analyzers, graphite moderator creep monitors, off-gas scintillation counters, ",
        "auxiliary freeze-valve current regulators, harmonic power-factor compensators, ",
        "distributed Modbus-TCP diagnostic ring buffers, asynchronous audit ring writers, ",
        "periodic hash-chain checkpoint verifiers, Hastelloy-N corrosion coupon impedance analyzers, ",
        "helium cover-gas mass-flow controllers, primary pump shaft orbit proximity probes, ",
        "and tertiary containment sump leakage detectors record 250 Hz diagnostic frames across sixteen cabinets, ",
        "maintaining nominal core outlet temperature at 648.5 C."
    );

    // 2. Completely unpunctuated (>150-token, zero commas `、`) Japanese sentence where
    // `SpanScopeRecord::requires_full_span_guard_fallback()` is true (`guard_span == None`).
    let unpunct_ja = concat!(
        "ただし緊急縮退運転モードが発令された2026年以前の旧型制御基板を除く通常稼働環境下において",
        "付随する配管歪みゲージの周期サンプリング処理や赤外線分光リーク監視テレメトリの集約キューおよび",
        "多段コンプレッサ軸受温度の移動平均フィルタならびに冗長系CANバス通信フレームの巡回冗長検査ログと",
        "蓄圧タンク圧力脈動の高速フーリエ変換スペクトル記録と冷却水導電率センサの自動ゼロ点補正処理と",
        "非常用バッテリセル電圧バランサの診断パケット送信と液体窒素予冷熱交換器の差圧トレンド収集が",
        "並列実行中であっても高圧水素バルブV-302は決して解除してはならない上に定格圧力は70.2MPaに制御される。"
    );

    // 3. Short statement that already fits in budget while `[long heading + statement]` exceeds budget.
    let short_stmt = "Unless override key K-1 is active, valve V-9 must never open.";

    let doc = format!(
        "## Section 9.1 Multi-Clause Safety Prohibitions\n{double_neg}\n         ## 第12条 無句読点長文インターロック規定\n{unpunct_ja}\n         ## Comprehensive Long Cryogenic Sub-Assembly Operational Safety Architecture Heading\n{short_stmt}"
    );

    let tmp = TempDir::new("issue13_adv");
    let bsrc_path = tmp.0.join("adv.bsrc");
    BsrcStore::write(&bsrc_path, &doc).unwrap();
    let bsrc = BsrcStore::open(&bsrc_path).unwrap();

    // Verify 1: Double prohibition preserves BOTH clauses + tail metric, and fails closed at tiny budget.
    let dn_s = doc.find(double_neg).unwrap();
    let dn_span = (dn_s, dn_s + double_neg.len());
    let dn_scope = extract_span_scope(&doc, dn_span, None);
    let q_temp = tok.encode_text("nominal core outlet temperature 648.5 C");
    let p_dn = project_discontiguous_verbatim(&bsrc, dn_span, &dn_scope, &q_temp, &tok, 38).unwrap();
    assert!(tok.encode_text(&p_dn).len() <= 38);
    assert!(p_dn.contains("not"), "dropped first prohibition: {p_dn}");
    assert!(p_dn.contains("never"), "dropped second prohibition: {p_dn}");
    assert!(p_dn.contains("648.5 C"), "dropped queried core: {p_dn}");
    for seg in p_dn.split(DISCONTIGUOUS_JOINER) {
        assert!(doc.contains(seg));
    }
    assert_eq!(
        project_discontiguous_verbatim(&bsrc, dn_span, &dn_scope, &q_temp, &tok, 3),
        None,
        "must fail closed when budget cannot fit all mandatory guard clauses"
    );

    // Verify 2: Unpunctuated >96B Japanese fallback (`guard_span == None`) preserves all dispersed markers + core.
    let uj_s = doc.find(unpunct_ja).unwrap();
    let uj_span = (uj_s, uj_s + unpunct_ja.len());
    let uj_scope = extract_span_scope(&doc, uj_span, None);
    assert!(uj_scope.requires_full_span_guard_fallback());
    assert_eq!(uj_scope.guard_span(uj_span), None);
    let q_ja = tok.encode_text("定格圧力 70.2MPa");
    let p_uj = project_discontiguous_verbatim(&bsrc, uj_span, &uj_scope, &q_ja, &tok, 42).unwrap();
    assert!(tok.encode_text(&p_uj).len() <= 42);
    assert!(p_uj.contains("ただし") && p_uj.contains("以前") && p_uj.contains("除く") && p_uj.contains("してはならない"));
    assert!(p_uj.contains("70.2MPa"));
    for seg in p_uj.split(DISCONTIGUOUS_JOINER) {
        assert!(doc.contains(seg));
    }

    // Verify 3: Fast-path statement that fits in budget with an oversized heading keeps 100% uncut statement.
    let sh_s = doc.find(short_stmt).unwrap();
    let sh_span = (sh_s, sh_s + short_stmt.len());
    let sh_scope = extract_span_scope(&doc, sh_span, None);
    let sh_toks = tok.encode_text(short_stmt).len();
    let q_sh = tok.encode_text("valve V-9");
    let p_sh =
        project_discontiguous_verbatim(&bsrc, sh_span, &sh_scope, &q_sh, &tok, sh_toks + 2).unwrap();
    assert!(p_sh.contains(short_stmt), "fast path must keep uncut statement: {p_sh}");
}
