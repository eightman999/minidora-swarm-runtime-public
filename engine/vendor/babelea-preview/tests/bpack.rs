//! Integration tests for `.bpack` v1 binary format, POSIX mmap loader,
//! Block-Max WAND exact top-K pruning, facet_mask isolation, `.btomb`
//! sidecar tombstones, and CSR relation graph lookups.

use babelea::atomize::SentenceAtomizer;
use babelea::bpack::{write_bpack, Bpack, BuildOptions, Tombstone};
use babelea::index::Index;
use babelea::ingest::{ingest, ingest_with_title};
use babelea::retrieve::score;
use babelea::store::Store;
use babelea::tokenizer::{NaiveTokenizer, Tokenizer};
use std::collections::HashSet;

fn temp_path(name: &str) -> std::path::PathBuf {
    let mut p = std::env::temp_dir();
    p.push(format!("babelea_test_{}_{}", std::process::id(), name));
    p
}

#[test]
fn roundtrip_mmap_and_checksum_validation() {
    let tok = NaiveTokenizer;
    let mut store = Store::new();
    let mut index = Index::new();

    ingest_with_title(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        &tok,
        "Albert Einstein was born in Ulm on 1879-03-14. Ulm is located in Germany.",
        "wikidata",
        "Albert Einstein",
        20_000,
    );
    ingest(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        &tok,
        "Rust Arc::try_unwrap returns the inner value when the strong count is one.",
        "rust-std",
        20_000,
    );

    let path = temp_path("roundtrip.bpack");
    let written = write_bpack(&path, &store, &index, &tok, &BuildOptions::default())
        .expect("write_bpack failed");
    assert!(written >= 64);

    let pack = Bpack::open(&path).expect("mmap open failed");
    assert!(pack.verify_tokenizer(&tok));
    assert_eq!(pack.num_facts() as usize, store.len());
    assert_eq!(pack.doc_count(), index.doc_count);

    // Every fact's tokens and surprisal match in-memory store/index exactly.
    for dense_id in 0..pack.num_facts() {
        let meta = pack.fact_meta(dense_id).unwrap();
        let orig = store.get(meta.fact_id_hash).expect("missing fact in store");
        assert_eq!(pack.fact_tokens(dense_id), orig.block.tokens);
        assert_eq!(pack.fact_title(dense_id), orig.source.title.as_deref());
    }

    // Corrupting 1 byte must fail checksum verification.
    let mut corrupted = std::fs::read(&path).unwrap();
    let last = corrupted.len() - 1;
    corrupted[last] ^= 0xff;
    assert!(Bpack::from_bytes(corrupted).is_err());

    let _ = std::fs::remove_file(&path);
}

#[test]
fn block_max_wand_exact_match_and_block_skipping() {
    let tok = NaiveTokenizer;
    let mut store = Store::new();
    let mut index = Index::new();

    // Build a 1,500-fact corpus (>11 blocks of 128) with common filler terms and
    // a few high-surprisal target facts scattered across blocks.
    let mut corpus = String::new();
    for i in 0..1500 {
        if i == 5 || i == 17 || i == 42 || i == 612 || i == 1100 || i == 1337 {
            corpus.push_str(&format!(
                "System component{i} handles quantum mutex deadlock recovery safely. "
            ));
        } else if i % 5 == 0 {
            corpus.push_str(&format!(
                "System module{i} handles standard network packet routing quickly. "
            ));
        } else {
            corpus.push_str(&format!(
                "System record{i} stores routine telemetry counter value {i}. "
            ));
        }
    }

    ingest(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        &tok,
        &corpus,
        "bench-pack",
        20_000,
    );

    let path = temp_path("wand_exact.bpack");
    write_bpack(&path, &store, &index, &tok, &BuildOptions::default()).unwrap();
    let pack = Bpack::open(&path).unwrap();

    let query = "System handles quantum mutex deadlock recovery";
    let q_tokens = tok.encode_text(query);
    let top_k = 5;

    let (hits, stats) = pack.search_block_max_wand(&q_tokens, None, None, top_k);
    assert_eq!(hits.len(), top_k);

    // Brute-force ground truth from in-memory Store + Index.
    let mut brute: Vec<(u64, f64)> = store
        .active_facts()
        .map(|f| (f.id, score(&index, f, &q_tokens)))
        .filter(|&(_, s)| s > 0.0)
        .collect();
    brute.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap()
            .then_with(|| a.0.cmp(&b.0))
    });
    brute.truncate(top_k);

    assert_eq!(hits.len(), brute.len());
    for (h, &(bf_id, bf_score)) in hits.iter().zip(brute.iter()) {
        assert_eq!(h.fact_id, bf_id, "top-K fact id mismatch");
        assert!(
            (h.score - bf_score).abs() < 1e-6,
            "score mismatch: {} vs {}",
            h.score,
            bf_score
        );
    }

    // Verify Block-Max WAND actually pruned blocks and scored far fewer docs than 1,500.
    assert!(
        stats.blocks_skipped > 0,
        "expected Block-Max WAND to skip blocks, stats={stats:?}"
    );
    assert!(
        stats.docs_scored < 300,
        "expected significant pruning vs 1500 docs, scored={}",
        stats.docs_scored
    );

    let _ = std::fs::remove_file(&path);
}

#[test]
fn facet_mask_isolates_mixed_packs_and_tombstone_removes_patch() {
    let tok = NaiveTokenizer;
    let mut store = Store::new();
    let mut index = Index::new();

    ingest(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        &tok,
        "C strlcpy copies a null-terminated string safely into a fixed buffer.",
        "c-musl",
        20_000,
    );
    ingest(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        &tok,
        "Rust str copy slice copies bytes into a fixed buffer without null terminator.",
        "rust-std",
        20_000,
    );
    ingest(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        &tok,
        "Paris is the capital of France and sits on the Seine river.",
        "wikidata",
        20_000,
    );

    let path = temp_path("facets.bpack");
    write_bpack(&path, &store, &index, &tok, &BuildOptions::default()).unwrap();
    let pack = Bpack::open(&path).unwrap();

    let c_mask = pack.facet_mask_for_pack("c-musl").expect("c-musl facet");
    let rust_mask = pack.facet_mask_for_pack("rust-std").expect("rust-std facet");
    assert_ne!(c_mask, rust_mask);

    let q = tok.encode_text("copies string into fixed buffer");

    // Unfiltered returns both c-musl and rust-std facts.
    let (all_hits, _) = pack.search_block_max_wand(&q, None, None, 10);
    assert!(all_hits.len() >= 2);

    // Filtered to c-musl returns zero foreign facts.
    let (c_hits, _) = pack.search_block_max_wand(&q, Some(c_mask), None, 10);
    assert!(!c_hits.is_empty());
    for h in &c_hits {
        let meta = pack.fact_meta(h.dense_id).unwrap();
        assert_ne!(meta.facet_mask & c_mask, 0);
        assert_eq!(meta.facet_mask & rust_mask, 0);
    }

    // Sidecar .btomb removes c-musl non-destructively and survives save/load.
    let mut tomb = Tombstone::new(pack.num_facts());
    let masked = tomb.mask_out_facet(&pack, c_mask);
    assert!(masked >= 1);
    let tomb_path = temp_path("facets.btomb");
    tomb.save_to_path(&tomb_path).unwrap();
    let loaded_tomb = Tombstone::load_from_path(&tomb_path).unwrap();
    assert_eq!(loaded_tomb.dead_count(), masked);

    let (after_remove, _) = pack.search_block_max_wand(&q, None, Some(&loaded_tomb), 10);
    let hit_ids: HashSet<u32> = after_remove.iter().map(|h| h.dense_id).collect();
    for h in &c_hits {
        assert!(
            !hit_ids.contains(&h.dense_id),
            "tombstoned fact leaked into search"
        );
    }

    let _ = std::fs::remove_file(&path);
    let _ = std::fs::remove_file(&tomb_path);
}

#[test]
fn relation_graph_csr_bidirectional_lookup() {
    let tok = NaiveTokenizer;
    let mut store = Store::new();
    let mut index = Index::new();

    ingest(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        &tok,
        "Albert Einstein was born in Ulm. Ulm is located in Germany.",
        "wikidata",
        20_000,
    );

    let path = temp_path("relations.bpack");
    write_bpack(&path, &store, &index, &tok, &BuildOptions::default()).unwrap();
    let pack = Bpack::open(&path).unwrap();

    let ulm_edges = pack.relation_edges("Ulm");
    assert!(
        ulm_edges.iter().any(|e| e.direction == 0),
        "expected outgoing edge from Ulm (LocatedIn Germany)"
    );
    assert!(
        ulm_edges.iter().any(|e| e.direction == 1),
        "expected incoming edge to Ulm (Albert Einstein BornIn Ulm)"
    );

    let _ = std::fs::remove_file(&path);
}


#[test]
fn v1_backward_compat_and_v2_u24_arena_and_separated_skip_wand_parity() {
    use babelea::bpack::{write_bpack_v1, BPACK_VERSION, BPACK_VERSION_V1};
    use babelea::tokenizer::O200kTokenizer;

    let tok = O200kTokenizer::new();
    let mut store = Store::new();
    let mut index = Index::new();

    let mut corpus = String::new();
    for i in 0..2500 {
        if i == 11 || i == 93 || i == 340 || i == 999 || i == 1750 || i == 2412 {
            corpus.push_str(&format!(
                "Shard node{i} coordinates distributed Raft consensus lease renewal. "
            ));
        } else if i % 4 == 0 {
            corpus.push_str(&format!(
                "Shard worker{i} processes routine background checkpoint batch {i}. "
            ));
        } else {
            corpus.push_str(&format!(
                "Shard metric{i} records periodic latency histogram sample {i}. "
            ));
        }
    }

    ingest(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        &tok,
        &corpus,
        "raft-cluster",
        20_100,
    );

    let p_v1 = temp_path("parity_v1.bpack");
    let p_v2 = temp_path("parity_v2.bpack");
    let bytes_v1 = write_bpack_v1(&p_v1, &store, &index, &tok, &BuildOptions::default()).unwrap();
    let bytes_v2 = write_bpack(&p_v2, &store, &index, &tok, &BuildOptions::default()).unwrap();

    let pack_v1 = Bpack::open(&p_v1).unwrap();
    let pack_v2 = Bpack::open(&p_v2).unwrap();

    assert_eq!(pack_v1.version(), BPACK_VERSION_V1);
    assert!(!pack_v1.is_u24_arena());
    assert!(!pack_v1.has_separated_skip());
    assert!(!pack_v1.has_phonetic_index());
    assert!(!pack_v1.has_content_bloom());

    assert_eq!(pack_v2.version(), BPACK_VERSION);
    assert!(pack_v2.is_u24_arena(), "o200k_base tokens fit in u24 arena");
    assert!(pack_v2.has_separated_skip());
    assert!(pack_v2.has_phonetic_index());
    assert!(pack_v2.has_content_bloom());
    let arena_v1 = pack_v1.token_arena_byte_len();
    let arena_v2 = pack_v2.token_arena_byte_len();
    let total_toks = arena_v1 / 4;
    assert_eq!(
        arena_v2,
        total_toks * 3 + 1,
        "u24 TokenArena must shrink token storage by 25% ({arena_v2} vs {arena_v1}; files {bytes_v2} vs {bytes_v1})"
    );

    // Every fact's decoded TokenBlock matches identically across v1 and v2.
    assert_eq!(pack_v1.num_facts(), pack_v2.num_facts());
    for d in 0..pack_v2.num_facts() {
        assert_eq!(pack_v1.fact_tokens(d), pack_v2.fact_tokens(d));
    }

    // Exact Top-K WAND parity and block-skip parity across multi-term queries.
    for query in [
        "Shard coordinates distributed Raft consensus lease renewal",
        "Shard worker processes background checkpoint",
        "periodic latency histogram sample 1234",
    ] {
        let qt = tok.encode_text(query);
        let (h1, s1) = pack_v1.search_block_max_wand(&qt, None, None, 8);
        let (h2, s2) = pack_v2.search_block_max_wand(&qt, None, None, 8);
        assert_eq!(h1.len(), h2.len());
        for (a, b) in h1.iter().zip(h2.iter()) {
            assert_eq!(a.dense_id, b.dense_id);
            assert_eq!(a.fact_id, b.fact_id);
            assert!((a.score - b.score).abs() < 1e-9);
        }
        assert_eq!(s1.docs_scored, s2.docs_scored);
        assert!(s2.blocks_skipped > 0);
    }

    pack_v1.verify_integrity().unwrap();
    pack_v2.verify_integrity().unwrap();

    let _ = std::fs::remove_file(&p_v1);
    let _ = std::fs::remove_file(&p_v2);
}

#[test]
fn v2_o1_header_validation_on_mmap_open_and_explicit_verify_integrity() {
    use babelea::tokenizer::O200kTokenizer;

    let tok = O200kTokenizer::new();
    let mut store = Store::new();
    let mut index = Index::new();
    ingest(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        &tok,
        "AegisDB replicates WAL segments synchronously across three availability zones.",
        "aegis",
        20_100,
    );

    let path = temp_path("o1_crc_v2.bpack");
    write_bpack(&path, &store, &index, &tok, &BuildOptions::default()).unwrap();
    let orig = std::fs::read(&path).unwrap();

    // 1) Corrupting header or section directory fails Bpack::open in O(1).
    let mut bad_hdr = orig.clone();
    bad_hdr[24] ^= 0x01;
    let p_bad_hdr = temp_path("o1_bad_hdr.bpack");
    std::fs::write(&p_bad_hdr, &bad_hdr).unwrap();
    assert!(Bpack::open(&p_bad_hdr).is_err());

    let mut bad_dir = orig.clone();
    bad_dir[72] ^= 0x01;
    let p_bad_dir = temp_path("o1_bad_dir.bpack");
    std::fs::write(&p_bad_dir, &bad_dir).unwrap();
    assert!(Bpack::open(&p_bad_dir).is_err());

    // 2) Appending trailing garbage changes file size and fails O(1) header CRC immediately.
    let mut bad_len = orig.clone();
    bad_len.push(0xaa);
    let p_bad_len = temp_path("o1_bad_len.bpack");
    std::fs::write(&p_bad_len, &bad_len).unwrap();
    assert!(Bpack::open(&p_bad_len).is_err());

    // 3) Flipping a trailing payload byte does not stall mmap Bpack::open,
    //    and explicit verify_integrity() catches it immediately.
    let mut bad_pay = orig;
    let last = bad_pay.len() - 1;
    bad_pay[last] ^= 0xff;
    let p_bad_pay = temp_path("o1_bad_pay.bpack");
    std::fs::write(&p_bad_pay, &bad_pay).unwrap();
    let opened = Bpack::open(&p_bad_pay).expect("O(1) mmap open skips full payload scan");
    assert!(
        opened.verify_integrity().is_err(),
        "verify_integrity must detect 1-byte payload corruption"
    );

    let _ = std::fs::remove_file(&path);
    let _ = std::fs::remove_file(&p_bad_hdr);
    let _ = std::fs::remove_file(&p_bad_dir);
    let _ = std::fs::remove_file(&p_bad_len);
    let _ = std::fs::remove_file(&p_bad_pay);
}

#[test]
fn v2_fact_meta_64b_supports_over_65536_source_packs_and_64bit_spans() {
    use babelea::bpack::FactMetaV2;
    use babelea::fact::TokenBlock;

    assert_eq!(std::mem::size_of::<FactMetaV2>(), 64);

    // Verify 48-bit block_offset helper (> u32::MAX tokens).
    let sample_meta = FactMetaV2 {
        fact_id_hash: 42,
        facet_mask: 1,
        block_off_lo: 0x1234_5678,
        block_off_hi: 0x0003,
        block_len: 12,
        kind_flags: 0,
        title_len: 0,
        source_pack_id: 70_000,
        valid_from: i32::MIN,
        valid_to: i32::MIN,
        recorded_at: 20_000,
        title_off: 0,
        span_start: 5_000_000_000,
        content_bloom_and_span_len: (0x0055_aa11_2233_u64 << 24) | 128,
    };
    assert_eq!(sample_meta.block_offset(), (3u64 << 32) | 0x1234_5678);
    assert_eq!(sample_meta.span_len(), 128);
    assert_eq!(sample_meta.content_bloom40(), 0x0055_aa11_2233);

    // Build a template fact and replicate across 66,000 distinct pack names (> u16::MAX = 65,535)
    // plus one fact with a > 4 GiB source_span on 64-bit targets.
    let tok = NaiveTokenizer;
    let mut tmpl_store = Store::new();
    let mut tmpl_index = Index::new();
    ingest(
        &mut tmpl_store,
        &mut tmpl_index,
        &SentenceAtomizer,
        &tok,
        "Module exports deterministic state entry.",
        "seed",
        20_100,
    );
    let template = tmpl_store.all_facts().next().unwrap().clone();

    let mut store = Store::new();
    let mut index = Index::new();
    for i in 0..66_000u32 {
        let mut f = template.clone();
        f.id = (i as u64) + 1;
        f.block = TokenBlock {
            tokens: vec![100 + (i % 97)],
        };
        f.surface_tokens = f.block.tokens.clone();
        f.source.pack = format!("repo/mod_{i:05}.rs");
        f.source.span = if i == 65_999 && usize::BITS >= 64 {
            (5_000_000_000usize, 5_000_000_064usize)
        } else {
            (0, 16)
        };
        index.add(&f);
        store.insert(f);
    }

    let p = temp_path("over_65k_packs.bpack");
    write_bpack(&p, &store, &index, &tok, &BuildOptions::default()).unwrap();
    let pack = Bpack::open(&p).unwrap();
    assert_eq!(pack.num_facts(), 66_000);
    assert_eq!(pack.facet_names().len(), 66_000);

    // Dense IDs are sorted by FactId (1..=66_000), so dense_id == 65_999 is mod_65999.rs.
    let last_dense = 65_999u32;
    let m2 = pack.fact_meta_v2(last_dense).unwrap();
    assert_eq!(m2.source_pack_id, 65_999);
    assert_eq!(pack.fact_pack_name(last_dense), Some("repo/mod_65999.rs"));
    assert_eq!(pack.fact_pack_name(0), Some("repo/mod_00000.rs"));
    if usize::BITS >= 64 {
        assert_eq!(
            pack.fact_span(last_dense),
            Some((5_000_000_000usize, 5_000_000_064usize))
        );
    }

    let _ = std::fs::remove_file(&p);
}

#[test]
fn v2_write_time_phonetic_section_zero_decode_parity_and_overlay_search() {
    use babelea::overlay::OverlayEngine;
    use babelea::reasoning::{extract_phonetic_tokens, PhoneticBpackIndex};
    use babelea::tokenizer::O200kTokenizer;

    let tok = O200kTokenizer::new();
    let mut store = Store::new();
    let mut index = Index::new();

    let statements = [
        ("The Redis cache eviction policy is allkeys-lru.", "infra"),
        ("Primary PostgreSQL database listens on port 5432.", "infra"),
        ("Gateway rate limit is 1200 requests per minute.", "gateway"),
        ("Staging cluster deploys every Tuesday at 03:00 UTC.", "ops"),
        ("OAuth login session expires after 8 hours.", "auth"),
        ("メトリクスサーバーはポート9090で稼働しています。", "monitoring"),
        ("バックアップのリージョンは東京に配置されています。", "dr"),
    ];
    for (stmt, pack_name) in statements {
        ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            stmt,
            pack_name,
            20_100,
        );
    }

    let path = temp_path("phonetic_v2.bpack");
    write_bpack(&path, &store, &index, &tok, &BuildOptions::default()).unwrap();
    let pack = Bpack::open(&path).unwrap();

    assert!(pack.has_phonetic_index());
    assert!(pack.phonetic_has_katakana());

    let zero_copy_idx = PhoneticBpackIndex::build(&pack, &tok);
    assert!(
        zero_copy_idx.is_zero_copy_section(),
        "v2 Bpack must attach TAG_PHONETIC_INDEX without runtime BPE decoding"
    );
    let in_mem_idx = PhoneticBpackIndex::build_in_memory(&pack, &tok);

    for query in [
        "キャッシュのポリシーは？",
        "データベースのポート番号",
        "レートリミットの上限",
        "ステージングのデプロイ曜日",
        "ログインの有効期限",
        "Where is the metrics server running?",
        "Which backup region is configured?",
    ] {
        let q_phon = extract_phonetic_tokens(query);
        assert!(!q_phon.is_empty(), "expected phonetic tokens for {query}");
        let hits_v2 = zero_copy_idx.search_cross_script(&pack, &q_phon, None, None, 10);
        let hits_mem = in_mem_idx.search_cross_script(&pack, &q_phon, None, None, 10);
        assert!(!hits_v2.is_empty(), "expected cross-script hit for {query}");
        assert_eq!(hits_v2.len(), hits_mem.len(), "hit count mismatch on {query}");
        for (a, b) in hits_v2.iter().zip(hits_mem.iter()) {
            assert_eq!(a.dense_id, b.dense_id);
            assert_eq!(a.fact_id, b.fact_id);
            assert!((a.score - b.score).abs() < 1e-9);
        }
    }

    // Verify OverlayEngine::search uses both precompiled phonetic section and 40-bit content Bloom cleanly.
    let engine = OverlayEngine::open(&path, None).unwrap();
    let (ov_hits, _) = engine.search(&tok, "レートリミットは何件ですか？", &[], None, 5);
    assert!(!ov_hits.is_empty());
    assert!(engine.hit_text(&tok, &ov_hits[0]).contains("1200"));

    // Unrelated particle-only / stopword query returns zero noise hits.
    let (noise_hits, _) = engine.search(&tok, "それは何ですか？", &[], None, 5);
    assert!(noise_hits.is_empty());

    let _ = std::fs::remove_file(&path);
}


#[test]
fn phase2_zero_tokenizer_k_way_merge_bpacks_across_shards_tombstones_and_collisions() {
    use babelea::bpack::{merge_bpacks, BPACK_VERSION};
    use babelea::ingest::{ingest_raw_facts, RawFact};
    use babelea::reasoning::{extract_phonetic_tokens, PhoneticBpackIndex};
    use babelea::tokenizer::O200kTokenizer;

    let tok = O200kTokenizer::new();

    // Shard A (oldest): 2 facts (one will be tombstoned, one will collide with Shard C)
    let mut st_a = Store::new();
    let mut ix_a = Index::new();
    ingest_raw_facts(
        &mut st_a,
        &mut ix_a,
        &tok,
        &[
            RawFact {
                statement: "Deprecated proxy listens on port 8080.".to_string(),
                source_span: (10, 48),
                aliases: vec![],
                title: Some("OldProxy".to_string()),
            },
            RawFact {
                statement: "Shared cache cluster uses allkeys-lru eviction.".to_string(),
                source_span: (100, 147),
                aliases: vec![],
                title: Some("TitleV1".to_string()),
            },
        ],
        "pack_a",
        19_500,
    );
    let p_a = temp_path("p2_shard_a.bpack");
    write_bpack(&p_a, &st_a, &ix_a, &tok, &BuildOptions::default()).unwrap();
    let pack_a = Bpack::open(&p_a).unwrap();

    // Tombstone the "Deprecated proxy" fact in Shard A.
    let mut tomb_a = Tombstone::new(pack_a.num_facts());
    for d in 0..pack_a.num_facts() {
        if tok.decode(&pack_a.fact_tokens(d)).contains("8080") {
            tomb_a.mark_dead(d);
        }
    }
    assert_eq!(tomb_a.dead_count(), 1);

    // Shard B: 70 distinct packs + Katakana fact
    let mut st_b = Store::new();
    let mut ix_b = Index::new();
    for idx in 0..70usize {
        ingest_raw_facts(
            &mut st_b,
            &mut ix_b,
            &tok,
            &[RawFact {
                statement: format!("WorkerShard{idx} handles partition stream {idx}."),
                source_span: (idx * 100, idx * 100 + 40),
                aliases: vec![],
                title: None,
            }],
            &format!("mod_{idx:03}"),
            19_600 + (idx as i64),
        );
    }
    ingest_raw_facts(
        &mut st_b,
        &mut ix_b,
        &tok,
        &[RawFact {
            statement: "メトリクスサーバーはポート9090で監視を提供します。".to_string(),
            source_span: (9000, 9060),
            aliases: vec![],
            title: None,
        }],
        "monitoring",
        19_700,
    );
    let p_b = temp_path("p2_shard_b.bpack");
    write_bpack(&p_b, &st_b, &ix_b, &tok, &BuildOptions::default()).unwrap();
    let pack_b = Bpack::open(&p_b).unwrap();

    // Shard C (newest): collides on "Shared cache cluster uses allkeys-lru eviction." (same pack & title -> same FactId) with updated span & recorded_at
    let mut st_c = Store::new();
    let mut ix_c = Index::new();
    ingest_raw_facts(
        &mut st_c,
        &mut ix_c,
        &tok,
        &[RawFact {
            statement: "Shared cache cluster uses allkeys-lru eviction.".to_string(),
            source_span: (500, 547),
            aliases: vec![],
            title: Some("TitleV1".to_string()),
        }],
        "pack_a",
        20_200,
    );
    let p_c = temp_path("p2_shard_c.bpack");
    write_bpack(&p_c, &st_c, &ix_c, &tok, &BuildOptions::default()).unwrap();
    let pack_c = Bpack::open(&p_c).unwrap();

    // Pure binary token-space merge without passing ANY Tokenizer!
    let p_merged = temp_path("p2_merged.bpack");
    merge_bpacks(
        &[
            (&pack_a, Some(&tomb_a)),
            (&pack_b, None),
            (&pack_c, None),
        ],
        &p_merged,
        &BuildOptions::default(),
    )
    .unwrap();

    let merged = Bpack::open(&p_merged).unwrap();
    merged.verify_integrity().unwrap();
    assert_eq!(merged.version(), BPACK_VERSION);
    assert!(merged.is_u24_arena());
    assert_eq!(merged.num_facts(), 1 + 71);

    // Tombstoned 8080 fact must be absent.
    let (dead_hits, _) = merged.search_block_max_wand(&tok.encode_text("8080 Deprecated proxy"), None, None, 5);
    for h in &dead_hits {
        assert!(!tok.decode(&merged.fact_tokens(h.dense_id)).contains("8080"));
    }

    // FactId collision must retain Shard C's newest span and recorded_at while preserving title and pack name.
    let (cache_hits, _) = merged.search_block_max_wand(&tok.encode_text("allkeys-lru eviction"), None, None, 3);
    assert!(!cache_hits.is_empty());
    let top_d = cache_hits[0].dense_id;
    assert_eq!(merged.fact_title(top_d), Some("TitleV1"));
    assert_eq!(merged.fact_pack_name(top_d), Some("pack_a"));
    assert_eq!(merged.fact_recorded_day(top_d), Some(20_200));
    assert_eq!(merged.fact_span(top_d), Some((500, 547)));

    // Cross-script TAG_PHONETIC_INDEX works in both directions after binary merge without re-decoding.
    let pidx = PhoneticBpackIndex::build(&merged, &tok);
    assert!(pidx.is_zero_copy_section());
    let ph_hits = pidx.search_cross_script(
        &merged,
        &extract_phonetic_tokens("キャッシュの設定"),
        None,
        None,
        5,
    );
    assert!(!ph_hits.is_empty());
    let ph_hits2 = pidx.search_cross_script(
        &merged,
        &extract_phonetic_tokens("metrics server port"),
        None,
        None,
        5,
    );
    assert!(!ph_hits2.is_empty());

    // Mismatched tokenizer shards must return Err(InvalidData).
    let mut st_naive = Store::new();
    let mut ix_naive = Index::new();
    ingest(
        &mut st_naive,
        &mut ix_naive,
        &SentenceAtomizer,
        &NaiveTokenizer,
        "Naive tokenizer fact.",
        "naive",
        20_000,
    );
    let p_naive = temp_path("p2_naive.bpack");
    write_bpack(&p_naive, &st_naive, &ix_naive, &NaiveTokenizer, &BuildOptions::default()).unwrap();
    let pack_naive = Bpack::open(&p_naive).unwrap();
    let p_bad = temp_path("p2_bad_merge.bpack");
    assert!(merge_bpacks(&[(&merged, None), (&pack_naive, None)], &p_bad, &BuildOptions::default()).is_err());

    let _ = std::fs::remove_file(&p_a);
    let _ = std::fs::remove_file(&p_b);
    let _ = std::fs::remove_file(&p_c);
    let _ = std::fs::remove_file(&p_merged);
    let _ = std::fs::remove_file(&p_naive);
    let _ = std::fs::remove_file(&p_bad);
}

#[test]
fn phase2_overlay_compaction_incurs_zero_base_bpe_decodes_and_preserves_64bit_spans_and_multi_entity_aliases() {
    use babelea::fact::TokenId;
    use babelea::ingest::{ingest_raw_facts, RawFact};
    use babelea::overlay::OverlayEngine;
    use babelea::tokenizer::O200kTokenizer;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingTokenizer {
        inner: O200kTokenizer,
        decodes: AtomicUsize,
        encodes: AtomicUsize,
    }
    impl Tokenizer for CountingTokenizer {
        fn id(&self) -> &str {
            self.inner.id()
        }
        fn encode_fact(&self, text: &str) -> babelea::fact::TokenBlock {
            self.encodes.fetch_add(1, Ordering::Relaxed);
            self.inner.encode_fact(text)
        }
        fn encode_text(&self, text: &str) -> Vec<TokenId> {
            self.encodes.fetch_add(1, Ordering::Relaxed);
            self.inner.encode_text(text)
        }
        fn decode(&self, tokens: &[TokenId]) -> String {
            self.decodes.fetch_add(1, Ordering::Relaxed);
            self.inner.decode(tokens)
        }
        fn delimiter(&self) -> TokenId {
            self.inner.delimiter()
        }
    }

    let ctok = CountingTokenizer {
        inner: O200kTokenizer::new(),
        decodes: AtomicUsize::new(0),
        encodes: AtomicUsize::new(0),
    };

    let mut store = Store::new();
    let mut index = Index::new();
    let mut raws = Vec::with_capacity(601);
    for i in 0..600usize {
        raws.push(RawFact {
            statement: format!("TelemetryCollector{i} aggregates node counter sample {i}."),
            source_span: (i * 64, i * 64 + 52),
            aliases: Vec::new(),
            title: None,
        });
    }
    let big_span = if usize::BITS >= 64 {
        (6_000_000_000usize, 6_000_000_088usize)
    } else {
        (120_000usize, 120_088usize)
    };
    raws.push(RawFact {
        statement: "Paris is located in France.".to_string(),
        source_span: big_span,
        aliases: vec![
            ("Paris".to_string(), "光の都".to_string()),
            ("France".to_string(), "仏国".to_string()),
        ],
        title: Some("GeoAtlas".to_string()),
    });
    ingest_raw_facts(&mut store, &mut index, &ctok, &raws, "atlas", 20_050);

    let p_base = temp_path("p2_zero_dec_base.bpack");
    let p_out = temp_path("p2_zero_dec_out.bpack");
    write_bpack(&p_base, &store, &index, &ctok, &BuildOptions::default()).unwrap();

    let mut engine = OverlayEngine::open(&p_base, None).unwrap();
    engine
        .upsert_fact(
            &ctok,
            "ChronoRouter dispatches quorum heartbeats every 250ms.",
            "router",
            None,
            Vec::new(),
            None,
        )
        .unwrap();

    // Reset tokenizer counters right before compaction: 601 base facts must incur ZERO decodes & ZERO encodes!
    ctok.decodes.store(0, Ordering::SeqCst);
    ctok.encodes.store(0, Ordering::SeqCst);

    let st = engine.compact_to_path(&ctok, &p_out).unwrap();
    let dec_during_compact = ctok.decodes.load(Ordering::SeqCst);
    let enc_during_compact = ctok.encodes.load(Ordering::SeqCst);

    assert_eq!(st.base_facts, 602);
    assert_eq!(st.delta_facts, 0);
    assert_eq!(
        enc_during_compact, 0,
        "zero-retokenize compaction must run 0 BPE encode calls (got {enc_during_compact})"
    );
    assert!(
        dec_during_compact <= 1,
        "601 base facts must incur 0 BPE decodes (at most 1 delta fact decoded, got {dec_during_compact})"
    );

    // Verify 64-bit >4 GiB verbatim span AND both multi-entity aliases survived compaction intact!
    let mut found_paris = false;
    for d in 0..engine.base().num_facts() {
        if engine.base().fact_title(d) == Some("GeoAtlas") {
            assert_eq!(engine.base().fact_span(d), Some(big_span));
            assert_eq!(engine.base().fact_alias_token_seqs(d).len(), 2);
            found_paris = true;
        }
    }
    assert!(found_paris);

    let (h_alias1, _) = engine.search(&ctok, "光の都", &[], None, 4);
    let (h_alias2, _) = engine.search(&ctok, "仏国", &[], None, 4);
    assert!(!h_alias1.is_empty(), "first entity alias must match after compaction");
    assert!(!h_alias2.is_empty(), "second entity alias must match after compaction");

    let _ = std::fs::remove_file(&p_base);
    let _ = std::fs::remove_file(&p_out);
}

#[test]
fn phase2_localized_cross_layer_relational_derivation_and_retraction_across_compaction() {
    use babelea::overlay::OverlayEngine;
    use babelea::tokenizer::O200kTokenizer;

    let tok = O200kTokenizer::new();
    let mut store = Store::new();
    let mut index = Index::new();
    ingest(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        &tok,
        "Albert Einstein was born in Ulm.",
        "bio",
        20_000,
    );
    for i in 0..200 {
        ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            &format!("Unrelated background service{i} reports healthy status."),
            "ops",
            20_000,
        );
    }

    let p_base = temp_path("p2_rel_base.bpack");
    let p_c1 = temp_path("p2_rel_c1.bpack");
    let p_c2 = temp_path("p2_rel_c2.bpack");
    write_bpack(&p_base, &store, &index, &tok, &BuildOptions::default()).unwrap();

    // 1) Add second-hop relation in delta and compact -> localized 3-hop derivation must mint
    //    "Albert Einstein was born in Germany." without full-base re-ingestion.
    let mut engine = OverlayEngine::open(&p_base, None).unwrap();
    let ulm_ids = engine
        .upsert_fact(&tok, "Ulm is located in Germany.", "geo", None, Vec::new(), None)
        .unwrap();
    assert_eq!(ulm_ids.len(), 1);
    engine.compact_to_path(&tok, &p_c1).unwrap();

    let mut derived_found = false;
    for d in 0..engine.base().num_facts() {
        let txt = tok.decode(&engine.base().fact_tokens(d));
        if txt.contains("Albert Einstein was born in Germany") {
            assert!(engine.base().is_fact_derived(d));
            derived_found = true;
        }
    }
    assert!(derived_found, "cross-layer transitive conclusion must be derived on compaction");

    // 2) Tombstone "Ulm is located in Germany." and compact again -> derived conclusion must be retracted!
    assert!(engine.tombstone_fact(ulm_ids[0]).unwrap());
    engine.compact_to_path(&tok, &p_c2).unwrap();

    for d in 0..engine.base().num_facts() {
        let txt = tok.decode(&engine.base().fact_tokens(d));
        assert!(
            !txt.contains("Albert Einstein was born in Germany"),
            "retracted derived conclusion leaked after premise tombstone: {txt}"
        );
    }

    let _ = std::fs::remove_file(&p_base);
    let _ = std::fs::remove_file(&p_c1);
    let _ = std::fs::remove_file(&p_c2);
}

#[test]
fn phase2_mixed_v1_and_v2_streaming_merge_upgrades_cleanly() {
    use babelea::bpack::{merge_bpacks, merge_bpacks_with_tokenizer, write_bpack_v1, BPACK_VERSION};
    use babelea::reasoning::{extract_phonetic_tokens, PhoneticBpackIndex};
    use babelea::tokenizer::O200kTokenizer;

    let tok = O200kTokenizer::new();
    let mut s1 = Store::new();
    let mut i1 = Index::new();
    ingest(
        &mut s1,
        &mut i1,
        &SentenceAtomizer,
        &tok,
        "Legacy PostgreSQL database listens on port 5432.",
        "v1_pack",
        19_900,
    );
    let p_v1 = temp_path("p2_mix_v1.bpack");
    write_bpack_v1(&p_v1, &s1, &i1, &tok, &BuildOptions::default()).unwrap();
    let pack_v1 = Bpack::open(&p_v1).unwrap();

    let mut s2 = Store::new();
    let mut i2 = Index::new();
    ingest(
        &mut s2,
        &mut i2,
        &SentenceAtomizer,
        &tok,
        "Modern Redis cache expires keys after 600 seconds.",
        "v2_pack",
        20_100,
    );
    let p_v2 = temp_path("p2_mix_v2.bpack");
    write_bpack(&p_v2, &s2, &i2, &tok, &BuildOptions::default()).unwrap();
    let pack_v2 = Bpack::open(&p_v2).unwrap();

    let p_no_tok = temp_path("p2_mix_out_notok.bpack");
    let p_with_tok = temp_path("p2_mix_out_withtok.bpack");
    merge_bpacks(&[(&pack_v1, None), (&pack_v2, None)], &p_no_tok, &BuildOptions::default()).unwrap();
    merge_bpacks_with_tokenizer(
        &[(&pack_v1, None), (&pack_v2, None)],
        &p_with_tok,
        Some(&tok),
        &BuildOptions::default(),
    )
    .unwrap();

    let m_notok = Bpack::open(&p_no_tok).unwrap();
    let m_withtok = Bpack::open(&p_with_tok).unwrap();
    assert_eq!(m_notok.version(), BPACK_VERSION);
    assert_eq!(m_withtok.version(), BPACK_VERSION);
    assert!(m_notok.is_u24_arena());
    assert!(m_withtok.is_u24_arena());

    // WAND matches both v1 and v2 facts in both outputs.
    let (h_a, _) = m_notok.search_block_max_wand(&tok.encode_text("PostgreSQL 5432"), None, None, 4);
    let (h_b, _) = m_withtok.search_block_max_wand(&tok.encode_text("PostgreSQL 5432"), None, None, 4);
    assert!(!h_a.is_empty());
    assert_eq!(h_a, h_b);
    assert!(tok
        .decode(&m_notok.fact_tokens(h_a[0].dense_id))
        .contains("PostgreSQL"));

    // Upgraded v1 shard also gets zero-copy TAG_PHONETIC_INDEX entries when merged with tokenizer!
    let pidx = PhoneticBpackIndex::build(&m_withtok, &tok);
    assert!(pidx.is_zero_copy_section());
    let ph = pidx.search_cross_script(
        &m_withtok,
        &extract_phonetic_tokens("データベースのポート"),
        None,
        None,
        4,
    );
    assert!(!ph.is_empty());

    let _ = std::fs::remove_file(&p_v1);
    let _ = std::fs::remove_file(&p_v2);
    let _ = std::fs::remove_file(&p_no_tok);
    let _ = std::fs::remove_file(&p_with_tok);
}


#[test]
fn phase3_l0_to_l1_fast_flush_and_size_tiered_merge_keep_large_l2_base_untouched() {
    use babelea::overlay::{manifest_path_for, OverlayEngine, OverlaySource};
    use babelea::tokenizer::O200kTokenizer;

    let tok = O200kTokenizer::new();
    let dir = std::env::temp_dir().join(format!(
        "babelea_p3_lsm_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();

    let base_path = dir.join("corpus.bpack");
    let tomb_path = dir.join("corpus.btomb");
    let wal_path = dir.join("corpus.bwal");

    let mut store = Store::new();
    let mut index = Index::new();
    for i in 0..100usize {
        ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            &format!("Baseline ShardZero ServiceNode{i:03} listens on port {}.", 10_000 + i),
            "core",
            20_000,
        );
    }
    write_bpack(&base_path, &store, &index, &tok, &BuildOptions::default()).unwrap();

    let meta_before = std::fs::metadata(&base_path).unwrap();
    #[cfg(unix)]
    let ino_before = {
        use std::os::unix::fs::MetadataExt;
        meta_before.ino()
    };
    let len_before = meta_before.len();
    let mtime_before = meta_before.modified().unwrap();

    let mut agent_a =
        OverlayEngine::open_with_wal(&base_path, Some(&tomb_path), Some(&wal_path), &tok).unwrap();
    let mut agent_b =
        OverlayEngine::open_with_wal(&base_path, Some(&tomb_path), Some(&wal_path), &tok).unwrap();

    // Auto-flush every 1 delta fact into L1 without rewriting the 100-fact Shard 0.
    agent_a.set_auto_compact(1, base_path.clone());

    for idx in 1..=3usize {
        agent_a
            .upsert_fact(
                &tok,
                &format!("Ephemeral L1 WorkerShard{idx} processes stream {idx}."),
                "live",
                None,
                Vec::new(),
                None,
            )
            .unwrap();
    }

    assert_eq!(agent_a.stats().delta_facts, 0);
    assert_eq!(agent_a.stats().base_live, 103);
    assert_eq!(agent_a.num_shards(), 4);
    assert_eq!(agent_a.shard_levels(), vec![2, 1, 1, 1]);
    assert!(manifest_path_for(&base_path).exists());

    // Shard 0 (`corpus.bpack`) must NOT have been rewritten during L0 -> L1 minor flushes.
    let meta_mid = std::fs::metadata(&base_path).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        assert_eq!(meta_mid.ino(), ino_before);
    }
    assert_eq!(meta_mid.len(), len_before);
    assert_eq!(meta_mid.modified().unwrap(), mtime_before);

    // Sibling process Agent B syncs live `.bmanifest` changes without restarting.
    assert!(agent_b.sync_external_changes(&tok).unwrap());
    assert_eq!(agent_b.num_shards(), 4);
    assert_eq!(agent_b.stats().base_live, 103);
    let (hits_b, _) = agent_b.search(&tok, "WorkerShard3 stream", &[], None, 4);
    assert!(!hits_b.is_empty());
    assert!(matches!(hits_b[0].source, OverlaySource::Shard { shard_idx: 3, .. }));

    // 4th flush reaches `tier_merge_fanout == 4`: merges the 4 small L1 shards (4 live facts)
    // into 1 L2 shard while STILL keeping the 100-fact Shard 0 (`100 > 4 * 4`) completely untouched!
    let fourth_ids = agent_a
        .upsert_fact(
            &tok,
            "Ephemeral L1 WorkerShard4 processes stream 4.",
            "live",
            None,
            Vec::new(),
            None,
        )
        .unwrap();
    assert_eq!(fourth_ids.len(), 1);
    assert_eq!(agent_a.num_shards(), 2);
    assert_eq!(agent_a.shard_levels(), vec![2, 2]);
    assert_eq!(agent_a.stats().base_live, 104);

    let meta_after = std::fs::metadata(&base_path).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        assert_eq!(meta_after.ino(), ino_before);
    }
    assert_eq!(meta_after.len(), len_before);
    assert_eq!(meta_after.modified().unwrap(), mtime_before);

    // Retired L1 shard files `.s00000001..00000004.bpack` were unlinked after manifest swap.
    for retired_sid in 1..=4u32 {
        let p = dir.join(format!("corpus.s{retired_sid:08x}.bpack"));
        assert!(!p.exists(), "retired L1 shard should be cleaned up: {}", p.display());
    }

    // Sibling Agent B syncs the L1 -> L2 Size-Tiered Merge cleanly.
    assert!(agent_b.sync_external_changes(&tok).unwrap());
    assert_eq!(agent_b.num_shards(), 2);
    assert_eq!(agent_b.shard_levels(), vec![2, 2]);
    assert_eq!(agent_b.stats().base_live, 104);

    // Tombstone a fact residing in Shard 1 (`corpus.s00000005.bpack`), reopen cold from disk,
    // and verify per-shard `.btomb` persistence via `.bmanifest`.
    assert!(agent_a.tombstone_fact(fourth_ids[0]).unwrap());
    assert_eq!(agent_a.stats().base_live, 103);
    drop(agent_a);
    drop(agent_b);

    let reopened =
        OverlayEngine::open_with_wal(&base_path, Some(&tomb_path), Some(&wal_path), &tok).unwrap();
    assert_eq!(reopened.num_shards(), 2);
    assert_eq!(reopened.stats().base_live, 103);
    assert!(!reopened.is_fact_alive(fourth_ids[0]));
    let (h1, _) = reopened.search(&tok, "WorkerShard2 stream", &[], None, 4);
    assert!(!h1.is_empty());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn phase3_shard_bloom_pruning_and_shared_theta_multi_shard_wand_global_idf_parity() {
    use babelea::overlay::OverlayEngine;
    use babelea::tokenizer::O200kTokenizer;

    let tok = O200kTokenizer::new();
    let dir = std::env::temp_dir().join(format!(
        "babelea_p3_wand_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();

    let base_path = dir.join("wand_base.bpack");
    let single_path = dir.join("wand_single.bpack");

    // Shard 0: 300 facts (>2 blocks of 128) containing common token "cluster" + one weaker match.
    let mut store = Store::new();
    let mut index = Index::new();
    for i in 0..300usize {
        ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            &format!("Cluster telemetry node {i:03} reports nominal latency {} ms.", 10 + (i % 50)),
            "telemetry",
            20_000,
        );
    }
    write_bpack(&base_path, &store, &index, &tok, &BuildOptions::default()).unwrap();

    let mut eng = OverlayEngine::open(&base_path, None).unwrap();
    let mut cfg = eng.lsm_config();
    cfg.tier_merge_fanout = 10; // Keep all 5 flushed L1 shards separate for multi-shard pruning checks.
    eng.set_lsm_config(cfg);

    // Flush 5 distinct L1 shards (including 1-doc shards where local df == doc_count == 1!).
    let l1_payloads: [&[&str]; 5] = [
        &[" ZephyrVault encrypts master keys with ChaCha20Poly1305."],
        &[" OrpheusRouter forwards gRPC traffic over QUIC streams."],
        &[" HyperionLedger commits consensus blocks every 400 milliseconds."],
        &[" CronosScheduler enforces strict rate limit 2500 requests per minute."],
        &[" QuantumBeacon synchronizes cluster telemetry with atomic clock precision."],
    ];
    for shard_facts in l1_payloads {
        for text in shard_facts {
            eng.upsert_fact(&tok, text.trim(), "live", None, Vec::new(), None)
                .unwrap();
        }
        eng.flush_delta_shard(&tok).unwrap();
    }
    assert_eq!(eng.num_shards(), 6);

    // 1) Shard Bloom Pruning: querying "ZephyrVault ChaCha20Poly1305" must prune cold shards via 64-Kbit TAG_SHARD_BLOOM.
    let (z_hits, z_stats) = eng.search(&tok, "ZephyrVault ChaCha20Poly1305", &[], None, 4);
    assert_eq!(z_hits.len(), 1);
    assert!(
        z_stats.shards_bloom_pruned >= 4,
        "expected >=4 shards pruned by 64-Kbit Shard Bloom, got {:?}",
        z_stats
    );

    // Absent token query prunes all 6 shards in O(|Q|) with zero docs scored.
    let (empty_hits, empty_stats) =
        eng.search(&tok, "NonexistentXyzzyPlughToken999", &[], None, 4);
    assert!(empty_hits.is_empty());
    assert_eq!(empty_stats.shards_bloom_pruned, 6);
    assert_eq!(empty_stats.shards_evaluated, 0);
    assert_eq!(empty_stats.base_stats.docs_scored, 0);

    // 2) Shared-Theta WAND + Block Skipping: newest Shard 5 matches all rare terms
    //    ("QuantumBeacon atomic clock cluster telemetry"), raising `theta` before Shard 0's 300 common docs!
    let (q_hits, q_stats) = eng.search(
        &tok,
        "QuantumBeacon atomic clock cluster telemetry",
        &[],
        None,
        1,
    );
    assert_eq!(q_hits.len(), 1);
    assert!(eng.hit_text(&tok, &q_hits[0]).contains("QuantumBeacon"));
    assert!(
        q_stats.base_stats.blocks_skipped > 0 || q_stats.shards_theta_pruned > 0,
        "Shared-Theta WAND must skip low-bound blocks or shards in Shard 0, got {:?}",
        q_stats
    );

    // 3) Cross-script Katakana <-> ASCII phonetic recall on a 1-doc L1 shard ("レートリミット" <-> "rate limit").
    let (ph_hits, _) = eng.search(&tok, "レートリミットの上限", &[], None, 4);
    assert!(!ph_hits.is_empty());
    assert!(eng.hit_text(&tok, &ph_hits[0]).contains("rate limit 2500"));

    // 4) Exact Global-IDF Parity: compare multi-shard Top-K against consolidated single `.bpack` v2.
    let mut consolidated = OverlayEngine::open(&base_path, None).unwrap();
    consolidated.compact_to_path(&tok, &single_path).unwrap();
    assert_eq!(consolidated.num_shards(), 1);
    assert_eq!(consolidated.stats().base_live, 305);

    for query in [
        "ZephyrVault ChaCha20Poly1305",
        "QuantumBeacon atomic clock cluster telemetry",
        "HyperionLedger consensus blocks",
    ] {
        let (mh, _) = eng.search(&tok, query, &[], None, 5);
        let (sh, _) = consolidated.search(&tok, query, &[], None, 5);
        assert_eq!(mh.len(), sh.len(), "hit count mismatch on query '{query}'");
        for (a, b) in mh.iter().zip(sh.iter()) {
            assert_eq!(a.fact_id, b.fact_id, "Top-K ranking mismatch on query '{query}'");
            assert!(
                (a.score - b.score).abs() < 1e-10,
                "Global-IDF score drift on query '{query}': multi={} vs single={}",
                a.score,
                b.score
            );
        }
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn phase3_partitioned_l2_compaction_and_manifest_path_confinement_security() {
    use babelea::overlay::{
        is_safe_manifest_filename, manifest_path_for, Bmanifest, BmanifestEntry, LsmConfig,
        OverlayEngine,
    };
    use babelea::tokenizer::O200kTokenizer;

    let tok = O200kTokenizer::new();
    let dir = std::env::temp_dir().join(format!(
        "babelea_p3_part_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let bp = dir.join("part.bpack");

    let mut store = Store::new();
    let mut index = Index::new();
    for i in 0..70usize {
        ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            &format!("PartitionRecord{i:03} stores deterministic vector shard {i}."),
            "part",
            20_100,
        );
    }
    write_bpack(&bp, &store, &index, &tok, &BuildOptions::default()).unwrap();

    // 1) Major compaction with `max_shard_facts = 25` partitions 70 facts into 3 L2 shards (25 + 25 + 20).
    let mut eng = OverlayEngine::open(&bp, None).unwrap();
    eng.set_lsm_config(LsmConfig {
        tier_merge_fanout: 4,
        size_tier_ratio: 4,
        max_shard_facts: 25,
    });
    eng.compact_to_path(&tok, &bp).unwrap();
    assert_eq!(eng.num_shards(), 3);
    assert_eq!(eng.shard_levels(), vec![2, 2, 2]);
    assert_eq!(eng.stats().base_live, 70);
    for sh in eng.shards() {
        assert!(sh.bpack.num_facts() <= 25);
    }
    let mpath = manifest_path_for(&bp);
    assert!(mpath.exists());
    drop(eng);

    // Reopen partitioned L2 store from `.bmanifest` and verify recall across all 3 partitions.
    let mut reopened = OverlayEngine::open(&bp, None).unwrap();
    assert_eq!(reopened.num_shards(), 3);
    assert_eq!(reopened.stats().base_live, 70);
    for probe in [0usize, 33, 69] {
        let (hits, _) = reopened.search(&tok, &format!("PartitionRecord{probe:03}"), &[], None, 4);
        assert!(!hits.is_empty(), "missing PartitionRecord{probe:03} after partitioned reopen");
    }

    // Consolidate back to 1 shard under default 64M cap -> removes `.bmanifest` and extra shard files.
    reopened.set_lsm_config(LsmConfig::default());
    reopened.compact_to_path(&tok, &bp).unwrap();
    assert_eq!(reopened.num_shards(), 1);
    assert_eq!(reopened.stats().base_live, 70);
    assert!(!mpath.exists());
    drop(reopened);

    // 2) Path-confinement & CRC integrity checks on `.bmanifest`.
    assert!(is_safe_manifest_filename("part.s00000001.bpack"));
    for unsafe_name in [
        "",
        ".",
        "..",
        "../escape.bpack",
        "/etc/passwd",
        "subdir/shard.bpack",
        "sub\\shard.bpack",
    ] {
        assert!(!is_safe_manifest_filename(unsafe_name));
        let bad_manifest = Bmanifest {
            generation: 1,
            next_shard_id: 2,
            entries: vec![BmanifestEntry {
                shard_id: 0,
                level: 2,
                bpack_rel: unsafe_name.to_string(),
                btomb_rel: String::new(),
            }],
            ..Default::default()
        };
        assert!(bad_manifest.encode().is_err());
    }

    // Tampered on-disk `.bmanifest` checksum must fail cleanly with InvalidData.
    let valid = Bmanifest {
        generation: 1,
        next_shard_id: 1,
        entries: vec![BmanifestEntry {
            shard_id: 0,
            level: 2,
            bpack_rel: "part.bpack".to_string(),
            btomb_rel: String::new(),
        }],
        ..Default::default()
    };
    let mut raw_bytes = valid.encode().unwrap();
    raw_bytes[16] ^= 0xFF;
    std::fs::write(&mpath, &raw_bytes).unwrap();
    assert!(OverlayEngine::open(&bp, None).is_err());

    let _ = std::fs::remove_dir_all(&dir);
}


#[test]
fn phase4_bmem_v3_lsm_flush_eliminates_wal_turn_growth_and_tiered_merges_without_touching_l2() {
    use babelea::memory::MemoryConfig;
    use babelea::overlay::{bmem_path_for, OverlayEngine};
    use babelea::tokenizer::O200kTokenizer;

    let tok = O200kTokenizer::new();
    let dir = std::env::temp_dir().join(format!(
        "babelea_p4_lsm_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();

    let bp = dir.join("chat.bpack");
    let tp = dir.join("chat.btomb");
    let wp = dir.join("chat.bwal");
    let mp = bmem_path_for(&bp);

    let mut agent_a =
        OverlayEngine::open_or_create_with_wal(&bp, Some(&tp), Some(&wp), &tok).unwrap();
    for i in 0..100usize {
        agent_a
            .append_memory_turn(
                &tok,
                format!("sess_{}", i / 4),
                format!("base_t{i:03}"),
                20_000 + (i as i64 % 10),
                &format!("User: Baseline archive note {i:03} discusses sensor module {i}."),
            )
            .unwrap();
    }
    // Major compaction writes `chat.bmem` v3 (`L2`, 100 turns) and shrinks `chat.bwal` to 8 bytes!
    agent_a.compact_to_path(&tok, &bp).unwrap();
    assert!(mp.exists(), "chat.bmem must be materialized on compaction");
    assert_eq!(agent_a.num_memory_shards(), 1);
    assert_eq!(agent_a.memory_shard_levels(), vec![2]);
    assert_eq!(agent_a.stats().memory_turns, 100);
    assert_eq!(
        std::fs::metadata(&wp).unwrap().len(),
        8,
        ".bwal must shrink to 8-byte header after .bmem compaction"
    );

    let bmem_meta_before = std::fs::metadata(&mp).unwrap();
    #[cfg(unix)]
    let bmem_ino_before = {
        use std::os::unix::fs::MetadataExt;
        bmem_meta_before.ino()
    };
    let bmem_len_before = bmem_meta_before.len();
    let bmem_mtime_before = bmem_meta_before.modified().unwrap();

    let mut agent_b =
        OverlayEngine::open_with_wal(&bp, Some(&tp), Some(&wp), &tok).unwrap();
    assert_eq!(agent_b.stats().memory_turns, 100);

    // Auto-flush live L0 memory every 2 turns into immutable L1 `.bmem` v3 shards.
    agent_a.set_auto_flush_memory(2);
    for batch in 0..3usize {
        for sub in 0..2usize {
            let k = batch * 2 + sub + 1;
            agent_a
                .append_memory_turn(
                    &tok,
                    "live_sess",
                    format!("l1_t{k}"),
                    20_050,
                    &format!("Alice: Streamed L1 memory turn {k} mentions telescopeprism{k}."),
                )
                .unwrap();
        }
        assert_eq!(
            std::fs::metadata(&wp).unwrap().len(),
            8,
            ".bwal must stay at 8 bytes after L0 -> L1 .bmem flush"
        );
    }

    assert_eq!(agent_a.num_memory_shards(), 4);
    assert_eq!(agent_a.memory_shard_levels(), vec![2, 1, 1, 1]);
    assert_eq!(agent_a.stats().memory_turns, 106);

    // Large L2 `chat.bmem` (100 turns) must NOT have been rewritten during L0 -> L1 flushes.
    let bmem_meta_mid = std::fs::metadata(&mp).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        assert_eq!(bmem_meta_mid.ino(), bmem_ino_before);
    }
    assert_eq!(bmem_meta_mid.len(), bmem_len_before);
    assert_eq!(bmem_meta_mid.modified().unwrap(), bmem_mtime_before);

    // Sibling Agent B syncs live `.bmanifest` `.bmem` shards without restarting.
    assert!(agent_b.sync_external_changes(&tok).unwrap());
    assert_eq!(agent_b.num_memory_shards(), 4);
    assert_eq!(agent_b.stats().memory_turns, 106);
    let hit_b = agent_b.memory_pack(&tok, "telescopeprism6", None, &MemoryConfig::default());
    assert!(!hit_b.hits.is_empty());
    assert_eq!(hit_b.hits[0].turn_id, "l1_t6");

    // 4th batch of 2 turns reaches `tier_merge_fanout == 4` (combined L1 turns = 8, L2 = 100 > 8 * 4):
    // merges the 4 L1 `.bmem` shards into 1 L2 `.bmem` shard while STILL keeping `chat.bmem` untouched!
    agent_a
        .append_memory_turn(
            &tok,
            "live_sess",
            "l1_t7",
            20_051,
            "Alice: Streamed L1 memory turn 7 mentions telescopeprism7.",
        )
        .unwrap();
    agent_a
        .append_memory_turn(
            &tok,
            "live_sess",
            "l1_t8",
            20_051,
            "Alice: Streamed L1 memory turn 8 mentions telescopeprism8.",
        )
        .unwrap();

    assert_eq!(agent_a.num_memory_shards(), 2);
    assert_eq!(agent_a.memory_shard_levels(), vec![2, 2]);
    assert_eq!(agent_a.stats().memory_turns, 108);
    assert_eq!(std::fs::metadata(&wp).unwrap().len(), 8);

    let bmem_meta_after = std::fs::metadata(&mp).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        assert_eq!(bmem_meta_after.ino(), bmem_ino_before);
    }
    assert_eq!(bmem_meta_after.len(), bmem_len_before);
    assert_eq!(bmem_meta_after.modified().unwrap(), bmem_mtime_before);

    for retired_msid in 1..=4u32 {
        let rp = dir.join(format!("chat.m{retired_msid:08x}.bmem"));
        assert!(!rp.exists(), "retired L1 .bmem shard should be unlinked: {}", rp.display());
    }

    drop(agent_a);
    drop(agent_b);

    // Cold reopen maps both L2 `.bmem` shards in O(1) with an 8-byte `.bwal`.
    let reopened =
        OverlayEngine::open_with_wal(&bp, Some(&tp), Some(&wp), &tok).unwrap();
    assert_eq!(reopened.num_memory_shards(), 2);
    assert_eq!(reopened.stats().memory_turns, 108);
    let hp = reopened.hybrid_pack(&tok, "telescopeprism8", None, &[], None, 64, 0.5);
    assert!(!hp.memory_pack.hits.is_empty());
    assert_eq!(hp.memory_pack.hits[0].turn_id, "l1_t8");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn phase4_bmem_v3_zero_reencode_binary_merge_shard_bloom_pruning_and_cross_script_recall() {
    use babelea::fact::TokenId;
    use babelea::memory::{merge_bmem_shards, MappedMemoryPack, MemoryConfig, BMEM_VERSION};
    use babelea::overlay::OverlayEngine;
    use babelea::tokenizer::{O200kTokenizer, Tokenizer};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CountingMemTok {
        inner: O200kTokenizer,
        enc: AtomicUsize,
        dec: AtomicUsize,
    }
    impl Tokenizer for CountingMemTok {
        fn id(&self) -> &str {
            self.inner.id()
        }
        fn encode_fact(&self, text: &str) -> babelea::fact::TokenBlock {
            self.enc.fetch_add(1, Ordering::Relaxed);
            self.inner.encode_fact(text)
        }
        fn encode_text(&self, text: &str) -> Vec<TokenId> {
            self.enc.fetch_add(1, Ordering::Relaxed);
            self.inner.encode_text(text)
        }
        fn decode(&self, tokens: &[TokenId]) -> String {
            self.dec.fetch_add(1, Ordering::Relaxed);
            self.inner.decode(tokens)
        }
        fn delimiter(&self) -> TokenId {
            self.inner.delimiter()
        }
    }

    let ctok = CountingMemTok {
        inner: O200kTokenizer::new(),
        enc: AtomicUsize::new(0),
        dec: AtomicUsize::new(0),
    };
    let dir = std::env::temp_dir().join(format!(
        "babelea_p4_bloom_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let bp = dir.join("mbloom.bpack");

    let mut eng = OverlayEngine::open_or_create_with_wal(&bp, None, None, &ctok).unwrap();
    let mut lcfg = eng.lsm_config();
    lcfg.tier_merge_fanout = 10; // Keep all 5 flushed `.bmem` shards distinct.
    eng.set_lsm_config(lcfg);
    eng.memory_mut().add_alias("canine", &["beagle"]);

    // Flush 5 distinct `.bmem` v3 shards
    eng.append_memory_turn(
        &ctok,
        "s_pet",
        "p1",
        19_980,
        "Caroline: Did you adopt that rescue beagle from the shelter?",
    )
    .unwrap();
    eng.append_memory_turn(
        &ctok,
        "s_pet",
        "p2",
        19_980,
        "Mel: Yes, we named him Copper and bought a leather collar!",
    )
    .unwrap();
    eng.flush_memory_shard(&ctok).unwrap();

    eng.append_memory_turn(
        &ctok,
        "s_ops",
        "o1",
        19_985,
        "SRE: Primary database failover completed in 40 milliseconds.",
    )
    .unwrap();
    eng.flush_memory_shard(&ctok).unwrap();

    eng.append_memory_turn(
        &ctok,
        "s_date",
        "d1",
        19_990,
        "Alice: I visited the Kyoto botanical conservatory for orchid sketching.",
    )
    .unwrap();
    eng.flush_memory_shard(&ctok).unwrap();

    eng.append_memory_turn(
        &ctok,
        "s_chem",
        "c1",
        19_992,
        "Lab: Palladium catalyst yield reached ninety-four percent.",
    )
    .unwrap();
    eng.flush_memory_shard(&ctok).unwrap();

    eng.append_memory_turn(
        &ctok,
        "s_astro",
        "a1",
        19_995,
        "Obs: Magnetar flare saturated the X-ray spectrometer.",
    )
    .unwrap();
    eng.flush_memory_shard(&ctok).unwrap();

    assert_eq!(eng.num_memory_shards(), 5);
    for ms in eng.memory_shards() {
        assert_eq!(ms.bmem.version(), BMEM_VERSION);
        assert!(ms.bmem.is_u24_token_arena());
        assert!(ms.bmem.verify_integrity());
    }

    // 1) Zero-re-stem / zero-re-encode binary merge of all 5 `.bmem` v3 shards!
    ctok.enc.store(0, Ordering::Relaxed);
    ctok.dec.store(0, Ordering::Relaxed);
    let mrefs: Vec<&MappedMemoryPack> = eng.memory_shards().iter().map(|m| m.bmem.as_ref()).collect();
    let merged_bytes = merge_bmem_shards(&mrefs, Some(&ctok)).unwrap();
    assert_eq!(ctok.enc.load(Ordering::Relaxed), 0, "binary .bmem v3 merge must do 0 BPE encodes");
    assert_eq!(ctok.dec.load(Ordering::Relaxed), 0, "binary .bmem v3 merge must do 0 BPE decodes");
    let merged_pack = MappedMemoryPack::from_bytes(merged_bytes).unwrap();
    assert_eq!(merged_pack.num_turns(), 6);
    assert!(merged_pack.verify_integrity());

    // 2) 64-Kbit Shard Bloom pruning: absent query prunes all 5 `.bmem` shards in O(|Q|).
    let (empty_p, empty_st) = eng.memory_pack_with_stats(
        &ctok,
        "NonexistentQuasarZetaTerm",
        None,
        &MemoryConfig::default(),
    );
    assert!(empty_p.hits.is_empty());
    assert_eq!(empty_st.shards_bloom_pruned, 5);
    assert_eq!(empty_st.shards_evaluated, 0);
    assert_eq!(empty_st.sparse_turns_scored, 0);

    // 3) Single-topic query prunes >=3 cold shards AND reads pre-encoded u24 tokens directly
    //    from mmap (`encode_calls == 1` for the query string itself, 0 for candidate turns!).
    ctok.enc.store(0, Ordering::Relaxed);
    let (mag_p, mag_st) = eng.memory_pack_with_stats(
        &ctok,
        "Magnetar X-ray spectrometer",
        None,
        &MemoryConfig::default(),
    );
    assert_eq!(mag_p.hits.len(), 1);
    assert_eq!(mag_p.hits[0].turn_id, "a1");
    assert!(mag_st.shards_bloom_pruned >= 3, "expected >=3 cold shards pruned, got {mag_st:?}");
    assert_eq!(
        ctok.enc.load(Ordering::Relaxed),
        1,
        "candidate excerpts must slice pre-encoded u24 TokenArena without re-encoding turns"
    );

    // 4) Caller lexicon ("canine" -> "beagle") + ±1 same-session neighbor propagation (`p1` -> `p2`).
    let pet_cfg = MemoryConfig {
        budget_tokens: 80,
        max_excerpt_tokens: 16,
        ..MemoryConfig::default()
    };
    let pet_p = eng.memory_pack(&ctok, "What canine did they adopt?", None, &pet_cfg);
    let pet_ids: Vec<&str> = pet_p.hits.iter().map(|h| h.turn_id.as_str()).collect();
    assert!(pet_ids.contains(&"p1"), "lexicon expansion must recall p1, got {pet_ids:?}");
    assert!(pet_ids.contains(&"p2"), "±1 session adjacency must surface p2, got {pet_ids:?}");

    // 5) Cross-script Katakana <-> ASCII phonetic recall ("データベース" <-> "database") across mmap `.bmem` v3!
    let ph_p = eng.memory_pack(&ctok, "データベースのフェイルオーバー時間", None, &pet_cfg);
    assert!(!ph_p.hits.is_empty());
    assert_eq!(ph_p.hits[0].turn_id, "o1");

    // 6) Relative date-window recall (`query_day = 20_000`, `"10 days ago"` -> `19_990` turn `d1`).
    let dt_p = eng.memory_pack(
        &ctok,
        "Where did Alice go 10 days ago?",
        Some(20_000),
        &pet_cfg,
    );
    assert!(!dt_p.hits.is_empty());
    assert_eq!(dt_p.hits[0].turn_id, "d1");

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn phase4_legacy_bmem_v2_upgrade_and_async_compaction_concurrent_turns() {
    use babelea::memory::{merge_bmem_shards, MappedMemoryPack, MemoryConfig, BMEM_VERSION};
    use babelea::overlay::{Bmanifest, BmanifestEntry, BmemManifestEntry, OverlayEngine};
    use babelea::tokenizer::O200kTokenizer;

    let tok = std::sync::Arc::new(O200kTokenizer::new());

    // 1) Construct a valid legacy `BMEM\x00\x02\x00\x00` payload and verify transparent read + v3 merge upgrade.
    fn put_v(out: &mut Vec<u8>, mut v: u64) {
        while v >= 0x80 {
            out.push(((v as u8) & 0x7f) | 0x80);
            v >>= 7;
        }
        out.push(v as u8);
    }
    fn put_s(out: &mut Vec<u8>, s: &str) {
        put_v(out, s.len() as u64);
        out.extend_from_slice(s.as_bytes());
    }
    let mut v2_payload = Vec::new();
    put_v(&mut v2_payload, 1); // 1 turn
    v2_payload.extend_from_slice(&19_700i64.to_le_bytes());
    put_s(&mut v2_payload, "legacy_s");
    put_s(&mut v2_payload, "legacy_t1");
    put_s(&mut v2_payload, "alice: vintage espresso grinder");
    put_v(&mut v2_payload, 0);
    v2_payload.push(0);

    let post_off = v2_payload.len() as u64;
    put_v(&mut v2_payload, 1); // 1 stem
    let stem_off = v2_payload.len() as u64;
    put_s(&mut v2_payload, "espresso");
    put_v(&mut v2_payload, 1); // df = 1
    put_v(&mut v2_payload, 0); // delta = 0
    put_v(&mut v2_payload, 1); // tf = 1
    put_v(&mut v2_payload, 0); // 0 aliases
    let stem_dir_off = v2_payload.len() as u64;
    v2_payload.extend_from_slice(&stem_off.to_le_bytes());

    let crc = babelea::fact::fnv1a(&v2_payload);
    let mut v2_bytes = Vec::with_capacity(40 + v2_payload.len());
    v2_bytes.extend_from_slice(b"BMEM\x00\x02\x00\x00");
    v2_bytes.extend_from_slice(&1u32.to_le_bytes());
    v2_bytes.extend_from_slice(&1u32.to_le_bytes());
    v2_bytes.extend_from_slice(&post_off.to_le_bytes());
    v2_bytes.extend_from_slice(&stem_dir_off.to_le_bytes());
    v2_bytes.extend_from_slice(&crc.to_le_bytes());
    v2_bytes.extend_from_slice(&v2_payload);

    let mapped_v2 = MappedMemoryPack::from_bytes(v2_bytes).unwrap();
    assert_eq!(mapped_v2.version(), 2);
    assert_eq!(mapped_v2.num_turns(), 1);
    assert!(!mapped_v2.search_bm25("espresso", 2).is_empty());

    let upgraded_bytes = merge_bmem_shards(&[&mapped_v2], Some(tok.as_ref())).unwrap();
    let upgraded_v3 = MappedMemoryPack::from_bytes(upgraded_bytes).unwrap();
    assert_eq!(upgraded_v3.version(), BMEM_VERSION);
    assert!(upgraded_v3.is_u24_token_arena());
    assert_eq!(upgraded_v3.num_turns(), 1);

    // 2) Async double-buffer compaction preserves concurrent `append_memory_turn` writes while moving frozen turns to `.bmem`.
    let dir = std::env::temp_dir().join(format!(
        "babelea_p4_async_{}_{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let bp = dir.join("async1.bpack");
    let bp2 = dir.join("async2.bpack");
    let wp = dir.join("async.bwal");

    let mut eng = OverlayEngine::open_or_create_with_wal(&bp, None, Some(&wp), tok.as_ref()).unwrap();
    eng.append_memory_turn(
        tok.as_ref(),
        "s1",
        "frozen_m1",
        20_000,
        "Alice: Frozen turn mentions sapphire lantern.",
    )
    .unwrap();
    assert!(eng
        .start_async_compaction(std::sync::Arc::clone(&tok), bp2.clone())
        .unwrap());

    // Append concurrent turn while background compaction is running.
    eng.append_memory_turn(
        tok.as_ref(),
        "s1",
        "concurrent_m2",
        20_001,
        "Bob: Concurrent turn mentions titanium compass.",
    )
    .unwrap();
    eng.wait_compaction().unwrap();
    assert_eq!(eng.num_memory_shards(), 1);
    assert_eq!(eng.mapped_memory_turns(), 1);
    assert_eq!(eng.memory().len(), 1);
    assert_eq!(eng.stats().memory_turns, 2);
    drop(eng);

    let reopened = OverlayEngine::open_with_wal(&bp2, None, Some(&wp), tok.as_ref()).unwrap();
    assert_eq!(reopened.stats().memory_turns, 2);
    let p1 = reopened.memory_pack(tok.as_ref(), "sapphire lantern", None, &MemoryConfig::default());
    let p2 = reopened.memory_pack(tok.as_ref(), "titanium compass", None, &MemoryConfig::default());
    assert_eq!(p1.hits[0].turn_id, "frozen_m1");
    assert_eq!(p2.hits[0].turn_id, "concurrent_m2");

    // 3) Path-confinement security on `.bmem` manifest entries.
    let bad_mem_manifest = Bmanifest {
        generation: 1,
        next_shard_id: 1,
        entries: vec![BmanifestEntry {
            shard_id: 0,
            level: 2,
            bpack_rel: "async2.bpack".to_string(),
            btomb_rel: String::new(),
        }],
        next_mem_shard_id: 2,
        mem_entries: vec![BmemManifestEntry {
            mem_shard_id: 1,
            level: 1,
            bmem_rel: "../escape.bmem".to_string(),
        }],
    };
    assert!(bad_mem_manifest.encode().is_err());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn issue_33_exact_lexical_match_outranks_cross_script_phonetic_match_and_no_double_count() {
    use babelea::overlay::OverlayEngine;
    use babelea::reasoning::extract_phonetic_tokens;
    use babelea::tokenizer::O200kTokenizer;

    let tok = O200kTokenizer::new();
    let mut store = Store::new();
    let mut index = Index::new();

    for i in 0..500usize {
        ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            &format!("Background entry {i} covering routine deployment checklists and status logs."),
            "docs",
            20_100,
        );
    }
    // Symmetric df=1: exact English match vs exact Katakana phonetic match vs suffix phonetic match
    for stmt in [
        "Stripe billing webhook handler verifies signatures before processing events.",
        "カメラのストラップを新しいものに交換しました。",
        "手首にリストラップを巻いてトレーニングした。",
    ] {
        ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            stmt,
            "docs",
            20_100,
        );
    }

    let bp = temp_path("issue33_phonetic_dedup.bpack");
    write_bpack(&bp, &store, &index, &tok, &BuildOptions::default()).unwrap();

    let eng = OverlayEngine::open(&bp, None).unwrap();

    // 1) Multi-word query: exact lexical match must rank #1 over Katakana phonetic match.
    let (hits_multi, _) = eng.search(&tok, "Stripe billing webhook", &[], None, 10);
    assert!(!hits_multi.is_empty());
    let top_multi = tok.decode(&eng.hit_tokens(&hits_multi[0]));
    assert!(
        top_multi.contains("Stripe billing webhook"),
        "expected exact English match at #1, got: {top_multi} (score={})",
        hits_multi[0].score
    );

    // 2) Single-word query (symmetric df=1): exact lexical match must rank #1 over phonetic match.
    let (hits_single, _) = eng.search(&tok, "Stripe", &[], None, 10);
    assert!(!hits_single.is_empty());
    let top_single = tok.decode(&eng.hit_tokens(&hits_single[0]));
    assert!(
        top_single.contains("Stripe billing webhook"),
        "expected exact single-word match at #1, got: {top_single} (score={})",
        hits_single[0].score
    );

    // 3) Verify no double-counting on phonetic search itself: single-word and multi-word score for
    //    the same Katakana skeleton `strp` in ストラップ must be identical.
    let pack = Bpack::open(&bp).unwrap();
    let q_single = extract_phonetic_tokens("Stripe");
    let q_multi = extract_phonetic_tokens("Stripe billing webhook");
    let ph_single = pack.search_phonetic_cross_script(&q_single, None, None, 10);
    let ph_multi = pack.search_phonetic_cross_script(&q_multi, None, None, 10);
    let sc_single = ph_single
        .iter()
        .find(|h| tok.decode(&pack.fact_tokens(h.dense_id)).contains("ストラップ"))
        .map(|h| h.score)
        .unwrap();
    let sc_multi = ph_multi
        .iter()
        .find(|h| tok.decode(&pack.fact_tokens(h.dense_id)).contains("ストラップ"))
        .map(|h| h.score)
        .unwrap();
    assert!(
        (sc_single - sc_multi).abs() < 1e-9,
        "target skeleton must not be double-counted across overlapping query tokens: single={sc_single} vs multi={sc_multi}"
    );

    let _ = std::fs::remove_file(&bp);
}

#[test]
fn issue_64_multi_shard_wand_tombstone_symmetry_preserves_idf() {
    use babelea::bpack::{compile_to_bytes, search_multi_shard_block_max_wand};

    let tok = NaiveTokenizer;

    // Shard 0: 20 facts all containing `rarequantum`, all 20 tombstoned (all-dead shard).
    let mut s0 = Store::new();
    let mut i0 = Index::new();
    for k in 0..20usize {
        ingest(
            &mut s0,
            &mut i0,
            &SentenceAtomizer,
            &tok,
            &format!("legacy shard0 entry{k} rarequantum payload"),
            "old",
            20_000,
        );
    }
    let bp0 = Bpack::from_bytes(compile_to_bytes(&s0, &i0, &tok, &BuildOptions::default())).unwrap();
    let mut tomb0 = Tombstone::new(bp0.num_facts());
    for d in 0..bp0.num_facts() {
        tomb0.mark_dead(d);
    }
    assert_eq!(tomb0.dead_count(), 20);

    // Shard 1: 10 live facts, only 1 containing `rarequantum`.
    let mut s1 = Store::new();
    let mut i1 = Index::new();
    ingest(
        &mut s1,
        &mut i1,
        &SentenceAtomizer,
        &tok,
        "fresh shard1 target rarequantum signal",
        "live",
        20_001,
    );
    for k in 1..10usize {
        ingest(
            &mut s1,
            &mut i1,
            &SentenceAtomizer,
            &tok,
            &format!("fresh shard1 filler{k} routine note"),
            "live",
            20_001,
        );
    }
    let bp1 = Bpack::from_bytes(compile_to_bytes(&s1, &i1, &tok, &BuildOptions::default())).unwrap();

    let q_toks = tok.encode_text("rarequantum");
    let (single_hits, _) = bp1.search_block_max_wand(&q_toks, None, None, 5);
    assert_eq!(single_hits.len(), 1);
    assert!(single_hits[0].score > 3.0, "single-shard IDF should be >3.0, got {}", single_hits[0].score);

    // All-dead shard 0 must not inflate global_df or collapse rarequantum's IDF to 0.0.
    let (multi_hits, _) = search_multi_shard_block_max_wand(
        &[(&bp0, Some(&tomb0)), (&bp1, None)],
        &q_toks,
        None,
        5,
    );
    assert_eq!(multi_hits.len(), 1);
    assert_eq!(multi_hits[0].fact_id, single_hits[0].fact_id);
    assert!(
        (multi_hits[0].score - single_hits[0].score).abs() < 1e-9,
        "all-dead shard must not distort global IDF: multi={} vs single={}",
        multi_hits[0].score,
        single_hits[0].score
    );

    // Partially dead shard 0 (19 dead, 1 live): global_df must stay <= global_doc_count (11)
    // and rarequantum's IDF must remain strongly positive (not collapse to 0.0).
    tomb0.revive(0);
    let (partial_hits, _) = search_multi_shard_block_max_wand(
        &[(&bp0, Some(&tomb0)), (&bp1, None)],
        &q_toks,
        None,
        5,
    );
    assert_eq!(partial_hits.len(), 2);
    assert!(
        partial_hits[0].score > 2.0,
        "heavily tombstoned shard must not collapse IDF to 0.0: score={}",
        partial_hits[0].score
    );
}

#[test]
fn issue_64_wand_pivot_tiebreak_and_high_score_rounding() {
    use babelea::bpack::{compile_to_bytes, search_multi_shard_block_max_wand};

    let tok = NaiveTokenizer;

    // 1) Equal-score tie-break: create 32 facts that all match `tiekey` with identical score
    //    and verify WAND with top_k=1 returns the strictly smallest fact_id (even if it sits at
    //    a later dense_id than earlier higher-fact_id documents).
    let mut store = Store::new();
    let mut index = Index::new();
    for k in 0..32usize {
        ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            &format!("tiekey unique_doc_{k}"),
            "tie",
            20_010,
        );
    }
    for k in 0..32usize {
        ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            &format!("background_noise_{k} unrelated_words"),
            "tie",
            20_010,
        );
    }
    let bp = Bpack::from_bytes(compile_to_bytes(&store, &index, &tok, &BuildOptions::default())).unwrap();
    let q_tie = tok.encode_text("tiekey");

    let (all_hits, _) = bp.search_block_max_wand(&q_tie, None, None, 64);
    assert_eq!(all_hits.len(), 32);
    let expected_min_fid = all_hits.iter().map(|h| h.fact_id).min().unwrap();

    let (top1_single, _) = bp.search_block_max_wand(&q_tie, None, None, 1);
    assert_eq!(top1_single.len(), 1);
    assert_eq!(
        top1_single[0].fact_id, expected_min_fid,
        "single-shard WAND top_k=1 must preserve ascending fact_id tie-break"
    );

    // Multi-shard tie-break across 2 shards with identical-score candidates.
    let mut s_b = Store::new();
    let mut i_b = Index::new();
    for k in 32..64usize {
        ingest(
            &mut s_b,
            &mut i_b,
            &SentenceAtomizer,
            &tok,
            &format!("tiekey unique_doc_{k}"),
            "tie2",
            20_011,
        );
    }
    let bp_b = Bpack::from_bytes(compile_to_bytes(&s_b, &i_b, &tok, &BuildOptions::default())).unwrap();
    let (all_multi, _) = search_multi_shard_block_max_wand(&[(&bp, None), (&bp_b, None)], &q_tie, None, 128);
    assert_eq!(all_multi.len(), 64);
    let expected_multi_min_fid = all_multi.iter().map(|h| h.fact_id).min().unwrap();

    let (top1_multi, _) = search_multi_shard_block_max_wand(&[(&bp, None), (&bp_b, None)], &q_tie, None, 1);
    assert_eq!(top1_multi.len(), 1);
    assert_eq!(
        top1_multi[0].fact_id, expected_multi_min_fid,
        "multi-shard WAND top_k=1 must preserve ascending fact_id tie-break"
    );

    // 2) High-score multi-term query (>100.0 score where f32 rounding exceeds 1e-6):
    //    verify top_k=1 still selects the exact smallest fact_id among tied high-score docs.
    let mut hs = Store::new();
    let mut hi = Index::new();
    let rare_terms: String = (0..25).map(|j| format!("rareterm{j}")).collect::<Vec<_>>().join(" ");
    for k in 0..8usize {
        ingest(
            &mut hs,
            &mut hi,
            &SentenceAtomizer,
            &tok,
            &format!("{rare_terms} docvar{k}"),
            "high",
            20_012,
        );
    }
    for k in 0..200usize {
        ingest(
            &mut hs,
            &mut hi,
            &SentenceAtomizer,
            &tok,
            &format!("filler_doc_{k} common_word"),
            "high",
            20_012,
        );
    }
    let bp_hi = Bpack::from_bytes(compile_to_bytes(&hs, &hi, &tok, &BuildOptions::default())).unwrap();
    let q_hi = tok.encode_text(&rare_terms);
    let (hi_all, _) = bp_hi.search_block_max_wand(&q_hi, None, None, 16);
    assert_eq!(hi_all.len(), 8);
    assert!(hi_all[0].score > 100.0, "expected high score >100, got {}", hi_all[0].score);
    let hi_min_fid = hi_all.iter().map(|h| h.fact_id).min().unwrap();

    let (hi_top1, _) = bp_hi.search_block_max_wand(&q_hi, None, None, 1);
    assert_eq!(hi_top1.len(), 1);
    assert_eq!(hi_top1[0].fact_id, hi_min_fid);
}

#[test]
fn issue_64_tombstone_bounds_and_trailing_padding_mask() {

    let mut tomb = Tombstone::new(5);
    // Out-of-bounds dense_ids within the same 64-bit word and beyond must be ignored.
    tomb.mark_dead(5);
    tomb.mark_dead(63);
    tomb.mark_dead(128);
    assert!(!tomb.is_dead(5));
    assert!(!tomb.is_dead(63));
    assert!(!tomb.is_dead(128));
    assert_eq!(tomb.dead_count(), 0);

    // Valid dense_ids work normally.
    tomb.mark_dead(0);
    tomb.mark_dead(4);
    assert!(tomb.is_dead(0));
    assert!(tomb.is_dead(4));
    assert_eq!(tomb.dead_count(), 2);

    // Save to disk, inject stray high padding bits in the trailing word, and verify
    // load_from_path masks them off cleanly.
    let tp = temp_path("issue64_tomb_padding.btomb");
    tomb.save_to_path(&tp).unwrap();
    let mut raw = std::fs::read(&tp).unwrap();
    assert_eq!(raw.len(), 20); // 12-byte header + 1 u64 word
    let mut word = u64::from_le_bytes(raw[12..20].try_into().unwrap());
    word |= !((1u64 << 5) - 1); // set all 59 trailing padding bits
    raw[12..20].copy_from_slice(&word.to_le_bytes());
    std::fs::write(&tp, &raw).unwrap();

    let loaded = Tombstone::load_from_path(&tp).unwrap();
    assert_eq!(loaded.dead_count(), 2, "trailing padding bits must be masked on load");
    assert!(loaded.is_dead(0));
    assert!(loaded.is_dead(4));
    assert!(!loaded.is_dead(5));
    assert!(!loaded.is_dead(63));

    let _ = std::fs::remove_file(&tp);
}

#[test]
fn issue_63_merge_v1_without_tokenizer_omits_phonetic_index_and_preserves_recall() {
    use babelea::bpack::{merge_bpacks, merge_bpacks_with_tokenizer, write_bpack_v1, Tombstone};
    use babelea::overlay::OverlayEngine;
    use babelea::reasoning::{extract_phonetic_tokens, PhoneticBpackIndex};
    use babelea::tokenizer::O200kTokenizer;

    let tok = O200kTokenizer::new();
    let mut s1 = Store::new();
    let mut i1 = Index::new();
    ingest(
        &mut s1,
        &mut i1,
        &SentenceAtomizer,
        &tok,
        "Legacy PostgreSQL database listens on port 5432.",
        "v1_pack",
        19_900,
    );
    let p_v1 = temp_path("issue63_v1.bpack");
    write_bpack_v1(&p_v1, &s1, &i1, &tok, &BuildOptions::default()).unwrap();
    let pack_v1 = Bpack::open(&p_v1).unwrap();
    assert!(!pack_v1.has_phonetic_index());

    let mut s2 = Store::new();
    let mut i2 = Index::new();
    ingest(
        &mut s2,
        &mut i2,
        &SentenceAtomizer,
        &tok,
        "Modern Redis cache expires keys after 600 seconds.",
        "v2_pack",
        20_100,
    );
    let p_v2 = temp_path("issue63_v2.bpack");
    write_bpack(&p_v2, &s2, &i2, &tok, &BuildOptions::default()).unwrap();
    let pack_v2 = Bpack::open(&p_v2).unwrap();
    assert!(pack_v2.has_phonetic_index());

    // 1) Merging a live v1 shard with tokenizer: None must omit TAG_PHONETIC_INDEX so fallback runs.
    let p_notok = temp_path("issue63_notok.bpack");
    merge_bpacks(
        &[(&pack_v1, None), (&pack_v2, None)],
        &p_notok,
        &BuildOptions::default(),
    )
    .unwrap();
    let m_notok = Bpack::open(&p_notok).unwrap();
    assert!(
        !m_notok.has_phonetic_index(),
        "merged v2 output must not emit empty/incomplete TAG_PHONETIC_INDEX when live v1 facts were merged without tokenizer"
    );

    let q_phon = extract_phonetic_tokens("データベースのポート");
    let pidx = PhoneticBpackIndex::build(&m_notok, &tok);
    assert!(!pidx.is_zero_copy_section());
    let ph_hits = pidx.search_cross_script(&m_notok, &q_phon, None, None, 4);
    assert!(
        ph_hits.iter().any(|h| tok.decode(&m_notok.fact_tokens(h.dense_id)).contains("PostgreSQL")),
        "PhoneticBpackIndex fallback must recall v1 fact after tokenizer: None merge"
    );

    let engine = OverlayEngine::open(&p_notok, None).unwrap();
    let (ov_hits, _) = engine.search(&tok, "データベースのポート", &[], None, 4);
    assert!(
        ov_hits.iter().any(|h| engine.hit_text(&tok, h).contains("PostgreSQL")),
        "OverlayEngine::search must recall v1 fact via phonetic fallback without Shard Bloom false pruning"
    );

    // 2) Re-merging m_notok without tokenizer still omits TAG_PHONETIC_INDEX; with tokenizer upgrades it.
    let p_remerge_notok = temp_path("issue63_remerge_notok.bpack");
    merge_bpacks(&[(&m_notok, None)], &p_remerge_notok, &BuildOptions::default()).unwrap();
    let m_remerge_notok = Bpack::open(&p_remerge_notok).unwrap();
    assert!(!m_remerge_notok.has_phonetic_index());

    let p_remerge_tok = temp_path("issue63_remerge_tok.bpack");
    merge_bpacks_with_tokenizer(
        &[(&m_notok, None)],
        &p_remerge_tok,
        Some(&tok),
        &BuildOptions::default(),
    )
    .unwrap();
    let m_remerge_tok = Bpack::open(&p_remerge_tok).unwrap();
    assert!(m_remerge_tok.has_phonetic_index());
    let pidx_up = PhoneticBpackIndex::build(&m_remerge_tok, &tok);
    assert!(pidx_up.is_zero_copy_section());
    let ph_up = pidx_up.search_cross_script(&m_remerge_tok, &q_phon, None, None, 4);
    assert!(
        ph_up.iter().any(|h| tok.decode(&m_remerge_tok.fact_tokens(h.dense_id)).contains("PostgreSQL")),
        "upgrading with tokenizer must populate TAG_PHONETIC_INDEX for previously merged v1 facts"
    );

    // 3) If all v1 facts are tombstoned, tokenizer: None merge still produces complete TAG_PHONETIC_INDEX.
    let mut dead_v1 = Tombstone::new(pack_v1.num_facts());
    for d in 0..pack_v1.num_facts() {
        dead_v1.mark_dead(d);
    }
    let p_dead_v1 = temp_path("issue63_dead_v1.bpack");
    merge_bpacks(
        &[(&pack_v1, Some(&dead_v1)), (&pack_v2, None)],
        &p_dead_v1,
        &BuildOptions::default(),
    )
    .unwrap();
    let m_dead_v1 = Bpack::open(&p_dead_v1).unwrap();
    assert!(m_dead_v1.has_phonetic_index());

    for p in [
        &p_v1,
        &p_v2,
        &p_notok,
        &p_remerge_notok,
        &p_remerge_tok,
        &p_dead_v1,
    ] {
        let _ = std::fs::remove_file(p);
    }
}
#[test]
fn issue65_phonetic_index_excludes_superseded_facts() {
    use babelea::reasoning::extract_phonetic_tokens;
    use babelea::tokenizer::O200kTokenizer;

    let tok = O200kTokenizer::new();
    let mut store = Store::new();
    let mut index = Index::new();

    // Older fact uses Kubernetes, later superseded by Nomad.
    let old_ids = ingest(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        &tok,
        "AlphaCluster runs Kubernetes.",
        "infra",
        19_500,
    );
    assert_eq!(old_ids.len(), 1);
    let new_ids = ingest(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        &tok,
        "AlphaCluster runs Nomad.",
        "infra",
        20_100,
    );
    store.apply_supersession(new_ids[0], old_ids[0]);
    assert!(
        store.get(old_ids[0]).unwrap().superseded_by.is_some(),
        "setup: older Kubernetes fact must be marked superseded in Store"
    );

    let bp = temp_path("issue65_phon_superseded.bpack");
    write_bpack(&bp, &store, &index, &tok, &BuildOptions::default()).unwrap();
    let pack = Bpack::open(&bp).unwrap();

    // Superseded fact must still be findable via contains_fact_id (for LSM shadowing),
    // yet must NOT be returned by phonetic cross-script search.
    assert!(pack.contains_fact_id(old_ids[0]));
    assert!(!pack.contains_fact_id(old_ids[0].wrapping_add(1)));

    let q_phon = extract_phonetic_tokens("クバネティス");
    assert!(
        !q_phon.is_empty(),
        "setup: Katakana query must yield phonetic tokens"
    );
    let hits = pack.search_phonetic_cross_script(&q_phon, None, None, 10);
    assert!(
        hits.iter().all(|h| h.fact_id != old_ids[0]),
        "superseded fact must never leak into phonetic cross-script search results"
    );

    let _ = std::fs::remove_file(&bp);
}

#[test]
fn issue65_multi_shard_lsm_shadowing_blocks_dead_superseded_and_facet_filtered_resurrection() {
    use babelea::bpack::{
        search_multi_shard_block_max_wand, search_multi_shard_phonetic_cross_script, Tombstone,
    };
    use babelea::reasoning::extract_phonetic_tokens;
    use babelea::tokenizer::O200kTokenizer;

    let tok = O200kTokenizer::new();
    let stmt = "Kubernetes cluster runs in Tokyo.";

    // Older shard (L2 base): contains `stmt` live under pack "ops" (facet bit 0).
    let mut s_old = Store::new();
    let mut i_old = Index::new();
    let old_ids = ingest(&mut s_old, &mut i_old, &SentenceAtomizer, &tok, stmt, "ops", 19_500);
    assert_eq!(old_ids.len(), 1);
    let fid = old_ids[0];
    let mut old_opts = BuildOptions::default();
    old_opts.pack_facets.insert("ops".to_string(), 0);
    let p_old = temp_path("issue65_lsm_old.bpack");
    write_bpack(&p_old, &s_old, &i_old, &tok, &old_opts).unwrap();
    let shard_old = Bpack::open(&p_old).unwrap();

    let q_toks = tok.encode_text("Kubernetes cluster Tokyo");
    let q_phon = extract_phonetic_tokens("クバネティス");

    // Sanity check: older shard alone matches both WAND and phonetic search.
    let (base_wand, _) =
        search_multi_shard_block_max_wand(&[(&shard_old, None)], &q_toks, None, 8);
    assert!(base_wand.iter().any(|h| h.fact_id == fid));
    let base_phon =
        search_multi_shard_phonetic_cross_script(&[(&shard_old, None)], &q_phon, None, 8);
    assert!(base_phon.iter().any(|h| h.fact_id == fid));

    // (1) Newer shard tombstones `fid` -> must NOT resurrect from older shard.
    let mut tomb_new = Tombstone::new(shard_old.num_facts());
    tomb_new.mark_dead(0);
    let (wand_dead, _) = search_multi_shard_block_max_wand(
        &[(&shard_old, None), (&shard_old, Some(&tomb_new))],
        &q_toks,
        None,
        8,
    );
    assert!(
        wand_dead.iter().all(|h| h.fact_id != fid),
        "WAND must not resurrect tombstoned fact from older shard"
    );
    let phon_dead = search_multi_shard_phonetic_cross_script(
        &[(&shard_old, None), (&shard_old, Some(&tomb_new))],
        &q_phon,
        None,
        8,
    );
    assert!(
        phon_dead.iter().all(|h| h.fact_id != fid),
        "phonetic search must not resurrect tombstoned fact from older shard"
    );

    // (2) Newer shard supersedes `fid` -> must NOT resurrect from older shard.
    let mut s_sup = Store::new();
    let mut i_sup = Index::new();
    let sup_old_ids = ingest(&mut s_sup, &mut i_sup, &SentenceAtomizer, &tok, stmt, "ops", 19_500);
    assert_eq!(sup_old_ids[0], fid);
    let sup_new_ids = ingest(
        &mut s_sup,
        &mut i_sup,
        &SentenceAtomizer,
        &tok,
        "Kubernetes cluster runs in Osaka.",
        "ops",
        20_100,
    );
    s_sup.apply_supersession(sup_new_ids[0], fid);
    assert!(s_sup.get(fid).unwrap().superseded_by.is_some());
    let p_sup = temp_path("issue65_lsm_sup.bpack");
    write_bpack(&p_sup, &s_sup, &i_sup, &tok, &old_opts).unwrap();
    let shard_sup = Bpack::open(&p_sup).unwrap();
    assert!(shard_sup.contains_fact_id(fid));

    let (wand_sup, _) = search_multi_shard_block_max_wand(
        &[(&shard_old, None), (&shard_sup, None)],
        &q_toks,
        None,
        8,
    );
    assert!(
        wand_sup.iter().all(|h| h.fact_id != fid),
        "WAND must not resurrect superseded fact from older shard"
    );
    let phon_sup = search_multi_shard_phonetic_cross_script(
        &[(&shard_old, None), (&shard_sup, None)],
        &q_phon,
        None,
        8,
    );
    assert!(
        phon_sup.iter().all(|h| h.fact_id != fid),
        "phonetic search must not resurrect superseded fact from older shard"
    );

    // (3) Newer shard moves `fid` to facet bit 1 ("archive") -> filtering by facet bit 0 ("ops")
    //     must NOT resurrect the older shard's facet-0 copy.
    let mut s_facet = Store::new();
    let mut i_facet = Index::new();
    let facet_ids =
        ingest(&mut s_facet, &mut i_facet, &SentenceAtomizer, &tok, stmt, "ops", 20_200);
    assert_eq!(facet_ids[0], fid);
    let mut facet_opts = BuildOptions::default();
    facet_opts.pack_facets.insert("ops".to_string(), 1);
    let p_facet = temp_path("issue65_lsm_facet.bpack");
    write_bpack(&p_facet, &s_facet, &i_facet, &tok, &facet_opts).unwrap();
    let shard_facet = Bpack::open(&p_facet).unwrap();

    let ops_mask = Some(1u64 << 0);
    let (wand_facet, _) = search_multi_shard_block_max_wand(
        &[(&shard_old, None), (&shard_facet, None)],
        &q_toks,
        ops_mask,
        8,
    );
    assert!(
        wand_facet.iter().all(|h| h.fact_id != fid),
        "WAND must not resurrect facet-reassigned fact from older shard"
    );
    let phon_facet = search_multi_shard_phonetic_cross_script(
        &[(&shard_old, None), (&shard_facet, None)],
        &q_phon,
        ops_mask,
        8,
    );
    assert!(
        phon_facet.iter().all(|h| h.fact_id != fid),
        "phonetic search must not resurrect facet-reassigned fact from older shard"
    );

    let _ = std::fs::remove_file(&p_old);
    let _ = std::fs::remove_file(&p_sup);
    let _ = std::fs::remove_file(&p_facet);
}
