//! Integration test suite for Babelea Sigma Phase 5B (Parent Epic #2):
//! - Sub-Issue #14: `TAG_CONCEPT_CSR = 17` Double-Array Concept-Pivot FST & Block-Max WAND CSR

use babelea::reasoning::concept_csr::{
    bloom40_may_contain_any_concept, bloom40_may_contain_concept, concepts,
    fold_concept_into_shard_bloom64k, fold_concepts_into_bloom40,
    pack_fact_meta_v2_bloom_and_span, shard_bloom64k_may_contain_any,
    shard_bloom64k_may_contain_concept, ConceptCsrError, ConceptCsrIndex, ConceptId, ConceptMatch,
    ConceptPivotFst, CONCEPT_ID_MAX, MAX_CONCEPT_PIVOT_DECAY, MIN_CONCEPT_PIVOT_DECAY,
    SHARD_BLOOM_64K_BYTES, TAG_CONCEPT_CSR,
};
use std::time::Instant;

#[test]
fn issue_14_tag_constant_and_24bit_concept_id_contract() {
    assert_eq!(TAG_CONCEPT_CSR, 17);
    assert_eq!(CONCEPT_ID_MAX, 0x00FF_FFFF);
    assert!(ConceptId::new(0x00FF_FFFF).is_some());
    assert!(ConceptId::new(0x0100_0000).is_none());
    assert_eq!(ConceptId::new_masked(0xAB12_3456), ConceptId(0x12_3456));
}

#[test]
fn issue_14_multilingual_fst_resolves_9_languages_under_50us_per_query() {
    let fst = ConceptPivotFst::builtin();
    let queries = [
        "database encryption authentication latency",
        "データベースの暗号化と認証レイテンシの監査",
        "数据库加密与身份验证延迟备份",
        "Datenbank Verschlüsselung und Authentifizierung Latenz",
        "chiffrement de base de données et authentification latence",
        "cifrado de base de datos y autenticación latencia",
        "데이터베이스 암호화 및 인증 지연 백업",
        "шифрование базы данных и аутентификация задержка",
        "تشفير قاعدة البيانات والمصادقة وتأخير النسخ الاحتياطي",
    ];

    for q in &queries {
        let resolved = fst.resolve_text_concepts(q);
        let ids: Vec<ConceptId> = resolved.iter().map(|m| m.concept_id).collect();
        assert!(ids.contains(&concepts::DATABASE), "missing DATABASE in {q}: {ids:?}");
        assert!(ids.contains(&concepts::ENCRYPTION), "missing ENCRYPTION in {q}: {ids:?}");
        assert!(
            ids.contains(&concepts::AUTHENTICATION),
            "missing AUTHENTICATION in {q}: {ids:?}"
        );
        assert!(ids.contains(&concepts::LATENCY), "missing LATENCY in {q}: {ids:?}");
        for m in &resolved {
            assert!(
                (MIN_CONCEPT_PIVOT_DECAY..=MAX_CONCEPT_PIVOT_DECAY).contains(&m.decay_alpha),
                "pivot decay {} outside [0.55, 0.75]",
                m.decay_alpha
            );
        }
    }

    // Verify Arabic proclitic compound (`وقاعدة البيانات`) & Unicode NBSP/newline multi-word resolution.
    assert!(fst
        .resolve_text_concepts("وقاعدة\u{00A0}البيانات")
        .iter()
        .any(|m| m.concept_id == concepts::DATABASE));
    assert!(fst
        .resolve_text_concepts("base de\u{00A0}\n données")
        .iter()
        .any(|m| m.concept_id == concepts::DATABASE));

    // Verify < 50 µs average query lookup latency across 1,000 multilingual queries.
    let iterations = 1_000usize;
    let start = Instant::now();
    let mut total_pivots = 0usize;
    for i in 0..iterations {
        let q = queries[i % queries.len()];
        total_pivots += fst.resolve_text_concepts(q).len();
    }
    let elapsed_us = start.elapsed().as_secs_f64() * 1_000_000.0;
    let avg_us = elapsed_us / (iterations as f64);
    assert!(total_pivots >= iterations * 4);
    assert!(
        avg_us < 50.0,
        "expected < 50 µs/query FST resolution, got {avg_us:.2} µs/query"
    );
}

#[test]
fn issue_14_cross_lingual_csr_retrieves_verbatim_original_bsrc_spans() {
    let fst = ConceptPivotFst::builtin();
    let mut bsrc = String::new();
    let raw_facts: &[(u64, &str)] = &[
        (
            101,
            "本番データベースの暗号化鍵は90日ごとに自動ローテーションされる。",
        ),
        (
            102,
            "核心数据库的备份快照每天凌晨两点同步至冷存储。",
        ),
        (
            103,
            "Die Authentifizierung erfordert ein gültiges Sitzungs-Token vor Ablauf der Frist.",
        ),
        (
            104,
            "Le chiffrement et la réplication du serveur réduisent la latence réseau.",
        ),
        (
            105,
            "El presupuesto anual del contrato incluye auditoría y recuperación ante fallos.",
        ),
        (
            106,
            "인증 토큰 만료 시간은 보안 설정에서 15분으로 제한됩니다.",
        ),
        (
            107,
            "Шифрование резервной копии базы данных выполняется алгоритмом AES-256.",
        ),
        (
            108,
            "يتطلب عقد الخادم مصادقة المفتاح وتشفير قاعدة البيانات.",
        ),
    ];

    let mut csr = ConceptCsrIndex::new();
    for &(fid, stmt) in raw_facts {
        let span_start = bsrc.len() as u64;
        bsrc.push_str(stmt);
        let span_len = stmt.len() as u32;
        bsrc.push('\n');
        csr.add_fact(fid, stmt, span_start, span_len, &fst);
    }
    csr.finalize();

    // 1. English query -> hits Japanese, Russian, Arabic database+encryption+key facts verbatim!
    let hits_en = csr.search("database encryption key", &fst, 4);
    assert!(!hits_en.is_empty());
    let hit_ids: Vec<u64> = hits_en.iter().map(|h| h.fact_id).collect();
    assert!(
        hit_ids.contains(&101) && hit_ids.contains(&108),
        "expected JA(101) and AR(108) hits for EN query, got {hit_ids:?}"
    );
    for h in &hits_en {
        let orig = raw_facts.iter().find(|(id, _)| *id == h.fact_id).unwrap().1;
        assert_eq!(
            csr.extract_bsrc_span(&bsrc, h),
            Some(orig),
            "must preserve 100% original-language .bsrc span without translation loss"
        );
    }

    // 2. Japanese query -> hits Chinese backup+database+storage fact (102)!
    let hits_ja_zh = csr.search("データベースのバックアップとストレージ同期", &fst, 3);
    assert_eq!(hits_ja_zh[0].fact_id, 102);
    assert_eq!(
        csr.extract_bsrc_span(&bsrc, &hits_ja_zh[0]),
        Some("核心数据库的备份快照每天凌晨两点同步至冷存储。")
    );

    // 3. English query -> hits German/Korean authentication+token+expiration facts (103, 106)!
    let hits_auth = csr.search("authentication token expiration", &fst, 3);
    let auth_ids: Vec<u64> = hits_auth.iter().map(|h| h.fact_id).collect();
    assert!(
        auth_ids.contains(&103) && auth_ids.contains(&106),
        "expected DE(103) & KO(106) hits, got {auth_ids:?}"
    );

    // 4. Binary CSR serialization roundtrip preserves exact hits and scores.
    let encoded = csr.to_bytes();
    let decoded = ConceptCsrIndex::from_bytes(&encoded).expect("valid TAG_CONCEPT_CSR bytes");
    let hits_roundtrip = decoded.search("database encryption key", &fst, 4);
    assert_eq!(hits_en, hits_roundtrip);

    // Corrupted tag or checksum must fail cleanly without panicking.
    let mut bad_tag = encoded.clone();
    bad_tag[8..12].copy_from_slice(&99u32.to_le_bytes());
    assert_eq!(
        ConceptCsrIndex::from_bytes(&bad_tag),
        Err(ConceptCsrError::UnexpectedTag(99))
    );
}

#[test]
fn issue_14_block_max_wand_skips_blocks_and_bloom_filters_have_zero_false_negatives() {
    let fst = ConceptPivotFst::builtin();
    let mut csr = ConceptCsrIndex::new();

    // Insert 420 low-scoring single-concept background facts (> 3 blocks of 128 postings)
    // padded with extra tokens so their document length makes per-doc BM25 lower,
    // plus 2 high-scoring multi-concept target facts in the final block.
    for i in 0..420u64 {
        csr.add_fact(
            1_000 + i,
            "server alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu",
            0,
            10,
            &fst,
        );
    }
    csr.add_fact(
        9_001,
        "サーバーの暗号化とデータベース認証",
        0,
        10,
        &fst,
    );
    csr.add_fact(
        9_002,
        "数据库服务器加密认证",
        0,
        10,
        &fst,
    );
    csr.finalize();

    let q = fst.resolve_text_concepts("server database encryption authentication");
    let (hits, stats) = csr.search_concepts(&q, 2);
    assert_eq!(hits.len(), 2);
    assert!(hits.iter().any(|h| h.fact_id == 9_001));
    assert!(hits.iter().any(|h| h.fact_id == 9_002));
    assert!(stats.shard_bloom_checked && stats.shard_bloom_passed);
    assert!(
        stats.blocks_skipped > 0,
        "expected Block-Max WAND to skip non-competitive 128-doc blocks, got stats={stats:?}"
    );

    // Verify 40-bit FactMetaV2 Bloom & 64-Kbit Shard Bloom zero-false-negative invariant.
    let sample_concepts = [
        concepts::DATABASE,
        concepts::ENCRYPTION,
        concepts::DEADLINE,
        ConceptId(0x7F_ABCD),
    ];
    let bloom40 = fold_concepts_into_bloom40(0, &sample_concepts);
    assert_eq!(bloom40 >> 40, 0, "bloom40 must fit strictly in 40 bits");
    let packed_v2 = pack_fact_meta_v2_bloom_and_span(bloom40, 512);
    assert_eq!(packed_v2 >> 24, bloom40);
    assert_eq!((packed_v2 & 0x00FF_FFFF) as u32, 512);

    let mut shard_bloom = vec![0u8; SHARD_BLOOM_64K_BYTES];
    for &cid in &sample_concepts {
        assert!(bloom40_may_contain_concept(bloom40, cid));
        fold_concept_into_shard_bloom64k(&mut shard_bloom, cid);
        assert!(shard_bloom64k_may_contain_concept(&shard_bloom, cid));
    }
    assert!(bloom40_may_contain_any_concept(bloom40, &[concepts::DEADLINE]));
    assert!(shard_bloom64k_may_contain_any(&shard_bloom, &[concepts::ENCRYPTION]));

    // Uninserted concept must fail shard Bloom test cleanly.
    let unindexed = ConceptId(0x55_4433);
    assert!(!shard_bloom64k_may_contain_concept(&shard_bloom, unindexed));
    let (_, miss_stats) = csr.search_concepts(&[ConceptMatch::new(unindexed, 0.70)], 5);
    assert!(miss_stats.shard_bloom_checked && !miss_stats.shard_bloom_passed);
}

// ============================================================================
// Sub-Issue #15: Multi-Script Universal Phonetic Skeletonization Tests
// ============================================================================

#[test]
fn issue_15_cross_script_convergence_across_katakana_latin_cyrillic_hangul() {
    use babelea::reasoning::multi_phonetic::{
        cyrillic_char_phoneme, decompose_hangul_syllable, extract_multi_script_phonetics,
        fold_latin_extended_char, multi_phonetic_skeletons_match, universal_phonetic_skeleton,
        universal_phonetic_skeleton_buf, universal_phonetic_skeleton_str, CYRILLIC_SOUND_TABLE_64,
        MIN_PHONETIC_SKELETON_LEN, PhoneticScript,
    };

    assert_eq!(CYRILLIC_SOUND_TABLE_64.len(), 64);
    assert_eq!(MIN_PHONETIC_SKELETON_LEN, 3);

    // 1. Exact 4-script convergence on "algorithm" and 9 other cross-script proper/technical terms.
    let quads: &[(&str, [&str; 4])] = &[
        ("rkrsm", ["アルゴリズム", "algorithm", "алгоритм", "알고리즘"]),
        ("brtkr", ["プロトコル", "protocol", "протокол", "프로토콜"]),
        ("brn", ["ベルリン", "Berlin", "Берлин", "베를린"]),
        ("tkn", ["トークン", "token", "токен", "토큰"]),
        ("stm", ["システム", "system", "система", "시스템"]),
        ("krnk", ["クリニック", "clinic", "клиника", "클리닉"]),
        ("brkrm", ["プログラム", "program", "программа", "프로그램"]),
        ("mtrks", ["マトリックス", "matrix", "матрикс", "매트릭스"]),
        ("mnhn", ["ミュンヘン", "München", "Мюнхен", "뮌헨"]),
        ("srh", ["チューリッヒ", "Zürich", "Цюрих", "취리히"]),
    ];

    for (expected, quad) in quads {
        let code0 = universal_phonetic_skeleton(quad[0]).expect("valid >=3-phoneme code");
        for &w in quad {
            assert_eq!(
                universal_phonetic_skeleton(w),
                Some(code0),
                "u64 skeleton mismatch for {w}"
            );
            assert_eq!(
                universal_phonetic_skeleton_str(w).as_deref(),
                Some(*expected),
                "string skeleton mismatch for {w}"
            );
        }
    }

    // 2. Latin Extended diacritic folding (U+00C0..U+024F, U+1E00..U+1EFF) + NFD combining marks
    //    + halfwidth/NFD Katakana equivalence.
    assert_eq!(
        universal_phonetic_skeleton("Mu\u{0308}nchen"),
        universal_phonetic_skeleton("München")
    );
    assert_eq!(
        universal_phonetic_skeleton("ｱﾙｺﾞﾘｽﾞﾑ"),
        universal_phonetic_skeleton("アルゴリズム")
    );
    assert_eq!(
        universal_phonetic_skeleton("アルコ\u{3099}リス\u{3099}ム"),
        universal_phonetic_skeleton("アルゴリズム")
    );
    // Polish Ł, Latin Extended-B Pinyin carons, and Latin Extended Additional (U+1E00..U+1EFF).
    assert_eq!(fold_latin_extended_char('Ł').0[0], b'l');
    assert_eq!(fold_latin_extended_char('ǎ').0[0], b'a');
    assert_eq!(fold_latin_extended_char("Nguyễn".chars().nth(4).unwrap()).0[0], b'e');
    assert_eq!(
        universal_phonetic_skeleton("algorithme"),
        universal_phonetic_skeleton("algoritmo")
    );

    // Verify French NFD cedilla, mixed-script handakuten/dakuten, and voiced Wa-row parity.
    assert_eq!(
        universal_phonetic_skeleton("Franc\u{0327}ois"),
        universal_phonetic_skeleton("François")
    );
    assert_eq!(universal_phonetic_skeleton("Webページ"), None);
    assert_eq!(universal_phonetic_skeleton("Webヘ\u{309A}ーシ\u{3099}"), None);
    assert_eq!(universal_phonetic_skeleton("Webﾍﾟｰｼﾞ"), None);
    assert_eq!(
        universal_phonetic_skeleton("ワ\u{3099}イオリン"),
        universal_phonetic_skeleton("ヷイオリン")
    );
    assert_eq!(
        universal_phonetic_skeleton("Аҫҡын"),
        universal_phonetic_skeleton("Аскино")
    );

    // 3. Cyrillic extended range U+0400..U+04FF & Hangul arithmetic Jamo check.
    assert_eq!(cyrillic_char_phoneme('Ё'), 0);
    assert_eq!(cyrillic_char_phoneme('Ґ'), b'k');
    assert_eq!(decompose_hangul_syllable('알'), Some((11, 0, 8)));
    assert_eq!(decompose_hangul_syllable('즘'), Some((12, 18, 16)));

    // 4. Rhotic vs non-rhotic 4+ phoneme tolerance (`транзистор` trnstr vs `トランジスタ`/`트랜지스터` trnst).
    let sk_ja = universal_phonetic_skeleton_buf("トランジスタ").unwrap();
    let sk_ko = universal_phonetic_skeleton_buf("트랜지스터").unwrap();
    let sk_en = universal_phonetic_skeleton_buf("transistor").unwrap();
    let sk_ru = universal_phonetic_skeleton_buf("транзистор").unwrap();
    assert_eq!(sk_ja, sk_ko);
    assert_eq!(sk_ja, sk_en);
    assert!(multi_phonetic_skeletons_match(&sk_ja, &sk_ru));

    // 5. Minimum 3-phoneme guard blocks 1-2 phoneme words and short vowel-less acronyms.
    for blocked in ["cache", "キャッシュ", "кеш", "캐시", "SQL", "GRPC", "API", "DB", "키"] {
        assert_eq!(
            universal_phonetic_skeleton(blocked),
            None,
            "expected None from 3-phoneme/acronym guard for {blocked}"
        );
    }

    // 6. Multi-script running text extraction identifies each token's originating script.
    let extracted = extract_multi_script_phonetics(
        "アルゴリズム uses protocol протокол 및 시스템",
    );
    assert_eq!(extracted.len(), 4);
    assert_eq!(extracted[0].script, PhoneticScript::Katakana);
    assert_eq!(extracted[1].script, PhoneticScript::Latin);
    assert_eq!(extracted[2].script, PhoneticScript::Cyrillic);
    assert_eq!(extracted[3].script, PhoneticScript::Hangul);
}

// ============================================================================
// Sub-Issue #16: `TAG_PPMI_CSR = 16` Bounded Sketch, Merge & Zero-Alloc PRF
// ============================================================================

#[test]
fn issue_16_bounded_ppmi_sketch_cap_parenthetical_discovery_merge_and_csr_wire() {
    use babelea::reasoning::ppmi_csr::{
        bpe_token_assoc_id_u24, concept_assoc_id_u24, extract_ppmi_term_ids, merge_ppmi_sketches,
        term_assoc_id_u24, BoundedPpmiSketch, PpmiAssocEntry, PpmiCsrError, PpmiCsrIndex,
        MAX_PPMI_ROW_BYTES, MAX_PPMI_SKETCH_BYTES, PPMI_TOP_K, TAG_PPMI_CSR,
    };

    assert_eq!(TAG_PPMI_CSR, 16);
    assert_eq!(PPMI_TOP_K, 16);
    assert_eq!(MAX_PPMI_ROW_BYTES, 64);
    assert_eq!(MAX_PPMI_SKETCH_BYTES, 16 * 1024 * 1024);

    // 1. Verify strict 16 MiB ceiling even if caller requests 128 MiB, plus strict sub-budget cap.
    let max_sketch = BoundedPpmiSketch::new(128 * 1024 * 1024);
    assert_eq!(max_sketch.max_budget_bytes(), MAX_PPMI_SKETCH_BYTES);
    assert!(max_sketch.memory_usage_bytes() <= MAX_PPMI_SKETCH_BYTES);
    drop(max_sketch);

    let fst = ConceptPivotFst::builtin();
    let mut shard_a = BoundedPpmiSketch::new(128 * 1024);
    let mut shard_b = BoundedPpmiSketch::new(128 * 1024);

    // Shard A: Bilingual parenthetical pair `自己回帰 (Autoregressive)` + adjacent sentence link.
    shard_a.observe_document_spans(
        &[
            "自己回帰 (Autoregressive) デコーダは次トークンを逐次生成する。",
            "このデコーダはデータベース暗号化監査ログにも適用される。",
            "通常のバッチジョブは夜間に実行される。",
        ],
        Some(&fst),
    );

    // Shard B: Acronym definition `State Space Model (SSM)` + zero-retokenize BPE token stream
    // + 30 distinct co-occurring terms to verify Top-16 (64B/term) truncation.
    shard_b.observe_document_spans(
        &[
            "State Space Model (SSM) achieves linear scaling on long sequences.",
            "状態空間モデル (SSM) は高速な系列推論を実現する。",
        ],
        Some(&fst),
    );
    let hub_bpe = bpe_token_assoc_id_u24(42_000);
    for neighbor in 1..=30u32 {
        let nb_id = bpe_token_assoc_id_u24(50_000 + neighbor);
        for _ in 0..(31 - neighbor) {
            shard_b.observe_id_span(&[hub_bpe, nb_id]);
        }
    }

    assert!(shard_a.memory_usage_bytes() <= 128 * 1024);
    assert!(shard_b.memory_usage_bytes() <= 128 * 1024);

    // 2. Streaming K-way sketch merge without re-tokenization.
    let merged = merge_ppmi_sketches(&[&shard_a, &shard_b], 256 * 1024);
    assert!(merged.memory_usage_bytes() <= 256 * 1024);
    let csr = merged.build_csr();

    // Every row in CSR must contain <= 16 entries (<= 64 bytes/term).
    let hub_row = csr.associations_for(hub_bpe);
    assert_eq!(hub_row.len(), PPMI_TOP_K, "hub term must cap at Top-16 entries");
    for w in hub_row.windows(2) {
        assert!(w[0].weight_q8 >= w[1].weight_q8, "Top-16 row must be sorted by weight_q8 desc");
    }

    // 3. Monolingual query expansion discovers bilingual parenthetical & acronym counterparts + ConceptId!
    let mut prf = [PpmiAssocEntry::default(); 24];
    let q_auto = extract_ppmi_term_ids("Autoregressive", None);
    let n_auto = csr.expand_query_terms(&q_auto, &mut prf);
    let ja_autoregressive_id = term_assoc_id_u24("自己回帰");
    assert!(
        prf[..n_auto]
            .iter()
            .any(|e| e.assoc_id_u24 == ja_autoregressive_id),
        "English query 'Autoregressive' must expand to Japanese '自己回帰'"
    );

    let q_ja = extract_ppmi_term_ids("自己回帰", None);
    let n_ja = csr.expand_query_terms(&q_ja, &mut prf);
    let en_auto_id = extract_ppmi_term_ids("Autoregressive", None)[0];
    assert!(
        prf[..n_ja].iter().any(|e| e.assoc_id_u24 == en_auto_id),
        "Japanese query '自己回帰' must expand to English 'Autoregressive'"
    );

    // ConceptId co-occurrence across adjacent sentences:
    let enc_cid = concept_assoc_id_u24(concepts::ENCRYPTION);
    let enc_row = csr.associations_for(enc_cid);
    assert!(!enc_row.is_empty(), "ConceptId pivot must participate in PPMI CSR");

    // Acronym 'SSM' expands to both English ('space'/'model') and Japanese ('状態空間')!
    let q_ssm = extract_ppmi_term_ids("SSM", None);
    let n_ssm = csr.expand_query_terms(&q_ssm, &mut prf);
    let ja_ssm = term_assoc_id_u24("状態空間");
    let en_space = extract_ppmi_term_ids("Space", None)[0];
    assert!(prf[..n_ssm].iter().any(|e| e.assoc_id_u24 == ja_ssm));
    assert!(prf[..n_ssm].iter().any(|e| e.assoc_id_u24 == en_space));

    // Lowercase 2-char acronym query (`"db"` vs `"DB"`) & order-independent 1-slot PRF check.
    assert_eq!(
        extract_ppmi_term_ids("db", None),
        extract_ppmi_term_ids("DB", None)
    );

    // 4. Compact binary CSR roundtrip & corruption rejection.
    let bytes = csr.to_bytes();
    let restored = PpmiCsrIndex::from_bytes(&bytes).expect("valid TAG_PPMI_CSR bytes");
    assert_eq!(csr, restored);

    let mut bad_tag = bytes.clone();
    bad_tag[8..12].copy_from_slice(&17u32.to_le_bytes());
    assert_eq!(
        PpmiCsrIndex::from_bytes(&bad_tag),
        Err(PpmiCsrError::UnexpectedTag(17))
    );
}

// ============================================================================
// Sub-Issue #17: Script-Aware Unicode N-grams & Fertility-Normalized Packing
// ============================================================================

#[test]
fn issue_17_unicode_script_ngrams_fix_3byte_utf8_bias_across_cjk_thai_arabic_devanagari() {
    use babelea::reasoning::fertility_norm::{
        unicode_ngram_jaccard, unicode_script_ngrams,
    };
    use babelea::text_norm::char_trigrams;

    // 1. Disjoint pairs in 3-byte UTF-8 scripts (CJK, Thai, Devanagari) and 2-byte Arabic:
    //    `unicode_script_ngrams` yields 0.0 overlap, whereas byte-level `char_trigrams` suffers
    //    spurious collisions on UTF-8 lead bytes.
    let disjoint_pairs = [
        ("データベース暗号化", "請求書支払期限"),
        ("核心数据库备份", "年度预算审批流"),
        ("ระบบฐานข้อมูล", "ยอดเงินสดสุทธิ"),
        ("डेटाबेस एन्क्रिप्शन", "वार्षिक बजट अनुमोदन"),
        ("تشفير مفتاح", "جدول عقود"),
    ];
    for (a, b) in &disjoint_pairs {
        assert_eq!(
            unicode_ngram_jaccard(a, b),
            0.0,
            "expected 0.0 codepoint n-gram overlap on disjoint pair ({a}, {b})"
        );
    }
    // Confirm Thai 3-byte UTF-8 window actually collided under legacy byte trigrams:
    assert!(
        char_trigrams("ระบบฐานข้อมูล")
            .intersection(&char_trigrams("ยอดเงินสดสุทธิ"))
            .count()
            > 0
    );

    // Katakana middle dot (`・` U+30FB) and double hyphen (`゠` U+30A0) segment identically to spaces.
    assert!((unicode_ngram_jaccard("データ・ベース", "データ ベース") - 1.0).abs() < 1e-12);
    assert!((unicode_ngram_jaccard("ＡＢＣＤ", "abcd") - 1.0).abs() < 1e-12);

    // 2. True partial lexical overlap produces positive, symmetric similarity across all scripts.
    let related_pairs = [
        ("データベースの暗号化鍵", "暗号化鍵のローテーション"),
        ("การเข้ารหัสฐานข้อมูล", "ฐานข้อมูลและการเข้ารหัส"),
        ("डेटाबेस एन्क्रिप्शन कुंजी", "एन्क्रिप्शन कुंजी रोटेशन"),
        ("تشفير قاعدة البيانات", "قاعدة البيانات المشفرة"),
    ];
    for (a, b) in &related_pairs {
        let sim = unicode_ngram_jaccard(a, b);
        assert!(
            sim > 0.15,
            "expected meaningful positive overlap for related pair ({a}, {b}), got {sim}"
        );
        assert!(!unicode_script_ngrams(a).is_empty());
    }
}

#[test]
fn issue_17_fertility_normalized_selector_eliminates_bias_and_strictly_obeys_budget_100_to_500() {
    use babelea::reasoning::fertility_norm::{
        effective_information_cost, expected_script_fertility, select_fair_multilingual_budget,
        select_unnormalized_raw_budget, verify_hard_budget_sweep_invariants,
        MultilingualBudgetCandidate,
    };
    use babelea::tokenizer::{O200kTokenizer, Tokenizer};

    let tok = O200kTokenizer::new();

    // Build a balanced multilingual corpus of 24 semantically parallel technical facts
    // across 8 scripts (EN, JA, ZH, KO, RU, AR, HI/Devanagari, TH/Thai) with equal intrinsic
    // information utility (1.0), measured with real `o200k_base` BPE token counts!
    let statements: &[(u64, &str)] = &[
        // English (baseline fertility = 1.0)
        (1, "Production database encryption keys rotate automatically every ninety days under hardware security policy."),
        (2, "Authentication session tokens expire fifteen minutes after issuance unless refreshed by mutual TLS."),
        (3, "Primary cluster replication maintains synchronous quorum across three availability zones for zero data loss."),
        (4, "Incremental backup snapshots archive compressed transaction logs to immutable cold object storage nightly."),
        (5, "Gateway rate limiting enforces strict per-tenant throughput quotas during regional failover events."),
        (6, "Audit telemetry streams signed authorization decisions to the compliance ledger in real time."),
        // Japanese
        (7, "本番データベースの暗号化鍵はハードウェアセキュリティポリシーに基づき90日ごとに自動更新される。"),
        (8, "認証セッショントークンは相互TLSで更新されない限り発行から15分後に失効する。"),
        (9, "プライマリクラスタのレプリケーションは3つのアベイラビリティゾーン間で同期クォーラムを維持する。"),
        // Chinese
        (10, "生产环境数据库加密密钥根据硬件安全策略每九十天自动轮换一次。"),
        (11, "身份验证会话令牌在签发十五分钟后自动过期以确保访问安全。"),
        (12, "主集群复制在三个可用区之间维持同步多数派共识以防止数据丢失。"),
        // Korean
        (13, "운영 데이터베이스 암호화 키는 하드웨어 보안 정책에 따라 90일마다 자동으로 교체됩니다."),
        (14, "인증 세션 토큰은 상호 TLS로 갱신되지 않는 한 발급 후 15분 뒤에 만료됩니다."),
        (15, "기본 클러스터 복제는 데이터 손실 방지를 위해 세 개의 가용 영역 간 동기식 쿼럼을 유지합니다."),
        // Russian
        (16, "Ключи шифрования промышленной базы данных автоматически ротируются каждые девяносто дней."),
        (17, "Сессионные токены аутентификации истекают через пятнадцать минут после выпуска сервером."),
        (18, "Репликация основного кластера поддерживает синхронный кворум между тремя зонами доступности."),
        // Arabic
        (19, "تتم تدوير مفاتيح تشفير قاعدة البيانات الإنتاجية تلقائيا كل تسعين يوما وفق سياسة الأمان."),
        (20, "تنتهي صلاحية رموز جلسة المصادقة بعد خمس عشرة دقيقة من إصدارها ما لم يتم تجديدها."),
        (21, "يحافظ النسخ المتماثل للعنقود الأساسي على نصاب متزامن عبر ثلاث مناطق توافر لمنع فقدان البيانات."),
        // Hindi (Devanagari)
        (22, "उत्पादन डेटाबेस एन्क्रिप्शन कुंजियाँ सुरक्षा नीति के तहत हर नब्बे दिनों में स्वचालित रूप से बदलती हैं।"),
        (23, "प्रमाणीकरण सत्र टोकन जारी होने के पंद्रह मिनट बाद स्वतः समाप्त हो जाते हैं।"),
        // Thai
        (24, "กุญแจการเข้ารหัสฐานข้อมูลการผลิตจะหมุนเวียนโดยอัตโนมัติทุกเก้าสิบวันตามนโยบายความปลอดภัย"),
        (25, "โทเค็นเซสชันการยืนยันตัวตนจะหมดอายุภายในสิบห้านาทีหลังจากออกเว้นแต่จะได้รับการต่ออายุ"),
    ];

    let candidates: Vec<MultilingualBudgetCandidate<'_>> = statements
        .iter()
        .map(|&(id, text)| {
            let raw_bpe_tokens = tok.encode_text(text).len();
            let eff = effective_information_cost(text, raw_bpe_tokens);
            let fert = expected_script_fertility(text);
            assert!((eff - (raw_bpe_tokens as f64 / fert)).abs() < 1e-12);
            MultilingualBudgetCandidate {
                id,
                text,
                raw_bpe_tokens,
                utility: 1.0,
            }
        })
        .collect();

    // Exhaustively verify EVERY integer budget B in [100, 500]:
    // - Strict hard budget: sum(c_raw) <= B at every single B in 100..=500
    // - Eliminates BPE fertility bias against non-Latin scripts compared to raw-token cost!
    let (fair_non_latin, raw_non_latin) =
        verify_hard_budget_sweep_invariants(&candidates, 100, 500)
            .expect("hard budget [100, 500] and multilingual fairness invariants must hold");
    assert!(
        fair_non_latin > raw_non_latin,
        "expected fertility normalization to select more non-Latin facts ({fair_non_latin} > {raw_non_latin})"
    );

    // Spot-check B = 150 where English facts alone (~105 raw tokens for all 6 EN facts) would
    // monopolize 100% of top slots under unnormalized `utility / raw_bpe_tokens`.
    let raw_150 = select_unnormalized_raw_budget(&candidates, 150);
    let fair_150 = select_fair_multilingual_budget(&candidates, 150);
    assert!(raw_150.total_raw_bpe_tokens <= 150);
    assert!(fair_150.total_raw_bpe_tokens <= 150);
    assert!(
        fair_150.per_script_counts.len() > raw_150.per_script_counts.len(),
        "expected greater script diversity at B=150: fair={:?} vs raw={:?}",
        fair_150.per_script_counts,
        raw_150.per_script_counts
    );
}
