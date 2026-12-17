//! Integration tests for Babelea Sigma Phase 8B:
//! - Sub-Issue #36: Pure-Rust zero-dependency `no_std + alloc`-compatible `.bvocab` BPE codec (`BvocabCodec` & `BvocabView<'a>`)
//! - Sub-Issue #37: Hardware-adaptive AVX2 / NEON / WASM128 bit-parallel SIMD kernels (`simd_kernels`)
//! - Sub-Issue #38: 4KiB `PagedCacheBacking` with Clock eviction & per-page FNV-1a verification (`paged_backing`)

use babelea::atomize::SentenceAtomizer;
use babelea::bpack::{compile_to_bytes, Bpack, BuildOptions};
use babelea::fact::fnv1a;
use babelea::index::Index;
use babelea::ingest::ingest;
use babelea::store::Store;
use babelea::tokenizer::bvocab::{
    BvocabCodec, BvocabError, BvocabView, PreTokenizerMode, BVOCAB_MAGIC,
};
use babelea::tokenizer::{O200kTokenizer, PluggableBpeTokenizer, Tokenizer, O200K_DELIMITER};

fn extract_o200k_rank_entries() -> Vec<(Vec<u8>, u32)> {
    let bpe = tiktoken_rs::o200k_base().expect("load o200k_base");
    let all_ranks: Vec<u32> = (0u32..199_998u32).collect();
    let entries: Vec<(Vec<u8>, u32)> = bpe
        ._decode_native_and_split(all_ranks)
        .enumerate()
        .map(|(rank, bytes)| (bytes, rank as u32))
        .collect();
    assert_eq!(entries.len(), 199_998);
    entries
}

fn extract_cl100k_rank_entries() -> Vec<(Vec<u8>, u32)> {
    let bpe = tiktoken_rs::cl100k_base().expect("load cl100k_base");
    let all_ranks: Vec<u32> = (0u32..100_256u32).collect();
    let entries: Vec<(Vec<u8>, u32)> = bpe
        ._decode_native_and_split(all_ranks)
        .enumerate()
        .map(|(rank, bytes)| (bytes, rank as u32))
        .collect();
    assert_eq!(entries.len(), 100_256);
    entries
}

fn restamp_bvocab_checksums(bin: &mut [u8]) {
    let hdr_crc = fnv1a(&bin[0..48]);
    let pay_crc = fnv1a(&bin[64..]);
    bin[48..56].copy_from_slice(&hdr_crc.to_le_bytes());
    bin[56..64].copy_from_slice(&pay_crc.to_le_bytes());
}

fn compile_single_fact_pack<T: Tokenizer>(tok: &T, fact: &str) -> Bpack {
    let mut store = Store::new();
    let mut index = Index::new();
    ingest(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        tok,
        fact,
        "phase8b-audit",
        20_000,
    );
    let bytes = compile_to_bytes(&store, &index, tok, &BuildOptions::default());
    Bpack::from_bytes(bytes).expect("valid compiled .bpack")
}

#[test]
fn bvocab_o200k_exact_encode_and_decode_parity_across_ascii_japanese_code_and_numbers() {
    let entries = extract_o200k_rank_entries();
    let reference = O200kTokenizer::new();
    let codec = BvocabCodec::from_rank_entries(&entries, O200K_DELIMITER);

    assert_eq!(codec.vocab_size(), 199_998);
    assert_eq!(codec.delimiter(), O200K_DELIMITER);
    assert_eq!(codec.id(), reference.id());
    assert_eq!(codec.merge_rules().len(), 199_998 - 256);

    let bin = codec.to_bvocab_bytes();
    assert_eq!(&bin[0..8], &BVOCAB_MAGIC);
    let view = BvocabView::from_bytes(&bin).expect("valid zero-copy BvocabView");
    assert_eq!(view.num_pieces(), 199_998);
    assert_eq!(view.num_merges(), 199_998 - 256);
    assert_eq!(view.id(), reference.id());

    let ref_pack = compile_single_fact_pack(&reference, "Babelea Sigma Phase 8B pack parity.");
    assert!(ref_pack.verify_tokenizer(&codec));
    assert!(ref_pack.verify_tokenizer(&view));
    let codec_pack = compile_single_fact_pack(&codec, "Babelea Sigma Phase 8B pack parity.");
    assert!(codec_pack.verify_tokenizer(&reference));

    let mut tampered_o200k = entries.clone();
    let idx_a = tampered_o200k.iter().position(|(p, _)| p == b"a").unwrap();
    let idx_b = tampered_o200k.iter().position(|(p, _)| p == b"b").unwrap();
    let rank_a = tampered_o200k[idx_a].1;
    tampered_o200k[idx_a].1 = tampered_o200k[idx_b].1;
    tampered_o200k[idx_b].1 = rank_a;
    let tampered_codec = BvocabCodec::try_from_rank_entries(&tampered_o200k, O200K_DELIMITER).unwrap();
    assert_ne!(tampered_codec.id(), reference.id());
    assert!(!ref_pack.verify_tokenizer(&tampered_codec));

    let o200k_raw = codec.clone().with_pre_tokenizer(PreTokenizerMode::RawBytes);
    assert_ne!(o200k_raw.id(), reference.id());
    assert!(!ref_pack.verify_tokenizer(&o200k_raw));

    let corpus: &[&str] = &[
        "",
        "!",
        " ",
        "   ",
        "   trailing_space   ",
        "\n",
        "\r\n\r\n  indented\n\nnext",
        "Hello, World! Don't worry—we're testing THEY'RE, I'M, YOU'LL, IT'S, WE'VE, HE'D.",
        "Literal special token <|endoftext|> and <|endofprompt|> inside ordinary fact text!",
        "Babelea Σ: deterministic token-space knowledge layer one level above RAG (v0.2.0).",
        "本日は2026年12月16日です。Babelea Σ（シグマ）の純Rust製 .bvocab BPEエンコーダを検証します。",
        "東京特許許可局局長、オーケストレーターとイラストレーターの音韻スケルトン照合（EDINET・０１２３４５６７８９）。",
        "濁点結合文字テスト: か\u{3099}き\u{3099}く\u{3099}け\u{3099}こ\u{3099} vs がぎぐげご・半角ｶﾀｶﾅ・全角スペース\u{3000}区切り！",
        "日本語とEnglishの混在文章:あA、Aあ、漢字ABC漢字、カタカナ12345abc!",
        "pub fn rank_popcnt_64b(block: &[u8; 64], byte_limit: usize) -> u32 {\n    block[..byte_limit.min(64)].iter().map(|b| b.count_ones()).sum()\n}\r\n",
        "SELECT fact_id, score FROM bpack_postings WHERE doc_id >= 199999 AND tag IN ('BVOC', 'BPACK') ORDER BY score DESC LIMIT 32;",
        "https://github.com/deshihito/Babelea-preview/pulls?q=is%3Apr+is%3Aopen+///path//to///file\r\n",
        "{\"magic\":\"BVOC\\u0000\\u0001\\u0000\\u0000\",\"ranks\":[0,1,255,199997],\"ok\":true}",
        "0 1 12 123 1234 12345 123456 1234567 12345678901234567890",
        "-3.141592653589793e-12 + 0xdead_beef_cafe_babe / 2026-12-16T16:22:04+09:00 ($19,999.95)",
        "ǅenan ǈubljana café naïve résumé 🚀🔥🦀👨‍👩‍👧‍👦 café\u{0301}",
    ];

    for &sample in corpus {
        let expected_ids = reference.encode_text(sample);
        let codec_ids = codec.encode_text(sample);
        let view_ids = view.encode_text(sample);

        assert_eq!(
            codec_ids, expected_ids,
            "BvocabCodec token ID mismatch on sample: {sample:?}"
        );
        assert_eq!(
            view_ids, expected_ids,
            "BvocabView zero-copy token ID mismatch on sample: {sample:?}"
        );
        assert!(
            !codec_ids.contains(&codec.delimiter()),
            "delimiter leaked into encoded tokens for {sample:?}"
        );

        let expected_decoded = reference.decode(&expected_ids);
        assert_eq!(codec.decode_tokens(&codec_ids), expected_decoded);
        assert_eq!(codec.decode(&codec_ids), expected_decoded);
        assert_eq!(view.decode_tokens(&view_ids), expected_decoded);
        assert_eq!(view.decode(&view_ids), expected_decoded);
        assert_eq!(expected_decoded, sample);
    }

    let mut packed = codec.encode_fact("first atomic fact").tokens;
    packed.push(codec.delimiter());
    packed.extend(codec.encode_fact("second atomic fact").tokens);
    assert_eq!(codec.decode(&packed), reference.decode(&packed));
    assert_eq!(view.decode(&packed), "first atomic fact<|endoftext|>second atomic fact");
}

#[test]
fn bvocab_cl100k_mode_parity_and_sparse_high_ranks_and_corruption_guards() {
    let cl_entries = extract_cl100k_rank_entries();
    let cl_ref = PluggableBpeTokenizer::cl100k_base().unwrap();
    let cl_codec = BvocabCodec::from_rank_entries(&cl_entries, cl_ref.delimiter())
        .with_id("cl100k_base:bvocab-1")
        .with_pre_tokenizer(PreTokenizerMode::Cl100k);
    assert_eq!(cl_codec.id(), "cl100k_base:bvocab-1");
    let cl_bytes = cl_codec.to_bvocab_bytes();
    let cl_view = BvocabView::from_bytes(&cl_bytes).unwrap();

    for sample in [
        "Babelea cl100k_base parity check: 2026-12-16!",
        "日本語とEnglishの混在コード: fn main() { println!(\"1234567\"); }\n",
        "We're verifying contractions: don't, I'll, they've, it's.",
    ] {
        let expected = cl_ref.encode_text(sample);
        assert_eq!(cl_codec.encode_text(sample), expected, "cl100k mismatch on {sample:?}");
        assert_eq!(cl_view.encode_text(sample), expected);
        assert_eq!(cl_view.decode_tokens(&expected), sample);
    }

    let mut sparse_entries: Vec<(Vec<u8>, u32)> =
        (0u32..=255u32).map(|b| (vec![b as u8], b * 10_000 + 7)).collect();
    sparse_entries.push(("Σ".as_bytes().to_vec(), 5_000_000));
    let sparse_codec = BvocabCodec::try_from_rank_entries(&sparse_entries, u32::MAX).unwrap();
    let sparse_bin = sparse_codec.to_bvocab_bytes();
    let sparse_reloaded = BvocabCodec::from_bvocab_bytes(&sparse_bin).unwrap();
    let ids = sparse_reloaded.encode_text("Babelea Σ!");
    assert!(ids.contains(&5_000_000));
    assert_eq!(sparse_reloaded.decode_tokens(&ids), "Babelea Σ!");

    assert!(matches!(
        BvocabView::from_bytes(&sparse_bin[..32]),
        Err(BvocabError::Truncated)
    ));
    let mut bad_magic = sparse_bin.clone();
    bad_magic[0] = b'X';
    assert!(matches!(
        BvocabView::from_bytes(&bad_magic),
        Err(BvocabError::InvalidMagic)
    ));
    let mut bad_payload = sparse_bin;
    let mid = bad_payload.len() / 2;
    bad_payload[mid] ^= 0x04;
    assert!(matches!(
        BvocabView::from_bytes(&bad_payload),
        Err(BvocabError::PayloadChecksumMismatch { .. })
    ));
}

#[test]
fn bvocab_adversarial_content_bound_tokenizer_id_byte_coverage_and_decode_table_guards() {
    let base_entries: Vec<(Vec<u8>, u32)> = (0u32..=255u32).map(|b| (vec![b as u8], b)).collect();
    let mut swapped_entries = base_entries.clone();
    swapped_entries[b'a' as usize].1 = b'b' as u32;
    swapped_entries[b'b' as usize].1 = b'a' as u32;

    let codec_a = BvocabCodec::try_from_rank_entries(&base_entries, 500).unwrap();
    let codec_swapped = BvocabCodec::try_from_rank_entries(&swapped_entries, 500).unwrap();
    let codec_delim = BvocabCodec::try_from_rank_entries(&base_entries, 501).unwrap();
    let codec_cl100k = codec_a.clone().with_pre_tokenizer(PreTokenizerMode::Cl100k);
    let codec_raw = codec_a.clone().with_pre_tokenizer(PreTokenizerMode::RawBytes);

    assert_ne!(codec_a.id(), codec_swapped.id());
    assert_ne!(codec_a.id(), codec_delim.id());
    assert_ne!(codec_a.id(), codec_cl100k.id());
    assert_ne!(codec_a.id(), codec_raw.id());
    assert_ne!(codec_cl100k.id(), codec_raw.id());

    let pack_a = compile_single_fact_pack(&codec_a, "alpha beta fact");
    assert!(pack_a.verify_tokenizer(&codec_a));
    assert!(!pack_a.verify_tokenizer(&codec_swapped));
    assert!(!pack_a.verify_tokenizer(&codec_delim));
    assert!(!pack_a.verify_tokenizer(&codec_cl100k));
    assert!(!pack_a.verify_tokenizer(&codec_raw));

    let reloaded_a = BvocabCodec::from_bvocab_bytes(&codec_a.to_bvocab_bytes()).unwrap();
    assert_eq!(reloaded_a.id(), codec_a.id());
    let reloaded_raw = reloaded_a.with_pre_tokenizer(PreTokenizerMode::RawBytes);
    assert_eq!(reloaded_raw.id(), codec_raw.id());
    assert!(!pack_a.verify_tokenizer(&reloaded_raw));

    let ascii_entries: Vec<(Vec<u8>, u32)> =
        (0u32..=127u32).map(|b| (vec![b as u8], b)).collect();
    assert_eq!(
        BvocabCodec::try_from_rank_entries(&ascii_entries, 999).unwrap_err(),
        BvocabError::IncompleteByteCoverage(0x80)
    );
    for missing in [0x00u8, 0x41, 0x7F, 0xC3, 0xFF] {
        let incomplete: Vec<(Vec<u8>, u32)> = (0u32..=255u32)
            .filter(|&b| b as u8 != missing)
            .map(|b| (vec![b as u8], b))
            .collect();
        assert_eq!(
            BvocabCodec::try_from_rank_entries(&incomplete, 999).unwrap_err(),
            BvocabError::IncompleteByteCoverage(missing)
        );
    }

    let partial = BvocabCodec::try_from_partial_rank_entries(&ascii_entries, 999).unwrap();
    assert_eq!(
        partial.try_encode_text("caf").unwrap(),
        vec![b'c' as u32, b'a' as u32, b'f' as u32]
    );
    assert_eq!(
        partial.try_encode_text("café").unwrap_err(),
        BvocabError::UnencodableByte(0xC3)
    );

    let valid_dense_bin = codec_a.to_bvocab_bytes();
    let id_len = u16::from_le_bytes([valid_dense_bin[28], valid_dense_bin[29]]) as usize;
    let delim_len = u16::from_le_bytes([valid_dense_bin[30], valid_dense_bin[31]]) as usize;
    let meta_padded = (id_len + delim_len + 3) & !3;
    let num_pieces = 256usize;
    let blob_padded = (256 + 3) & !3;
    let dense_decode_off =
        64 + meta_padded + 257 * 4 + (num_pieces + 1) * 4 + num_pieces * 4 + blob_padded;

    {
        let mut crafted = valid_dense_bin.clone();
        crafted[dense_decode_off..dense_decode_off + 4].copy_from_slice(&9999u32.to_le_bytes());
        restamp_bvocab_checksums(&mut crafted);
        assert!(matches!(
            BvocabView::from_bytes(&crafted),
            Err(BvocabError::MalformedSection(_))
        ));
        assert!(matches!(
            BvocabCodec::from_bvocab_bytes(&crafted),
            Err(BvocabError::MalformedSection(_))
        ));
    }

    {
        let mut crafted = valid_dense_bin.clone();
        crafted[dense_decode_off..dense_decode_off + 4].copy_from_slice(&1u32.to_le_bytes());
        restamp_bvocab_checksums(&mut crafted);
        assert!(matches!(
            BvocabView::from_bytes(&crafted),
            Err(BvocabError::MalformedSection(_))
        ));
    }

    {
        let mut crafted = valid_dense_bin.clone();
        let off = dense_decode_off + 42 * 4;
        crafted[off..off + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        restamp_bvocab_checksums(&mut crafted);
        assert!(matches!(
            BvocabView::from_bytes(&crafted),
            Err(BvocabError::MalformedSection(_))
        ));
    }

    let mut sparse_entries: Vec<(Vec<u8>, u32)> =
        (0u32..=255u32).map(|b| (vec![b as u8], b * 10_000 + 3)).collect();
    sparse_entries.push((b"ab".to_vec(), 4_000_000));
    let sparse_codec = BvocabCodec::try_from_rank_entries(&sparse_entries, u32::MAX).unwrap();
    let valid_sparse_bin = sparse_codec.to_bvocab_bytes();
    let s_id_len = u16::from_le_bytes([valid_sparse_bin[28], valid_sparse_bin[29]]) as usize;
    let s_delim_len = u16::from_le_bytes([valid_sparse_bin[30], valid_sparse_bin[31]]) as usize;
    let s_meta_padded = (s_id_len + s_delim_len + 3) & !3;
    let s_num_pieces = 257usize;
    let s_blob_len = u32::from_le_bytes(valid_sparse_bin[36..40].try_into().unwrap()) as usize;
    let s_blob_padded = (s_blob_len + 3) & !3;
    let sparse_decode_off = 64
        + s_meta_padded
        + 257 * 4
        + (s_num_pieces + 1) * 4
        + s_num_pieces * 4
        + s_blob_padded;

    {
        let mut crafted = valid_sparse_bin.clone();
        crafted[sparse_decode_off + 4..sparse_decode_off + 8]
            .copy_from_slice(&500u32.to_le_bytes());
        restamp_bvocab_checksums(&mut crafted);
        assert!(matches!(
            BvocabCodec::from_bvocab_bytes(&crafted),
            Err(BvocabError::MalformedSection(_))
        ));
    }

    {
        let mut crafted = valid_sparse_bin.clone();
        let mut p0 = [0u8; 8];
        let mut p1 = [0u8; 8];
        p0.copy_from_slice(&crafted[sparse_decode_off..sparse_decode_off + 8]);
        p1.copy_from_slice(&crafted[sparse_decode_off + 8..sparse_decode_off + 16]);
        crafted[sparse_decode_off..sparse_decode_off + 8].copy_from_slice(&p1);
        crafted[sparse_decode_off + 8..sparse_decode_off + 16].copy_from_slice(&p0);
        restamp_bvocab_checksums(&mut crafted);
        assert!(matches!(
            BvocabCodec::from_bvocab_bytes(&crafted),
            Err(BvocabError::MalformedSection(_))
        ));
    }

    {
        let mut crafted = valid_dense_bin;
        crafted[12..16].copy_from_slice(&0x10u32.to_le_bytes());
        restamp_bvocab_checksums(&mut crafted);
        assert_eq!(
            BvocabView::from_bytes(&crafted).unwrap_err(),
            BvocabError::UnsupportedFlags(0x10)
        );
    }
}

// ============================================================================
// Sub-Issue #37: Exhaustive SIMD == Scalar Bit-Exact Equivalence Tests (1,000+ Cases)
// ============================================================================

use babelea::tokenizer::simd_kernels::{
    active_simd_backend, batch_bloom40_marginal_gains, batch_bloom40_marginal_gains_scalar,
    batch_rank_popcnt_64b, batch_rank_popcnt_64b_scalar, gallop_skip_u32, gallop_skip_u32_scalar,
    rank_bit_512, rank_bit_512_scalar, rank_popcnt_64b, rank_popcnt_64b_scalar, BLOOM40_MASK,
};

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

#[test]
fn simd_rank_popcnt_64b_and_batch_wavelet_bitplane_equivalence_over_1500_cases() {
    let _backend = active_simd_backend();
    let mut rng = SplitMix64(0x2026_1216_0037_0001);

    let mut patterns: Vec<[u8; 64]> = Vec::with_capacity(32);
    patterns.push([0x00; 64]);
    patterns.push([0xFF; 64]);
    patterns.push([0xAA; 64]);
    patterns.push([0x55; 64]);
    patterns.push([0x80; 64]);
    patterns.push([0x01; 64]);
    for _ in 0..26 {
        let mut blk = [0u8; 64];
        for chunk in blk.chunks_exact_mut(8) {
            chunk.copy_from_slice(&rng.next_u64().to_le_bytes());
        }
        patterns.push(blk);
    }

    let mut cases_checked = 0usize;
    for blk in &patterns {
        for byte_limit in 0..=80 {
            let got = rank_popcnt_64b(blk, byte_limit);
            let exp = rank_popcnt_64b_scalar(blk, byte_limit);
            assert_eq!(
                got, exp,
                "rank_popcnt_64b mismatch at byte_limit={byte_limit}"
            );
            cases_checked += 1;
        }
        for bit_limit in (0..=528).step_by(3) {
            assert_eq!(
                rank_bit_512(blk, bit_limit),
                rank_bit_512_scalar(blk, bit_limit),
                "rank_bit_512 mismatch at bit_limit={bit_limit}"
            );
            cases_checked += 1;
        }
    }

    let limits: Vec<usize> = (0..patterns.len()).map(|i| (i * 7) % 70).collect();
    for len in 0..=patterns.len() {
        let mut got = vec![0u32; len];
        let mut exp = vec![0u32; len];
        batch_rank_popcnt_64b(&patterns[..len], &limits[..len], &mut got);
        batch_rank_popcnt_64b_scalar(&patterns[..len], &limits[..len], &mut exp);
        assert_eq!(got, exp, "batch_rank_popcnt_64b mismatch at batch len={len}");
        cases_checked += 1;
    }
    assert!(cases_checked >= 5_000);
}

#[test]
fn simd_batch_bloom40_marginal_gains_equivalence_across_lengths_and_alignments() {
    let mut rng = SplitMix64(0x2026_1216_0037_0002);
    let mut arena = vec![0u64; 320];
    for slot in &mut arena {
        *slot = rng.next_u64();
    }

    let masks: &[u64] = &[
        0,
        1,
        1u64 << 39,
        BLOOM40_MASK,
        u64::MAX,
        0xDEAD_BEEF_CAFE_BABE,
        0x0000_00AA_55AA_55AA,
        0xFFFF_FF80_0000_0001,
    ];

    let mut total_cases = 0usize;
    let mut got_buf = [0xEEu8; 320];
    let mut exp_buf = [0xEEu8; 320];

    for &mask in masks {
        for align in 0..8usize {
            for len in 0..=137usize {
                let cands = &arena[align..align + len];
                let got = &mut got_buf[align..align + len];
                let exp = &mut exp_buf[align..align + len];
                got.fill(0xCC);
                exp.fill(0xCC);

                batch_bloom40_marginal_gains(mask, cands, got);
                batch_bloom40_marginal_gains_scalar(mask, cands, exp);

                assert_eq!(
                    got, exp,
                    "bloom40 mismatch at mask=0x{mask:016x}, align={align}, len={len}"
                );
                assert!(got.iter().all(|&v| v <= 40));
                total_cases += 1;
            }
        }
    }
    assert!(total_cases >= 8_000);
}

#[test]
fn simd_gallop_skip_u32_equivalence_across_1000_plus_lengths_alignments_and_unsigned_edges() {
    let mut rng = SplitMix64(0x2026_1216_0037_0003);

    let boundary_docs: &[u32] = &[
        0,
        0,
        1,
        2,
        15,
        16,
        17,
        255,
        0x7FFF_FFFE,
        0x7FFF_FFFF,
        0x7FFF_FFFF,
        0x8000_0000,
        0x8000_0000,
        0x8000_0001,
        0xFFFF_FFFE,
        u32::MAX,
    ];
    let probe_targets: &[u32] = &[
        0,
        1,
        2,
        3,
        15,
        16,
        17,
        18,
        0x7FFF_FFFE,
        0x7FFF_FFFF,
        0x8000_0000,
        0x8000_0001,
        0x8000_0002,
        0xFFFF_FFFE,
        u32::MAX,
    ];
    for start in 0..=boundary_docs.len() {
        for end in start..=boundary_docs.len() {
            let sub = &boundary_docs[start..end];
            for &t in probe_targets {
                let got = gallop_skip_u32(sub, t);
                let exp = gallop_skip_u32_scalar(sub, t);
                let std_pp = sub.partition_point(|&d| d < t);
                assert_eq!(got, exp, "boundary mismatch on sub={sub:?}, target=0x{t:08x}");
                assert_eq!(got, std_pp);
            }
        }
    }

    let mut arena = vec![0u32; 600];
    let mut acc = 0u64;
    for slot in &mut arena {
        let delta = match rng.next_u64() & 7 {
            0 => 0,
            1..=4 => (rng.next_u64() % 37) + 1,
            _ => (rng.next_u64() % 14_000_000) + 1,
        };
        acc = (acc + delta).min(u32::MAX as u64);
        *slot = acc as u32;
    }

    let mut total_queries = 0usize;
    for align in 0..8usize {
        for len in [
            0usize, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 23, 24, 31, 32, 33, 47, 48, 63, 64, 65, 95,
            127, 128, 129, 191, 255, 256, 257, 384, 511, 512, 513,
        ] {
            let slice = &arena[align..align + len];
            for k in 0..16usize {
                let target = if len == 0 {
                    (k as u32) * 100
                } else if k == 0 {
                    slice[0].saturating_sub(1)
                } else if k == 15 {
                    slice[len - 1].saturating_add(1)
                } else {
                    let idx = ((rng.next_u64() as usize) % len).min(len - 1);
                    match k & 3 {
                        0 => slice[idx],
                        1 => slice[idx].saturating_sub(1),
                        2 => slice[idx].saturating_add(1),
                        _ => rng.next_u64() as u32,
                    }
                };
                let got = gallop_skip_u32(slice, target);
                let exp = gallop_skip_u32_scalar(slice, target);
                assert_eq!(
                    got, exp,
                    "gallop_skip_u32 mismatch at align={align}, len={len}, target={target}"
                );
                total_queries += 1;
            }
        }
    }
    assert!(total_queries >= 4_000);
}

#[test]
fn simd_adversarial_mismatched_buffers_usize_max_limits_and_uniform_duplicate_runs() {
    let ones = [0xFFu8; 64];
    assert_eq!(rank_popcnt_64b(&ones, usize::MAX), 512);
    assert_eq!(rank_bit_512(&ones, usize::MAX), 512);
    assert_eq!(rank_popcnt_64b(&ones, 0), 0);
    assert_eq!(rank_bit_512(&ones, 0), 0);

    let blocks = [[0xAAu8; 64]; 9];
    let short_limits = [8usize, 16, 64];
    let mut rank_out = [0xDEAD_BEEFu32; 7];
    let mut rank_exp = [0xDEAD_BEEFu32; 7];
    batch_rank_popcnt_64b(&blocks, &short_limits, &mut rank_out);
    batch_rank_popcnt_64b_scalar(&blocks, &short_limits, &mut rank_exp);
    assert_eq!(rank_out, rank_exp);
    assert_eq!(&rank_out[3..], &[0xDEAD_BEEF; 4]);

    let cands = [u64::MAX; 19];
    let mut bloom_out = [0x7Eu8; 25];
    let mut bloom_exp = [0x7Eu8; 25];
    batch_bloom40_marginal_gains(u64::MAX, &cands, &mut bloom_out);
    batch_bloom40_marginal_gains_scalar(u64::MAX, &cands, &mut bloom_exp);
    assert_eq!(bloom_out, bloom_exp);
    assert!(bloom_out[..19].iter().all(|&c| c == 40));
    assert!(bloom_out[19..].iter().all(|&c| c == 0x7E));

    let mut short_out = [0x5Au8; 15];
    batch_bloom40_marginal_gains(0, &cands, &mut short_out);
    assert!(short_out.iter().all(|&c| c == 0));

    for &val in &[0u32, 1, 0x7FFF_FFFF, 0x8000_0000, u32::MAX] {
        for len in [0usize, 1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 73] {
            let run = vec![val; len];
            for &t in &[0u32, 1, 0x7FFF_FFFF, 0x8000_0000, u32::MAX] {
                assert_eq!(
                    gallop_skip_u32(&run, t),
                    run.partition_point(|&x| x < t),
                    "uniform run failed for val={val}, len={len}, target={t}"
                );
            }
        }
    }
}

// ============================================================================
// Sub-Issue #38: 4KiB PagedCacheBacking, <300KB wasm32 Budget & FNV-1a Tests
// ============================================================================

use babelea::tokenizer::paged_backing::{
    as_corrupt_page_error, compute_page_fnv1a_list, PageFetcher, PagedCacheBacking,
    VirtualByteFetcher, DEFAULT_WASM32_CACHE_PAGES, PAGE_SIZE,
};
use std::borrow::Cow;
use std::io;

#[test]
fn paged_backing_4mib_virtual_bpack_bsrc_fetches_only_touched_4kib_pages_under_300kb_budget() {
    let total_len = 4 * 1024 * 1024 + 1337;
    let mut virtual_image = vec![0u8; total_len];
    for (idx, b) in virtual_image.iter_mut().enumerate() {
        *b = ((idx.wrapping_mul(73) ^ (idx >> 9)) & 0xFF) as u8;
    }

    let fact_meta_off: usize = PAGE_SIZE * 128 - 28;
    let postings_off: usize = PAGE_SIZE * 512 + 64;
    let bsrc_span_off: usize = PAGE_SIZE * 900 - 45;
    let verbatim_text = "Babelea Σ Phase 8B: 4KiB PagedCacheBacking オンデマンド省メモリ検証 (wasm32 < 300KB) — ".repeat(60);
    let bsrc_span_len = verbatim_text.len();
    assert!(bsrc_span_len > PAGE_SIZE && bsrc_span_len < PAGE_SIZE * 2);

    virtual_image[0..8].copy_from_slice(b"BPACK\x00\x02\x00");
    virtual_image[8..16].copy_from_slice(&(fact_meta_off as u64).to_le_bytes());
    virtual_image[16..24].copy_from_slice(&(postings_off as u64).to_le_bytes());
    virtual_image[24..32].copy_from_slice(&(bsrc_span_off as u64).to_le_bytes());
    virtual_image[32..40].copy_from_slice(&(bsrc_span_len as u64).to_le_bytes());

    let mut expected_meta = [0u8; 64];
    for (i, slot) in expected_meta.iter_mut().enumerate() {
        *slot = (0xA0 + i as u8) ^ 0x3C;
    }
    virtual_image[fact_meta_off..fact_meta_off + 64].copy_from_slice(&expected_meta);

    let expected_posting_hdr = [0xDE, 0xAD, 0xBE, 0xEF, 0x42, 0x00, 0x10, 0x20, 0x99, 0x88, 0x77, 0x66];
    virtual_image[postings_off..postings_off + 12].copy_from_slice(&expected_posting_hdr);
    virtual_image[bsrc_span_off..bsrc_span_off + bsrc_span_len]
        .copy_from_slice(verbatim_text.as_bytes());
    virtual_image[total_len - 8..total_len].copy_from_slice(b"BSRC_END");

    let page_hashes = compute_page_fnv1a_list(&virtual_image);
    assert_eq!(page_hashes.len(), 1025);

    let backing = PagedCacheBacking::with_wasm32_budget(
        VirtualByteFetcher::new(virtual_image.clone()),
        page_hashes,
    )
    .expect("construct wasm32-budget PagedCacheBacking");

    assert_eq!(backing.max_pages(), DEFAULT_WASM32_CACHE_PAGES);
    assert!(
        backing.max_cache_bytes() < 300 * 1024,
        "max_cache_bytes={} exceeded 300KB",
        backing.max_cache_bytes()
    );
    assert_eq!(backing.pages_fetched(), 0);

    let empty = backing.read_range(PAGE_SIZE * 300, 0).unwrap();
    assert!(empty.is_empty());
    assert_eq!(backing.pages_fetched(), 0);

    let hdr = backing.read_range(0, 64).unwrap();
    assert_eq!(&hdr[0..8], b"BPACK\x00\x02\x00");
    let parsed_meta_off = u64::from_le_bytes(hdr[8..16].try_into().unwrap()) as usize;
    let parsed_post_off = u64::from_le_bytes(hdr[16..24].try_into().unwrap()) as usize;
    let parsed_bsrc_off = u64::from_le_bytes(hdr[24..32].try_into().unwrap()) as usize;
    let parsed_bsrc_len = u64::from_le_bytes(hdr[32..40].try_into().unwrap()) as usize;
    assert_eq!(backing.pages_fetched(), 1);

    let post = backing.read_range(parsed_post_off, 12).unwrap();
    assert_eq!(&post[..], &expected_posting_hdr);
    assert_eq!(backing.pages_fetched(), 2);

    let meta = backing.read_range(parsed_meta_off, 64).unwrap();
    assert_eq!(&meta[..], &expected_meta);
    assert_eq!(backing.pages_fetched(), 4);

    let bsrc_bytes = backing.read_range(parsed_bsrc_off, parsed_bsrc_len).unwrap();
    assert_eq!(std::str::from_utf8(&bsrc_bytes).unwrap(), verbatim_text);
    assert_eq!(backing.pages_fetched(), 7);

    let tail = backing.read_range(total_len - 8, 8).unwrap();
    assert_eq!(&tail[..], b"BSRC_END");
    assert_eq!(backing.pages_fetched(), 8);
    assert!(backing.resident_cache_bytes() <= 8 * PAGE_SIZE);
    assert!(backing.resident_cache_bytes() < 300 * 1024);

    let hits_before = backing.cache_hits();
    assert_eq!(&backing.read_range(0, 64).unwrap()[0..8], b"BPACK\x00\x02\x00");
    assert_eq!(&backing.read_range(parsed_meta_off, 64).unwrap()[..], &expected_meta);
    assert_eq!(
        std::str::from_utf8(&backing.read_range(parsed_bsrc_off, parsed_bsrc_len).unwrap())
            .unwrap(),
        verbatim_text
    );
    assert_eq!(backing.pages_fetched(), 8);
    assert!(backing.cache_hits() >= hits_before + 6);
    assert_eq!(
        backing.fetcher().fetch_history(),
        vec![0, 512, 127, 128, 899, 900, 901, 1024]
    );
}

#[test]
fn paged_backing_bounded_clock_eviction_cross_boundary_sweeps_and_single_bit_flip_errors() {
    let total_len = PAGE_SIZE * 24 + 777;
    let raw: Vec<u8> = (0..total_len)
        .map(|i| ((i.wrapping_mul(197) + 17) & 0xFF) as u8)
        .collect();
    let hashes = compute_page_fnv1a_list(&raw);

    let mut backing = PagedCacheBacking::new(
        VirtualByteFetcher::new(raw.clone()),
        4,
        Some(hashes.clone()),
    )
    .unwrap();

    let spans: &[(usize, usize)] = &[
        (0, 1),
        (0, PAGE_SIZE),
        (1, PAGE_SIZE - 1),
        (PAGE_SIZE - 1, 2),
        (PAGE_SIZE * 2 - 17, PAGE_SIZE + 39),
        (PAGE_SIZE * 5, PAGE_SIZE * 3),
        (PAGE_SIZE * 10 - 1, PAGE_SIZE * 4 + 2),
        (PAGE_SIZE * 23 + 500, PAGE_SIZE - 500 + 777),
        (total_len, 0),
    ];

    for &(off, len) in spans {
        let got = backing.read_range(off, len).unwrap();
        assert_eq!(&got[..], &raw[off..off + len], "mismatch on span ({off}, {len})");
        assert!(backing.resident_pages() <= 4);
        assert!(backing.resident_cache_bytes() <= 4 * PAGE_SIZE);
    }
    assert!(backing.cache_evictions() > 0);

    {
        let single = backing.read_range_mut(PAGE_SIZE * 3 + 12, 100).unwrap();
        assert!(matches!(single, Cow::Borrowed(_)));
        assert_eq!(&single[..], &raw[PAGE_SIZE * 3 + 12..PAGE_SIZE * 3 + 112]);
    }
    {
        let cross = backing.read_range_mut(PAGE_SIZE * 4 - 8, 24).unwrap();
        assert!(matches!(cross, Cow::Owned(_)));
        assert_eq!(&cross[..], &raw[PAGE_SIZE * 4 - 8..PAGE_SIZE * 4 + 16]);
    }

    assert_eq!(
        backing.read_range(total_len + 1, 1).unwrap_err().kind(),
        io::ErrorKind::UnexpectedEof
    );
    assert_eq!(
        backing.read_range(total_len - 4, 5).unwrap_err().kind(),
        io::ErrorKind::UnexpectedEof
    );
    assert_eq!(
        backing.read_range(16, usize::MAX).unwrap_err().kind(),
        io::ErrorKind::UnexpectedEof
    );

    for bit in 0u8..8u8 {
        for &corrupt_offset in &[
            PAGE_SIZE * 7,
            PAGE_SIZE * 14 + 2047,
            PAGE_SIZE * 19 + PAGE_SIZE - 1,
            PAGE_SIZE * 24 + 776,
        ] {
            let expected_page = corrupt_offset / PAGE_SIZE;
            let mut fetcher = VirtualByteFetcher::new(raw.clone());
            fetcher.flip_bit(corrupt_offset, bit);
            let verifier =
                PagedCacheBacking::new(fetcher, 4, Some(hashes.clone())).unwrap();

            let probe_start = corrupt_offset.saturating_sub(32);
            let probe_len = (total_len - probe_start).min(64);
            let err = verifier.read_range(probe_start, probe_len).unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidData);
            let cpe = as_corrupt_page_error(&err).expect("must wrap CorruptPageError");
            assert_eq!(cpe.page_index, expected_page);
            assert_eq!(cpe.expected_fnv1a, hashes[expected_page]);
            assert_ne!(cpe.actual_fnv1a, cpe.expected_fnv1a);
            assert!(
                !verifier.is_page_resident(expected_page),
                "corrupt page {expected_page} must never enter resident cache"
            );
        }
    }
}

#[test]
fn paged_backing_adversarial_single_page_thrashing_usize_max_budget_and_empty_resource() {
    // 1. Empty 0-byte resource
    let empty_backing =
        PagedCacheBacking::new(VirtualByteFetcher::new(Vec::new()), 2, Some(Vec::new())).unwrap();
    assert!(empty_backing.is_empty());
    assert_eq!(empty_backing.total_pages(), 0);
    assert!(empty_backing.read_range(0, 0).unwrap().is_empty());
    assert_eq!(
        empty_backing.read_range(0, 1).unwrap_err().kind(),
        io::ErrorKind::UnexpectedEof
    );
    assert_eq!(
        empty_backing
            .read_range(usize::MAX, 1)
            .unwrap_err()
            .kind(),
        io::ErrorKind::UnexpectedEof
    );

    // 2. Extreme `max_pages = 1` LRU/Clock eviction thrashing across 5-page straddling reads
    let total = PAGE_SIZE * 5 + 19; // short 19-byte trailing page
    let raw: Vec<u8> = (0..total).map(|i| (i.wrapping_mul(53) ^ 0x5A) as u8).collect();
    let hashes = compute_page_fnv1a_list(&raw);
    let mut one_page =
        PagedCacheBacking::new(VirtualByteFetcher::new(raw.clone()), 1, Some(hashes.clone()))
            .unwrap();
    let stitched = one_page.read_range(PAGE_SIZE - 7, PAGE_SIZE * 4 + 26).unwrap();
    assert_eq!(&stitched[..], &raw[PAGE_SIZE - 7..total]);
    assert_eq!(one_page.resident_pages(), 1);
    assert!(one_page.resident_cache_bytes() <= PAGE_SIZE);
    assert_eq!(one_page.cache_evictions(), 5); // 6 touched pages (0..=5) in 1-page cache -> 5 evictions

    // Corruption on page 3 during a cross-boundary read under max_pages = 1 must NOT evict page 2
    // or admit corrupt page 3 into the 1-slot cache!
    one_page.fetcher_mut().flip_bit(PAGE_SIZE * 3 + 5, 0);
    let _ = one_page.read_range_mut(PAGE_SIZE * 2 + 10, 20).unwrap();
    assert!(one_page.is_page_resident(2));
    let err = one_page
        .read_range(PAGE_SIZE * 2 + 4000, 200)
        .unwrap_err();
    assert_eq!(as_corrupt_page_error(&err).unwrap().page_index, 3);
    assert!(!one_page.is_page_resident(3));
    assert!(one_page.is_page_resident(2));

    // 3. `max_pages = usize::MAX` must not overflow `max_pages * 2` or `max_pages * PAGE_SIZE` or OOM!
    let unbounded =
        PagedCacheBacking::new(VirtualByteFetcher::new(raw.clone()), usize::MAX, Some(hashes))
            .expect("usize::MAX max_pages should clamp initial preallocation safely");
    assert_eq!(unbounded.max_pages(), usize::MAX);
    assert_eq!(unbounded.max_cache_bytes(), usize::MAX);
    assert_eq!(&unbounded.read_range(0, total).unwrap()[..], &raw[..]);
    assert_eq!(unbounded.resident_pages(), 6);
}

#[test]
fn phase8b_end_to_end_paged_bvocab_simd_bloom40_and_wand_gallop_pipeline() {
    let mut entries: Vec<(Vec<u8>, u32)> = (0u32..=255u32).map(|b| (vec![b as u8], b)).collect();
    entries.push((b"Babelea".to_vec(), 256));
    entries.push((b" Sigma".to_vec(), 257));
    entries.push((b" Paged".to_vec(), 258));
    let codec = BvocabCodec::try_from_rank_entries(&entries, 999)
        .unwrap()
        .with_id("sigma-e2e:1");
    let bvocab_bytes = codec.to_bvocab_bytes();

    let total_len = 2 * 1024 * 1024;
    let mut image = vec![0u8; total_len];

    let vocab_off = PAGE_SIZE * 40 - 300;
    image[vocab_off..vocab_off + bvocab_bytes.len()].copy_from_slice(&bvocab_bytes);

    let skip_off = PAGE_SIZE * 300 + 128;
    for k in 0u32..64u32 {
        let doc_id = (k + 1) * 128 - 1;
        let off = skip_off + (k as usize) * 4;
        image[off..off + 4].copy_from_slice(&doc_id.to_le_bytes());
    }
    let bloom_off = skip_off + 64 * 4;
    for k in 0u64..64u64 {
        let b40 = ((1u64 << (k % 40)) | (1u64 << ((k * 7 + 3) % 40))) & BLOOM40_MASK;
        let off = bloom_off + (k as usize) * 8;
        image[off..off + 8].copy_from_slice(&b40.to_le_bytes());
    }

    let hashes = compute_page_fnv1a_list(&image);
    let backing = PagedCacheBacking::with_wasm32_budget(VirtualByteFetcher::new(image), hashes)
        .expect("valid 2MiB PagedCacheBacking");

    let vocab_slice = backing.read_range(vocab_off, bvocab_bytes.len()).unwrap();
    let view = BvocabView::from_bytes(&vocab_slice).unwrap();
    let q_tokens = view.encode_text("Babelea Sigma Paged");
    assert_eq!(q_tokens, vec![256, 257, 258]);
    assert_eq!(view.decode_tokens(&q_tokens), "Babelea Sigma Paged");

    let skip_bytes = backing.read_range(skip_off, 64 * 4 + 64 * 8).unwrap();
    let skip_ids: Vec<u32> = skip_bytes[..64 * 4]
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let blooms: Vec<u64> = skip_bytes[64 * 4..]
        .chunks_exact(8)
        .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
        .collect();

    let block_idx = gallop_skip_u32(&skip_ids, 2000);
    assert_eq!(block_idx, 15);

    let mut gains = vec![0u8; blooms.len()];
    batch_bloom40_marginal_gains((1u64 << 15) | (1u64 << 28), &blooms, &mut gains);
    assert_eq!(gains[15], 2);

    assert!(backing.pages_fetched() <= 4);
    assert!(backing.resident_cache_bytes() < 300 * 1024);
    assert_eq!(backing.total_pages(), 512);
    let _ = PageFetcher::total_len(backing.fetcher());
}

#[test]
fn simd_vs_scalar_throughput_and_paged_memory_metrics() {
    use std::hint::black_box;
    use std::time::Instant;

    let backend = active_simd_backend();
    let mut blocks = [[0u8; 64]; 128];
    let mut rng = SplitMix64(0x2026_1216_8888);
    for blk in &mut blocks {
        for chunk in blk.chunks_exact_mut(8) {
            chunk.copy_from_slice(&rng.next_u64().to_le_bytes());
        }
    }
    let limits: Vec<usize> = (0..128).map(|i| (i % 64) + 1).collect();
    let mut out_simd = [0u32; 128];
    let mut out_scal = [0u32; 128];

    let iters = 20_000usize;
    let t0 = Instant::now();
    for _ in 0..iters {
        batch_rank_popcnt_64b(
            black_box(&blocks),
            black_box(&limits),
            black_box(&mut out_simd),
        );
    }
    let rank_simd_ns = t0.elapsed().as_nanos();

    let t1 = Instant::now();
    for _ in 0..iters {
        batch_rank_popcnt_64b_scalar(
            black_box(&blocks),
            black_box(&limits),
            black_box(&mut out_scal),
        );
    }
    let rank_scal_ns = t1.elapsed().as_nanos();
    assert_eq!(out_simd, out_scal);

    let cands: Vec<u64> = (0..256).map(|_| rng.next_u64()).collect();
    let mut gains_simd = [0u8; 256];
    let mut gains_scal = [0u8; 256];
    let t2 = Instant::now();
    for _ in 0..iters {
        batch_bloom40_marginal_gains(
            black_box(0x0000_00FF_AA55_CC33),
            black_box(&cands),
            black_box(&mut gains_simd),
        );
    }
    let bloom_simd_ns = t2.elapsed().as_nanos();

    let t3 = Instant::now();
    for _ in 0..iters {
        batch_bloom40_marginal_gains_scalar(
            black_box(0x0000_00FF_AA55_CC33),
            black_box(&cands),
            black_box(&mut gains_scal),
        );
    }
    let bloom_scal_ns = t3.elapsed().as_nanos();
    assert_eq!(gains_simd, gains_scal);

    let skip_list: Vec<u32> = (0u32..4096).map(|i| i * 7 + 3).collect();
    let mut sum_simd = 0usize;
    let mut sum_scal = 0usize;
    let t4 = Instant::now();
    for step in 0..iters {
        let target = ((step as u32).wrapping_mul(97)) % 29_000;
        sum_simd = sum_simd.wrapping_add(gallop_skip_u32(black_box(&skip_list), black_box(target)));
    }
    let gallop_simd_ns = t4.elapsed().as_nanos();

    let t5 = Instant::now();
    for step in 0..iters {
        let target = ((step as u32).wrapping_mul(97)) % 29_000;
        sum_scal =
            sum_scal.wrapping_add(gallop_skip_u32_scalar(black_box(&skip_list), black_box(target)));
    }
    let gallop_scal_ns = t5.elapsed().as_nanos();
    assert_eq!(sum_simd, sum_scal);

    println!(
        "PHASE8B_BENCH backend={backend:?} rank64_batch_ms=({:.2} simd vs {:.2} scalar) bloom40_batch_ms=({:.2} simd vs {:.2} scalar) gallop_ms=({:.2} simd vs {:.2} scalar)",
        rank_simd_ns as f64 / 1e6,
        rank_scal_ns as f64 / 1e6,
        bloom_simd_ns as f64 / 1e6,
        bloom_scal_ns as f64 / 1e6,
        gallop_simd_ns as f64 / 1e6,
        gallop_scal_ns as f64 / 1e6,
    );
}
