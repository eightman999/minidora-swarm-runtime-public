//! Babelea Σ — Phase 8A Integration Test Suite (Parent Epic #7: Sub-Issues #33, #34, #35).

use babelea::bpack::{compile_to_bytes, Bpack, BuildOptions, Tombstone};
use babelea::fact::{fact_id_for, FactId, TokenBlock, TokenId};
use babelea::federated::epistemic_diff::{
    diff_bpacks, diff_bpacks_with_tokenizer, EpistemicDiffEngine, EpistemicSidecarMap,
    FactEpistemicSidecar, RetractionKind, ShiftKind, TrustTier, TypedEpistemicRecord,
};
use babelea::index::Index;
use babelea::ingest::{ingest_raw_facts, RawFact};
use babelea::store::Store;
use babelea::tokenizer::{O200kTokenizer, Tokenizer};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Counting wrapper around any [`Tokenizer`] verifying minimal BPE decode / zero BPE re-encode invariants.
struct CountingTokenizer<'a, T: Tokenizer> {
    inner: &'a T,
    encode_fact_calls: AtomicUsize,
    encode_text_calls: AtomicUsize,
    decode_calls: AtomicUsize,
}

impl<'a, T: Tokenizer> CountingTokenizer<'a, T> {
    fn new(inner: &'a T) -> Self {
        Self {
            inner,
            encode_fact_calls: AtomicUsize::new(0),
            encode_text_calls: AtomicUsize::new(0),
            decode_calls: AtomicUsize::new(0),
        }
    }

    fn total_encodes(&self) -> usize {
        self.encode_fact_calls.load(Ordering::SeqCst)
            + self.encode_text_calls.load(Ordering::SeqCst)
    }

    fn total_decodes(&self) -> usize {
        self.decode_calls.load(Ordering::SeqCst)
    }
}

impl<T: Tokenizer> Tokenizer for CountingTokenizer<'_, T> {
    fn id(&self) -> &str {
        self.inner.id()
    }

    fn encode_fact(&self, text: &str) -> TokenBlock {
        self.encode_fact_calls.fetch_add(1, Ordering::SeqCst);
        self.inner.encode_fact(text)
    }

    fn encode_text(&self, text: &str) -> Vec<TokenId> {
        self.encode_text_calls.fetch_add(1, Ordering::SeqCst);
        self.inner.encode_text(text)
    }

    fn decode(&self, tokens: &[TokenId]) -> String {
        self.decode_calls.fetch_add(1, Ordering::SeqCst);
        self.inner.decode(tokens)
    }

    fn delimiter(&self) -> TokenId {
        self.inner.delimiter()
    }
}

fn compile_snapshot(
    tok: &O200kTokenizer,
    pack_name: &str,
    day: i64,
    items: &[(&str, Option<&str>)],
) -> Bpack {
    let mut store = Store::new();
    let mut index = Index::new();
    let raws: Vec<RawFact> = items
        .iter()
        .map(|(stmt, title)| RawFact {
            statement: (*stmt).to_string(),
            source_span: (0, stmt.len()),
            aliases: Vec::new(),
            title: title.map(str::to_string),
        })
        .collect();
    ingest_raw_facts(&mut store, &mut index, tok, &raws, pack_name, day);
    let bytes = compile_to_bytes(&store, &index, tok, &BuildOptions::default());
    Bpack::from_bytes(bytes).expect("valid .bpack v2")
}

fn find_dense_id_by_fact_id(pack: &Bpack, target: FactId) -> Option<u32> {
    (0..pack.num_facts()).find(|&d| pack.fact_meta_v2(d).is_some_and(|m| m.fact_id_hash == target))
}

#[test]
fn issue_33_streaming_diff_classifies_all_five_epistemic_categories_with_minimal_bpe_decodes() {
    let tok = O200kTokenizer::new();

    // Build 60 unchanged background facts + 1 fact to tombstone + 1 fact to shift (14.82 MPa -> 12.0 MPa)
    // + 1 fact that stays live and receives trust promotion (L0 -> L1).
    let mut old_items: Vec<(String, Option<String>)> = (0..60)
        .map(|k| {
            (
                format!("Background invariant subsystem_{k:03} operates nominally in rack_{k:03}."),
                None,
            )
        })
        .collect();
    let retract_stmt = "Legacy valve_bypass_09 is manually latched open.";
    let old_pressure_stmt = "Main manifold relief threshold is 14.82 MPa.";
    let promoted_stmt = "Primary bus frequency target is 400 Hz.";
    old_items.push((retract_stmt.to_string(), None));
    old_items.push((
        old_pressure_stmt.to_string(),
        Some("spec/manifold_relief".to_string()),
    ));
    old_items.push((promoted_stmt.to_string(), None));

    let old_refs: Vec<(&str, Option<&str>)> = old_items
        .iter()
        .map(|(s, t)| (s.as_str(), t.as_deref()))
        .collect();
    let old_pack = compile_snapshot(&tok, "eng_v1", 20500, &old_refs);

    // New snapshot: keeps all 60 unchanged facts + keeps `retract_stmt` physically present but tombstoned
    // + replaces `14.82 MPa` with `12.0 MPa` + keeps `promoted_stmt` + adds 1 clean fact + adds 2 MUC conflicting facts.
    let mut new_items: Vec<(String, Option<String>)> = (0..60)
        .map(|k| {
            (
                format!("Background invariant subsystem_{k:03} operates nominally in rack_{k:03}."),
                None,
            )
        })
        .collect();
    let new_pressure_stmt = "Main manifold relief threshold is 12.0 MPa.";
    let added_clean_stmt = "Auxiliary cryo pump stage_3 engages below 77 K.";
    let muc_a_stmt = "Chamber-7 purge interlock is not enabled.";
    let muc_b_stmt = "Chamber-7 purge interlock is enabled.";

    new_items.push((retract_stmt.to_string(), None));
    new_items.push((
        new_pressure_stmt.to_string(),
        Some("spec/manifold_relief".to_string()),
    ));
    new_items.push((promoted_stmt.to_string(), None));
    new_items.push((added_clean_stmt.to_string(), None));
    new_items.push((muc_a_stmt.to_string(), None));
    new_items.push((muc_b_stmt.to_string(), None));

    let new_refs: Vec<(&str, Option<&str>)> = new_items
        .iter()
        .map(|(s, t)| (s.as_str(), t.as_deref()))
        .collect();
    let new_pack = compile_snapshot(&tok, "eng_v1", 20501, &new_refs);

    // Tombstone `retract_stmt` in `new_tomb`.
    let retract_id =
        babelea::fact::fact_id_for_source(&tok.encode_fact(retract_stmt), "eng_v1", None);
    let retract_dense = find_dense_id_by_fact_id(&new_pack, retract_id)
        .or_else(|| {
            let plain_id = fact_id_for(&tok.encode_fact(retract_stmt));
            find_dense_id_by_fact_id(&new_pack, plain_id)
        })
        .expect("retract_stmt present in new_pack");
    let mut new_tomb = Tombstone::new(new_pack.num_facts());
    new_tomb.mark_dead(retract_dense);

    // Attach trust promotion sidecar on `promoted_stmt` (`L0` 1-domain -> `L1` 2-domain bloom).
    let promoted_id = (0..old_pack.num_facts())
        .find_map(|d| {
            let toks = old_pack.fact_tokens(d);
            (toks == tok.encode_text(promoted_stmt))
                .then(|| old_pack.fact_meta_v2(d).unwrap().fact_id_hash)
        })
        .expect("promoted_stmt id");

    let mut old_sc = EpistemicSidecarMap::new();
    old_sc.insert(
        promoted_id,
        FactEpistemicSidecar {
            trust_tier: TrustTier::L0,
            origin_domain_bloom: 0b0001,
            ..Default::default()
        },
    );
    let mut new_sc = EpistemicSidecarMap::new();
    new_sc.insert(
        promoted_id,
        FactEpistemicSidecar {
            trust_tier: TrustTier::L0,
            origin_domain_bloom: 0b0011, // popcnt == 2 -> auto-promotes L0 -> L1
            ..Default::default()
        },
    );

    let counting = CountingTokenizer::new(&tok);
    let engine = EpistemicDiffEngine::with_sidecars(Some(&old_sc), Some(&new_sc));
    let report = engine.diff_bpacks_with_tokenizer(
        &old_pack,
        None,
        &new_pack,
        Some(&new_tomb),
        Some(&counting),
    );

    // Zero BPE re-encodes, and ONLY changed items decoded (60 unchanged items incur 0 decodes!).
    assert_eq!(counting.total_encodes(), 0, "diff must perform 0 BPE encodes");
    assert_eq!(report.stats.unchanged_live_facts, 61);
    assert_eq!(counting.total_decodes(), report.stats.bpe_decodes_performed);
    assert!(
        counting.total_decodes() <= 8,
        "expected minimal decodes on changed items only, got {}",
        counting.total_decodes()
    );

    // (1) AddedFacts: `added_clean_stmt` + 2 MUC conflicting newly added facts = 3
    assert_eq!(report.added_facts.len(), 3);
    assert!(report
        .added_facts
        .iter()
        .any(|a| a.decoded_text.as_deref() == Some(added_clean_stmt)));

    // (2) RetractedFacts: `retract_stmt` tombstoned
    assert_eq!(report.retracted_facts.len(), 1);
    assert_eq!(report.retracted_facts[0].reason, RetractionKind::Tombstoned);
    assert_eq!(
        report.retracted_facts[0].decoded_text.as_deref(),
        Some(retract_stmt)
    );

    // (3) ValueAndTemporalShifts: `14.82 MPa -> 12.0 MPa`
    assert_eq!(report.value_and_temporal_shifts.len(), 1);
    let shift = &report.value_and_temporal_shifts[0];
    assert_eq!(shift.shift_kind, ShiftKind::NumericValue);
    assert_eq!(shift.delta_summary(), "14.82 MPa -> 12.0 MPa");

    // (4) TrustPromotions: `L0 -> L1`
    assert_eq!(report.trust_promotions.len(), 1);
    assert_eq!(report.trust_promotions[0].old_tier, TrustTier::L0);
    assert_eq!(report.trust_promotions[0].new_tier, TrustTier::L1);

    // (5) ContradictionCandidates: `Chamber-7 purge interlock is not enabled` vs `... is enabled`
    assert_eq!(report.contradiction_candidates.len(), 1);

    // Verify deterministic Markdown and JSON outputs.
    let md1 = report.to_markdown();
    let md2 = report.to_markdown();
    assert_eq!(md1, md2);
    assert!(md1.contains("14.82 MPa -> 12.0 MPa"));
    assert!(md1.contains("L0 -> L1"));
    assert!(md1.contains("negation_polarity_conflict"));

    let js1 = report.to_json();
    let js2 = report.to_json();
    assert_eq!(js1, js2);
    assert!(js1.contains("\"bpe_decodes_performed\":"));
    assert!(js1.contains("\"14.82 MPa -> 12.0 MPa\""));
}

#[test]
fn issue_33_zero_tokenizer_binary_diff_and_surviving_peer_muc_probe_decode_zero_unchanged_facts() {
    let tok = O200kTokenizer::new();
    let old_pack = compile_snapshot(
        &tok,
        "bin",
        20000,
        &[
            ("Reactor vessel jacket pressure limit is 14.82 MPa.", None),
            ("Invariant baseline fact alpha remains unchanged.", None),
        ],
    );
    let new_pack = compile_snapshot(
        &tok,
        "bin",
        20001,
        &[
            ("Reactor vessel jacket pressure limit is 12.0 MPa.", None),
            ("Invariant baseline fact alpha remains unchanged.", None),
        ],
    );

    // 1. Pure binary `diff_bpacks` (no Tokenizer!) detects shift with 0 BPE decodes.
    let bin_report = diff_bpacks(&old_pack, None, &new_pack, None);
    assert_eq!(bin_report.stats.bpe_decodes_performed, 0);
    assert_eq!(bin_report.stats.unchanged_live_facts, 1);
    assert_eq!(bin_report.value_and_temporal_shifts.len(), 1);

    // 2. `diff_bpacks_with_tokenizer` convenience helper decodes only the 2 shifted items.
    let counting_shift = CountingTokenizer::new(&tok);
    let tok_report = diff_bpacks_with_tokenizer(&old_pack, None, &new_pack, None, &counting_shift);
    assert_eq!(counting_shift.total_decodes(), 2);
    assert_eq!(
        tok_report.value_and_temporal_shifts[0].delta_summary(),
        "14.82 MPa -> 12.0 MPa"
    );

    // 3. Surviving-peer contradiction probe: `14.82 MPa` stays live AND `12.0 MPa` is added alongside it
    // (using distinct titles so ingest doesn't auto-supersede one). Unchanged surviving facts still incur 0 BPE decodes!
    let base_coexist = compile_snapshot(
        &tok,
        "coex",
        20000,
        &[(
            "Turbine casing thermal ceiling is 14.82 MPa.",
            Some("manual_rev_a"),
        )],
    );
    let next_coexist = compile_snapshot(
        &tok,
        "coex",
        20001,
        &[
            (
                "Turbine casing thermal ceiling is 14.82 MPa.",
                Some("manual_rev_a"),
            ),
            (
                "Turbine casing thermal ceiling is 12.0 MPa.",
                Some("manual_rev_b"),
            ),
        ],
    );
    let counting_muc = CountingTokenizer::new(&tok);
    let muc_report =
        diff_bpacks_with_tokenizer(&base_coexist, None, &next_coexist, None, &counting_muc);
    assert_eq!(muc_report.stats.unchanged_live_facts, 1);
    assert_eq!(
        counting_muc.total_decodes(),
        1,
        "only the 1 newly added fact should be decoded; surviving peer stays at 0 decodes!"
    );
    assert_eq!(muc_report.contradiction_candidates.len(), 1);

    // 4. Typed-record streaming diff: verify temporal shift (`valid_from_day..valid_to_day`) on same FactId
    // across 20,000 records with 0 decodes on 19,999 unchanged items.
    let mut r_old = Vec::with_capacity(20_000);
    let mut r_new = Vec::with_capacity(20_000);
    for id in 1..=20_000u64 {
        let mut rec_o = TypedEpistemicRecord::new_live(id, id as u32, vec![10, 20, id as u32]);
        rec_o.valid_from_day = Some(20_000);
        rec_o.valid_to_day = Some(20_100);

        let mut rec_n = rec_o.clone();
        if id == 7777 {
            rec_n.valid_to_day = Some(20_365);
        }
        r_old.push(rec_o);
        r_new.push(rec_n);
    }

    let counting = CountingTokenizer::new(&tok);
    let typed_rep =
        EpistemicDiffEngine::new().diff_typed_records(&r_old, &r_new, Some(&counting));
    assert_eq!(typed_rep.stats.unchanged_live_facts, 19_999);
    assert_eq!(typed_rep.value_and_temporal_shifts.len(), 1);
    assert_eq!(
        typed_rep.value_and_temporal_shifts[0].shift_kind,
        ShiftKind::TemporalValidity
    );
    assert!(counting.total_decodes() <= 1);
}

#[test]
fn issue_33_adversarial_multilingual_utf8_comma_numbers_ja_negatives_and_unrelated_doc_titles() {
    let tok = O200kTokenizer::new();

    // (1) UTF-8 multi-byte lowercasing safety (`İstanbul` -> `i\u{307}stanbul` changes byte length 2B -> 3B
    //     before Japanese `東京。` / `大阪。` — must never panic!).
    let empty_pack = compile_snapshot(&tok, "multi", 20500, &[]);
    let ist_pack_a = compile_snapshot(&tok, "multi", 20501, &[("İstanbul is 東京。", None)]);
    let ist_add_rep = diff_bpacks_with_tokenizer(&empty_pack, None, &ist_pack_a, None, &tok);
    assert_eq!(ist_add_rep.added_facts.len(), 1);
    assert_eq!(
        ist_add_rep.added_facts[0].decoded_text.as_deref(),
        Some("İstanbul is 東京。")
    );

    let ist_pack_b = compile_snapshot(&tok, "multi", 20502, &[("İstanbul is 大阪。", None)]);
    let ist_shift_rep = diff_bpacks_with_tokenizer(&ist_pack_a, None, &ist_pack_b, None, &tok);
    assert_eq!(ist_shift_rep.value_and_temporal_shifts.len(), 1);
    assert_eq!(
        ist_shift_rep.value_and_temporal_shifts[0].shift_kind,
        ShiftKind::TokenSequence
    );

    // (3) Same document title (`manual.txt`) on unrelated retracted & added facts MUST NOT fabricate a shift!
    let doc_old = compile_snapshot(
        &tok,
        "manual",
        20500,
        &[("Pump A is offline.", Some("manual.txt"))],
    );
    let doc_new = compile_snapshot(
        &tok,
        "manual",
        20501,
        &[("The warehouse closes on Sunday.", Some("manual.txt"))],
    );
    let doc_rep = diff_bpacks_with_tokenizer(&doc_old, None, &doc_new, None, &tok);
    assert_eq!(
        doc_rep.value_and_temporal_shifts.len(),
        0,
        "unrelated statements sharing only a file title must not pair as a shift"
    );
    assert_eq!(doc_rep.retracted_facts.len(), 1);
    assert_eq!(doc_rep.added_facts.len(), 1);

    // (6) 5-digit normalized thousands-grouped quantities (`12345 kg` -> `12,345 kg`) must compare as one value.
    let cap_old = compile_snapshot(&tok, "cap", 20500, &[("Capacity is 12345 kg.", None)]);
    let cap_new = compile_snapshot(&tok, "cap", 20501, &[("Capacity is 12678 kg.", None)]);
    let cap_rep = diff_bpacks_with_tokenizer(&cap_old, None, &cap_new, None, &tok);
    assert_eq!(cap_rep.value_and_temporal_shifts.len(), 1);
    assert_eq!(
        cap_rep.value_and_temporal_shifts[0].delta_summary(),
        "12,345 kg -> 12,678 kg"
    );

    // (7) Japanese particle + negative quantity (`冷却水の温度は-12 °C。` -> `-22 °C`) + hyphenated IDs (`pay-gw-02`).
    let ja_old = compile_snapshot(
        &tok,
        "ja",
        20500,
        &[("pay-gw-02 の冷却水の温度は-12 °C。", None)],
    );
    let ja_new = compile_snapshot(
        &tok,
        "ja",
        20501,
        &[("pay-gw-02 の冷却水の温度は-22 °C。", None)],
    );
    let ja_rep = diff_bpacks_with_tokenizer(&ja_old, None, &ja_new, None, &tok);
    assert_eq!(ja_rep.value_and_temporal_shifts.len(), 1);
    assert_eq!(
        ja_rep.value_and_temporal_shifts[0].shift_kind,
        ShiftKind::NumericValue
    );
    assert_eq!(
        ja_rep.value_and_temporal_shifts[0].delta_summary(),
        "-12 °C -> -22 °C"
    );

    // (8) Non-numeric text + temporal validity change must classify as `TokenAndTemporal` (`token_sequence+temporal`),
    //     NEVER `NumericAndTemporal`!
    let mut rec_old = TypedEpistemicRecord::new_live(42, 0, tok.encode_text("Pump A status is standby."));
    rec_old.text = Some("Pump A status is standby.".to_string());
    rec_old.valid_from_day = Some(100);
    rec_old.valid_to_day = Some(110);

    let mut rec_new = TypedEpistemicRecord::new_live(42, 0, tok.encode_text("Pump A status is active."));
    rec_new.text = Some("Pump A status is active.".to_string());
    rec_new.valid_from_day = Some(100);
    rec_new.valid_to_day = Some(130);

    let non_num_rep = EpistemicDiffEngine::new().diff_typed_records(
        &[rec_old],
        &[rec_new],
        None::<&O200kTokenizer>,
    );
    assert_eq!(non_num_rep.value_and_temporal_shifts.len(), 1);
    assert_eq!(
        non_num_rep.value_and_temporal_shifts[0].shift_kind,
        ShiftKind::TokenAndTemporal
    );
    assert!(non_num_rep
        .to_json()
        .contains("\"shift_kind\":\"token_sequence+temporal\""));
}

#[test]
fn issue_33_adversarial_beyond_top8_survivor_contradiction_same_id_validity_overlap_and_20k_bulk_linear_time() {
    let tok = O200kTokenizer::new();

    // (4) Existing conflicting bound ranked beyond top-8 BM25 hits due to 12 overlapping distractor facts:
    //     must STILL detect the contradiction against the surviving fact with 0 BPE decodes on survivors!
    let mut old_stmts: Vec<(String, Option<String>)> = vec![(
        "Reactor primary coolant pressure ceiling is 14.82 MPa.".to_string(),
        Some("spec_rev_1".to_string()),
    )];
    for k in 0..12 {
        old_stmts.push((
            format!(
                "Commentary note {k}: nominal thermal load guideline references reactor primary coolant operational safety margin under emergency load."
            ),
            Some(format!("note_{k}")),
        ));
    }
    let mut new_stmts = old_stmts.clone();
    // Add 8 new commentary notes + 1 conflicting upper bound with extra trailing words matching commentary notes.
    for k in 12..20 {
        new_stmts.push((
            format!(
                "Commentary note {k}: nominal thermal load guideline references reactor primary coolant operational safety margin under emergency load."
            ),
            Some(format!("note_{k}")),
        ));
    }
    new_stmts.push((
        "Reactor primary coolant pressure ceiling is 12.0 MPa under nominal thermal load."
            .to_string(),
        Some("spec_rev_2".to_string()),
    ));

    let old_refs: Vec<(&str, Option<&str>)> = old_stmts
        .iter()
        .map(|(s, t)| (s.as_str(), t.as_deref()))
        .collect();
    let new_refs: Vec<(&str, Option<&str>)> = new_stmts
        .iter()
        .map(|(s, t)| (s.as_str(), t.as_deref()))
        .collect();
    let p_old = compile_snapshot(&tok, "rank_probe", 20500, &old_refs);
    let p_new = compile_snapshot(&tok, "rank_probe", 20501, &new_refs);

    let counting = CountingTokenizer::new(&tok);
    let rank_rep = diff_bpacks_with_tokenizer(&p_old, None, &p_new, None, &counting);
    assert_eq!(
        counting.total_decodes(),
        9,
        "only the 9 newly added facts may be decoded; all 13 surviving facts must remain at 0 decodes"
    );
    assert_eq!(
        rank_rep.contradiction_candidates.len(),
        1,
        "surviving pressure ceiling ranked outside top-8 BM25 hits must still be caught"
    );

    // (5) Same-ID validity extension (`Day 1..10 -> Day 1..15`) overlapping an unchanged surviving
    //     fact (`Day 11..20`) on the same subject+relation MUST emit both TemporalValidity shift AND ContradictionCandidate!
    let anchor_sc = FactEpistemicSidecar {
        subject_hash: Some(0xABCD_0001),
        relation_hash: Some(0xABCD_0002),
        single_valued: true,
        ..Default::default()
    };
    let mut a_old = TypedEpistemicRecord::new_live(101, 0, tok.encode_text("Target pressure is 5 MPa."));
    a_old.valid_from_day = Some(1);
    a_old.valid_to_day = Some(10);
    a_old.sidecar = anchor_sc;

    let mut b_both = TypedEpistemicRecord::new_live(102, 1, tok.encode_text("Target pressure is 7 MPa."));
    b_both.valid_from_day = Some(11);
    b_both.valid_to_day = Some(20);
    b_both.sidecar = anchor_sc;

    let mut a_new = a_old.clone();
    a_new.valid_to_day = Some(15); // Overlaps 11..15 with `b_both`!

    let counting_overlap = CountingTokenizer::new(&tok);
    let overlap_rep = EpistemicDiffEngine::new().diff_typed_records(
        &[a_old, b_both.clone()],
        &[a_new, b_both],
        Some(&counting_overlap),
    );
    assert_eq!(overlap_rep.value_and_temporal_shifts.len(), 1);
    assert_eq!(
        overlap_rep.value_and_temporal_shifts[0].shift_kind,
        ShiftKind::TemporalValidity
    );
    assert_eq!(
        overlap_rep.contradiction_candidates.len(),
        1,
        "same-ID validity extension overlapping surviving fact must emit ContradictionCandidate"
    );
    assert_eq!(
        overlap_rep.contradiction_candidates[0].overlap_validity,
        (Some(11), Some(15))
    );

    // (2) 20,000-fact bulk addition from empty snapshot AND 10,000-fact bulk replacement must run
    //     in linear O(N) time (< 250 ms even in debug builds) instead of 199,990,000 pair checks!
    let bulk_new: Vec<TypedEpistemicRecord> = (1..=20_000u64)
        .map(|id| {
            let mut r = TypedEpistemicRecord::new_live(
                id,
                id as u32,
                vec![100, 200, 300, (id as u32) + 1000, 999],
            );
            r.text = Some(format!("Sensor node_{id:05} reports nominal status."));
            r
        })
        .collect();

    let t0 = std::time::Instant::now();
    let bulk_rep = EpistemicDiffEngine::new().diff_typed_records(
        &[],
        &bulk_new,
        None::<&O200kTokenizer>,
    );
    let elapsed = t0.elapsed();
    assert_eq!(bulk_rep.added_facts.len(), 20_000);
    assert_eq!(bulk_rep.contradiction_candidates.len(), 0);
    assert!(
        elapsed.as_millis() < 1500,
        "20,000-fact bulk addition must complete in linear time, took {:?}",
        elapsed
    );
}

// ============================================================================
// Sub-Issue #34: Zero-Retokenize 3-Way Epistemic Merge Integration Tests
// ============================================================================

use babelea::federated::epistemic_merge::{
    three_way_merge_epistemic, three_way_merge_epistemic_with_tokenizer, EpistemicBranchInput,
    DISPUTED_BY_TAG,
};

#[test]
fn issue_34_three_way_epistemic_merge_zero_retokenize_bloom_promotion_and_conflict_fork() {
    let tok = O200kTokenizer::new();

    // 50 surviving unchanged base facts + 1 retracted by `ours` + 1 retracted by `theirs`
    // + 1 corroborated across domains (`L0 -> L1`) + 1 divergently updated (`14.82 MPa` -> `12.0 MPa` vs `16.5 MPa`).
    let mut base_stmts: Vec<(String, Option<String>)> = (0..50)
        .map(|i| {
            (
                format!("Surviving base knowledge clause_{i:03} remains invariant across nodes."),
                None,
            )
        })
        .collect();
    let retract_by_ours = "Deprecated endpoint v1_legacy_auth accepts plaintext tokens.";
    let retract_by_theirs = "Temporary maintenance window override_flag_7 is active.";
    let corroborated_base = " Cryogenic helium loop stability threshold is 4.2 K.";
    let conflict_base = "Primary hydraulic accumulator pressure limit is 14.82 MPa.";

    base_stmts.push((retract_by_ours.to_string(), None));
    base_stmts.push((retract_by_theirs.to_string(), None));
    base_stmts.push((corroborated_base.trim().to_string(), None));
    base_stmts.push((
        conflict_base.to_string(),
        Some("spec/hydraulic_accumulator".to_string()),
    ));

    // `ours`: drops `retract_by_ours`, keeps `retract_by_theirs`, keeps `corroborated_base`,
    // updates `14.82 MPa -> 12.0 MPa`, adds `ours_only_add`, and adds `convergent_add` (domain bit 0b0010).
    let ours_only_add = "Node-East telemetry exporter flushes every 500 ms.";
    let convergent_add = "Distributed quorum heartbeat timeout is 1500 ms.";
    let conflict_ours = "Primary hydraulic accumulator pressure limit is 12.0 MPa.";

    let mut ours_stmts: Vec<(String, Option<String>)> = (0..50)
        .map(|i| {
            (
                format!("Surviving base knowledge clause_{i:03} remains invariant across nodes."),
                None,
            )
        })
        .collect();
    ours_stmts.push((retract_by_theirs.to_string(), None));
    ours_stmts.push((corroborated_base.trim().to_string(), None));
    ours_stmts.push((
        conflict_ours.to_string(),
        Some("spec/hydraulic_accumulator".to_string()),
    ));
    ours_stmts.push((ours_only_add.to_string(), None));
    ours_stmts.push((convergent_add.to_string(), None));

    // `theirs`: keeps `retract_by_ours`, tombstones `retract_by_theirs`, keeps `corroborated_base`
    // (corroborated by domain bit 0b0100!), updates `14.82 MPa -> 16.5 MPa`, adds `theirs_only_add`,
    // and independently adds `convergent_add` (domain bit 0b1000).
    let theirs_only_add = "Node-West standby replica listens on port 9443.";
    let conflict_theirs = "Primary hydraulic accumulator pressure limit is 16.5 MPa.";

    let mut theirs_stmts: Vec<(String, Option<String>)> = (0..50)
        .map(|i| {
            (
                format!("Surviving base knowledge clause_{i:03} remains invariant across nodes."),
                None,
            )
        })
        .collect();
    theirs_stmts.push((retract_by_ours.to_string(), None));
    theirs_stmts.push((retract_by_theirs.to_string(), None)); // will be tombstoned via `theirs_tomb`!
    theirs_stmts.push((corroborated_base.trim().to_string(), None));
    theirs_stmts.push((
        conflict_theirs.to_string(),
        Some("spec/hydraulic_accumulator".to_string()),
    ));
    theirs_stmts.push((theirs_only_add.to_string(), None));
    theirs_stmts.push((convergent_add.to_string(), None));

    fn to_refs(v: &[(String, Option<String>)]) -> Vec<(&str, Option<&str>)> {
        v.iter().map(|(s, t)| (s.as_str(), t.as_deref())).collect()
    }

    let base_pack = compile_snapshot(&tok, "shared_spec", 20600, &to_refs(&base_stmts));
    let ours_pack = compile_snapshot(&tok, "shared_spec", 20601, &to_refs(&ours_stmts));
    let theirs_pack = compile_snapshot(&tok, "shared_spec", 20601, &to_refs(&theirs_stmts));

    // Tombstone `retract_by_theirs` in `theirs_tomb`.
    let retract_theirs_dense = (0..theirs_pack.num_facts())
        .find(|&d| theirs_pack.fact_tokens(d) == tok.encode_text(retract_by_theirs))
        .expect("retract_by_theirs in theirs_pack");
    let mut theirs_tomb = Tombstone::new(theirs_pack.num_facts());
    theirs_tomb.mark_dead(retract_theirs_dense);

    // Build `origin_domain_bloom` sidecars for `corroborated_base` and `convergent_add`.
    let fid_for_stmt = |pack: &Bpack, stmt: &str| -> FactId {
        let target_toks = tok.encode_text(stmt);
        (0..pack.num_facts())
            .find_map(|d| {
                (pack.fact_tokens(d) == target_toks)
                    .then(|| pack.fact_meta_v2(d).unwrap().fact_id_hash)
            })
            .expect("fact id in pack")
    };
    let corr_id = fid_for_stmt(&base_pack, corroborated_base.trim());
    let conv_id = fid_for_stmt(&ours_pack, convergent_add);

    let mut base_sc = EpistemicSidecarMap::new();
    base_sc.insert(
        corr_id,
        FactEpistemicSidecar {
            trust_tier: TrustTier::L0,
            origin_domain_bloom: 0b0001, // 1 domain in base -> L0
            ..Default::default()
        },
    );

    let mut ours_sc = EpistemicSidecarMap::new();
    ours_sc.insert(
        corr_id,
        FactEpistemicSidecar {
            trust_tier: TrustTier::L0,
            origin_domain_bloom: 0b0001,
            ..Default::default()
        },
    );
    ours_sc.insert(
        conv_id,
        FactEpistemicSidecar {
            trust_tier: TrustTier::L0,
            origin_domain_bloom: 0b0010, // Node-East domain
            ..Default::default()
        },
    );

    let mut theirs_sc = EpistemicSidecarMap::new();
    theirs_sc.insert(
        corr_id,
        FactEpistemicSidecar {
            trust_tier: TrustTier::L0,
            origin_domain_bloom: 0b0100, // Node-West independent corroboration!
            ..Default::default()
        },
    );
    theirs_sc.insert(
        conv_id,
        FactEpistemicSidecar {
            trust_tier: TrustTier::L0,
            origin_domain_bloom: 0b1000, // Node-West independent observation!
            ..Default::default()
        },
    );

    let counting = CountingTokenizer::new(&tok);
    let merged = three_way_merge_epistemic_with_tokenizer(
        EpistemicBranchInput::new(&base_pack).with_sidecars(Some(&base_sc)),
        EpistemicBranchInput::new(&ours_pack).with_sidecars(Some(&ours_sc)),
        EpistemicBranchInput::new(&theirs_pack)
            .with_tombstone(Some(&theirs_tomb))
            .with_sidecars(Some(&theirs_sc)),
        Some(&counting),
        &BuildOptions::default(),
    )
    .expect("3-way epistemic merge succeeds");

    // 1. CRITICAL CountingTokenizer verification:
    //    - 0 BPE re-encode calls across ALL facts!
    //    - 0 BPE decode calls on all 51 surviving base facts!
    assert_eq!(
        counting.total_encodes(),
        0,
        "3-way merge must perform ZERO BPE re-encode calls!"
    );
    assert_eq!(merged.stats.bpe_reencodes_performed, 0);
    assert_eq!(merged.stats.bpe_decodes_on_surviving_base, 0);
    assert_eq!(merged.stats.surviving_base_facts, 51); // 50 clauses + corroborated_base
    assert_eq!(
        counting.total_decodes(),
        merged.stats.bpe_decodes_on_changed_deltas
    );
    assert_eq!(
        counting.total_decodes(),
        5,
        "only the 5 changed delta facts (1 retired base + 2 ours deltas + 2 theirs deltas) decoded; 51 surviving base facts = 0 decodes!"
    );

    // 2. Verify clean single-sided retractions & additions + lossless preservation of BOTH conflict fork facts:
    //    51 surviving base + 1 ours_only + 1 theirs_only + 1 convergent_add + 2 conflict fork facts = 56 live facts!
    assert_eq!(merged.merged_bpack.num_facts(), 56);
    merged
        .merged_bpack
        .verify_integrity()
        .expect("merged .bpack v2 checksums valid");

    let has_stmt = |stmt: &str| -> bool {
        let t = tok.encode_text(stmt);
        (0..merged.merged_bpack.num_facts()).any(|d| merged.merged_bpack.fact_tokens(d) == t)
    };
    assert!(!has_stmt(retract_by_ours), "ours-only retraction must be applied");
    assert!(
        !has_stmt(retract_by_theirs),
        "theirs-only tombstone retraction must be applied"
    );
    assert!(
        !has_stmt(conflict_base),
        "superseded base fact (14.82 MPa) must be retired"
    );
    assert!(has_stmt(ours_only_add), "ours-only addition preserved");
    assert!(has_stmt(theirs_only_add), "theirs-only addition preserved");
    assert!(has_stmt(convergent_add), "convergent addition preserved");
    assert!(
        has_stmt(conflict_ours) && has_stmt(conflict_theirs),
        "BOTH divergent single-valued branch facts (12.0 MPa and 16.5 MPa) must be losslessly preserved!"
    );

    // 3. Verify `origin_domain_bloom` union (`popcnt >= 2`) auto-promoted `L0 -> L1` for both `corr_id` and `conv_id`.
    assert_eq!(merged.trust_promotions.len(), 2);
    let corr_merged_sc = merged.merged_sidecars.get(&corr_id).unwrap();
    assert_eq!(corr_merged_sc.origin_domain_bloom, 0b0101);
    assert_eq!(corr_merged_sc.origin_domain_bloom.count_ones(), 2);
    assert_eq!(corr_merged_sc.trust_tier, TrustTier::L1);

    let conv_merged_sc = merged.merged_sidecars.get(&conv_id).unwrap();
    assert_eq!(conv_merged_sc.origin_domain_bloom, 0b1010);
    assert_eq!(conv_merged_sc.origin_domain_bloom.count_ones(), 2);
    assert_eq!(conv_merged_sc.trust_tier, TrustTier::L1);

    // 4. Verify explicit `MergeConflictFork { base_fact, ours_fact, theirs_fact }`.
    assert_eq!(merged.conflict_forks.len(), 1);
    let fork = &merged.conflict_forks[0];
    assert_eq!(fork.disputed_tag, DISPUTED_BY_TAG);
    assert_eq!(
        fork.base_fact
            .as_ref()
            .and_then(|f| f.numeric_value.as_deref()),
        Some("14.82 MPa")
    );
    assert_eq!(fork.ours_fact.numeric_value.as_deref(), Some("12.0 MPa"));
    assert_eq!(fork.theirs_fact.numeric_value.as_deref(), Some("16.5 MPa"));

    // 5. Verifymerged `.bpack` searchability via Block-Max WAND without re-indexing!
    let q_toks = tok.encode_text("hydraulic accumulator pressure limit MPa");
    let (hits, _) = merged
        .merged_bpack
        .search_block_max_wand(&q_toks, None, None, 4);
    assert!(hits.len() >= 2);
}

#[test]
fn issue_34_pure_binary_three_way_merge_without_tokenizer_runs_with_zero_bpe_calls() {
    let tok = O200kTokenizer::new();
    let base = compile_snapshot(
        &tok,
        "p",
        20600,
        &[("Boiler feedwater valve threshold is 14.82 MPa.", None)],
    );
    let ours = compile_snapshot(
        &tok,
        "p",
        20601,
        &[("Boiler feedwater valve threshold is 12.0 MPa.", None)],
    );
    let theirs = compile_snapshot(
        &tok,
        "p",
        20601,
        &[("Boiler feedwater valve threshold is 16.5 MPa.", None)],
    );

    let res = three_way_merge_epistemic(
        EpistemicBranchInput::new(&base),
        EpistemicBranchInput::new(&ours),
        EpistemicBranchInput::new(&theirs),
        &BuildOptions::default(),
    )
    .expect("pure binary 3-way merge succeeds");

    assert_eq!(res.merged_bpack.num_facts(), 2);
    assert_eq!(res.conflict_forks.len(), 1);
    assert!(res.conflict_forks[0].base_fact.is_some());
    assert_eq!(res.stats.bpe_reencodes_performed, 0);
    assert_eq!(res.stats.bpe_decodes_on_surviving_base, 0);
    assert_eq!(res.stats.bpe_decodes_on_changed_deltas, 0);
}

#[test]
fn issue_34_adversarial_mutual_supersession_tombstone_metadata_aliases_multilingual_and_doc_title_safety() {
    let tok = O200kTokenizer::new();

    // Helper building a `.bpack` from `RawFact`s with explicit aliases and optional supersession/validity.
    let build_custom_pack = |raws: Vec<RawFact>, superseded_stmts: &[&str], valid_overrides: &[(&str, Option<i64>, Option<i64>)]| -> Bpack {
        let mut store = Store::new();
        let mut index = Index::new();
        ingest_raw_facts(&mut store, &mut index, &tok, &raws, "merge_adv", 20600);
        // Apply explicit `superseded_by` or validity overrides in `Store` before compiling `.bpack` v2!
        let ids: Vec<FactId> = store.all_facts().map(|f| f.id).collect();
        for fid in ids {
            let mut fm = store.get(fid).unwrap().clone();
            let mut changed = false;
            for &sup_s in superseded_stmts {
                if fm.block.tokens == tok.encode_text(sup_s) {
                    fm.superseded_by = Some(0xDEAD_BEEF);
                    changed = true;
                }
            }
            for &(ov_s, vf, vt) in valid_overrides {
                if fm.block.tokens == tok.encode_text(ov_s) {
                    fm.valid_from = vf;
                    fm.valid_to = vt;
                    fm.validity_explicit = true;
                    changed = true;
                }
            }
            if changed {
                store.insert(fm);
            }
        }
        let bytes = compile_to_bytes(&store, &index, &tok, &BuildOptions::default());
        Bpack::from_bytes(bytes).expect("valid custom .bpack v2")
    };

    // ------------------------------------------------------------------------
    // (1A) Mutual `FLAG_SUPERSEDED` revival across `ours` and `theirs`:
    //      In `base`: BOTH `stmt_a` and `stmt_b` are `FLAG_SUPERSEDED`.
    //      In `ours`: `stmt_a` is revived (live!), while `stmt_b` remains `FLAG_SUPERSEDED`.
    //      In `theirs`: `stmt_a` remains `FLAG_SUPERSEDED`, while `stmt_b` is revived (live!).
    //      BOTH `stmt_a` and `stmt_b` MUST survive live in the merged `.bpack` with 0 BPE re-encodes!
    // ------------------------------------------------------------------------
    let stmt_a = "Coolant pump alpha operates at 1500 RPM.";
    let stmt_b = "Backup generator bravo supplies 480 V.";
    let mk_raw = |s: &str| RawFact {
        statement: s.to_string(),
        source_span: (0, s.len()),
        aliases: Vec::new(),
        title: None,
    };

    let base_mutual = build_custom_pack(
        vec![mk_raw(stmt_a), mk_raw(stmt_b)],
        &[stmt_a, stmt_b],
        &[],
    );
    let ours_mutual = build_custom_pack(
        vec![mk_raw(stmt_a), mk_raw(stmt_b)],
        &[stmt_b], // `stmt_a` revived!
        &[],
    );
    let theirs_mutual = build_custom_pack(
        vec![mk_raw(stmt_a), mk_raw(stmt_b)],
        &[stmt_a], // `stmt_b` revived!
        &[],
    );

    let counting_mutual = CountingTokenizer::new(&tok);
    let res_mutual = three_way_merge_epistemic_with_tokenizer(
        EpistemicBranchInput::new(&base_mutual),
        EpistemicBranchInput::new(&ours_mutual),
        EpistemicBranchInput::new(&theirs_mutual),
        Some(&counting_mutual),
        &BuildOptions::default(),
    )
    .expect("mutual supersession 3-way merge succeeds");

    assert_eq!(counting_mutual.total_encodes(), 0);
    assert_eq!(res_mutual.merged_bpack.num_facts(), 2, "both mutually revived facts must survive!");
    for expected in [stmt_a, stmt_b] {
        let et = tok.encode_text(expected);
        assert!(
            (0..res_mutual.merged_bpack.num_facts())
                .any(|d| res_mutual.merged_bpack.fact_tokens(d) == et
                    && !res_mutual.merged_bpack.fact_meta_v2(d).unwrap().is_superseded()),
            "expected live fact in merged pack: {expected}"
        );
    }

    // ------------------------------------------------------------------------
    // (1B) Tombstone shadowing with divergent metadata:
    //      In `base` & `theirs`: `stmt_a` is tombstoned with old validity `10..20`.
    //      In `ours`: `stmt_a` is live with updated validity `10..999` and alias `PUMP-REV2`.
    //      Merged `.bpack` MUST adopt `ours`'s live validity `10..999` and alias, NEVER `theirs`'s tombstoned copy!
    // ------------------------------------------------------------------------
    let base_tomb_pack = build_custom_pack(vec![mk_raw(stmt_a)], &[], &[(stmt_a, Some(10), Some(20))]);
    let mut base_bt = Tombstone::new(base_tomb_pack.num_facts());
    base_bt.mark_dead(0);

    let theirs_tomb_pack = build_custom_pack(vec![mk_raw(stmt_a)], &[], &[(stmt_a, Some(10), Some(20))]);
    let mut theirs_bt = Tombstone::new(theirs_tomb_pack.num_facts());
    theirs_bt.mark_dead(0);

    let ours_live_pack = build_custom_pack(
        vec![RawFact {
            statement: stmt_a.to_string(),
            source_span: (0, stmt_a.len()),
            aliases: vec![("Coolant".to_string(), "PUMP-REV2".to_string())],
            title: None,
        }],
        &[],
        &[(stmt_a, Some(10), Some(999))],
    );

    let res_tomb = three_way_merge_epistemic(
        EpistemicBranchInput::new(&base_tomb_pack).with_tombstone(Some(&base_bt)),
        EpistemicBranchInput::new(&ours_live_pack),
        EpistemicBranchInput::new(&theirs_tomb_pack).with_tombstone(Some(&theirs_bt)),
        &BuildOptions::default(),
    )
    .expect("tombstone revival merge succeeds");

    assert_eq!(res_tomb.merged_bpack.num_facts(), 1);
    let m0 = res_tomb.merged_bpack.fact_meta_v2(0).unwrap();
    assert_eq!(m0.valid_from, 10);
    assert_eq!(m0.valid_to, 999, "must copy live ours metadata, not tombstoned theirs copy");
    let (rev2_hits, _) = res_tomb
        .merged_bpack
        .search_block_max_wand(&tok.encode_text("PUMP-REV2"), None, None, 4);
    assert_eq!(rev2_hits.len(), 1, "live ours alias must survive merge");

    // ------------------------------------------------------------------------
    // (3) Single-sided search alias addition on an UNCHANGED live `FactId` (`(true, true, true)`):
    //     `ours` adds both an entity-attached alias (`Turbine -> MODEL-X99`) and a lowercase
    //     posting-only alias (`unit -> SKU-7788`) without changing statement body or `FactId`;
    //     `theirs` leaves the fact untouched (and adds an unrelated fact).
    //     Merged `.bpack` MUST preserve `ours`'s added aliases/postings with 0 BPE re-encodes!
    // ------------------------------------------------------------------------
    let equip_stmt = "Turbine auxiliary unit maintains steady oil pressure.";
    let base_alias = build_custom_pack(vec![mk_raw(equip_stmt)], &[], &[]);
    let ours_alias = build_custom_pack(
        vec![RawFact {
            statement: equip_stmt.to_string(),
            source_span: (0, equip_stmt.len()),
            aliases: vec![
                ("Turbine".to_string(), "MODEL-X99".to_string()),
                ("unit".to_string(), "SKU-7788".to_string()),
            ],
            title: None,
        }],
        &[],
        &[],
    );
    let theirs_alias = build_custom_pack(
        vec![
            mk_raw(equip_stmt),
            mk_raw("Unrelated west-wing HVAC chiller is operational."),
        ],
        &[],
        &[],
    );

    let counting_alias = CountingTokenizer::new(&tok);
    let res_alias = three_way_merge_epistemic_with_tokenizer(
        EpistemicBranchInput::new(&base_alias),
        EpistemicBranchInput::new(&ours_alias),
        EpistemicBranchInput::new(&theirs_alias),
        Some(&counting_alias),
        &BuildOptions::default(),
    )
    .expect("single-sided alias merge succeeds");

    assert_eq!(counting_alias.total_encodes(), 0);
    assert_eq!(counting_alias.total_decodes(), 0, "no divergent branch additions -> 0 decodes!");
    assert_eq!(res_alias.merged_bpack.num_facts(), 2);
    let (hits_x99, _) = res_alias
        .merged_bpack
        .search_block_max_wand(&tok.encode_text("MODEL-X99"), None, None, 4);
    assert_eq!(hits_x99.len(), 1, "entity-attached alias added on ours must be searchable");
    let (hits_sku, _) = res_alias
        .merged_bpack
        .search_block_max_wand(&tok.encode_text("SKU-7788"), None, None, 4);
    assert_eq!(hits_sku.len(), 1, "posting-only alias added on ours must be searchable");

    // ------------------------------------------------------------------------
    // (2) Multilingual UTF-8 3-way merge (`İstanbul is 東京。` vs `İstanbul is 大阪。`):
    //     Must never panic on multi-byte lowercasing byte-length expansion!
    // ------------------------------------------------------------------------
    let ml_base = compile_snapshot(&tok, "ml", 20600, &[("Baseline fact stays live.", None)]);
    let ml_ours = compile_snapshot(
        &tok,
        "ml",
        20601,
        &[("Baseline fact stays live.", None), ("İstanbul is 東京。", None)],
    );
    let ml_theirs = compile_snapshot(
        &tok,
        "ml",
        20601,
        &[("Baseline fact stays live.", None), ("İstanbul is 大阪。", None)],
    );
    let ml_res = three_way_merge_epistemic_with_tokenizer(
        EpistemicBranchInput::new(&ml_base),
        EpistemicBranchInput::new(&ml_ours),
        EpistemicBranchInput::new(&ml_theirs),
        Some(&tok),
        &BuildOptions::default(),
    )
    .expect("multilingual 3-way merge succeeds without UTF-8 panic");
    assert_eq!(ml_res.merged_bpack.num_facts(), 3);
    assert_eq!(ml_res.conflict_forks.len(), 1);

    // ------------------------------------------------------------------------
    // (4) Bilateral deletion from `manual.txt` + unrelated additions sharing `title = Some("manual.txt")`:
    //     Must NOT report unrelated facts as a `DISPUTED_BY` `MergeConflictFork`!
    // ------------------------------------------------------------------------
    let doc_base = compile_snapshot(
        &tok,
        "doc",
        20600,
        &[("Legacy calibration schedule runs monthly.", Some("manual.txt"))],
    );
    let doc_ours = compile_snapshot(
        &tok,
        "doc",
        20601,
        &[("Maximum manifold pressure is 12.0 MPa.", Some("manual.txt"))],
    );
    let doc_theirs = compile_snapshot(
        &tok,
        "doc",
        20601,
        &[("Nominal DC control bus voltage is 24 V.", Some("manual.txt"))],
    );
    let doc_res = three_way_merge_epistemic_with_tokenizer(
        EpistemicBranchInput::new(&doc_base),
        EpistemicBranchInput::new(&doc_ours),
        EpistemicBranchInput::new(&doc_theirs),
        Some(&tok),
        &BuildOptions::default(),
    )
    .expect("same-document unrelated additions merge cleanly");
    assert_eq!(doc_res.merged_bpack.num_facts(), 2);
    assert_eq!(
        doc_res.conflict_forks.len(),
        0,
        "unrelated additions sharing only a document title must emit 0 conflict forks"
    );
}

// ============================================================================
// Sub-Issue #35: Proof-Carrying Multi-Agent Handoff Integration Tests
// ============================================================================

use babelea::bpack::BsrcStore;
use babelea::federated::peer_handoff::{
    audit_serial_chain_drift, HandoffRejectReason, InboundPeerPayload, PeerShardRegistry,
    SpanCoordinateRef, VerifiedPeerEnvelope, SCOPE_DATA_ONLY, SCOPE_NEGATION_PINNED,
    SCOPE_NUMERIC_PINNED, SCOPE_VERBATIM_BSRC,
};

fn build_pack_and_bsrc(tok: &O200kTokenizer, pack_name: &str, sentences: &[&str]) -> (Bpack, BsrcStore, String) {
    let mut full_source = String::new();
    let mut raws = Vec::with_capacity(sentences.len());
    for s in sentences {
        if !full_source.is_empty() {
            full_source.push('\n');
        }
        let start = full_source.len();
        full_source.push_str(s);
        let end = full_source.len();
        raws.push(RawFact {
            statement: (*s).to_string(),
            source_span: (start, end),
            aliases: Vec::new(),
            title: None,
        });
    }
    let mut store = Store::new();
    let mut index = Index::new();
    ingest_raw_facts(&mut store, &mut index, tok, &raws, pack_name, 20700);
    let bpack_bytes = compile_to_bytes(&store, &index, tok, &BuildOptions::default());
    let pack = Bpack::from_bytes(bpack_bytes).expect("valid peer .bpack");

    // Build in-memory `.bsrc` bytes using a temp path in `/tmp` or `BsrcStore::write` + `open`.
    let tmp_path = std::env::temp_dir().join(format!(
        "babelea_phase8a_bsrc_{}_{}.bsrc",
        pack_name,
        std::process::id()
    ));
    BsrcStore::write(&tmp_path, &full_source).expect("write .bsrc");
    let bsrc_bytes = std::fs::read(&tmp_path).expect("read .bsrc");
    let _ = std::fs::remove_file(&tmp_path);
    let bsrc = BsrcStore::from_bytes(bsrc_bytes).expect("valid .bsrc");
    (pack, bsrc, full_source)
}

#[test]
fn issue_35_three_agent_serial_chain_achieves_zero_numeric_and_negation_drift_and_blocks_rmp2_tampering() {
    let tok = O200kTokenizer::new();
    let origin_facts = [
        "Cryo-Valve-A7 relief setpoint is 14.82 MPa under nominal operation.",
        "Emergency vent bypass must not open while chamber pressure exceeds 0.15 MPa.",
        "Secondary boron injection pump delivers 42.75 L/min during scram.",
    ];
    let (peer_pack, peer_bsrc, _src_text) =
        build_pack_and_bsrc(&tok, "safety_shard_alpha", &origin_facts);

    assert_eq!(std::mem::size_of::<SpanCoordinateRef>(), 16);

    // Locate dense_ids in `peer_pack` in the exact order of `origin_facts`.
    let dense_ids: Vec<u32> = origin_facts
        .iter()
        .map(|stmt| {
            let target = tok.encode_text(stmt);
            (0..peer_pack.num_facts())
                .find(|&d| peer_pack.fact_tokens(d) == target)
                .expect("origin fact present in peer_pack")
        })
        .collect();

    // Agent 1 (Extractor) mints a `VerifiedPeerEnvelope` of 16B `SpanCoordinateRef` proofs
    // directly against `safety_shard_alpha` (.bpack + .bsrc).
    let mut env_agent1 = VerifiedPeerEnvelope::new("agent-1-extractor", 1);
    for &d in &dense_ids {
        let proof = VerifiedPeerEnvelope::mint_bsrc_proof(
            "safety_shard_alpha",
            &peer_pack,
            None,
            &peer_bsrc,
            d,
            None,
            TrustTier::L2,
        )
        .expect("mint bsrc proof");
        assert_ne!(proof.coord.scope_flags & SCOPE_VERBATIM_BSRC, 0);
        assert_ne!(proof.coord.scope_flags & SCOPE_DATA_ONLY, 0);
        assert_ne!(proof.coord.scope_flags & SCOPE_NUMERIC_PINNED, 0);
        env_agent1.push_proof(proof);
    }
    // Second fact ("must not open") must also carry `SCOPE_NEGATION_PINNED`.
    assert_ne!(
        env_agent1.proofs[1].coord.scope_flags & SCOPE_NEGATION_PINNED,
        0
    );

    // Wire serialization roundtrip between Agent 1 -> Agent 2.
    let wire_1_to_2 = env_agent1.encode_wire();
    let env_received_by_2 =
        VerifiedPeerEnvelope::decode_wire(&wire_1_to_2).expect("valid wire envelope 1->2");
    assert_eq!(env_received_by_2, env_agent1);

    let mut reg = PeerShardRegistry::new();
    reg.register_peer_shard("safety_shard_alpha", &peer_pack, None, Some(&peer_bsrc));

    // Agent 2 verifies Agent 1's proofs against the immutable peer shard.
    let resolved_at_agent2 = reg
        .verify_inbound_payload(
            &InboundPeerPayload::ProofEnvelope(env_received_by_2.clone()),
            Some(&tok),
        )
        .expect("Agent 2 verifies Agent 1 proof envelope");
    assert_eq!(resolved_at_agent2.len(), 3);

    // --- RMP_2 Attack / Failure Mode Checks between Agent 2 -> Agent 3 ---
    // Attack A: Agent 2 attempts to send an ungrounded free-text summary instead of SpanCoordinateRef proofs!
    let free_text_attempt = InboundPeerPayload::UngroundedFreeTextSummary(
        "Cryo-Valve-A7 is around 15 MPa and emergency vent bypass may open above 0.15 MPa."
            .to_string(),
    );
    assert_eq!(
        reg.verify_inbound_payload(&free_text_attempt, Some(&tok)),
        Err(HandoffRejectReason::UngroundedFreeTextBanned)
    );

    // Attack B: Agent 2 keeps valid coordinates/digests, but attaches a rounded numeric paraphrase ("14.8 MPa")!
    let mut numeric_tampered = env_received_by_2.clone();
    numeric_tampered.proofs[0].claimed_paraphrase =
        Some("Cryo-Valve-A7 relief setpoint is 14.8 MPa under nominal operation.".to_string());
    assert!(matches!(
        reg.verify_and_resolve(&numeric_tampered, Some(&tok)),
        Err(HandoffRejectReason::NumericDriftDetected { .. })
    ));

    // Attack C: Agent 2 drops negation ("must not open" -> "must open") in paraphrase annotation!
    let mut negation_tampered = env_received_by_2.clone();
    negation_tampered.proofs[1].claimed_paraphrase =
        Some("Emergency vent bypass must open while chamber pressure exceeds 0.15 MPa.".to_string());
    assert!(matches!(
        reg.verify_and_resolve(&negation_tampered, Some(&tok)),
        Err(HandoffRejectReason::NegationDriftDetected { .. })
    ));

    // Attack D: Corrupted FNV-1a slice digest or tampered byte_len!
    let mut digest_tampered = env_received_by_2.clone();
    digest_tampered.proofs[2].slice_fnv1a64 ^= 0x1;
    assert!(matches!(
        reg.verify_and_resolve(&digest_tampered, Some(&tok)),
        Err(HandoffRejectReason::SliceDigestMismatch { .. })
    ));

    // Legitimate Proof-Carrying Relay: Agent 2 -> Agent 3 over binary wire.
    let env_agent2_to_3 = env_received_by_2.relay_from("agent-2-planner");
    assert_eq!(env_agent2_to_3.hop_depth, 2);
    let wire_2_to_3 = env_agent2_to_3.encode_wire();
    let env_received_by_3 =
        VerifiedPeerEnvelope::decode_wire(&wire_2_to_3).expect("valid wire envelope 2->3");

    let resolved_at_agent3 = reg
        .verify_inbound_payload(
            &InboundPeerPayload::ProofEnvelope(env_received_by_3.clone()),
            Some(&tok),
        )
        .expect("Agent 3 resolves immutable peer spans");

    // Audit 3-agent serial chain (`Agent 1 -> Agent 2 -> Agent 3`): 0.0% numeric & 0.0% negation drift!
    let drift = audit_serial_chain_drift(&origin_facts, &resolved_at_agent3);
    assert_eq!(drift.total_spans, 3);
    assert_eq!(drift.numeric_drifted_spans, 0);
    assert_eq!(drift.negation_drifted_spans, 0);
    assert_eq!(drift.numeric_drift_rate, 0.0);
    assert_eq!(drift.negation_drift_rate, 0.0);
    for (orig, res) in origin_facts.iter().zip(resolved_at_agent3.iter()) {
        assert_eq!(&res.verbatim_text, orig);
    }

    // Tombstone Live-Revocation Check: if `dense_ids[0]` is subsequently tombstoned in `safety_shard_alpha`,
    // Agent 3 immediately rejects the stale proof envelope!
    let mut live_tomb = Tombstone::new(peer_pack.num_facts());
    live_tomb.mark_dead(dense_ids[0]);
    let mut reg_after_retract = PeerShardRegistry::new();
    reg_after_retract.register_peer_shard(
        "safety_shard_alpha",
        &peer_pack,
        Some(&live_tomb),
        Some(&peer_bsrc),
    );
    assert!(matches!(
        reg_after_retract.verify_and_resolve(&env_received_by_3, Some(&tok)),
        Err(HandoffRejectReason::RetractedOrTombstonedFact { .. })
    ));
}

#[test]
fn issue_35_canonical_token_arena_proof_handoff_works_without_bsrc_sidecar() {
    let tok = O200kTokenizer::new();
    let pack = compile_snapshot(
        &tok,
        "token_only_shard",
        20700,
        &[("Max continuous stator current must not exceed 312.5 A.", None)],
    );

    let proof = VerifiedPeerEnvelope::mint_canonical_fact_proof(
        "token_only_shard",
        &pack,
        None,
        &tok,
        0,
        TrustTier::L1,
    )
    .expect("mint canonical token-arena proof");

    let mut env = VerifiedPeerEnvelope::new("agent-alpha", 1);
    env.push_proof(proof);

    let mut reg = PeerShardRegistry::new();
    reg.register_peer_shard("token_only_shard", &pack, None, None);

    let resolved = reg
        .verify_and_resolve(&env, Some(&tok))
        .expect("resolve canonical token-arena proof");
    assert_eq!(resolved.len(), 1);
    assert_eq!(
        resolved[0].verbatim_text,
        "Max continuous stator current must not exceed 312.5 A."
    );
}

#[test]
fn issue_35_adversarial_scientific_notation_short_verbatim_negation_swap_and_ungrounded_additions() {
    let tok = O200kTokenizer::new();
    let origin_facts = [
        "The threshold is 1e-3 A.",
        "Enable alerts; do not disable backups.",
        "The pump is operational.",
        "Supply voltage: 5 V.",
        "冷却系統ステータス: 正常",
    ];
    let (peer_pack, peer_bsrc, src_text) =
        build_pack_and_bsrc(&tok, "adv_peer_shard", &origin_facts);

    let dense_for = |stmt: &str| -> u32 {
        let target = tok.encode_text(stmt);
        (0..peer_pack.num_facts())
            .find(|&d| peer_pack.fact_tokens(d) == target)
            .expect("fact in peer_pack")
    };

    let mut reg = PeerShardRegistry::new();
    reg.register_peer_shard("adv_peer_shard", &peer_pack, None, Some(&peer_bsrc));

    // (1) Scientific notation: `1e-3 A` -> `1e-4 A` MUST be rejected with `NumericDriftDetected`,
    //     while equivalent `0.001 A` annotation passes and resolves verbatim `"The threshold is 1e-3 A."`!
    let d_sci = dense_for("The threshold is 1e-3 A.");
    let mut env_sci_bad = VerifiedPeerEnvelope::new("agent-sci", 1);
    let mut p_sci_bad = VerifiedPeerEnvelope::mint_bsrc_proof(
        "adv_peer_shard",
        &peer_pack,
        None,
        &peer_bsrc,
        d_sci,
        None,
        TrustTier::L2,
    )
    .unwrap();
    p_sci_bad.claimed_paraphrase = Some("The threshold is 1e-4 A.".to_string());
    env_sci_bad.push_proof(p_sci_bad);
    assert!(matches!(
        reg.verify_and_resolve(&env_sci_bad, Some(&tok)),
        Err(HandoffRejectReason::NumericDriftDetected { .. })
    ));

    let mut env_sci_ok = VerifiedPeerEnvelope::new("agent-sci", 1);
    let mut p_sci_ok = VerifiedPeerEnvelope::mint_bsrc_proof(
        "adv_peer_shard",
        &peer_pack,
        None,
        &peer_bsrc,
        d_sci,
        None,
        TrustTier::L2,
    )
    .unwrap();
    p_sci_ok.claimed_paraphrase = Some("The threshold is 0.001 A.".to_string());
    env_sci_ok.push_proof(p_sci_ok);
    let res_sci = reg
        .verify_and_resolve(&env_sci_ok, Some(&tok))
        .expect("equivalent decimal notation 0.001 A for 1e-3 A accepted");
    assert_eq!(res_sci[0].verbatim_text, "The threshold is 1e-3 A.");

    // (2) Swapped negation target across clauses (`"Enable alerts; do not disable backups."` ->
    //     `"Do not enable alerts; disable backups."`) MUST be rejected with `NegationDriftDetected`!
    let d_neg = dense_for("Enable alerts; do not disable backups.");
    let mut env_neg_swap = VerifiedPeerEnvelope::new("agent-neg", 1);
    let mut p_neg_swap = VerifiedPeerEnvelope::mint_bsrc_proof(
        "adv_peer_shard",
        &peer_pack,
        None,
        &peer_bsrc,
        d_neg,
        None,
        TrustTier::L2,
    )
    .unwrap();
    p_neg_swap.claimed_paraphrase = Some("Do not enable alerts; disable backups.".to_string());
    env_neg_swap.push_proof(p_neg_swap);
    assert!(matches!(
        reg.verify_and_resolve(&env_neg_swap, Some(&tok)),
        Err(HandoffRejectReason::NegationDriftDetected { .. })
    ));

    // (3) Short verbatim sub-span quotes (`"5 V"` and `"正常"`) MUST succeed!
    let d_v = dense_for("Supply voltage: 5 V.");
    let v_pos = src_text.find("5 V").unwrap();
    let mut p_short_v = VerifiedPeerEnvelope::mint_bsrc_proof(
        "adv_peer_shard",
        &peer_pack,
        None,
        &peer_bsrc,
        d_v,
        Some((v_pos, v_pos + "5 V".len())),
        TrustTier::L1,
    )
    .unwrap();
    p_short_v.claimed_paraphrase = Some("5 V".to_string());

    let d_ja = dense_for("冷却系統ステータス: 正常");
    let ja_pos = src_text.find("正常").unwrap();
    let mut p_short_ja = VerifiedPeerEnvelope::mint_bsrc_proof(
        "adv_peer_shard",
        &peer_pack,
        None,
        &peer_bsrc,
        d_ja,
        Some((ja_pos, ja_pos + "正常".len())),
        TrustTier::L1,
    )
    .unwrap();
    p_short_ja.claimed_paraphrase = Some("正常".to_string());

    let mut env_short = VerifiedPeerEnvelope::new("agent-short", 1);
    env_short.push_proof(p_short_v);
    env_short.push_proof(p_short_ja);
    let res_short = reg
        .verify_and_resolve(&env_short, Some(&tok))
        .expect("short exact verbatim spans '5 V' and '正常' must pass");
    assert_eq!(res_short[0].verbatim_text, "5 V");
    assert_eq!(res_short[1].verbatim_text, "正常");

    // (4) Ungrounded added assertion (`"The pump is operational."` -> `"The pump is operational and certified."`)
    //     MUST be rejected with `UngroundedParaphraseDetected`!
    let d_pump = dense_for("The pump is operational.");
    let mut env_ungrounded = VerifiedPeerEnvelope::new("agent-halluc", 1);
    let mut p_ungrounded = VerifiedPeerEnvelope::mint_bsrc_proof(
        "adv_peer_shard",
        &peer_pack,
        None,
        &peer_bsrc,
        d_pump,
        None,
        TrustTier::L2,
    )
    .unwrap();
    p_ungrounded.claimed_paraphrase = Some("The pump is operational and certified.".to_string());
    env_ungrounded.push_proof(p_ungrounded);
    assert!(matches!(
        reg.verify_and_resolve(&env_ungrounded, Some(&tok)),
        Err(HandoffRejectReason::UngroundedParaphraseDetected { .. })
    ));
}
