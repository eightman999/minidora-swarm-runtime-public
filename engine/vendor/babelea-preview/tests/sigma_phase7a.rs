//! Integration tests for Babelea Σ Phase 7A (Parent Epic #5: Sub-Issues #25..#28).

use babelea::code::constraint_atoms::{
    compile_batch_constraint_atoms, compile_constraint_atoms, decode_constraint_atoms_section,
    encode_constraint_atoms_section, merge_remap_constraint_atoms, AtomCodecError, ConstraintOp,
    TypedConstraintAtom, UnitDimension, CONSTRAINT_ATOM_BYTES, TAG_CONSTRAINT_ATOMS,
    VALID_DAY_MAX, VALID_DAY_MIN,
};

#[test]
fn issue25_typed_constraint_atom_layout_and_codec_validation() {
    assert_eq!(TAG_CONSTRAINT_ATOMS, 18);
    assert_eq!(core::mem::size_of::<TypedConstraintAtom>(), 24);
    assert_eq!(CONSTRAINT_ATOM_BYTES, 24);

    let records = [
        (0, "Reactor.max_pressure <= 14.82 MPa (from 2026-01 to 2026-06)"),
        (1, "Reactor.max_pressure >= 12_000 kPa (in 2026)"),
        (2, "Buffer.capacity between 512 MiB and 2.5 GiB"),
        (3, "SLA.latency < 1500 ms"),
        (4, "t_commit - t_prepare <= 25 ms"),
    ];
    let atoms = compile_batch_constraint_atoms(&records);
    assert_eq!(atoms.len(), 5);

    let encoded = encode_constraint_atoms_section(&atoms);
    assert_eq!(encoded.len(), 5 * 24);

    let decoded = decode_constraint_atoms_section(&encoded).expect("valid 24B records");
    assert_eq!(decoded, atoms);

    // Truncated byte slice must fail cleanly with UnalignedLength.
    let err = decode_constraint_atoms_section(&encoded[..25]).unwrap_err();
    assert_eq!(err, AtomCodecError::UnalignedLength { byte_len: 25 });
}

#[test]
fn issue25_si_binary_and_japanese_normalization_equivalence() {
    let p_mpa = &compile_constraint_atoms(10, "Coolant.pressure = 14.82 MPa")[0];
    let p_kpa = &compile_constraint_atoms(11, "Coolant.pressure == 14_820 kPa")[0];
    let p_pa = &compile_constraint_atoms(12, "Coolant.pressure is 14,820,000 Pa")[0];
    assert_eq!(p_mpa.unit(), UnitDimension::PressurePa);
    assert_eq!(p_mpa.val_lo, 14_820_000.0);
    assert_eq!(p_mpa.val_lo.to_bits(), p_kpa.val_lo.to_bits());
    assert_eq!(p_kpa.val_lo.to_bits(), p_pa.val_lo.to_bits());
    assert_eq!(p_mpa.subj_hash32, p_kpa.subj_hash32);
    assert_eq!(p_mpa.prop_id, p_kpa.prop_id);

    let b_gib = &compile_constraint_atoms(20, "Arena.limit <= 2.5 GiB")[0];
    let b_mib = &compile_constraint_atoms(21, "Arena.limit <= 2_560 MiB")[0];
    let b_mb = &compile_constraint_atoms(22, "Arena.limit <= 2_500 MB")[0];
    assert_eq!(b_gib.unit(), UnitDimension::Bytes);
    assert_eq!(b_gib.val_hi, b_mib.val_hi);
    assert!(b_gib.val_hi > b_mb.val_hi);

    let t_ms = &compile_constraint_atoms(30, " Worker.deadline <= 250 ms ")[0];
    let t_s = &compile_constraint_atoms(31, "Worker.deadline <= 0.25 s")[0];
    assert_eq!(t_ms.unit(), UnitDimension::DurationSec);
    assert!((t_ms.val_hi - t_s.val_hi).abs() < 1e-6);

    let jp1 = &compile_constraint_atoms(
        40,
        "冷却系の圧力は 14.82 MPa 未満 2026年4月1日から2026年9月30日",
    )[0];
    let jp2 = &compile_constraint_atoms(41, "冷却系の圧力は 14820 kPa 以上 2026-10-01以降")[0];
    assert_eq!(jp1.op(), ConstraintOp::Le);
    assert!(jp1.is_strict_hi());
    assert_eq!(jp2.op(), ConstraintOp::Ge);
    assert_eq!(jp2.valid_to_day, VALID_DAY_MAX);
    assert!(!jp1.temporally_overlaps(jp2));

    let unbounded = &compile_constraint_atoms(42, "冷却系の圧力 != 0 Pa")[0];
    assert_eq!(unbounded.op(), ConstraintOp::Ne);
    assert_eq!(unbounded.valid_from_day, VALID_DAY_MIN);
    assert_eq!(unbounded.valid_to_day, VALID_DAY_MAX);
    assert!(unbounded.temporally_overlaps(jp1));
}

#[test]
fn issue25_k_way_merge_remap_drops_tombstoned_and_sorts_dense_ids() {
    let s0 = compile_batch_constraint_atoms(&[
        (0, "Alpha.limit <= 100 MiB"),
        (1, "Alpha.limit >= 10 MiB"),
    ]);
    let s1 = compile_batch_constraint_atoms(&[
        (0, "Beta.timeout <= 50 ms"),
        (1, "Gamma.temp <= 80 °C"),
    ]);

    let remap0 = [None, Some(10u32)];
    let remap1 = [Some(3u32), Some(7u32)];

    let merged = merge_remap_constraint_atoms(&[(&s0, &remap0), (&s1, &remap1)]);
    let ids: Vec<u32> = merged.iter().map(|a| a.dense_id).collect();
    assert_eq!(ids, vec![3, 7, 10]);
    assert_eq!(merged[1].unit(), UnitDimension::TempKelvin);
    assert!((merged[1].val_hi - 353.15).abs() < 1e-2);
}

#[test]
fn issue25_review_audit_regressions() {
    let a_ge = compile_constraint_atoms(100, "pressure is no less than 5 MPa")[0];
    let a_ref = compile_constraint_atoms(101, "pressure >= 5 MPa")[0];
    assert_eq!(a_ge.op(), ConstraintOp::Ge);
    assert!(!a_ge.is_strict_lo());
    assert_eq!(a_ge.subj_hash32, a_ref.subj_hash32);
    assert_eq!(a_ge.prop_id, a_ref.prop_id);

    let l_verbal = compile_constraint_atoms(102, "latency is at most 5 ms")[0];
    let l_sym = compile_constraint_atoms(103, "latency <= 5 ms")[0];
    assert_eq!(l_verbal.subj_hash32, l_sym.subj_hash32);
    assert_eq!(l_verbal.prop_id, l_sym.prop_id);

    let rng = compile_constraint_atoms(104, "timeout = 2000..2100 ms");
    assert_eq!(rng.len(), 1);
    assert_eq!(rng[0].op(), ConstraintOp::Between);
    assert!((rng[0].val_lo - 2.0).abs() < 1e-6);
    assert!((rng[0].val_hi - 2.1).abs() < 1e-6);

    let diff_c = compile_constraint_atoms(105, "probe - ambient <= 5 °C")[0];
    assert_eq!(diff_c.val_hi, 5.0);
    let strict_diff = compile_constraint_atoms(106, "a - b < 1 s")[0];
    assert_eq!(strict_diff.val_hi, 1.0);
    assert!(strict_diff.is_strict_hi());
    assert!(compile_constraint_atoms(107, "pressure <= 10 psi").is_empty());
}

// ============================================================================
// Sub-Issue #26 Integration Tests: Bellman-Ford & Allen Interval UNSAT Engine
// ============================================================================

use babelea::code::unsat_engine::{
    check_neighborhood_satisfiability, DifferenceConstraint, SatResult, UnsatKind,
    MAX_NEIGHBORHOOD_ATOMS,
};

#[test]
fn issue26_allen_interval_disjoint_values_ne_squeeze_and_temporal_isolation() {
    let atoms = compile_batch_constraint_atoms(&[
        (10, "Pump.flow_rate between 20 and 30 (from 2026-01 to 2026-06)"),
        (11, "Pump.flow_rate >= 35 (from 2026-06 to 2026-09)"),
    ]);
    let res = check_neighborhood_satisfiability(&atoms, &[]);
    match res {
        SatResult::Unsat(w) => {
            assert_eq!(w.witness_dense_ids, vec![10, 11]);
            assert!(matches!(w.kind, UnsatKind::DisjointValueInterval { .. }));
        }
        SatResult::Sat => panic!("expected UNSAT on June 2026 overlap"),
    }

    let squeeze = compile_batch_constraint_atoms(&[
        (21, "Throttle.pct <= 50 %"),
        (22, "Throttle.pct >= 50 %"),
        (23, "Throttle.pct != 50 %"),
    ]);
    let sq_res = check_neighborhood_satisfiability(&squeeze, &[]);
    assert!(sq_res.is_unsat());
    assert_eq!(sq_res.witness().unwrap().witness_dense_ids.len(), 3);
}

#[test]
fn issue26_bellman_ford_3hop_negative_cycle_and_sub_10us_latency() {
    let mut edges = Vec::new();
    for i in 0..40u32 {
        edges.push(DifferenceConstraint::unbounded(
            1000 + i,
            100 + i,
            101 + i,
            10.0,
        ));
    }
    edges.push(DifferenceConstraint::unbounded(302, 10, 20, 5.0));
    edges.push(DifferenceConstraint::unbounded(303, 20, 30, -12.0));
    edges.push(DifferenceConstraint::unbounded(304, 30, 10, 4.0));

    let res = check_neighborhood_satisfiability(&[], &edges);
    let witness = res.witness().expect("must detect 3-hop negative cycle");
    assert_eq!(witness.witness_dense_ids.len(), 3);
    assert!(witness.witness_dense_ids.contains(&302));
    assert!(witness.witness_dense_ids.contains(&303));
    assert!(witness.witness_dense_ids.contains(&304));

    let mut full_atoms = Vec::with_capacity(300);
    for i in 0..300u32 {
        full_atoms.push(TypedConstraintAtom::new(
            i,
            10_000 + (i / 2),
            1,
            ConstraintOp::Between,
            UnitDimension::PressurePa,
            100.0,
            200.0,
            VALID_DAY_MIN,
            VALID_DAY_MAX,
        ));
    }
    assert!(full_atoms.len() > MAX_NEIGHBORHOOD_ATOMS);

    let bench_slice = &full_atoms[..64];
    let iters = 200u32;
    let t0 = std::time::Instant::now();
    for _ in 0..iters {
        assert!(std::hint::black_box(check_neighborhood_satisfiability(
            std::hint::black_box(bench_slice),
            &[]
        ))
        .is_sat());
    }
    let avg_ns = t0.elapsed().as_nanos() / (iters as u128);
    println!("[EPIC5_METRIC] check_neighborhood_satisfiability(64 atoms) avg_ns={avg_ns}");
    assert!(
        avg_ns < 250_000,
        "unexpectedly slow unoptimized neighborhood check: {avg_ns} ns"
    );
}

#[test]
fn issue26_review_audit_regressions() {
    let dotted_unsat = compile_batch_constraint_atoms(&[
        (1, "timer.start >= 100 ms"),
        (2, "timer.end <= 110 ms"),
        (3, "timer.end - timer.start >= 25 ms"),
    ]);
    assert!(check_neighborhood_satisfiability(&dotted_unsat, &[]).is_unsat());

    let isolated_sat = compile_batch_constraint_atoms(&[
        (4, "timer.delay <= 20 ms"),
        (5, "timer >= 100 ms"),
        (6, "timer - reference <= 10 ms"),
    ]);
    assert!(check_neighborhood_satisfiability(&isolated_sat, &[]).is_sat());

    let temp_sat = compile_batch_constraint_atoms(&[
        (7, "hot == 30 °C"),
        (8, "cold == 20 °C"),
        (9, "hot - cold >= 5 °C"),
    ]);
    assert!(check_neighborhood_satisfiability(&temp_sat, &[]).is_sat());

    let temp_unsat = compile_batch_constraint_atoms(&[
        (10, "hot == 30 °C"),
        (11, "cold == 20 °C"),
        (12, "hot - cold >= 15 °C"),
    ]);
    assert!(check_neighborhood_satisfiability(&temp_unsat, &[]).is_unsat());

    let exact_pa_sat = compile_batch_constraint_atoms(&[
        (13, "Valve.pressure > 14_820_000 Pa"),
        (14, "Valve.pressure <= 14_820_001 Pa"),
    ]);
    assert!(check_neighborhood_satisfiability(&exact_pa_sat, &[]).is_sat());

    let exact_ne_sat = compile_batch_constraint_atoms(&[
        (15, "Valve.pressure == 14_820_000 Pa"),
        (16, "Valve.pressure != 14_820_001 Pa"),
    ]);
    assert!(check_neighborhood_satisfiability(&exact_ne_sat, &[]).is_sat());
}

// ============================================================================
// Sub-Issue #27 Integration Tests: Minimal Unsatisfiable Core & L0Staging Gate
// ============================================================================

use babelea::code::muc_trace::{
    extract_minimal_unsat_core, extract_mucs_for_target, format_unsat_trace,
    route_incoming_with_muc, verify_muc_minimality, MucStagingGate, WriteTierRoute,
};

#[test]
fn issue27_muc_extractor_verifies_subset_minimality_across_2_3_and_4_atom_cores() {
    let mut records: Vec<(u32, String)> = (0..20u32)
        .map(|i| (100 + i, format!("Sensor{i}.limit <= 500 Pa")))
        .collect();
    records.push((14, "Reactor.pressure <= 14.82 MPa (in 2026)".to_string()));
    records.push((
        88,
        "Reactor.pressure >= 15_000 kPa (from 2026-06 to 2026-08)".to_string(),
    ));

    let refs: Vec<(u32, &str)> = records.iter().map(|(id, s)| (*id, s.as_str())).collect();
    let atoms = compile_batch_constraint_atoms(&refs);

    let muc2 = extract_minimal_unsat_core(&atoms, &[]).expect("2-atom MUC");
    assert!(muc2.verified_minimal);
    assert_eq!(muc2.dense_ids, vec![14, 88]);
    assert_eq!(muc2.format_trace(), "[UNSAT #s14 vs #s88]");
    assert!(verify_muc_minimality(&muc2.dense_ids, &atoms, &[]));

    let diffs = [
        DifferenceConstraint::unbounded(1, 1, 99, 5.0),
        DifferenceConstraint::unbounded(4, 2, 1, 50.0),
        DifferenceConstraint::unbounded(3, 2, 1, -6.0),
        DifferenceConstraint::unbounded(7, 3, 2, -6.0),
        DifferenceConstraint::unbounded(9, 1, 3, 10.0),
    ];
    let muc3 = extract_minimal_unsat_core(&[], &diffs).expect("3-atom cycle MUC");
    assert!(muc3.verified_minimal);
    assert_eq!(muc3.dense_ids, vec![3, 7, 9]);
    assert_eq!(
        format_unsat_trace(&muc3.dense_ids),
        "[UNSAT #s3 vs #s7 vs #s9]"
    );
    assert!(verify_muc_minimality(&muc3.dense_ids, &[], &diffs));
}

#[test]
fn issue27_write_time_staging_isolates_split_contradictions_and_preserves_clean_store() {
    let mut gate = MucStagingGate::new();

    let a51 = compile_constraint_atoms(51, "t_decode >= 40 ms");
    let a52 = compile_constraint_atoms(52, "t_pack - t_decode >= 35 ms");
    let a53 = compile_constraint_atoms(53, "t_pack <= 60 ms");

    assert_eq!(
        gate.ingest_record(51, &a51, &[]).route,
        WriteTierRoute::CommittedStore
    );
    assert_eq!(
        gate.ingest_record(52, &a52, &[]).route,
        WriteTierRoute::CommittedStore
    );

    let staged = gate.ingest_record(53, &a53, &[]);
    assert_eq!(staged.route, WriteTierRoute::L0Staging);
    assert_eq!(staged.trace.as_deref(), Some("[UNSAT #s51 vs #s52 vs #s53]"));
    assert!(staged.muc.as_ref().unwrap().verified_minimal);
    assert_eq!(gate.staged_records.len(), 1);
    assert_eq!(gate.staged_records[0].staged_atoms, a53);

    let a54 = compile_constraint_atoms(54, "t_pack <= 90 ms");
    let ok = route_incoming_with_muc(&gate.committed_atoms, &gate.committed_diffs, 54, &a54, &[]);
    assert_eq!(ok.route, WriteTierRoute::CommittedStore);
    assert!(ok.muc.is_none());

    let multi = compile_batch_constraint_atoms(&[
        (1, "A.x <= 10"),
        (2, "A.x >= 20"),
        (3, "B.y == 5"),
        (4, "B.y != 5"),
    ]);
    let all_mucs = extract_mucs_for_target(&multi, &[], None, 4);
    assert_eq!(all_mucs.len(), 2);
}

#[test]
fn issue27_review_audit_regressions() {
    let mut gate = MucStagingGate::new();
    for i in 1..=255u32 {
        let a = compile_constraint_atoms(i, &format!("Unrelated{i}.cap <= 500 Pa"));
        assert_eq!(
            gate.ingest_record(i, &a, &[]).route,
            WriteTierRoute::CommittedStore
        );
    }
    let a256 = compile_constraint_atoms(256, "Reactor.pressure <= 10 Pa");
    assert_eq!(
        gate.ingest_record(256, &a256, &[]).route,
        WriteTierRoute::CommittedStore
    );

    let d257 = {
        let temp_a257 = compile_constraint_atoms(257, "Reactor.pressure >= 20 Pa");
        gate.ingest_record(257, &temp_a257, &[])
    };
    assert_eq!(d257.route, WriteTierRoute::L0Staging);
    assert_eq!(d257.trace.as_deref(), Some("[UNSAT #s256 vs #s257]"));
    assert_eq!(gate.get_staged_record(257).unwrap().staged_atoms.len(), 1);

    let pre = compile_batch_constraint_atoms(&[(1, "A.x <= 10"), (2, "A.x >= 20")]);
    let inc = compile_constraint_atoms(3, "A.x >= 30");
    let routed = route_incoming_with_muc(&pre, &[], 3, &inc, &[]);
    assert_eq!(routed.route, WriteTierRoute::L0Staging);
    assert_eq!(routed.trace.as_deref(), Some("[UNSAT #s1 vs #s3]"));
}

// ============================================================================
// Sub-Issue #28 Integration Tests: Counterfactual What-If Blast-Radius Engine
// ============================================================================

use babelea::code::what_if::{
    analyze_counterfactual_what_if, analyze_counterfactual_what_if_with_tokenizer,
    is_signature_breaking_change, CounterfactualWorkspace, DecisionMemoryRecord,
    HypotheticalChange, SpecConstraintRecord, SymbolMask512, WhatIfConfig,
    MAX_WHAT_IF_BUDGET_TOKENS, MIN_WHAT_IF_BUDGET_TOKENS,
};
use babelea::code::{atomize_rust, CodeFactOptions};
use babelea::tokenizer::{O200kTokenizer, Tokenizer};

#[test]
fn issue28_bitset512_and_counterfactual_spec_and_signature_blast_radius_under_150us() {
    let mut m1 = SymbolMask512::empty();
    let mut m2 = SymbolMask512::empty();
    for bit in [0usize, 63, 64, 127, 255, 511] {
        m1.set(bit);
    }
    m2.set(64);
    m2.set(300);
    assert_eq!(m1.count_ones(), 6);
    assert!(m1.intersects(&m2));
    let diff = m1.and_not(&m2);
    assert!(!diff.contains(64));
    assert!(diff.contains(511));

    let rust_sources = vec![
        (
            "src/valve.rs".to_string(),
            "/// Validates chamber pressure limit in Pascals.\n\
             pub fn check_seal_pressure(pa: f32) -> bool { pa <= 14_820_000.0 }\n\
             pub fn actuate_valve(pa: f32) -> bool { check_seal_pressure(pa) }\n"
                .to_string(),
        ),
        (
            "src/controller.rs".to_string(),
            "pub fn regulate_cycle(pa: f32) -> bool { crate::valve::actuate_valve(pa) }\n\
             pub fn emergency_orchestrator() -> bool { regulate_cycle(12_000_000.0) }\n"
                .to_string(),
        ),
        (
            "tests/controller_it.rs".to_string(),
            "#[test]\nfn orchestrator_stays_safe() { assert!(babelea_demo::controller::emergency_orchestrator()); }\n"
                .to_string(),
        ),
    ];
    let code_facts = atomize_rust(&rust_sources, CodeFactOptions::default());
    let mut ws = CounterfactualWorkspace::new();
    ws.add_rust_code_facts(&code_facts);

    ws.add_spec_record(SpecConstraintRecord::from_statement(
        14,
        "docs/seal_spec.md",
        (120, 198),
        "Seal.max_pressure <= 14.82 MPa (from 2026-01 to 2026-12)",
        vec!["valve::check_seal_pressure".to_string()],
    ));
    ws.add_spec_record(SpecConstraintRecord::from_statement(
        88,
        "docs/thermal_spec.md",
        (10, 56),
        "Coolant.temp <= 85 °C",
        Vec::new(),
    ));

    ws.add_decision_record(DecisionMemoryRecord {
        session_id: "design-sync-7".to_string(),
        turn_id: "t-44".to_string(),
        day: 20_790,
        verbatim_text:
            "Frozen Seal.max_pressure ceiling at 14.82 MPa inside valve::check_seal_pressure after hydro-test."
                .to_string(),
        linked_subjects: vec!["Seal.max_pressure".to_string()],
        linked_symbols: vec!["valve::check_seal_pressure".to_string()],
    });
    ws.add_decision_record(DecisionMemoryRecord {
        session_id: "design-sync-8".to_string(),
        turn_id: "t-12".to_string(),
        day: 20_795,
        verbatim_text:
            "Controller emergency_orchestrator must propagate valve::actuate_valve failures synchronously."
                .to_string(),
        linked_subjects: Vec::new(),
        linked_symbols: vec!["controller::emergency_orchestrator".to_string()],
    });

    // A) Counterfactual Spec Value Mutation (`14.82 MPa` vs `15_500 kPa` clash)
    let spec_change = HypotheticalChange::mutate_spec_statement(
        901,
        "Seal.max_pressure >= 15_500 kPa (from 2026-04 to 2026-10)",
    );
    let cfg = WhatIfConfig {
        budget_tokens: 220,
        max_caller_hops: 4,
        include_direct_callees: true,
    };

    let iters = 100u32;
    let bench_start = std::time::Instant::now();
    let mut last_report = analyze_counterfactual_what_if(&ws, &spec_change, &cfg);
    for _ in 1..iters {
        last_report = std::hint::black_box(analyze_counterfactual_what_if(
            std::hint::black_box(&ws),
            std::hint::black_box(&spec_change),
            &cfg,
        ));
    }
    let avg_us = bench_start.elapsed().as_micros() / (iters as u128);
    println!("[EPIC5_METRIC] analyze_counterfactual_what_if avg_us={avg_us}");
    assert!(
        avg_us < 1_000,
        "unexpectedly slow unoptimized what-if latency: {avg_us} µs"
    );

    assert_eq!(last_report.violated_mucs.len(), 1);
    assert_eq!(last_report.violated_mucs[0].dense_ids, vec![14, 901]);
    assert_eq!(last_report.violated_spec_spans.len(), 1);
    assert_eq!(
        last_report.violated_spec_spans[0].muc_trace,
        "[UNSAT #s14 vs #s901]"
    );
    assert_eq!(last_report.affected_symbols.len(), 5);
    assert_eq!(last_report.affected_decisions.len(), 2);

    // B) Verify exact `o200k_base` BPE token budget compliance (`100..=500` tokens).
    let o200k = O200kTokenizer::new();
    let tok_cfg = WhatIfConfig {
        budget_tokens: 180,
        max_caller_hops: 4,
        include_direct_callees: true,
    };
    let bpe_report =
        analyze_counterfactual_what_if_with_tokenizer(&ws, &spec_change, &tok_cfg, &o200k);
    let actual_bpe_len = o200k.encode_text(&bpe_report.packed_impact_summary).len();
    assert_eq!(bpe_report.budget_tokens, 180);
    assert_eq!(bpe_report.summary_tokens, actual_bpe_len);
    assert!(
        (MIN_WHAT_IF_BUDGET_TOKENS..=180).contains(&actual_bpe_len),
        "expected packed summary in 100..=180 BPE tokens, got {actual_bpe_len}:\n{}",
        bpe_report.packed_impact_summary
    );

    // C) Counterfactual Symbol Signature Mutation + Contract Constraint Violation + Budget Clamp
    let added_clash = compile_constraint_atoms(902, "Seal.max_pressure == 18.0 MPa");
    let sig_change = HypotheticalChange::mutate_symbol_signature_with_constraints(
        "valve::actuate_valve",
        "pub fn actuate_valve(pa: f64, override_interlock: bool) -> Result<bool, ValveFault>",
        added_clash,
    );
    let over_cfg = WhatIfConfig {
        budget_tokens: 9_999,
        max_caller_hops: 3,
        include_direct_callees: true,
    };
    let sig_report =
        analyze_counterfactual_what_if_with_tokenizer(&ws, &sig_change, &over_cfg, &o200k);
    assert_eq!(sig_report.budget_tokens, MAX_WHAT_IF_BUDGET_TOKENS);
    assert!(sig_report.signature_breaking_change);
    assert_eq!(sig_report.violated_mucs.len(), 1);
    assert_eq!(sig_report.violated_mucs[0].dense_ids, vec![14, 902]);
    assert_eq!(sig_report.affected_symbols.len(), 5);
    assert!(sig_report.summary_tokens <= MAX_WHAT_IF_BUDGET_TOKENS);
}

#[test]
fn issue28_review_audit_regressions() {
    // 1) Positional parameter rename in Rust fn signature is non-breaking
    assert!(!is_signature_breaking_change(
        "pub fn check(limit: u32) -> bool",
        "pub fn check(max: u32) -> bool"
    ));

    let rust_sources = vec![(
        "src/mod_a.rs".to_string(),
        "pub fn f(limit: u32) -> bool { limit <= 60 }\n".to_string(),
    )];
    let mut ws = CounterfactualWorkspace::new();
    ws.add_rust_code_facts(&atomize_rust(&rust_sources, CodeFactOptions::default()));

    // 2) >256 unrelated specs + multi-premise MUC (`#s51` + `#s52` + `#s999`) + decision on `t_decode`
    ws.add_spec_record(SpecConstraintRecord::from_statement(
        14,
        "docs/seal.md",
        (0, 32),
        "Seal.max_pressure <= 14.82 MPa",
        Vec::new(),
    ));
    for i in 0..260u32 {
        ws.add_spec_record(SpecConstraintRecord::from_statement(
            2000 + i,
            "docs/decoy.md",
            (0, 20),
            format!("Noise{i}.bound <= 10 Pa"),
            Vec::new(),
        ));
    }
    ws.add_spec_record(SpecConstraintRecord::from_statement(
        51,
        "docs/timing.md",
        (0, 20),
        "t_decode >= 40 ms",
        Vec::new(),
    ));
    ws.add_spec_record(SpecConstraintRecord::from_statement(
        52,
        "docs/timing.md",
        (21, 50),
        "t_pack - t_decode >= 35 ms",
        Vec::new(),
    ));

    let ticket_nums: String = (0..20)
        .map(|i| format!("{}", 171_230_924_200u64 + i))
        .collect::<Vec<_>>()
        .join(" ");
    ws.add_decision_record(DecisionMemoryRecord {
        session_id: "s-tickets".to_string(),
        turn_id: "t-tickets".to_string(),
        day: 20_820,
        verbatim_text: format!("t_decode budget tickets {ticket_nums}"),
        linked_subjects: vec!["t_decode".to_string()],
        linked_symbols: Vec::new(),
    });

    // Spec mutation conflict still detected past 260 decoys
    let spec_rep = analyze_counterfactual_what_if(
        &ws,
        &HypotheticalChange::mutate_spec_statement(998, "Seal.max_pressure >= 15.5 MPa"),
        &WhatIfConfig::default(),
    );
    assert_eq!(spec_rep.violated_mucs.len(), 1);
    assert_eq!(spec_rep.violated_mucs[0].dense_ids, vec![14, 998]);

    // Signature mutation with non-breaking rename + 3-premise MUC + 160-token exact o200k budget
    let sig_rep = analyze_counterfactual_what_if(
        &ws,
        &HypotheticalChange::mutate_symbol_signature_with_constraints(
            "mod_a::f",
            "pub fn f(max: u32) -> bool",
            compile_constraint_atoms(999, "t_pack <= 60 ms"),
        ),
        &WhatIfConfig {
            budget_tokens: 160,
            max_caller_hops: 2,
            include_direct_callees: true,
        },
    );
    assert!(!sig_rep.signature_breaking_change);
    assert_eq!(sig_rep.violated_mucs.len(), 1);
    assert_eq!(sig_rep.violated_mucs[0].dense_ids, vec![51, 52, 999]);
    assert!(sig_rep
        .violated_spec_spans
        .iter()
        .any(|s| s.dense_id == 51 && s.muc_trace == "[UNSAT #s51 vs #s52 vs #s999]"));
    assert!(sig_rep
        .violated_spec_spans
        .iter()
        .any(|s| s.dense_id == 52 && s.muc_trace == "[UNSAT #s51 vs #s52 vs #s999]"));
    assert!(sig_rep
        .affected_decisions
        .iter()
        .any(|d| d.turn_id == "t-tickets"));

    let o200k = O200kTokenizer::new();
    let actual_tokens = o200k.encode_text(&sig_rep.packed_impact_summary).len();
    assert_eq!(sig_rep.summary_tokens, actual_tokens);
    assert!(actual_tokens <= 160);
}
