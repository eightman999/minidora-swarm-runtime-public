//! Integration tests for checkpoint repacking and the relevance
//! gate (SPEC §8).

use babelea::atomize::SentenceAtomizer;
use babelea::index::Index;
use babelea::ingest::ingest;
use babelea::pack::PackConfig;
use babelea::repack::{repack, Checkpoint, RepackRequest};
use babelea::store::Store;
use babelea::tokenizer::{NaiveTokenizer, O200kTokenizer};

const FACTS: [&str; 6] = [
    "check_aabb_collision returns true when the hitbox of one entity overlaps the hitbox of another entity on both axes",
    "apply_gravity increases velocity_y by the gravity constant each frame and clamps the fall speed",
    "the player character runs and jumps across platforms in the game world",
    "the game loop updates the world and renders the frame at a fixed timestep",
    "tomato soup improves with basil and a slow simmer in the pot",
    "the committee approved the budget and published the annual report",
];

fn build() -> (Store, Index, NaiveTokenizer, Vec<babelea::fact::FactId>) {
    let tok = NaiveTokenizer;
    let mut store = Store::new();
    let mut index = Index::new();
    let mut ids = Vec::new();
    for s in FACTS {
        ids.extend(ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            s,
            "test",
            0,
        ));
    }
    for i in 0..40 {
        ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            &format!("the topic{i} and the summary{i} cover the agenda{i} and the minutes{i}"),
            "filler",
            0,
        );
    }
    (store, index, tok, ids)
}

fn cfg() -> PackConfig {
    PackConfig {
        budget_tokens: 500,
        saturation: 1.0,
        ..PackConfig::default()
    }
}

#[test]
fn repack_pulls_fact_the_initial_request_cannot_reach() {
    let (store, index, tok, ids) = build();
    let collision = ids[0];

    let initial = repack(
        &store,
        &index,
        &tok,
        &RepackRequest {
            original_request: "make a simple platformer game".to_string(),
            state_texts: Vec::new(),
            next_task: None,
            checkpoint: Checkpoint::TurnBoundary,
            spec_texts: Vec::new(),
        },
        &cfg(),
    );
    assert!(
        !initial.facts.contains(&collision),
        "initial pack must not contain the collision fact"
    );

    let stage = repack(
        &store,
        &index,
        &tok,
        &RepackRequest {
            original_request: "make a simple platformer game".to_string(),
            state_texts: vec![
                "if check_aabb_collision(player.hitbox(), enemy.hitbox()) { player.take_damage(1); }"
                    .to_string(),
            ],
            next_task: None,
            checkpoint: Checkpoint::StageBoundary,
            spec_texts: Vec::new(),
        },
        &cfg(),
    );
    assert!(
        stage.facts.contains(&collision),
        "stage repack must contain the collision fact"
    );
}

#[test]
fn repack_on_error_pulls_the_error_concept_fact() {
    let (store, index, tok, ids) = build();
    let gravity = ids[1];
    let p = repack(
        &store,
        &index,
        &tok,
        &RepackRequest {
            original_request: "make a simple platformer game".to_string(),
            state_texts: vec!["error[E0382]: borrow of moved value: `velocity_y`".to_string()],
            next_task: None,
            checkpoint: Checkpoint::OnError,
            spec_texts: Vec::new(),
        },
        &cfg(),
    );
    assert!(p.facts.contains(&gravity));
}

#[test]
fn repack_of_unrelated_state_is_gated_to_empty() {
    let (store, index, tok, _ids) = build();
    let p = repack(
        &store,
        &index,
        &tok,
        &RepackRequest {
            original_request: "push the branch and merge the remote".to_string(),
            state_texts: vec!["git push the branch and merge the remote".to_string()],
            next_task: None,
            checkpoint: Checkpoint::TurnBoundary,
            spec_texts: Vec::new(),
        },
        &cfg(),
    );
    assert!(
        p.facts.is_empty(),
        "unrelated state must repack to an empty pack"
    );
    assert_eq!(p.total_tokens, 0);
}

#[test]
fn stage_boundary_reserve_keeps_next_task_evidence_in_budget() {
    // Cycle 9 (SPEC §12.9): the next stage's function is named
    // only in the next-task item; the reserve must bring its
    // signature fact into a tight stage-2 pack without breaking
    // the exact budget.
    let tok = NaiveTokenizer;
    let mut store = Store::new();
    let mut index = Index::new();
    let mut beta = None;
    for fact in [
        "alpha_fn(state, value, lane) folds one integer value into a primed state and returns the new state",
        "the lane argument of alpha_fn must be one of the strings north east south or west or alpha_fn raises error ZV-114",
        "prime_fn(seed, rounds) creates a primed state from an integer seed",
        "prime_fn returns an opaque integer state that other functions accept",
        "the argument order of alpha_fn is state first then the value then the lane name",
        "beta_fn(state, width) reads an integer reading out of a primed state",
        "the width argument of beta_fn is a bit width between 4 and 24",
    ] {
        let ids = ingest(&mut store, &mut index, &SentenceAtomizer, &tok, fact, "test", 0);
        if fact.starts_with("beta_fn") {
            beta = Some(ids[0]);
        }
    }
    for i in 0..40 {
        ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            &format!("the topic{i} and the summary{i} cover the agenda{i} and the minutes{i}"),
            "filler",
            0,
        );
    }
    let req = RepackRequest {
        original_request: "prime a state and fold every value into the state on the north lane"
            .to_string(),
        state_texts: vec![
            "state = alpha_fn(state, v, 0) raised ZV-114 lane must be north".to_string(),
        ],
        spec_texts: Vec::new(),
        next_task: Some("return the 12 bit reading of the final state".to_string()),
        checkpoint: Checkpoint::StageBoundary,
    };
    let cfg = PackConfig {
        budget_tokens: 80,
        saturation: 1.0,
        ..PackConfig::default()
    };
    let p = repack(&store, &index, &tok, &req, &cfg);
    assert!(p.total_tokens <= 80, "reserve broke the budget");
    assert!(
        p.facts.contains(&beta.expect("beta fact")),
        "next-task signature fact must be reserved into the pack"
    );
}

#[test]
fn anchor_retention_keeps_named_band_the_floor_dropped() {
    // Cycle 12 (SPEC §12.12): a named function's whole band can
    // fall under the relative floor when louder bands inflate
    // the top score on a retry. Retention keeps the named
    // anchor's best fact; disabling it reproduces the drop.
    let tok = O200kTokenizer::new();
    let mut store = Store::new();
    let mut index = Index::new();
    let mut delta = None;
    let mut facts: Vec<String> = (0..8)
        .map(|i| {
            format!(
                "gamma_fn(state, value) fold every value into the primed state north lane merge two lists remove duplicate items return checksum variant{i}"
            )
        })
        .collect();
    facts.push(
        "checksum_fn(data, rounds, seed) computes the checksum of a list of byte values"
            .to_string(),
    );
    facts.push(
        "delta_fn(left, right, pivot) merge interleaves the list elements"
            .to_string(),
    );
    for fact in &facts {
        let ids = ingest(&mut store, &mut index, &SentenceAtomizer, &tok, fact, "test", 0);
        if fact.contains("delta_fn") {
            delta = Some(ids[0]);
        }
    }
    for i in 0..40 {
        ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            &format!("the topic{i} and the summary{i} cover the agenda{i} and the minutes{i}"),
            "filler",
            0,
        );
    }
    let req = RepackRequest {
        original_request: "merge the two lists and fold every value into the primed state"
            .to_string(),
        state_texts: vec![
            "state = gamma_fn(state, v) checksum_fn(data, rounds, seed) lane north".to_string(),
        ],
        spec_texts: vec!["quorvex.delta_fn".to_string()],
        next_task: Some(
            "remove duplicate items then return the checksum of the list".to_string(),
        ),
        checkpoint: Checkpoint::StageBoundary,
    };
    let cfg = PackConfig {
        budget_tokens: 250,
        saturation: 1.0,
        ..PackConfig::default()
    };
    let p = repack(&store, &index, &tok, &req, &cfg);
    assert!(
        p.facts.contains(&delta.expect("delta fact")),
        "named anchor band must be retained ({} facts)",
        p.facts.len()
    );
    assert!(p.total_tokens <= 250);

    // Pre-cycle-12 configuration: no retention, reserve not
    // restricted to at-risk candidates. Cycle 16 note: surface
    // folding alone now keeps this synthetic band (the folded
    // identifier parts match the spec text), so the drop this
    // test originally reproduced no longer occurs here; the
    // retention guarantee above is the invariant, and the
    // shape-retention test below still isolates a retention
    // rule against its off configuration.
    let off = PackConfig {
        anchor_retention_floor_ratio: 0.0,
        next_task_reserve_at_risk_only: false,
        ..cfg
    };
    let p_off = repack(&store, &index, &tok, &req, &off);
    assert!(p_off.total_tokens <= 250);
}

#[test]
fn shape_retention_keeps_return_shape_fact_the_band_missed() {
    // Cycle 14 (SPEC §12.14): the named anchor's band can be
    // present (signature fact packed) while its return-shape
    // fact is cut — gold name presence is not gold shape-fact
    // presence (multi3-rank-seal-list). Shape retention keeps
    // the shape fact; disabling it reproduces the gap.
    let tok = O200kTokenizer::new();
    let mut store = Store::new();
    let mut index = Index::new();
    let mut pair = None;
    let mut facts: Vec<String> = (0..16)
        .map(|i| {
            format!(
                "gamma_fn(state, value) fold every value into the primed state north lane merge two lists remove duplicate items return checksum variant{i}"
            )
        })
        .collect();
    facts.push(
        "seal_fn(packet, key_state) seals a packet of byte values with a primed key state"
            .to_string(),
    );
    facts.push(
        "seal_fn returns a pair of the sealed byte list and an integer tag together with additional descriptive material about household objects seasonal weather patterns garden tools kitchen utensils and ordinary daily routines".to_string(),
    );
    for fact in &facts {
        let ids = ingest(&mut store, &mut index, &SentenceAtomizer, &tok, fact, "test", 0);
        if fact.contains("returns a pair") {
            pair = Some(ids[0]);
        }
    }
    for i in 0..40 {
        ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            &format!("the topic{i} and the summary{i} cover the agenda{i} and the minutes{i}"),
            "filler",
            0,
        );
    }
    let req = RepackRequest {
        original_request:
            "fold every value into the primed state north lane merge two lists remove duplicate items return checksum seal packet primed key state"
                .to_string(),
        state_texts: vec![
            "state = gamma_fn(state, v) sealed = seal_fn(packet, key) lane north".to_string(),
        ],
        spec_texts: Vec::new(),
        next_task: Some(
            "remove duplicate items then return the checksum".to_string(),
        ),
        checkpoint: Checkpoint::StageBoundary,
    };
    let cfg = PackConfig {
        budget_tokens: 180,
        saturation: 1.0,
        anchor_shape_retention: true,
        ..PackConfig::default()
    };
    let p = repack(&store, &index, &tok, &req, &cfg);
    assert!(
        p.facts.contains(&pair.expect("pair fact")),
        "shape fact must be retained ({} facts / {} tok)",
        p.facts.len(),
        p.total_tokens
    );
    assert!(p.total_tokens <= 180);

    let off = PackConfig {
        anchor_shape_retention: false,
        ..cfg
    };
    let p_off = repack(&store, &index, &tok, &req, &off);
    assert!(
        !p_off.facts.contains(&pair.expect("pair fact")),
        "without shape retention the pair fact is cut ({} facts / {} tok)",
        p_off.facts.len(),
        p_off.total_tokens
    );
}
