//! Checkpoint-repack demo (SPEC §8): a developing coding task.
//!
//! Scenario: the initial request is "make a simple platformer game".
//! The store holds coding knowledge whose facts name specific
//! functions (`check_aabb_collision`, `apply_gravity`, ...). The
//! initial pack, built from the request alone, cannot contain those
//! facts — the request shares no token with them. As the task
//! develops, the structure re-packs at checkpoints with queries built
//! mechanically from the current state:
//!
//! 1. **Stage boundary**: code written so far mentions
//!    `check_aabb_collision` -> the repack contains its spec fact.
//! 2. **Error**: a compiler error mentions `velocity_y` -> the repack
//!    contains the `apply_gravity` fact.
//! 3. **Relevance gate**: an unrelated request/state (git operations)
//!    shares only generic tokens with the store -> the repack is
//!    empty with the gate on, and filled with noise with it off.
//!
//! Naive tokenizer, saturation disabled (measurement isolation, same
//! draft choices as `examples/probe.rs`). Run:
//! `cargo run --example repack_demo`

use babelea::atomize::SentenceAtomizer;
use babelea::fact::FactId;
use babelea::index::Index;
use babelea::ingest::ingest;
use babelea::pack::{pack, Pack, PackConfig};
use babelea::repack::{repack, Checkpoint, RepackRequest};
use babelea::retrieve::retrieve;
use babelea::store::Store;
use babelea::tokenizer::{NaiveTokenizer, Tokenizer};

pub const DEMO_FACTS: [&str; 16] = [
    "check_aabb_collision returns true when the hitbox of one entity overlaps the hitbox of another entity on both axes",
    "apply_gravity increases velocity_y by the gravity constant each frame and clamps the fall speed",
    "take_damage reduces health by the damage amount and starts the invincibility timer",
    "spawn_particles emits a burst of particles at the position where an enemy is destroyed",
    "play_jump_sound plays the jump sound effect through the audio mixer channel",
    "load_tilemap parses the tilemap file and builds the static collision grid",
    "the player character runs and jumps across platforms in the game world",
    "the game loop updates the world and renders the frame at a fixed timestep",
    "tomato soup improves with basil and a slow simmer in the pot",
    "the chef seasons the soup and tastes the broth before serving",
    "a library card lets the reader borrow books from the public library",
    "the train timetable lists the morning departures from the central station",
    "photosynthesis converts sunlight and water into sugar inside the leaf",
    "the committee approved the budget and published the annual report",
    "visitors admire the paintings and the sculptures in the museum hall",
    "the orchestra performed the symphony and the audience applauded",
];

const VOCAB: [&str; 8] = [
    "market", "garden", "harbor", "timber", "velvet", "copper", "meadow", "lantern",
];

fn build(tok: &NaiveTokenizer) -> (Store, Index, FactId, FactId) {
    let mut store = Store::new();
    let mut index = Index::new();
    let mut collision = None;
    let mut gravity = None;
    for (i, s) in DEMO_FACTS.iter().enumerate() {
        let ids = ingest(&mut store, &mut index, &SentenceAtomizer, tok, s, "demo", 0);
        if i == 0 {
            collision = Some(ids[0]);
        }
        if i == 1 {
            gravity = Some(ids[0]);
        }
    }
    // Deterministic fillers: generic words ("the", "and", "report")
    // become genuinely generic (high df), as in a real store.
    for i in 0..40 {
        let a = VOCAB[i % 8];
        let b = VOCAB[(i / 8) % 8];
        ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            tok,
            &format!("the {a} and the {b} report"),
            "demo",
            0,
        );
    }
    (store, index, collision.unwrap(), gravity.unwrap())
}

fn top_score(store: &Store, index: &Index, tok: &NaiveTokenizer, query: &str) -> f64 {
    let qt = tok.encode_text(query);
    retrieve(index, store, &qt, 64)
        .iter()
        .map(|(_, s)| *s)
        .fold(0.0, f64::max)
}

fn show(label: &str, query: &str, p: &Pack, top: f64, target: Option<(&str, FactId)>) {
    let target_str = match target {
        Some((name, id)) => format!("{name} in pack: {}", p.facts.contains(&id)),
        None => "-".to_string(),
    };
    println!("{label}\n  query: {query}\n  top seed score: {top:.3}  pack facts: {}  pack tokens: {}  {target_str}", p.facts.len(), p.total_tokens);
}

fn main() {
    let tok = NaiveTokenizer;
    let (store, index, collision_id, gravity_id) = build(&tok);
    let cfg = PackConfig {
        budget_tokens: 500,
        saturation: 1.0,
        ..PackConfig::default()
    };
    println!("corpus facts: {} (16 content + 40 filler)", store.len());
    println!("gate threshold (min_top_score): {:.1}\n", cfg.min_top_score);

    // ---- Before: pack from the initial request alone.
    let request = "make a simple platformer game";
    let initial_req = RepackRequest {
        original_request: request.to_string(),
        state_texts: Vec::new(),
        next_task: None,
        checkpoint: Checkpoint::TurnBoundary,
        spec_texts: Vec::new(),
    };
    let initial = repack(&store, &index, &tok, &initial_req, &cfg);
    show(
        "BEFORE initial request only",
        &initial_req.query_text(),
        &initial,
        top_score(&store, &index, &tok, &initial_req.query_text()),
        Some(("check_aabb_collision fact", collision_id)),
    );
    assert!(!initial.facts.contains(&collision_id));
    assert!(!initial.facts.contains(&gravity_id));
    println!();

    // ---- Checkpoint 1: stage boundary, code written so far.
    let code = "\
fn update(player: &mut Player, enemies: &[Enemy]) {
    for enemy in enemies {
        if check_aabb_collision(player.hitbox(), enemy.hitbox()) {
            player.take_damage(1);
        }
    }
}";
    let stage_req = RepackRequest {
        original_request: request.to_string(),
        state_texts: vec![code.to_string()],
        next_task: Some("wire enemy contact damage".to_string()),
        checkpoint: Checkpoint::StageBoundary,
        spec_texts: Vec::new(),
    };
    let stage = repack(&store, &index, &tok, &stage_req, &cfg);
    show(
        "AFTER stage-boundary repack (state = code so far)",
        &stage_req.query_text(),
        &stage,
        top_score(&store, &index, &tok, &stage_req.query_text()),
        Some(("check_aabb_collision fact", collision_id)),
    );
    assert!(stage.facts.contains(&collision_id));
    println!();

    // ---- Checkpoint 2: compiler error event.
    let error_log = "error[E0382]: borrow of moved value: `velocity_y` does not live long enough";
    let error_req = RepackRequest {
        original_request: request.to_string(),
        state_texts: vec![error_log.to_string()],
        next_task: Some("fix the borrow error in the physics update".to_string()),
        checkpoint: Checkpoint::OnError,
        spec_texts: Vec::new(),
    };
    let error_pack = repack(&store, &index, &tok, &error_req, &cfg);
    show(
        "AFTER error repack (state = compiler error)",
        &error_req.query_text(),
        &error_pack,
        top_score(&store, &index, &tok, &error_req.query_text()),
        Some(("apply_gravity fact", gravity_id)),
    );
    assert!(error_pack.facts.contains(&gravity_id));
    println!();

    // ---- Checkpoint 3: relevance gate on an unrelated turn.
    let git_req = RepackRequest {
        original_request: "push the branch and merge the remote".to_string(),
        state_texts: vec!["git push the branch and merge the remote".to_string()],
        next_task: None,
        checkpoint: Checkpoint::TurnBoundary,
        spec_texts: Vec::new(),
    };
    let gated = repack(&store, &index, &tok, &git_req, &cfg);
    show(
        "GATE unrelated turn, gate ON (default)",
        &git_req.query_text(),
        &gated,
        top_score(&store, &index, &tok, &git_req.query_text()),
        None,
    );
    assert!(gated.facts.is_empty(), "gate must empty the pack");

    let cfg_off = PackConfig {
        min_top_score: 0.0,
        ..cfg
    };
    let qt = tok.encode_text(&git_req.query_text());
    let scored = retrieve(&index, &store, &qt, 64);
    let ungated = pack(&store, &index, &tok, &qt, &scored, &cfg_off);
    show(
        "GATE unrelated turn, gate OFF (min_top_score = 0)",
        &git_req.query_text(),
        &ungated,
        top_score(&store, &index, &tok, &git_req.query_text()),
        None,
    );
    assert!(
        !ungated.facts.is_empty(),
        "without the gate the weak hits are packed as noise"
    );

    println!("\nDEMO OK: initial 0/2 target facts -> stage repack 1/1, error repack 1/1, unrelated repack gated to empty");
}
