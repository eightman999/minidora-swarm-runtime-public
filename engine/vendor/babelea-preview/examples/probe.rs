//! Recall probe v2: harder measurement on a deterministic synthetic
//! corpus.
//!
//! Corpus (fixed-seed LCG, fully reproducible): 48 entities, 22 facts
//! per entity — one gold fact (`Ent{i} likes Bev{i} daily special`),
//! one hard distractor (same entity, same verb, different object:
//! `Ent{i} likes Snack{i} daily special`), 19 other-attribute facts
//! for the same entity, and one bridge seed fact
//! (`the chef serves Bev{i} with Dish{i}`) that shares the entity
//! `Bev{i}` with the gold fact but no token with the gold's entity
//! name. Plus 200 LCG filler facts.
//!
//! Three query sections, at budgets 100 / 250 / 500:
//!
//! - **direct**: `Ent{i} likes` — full lexical overlap with gold.
//! - **paraphrased**: `Ent{i} enjoys` — the verb is replaced through a
//!   fixed synonym map, so the query's only content token shared with
//!   the gold fact is the entity name. The gold fact's index surface
//!   has no write-time synonym expansion (current spec), so ranking
//!   signal collapses to the entity token and the gold fact competes
//!   against all 22 same-entity facts on a tied score.
//! - **bridge**: `Dish{i} chef` — shares tokens only with the bridge
//!   seed fact, none with the gold fact, so lexical retrieval cannot
//!   reach gold at all. Reports recall with bridge expansion off vs.
//!   on (one specificity-scored bridge round via
//!   `candidates_for_query`, the same pipeline as `lib::answer_query`).
//!
//! Metrics: recall@budget (gold fact inside the pack) and, for the
//! direct/paraphrased sections, mean per-query precision
//! (1 / pack size when gold is packed, else 0).
//!
//! Draft choices, made for measurement isolation rather than as
//! design decisions: the naive tokenizer is used (speed), and pack
//! saturation is disabled (1.0) so the probe isolates retrieval +
//! budget from the saturation rule.
//!
//! Run with: `cargo run --example probe`

use babelea::atomize::SentenceAtomizer;
use babelea::fact::FactId;
use babelea::index::Index;
use babelea::ingest::ingest;
use babelea::pack::{pack, Pack, PackConfig};
use babelea::retrieve::{candidates_for_query, query_anchors, retrieve_with_anchors};
use babelea::store::Store;
use babelea::tokenizer::{NaiveTokenizer, Tokenizer};

/// Knuth MMIX LCG constants; deterministic across runs and platforms.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0 >> 11
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

const ENTITIES: usize = 48;
const FILLERS: usize = 200;
const VOCAB: [&str; 8] = [
    "market", "garden", "harbor", "timber", "velvet", "copper", "meadow", "lantern",
];

/// Other attributes per entity: (verb, object prefix). Same-entity
/// distractors — they share the entity token with every query for
/// that entity and nothing else.
const ATTRS: [(&str, &str); 19] = [
    ("works", "City"),
    ("lives", "Town"),
    ("plays", "Sport"),
    ("reads", "Book"),
    ("drives", "Car"),
    ("speaks", "Lang"),
    ("owns", "Pet"),
    ("wears", "Hat"),
    ("cooks", "Meal"),
    ("paints", "Art"),
    ("sings", "Song"),
    ("grows", "Plant"),
    ("fixes", "Tool"),
    ("rides", "Bike"),
    ("collects", "Coin"),
    ("watches", "Film"),
    ("writes", "Poem"),
    ("builds", "Model"),
    ("sails", "Boat"),
];

/// Fixed synonym map for paraphrased queries (query side only; fact
/// text and index surfaces are never rewritten).
const SYNONYMS: [(&str, &str); 3] = [
    ("likes", "enjoys"),
    ("works", "labors"),
    ("lives", "resides"),
];

fn paraphrase(query: &str) -> String {
    query
        .split_whitespace()
        .map(|w| {
            SYNONYMS
                .iter()
                .find(|(from, _)| *from == w)
                .map(|(_, to)| *to)
                .unwrap_or(w)
        })
        .collect::<Vec<_>>()
        .join(" ")
}

struct Corpus {
    store: Store,
    index: Index,
    gold: Vec<FactId>,
}

fn build_corpus(tok: &NaiveTokenizer) -> Corpus {
    let mut store = Store::new();
    let mut index = Index::new();
    let mut rng = Lcg(0xBABE_1EA5);
    let mut gold = Vec::new();

    for i in 0..ENTITIES {
        // Gold fact.
        let ids = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            tok,
            &format!("Ent{i} likes Bev{i} daily special"),
            "probe",
            0,
        );
        gold.push(ids[0]);
        // Hard distractor: same entity, same verb, different object.
        ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            tok,
            &format!("Ent{i} likes Snack{i} daily special"),
            "probe",
            0,
        );
        // Same-entity other-attribute distractors.
        for (verb, obj) in ATTRS {
            ingest(
                &mut store,
                &mut index,
                &SentenceAtomizer,
                tok,
                &format!("Ent{i} {verb} {obj}{i} daily special"),
                "probe",
                0,
            );
        }
        // Bridge seed: shares entity Bev{i} with gold, no token with
        // the gold's entity name or verb.
        ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            tok,
            &format!("the chef serves Bev{i} with Dish{i}"),
            "probe",
            0,
        );
    }
    // LCG filler facts.
    for _ in 0..FILLERS {
        let a = VOCAB[rng.below(VOCAB.len())];
        let b = VOCAB[rng.below(VOCAB.len())];
        let c = VOCAB[rng.below(VOCAB.len())];
        let fact = format!("{a} {b} {c} report");
        ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            tok,
            &fact,
            "probe",
            0,
        );
    }

    Corpus { store, index, gold }
}

/// Run retrieve (+ optional bridge expansion) and pack for one query.
fn run_query(
    c: &Corpus,
    tok: &NaiveTokenizer,
    query: &str,
    cfg: &PackConfig,
    bridge: bool,
) -> Pack {
    let q = tok.encode_text(query);
    let scored = if bridge {
        candidates_for_query(&c.store, &c.index, tok, query, &[], 512).0
    } else {
        retrieve_with_anchors(&c.index, &c.store, &q, &query_anchors(tok, query), 512)
    };
    pack(&c.store, &c.index, tok, &q, &scored, cfg)
}

/// Cycle-4 sweep overrides (SPEC §12.7):
/// BABELEA_ENTITY_SAT=<f>, BABELEA_MARGINAL_RATIO=<f>,
/// BABELEA_PRED_EXEMPT=1 (before = ENTITY_SAT=1,
/// MARGINAL_RATIO=0).
fn cycle4_overrides(cfg: &mut PackConfig) {
    if let Ok(v) = std::env::var("BABELEA_ENTITY_SAT") {
        if let Ok(f) = v.parse::<f64>() {
            cfg.entity_saturation = f;
        }
    }
    if std::env::var("BABELEA_MARGINAL_FLOOR").is_ok_and(|v| v == "1") {
        cfg.min_marginal_gain_ratio = cfg.min_relative_score;
    }
    if let Ok(v) = std::env::var("BABELEA_MARGINAL_RATIO") {
        if let Ok(f) = v.parse::<f64>() {
            cfg.min_marginal_gain_ratio = f;
        }
    }
    if std::env::var("BABELEA_PRED_EXEMPT").is_ok_and(|v| v == "1") {
        cfg.predicate_evidence_exempt = true;
    }
    if std::env::var("BABELEA_DERIVED_EXEMPT").is_ok_and(|v| v == "0") {
        cfg.derived_predicate_exempt = false;
    }
    if std::env::var("BABELEA_DERIVED_EXEMPT").is_ok_and(|v| v == "1") {
        cfg.derived_predicate_exempt = true;
    }
    if std::env::var("BABELEA_SUBJECT_EXEMPT").is_ok_and(|v| v == "1") {
        cfg.predicate_exempt_requires_subject_anchor = true;
    }
    if std::env::var("BABELEA_SUBJECT_EXEMPT").is_ok_and(|v| v == "0") {
        cfg.predicate_exempt_requires_subject_anchor = false;
    }
}

fn report_section(c: &Corpus, tok: &NaiveTokenizer, title: &str, queries: &[String]) {
    println!("== {title} ==");
    println!("budget\tqueries\thits\trecall\tprecision");
    for budget in [100usize, 250, 500] {
        let mut cfg = PackConfig {
            budget_tokens: budget,
            saturation: 1.0,
            ..PackConfig::default()
        };
        cycle4_overrides(&mut cfg);
        let mut hits = 0usize;
        let mut precision_sum = 0.0f64;
        for (query, gold_id) in queries.iter().zip(&c.gold) {
            let packed = run_query(c, tok, query, &cfg, false);
            if packed.facts.contains(gold_id) {
                hits += 1;
                precision_sum += 1.0 / packed.facts.len() as f64;
            }
        }
        println!(
            "{budget}\t{}\t{hits}\t{:.3}\t{:.3}",
            queries.len(),
            hits as f64 / queries.len() as f64,
            precision_sum / queries.len() as f64
        );
    }
    println!();
}

fn main() {
    let tok = NaiveTokenizer;
    let corpus = build_corpus(&tok);

    println!("corpus facts: {}", corpus.store.len());
    println!("queries per section: {}", corpus.gold.len());
    println!();

    let direct: Vec<String> = (0..ENTITIES).map(|i| format!("Ent{i} likes")).collect();
    let paraphrased: Vec<String> = direct.iter().map(|q| paraphrase(q)).collect();
    let bridge_queries: Vec<String> = (0..ENTITIES).map(|i| format!("Dish{i} chef")).collect();

    report_section(
        &corpus,
        &tok,
        "direct queries (full lexical overlap)",
        &direct,
    );
    report_section(
        &corpus,
        &tok,
        "paraphrased queries (likes -> enjoys)",
        &paraphrased,
    );

    println!("== bridge queries (no lexical path to gold) ==");
    println!("budget\tqueries\trecall (bridge off)\trecall (bridge on)");
    for budget in [100usize, 250, 500] {
        let mut cfg = PackConfig {
            budget_tokens: budget,
            saturation: 1.0,
            ..PackConfig::default()
        };
        cycle4_overrides(&mut cfg);
        let mut off = 0usize;
        let mut on = 0usize;
        for (query, gold_id) in bridge_queries.iter().zip(&corpus.gold) {
            if run_query(&corpus, &tok, query, &cfg, false)
                .facts
                .contains(gold_id)
            {
                off += 1;
            }
            if run_query(&corpus, &tok, query, &cfg, true)
                .facts
                .contains(gold_id)
            {
                on += 1;
            }
        }
        println!(
            "{budget}\t{}\t{:.3}\t{:.3}",
            bridge_queries.len(),
            off as f64 / bridge_queries.len() as f64,
            on as f64 / bridge_queries.len() as f64
        );
    }
}
