//! Structural invariants of the skeleton: exact budget, determinism,
//! supersession exclusion, snapshot pinning.

use babelea::fact::TokenId;
use babelea::index::Index;
use babelea::ingest::{ingest, Atomizer, RawFact};
use babelea::pack::{pack, PackConfig};
use babelea::reader::Reader;
use babelea::retrieve::retrieve;
use babelea::serialize::serialize;
use babelea::store::Store;
use babelea::tokenizer::NaiveTokenizer;
use babelea::{answer_query, tokenizer::Tokenizer};

struct LineAtomizer;
impl Atomizer for LineAtomizer {
    fn atomize(&self, source: &str) -> Vec<RawFact> {
        source
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| RawFact {
                statement: l.to_string(),
                source_span: (0, l.len()),
                aliases: Vec::new(),
                title: None,
            })
            .collect()
    }
}

struct EchoReader;
impl Reader for EchoReader {
    fn answer(&self, _query: &[TokenId], pack: &[TokenId]) -> String {
        pack.len().to_string()
    }
}

fn build_store() -> (Store, Index, NaiveTokenizer) {
    let mut store = Store::new();
    let mut index = Index::new();
    let tok = NaiveTokenizer;
    let src = "alice likes tea\nalice works in kyoto\nbob likes coffee\n\
               alice visited nara in spring\ncarol studies rust daily";
    ingest(
        &mut store,
        &mut index,
        &LineAtomizer,
        &tok,
        src,
        "pack-a",
        0,
    );
    (store, index, tok)
}

#[test]
fn pack_never_exceeds_exact_budget() {
    let (store, index, tok) = build_store();
    let q = tok.encode_text("alice likes");
    let scored = retrieve(&index, &store, &q, 64);
    let cfg = PackConfig {
        budget_tokens: 12,
        saturation: 0.7,
        predicate_class_saturation: true,
        min_top_score: 0.0,
        reference_day: None,
        min_relative_score: 0.0,
        entity_saturation: 1.0,
        min_marginal_gain_ratio: 0.0,
        predicate_evidence_exempt: false,
        derived_predicate_exempt: true,
        predicate_exempt_requires_subject_anchor: false,
        next_task_reserve_fraction: 0.0,
        next_task_reserve_floor_ratio: 0.0,
        next_task_reserve_at_risk_only: false,
        anchor_retention_floor_ratio: 0.0,
        anchor_retention_next_task: false,
        anchor_shape_retention: false,
        anchor_shape_retention_floor_ratio: 0.0,
        anchor_shape_retention_next_task: false,
        gain_length_exponent: 1.0,
        prose_floor_median_len: 0,
        prose_floor_ratio: 0.0,
        serialize_fact_titles: false,
    };
    let p = pack(&store, &index, &tok, &q, &scored, &cfg);
    assert!(
        p.total_tokens <= 12,
        "pack exceeded budget: {}",
        p.total_tokens
    );
    let tokens = serialize(&store, &p, tok.delimiter());
    assert_eq!(tokens.len(), p.total_tokens);
}

#[test]
fn query_pipeline_is_deterministic() {
    let (store, index, tok) = build_store();
    let cfg = PackConfig::default();
    let a = answer_query(&store, &index, &tok, &EchoReader, "alice likes tea", &cfg);
    let b = answer_query(&store, &index, &tok, &EchoReader, "alice likes tea", &cfg);
    assert_eq!(a, b);
    assert_ne!(a, "0", "expected a non-empty pack for a matching query");
}

#[test]
fn superseded_facts_are_never_packed() {
    let (mut store, mut index, tok) = build_store();
    let ids = ingest(
        &mut store,
        &mut index,
        &LineAtomizer,
        &tok,
        "alice likes coffee",
        "pack-b",
        1,
    );
    let new_id = ids[0];
    // Supersede the original "alice likes tea" fact.
    let old_id = store
        .active_facts()
        .find(|f| f.source.pack == "pack-a" && f.id != new_id)
        .map(|f| f.id);
    if let Some(old_id) = old_id {
        store.apply_supersession(new_id, old_id);
        let q = tok.encode_text("alice likes");
        let scored = retrieve(&index, &store, &q, 64);
        assert!(scored.iter().all(|(id, _)| *id != old_id));
    }
}

#[test]
fn snapshot_version_advances_on_write() {
    let (store, _, _) = build_store();
    let s1 = store.snapshot();
    assert!(s1.version > 0);
    let mut store2 = Store::new();
    let s0 = store2.snapshot();
    assert_eq!(s0.version, 0);
    let mut index = Index::new();
    let tok = NaiveTokenizer;
    ingest(
        &mut store2,
        &mut index,
        &LineAtomizer,
        &tok,
        "x y z",
        "p",
        0,
    );
    assert!(store2.snapshot().version > s0.version);
}

#[test]
fn titled_facts_serialize_with_budget_charged_title_by_default() {
    // Cycle 17 (SPEC §12.17): prose ingest registers the source
    // title on the fact; the default pack config prefixes it in
    // serialization and charges the prefix to the budget. Facts
    // without a title field (typed surfaces) are untouched, and
    // the opt-out reproduces the untitled pack.
    use babelea::atomize::SentenceAtomizer;
    use babelea::ingest::ingest_with_title;
    use babelea::retrieve::candidates_for_query;
    use babelea::serialize::serialize_with_titles;
    use babelea::tokenizer::O200kTokenizer;

    let tok = O200kTokenizer::new();
    let mut store = Store::new();
    let mut index = Index::new();
    ingest_with_title(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        &tok,
        "The series is primarily sponsored by Swiss watchmaker Blancpain.",
        "Blancpain GT Series",
        "batch-1",
        0,
    );
    ingest(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        &tok,
        "The capital of France is Paris.",
        "batch-2",
        0,
    );
    let titled = store
        .active_facts()
        .find(|f| f.source.title.is_some())
        .expect("titled fact");
    assert_eq!(titled.source.title.as_deref(), Some("Blancpain GT Series"));
    assert_eq!(titled.source.pack, "batch-1");
    assert!(store
        .active_facts()
        .any(|f| f.source.title.is_none() && f.source.pack == "batch-2"));

    let query = "Who sponsors the Blancpain GT Series?";
    let qt = tok.encode_text(query);
    let (scored, _) = candidates_for_query(&store, &index, &tok, query, &[], 64);
    let cfg = PackConfig {
        budget_tokens: 250,
        ..PackConfig::default()
    };
    assert!(cfg.serialize_fact_titles, "titled serialization is the default");
    let packed = pack(&store, &index, &tok, &qt, &scored, &cfg);
    let evidence = tok.decode(&serialize_with_titles(&store, &packed, tok.delimiter(), &tok));
    assert!(
        evidence.starts_with("Blancpain GT Series: The series is primarily sponsored"),
        "evidence: {evidence}"
    );
    // Exact budget accounting: serialized length = pack tokens
    // minus the one delimiter the cost model charges per fact
    // beyond the joins actually emitted.
    let tokens = serialize_with_titles(&store, &packed, tok.delimiter(), &tok);
    assert_eq!(tokens.len(), packed.total_tokens);
    assert!(packed.total_tokens <= 250);

    // Opt-out: same candidates, no prefix, strictly fewer tokens.
    let cfg_off = PackConfig {
        serialize_fact_titles: false,
        ..cfg
    };
    let packed_off = pack(&store, &index, &tok, &qt, &scored, &cfg_off);
    let evidence_off = tok.decode(&serialize(&store, &packed_off, tok.delimiter()));
    assert!(!evidence_off.contains("Blancpain GT Series:"), "{evidence_off}");
    assert!(packed_off.total_tokens < packed.total_tokens);
}

#[test]
fn redundant_title_prefix_is_skipped_and_word_index_removes_cleanly() {
    // Cycle 17: a title whose words the statement already names
    // serializes bare (no budget charge); the word-channel index
    // is the exact inverse under remove (patch replacement).
    use babelea::atomize::SentenceAtomizer;
    use babelea::ingest::ingest_with_title;
    use babelea::serialize::title_prefix;
    use babelea::tokenizer::O200kTokenizer;

    let tok = O200kTokenizer::new();
    let mut store = Store::new();
    let mut index = Index::new();
    let ids = ingest_with_title(
        &mut store,
        &mut index,
        &SentenceAtomizer,
        &tok,
        "Scott Derrickson directed the film in 2012.",
        "Scott Derrickson",
        "batch-1",
        0,
    );
    let fact = store.get(ids[0]).unwrap();
    assert_eq!(title_prefix(fact, &tok), None);
    assert!(!fact.word_hashes.is_empty());
    assert!(!index.word_df.is_empty());
    let removed = store.remove(ids[0]).unwrap();
    index.remove(&removed);
    assert!(index.word_df.is_empty());
    assert!(index.word_postings.is_empty());
    assert_eq!(index.doc_count, 0);
}
