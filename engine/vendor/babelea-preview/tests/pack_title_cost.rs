use babelea::index::Index;
use babelea::ingest::{ingest_raw_facts, RawFact};
use babelea::pack::{pack, PackConfig};
use babelea::serialize::serialize_with_titles;
use babelea::store::Store;
use babelea::tokenizer::{NaiveTokenizer, O200kTokenizer, Tokenizer};

fn raw(text: &str, title: Option<&str>) -> RawFact {
    RawFact {
        statement: text.to_owned(),
        source_span: (0, text.len()),
        aliases: vec![],
        title: title.map(str::to_owned),
    }
}

fn config(budget_tokens: usize) -> PackConfig {
    PackConfig {
        budget_tokens,
        min_top_score: 0.0,
        min_relative_score: 0.0,
        min_marginal_gain_ratio: 0.0,
        saturation: 1.0,
        entity_saturation: 1.0,
        ..PackConfig::default()
    }
}

#[test]
fn a_repeated_candidate_is_billed_once() {
    let tok = NaiveTokenizer;
    let (mut store, mut index) = (Store::new(), Index::new());
    let id = ingest_raw_facts(
        &mut store,
        &mut index,
        &tok,
        &[raw("Green cube", Some("Inventory"))],
        "stock",
        1,
    )[0];
    let cfg = config(32);
    let once = pack(&store, &index, &tok, &[], &[(id, 10.)], &cfg);
    let twice = pack(&store, &index, &tok, &[], &[(id, 10.), (id, 9.)], &cfg);
    assert_eq!(once.facts, vec![id]);
    assert_eq!(twice, once);
}

#[test]
fn shared_titles_are_charged_only_when_serialized() {
    let tok = O200kTokenizer::new();
    let (mut store, mut index) = (Store::new(), Index::new());
    let rows = [
        "Atlas uses Rust.",
        "Workers run nightly.",
        "Results expire weekly.",
    ]
    .map(|s| raw(s, Some("Atlas")));
    let ids = ingest_raw_facts(&mut store, &mut index, &tok, &rows, "ops", 1);
    let scored = [(ids[0], 10.), (ids[1], 9.), (ids[2], 8.)];
    for budget in 0..=48 {
        let result = pack(&store, &index, &tok, &[], &scored, &config(budget));
        let tokens = serialize_with_titles(&store, &result, tok.delimiter(), &tok);
        assert_eq!(result.total_tokens, tokens.len());
        assert!(result.total_tokens <= budget);
        if budget == 48 {
            assert_eq!(result.facts.len(), 3);
        }
    }
}

#[test]
fn negative_length_exponent_can_favor_a_long_title() {
    let tok = NaiveTokenizer;
    let (mut store, mut index) = (Store::new(), Index::new());
    let rows = [
        raw("First", None),
        raw("Second", None),
        raw("Third", Some("Four word long heading")),
    ];
    let ids = ingest_raw_facts(&mut store, &mut index, &tok, &rows, "ops", 1);
    let scored = [(ids[0], 10.), (ids[1], 9.), (ids[2], 8.)];
    let cfg = PackConfig {
        gain_length_exponent: -1.0,
        ..config(8)
    };
    let result = pack(&store, &index, &tok, &[], &scored, &cfg);
    assert_eq!(result.facts, vec![ids[0], ids[2]]);
    assert_eq!(result.total_tokens, 7);
}
