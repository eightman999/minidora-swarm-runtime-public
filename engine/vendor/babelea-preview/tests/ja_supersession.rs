use babelea::bpack::{compile_to_bytes, Bpack, BuildOptions};
use babelea::index::Index;
use babelea::ingest::{ingest_raw_facts, RawFact};
use babelea::overlay::OverlayEngine;
use babelea::store::Store;
use babelea::tokenizer::O200kTokenizer;

const TOKYO: &str = "本番環境は東京リージョンである。";

fn fixture(tok: &O200kTokenizer, base: bool) -> (OverlayEngine, u64) {
    let (mut store, mut index) = (Store::new(), Index::new());
    let old = base.then(|| {
        let raw = RawFact {
            statement: TOKYO.into(),
            source_span: (0, TOKYO.len()),
            title: None,
            aliases: vec![],
        };
        ingest_raw_facts(&mut store, &mut index, tok, &[raw], "ops", 15000)[0]
    });
    let bytes = compile_to_bytes(&store, &index, tok, &BuildOptions::default());
    let mut engine = OverlayEngine::from_bpack(Bpack::from_bytes(bytes).unwrap());
    let id = old.unwrap_or_else(|| {
        engine
            .upsert_fact(tok, TOKYO, "ops", None, vec![], None)
            .unwrap()[0]
    });
    assert!(engine.is_fact_alive(id));
    (engine, id)
}

#[test]
fn a_denial_or_tentative_report_does_not_erase_another_region() {
    let tok = O200kTokenizer::new();
    for base in [false, true] {
        for ending in [
            "ではない。",
            "ではないです。",
            "ではなさそうだ。",
            "ではなさそうです……",
            "じゃないです！",
            "ではありません。  \n",
            "ではなかった",
            "じゃない！",
            "じゃありません",
            "かもしれない。",
            "かもしれません。",
            "らしい。",
            "らしいです。",
            "との噂だ。",
            "との噂です。",
            "だそうです。",
            "だそうだ！　",
        ] {
            let (mut engine, old) = fixture(&tok, base);
            let text = format!("本番環境は大阪リージョン{ending}");
            let (new, superseded) = engine
                .upsert_fact_auto_supersede(&tok, &text, "ops", None, vec![])
                .unwrap();
            assert!(superseded.is_empty(), "{text}");
            assert!(engine.is_fact_alive(old), "{text}");
            if !base {
                assert!(
                    engine.delta_store().active_facts().any(|f| f.id == old),
                    "{text}"
                );
            }
            assert_eq!(new.len(), 1);
            assert_ne!(new[0], old);
            assert!(engine.delta_store().active_facts().any(|f| f.id == new[0]));
        }
    }
}

#[test]
fn affirmative_updates_still_replace_the_old_region() {
    let tok = O200kTokenizer::new();
    for base in [false, true] {
        for text in [
            "本番環境は大阪リージョンである。",
            "本番環境は大阪リージョンに変更した。",
            "本番環境は大阪リージョンに移転し、応答も素晴らしい。",
            "本番環境は大阪リージョンに移転済みで、動作もすばらしい。",
            "本番環境は大阪リージョンに移転し、応答も素晴らしいです！",
            "本番環境は東京リージョンではない。現在は大阪リージョンである。",
        ] {
            let (mut engine, old) = fixture(&tok, base);
            let (new, superseded) = engine
                .upsert_fact_auto_supersede(&tok, text, "ops", None, vec![])
                .unwrap();
            assert_eq!(superseded, vec![old], "{text}");
            assert!(!engine.is_fact_alive(old));
            assert!(engine.is_fact_alive(new[0]));
        }
    }
}

#[test]
fn an_explicit_replacement_takes_precedence() {
    let tok = O200kTokenizer::new();
    let (mut engine, old) = fixture(&tok, true);
    let new = engine
        .upsert_fact(
            &tok,
            "本番環境は東京リージョンではない。",
            "ops",
            None,
            vec![],
            Some(old),
        )
        .unwrap();
    assert!(!engine.is_fact_alive(old));
    assert!(engine.is_fact_alive(new[0]));
}
