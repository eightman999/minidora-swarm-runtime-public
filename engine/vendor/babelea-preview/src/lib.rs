//! Babelea — a knowledge layer one level above RAG.
//!
//! Pipeline stages, core types, and contracts from SPEC.md (v0.2).
//! Write time: sentence atomization, normalization, date resolution,
//! rule-based entity typing, and automatic supersession. Query time:
//! deterministic surprisal retrieval, bridge expansion, submodular
//! packing, and canonical serialization, all in token space. The
//! reader is a replaceable component behind the [`reader::Reader`]
//! trait.

pub mod atomize;
pub mod bpack;
pub mod code;
pub mod derive;
pub mod entities;
pub mod fact;
pub mod federated;
pub mod index;
pub mod ingest;
pub mod memory;
pub mod neveremem;
pub mod normalize;
pub mod overlay;
pub mod pack;
pub mod reader;
pub mod reasoning;
pub mod repack;
pub mod resolve;
pub mod retrieve;
pub mod serialize;
pub mod serve;
pub mod store;
pub mod text_norm;
pub mod tokenizer;
pub mod tune;

use fact::TokenId;
use index::Index;
use pack::{pack as run_pack, Pack, PackConfig};
use reader::Reader;
use retrieve::candidates_for_query;
use serialize::{serialize, serialize_with_titles};
use store::Store;
use tokenizer::Tokenizer;

/// End-to-end query: retrieve -> bridge-expand -> pack -> serialize ->
/// reader. The store snapshot is pinned at entry; if the store changes
/// mid-query the answer is still computed against the pinned version's
/// data, because facts are read through values already selected.
pub fn answer_query<R: Reader, T: Tokenizer>(
    store: &Store,
    index: &Index,
    tokenizer: &T,
    reader: &R,
    query_text: &str,
    cfg: &PackConfig,
) -> String {
    let _snapshot = store.snapshot();
    let query_tokens: Vec<TokenId> = tokenizer.encode_text(query_text);

    // Anchor-weighted seeds plus specificity-scored bridge facts
    // (SPEC §12.5), the shared candidate pipeline.
    let (scored, _seeds) = candidates_for_query(store, index, tokenizer, query_text, &[], 64);

    let packed: Pack = run_pack(store, index, tokenizer, &query_tokens, &scored, cfg);
    let tokens = if cfg.serialize_fact_titles {
        serialize_with_titles(store, &packed, tokenizer.delimiter(), tokenizer)
    } else {
        serialize(store, &packed, tokenizer.delimiter())
    };
    reader.answer(&query_tokens, &tokens)
}
