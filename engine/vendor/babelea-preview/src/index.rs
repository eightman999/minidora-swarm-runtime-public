//! Token-space index: document frequencies and posting lists.
//!
//! Scoring statistics live in token space, not word space, because the
//! store is token space: word-level IDF misprices fragmented dates and
//! numbers and single-token rare names.
//!
//! The hierarchical navigation index (fan-out [`FAN_OUT`]) is specified
//! in SPEC.md §6; this skeleton implements the flat scoring index and
//! declares the hierarchy node type.

use crate::fact::{Fact, FactId, TokenId};
use std::collections::{HashMap, HashSet};

/// Fan-out of the hierarchical index.
pub const FAN_OUT: usize = 60;

/// Hierarchy depth. UNDECIDED: 3 vs 4 (SPEC.md §6).
pub const MAX_LEVELS: usize = 3;

/// One node of the hierarchical navigation index.
pub struct IndexNode {
    pub id: u64,
    pub children: Vec<u64>,
    /// Summary of the subtree below this node, in token space.
    pub summary_tokens: Vec<TokenId>,
}

#[derive(Default)]
pub struct Index {
    /// Number of facts indexed.
    pub doc_count: u64,
    /// Document frequency per token id.
    pub df: HashMap<TokenId, u32>,
    /// Posting lists: token id -> facts whose surface contains it.
    pub postings: HashMap<TokenId, Vec<FactId>>,
    /// Document frequency per word hash (cycle 17 word channel;
    /// see `fact::word_hashes`).
    pub word_df: HashMap<u64, u32>,
    /// Posting lists: word hash -> facts containing the word.
    pub word_postings: HashMap<u64, Vec<FactId>>,
    /// Posting lists: entity surface -> facts mentioning it
    /// (cycle 20). Bridge expansion reads these instead of
    /// rebuilding an entity map over the whole store per query —
    /// at 291k facts that rebuild, done twice per query, was the
    /// candidate-generation bottleneck. Superseded facts stay
    /// listed (as in the token postings); bridge scoring filters
    /// to active facts, so degrees match the rebuilt map exactly.
    pub entity_postings: HashMap<String, Vec<FactId>>,
    /// Set of currently indexed fact ids so `add` and `remove` are idempotent
    /// and `doc_count` / `df` / `word_df` never drift out of sync.
    pub indexed_ids: HashSet<FactId>,
}

impl Index {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add(&mut self, fact: &Fact) {
        if !self.indexed_ids.insert(fact.id) {
            return;
        }
        self.doc_count += 1;
        let mut seen = std::collections::HashSet::new();
        for &t in &fact.surface_tokens {
            if seen.insert(t) {
                *self.df.entry(t).or_insert(0) += 1;
                self.postings.entry(t).or_default().push(fact.id);
            }
        }
        let mut seen_words = std::collections::HashSet::new();
        for &h in &fact.word_hashes {
            if seen_words.insert(h) {
                *self.word_df.entry(h).or_insert(0) += 1;
                self.word_postings.entry(h).or_default().push(fact.id);
            }
        }
        let mut seen_surfaces = std::collections::HashSet::new();
        for e in &fact.entities {
            if seen_surfaces.insert(e.surface.as_str()) {
                self.entity_postings
                    .entry(e.surface.clone())
                    .or_default()
                    .push(fact.id);
            }
        }
    }

    /// Shannon surprisal of a token under the store's distribution:
    /// `-log2(df / N)`. Rare tokens carry more information.
    pub fn surprisal(&self, token: TokenId) -> f64 {
        if self.doc_count == 0 {
            return 0.0;
        }
        let df = *self.df.get(&token).unwrap_or(&0) as f64;
        if df <= 0.0 {
            // Unseen token: maximum surprisal under this store.
            return (self.doc_count as f64 + 1.0).log2();
        }
        (self.doc_count as f64 / df).log2().max(0.0)
    }

    /// Remove one fact's contributions (the exact inverse of
    /// [`Index::add`]): document frequencies are decremented and
    /// zeroed entries dropped, posting lists lose the id. Used by
    /// patch replacement (`ingest::remove_patch`).
    pub fn remove(&mut self, fact: &Fact) {
        if !self.indexed_ids.remove(&fact.id) {
            return;
        }
        self.doc_count = self.doc_count.saturating_sub(1);
        let mut seen = std::collections::HashSet::new();
        for &t in &fact.surface_tokens {
            if seen.insert(t) {
                if let Some(df) = self.df.get_mut(&t) {
                    *df = df.saturating_sub(1);
                    if *df == 0 {
                        self.df.remove(&t);
                    }
                }
                if let Some(list) = self.postings.get_mut(&t) {
                    list.retain(|&id| id != fact.id);
                    if list.is_empty() {
                        self.postings.remove(&t);
                    }
                }
            }
        }
        let mut seen_surfaces = std::collections::HashSet::new();
        for e in &fact.entities {
            if seen_surfaces.insert(e.surface.as_str()) {
                if let Some(list) = self.entity_postings.get_mut(&e.surface) {
                    list.retain(|&id| id != fact.id);
                    if list.is_empty() {
                        self.entity_postings.remove(&e.surface);
                    }
                }
            }
        }
        let mut seen_words = std::collections::HashSet::new();
        for &h in &fact.word_hashes {
            if seen_words.insert(h) {
                if let Some(df) = self.word_df.get_mut(&h) {
                    *df = df.saturating_sub(1);
                    if *df == 0 {
                        self.word_df.remove(&h);
                    }
                }
                if let Some(list) = self.word_postings.get_mut(&h) {
                    list.retain(|&id| id != fact.id);
                    if list.is_empty() {
                        self.word_postings.remove(&h);
                    }
                }
            }
        }
    }

    /// Shannon surprisal of a word hash under the store's
    /// distribution: `-log2(df / N)`, the word-channel analogue
    /// of [`Index::surprisal`].
    pub fn word_surprisal(&self, hash: u64) -> f64 {
        if self.doc_count == 0 {
            return 0.0;
        }
        let df = *self.word_df.get(&hash).unwrap_or(&0) as f64;
        if df <= 0.0 {
            return (self.doc_count as f64 + 1.0).log2();
        }
        (self.doc_count as f64 / df).log2().max(0.0)
    }

    /// Candidate facts sharing at least one surface token with the query.
    pub fn candidates(&self, query_tokens: &[TokenId]) -> Vec<FactId> {
        // Sort-dedup rather than a hash set (cycle 20): at large
        // store scale the posting lists of folded function-word
        // tokens cover most of the store, and hash-set insertion
        // per posting entry dominated candidate generation.
        // Callers sort by (score, id), so candidate order here is
        // not observable.
        let mut out = Vec::new();
        for &t in query_tokens {
            if let Some(list) = self.postings.get(&t) {
                out.extend_from_slice(list);
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fact::{fact_id_for, FactKind, SourceRef, TokenBlock};

    fn dummy_fact(id: FactId, tokens: Vec<TokenId>, words: Vec<u64>) -> Fact {
        Fact {
            id,
            surface_tokens: tokens.clone(),
            folded_tokens: Vec::new(),
            word_hashes: words,
            block: TokenBlock { tokens },
            entities: Vec::new(),
            kind: FactKind::Assertion,
            valid_from: None,
            valid_to: None,
            validity_explicit: false,
            recorded_at: 0,
            supersedes: None,
            superseded_by: None,
            subject: None,
            predicate: None,
            predicate_token_seqs: Vec::new(),
            predicate_ids: Vec::new(),
            source: SourceRef {
                pack: "p".into(),
                span: (0, 0),
                title: None,
            },
            relation: None,
            derived_from: Vec::new(),
            derivation_depth: 0,
        }
    }

    #[test]
    fn index_add_and_remove_are_idempotent_and_keep_surprisal_non_negative() {
        let mut idx = Index::new();
        let f1 = dummy_fact(fact_id_for(&TokenBlock { tokens: vec![1, 2] }), vec![1, 2], vec![10]);
        let f2 = dummy_fact(fact_id_for(&TokenBlock { tokens: vec![2, 3] }), vec![2, 3], vec![10]);
        let unregistered = dummy_fact(fact_id_for(&TokenBlock { tokens: vec![1, 2, 3] }), vec![1, 2, 3], vec![10]);

        // Duplicate add must not inflate doc_count, df, or postings.
        idx.add(&f1);
        idx.add(&f1);
        assert_eq!(idx.doc_count, 1);
        assert_eq!(idx.df.get(&1), Some(&1));
        assert_eq!(idx.postings.get(&1).map(Vec::len), Some(1));
        assert!(idx.surprisal(1) >= 0.0);

        idx.add(&f2);
        assert_eq!(idx.doc_count, 2);
        assert_eq!(idx.df.get(&2), Some(&2));

        // Removing an unregistered fact must be a no-op (no negative surprisal or df drift).
        idx.remove(&unregistered);
        assert_eq!(idx.doc_count, 2);
        assert_eq!(idx.df.get(&2), Some(&2));
        assert!(idx.surprisal(2) >= 0.0);
        assert!(idx.word_surprisal(10) >= 0.0);

        // Removing the same fact twice must only decrement once.
        idx.remove(&f1);
        idx.remove(&f1);
        assert_eq!(idx.doc_count, 1);
        assert_eq!(idx.df.get(&1), None);
        assert_eq!(idx.df.get(&2), Some(&1));
        assert!(idx.surprisal(2) >= 0.0);
    }
}
