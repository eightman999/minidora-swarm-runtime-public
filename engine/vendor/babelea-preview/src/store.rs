//! The fact store, with snapshot pinning.
//!
//! One generation reads exactly one snapshot. Updates bump the version;
//! a snapshot taken before an update keeps referring to the old state
//! for the duration of that generation (structural guarantee: snapshots
//! are taken by value of the version counter, and the query pipeline
//! checks the version again before answering).

use crate::fact::{Fact, FactId, FactKind, RelationKind};
use std::collections::{HashMap, HashSet};

/// Key of the supersession candidate index: the (subject,
/// predicate signature, kind) triple that automatic supersession
/// matches on (see `ingest`). The index holds exactly the active
/// facts that carry a subject, bucketed by this key, so the
/// supersession check at ingest touches only the incoming fact's
/// own bucket instead of scanning every active fact in the store.
/// Membership is maintained on every mutation path (`insert`,
/// `remove`, `apply_supersession`, `clear_dangling_links`); it is
/// a pure acceleration structure and changes no semantics.
type SupersessionKey = (String, Option<String>, FactKind);

fn supersession_key(fact: &Fact) -> Option<SupersessionKey> {
    fact.subject
        .clone()
        .map(|s| (s, fact.predicate.clone(), fact.kind))
}

#[derive(Default)]
pub struct Store {
    facts: HashMap<FactId, Fact>,
    supersession_index: HashMap<SupersessionKey, HashSet<FactId>>,
    /// Relation indexes for write-time derivation (SPEC §9.3):
    /// active relation-typed facts by object surface (every kind)
    /// and located-in facts by subject surface. Derivation pairs
    /// a place-valued fact with the located-in facts of its
    /// object; these buckets are exactly the candidate sets, so
    /// ingest never scans the store to derive. Maintained on the
    /// same mutation paths as the supersession index.
    relation_by_object: HashMap<String, HashSet<FactId>>,
    located_by_subject: HashMap<String, HashSet<FactId>>,
    /// Active relation-typed facts by subject surface (every
    /// kind): the second-hop candidate set for non-place
    /// composition (SPEC §9.6) — capital facts of a citizen's
    /// country, born-in facts of a creator.
    relation_by_subject: HashMap<String, HashSet<FactId>>,
    /// Active direct-fact content counts keyed by `fact_id_for(&fact.block)` so
    /// derivation can check in O(1) whether an identical direct statement exists
    /// even when direct fact ids are scoped by source pack / title.
    direct_content_counts: HashMap<FactId, usize>,
    version: u64,
}

/// A pinned view of the store at one version.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Snapshot {
    pub version: u64,
}

impl Store {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn version(&self) -> u64 {
        self.version
    }

    pub fn len(&self) -> usize {
        self.facts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.facts.is_empty()
    }

    pub fn get(&self, id: FactId) -> Option<&Fact> {
        self.facts.get(&id)
    }

    /// Add `fact` to the supersession candidate index if it is
    /// active and carries a subject, and to the relation indexes
    /// if it is active and relation-typed.
    fn index_add(&mut self, fact: &Fact) {
        if fact.superseded_by.is_none() {
            if let Some(key) = supersession_key(fact) {
                self.supersession_index
                    .entry(key)
                    .or_default()
                    .insert(fact.id);
            }
            if let Some(rel) = &fact.relation {
                self.relation_by_object
                    .entry(rel.object.clone())
                    .or_default()
                    .insert(fact.id);
                self.relation_by_subject
                    .entry(rel.subject.clone())
                    .or_default()
                    .insert(fact.id);
                if rel.kind == RelationKind::LocatedIn {
                    self.located_by_subject
                        .entry(rel.subject.clone())
                        .or_default()
                        .insert(fact.id);
                }
            }
            if fact.derived_from.is_empty() {
                *self
                    .direct_content_counts
                    .entry(crate::fact::fact_id_for(&fact.block))
                    .or_insert(0) += 1;
            }
        }
    }

    /// Remove `fact` (the stored version) from the relation
    /// indexes, if it is currently a member.
    fn relation_index_remove(&mut self, fact: &Fact) {
        if fact.superseded_by.is_none() {
            if let Some(rel) = &fact.relation {
                if let Some(set) = self.relation_by_object.get_mut(&rel.object) {
                    set.remove(&fact.id);
                    if set.is_empty() {
                        self.relation_by_object.remove(&rel.object);
                    }
                }
                if let Some(set) = self.relation_by_subject.get_mut(&rel.subject) {
                    set.remove(&fact.id);
                    if set.is_empty() {
                        self.relation_by_subject.remove(&rel.subject);
                    }
                }
                if rel.kind == RelationKind::LocatedIn {
                    if let Some(set) = self.located_by_subject.get_mut(&rel.subject) {
                        set.remove(&fact.id);
                        if set.is_empty() {
                            self.located_by_subject.remove(&rel.subject);
                        }
                    }
                }
            }
        }
    }

    /// Remove `id`, filed under `key`, from the candidate index.
    fn index_remove(&mut self, key: &SupersessionKey, id: FactId) {
        if let Some(set) = self.supersession_index.get_mut(key) {
            set.remove(&id);
            if set.is_empty() {
                self.supersession_index.remove(key);
            }
        }
    }

    /// Remove the stored version of `fact`'s id from the candidate
    /// and relation indexes, if it is currently a member.
    fn index_remove_stored(&mut self, fact: &Fact) {
        if fact.superseded_by.is_none() {
            if let Some(key) = supersession_key(fact) {
                self.index_remove(&key, fact.id);
            }
            if fact.derived_from.is_empty() {
                let content_id = crate::fact::fact_id_for(&fact.block);
                if let Some(count) = self.direct_content_counts.get_mut(&content_id) {
                    *count = count.saturating_sub(1);
                    if *count == 0 {
                        self.direct_content_counts.remove(&content_id);
                    }
                }
            }
        }
        self.relation_index_remove(fact);
    }

    /// Returns whether an active direct (non-derived) fact with the exact same
    /// token block is currently stored.
    pub fn has_active_direct_block(&self, block: &crate::fact::TokenBlock) -> bool {
        self.direct_content_counts
            .get(&crate::fact::fact_id_for(block))
            .copied()
            .unwrap_or(0)
            > 0
    }

    pub fn insert(&mut self, fact: Fact) {
        // Replacing a stored fact: its index membership goes with
        // the old version.
        if let Some(old) = self.facts.get(&fact.id).cloned() {
            self.index_remove_stored(&old);
        }
        self.index_add(&fact);
        self.facts.insert(fact.id, fact);
        self.version += 1;
    }

    /// Mutable access to a stored fact, for provenance pruning
    /// (see `derive::retract_derived`). Callers must not change
    /// fields the indexes key on (subject, predicate, kind,
    /// relation, superseded_by) through this handle.
    pub fn fact_mut(&mut self, id: FactId) -> Option<&mut Fact> {
        self.facts.get_mut(&id)
    }

    /// Ids of active relation-typed facts whose object surface is
    /// `object`, sorted for determinism — the place-valued facts
    /// a located-in fact about `object` can lift (SPEC §9.3).
    pub fn relation_facts_by_object(&self, object: &str) -> Vec<FactId> {
        let mut ids: Vec<FactId> = self
            .relation_by_object
            .get(object)
            .map(|set| set.iter().copied().collect())
            .unwrap_or_default();
        ids.sort_unstable();
        ids
    }

    /// Ids of active located-in facts whose subject surface is
    /// `subject`, sorted for determinism — the ancestor edges a
    /// place-valued fact pointing at `subject` can compose with.
    pub fn located_facts_by_subject(&self, subject: &str) -> Vec<FactId> {
        let mut ids: Vec<FactId> = self
            .located_by_subject
            .get(subject)
            .map(|set| set.iter().copied().collect())
            .unwrap_or_default();
        ids.sort_unstable();
        ids
    }

    /// Ids of active relation-typed facts whose subject surface
    /// is `subject`, sorted for determinism — the second-hop
    /// facts a composition first hop pointing at `subject` can
    /// compose with (SPEC §9.6).
    pub fn relation_facts_by_subject(&self, subject: &str) -> Vec<FactId> {
        let mut ids: Vec<FactId> = self
            .relation_by_subject
            .get(subject)
            .map(|set| set.iter().copied().collect())
            .unwrap_or_default();
        ids.sort_unstable();
        ids
    }

    /// Remove one fact by id. Returns the removed fact, if present.
    pub fn remove(&mut self, id: FactId) -> Option<Fact> {
        let removed = self.facts.remove(&id);
        if let Some(fact) = &removed {
            self.index_remove_stored(fact);
            self.version += 1;
        }
        removed
    }

    /// Ids of the active facts that share the supersession key
    /// (subject, predicate signature, kind) — the only facts an
    /// incoming dated fact can possibly supersede. Order is
    /// unspecified; callers that need determinism sort.
    pub fn supersession_candidates(
        &self,
        subject: &str,
        predicate: Option<&str>,
        kind: FactKind,
    ) -> Vec<FactId> {
        let key: SupersessionKey = (
            subject.to_string(),
            predicate.map(|s| s.to_string()),
            kind,
        );
        match self.supersession_index.get(&key) {
            Some(set) => set.iter().copied().collect(),
            None => Vec::new(),
        }
    }

    /// Ids of all facts whose source pack (batch id) is `pack`,
    /// sorted for determinism.
    pub fn pack_fact_ids(&self, pack: &str) -> Vec<FactId> {
        let mut ids: Vec<FactId> = self
            .facts
            .values()
            .filter(|f| f.source.pack == pack)
            .map(|f| f.id)
            .collect();
        ids.sort_unstable();
        ids
    }

    /// Clear supersession links that point at removed facts, given
    /// as a map from removed fact id to its `valid_from`. A fact
    /// whose superseder was removed becomes active again. The
    /// validity end is cleared only when the supersession itself
    /// set it: `apply_supersession` writes exactly the superseder's
    /// `valid_from`, and only into an empty `valid_to`, so an end
    /// equal to the removed superseder's start is the supersession's
    /// own. An explicit interval end stated by the source (see
    /// `Fact::validity_explicit`) differs from it — except in the
    /// degenerate case where the two coincide — and survives.
    pub fn clear_dangling_links(
        &mut self,
        removed: &std::collections::HashMap<FactId, Option<crate::fact::Day>>,
    ) -> Vec<FactId> {
        let mut changed = false;
        let mut reactivated: Vec<FactId> = Vec::new();
        for f in self.facts.values_mut() {
            if f.supersedes
                .map(|id| removed.contains_key(&id))
                .unwrap_or(false)
            {
                f.supersedes = None;
                changed = true;
            }
            if let Some(sup) = f.superseded_by {
                if let Some(sup_from) = removed.get(&sup) {
                    f.superseded_by = None;
                    if f.valid_to.is_some() && f.valid_to == *sup_from {
                        f.valid_to = None;
                    }
                    reactivated.push(f.id);
                    changed = true;
                }
            }
        }
        reactivated.sort_unstable();
        // Facts whose superseder was removed are active again and
        // rejoin the candidate and relation indexes.
        for &id in &reactivated {
            if let Some(fact) = self.facts.get(&id).cloned() {
                self.index_add(&fact);
            }
        }
        if changed {
            self.version += 1;
        }
        reactivated
    }

    pub fn snapshot(&self) -> Snapshot {
        Snapshot {
            version: self.version,
        }
    }

    /// Mark `old_id` as superseded by `new_id`: set the validity end of
    /// the old fact and link both directions. Nothing is deleted.
    pub fn apply_supersession(&mut self, new_id: FactId, old_id: FactId) {
        let new_valid_from = self.facts.get(&new_id).and_then(|f| f.valid_from);
        // The superseded fact leaves the candidate and relation
        // indexes: it is no longer active, so no later fact can
        // supersede it again, and derivation no longer pairs
        // through it.
        if let Some(old) = self.facts.get(&old_id).cloned() {
            self.index_remove_stored(&old);
        }
        if let Some(old) = self.facts.get_mut(&old_id) {
            old.superseded_by = Some(new_id);
            if old.valid_to.is_none() {
                old.valid_to = new_valid_from;
            }
        }
        if let Some(new_fact) = self.facts.get_mut(&new_id) {
            new_fact.supersedes = Some(old_id);
        }
        self.version += 1;
    }

    /// All facts that are currently valid (not superseded).
    pub fn active_facts(&self) -> impl Iterator<Item = &Fact> {
        self.facts.values().filter(|f| f.superseded_by.is_none())
    }

    /// All facts in the store, including superseded ones.
    pub fn all_facts(&self) -> impl Iterator<Item = &Fact> {
        self.facts.values()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fact::{fact_id_for_source, SourceRef, TokenBlock, TokenId};

    fn mk_fact(pack: &str, tok: TokenId, valid_from: Option<crate::fact::Day>) -> Fact {
        let block = TokenBlock { tokens: vec![tok] };
        let id = fact_id_for_source(&block, pack, None);
        Fact {
            id,
            surface_tokens: vec![tok],
            folded_tokens: Vec::new(),
            word_hashes: Vec::new(),
            block,
            entities: Vec::new(),
            kind: FactKind::Assertion,
            valid_from,
            valid_to: None,
            validity_explicit: false,
            recorded_at: 0,
            supersedes: None,
            superseded_by: None,
            subject: Some("acme".into()),
            predicate: Some("ceo".into()),
            predicate_token_seqs: Vec::new(),
            predicate_ids: Vec::new(),
            source: SourceRef {
                pack: pack.into(),
                span: (0, 0),
                title: None,
            },
            relation: None,
            derived_from: Vec::new(),
            derivation_depth: 0,
        }
    }

    #[test]
    fn clear_dangling_links_bumps_version_and_returns_reactivated_ids() {
        let mut store = Store::new();
        let f1 = mk_fact("p1", 1, Some(100));
        let f2 = mk_fact("p2", 2, Some(200));
        let f1_id = f1.id;
        let f2_id = f2.id;
        store.insert(f1);
        store.insert(f2);
        store.apply_supersession(f2_id, f1_id);
        let removed_f2 = store.remove(f2_id).unwrap();
        let v_before = store.version();
        let mut removed = HashMap::new();
        removed.insert(f2_id, removed_f2.valid_from);
        let reactivated = store.clear_dangling_links(&removed);
        assert_eq!(reactivated, vec![f1_id]);
        assert!(store.version() > v_before);
        assert!(store.get(f1_id).unwrap().superseded_by.is_none());
    }
}
