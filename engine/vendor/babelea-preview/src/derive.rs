//! Write-time derivation (SPEC §9.3): located-in (part-of)
//! propagation (cycle 5, §9.5) and non-place composition
//! (cycle 6, §9.6), materialized at ingest.
//!
//! Located-in propagation: a place-valued fact `A <kind> Y`
//! (born-in, died-in, headquartered-in, or located-in itself)
//! composed with a located-in edge `Y located-in Z`
//! materializes `A <kind> Z` as a first-class atomic fact —
//! "Barack Obama was born in Honolulu" + "Honolulu is located
//! in United States" ⇒ "Barack Obama was born in United
//! States". The reader quotes the conclusion; it never
//! traverses the chain. Derived facts compose further
//! (born-in-city ⇒ born-in-region ⇒ born-in-country) up to
//! [`MAX_DERIVATION_DEPTH`].
//!
//! Non-place composition: a closed set of three typed two-hop
//! patterns (citizen-of ∘ capital, country-of-origin ∘
//! capital, created-by ∘ born-in), each with a fixed conclusion
//! template, direct premises only, terminal conclusions — see
//! `compose_pair` for the patterns and the closure bound.
//!
//! Conditions, all deterministic:
//!
//! - Both premises are active and relation-typed (closed frame
//!   set, see `ingest::parse_relation`); surfaces match exactly
//!   (`A`'s object is the located-in edge's subject).
//! - Both premises' validity intervals cover the ingest day:
//!   derivation materializes *current* conclusions only. A
//!   historical located-in edge ("Paris is located in Kingdom of
//!   France (until 1792)") derives nothing — the historical chain
//!   stays for bridge expansion, and no "born in Byzantine
//!   Empire" fact is minted from a birthplace's medieval ruler.
//! - The conclusion is not already stated: a direct fact with
//!   the same statement blocks derivation, and a second
//!   derivation path to the same conclusion merges into its
//!   provenance instead of duplicating the fact.
//!
//! Provenance and retraction (§9.3): a derived fact records its
//! premise sets ([`Fact::derived_from`]). When a premise is
//! superseded or removed with its patch, paths through it are
//! pruned; when no path stands, the derived fact is retracted
//! (removed from store and index) in the same operation, cascading
//! to facts derived from it. Re-derivation is the ordinary ingest
//! path: the superseding fact derives its own conclusions when it
//! lands.
//!
//! Supersession interaction: place-valued relation facts are
//! multi-valued containment assertions — "London is located in
//! Greater London" and "London is located in United Kingdom" are
//! both true at once, at different granularity. Auto-supersession
//! therefore never fires between two place-valued facts of the
//! same kind with different objects (see `ingest`); without this,
//! the newer region edge superseded the country edge and the
//! chain's second premise was dead before derivation could use
//! it (measured, SPEC §9.5). The composition kinds keep ordinary
//! supersession: a capital succession supersedes the old
//! capital, retracting its conclusions (§9.6).

use crate::entities::extract_entities_with_spans;
use crate::fact::{
    fact_id_for, Day, Fact, FactId, FactKind, RelationEdge, RelationKind, SourceRef,
};
use crate::index::Index;
use crate::store::Store;
use crate::tokenizer::Tokenizer;
use std::collections::{HashMap, HashSet};

/// Closure bound (§9.3): derived facts compose up to this depth.
/// Depth 1 is one located-in hop (born-in-city ⇒ born-in-region
/// or born-in-country, whichever edges exist); depth 2 reaches
/// the country through a region; depth 3 one level past that.
/// Measured on batch 3, depth 2 already saturates the closure
/// (SPEC §9.5), so the cap costs nothing there and bounds
/// pathological hierarchies.
pub const MAX_DERIVATION_DEPTH: u8 = 3;

/// Whether write-time derivation is enabled. Default on;
/// `BABELEA_DERIVE=0` disables it (and the relation supersession
/// exemption) to reproduce pre-cycle-5 packs exactly with the
/// same binary — the measurement toggle pattern of §12.5.
pub fn derivation_enabled() -> bool {
    use std::sync::OnceLock;
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| !std::env::var("BABELEA_DERIVE").is_ok_and(|v| v == "0"))
}

/// Whether the cycle-18 emergence algebra (§12.18) is enabled:
/// transitive closure, subclass inheritance, constraint
/// propagation, and syllogism composition over the algebra
/// relation kinds. Default on; `BABELEA_EMERGE=0` disables both
/// the algebra and its ingest typing, reproducing cycle-17
/// stores exactly with the same binary.
pub fn emergence_enabled() -> bool {
    use std::sync::OnceLock;
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| !std::env::var("BABELEA_EMERGE").is_ok_and(|v| v == "0"))
}

/// Whether a validity interval covers `day` (missing bounds are
/// unbounded).
fn covers(valid_from: Option<Day>, valid_to: Option<Day>, day: Day) -> bool {
    valid_from.map(|f| f <= day).unwrap_or(true) && valid_to.map(|t| day <= t).unwrap_or(true)
}

/// The alias token sequences registered for the entity of `fact`
/// whose surface is `surface` (exact, else longest word-boundary
/// prefix — the same fallback alias registration uses, since
/// entity extraction splits names at function words).
fn alias_seqs_for(fact: &Fact, surface: &str) -> Vec<Vec<crate::fact::TokenId>> {
    let entity = fact
        .entities
        .iter()
        .find(|e| e.surface == surface)
        .or_else(|| {
            fact.entities
                .iter()
                .filter(|e| {
                    surface.len() > e.surface.len()
                        && surface.starts_with(e.surface.as_str())
                        && surface[e.surface.len()..].starts_with([' ', '\''])
                })
                .max_by_key(|e| e.surface.len())
        });
    entity
        .map(|e| e.alias_token_seqs.clone())
        .unwrap_or_default()
}

/// Try to materialize the conclusion of one premise pair:
/// `place` asserts `S <kind> Y`, `located` asserts
/// `Y located-in Z`. Returns the derived fact's id when a new
/// fact was created (existing conclusions merge provenance and
/// return `None` — they need no further closure step, their own
/// derivation already ran when they were created; a merged path
/// can only re-derive conclusions that already exist or will be
/// reached through the new premise's own pairing).
fn derive_pair<T: Tokenizer>(
    store: &mut Store,
    index: &mut Index,
    tokenizer: &T,
    place_id: FactId,
    located_id: FactId,
    recorded_at: Day,
) -> Option<FactId> {
    let place = store.get(place_id)?.clone();
    let located = store.get(located_id)?.clone();
    if place.superseded_by.is_some() || located.superseded_by.is_some() {
        return None;
    }
    let rel = place.relation.as_ref()?;
    let loc = located.relation.as_ref()?;
    // Place-valued kinds only: a citizen-of fact pointing at a
    // country with a located-in edge must not mint "citizen of
    // Europe" — that composition is not in the closed set (§9.6).
    if !rel.kind.is_place_valued()
        || loc.kind != RelationKind::LocatedIn
        || rel.object != loc.subject
    {
        return None;
    }
    let (subject, kind, ancestor) = (rel.subject.clone(), rel.kind, loc.object.clone());
    if ancestor == subject || ancestor == rel.object {
        return None;
    }
    // A self-located place premise ("Birmingham is located in
    // Birmingham") asserts no containment progress: composing it
    // with "Birmingham is located in United Kingdom" restates the
    // located premise itself, and merging that path into the
    // conclusion's provenance would make a derived fact its own
    // premise — self-supporting, unretractable (measured on
    // patch replacement, SPEC §9.5).
    if rel.subject == rel.object {
        return None;
    }
    // Same-name administrative wrappers derive nothing for
    // born/died/headquartered: "born in Paris" + "Paris located
    // in Grand Paris" ⇒ "born in Grand Paris" answers no question
    // the premise does not answer more specifically, and the
    // near-duplicate entity mention crowds packs (measured:
    // 201 such facts on batch 3, and the Paris band pushed the
    // "Paris is located in France" gold out of its pack; SPEC
    // §9.5). Located-in conclusions keep wrappers — "Hagia
    // Sophia is located in Istanbul Province" is exactly the
    // province answer.
    if kind != RelationKind::LocatedIn && ancestor.contains(rel.object.as_str()) {
        return None;
    }
    // Current conclusions only (see module docs).
    if !covers(place.valid_from, place.valid_to, recorded_at)
        || !covers(located.valid_from, located.valid_to, recorded_at)
    {
        return None;
    }
    let depth = place.derivation_depth.max(located.derivation_depth) + 1;
    if depth > MAX_DERIVATION_DEPTH {
        return None;
    }
    let statement = format!("{subject}{}{ancestor}.", kind.frame());
    // Predicate-side registrations follow the place fact (the
    // conclusion asserts the same relation), except a located-in
    // conclusion takes the located premise's property ids: city
    // in region (P131) + region in country (P17) concludes a
    // country edge (P17), country in continent (P131) concludes
    // P131.
    let (predicate_token_seqs, predicate_ids) = if kind == RelationKind::LocatedIn {
        (
            located.predicate_token_seqs.clone(),
            if located.predicate_ids.is_empty() {
                place.predicate_ids.clone()
            } else {
                located.predicate_ids.clone()
            },
        )
    } else {
        (
            place.predicate_token_seqs.clone(),
            place.predicate_ids.clone(),
        )
    };
    materialize(
        store,
        index,
        tokenizer,
        &statement,
        [place_id, located_id],
        &place,
        &located,
        &[(&subject, &place), (&ancestor, &located)],
        predicate_token_seqs,
        predicate_ids,
        kind.frame().trim().to_string(),
        &subject,
        Some(RelationEdge {
            kind,
            subject: subject.clone(),
            object: ancestor.clone(),
            label: None,
        }),
        depth,
        recorded_at,
    )
}

/// Materialize one derived conclusion statement from a premise
/// pair, shared by located-in propagation (§9.5) and non-place
/// composition (§9.6). A conclusion already stated directly
/// blocks derivation; a conclusion already derived gains this
/// pair as alternative provenance instead of duplicating, and
/// its patch filing follows the first premise (patch
/// replacement re-ingests the premises under the new pack — same
/// statement, same fact id, new source pack — or removing the
/// old patch would delete conclusions the new patch's premises
/// still support; measured, SPEC §9.5). Entities are extracted
/// from the conclusion statement with the premises' alias
/// registrations carried over per `alias_sources` (surface,
/// premise fact), so a Japanese query reaches the derived fact
/// exactly as it reaches its premises. Validity is the premises'
/// interval intersection. Returns the new fact's id, or `None`
/// when the conclusion already existed.
fn has_provenance_ancestor(store: &Store, start: FactId, target: FactId) -> bool {
    if start == target {
        return true;
    }
    let mut stack = vec![start];
    let mut visited = HashSet::new();
    while let Some(cur) = stack.pop() {
        if !visited.insert(cur) {
            continue;
        }
        if let Some(f) = store.get(cur) {
            for path in &f.derived_from {
                for &p in path {
                    if p == target {
                        return true;
                    }
                    stack.push(p);
                }
            }
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn materialize<T: Tokenizer>(
    store: &mut Store,
    index: &mut Index,
    tokenizer: &T,
    statement: &str,
    premises: [FactId; 2],
    first: &Fact,
    second: &Fact,
    alias_sources: &[(&str, &Fact)],
    predicate_token_seqs: Vec<Vec<crate::fact::TokenId>>,
    predicate_ids: Vec<String>,
    predicate_label: String,
    subject_fallback: &str,
    relation: Option<RelationEdge>,
    depth: u8,
    recorded_at: Day,
) -> Option<FactId> {
    let block = tokenizer.encode_fact(statement);
    if store.has_active_direct_block(&block) {
        return None;
    }
    let id = fact_id_for(&block);
    if let Some(existing) = store.get(id) {
        if !existing.derived_from.is_empty() && existing.superseded_by.is_none() {
            // Never attach a cyclic provenance path (where `id` already supports one of `premises`).
            if premises.iter().any(|&p| has_provenance_ancestor(store, p, id)) {
                return None;
            }
            let path = premises.to_vec();
            // A shorter derivation path lowers the stored depth
            // (cycle 18): depth is max-premise+1, so a balanced
            // path reaches farther than the linear path that
            // happened to mint the conclusion first, and the
            // depth cap should bound the best path, not the
            // first. Returning the id requeues it so conclusions
            // beyond it can mint at the lowered depth.
            let lowered = depth < existing.derivation_depth;
            if let Some(f) = store.fact_mut(id) {
                if !f.derived_from.contains(&path) {
                    f.derived_from.push(path);
                }
                f.source.pack = first.source.pack.clone();
                if lowered {
                    f.derivation_depth = depth;
                }
            }
            if lowered {
                return Some(id);
            }
        }
        return None;
    }
    let mut entities: Vec<crate::fact::Entity> = extract_entities_with_spans(statement, tokenizer)
        .into_iter()
        .map(|(e, _)| e)
        .collect();
    let mut alias_tokens: Vec<crate::fact::TokenId> = Vec::new();
    for (surface, premise) in alias_sources {
        let seqs = alias_seqs_for(premise, surface);
        let attach = entities
            .iter()
            .position(|e| &e.surface == surface)
            .or_else(|| {
                entities
                    .iter()
                    .enumerate()
                    .filter(|(_, e)| {
                        surface.len() > e.surface.len()
                            && surface.starts_with(e.surface.as_str())
                            && surface[e.surface.len()..].starts_with([' ', '\''])
                    })
                    .max_by_key(|(_, e)| e.surface.len())
                    .map(|(i, _)| i)
            });
        if let Some(entity) = attach.and_then(|i| entities.get_mut(i)) {
            for seq in &seqs {
                for &t in seq {
                    if !entity.token_ids.contains(&t) {
                        entity.token_ids.push(t);
                    }
                }
                if !entity.alias_token_seqs.contains(seq) {
                    entity.alias_token_seqs.push(seq.clone());
                }
            }
        }
        for seq in &seqs {
            for &t in seq {
                if !alias_tokens.contains(&t) {
                    alias_tokens.push(t);
                }
            }
        }
    }
    for seq in &predicate_token_seqs {
        for &t in seq {
            if !alias_tokens.contains(&t) {
                alias_tokens.push(t);
            }
        }
    }
    let mut surface_tokens = block.tokens.clone();
    for &t in &alias_tokens {
        if !surface_tokens.contains(&t) {
            surface_tokens.push(t);
        }
    }
    let mut folded_tokens: Vec<crate::fact::TokenId> = Vec::new();
    if crate::retrieve::surface_fold_enabled() {
        for t in crate::retrieve::folded_word_tokens(tokenizer, &tokenizer.decode(&block.tokens))
        {
            if !surface_tokens.contains(&t) {
                surface_tokens.push(t);
                folded_tokens.push(t);
            }
        }
    }
    let subject_key = entities
        .first()
        .map(|e| e.surface.clone())
        .unwrap_or_else(|| subject_fallback.to_string());
    let fact = Fact {
        id,
        surface_tokens,
        folded_tokens,
        word_hashes: crate::fact::word_hashes(statement),
        block,
        entities,
        kind: FactKind::Assertion,
        valid_from: match (first.valid_from, second.valid_from) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (a, b) => a.or(b),
        },
        valid_to: match (first.valid_to, second.valid_to) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        },
        validity_explicit: first.validity_explicit || second.validity_explicit,
        recorded_at,
        supersedes: None,
        superseded_by: None,
        subject: Some(subject_key),
        predicate: Some(predicate_label),
        predicate_token_seqs,
        predicate_ids,
        source: SourceRef {
            pack: first.source.pack.clone(),
            span: first.source.span,
            // A derived conclusion states its subject explicitly;
            // it does not inherit a premise's source title.
            title: None,
        },
        relation,
        derived_from: vec![premises.to_vec()],
        derivation_depth: depth,
    };
    index.add(&fact);
    store.insert(fact);
    Some(id)
}

/// Whether non-place composition (§9.6) is enabled. Default on;
/// `BABELEA_COMPOSE=0` disables composition only, leaving
/// located-in propagation on, to reproduce cycle-5 packs exactly
/// with the same binary.
pub fn composition_enabled() -> bool {
    use std::sync::OnceLock;
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| !std::env::var("BABELEA_COMPOSE").is_ok_and(|v| v == "0"))
}

/// Try to materialize the conclusion of one composition pair
/// (SPEC §9.6). The pattern set is closed — exactly three typed
/// two-hop compositions, each with a fixed conclusion template
/// the reader can quote verbatim, intermediate entity included
/// so the conclusion states *why* it holds:
///
/// - citizen-of ∘ capital: `X is a citizen of Y` +
///   `The capital of Y is Z` ⇒ `X is a citizen of Y, whose
///   capital is Z.`
/// - country-of-origin ∘ capital: `The country of origin of X
///   is Y` + capital ⇒ `The country of origin of X is Y, whose
///   capital is Z.`
/// - created-by ∘ born-in: `X was created by Y` +
///   `Y was born in Z` ⇒ `Y, a creator of X, was born in Z.`
///   ("a creator", not "the creator": works have several, and
///   each mints its own conclusion.)
///
/// Closure bound: both premises must be direct facts
/// (derivation depth 0 — a derived born-in-country fact never
/// feeds creator composition), both active with validity
/// covering the ingest day (current conclusions only, as §9.5),
/// surfaces matching exactly at the intermediate entity. The
/// conclusion is terminal: it carries no relation edge, so it
/// cannot compose further or be lifted by located-in
/// propagation. Depth is therefore exactly 1 and the conclusion
/// count is bounded by the premise-pair count of the three
/// patterns — no per-subject cap is imposed, because a cap's
/// selection would depend on ingest order and break
/// patch-replacement equivalence (measured max on batch 3: 6
/// conclusions for one subject, SPEC §9.6).
fn compose_pair<T: Tokenizer>(
    store: &mut Store,
    index: &mut Index,
    tokenizer: &T,
    first_id: FactId,
    second_id: FactId,
    recorded_at: Day,
) -> Option<FactId> {
    let first = store.get(first_id)?.clone();
    let second = store.get(second_id)?.clone();
    if first.superseded_by.is_some() || second.superseded_by.is_some() {
        return None;
    }
    if first.derivation_depth > 0 || second.derivation_depth > 0 {
        return None;
    }
    let a = first.relation.as_ref()?;
    let b = second.relation.as_ref()?;
    if a.object != b.subject {
        return None;
    }
    let (x, y, z) = (a.subject.clone(), a.object.clone(), b.object.clone());
    if x == y {
        return None;
    }
    let (statement, label, subject_fallback) = match (a.kind, b.kind) {
        (RelationKind::CitizenOf, RelationKind::Capital) => (
            format!("{x} is a citizen of {y}, whose capital is {z}."),
            "is a citizen of whose capital is",
            x.as_str(),
        ),
        (RelationKind::CountryOfOrigin, RelationKind::Capital) => (
            format!("The country of origin of {x} is {y}, whose capital is {z}."),
            "the country of origin of is whose capital is",
            x.as_str(),
        ),
        (RelationKind::CreatedBy, RelationKind::BornIn) => (
            format!("{y}, a creator of {x}, was born in {z}."),
            "a creator of was born in",
            y.as_str(),
        ),
        _ => return None,
    };
    if !covers(first.valid_from, first.valid_to, recorded_at)
        || !covers(second.valid_from, second.valid_to, recorded_at)
    {
        return None;
    }
    // Predicate registrations follow the first premise only:
    // the conclusion's subject relation is the first hop
    // (citizen-of, country-of-origin, created-by), the second
    // hop is its attribute. Unioning both was measured to crowd
    // capital queries — every citizen conclusion carried the
    // 首都 registration, and the Odisha-capital gold left its
    // pack (SPEC §9.6).
    let predicate_token_seqs = first.predicate_token_seqs.clone();
    let predicate_ids = first.predicate_ids.clone();
    materialize(
        store,
        index,
        tokenizer,
        &statement,
        [first_id, second_id],
        &first,
        &second,
        // Alias registrations carry over for the question-side
        // entity only (X, the citizen / origin subject / work):
        // the intermediate Y and the answer Z are what the query
        // asks for, so their aliases are never query-side
        // evidence, and carrying them only dilutes the index
        // statistics of hub entities (Paris, France) that
        // hundreds of conclusions mention (SPEC §9.6).
        &[(x.as_str(), &first)],
        predicate_token_seqs,
        predicate_ids,
        label.to_string(),
        subject_fallback,
        None,
        1,
        recorded_at,
    )
}

/// Render an algebra conclusion edge as its statement — the
/// same closed frames ingest types by, so a derived fact reads
/// exactly like a directly stated one and can itself compose.
fn render_edge(edge: &RelationEdge) -> String {
    match edge.kind {
        RelationKind::Comparative => format!(
            "{} is {} than {}.",
            edge.subject,
            edge.label.as_deref().unwrap_or(""),
            edge.object
        ),
        RelationKind::UniversalIsA => {
            format!("Every {} is a {}.", edge.subject, edge.object)
        }
        RelationKind::NoIsA => format!("No {} is a {}.", edge.subject, edge.object),
        kind => format!("{}{}{}.", edge.subject, kind.frame(), edge.object),
    }
}

/// Predicate-signature label for an algebra conclusion: its
/// frame words, as materialize records them.
fn edge_label(edge: &RelationEdge) -> String {
    match edge.kind {
        RelationKind::Comparative => {
            format!("is {} than", edge.label.as_deref().unwrap_or(""))
        }
        RelationKind::UniversalIsA => "every is a".to_string(),
        RelationKind::NoIsA => "no is a".to_string(),
        kind => kind.frame().trim().to_string(),
    }
}

/// Try to materialize the conclusion of one emergence-algebra
/// pair (cycle 18, §12.18). The rule set is a relation algebra,
/// not a pattern list per question shape:
///
/// - Transitive closure: `A <kind> B` + `B <kind> C` ⇒
///   `A <kind> C` for every transitive kind (subclass-of,
///   part-of, depends-on, requires, happened-before,
///   comparative with the same adjective, every-is-a).
/// - Inheritance: `A subclass-of B` + `B requires/depends-on X`
///   ⇒ `A requires/depends-on X`.
/// - Constraint propagation: `A requires/depends-on C` +
///   `C is unavailable` ⇒ terminal "A cannot be satisfied
///   because C is unavailable."
/// - Syllogism: `Every A is a B` + `No B is a C` ⇒
///   `No A is a C`.
///
/// Closure bound: conclusions carry their edge (except the
/// terminal constraint conclusion) and compose further, up to
/// [`MAX_DERIVATION_DEPTH`] like located-in propagation — a
/// chain of length L mints O(L) conclusions per subject at the
/// cap, and a branching DAG is bounded by paths of length
/// ≤ depth+1. Both premises must be active with validity
/// covering the ingest day (current conclusions only, §9.5);
/// surfaces match exactly at the intermediate entity. Set
/// operations and arithmetic aggregation are deliberately not
/// materialized: their conclusions are not pairwise relation
/// compositions, and subset-sum style minting is combinatorial.
fn algebra_pair<T: Tokenizer>(
    store: &mut Store,
    index: &mut Index,
    tokenizer: &T,
    first_id: FactId,
    second_id: FactId,
    recorded_at: Day,
) -> Option<FactId> {
    let first = store.get(first_id)?.clone();
    let second = store.get(second_id)?.clone();
    if first.superseded_by.is_some() || second.superseded_by.is_some() {
        return None;
    }
    let a = first.relation.as_ref()?;
    let b = second.relation.as_ref()?;
    if a.object != b.subject || a.subject == a.object {
        return None;
    }
    if !covers(first.valid_from, first.valid_to, recorded_at)
        || !covers(second.valid_from, second.valid_to, recorded_at)
    {
        return None;
    }
    let depth = first.derivation_depth.max(second.derivation_depth) + 1;
    if depth > MAX_DERIVATION_DEPTH {
        return None;
    }
    let (x, z) = (a.subject.clone(), b.object.clone());
    // Constraint propagation is terminal and its conclusion
    // names the unavailable intermediate, not an edge object.
    if matches!(a.kind, RelationKind::Requires | RelationKind::DependsOn)
        && b.kind == RelationKind::Unavailable
    {
        let statement = format!(
            "{x} cannot be satisfied because {} is unavailable.",
            a.object
        );
        return materialize(
            store,
            index,
            tokenizer,
            &statement,
            [first_id, second_id],
            &first,
            &second,
            &[(x.as_str(), &first)],
            first.predicate_token_seqs.clone(),
            first.predicate_ids.clone(),
            "cannot be satisfied because is unavailable".to_string(),
            &x,
            None,
            depth,
            recorded_at,
        );
    }
    if x == z {
        return None;
    }
    let (conclusion, predicate_source) = if a.kind == b.kind && a.kind.is_transitive() {
        if a.kind == RelationKind::Comparative && a.label != b.label {
            return None;
        }
        (
            RelationEdge {
                kind: a.kind,
                subject: x.clone(),
                object: z.clone(),
                label: a.label.clone(),
            },
            &first,
        )
    } else if a.kind == RelationKind::SubclassOf
        && matches!(b.kind, RelationKind::Requires | RelationKind::DependsOn)
    {
        (
            RelationEdge {
                kind: b.kind,
                subject: x.clone(),
                object: z.clone(),
                label: None,
            },
            &second,
        )
    } else if a.kind == RelationKind::UniversalIsA && b.kind == RelationKind::NoIsA {
        (
            RelationEdge {
                kind: RelationKind::NoIsA,
                subject: x.clone(),
                object: z.clone(),
                label: None,
            },
            &second,
        )
    } else {
        return None;
    };
    let statement = render_edge(&conclusion);
    let label = edge_label(&conclusion);
    materialize(
        store,
        index,
        tokenizer,
        &statement,
        [first_id, second_id],
        &first,
        &second,
        &[(&x, &first), (&z, &second)],
        predicate_source.predicate_token_seqs.clone(),
        predicate_source.predicate_ids.clone(),
        label,
        &x,
        Some(conclusion),
        depth,
        recorded_at,
    )
}

/// Derive every conclusion the fact `fact_id` participates in,
/// closing over derived facts up to the depth cap. Called from
/// ingest after the fact lands (and after any supersession it
/// caused has retracted the old conclusions), so ingest order
/// does not matter: whichever premise arrives second triggers
/// the pair. Returns the ids of facts created.
pub fn derive_from<T: Tokenizer>(
    store: &mut Store,
    index: &mut Index,
    tokenizer: &T,
    fact_id: FactId,
    recorded_at: Day,
) -> Vec<FactId> {
    if !derivation_enabled() {
        return Vec::new();
    }
    let mut created = Vec::new();
    let mut queue = vec![fact_id];
    // Processed at which depth: a fact whose depth later lowers
    // (shorter derivation path, see materialize) is reprocessed
    // once per lowering; depth is bounded below by 1, so this
    // terminates.
    let mut processed: std::collections::HashMap<FactId, u8> = std::collections::HashMap::new();
    while let Some(id) = queue.pop() {
        let depth = store.get(id).map(|f| f.derivation_depth).unwrap_or(0);
        if processed.get(&id).is_some_and(|&d| d <= depth) {
            continue;
        }
        processed.insert(id, depth);
        let Some(rel) = store.get(id).and_then(|f| f.relation.clone()) else {
            continue;
        };
        // Pairs where this fact is the place-valued premise:
        // located-in edges of its object lift it to ancestors.
        let mut pairs: Vec<(FactId, FactId)> = store
            .located_facts_by_subject(&rel.object)
            .into_iter()
            .map(|located_id| (id, located_id))
            .collect();
        // Pairs where this fact is the located-in premise: every
        // place-valued fact pointing at its subject lifts through
        // it. (Located-in facts appear in both roles; the pair
        // set dedups.)
        if rel.kind == RelationKind::LocatedIn {
            pairs.extend(
                store
                    .relation_facts_by_object(&rel.subject)
                    .into_iter()
                    .map(|place_id| (place_id, id)),
            );
        }
        pairs.sort_unstable();
        pairs.dedup();
        for (place_id, located_id) in pairs {
            if place_id == located_id {
                continue;
            }
            if let Some(new_id) =
                derive_pair(store, index, tokenizer, place_id, located_id, recorded_at)
            {
                created.push(new_id);
                queue.push(new_id);
            }
        }
        // Non-place composition pairs (§9.6): this fact as first
        // hop (citizen/origin/created-by) pairs with second-hop
        // facts about its object; as second hop (capital/born-in)
        // it pairs with first-hop facts pointing at its subject.
        // `compose_pair` enforces the closed pattern set, so
        // candidate generation can stay kind-agnostic.
        if composition_enabled() {
            let mut compose_pairs: Vec<(FactId, FactId)> = Vec::new();
            if matches!(
                rel.kind,
                RelationKind::CitizenOf | RelationKind::CountryOfOrigin | RelationKind::CreatedBy
            ) {
                compose_pairs.extend(
                    store
                        .relation_facts_by_subject(&rel.object)
                        .into_iter()
                        .map(|second_id| (id, second_id)),
                );
            }
            if matches!(rel.kind, RelationKind::Capital | RelationKind::BornIn) {
                compose_pairs.extend(
                    store
                        .relation_facts_by_object(&rel.subject)
                        .into_iter()
                        .map(|first_id| (first_id, id)),
                );
            }
            compose_pairs.sort_unstable();
            compose_pairs.dedup();
            for (first_id, second_id) in compose_pairs {
                if first_id == second_id {
                    continue;
                }
                if let Some(new_id) =
                    compose_pair(store, index, tokenizer, first_id, second_id, recorded_at)
                {
                    created.push(new_id);
                    queue.push(new_id);
                }
            }
        }
        // Emergence-algebra pairs (§12.18): this fact as first
        // hop pairs with facts about its object; as second hop
        // with facts pointing at its subject. Candidate
        // generation is gated to algebra kinds, so stores
        // without them (production batch 3) pay nothing.
        if emergence_enabled() {
            let first_hop = rel.kind.is_transitive()
                || matches!(rel.kind, RelationKind::Requires | RelationKind::DependsOn);
            let second_hop = rel.kind.is_transitive()
                || matches!(
                    rel.kind,
                    RelationKind::Requires
                        | RelationKind::DependsOn
                        | RelationKind::Unavailable
                        | RelationKind::NoIsA
                );
            let mut algebra_pairs: Vec<(FactId, FactId)> = Vec::new();
            if first_hop {
                algebra_pairs.extend(
                    store
                        .relation_facts_by_subject(&rel.object)
                        .into_iter()
                        .map(|second_id| (id, second_id)),
                );
            }
            if second_hop {
                algebra_pairs.extend(
                    store
                        .relation_facts_by_object(&rel.subject)
                        .into_iter()
                        .map(|first_id| (first_id, id)),
                );
            }
            algebra_pairs.sort_unstable();
            algebra_pairs.dedup();
            for (first_id, second_id) in algebra_pairs {
                if first_id == second_id {
                    continue;
                }
                if let Some(new_id) =
                    algebra_pair(store, index, tokenizer, first_id, second_id, recorded_at)
                {
                    created.push(new_id);
                    queue.push(new_id);
                }
            }
        }
    }
    created
}

/// Derive every conclusion the current store supports. The
/// ingest path derives incrementally; this sweep exists for
/// patch removal, where deleting a direct fact can unblock a
/// conclusion it was stating ("New York City is located in
/// United States" stated directly by the old patch blocked the
/// derived form; removing the old patch must materialize it or
/// the patched store diverges from a fresh one — measured,
/// SPEC §9.5). Idempotent: existing conclusions merge
/// provenance, nothing duplicates.
pub fn derive_all<T: Tokenizer>(
    store: &mut Store,
    index: &mut Index,
    tokenizer: &T,
    recorded_at: Day,
) -> Vec<FactId> {
    if !derivation_enabled() {
        return Vec::new();
    }
    let seeds: Vec<FactId> = store
        .active_facts()
        .filter(|f| f.relation.is_some())
        .map(|f| f.id)
        .collect();
    let mut created = Vec::new();
    for id in seeds {
        created.extend(derive_from(store, index, tokenizer, id, recorded_at));
    }
    created
}

/// Retract derived facts whose premises died (§9.3): a premise
/// is dead when it is missing from the store or superseded.
/// Paths through dead premises are pruned; a derived fact with
/// no standing path is removed from store and index, cascading
/// to facts derived from it. `dead` seeds the cascade with the
/// ids just superseded or removed; the check itself re-reads
/// premise state, so seeding is only an optimization hint for
/// callers — correctness does not depend on it. Returns the
/// number of facts retracted.
pub fn retract_derived(store: &mut Store, index: &mut Index, dead: &HashSet<FactId>) -> usize {
    if !derivation_enabled() || dead.is_empty() {
        return 0;
    }
    // Well-founded grounding: a derived fact stands iff it is reachable from
    // active base (non-derived) facts via acyclic provenance paths.
    let derived_snapshot: Vec<(FactId, Vec<Vec<FactId>>)> = store
        .active_facts()
        .filter(|f| !f.derived_from.is_empty())
        .map(|f| (f.id, f.derived_from.clone()))
        .collect();
    if derived_snapshot.is_empty() {
        return 0;
    }
    // Seed only active base facts referenced by at least one derivation path
    // so unrelated source facts take no space in the grounded map.
    let mut grounded_depth: HashMap<FactId, u8> = HashMap::new();
    for (_, paths) in &derived_snapshot {
        for &premise in paths.iter().flatten() {
            if store
                .get(premise)
                .is_some_and(|p| p.superseded_by.is_none() && p.derived_from.is_empty())
            {
                grounded_depth.insert(premise, 0);
            }
        }
    }

    loop {
        let mut progressed = false;
        for (id, paths) in &derived_snapshot {
            let best_depth = paths
                .iter()
                .filter(|path| {
                    !path.is_empty() && path.iter().all(|p| grounded_depth.contains_key(p))
                })
                .map(|path| {
                    path.iter()
                        .map(|p| grounded_depth[p])
                        .max()
                        .unwrap()
                        .saturating_add(1)
                })
                .filter(|&d| d <= MAX_DERIVATION_DEPTH)
                .min();
            if let Some(d) = best_depth {
                if grounded_depth.get(id).is_none_or(|&prev| d < prev) {
                    grounded_depth.insert(*id, d);
                    progressed = true;
                }
            }
        }
        if !progressed {
            break;
        }
    }

    let mut retracted = 0usize;
    for (id, paths) in derived_snapshot {
        let Some(&depth) = grounded_depth.get(&id) else {
            if let Some(fact) = store.remove(id) {
                index.remove(&fact);
                retracted += 1;
            }
            continue;
        };
        let standing: Vec<Vec<FactId>> = paths
            .into_iter()
            .filter(|path| {
                !path.is_empty()
                    && path.iter().all(|p| grounded_depth.contains_key(p))
                    && path
                        .iter()
                        .map(|p| grounded_depth[p])
                        .max()
                        .unwrap()
                        .saturating_add(1)
                        <= MAX_DERIVATION_DEPTH
            })
            .collect();
        if let Some(f) = store.fact_mut(id) {
            if f.derived_from.len() != standing.len() {
                f.derived_from = standing;
            }
            if f.derivation_depth != depth {
                f.derivation_depth = depth;
            }
        }
    }
    retracted
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atomize::SentenceAtomizer;
    use crate::ingest::{ingest, remove_patch};
    use crate::resolve::days_from_civil;
    use crate::tokenizer::O200kTokenizer;

    fn build(lines: &[&str]) -> (Store, Index, O200kTokenizer) {
        let tok = O200kTokenizer::new();
        let mut store = Store::new();
        let mut index = Index::new();
        let base = days_from_civil(2026, 12, 11);
        for line in lines {
            ingest(
                &mut store,
                &mut index,
                &SentenceAtomizer,
                &tok,
                line,
                "test",
                base,
            );
        }
        (store, index, tok)
    }

    fn texts(store: &Store, tok: &O200kTokenizer) -> Vec<String> {
        store
            .active_facts()
            .map(|f| tok.decode(&f.block.tokens))
            .collect()
    }

    #[test]
    fn born_in_city_derives_born_in_country() {
        // Either ingest order: the second premise triggers the pair.
        for lines in [
            [
                "Alice Smith was born in Kyoto.",
                "Kyoto is located in Japan.",
            ],
            [
                "Kyoto is located in Japan.",
                "Alice Smith was born in Kyoto.",
            ],
        ] {
            let (store, _index, tok) = build(&lines);
            let derived: Vec<&Fact> = store
                .active_facts()
                .filter(|f| !f.derived_from.is_empty())
                .collect();
            assert_eq!(derived.len(), 1, "{:?}", texts(&store, &tok));
            assert_eq!(
                tok.decode(&derived[0].block.tokens),
                "Alice Smith was born in Japan."
            );
            assert_eq!(derived[0].derived_from.len(), 1);
            assert_eq!(derived[0].derived_from[0].len(), 2);
            assert_eq!(derived[0].derivation_depth, 1);
        }
    }

    #[test]
    fn closure_reaches_country_through_region() {
        let (store, _index, tok) = build(&[
            "Alice Smith was born in Kyoto.",
            "Kyoto is located in Kansai.",
            "Kansai is located in Japan.",
        ]);
        let t = texts(&store, &tok);
        assert!(
            t.contains(&"Alice Smith was born in Kansai.".to_string()),
            "{t:?}"
        );
        assert!(
            t.contains(&"Alice Smith was born in Japan.".to_string()),
            "{t:?}"
        );
        assert!(
            t.contains(&"Kyoto is located in Japan.".to_string()),
            "{t:?}"
        );
    }

    #[test]
    fn historical_located_edge_derives_nothing() {
        // The located-in premise's interval ended before the
        // ingest day: no current conclusion is materialized.
        let (store, _index, _tok) = build(&[
            "Alice Smith was born in Kyoto.",
            "Kyoto is located in Yamashiro Province (until 1871).",
        ]);
        assert_eq!(
            store
                .active_facts()
                .filter(|f| !f.derived_from.is_empty())
                .count(),
            0
        );
    }

    #[test]
    fn direct_fact_blocks_derivation() {
        let (store, _index, _tok) = build(&[
            "Alice Smith was born in Japan.",
            "Alice Smith was born in Kyoto.",
            "Kyoto is located in Japan.",
        ]);
        assert_eq!(
            store
                .active_facts()
                .filter(|f| !f.derived_from.is_empty())
                .count(),
            0,
            "the conclusion is already stated directly"
        );
    }

    #[test]
    fn located_in_facts_at_different_granularity_coexist() {
        // The batch-3 failure shape: a newer region edge must not
        // supersede the country edge, or the chain's premise dies.
        let (store, _index, tok) = build(&[
            "London is located in United Kingdom (from 1922).",
            "London is located in Greater London (from 1965).",
            "Karl Marx died in London.",
        ]);
        let t = texts(&store, &tok);
        assert!(
            t.iter()
                .any(|x| x.starts_with("London is located in United Kingdom")),
            "{t:?}"
        );
        assert!(
            t.contains(&"Karl Marx died in United Kingdom.".to_string()),
            "{t:?}"
        );
    }

    #[test]
    fn superseded_premise_retracts_derived() {
        let tok = O200kTokenizer::new();
        let mut store = Store::new();
        let mut index = Index::new();
        let base = days_from_civil(2026, 12, 11);
        for line in [
            "Acme is headquartered in Kyoto (from 2020).",
            "Kyoto is located in Japan.",
        ] {
            ingest(
                &mut store,
                &mut index,
                &SentenceAtomizer,
                &tok,
                line,
                "test",
                base,
            );
        }
        assert!(texts(&store, &tok).contains(&"Acme is headquartered in Japan.".to_string()));
        // A newer headquarters fact with the same object frame but
        // a different object is multi-valued (no supersession);
        // supersede the located premise instead by restating it
        // with a newer start, then removing its patch.
        let removed = remove_patch(&mut store, &mut index, "test", &tok, base);
        assert!(removed >= 2);
        assert_eq!(store.active_facts().count(), 0);
    }

    #[test]
    fn superseding_premise_rederives_conclusion() {
        // Restating the located edge with a newer start supersedes
        // the old edge (same object); the conclusion is retracted
        // with the old premise and re-derived from the new one in
        // the same ingest step.
        let tok = O200kTokenizer::new();
        let mut store = Store::new();
        let mut index = Index::new();
        let base = days_from_civil(2026, 12, 11);
        for line in [
            "Alice Smith was born in Kyoto.",
            "Kyoto is located in Japan (from 2020).",
        ] {
            ingest(
                &mut store,
                &mut index,
                &SentenceAtomizer,
                &tok,
                line,
                "test",
                base,
            );
        }
        let before = store
            .active_facts()
            .find(|f| tok.decode(&f.block.tokens) == "Alice Smith was born in Japan.")
            .map(|f| f.derived_from.clone())
            .expect("derived before supersession");
        ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Kyoto is located in Japan (from 2025).",
            "test",
            base,
        );
        let after = store
            .active_facts()
            .find(|f| tok.decode(&f.block.tokens) == "Alice Smith was born in Japan.")
            .map(|f| f.derived_from.clone())
            .expect("derived after supersession");
        assert_ne!(before, after, "provenance must move to the new premise");
        // Every premise of every standing path is active.
        for path in &after {
            for premise in path {
                assert!(store.get(*premise).unwrap().superseded_by.is_none());
            }
        }
    }

    #[test]
    fn patch_removal_retracts_cross_patch_derived() {
        // Premises in different patches: removing the located
        // premise's patch retracts the derived fact even though
        // it is filed under the place premise's patch.
        let tok = O200kTokenizer::new();
        let mut store = Store::new();
        let mut index = Index::new();
        let base = days_from_civil(2026, 12, 11);
        ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith was born in Kyoto.",
            "patch-a",
            base,
        );
        ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Kyoto is located in Japan.",
            "patch-b",
            base,
        );
        assert!(texts(&store, &tok).contains(&"Alice Smith was born in Japan.".to_string()));
        remove_patch(&mut store, &mut index, "patch-b", &tok, base);
        let t = texts(&store, &tok);
        assert!(
            !t.contains(&"Alice Smith was born in Japan.".to_string()),
            "{t:?}"
        );
        assert!(
            t.contains(&"Alice Smith was born in Kyoto.".to_string()),
            "{t:?}"
        );
        assert_eq!(index.doc_count as usize, store.active_facts().count());
    }

    #[test]
    fn alternative_path_survives_one_premise_death() {
        // Born-in-Japan derives via the direct country edge and
        // via the region; killing the direct edge's patch prunes
        // that path but the conclusion stands on the region path.
        let tok = O200kTokenizer::new();
        let mut store = Store::new();
        let mut index = Index::new();
        let base = days_from_civil(2026, 12, 11);
        ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith was born in Kyoto.",
            "patch-a",
            base,
        );
        ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Kyoto is located in Kansai.",
            "patch-a",
            base,
        );
        ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Kansai is located in Japan.",
            "patch-a",
            base,
        );
        ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Kyoto is located in Japan.",
            "patch-b",
            base,
        );
        let derived = store
            .active_facts()
            .find(|f| tok.decode(&f.block.tokens) == "Alice Smith was born in Japan.")
            .expect("derived born-in-Japan");
        assert!(
            derived.derived_from.len() >= 2,
            "{:?}",
            derived.derived_from
        );
        remove_patch(&mut store, &mut index, "patch-b", &tok, base);
        assert!(
            texts(&store, &tok).contains(&"Alice Smith was born in Japan.".to_string()),
            "region path must keep the conclusion alive"
        );
    }

    #[test]
    fn citizen_capital_composes_both_orders() {
        for lines in [
            [
                "Alice Smith is a citizen of Japan.",
                "The capital of Japan is Tokyo.",
            ],
            [
                "The capital of Japan is Tokyo.",
                "Alice Smith is a citizen of Japan.",
            ],
        ] {
            let (store, _index, tok) = build(&lines);
            let t = texts(&store, &tok);
            assert!(
                t.contains(
                    &"Alice Smith is a citizen of Japan, whose capital is Tokyo.".to_string()
                ),
                "{t:?}"
            );
            let derived = store
                .active_facts()
                .find(|f| !f.derived_from.is_empty())
                .expect("one composition conclusion");
            // Terminal: no relation edge, depth exactly 1.
            assert!(derived.relation.is_none());
            assert_eq!(derived.derivation_depth, 1);
        }
    }

    #[test]
    fn origin_capital_and_creator_born_compose() {
        let (store, _index, tok) = build(&[
            "The country of origin of pizza is Italy.",
            "The capital of Italy is Rome.",
            "Linux was created by Linus Torvalds.",
            "Mickey Mouse was created by Walt Disney.",
            "Mickey Mouse was created by Ub Iwerks.",
            "Linus Torvalds was born in Helsinki.",
            "Walt Disney was born in Chicago.",
        ]);
        let t = texts(&store, &tok);
        assert!(
            t.contains(
                &"The country of origin of pizza is Italy, whose capital is Rome.".to_string()
            ),
            "{t:?}"
        );
        assert!(
            t.contains(&"Linus Torvalds, a creator of Linux, was born in Helsinki.".to_string()),
            "{t:?}"
        );
        // "a creator", not "the creator": multi-creator works
        // mint one conclusion per creator with a born-in fact.
        assert!(
            t.contains(&"Walt Disney, a creator of Mickey Mouse, was born in Chicago.".to_string()),
            "{t:?}"
        );
        assert_eq!(
            store
                .active_facts()
                .filter(|f| !f.derived_from.is_empty())
                .count(),
            3,
            "{t:?}"
        );
    }

    #[test]
    fn historical_capital_composes_nothing() {
        // The capital premise's interval ended before the ingest
        // day: no current conclusion is materialized.
        let (store, _index, _tok) = build(&[
            "Alice Smith is a citizen of France.",
            "The capital of France is Algiers (from 1942 to 1944).",
        ]);
        assert_eq!(
            store
                .active_facts()
                .filter(|f| !f.derived_from.is_empty())
                .count(),
            0
        );
    }

    #[test]
    fn derived_born_does_not_feed_creator_composition() {
        // Closure bound (§9.6): composition premises are direct
        // facts only. The derived born-in-country fact exists
        // (located-in propagation) but mints no creator
        // conclusion; only the direct birthplace composes.
        let (store, _index, tok) = build(&[
            "Linux was created by Linus Torvalds.",
            "Linus Torvalds was born in Helsinki.",
            "Helsinki is located in Finland.",
        ]);
        let t = texts(&store, &tok);
        assert!(
            t.contains(&"Linus Torvalds was born in Finland.".to_string()),
            "{t:?}"
        );
        assert!(
            t.contains(&"Linus Torvalds, a creator of Linux, was born in Helsinki.".to_string()),
            "{t:?}"
        );
        assert!(
            !t.contains(&"Linus Torvalds, a creator of Linux, was born in Finland.".to_string()),
            "{t:?}"
        );
    }

    #[test]
    fn citizen_located_is_not_composed() {
        // citizen-of ∘ located-in is not in the closed pattern
        // set: no "citizen of Europe" conclusion.
        let (store, _index, tok) = build(&[
            "Alice Smith is a citizen of France.",
            "France is located in Europe.",
        ]);
        let t = texts(&store, &tok);
        assert!(!t.iter().any(|x| x.contains("citizen of Europe")), "{t:?}");
        assert_eq!(
            store
                .active_facts()
                .filter(|f| !f.derived_from.is_empty())
                .count(),
            0,
            "{t:?}"
        );
    }

    #[test]
    fn composition_patch_removal_retracts() {
        let tok = O200kTokenizer::new();
        let mut store = Store::new();
        let mut index = Index::new();
        let base = days_from_civil(2026, 12, 11);
        ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith is a citizen of Japan.",
            "patch-a",
            base,
        );
        ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "The capital of Japan is Tokyo.",
            "patch-b",
            base,
        );
        assert!(texts(&store, &tok)
            .contains(&"Alice Smith is a citizen of Japan, whose capital is Tokyo.".to_string()));
        remove_patch(&mut store, &mut index, "patch-b", &tok, base);
        let t = texts(&store, &tok);
        assert!(!t.iter().any(|x| x.contains("whose capital is")), "{t:?}");
        assert_eq!(index.doc_count as usize, store.active_facts().count());
    }

    #[test]
    fn direct_conclusion_blocks_composition() {
        let (store, _index, _tok) = build(&[
            "Alice Smith is a citizen of Japan, whose capital is Tokyo.",
            "Alice Smith is a citizen of Japan.",
            "The capital of Japan is Tokyo.",
        ]);
        assert_eq!(
            store
                .active_facts()
                .filter(|f| !f.derived_from.is_empty())
                .count(),
            0,
            "the conclusion is already stated directly"
        );
    }

    #[test]
    fn capital_succession_supersedes_and_recomposes() {
        // Composition kinds keep ordinary supersession (§9.6): a
        // newer capital supersedes the old one, the conclusion
        // through the old capital is retracted, and the new
        // capital composes its own conclusion in the same step.
        let tok = O200kTokenizer::new();
        let mut store = Store::new();
        let mut index = Index::new();
        let base = days_from_civil(2026, 12, 11);
        for line in [
            "Alice Smith is a citizen of Japan.",
            "The capital of Japan is Kyoto (from 794).",
        ] {
            ingest(
                &mut store,
                &mut index,
                &SentenceAtomizer,
                &tok,
                line,
                "test",
                base,
            );
        }
        assert!(texts(&store, &tok)
            .contains(&"Alice Smith is a citizen of Japan, whose capital is Kyoto.".to_string()));
        ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "The capital of Japan is Tokyo (from 1868).",
            "test",
            base,
        );
        let t = texts(&store, &tok);
        assert!(
            t.contains(&"Alice Smith is a citizen of Japan, whose capital is Tokyo.".to_string()),
            "{t:?}"
        );
        assert!(
            !t.contains(&"Alice Smith is a citizen of Japan, whose capital is Kyoto.".to_string()),
            "{t:?}"
        );
    }

    #[test]
    fn algebra_transitive_inheritance_constraint_syllogism() {
        // Cycle 18 (§12.18): one store exercising every algebra
        // rule; conclusions read like direct statements.
        let (store, _index, tok) = build(&[
            "Alpha Class is a subclass of Beta Class.",
            "Beta Class is a subclass of Gamma Class.",
            "Gamma Class requires Delta Part.",
            "Alpha Module depends on Beta Module.",
            "Beta Module depends on Gamma Module.",
            "Gamma Module is unavailable.",
            "Alice Smith is taller than Bob Jones.",
            "Bob Jones is taller than Carol White.",
            "Bob Jones is heavier than Carol White.",
            "Every Alpha Class is a Beta Class.",
            "No Beta Class is a Gamma Class.",
        ]);
        let t = texts(&store, &tok);
        for want in [
            "Alpha Class is a subclass of Gamma Class.",
            "Alpha Class requires Delta Part.",
            "Beta Class requires Delta Part.",
            "Alpha Module depends on Gamma Module.",
            "Alpha Module cannot be satisfied because Gamma Module is unavailable.",
            "Beta Module cannot be satisfied because Gamma Module is unavailable.",
            "Alice Smith is taller than Carol White.",
            "No Alpha Class is a Gamma Class.",
        ] {
            assert!(t.contains(&want.to_string()), "missing {want}: {t:?}");
        }
        // Comparative composition requires the same adjective:
        // taller ∘ heavier mints nothing.
        assert!(
            !t.contains(&"Alice Smith is heavier than Carol White.".to_string()),
            "{t:?}"
        );
    }

    #[test]
    fn algebra_patch_removal_retracts() {
        // Provenance/retract (§9.3) covers algebra conclusions:
        // removing the intermediate premise's patch retracts the
        // transitive conclusion standing on it.
        let tok = O200kTokenizer::new();
        let mut store = Store::new();
        let mut index = Index::new();
        let base = days_from_civil(2026, 12, 11);
        ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alpha Module depends on Beta Module.",
            "patch-a",
            base,
        );
        ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Beta Module depends on Gamma Module.",
            "patch-b",
            base,
        );
        assert!(texts(&store, &tok)
            .contains(&"Alpha Module depends on Gamma Module.".to_string()));
        remove_patch(&mut store, &mut index, "patch-b", &tok, base);
        let t = texts(&store, &tok);
        assert!(
            !t.contains(&"Alpha Module depends on Gamma Module.".to_string()),
            "{t:?}"
        );
        assert_eq!(index.doc_count as usize, store.active_facts().count());
    }

    #[test]
    fn algebra_depth_cap_bounds_chain() {
        // A 10-edge depends-on chain: depth is max-premise+1,
        // so depth 3 reaches 8 edges, never the far endpoint.
        let names = [
            "Aaa", "Bbb", "Ccc", "Ddd", "Eee", "Fff", "Ggg", "Hhh", "Iii", "Jjj", "Kkk",
        ];
        let lines: Vec<String> = names
            .windows(2)
            .map(|w| format!("{} Module depends on {} Module.", w[0], w[1]))
            .collect();
        let refs: Vec<&str> = lines.iter().map(|s| s.as_str()).collect();
        let (store, _index, tok) = build(&refs);
        let t = texts(&store, &tok);
        assert!(t.contains(&"Aaa Module depends on Iii Module.".to_string()), "{t:?}");
        assert!(!t.contains(&"Aaa Module depends on Jjj Module.".to_string()), "{t:?}");
        assert!(!t.contains(&"Aaa Module depends on Kkk Module.".to_string()), "{t:?}");
        assert!(store
            .active_facts()
            .all(|f| f.derivation_depth <= MAX_DERIVATION_DEPTH));
    }

    #[test]
    fn syllogism_rejects_illicit_major_in_both_orders() {
        // Issue #68: "No X is a Y" + "Every Y is a Z" must NOT derive "No X is a Z".
        for lines in [
            ["No Cat is a Dog.", "Every Dog is a Mammal."],
            ["Every Dog is a Mammal.", "No Cat is a Dog."],
        ] {
            let (store, _index, tok) = build(&lines);
            let t = texts(&store, &tok);
            assert!(
                !t.contains(&"No Cat is a Mammal.".to_string()),
                "illicit major must not be derived: {t:?}"
            );
            assert_eq!(
                store
                    .active_facts()
                    .filter(|f| !f.derived_from.is_empty())
                    .count(),
                0,
                "{t:?}"
            );
        }
        // Valid Celarent syllogism ("Every X is a Y" + "No Y is a Z" => "No X is a Z")
        // continues to work regardless of ingest order.
        for lines in [
            ["Every Cat is a Mammal.", "No Mammal is a Reptile."],
            ["No Mammal is a Reptile.", "Every Cat is a Mammal."],
        ] {
            let (store, _index, tok) = build(&lines);
            let t = texts(&store, &tok);
            assert!(
                t.contains(&"No Cat is a Reptile.".to_string()),
                "valid Celarent syllogism must still derive: {t:?}"
            );
        }
    }

    #[test]
    fn retract_derived_recalculates_depth_and_retracts_over_cap() {
        // Issue #68: removing a shortcut premise must recalculate surviving
        // derivation_depth and retract facts whose remaining paths exceed
        // MAX_DERIVATION_DEPTH.
        let tok = O200kTokenizer::new();
        let mut store = Store::new();
        let mut index = Index::new();
        let base = days_from_civil(2026, 12, 11);
        let names = [
            "Aaa", "Bbb", "Ccc", "Ddd", "Eee", "Fff", "Ggg", "Hhh", "Iii", "Jjj",
        ];
        for w in names.windows(2) {
            let line = format!("{} Module depends on {} Module.", w[0], w[1]);
            ingest(
                &mut store,
                &mut index,
                &SentenceAtomizer,
                &tok,
                &line,
                "patch-base",
                base,
            );
        }
        // Shortcut Aaa -> Hhh lowers Aaa -> Iii to depth 1 and allows Aaa -> Jjj at depth 2.
        ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Aaa Module depends on Hhh Module.",
            "patch-shortcut",
            base,
        );
        let a_to_i = store
            .active_facts()
            .find(|f| tok.decode(&f.block.tokens) == "Aaa Module depends on Iii Module.")
            .expect("Aaa -> Iii present with shortcut");
        assert_eq!(a_to_i.derivation_depth, 1);
        assert!(
            texts(&store, &tok).contains(&"Aaa Module depends on Jjj Module.".to_string()),
            "Aaa -> Jjj should be reachable via shortcut"
        );

        // Removing the shortcut leaves Aaa -> Iii at depth 3 (8 edges) and makes
        // Aaa -> Jjj (9 edges, depth 4 > MAX_DERIVATION_DEPTH) ungrounded.
        remove_patch(&mut store, &mut index, "patch-shortcut", &tok, base);
        let t = texts(&store, &tok);
        assert!(
            !t.contains(&"Aaa Module depends on Jjj Module.".to_string()),
            "over-cap fact must be retracted when shortcut dies: {t:?}"
        );
        let a_to_i_after = store
            .active_facts()
            .find(|f| tok.decode(&f.block.tokens) == "Aaa Module depends on Iii Module.")
            .expect("Aaa -> Iii must survive via base chain");
        assert_eq!(a_to_i_after.derivation_depth, MAX_DERIVATION_DEPTH);
        assert!(store
            .active_facts()
            .all(|f| f.derivation_depth <= MAX_DERIVATION_DEPTH));
    }

    #[test]
    fn algebra_inheritance_and_syllogism_inherit_second_premise_predicates() {
        // Issue #68: inheritance (SubclassOf + Requires/DependsOn) and syllogism
        // (UniversalIsA + NoIsA) must inherit predicate aliases/IDs from the second
        // premise (which matches the conclusion's relation kind), not the first.
        let tok = O200kTokenizer::new();
        let mut store = Store::new();
        let mut index = Index::new();
        let base = days_from_civil(2026, 12, 11);

        let sub_seq = tok.encode_fact("サブクラス").tokens;
        let req_seq = tok.encode_fact("必要とする").tokens;
        let every_seq = tok.encode_fact("すべて").tokens;
        let no_seq = tok.encode_fact("ではない").tokens;

        let sub_id = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alpha Class is a subclass of Beta Class.",
            "test",
            base,
        )[0];
        if let Some(f) = store.fact_mut(sub_id) {
            f.predicate_token_seqs = vec![sub_seq.clone()];
            f.predicate_ids = vec!["P_SUB".to_string()];
        }
        let req_id = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Beta Class requires Delta Part.",
            "test",
            base,
        )[0];
        if let Some(f) = store.fact_mut(req_id) {
            f.predicate_token_seqs = vec![req_seq.clone()];
            f.predicate_ids = vec!["P_REQ".to_string()];
        }

        let every_id = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Every Alpha Class is a Beta Class.",
            "test",
            base,
        )[0];
        if let Some(f) = store.fact_mut(every_id) {
            f.predicate_token_seqs = vec![every_seq.clone()];
            f.predicate_ids = vec!["P_EVERY".to_string()];
        }
        let no_id = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "No Beta Class is a Gamma Class.",
            "test",
            base,
        )[0];
        if let Some(f) = store.fact_mut(no_id) {
            f.predicate_token_seqs = vec![no_seq.clone()];
            f.predicate_ids = vec!["P_NO".to_string()];
        }

        // Remove conclusions that were already derived during ingest before predicate
        // aliases were attached to the second premises, then re-derive cleanly.
        let derived_ids: Vec<FactId> = store
            .active_facts()
            .filter(|f| !f.derived_from.is_empty())
            .map(|f| f.id)
            .collect();
        for id in derived_ids {
            if let Some(fact) = store.remove(id) {
                index.remove(&fact);
            }
        }
        derive_all(&mut store, &mut index, &tok, base);

        let inherited = store
            .active_facts()
            .find(|f| tok.decode(&f.block.tokens) == "Alpha Class requires Delta Part.")
            .expect("inherited requires conclusion");
        assert_eq!(inherited.predicate_ids, vec!["P_REQ".to_string()]);
        assert_eq!(inherited.predicate_token_seqs, vec![req_seq]);

        let syllogism = store
            .active_facts()
            .find(|f| tok.decode(&f.block.tokens) == "No Alpha Class is a Gamma Class.")
            .expect("syllogism conclusion");
        assert_eq!(syllogism.predicate_ids, vec!["P_NO".to_string()]);
        assert_eq!(syllogism.predicate_token_seqs, vec![no_seq]);
    }
}
