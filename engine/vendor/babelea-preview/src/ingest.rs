//! Write-time pipeline: atomize -> normalize -> resolve -> supersede
//! -> index -> derive (located-in propagation, SPEC §9.5; see
//! [`crate::derive`]).
//!
//! All heavy processing happens here, at ingest. Text exists only at
//! this boundary; everything past it is token space.
//!
//! Per raw fact, ingest:
//! 1. normalizes the statement (see [`crate::normalize`]),
//! 2. tokenizes it independently into a token block,
//! 3. resolves validity: a trailing explicit validity clause (see
//!    [`parse_validity_clause`]) sets `valid_from`/`valid_to`;
//!    otherwise the first date expression resolves to `valid_from`
//!    (see [`crate::resolve`]),
//! 4. types its entities (see [`crate::entities`]),
//! 5. derives a subject key and auto-supersedes older facts.
//!
//! Automatic supersession (draft rule): a new fact supersedes an
//! existing active fact when subject, predicate signature, and kind
//! match, both facts have a `valid_from`, and the new `valid_from` is
//! not older than the old one. Facts without a resolved date never
//! auto-supersede. Exceptions, when both facts carry a source-stated
//! validity interval (an explicit validity clause): disjoint
//! intervals never supersede — the two facts are both true at
//! different times — and a bounded interval contained in the old
//! fact's span is an exception within it, not a successor. Which of
//! them leads a pack is a packing decision (see
//! `pack::PackConfig`), not a supersession.
//!
//! Subject key (draft rule): the surface of the fact's first entity in
//! text order; if the fact has no entities, the first
//! whitespace-delimited token of the normalized statement.
//!
//! Predicate signature (draft rule): the statement with every entity
//! span and date span removed, lowercased, split into words, each
//! word trimmed of non-alphanumeric edges, empties dropped, joined
//! by single spaces ("Albert Einstein was born on 1879-03-14." ->
//! "was born on"; "... died on 1955-04-18." -> "died on"). It is the
//! statement's frame: what is being asserted about the subject, with
//! the values abstracted away. Supersession is a relation between
//! successive values of *one* assertion, so facts whose frames
//! differ never supersede each other, whatever their dates.

use crate::entities::extract_entities_with_spans;
use crate::fact::{
    fact_id_for_source, Day, Entity, Fact, FactId, FactKind, RelationEdge, RelationKind, SourceRef,
    TokenId,
};
use crate::index::Index;
use crate::normalize::normalize_text;
use crate::resolve::{days_from_civil, find_dates};
use crate::store::Store;
use crate::tokenizer::Tokenizer;

/// A raw atomic fact at the ingest boundary, still in text form.
pub struct RawFact {
    pub statement: String,
    /// Byte span in the source text this fact was atomized from.
    pub source_span: (usize, usize),
    /// Write-time alias registrations: (entity surface as it appears
    /// in the statement, alias text) pairs. An alias is another
    /// surface form of the same entity — for the production library,
    /// the entity's Japanese label and aliases from Wikidata
    /// (SPEC §11.6). Alias tokens join the fact's index surface, and
    /// the matching entity's token ids, so a query written in the
    /// alias's language hits this fact although the statement itself
    /// is in another language. Aliases never enter the fact's block:
    /// the stored statement, its id, and its token cost are
    /// unchanged. Empty for ordinary atomizer output.
    pub aliases: Vec<(String, String)>,
    /// Human title of the source this fact was atomized from
    /// (cycle 17; see `fact::SourceRef::title`). Set by
    /// `ingest_with_title` for prose ingest; `None` for ordinary
    /// atomizer output and typed surfaces.
    pub title: Option<String>,
}

/// Splits source text into atomic, self-contained facts.
///
/// Implementations may use an LLM offline; the rest of the pipeline is
/// deterministic. One claim per fact, no pronouns or context-dependent
/// references.
pub trait Atomizer {
    fn atomize(&self, source: &str) -> Vec<RawFact>;
}

/// Whether an alias registration key is a property id (`P` followed
/// by digits) rather than an entity surface — the sidecar
/// convention of SPEC §11.7, where property registrations carry the
/// relation's labels in the alias language.
fn is_property_id(surface: &str) -> bool {
    surface.len() > 1
        && surface.starts_with('P')
        && surface[1..].chars().all(|c| c.is_ascii_digit())
}

/// Derive the subject key for a fact (draft rule, see module docs).
fn subject_key(statement: &str, entities: &[Entity]) -> Option<String> {
    if let Some(e) = entities.first() {
        return Some(e.surface.clone());
    }
    statement.split_whitespace().next().map(|s| s.to_string())
}

/// Derive the predicate signature for a fact (draft rule, see module
/// docs): the statement's frame words, with entity and date spans
/// removed. Returns `None` when nothing but entities, dates, and
/// punctuation remains.
fn predicate_signature(
    statement: &str,
    entity_spans: &[(usize, usize)],
    date_spans: &[(usize, usize)],
) -> Option<String> {
    // Merge all removed spans (they may overlap: a date is also an
    // entity), then take the complement text.
    let mut spans: Vec<(usize, usize)> =
        entity_spans.iter().chain(date_spans.iter()).copied().collect();
    spans.sort_unstable();
    let mut frame = String::new();
    let mut cursor = 0usize;
    for (start, end) in spans {
        if start > cursor {
            frame.push_str(&statement[cursor..start]);
            frame.push(' ');
        }
        cursor = cursor.max(end);
    }
    if cursor < statement.len() {
        frame.push_str(&statement[cursor..]);
    }
    let words: Vec<String> = frame
        .to_lowercase()
        .split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()).to_string())
        .filter(|w| !w.is_empty())
        .collect();
    if words.is_empty() {
        None
    } else {
        Some(words.join(" "))
    }
}

/// Type a statement's relation edge (SPEC §9.2), deterministically:
/// the statement, minus its trailing validity clause and final
/// period, must consist of `<subject><frame><object>` for one
/// frame of the closed set ([`RelationKind::frame`]). When the
/// ingest boundary registered predicate ids, one of them must be
/// the frame's property — a frame phrase occurring inside another
/// relation's value ("X is a village located in Y", P31) is not
/// this fact's relation. An object starting with a digit is a date
/// ("was born in 1879"), not a place. Anything else is untyped and
/// never participates in derivation.
fn parse_relation(
    statement: &str,
    clause: Option<&ValidityClause>,
    predicate_ids: &[String],
) -> Option<RelationEdge> {
    let mut core = statement.trim_end();
    if let Some(c) = clause {
        core = core[..c.span.0].trim_end();
    }
    let core = core.strip_suffix('.').unwrap_or(core);
    // Place-valued frames first, in their original order: a
    // statement typed before cycle 6 keeps its type. The
    // composition frames (§9.6) only type statements no
    // place-valued frame claimed.
    for kind in [
        RelationKind::LocatedIn,
        RelationKind::BornIn,
        RelationKind::DiedIn,
        RelationKind::HeadquarteredIn,
        RelationKind::CitizenOf,
        RelationKind::CreatedBy,
    ] {
        let Some(pos) = core.find(kind.frame()) else {
            continue;
        };
        if !predicate_ids.is_empty()
            && !predicate_ids
                .iter()
                .any(|id| kind.property_ids().contains(&id.as_str()))
        {
            continue;
        }
        let subject = core[..pos].trim();
        let object = core[pos + kind.frame().len()..].trim();
        if subject.is_empty()
            || object.is_empty()
            || object.chars().next().is_some_and(|c| c.is_ascii_digit())
        {
            return None;
        }
        return Some(RelationEdge {
            kind,
            subject: subject.to_string(),
            object: object.to_string(),
            label: None,
        });
    }
    // Inverted composition forms (§9.6): "The capital of
    // <country> is <city>" asserts Capital { country, city };
    // "The country of origin of <thing> is <country>" asserts
    // CountryOfOrigin { thing, country }. The origin subject is
    // a work or concept whose name may itself contain " is ", so
    // it splits at the last separator; a country name containing
    // " is " does not occur, so capital splits at the first.
    for (kind, prefix, last) in [
        (RelationKind::Capital, "The capital of ", false),
        (
            RelationKind::CountryOfOrigin,
            "The country of origin of ",
            true,
        ),
    ] {
        let Some(rest) = core.strip_prefix(prefix) else {
            continue;
        };
        if !predicate_ids.is_empty()
            && !predicate_ids
                .iter()
                .any(|id| kind.property_ids().contains(&id.as_str()))
        {
            continue;
        }
        let split = if last {
            rest.rsplit_once(" is ")
        } else {
            rest.split_once(" is ")
        };
        let Some((subject, object)) = split else {
            continue;
        };
        let (subject, object) = (subject.trim(), object.trim());
        if subject.is_empty()
            || object.is_empty()
            || object.chars().next().is_some_and(|c| c.is_ascii_digit())
        {
            return None;
        }
        return Some(RelationEdge {
            kind,
            subject: subject.to_string(),
            object: object.to_string(),
            label: None,
        });
    }
    // Emergence algebra frames (cycle 18, §12.18), typed only
    // after every earlier frame had its chance, so no previously
    // typed statement changes type. `BABELEA_EMERGE=0` restores
    // cycle-17 typing exactly. Kinds without a property mapping
    // never type a statement that carries predicate ids.
    if !crate::derive::emergence_enabled() {
        return None;
    }
    for kind in [
        RelationKind::SubclassOf,
        RelationKind::PartOf,
        RelationKind::DependsOn,
        RelationKind::Requires,
        RelationKind::Before,
    ] {
        let Some(pos) = core.find(kind.frame()) else {
            continue;
        };
        if !predicate_ids.is_empty()
            && !predicate_ids
                .iter()
                .any(|id| kind.property_ids().contains(&id.as_str()))
        {
            continue;
        }
        let subject = core[..pos].trim();
        let object = core[pos + kind.frame().len()..].trim();
        if subject.is_empty()
            || object.is_empty()
            || object.chars().next().is_some_and(|c| c.is_ascii_digit())
        {
            return None;
        }
        return Some(RelationEdge {
            kind,
            subject: subject.to_string(),
            object: object.to_string(),
            label: None,
        });
    }
    if !predicate_ids.is_empty() {
        return None;
    }
    // Universal / negative class inclusion: "Every A is a B",
    // "No A is a B" (also "is an").
    for (kind, prefix) in [
        (RelationKind::UniversalIsA, "Every "),
        (RelationKind::NoIsA, "No "),
    ] {
        let Some(rest) = core.strip_prefix(prefix) else {
            continue;
        };
        let split = [" is an ", " is a "]
            .iter()
            .filter_map(|sep| rest.find(sep).map(|pos| (pos, sep.len())))
            .min_by_key(|(pos, _)| *pos);
        let Some((pos, sep_len)) = split else {
            continue;
        };
        let subject = rest[..pos].trim();
        let object = rest[pos + sep_len..].trim();
        if subject.is_empty() || object.is_empty() {
            return None;
        }
        return Some(RelationEdge {
            kind,
            subject: subject.to_string(),
            object: object.to_string(),
            label: None,
        });
    }
    // Availability status: "X is unavailable" — the object is
    // empty; the edge exists so Requires/DependsOn can compose
    // with it (§12.18).
    if let Some(subject) = core.strip_suffix(" is unavailable") {
        let subject = subject.trim();
        if !subject.is_empty() {
            return Some(RelationEdge {
                kind: RelationKind::Unavailable,
                subject: subject.to_string(),
                object: String::new(),
                label: None,
            });
        }
        return None;
    }
    // Comparative: "X is <adj>er than Y", one adjective word
    // ending in -er. Closed-class -er words that are not
    // comparatives ("other than") never type.
    if let Some(pos) = core.find(" is ") {
        let rest = &core[pos + 4..];
        if let Some((adj, object)) = rest.split_once(" than ") {
            let subject = core[..pos].trim();
            let object = object.trim();
            if !subject.is_empty()
                && !object.is_empty()
                && !object.chars().next().is_some_and(|c| c.is_ascii_digit())
                && adj.len() >= 4
                && adj.ends_with("er")
                && adj.chars().all(|c| c.is_ascii_lowercase())
                && !matches!(adj, "other" | "either" | "neither" | "whether" | "rather")
            {
                return Some(RelationEdge {
                    kind: RelationKind::Comparative,
                    subject: subject.to_string(),
                    object: object.to_string(),
                    label: Some(adj.to_string()),
                });
            }
        }
    }
    None
}

/// An explicit validity interval stated by the source, carried by a
/// trailing parenthesized clause in the statement text:
///
/// - `(from <date> to <date>)` — bounded interval,
/// - `(from <date>)` — open-ended from a start,
/// - `(until <date>)` — open-started until an end,
/// - `(on <date>)` — a point in time (the date's whole period).
///
/// Clause dates are written at the precision the source states them:
/// `YYYY` (the whole year), `YYYY-MM` (the whole month), or a full
/// date, which [`crate::normalize`] has already rewritten to the
/// canonical `YYYY, Mon D` form by the time this runs. A start date
/// resolves to the first day of its period, an end date to the last
/// day. This is the channel through which structured sources place
/// temporal qualifiers (Wikidata P580/P582/P585, see SPEC §11.6):
/// the converter renders them into the statement, and ingest places
/// them into `Fact` validity — no reader-side or model judgment is
/// involved at either end.
///
/// The parse is all-or-nothing: the parenthesized tail must consist
/// of exactly one of the forms above, with every date parsing
/// completely. A parenthetical that merely starts with "from" (a
/// label remark, say) is not a clause.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValidityClause {
    pub valid_from: Option<Day>,
    pub valid_to: Option<Day>,
    /// Byte span of the clause in the statement, parentheses included.
    pub span: (usize, usize),
}

/// Parse one clause date at the precision it is written. Returns
/// (first day, last day) of the stated period.
fn parse_clause_date(text: &str) -> Option<(Day, Day)> {
    let t = text.trim();
    // Full date, in normalize's canonical form "YYYY, Mon D".
    if let Some((year_s, rest)) = t.split_once(", ") {
        let year: i64 = year_s.parse().ok()?;
        let (mon_s, day_s) = rest.split_once(' ')?;
        let month = crate::resolve::month_from_name(mon_s)?;
        let day: u32 = day_s.parse().ok()?;
        let d = crate::resolve::valid_ymd(year, month, day)?;
        return Some((d, d));
    }
    // "YYYY-MM" (month precision) or "YYYY" (year precision).
    let (year, month) = match t.split_once('-') {
        Some((y, m)) => {
            let month: u32 = m.parse().ok()?;
            if !(1..=12).contains(&month) {
                return None;
            }
            (y.parse::<i64>().ok()?, Some(month))
        }
        None => (t.parse::<i64>().ok()?, None),
    };
    if !(1..=9999).contains(&year) {
        return None;
    }
    match month {
        None => Some((days_from_civil(year, 1, 1), days_from_civil(year, 12, 31))),
        Some(m) => {
            let first = days_from_civil(year, m, 1);
            let next = if m == 12 {
                days_from_civil(year + 1, 1, 1)
            } else {
                days_from_civil(year, m + 1, 1)
            };
            Some((first, next - 1))
        }
    }
}

/// Extract the trailing validity clause of a statement, if it has
/// one (see [`ValidityClause`] for the forms).
pub fn parse_validity_clause(statement: &str) -> Option<ValidityClause> {
    let core = statement.trim_end().strip_suffix('.').unwrap_or(statement.trim_end());
    if !core.ends_with(')') {
        return None;
    }
    let open = core.rfind('(')?;
    let inner = core[open + 1..core.len() - 1].trim();
    let (valid_from, valid_to) = if let Some(rest) = inner.strip_prefix("from ") {
        match rest.split_once(" to ") {
            Some((a, b)) => {
                let (a_first, _) = parse_clause_date(a)?;
                let (_, b_last) = parse_clause_date(b)?;
                (Some(a_first), Some(b_last))
            }
            None => {
                let (first, _) = parse_clause_date(rest)?;
                (Some(first), None)
            }
        }
    } else if let Some(rest) = inner.strip_prefix("until ") {
        let (_, last) = parse_clause_date(rest)?;
        (None, Some(last))
    } else {
        let rest = inner.strip_prefix("on ")?;
        let (first, last) = parse_clause_date(rest)?;
        (Some(first), Some(last))
    };
    if valid_from.zip(valid_to).map(|(f, t)| f > t).unwrap_or(false) {
        return None;
    }
    Some(ValidityClause {
        valid_from,
        valid_to,
        span: (open, core.len()),
    })
}

/// Whether two validity intervals are disjoint (share no day).
/// A missing start is unbounded below, a missing end unbounded above.
fn intervals_disjoint(
    a_from: Option<Day>,
    a_to: Option<Day>,
    b_from: Option<Day>,
    b_to: Option<Day>,
) -> bool {
    if let (Some(f), Some(t)) = (a_from, b_to) {
        if f > t {
            return true;
        }
    }
    if let (Some(f), Some(t)) = (b_from, a_to) {
        if f > t {
            return true;
        }
    }
    false
}

/// Whether the inner interval is a bounded exception inside the
/// outer one: it starts no earlier than the outer, and it *ends* —
/// at or before the outer's end — where the outer continues. A
/// wartime capital inside an open-ended "capital since 1789" span
/// is an exception of this shape, not a successor to it, so it must
/// not supersede the outer fact. An inner interval with no end is
/// not an exception: it is a new open span, and ordinary
/// succession applies (a later "capital from 1999" does supersede
/// "capital from 1990"). Identical intervals are not exceptions
/// either — a restated value for the same period supersedes.
fn interval_contains_exception(
    outer_from: Option<Day>,
    outer_to: Option<Day>,
    inner_from: Option<Day>,
    inner_to: Option<Day>,
) -> bool {
    let Some(inner_to) = inner_to else {
        return false;
    };
    let from_ok = match (outer_from, inner_from) {
        (None, _) => true,
        (Some(o), Some(i)) => o <= i,
        (Some(_), None) => false,
    };
    let to_ok = match outer_to {
        None => true,
        Some(o) => inner_to <= o,
    };
    from_ok && to_ok && !(outer_from == inner_from && outer_to == Some(inner_to))
}

/// Remove one whole patch (batch) from the store and index: every
/// fact whose source pack equals `pack` is deleted, and supersession
/// links from surviving facts into the removed set are cleared (a
/// fact whose superseder was removed becomes active again). This is
/// the production library's update operation (SPEC §11): applying a
/// new patch replaces the previous one — patches never accumulate.
/// Derived facts are reconciled in the same operation (SPEC
/// §9.3): conclusions whose premises were removed are retracted,
/// and conclusions a removed direct fact was blocking are
/// materialized, so the patched store matches a fresh store of
/// the surviving patches. `recorded_at` is the day derivation's
/// current-conclusion gate is evaluated against. Returns the
/// number of facts removed.
/// Canonical supersession predicate shared by forward ingest, reverse-order
/// ingest, and reactivated-fact reconciliation in [`remove_patch`].
fn should_supersede_fact(newer: &Fact, older: &Fact, allow_same_day: bool) -> bool {
    if newer.id == older.id
        || newer.subject.is_none()
        || newer.subject != older.subject
        || newer.predicate != older.predicate
        || newer.kind != older.kind
    {
        return false;
    }
    let (Some(new_vf), Some(old_vf)) = (newer.valid_from, older.valid_from) else {
        return false;
    };
    let date_ok = if allow_same_day {
        old_vf <= new_vf
    } else {
        old_vf < new_vf
    };
    if !date_ok {
        return false;
    }
    if (newer.validity_explicit || older.validity_explicit)
        && (intervals_disjoint(
            newer.valid_from,
            newer.valid_to,
            older.valid_from,
            older.valid_to,
        ) || interval_contains_exception(
            older.valid_from,
            older.valid_to,
            newer.valid_from,
            newer.valid_to,
        ))
    {
        return false;
    }
    if crate::derive::derivation_enabled() {
        if let (Some(new_rel), Some(old_rel)) = (&newer.relation, &older.relation) {
            if new_rel.kind.is_multi_valued()
                && new_rel.kind == old_rel.kind
                && new_rel.object != old_rel.object
            {
                return false;
            }
        }
    }
    true
}

pub fn remove_patch<T: Tokenizer>(
    store: &mut Store,
    index: &mut Index,
    pack: &str,
    tokenizer: &T,
    recorded_at: Day,
) -> usize {
    // Only delete direct (non-derived) facts owned by `pack`; derived facts are
    // reconciled by well-founded provenance grounding in `retract_derived` so
    // conclusions with surviving provenance from other patches are preserved.
    let ids: Vec<FactId> = store
        .pack_fact_ids(pack)
        .into_iter()
        .filter(|&id| {
            store
                .get(id)
                .map(|f| f.derived_from.is_empty())
                .unwrap_or(false)
        })
        .collect();
    let mut removed_from: std::collections::HashMap<FactId, Option<Day>> =
        std::collections::HashMap::new();
    for id in ids {
        if let Some(fact) = store.remove(id) {
            index.remove(&fact);
            removed_from.insert(id, fact.valid_from);
        }
    }
    let removed = removed_from.len();
    if removed > 0 {
        let reactivated = store.clear_dangling_links(&removed_from);
        let mut dead: std::collections::HashSet<FactId> = removed_from.keys().copied().collect();

        // Re-evaluate supersession for facts reactivated by removing an intermediate
        // patch: if a surviving newer fact already covers a reactivated fact, re-link
        // supersession immediately so the old fact does not coexist or re-derive.
        for rid in reactivated {
            let Some(rfact) = store.get(rid).cloned() else {
                continue;
            };
            if rfact.superseded_by.is_some() {
                continue;
            }
            let Some(subj) = rfact.subject.as_deref() else {
                continue;
            };
            let candidates =
                store.supersession_candidates(subj, rfact.predicate.as_deref(), rfact.kind);
            let superseder = candidates
                .iter()
                .filter_map(|&cid| store.get(cid))
                .filter(|other| {
                    should_supersede_fact(other, &rfact, false)
                        || (should_supersede_fact(other, &rfact, true)
                            && (other.recorded_at > rfact.recorded_at
                                || (other.recorded_at == rfact.recorded_at
                                    && other.id > rfact.id)))
                })
                .min_by_key(|other| (other.valid_from, other.id))
                .map(|other| other.id);

            if let Some(sup_id) = superseder {
                store.apply_supersession(sup_id, rid);
                dead.insert(rid);
            } else {
                let mut older_ids: Vec<FactId> = candidates
                    .iter()
                    .filter_map(|&cid| store.get(cid))
                    .filter(|other| should_supersede_fact(&rfact, other, false))
                    .map(|other| other.id)
                    .collect();
                older_ids.sort_unstable();
                for old_id in older_ids {
                    store.apply_supersession(rid, old_id);
                    dead.insert(old_id);
                }
            }
        }

        // Derived facts whose premises were removed or re-superseded are
        // retracted (SPEC §9.3), and any newly unblocked derivations are
        // materialized.
        crate::derive::retract_derived(store, index, &dead);
        crate::derive::derive_all(store, index, tokenizer, recorded_at);
    }
    removed
}

/// Ingest one source text into the store and index. `recorded_at` is
/// the base day relative dates resolve against, and the facts' record
/// time. Returns the ids of the facts created, in atomization order.
pub fn ingest<A: Atomizer, T: Tokenizer>(
    store: &mut Store,
    index: &mut Index,
    atomizer: &A,
    tokenizer: &T,
    source_text: &str,
    source_pack: &str,
    recorded_at: Day,
) -> Vec<FactId> {
    let raws = atomizer.atomize(source_text);
    ingest_raw_facts(store, index, tokenizer, &raws, source_pack, recorded_at)
}

/// Ingest one source text with alias registrations (see
/// [`RawFact::aliases`]): the aliases are attached to every raw fact
/// the atomizer produces from the text. This is the production
/// library's per-statement path — one statement per line, with the
/// Japanese labels of its subject and value entities as aliases.
#[allow(clippy::too_many_arguments)]
pub fn ingest_with_aliases<A: Atomizer, T: Tokenizer>(
    store: &mut Store,
    index: &mut Index,
    atomizer: &A,
    tokenizer: &T,
    source_text: &str,
    aliases: &[(String, String)],
    source_pack: &str,
    recorded_at: Day,
) -> Vec<FactId> {
    let mut raws = atomizer.atomize(source_text);
    for raw in &mut raws {
        raw.aliases = aliases.to_vec();
    }
    ingest_raw_facts(store, index, tokenizer, &raws, source_pack, recorded_at)
}

/// Ingest one titled prose source (cycle 17, SPEC §12.17): every
/// fact atomized from `source_text` carries `title` as its
/// `SourceRef::title`, and the title is also registered as an
/// alias surface for each fact (the cycle-15/16 HotpotQA ingest
/// shape, now by construction instead of by bench convention).
/// Pack serialization then prefixes each packed fact with its
/// title, charged to the budget, unless the pack config opts out
/// (`PackConfig::serialize_fact_titles`). `source_pack` remains
/// the batch id used by patch replacement; it need not equal the
/// title.
#[allow(clippy::too_many_arguments)]
pub fn ingest_with_title<A: Atomizer, T: Tokenizer>(
    store: &mut Store,
    index: &mut Index,
    atomizer: &A,
    tokenizer: &T,
    source_text: &str,
    title: &str,
    source_pack: &str,
    recorded_at: Day,
) -> Vec<FactId> {
    let mut raws = atomizer.atomize(source_text);
    for raw in &mut raws {
        raw.aliases = vec![(title.to_string(), title.to_string())];
        raw.title = Some(title.to_string());
    }
    ingest_raw_facts(store, index, tokenizer, &raws, source_pack, recorded_at)
}

/// Ingest already-atomized raw facts. The shared body of [`ingest`]
/// and [`ingest_with_aliases`].
pub fn ingest_raw_facts<T: Tokenizer>(
    store: &mut Store,
    index: &mut Index,
    tokenizer: &T,
    raws: &[RawFact],
    source_pack: &str,
    recorded_at: Day,
) -> Vec<FactId> {
    let mut ids = Vec::new();
    for raw in raws {
        let statement = normalize_text(&raw.statement, recorded_at);
        if statement.trim().is_empty() {
            continue;
        }
        let block = tokenizer.encode_fact(&statement);
        let id = fact_id_for_source(&block, source_pack, raw.title.as_deref());
        let with_spans = extract_entities_with_spans(&statement, tokenizer);
        let entity_spans: Vec<(usize, usize)> =
            with_spans.iter().map(|(_, span)| *span).collect();
        let mut entities: Vec<Entity> = with_spans.into_iter().map(|(e, _)| e).collect();
        // Alias registration (SPEC §11.6): tokenize each alias text
        // once, here at write time. The tokens join the fact's index
        // surface below, and the token ids of the entity whose
        // surface the alias names — so the gate's entity route
        // (retrieve::gate_evidence) also recognises an alias-only
        // hit as an entity hit. Matching is by exact entity surface,
        // with one fallback (cycle 4): entity extraction splits
        // names at function words ("Statue of Liberty" -> "Statue",
        // "Liberty"), so a registration naming the whole name
        // matched no entity and its alias sequence was lost to
        // whole-alias gate evidence （自由の女神像は誰が作った？
        // packed empty although its gold facts were the top
        // seeds). When no exact match exists, the alias attaches
        // to the longest extracted entity whose surface is a
        // word-boundary prefix of the registered surface — the
        // registration itself asserts that entity is in the fact,
        // extraction granularity notwithstanding. An alias matching
        // neither still contributes its tokens to the index
        // surface.
        let mut alias_tokens: Vec<TokenId> = Vec::new();
        let mut predicate_token_seqs: Vec<Vec<TokenId>> = Vec::new();
        let mut predicate_ids: Vec<String> = Vec::new();
        for (surface, alias_text) in &raw.aliases {
            let toks = tokenizer.encode_text(alias_text);
            // A registration keyed by property id (P<digits>, the
            // §11.7 sidecar convention) names the fact's relation,
            // not an entity: keep its token sequence as predicate
            // evidence for the gate, in addition to joining the
            // index surface below like every alias. The id itself
            // is kept too (cycle 4): interrogative-to-property
            // matching keys on the id, and a one-character label
            // （国 for P17) still registers its id although its
            // token sequence is a fragment and is not kept.
            if is_property_id(surface) {
                if !predicate_ids.contains(surface) {
                    predicate_ids.push(surface.clone());
                }
                if alias_text.chars().count() >= 2
                    && !toks.is_empty()
                    && !predicate_token_seqs.contains(&toks)
                {
                    predicate_token_seqs.push(toks.clone());
                }
            }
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
            if let Some(e) = attach.and_then(|i| entities.get_mut(i)) {
                for &t in &toks {
                    if !e.token_ids.contains(&t) {
                        e.token_ids.push(t);
                    }
                }
                if !toks.is_empty() && !e.alias_token_seqs.contains(&toks) {
                    e.alias_token_seqs.push(toks.clone());
                }
            }
            for &t in &toks {
                if !alias_tokens.contains(&t) {
                    alias_tokens.push(t);
                }
            }
        }
        let date_matches = find_dates(&statement, recorded_at);
        // Validity: an explicit clause stated by the source wins
        // over the statement-date rule. Its span joins the spans the
        // predicate signature abstracts away, so two values of one
        // assertion that differ only in their stated period still
        // share a signature.
        let clause = parse_validity_clause(&statement);
        let (valid_from, valid_to, validity_explicit) = match &clause {
            Some(c) => (c.valid_from, c.valid_to, true),
            None => (date_matches.first().map(|m| m.day), None, false),
        };
        let mut date_spans: Vec<(usize, usize)> =
            date_matches.iter().map(|m| (m.start, m.end)).collect();
        if let Some(c) = &clause {
            date_spans.push(c.span);
        }
        let subject = subject_key(&statement, &entities);
        let predicate = predicate_signature(&statement, &entity_spans, &date_spans);
        let kind = FactKind::Assertion;
        // Typed relation edge (SPEC §9.2), parsed before
        // supersession because the supersession rule treats
        // relation-typed facts specially (below).
        let relation = parse_relation(&statement, clause.as_ref(), &predicate_ids);

        // Auto-supersession candidates among facts already stored:
        // same subject, same predicate signature, same kind, and not
        // newer than the incoming fact. Exceptions, when both
        // facts carry a source-stated validity interval: disjoint
        // intervals never supersede each other — both are true, at
        // different times (a historical capital and the current
        // one) — and a bounded interval contained in the old fact's
        // span is an exception within it, not a successor to it
        // (a wartime capital does not supersede the open-ended
        // capital fact whose span contains it). Packing, not
        // supersession, decides which of them leads for a given
        // reference day.
        // Candidates come from the store's supersession index
        // (active facts bucketed by subject + predicate signature
        // + kind), not from a scan of every active fact: the bucket
        // is exactly the set of facts the filter below could ever
        // accept, and the filter itself is unchanged.


        // Index surface: the block's own tokens plus the alias
        // tokens registered above. The block itself is untouched —
        // aliases cost no budget and never appear in a pack.
        let mut surface_tokens = block.tokens.clone();
        for &t in &alias_tokens {
            if !surface_tokens.contains(&t) {
                surface_tokens.push(t);
            }
        }
        let mut folded_tokens: Vec<TokenId> = Vec::new();
        if crate::retrieve::surface_fold_enabled() {
            // Case-folded word forms of the statement and alias
            // texts (cycle 16; see retrieve::folded_word_tokens).
            // Entity words are excluded from statement folding:
            // entity evidence already has its own calibrated
            // route (anchor weighting with parity), and folding
            // entity names additionally gives every mentioning
            // fact a plain-score match that compresses the gold
            // band against its template band (measured cycle 16:
            // production related precision 0.987 with entity
            // folding, 0.991 without, HotpotQA both-covered
            // 31 -> 33/100). Alias texts fold whole: a registered
            // alias is an index surface, not statement evidence.
            let exclude: std::collections::HashSet<String> = entities
                .iter()
                .flat_map(|e| {
                    e.surface
                        .split(|c: char| !c.is_alphanumeric())
                        .filter(|w| !w.is_empty())
                        .map(|w| w.to_lowercase())
                        .collect::<Vec<_>>()
                })
                .collect();
            let mut folded = crate::retrieve::folded_word_tokens_excluding(
                tokenizer,
                &statement,
                &exclude,
            );
            for (_, alias_text) in &raw.aliases {
                for t in crate::retrieve::folded_word_tokens(tokenizer, alias_text) {
                    if !folded.contains(&t) {
                        folded.push(t);
                    }
                }
            }
            for t in folded {
                if !surface_tokens.contains(&t) {
                    surface_tokens.push(t);
                    folded_tokens.push(t);
                }
            }
        }

        // Word-channel identity (cycle 17): statement, title,
        // and alias texts.
        let mut fact_word_hashes = crate::fact::word_hashes(&statement);
        if let Some(title) = &raw.title {
            for h in crate::fact::word_hashes(title) {
                if !fact_word_hashes.contains(&h) {
                    fact_word_hashes.push(h);
                }
            }
        }
        for (_, alias_text) in &raw.aliases {
            for h in crate::fact::word_hashes(alias_text) {
                if !fact_word_hashes.contains(&h) {
                    fact_word_hashes.push(h);
                }
            }
        }
        let fact = Fact {
            id,
            surface_tokens,
            folded_tokens,
            word_hashes: fact_word_hashes,
            block,
            entities,
            kind,
            valid_from,
            valid_to,
            validity_explicit,
            recorded_at,
            supersedes: None,
            superseded_by: None,
            subject,
            predicate,
            predicate_token_seqs,
            predicate_ids,
            source: SourceRef {
                pack: source_pack.to_string(),
                span: raw.source_span,
                title: raw.title.clone(),
            },
            relation,
            derived_from: Vec::new(),
            derivation_depth: 0,
        };
        // Index registration is per distinct fact: a statement that
        // collapses onto an already-stored fact id (exact duplicate,
        // or the same fact arriving in a later patch) replaces the
        // old index entry cleanly so metadata updates (title/aliases/
        // word hashes) stay in sync with the store without double counting.
        let mut old_ids: Vec<FactId> = Vec::new();
        let mut superseder_id: Option<FactId> = None;
        if let (Some(subj), Some(_)) = (fact.subject.as_deref(), fact.valid_from) {
            let candidates =
                store.supersession_candidates(subj, fact.predicate.as_deref(), fact.kind);
            superseder_id = candidates
                .iter()
                .filter_map(|&cid| store.get(cid))
                .filter(|f| should_supersede_fact(f, &fact, false))
                .min_by_key(|f| (f.valid_from, f.id))
                .map(|f| f.id);
            if superseder_id.is_none() {
                old_ids = candidates
                    .iter()
                    .filter_map(|&cid| store.get(cid))
                    .filter(|f| should_supersede_fact(&fact, f, true))
                    .map(|f| f.id)
                    .collect();
                old_ids.sort_unstable();
            }
        }
        if let Some(existing) = store.get(id).cloned() {
            index.remove(&existing);
        }
        index.add(&fact);
        store.insert(fact);
        if let Some(sup_id) = superseder_id {
            // Reverse-order date ingestion: an already-stored newer fact
            // supersedes the incoming older fact immediately.
            store.apply_supersession(sup_id, id);
        } else {
            for old_id in &old_ids {
                store.apply_supersession(id, *old_id);
            }
            // Write-time derivation (SPEC §9.3): conclusions through a
            // premise this fact just superseded are retracted, then
            // this fact's own conclusions are materialized — in the
            // same ingest step, so no query ever sees a derived fact
            // standing on a dead premise.
            if !old_ids.is_empty() {
                let dead: std::collections::HashSet<FactId> = old_ids.iter().copied().collect();
                crate::derive::retract_derived(store, index, &dead);
            }
            crate::derive::derive_from(store, index, tokenizer, id, recorded_at);
        }
        ids.push(id);
    }
    ids
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atomize::SentenceAtomizer;
    use crate::resolve::days_from_civil;
    use crate::tokenizer::NaiveTokenizer;

    #[test]
    fn ingest_fills_entities_and_valid_from() {
        let mut store = Store::new();
        let mut index = Index::new();
        let tok = NaiveTokenizer;
        let base = days_from_civil(2026, 12, 9);
        let ids = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith joined the lab on 2026-12-01.",
            "pack-x",
            base,
        );
        assert_eq!(ids.len(), 1);
        let f = store.get(ids[0]).unwrap();
        assert_eq!(f.valid_from, Some(days_from_civil(2026, 12, 1)));
        assert!(!f.entities.is_empty());
        assert_eq!(f.subject.as_deref(), Some("Alice Smith"));
    }

    #[test]
    fn auto_supersession_on_same_subject_and_kind() {
        let mut store = Store::new();
        let mut index = Index::new();
        let tok = NaiveTokenizer;
        let base = days_from_civil(2026, 12, 9);
        let first = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith works in Kyoto since 2026-01-05.",
            "pack-a",
            base,
        )[0];
        let second = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith works in Osaka since 2026-06-01.",
            "pack-b",
            base,
        )[0];
        assert_eq!(
            store.get(first).unwrap().superseded_by,
            Some(second),
            "older fact on the same subject must be superseded"
        );
        assert_eq!(store.get(second).unwrap().supersedes, Some(first));
        // The old fact's validity ends where the new one begins.
        assert_eq!(
            store.get(first).unwrap().valid_to,
            Some(days_from_civil(2026, 6, 1))
        );
    }

    #[test]
    fn auto_supersession_with_one_word_sentence_initial_name() {
        // Regression: a one-word sentence-initial name must surface
        // as the subject entity, so two dated facts about the same
        // person share a subject key and supersede. (Previously the
        // name was missed and each fact keyed on its city instead.)
        let mut store = Store::new();
        let mut index = Index::new();
        let tok = NaiveTokenizer;
        let base = days_from_civil(2026, 12, 9);
        let first = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Aria works in Kyoto since 2026-01-05.",
            "pack-a",
            base,
        )[0];
        let second = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Aria works in Osaka since 2026-06-01.",
            "pack-b",
            base,
        )[0];
        assert_eq!(store.get(first).unwrap().subject.as_deref(), Some("Aria"));
        assert_eq!(store.get(second).unwrap().subject.as_deref(), Some("Aria"));
        assert_eq!(store.get(first).unwrap().superseded_by, Some(second));
    }

    #[test]
    fn predicate_signature_distinguishes_frames() {
        let tok = NaiveTokenizer;
        let sig = |s: &str| {
            let spans: Vec<(usize, usize)> = extract_entities_with_spans(s, &tok)
                .iter()
                .map(|(_, sp)| *sp)
                .collect();
            let dates: Vec<(usize, usize)> = find_dates(s, 0)
                .iter()
                .map(|m| (m.start, m.end))
                .collect();
            predicate_signature(s, &spans, &dates)
        };
        assert_eq!(
            sig("Albert Einstein was born on 1879-03-14.").as_deref(),
            Some("was born on")
        );
        assert_eq!(
            sig("Albert Einstein died on 1955-04-18.").as_deref(),
            Some("died on")
        );
        // Same frame, different values and dates: one signature.
        assert_eq!(
            sig("Alice Smith works in Kyoto since 2026-01-05.").as_deref(),
            Some("works in since")
        );
        assert_eq!(
            sig("Alice Smith works in Osaka since 2026-06-01.").as_deref(),
            Some("works in since")
        );
    }

    #[test]
    fn no_supersession_across_predicates() {
        // Regression (production batch 1, SPEC §11.4): the birth-date
        // fact was superseded by the same subject's death-date fact
        // because the supersession key contained no predicate, and
        // the birth date vanished from every pack.
        let mut store = Store::new();
        let mut index = Index::new();
        let tok = NaiveTokenizer;
        let base = days_from_civil(2026, 12, 9);
        let born = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Albert Einstein was born on 1879-03-14.",
            "pack-a",
            base,
        )[0];
        let died = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Albert Einstein died on 1955-04-18.",
            "pack-b",
            base,
        )[0];
        assert_eq!(store.get(born).unwrap().superseded_by, None);
        assert_eq!(store.get(died).unwrap().supersedes, None);
        assert_eq!(store.get(born).unwrap().predicate.as_deref(), Some("was born on"));
        assert_eq!(store.get(died).unwrap().predicate.as_deref(), Some("died on"));
    }

    #[test]
    fn supersession_same_predicate_newer_date_still_fires() {
        // Legitimate supersession is unchanged: same subject, same
        // predicate, newer valid_from replaces the older value.
        let mut store = Store::new();
        let mut index = Index::new();
        let tok = NaiveTokenizer;
        let base = days_from_civil(2026, 12, 9);
        let first = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Albert Einstein was born on 1879-03-14.",
            "pack-a",
            base,
        )[0];
        let second = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Albert Einstein was born on 1880-01-01.",
            "pack-b",
            base,
        )[0];
        assert_eq!(store.get(first).unwrap().superseded_by, Some(second));
        assert_eq!(store.get(second).unwrap().supersedes, Some(first));
    }

    #[test]
    fn remove_patch_deletes_batch_and_cleans_index() {
        let mut store = Store::new();
        let mut index = Index::new();
        let tok = NaiveTokenizer;
        let a = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith likes tea.",
            "patch-a",
            0,
        )[0];
        let b = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Bob Jones likes coffee.",
            "patch-b",
            0,
        )[0];
        assert_eq!(store.len(), 2);
        let removed = remove_patch(&mut store, &mut index, "patch-a", &tok, 0);
        assert_eq!(removed, 1);
        assert!(store.get(a).is_none());
        assert!(store.get(b).is_some());
        assert_eq!(index.doc_count, 1);
        // The removed fact's tokens no longer produce candidates.
        let q = tok.encode_text("tea");
        assert!(crate::retrieve::retrieve(&index, &store, &q, 8).is_empty());
        // Removing an absent patch is a no-op.
        assert_eq!(remove_patch(&mut store, &mut index, "patch-a", &tok, 0), 0);
    }

    #[test]
    fn remove_patch_clears_cross_patch_supersession_links() {
        let tok = NaiveTokenizer;
        let base = days_from_civil(2026, 12, 9);
        // Case 1: remove the superseded (old) patch — the surviving
        // fact's `supersedes` link must not dangle.
        let mut store = Store::new();
        let mut index = Index::new();
        let old = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith works in Kyoto since 2026-01-05.",
            "patch-a",
            base,
        )[0];
        let new = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith works in Osaka since 2026-06-01.",
            "patch-b",
            base,
        )[0];
        assert_eq!(store.get(old).unwrap().superseded_by, Some(new));
        remove_patch(&mut store, &mut index, "patch-a", &tok, 0);
        let survivor = store.get(new).unwrap();
        assert_eq!(survivor.supersedes, None);
        assert_eq!(survivor.superseded_by, None);

        // Case 2: remove the superseding (new) patch — the old fact
        // becomes active again, with its validity end cleared.
        let mut store = Store::new();
        let mut index = Index::new();
        let old = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith works in Kyoto since 2026-01-05.",
            "patch-a",
            base,
        )[0];
        let _new = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith works in Osaka since 2026-06-01.",
            "patch-b",
            base,
        )[0];
        assert!(store.get(old).unwrap().superseded_by.is_some());
        remove_patch(&mut store, &mut index, "patch-b", &tok, base);
        let restored = store.get(old).unwrap();
        assert_eq!(restored.superseded_by, None);
        assert_eq!(restored.valid_to, None);
    }

    #[test]
    fn validity_clause_parses_all_forms() {
        // Inputs are post-normalization text: full dates appear in
        // the canonical "YYYY, Mon D" form.
        let c = parse_validity_clause("The capital of France is Vichy (from 1940, Jul 10 to 1944, Aug 25).")
            .unwrap();
        assert_eq!(c.valid_from, Some(days_from_civil(1940, 7, 10)));
        assert_eq!(c.valid_to, Some(days_from_civil(1944, 8, 25)));
        // Year precision: the whole year, start to its first day,
        // end to its last.
        let c = parse_validity_clause("The capital of France is Vichy (from 1940 to 1944).").unwrap();
        assert_eq!(c.valid_from, Some(days_from_civil(1940, 1, 1)));
        assert_eq!(c.valid_to, Some(days_from_civil(1944, 12, 31)));
        // Month precision.
        let c = parse_validity_clause("X is Y (from 1940-07 to 1944-08).").unwrap();
        assert_eq!(c.valid_from, Some(days_from_civil(1940, 7, 1)));
        assert_eq!(c.valid_to, Some(days_from_civil(1944, 8, 31)));
        // Open-ended, open-started, and point forms.
        let c = parse_validity_clause("X is Y (from 1945).").unwrap();
        assert_eq!(c.valid_from, Some(days_from_civil(1945, 1, 1)));
        assert_eq!(c.valid_to, None);
        let c = parse_validity_clause("X is Y (until 1944).").unwrap();
        assert_eq!(c.valid_from, None);
        assert_eq!(c.valid_to, Some(days_from_civil(1944, 12, 31)));
        let c = parse_validity_clause("X is Y (on 1889, May 6).").unwrap();
        assert_eq!(c.valid_from, Some(days_from_civil(1889, 5, 6)));
        assert_eq!(c.valid_to, Some(days_from_civil(1889, 5, 6)));
        // Not clauses: label parentheticals and plain statements.
        assert_eq!(parse_validity_clause("X is a Y (from the film)."), None);
        assert_eq!(parse_validity_clause("X is a Y (US state)."), None);
        assert_eq!(parse_validity_clause("X is a Y."), None);
        assert_eq!(parse_validity_clause("X is Y (from 1940 to 1939)."), None);
    }

    #[test]
    fn validity_clause_sets_interval_and_stays_out_of_signature() {
        let mut store = Store::new();
        let mut index = Index::new();
        let tok = NaiveTokenizer;
        let base = days_from_civil(2026, 12, 9);
        let id = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "The capital of France is Paris (from 1945).",
            "pack-a",
            base,
        )[0];
        let f = store.get(id).unwrap();
        assert_eq!(f.valid_from, Some(days_from_civil(1945, 1, 1)));
        assert_eq!(f.valid_to, None);
        assert!(f.validity_explicit);
        // The clause's words are not part of the assertion's frame.
        assert_eq!(f.predicate.as_deref(), Some("the capital of is"));
    }

    #[test]
    fn disjoint_explicit_intervals_never_supersede() {
        // The production capital case (SPEC §11.6): a historical
        // capital and the current one are both true at different
        // times. Neither may supersede the other.
        let mut store = Store::new();
        let mut index = Index::new();
        let tok = NaiveTokenizer;
        let base = days_from_civil(2026, 12, 9);
        let vichy = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "The capital of France is Vichy (from 1940 to 1944).",
            "pack-a",
            base,
        )[0];
        let paris = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "The capital of France is Paris (from 1945).",
            "pack-a",
            base,
        )[0];
        assert_eq!(store.get(vichy).unwrap().superseded_by, None);
        assert_eq!(store.get(paris).unwrap().superseded_by, None);
        assert_eq!(
            store.get(vichy).unwrap().valid_to,
            Some(days_from_civil(1944, 12, 31))
        );
        assert_eq!(store.active_facts().count(), 2);
    }

    #[test]
    fn contained_exception_does_not_supersede_open_span() {
        // The production Paris case (SPEC §11.6): the current
        // capital's claim is open-ended from 1789; a bounded wartime
        // capital inside that span is an exception, not a
        // successor, and must not supersede it.
        let mut store = Store::new();
        let mut index = Index::new();
        let tok = NaiveTokenizer;
        let base = days_from_civil(2026, 12, 9);
        let paris = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "The capital of France is Paris (from 1789-10-05).",
            "pack-a",
            base,
        )[0];
        let algiers = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "The capital of France is Algiers (from 1942 to 1944).",
            "pack-a",
            base,
        )[0];
        assert_eq!(store.get(paris).unwrap().superseded_by, None);
        assert_eq!(store.get(algiers).unwrap().superseded_by, None);
        // But an open-ended successor still supersedes an
        // open-ended predecessor (ordinary succession).
        let paris58 = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "The capital of France is Paris (from 1958).",
            "pack-a",
            base,
        )[0];
        assert_eq!(store.get(paris).unwrap().superseded_by, Some(paris58));
        // The bounded exception is untouched by that succession.
        assert_eq!(store.get(algiers).unwrap().superseded_by, None);
    }

    #[test]
    fn overlapping_explicit_intervals_still_supersede() {
        // The guard is only about disjoint intervals: overlapping
        // explicit intervals keep the ordinary succession rule, and
        // supersession does not overwrite the explicit end.
        let mut store = Store::new();
        let mut index = Index::new();
        let tok = NaiveTokenizer;
        let base = days_from_civil(2026, 12, 9);
        let kyoto = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith works in Kyoto (from 2020 to 2030).",
            "pack-a",
            base,
        )[0];
        let osaka = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith works in Osaka (from 2025).",
            "pack-a",
            base,
        )[0];
        assert_eq!(store.get(kyoto).unwrap().superseded_by, Some(osaka));
        assert_eq!(
            store.get(kyoto).unwrap().valid_to,
            Some(days_from_civil(2030, 12, 31)),
            "the explicit end stated by the source survives supersession"
        );
    }

    #[test]
    fn remove_patch_restores_explicit_valid_to() {
        // Removing the superseding patch reactivates the old fact;
        // its source-stated interval end must come back with it,
        // not the open end a supersession-cleared fact gets.
        let mut store = Store::new();
        let mut index = Index::new();
        let tok = NaiveTokenizer;
        let base = days_from_civil(2026, 12, 9);
        let kyoto = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith works in Kyoto (from 2020 to 2030).",
            "patch-a",
            base,
        )[0];
        let _osaka = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith works in Osaka (from 2025).",
            "patch-b",
            base,
        )[0];
        assert!(store.get(kyoto).unwrap().superseded_by.is_some());
        remove_patch(&mut store, &mut index, "patch-b", &tok, base);
        let restored = store.get(kyoto).unwrap();
        assert_eq!(restored.superseded_by, None);
        assert_eq!(
            restored.valid_to,
            Some(days_from_civil(2030, 12, 31)),
            "the explicit end is the source's, not the supersession's"
        );
    }

    #[test]
    fn no_auto_supersession_without_dates() {
        let mut store = Store::new();
        let mut index = Index::new();
        let tok = NaiveTokenizer;
        let a = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith likes tea.",
            "pack-a",
            0,
        )[0];
        let b = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith likes coffee.",
            "pack-b",
            0,
        )[0];
        assert_eq!(store.get(a).unwrap().superseded_by, None);
        assert_eq!(store.get(b).unwrap().superseded_by, None);
    }

    #[test]
    fn older_update_does_not_supersede_newer_fact() {
        let mut store = Store::new();
        let mut index = Index::new();
        let tok = NaiveTokenizer;
        let base = days_from_civil(2026, 12, 9);
        let newer = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith works in Osaka since 2026-06-01.",
            "pack-a",
            base,
        )[0];
        let _older = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith works in Kyoto since 2026-01-05.",
            "pack-b",
            base,
        )[0];
        assert_eq!(store.get(newer).unwrap().superseded_by, None);
    }

    #[test]
    fn supersession_candidates_track_activity() {
        // The candidate index must mirror the active set exactly:
        // superseded facts leave it, and a fact whose superseder
        // is removed with its patch rejoins it.
        let mut store = Store::new();
        let mut index = Index::new();
        let tok = NaiveTokenizer;
        let base = days_from_civil(2026, 12, 9);
        let kyoto = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith works in Kyoto since 2026-01-05.",
            "patch-a",
            base,
        )[0];
        let f = store.get(kyoto).unwrap();
        let cands = store.supersession_candidates(
            f.subject.as_deref().unwrap(),
            f.predicate.as_deref(),
            f.kind,
        );
        assert_eq!(cands, vec![kyoto]);

        let osaka = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith works in Osaka since 2026-06-01.",
            "patch-b",
            base,
        )[0];
        let f = store.get(osaka).unwrap();
        let cands = store.supersession_candidates(
            f.subject.as_deref().unwrap(),
            f.predicate.as_deref(),
            f.kind,
        );
        assert_eq!(cands, vec![osaka], "the superseded fact leaves the bucket");

        remove_patch(&mut store, &mut index, "patch-b", &tok, base);
        let f = store.get(kyoto).unwrap();
        let cands = store.supersession_candidates(
            f.subject.as_deref().unwrap(),
            f.predicate.as_deref(),
            f.kind,
        );
        assert_eq!(cands, vec![kyoto], "reactivation rejoins the bucket");

        // A different predicate or subject never shares a bucket.
        assert!(store
            .supersession_candidates("Alice Smith", Some("died on"), FactKind::Assertion)
            .is_empty());
        assert!(store
            .supersession_candidates("Bob Jones", Some("works in since"), FactKind::Assertion)
            .is_empty());
    }

    #[test]
    fn aliases_join_index_surface_and_entity_tokens() {
        // Write-time alias registration (SPEC §11.6): the alias's
        // tokens are retrievable and land in the named entity's
        // token ids, while the fact's block (and therefore its id
        // and budget cost) is untouched.
        let mut store = Store::new();
        let mut index = Index::new();
        let tok = NaiveTokenizer;
        // Fillers: with a one-fact store the alias token's surprisal
        // is log2(1/1) = 0 and retrieval filters it out; the token
        // must be rare in a larger store, as it is in production.
        for i in 0..10 {
            ingest(
                &mut store,
                &mut index,
                &SentenceAtomizer,
                &tok,
                &format!("filler{i} mentions topic{i} and subject{i}"),
                "filler",
                0,
            );
        }
        let aliases = vec![
            ("Odisha".to_string(), "オディシャ".to_string()),
            ("Bhubaneswar".to_string(), "ブバネーシュワル".to_string()),
        ];
        let id = ingest_with_aliases(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "The capital of Odisha is Bhubaneswar.",
            &aliases,
            "pack-a",
            0,
        )[0];
        let f = store.get(id).unwrap();
        let alias_tok = tok.encode_text("オディシャ")[0];
        assert!(f.surface_tokens.contains(&alias_tok));
        assert!(!f.block.tokens.contains(&alias_tok));
        let odisha = f
            .entities
            .iter()
            .find(|e| e.surface == "Odisha")
            .expect("Odisha entity extracted");
        assert!(odisha.token_ids.contains(&alias_tok));
        // Retrieval by the alias alone finds the fact.
        let q = tok.encode_text("オディシャ");
        let hits = crate::retrieve::retrieve(&index, &store, &q, 8);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].0, id);
        // The same statement without aliases is not found that way.
        let mut store2 = Store::new();
        let mut index2 = Index::new();
        ingest(
            &mut store2,
            &mut index2,
            &SentenceAtomizer,
            &tok,
            "The capital of Odisha is Bhubaneswar.",
            "pack-a",
            0,
        );
        assert!(crate::retrieve::retrieve(&index2, &store2, &q, 8).is_empty());
    }

    #[test]
    fn japanese_query_packs_english_fact_only_with_aliases_o200k() {
        // Regression (production library, SPEC §11.6): the UI query
        // 「オディシャ州の首都は？」 against the English fact "The
        // capital of Odisha is Bhubaneswar." produced an empty pack
        // — no shared tokens at all. With the entity's Japanese
        // label registered as an alias at write time, the same query
        // packs the fact under the default gate.
        use crate::pack::{pack, PackConfig};
        use crate::tokenizer::O200kTokenizer;
        let tok = O200kTokenizer::new();
        let build = |with_aliases: bool| {
            let mut store = Store::new();
            let mut index = Index::new();
            // Fillers make generic English words genuinely generic,
            // as in the pack gate tests.
            for i in 0..40 {
                ingest(
                    &mut store,
                    &mut index,
                    &SentenceAtomizer,
                    &tok,
                    &format!(
                        "the topic{i} and the summary{i} cover the agenda{i} and the minutes{i}"
                    ),
                    "filler",
                    0,
                );
            }
            let aliases = vec![
                ("Odisha".to_string(), "オディシャ".to_string()),
                ("Bhubaneswar".to_string(), "ブバネーシュワル".to_string()),
            ];
            let id = if with_aliases {
                ingest_with_aliases(
                    &mut store,
                    &mut index,
                    &SentenceAtomizer,
                    &tok,
                    "The capital of Odisha is Bhubaneswar.",
                    &aliases,
                    "wikidata",
                    0,
                )[0]
            } else {
                ingest(
                    &mut store,
                    &mut index,
                    &SentenceAtomizer,
                    &tok,
                    "The capital of Odisha is Bhubaneswar.",
                    "wikidata",
                    0,
                )[0]
            };
            (store, index, id)
        };
        let q = tok.encode_text("オディシャ州の首都は？");

        let (store, index, _) = build(false);
        let scored = crate::retrieve::retrieve(&index, &store, &q, 64);
        let p = pack(&store, &index, &tok, &q, &scored, &PackConfig::default());
        assert!(
            p.facts.is_empty(),
            "without aliases the Japanese query must not pack the English fact"
        );

        let (store, index, id) = build(true);
        let scored = crate::retrieve::retrieve(&index, &store, &q, 64);
        let p = pack(&store, &index, &tok, &q, &scored, &PackConfig::default());
        assert_eq!(p.facts, vec![id]);
    }

    #[test]
    fn remove_patch_middle_patch_re_supersedes_reactivated_old_fact() {
        let mut store = Store::new();
        let mut index = Index::new();
        let tok = NaiveTokenizer;
        let base = days_from_civil(2025, 1, 1);

        let id1 = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith works in Kyoto since 2020-01-01.",
            "patch-1",
            base,
        )[0];
        let id2 = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith works in Osaka since 2022-01-01.",
            "patch-2",
            base,
        )[0];
        let id3 = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith works in Tokyo since 2024-01-01.",
            "patch-3",
            base,
        )[0];
        assert_eq!(store.get(id1).unwrap().superseded_by, Some(id2));
        assert_eq!(store.get(id2).unwrap().superseded_by, Some(id3));

        // Removing middle patch-2 must re-supersede reactivated id1 under surviving id3.
        let removed = remove_patch(&mut store, &mut index, "patch-2", &tok, base);
        assert_eq!(removed, 1);
        assert_eq!(store.get(id1).unwrap().superseded_by, Some(id3));
        assert_eq!(
            store.get(id1).unwrap().valid_to,
            Some(days_from_civil(2024, 1, 1))
        );
        assert_eq!(store.get(id3).unwrap().superseded_by, None);
        assert_eq!(store.active_facts().count(), 1);
    }

    #[test]
    fn remove_patch_preserves_multi_patch_derived_fact_with_surviving_provenance() {
        let mut store = Store::new();
        let mut index = Index::new();
        let tok = crate::tokenizer::O200kTokenizer::new();
        let base = days_from_civil(2025, 1, 1);

        // Two distinct derivation paths for "Alice Smith was born in Japan."
        // Path 1: patch-a ("Alice Smith was born in Shibuya.") + patch-a ("Shibuya is located in Japan.")
        // Path 2: patch-b ("Shibuya is located in Tokyo.") + patch-b ("Tokyo is located in Japan.")
        ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith was born in Shibuya.",
            "patch-base",
            base,
        );
        ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Shibuya is located in Japan.",
            "patch-a",
            base,
        );
        ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Shibuya is located in Tokyo. Tokyo is located in Japan.",
            "patch-b",
            base,
        );

        let has_derived = |s: &Store| {
            s.active_facts()
                .any(|f| !f.derived_from.is_empty() && tok.decode(&f.block.tokens) == "Alice Smith was born in Japan.")
        };
        assert!(has_derived(&store));

        // Removing patch-a must NOT directly delete the derived fact even if its
        // `source.pack` was "patch-a", because patch-b still grounds it.
        remove_patch(&mut store, &mut index, "patch-a", &tok, base);
        assert!(
            has_derived(&store),
            "derived fact grounded by surviving patch-b must remain active after removing patch-a"
        );
    }

    #[test]
    fn identical_statements_across_packs_and_titles_do_not_collide() {
        let mut store = Store::new();
        let mut index = Index::new();
        let tok = NaiveTokenizer;
        let base = days_from_civil(2025, 1, 1);

        let a = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Water boils at 100 degrees Celsius.",
            "pack-a",
            base,
        )[0];
        let b = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Water boils at 100 degrees Celsius.",
            "pack-b",
            base,
        )[0];
        assert_ne!(a, b, "distinct packs must not collide on identical statements");
        assert_eq!(store.len(), 2);

        remove_patch(&mut store, &mut index, "pack-b", &tok, base);
        assert!(store.get(a).is_some());
        assert!(store.get(b).is_none());

        let t1 = ingest_with_title(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "It was founded in 1998.",
            "Company Alpha",
            "pack-shared",
            base,
        )[0];
        let t2 = ingest_with_title(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "It was founded in 1998.",
            "Company Beta",
            "pack-shared",
            base,
        )[0];
        assert_ne!(t1, t2, "distinct article titles must not collide");
        assert_eq!(
            store.get(t1).unwrap().source.title.as_deref(),
            Some("Company Alpha")
        );
        assert_eq!(
            store.get(t2).unwrap().source.title.as_deref(),
            Some("Company Beta")
        );
    }

    #[test]
    fn reverse_order_date_ingestion_supersedes_older_incoming_fact() {
        let mut store = Store::new();
        let mut index = Index::new();
        let tok = NaiveTokenizer;
        let base = days_from_civil(2025, 1, 1);

        let newer = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith works in Tokyo since 2024-01-01.",
            "patch-new",
            base,
        )[0];
        let older = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith works in Kyoto since 2020-01-01.",
            "patch-old",
            base,
        )[0];

        assert_eq!(store.get(older).unwrap().superseded_by, Some(newer));
        assert_eq!(
            store.get(older).unwrap().valid_to,
            Some(days_from_civil(2024, 1, 1))
        );
        assert_eq!(store.get(newer).unwrap().superseded_by, None);
        assert_eq!(store.active_facts().count(), 1);
    }

    #[test]
    fn explicit_closed_interval_guard_protects_against_implicit_newer_fact() {
        let mut store = Store::new();
        let mut index = Index::new();
        let tok = NaiveTokenizer;
        let base = days_from_civil(2025, 1, 1);

        // Explicit closed interval [2020, 2022]
        let hist = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith works in Kyoto (from 2020 to 2022).",
            "patch-hist",
            base,
        )[0];
        // Implicit statement-date fact (2024, validity_explicit = false)
        let curr = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Alice Smith works in Tokyo on 2024-01-01.",
            "patch-curr",
            base,
        )[0];

        assert!(store.get(hist).unwrap().validity_explicit);
        assert!(!store.get(curr).unwrap().validity_explicit);
        assert_eq!(
            store.get(hist).unwrap().superseded_by,
            None,
            "disjoint explicit closed interval must not be superseded by implicit newer fact"
        );
        assert_eq!(store.get(curr).unwrap().superseded_by, None);
    }
}

pub mod biba_manifest;
pub mod ingest_gate;
pub mod corroborate;
