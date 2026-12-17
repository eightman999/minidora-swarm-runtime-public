//! Submodular saturation packing under an exact token budget.
//!
//! Greedy marginal-gain packing: at each step, take the fact with the
//! best gain per token, where gain is discounted by a saturation factor
//! for each fact already taken from the same source pack. The budget is
//! accounted in exact tokens (block length + 1 delimiter token), never
//! estimated.

use crate::fact::{Day, Fact, FactId, RelationKind, TokenId};

/// Whether a derived fact is an emergence-algebra conclusion
/// (cycle 18, §12.18): its edge is an algebra kind, or it is the
/// terminal cannot-be-satisfied conclusion. Place-propagation
/// and §9.6 composition conclusions are excluded — exempting
/// those from the pack floors was measured to grow production
/// person packs (+6% average tokens) with no gold change, while
/// algebra conclusions are the ones the floors cut behind their
/// own premises.
fn is_algebra_derived(fact: &Fact) -> bool {
    if fact.derived_from.is_empty() {
        return false;
    }
    match &fact.relation {
        Some(rel) => matches!(
            rel.kind,
            RelationKind::SubclassOf
                | RelationKind::PartOf
                | RelationKind::DependsOn
                | RelationKind::Requires
                | RelationKind::Before
                | RelationKind::Comparative
                | RelationKind::UniversalIsA
                | RelationKind::NoIsA
        ),
        None => fact
            .predicate
            .as_deref()
            .is_some_and(|p| p.starts_with("cannot be satisfied")),
    }
}
use crate::index::Index;
use crate::retrieve::{
    contains_at_word_boundary, contains_sequence, content_query_tokens, gate_evidence,
};
use crate::store::Store;
use crate::tokenizer::Tokenizer;

/// Default relevance-gate threshold on a candidate's content score
/// (SPEC §8).
///
/// Calibration (measured 2026-12-10, `examples/score_distribution.rs`,
/// naive tokenizer): on the probe corpus (1,219 facts) relevant queries
/// score at least 5.86 at the top (worst case: a paraphrased query
/// sharing only the entity token), while generic-token-only queries
/// score 0.55–9.33 (median 2.90, the top case being function-word-only); on the 56-fact coding corpus of
/// `examples/repack_demo.rs`, relevant repack queries score at least
/// 9.62 and an unrelated state text scores 0.14. 3.0 sits above the
/// measured weak band and below every measured relevant minimum.
///
/// Production recalibration (same day, `examples/production_gate.rs`,
/// o200k, batch-1 Wikidata store, 5,832 active facts): relevant
/// queries' top content scores are 8.06–14.81 (median 12.96), so 3.0
/// keeps a wide margin on real data too. The batch-1 gate failures
/// were not threshold failures: unrelated queries reached ranking
/// scores of 10.27–14.22 — above every relevant minimum — through
/// single rare tokens (" I" at 11.66; the content token "good" at
/// 12.59). No threshold separates those from relevant hits, which is
/// why the gate also requires the evidence condition (at least two
/// shared content tokens, or a shared entity token; see
/// `PackConfig::min_top_score`). With it, unrelated packs leaked
/// 0/10 on the production store. The threshold remains a parameter —
/// recalibrate per store, especially for very small stores, where
/// the surprisal ceiling log2(N) compresses the whole scale.
pub const DEFAULT_MIN_TOP_SCORE: f64 = 3.0;

/// Default relative score floor (see `PackConfig::min_relative_score`):
/// 0.55 of the top candidate score. At 0.6 the coding bench's
/// fix-fold-order repack collapsed to its single top fact (the
/// argument-order gold fact fell under the floor); at 0.55 both
/// measured surfaces keep their gold facts while the template /
/// distractor bands are cut, and a specific-entity bridge fact
/// (discount 0.65 × specificity) still clears it. Calibration
/// in SPEC §12.5.
pub const DEFAULT_MIN_RELATIVE_SCORE: f64 = 0.55;

/// Default per-entity saturation (see
/// `PackConfig::entity_saturation`): 0.98, calibrated in cycle 4
/// (SPEC §12.7) with the marginal-gain floor at
/// [`DEFAULT_MIN_RELATIVE_SCORE`] and the predicate-evidence
/// exemption on. The knee is the probe's paraphrased section,
/// where the gold fact is an indistinguishable member of a
/// 22-fact same-entity band: at 0.98 the band's last facts still
/// clear the marginal floor (0.98^21 ≈ 0.65 > 0.55) and recall
/// is unchanged (1.000 at budgets 250/500); at 0.97 they fall
/// under it (0.97^21 ≈ 0.53) and recall drops to 0.958. A hard
/// per-entity cap was measured and rejected on the same
/// evidence (cap 12: paraphrased recall 0.729, production gold
/// 15/16 -> 9/16 without the exemption).
pub const DEFAULT_ENTITY_SATURATION: f64 = 0.98;

/// Default stage-boundary reserve fraction / floor ratio
/// (cycle 9, SPEC §12.9; swept on the coding bench's recorded
/// stage-2 jobs before adoption — see the SPEC table).
pub const DEFAULT_NEXT_TASK_RESERVE_FRACTION: f64 = 0.20;
pub const DEFAULT_NEXT_TASK_RESERVE_FLOOR_RATIO: f64 = 0.50;

/// Default anchor-band retention floor ratio (cycle 12, SPEC
/// §12.12): swept on the cycle-11 recorded jobs — gold
/// presence is full on the plateau 0.31-0.37, distractor
/// facts rise below it (23 at 0.30 vs 14 at 0.35) and the
/// qv_read retry band (0.379x top) falls out at 0.38. 0.35
/// sits inside the plateau with margin on both sides.
pub const DEFAULT_ANCHOR_RETENTION_FLOOR_RATIO: f64 = 0.35;

/// Default shape-fact retention floor ratio (cycle 14, SPEC
/// §12.14): swept on the 70 recorded repack jobs — shape-fact
/// presence is full on the plateau at or below 0.25 (73/98,
/// every miss an anchor the artefact had not named yet) and
/// falls off above it (71/98 at 0.28, 65/98 at 0.30, 64/98 at
/// 0.35, where the pair fact still returns on retries but
/// other shape facts drop). 0.20 sits inside the plateau,
/// byte-identical packs to 0.25 on the sweep population,
/// with margin from the cliff and from zero.
pub const DEFAULT_ANCHOR_SHAPE_RETENTION_FLOOR_RATIO: f64 = 0.20;

/// Default pack gain length exponent (cycle 16, SPEC §12.16):
/// greedy ratio is `gain / cost^alpha`. alpha=1 is gain-per-token,
/// which measured on the HotpotQA corpus prefers short fragments
/// over long supporting sentences (floors-off both-covered
/// 16/100 at alpha=1, 29/100 at alpha=0.25, 23/100 at alpha=0).
/// 0.25 is the sweep optimum and is internal-equivalent: probe,
/// production gold/precision, Japanese gold/leak and two-hop
/// headlines unchanged, coding pack fact sets identical 70/70
/// (order only). `BABELEA_GAIN_ALPHA=<f>` overrides it in `pack`
/// for same-binary before/after measurement (1.0 reproduces
/// pre-cycle-16 packing).
pub const DEFAULT_GAIN_LENGTH_EXPONENT: f64 = 0.25;

/// Default prose-regime floor (cycle 16, SPEC §12.16): when the
/// median fact length among the top-64 candidates reaches this
/// many tokens, the relative/marginal floors drop to
/// [`DEFAULT_PROSE_FLOOR_RATIO`]. The 0.55 floor is calibrated
/// on atomic typed statements, whose score distribution has a
/// gold band separated from a template band; prose sentences
/// score continuously and the second supporting sentence sits
/// at a median 0.32 of the top score, so the typed floor cuts
/// it. Measured median top-64 fact lengths: HotpotQA prose 31
/// (min 16 over 700 packs), coding spec 20, production 10,
/// Japanese 10, two-hop 11.5, probe 5.5 — 22 separates the
/// prose regime from every internal surface's median, and at
/// ratio 0.35 HotpotQA both-covered rises 34 -> 42/100 @250
/// with every internal headline unchanged. A per-fact long
/// floor was measured and rejected (production related
/// precision 0.990 -> 0.883: derived facts are long too).
/// `BABELEA_FLOOR_REGIME_LEN=0` disables it for same-binary
/// before/after measurement.
pub const DEFAULT_PROSE_FLOOR_MEDIAN_LEN: usize = 22;
pub const DEFAULT_PROSE_FLOOR_RATIO: f64 = 0.35;

/// Prose-regime predicate saturation floor (cycle 20,
/// SPEC §12.20): in the prose regime the effective saturation
/// is at least a floor ramping 0.7 -> this over
/// `retrieve::store_scale_ramp`, instead of the typed default
/// 0.7 at every scale. A prose fact's predicate signature is
/// its sentence frame words, not a registered relation, so
/// per-signature saturation discounts supporting sentences
/// that happen to share frame words with an already-packed
/// fact — the typed band-cutting rule has no band to cut
/// here. Swept pack-level (0.55/0.7/0.85/1.0 on HotpotQA
/// small+large): at large, 0.85 alone moved both-covered
/// 14/31/47 -> 13/32/48 (100/250/500); combined with the
/// gamma rule it reaches 13/33/51 in the sweep; at
/// small it cost 20/46/64 -> 18/46/66, which the scale ramp
/// avoids. Typed surfaces keep the configured saturation by
/// construction. `BABELEA_PROSE_SATURATION=<f>` overrides the
/// ramp with a fixed floor (0.7 reproduces the pre-cycle-20
/// rule).
pub const DEFAULT_PROSE_SATURATION: f64 = 0.85;

fn prose_saturation(store_len: usize) -> f64 {
    use std::sync::OnceLock;
    static SAT: OnceLock<Option<f64>> = OnceLock::new();
    let fixed = *SAT.get_or_init(|| {
        std::env::var("BABELEA_PROSE_SATURATION")
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
    });
    fixed.unwrap_or(
        0.7 + (DEFAULT_PROSE_SATURATION - 0.7)
            * crate::retrieve::store_scale_ramp(store_len),
    )
}

#[derive(Clone, Copy, Debug)]
pub struct PackConfig {
    /// Hard token budget for the serialized pack.
    pub budget_tokens: usize,
    /// Saturation: the n-th fact with the same predicate signature
    /// (the statement's frame words; facts without one group by
    /// source pack) yields `saturation^n` of its score. 1.0
    /// disables saturation. Keying by predicate rather than source
    /// pack is what makes the rule bite on a single-source store:
    /// measured on batch 3 (SPEC §12.5), every fact shares one
    /// source pack, so per-source saturation discounted all
    /// candidates uniformly and the tied same-template band
    /// ("X is a citizen of France" ×13) filled the budget ahead of
    /// the gold capital fact; per-predicate saturation discounts
    /// each repeated template against itself.
    pub saturation: f64,
    /// Predicate-class saturation keying (cycle 13, SPEC
    /// §12.13): group saturation counts by predicate *class*
    /// instead of the full predicate signature. A signature is
    /// the statement's frame words, but an untyped value leaks
    /// into it — "Albert Einstein's occupation is inventor /
    /// physicist / philosopher …" yields ten distinct
    /// signatures, so per-signature saturation never discounts
    /// the occupation band that dominates person-subject packs
    /// (Einstein-born 21 facts / 253 tok, 10 of them occupation
    /// facts). The class key is the registered predicate ids
    /// when present, else the signature truncated after its
    /// first non-initial copula ("s occupation is"), else its
    /// first three words ("is a citizen"). `false` is the
    /// pre-cycle-13 keying, kept for same-binary before/after.
    pub predicate_class_saturation: bool,
    /// Relevance gate threshold on a candidate's *content score*
    /// (see `retrieve::content_score`): overlap made entirely of
    /// function words or one-character tokens contributes nothing,
    /// however rare those tokens are in the store. A candidate must
    /// additionally share at least two distinct content tokens with
    /// the query, or one that belongs to its typed entities. If no
    /// candidate qualifies, the pack is empty — weakly related facts
    /// are noise to a small reader, not supplementation, so the
    /// structure packs nothing and the reader answers from its own
    /// knowledge (SPEC §8). 0.0 disables the gate.
    pub min_top_score: f64,
    /// Reference day for validity priority (SPEC §11.6): when set,
    /// a candidate whose source-stated validity interval does not
    /// contain the day is *shadowed* — deferred behind every
    /// unshadowed candidate — when another candidate of the same
    /// assertion (same subject and predicate signature) has a
    /// stated interval that does contain the day. The current
    /// value of an assertion thus leads its pack's presentation
    /// order, and its historical values fill only what budget
    /// remains, while unrelated facts are ordered by score exactly
    /// as before: validity arbitrates between values of one
    /// assertion, never between assertions. `None` disables the
    /// priority — the pre-existing behaviour, used by the probe and
    /// the bench configs.
    pub reference_day: Option<Day>,
    /// Relative score floor for pack precision (SPEC §12.5):
    /// candidates scoring below this fraction of the top candidate
    /// score are not packed at all — the budget is a ceiling, not
    /// a target to fill. Measured motivation: packing previously
    /// filled the whole budget from the tied template band below
    /// the gold fact (production packs ~49 facts at ~2–10% gold
    /// precision; coding packs 12 facts, 27.5% distractor-library
    /// facts), so most of what the reader saw was band noise the
    /// structure itself scored far below its best evidence. The
    /// floor is relative, not absolute, because score scale moves
    /// with store size and query length; bridge facts are scored
    /// in the same currency (`retrieve::expand_bridge_scored`), so
    /// a specific-entity bridge fact can clear the floor while hub
    /// bridge facts cannot. 0.0 disables it (the pre-cycle-2
    /// behaviour, kept for reproducing recorded packs).
    pub min_relative_score: f64,
    /// Per-entity saturation (SPEC §12.7, cycle 4): the n-th
    /// selected fact mentioning the same entity yields
    /// `entity_saturation^n` of its score in the greedy gain,
    /// where n is the largest already-selected mention count over
    /// the candidate's entities. The related band that fills
    /// country packs ("X is a citizen/commune of France" ×38 at
    /// one tied score, capital-of-France pack 43 facts) shares
    /// the query's subject entity, not a predicate — each fact's
    /// subject differs — so per-predicate saturation cannot
    /// discount it against itself. 1.0 disables.
    pub entity_saturation: f64,
    /// Marginal-gain floor (SPEC §12.7, cycle 4): a candidate is
    /// packed only while its saturated gain (predicate × entity
    /// saturation applied) stays at or above this fraction of
    /// the top candidate score — the relative floor applied to
    /// marginal gain instead of raw score, so saturation can
    /// actually stop packing instead of only reordering a
    /// budget-filling greedy. The default equals
    /// `min_relative_score`: the same floor, in the same
    /// currency. A higher ratio is just a higher raw floor and
    /// was measured to break probe bridge recall (0.65: bridge
    /// gold at ~0.6 × top falls under it, recall 1.000 -> 0.000).
    /// 0.0 disables. The top-scored candidate is always packed
    /// regardless.
    pub min_marginal_gain_ratio: f64,
    /// Predicate-evidence exemption (SPEC §12.7, cycle 4):
    /// candidates carrying relation evidence for the query — a
    /// shared registered predicate word, an
    /// interrogative-matched property id, or a
    /// predicate-signature content word shared with the query —
    /// are exempt from per-entity saturation and the
    /// marginal-gain floor, and do not count toward per-entity
    /// volume. Measured motivation: gold facts often sit in the
    /// tied anchor band and are selected late by gain-per-token
    /// (short band facts win the race), so an unexempted volume
    /// rule fills or closes on band facts first and then blocks
    /// the gold fact itself — production gold 15/16 -> 13/16
    /// under the marginal floor alone, 9/16 under a per-entity
    /// cap; with the exemption every measured gold set is
    /// unchanged.
    pub predicate_evidence_exempt: bool,
    /// Whether derived facts (write-time conclusions, §9.5/§9.6)
    /// may claim the predicate-evidence exemption. Default
    /// `true`: closing the exemption to derived facts was
    /// measured in cycle 7 (SPEC §9.7) and rejected — it cuts
    /// capital packs (498 -> 359 tok average over four capital
    /// queries) but two-hop answer facts, which are derived by
    /// construction and selected late from their premise band,
    /// lose the protection the exemption exists for (reach
    /// 20/20 -> 16/20). The band is instead cut by scoping the
    /// exemption to subject-anchored facts (below) and by the
    /// derived seed-score discount
    /// (`retrieve::DERIVED_SCORE_DISCOUNT`). `false` remains
    /// for same-binary reproduction of the rejected variant.
    pub derived_predicate_exempt: bool,
    /// Whether the predicate-evidence exemption additionally
    /// requires the fact's subject to be named in the query
    /// (subject surface at a word boundary, a whole registered
    /// alias of the subject entity in the query tokens, or a
    /// partial alias match preserving its first and last
    /// tokens — transliteration variants). Default `true`
    /// (cycle 7, SPEC §9.7): relation evidence alone also
    /// matches band facts that merely mention the query entity
    /// as object ("X is a prefectural capital of Japan", "Y
    /// died in Paris", citizen∘capital conclusions on a
    /// capital query), and every such fact was exempt from the
    /// marginal-gain floor, so capital packs filled the budget
    /// (37 facts / 498 tok) and Japanese relevant packs
    /// averaged 278 tok. The query asks for a relation *of*
    /// its subject entity, so the exemption — whose measured
    /// purpose is protecting the gold fact selected late from
    /// its band — is scoped to facts about that entity.
    /// `false` is the cycle-4 rule, kept for same-binary
    /// before/after.
    pub predicate_exempt_requires_subject_anchor: bool,
    /// Stage-boundary repack budget reserve (cycle 9, SPEC
    /// §12.9): fraction of the pack budget reserved, in
    /// `repack::repack`, for candidates anchored by the
    /// next-task item but not by any state/spec identifier —
    /// the new stage's evidence, which the previous stage's
    /// error band otherwise crowds out of the budget (and
    /// whose signature fact can sit just under the relative
    /// floor: multi-read's qv_read at 0.532x top against the
    /// 0.55 floor, its width fact cut by budget exhaustion).
    /// `pack` itself ignores this field; only checkpoint
    /// repacking has a next task to reserve for, so every
    /// non-repack surface is unchanged by construction.
    /// 0.0 disables the reserve (pre-cycle-9 behaviour).
    pub next_task_reserve_fraction: f64,
    /// Relative score floor for reserve candidates, as a
    /// fraction of the global top candidate score (cycle 9):
    /// lower than `min_relative_score`, because the reserve
    /// exists exactly for new-spec facts the state band
    /// outscores; the floor still keeps weak next-task-word
    /// matches (a shared generic word) out of the reserve.
    pub next_task_reserve_floor_ratio: f64,
    /// Whether the stage-boundary reserve is spent only on
    /// at-risk candidates — next-task-anchored candidates below
    /// the ordinary relative floor, which the ordinary pack
    /// would drop (cycle 12, SPEC §12.12). Without this the
    /// reserve pre-spends its slice on new-spec facts that
    /// clear the ordinary floor anyway, and the at-risk shape
    /// fact it exists for (multi2-clamp-seal-list's seal pair
    /// fact at 0.523x top) loses the reserve budget race to
    /// them. `pack` ignores the field; repack-only.
    pub next_task_reserve_at_risk_only: bool,
    /// Anchor-band retention floor (cycle 12, SPEC §12.12): in
    /// `repack::repack`, every anchor the artefact names — a
    /// structured identifier from the state/spec texts, and
    /// (when `anchor_retention_next_task`) a next-task content
    /// word — keeps at least one packed fact matching it. When
    /// the ordinary pack contains none, the anchor's
    /// best-scoring candidate is retained exempt from the
    /// relative/marginal floors, provided it scores at least
    /// this fraction of the global top; budget room is made
    /// by evicting band duplicates (never a sole anchor
    /// representative, never the top fact). Measured
    /// motivation: on retries the loud bands inflate the top
    /// score until a named function's whole band falls under
    /// the relative floor (multi2-merge-dedup-checksum stage 3:
    /// qv_merge argument-order fact at 0.543x top against the
    /// 0.55 floor, signature at 0.403x; the reader then
    /// invents `quorvex.merge` — a note cannot supply a name
    /// the pack lost), and a next-task word's only evidence
    /// can sit far below it (multi2-dedup-fold-read's qv_read
    /// signature, the best "reading" fact, at 0.379x top on
    /// retry). The floor keeps weak generic-word matches out.
    /// 0.0 disables retention (pre-cycle-12 behaviour,
    /// kept for same-binary before/after). `pack` ignores
    /// the field.
    pub anchor_retention_floor_ratio: f64,
    /// Whether anchor-band retention also covers next-task
    /// content words, or only named structured identifiers.
    pub anchor_retention_next_task: bool,
    /// Shape-fact retention (cycle 14, SPEC §12.14): extend
    /// anchor-band retention from "at least one packed fact per
    /// named anchor" to "the anchor's return-shape fact, when a
    /// candidate fact states one". A shape fact is a candidate
    /// matching the anchor whose text carries a return verb
    /// (`returns` / `yields`, closed list in `repack`). Measured
    /// motivation: cycle 13 closed the flag coverage on
    /// multi3-rank-seal-list, yet the task still failed at the
    /// stage cap because no pack in any condition/stage carried
    /// the seal pair fact ("qv_seal returns a pair of the sealed
    /// byte list and an integer tag") — gold *name* presence
    /// (22/22 in cycle 12) does not imply gold *shape-fact*
    /// presence, and the reader believed the whole pair was the
    /// byte list. The retained shape fact is exempt from the
    /// relative/marginal floors like a band retention, rival-
    /// guarded the same way, and protected from eviction by
    /// later retentions. `pack` ignores the field; repack-only.
    pub anchor_shape_retention: bool,
    /// Floor for shape-fact retention, as a fraction of the
    /// global top candidate score: a shape candidate below it
    /// is not retained. Separate from
    /// `anchor_retention_floor_ratio` because a shape fact's
    /// score is not its band's score — the pair fact can sit
    /// far below the signature fact that satisfies the band.
    pub anchor_shape_retention_floor_ratio: f64,
    /// Whether shape-fact retention also covers next-task
    /// content words, or only named structured identifiers.
    /// A next-task word has not named a function yet — the
    /// stage-boundary reserve is its evidence route — so the
    /// default is named anchors only.
    pub anchor_shape_retention_next_task: bool,
    /// Pack gain length exponent (cycle 16, SPEC §12.16): the
    /// greedy pick maximises saturated gain divided by
    /// `cost^gain_length_exponent` instead of by cost. Below 1.0
    /// a long fact is penalised less than proportionally to its
    /// length — gain-per-token calibrated on short typed
    /// statements prefers short fragments over long supporting
    /// sentences at equal score (cycle 15: floors-off filled
    /// 249 tok with 18.8 facts at 13 tok/fact and both-covered
    /// did not improve). 1.0 is the pre-cycle-16 rule.
    pub gain_length_exponent: f64,
    /// Prose-regime floor (cycle 16, SPEC §12.16): when the
    /// median fact length among the top-64 candidates reaches
    /// `prose_floor_median_len` tokens, both floor ratios are
    /// replaced by `prose_floor_ratio` for this pack. 0
    /// disables the regime rule.
    pub prose_floor_median_len: usize,
    pub prose_floor_ratio: f64,
    /// Serialize each packed fact that carries a source title
    /// (`SourceRef::title`, prose ingest) with a `"<title>: "`
    /// prefix (cycle 16 opt-in, cycle 17 fact-field default,
    /// SPEC §12.16/§12.17; see
    /// `serialize::serialize_with_titles`), charging the prefix
    /// tokens to the budget. Default `true`: the title field
    /// exists only where ingest registered a human title, so
    /// typed surfaces (batch-id source packs, no title field)
    /// serialize exactly as before by construction. `false`
    /// reproduces the untitled pack for same-binary
    /// before/after measurement.
    pub serialize_fact_titles: bool,
}

impl Default for PackConfig {
    fn default() -> Self {
        Self {
            budget_tokens: 500,
            saturation: 0.7,
            predicate_class_saturation: true,
            min_top_score: DEFAULT_MIN_TOP_SCORE,
            reference_day: None,
            min_relative_score: DEFAULT_MIN_RELATIVE_SCORE,
            entity_saturation: DEFAULT_ENTITY_SATURATION,
            min_marginal_gain_ratio: DEFAULT_MIN_RELATIVE_SCORE,
            predicate_evidence_exempt: true,
            derived_predicate_exempt: true,
            predicate_exempt_requires_subject_anchor: true,
            next_task_reserve_fraction: DEFAULT_NEXT_TASK_RESERVE_FRACTION,
            next_task_reserve_floor_ratio: DEFAULT_NEXT_TASK_RESERVE_FLOOR_RATIO,
            next_task_reserve_at_risk_only: true,
            anchor_retention_floor_ratio: DEFAULT_ANCHOR_RETENTION_FLOOR_RATIO,
            anchor_retention_next_task: true,
            anchor_shape_retention: true,
            anchor_shape_retention_floor_ratio:
                DEFAULT_ANCHOR_SHAPE_RETENTION_FLOOR_RATIO,
            anchor_shape_retention_next_task: false,
            gain_length_exponent: DEFAULT_GAIN_LENGTH_EXPONENT,
            prose_floor_median_len: DEFAULT_PROSE_FLOOR_MEDIAN_LEN,
            prose_floor_ratio: DEFAULT_PROSE_FLOOR_RATIO,
            serialize_fact_titles: true,
        }
    }
}

/// Whether a fact's validity interval contains `day`. A missing
/// start is unbounded below, a missing end unbounded above.
fn valid_at(fact: &Fact, day: Day) -> bool {
    fact.valid_from.map(|vf| vf <= day).unwrap_or(true)
        && fact.valid_to.map(|vt| day <= vt).unwrap_or(true)
}

/// A packed set of facts, in presentation order.
#[derive(Clone, Debug, PartialEq)]
pub struct Pack {
    pub facts: Vec<FactId>,
    /// Exact serialized token count, delimiters included.
    pub total_tokens: usize,
}

/// Pack scored candidates into the budget.
///
/// Presentation order (draft rule, position bias): highest-scored fact
/// first, second-highest last, the rest between them by score. Facts
/// marked superseded are never packed.
pub fn pack<T: Tokenizer>(
    store: &Store,
    index: &Index,
    tokenizer: &T,
    query_tokens: &[TokenId],
    scored: &[(FactId, f64)],
    cfg: &PackConfig,
) -> Pack {
    // Relevance gate (SPEC §8): a candidate is evidence only if its
    // content score reaches the threshold AND the overlap is more
    // than one stray word — at least two distinct shared content
    // tokens, or a shared content token that belongs to one of the
    // fact's typed entities (a lone entity name is a specific
    // anchor; a lone generic word is not, however rare it is in the
    // store). If no candidate qualifies, no hit is actually about
    // the query: pack nothing rather than fill the budget with
    // weakly related facts. The gate deliberately ignores the
    // ranking score: a single rare function token can push a fact's
    // score arbitrarily high (production batch 1: "World War I"
    // answering a cake recipe query at 11.66 through " I"), and a
    // single rare generic word can do the same to the content score
    // ("good" at 12.59 through "Wikipedia is a digital public
    // good."). Both failure modes are measured, not hypothetical.
    if cfg.min_top_score > 0.0 {
        let content_query = content_query_tokens(tokenizer, query_tokens);
        // Japanese-side calibration (SPEC §11.7): on the batch-3
        // alias store, Japanese relevant and unrelated queries are
        // inseparable by content score (relevant median 24.0,
        // entity-howto unrelated median 22.7) and by shared-token
        // count, because the everyday things how-to questions name
        // are themselves store entities with Japanese surfaces —
        // entity overlap is exactly what they have. What they lack
        // is relation overlap: a relevant Japanese query shares a
        // whole registered predicate word with the fact it asks
        // about （首都, 公用語, 職業, 生まれ), a how-to query shares
        // only procedure vocabulary （作り方, コツ, 方法) that no
        // stored relation is asserted through. So for a CJK query,
        // a candidate carrying registered CJK predicate surfaces
        // qualifies only with predicate-word evidence plus entity
        // evidence (a shared entity token, or at least three shared
        // content tokens where entity typing missed the name —
        // measured shape: アイザック・ニュートンの職業）.
        //
        // Cycle 4 adds the second relation-evidence route: a query
        // naming no predicate word still asks for a relation at
        // the answer-type level （フランスの言語は？, パリはどこに
        // ある？, 亡くなったのはいつ？, 誰が作った？ — measured 0/22
        // packs before). Such a candidate qualifies when its
        // registered property id matches the query's interrogative
        // class (`retrieve::interrogative_properties`) AND a whole
        // registered entity alias occurs in the query. The entity
        // bar is higher than the predicate-word route's on
        // purpose: answer-type evidence is weaker than a named
        // relation, and the measured unrelated shape with an
        // interrogative — 近くのコンビニはどこにある？ — names no
        // whole alias, only an alias fragment. Candidates without
        // registered predicate structure, and non-CJK queries,
        // keep the token-evidence rule above unchanged.
        let query_has_cjk = content_query.iter().any(|t| {
            tokenizer
                .decode(&[*t])
                .chars()
                .any(|c| ('\u{3040}'..='\u{30FF}').contains(&c) || ('\u{4E00}'..='\u{9FFF}').contains(&c))
        });
        let passes = scored
            .iter()
            .filter(|(_, s)| s.is_finite() && *s >= 0.0)
            .filter_map(|(id, _)| store.get(*id))
            .filter(|f| f.superseded_by.is_none())
            .any(|f| {
                let ev = gate_evidence(index, f, &content_query, query_tokens, tokenizer);
                if ev.content_score < cfg.min_top_score {
                    return false;
                }
                if query_has_cjk && ev.predicate_applicable {
                    (ev.predicate_word_shared && (ev.entity_shared || ev.shared_content >= 3))
                        || (ev.interrogative_shared && ev.whole_entity_shared)
                } else {
                    ev.shared_content >= 2 || ev.entity_shared
                }
            });
        if !passes {
            return Pack {
                facts: Vec::new(),
                total_tokens: 0,
            };
        }
    }

    // Candidates in deterministic order: score desc, id asc.
    let mut candidates: Vec<(FactId, f64)> = scored
        .iter()
        .copied()
        .filter(|(id, s)| {
            s.is_finite()
                && *s >= 0.0
                && store
                    .get(*id)
                    .map(|f| f.superseded_by.is_none())
                    .unwrap_or(false)
        })
        .collect();
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));

    // Cycle 81 purpose-score boost pricing toggle (SPEC
    // §12.81): the defining (purpose) fact of a glossed family
    // is cut by the relative floor below at 0.45-0.49x top
    // while member facts of the same owner pack (cycle-80
    // diagnosis); the owner-companion form bought no sealed
    // reach. This score-side form multiplies the candidate
    // score of every purpose-predicate fact before the floor,
    // on code-shaped surfaces only, so the defining fact
    // competes in the gain race on its boosted score.
    // `BABELEA_PURPOSE_SCORE_BOOST=<f>`; default 1.0 = off.
    // Purpose detection is by signature token, not prefix: a
    // dotted-package subject (`java.text::Collator purpose:
    // ...`) parses with subject `text::Collator` and predicate
    // signature `java purpose sensitive comparison ...`, so a
    // prefix test misses exactly the Java defining facts this
    // form targets (measured cycle 81: prefix form identical
    // on every Java set, active on C/C++).
    let purpose_boost: f64 = std::env::var("BABELEA_PURPOSE_SCORE_BOOST")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1.0);
    if purpose_boost != 1.0
        && crate::retrieve::code_shaped_seeds(store, &candidates)
    {
        for (id, score) in candidates.iter_mut() {
            if store.get(*id).is_some_and(|f| {
                f.predicate.as_deref().is_some_and(|p| {
                    p.split_whitespace().any(|w| w == "purpose")
                })
            }) {
                *score *= purpose_boost;
            }
        }
        candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    }

    // Relative score floor (SPEC §12.5): drop candidates the
    // structure itself scores far below its best evidence, instead
    // of filling the budget with them. The top candidate always
    // survives (the floor is a fraction of its own score).
    // Prose-regime floor (cycle 16, see
    // DEFAULT_PROSE_FLOOR_MEDIAN_LEN): the effective floor
    // ratios for this pack.
    let regime_len: usize = std::env::var("BABELEA_FLOOR_REGIME_LEN")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(cfg.prose_floor_median_len);
    let mut prose_regime = false;
    let (eff_relative, eff_marginal) = if regime_len > 0 && !candidates.is_empty() {
        let mut lens: Vec<usize> = candidates
            .iter()
            .take(64)
            .filter_map(|(id, _)| store.get(*id).map(|f| f.token_len()))
            .collect();
        lens.sort_unstable();
        // Cycle 36 (SPEC §12.36): the typed-evidence veto is
        // retrieval-side only. Applying it here, over the
        // score-sorted seed+bridge candidate list, was priced
        // and rejected: it fired on one HotpotQA small query
        // whose bridge candidates put short typed evidence at
        // the top of the pack list and cost both-covered
        // 20/46/64 -> 19/45/63, while the retrieval-side veto
        // alone already removes the full-mix production tax
        // (foreign 13/223 -> 0/204). The regime decision is
        // made once, on the seed set it was measured on.
        if !lens.is_empty() && lens[lens.len() / 2] >= regime_len {
            prose_regime = true;
            // The regime rule only lowers floors; a disabled
            // floor (0.0, the ablation form) stays disabled.
            let lower = |floor: f64| {
                if floor > 0.0 {
                    floor.min(cfg.prose_floor_ratio)
                } else {
                    floor
                }
            };
            (lower(cfg.min_relative_score), lower(cfg.min_marginal_gain_ratio))
        } else {
            (cfg.min_relative_score, cfg.min_marginal_gain_ratio)
        }
    } else {
        (cfg.min_relative_score, cfg.min_marginal_gain_ratio)
    };
    // Cycle 74 floor-scale pricing toggle (SPEC §12.74): the
    // X509CRL family-band miss sits at 0.519x top with budget
    // to spare (pack 10 facts / 213 tokens); its saturated
    // marginal gain falls under the effective floor (the prose
    // regime floor, 0.35, applies to these packs).
    // `BABELEA_FLOOR_SCALE` multiplies both effective floors
    // for same-binary pricing; default 1.0 is the calibrated
    // behaviour. The unbounded form (scale 0.9: coding-mix
    // 150 -> 152, full-mix 152 -> 154, but production
    // precision 0.981 -> 0.971 and foreign 0/204 -> 1/244)
    // is not adopted; `BABELEA_FLOOR_SCALE_TYPED` prices the
    // bounded form that scales only outside the prose regime
    // (priced on sealed fresh cpp15: identical to the
    // unbounded form, so no bounded form separates here).
    let env_scale = |name: &str| -> Option<f64> {
        std::env::var(name).ok().and_then(|v| v.parse().ok())
    };
    let floor_scale: f64 = if prose_regime {
        env_scale("BABELEA_FLOOR_SCALE").unwrap_or(1.0)
    } else {
        env_scale("BABELEA_FLOOR_SCALE_TYPED")
            .or_else(|| env_scale("BABELEA_FLOOR_SCALE"))
            .unwrap_or(1.0)
    };
    let (eff_relative, eff_marginal) = (
        eff_relative * floor_scale,
        eff_marginal * floor_scale,
    );
    if eff_relative > 0.0 {
        if let Some(top) = candidates.first().map(|(_, s)| *s) {
            let floor = top * eff_relative;
            // Derived-conclusion floor exemption (cycle 18,
            // §12.18): a materialized conclusion whose subject
            // the query names is answer-shaped evidence, but it
            // scores below the floor by construction — the
            // derived seed discount (0.70) plus an object the
            // query does not name (the answer) price it under
            // its own premises (measured 0.52x top on the
            // emergence transitive set). The floor exists to cut
            // band noise, not the structure's own conclusions
            // about the asked entity; the greedy volume rules
            // still decide whether it packs.
            // `BABELEA_DERIVED_FLOOR_EXEMPT=0` disables it.
            let exempt_enabled = !std::env::var("BABELEA_DERIVED_FLOOR_EXEMPT")
                .is_ok_and(|v| v == "0");
            let query_text = tokenizer.decode(query_tokens).to_lowercase();
            // Cycle 80 owner-companion floor exemption (see
            // BABELEA_PACK_OWNER_COMPANION below): the gain-only
            // form priced identical everywhere on sealed
            // fresh39/c26/cpp21 and the fresh32 diagnostic —
            // the defining fact sits under this relative floor
            // (0.45-0.49x top) and never reaches the gain race.
            // The exempt form also retains a defining-subject
            // candidate (subject last component = title file
            // stem) whose title has another candidate above
            // the floor, on code-shaped surfaces; the gain
            // multiplier then decides packing. Bounded to a
            // capitalised title stem (class-file convention):
            // the unbounded form cost C fresh26 precision
            // 0.346 -> 0.276 at flat reach.
            let companion_factor: f64 =
                std::env::var("BABELEA_PACK_OWNER_COMPANION")
                    .ok()
                    .and_then(|v| v.parse().ok())
                    .unwrap_or(1.0);
            let companion_titles: std::collections::HashSet<String> =
                if companion_factor != 1.0
                    && crate::retrieve::code_shaped_seeds(
                        store,
                        &candidates,
                    )
                {
                    candidates
                        .iter()
                        .filter(|(_, s)| *s >= floor)
                        .filter_map(|(id, _)| store.get(*id))
                        .filter_map(|f| f.source.title.clone())
                        .collect()
                } else {
                    std::collections::HashSet::new()
                };
            candidates.retain(|(id, s)| {
                *s >= floor
                    || (!companion_titles.is_empty()
                        && store.get(*id).is_some_and(|f| {
                            match (&f.subject, &f.source.title) {
                                (Some(subj), Some(title)) => {
                                    let stem = title
                                        .rsplit('/')
                                        .next()
                                        .unwrap_or(title)
                                        .split('.')
                                        .next()
                                        .unwrap_or("");
                                    stem.chars()
                                        .next()
                                        .is_some_and(|c| {
                                            c.is_ascii_uppercase()
                                        })
                                        && subj.rsplit("::").next()
                                            == Some(stem)
                                        && companion_titles
                                            .contains(title)
                                }
                                _ => false,
                            }
                        }))
                    || (exempt_enabled
                        && store.get(*id).is_some_and(|f| {
                            is_algebra_derived(f)
                                && f.subject.as_ref().is_some_and(|subject| {
                                    let surface = subject.to_lowercase();
                                    (surface.chars().count() >= 2
                                        && contains_at_word_boundary(&query_text, &surface))
                                        || f.entities
                                            .iter()
                                            .filter(|e| &e.surface == subject)
                                            .flat_map(|e| e.alias_token_seqs.iter())
                                            .any(|seq| {
                                                contains_sequence(query_tokens, seq)
                                                    && tokenizer
                                                        .decode(seq)
                                                        .chars()
                                                        .count()
                                                        >= 2
                                            })
                                })
                        }))
            });
        }
    }

    // Validity priority (SPEC §11.6): with a reference day set, a
    // candidate is shadowed when its own stated interval misses
    // the day but a sibling candidate — same subject, same
    // predicate signature, i.e. another value of the same
    // assertion — has a stated interval containing it. Shadowed
    // candidates enter the greedy pick only once no unshadowed
    // candidate can still be taken, and a selected candidate that
    // did the shadowing (the assertion's current value) leads the
    // presentation order.
    let mut leaders: std::collections::HashSet<FactId> = std::collections::HashSet::new();
    let shadowed: std::collections::HashSet<FactId> = match cfg.reference_day {
        None => std::collections::HashSet::new(),
        Some(day) => {
            let group_of = |f: &Fact| -> Option<(String, String)> {
                match (&f.subject, &f.predicate) {
                    (Some(s), Some(p)) => Some((s.clone(), p.clone())),
                    _ => None,
                }
            };
            let mut current_groups: std::collections::HashSet<(String, String)> =
                std::collections::HashSet::new();
            for (id, _) in &candidates {
                if let Some(f) = store.get(*id) {
                    if f.validity_explicit && valid_at(f, day) {
                        if let Some(g) = group_of(f) {
                            current_groups.insert(g);
                        }
                    }
                }
            }
            let shadowed: std::collections::HashSet<FactId> = candidates
                .iter()
                .filter(|(id, _)| {
                    store
                        .get(*id)
                        .map(|f| {
                            f.validity_explicit
                                && !valid_at(f, day)
                                && group_of(f)
                                    .map(|g| current_groups.contains(&g))
                                    .unwrap_or(false)
                        })
                        .unwrap_or(false)
                })
                .map(|(id, _)| *id)
                .collect();
            let shadowed_groups: std::collections::HashSet<(String, String)> = shadowed
                .iter()
                .filter_map(|id| store.get(*id))
                .filter_map(group_of)
                .collect();
            leaders = candidates
                .iter()
                .filter(|(id, _)| {
                    store
                        .get(*id)
                        .map(|f| {
                            f.validity_explicit
                                && valid_at(f, day)
                                && group_of(f)
                                    .map(|g| shadowed_groups.contains(&g))
                                    .unwrap_or(false)
                        })
                        .unwrap_or(false)
                })
                .map(|(id, _)| *id)
                .collect();
            shadowed
        }
    };
    let mut allow_shadowed = shadowed.is_empty();

    // Predicate-evidence set for the cycle-4 exemption (see
    // PackConfig::predicate_evidence_exempt): candidates whose
    // relation the query actually names — registered predicate
    // word shared, interrogative-matched property id, or a
    // predicate-signature content word shared with the query
    // (exact, or one word a prefix of the other with the shorter
    // at least three characters: "die" in the query against
    // "died in" in the signature). Computed only when an
    // exemption-consuming rule is active.
    let predicate_evidence: std::collections::HashSet<FactId> =
        if cfg.predicate_evidence_exempt
            && (cfg.entity_saturation < 1.0 || cfg.min_marginal_gain_ratio > 0.0)
        {
            let content_query = content_query_tokens(tokenizer, query_tokens);
            let query_words: Vec<String> = tokenizer
                .decode(query_tokens)
                .to_lowercase()
                .split(|c: char| !c.is_alphanumeric() && c != '_')
                .filter(|w| w.chars().count() >= 3 && !crate::retrieve::is_function_word(w))
                .map(|w| w.to_string())
                .collect();
            let query_text = tokenizer.decode(query_tokens).to_lowercase();
            let derived_evidence = !std::env::var("BABELEA_DERIVED_EVIDENCE")
                .is_ok_and(|v| v == "0");
            candidates
                .iter()
                .filter_map(|(id, _)| store.get(*id).map(|f| (*id, f)))
                .filter(|(_, f)| {
                    // Cycle-7 scoping of the exemption (see the two
                    // PackConfig fields): derived conclusions and
                    // object-mention band facts carry predicate
                    // evidence without being the gold fact the
                    // exemption exists to protect.
                    if !cfg.derived_predicate_exempt && !f.derived_from.is_empty() {
                        return false;
                    }
                    if cfg.predicate_exempt_requires_subject_anchor {
                        let subject_named = match &f.subject {
                            Some(subject) => {
                                let surface = subject.to_lowercase();
                                (surface.chars().count() >= 2
                                    && contains_at_word_boundary(&query_text, &surface))
                                    || f.entities
                                        .iter()
                                        .filter(|e| &e.surface == subject)
                                        .flat_map(|e| e.alias_token_seqs.iter())
                                        .any(|seq| {
                                            // Whole alias in the query, or
                                            // a partial alias match whose
                                            // first and last tokens both
                                            // occur in the query:
                                            // transliteration variants
                                            // （オディシャ州 in the query
                                            // against the registered
                                            // オリッサ州) preserve the
                                            // head and tail fragments but
                                            // no whole alias, and the gold
                                            // fact is otherwise
                                            // indistinguishable from its
                                            // template band (measured
                                            // cycle 7: Japanese gold
                                            // 30/30 -> 29/30 without the
                                            // partial route; a plain
                                            // two-token overlap re-exempts
                                            // band facts whose subject
                                            // alias shares common kana).
                                            (contains_sequence(query_tokens, seq)
                                                && tokenizer.decode(seq).chars().count() >= 2)
                                                || (seq.len() >= 3
                                                    && query_tokens.contains(&seq[0])
                                                    && query_tokens
                                                        .contains(&seq[seq.len() - 1]))
                                        })
                            }
                            None => false,
                        };
                        if !subject_named {
                            return false;
                        }
                    }
                    // Cycle 18 (§12.18): a derived conclusion
                    // about the query's named subject is
                    // predicate evidence by construction — the
                    // structure materialized it for exactly this
                    // subject, and its predicate words need not
                    // match the query's form ("taller than"
                    // against "tallest"). Without this the
                    // marginal-gain floor cuts it behind its own
                    // premises (comparison conclusion in pack
                    // 5/12). Object-mention derived band facts
                    // stay scoped out by the subject anchor
                    // above (cycle 7).
                    if is_algebra_derived(f) && derived_evidence {
                        return true;
                    }
                    let ev = gate_evidence(index, f, &content_query, query_tokens, tokenizer);
                    if ev.predicate_word_shared || ev.interrogative_shared {
                        return true;
                    }
                    match &f.predicate {
                        Some(sig) => sig.split_whitespace().any(|w| {
                            let w = w.trim_matches(|c: char| !c.is_alphanumeric());
                            w.chars().count() >= 3
                                && !crate::retrieve::is_function_word(w)
                                && query_words.iter().any(|q| {
                                    q == w
                                        || (q.chars().count() >= 3
                                            && (w.starts_with(q.as_str())
                                                || q.starts_with(w)))
                                })
                        }),
                        None => false,
                    }
                })
                .map(|(id, _)| id)
                .collect()
        } else {
            std::collections::HashSet::new()
        };

    let mut selected: Vec<(FactId, f64)> = Vec::new();
    let mut used = 0usize;
    // Cycle 73 purpose-saturation keying, adopted (SPEC §12.73):
    // a purpose fact's predicate signature is "purpose" plus its
    // gloss words, so class truncation keys saturation by an
    // arbitrary gloss prefix ("purpose family for" merges the
    // AF/PF twin band; the third tied candidate's gain falls
    // under the marginal floor at 0.7^2). Purpose facts key by
    // their full signature instead (identical-gloss dedup only;
    // sealed fresh cpp14 3/8 -> 4/8, eight-patch alone
    // 168 -> 170, coding-mix 149 -> 150, full-mix 151 -> 152,
    // production unchanged). `BABELEA_PURPOSE_SAT=class`
    // reproduces the pre-cycle-73 keying; `=subject` is the
    // priced per-subject form (alone 170, full-mix 150, not
    // adopted).
    let purpose_sat =
        std::env::var("BABELEA_PURPOSE_SAT").unwrap_or_else(|_| "full".into());
    // Saturation counts per predicate signature (see PackConfig).
    let saturation_key = |fact: &Fact| -> String {
        if purpose_sat != "class" {
            if let Some(p) = &fact.predicate {
                if p.split_whitespace().any(|w| w == "purpose") {
                    return match purpose_sat.as_str() {
                        "subject" => format!(
                            "purpose-subj:{}",
                            fact.subject.as_deref().unwrap_or("")
                        ),
                        _ => format!("pred:{p}"),
                    };
                }
            }
        }
        // Derived conclusions keep the full-signature key: their
        // signature embeds the composed relation ("is a citizen
        // of whose capital is"), and class truncation would
        // merge them into their premise band (measured cycle 13:
        // two-hop reach 20/20 -> 19/20 at saturation 0.7).
        if cfg.predicate_class_saturation && fact.derived_from.is_empty() {
            if !fact.predicate_ids.is_empty() {
                return format!("pid:{}", fact.predicate_ids.join("+"));
            }
            if let Some(p) = &fact.predicate {
                let words: Vec<&str> = p.split_whitespace().collect();
                // Truncate after the first non-initial copula:
                // what follows it is the value the frame was
                // supposed to exclude ("s occupation is
                // inventor"). An initial copula starts the
                // frame itself ("is a citizen of …"), where the
                // first three words name the class.
                if let Some(i) = words.iter().position(|w| {
                    matches!(*w, "is" | "are" | "was" | "were")
                }) {
                    if i >= 1 {
                        return format!("pred:{}", words[..=i].join(" "));
                    }
                }
                if words.len() > 3 {
                    return format!("pred:{}", words[..3].join(" "));
                }
                return format!("pred:{p}");
            }
        }
        match &fact.predicate {
            Some(p) => format!("pred:{p}"),
            None => format!("src:{}", fact.source.pack),
        }
    };
    let mut source_counts: std::collections::HashMap<String, usize> =
        std::collections::HashMap::new();
    // Cycle 75 source-pack saturation pricing toggle (SPEC
    // §12.75): the coding-mix tax (alone 170/192, coding-mix
    // 150/192 at cycle 74) is a co-ingest phenomenon — one
    // foreign patch's template band can fill the pack ahead of
    // the gold patch's evidence. `BABELEA_PACK_SAT=<f>`
    // multiplies a candidate's gain by f^(facts already
    // selected from the same source pack), but only when the
    // candidate set spans at least two source packs: in a
    // single-pack store the discount is a uniform global decay
    // with no diversity to protect, so single-patch and
    // production-only packs are unchanged by construction.
    // Default 1.0 is the calibrated behaviour. Priced cycle 75
    // and not adopted: sealed fresh prod-mix precision rose
    // (java26 0.068 -> 0.124 at 0.9) but cpp16 reach fell
    // 7/8 -> 6/8 at every scale, and the eight-patch mixes
    // fell at 0.9 (coding-mix 150 -> 144, full-mix 152 -> 145,
    // production identical) — the gold patch's own repeated
    // evidence is discounted along with the foreign band.
    let pack_sat: f64 = std::env::var("BABELEA_PACK_SAT")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1.0);
    let multi_pack = pack_sat < 1.0 && {
        let mut packs = std::collections::HashSet::new();
        for (id, _) in &candidates {
            if let Some(f) = store.get(*id) {
                packs.insert(f.source.pack.as_str());
                if packs.len() >= 2 {
                    break;
                }
            }
        }
        packs.len() >= 2
    };
    let mut pack_counts: std::collections::HashMap<String, usize> =
        std::collections::HashMap::new();
    // Cycle 78 pack budget-allocation pricing toggles
    // (SPEC §12.78): the coding-mix tax (alone 170/192,
    // coding-mix 150/192 at cycle 77) and glossed-family
    // misses (SimpleDateFormat/Collator, §12.77) share a pack
    // shape — one API family's fact band (same subject, or
    // same source file/title: kind/signature/purpose/member
    // facts) fills the greedy pack ahead of the gold subject.
    // The seed-side cap (§12.77) traded fresh golds; this is
    // the pack-side form: `BABELEA_PACK_SUBJECT_CAP=<n>` /
    // `BABELEA_PACK_TITLE_CAP=<n>` skip a candidate once n
    // facts of its subject / source title are already
    // selected, so budget flows to other subjects/files.
    // Gated on code-shaped candidates like the cycle-40/43/62
    // rules, leaving production/prose unchanged by
    // construction. Default 0 = off (byte-identical to
    // cycle 77). Facts without a subject/title are uncapped.
    let env_cap = |name: &str| -> usize {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(0)
    };
    let pack_subject_cap = env_cap("BABELEA_PACK_SUBJECT_CAP");
    let pack_title_cap = env_cap("BABELEA_PACK_TITLE_CAP");
    // Cycle 79 sibling-band saturation pricing toggles
    // (SPEC §12.79): the cycle-78 diagnosis put the
    // SimpleDateFormat/Collator band in sibling subjects of
    // the same package, which neither subject nor title caps
    // reach. Two soft forms are priced on sealed fresh:
    // `BABELEA_PACK_SUBJECT_SAT=<f>` multiplies a candidate's
    // gain by f^(facts already selected of its subject), so
    // a gold subject's first fact competes against sibling
    // subjects' discounted repeat facts (breadth before
    // depth); `BABELEA_PACK_PKG_SAT=<f>` multiplies by
    // f^(distinct subjects already selected from the same
    // container — the source title's directory part, or the
    // title itself when it has no directory — excluding the
    // candidate's own subject). Code-shaped gated like the
    // caps, leaving production/prose unchanged by
    // construction. Subject saturation 0.7 adopted as the
    // default (sealed fresh37 java prod-mix 6/8 -> 7/8 with
    // c24/cpp20 reach flat; eight-patch alone 170 -> 172,
    // coding-mix 150 -> 152, full-mix 152 -> 153, production
    // identical 15/16 / 0.981 / foreign 0/204; pack
    // precision falls in the mixes as breadth replaces
    // repeat-subject depth). Package saturation priced and
    // not adopted (fresh37 java reach 6/8 -> 5/8 at 0.9,
    // c24/cpp20 precision up, reach flat), default 1.0 =
    // off. `BABELEA_PACK_SUBJECT_SAT=1` reproduces the
    // pre-cycle-79 packing.
    let env_sat = |name: &str, default: f64| -> f64 {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse::<f64>().ok())
            .unwrap_or(default)
    };
    let pack_subject_sat = env_sat("BABELEA_PACK_SUBJECT_SAT", 0.7);
    let pack_pkg_sat = env_sat("BABELEA_PACK_PKG_SAT", 1.0);
    // Cycle 80 owner-companion pricing toggle (SPEC §12.80):
    // diagnosis of the glossed-family misses (cycle-80 diag on
    // the cycle-77 fresh32 set) shows the gold class purpose
    // fact at candidate rank 22-36, score ratio 0.45-0.49 to
    // top, cut by the marginal floor, while member facts of
    // the same class (same source title, e.g.
    // Collator::compare) are packed — the pack holds the
    // member evidence but not the defining fact of its owner.
    // `BABELEA_PACK_OWNER_COMPANION=<f>` multiplies the gain
    // of a candidate whose subject's last `::` component is
    // the stem of its source title's file name (the defining
    // subject of that file), when another fact of the same
    // title is already selected and no fact of the
    // candidate's subject is. Code-shaped gated like the
    // caps/saturations. Default 1.0 = off.
    let pack_owner_companion =
        env_sat("BABELEA_PACK_OWNER_COMPANION", 1.0);
    let pack_caps_on = (pack_subject_cap > 0
        || pack_title_cap > 0
        || pack_subject_sat < 1.0
        || pack_pkg_sat < 1.0
        || pack_owner_companion != 1.0)
        && crate::retrieve::code_shaped_seeds(store, &candidates);
    let mut subject_counts: std::collections::HashMap<String, usize> =
        std::collections::HashMap::new();
    let mut title_counts: std::collections::HashMap<String, usize> =
        std::collections::HashMap::new();
    let mut pkg_subjects: std::collections::HashMap<
        String,
        std::collections::HashSet<String>,
    > = std::collections::HashMap::new();
    let container_of = |fact: &Fact| -> Option<String> {
        fact.source.title.as_ref().map(|t| match t.rfind('/') {
            Some(i) => t[..i].to_string(),
            None => t.clone(),
        })
    };
    // Selected mention counts per entity surface (cycle 4
    // per-entity saturation / cap).
    let mut entity_counts: std::collections::HashMap<String, usize> =
        std::collections::HashMap::new();
    let top_score = candidates.first().map(|(_, s)| *s).unwrap_or(0.0);
    // Same-binary sweep override (see DEFAULT_GAIN_LENGTH_EXPONENT).
    let gain_alpha = std::env::var("BABELEA_GAIN_ALPHA")
        .ok()
        .and_then(|v| v.parse::<f64>().ok())
        .unwrap_or(cfg.gain_length_exponent);

    // The top-scored candidate is always packed first (when it fits
    // and is not validity-shadowed): gain-per-token greedy otherwise
    // drops exactly the best evidence when it is a few tokens longer
    // than its template band — measured on フランスの公用語は？,
    // where the gold fact was the top seed (65.16) yet fell out of
    // a 51-fact pack behind shorter band facts at 45.54 (SPEC
    // §11.7). A pack excluding its own top seed contradicts the
    // structure's own ranking; the greedy race decides the rest.
    // Titles already charged in this pack (cycle 20 title
    // dedupe, see serialize::title_dedupe_enabled): a repeat
    // title's prefix is neither serialized nor charged.
    let mut selected_titles: std::collections::HashSet<String> =
        std::collections::HashSet::new();
    // A title can be redundant for one fact but necessary for another.
    // Cache the prefix cost per fact for this pack only. Whether to charge
    // that prefix still depends on the titles selected in earlier rounds.
    let dedupe_titles = cfg.serialize_fact_titles && crate::serialize::title_dedupe_enabled(store.len());
    let mut prefix_costs = std::collections::HashMap::new();
    let mut title_cost = |fact: &Fact, selected: &std::collections::HashSet<String>| {
        let title = fact.source.title.as_ref()?;
        if !cfg.serialize_fact_titles || (dedupe_titles && selected.contains(title)) {
            return None;
        }
        *prefix_costs.entry(fact.id).or_insert_with(|| {
            crate::serialize::title_prefix(fact, tokenizer)
                .map(|prefix| tokenizer.encode_text(&prefix).len())
        })
    };
    let mut first_pick = true;
    loop {
        // Pick the remaining candidate with the best saturated gain/token.
        let mut best: Option<(usize, f64)> = None;
        for (i, (id, s)) in candidates.iter().enumerate() {
            if selected.iter().any(|(sid, _)| sid == id) {
                continue;
            }
            if !allow_shadowed && shadowed.contains(id) {
                continue;
            }
            let fact = store.get(*id).expect("candidate fact exists");
            let base_cost = fact.token_len() + usize::from(!selected.is_empty()); // delimiter only between facts
            if used + base_cost > cfg.budget_tokens {
                continue;
            }
            if pack_caps_on {
                if pack_subject_cap > 0
                    && fact.subject.as_ref().is_some_and(|s| {
                        subject_counts.get(s).copied().unwrap_or(0)
                            >= pack_subject_cap
                    })
                {
                    continue;
                }
                if pack_title_cap > 0
                    && fact.source.title.as_ref().is_some_and(|t| {
                        title_counts.get(t).copied().unwrap_or(0)
                            >= pack_title_cap
                    })
                {
                    continue;
                }
            }
            if first_pick && i == 0 {
                if used + base_cost + title_cost(fact, &selected_titles).unwrap_or(0)
                    <= cfg.budget_tokens
                {
                    best = Some((i, f64::INFINITY));
                    break;
                }
                continue;
            }
            let n = *source_counts.get(&saturation_key(fact)).unwrap_or(&0);
            // Per-entity volume (cycle 4): the largest
            // already-selected mention count over this candidate's
            // entities. The related band around a query subject
            // shares that entity while differing in subject and
            // predicate, so this is the count predicate saturation
            // cannot see.
            let entity_n = if cfg.predicate_evidence_exempt
                && predicate_evidence.contains(id)
            {
                0
            } else {
                fact.entities
                    .iter()
                    .map(|e| entity_counts.get(&e.surface).copied().unwrap_or(0))
                    .max()
                    .unwrap_or(0)
            };
            let eff_saturation = if prose_regime {
                cfg.saturation.max(prose_saturation(store.len()))
            } else {
                cfg.saturation
            };
            let pack_n = if multi_pack {
                pack_counts.get(&fact.source.pack).copied().unwrap_or(0)
            } else {
                0
            };
            let (subj_n, pkg_n) = if pack_caps_on {
                let subj_n = fact
                    .subject
                    .as_ref()
                    .map(|s| subject_counts.get(s).copied().unwrap_or(0))
                    .unwrap_or(0);
                let pkg_n = container_of(fact)
                    .and_then(|c| pkg_subjects.get(&c).cloned())
                    .map(|set| {
                        let own = fact
                            .subject
                            .as_ref()
                            .is_some_and(|s| set.contains(s));
                        set.len() - usize::from(own)
                    })
                    .unwrap_or(0);
                (subj_n, pkg_n)
            } else {
                (0, 0)
            };
            let companion = if pack_caps_on
                && pack_owner_companion != 1.0
                && subj_n == 0
            {
                let defining = match (&fact.subject, &fact.source.title) {
                    (Some(subj), Some(title)) => {
                        let stem = title
                            .rsplit('/')
                            .next()
                            .unwrap_or(title)
                            .split('.')
                            .next()
                            .unwrap_or("");
                        stem.chars()
                            .next()
                            .is_some_and(|c| c.is_ascii_uppercase())
                            && subj.rsplit("::").next() == Some(stem)
                            && title_counts
                                .get(title)
                                .copied()
                                .unwrap_or(0)
                                > 0
                    }
                    _ => false,
                };
                if defining {
                    pack_owner_companion
                } else {
                    1.0
                }
            } else {
                1.0
            };
            let gain = s
                * eff_saturation.powi(n as i32)
                * cfg.entity_saturation.powi(entity_n as i32)
                * pack_sat.powi(pack_n as i32)
                * pack_subject_sat.powi(subj_n as i32)
                * pack_pkg_sat.powi(pkg_n as i32)
                * companion;
            if eff_marginal > 0.0
                && gain < top_score * eff_marginal
                && !(cfg.predicate_evidence_exempt && predicate_evidence.contains(id))
            {
                continue;
            }
            // With nonnegative gain and exponent, adding a title cannot
            // improve the ratio. Ties keep the earlier candidate.
            if gain >= 0.0
                && gain_alpha >= 0.0
                && best.is_some_and(|(_, r)| gain / (base_cost.max(1) as f64).powf(gain_alpha) <= r)
            {
                continue;
            }
            let cost = base_cost + title_cost(fact, &selected_titles).unwrap_or(0);
            if used + cost > cfg.budget_tokens {
                continue;
            }
            let ratio = gain / (cost.max(1) as f64).powf(gain_alpha);
            if best.map(|(_, r)| ratio > r).unwrap_or(true) {
                best = Some((i, ratio));
            }
        }
        let Some((i, _)) = best else {
            if !allow_shadowed {
                allow_shadowed = true;
                continue;
            }
            break;
        };
        first_pick = false;
        let (id, s) = candidates[i];
        let fact = store.get(id).expect("candidate fact exists");
        used += fact.token_len() + usize::from(!selected.is_empty());
        if let Some(extra) = title_cost(fact, &selected_titles) {
            used += extra;
            if let Some(title) = &fact.source.title {
                selected_titles.insert(title.clone());
            }
        }
        *source_counts.entry(saturation_key(fact)).or_insert(0) += 1;
        if pack_caps_on {
            if let Some(s) = &fact.subject {
                *subject_counts.entry(s.clone()).or_insert(0) += 1;
            }
            if let Some(t) = &fact.source.title {
                *title_counts.entry(t.clone()).or_insert(0) += 1;
            }
            if let (Some(c), Some(s)) = (container_of(fact), &fact.subject) {
                pkg_subjects.entry(c).or_default().insert(s.clone());
            }
        }
        if multi_pack {
            *pack_counts.entry(fact.source.pack.clone()).or_insert(0) += 1;
        }
        let mut seen_entities = std::collections::HashSet::new();
        let count_entities =
            !(cfg.predicate_evidence_exempt && predicate_evidence.contains(&id));
        for e in if count_entities { &fact.entities[..] } else { &[] } {
            if seen_entities.insert(e.surface.as_str()) {
                *entity_counts.entry(e.surface.clone()).or_insert(0) += 1;
            }
        }
        selected.push((id, s));
    }

    // Presentation order: top fact at the head, second at the tail.
    // A selected leader (an assertion's current value, SPEC §11.6)
    // is promoted to the head first.
    let mut ordered: Vec<FactId> = selected.iter().map(|(id, _)| *id).collect();
    if !leaders.is_empty() {
        let (lead, rest): (Vec<FactId>, Vec<FactId>) =
            ordered.iter().partition(|id| leaders.contains(id));
        ordered = lead;
        ordered.extend(rest);
    }
    if ordered.len() >= 3 {
        let second = ordered.remove(1);
        ordered.push(second);
    }

    Pack {
        facts: ordered,
        total_tokens: used,
    }
}


// ============================================================================
// U4: Deterministic Abstention & Confidence Gate
// ============================================================================

/// Sentinel emitted when deterministic evidence coverage is insufficient.
pub const INSUFFICIENT_EVIDENCE_SENTINEL: &str = "[EVIDENCE: INSUFFICIENT]";

/// Deterministic confidence classification of a packed evidence set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackConfidence {
    /// Strong lexical/stem coverage and clear score support.
    Grounded,
    /// Partial evidence found; reader may answer with caveats.
    Partial,
    /// Evidence is missing or lexically disconnected from the query.
    Insufficient,
}

impl PackConfidence {
    pub fn as_str(&self) -> &'static str {
        match self {
            PackConfidence::Grounded => "grounded",
            PackConfidence::Partial => "partial",
            PackConfidence::Insufficient => "insufficient",
        }
    }
}

/// Quantitative confidence breakdown computed deterministically without neural weights.
#[derive(Clone, Debug)]
pub struct ConfidenceReport {
    pub level: PackConfidence,
    /// Fraction of query content stems covered by the packed evidence (0.0..=1.0).
    pub query_coverage: f64,
    /// Highest retrieval score among packed items.
    pub top_score: f64,
    /// Relative margin between #1 and #2 scores: `(s1 - s2) / s1` (1.0 if single hit).
    pub score_margin: f64,
    /// Number of packed evidence items.
    pub hit_count: usize,
}

/// Assess confidence directly from query text and scored packed items `(score, tokens)`.
pub fn assess_hit_confidence<T: Tokenizer>(
    tokenizer: &T,
    query_text: &str,
    hits: &[(f64, Vec<TokenId>)],
) -> ConfidenceReport {
    if hits.is_empty() {
        return ConfidenceReport {
            level: PackConfidence::Insufficient,
            query_coverage: 0.0,
            top_score: 0.0,
            score_margin: 0.0,
            hit_count: 0,
        };
    }

    let mut scores: Vec<f64> = hits
        .iter()
        .map(|(s, _)| if s.is_finite() && *s > 0.0 { *s } else { 0.0 })
        .collect();
    scores.sort_by(|a, b| b.total_cmp(a));
    let top_score = scores.first().copied().unwrap_or(0.0);
    let score_margin = if scores.len() >= 2 && top_score > 0.0 {
        ((scores[0] - scores[1]) / top_score).clamp(0.0, 1.0)
    } else if top_score > 0.0 {
        1.0
    } else {
        0.0
    };

    let q_stems: std::collections::HashSet<String> = crate::text_norm::content_stems(query_text)
        .into_iter()
        .filter(|s| {
            !crate::retrieve::is_function_word(s)
                && !is_jp_confidence_stop_stem(s)
                && (s.chars().count() >= 2
                    || s.chars().all(|c| c.is_ascii_digit() || crate::text_norm::is_kanji(c)))
        })
        .collect();

    let mut ev_stems: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut decoded_hits: Vec<String> = Vec::with_capacity(hits.len());
    for (_, toks) in hits {
        let decoded = tokenizer.decode(toks);
        for st in crate::text_norm::content_stems(&decoded) {
            ev_stems.insert(st);
        }
        decoded_hits.push(decoded);
    }

    let ev_phons: Vec<crate::reasoning::PhoneticToken> = decoded_hits
        .iter()
        .flat_map(|d| crate::reasoning::extract_phonetic_tokens(d))
        .collect();
    let xscript_stems =
        crate::reasoning::cross_script_covered_query_stems(query_text, &ev_phons);

    let query_coverage = if q_stems.is_empty() {
        if top_score > 0.0 { 1.0 } else { 0.0 }
    } else {
        let matched = q_stems
            .iter()
            .filter(|s| ev_stems.contains(*s) || xscript_stems.contains(*s))
            .count();
        matched as f64 / q_stems.len() as f64
    };

    let attr_trap = violates_interrogative_attribute_gate(query_text, &decoded_hits)
        || crate::reasoning::violates_possessive_target_u4(
            query_text,
            &decoded_hits,
            crate::reasoning::query_asks_action(query_text),
        );

    let level = if top_score <= 0.0
        || attr_trap
        || (!q_stems.is_empty() && query_coverage < 0.20)
    {
        PackConfidence::Insufficient
    } else if query_coverage >= 0.50 && (top_score >= 1.5 || hits.len() >= 2) {
        PackConfidence::Grounded
    } else {
        PackConfidence::Partial
    };

    ConfidenceReport {
        level,
        query_coverage,
        top_score,
        score_margin,
        hit_count: hits.len(),
    }
}

/// Filter Japanese functional, interrogative, particle, and polite-ending hiragana bigrams
/// from `q_stems` in `assess_hit_confidence` so they cause neither false abstention nor
/// false grounding on unrelated polite sentences.
fn is_jp_confidence_stop_stem(s: &str) -> bool {
    let mut chars = s.chars();
    let (Some(c0), Some(c1), None) = (chars.next(), chars.next(), chars.next()) else {
        return false;
    };
    if !(crate::text_norm::is_hiragana(c0) && crate::text_norm::is_hiragana(c1)) {
        return false;
    }
    let is_particle = |c: char| {
        matches!(
            c,
            'の' | 'に' | 'を' | 'は' | 'が' | 'で' | 'と' | 'も' | 'へ' | 'や' | 'か' | 'ね' | 'よ' | 'な'
        )
    };
    if is_particle(c0) && is_particle(c1) {
        return true;
    }
    matches!(
        s,
        "どこ"
            | "いつ"
            | "だれ"
            | "なに"
            | "なん"
            | "いく"
            | "くら"
            | "どう"
            | "なぜ"
            | "どれ"
            | "どの"
            | "この"
            | "その"
            | "あの"
            | "これ"
            | "それ"
            | "あれ"
            | "ここ"
            | "そこ"
            | "はど"
            | "こに"
            | "こで"
            | "こへ"
            | "はい"
            | "つは"
            | "つに"
            | "つで"
            | "らで"
            | "らか"
            | "にあ"
            | "であ"
            | "あり"
            | "ある"
            | "あっ"
            | "いま"
            | "いる"
            | "いた"
            | "てい"
            | "てま"
            | "でま"
            | "りま"
            | "きま"
            | "しま"
            | "ちま"
            | "にま"
            | "びま"
            | "みま"
            | "ます"
            | "まし"
            | "ませ"
            | "です"
            | "でし"
            | "すか"
            | "たか"
            | "るか"
            | "るの"
            | "した"
            | "して"
            | "する"
            | "され"
            | "れる"
            | "られ"
            | "なり"
            | "なる"
            | "なっ"
            | "でき"
            | "きる"
            | "ない"
            | "なか"
            | "かっ"
            | "せん"
            | "しょ"
            | "ょう"
            | "うか"
            | "くだ"
            | "ださ"
            | "さい"
            | "てく"
            | "えて"
            | "から"
            | "まで"
            | "より"
            | "ほど"
            | "だけ"
            | "など"
            | "こと"
            | "もの"
            | "ため"
            | "よう"
            | "つい"
            | "いて"
            | "って"
            | "おけ"
            | "ける"
            | "よる"
            | "よっ"
            | "すよ"
            | "すね"
            | "よね"
            | "かな"
            | "たで"
            | "かで"
            | "れを"
            | "がそ"
            | "はな"
            | "にな"
    )
}

/// Check whether an ASCII word/phrase `needle` appears in `haystack` (both ASCII-lowercased)
/// without adjacent ASCII letters. Unlike `contains_at_word_boundary`, adjacent CJK characters
/// or digits (e.g. `"100USDです"`, `"代表TEL:"`, `"5days"`) count as valid boundaries while
/// English substrings (`"coffee"` for `"fee"`, `"hotel"` for `"tel"`) are still rejected.
fn contains_ascii_word(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    let mut start = 0usize;
    while let Some(pos) = haystack[start..].find(needle) {
        let begin = start + pos;
        let end = begin + needle.len();
        let before_ok = haystack[..begin]
            .chars()
            .next_back()
            .map(|c| !c.is_ascii_alphabetic())
            .unwrap_or(true);
        let after_ok = haystack[end..]
            .chars()
            .next()
            .map(|c| !c.is_ascii_alphabetic())
            .unwrap_or(true);
        if before_ok && after_ok {
            return true;
        }
        start = begin + needle.chars().next().map(|c| c.len_utf8()).unwrap_or(1);
    }
    false
}

/// Detect whether `"how much"` in `ql` (already ASCII-lowercased) is asking for a monetary
/// price/cost rather than a non-monetary quantity (e.g., `"how much memory"` or `"how much time"`).
fn how_much_asks_price(ql: &str) -> bool {
    if !contains_ascii_word(ql, "how much") {
        return false;
    }
    const MONEY_CUES: &[&str] = &[
        "cost",
        "costs",
        "price",
        "prices",
        "pay",
        "paid",
        "fee",
        "fees",
        "money",
        "dollar",
        "dollars",
        "usd",
        "yen",
        "jpy",
        "eur",
        "euro",
        "euros",
        "rent",
        "salary",
        "tuition",
        "charge",
        "charges",
        "subscription",
        "ticket",
        "tickets",
        "admission",
        "budget",
        "bill",
        "worth",
    ];
    if MONEY_CUES.iter().any(|w| contains_ascii_word(ql, w)) {
        return true;
    }
    const NON_MONETARY_QUANTITIES: &[&str] = &[
        "memory",
        "ram",
        "disk",
        "storage",
        "cpu",
        "bandwidth",
        "latency",
        "time",
        "duration",
        "weight",
        "mass",
        "distance",
        "height",
        "length",
        "width",
        "area",
        "volume",
        "capacity",
        "power",
        "energy",
        "battery",
        "calories",
        "sugar",
        "water",
        "temperature",
    ];
    if NON_MONETARY_QUANTITIES
        .iter()
        .any(|w| contains_ascii_word(ql, w))
    {
        return false;
    }
    if contains_ascii_word(ql, "how much is")
        || contains_ascii_word(ql, "how much are")
        || contains_ascii_word(ql, "how much was")
        || contains_ascii_word(ql, "how much were")
        || contains_ascii_word(ql, "how much for")
    {
        return true;
    }
    // Bare "how much?" at the end of a query.
    let trimmed = ql.trim_end_matches(|c: char| !c.is_alphanumeric());
    trimmed.ends_with("how much")
}

/// Detect standalone Japanese interrogative `"いつ"` ("when"), excluding non-interrogative
/// compounds such as `"いつも"`, `"いつか"`, `"いつでも"`, `"こいつ"`, `"あいつ"`, `"そいつ"`, `"どいつ"`,
/// and compound verbs like `"おもいつく"`, `"おいつく"`, `"くいつく"`, `"すいつく"`.
fn contains_standalone_itsu(query: &str) -> bool {
    let needle = "いつ";
    for (idx, _) in query.match_indices(needle) {
        let prev = query[..idx].chars().next_back();
        if let Some(p) = prev {
            if matches!(p, 'こ' | 'そ' | 'あ' | 'ど') {
                continue;
            }
        }
        let rest = &query[idx + needle.len()..];
        if let Some(p) = prev {
            if matches!(p, 'も' | 'お' | 'く' | 'す' | 'ぬ')
                && rest.starts_with(['く', 'き', 'け', 'か', 'い'])
            {
                continue;
            }
        }
        if rest.starts_with('も')
            || rest.starts_with("でも")
            || rest.starts_with("しか")
            || rest.starts_with("になく")
            || rest.starts_with("のま")
            || rest.starts_with("の間")
            || rest.starts_with("わる")
            || rest.starts_with("わり")
            || rest.starts_with("わっ")
            || (rest.starts_with('か') && !rest.starts_with("から"))
        {
            continue;
        }
        return true;
    }
    false
}

/// Assess confidence of a `Pack` against a `Store`.
pub fn assess_pack_confidence<T: Tokenizer>(
    store: &Store,
    tokenizer: &T,
    query_text: &str,
    scored: &[(FactId, f64)],
    pack: &Pack,
) -> ConfidenceReport {
    let mut score_map: std::collections::HashMap<FactId, f64> = std::collections::HashMap::new();
    for &(id, s) in scored {
        if s.is_finite() && s >= 0.0 {
            score_map
                .entry(id)
                .and_modify(|cur| *cur = cur.max(s))
                .or_insert(s);
        }
    }
    let hits: Vec<(f64, Vec<TokenId>)> = pack
        .facts
        .iter()
        .filter_map(|id| {
            let f = store.get(*id)?;
            let sc = score_map.get(id).copied().unwrap_or(0.0);
            let toks = match crate::serialize::title_prefix(f, tokenizer) {
                Some(prefix) => {
                    let mut combined = tokenizer.encode_text(&prefix);
                    combined.extend_from_slice(&f.block.tokens);
                    combined
                }
                None => f.block.tokens.clone(),
            };
            Some((sc, toks))
        })
        .collect();
    assess_hit_confidence(tokenizer, query_text, &hits)
}

/// Attribute-aware U4 gate (extracted from `Babelea-Minidora v0.4.0`):
/// blocks entity-shared missing-attribute traps (e.g. price/cost queries against non-monetary
/// facts, date/when queries against undated facts, phone queries against non-contact facts).
pub fn violates_interrogative_attribute_gate(query: &str, evidence_texts: &[String]) -> bool {
    if evidence_texts.is_empty() {
        return false;
    }
    let ql = query.to_ascii_lowercase();

    let asks_price = query.contains("いくら")
        || query.contains("何円")
        || query.contains("値段")
        || query.contains("料金")
        || query.contains("コスト")
        || query.contains("費用")
        || how_much_asks_price(&ql)
        || contains_ascii_word(&ql, "monthly cost")
        || contains_ascii_word(&ql, "monthly price")
        || contains_ascii_word(&ql, "price of")
        || contains_ascii_word(&ql, "admission fee");
    if asks_price {
        let has_money = evidence_texts.iter().any(|s| {
            let sl = s.to_ascii_lowercase();
            s.contains('円')
                || s.contains("ドル")
                || s.contains("無料")
                || s.contains("有料")
                || s.contains("料金")
                || s.contains("値段")
                || s.contains("価格")
                || s.contains("予算")
                || s.contains("入館料")
                || s.contains(['$', '¥', '￥', '＄', '€', '£'])
                || contains_ascii_word(&sl, "dollar")
                || contains_ascii_word(&sl, "dollars")
                || contains_ascii_word(&sl, "usd")
                || contains_ascii_word(&sl, "yen")
                || contains_ascii_word(&sl, "jpy")
                || contains_ascii_word(&sl, "eur")
                || contains_ascii_word(&sl, "euro")
                || contains_ascii_word(&sl, "euros")
                || contains_ascii_word(&sl, "cost")
                || contains_ascii_word(&sl, "costs")
                || contains_ascii_word(&sl, "price")
                || contains_ascii_word(&sl, "prices")
                || contains_ascii_word(&sl, "priced")
                || contains_ascii_word(&sl, "fee")
                || contains_ascii_word(&sl, "fees")
                || contains_ascii_word(&sl, "free")
        });
        if !has_money {
            return true;
        }
    }

    let asks_time = contains_standalone_itsu(query)
        || query.contains("何時")
        || query.contains("何日")
        || query.contains("何曜日")
        || query.contains("有効期限")
        || ql.starts_with("when ")
        || contains_ascii_word(&ql, "what time")
        || contains_ascii_word(&ql, "expiration date");
    if asks_time {
        let has_time = evidence_texts.iter().any(|s| {
            let sl = s.to_ascii_lowercase();
            s.chars()
                .any(|c| c.is_ascii_digit() || ('０'..='９').contains(&c))
                || s.contains("曜日")
                || s.contains("昨日")
                || s.contains("明日")
                || s.contains("今日")
                || s.contains("深夜")
                || s.contains("午前")
                || s.contains("午後")
                || contains_ascii_word(&sl, "monday")
                || contains_ascii_word(&sl, "tuesday")
                || contains_ascii_word(&sl, "wednesday")
                || contains_ascii_word(&sl, "thursday")
                || contains_ascii_word(&sl, "friday")
                || contains_ascii_word(&sl, "saturday")
                || contains_ascii_word(&sl, "sunday")
                || contains_ascii_word(&sl, "today")
                || contains_ascii_word(&sl, "tomorrow")
                || contains_ascii_word(&sl, "yesterday")
                || contains_ascii_word(&sl, "second")
                || contains_ascii_word(&sl, "seconds")
                || contains_ascii_word(&sl, "minute")
                || contains_ascii_word(&sl, "minutes")
                || contains_ascii_word(&sl, "hour")
                || contains_ascii_word(&sl, "hours")
                || contains_ascii_word(&sl, "hourly")
                || contains_ascii_word(&sl, "day")
                || contains_ascii_word(&sl, "days")
                || contains_ascii_word(&sl, "daily")
                || contains_ascii_word(&sl, "week")
                || contains_ascii_word(&sl, "weeks")
                || contains_ascii_word(&sl, "weekly")
                || contains_ascii_word(&sl, "month")
                || contains_ascii_word(&sl, "months")
                || contains_ascii_word(&sl, "monthly")
                || contains_ascii_word(&sl, "year")
                || contains_ascii_word(&sl, "years")
                || contains_ascii_word(&sl, "yearly")
                || contains_ascii_word(&sl, "annual")
        });
        if !has_time {
            return true;
        }
    }

    let asks_phone = query.contains("電話番号")
        || contains_ascii_word(&ql, "phone number")
        || contains_ascii_word(&ql, "telephone");
    if asks_phone {
        let has_phone = evidence_texts.iter().any(|s| {
            let sl = s.to_ascii_lowercase();
            s.contains("電話")
                || contains_ascii_word(&sl, "tel")
                || contains_ascii_word(&sl, "phone")
                || contains_ascii_word(&sl, "telephone")
        });
        if !has_phone {
            return true;
        }
    }

    false
}

/// Gate packed text: returns [`INSUFFICIENT_EVIDENCE_SENTINEL`] when confidence
/// is [`PackConfidence::Insufficient`], otherwise returns `packed_text`.
pub fn gate_pack_text(confidence: &ConfidenceReport, packed_text: &str) -> String {
    if confidence.level == PackConfidence::Insufficient {
        INSUFFICIENT_EVIDENCE_SENTINEL.to_string()
    } else {
        packed_text.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::atomize::SentenceAtomizer;
    use crate::index::Index;
    use crate::ingest::ingest;
    use crate::retrieve::retrieve;
    use crate::tokenizer::{NaiveTokenizer, Tokenizer};

    fn store_with_facts() -> (Store, Index, NaiveTokenizer) {
        let mut store = Store::new();
        let mut index = Index::new();
        let tok = NaiveTokenizer;
        // Fillers make generic words ("the", "and") genuinely generic.
        for i in 0..40 {
            ingest(
                &mut store,
                &mut index,
                &SentenceAtomizer,
                &tok,
                &format!("the topic{i} and the summary{i} cover the agenda{i} and the minutes{i}"),
                "filler",
                0,
            );
        }
        ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "check_aabb_collision returns true when the hitbox of one entity overlaps the hitbox of another entity",
            "code",
            0,
        );
        (store, index, tok)
    }

    #[test]
    fn gate_empties_pack_for_unrelated_query() {
        let (store, index, tok) = store_with_facts();
        // Shares only generic tokens ("the", "and") with the store.
        let q = tok.encode_text("push the branch and rebase the remote");
        let scored = retrieve(&index, &store, &q, 64);
        assert!(
            !scored.is_empty(),
            "weak hits exist; the gate, not retrieval, must empty the pack"
        );
        let p = pack(&store, &index, &tok, &q, &scored, &PackConfig::default());
        assert!(p.facts.is_empty());
        assert_eq!(p.total_tokens, 0);
    }

    #[test]
    fn relative_floor_stops_pack_below_half_top_score() {
        // Pack precision (SPEC §12.5): candidates far below the top
        // score are not packed even with budget to spare; disabling
        // the floor reproduces the fill-the-budget behaviour.
        let (store, index, tok) = store_with_facts();
        let q = tok.encode_text("check_aabb_collision hitbox cover");
        let scored = retrieve(&index, &store, &q, 64);
        let top = scored.first().map(|(_, s)| *s).unwrap_or(0.0);
        assert!(top > 0.0);
        let cfg = PackConfig {
            budget_tokens: 2000,
            ..PackConfig::default()
        };
        let p = pack(&store, &index, &tok, &q, &scored, &cfg);
        let score_of = |id: &FactId| {
            scored
                .iter()
                .find(|(sid, _)| sid == id)
                .map(|(_, s)| *s)
                .unwrap_or(0.0)
        };
        assert!(!p.facts.is_empty());
        assert!(
            p.facts.iter().all(|id| score_of(id) >= top * cfg.min_relative_score),
            "no packed fact below the relative floor"
        );
        let cfg_off = PackConfig {
            budget_tokens: 2000,
            min_relative_score: 0.0,
            // The marginal-gain floor is the same floor applied
            // to saturated gain (cycle 4); disabling the floor
            // means disabling both.
            min_marginal_gain_ratio: 0.0,
            entity_saturation: 1.0,
            ..PackConfig::default()
        };
        let p_off = pack(&store, &index, &tok, &q, &scored, &cfg_off);
        assert!(
            p_off.facts.len() > p.facts.len(),
            "floor off fills more of the budget ({} vs {})",
            p_off.facts.len(),
            p.facts.len()
        );
    }

    #[test]
    fn gate_disabled_packs_the_weak_hits() {
        let (store, index, tok) = store_with_facts();
        let q = tok.encode_text("push the branch and rebase the remote");
        let scored = retrieve(&index, &store, &q, 64);
        let cfg = PackConfig {
            min_top_score: 0.0,
            ..PackConfig::default()
        };
        let p = pack(&store, &index, &tok, &q, &scored, &cfg);
        assert!(
            !p.facts.is_empty(),
            "with the gate off the weak hits are packed"
        );
    }

    #[test]
    fn gate_keeps_pack_for_related_query() {
        let (store, index, tok) = store_with_facts();
        let q = tok.encode_text("check_aabb_collision hitbox");
        let scored = retrieve(&index, &store, &q, 64);
        let p = pack(&store, &index, &tok, &q, &scored, &PackConfig::default());
        assert_eq!(p.facts.len(), 1);
    }

    #[test]
    fn reference_day_prioritizes_currently_valid_fact() {
        // Production capital case (SPEC §11.6): the historical and
        // current capital facts tie on retrieval score. With a
        // reference day, the currently-valid one is packed first —
        // and alone when the budget fits only one fact.
        use crate::resolve::days_from_civil;
        let mut store = Store::new();
        let mut index = Index::new();
        let tok = NaiveTokenizer;
        for i in 0..40 {
            ingest(
                &mut store,
                &mut index,
                &SentenceAtomizer,
                &tok,
                &format!("the topic{i} and the summary{i} cover the agenda{i} and the minutes{i}"),
                "filler",
                0,
            );
        }
        let vichy = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "The capital of France is Vichy (from 1940 to 1944).",
            "wikidata",
            0,
        )[0];
        let paris = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "The capital of France is Paris (from 1945).",
            "wikidata",
            0,
        )[0];
        let q = tok.encode_text("What is the capital of France?");
        let scored = retrieve(&index, &store, &q, 64);
        assert!(scored.iter().any(|(id, _)| *id == vichy));
        assert!(scored.iter().any(|(id, _)| *id == paris));

        let day = days_from_civil(2026, 12, 10);
        // Room for everything: the current capital leads the pack,
        // the historical one is still packed (last phase).
        let cfg = PackConfig {
            budget_tokens: 2000,
            reference_day: Some(day),
            ..PackConfig::default()
        };
        let p = pack(&store, &index, &tok, &q, &scored, &cfg);
        assert_eq!(p.facts.first(), Some(&paris));
        assert!(p.facts.contains(&vichy));
        // Room for one: it is the current capital, not the
        // historical one.
        let cfg_one = PackConfig {
            budget_tokens: 12,
            reference_day: Some(day),
            ..PackConfig::default()
        };
        let p_one = pack(&store, &index, &tok, &q, &scored, &cfg_one);
        assert_eq!(p_one.facts, vec![paris]);
        // Without a reference day both still pack (no priority).
        let p_none = pack(&store, &index, &tok, &q, &scored, &PackConfig::default());
        assert!(p_none.facts.contains(&paris) && p_none.facts.contains(&vichy));
    }

    #[test]
    fn validity_priority_does_not_override_relevance() {
        // Regression (production batch 3, SPEC §11.6): validity
        // priority must arbitrate between values of one assertion,
        // never between assertions. A store full of low-scoring
        // currently-valid facts must not crowd out the query's
        // high-scoring undated gold fact.
        use crate::resolve::days_from_civil;
        let mut store = Store::new();
        let mut index = Index::new();
        let tok = NaiveTokenizer;
        for i in 0..40 {
            ingest(
                &mut store,
                &mut index,
                &SentenceAtomizer,
                &tok,
                &format!("City{i} was founded in Region{i} (from 1990)."),
                "wikidata",
                0,
            );
        }
        let gold = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Albert Einstein was born on 1879-03-14.",
            "wikidata",
            0,
        )[0];
        let q = tok.encode_text("When was Albert Einstein born?");
        let scored = retrieve(&index, &store, &q, 64);
        assert!(scored.iter().any(|(id, _)| *id == gold));
        let cfg = PackConfig {
            budget_tokens: 30,
            reference_day: Some(days_from_civil(2026, 12, 10)),
            ..PackConfig::default()
        };
        let p = pack(&store, &index, &tok, &q, &scored, &cfg);
        assert_eq!(
            p.facts.first(),
            Some(&gold),
            "the gold fact leads despite the crowd of currently-valid facts"
        );
    }

    #[test]
    fn gate_blocks_single_rare_function_token_match_o200k() {
        // Regression (production batch 1, SPEC §11.4): with o200k,
        // the unrelated query "How do I bake a chocolate cake?"
        // scored 11.66 against "World War I is a historical period."
        // through the single rare token " I" (plus " a") and passed
        // the score-only gate. Neither token is a content token, so
        // the content-score gate must empty the pack.
        use crate::tokenizer::O200kTokenizer;
        let tok = O200kTokenizer::new();
        let mut store = Store::new();
        let mut index = Index::new();
        for i in 0..40 {
            ingest(
                &mut store,
                &mut index,
                &SentenceAtomizer,
                &tok,
                &format!("the topic{i} and the summary{i} cover the agenda{i} and the minutes{i}"),
                "filler",
                0,
            );
        }
        ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "World War I is a historical period.",
            "wikidata",
            0,
        );
        let q = tok.encode_text("How do I bake a chocolate cake?");
        let scored = retrieve(&index, &store, &q, 64);
        assert!(
            !scored.is_empty(),
            "the weak hit exists; the gate, not retrieval, must empty the pack"
        );
        let p = pack(&store, &index, &tok, &q, &scored, &PackConfig::default());
        assert!(p.facts.is_empty());
        // A genuinely related query still passes the gate.
        let q2 = tok.encode_text("World War I historical period");
        let scored2 = retrieve(&index, &store, &q2, 64);
        let p2 = pack(&store, &index, &tok, &q2, &scored2, &PackConfig::default());
        assert_eq!(p2.facts.len(), 1);
    }

    #[test]
    fn gate_blocks_single_generic_content_token_o200k() {
        // Regression (production batch 1, SPEC §11.4): "What is a
        // good recipe for pancakes?" reached content score 12.59
        // against "Wikipedia is a digital public good." through the
        // single shared content token "good" (df 1 in the store).
        // One generic word is not evidence: the pack must be empty.
        use crate::tokenizer::O200kTokenizer;
        let tok = O200kTokenizer::new();
        let mut store = Store::new();
        let mut index = Index::new();
        for i in 0..40 {
            ingest(
                &mut store,
                &mut index,
                &SentenceAtomizer,
                &tok,
                &format!("the topic{i} and the summary{i} cover the agenda{i} and the minutes{i}"),
                "filler",
                0,
            );
        }
        ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Wikipedia is a digital public good.",
            "wikidata",
            0,
        );
        let q = tok.encode_text("What is a good recipe for pancakes?");
        let scored = retrieve(&index, &store, &q, 64);
        assert!(!scored.is_empty());
        let p = pack(&store, &index, &tok, &q, &scored, &PackConfig::default());
        assert!(p.facts.is_empty());
        // Two or more shared content tokens pass as before.
        let q2 = tok.encode_text("Wikipedia digital public good");
        let scored2 = retrieve(&index, &store, &q2, 64);
        let p2 = pack(&store, &index, &tok, &q2, &scored2, &PackConfig::default());
        assert_eq!(p2.facts.len(), 1);
    }
    #[test]
    fn gate_japanese_howto_blocked_relevant_passes_o200k() {
        // Japanese gate calibration (SPEC §11.7): with predicate
        // surfaces registered, a Japanese how-to query naming a
        // store entity （チョコレートケーキ) shares entity tokens
        // but no registered predicate word, so the pack is empty;
        // a relevant query sharing the predicate word 首都 packs.
        use crate::ingest::ingest_with_aliases;
        use crate::retrieve::candidates_for_query;
        use crate::tokenizer::O200kTokenizer;
        let tok = O200kTokenizer::new();
        let mut store = Store::new();
        let mut index = Index::new();
        for i in 0..40 {
            ingest(
                &mut store,
                &mut index,
                &SentenceAtomizer,
                &tok,
                &format!("the topic{i} and the summary{i} cover the agenda{i} and the minutes{i}"),
                "filler",
                0,
            );
        }
        let capital_aliases = vec![
            ("France".to_string(), "フランス".to_string()),
            ("Paris".to_string(), "パリ".to_string()),
            ("P36".to_string(), "首都".to_string()),
        ];
        ingest_with_aliases(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "The capital of France is Paris.",
            &capital_aliases,
            "wikidata",
            0,
        );
        let cake_aliases = vec![
            ("Chocolate cake".to_string(), "チョコレートケーキ".to_string()),
            ("P31".to_string(), "分類".to_string()),
        ];
        ingest_with_aliases(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Chocolate cake is a dessert.",
            &cake_aliases,
            "wikidata",
            0,
        );

        let run = |q: &str| {
            let qt = tok.encode_text(q);
            let (scored, _) = candidates_for_query(&store, &index, &tok, q, &[], 64);
            pack(&store, &index, &tok, &qt, &scored, &PackConfig::default())
        };
        assert!(
            run("チョコレートケーキの作り方は？").facts.is_empty(),
            "how-to query must not pack entity facts"
        );
        assert_eq!(run("フランスの首都は？").facts.len(), 1);
    }

    #[test]
    fn gate_japanese_interrogative_route_o200k() {
        // Interrogative-to-property mapping (SPEC §11.7, cycle 4):
        // a relevant Japanese query naming no predicate word packs
        // when its interrogative class matches a candidate's
        // registered property id and a whole entity alias occurs
        // in the query; an unrelated interrogative query naming
        // only an alias fragment （コンビニ for
        // コンビニエンスストア) stays empty.
        use crate::ingest::ingest_with_aliases;
        use crate::retrieve::candidates_for_query;
        use crate::tokenizer::O200kTokenizer;
        let tok = O200kTokenizer::new();
        let mut store = Store::new();
        let mut index = Index::new();
        for i in 0..40 {
            ingest(
                &mut store,
                &mut index,
                &SentenceAtomizer,
                &tok,
                &format!("the topic{i} and the summary{i} cover the agenda{i}"),
                "filler",
                0,
            );
        }
        let facts: [(&str, Vec<(&str, &str)>); 4] = [
            (
                "The official language of France is French.",
                vec![("France", "フランス"), ("P37", "公用語")],
            ),
            (
                "Paris is located in France.",
                vec![("Paris", "パリ"), ("France", "フランス"), ("P131", "所在地")],
            ),
            (
                "Wikipedia was created by Jimmy Wales.",
                vec![("Wikipedia", "ウィキペディア"), ("P170", "作成者")],
            ),
            (
                "Convenience store is located in Japan.",
                vec![
                    ("Convenience store", "コンビニエンスストア"),
                    ("Japan", "日本"),
                    ("P131", "所在地"),
                ],
            ),
        ];
        for (statement, aliases) in facts {
            let aliases: Vec<(String, String)> = aliases
                .into_iter()
                .map(|(a, b)| (a.to_string(), b.to_string()))
                .collect();
            ingest_with_aliases(
                &mut store,
                &mut index,
                &SentenceAtomizer,
                &tok,
                statement,
                &aliases,
                "wikidata",
                0,
            );
        }
        let run = |q: &str| {
            let qt = tok.encode_text(q);
            let (scored, _) = candidates_for_query(&store, &index, &tok, q, &[], 64);
            pack(&store, &index, &tok, &qt, &scored, &PackConfig::default())
        };
        // No predicate word （公用語/所在地/作成者 absent), yet the
        // interrogative class + whole alias qualifies the gold.
        assert!(!run("フランスの言語は？").facts.is_empty());
        assert!(!run("パリはどこにある？").facts.is_empty());
        assert!(!run("ウィキペディアは誰が作った？").facts.is_empty());
        // Alias fragment only: no whole alias, no pack.
        assert!(
            run("近くのコンビニはどこにある？").facts.is_empty(),
            "alias-fragment interrogative query must not pack"
        );
        // Whole alias but no relation evidence at all: no pack.
        assert!(run("フランスの作り方は？").facts.is_empty());
    }

    #[test]
    fn marginal_gain_floor_cuts_band_but_exempts_gold() {
        // Per-entity volume rules (SPEC §12.7): a tied band of
        // same-entity facts with no relation evidence stops
        // packing once its saturated gain falls under the
        // marginal floor, while the predicate-evidence gold fact
        // is exempt and always packs. With the rules off the
        // whole band fills the budget.
        let mut store = Store::new();
        let mut index = Index::new();
        let tok = NaiveTokenizer;
        for i in 0..40 {
            ingest(
                &mut store,
                &mut index,
                &SentenceAtomizer,
                &tok,
                &format!("the topic{i} and the summary{i} cover the agenda{i}"),
                "filler",
                0,
            );
        }
        let gold = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "The capital of France is Paris.",
            "wikidata",
            0,
        )[0];
        let mut scored: Vec<(FactId, f64)> = vec![(gold, 10.0)];
        for i in 0..30 {
            let id = ingest(
                &mut store,
                &mut index,
                &SentenceAtomizer,
                &tok,
                &format!("Person{i} is a citizen of France."),
                "wikidata",
                0,
            )[0];
            scored.push((id, 10.0));
        }
        let q = tok.encode_text("capital of France");
        let cfg = PackConfig {
            budget_tokens: 2000,
            ..PackConfig::default()
        };
        let p = pack(&store, &index, &tok, &q, &scored, &cfg);
        assert!(p.facts.contains(&gold), "exempt gold must pack");
        assert!(
            p.facts.len() < 10,
            "band must stop at the marginal floor, got {} facts",
            p.facts.len()
        );
        let cfg_off = PackConfig {
            budget_tokens: 2000,
            entity_saturation: 1.0,
            min_marginal_gain_ratio: 0.0,
            predicate_evidence_exempt: false,
            ..PackConfig::default()
        };
        let p_off = pack(&store, &index, &tok, &q, &scored, &cfg_off);
        assert!(
            p_off.facts.len() > 20,
            "rules off fills the budget with the band, got {}",
            p_off.facts.len()
        );
    }

    #[test]
    fn top_seed_is_always_packed() {
        // Gain-per-token greedy must not drop the top-scored fact
        // for being longer than its band (SPEC §11.7).
        let (store, index, tok) = store_with_facts();
        let mut ids: Vec<FactId> = store.active_facts().map(|f| f.id).collect();
        ids.sort_unstable();
        // Top candidate: the long collision fact; band: short
        // fillers at a slightly lower score. Budget fits the band
        // many times over but greedy ratio would skip the top fact
        // until the budget is gone.
        // The collision fact is the longest in the store.
        let top_id = store
            .active_facts()
            .max_by_key(|f| f.token_len())
            .map(|f| f.id)
            .expect("collision fact");
        let mut scored: Vec<(FactId, f64)> = vec![(top_id, 100.0)];
        for id in ids.iter().filter(|id| **id != top_id).take(10) {
            scored.push((*id, 99.0));
        }
        let q = tok.encode_text("check_aabb_collision hitbox");
        let cfg = PackConfig {
            budget_tokens: 60,
            min_relative_score: 0.0,
            ..PackConfig::default()
        };
        let p = pack(&store, &index, &tok, &q, &scored, &cfg);
        assert!(p.facts.contains(&top_id), "top seed must be packed: {:?}", p.facts);
    }

    #[test]
    fn derived_band_does_not_claim_predicate_exemption() {
        // Cycle 7: a citizen∘capital conclusion's predicate
        // signature embeds "capital", so with the exemption open
        // to derived facts the whole conclusion band packs on a
        // capital query (the marginal-gain floor never applies
        // to it). Closing the exemption to derived facts subjects
        // the band to the volume rules; the direct gold fact
        // keeps its exemption and packs either way. Scored
        // candidates are given directly (as in the cycle-4
        // marginal-floor test) to isolate the pack rule from
        // small-store score compression.
        let mut store = Store::new();
        let mut index = Index::new();
        let tok = crate::tokenizer::O200kTokenizer::new();
        for i in 0..40 {
            ingest(
                &mut store,
                &mut index,
                &SentenceAtomizer,
                &tok,
                &format!("the topic{i} and the summary{i} cover the agenda{i}"),
                "filler",
                0,
            );
        }
        let gold = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "The capital of France is Paris.",
            "wikidata",
            0,
        )[0];
        for i in 0..30 {
            ingest(
                &mut store,
                &mut index,
                &SentenceAtomizer,
                &tok,
                &format!("Person{i} is a citizen of France."),
                "wikidata",
                0,
            );
        }
        let derived_total = store
            .active_facts()
            .filter(|f| !f.derived_from.is_empty())
            .count();
        assert_eq!(derived_total, 30, "citizen conclusions materialized");
        let query = "capital of France";
        let qt = tok.encode_text(query);
        let mut scored: Vec<(FactId, f64)> = vec![(gold, 10.0)];
        scored.extend(
            store
                .active_facts()
                .filter(|f| !f.derived_from.is_empty())
                .map(|f| (f.id, 10.0)),
        );
        let derived_in = |cfg: &PackConfig| {
            let p = pack(&store, &index, &tok, &qt, &scored, cfg);
            assert!(p.facts.contains(&gold), "gold packs under {cfg:?}");
            p.facts
                .iter()
                .filter(|id| {
                    store
                        .get(**id)
                        .map(|f| !f.derived_from.is_empty())
                        .unwrap_or(false)
                })
                .count()
        };
        let open = PackConfig {
            budget_tokens: 2000,
            min_top_score: 0.0,
            derived_predicate_exempt: true,
            predicate_exempt_requires_subject_anchor: false,
            ..PackConfig::default()
        };
        let closed = PackConfig {
            derived_predicate_exempt: false,
            ..open
        };
        let open_n = derived_in(&open);
        assert!(
            open_n > 10,
            "exemption open: conclusion band fills the pack, got {open_n}"
        );
        assert!(
            derived_in(&closed) <= 3,
            "exemption closed to derived: volume rules cut the band"
        );
    }

    #[test]
    fn object_mention_band_does_not_claim_predicate_exemption() {
        // Cycle 7: predicate evidence alone also matches band
        // facts mentioning the query entity as object ("City{i}
        // is a prefectural capital of Japan" on a capital-of-
        // Japan query). Requiring the fact's subject to be named
        // in the query scopes the exemption to facts about the
        // query entity; the direct gold fact (subject Japan)
        // keeps it. Scored candidates are given directly, as
        // above.
        let mut store = Store::new();
        let mut index = Index::new();
        let tok = crate::tokenizer::O200kTokenizer::new();
        for i in 0..40 {
            ingest(
                &mut store,
                &mut index,
                &SentenceAtomizer,
                &tok,
                &format!("the topic{i} and the summary{i} cover the agenda{i}"),
                "filler",
                0,
            );
        }
        let gold = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "The capital of Japan is Tokyo.",
            "wikidata",
            0,
        )[0];
        let mut band = Vec::new();
        for i in 0..30 {
            band.push(
                ingest(
                    &mut store,
                    &mut index,
                    &SentenceAtomizer,
                    &tok,
                    &format!("City{i} is a prefectural capital of Japan."),
                    "wikidata",
                    0,
                )[0],
            );
        }
        let query = "capital of Japan";
        let qt = tok.encode_text(query);
        let mut scored: Vec<(FactId, f64)> = vec![(gold, 10.0)];
        scored.extend(band.iter().map(|id| (*id, 10.0)));
        let band_in = |cfg: &PackConfig| {
            let p = pack(&store, &index, &tok, &qt, &scored, cfg);
            assert!(p.facts.contains(&gold), "gold packs under {cfg:?}");
            p.facts.iter().filter(|id| band.contains(id)).count()
        };
        let open = PackConfig {
            budget_tokens: 2000,
            min_top_score: 0.0,
            predicate_exempt_requires_subject_anchor: false,
            ..PackConfig::default()
        };
        let scoped = PackConfig {
            predicate_exempt_requires_subject_anchor: true,
            ..open
        };
        let open_n = band_in(&open);
        assert!(open_n > 10, "unscoped: object band fills the pack, got {open_n}");
        assert!(
            band_in(&scoped) <= 3,
            "subject-scoped: volume rules cut the object band"
        );
    }

    #[test]
    fn predicate_class_saturation_cuts_value_leaked_band() {
        // Cycle 13 (SPEC §12.13): an untyped value leaks into
        // the predicate signature ("s occupation is inventor /
        // physicist / …"), so per-signature saturation never
        // discounts the band. Class keying truncates the
        // signature after its copula and the band saturates
        // against itself; the gold fact still packs.
        let mut store = Store::new();
        let mut index = Index::new();
        let tok = NaiveTokenizer;
        for i in 0..40 {
            ingest(
                &mut store,
                &mut index,
                &SentenceAtomizer,
                &tok,
                &format!("the topic{i} and the summary{i} cover the agenda{i}"),
                "filler",
                0,
            );
        }
        let gold = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &tok,
            "Albert Einstein was born in Ulm.",
            "wikidata",
            0,
        )[0];
        let mut band = Vec::new();
        for occ in [
            "inventor", "physicist", "philosopher", "professor",
            "mathematician", "pacifist", "pedagogue", "writer",
            "chemist", "poet",
        ] {
            band.push(
                ingest(
                    &mut store,
                    &mut index,
                    &SentenceAtomizer,
                    &tok,
                    &format!("Albert Einstein's occupation is {occ}."),
                    "wikidata",
                    0,
                )[0],
            );
        }
        let query = "Where was Albert Einstein born?";
        let qt = tok.encode_text(query);
        let mut scored: Vec<(FactId, f64)> = vec![(gold, 10.0)];
        scored.extend(band.iter().map(|id| (*id, 10.0)));
        let band_in = |cfg: &PackConfig| {
            let p = pack(&store, &index, &tok, &qt, &scored, cfg);
            assert!(p.facts.contains(&gold), "gold packs");
            p.facts.iter().filter(|id| band.contains(id)).count()
        };
        let before = PackConfig {
            budget_tokens: 2000,
            min_top_score: 0.0,
            predicate_class_saturation: false,
            ..PackConfig::default()
        };
        let after = PackConfig {
            predicate_class_saturation: true,
            ..before
        };
        assert!(
            band_in(&before) >= 8,
            "per-signature keying leaves the band unsatured"
        );
        assert!(
            band_in(&after) <= 3,
            "class keying saturates the occupation band"
        );
    }
    #[test]
    fn prose_regime_floor_lowers_floors_for_long_candidates() {
        // Cycle 16 (SPEC §12.16): with long (prose) candidates
        // the floor ratio drops to prose_floor_ratio, so a
        // candidate at 0.40 of the top score packs; with the
        // regime rule off the typed 0.55 floor cuts it.
        let tok = crate::tokenizer::O200kTokenizer::new();
        let mut store = Store::new();
        let mut index = Index::new();
        let long = |tag: &str| {
            format!(
                "the {tag} committee reviewed the annual report concerning the budget for the coming year in considerable detail during the lengthy scheduled meeting session"
            )
        };
        let top = ingest(&mut store, &mut index, &SentenceAtomizer, &tok, &long("alpha"), "t", 0)[0];
        let second =
            ingest(&mut store, &mut index, &SentenceAtomizer, &tok, &long("beta"), "t", 0)[0];
        assert!(store.get(top).unwrap().token_len() >= 22);
        let qt = tok.encode_text("committee report budget");
        let scored = vec![(top, 100.0), (second, 40.0)];
        let cfg = PackConfig {
            budget_tokens: 500,
            min_top_score: 0.0,
            saturation: 1.0,
            entity_saturation: 1.0,
            ..PackConfig::default()
        };
        let p = pack(&store, &index, &tok, &qt, &scored, &cfg);
        assert!(p.facts.contains(&second), "prose floor keeps 0.40 candidate");
        let off = PackConfig {
            prose_floor_median_len: 0,
            ..cfg
        };
        let p_off = pack(&store, &index, &tok, &qt, &scored, &off);
        assert!(
            !p_off.facts.contains(&second),
            "typed floor cuts 0.40 candidate"
        );
    }

    #[test]
    fn u4_confidence_gate_distinguishes_grounded_and_insufficient() {
        let tok = crate::tokenizer::O200kTokenizer::new();
        let grounded_hits = vec![
            (4.5, tok.encode_text("Alice moved to Tokyo in 2025")),
            (2.1, tok.encode_text("Alice works at Acme Corp")),
        ];
        let rep = assess_hit_confidence(&tok, "Where did Alice move in 2025?", &grounded_hits);
        assert_eq!(rep.level, PackConfidence::Grounded);
        assert!(rep.query_coverage >= 0.5);
        assert_ne!(gate_pack_text(&rep, "Alice moved to Tokyo"), INSUFFICIENT_EVIDENCE_SENTINEL);

        let unrelated_hits = vec![(0.8, tok.encode_text("Bananas grow in tropical climates"))];
        let rep_bad = assess_hit_confidence(&tok, "What is Alice's quantum algorithm?", &unrelated_hits);
        assert_eq!(rep_bad.level, PackConfidence::Insufficient);
        assert_eq!(gate_pack_text(&rep_bad, "Bananas"), INSUFFICIENT_EVIDENCE_SENTINEL);

        let entity_only = vec![(6.2, tok.encode_text("玄関の傘立てに青い折りたたみ傘を常備しています。"))];
        let rep_trap = assess_hit_confidence(&tok, "青い折りたたみ傘の値段はいくらですか？", &entity_only);
        assert_eq!(rep_trap.level, PackConfidence::Insufficient);

        // v0.5.0: Zero-dict cross-script Katakana <-> ASCII coverage counts toward query_coverage
        let xscript_ev = vec![(4.8, tok.encode_text("User profile cache expires in 300 seconds."))];
        let rep_xscript = assess_hit_confidence(&tok, "キャッシュは300秒ですか？", &xscript_ev);
        assert_eq!(rep_xscript.level, PackConfidence::Grounded);

        // v0.5.0: Chained possessive missing-attribute U4 gate
        let poss_ev = vec![
            (5.1, tok.encode_text("決済APIの担当者は高橋である。")),
            (4.4, tok.encode_text("高橋の内線番号は4512番である。")),
        ];
        let rep_poss = assess_hit_confidence(&tok, "決済APIの担当者の自宅住所はどこですか？", &poss_ev);
        assert_eq!(rep_poss.level, PackConfidence::Insufficient);
    }

    #[test]
    fn issue_71_jp_hiragana_stop_stems_and_interrogative_word_boundaries() {
        let tok = crate::tokenizer::O200kTokenizer::new();

        // 1) Valid Japanese evidence must not suffer false abstention from polite/interrogative bigrams.
        let valid_jp = vec![(4.2, tok.encode_text("東京タワーは港区にある。"))];
        let rep_ok = assess_hit_confidence(&tok, "東京タワーはどこにありますか？", &valid_jp);
        assert_eq!(rep_ok.level, PackConfidence::Grounded);
        assert!(rep_ok.query_coverage >= 0.8);

        // 2) Unrelated Japanese evidence sharing only polite/interrogative hiragana must not false-ground.
        let unrelated_jp = vec![(4.2, tok.encode_text("これはペンがありますか？"))];
        let rep_bad = assess_hit_confidence(&tok, "東京タワーはどこにありますか？", &unrelated_jp);
        assert_eq!(rep_bad.level, PackConfidence::Insufficient);

        // 3) "how much memory" must NOT trigger monetary gate; "coffee" must NOT satisfy "fee".
        assert!(!violates_interrogative_attribute_gate(
            "How much memory does Redis use?",
            &["Redis uses 64MB RAM.".to_string()],
        ));
        assert!(violates_interrogative_attribute_gate(
            "How much is the admission fee?",
            &["The museum cafe serves coffee.".to_string()],
        ));

        // 4) "いつも" must NOT trigger time gate; standalone "いつ" must still trigger it.
        assert!(!violates_interrogative_attribute_gate(
            "いつも使っているエディタは何ですか？",
            &["普段のエディタはNeovimです。".to_string()],
        ));
        assert!(violates_interrogative_attribute_gate(
            "イベントはいつですか？",
            &["イベントは東京会場で開催されます。".to_string()],
        ));

        // 5) "hotel" must NOT satisfy "tel" for phone queries.
        assert!(violates_interrogative_attribute_gate(
            "What is the phone number of the office?",
            &["The hotel is located near the station.".to_string()],
        ));
    }

    #[test]
    fn issue_71_java_purpose_saturation_first_delim_title_conf_algebra_and_nan() {
        let tok = NaiveTokenizer;

        // 1) First-fact delimiter accounting: a 3-token fact fits in budget=3 with total_tokens=3.
        let (mut store, mut index) = (Store::new(), Index::new());
        let ids = ingest(&mut store, &mut index, &SentenceAtomizer, &tok, "alpha beta gamma", "p", 1);
        let cfg_exact = PackConfig {
            budget_tokens: 3,
            min_top_score: 0.0,
            min_relative_score: 0.0,
            min_marginal_gain_ratio: 0.0,
            ..PackConfig::default()
        };
        let p_exact = pack(&store, &index, &tok, &[], &[(ids[0], 5.0)], &cfg_exact);
        assert_eq!(p_exact.facts, vec![ids[0]]);
        assert_eq!(p_exact.total_tokens, 3);

        // 2) NaN and negative scores are filtered cleanly without panicking or corrupting confidence.
        let p_nan = pack(
            &store,
            &index,
            &tok,
            &[],
            &[(ids[0], f64::NAN), (ids[0], -2.0), (ids[0], 3.0)],
            &cfg_exact,
        );
        assert_eq!(p_nan.facts, vec![ids[0]]);
        let bpe = crate::tokenizer::O200kTokenizer::new();
        let rep_nan = assess_hit_confidence(
            &bpe,
            "alpha beta",
            &[(f64::NAN, bpe.encode_text("alpha beta gamma")), (2.5, bpe.encode_text("alpha beta gamma"))],
        );
        assert_eq!(rep_nan.level, PackConfidence::Grounded);
        assert!(rep_nan.top_score.is_finite() && rep_nan.top_score == 2.5);

        // 3) assess_pack_confidence includes source.title via title_prefix.
        let (mut tstore, mut tindex) = (Store::new(), Index::new());
        let tids = crate::ingest::ingest_raw_facts(
            &mut tstore,
            &mut tindex,
            &bpe,
            &[crate::ingest::RawFact {
                statement: "The 2016 season featured ten rounds.".to_string(),
                source_span: (0, 36),
                aliases: Vec::new(),
                title: Some("Blancpain GT Series".to_string()),
            }],
            "motorsport",
            1,
        );
        let tpack = Pack {
            facts: vec![tids[0]],
            total_tokens: 10,
        };
        let trep = assess_pack_confidence(
            &tstore,
            &bpe,
            "Blancpain GT Series 2016",
            &[(tids[0], 4.0)],
            &tpack,
        );
        assert_eq!(trep.level, PackConfidence::Grounded);
        assert!(trep.query_coverage >= 0.75);

        // 4) Java dotted-package "java purpose ..." bypasses class saturation.
        let (mut jstore, mut jindex) = (Store::new(), Index::new());
        let jf1 = crate::ingest::RawFact {
            statement: "java.text::Collator compares locale strings".to_string(),
            source_span: (0, 43),
            aliases: Vec::new(),
            title: None,
        };
        let jf2 = crate::ingest::RawFact {
            statement: "java.text::BreakIterator locates text boundaries".to_string(),
            source_span: (0, 48),
            aliases: Vec::new(),
            title: None,
        };
        let jf3 = crate::ingest::RawFact {
            statement: "java.text::DecimalFormat formats decimal numbers".to_string(),
            source_span: (0, 48),
            aliases: Vec::new(),
            title: None,
        };
        let jids = crate::ingest::ingest_raw_facts(&mut jstore, &mut jindex, &tok, &[jf1, jf2, jf3], "java", 1);
        for (idx, pred) in [
            "java purpose sensitive comparison",
            "java purpose sensitive boundary",
            "java purpose sensitive formatting",
        ]
        .into_iter()
        .enumerate()
        {
            if let Some(mut f) = jstore.remove(jids[idx]) {
                f.predicate = Some(pred.to_string());
                jstore.insert(f);
            }
        }
        let jcfg = PackConfig {
            budget_tokens: 100,
            min_top_score: 0.0,
            min_relative_score: 0.0,
            min_marginal_gain_ratio: 0.6,
            saturation: 0.5,
            predicate_class_saturation: true,
            predicate_evidence_exempt: false,
            ..PackConfig::default()
        };
        let jpack = pack(
            &jstore,
            &jindex,
            &tok,
            &[],
            &[(jids[0], 10.0), (jids[1], 10.0), (jids[2], 10.0)],
            &jcfg,
        );
        assert_eq!(
            jpack.facts.len(),
            3,
            "java purpose signatures must key by full signature rather than truncating to shared class"
        );

        // 5) Algebra-derived exemption remains active when predicate_exempt_requires_subject_anchor = false.
        let (mut astore, mut aindex) = (Store::new(), Index::new());
        let aids = ingest(
            &mut astore,
            &mut aindex,
            &SentenceAtomizer,
            &tok,
            "Tower A is 100 meters tall. Tower A is taller than Tower B.",
            "geo",
            1,
        );
        if let Some(mut f) = astore.remove(aids[1]) {
            f.derived_from = vec![vec![aids[0]]];
            f.predicate = Some("taller than".to_string());
            astore.insert(f);
        }
        let acfg = PackConfig {
            budget_tokens: 100,
            min_top_score: 0.0,
            min_relative_score: 0.0,
            min_marginal_gain_ratio: 0.8,
            saturation: 0.5,
            predicate_evidence_exempt: true,
            derived_predicate_exempt: true,
            predicate_exempt_requires_subject_anchor: false,
            ..PackConfig::default()
        };
        let qt = tok.encode_text("which tower is tallest");
        let apack = pack(
            &astore,
            &aindex,
            &tok,
            &qt,
            &[(aids[0], 10.0), (aids[1], 3.0)],
            &acfg,
        );
        assert!(
            apack.facts.contains(&aids[1]),
            "algebra-derived conclusion must remain exempt from marginal floor when subject anchor is disabled"
        );
    }

    #[test]
    fn issue_71_counterexamples_jp_en_boundary_itsu_and_dup_nan_scores() {
        // 1) JP/EN and digit boundaries in interrogative attribute gate.
        assert!(!violates_interrogative_attribute_gate(
            "月額料金はいくらですか？",
            &["プランは100USDです。".to_string()],
        ));
        assert!(!violates_interrogative_attribute_gate(
            "電話番号を教えてください",
            &["代表TEL: 03-1234-5678".to_string()],
        ));
        assert!(!violates_interrogative_attribute_gate(
            "How much is the memory limit?",
            &["The memory limit is 512MB.".to_string()],
        ));
        assert!(!violates_interrogative_attribute_gate(
            "開始時刻はいつですか？",
            &["開始は１０時です。".to_string()],
        ));

        // 2) Standalone "いつ" after particles/nouns ending in に/り/み/し must trigger time gate,
        //    while compound verbs ("おもいつく") must not.
        assert!(violates_interrogative_attribute_gate(
            "東京にいつ着きますか？",
            &["東京駅は千代田区にあります。".to_string()],
        ));
        assert!(violates_interrogative_attribute_gate(
            "締め切りいつですか？",
            &["提出先は事務局です。".to_string()],
        ));
        assert!(!violates_interrogative_attribute_gate(
            "アイデアをおもいつくコツは？",
            &["散歩すると発想が広がります。".to_string()],
        ));

        // 3) Duplicate FactId with trailing NaN/negative score must not corrupt assess_pack_confidence.
        let bpe = crate::tokenizer::O200kTokenizer::new();
        let (mut store, mut index) = (Store::new(), Index::new());
        let ids = ingest(
            &mut store,
            &mut index,
            &SentenceAtomizer,
            &bpe,
            "Tokyo Tower is in Minato.",
            "geo",
            1,
        );
        let p = Pack {
            facts: vec![ids[0]],
            total_tokens: 6,
        };
        let rep = assess_pack_confidence(
            &store,
            &bpe,
            "Tokyo Tower Minato",
            &[(ids[0], 3.5), (ids[0], f64::NAN), (ids[0], -1.0)],
            &p,
        );
        assert_eq!(rep.level, PackConfidence::Grounded);
        assert_eq!(rep.top_score, 3.5);
    }
}

