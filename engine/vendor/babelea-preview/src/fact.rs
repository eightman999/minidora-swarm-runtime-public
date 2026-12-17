//! Core data types: the atomic fact as stored in token space.

/// Token identifier in the paired tokenizer's vocabulary.
/// The pack delimiter is declared per tokenizer binding
/// (`tokenizer::Tokenizer::delimiter`), not fixed here.
pub type TokenId = u32;

/// Days since the Unix epoch. All dates are stored resolved to absolute
/// days at write time; relative dates never enter the store.
pub type Day = i64;

/// Stable fact identifier, derived from the fact's token block content.
pub type FactId = u64;

/// A fact stored as one independently tokenized block.
///
/// The block is tokenized on its own at ingest, so its token sequence is
/// invariant: it never changes with position or neighbouring facts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenBlock {
    pub tokens: Vec<TokenId>,
}

impl TokenBlock {
    pub fn len(&self) -> usize {
        self.tokens.len()
    }
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }
}

/// Kind of a fact, used for typed-term weighting at retrieval time.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FactKind {
    Assertion,
    Event,
    Preference,
    Instruction,
}

/// Kind of an entity mention, used for typed-term weighting.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum EntityKind {
    Person,
    Place,
    Date,
    Number,
    Organization,
    Other,
}

/// A typed entity mention inside a fact.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entity {
    /// Surface form as it appeared at the ingest boundary.
    pub surface: String,
    pub kind: EntityKind,
    /// Token ids of the surface form in the paired tokenizer, plus
    /// the token ids of any alias forms registered for this entity
    /// at write time (see `ingest::RawFact::aliases`).
    pub token_ids: Vec<TokenId>,
    /// Token sequences of the alias forms registered for this
    /// entity, one sequence per alias text. Kept as sequences (not
    /// folded into the surface token bag) so anchor matching can
    /// require a whole-alias match: the bag makes フランス
    /// contiguous inside Paris's descriptive alias フランスの首都,
    /// which tied every Paris fact with the France-capital gold
    /// fact at one score (SPEC §11.7).
    pub alias_token_seqs: Vec<Vec<TokenId>>,
}

/// Kind of a typed relation edge (SPEC §9.2). The first adopted
/// type is `LocatedIn` (part-of): the relation located-in
/// propagation (§9.5) composes through. `BornIn`, `DiedIn`, and
/// `HeadquarteredIn` are the place-valued relations whose object
/// a located-in edge can lift to an ancestor place ("born in
/// Ulm" + "Ulm located in Germany" ⇒ "born in Germany").
/// `CitizenOf`, `Capital`, `CreatedBy`, and `CountryOfOrigin`
/// are the non-place relations of the closed composition set
/// (§9.6): citizen-of ∘ capital, country-of-origin ∘ capital,
/// created-by ∘ born-in. They are typed so derivation can find
/// them; composition conclusions are terminal (they carry no
/// relation edge and never compose further).
///
/// Cycle 18 (§12.18) adds the emergence algebra kinds:
/// `SubclassOf`, `PartOf`, `DependsOn`, `Requires`, `Before`,
/// and `Comparative` are transitive; `SubclassOf` also inherits
/// `Requires`/`DependsOn` attributes from its superclass;
/// `Requires`/`DependsOn` composed with `Unavailable` mints a
/// terminal cannot-be-satisfied conclusion; `UniversalIsA`
/// ("Every A is a B") is transitive and composes with `NoIsA`
/// ("No B is a C") into `NoIsA`. These frames do not occur in
/// the batch-3 production statements (counted, §12.18), so the
/// algebra is inert there by construction.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RelationKind {
    LocatedIn,
    BornIn,
    DiedIn,
    HeadquarteredIn,
    CitizenOf,
    Capital,
    CreatedBy,
    CountryOfOrigin,
    SubclassOf,
    PartOf,
    DependsOn,
    Requires,
    Before,
    Comparative,
    Unavailable,
    UniversalIsA,
    NoIsA,
}

impl RelationKind {
    /// The statement frame this relation is rendered with — the
    /// closed template set derivation types and renders by. The
    /// production library's conversion templates (SPEC §11.2) use
    /// exactly these frames; a general fact stating one of them
    /// ("Alice was born in Kyoto.") is typed the same way. Two
    /// kinds are stated inverted in the production templates —
    /// "The capital of France is Paris." asserts
    /// `Capital { France, Paris }`, "The country of origin of
    /// pizza is Italy." asserts `CountryOfOrigin { pizza, Italy }`
    /// — so ingest types those by their prefix form, not by this
    /// frame; the frame here is only the subject–object rendering
    /// and is never used to parse or render those two kinds.
    pub fn frame(self) -> &'static str {
        match self {
            RelationKind::LocatedIn => " is located in ",
            RelationKind::BornIn => " was born in ",
            RelationKind::DiedIn => " died in ",
            RelationKind::HeadquarteredIn => " is headquartered in ",
            RelationKind::CitizenOf => " is a citizen of ",
            RelationKind::Capital => " has capital ",
            RelationKind::CreatedBy => " was created by ",
            RelationKind::CountryOfOrigin => " has country of origin ",
            RelationKind::SubclassOf => " is a subclass of ",
            RelationKind::PartOf => " is part of ",
            RelationKind::DependsOn => " depends on ",
            RelationKind::Requires => " requires ",
            RelationKind::Before => " happened before ",
            // Comparative, Unavailable, UniversalIsA, and NoIsA
            // are typed by their own forms in ingest (the
            // comparative adjective rides in RelationEdge::label)
            // and rendered by derive::render_edge; these frames
            // are never used to parse or render them.
            RelationKind::Comparative => " than ",
            RelationKind::Unavailable => " is unavailable",
            RelationKind::UniversalIsA => " is a ",
            RelationKind::NoIsA => " is a ",
        }
    }

    /// Whether this relation composes with itself (cycle 18,
    /// §12.18): `A <kind> B` + `B <kind> C` ⇒ `A <kind> C`.
    /// Comparative additionally requires the same adjective
    /// (`RelationEdge::label`); located-in transitivity already
    /// runs through place-valued propagation (§9.5) and is not
    /// repeated here.
    pub fn is_transitive(self) -> bool {
        matches!(
            self,
            RelationKind::SubclassOf
                | RelationKind::PartOf
                | RelationKind::DependsOn
                | RelationKind::Requires
                | RelationKind::Before
                | RelationKind::Comparative
                | RelationKind::UniversalIsA
        )
    }

    /// Whether same-kind facts with different objects coexist
    /// instead of superseding each other: containment and the
    /// cycle-18 algebra relations are multi-valued (a module
    /// depends on many modules; a class has several
    /// superclasses). The §9.6 composition kinds and
    /// `Unavailable` keep ordinary supersession.
    pub fn is_multi_valued(self) -> bool {
        self.is_place_valued()
            || matches!(
                self,
                RelationKind::SubclassOf
                    | RelationKind::PartOf
                    | RelationKind::DependsOn
                    | RelationKind::Requires
                    | RelationKind::Before
                    | RelationKind::Comparative
                    | RelationKind::UniversalIsA
                    | RelationKind::NoIsA
            )
    }

    /// Whether this relation's object is a place a located-in
    /// edge can lift (§9.5). Place-valued relations are
    /// multi-valued containment assertions for supersession
    /// purposes; the composition kinds are not — a capital
    /// succession must still supersede the old capital (§9.6).
    pub fn is_place_valued(self) -> bool {
        matches!(
            self,
            RelationKind::LocatedIn
                | RelationKind::BornIn
                | RelationKind::DiedIn
                | RelationKind::HeadquarteredIn
        )
    }

    /// Wikidata property ids this relation corresponds to, for
    /// cross-checking against registered predicate ids when the
    /// ingest boundary supplied them.
    pub fn property_ids(self) -> &'static [&'static str] {
        match self {
            // P17 (country) and P131 (located in the administrative
            // territorial entity) render with the same frame and
            // are both part-of edges for derivation.
            RelationKind::LocatedIn => &["P17", "P131"],
            RelationKind::BornIn => &["P19"],
            RelationKind::DiedIn => &["P20"],
            RelationKind::HeadquarteredIn => &["P159"],
            RelationKind::CitizenOf => &["P27"],
            RelationKind::Capital => &["P36"],
            RelationKind::CreatedBy => &["P170"],
            RelationKind::CountryOfOrigin => &["P495"],
            RelationKind::SubclassOf => &["P279"],
            RelationKind::PartOf => &["P361"],
            // No registered property mapping: statements carrying
            // predicate ids never type as these kinds, so a
            // production statement whose value happens to contain
            // the frame words cannot enter the algebra.
            RelationKind::DependsOn
            | RelationKind::Requires
            | RelationKind::Before
            | RelationKind::Comparative
            | RelationKind::Unavailable
            | RelationKind::UniversalIsA
            | RelationKind::NoIsA => &[],
        }
    }
}

/// A typed relation edge carried by a fact (SPEC §9.2): the fact
/// asserts `subject <kind> object`, with both surfaces as they
/// appear in the statement. Present only when ingest could type
/// the statement deterministically (closed frame set, see
/// [`RelationKind::frame`]); most facts carry none.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RelationEdge {
    pub kind: RelationKind,
    pub subject: String,
    pub object: String,
    /// Relation qualifier the kind alone does not carry: the
    /// comparative adjective for `Comparative` ("taller"),
    /// `None` for every other kind. Transitive composition of
    /// comparatives requires equal labels — taller-than does
    /// not compose with heavier-than.
    pub label: Option<String>,
}

/// Reference back to the verbatim source a fact was atomized from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceRef {
    /// Source pack identifier (a batch id, not reader-facing text).
    pub pack: String,
    /// Byte span (start, end) of the source text this fact came from.
    pub span: (usize, usize),
    /// Human title of the source the fact was atomized from (cycle
    /// 17, SPEC §12.17): the paragraph/article title on prose
    /// ingest, registered at write time via
    /// `ingest::ingest_with_title`. `None` on typed surfaces
    /// (production statements, coding spec facts), whose source
    /// pack names are batch ids. When present, pack serialization
    /// prefixes the fact with `"<title>: "` and charges those
    /// tokens to the budget by default
    /// (`PackConfig::serialize_fact_titles`): a prose sentence
    /// often does not name the entity it is about ("The series is
    /// primarily sponsored by …"), and the reader measured
    /// +0.040 EM from seeing the title at equal pack, still
    /// winning with the title charged to the budget (cycle 16).
    /// The title is also registered as an alias surface at ingest,
    /// so retrieval sees it whether or not it is serialized.
    pub title: Option<String>,
}

/// One atomic fact in the store.
#[derive(Clone, Debug)]
pub struct Fact {
    pub id: FactId,
    pub block: TokenBlock,
    pub entities: Vec<Entity>,
    pub kind: FactKind,
    /// Validity interval of the claim (valid time), resolved at write time.
    pub valid_from: Option<Day>,
    pub valid_to: Option<Day>,
    /// Whether the validity interval was stated by the source itself
    /// (an explicit validity clause at ingest; see
    /// `ingest::parse_validity_clause`), as opposed to a lone
    /// statement date or an end set later by supersession. Two
    /// explicit-interval facts whose intervals do not overlap never
    /// supersede each other (both are true, at different times), and
    /// patch removal never strips an explicit interval end.
    pub validity_explicit: bool,
    /// When the fact entered the store (record time).
    pub recorded_at: Day,
    /// Supersession links. A fact with `superseded_by` set is never packed.
    pub supersedes: Option<FactId>,
    pub superseded_by: Option<FactId>,
    /// Subject key for automatic supersession (draft rule, see
    /// `ingest`): the surface of the fact's first entity in text order,
    /// or the statement's first whitespace-delimited token when the
    /// fact has no entities.
    pub subject: Option<String>,
    /// Predicate signature for automatic supersession (see `ingest`):
    /// the statement's frame words — everything except entity and
    /// date spans — lowercased and punctuation-trimmed. Supersession
    /// only fires between facts whose signatures match, so a birth
    /// fact can never be superseded by a death fact. `None` when the
    /// statement has no frame words (entities and dates only); such
    /// facts share the empty signature and keep the pre-signature
    /// behaviour among themselves.
    pub predicate: Option<String>,
    pub source: SourceRef,
    /// Index surface in token space: the block's own tokens plus synonyms
    /// and paraphrase tokens added at write time.
    pub surface_tokens: Vec<TokenId>,
    /// The subset of `surface_tokens` added as case-folded word
    /// forms at write time (cycle 16, SPEC §12.16; see
    /// `retrieve::folded_word_tokens`). Kept separately so the
    /// relevance gate can exclude them: folded forms are a
    /// ranking normalisation, not evidence the query is about
    /// the fact — counting them as shared content tokens let
    /// unrelated queries through the gate on a single folded
    /// word. Empty when surface folding is off.
    pub folded_tokens: Vec<TokenId>,
    /// Write-time predicate-surface registrations, in token space:
    /// token sequences of the relation words this fact was asserted
    /// through (for the production library, the Japanese labels of
    /// its Wikidata property — 首都, 公用語, 生まれ). Registered at
    /// ingest from alias pairs keyed by property id; empty when no
    /// predicate structure was registered. The relevance gate uses
    /// them as the relation-side evidence for CJK queries (SPEC
    /// §11.7): sharing an entity name alone is not evidence the
    /// query asks about a stored relation. Sequences shorter than
    /// two characters are not registered (a lone 国 or 都 is a
    /// fragment, not a relation word).
    pub predicate_token_seqs: Vec<Vec<TokenId>>,
    /// Structured identifiers of the relation(s) this fact was
    /// asserted through, as registered at ingest (for the
    /// production library, Wikidata property ids — `P36` capital,
    /// `P37` official language). Empty when no predicate structure
    /// was registered. Kept beside [`Fact::predicate_token_seqs`]
    /// because the two answer different gate questions: the token
    /// sequences say whether the query names the relation in words
    /// （首都）, the ids say whether the relation's *answer type*
    /// matches the query's interrogative （どこ asks for a place,
    /// いつ for a date) when the query names no relation word at
    /// all (SPEC §11.7, cycle 4). Unlike the token sequences, an
    /// id is registered even when its label is a single character
    /// （国 for `P17`): the id is structure, not a word fragment.
    pub predicate_ids: Vec<String>,
    /// Typed relation edge this fact asserts, when ingest could
    /// type it (SPEC §9.2; see [`RelationEdge`]). Derivation
    /// (§9.3) composes located-in edges through place-valued
    /// relations; untyped facts never participate.
    pub relation: Option<RelationEdge>,
    /// Provenance of a derived fact (SPEC §9.3): alternative
    /// premise sets this fact was materialized from at write time
    /// — one inner list per derivation path, each holding the
    /// premise fact ids of that path. Empty for directly ingested
    /// facts. A derived fact never outlives its premises: when
    /// every path has a premise superseded or removed with its
    /// patch, the derived fact is retracted in the same operation
    /// (see `derive`); a path with a dead premise is pruned while
    /// another path still stands.
    pub derived_from: Vec<Vec<FactId>>,
    /// Distinct hashes of the fact's ASCII words (statement,
    /// source title, and alias texts; lowercased, split on
    /// non-alphanumeric), registered at write time for the
    /// word-level candidate channel (cycle 17, SPEC §12.17).
    /// Word identity is what BPE token matching loses on case
    /// and boundary forms; the channel is prose-regime gated, so
    /// typed surfaces never rank by it. Non-ASCII words are not
    /// hashed: CJK matching is already calibrated in token
    /// space. See `word_hashes`.
    pub word_hashes: Vec<u64>,
    /// Derivation depth: 0 for directly ingested facts, else one
    /// more than the deepest premise of the first derivation path.
    /// Closure is bounded by a fixed depth cap (see `derive`).
    pub derivation_depth: u8,
}

impl Fact {
    /// Cost of this fact against a token budget, in exact tokens.
    pub fn token_len(&self) -> usize {
        self.block.len()
    }
}

/// FNV-1a hash, used for content-derived ids and the naive test tokenizer.
pub fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// Distinct hashes of the ASCII words in `text` (lowercased,
/// split on non-alphanumeric, so identifiers split at `_`):
/// the word-channel identity of a fact or query (cycle 17).
/// FNV-1a over the lowercase word bytes; collisions only merge
/// two words' document frequencies, they cannot mint evidence
/// the query did not name beyond a hash clash.
pub fn word_hashes(text: &str) -> Vec<u64> {
    let mut out: Vec<u64> = Vec::new();
    for word in text.split(|c: char| !c.is_alphanumeric()) {
        if word.is_empty() || !word.is_ascii() {
            continue;
        }
        let h = fnv1a(word.to_lowercase().as_bytes());
        if !out.contains(&h) {
            out.push(h);
        }
    }
    out
}

/// Derive a fact id from its token block.
pub fn fact_id_for(block: &TokenBlock) -> FactId {
    let mut bytes = Vec::with_capacity(block.tokens.len() * 4);
    for t in &block.tokens {
        bytes.extend_from_slice(&t.to_le_bytes());
    }
    fnv1a(&bytes)
}

/// Derive a fact id scoped to its source pack and optional article title,
/// preventing identical statements from distinct packs or titled articles
/// from colliding and overwriting each other in the store.
pub fn fact_id_for_source(
    block: &TokenBlock,
    source_pack: &str,
    title: Option<&str>,
) -> FactId {
    let mut bytes = Vec::with_capacity(
        block.tokens.len() * 4 + source_pack.len() + title.map_or(0, str::len) + 4,
    );
    for t in &block.tokens {
        bytes.extend_from_slice(&t.to_le_bytes());
    }
    bytes.push(0xff);
    bytes.extend_from_slice(source_pack.as_bytes());
    bytes.push(0xfe);
    if let Some(t) = title {
        bytes.extend_from_slice(t.as_bytes());
    }
    fnv1a(&bytes)
}
