//! Conversational Memory Index & Query-Focused Excerpt Packer (`MemoryIndex`).
//!
//! Designed for multi-session conversational logs (e.g., agent chat histories,
//! LoCoMo, LongMemEval) under a strict token budget (e.g., 500 `o200k_base`
//! tokens):
//! 1. **Write-time**: normalizes dates (`normalize_text`), parses speaker roles
//!    (`Speaker: body`), indexes morphological content stems (2-pass stemming
//!    with silent-`e` normalization, doubled-consonant collapse, irregular verb
//!    lemmatization, and hyphen-joined compounds) + content bigrams + session
//!    calendar dates (year/month) + temporal cues + per-session turn adjacency,
//!    and defers exact BPE encoding lazily until candidate packing.
//! 2. **Query-time**: combines stemmed BM25 (`k1=1.2, b=0.5`), OOV fuzzy/prefix
//!    typo & abbreviation recovery, length-normalized capped concept/hypernym
//!    expansion, bigram proximity, temporal-query cue & relative date-window
//!    matching (`query_day`), same-session adjacent-turn resonance (`±1`/`±2`),
//!    session-level topical gravity, 1-hop rare-stem bridge expansion, and
//!    post-propagation speaker-role attribution.
//! 3. **Budgeted packing**: greedily selects turns by submodular query-stem
//!    coverage and packs the highest-scoring contiguous `o200k_base` token
//!    excerpt (`<= max_excerpt_tokens`) per turn within the exact
//!    `budget_tokens` cap.

use crate::fact::{Day, TokenId};
use crate::normalize::normalize_text;
use crate::resolve::civil_from_days;
use crate::text_norm::{bm25_term_score, char_trigrams, is_stopword, light_stem, submodular_marginal_gain};
pub use crate::text_norm::content_stems;
use crate::tokenizer::Tokenizer;
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

#[derive(Debug)]
pub struct MemoryTurn {
    pub session_id: String,
    pub turn_id: String,
    pub day: Day,
    norm_text: String,
    tokens_cache: OnceLock<Vec<TokenId>>,
    speaker: Option<String>,
    speaker_stem: Option<String>,
    stem_tf: HashMap<String, usize>,
    bigrams: HashSet<(String, String)>,
    stem_len: f64,
    pos_in_session: usize,
    has_temporal_cue: bool,
}

impl MemoryTurn {
    fn tokens<T: Tokenizer>(&self, tokenizer: &T) -> &[TokenId] {
        self.tokens_cache
            .get_or_init(|| tokenizer.encode_text(&self.norm_text))
    }
}

#[derive(Clone, Debug)]
pub struct MemoryPackHit {
    pub session_id: String,
    pub turn_id: String,
    pub score: f64,
    pub excerpt_tokens: Vec<TokenId>,
}

#[derive(Clone, Debug)]
pub struct MemoryPack {
    pub hits: Vec<MemoryPackHit>,
    pub tokens: Vec<TokenId>,
    pub total_tokens: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct MemoryConfig {
    pub budget_tokens: usize,
    pub max_excerpt_tokens: usize,
    pub neighbor_weight: f64,
    pub neighbor2_weight: f64,
    pub session_weight: f64,
    pub bridge_weight: f64,
    pub bigram_weight: f64,
    pub temporal_weight: f64,
    pub date_window_weight: f64,
    pub concept_weight: f64,
    pub concept_cap: f64,
    pub speaker_boost: f64,
    pub coverage_weight: f64,
    pub coverage_gamma: f64,
    pub candidate_pool: usize,
}

impl Default for MemoryConfig {
    fn default() -> Self {
        Self {
            budget_tokens: 500,
            max_excerpt_tokens: 8,
            neighbor_weight: 0.35,
            neighbor2_weight: 0.22,
            session_weight: 0.24,
            bridge_weight: 0.30,
            bigram_weight: 0.50,
            temporal_weight: 0.45,
            date_window_weight: 1.80,
            concept_weight: 0.30,
            concept_cap: 3.2,
            speaker_boost: 1.40,
            coverage_weight: 1.6,
            coverage_gamma: 0.20,
            candidate_pool: 200,
        }
    }
}

pub struct MemoryIndex {
    turns: Vec<MemoryTurn>,
    postings: HashMap<String, Vec<usize>>,
    df: HashMap<String, usize>,
    session_turns: HashMap<String, Vec<usize>>,
    speakers: HashSet<String>,
    speaker_stems: HashSet<String>,
    total_stem_len: f64,
    even_stem_len: f64,
    even_count: usize,
    odd_stem_len: f64,
    odd_count: usize,
    lexicon: HashMap<String, Vec<String>>,
    katakana_phon_postings: HashMap<String, Vec<usize>>,
    ascii_phon_postings: HashMap<String, Vec<usize>>,
}

impl Default for MemoryIndex {
    fn default() -> Self {
        Self::new()
    }
}

impl MemoryIndex {
    pub fn new() -> Self {
        Self {
            turns: Vec::new(),
            postings: HashMap::new(),
            df: HashMap::new(),
            session_turns: HashMap::new(),
            speakers: HashSet::new(),
            speaker_stems: HashSet::new(),
            total_stem_len: 0.0,
            even_stem_len: 0.0,
            even_count: 0,
            odd_stem_len: 0.0,
            odd_count: 0,
            lexicon: HashMap::new(),
            katakana_phon_postings: HashMap::new(),
            ascii_phon_postings: HashMap::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.turns.len()
    }

    pub fn is_empty(&self) -> bool {
        self.turns.is_empty()
    }

    /// Registers an optional caller-provided alias / domain-lexicon entry
    /// (empty by default so `MemoryIndex` stays 100% corpus-driven unless opted in).
    /// Both `term` and `expansions` are normalized with the index stemmer.
    pub fn add_alias(&mut self, term: &str, expansions: &[&str]) {
        let keys = content_stems(term);
        let exp_stems: Vec<String> = expansions
            .iter()
            .flat_map(|e| content_stems(e))
            .collect();
        if exp_stems.is_empty() {
            return;
        }
        for key in keys {
            let entry = self.lexicon.entry(key).or_default();
            for es in &exp_stems {
                if !entry.contains(es) {
                    entry.push(es.clone());
                }
            }
        }
    }

    /// Inserts pre-stemmed alias / domain-lexicon entries without re-running the stemmer
    /// (prevents double-stemming non-idempotent stems like `"national"` -> `"nation"` -> `"na"`
    /// when loading or merging `.bmem` shards).
    pub(crate) fn add_alias_stemmed(&mut self, key: &str, expansions: &[String]) {
        if key.is_empty() || !expansions.iter().any(|e| !e.is_empty()) {
            return;
        }
        let entry = self.lexicon.entry(key.to_string()).or_default();
        for es in expansions {
            if !es.is_empty() && !entry.contains(es) {
                entry.push(es.clone());
            }
        }
    }

    /// Batch-registers optional caller-provided alias / domain-lexicon entries.
    pub fn add_aliases<'a>(
        &mut self,
        entries: impl IntoIterator<Item = (&'a str, &'a [&'a str])>,
    ) {
        for (term, exps) in entries {
            self.add_alias(term, exps);
        }
    }

    /// Clears all caller-registered alias / domain-lexicon entries.
    pub fn clear_aliases(&mut self) {
        self.lexicon.clear();
    }

    /// Ingest one conversational turn: parse speaker role, normalize dates,
    /// index morphological stems + irregular lemmas + hyphen compounds +
    /// bigrams + session calendar date (year/month), and update adjacency.
    pub fn add_turn<T: Tokenizer>(
        &mut self,
        _tokenizer: &T,
        session_id: impl Into<String>,
        turn_id: impl Into<String>,
        day: Day,
        text: &str,
    ) -> usize {
        self.add_turn_raw(session_id.into(), turn_id.into(), day, text)
    }

    pub(crate) fn add_turn_raw(
        &mut self,
        session_id: String,
        turn_id: String,
        day: Day,
        text: &str,
    ) -> usize {
        if !turn_id.is_empty() {
            if let Some(existing_indices) = self.session_turns.get(&session_id) {
                for &existing_idx in existing_indices {
                    if self.turns[existing_idx].turn_id == turn_id {
                        return existing_idx;
                    }
                }
            }
        }
        let norm = normalize_text(text, day);
        let has_temp = has_temporal_cue(&norm);

        let (speaker, body) = split_speaker(&norm);
        let speaker_stem = speaker.as_deref().map(light_stem);
        if let Some(ref sp) = speaker {
            self.speakers.insert(sp.clone());
        }
        if let Some(ref ss) = speaker_stem {
            self.speaker_stems.insert(ss.clone());
        }

        let mut stems = content_stems(body);
        let mut bigrams: HashSet<(String, String)> = HashSet::new();
        for w in stems.windows(2) {
            bigrams.insert((w[0].clone(), w[1].clone()));
        }
        if let Some(ref sp) = speaker {
            if sp != "user" && sp != "assistant" {
                let mut sp_seen = HashSet::new();
                for st in content_stems(sp) {
                    if sp_seen.insert(st.clone()) {
                        stems.push(st);
                    }
                }
            }
        }

        // Index session calendar year and month so temporal queries can match
        // turns from that timeframe without bloating the packed token block.
        let (year, month, _dom) = civil_from_days(day);
        stems.push(year.to_string());
        let mn = month_name(month as u8);
        if !mn.is_empty() {
            stems.push(light_stem(mn));
        }

        let stem_len = stems.len().max(1) as f64;
        let mut stem_tf: HashMap<String, usize> = HashMap::new();
        for st in stems {
            *stem_tf.entry(st).or_insert(0) += 1;
        }

        let idx = self.turns.len();
        for st in stem_tf.keys() {
            *self.df.entry(st.clone()).or_insert(0) += 1;
            self.postings.entry(st.clone()).or_default().push(idx);
        }
        for pt in crate::reasoning::extract_phonetic_tokens(body) {
            let list = if pt.is_katakana {
                self.katakana_phon_postings.entry(pt.skeleton).or_default()
            } else {
                self.ascii_phon_postings.entry(pt.skeleton).or_default()
            };
            if list.last().copied() != Some(idx) {
                list.push(idx);
            }
        }
        let sess_vec = self.session_turns.entry(session_id.clone()).or_default();
        let pos_in_session = sess_vec.len();
        sess_vec.push(idx);
        self.total_stem_len += stem_len;
        if pos_in_session % 2 == 0 {
            self.even_stem_len += stem_len;
            self.even_count += 1;
        } else {
            self.odd_stem_len += stem_len;
            self.odd_count += 1;
        }

        self.turns.push(MemoryTurn {
            session_id,
            turn_id,
            day,
            norm_text: norm,
            tokens_cache: OnceLock::new(),
            speaker,
            speaker_stem,
            stem_tf,
            bigrams,
            stem_len,
            pos_in_session,
            has_temporal_cue: has_temp,
        });
        idx
    }

    /// Retrieve and pack turns without a query anchor date.
    pub fn retrieve_and_pack<T: Tokenizer>(
        &self,
        tokenizer: &T,
        query: &str,
        cfg: &MemoryConfig,
    ) -> MemoryPack {
        self.retrieve_and_pack_at(tokenizer, query, None, cfg)
    }

    /// Retrieve and pack turns with an optional query anchor date (`query_day`)
    /// for resolving relative temporal expressions ("10 days ago", "last week",
    /// "two weeks ago", "past month", "this year").
    pub fn retrieve_and_pack_at<T: Tokenizer>(
        &self,
        tokenizer: &T,
        query: &str,
        query_day: Option<Day>,
        cfg: &MemoryConfig,
    ) -> MemoryPack {
        let n_turns = self.turns.len();
        if n_turns == 0 || cfg.budget_tokens == 0 {
            return MemoryPack {
                hits: Vec::new(),
                tokens: Vec::new(),
                total_tokens: 0,
            };
        }

        let raw_q_words: Vec<String> = query
            .split(|c: char| !c.is_alphanumeric())
            .filter(|t| t.len() >= 2)
            .map(|t| t.to_ascii_lowercase())
            .filter(|w| !is_stopword(w))
            .collect();
        let raw_q_stems = content_stems(query);
        let mut q_stems: Vec<String> = Vec::new();
        let mut q_seen = HashSet::new();
        for st in &raw_q_stems {
            if q_seen.insert(st.clone()) {
                q_stems.push(st.clone());
            }
        }
        if q_stems.is_empty() {
            return MemoryPack {
                hits: Vec::new(),
                tokens: Vec::new(),
                total_tokens: 0,
            };
        }

        // Detect named speakers mentioned in query (excluding generic user/assistant),
        // matching both single-stem speakers and multi-stem Japanese / multi-word English speakers.
        let (target_speakers, target_speaker_terms) =
            match_target_speakers(&self.speaker_stems, &q_seen);
        let single_named_speaker =
            target_speakers.len() == 1 && self.speaker_stems.len() >= 2;

        // Detect user/assistant role preference in assistant-dialog logs:
        // either explicit "user:"/"assistant:" prefixes OR asymmetric even/odd turn length
        // (assistant responses are typically 3-10x longer than user turns even without prefixes).
        let explicit_ua = self.speakers.contains("user") && self.speakers.contains("assistant");
        let inferred_ua = !explicit_ua
            && self.even_count >= 10
            && self.odd_count >= 10
            && (self.odd_stem_len / (self.odd_count as f64))
                >= 2.2 * (self.even_stem_len / (self.even_count as f64)).max(1.0);
        let is_user_assistant_log = explicit_ua || inferred_ua;
        let asks_assistant = is_user_assistant_log && asks_about_assistant(query);
        let first_person = is_user_assistant_log && has_first_person(query);

        // Resolve optional relative date window from query + query_day.
        let date_window = query_day.and_then(|qd| parse_relative_date_window(query, qd));

        // Primary lexical terms (exact + OOV fuzzy + abbreviations) vs concept expansion terms.
        let mut primary_terms: Vec<(String, f64)> = Vec::new();
        let mut concept_terms: Vec<(String, f64)> = Vec::new();
        let mut term_seen: HashSet<String> = HashSet::new();

        for st in &q_stems {
            let w = if target_speaker_terms.contains(st) {
                0.20
            } else {
                1.0
            };
            primary_terms.push((st.clone(), w));
            term_seen.insert(st.clone());

            let df_v = self.df.get(st).copied().unwrap_or(0);
            if df_v == 0 {
                for (cand, sim) in self.fuzzy_recover_oov(st) {
                    if term_seen.insert(cand.clone()) {
                        primary_terms.push((cand, 0.75 * sim));
                    }
                }
            }
            for &abbr in expand_abbreviation(st) {
                let ab = light_stem(abbr);
                if self.df.contains_key(&ab) && term_seen.insert(ab.clone()) {
                    primary_terms.push((ab, 0.85));
                }
            }
        }
        for w in &raw_q_words {
            for &abbr in expand_abbreviation(w) {
                let ab = light_stem(abbr);
                if self.df.contains_key(&ab) && term_seen.insert(ab.clone()) {
                    primary_terms.push((ab, 0.85));
                }
            }
        }

        // Corpus-driven Pseudo-Relevance Feedback (PRF) replaces any hardcoded thesaurus:
        // populated after initial BM25 pass below using top-ranked turns' high-IDF stems.

        let q_bigrams: Vec<(String, String)> = raw_q_stems
            .windows(2)
            .filter(|w| !target_speaker_terms.contains(&w[0]) && !target_speaker_terms.contains(&w[1]))
            .map(|w| (w[0].clone(), w[1].clone()))
            .collect();
        let is_temp_q = is_temporal_query(query);

        let n_docs = n_turns as f64;
        let avgdl = (self.total_stem_len / n_docs).max(1.0);
        let k1 = 1.2;
        let b = 0.5;

        let mut base_sc = vec![0.0f64; n_turns];
        let mut concept_sc = vec![0.0f64; n_turns];
        let mut term_idfs = Vec::with_capacity(primary_terms.len());
        let mut matched_per_turn: HashMap<usize, Vec<usize>> = HashMap::new();

        for (qi, (st, weight)) in primary_terms.iter().enumerate() {
            let df_v = *self.df.get(st).unwrap_or(&0) as f64;
            if df_v == 0.0 {
                term_idfs.push(0.0);
                continue;
            }
            let idf = ((n_docs - df_v + 0.5) / (df_v + 0.5) + 1.0).ln();
            term_idfs.push(idf * *weight);
            if let Some(dlist) = self.postings.get(st) {
                for &ti in dlist {
                    let tf = *self.turns[ti].stem_tf.get(st).unwrap_or(&0) as f64;
                    let dl = self.turns[ti].stem_len;
                    base_sc[ti] += (*weight) * bm25_term_score(tf, dl, avgdl, idf, k1, b);
                    matched_per_turn.entry(ti).or_default().push(qi);
                }
            }
        }

        // Cross-script Katakana <-> ASCII phonological Metaphone bridge:
        // Fires strictly when query has Katakana or corpus contains Katakana turns,
        // preserving 100% bit-exact behavior on pure-English LoCoMo / LongMemEval-S.
        let q_phon = crate::reasoning::extract_phonetic_tokens(query);
        let has_q_kata = q_phon.iter().any(|p| p.is_katakana);
        if !q_phon.is_empty() && (has_q_kata || !self.katakana_phon_postings.is_empty()) {
            for qt in &q_phon {
                let target_map = if qt.is_katakana {
                    &self.ascii_phon_postings
                } else {
                    if self.katakana_phon_postings.is_empty() {
                        continue;
                    }
                    &self.katakana_phon_postings
                };
                for (skel, dlist) in target_map {
                    if crate::reasoning::phonetic_skeletons_match(&qt.skeleton, skel) {
                        let df_v = dlist.len() as f64;
                        let idf = ((n_docs - df_v + 0.5) / (df_v + 0.5) + 1.0).ln().max(1.0);
                        let exact_w = if skel == &qt.skeleton { 1.15 } else { 0.90 };
                        for &ti in dlist {
                            let dl = self.turns[ti].stem_len;
                            base_sc[ti] += exact_w * bm25_term_score(1.0, dl, avgdl, idf, k1, b);
                        }
                    }
                }
            }
        }

        // Per-facet Reciprocal Rank Fusion (RRF) across non-speaker primary query terms:
        // ensures multi-hop / multi-clause queries give every high-IDF facet dedicated lift
        // rather than letting one high-TF facet monopolize all top slots.
        let mut rrf_sc = vec![0.0f64; n_turns];
        let mut active_facets = 0usize;
        for (qi, (st, weight)) in primary_terms.iter().enumerate() {
            if *weight < 0.5 || target_speaker_terms.contains(st) {
                continue;
            }
            let df_v = *self.df.get(st).unwrap_or(&0) as f64;
            if df_v == 0.0 {
                continue;
            }
            let idf = term_idfs[qi];
            if idf < 1.5 {
                continue;
            }
            if let Some(dlist) = self.postings.get(st) {
                active_facets += 1;
                let mut facet_hits: Vec<(usize, f64)> = dlist
                    .iter()
                    .map(|&ti| {
                        let tf = *self.turns[ti].stem_tf.get(st).unwrap_or(&0) as f64;
                        let dl = self.turns[ti].stem_len;
                        let mut fsc = bm25_term_score(tf, dl, avgdl, idf, k1, b);
                        if single_named_speaker
                            && self.turns[ti].speaker_stem.as_ref().map(|x| target_speakers.contains(x)).unwrap_or(false) {
                                fsc *= 1.35;
                            }
                        (ti, fsc)
                    })
                    .collect();
                facet_hits.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                for (rank, &(ti, _)) in facet_hits.iter().take(24).enumerate() {
                    rrf_sc[ti] += (idf.min(5.0) * 1.6) / (12.0 + (rank as f64));
                }
            }
        }
        if active_facets >= 2 {
            for ti in 0..n_turns {
                if rrf_sc[ti] > 0.0 {
                    base_sc[ti] += rrf_sc[ti];
                }
            }
        }

        // Role-aware prior for seed selection (prevents verbose assistant essays from
        // dominating PRF / chain seeds on first-person user queries).
        let role_prior = |ti: usize| -> f64 {
            if single_named_speaker {
                let is_target = self.turns[ti]
                    .speaker_stem
                    .as_ref()
                    .map(|x| target_speakers.contains(x))
                    .unwrap_or(false);
                if is_target { 1.35 } else { 0.85 }
            } else if is_user_assistant_log {
                let is_user_turn = if explicit_ua {
                    self.turns[ti].speaker.as_deref() == Some("user")
                } else {
                    self.turns[ti].pos_in_session % 2 == 0
                };
                if is_user_turn {
                    if first_person && !asks_assistant { 1.60 } else { 1.0 }
                } else if asks_assistant {
                    1.20
                } else if first_person {
                    0.35
                } else {
                    1.0
                }
            } else {
                1.0
            }
        };

        // Scale-invariant DF bounds adapting to corpus size.
        let max_rare_df = ((n_docs * 0.04).clamp(6.0, 48.0)) as usize;
        let max_prf_df = ((n_docs * 0.08).clamp(8.0, 64.0)) as usize;

        // 1) Optional caller-injected domain lexicon (empty by default).
        if cfg.concept_weight > 0.0 && !self.lexicon.is_empty() {
            let max_lex_df = ((n_docs * 0.25).max(8.0)) as usize;
            for key in q_stems.iter() {
                if target_speaker_terms.contains(key) {
                    continue;
                }
                if let Some(exps) = self.lexicon.get(key) {
                    for es in exps {
                        if let Some(&df_v) = self.df.get(es) {
                            if df_v > 0 && df_v <= max_lex_df && term_seen.insert(es.clone()) {
                                concept_terms.push((es.clone(), cfg.concept_weight));
                            }
                        }
                    }
                }
            }
        }

        // 2) Role-aware, length-normalized Pseudo-Relevance Feedback (RM3-style):
        // extract high-IDF co-occurring stems from top role-adjusted BM25 seeds.
        if cfg.concept_weight > 0.0 {
            let mut prf_seeds: Vec<(usize, f64)> = base_sc
                .iter()
                .enumerate()
                .filter(|(_, &v)| v > 0.25)
                .map(|(i, &v)| (i, v * role_prior(i)))
                .collect();
            prf_seeds.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let top_prf = prf_seeds.first().map(|x| x.1).unwrap_or(1.0).max(1.0);
            let mut stem_weights: HashMap<&str, f64> = HashMap::new();
            for &(si, ssc) in prf_seeds.iter().take(8) {
                let s_norm = (ssc / top_prf).clamp(0.2, 1.0);
                let dl = self.turns[si].stem_len.max(1.0);
                let seed_len_norm = (avgdl / dl.max(avgdl)).sqrt();
                for (st, &tf) in &self.turns[si].stem_tf {
                    if term_seen.contains(st) || target_speaker_terms.contains(st) {
                        continue;
                    }
                    let df_v = *self.df.get(st).unwrap_or(&0);
                    if df_v < 2 || df_v > max_prf_df {
                        continue;
                    }
                    let idf = ((n_docs - df_v as f64 + 0.5) / (df_v as f64 + 0.5) + 1.0).ln();
                    *stem_weights.entry(st.as_str()).or_insert(0.0) +=
                        s_norm * seed_len_norm * (tf as f64 / dl) * idf;
                }
            }
            let mut ranked_prf: Vec<(&str, f64)> = stem_weights.into_iter().collect();
            ranked_prf.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let max_w = ranked_prf.first().map(|x| x.1).unwrap_or(1.0).max(1e-6);
            for (st, w) in ranked_prf.into_iter().take(10) {
                if term_seen.insert(st.to_string()) {
                    let norm_w = (w / max_w).clamp(0.15, 1.0);
                    concept_terms.push((st.to_string(), cfg.concept_weight * norm_w));
                }
            }
        }
        let primary_count = primary_terms.len();
        for (ci, (st, weight)) in concept_terms.iter().enumerate() {
            let df_v = *self.df.get(st).unwrap_or(&0) as f64;
            if df_v == 0.0 {
                term_idfs.push(0.0);
                continue;
            }
            let idf = ((n_docs - df_v + 0.5) / (df_v + 0.5) + 1.0).ln();
            term_idfs.push(idf * (*weight) * 0.45);
            if let Some(dlist) = self.postings.get(st) {
                for &ti in dlist {
                    let dl = self.turns[ti].stem_len;
                    let len_norm = (avgdl / dl.max(avgdl)).sqrt();
                    concept_sc[ti] += (*weight) * idf * len_norm;
                    matched_per_turn.entry(ti).or_default().push(primary_count + ci);
                }
            }
        }
        for ti in 0..n_turns {
            if concept_sc[ti] > 0.0 {
                base_sc[ti] += concept_sc[ti].min(cfg.concept_cap * 0.5);
            }
        }

        // Compute session gravity & 1-hop bridge from raw topical scores BEFORE
        // user/assistant role damping so verbose assistant turns still identify
        // the right session for their paired user turns.
        let mut sess_sc: HashMap<&str, f64> = HashMap::new();
        if cfg.session_weight > 0.0 {
            for (sid, tis) in &self.session_turns {
                let mut vals: Vec<f64> = tis
                    .iter()
                    .map(|&ti| base_sc[ti])
                    .filter(|&v| v > 0.08)
                    .collect();
                if vals.is_empty() {
                    continue;
                }
                vals.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
                let top_k = vals.len().min(3);
                let top_mean = vals.iter().take(top_k).sum::<f64>() / (top_k as f64);
                sess_sc.insert(sid.as_str(), top_mean);
            }
        }

        // 1-hop rare-stem bridge expansion from top-10 seed turns.
        let mut bridge_sc = vec![0.0f64; n_turns];
        if cfg.bridge_weight > 0.0 {
            let mut seeds: Vec<(usize, f64)> = base_sc
                .iter()
                .enumerate()
                .filter(|(_, &v)| v > 0.1)
                .map(|(i, &v)| (i, v))
                .collect();
            seeds.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let top_seed_sc = seeds.first().map(|x| x.1).unwrap_or(1.0).max(1.0);
            for &(si, ssc) in seeds.iter().take(12) {
                let seed_norm = (ssc / top_seed_sc).clamp(0.15, 1.0);
                for st in self.turns[si].stem_tf.keys() {
                    if q_seen.contains(st) || target_speaker_terms.contains(st) {
                        continue;
                    }
                    let df_v = *self.df.get(st).unwrap_or(&999);
                    if df_v < 2 || df_v > max_rare_df {
                        continue;
                    }
                    let idf = ((n_docs - df_v as f64 + 0.5) / (df_v as f64 + 0.5) + 1.0).ln();
                    if let Some(dlist) = self.postings.get(st) {
                        for &ti in dlist {
                            if ti != si {
                                bridge_sc[ti] += (seed_norm * idf) / (df_v as f64).sqrt();
                            }
                        }
                    }
                }
            }
            // 2nd-hop rare-stem propagation from top hop-1 turns (capped cleanly).
            let mut hop1_seeds: Vec<(usize, f64)> = bridge_sc
                .iter()
                .enumerate()
                .filter(|(_, &v)| v > 0.4)
                .map(|(i, &v)| (i, v))
                .collect();
            hop1_seeds.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let top_h1 = hop1_seeds.first().map(|x| x.1).unwrap_or(1.0).max(1.0);
            let mut hop2_sc = vec![0.0f64; n_turns];
            for &(si, ssc) in hop1_seeds.iter().take(8) {
                let s_norm = (ssc / top_h1).clamp(0.15, 1.0);
                for st in self.turns[si].stem_tf.keys() {
                    if q_seen.contains(st) || target_speaker_terms.contains(st) {
                        continue;
                    }
                    let df_v = *self.df.get(st).unwrap_or(&999);
                    if df_v < 2 || df_v > (max_rare_df * 3 / 4).max(4) {
                        continue;
                    }
                    let idf = ((n_docs - df_v as f64 + 0.5) / (df_v as f64 + 0.5) + 1.0).ln();
                    if let Some(dlist) = self.postings.get(st) {
                        for &ti in dlist {
                            if ti != si {
                                hop2_sc[ti] += 0.35 * (s_norm * idf) / (df_v as f64).sqrt();
                            }
                        }
                    }
                }
            }
            for ti in 0..n_turns {
                bridge_sc[ti] = (bridge_sc[ti] + hop2_sc[ti].min(1.2)).min(3.0);
            }
        }

        // Cross-speaker shared rare-stem resonance when query names 2 speakers
        // and has sparse non-speaker lexical anchors (template- and language-neutral).
        let mut shared_sc = vec![0.0f64; n_turns];
        let non_speaker_q = q_stems.iter().filter(|st| !target_speaker_terms.contains(*st)).count();
        if target_speakers.len() == 2 {
            let strong_hits = base_sc.iter().filter(|&&v| v >= 2.5).count();
            if non_speaker_q <= 3 || strong_hits < 4 {
                let sp_vec: Vec<&String> = target_speakers.iter().collect();
                let (sp_a, sp_b) = (sp_vec[0].as_str(), sp_vec[1].as_str());
                let mut stems_a: HashSet<&str> = HashSet::new();
                let mut stems_b: HashSet<&str> = HashSet::new();
                for t in &self.turns {
                    if let Some(ref ss) = t.speaker_stem {
                        if ss == sp_a {
                            for k in t.stem_tf.keys() { stems_a.insert(k.as_str()); }
                        } else if ss == sp_b {
                            for k in t.stem_tf.keys() { stems_b.insert(k.as_str()); }
                        }
                    }
                }
                for st in stems_a.intersection(&stems_b) {
                    if target_speaker_terms.contains(*st) { continue; }
                    let df_v = *self.df.get(*st).unwrap_or(&999);
                    if df_v < 2 || df_v > max_prf_df { continue; }
                    let idf = ((n_docs - df_v as f64 + 0.5) / (df_v as f64 + 0.5) + 1.0).ln();
                    if let Some(dlist) = self.postings.get(*st) {
                        for &ti in dlist {
                            shared_sc[ti] += 0.25 * idf / (df_v as f64).sqrt();
                        }
                    }
                }
            }
        }

        // Session-level entity-chain bridge: link top seed sessions to other sessions
        // sharing rare cross-session entity/topic stems (helps multi-hop background chains).
        let mut sess_chain_sc = vec![0.0f64; n_turns];
        if self.session_turns.len() >= 2 && !sess_sc.is_empty() {
            let mut top_sess: Vec<(&str, f64)> = sess_sc.iter().map(|(&k, &v)| (k, v)).collect();
            top_sess.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let mut seed_sids: HashSet<&str> = HashSet::new();
            let mut chain_stems: HashMap<&str, f64> = HashMap::new();
            for &(sid, _ssc) in top_sess.iter().take(4) {
                seed_sids.insert(sid);
                if let Some(tis) = self.session_turns.get(sid) {
                    let mut st_turns: Vec<(usize, f64)> = tis
                        .iter()
                        .map(|&ti| (ti, base_sc[ti] * role_prior(ti)))
                        .collect();
                    st_turns.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                    for &(ti, tsc) in st_turns.iter().take(3) {
                        if tsc <= 0.25 { continue; }
                        let seed_len_norm = (avgdl / self.turns[ti].stem_len.max(avgdl)).sqrt();
                        for st in self.turns[ti].stem_tf.keys() {
                            if q_seen.contains(st) || target_speaker_terms.contains(st) { continue; }
                            let df_v = *self.df.get(st).unwrap_or(&999);
                            if df_v < 2 || df_v > max_rare_df { continue; }
                            let idf = ((n_docs - df_v as f64 + 0.5) / (df_v as f64 + 0.5) + 1.0).ln();
                            let entry = chain_stems.entry(st.as_str()).or_insert(0.0);
                            *entry = entry.max(seed_len_norm * idf / (df_v as f64).sqrt());
                        }
                    }
                }
            }
            for (st, w) in chain_stems {
                if let Some(dlist) = self.postings.get(st) {
                    for &ti in dlist {
                        if !seed_sids.contains(self.turns[ti].session_id.as_str()) {
                            sess_chain_sc[ti] += 0.35 * w;
                        }
                    }
                }
            }
            for v in &mut sess_chain_sc {
                if *v > 1.8 { *v = 1.8; }
            }
        }

        // Speaker Salient-Profile Fallback (purely statistical, template- & language-neutral):
        // when a query targets one named speaker but direct lexical evidence is sparse,
        // surface that speaker's highest information-density turns (top-3 rare-stem IDF mean).
        let mut profile_sc = vec![0.0f64; n_turns];
        if single_named_speaker {
            let strong_hits = base_sc.iter().filter(|&&v| v >= 2.5).count();
            if strong_hits < 5 {
                let scale = if strong_hits < 2 { 0.70 } else { 0.30 };
                for ti in 0..n_turns {
                    let is_target = self.turns[ti]
                        .speaker_stem
                        .as_ref()
                        .map(|x| target_speakers.contains(x))
                        .unwrap_or(false);
                    if !is_target || self.turns[ti].stem_len < 6.0 {
                        continue;
                    }
                    let mut idfs: Vec<f64> = self.turns[ti]
                        .stem_tf
                        .keys()
                        .filter_map(|st| {
                            let df_v = *self.df.get(st).unwrap_or(&0);
                            if df_v >= 2 && df_v <= max_prf_df {
                                Some(((n_docs - df_v as f64 + 0.5) / (df_v as f64 + 0.5) + 1.0).ln())
                            } else {
                                None
                            }
                        })
                        .collect();
                    if idfs.len() >= 2 {
                        idfs.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
                        let k = idfs.len().min(3);
                        let sal = idfs.iter().take(k).sum::<f64>() / (k as f64);
                        profile_sc[ti] = scale * (sal / 5.0).min(1.2);
                    }
                }
            }
        }

        // Combine signals, then apply date-window boost and speaker/role attribution.
        let mut candidates: Vec<(usize, f64)> = Vec::new();
        for ti in 0..n_turns {
            let mut sc = base_sc[ti];
            let sid = self.turns[ti].session_id.as_str();
            if let Some(sess_turns) = self.session_turns.get(sid) {
                let pos = self.turns[ti].pos_in_session;
                if cfg.neighbor_weight > 0.0 {
                    if let Some(&prev_ti) = pos.checked_sub(1).and_then(|p| sess_turns.get(p)) {
                        sc += cfg.neighbor_weight * base_sc[prev_ti];
                    }
                    if let Some(&next_ti) = sess_turns.get(pos + 1) {
                        sc += cfg.neighbor_weight * base_sc[next_ti];
                    }
                }
                if cfg.neighbor2_weight > 0.0 {
                    if let Some(&prev2_ti) = pos.checked_sub(2).and_then(|p| sess_turns.get(p)) {
                        sc += cfg.neighbor2_weight * base_sc[prev2_ti];
                    }
                    if let Some(&next2_ti) = sess_turns.get(pos + 2) {
                        sc += cfg.neighbor2_weight * base_sc[next2_ti];
                    }
                }
            }
            if cfg.bridge_weight > 0.0 {
                sc += cfg.bridge_weight * bridge_sc[ti];
            }
            if cfg.session_weight > 0.0 {
                let ss = sess_sc.get(sid).copied().unwrap_or(0.0);
                if sc > 0.05 {
                    sc += cfg.session_weight * ss;
                } else if ss > 0.0 {
                    sc += (if is_user_assistant_log { 1.0 } else { 0.30 }) * cfg.session_weight * ss;
                }
            }
            if shared_sc[ti] > 0.0 {
                sc += shared_sc[ti].min(2.5);
            }
            if sess_chain_sc[ti] > 0.0 {
                sc += sess_chain_sc[ti];
            }
            if profile_sc[ti] > 0.0 {
                sc += profile_sc[ti];
            }
            if cfg.bigram_weight > 0.0 && sc > 0.1 && !q_bigrams.is_empty() {
                let bg_hits = q_bigrams
                    .iter()
                    .filter(|bg| self.turns[ti].bigrams.contains(bg))
                    .count();
                sc += cfg.bigram_weight * (bg_hits as f64);
            }
            if cfg.temporal_weight > 0.0 && is_temp_q && self.turns[ti].has_temporal_cue && sc > 0.1
            {
                sc += cfg.temporal_weight;
            }
            // Relative date-window match (e.g., "10 days ago", "two weeks ago", "last week").
            if let Some((min_d, max_d, is_narrow)) = date_window {
                let d = self.turns[ti].day;
                if d >= min_d && d <= max_d {
                    let boost = if is_narrow {
                        cfg.date_window_weight * 1.4
                    } else {
                        cfg.date_window_weight * 0.55
                    };
                    if sc > 0.0 || is_narrow {
                        sc += boost;
                    }
                } else if is_narrow && d >= min_d - 5 && d <= max_d + 5 && sc > 0.0 {
                    sc += cfg.date_window_weight * 0.65;
                }
            }

            // Speaker-role attribution:
            // - Single named speaker: boost target author gently (1.40x) without
            //   crushing strong lexical hits by other speakers (preserves adversarial
            //   speaker-swap evidence!).
            // - User/assistant dialog: favor user turns on first-person queries.
            if single_named_speaker && cfg.speaker_boost > 1.0 {
                let is_target = self.turns[ti]
                    .speaker_stem
                    .as_ref()
                    .map(|s| target_speakers.contains(s))
                    .unwrap_or(false);
                if is_target {
                    if sc > 0.0 {
                        sc *= cfg.speaker_boost;
                    } else {
                        sc = 0.05;
                    }
                } else if sc > 0.0 {
                    // Keep strong direct lexical matches intact (e.g. adversarial speaker swaps),
                    // only mildly damp weak/indirect non-target turns.
                    if base_sc[ti] > 0.5 {
                        sc *= 0.90;
                    } else {
                        sc *= 0.65;
                    }
                }
            } else if is_user_assistant_log && sc > 0.0 {
                let is_user_turn = if explicit_ua {
                    self.turns[ti].speaker.as_deref() == Some("user")
                } else {
                    self.turns[ti].pos_in_session % 2 == 0
                };
                let is_asst_turn = if explicit_ua {
                    self.turns[ti].speaker.as_deref() == Some("assistant")
                } else {
                    self.turns[ti].pos_in_session % 2 == 1
                };
                if is_user_turn {
                    if first_person && !asks_assistant {
                        sc *= 1.65;
                    }
                } else if is_asst_turn {
                    if asks_assistant {
                        sc *= 1.20;
                    } else if first_person {
                        sc *= 0.40;
                    }
                }
            }

            if sc > 0.0 {
                candidates.push((ti, sc));
            }
        }
        candidates.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        candidates.truncate(cfg.candidate_pool);

        let q_tok_set: HashSet<TokenId> = tokenizer.encode_text(query).into_iter().collect();

        // Submodular primary-stem coverage greedy selection within exact token budget.
        let mut covered = vec![0u32; primary_terms.len() + concept_terms.len()];
        let mut taken = vec![false; candidates.len()];
        let mut used_tokens = 0usize;
        let mut hits: Vec<MemoryPackHit> = Vec::new();
        let mut out_tokens: Vec<TokenId> = Vec::new();
        let delim = tokenizer.delimiter();

        loop {
            let mut best_i: Option<usize> = None;
            let mut best_val = -1.0f64;

            for (idx, &(ti, sc)) in candidates.iter().enumerate() {
                if taken[idx] {
                    continue;
                }
                let approx_ex_len = if self.turns[ti].norm_text.len() >= cfg.max_excerpt_tokens * 6
                {
                    cfg.max_excerpt_tokens
                } else {
                    self.turns[ti]
                        .tokens(tokenizer)
                        .len()
                        .min(cfg.max_excerpt_tokens)
                        .max(1)
                };
                let extra = if hits.is_empty() {
                    approx_ex_len
                } else {
                    approx_ex_len + 1
                };
                if used_tokens + extra > cfg.budget_tokens {
                    continue;
                }

                let cov = matched_per_turn
                    .get(&ti)
                    .map(|mq| submodular_marginal_gain(&term_idfs, mq, &covered, cfg.coverage_gamma))
                    .unwrap_or(0.0);
                let val = sc + cfg.coverage_weight * cov;
                if val > best_val {
                    best_val = val;
                    best_i = Some(idx);
                }
            }

            let Some(bi) = best_i else {
                break;
            };
            taken[bi] = true;
            let (ti, sc) = candidates[bi];
            let turn_tokens = self.turns[ti].tokens(tokenizer);
            let excerpt = best_token_window(turn_tokens, &q_tok_set, cfg.max_excerpt_tokens);
            let delim_cost = if hits.is_empty() { 0 } else { 1 };
            if used_tokens + delim_cost + excerpt.len() > cfg.budget_tokens {
                continue;
            }
            if delim_cost == 1 {
                out_tokens.push(delim);
            }
            out_tokens.extend_from_slice(&excerpt);
            used_tokens = out_tokens.len();

            if let Some(mq) = matched_per_turn.get(&ti) {
                for &qi in mq {
                    covered[qi] += 1;
                }
            }

            hits.push(MemoryPackHit {
                session_id: self.turns[ti].session_id.clone(),
                turn_id: self.turns[ti].turn_id.clone(),
                score: sc,
                excerpt_tokens: excerpt,
            });
        }

        MemoryPack {
            hits,
            total_tokens: out_tokens.len(),
            tokens: out_tokens,
        }
    }

    fn fuzzy_recover_oov(&self, q_stem: &str) -> Vec<(String, f64)> {
        if q_stem.len() < 3 || !q_stem.is_ascii() {
            return Vec::new();
        }
        let q_tris = char_trigrams(q_stem);
        let mut best: Vec<(String, f64)> = Vec::new();
        for cand in self.df.keys() {
            if cand.len() < 3 || !cand.is_ascii() {
                continue;
            }
            let sim = if (cand.starts_with(q_stem) || q_stem.starts_with(cand.as_str()))
                && cand.len().min(q_stem.len()) >= 3
                && cand.len().abs_diff(q_stem.len()) <= 5
            {
                0.85
            } else if q_stem.len() >= 4 && cand.len() >= 4 && cand.len().abs_diff(q_stem.len()) <= 3
            {
                let c_tris = char_trigrams(cand);
                let inter = q_tris.iter().filter(|t| c_tris.contains(*t)).count();
                let uni = q_tris.len() + c_tris.len() - inter;
                if uni == 0 {
                    0.0
                } else {
                    (inter as f64) / (uni as f64)
                }
            } else {
                0.0
            };
            if sim >= 0.45 {
                best.push((cand.clone(), sim));
            }
        }
        best.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        best.truncate(2);
        best
    }
}

/// Parses relative date windows from a query given `qday` (days since Unix epoch).
/// Returns `(min_day, max_day, is_narrow)`.
fn parse_relative_date_window(query: &str, qday: Day) -> Option<(i64, i64, bool)> {
    let qd = qday;
    let low = query.to_ascii_lowercase();
    let words: Vec<&str> = low
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .collect();

    let parse_num = |w: &str| -> Option<i64> {
        if let Ok(n) = w.parse::<i64>() {
            return Some(n.clamp(0, 100_000));
        }
        match w {
            "a" | "an" | "one" => Some(1),
            "two" | "couple" => Some(2),
            "three" | "few" => Some(3),
            "four" => Some(4),
            "five" => Some(5),
            "six" => Some(6),
            "seven" => Some(7),
            "eight" => Some(8),
            "nine" => Some(9),
            "ten" => Some(10),
            _ => None,
        }
    };

    // Pattern: "<N> days ago" / "couple of days ago"
    for i in 0..words.len() {
        if words[i] == "ago" && i >= 2 {
            let unit = words[i - 1];
            let num_w = if i >= 3 && words[i - 2] == "of" {
                words[i - 3]
            } else {
                words[i - 2]
            };
            if let Some(n) = parse_num(num_w) {
                match unit {
                    "day" | "days" => {
                        let target = qd.saturating_sub(n);
                        return Some((target.saturating_sub(2), target.saturating_add(2), true));
                    }
                    "week" | "weeks" => {
                        let target = qd.saturating_sub(n.saturating_mul(7));
                        return Some((target.saturating_sub(4), target.saturating_add(4), true));
                    }
                    "month" | "months" => {
                        let target = qd.saturating_sub(n.saturating_mul(30));
                        return Some((target.saturating_sub(10), target.saturating_add(10), false));
                    }
                    "year" | "years" => {
                        let target = qd.saturating_sub(n.saturating_mul(365));
                        return Some((target.saturating_sub(30), target.saturating_add(30), false));
                    }
                    _ => {}
                }
            }
        }
    }

    if low.contains("yesterday") || query.contains("昨日") {
        return Some((qd.saturating_sub(2), qd, true));
    }
    if low.contains("past two weeks") || low.contains("last two weeks") {
        return Some((qd.saturating_sub(16), qd, false));
    }
    if low.contains("last week") || low.contains("past week") || query.contains("先週") {
        return Some((qd.saturating_sub(10), qd, false));
    }
    if low.contains("past month") || low.contains("last month") || query.contains("先月") {
        return Some((qd.saturating_sub(35), qd, false));
    }
    if low.contains("past few months") {
        return Some((qd.saturating_sub(110), qd, false));
    }
    if low.contains("this year") || query.contains("今年") {
        return Some((qd.saturating_sub(366), qd, false));
    }
    if low.contains("last year") || query.contains("去年") || query.contains("昨年") {
        return Some((qd.saturating_sub(730), qd.saturating_sub(1), false));
    }
    None
}

fn match_target_speakers(
    speaker_stems: &HashSet<String>,
    q_seen: &HashSet<String>,
) -> (HashSet<String>, HashSet<String>) {
    let mut target_speakers = HashSet::new();
    let mut target_speaker_terms = HashSet::new();
    for sp_stem in speaker_stems {
        if sp_stem == "user" || sp_stem == "assist" {
            continue;
        }
        if q_seen.contains(sp_stem) {
            target_speakers.insert(sp_stem.clone());
            target_speaker_terms.insert(sp_stem.clone());
            continue;
        }
        let parts = content_stems(sp_stem);
        if !parts.is_empty() && parts.iter().all(|p| q_seen.contains(p)) {
            target_speakers.insert(sp_stem.clone());
            for p in parts {
                target_speaker_terms.insert(p);
            }
        }
    }
    (target_speakers, target_speaker_terms)
}

fn is_non_speaker_heading(low: &str) -> bool {
    matches!(
        low,
        "http"
            | "https"
            | "ftp"
            | "ftps"
            | "mailto"
            | "tel"
            | "file"
            | "data"
            | "ws"
            | "wss"
            | "note"
            | "notes"
            | "warning"
            | "caution"
            | "tip"
            | "tips"
            | "important"
            | "todo"
            | "fixme"
            | "summary"
            | "conclusion"
            | "overview"
            | "example"
            | "examples"
            | "subject"
            | "date"
            | "time"
            | "location"
            | "status"
            | "result"
            | "error"
            | "info"
            | "debug"
            | "warn"
            | "hint"
            | "context"
            | "background"
            | "reason"
            | "details"
            | "action"
            | "agenda"
            | "title"
            | "topic"
            | "question"
            | "answer"
            | "ps"
            | "tldr"
            | "注意"
            | "警告"
            | "備考"
            | "参考"
            | "補足"
            | "要約"
            | "結論"
            | "概要"
            | "目的"
            | "背景"
            | "理由"
            | "結果"
            | "手順"
            | "詳細"
            | "確認"
            | "重要"
            | "メモ"
            | "例"
            | "件名"
            | "日時"
            | "場所"
            | "期限"
            | "担当"
            | "対象"
            | "課題"
            | "対策"
            | "回答"
            | "質問"
            | "追伸"
            | "追記"
    )
}

fn is_valid_speaker_prefix(prefix: &str) -> bool {
    if prefix.is_empty()
        || prefix.chars().count() > 24
        || !prefix
            .chars()
            .all(|c| c.is_alphanumeric() || c == '_' || c == '-' || c == ' ')
        || prefix.split_whitespace().count() > 2
        || !prefix.chars().any(|c| c.is_alphabetic())
    {
        return false;
    }
    !is_non_speaker_heading(&prefix.to_lowercase())
}

fn split_speaker(text: &str) -> (Option<String>, &str) {
    if let Some(rest) = text.strip_prefix('[') {
        if let Some(end) = rest.find(']') {
            let prefix = rest[..end].trim();
            if is_valid_speaker_prefix(prefix) {
                return (Some(prefix.to_lowercase()), rest[end + 1..].trim());
            }
        }
    }
    for (byte_idx, ch) in text.char_indices() {
        if ch == ':' || ch == '：' {
            if byte_idx > 0 {
                let prefix = text[..byte_idx].trim();
                let after = &text[byte_idx + ch.len_utf8()..];
                let is_url = ch == ':' && after.starts_with("//");
                let is_time_or_ratio = ch == ':'
                    && prefix.chars().last().is_some_and(|c| c.is_ascii_digit())
                    && after.chars().next().is_some_and(|c| c.is_ascii_digit());
                if !is_url && !is_time_or_ratio && is_valid_speaker_prefix(prefix) {
                    return (Some(prefix.to_lowercase()), after.trim());
                }
            }
            break;
        }
        if byte_idx > 96 {
            break;
        }
    }
    (None, text)
}

fn asks_about_assistant(q: &str) -> bool {
    let low = q.to_ascii_lowercase();
    low.contains("did you ")
        || low.contains("have you ")
        || low.contains("you recommended")
        || low.contains("you suggested")
        || low.contains("you mentioned")
        || low.contains("you gave")
        || low.contains("you told")
        || low.contains("you listed")
        || low.contains("you shared")
        || low.contains("you provided")
        || low.contains("you wrote")
        || low.contains("you named")
        || low.contains("you made")
        || low.contains("our previous")
        || low.contains("your previous")
        || low.contains("assistant")
}

fn has_first_person(q: &str) -> bool {
    q.split(|c: char| !c.is_alphanumeric() && c != '\'')
        .any(|w| {
            matches!(
                w.to_ascii_lowercase().as_str(),
                "i" | "my" | "me" | "mine" | "myself" | "i'm" | "i've" | "i'd" | "i'll"
            )
        })
}

fn expand_abbreviation(st: &str) -> &'static [&'static str] {
    match st {
        "edu" => &["education"],
        "educ" | "educat" => &["edu"],
        "fam" => &["family"],
        "famili" => &["fam"],
        "pic" => &["picture", "photo"],
        "dr" => &["doctor"],
        "doc" | "doctor" => &["dr"],
        "gf" => &["girlfriend"],
        "girlfriend" => &["gf"],
        "bf" => &["boyfriend"],
        "boyfriend" => &["bf"],
        "mom" => &["mother"],
        "mother" => &["mom"],
        "dad" => &["father"],
        "father" => &["dad"],
        "bday" => &["birthday"],
        "birthday" => &["bday"],
        "uni" => &["university"],
        "vet" => &["veterinarian"],
        "tv" => &["television"],
        _ => &[],
    }
}

fn best_token_window(
    tokens: &[TokenId],
    q_tok_set: &HashSet<TokenId>,
    max_len: usize,
) -> Vec<TokenId> {
    if tokens.len() <= max_len {
        return tokens.to_vec();
    }
    let w = max_len.max(1);
    let mut best_start = 0usize;
    let mut best_hits = 0usize;
    let mut cur_hits = 0usize;
    for i in 0..tokens.len() {
        if q_tok_set.contains(&tokens[i]) {
            cur_hits += 1;
        }
        if i >= w && q_tok_set.contains(&tokens[i - w]) {
            cur_hits -= 1;
        }
        if i + 1 >= w && cur_hits > best_hits {
            best_hits = cur_hits;
            best_start = i + 1 - w;
        }
    }
    tokens[best_start..best_start + w].to_vec()
}

fn month_name(m: u8) -> &'static str {
    match m {
        1 => "january",
        2 => "february",
        3 => "march",
        4 => "april",
        5 => "may",
        6 => "june",
        7 => "july",
        8 => "august",
        9 => "september",
        10 => "october",
        11 => "november",
        12 => "december",
        _ => "",
    }
}

fn is_temporal_query(q: &str) -> bool {
    let low = q.to_ascii_lowercase();
    low.contains("when ")
        || low.contains("what date")
        || low.contains("what year")
        || low.contains("what month")
        || low.contains("how long")
        || low.contains("how many days")
        || low.contains("how many weeks")
        || low.contains("how many months")
        || low.contains("how many years")
        || low.contains("before ")
        || low.contains("after ")
        || low.contains("first ")
        || low.contains("last ")
        || low.contains("order ")
        || low.contains("between ")
        || low.contains("ago")
        || low.contains("since ")
        || low.contains("recent")
        || low.contains("consecutive")
}

fn has_temporal_cue(text: &str) -> bool {
    let low = text.to_ascii_lowercase();
    low.contains("202")
        || low.contains("201")
        || low.contains("yesterday")
        || low.contains("last week")
        || low.contains("next week")
        || low.contains("last month")
        || low.contains("last year")
        || low.contains("weekend")
        || low.contains("ago")
        || low.contains("recently")
        || low.contains("january")
        || low.contains("february")
        || low.contains("march")
        || low.contains("april")
        || low.contains("june")
        || low.contains("july")
        || low.contains("august")
        || low.contains("september")
        || low.contains("october")
        || low.contains("november")
        || low.contains("december")
        || text.contains("May ")
}


// ============================================================================
// U1 & Phase 4: True `mmap` .bmem v3 Persistence (with v2 Read Compatibility),
//               64-Kbit Shard Bloom, Zero-Re-Stem K-Way Binary Merge &
//               Sparse Multi-Shard Conversational Retrieval
// ============================================================================

/// Truncate a UTF-8 string to at most `max_bytes` bytes on a valid scalar boundary.
#[inline]
fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> &[u8] {
    if s.len() <= max_bytes {
        return s.as_bytes();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s.as_bytes()[..end]
}

const BMEM_V2_MAGIC: [u8; 8] = *b"BMEM\x00\x02\x00\x00";
const BMEM_V2_HEADER_LEN: usize = 40;

const BMEM_V3_MAGIC: [u8; 8] = *b"BMEM\x00\x03\x00\x00";
const BMEM_V3_HEADER_LEN: usize = 64;
const BMEM_V3_NUM_SECTIONS: usize = 8;
const BMEM_V3_DIR_END: usize = BMEM_V3_HEADER_LEN + BMEM_V3_NUM_SECTIONS * 16; // 192 bytes
const BMEM_TURN_META_BYTES: usize = 48;
const BMEM_SHARD_BLOOM_BYTES: usize = 8192; // 65,536 bits

pub const BMEM_VERSION: u16 = 3;

const BMEM_FLAG_TOKENS_U24: u32 = 1 << 0;
const BMEM_FLAG_HEADER_CRC_O1: u32 = 1 << 1;
const BMEM_FLAG_EXPLICIT_UA: u32 = 1 << 2;
const BMEM_FLAG_INFERRED_UA: u32 = 1 << 3;
const BMEM_FLAG_TOKENS_U32: u32 = 1 << 4;

const SEC_MEM_TURN_META: usize = 0;
const SEC_MEM_STRING_POOL: usize = 1;
const SEC_MEM_TOKEN_ARENA: usize = 2;
const SEC_MEM_STEM_POSTINGS: usize = 3;
const SEC_MEM_STEM_DIR: usize = 4;
const SEC_MEM_PHONETIC: usize = 5;
const SEC_MEM_SHARD_BLOOM: usize = 6;
const SEC_MEM_AUX_META: usize = 7;
const BMEM_AUX_MAX_SPEAKERS: usize = 4096;
const BMEM_AUX_MAX_ALIASES: usize = 4096;
const BMEM_AUX_MAX_ALIAS_EXPANSIONS: usize = 256;

const TURN_FLAG_TEMPORAL: u16 = 1 << 12;
const TURN_FLAG_USER: u16 = 1 << 13;
const TURN_FLAG_ASSISTANT: u16 = 1 << 14;
const TURN_TID_LEN_MASK: u16 = 0x0FFF;

fn bmem_fnv1a(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

#[inline]
fn speaker_hash32(speaker_stem: Option<&str>) -> u32 {
    match speaker_stem {
        Some(s) if !s.is_empty() => (bmem_fnv1a(s.as_bytes()) as u32).max(1),
        _ => 0,
    }
}

#[inline]
fn mem_bloom_insert(bloom: &mut [u8; BMEM_SHARD_BLOOM_BYTES], tag: u8, key: &[u8]) {
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325 ^ (tag as u64);
    for &b in key {
        h1 ^= b as u64;
        h1 = h1.wrapping_mul(0x0100_0000_01b3);
    }
    let h2 = h1.rotate_left(29).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let b1 = (h1 as usize) & 0xFFFF;
    let b2 = (h2 as usize) & 0xFFFF;
    bloom[b1 >> 3] |= 1u8 << (b1 & 7);
    bloom[b2 >> 3] |= 1u8 << (b2 & 7);
}

#[inline]
fn mem_bloom_contains(bloom: &[u8], tag: u8, key: &[u8]) -> bool {
    if bloom.len() < BMEM_SHARD_BLOOM_BYTES {
        return true;
    }
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325 ^ (tag as u64);
    for &b in key {
        h1 ^= b as u64;
        h1 = h1.wrapping_mul(0x0100_0000_01b3);
    }
    let h2 = h1.rotate_left(29).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let b1 = (h1 as usize) & 0xFFFF;
    let b2 = (h2 as usize) & 0xFFFF;
    ((bloom[b1 >> 3] >> (b1 & 7)) & 1) != 0 && ((bloom[b2 >> 3] >> (b2 & 7)) & 1) != 0
}

fn compute_bmem_v3_header_crc(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in &bytes[0..48] {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    for &b in &bytes[BMEM_V3_HEADER_LEN..BMEM_V3_DIR_END] {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn put_varint(out: &mut Vec<u8>, mut v: u64) {
    while v >= 0x80 {
        out.push(((v as u8) & 0x7f) | 0x80);
        v >>= 7;
    }
    out.push(v as u8);
}

fn get_varint(buf: &[u8], pos: &mut usize) -> std::io::Result<u64> {
    let mut val = 0u64;
    let mut shift = 0u32;
    loop {
        if *pos >= buf.len() || shift >= 64 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "truncated or malformed varint in .bmem",
            ));
        }
        let b = buf[*pos];
        *pos += 1;
        val |= ((b & 0x7f) as u64) << shift;
        if (b & 0x80) == 0 {
            return Ok(val);
        }
        shift += 7;
    }
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    put_varint(out, s.len() as u64);
    out.extend_from_slice(s.as_bytes());
}

fn get_str<'a>(buf: &'a [u8], pos: &mut usize) -> std::io::Result<&'a str> {
    let raw_len = get_varint(buf, pos)?;
    let len = usize::try_from(raw_len).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "string length overflow in .bmem",
        )
    })?;
    let end = pos.checked_add(len).ok_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "string offset overflow in .bmem",
        )
    })?;
    if end > buf.len() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "truncated string in .bmem",
        ));
    }
    let slice = &buf[*pos..end];
    *pos = end;
    std::str::from_utf8(slice).map_err(|_| {
        std::io::Error::new(std::io::ErrorKind::InvalidData, "invalid UTF-8 in .bmem")
    })
}

#[derive(Clone, Copy, Debug)]
struct TurnMetaV3 {
    day: Day,
    text_off: u64,
    text_len: u32,
    sid_off: u32,
    sid_len: u16,
    tid_len_and_flags: u16,
    tok_off: u64,
    tok_len: u16,
    session_ord: u32,
    pos_in_session: u16,
    stem_len_x10: u16,
    speaker_hash32: u32,
}

impl TurnMetaV3 {
    fn encode_into(&self, out: &mut Vec<u8>) {
        let tok_packed = (self.tok_off & 0x0000_FFFF_FFFF_FFFF) | ((self.tok_len as u64) << 48);
        out.extend_from_slice(&self.day.to_le_bytes());
        out.extend_from_slice(&self.text_off.to_le_bytes());
        out.extend_from_slice(&self.text_len.to_le_bytes());
        out.extend_from_slice(&self.sid_off.to_le_bytes());
        out.extend_from_slice(&self.sid_len.to_le_bytes());
        out.extend_from_slice(&self.tid_len_and_flags.to_le_bytes());
        out.extend_from_slice(&tok_packed.to_le_bytes());
        out.extend_from_slice(&self.session_ord.to_le_bytes());
        out.extend_from_slice(&self.pos_in_session.to_le_bytes());
        out.extend_from_slice(&self.stem_len_x10.to_le_bytes());
        out.extend_from_slice(&self.speaker_hash32.to_le_bytes());
    }

    #[inline]
    fn decode_at(sec: &[u8], idx: usize) -> Option<Self> {
        let base = idx.checked_mul(BMEM_TURN_META_BYTES)?;
        let sl = sec.get(base..base + BMEM_TURN_META_BYTES)?;
        let tok_packed = u64::from_le_bytes(sl[28..36].try_into().ok()?);
        Some(Self {
            day: i64::from_le_bytes(sl[0..8].try_into().ok()?),
            text_off: u64::from_le_bytes(sl[8..16].try_into().ok()?),
            text_len: u32::from_le_bytes(sl[16..20].try_into().ok()?),
            sid_off: u32::from_le_bytes(sl[20..24].try_into().ok()?),
            sid_len: u16::from_le_bytes(sl[24..26].try_into().ok()?),
            tid_len_and_flags: u16::from_le_bytes(sl[26..28].try_into().ok()?),
            tok_off: tok_packed & 0x0000_FFFF_FFFF_FFFF,
            tok_len: (tok_packed >> 48) as u16,
            session_ord: u32::from_le_bytes(sl[36..40].try_into().ok()?),
            pos_in_session: u16::from_le_bytes(sl[40..42].try_into().ok()?),
            stem_len_x10: u16::from_le_bytes(sl[42..44].try_into().ok()?),
            speaker_hash32: u32::from_le_bytes(sl[44..48].try_into().ok()?),
        })
    }

    #[inline]
    fn tid_len(&self) -> usize {
        (self.tid_len_and_flags & TURN_TID_LEN_MASK) as usize
    }

    #[inline]
    fn has_temporal_cue(&self) -> bool {
        (self.tid_len_and_flags & TURN_FLAG_TEMPORAL) != 0
    }

    #[inline]
    fn is_user_speaker(&self) -> bool {
        (self.tid_len_and_flags & TURN_FLAG_USER) != 0
    }

    #[inline]
    fn is_assistant_speaker(&self) -> bool {
        (self.tid_len_and_flags & TURN_FLAG_ASSISTANT) != 0
    }

    #[inline]
    fn stem_len(&self) -> f64 {
        (self.stem_len_x10.max(10) as f64) / 10.0
    }
}

fn encode_phonetic_sub_map(map: &HashMap<String, Vec<usize>>, bloom: &mut [u8; BMEM_SHARD_BLOOM_BYTES], tag: u8) -> Vec<u8> {
    let mut keys: Vec<&String> = map.keys().filter(|k| k.len() >= 2).collect();
    keys.sort();
    let mut out = Vec::new();
    put_varint(&mut out, keys.len() as u64);
    for skel in keys {
        let kb = skel.as_bytes();
        mem_bloom_insert(bloom, tag, &kb[0..2]);
        mem_bloom_insert(bloom, tag, &kb[kb.len() - 2..kb.len()]);
        put_str(&mut out, skel);
        let list = &map[skel];
        put_varint(&mut out, list.len() as u64);
        let mut prev = 0usize;
        for &ti in list {
            put_varint(&mut out, ti.saturating_sub(prev) as u64);
            prev = ti;
        }
    }
    out
}

fn assemble_bmem_v3_file(
    num_turns: u32,
    num_stems: u32,
    num_sessions: u32,
    flags: u32,
    total_stem_len_x100: u64,
    sections: [&[u8]; BMEM_V3_NUM_SECTIONS],
) -> Vec<u8> {
    let payload_len: usize = sections.iter().map(|s| s.len()).sum();
    let total_len = BMEM_V3_DIR_END + payload_len;
    let mut out = vec![0u8; BMEM_V3_DIR_END];
    out.reserve_exact(payload_len);

    let mut cur_off = BMEM_V3_DIR_END as u64;
    for (i, sec) in sections.iter().enumerate() {
        let dbase = BMEM_V3_HEADER_LEN + i * 16;
        let slen = sec.len() as u64;
        out[dbase..dbase + 8].copy_from_slice(&cur_off.to_le_bytes());
        out[dbase + 8..dbase + 16].copy_from_slice(&slen.to_le_bytes());
        out.extend_from_slice(sec);
        cur_off += slen;
    }
    debug_assert_eq!(out.len(), total_len);

    let payload_crc = bmem_fnv1a(&out[BMEM_V3_DIR_END..]);
    out[0..8].copy_from_slice(&BMEM_V3_MAGIC);
    out[8..12].copy_from_slice(&num_turns.to_le_bytes());
    out[12..16].copy_from_slice(&num_stems.to_le_bytes());
    out[16..20].copy_from_slice(&num_sessions.to_le_bytes());
    out[20..24].copy_from_slice(&(flags | BMEM_FLAG_HEADER_CRC_O1).to_le_bytes());
    out[24..32].copy_from_slice(&total_stem_len_x100.to_le_bytes());
    out[32..40].copy_from_slice(&0u64.to_le_bytes());
    out[40..48].copy_from_slice(&(total_len as u64).to_le_bytes());
    let header_crc = compute_bmem_v3_header_crc(&out);
    out[48..56].copy_from_slice(&header_crc.to_le_bytes());
    out[56..64].copy_from_slice(&payload_crc.to_le_bytes());
    out
}

impl MemoryIndex {
    /// Returns a cloned map of caller-registered lexicon aliases (for preserving across LSM flushes).
    pub fn lexicon_clone(&self) -> HashMap<String, Vec<String>> {
        self.lexicon.clone()
    }

    /// Restores caller-registered lexicon aliases into an empty `MemoryIndex`.
    pub fn set_lexicon(&mut self, lex: HashMap<String, Vec<String>>) {
        self.lexicon = lex;
    }

    pub(crate) fn total_stem_len_value(&self) -> f64 {
        self.total_stem_len
    }

    /// Fallibly serialize this `MemoryIndex` into `.bmem` v3 (`BMEM\x00\x03\x00\x00`) bytes,
    /// including pre-encoded `u24`/`u32` BPE `TokenArena`, returning `Err(InvalidInput)` if any
    /// string pool offset or turn length exceeds the 4 GiB (`u32::MAX`) format limit.
    pub fn try_to_bytes_with_tokenizer<T: Tokenizer>(
        &self,
        tokenizer: &T,
    ) -> std::io::Result<Vec<u8>> {
        let enc = |turn: &MemoryTurn| -> Vec<TokenId> { turn.tokens(tokenizer).to_vec() };
        self.encode_bmem_v3(Some(&enc))
    }

    /// Serialize this `MemoryIndex` into `.bmem` v3 (`BMEM\x00\x03\x00\x00`) bytes,
    /// including pre-encoded `u24`/`u32` BPE `TokenArena` when `tokenizer` is provided.
    pub fn to_bytes_with_tokenizer<T: Tokenizer>(&self, tokenizer: &T) -> Vec<u8> {
        self.try_to_bytes_with_tokenizer(tokenizer)
            .expect(".bmem v3 serialization exceeded 4 GiB string_pool limit")
    }

    /// Fallibly serialize this `MemoryIndex` into `.bmem` v3 (`BMEM\x00\x03\x00\x00`) bytes,
    /// returning `Err(InvalidInput)` if any string pool offset or turn length exceeds 4 GiB.
    pub fn try_to_bytes(&self) -> std::io::Result<Vec<u8>> {
        let cached_enc = |turn: &MemoryTurn| -> Vec<TokenId> {
            turn.tokens_cache.get().cloned().unwrap_or_default()
        };
        let all_cached = !self.turns.is_empty()
            && self.turns.iter().all(|t| t.tokens_cache.get().is_some());
        if all_cached {
            self.encode_bmem_v3(Some(&cached_enc))
        } else {
            self.encode_bmem_v3(None)
        }
    }

    /// Serialize this `MemoryIndex` into `.bmem` v3 (`BMEM\x00\x03\x00\x00`) bytes
    /// (`O(1)` header CRC, 48-byte `TurnMetaV3`, 64-Kbit `ShardBloom`, sorted stem directory, and phonetic postings).
    pub fn to_bytes(&self) -> Vec<u8> {
        self.try_to_bytes()
            .expect(".bmem v3 serialization exceeded 4 GiB string_pool limit")
    }

    #[allow(clippy::type_complexity)]
    fn encode_bmem_v3(
        &self,
        token_fn: Option<&dyn Fn(&MemoryTurn) -> Vec<TokenId>>,
    ) -> std::io::Result<Vec<u8>> {
        let mut bloom = [0u8; BMEM_SHARD_BLOOM_BYTES];
        let mut turn_metas = Vec::with_capacity(self.turns.len() * BMEM_TURN_META_BYTES);
        let mut string_pool = Vec::with_capacity(self.turns.len() * 64);

        let mut token_vecs: Vec<Vec<TokenId>> = Vec::new();
        let mut max_tok_id: u32 = 0;
        let has_tokens = token_fn.is_some();
        if let Some(f) = token_fn {
            token_vecs.reserve(self.turns.len());
            for t in &self.turns {
                let tv = f(t);
                for &tid in &tv {
                    if tid > max_tok_id {
                        max_tok_id = tid;
                    }
                }
                token_vecs.push(tv);
            }
        }
        let use_u24 = max_tok_id < (1u32 << 24);
        let mut token_arena = Vec::new();
        let mut cur_tok_off: u64 = 0;

        let mut session_ord_map: HashMap<&str, u32> = HashMap::new();
        let mut next_sess_ord: u32 = 0;

        for (i, t) in self.turns.iter().enumerate() {
            let s_ord = *session_ord_map
                .entry(t.session_id.as_str())
                .or_insert_with(|| {
                    let o = next_sess_ord;
                    next_sess_ord = next_sess_ord.saturating_add(1);
                    o
                });

            let sid_off = u32::try_from(string_pool.len()).map_err(|_| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    ".bmem v3 string_pool offset exceeds u32::MAX (4 GiB)",
                )
            })?;
            let sid_bytes = truncate_utf8_bytes(&t.session_id, u16::MAX as usize);
            let sid_len = sid_bytes.len();
            string_pool.extend_from_slice(sid_bytes);

            let tid_bytes = truncate_utf8_bytes(&t.turn_id, TURN_TID_LEN_MASK as usize);
            let tid_len = tid_bytes.len();
            string_pool.extend_from_slice(tid_bytes);

            let text_off = string_pool.len() as u64;
            let text_len = u32::try_from(t.norm_text.len()).map_err(|_| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    ".bmem v3 turn text length exceeds u32::MAX (4 GiB)",
                )
            })?;
            string_pool.extend_from_slice(t.norm_text.as_bytes());

            let (tok_off, tok_len) = if has_tokens {
                let tv = &token_vecs[i];
                let tlen = tv.len().min(u16::MAX as usize);
                let toff = cur_tok_off;
                if use_u24 {
                    for &tok in &tv[..tlen] {
                        let le = tok.to_le_bytes();
                        token_arena.extend_from_slice(&[le[0], le[1], le[2]]);
                    }
                } else {
                    for &tok in &tv[..tlen] {
                        token_arena.extend_from_slice(&tok.to_le_bytes());
                    }
                }
                cur_tok_off += tlen as u64;
                (toff, tlen as u16)
            } else {
                (0, 0)
            };

            let mut tid_flags = tid_len as u16;
            if t.has_temporal_cue {
                tid_flags |= TURN_FLAG_TEMPORAL;
            }
            if t.speaker.as_deref() == Some("user") {
                tid_flags |= TURN_FLAG_USER;
            } else if t.speaker.as_deref() == Some("assistant") {
                tid_flags |= TURN_FLAG_ASSISTANT;
            }

            let meta = TurnMetaV3 {
                day: t.day,
                text_off,
                text_len,
                sid_off,
                sid_len: sid_len as u16,
                tid_len_and_flags: tid_flags,
                tok_off,
                tok_len,
                session_ord: s_ord,
                pos_in_session: t.pos_in_session.min(u16::MAX as usize) as u16,
                stem_len_x10: (t.stem_len * 10.0).round().clamp(10.0, 65535.0) as u16,
                speaker_hash32: speaker_hash32(t.speaker_stem.as_deref()),
            };
            meta.encode_into(&mut turn_metas);
        }

        // Stem postings + fixed-width stem directory + Bloom insertion
        let mut stems: Vec<&String> = self.postings.keys().collect();
        stems.sort();
        let mut stem_postings = Vec::with_capacity(stems.len() * 24);
        let mut stem_dir = Vec::with_capacity(stems.len() * 8);
        for stem in &stems {
            mem_bloom_insert(&mut bloom, 1, stem.as_bytes());
            let entry_off = stem_postings.len() as u64;
            stem_dir.extend_from_slice(&entry_off.to_le_bytes());
            put_str(&mut stem_postings, stem);
            let list = &self.postings[*stem];
            put_varint(&mut stem_postings, list.len() as u64);
            let mut prev = 0usize;
            for &idx in list {
                put_varint(&mut stem_postings, idx.saturating_sub(prev) as u64);
                let tf = self.turns[idx].stem_tf.get(*stem).copied().unwrap_or(1);
                put_varint(&mut stem_postings, tf as u64);
                prev = idx;
            }
        }

        // Phonetic section (katakana + ascii sub-tables)
        let kata_bytes = encode_phonetic_sub_map(&self.katakana_phon_postings, &mut bloom, 2);
        let ascii_bytes = encode_phonetic_sub_map(&self.ascii_phon_postings, &mut bloom, 3);
        let mut phonetic_sec = Vec::with_capacity(16 + kata_bytes.len() + ascii_bytes.len());
        phonetic_sec.extend_from_slice(&(kata_bytes.len() as u64).to_le_bytes());
        phonetic_sec.extend_from_slice(&(ascii_bytes.len() as u64).to_le_bytes());
        phonetic_sec.extend_from_slice(&kata_bytes);
        phonetic_sec.extend_from_slice(&ascii_bytes);

        // Aux metadata: speaker stems + caller lexicon (capped to match reader bounds)
        let mut aux_sec = Vec::new();
        let mut sp_stems: Vec<&String> = self.speaker_stems.iter().collect();
        sp_stems.sort();
        sp_stems.truncate(BMEM_AUX_MAX_SPEAKERS);
        put_varint(&mut aux_sec, sp_stems.len() as u64);
        for ss in sp_stems {
            mem_bloom_insert(&mut bloom, 1, ss.as_bytes());
            put_str(&mut aux_sec, ss);
        }
        let mut alias_keys: Vec<&String> = self.lexicon.keys().collect();
        alias_keys.sort();
        alias_keys.truncate(BMEM_AUX_MAX_ALIASES);
        put_varint(&mut aux_sec, alias_keys.len() as u64);
        for k in alias_keys {
            put_str(&mut aux_sec, k);
            let exps = &self.lexicon[k];
            let n_exp = exps.len().min(BMEM_AUX_MAX_ALIAS_EXPANSIONS);
            put_varint(&mut aux_sec, n_exp as u64);
            for e in &exps[..n_exp] {
                put_str(&mut aux_sec, e);
            }
        }

        let explicit_ua = self.speakers.contains("user") && self.speakers.contains("assistant");
        let inferred_ua = !explicit_ua
            && self.even_count >= 10
            && self.odd_count >= 10
            && (self.odd_stem_len / (self.odd_count as f64))
                >= 2.2 * (self.even_stem_len / (self.even_count as f64)).max(1.0);
        let mut flags = BMEM_FLAG_HEADER_CRC_O1;
        if has_tokens {
            if use_u24 {
                flags |= BMEM_FLAG_TOKENS_U24;
            } else {
                flags |= BMEM_FLAG_TOKENS_U32;
            }
        }
        if explicit_ua {
            flags |= BMEM_FLAG_EXPLICIT_UA;
        }
        if inferred_ua {
            flags |= BMEM_FLAG_INFERRED_UA;
        }
        let total_stem_len_x100 = (self.total_stem_len * 100.0).round().max(0.0) as u64;

        Ok(assemble_bmem_v3_file(
            self.turns.len() as u32,
            stems.len() as u32,
            next_sess_ord,
            flags,
            total_stem_len_x100,
            [
                &turn_metas,
                &string_pool,
                &token_arena,
                &stem_postings,
                &stem_dir,
                &phonetic_sec,
                &bloom,
                &aux_sec,
            ],
        ))
    }

    /// Atomically save this `MemoryIndex` to a `.bmem` v3 file on disk.
    pub fn save_to_path(&self, path: &std::path::Path) -> std::io::Result<usize> {
        let bytes = self.try_to_bytes()?;
        crate::bpack::write_atomic_bytes(path, &bytes)?;
        Ok(bytes.len())
    }

    /// Atomically save this `MemoryIndex` with pre-encoded BPE tokens to a `.bmem` v3 file on disk.
    pub fn save_to_path_with_tokenizer<T: Tokenizer>(
        &self,
        path: &std::path::Path,
        tokenizer: &T,
    ) -> std::io::Result<usize> {
        let bytes = self.try_to_bytes_with_tokenizer(tokenizer)?;
        crate::bpack::write_atomic_bytes(path, &bytes)?;
        Ok(bytes.len())
    }

    /// Load a `MemoryIndex` from `.bmem` v2 or v3 bytes, verifying magic and FNV-1a checksum.
    pub fn from_bytes<T: Tokenizer>(bytes: &[u8], tokenizer: &T) -> std::io::Result<Self> {
        if bytes.len() >= BMEM_V3_DIR_END && bytes[..8] == BMEM_V3_MAGIC {
            let mapped = MappedMemoryPack::from_bytes(bytes.to_vec())?;
            if !mapped.verify_integrity() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    ".bmem v3 payload checksum mismatch",
                ));
            }
            let mut idx = MemoryIndex::new();
            for ti in 0..mapped.num_turns() {
                let (day, sid, tid, txt) = mapped.turn_view(ti).ok_or_else(|| {
                    std::io::Error::new(std::io::ErrorKind::InvalidData, "corrupt turn in .bmem v3")
                })?;
                idx.add_turn(tokenizer, sid, tid, day, txt);
            }
            for (k, exps) in mapped.lexicon_entries() {
                idx.add_alias_stemmed(k, exps);
            }
            return Ok(idx);
        }

        if bytes.len() < BMEM_V2_HEADER_LEN || bytes[..8] != BMEM_V2_MAGIC {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "invalid .bmem magic or truncated header",
            ));
        }
        let expected_crc = u64::from_le_bytes(bytes[32..40].try_into().unwrap());
        let payload = &bytes[BMEM_V2_HEADER_LEN..];
        if bmem_fnv1a(payload) != expected_crc {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                ".bmem checksum mismatch",
            ));
        }

        let mut pos = 0usize;
        let num_turns = usize::try_from(get_varint(payload, &mut pos)?).map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "turn count overflow in .bmem")
        })?;
        let mut idx = MemoryIndex::new();
        for _ in 0..num_turns {
            if pos.checked_add(8).is_none_or(|e| e > payload.len()) {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "truncated turn day in .bmem",
                ));
            }
            let day = i64::from_le_bytes(payload[pos..pos + 8].try_into().unwrap());
            pos += 8;
            let session_id = get_str(payload, &mut pos)?.to_string();
            let turn_id = get_str(payload, &mut pos)?.to_string();
            let norm_text = get_str(payload, &mut pos)?.to_string();
            let _pos_in_session = get_varint(payload, &mut pos)?;
            if pos >= payload.len() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "truncated temporal flag in .bmem",
                ));
            }
            pos += 1;
            idx.add_turn(tokenizer, &session_id, &turn_id, day, &norm_text);
        }

        // Skip postings section (rebuilt identically by add_turn) and read lexicon
        let num_stems = usize::try_from(get_varint(payload, &mut pos)?).map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "stem count overflow in .bmem")
        })?;
        for _ in 0..num_stems {
            let _stem = get_str(payload, &mut pos)?;
            let count = usize::try_from(get_varint(payload, &mut pos)?).map_err(|_| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "posting count overflow in .bmem",
                )
            })?;
            for _ in 0..count {
                let _delta = get_varint(payload, &mut pos)?;
                let _tf = get_varint(payload, &mut pos)?;
            }
        }
        let num_aliases = usize::try_from(get_varint(payload, &mut pos)?).map_err(|_| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "alias count overflow in .bmem")
        })?;
        for _ in 0..num_aliases {
            let k = get_str(payload, &mut pos)?;
            let n_exp = usize::try_from(get_varint(payload, &mut pos)?).map_err(|_| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "alias expansion count overflow in .bmem",
                )
            })?;
            let remaining = payload.len().saturating_sub(pos);
            if n_exp > remaining {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "truncated alias expansion list in .bmem",
                ));
            }
            let mut exps = Vec::with_capacity(n_exp.min(256));
            for _ in 0..n_exp {
                exps.push(get_str(payload, &mut pos)?.to_string());
            }
            idx.add_alias_stemmed(k, &exps);
        }
        Ok(idx)
    }

    /// Load a `MemoryIndex` from a `.bmem` file on disk.
    pub fn load_from_path<T: Tokenizer>(
        path: &std::path::Path,
        tokenizer: &T,
    ) -> std::io::Result<Self> {
        let bytes = std::fs::read(path)?;
        Self::from_bytes(&bytes, tokenizer)
    }
}

/// Zero-copy `mmap`-backed conversational memory shard (`.bmem` v3 with $O(1)$ open & 64-Kbit
/// Shard Bloom, plus transparent `.bmem` v2 read compatibility).
pub struct MappedMemoryPack {
    backing: crate::bpack::Backing,
    version: u16,
    flags: u32,
    num_turns: usize,
    num_stems: usize,
    num_sessions: usize,
    total_stem_len: f64,
    sections: [(usize, usize); BMEM_V3_NUM_SECTIONS],
    speaker_stems_cache: Vec<String>,
    lexicon_cache: Vec<(String, Vec<String>)>,
    // Legacy v2 fields (empty on v3, so v3 open does zero O(N) turn scanning!)
    v2_stem_dir_offset: usize,
    v2_turn_offsets: Vec<usize>,
    v2_turn_stem_lens: Vec<f64>,
}

impl MappedMemoryPack {
    /// Open a `.bmem` v3 (or legacy v2) file via zero-copy OS `mmap` (`MADV_RANDOM`).
    /// On `.bmem` v3, validates the 64-byte header + directory FNV-1a in $O(1)$ without touching payload pages.
    pub fn open(path: &std::path::Path) -> std::io::Result<Self> {
        let backing = crate::bpack::mmap_readonly(path)?;
        Self::from_backing(backing)
    }

    pub fn from_bytes(bytes: Vec<u8>) -> std::io::Result<Self> {
        Self::from_backing(crate::bpack::Backing::Owned(bytes))
    }

    fn from_backing(backing: crate::bpack::Backing) -> std::io::Result<Self> {
        let slice = backing.as_slice();
        if slice.len() >= 8 && slice[..8] == BMEM_V3_MAGIC {
            return Self::from_backing_v3(backing);
        }
        if slice.len() >= 8 && slice[..8] == BMEM_V2_MAGIC {
            return Self::from_backing_v2(backing);
        }
        Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "invalid .bmem magic",
        ))
    }

    fn from_backing_v3(backing: crate::bpack::Backing) -> std::io::Result<Self> {
        let slice = backing.as_slice();
        if slice.len() < BMEM_V3_DIR_END {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "truncated .bmem v3 header or directory",
            ));
        }
        let num_turns = u32::from_le_bytes(slice[8..12].try_into().unwrap()) as usize;
        let num_stems = u32::from_le_bytes(slice[12..16].try_into().unwrap()) as usize;
        let num_sessions = u32::from_le_bytes(slice[16..20].try_into().unwrap()) as usize;
        let flags = u32::from_le_bytes(slice[20..24].try_into().unwrap());
        let total_stem_len_x100 = u64::from_le_bytes(slice[24..32].try_into().unwrap());
        let expected_file_len = u64::from_le_bytes(slice[40..48].try_into().unwrap());
        let expected_hdr_crc = u64::from_le_bytes(slice[48..56].try_into().unwrap());

        if expected_file_len != slice.len() as u64 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                ".bmem v3 file size mismatch",
            ));
        }
        if compute_bmem_v3_header_crc(slice) != expected_hdr_crc {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                ".bmem v3 header checksum mismatch",
            ));
        }

        let mut sections = [(0usize, 0usize); BMEM_V3_NUM_SECTIONS];
        for (i, slot) in sections.iter_mut().enumerate() {
            let dbase = BMEM_V3_HEADER_LEN + i * 16;
            let raw_off = u64::from_le_bytes(slice[dbase..dbase + 8].try_into().unwrap());
            let raw_len = u64::from_le_bytes(slice[dbase + 8..dbase + 16].try_into().unwrap());
            let off = usize::try_from(raw_off).map_err(|_| {
                std::io::Error::new(std::io::ErrorKind::InvalidData, "overflow in .bmem v3 section offset")
            })?;
            let len = usize::try_from(raw_len).map_err(|_| {
                std::io::Error::new(std::io::ErrorKind::InvalidData, "overflow in .bmem v3 section length")
            })?;
            let end = off.checked_add(len).ok_or_else(|| {
                std::io::Error::new(std::io::ErrorKind::InvalidData, "overflow in .bmem v3 section bounds")
            })?;
            if off < BMEM_V3_DIR_END || end > slice.len() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "out-of-bounds .bmem v3 section",
                ));
            }
            *slot = (off, len);
        }

        let expected_meta_bytes = num_turns.checked_mul(BMEM_TURN_META_BYTES).ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "overflow in .bmem v3 turn_meta length")
        })?;
        if sections[SEC_MEM_TURN_META].1 != expected_meta_bytes {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "mismatched .bmem v3 turn_meta length",
            ));
        }
        let expected_dir_bytes = num_stems.checked_mul(8).ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidData, "overflow in .bmem v3 stem_dir length")
        })?;
        if sections[SEC_MEM_STEM_DIR].1 != expected_dir_bytes {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "mismatched .bmem v3 stem_dir length",
            ));
        }

        // Parse small SEC_MEM_AUX_META (distinct speaker stems + optional caller aliases; typically < 1 KiB).
        let mut speaker_stems_cache = Vec::new();
        let mut lexicon_cache = Vec::new();
        {
            let (aoff, alen) = sections[SEC_MEM_AUX_META];
            let aux = &slice[aoff..aoff + alen];
            if !aux.is_empty() {
                let mut pos = 0usize;
                let n_sp_raw = usize::try_from(get_varint(aux, &mut pos)?).map_err(|_| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "speaker count overflow in .bmem v3 aux",
                    )
                })?;
                if n_sp_raw > aux.len().saturating_sub(pos) {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "truncated speaker list in .bmem v3 aux",
                    ));
                }
                for i in 0..n_sp_raw {
                    let s = get_str(aux, &mut pos)?;
                    if i < BMEM_AUX_MAX_SPEAKERS {
                        speaker_stems_cache.push(s.to_string());
                    }
                }
                if pos < aux.len() {
                    let n_al_raw = usize::try_from(get_varint(aux, &mut pos)?).map_err(|_| {
                        std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            "alias count overflow in .bmem v3 aux",
                        )
                    })?;
                    if n_al_raw > aux.len().saturating_sub(pos) {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            "truncated alias list in .bmem v3 aux",
                        ));
                    }
                    for ai in 0..n_al_raw {
                        let k = get_str(aux, &mut pos)?;
                        let ne_raw = usize::try_from(get_varint(aux, &mut pos)?).map_err(|_| {
                            std::io::Error::new(
                                std::io::ErrorKind::InvalidData,
                                "alias expansion count overflow in .bmem v3 aux",
                            )
                        })?;
                        if ne_raw > aux.len().saturating_sub(pos) {
                            return Err(std::io::Error::new(
                                std::io::ErrorKind::InvalidData,
                                "truncated alias expansion list in .bmem v3 aux",
                            ));
                        }
                        let keep_alias = ai < BMEM_AUX_MAX_ALIASES;
                        let mut exps = if keep_alias {
                            Vec::with_capacity(ne_raw.min(BMEM_AUX_MAX_ALIAS_EXPANSIONS))
                        } else {
                            Vec::new()
                        };
                        for ei in 0..ne_raw {
                            let e = get_str(aux, &mut pos)?;
                            if keep_alias && ei < BMEM_AUX_MAX_ALIAS_EXPANSIONS {
                                exps.push(e.to_string());
                            }
                        }
                        if keep_alias {
                            lexicon_cache.push((k.to_string(), exps));
                        }
                    }
                }
            }
        }

        let total_stem_len = if total_stem_len_x100 > 0 {
            (total_stem_len_x100 as f64) / 100.0
        } else {
            (num_turns as f64) * 12.0
        };

        Ok(Self {
            backing,
            version: 3,
            flags,
            num_turns,
            num_stems,
            num_sessions,
            total_stem_len,
            sections,
            speaker_stems_cache,
            lexicon_cache,
            v2_stem_dir_offset: 0,
            v2_turn_offsets: Vec::new(),
            v2_turn_stem_lens: Vec::new(),
        })
    }

    fn from_backing_v2(backing: crate::bpack::Backing) -> std::io::Result<Self> {
        let mut v2_turn_offsets = Vec::new();
        let mut v2_turn_stem_lens = Vec::new();
        let (
            num_turns,
            num_stems,
            stem_dir_offset,
            total_stem_len,
            speaker_stems_cache,
            lexicon_cache,
        ) = {
            let bytes = backing.as_slice();
            if bytes.len() < BMEM_V2_HEADER_LEN || bytes[..8] != BMEM_V2_MAGIC {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "invalid .bmem magic",
                ));
            }
            let num_turns = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
            let num_stems = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
            let raw_stem_off = u64::from_le_bytes(bytes[24..32].try_into().unwrap());
            let stem_dir_offset = usize::try_from(raw_stem_off)
                .ok()
                .and_then(|off| BMEM_V2_HEADER_LEN.checked_add(off))
                .filter(|&end| end <= bytes.len())
                .ok_or_else(|| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "out-of-bounds stem directory offset in .bmem",
                    )
                })?;
            let expected_crc = u64::from_le_bytes(bytes[32..40].try_into().unwrap());
            if bmem_fnv1a(&bytes[BMEM_V2_HEADER_LEN..]) != expected_crc {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    ".bmem checksum mismatch",
                ));
            }

            let n_hint = num_turns.min(bytes.len() / 12);
            v2_turn_offsets.reserve(n_hint);
            v2_turn_stem_lens.reserve(n_hint);
            let mut total_dl = 0.0f64;
            let mut speaker_stems_set: std::collections::BTreeSet<String> =
                std::collections::BTreeSet::new();
            let mut pos = BMEM_V2_HEADER_LEN;
            let n = usize::try_from(get_varint(bytes, &mut pos)?).map_err(|_| {
                std::io::Error::new(std::io::ErrorKind::InvalidData, "turn count overflow in .bmem")
            })?;
            if n != num_turns {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "mismatched turn count in .bmem header and payload",
                ));
            }
            for _ in 0..n {
                let Some(after_day) = pos.checked_add(8) else {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "overflow reading turn day in .bmem",
                    ));
                };
                if after_day > bytes.len() {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "truncated turn day in .bmem",
                    ));
                };
                v2_turn_offsets.push(pos);
                pos = after_day;
                let _ = get_str(bytes, &mut pos)?;
                let _ = get_str(bytes, &mut pos)?;
                let norm_text = get_str(bytes, &mut pos)?;
                let (speaker, body) = split_speaker(norm_text);
                if let Some(ref sp) = speaker {
                    speaker_stems_set.insert(light_stem(sp));
                }
                let dl = (content_stems(body).len() + 2).max(1) as f64;
                v2_turn_stem_lens.push(dl);
                total_dl += dl;
                let _ = get_varint(bytes, &mut pos)?;
                if pos >= bytes.len() {
                    return Err(std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "truncated temporal flag in .bmem",
                    ));
                }
                pos += 1;
            }
            let mut lexicon_cache: Vec<(String, Vec<String>)> = Vec::new();
            if pos < stem_dir_offset {
                let pre_dir = &bytes[..stem_dir_offset];
                let n_stems_sec = usize::try_from(get_varint(pre_dir, &mut pos)?).map_err(|_| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "stem count overflow in .bmem",
                    )
                })?;
                for _ in 0..n_stems_sec {
                    let _stem = get_str(pre_dir, &mut pos)?;
                    let count =
                        usize::try_from(get_varint(pre_dir, &mut pos)?).map_err(|_| {
                            std::io::Error::new(
                                std::io::ErrorKind::InvalidData,
                                "posting count overflow in .bmem",
                            )
                        })?;
                    for _ in 0..count {
                        let _delta = get_varint(pre_dir, &mut pos)?;
                        let _tf = get_varint(pre_dir, &mut pos)?;
                    }
                }
                if pos < stem_dir_offset {
                    let n_aliases =
                        usize::try_from(get_varint(pre_dir, &mut pos)?).map_err(|_| {
                            std::io::Error::new(
                                std::io::ErrorKind::InvalidData,
                                "alias count overflow in .bmem",
                            )
                        })?;
                    let remaining_aliases = stem_dir_offset.saturating_sub(pos);
                    if n_aliases > remaining_aliases {
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            "truncated alias list in .bmem",
                        ));
                    }
                    lexicon_cache.reserve(n_aliases.min(4096));
                    for _ in 0..n_aliases {
                        let k = get_str(pre_dir, &mut pos)?.to_string();
                        let n_exp =
                            usize::try_from(get_varint(pre_dir, &mut pos)?).map_err(|_| {
                                std::io::Error::new(
                                    std::io::ErrorKind::InvalidData,
                                    "alias expansion count overflow in .bmem",
                                )
                            })?;
                        let remaining = stem_dir_offset.saturating_sub(pos);
                        if n_exp > remaining {
                            return Err(std::io::Error::new(
                                std::io::ErrorKind::InvalidData,
                                "truncated alias expansion list in .bmem",
                            ));
                        }
                        let mut exps = Vec::with_capacity(n_exp.min(256));
                        for _ in 0..n_exp {
                            exps.push(get_str(pre_dir, &mut pos)?.to_string());
                        }
                        lexicon_cache.push((k, exps));
                    }
                }
            }
            let speaker_stems_cache: Vec<String> = speaker_stems_set.into_iter().collect();
            (
                num_turns,
                num_stems,
                stem_dir_offset,
                total_dl,
                speaker_stems_cache,
                lexicon_cache,
            )
        };

        Ok(Self {
            backing,
            version: 2,
            flags: 0,
            num_turns,
            num_stems,
            num_sessions: num_turns,
            total_stem_len,
            sections: [(0, 0); BMEM_V3_NUM_SECTIONS],
            speaker_stems_cache,
            lexicon_cache,
            v2_stem_dir_offset: stem_dir_offset,
            v2_turn_offsets,
            v2_turn_stem_lens,
        })
    }

    pub fn version(&self) -> u16 {
        self.version
    }

    pub fn num_turns(&self) -> usize {
        self.num_turns
    }

    pub fn num_stems(&self) -> usize {
        self.num_stems
    }

    pub fn num_sessions(&self) -> usize {
        self.num_sessions
    }

    pub fn total_stem_len(&self) -> f64 {
        self.total_stem_len
    }

    pub fn has_preencoded_tokens(&self) -> bool {
        (self.flags & (BMEM_FLAG_TOKENS_U24 | BMEM_FLAG_TOKENS_U32)) != 0
    }

    pub fn is_u24_token_arena(&self) -> bool {
        (self.flags & BMEM_FLAG_TOKENS_U24) != 0
    }

    pub fn speaker_stems(&self) -> &[String] {
        &self.speaker_stems_cache
    }

    pub fn lexicon_entries(&self) -> &[(String, Vec<String>)] {
        &self.lexicon_cache
    }

    /// Full payload FNV-1a integrity verification (`O(file_size)`).
    pub fn verify_integrity(&self) -> bool {
        let slice = self.backing.as_slice();
        if self.version == 3 {
            if slice.len() < BMEM_V3_DIR_END {
                return false;
            }
            let expected_hdr = u64::from_le_bytes(slice[48..56].try_into().unwrap());
            let expected_pay = u64::from_le_bytes(slice[56..64].try_into().unwrap());
            compute_bmem_v3_header_crc(slice) == expected_hdr
                && bmem_fnv1a(&slice[BMEM_V3_DIR_END..]) == expected_pay
        } else {
            if slice.len() < BMEM_V2_HEADER_LEN {
                return false;
            }
            let expected = u64::from_le_bytes(slice[32..40].try_into().unwrap());
            bmem_fnv1a(&slice[BMEM_V2_HEADER_LEN..]) == expected
        }
    }

    #[inline]
    fn section_slice(&self, sec_id: usize) -> &[u8] {
        let (off, len) = self.sections[sec_id];
        &self.backing.as_slice()[off..off + len]
    }

    /// O(1) 64-Kbit Shard Bloom check for a stemmed lexical term.
    #[inline]
    pub fn bloom_contains_stem(&self, stem: &str) -> bool {
        if self.version < 3 {
            return true;
        }
        mem_bloom_contains(self.section_slice(SEC_MEM_SHARD_BLOOM), 1, stem.as_bytes())
    }

    /// O(|Q|) 64-Kbit Shard Bloom check for whether ANY stem in `stems` might exist in this shard.
    pub fn bloom_might_match_stems(&self, stems: &[String]) -> bool {
        if self.version < 3 {
            return true;
        }
        let bloom = self.section_slice(SEC_MEM_SHARD_BLOOM);
        stems.iter().any(|s| mem_bloom_contains(bloom, 1, s.as_bytes()))
    }

    /// O(|Q_phon|) 64-Kbit Shard Bloom check for opposite-script phonetic skeletons.
    pub fn bloom_might_match_phonetics(&self, q_phon: &[crate::reasoning::PhoneticToken]) -> bool {
        if self.version < 3 {
            return true;
        }
        let bloom = self.section_slice(SEC_MEM_SHARD_BLOOM);
        for qt in q_phon {
            if qt.skeleton.len() < 2 {
                continue;
            }
            // Opposite script tag: Katakana query checks ASCII phonetic tag (3), ASCII query checks Katakana tag (2)
            let target_tag = if qt.is_katakana { 3u8 } else { 2u8 };
            let kb = qt.skeleton.as_bytes();
            if mem_bloom_contains(bloom, target_tag, &kb[0..2])
                || mem_bloom_contains(bloom, target_tag, &kb[kb.len() - 2..kb.len()])
            {
                return true;
            }
        }
        false
    }

    #[inline]
    fn turn_meta_v3(&self, idx: usize) -> Option<TurnMetaV3> {
        if self.version < 3 || idx >= self.num_turns {
            return None;
        }
        TurnMetaV3::decode_at(self.section_slice(SEC_MEM_TURN_META), idx)
    }

    /// Read `(day, session_id, turn_id, norm_text)` for turn `idx` in $O(1)$ with zero heap allocation.
    pub fn turn_view(&self, idx: usize) -> Option<(Day, &str, &str, &str)> {
        if self.version == 3 {
            let meta = self.turn_meta_v3(idx)?;
            let pool = self.section_slice(SEC_MEM_STRING_POOL);
            let sid_s = meta.sid_off as usize;
            let sid_e = sid_s.checked_add(meta.sid_len as usize)?;
            let tid_e = sid_e.checked_add(meta.tid_len())?;
            let txt_s = usize::try_from(meta.text_off).ok()?;
            let txt_e = txt_s.checked_add(meta.text_len as usize)?;
            let sid = std::str::from_utf8(pool.get(sid_s..sid_e)?).ok()?;
            let tid = std::str::from_utf8(pool.get(sid_e..tid_e)?).ok()?;
            let txt = std::str::from_utf8(pool.get(txt_s..txt_e)?).ok()?;
            return Some((meta.day, sid, tid, txt));
        }

        let bytes = self.backing.as_slice();
        let mut pos = *self.v2_turn_offsets.get(idx)?;
        let day = i64::from_le_bytes(bytes.get(pos..pos + 8)?.try_into().ok()?);
        pos += 8;
        let sid = get_str(bytes, &mut pos).ok()?;
        let tid = get_str(bytes, &mut pos).ok()?;
        let txt = get_str(bytes, &mut pos).ok()?;
        Some((day, sid, tid, txt))
    }

    /// Decode pre-encoded BPE tokens for turn `idx` directly from `SEC_MEM_TOKEN_ARENA` (`0` BPE `encode_text` calls on v3!).
    pub fn turn_tokens_or_encode<T: Tokenizer>(&self, idx: usize, tokenizer: &T) -> Vec<TokenId> {
        if self.version == 3 && self.has_preencoded_tokens() {
            if let Some(meta) = self.turn_meta_v3(idx) {
                let count = meta.tok_len as usize;
                if count > 0 {
                    let arena = self.section_slice(SEC_MEM_TOKEN_ARENA);
                    if let Ok(off) = usize::try_from(meta.tok_off) {
                        if self.is_u24_token_arena() {
                            if let Some(byte_start) = off.checked_mul(3) {
                                if let Some(byte_end) = count.checked_mul(3).and_then(|n| byte_start.checked_add(n)) {
                                    if let Some(sl) = arena.get(byte_start..byte_end) {
                                        let mut out = Vec::with_capacity(count);
                                        for chunk in sl.chunks_exact(3) {
                                            out.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], 0]));
                                        }
                                        return out;
                                    }
                                }
                            }
                        } else if let Some(byte_start) = off.checked_mul(4) {
                            if let Some(byte_end) = count.checked_mul(4).and_then(|n| byte_start.checked_add(n)) {
                                if let Some(sl) = arena.get(byte_start..byte_end) {
                                    let mut out = Vec::with_capacity(count);
                                    for chunk in sl.chunks_exact(4) {
                                        out.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
                                    }
                                    return out;
                                }
                            }
                        }
                    }
                }
            }
        }
        self.turn_view(idx)
            .map(|(_, _, _, txt)| tokenizer.encode_text(txt))
            .unwrap_or_default()
    }

    /// O(log V) binary search in the sorted stem directory; returns `(postings_slice, pos_at_df_varint)`.
    fn lookup_stem_postings_slice(&self, target: &str) -> Option<(&[u8], usize)> {
        if self.num_stems == 0 || !self.bloom_contains_stem(target) {
            return None;
        }
        if self.version == 3 {
            let dir = self.section_slice(SEC_MEM_STEM_DIR);
            let post = self.section_slice(SEC_MEM_STEM_POSTINGS);
            let mut lo = 0usize;
            let mut hi = self.num_stems;
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                let dpos = mid * 8;
                let rel_off = usize::try_from(u64::from_le_bytes(
                    dir.get(dpos..dpos + 8)?.try_into().ok()?,
                ))
                .ok()?;
                let mut epos = rel_off;
                let stem = get_str(post, &mut epos).ok()?;
                match stem.cmp(target) {
                    std::cmp::Ordering::Equal => return Some((post, epos)),
                    std::cmp::Ordering::Less => lo = mid + 1,
                    std::cmp::Ordering::Greater => hi = mid,
                }
            }
            return None;
        }

        let bytes = self.backing.as_slice();
        let mut lo = 0usize;
        let mut hi = self.num_stems;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            let dir_pos = mid
                .checked_mul(8)
                .and_then(|m| self.v2_stem_dir_offset.checked_add(m))?;
            if dir_pos.checked_add(8).is_none_or(|e| e > bytes.len()) {
                return None;
            }
            let raw_rel = u64::from_le_bytes(bytes[dir_pos..dir_pos + 8].try_into().ok()?);
            let rel_off = usize::try_from(raw_rel).ok()?;
            let mut entry_pos = BMEM_V2_HEADER_LEN.checked_add(rel_off)?;
            let stem = get_str(bytes, &mut entry_pos).ok()?;
            match stem.cmp(target) {
                std::cmp::Ordering::Equal => return Some((bytes, entry_pos)),
                std::cmp::Ordering::Less => lo = mid + 1,
                std::cmp::Ordering::Greater => hi = mid,
            }
        }
        None
    }

    /// Return the document frequency (`df`) of `stem` in $O(\log V)$ (guarded by 64-Kbit Bloom).
    pub fn stem_df(&self, stem: &str) -> usize {
        let Some((post, mut pos)) = self.lookup_stem_postings_slice(stem) else {
            return 0;
        };
        get_varint(post, &mut pos)
            .ok()
            .and_then(|v| usize::try_from(v).ok())
            .unwrap_or(0)
    }

    fn visit_stem_postings(&self, stem: &str, mut f: impl FnMut(usize, usize)) -> usize {
        let Some((post, mut pos)) = self.lookup_stem_postings_slice(stem) else {
            return 0;
        };
        let Ok(df_u64) = get_varint(post, &mut pos) else {
            return 0;
        };
        let Ok(df) = usize::try_from(df_u64) else {
            return 0;
        };
        let mut doc = 0usize;
        for _ in 0..df {
            let Ok(delta) = get_varint(post, &mut pos) else {
                break;
            };
            let Ok(tf) = get_varint(post, &mut pos) else {
                break;
            };
            let Ok(delta_u) = usize::try_from(delta) else {
                break;
            };
            let Some(next_doc) = doc.checked_add(delta_u) else {
                break;
            };
            doc = next_doc;
            if doc >= self.num_turns {
                break;
            }
            f(doc, tf as usize);
        }
        df
    }

    fn fuzzy_recover_oov(&self, q_stem: &str) -> Vec<(String, f64)> {
        if q_stem.len() < 3 || !q_stem.is_ascii() || self.num_stems == 0 {
            return Vec::new();
        }
        let q_tris = char_trigrams(q_stem);
        let mut best: Vec<(String, f64)> = Vec::new();
        if self.version == 3 {
            let dir = self.section_slice(SEC_MEM_STEM_DIR);
            let post = self.section_slice(SEC_MEM_STEM_POSTINGS);
            for i in 0..self.num_stems {
                let dpos = i * 8;
                let Some(sl) = dir.get(dpos..dpos + 8) else {
                    break;
                };
                let Ok(rel) = usize::try_from(u64::from_le_bytes(sl.try_into().unwrap())) else {
                    continue;
                };
                let mut epos = rel;
                let Ok(cand) = get_str(post, &mut epos) else {
                    continue;
                };
                if cand.len() < 3 || !cand.is_ascii() {
                    continue;
                }
                let sim = if (cand.starts_with(q_stem) || q_stem.starts_with(cand))
                    && cand.len().min(q_stem.len()) >= 3
                    && cand.len().abs_diff(q_stem.len()) <= 5
                {
                    0.85
                } else if q_stem.len() >= 4
                    && cand.len() >= 4
                    && cand.len().abs_diff(q_stem.len()) <= 3
                {
                    let c_tris = char_trigrams(cand);
                    let inter = q_tris.iter().filter(|t| c_tris.contains(*t)).count();
                    let uni = q_tris.len() + c_tris.len() - inter;
                    if uni == 0 {
                        0.0
                    } else {
                        (inter as f64) / (uni as f64)
                    }
                } else {
                    0.0
                };
                if sim >= 0.45 {
                    best.push((cand.to_string(), sim));
                }
            }
        }
        best.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        best.truncate(2);
        best
    }

    fn visit_phonetic_matches(
        &self,
        q_phon: &[crate::reasoning::PhoneticToken],
        mut on_hit: impl FnMut(usize, usize, bool),
    ) {
        if self.version < 3 || q_phon.is_empty() || !self.bloom_might_match_phonetics(q_phon) {
            return;
        }
        let psec = self.section_slice(SEC_MEM_PHONETIC);
        if psec.len() < 16 {
            return;
        }
        let Ok(kata_len) = usize::try_from(u64::from_le_bytes(psec[0..8].try_into().unwrap())) else {
            return;
        };
        let Ok(ascii_len) = usize::try_from(u64::from_le_bytes(psec[8..16].try_into().unwrap())) else {
            return;
        };
        let Some(kata_end) = 16usize.checked_add(kata_len) else {
            return;
        };
        let Some(ascii_end) = kata_end.checked_add(ascii_len) else {
            return;
        };
        if ascii_end > psec.len() {
            return;
        }
        let kata_sub = &psec[16..kata_end];
        let ascii_sub = &psec[kata_end..ascii_end];

        for qt in q_phon {
            let sub = if qt.is_katakana { ascii_sub } else { kata_sub };
            if sub.is_empty() {
                continue;
            }
            let mut pos = 0usize;
            let Ok(n_skels) = get_varint(sub, &mut pos) else {
                continue;
            };
            for _ in 0..n_skels {
                let Ok(skel) = get_str(sub, &mut pos) else {
                    break;
                };
                let Ok(df_u64) = get_varint(sub, &mut pos) else {
                    break;
                };
                let Ok(df) = usize::try_from(df_u64) else {
                    break;
                };
                let matched = crate::reasoning::phonetic_skeletons_match(&qt.skeleton, skel);
                let is_exact = matched && skel == qt.skeleton;
                let mut doc = 0usize;
                for _ in 0..df {
                    let Ok(delta) = get_varint(sub, &mut pos) else {
                        break;
                    };
                    let Ok(delta_u) = usize::try_from(delta) else {
                        break;
                    };
                    let Some(next_doc) = doc.checked_add(delta_u) else {
                        break;
                    };
                    doc = next_doc;
                    if doc >= self.num_turns {
                        break;
                    }
                    if matched {
                        on_hit(doc, df, is_exact);
                    }
                }
            }
        }
    }

    /// Run fast BM25 search directly over the `mmap` Varint postings section.
    pub fn search_bm25(&self, query: &str, top_k: usize) -> Vec<(usize, f64)> {
        if self.num_turns == 0 || top_k == 0 {
            return Vec::new();
        }
        let q_stems: HashSet<String> = content_stems(query).into_iter().collect();
        if q_stems.is_empty() {
            return Vec::new();
        }

        let mut scores: HashMap<usize, f64> = HashMap::new();
        let n_f = self.num_turns as f64;
        let avgdl = (self.total_stem_len / n_f).max(1.0);
        for q_stem in &q_stems {
            let df = self.stem_df(q_stem);
            if df == 0 {
                continue;
            }
            let idf = ((n_f - df as f64 + 0.5) / (df as f64 + 0.5) + 1.0).ln();
            self.visit_stem_postings(q_stem, |doc, tf| {
                let dl = self
                    .turn_meta_v3(doc)
                    .map(|m| m.stem_len())
                    .or_else(|| self.v2_turn_stem_lens.get(doc).copied())
                    .unwrap_or(avgdl);
                let s = bm25_term_score(tf as f64, dl, avgdl, idf, 1.2, 0.5);
                *scores.entry(doc).or_insert(0.0) += s;
            });
        }
        let mut ranked: Vec<(usize, f64)> = scores.into_iter().collect();
        ranked.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        ranked.truncate(top_k);
        ranked
    }
}

/// Zero-re-stem K-way binary merge of `.bmem` shards (`shards[0]` = oldest .. `shards[K - 1]` = newest)
/// into consolidated `.bmem` v3 bytes. `.bmem` v3 inputs copy `TurnMetaV3`, `StringPool`, and `u24`
/// `TokenArena` slices directly in binary space (`0` `normalize_text`, `0` stemmer, and `0` BPE
/// `encode_text` calls on pre-encoded v3 shards!).
pub fn merge_bmem_shards<T: Tokenizer>(
    shards: &[&MappedMemoryPack],
    tokenizer: Option<&T>,
) -> std::io::Result<Vec<u8>> {
    if shards.is_empty() {
        return Ok(MemoryIndex::new().to_bytes());
    }
    // Fallback if any legacy v2 shard is included: upgrade cleanly to `.bmem` v3 via `MemoryIndex`,
    // preserving all v2/v3 turns (with latest-wins deduplication) whether or not a tokenizer is provided.
    if shards.iter().any(|s| s.version() < 3) {
        let mut combined = MemoryIndex::new();
        let mut seen_turns: HashSet<(String, String)> = HashSet::new();
        let mut staged: Vec<(Day, String, String, String)> = Vec::new();
        for sh in shards.iter().rev() {
            for ti in (0..sh.num_turns()).rev() {
                if let Some((day, sid, tid, txt)) = sh.turn_view(ti) {
                    let key = (sid.to_string(), tid.to_string());
                    if tid.is_empty() || seen_turns.insert(key) {
                        staged.push((day, sid.to_string(), tid.to_string(), txt.to_string()));
                    }
                }
            }
        }
        staged.reverse();
        for (day, sid, tid, txt) in staged {
            combined.add_turn_raw(sid, tid, day, &txt);
        }
        for sh in shards {
            for (k, exps) in sh.lexicon_entries() {
                combined.add_alias_stemmed(k, exps);
            }
        }
        return match tokenizer {
            Some(tok) => combined.try_to_bytes_with_tokenizer(tok),
            None => combined.try_to_bytes(),
        };
    }

    // Pure `.bmem` v3 binary merge: zero re-stemming, zero `normalize_text`, zero BPE re-tokenization!
    let mut keep_masks: Vec<Vec<bool>> = shards
        .iter()
        .map(|s| vec![false; s.num_turns()])
        .collect();
    let mut seen_keys: HashSet<(String, String)> = HashSet::new();
    for (s_idx, sh) in shards.iter().enumerate().rev() {
        for ti in (0..sh.num_turns()).rev() {
            if let Some((_, sid, tid, _)) = sh.turn_view(ti) {
                if tid.is_empty() || seen_keys.insert((sid.to_string(), tid.to_string())) {
                    keep_masks[s_idx][ti] = true;
                }
            }
        }
    }

    let all_have_tokens = shards
        .iter()
        .all(|s| s.num_turns() == 0 || s.has_preencoded_tokens());
    let emit_tokens = all_have_tokens || tokenizer.is_some();
    let mut use_u24 = shards
        .iter()
        .all(|s| s.num_turns() == 0 || !s.has_preencoded_tokens() || s.is_u24_token_arena());

    let mut bloom = [0u8; BMEM_SHARD_BLOOM_BYTES];
    let mut turn_remaps: Vec<Vec<u32>> = shards
        .iter()
        .map(|s| vec![u32::MAX; s.num_turns()])
        .collect();

    let mut turn_metas = Vec::new();
    let mut string_pool = Vec::new();
    let mut token_arena = Vec::new();
    let mut cur_tok_off: u64 = 0;
    let mut new_num_turns: u32 = 0;
    let mut total_stem_len_sum: f64 = 0.0;
    let mut merged_flags: u32 = BMEM_FLAG_HEADER_CRC_O1;
    let mut session_ord_map: HashMap<String, u32> = HashMap::new();
    let mut next_sess_ord: u32 = 0;

    for (s_idx, sh) in shards.iter().enumerate() {
        merged_flags |= sh.flags & (BMEM_FLAG_EXPLICIT_UA | BMEM_FLAG_INFERRED_UA);
        let src_pool = sh.section_slice(SEC_MEM_STRING_POOL);
        let src_arena = sh.section_slice(SEC_MEM_TOKEN_ARENA);
        let sh_has_u24 = sh.has_preencoded_tokens() && sh.is_u24_token_arena();
        let sh_has_u32 = sh.has_preencoded_tokens() && !sh.is_u24_token_arena();

        for ti in 0..sh.num_turns() {
            if !keep_masks[s_idx][ti] {
                continue;
            }
            let Some(mut meta) = sh.turn_meta_v3(ti) else {
                continue;
            };
            let Some((_, sid, _tid, txt)) = sh.turn_view(ti) else {
                continue;
            };
            let s_ord = *session_ord_map
                .entry(sid.to_string())
                .or_insert_with(|| {
                    let o = next_sess_ord;
                    next_sess_ord = next_sess_ord.saturating_add(1);
                    o
                });

            // Copy sid + tid bytes verbatim from src_pool
            let new_sid_off = u32::try_from(string_pool.len()).map_err(|_| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    ".bmem v3 merged string_pool offset exceeds u32::MAX (4 GiB)",
                )
            })?;
            let sid_s = meta.sid_off as usize;
            let sid_tid_end = sid_s
                .checked_add(meta.sid_len as usize)
                .and_then(|v| v.checked_add(meta.tid_len()))
                .ok_or_else(|| {
                    std::io::Error::new(
                        std::io::ErrorKind::InvalidData,
                        "overflow in .bmem v3 sid/tid bounds",
                    )
                })?;
            let sid_tid_slice = src_pool.get(sid_s..sid_tid_end).ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "out-of-bounds .bmem v3 sid/tid slice",
                )
            })?;
            string_pool.extend_from_slice(sid_tid_slice);

            // Copy norm_text bytes verbatim from src_pool
            let new_text_off = string_pool.len() as u64;
            let txt_s = usize::try_from(meta.text_off).map_err(|_| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "overflow in .bmem v3 text offset",
                )
            })?;
            let txt_e = txt_s.checked_add(meta.text_len as usize).ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "overflow in .bmem v3 text bounds",
                )
            })?;
            let txt_slice = src_pool.get(txt_s..txt_e).ok_or_else(|| {
                std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "out-of-bounds .bmem v3 text slice",
                )
            })?;
            string_pool.extend_from_slice(txt_slice);

            // Copy (or widen u24 -> u32) BPE token slice with bounds verification without panicking!
            let (new_tok_off, new_tok_len) = if emit_tokens {
                if use_u24 && sh_has_u24 {
                    let cnt = meta.tok_len as usize;
                    let bs = usize::try_from(meta.tok_off)
                        .ok()
                        .and_then(|o| o.checked_mul(3))
                        .ok_or_else(|| {
                            std::io::Error::new(
                                std::io::ErrorKind::InvalidData,
                                "overflow in .bmem v3 u24 token offset",
                            )
                        })?;
                    let byte_len = cnt.checked_mul(3).ok_or_else(|| {
                        std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            "overflow in .bmem v3 u24 token length",
                        )
                    })?;
                    let be = bs.checked_add(byte_len).ok_or_else(|| {
                        std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            "overflow in .bmem v3 u24 token bounds",
                        )
                    })?;
                    let tok_slice = src_arena.get(bs..be).ok_or_else(|| {
                        std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            "out-of-bounds .bmem v3 u24 token slice",
                        )
                    })?;
                    token_arena.extend_from_slice(tok_slice);
                    let off = cur_tok_off;
                    cur_tok_off += cnt as u64;
                    (off, meta.tok_len)
                } else if !use_u24 && sh_has_u32 {
                    let cnt = meta.tok_len as usize;
                    let bs = usize::try_from(meta.tok_off)
                        .ok()
                        .and_then(|o| o.checked_mul(4))
                        .ok_or_else(|| {
                            std::io::Error::new(
                                std::io::ErrorKind::InvalidData,
                                "overflow in .bmem v3 u32 token offset",
                            )
                        })?;
                    let byte_len = cnt.checked_mul(4).ok_or_else(|| {
                        std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            "overflow in .bmem v3 u32 token length",
                        )
                    })?;
                    let be = bs.checked_add(byte_len).ok_or_else(|| {
                        std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            "overflow in .bmem v3 u32 token bounds",
                        )
                    })?;
                    let tok_slice = src_arena.get(bs..be).ok_or_else(|| {
                        std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            "out-of-bounds .bmem v3 u32 token slice",
                        )
                    })?;
                    token_arena.extend_from_slice(tok_slice);
                    let off = cur_tok_off;
                    cur_tok_off += cnt as u64;
                    (off, meta.tok_len)
                } else if !use_u24 && sh_has_u24 {
                    let cnt = meta.tok_len as usize;
                    let bs = usize::try_from(meta.tok_off)
                        .ok()
                        .and_then(|o| o.checked_mul(3))
                        .ok_or_else(|| {
                            std::io::Error::new(
                                std::io::ErrorKind::InvalidData,
                                "overflow in .bmem v3 u24 token offset",
                            )
                        })?;
                    let byte_len = cnt.checked_mul(3).ok_or_else(|| {
                        std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            "overflow in .bmem v3 u24 token length",
                        )
                    })?;
                    let be = bs.checked_add(byte_len).ok_or_else(|| {
                        std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            "overflow in .bmem v3 u24 token bounds",
                        )
                    })?;
                    let tok_slice = src_arena.get(bs..be).ok_or_else(|| {
                        std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            "out-of-bounds .bmem v3 u24 token slice",
                        )
                    })?;
                    token_arena.reserve(cnt * 4);
                    for chunk in tok_slice.chunks_exact(3) {
                        token_arena.extend_from_slice(&[chunk[0], chunk[1], chunk[2], 0]);
                    }
                    let off = cur_tok_off;
                    cur_tok_off += cnt as u64;
                    (off, meta.tok_len)
                } else if let Some(tok) = tokenizer {
                    let tv = sh.turn_tokens_or_encode(ti, tok);
                    let tlen = tv.len().min(u16::MAX as usize);
                    if use_u24 && tv[..tlen].iter().any(|&t_id| t_id >= (1u32 << 24)) {
                        // Dynamically widen already-emitted u24 arena entries to u32 without changing token-count offsets.
                        let mut widened = Vec::with_capacity((token_arena.len() / 3) * 4);
                        for chunk in token_arena.chunks_exact(3) {
                            widened.extend_from_slice(&[chunk[0], chunk[1], chunk[2], 0]);
                        }
                        token_arena = widened;
                        use_u24 = false;
                    }
                    let off = cur_tok_off;
                    if use_u24 {
                        for &t_id in &tv[..tlen] {
                            let le = t_id.to_le_bytes();
                            token_arena.extend_from_slice(&[le[0], le[1], le[2]]);
                        }
                    } else {
                        for &t_id in &tv[..tlen] {
                            token_arena.extend_from_slice(&t_id.to_le_bytes());
                        }
                    }
                    cur_tok_off += tlen as u64;
                    (off, tlen as u16)
                } else {
                    let _ = txt;
                    (0, 0)
                }
            } else {
                (0, 0)
            };

            meta.sid_off = new_sid_off;
            meta.text_off = new_text_off;
            meta.tok_off = new_tok_off;
            meta.tok_len = new_tok_len;
            meta.session_ord = s_ord;
            total_stem_len_sum += meta.stem_len();
            meta.encode_into(&mut turn_metas);

            turn_remaps[s_idx][ti] = new_num_turns;
            new_num_turns = new_num_turns.saturating_add(1);
        }
    }

    if emit_tokens {
        if use_u24 {
            merged_flags |= BMEM_FLAG_TOKENS_U24;
        } else {
            merged_flags |= BMEM_FLAG_TOKENS_U32;
        }
    }

    // K-way merge of already-sorted SEC_MEM_STEM_POSTINGS across shards
    struct StemCursor<'a> {
        post: &'a [u8],
        dir: &'a [u8],
        num_stems: usize,
        idx: usize,
        cur_stem: &'a str,
        cur_df_pos: usize,
    }
    impl<'a> StemCursor<'a> {
        fn new(sh: &'a MappedMemoryPack) -> Option<Self> {
            let mut c = Self {
                post: sh.section_slice(SEC_MEM_STEM_POSTINGS),
                dir: sh.section_slice(SEC_MEM_STEM_DIR),
                num_stems: sh.num_stems(),
                idx: 0,
                cur_stem: "",
                cur_df_pos: 0,
            };
            if c.load_current() {
                Some(c)
            } else {
                None
            }
        }
        fn load_current(&mut self) -> bool {
            if self.idx >= self.num_stems {
                return false;
            }
            let dpos = self.idx * 8;
            let Some(sl) = self.dir.get(dpos..dpos + 8) else {
                return false;
            };
            let Ok(rel) = usize::try_from(u64::from_le_bytes(sl.try_into().unwrap())) else {
                return false;
            };
            let mut epos = rel;
            let Ok(st) = get_str(self.post, &mut epos) else {
                return false;
            };
            self.cur_stem = st;
            self.cur_df_pos = epos;
            true
        }
        fn advance(&mut self) -> bool {
            self.idx += 1;
            self.load_current()
        }
    }

    let mut cursors: Vec<(usize, StemCursor<'_>)> = shards
        .iter()
        .enumerate()
        .filter_map(|(s_idx, sh)| StemCursor::new(sh).map(|c| (s_idx, c)))
        .collect();

    let mut stem_postings = Vec::new();
    let mut stem_dir = Vec::new();
    let mut merged_num_stems: u32 = 0;
    let mut merged_list: Vec<(u32, u64)> = Vec::new();

    while !cursors.is_empty() {
        let min_stem: &str = cursors
            .iter()
            .map(|(_, c)| c.cur_stem)
            .min()
            .unwrap();
        let target_stem = min_stem.to_string();
        merged_list.clear();

        let mut i = 0usize;
        while i < cursors.len() {
            if cursors[i].1.cur_stem == target_stem {
                let s_idx = cursors[i].0;
                let remap = &turn_remaps[s_idx];
                let post = cursors[i].1.post;
                let mut pos = cursors[i].1.cur_df_pos;
                if let Ok(df) = get_varint(post, &mut pos) {
                    let mut doc = 0usize;
                    for _ in 0..df {
                        let (Ok(delta), Ok(tf)) = (get_varint(post, &mut pos), get_varint(post, &mut pos)) else {
                            break;
                        };
                        doc = doc.saturating_add(delta as usize);
                        if let Some(&new_id) = remap.get(doc) {
                            if new_id != u32::MAX {
                                merged_list.push((new_id, tf));
                            }
                        }
                    }
                }
                if !cursors[i].1.advance() {
                    cursors.swap_remove(i);
                    continue;
                }
            }
            i += 1;
        }

        if !merged_list.is_empty() {
            merged_list.sort_unstable_by_key(|x| x.0);
            mem_bloom_insert(&mut bloom, 1, target_stem.as_bytes());
            let entry_off = stem_postings.len() as u64;
            stem_dir.extend_from_slice(&entry_off.to_le_bytes());
            put_str(&mut stem_postings, &target_stem);
            put_varint(&mut stem_postings, merged_list.len() as u64);
            let mut prev = 0u32;
            for &(tid, tf) in &merged_list {
                put_varint(&mut stem_postings, (tid - prev) as u64);
                put_varint(&mut stem_postings, tf);
                prev = tid;
            }
            merged_num_stems = merged_num_stems.saturating_add(1);
        }
    }

    // Merge phonetic sub-tables
    let mut kata_map: HashMap<String, Vec<usize>> = HashMap::new();
    let mut ascii_map: HashMap<String, Vec<usize>> = HashMap::new();
    for (s_idx, sh) in shards.iter().enumerate() {
        let psec = sh.section_slice(SEC_MEM_PHONETIC);
        if psec.len() < 16 {
            continue;
        }
        let Ok(klen) = usize::try_from(u64::from_le_bytes(psec[0..8].try_into().unwrap())) else {
            continue;
        };
        let Ok(alen) = usize::try_from(u64::from_le_bytes(psec[8..16].try_into().unwrap())) else {
            continue;
        };
        if 16usize
            .checked_add(klen)
            .and_then(|e| e.checked_add(alen))
            .is_none_or(|e| e > psec.len())
        {
            continue;
        }
        let remap = &turn_remaps[s_idx];
        for (is_kata, sub) in [(true, &psec[16..16 + klen]), (false, &psec[16 + klen..16 + klen + alen])] {
            let mut pos = 0usize;
            let Ok(ns) = get_varint(sub, &mut pos) else {
                continue;
            };
            for _ in 0..ns {
                let (Ok(skel), Ok(df)) = (get_str(sub, &mut pos), get_varint(sub, &mut pos)) else {
                    break;
                };
                let dst = if is_kata {
                    kata_map.entry(skel.to_string()).or_default()
                } else {
                    ascii_map.entry(skel.to_string()).or_default()
                };
                let mut doc = 0usize;
                for _ in 0..df {
                    let Ok(delta) = get_varint(sub, &mut pos) else {
                        break;
                    };
                    doc = doc.saturating_add(delta as usize);
                    if let Some(&new_id) = remap.get(doc) {
                        if new_id != u32::MAX {
                            dst.push(new_id as usize);
                        }
                    }
                }
            }
        }
    }
    for list in kata_map.values_mut().chain(ascii_map.values_mut()) {
        list.sort_unstable();
        list.dedup();
    }
    let kata_bytes = encode_phonetic_sub_map(&kata_map, &mut bloom, 2);
    let ascii_bytes = encode_phonetic_sub_map(&ascii_map, &mut bloom, 3);
    let mut phonetic_sec = Vec::with_capacity(16 + kata_bytes.len() + ascii_bytes.len());
    phonetic_sec.extend_from_slice(&(kata_bytes.len() as u64).to_le_bytes());
    phonetic_sec.extend_from_slice(&(ascii_bytes.len() as u64).to_le_bytes());
    phonetic_sec.extend_from_slice(&kata_bytes);
    phonetic_sec.extend_from_slice(&ascii_bytes);

    // Merge speakers + lexicon
    let mut all_speakers: HashSet<String> = HashSet::new();
    let mut all_lex: HashMap<String, Vec<String>> = HashMap::new();
    for sh in shards {
        for sp in sh.speaker_stems() {
            all_speakers.insert(sp.clone());
        }
        for (k, exps) in sh.lexicon_entries() {
            let entry = all_lex.entry(k.clone()).or_default();
            for e in exps {
                if !entry.contains(e) {
                    entry.push(e.clone());
                }
            }
        }
    }
    let mut aux_sec = Vec::new();
    let mut sp_sorted: Vec<&String> = all_speakers.iter().collect();
    sp_sorted.sort();
    put_varint(&mut aux_sec, sp_sorted.len() as u64);
    for ss in sp_sorted {
        mem_bloom_insert(&mut bloom, 1, ss.as_bytes());
        put_str(&mut aux_sec, ss);
    }
    let mut lex_keys: Vec<&String> = all_lex.keys().collect();
    lex_keys.sort();
    put_varint(&mut aux_sec, lex_keys.len() as u64);
    for k in lex_keys {
        put_str(&mut aux_sec, k);
        let exps = &all_lex[k];
        put_varint(&mut aux_sec, exps.len() as u64);
        for e in exps {
            put_str(&mut aux_sec, e);
        }
    }

    let total_stem_len_x100 = (total_stem_len_sum * 100.0).round().max(0.0) as u64;
    Ok(assemble_bmem_v3_file(
        new_num_turns,
        merged_num_stems,
        next_sess_ord,
        merged_flags,
        total_stem_len_x100,
        [
            &turn_metas,
            &string_pool,
            &token_arena,
            &stem_postings,
            &stem_dir,
            &phonetic_sec,
            &bloom,
            &aux_sec,
        ],
    ))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
struct MultiTurnRef {
    shard_ord: u16, // 0..M for MappedMemoryPack shards, M for live MemoryIndex
    turn_idx: u32,
}

/// Diagnostic stats for sparse multi-shard conversational memory retrieval.
#[derive(Clone, Copy, Debug, Default)]
pub struct MultiShardMemoryStats {
    pub shards_evaluated: usize,
    pub shards_bloom_pruned: usize,
    pub sparse_turns_scored: usize,
}

/// Sparse multi-shard conversational retrieval & exact-budget submodular excerpt packing across
/// `mmap` `.bmem` v3 shards (`shards[0]` = oldest .. `shards[M - 1]` = newest) + live `L0` `MemoryIndex`.
///
/// - When `shards` is empty, delegates directly to `live.retrieve_and_pack_at` (100% bit-exact).
/// - When `shards` is non-empty, prunes cold shards in $O(|Q|)$ via `TAG_MEM_SHARD_BLOOM`, computes
///   unified Global IDF & `avgdl`, accumulates scores sparsely without $O(N_{\text{total}})$ allocations,
///   and slices pre-encoded `u24` token excerpts directly from `mmap` `SEC_MEM_TOKEN_ARENA`.
pub fn retrieve_and_pack_multi_shard<T: Tokenizer>(
    shards: &[&MappedMemoryPack],
    live: &MemoryIndex,
    tokenizer: &T,
    query: &str,
    query_day: Option<Day>,
    cfg: &MemoryConfig,
) -> (MemoryPack, MultiShardMemoryStats) {
    let mut mstats = MultiShardMemoryStats::default();
    if shards.is_empty() {
        let pack = live.retrieve_and_pack_at(tokenizer, query, query_day, cfg);
        mstats.sparse_turns_scored = pack.hits.len();
        return (pack, mstats);
    }

    let mapped_turns: usize = shards.iter().map(|s| s.num_turns()).sum();
    let total_turns = mapped_turns + live.len();
    if total_turns == 0 || cfg.budget_tokens == 0 {
        return (
            MemoryPack {
                hits: Vec::new(),
                tokens: Vec::new(),
                total_tokens: 0,
            },
            mstats,
        );
    }

    let raw_q_words: Vec<String> = query
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| t.len() >= 2)
        .map(|t| t.to_ascii_lowercase())
        .filter(|w| !is_stopword(w))
        .collect();
    let raw_q_stems = content_stems(query);
    let mut q_stems: Vec<String> = Vec::new();
    let mut q_seen = HashSet::new();
    for st in &raw_q_stems {
        if q_seen.insert(st.clone()) {
            q_stems.push(st.clone());
        }
    }
    if q_stems.is_empty() {
        return (
            MemoryPack {
                hits: Vec::new(),
                tokens: Vec::new(),
                total_tokens: 0,
            },
            mstats,
        );
    }

    // Unified speaker stems & dialog mode across shards + live
    let mut all_speaker_stems: HashSet<String> = live.speaker_stems.clone();
    let mut all_lexicon: HashMap<String, Vec<String>> = live.lexicon.clone();
    let mut any_explicit_ua = live.speakers.contains("user") && live.speakers.contains("assistant");
    let mut any_inferred_ua = !any_explicit_ua
        && live.even_count >= 10
        && live.odd_count >= 10
        && (live.odd_stem_len / (live.odd_count as f64))
            >= 2.2 * (live.even_stem_len / (live.even_count as f64)).max(1.0);

    for sh in shards {
        if (sh.flags & BMEM_FLAG_EXPLICIT_UA) != 0 {
            any_explicit_ua = true;
        }
        if (sh.flags & BMEM_FLAG_INFERRED_UA) != 0 {
            any_inferred_ua = true;
        }
        for sp in sh.speaker_stems() {
            all_speaker_stems.insert(sp.clone());
        }
        for (k, exps) in sh.lexicon_entries() {
            let entry = all_lexicon.entry(k.clone()).or_default();
            for e in exps {
                if !entry.contains(e) {
                    entry.push(e.clone());
                }
            }
        }
    }

    let (target_speakers, target_speaker_terms) =
        match_target_speakers(&all_speaker_stems, &q_seen);
    let target_speaker_hashes: HashSet<u32> = target_speakers
        .iter()
        .map(|st| speaker_hash32(Some(st.as_str())))
        .collect();
    let single_named_speaker = target_speakers.len() == 1 && all_speaker_stems.len() >= 2;
    let is_user_assistant_log = any_explicit_ua || any_inferred_ua;
    let asks_assistant = is_user_assistant_log && asks_about_assistant(query);
    let first_person = is_user_assistant_log && has_first_person(query);
    let date_window = query_day.and_then(|qd| parse_relative_date_window(query, qd));

    let global_df_of = |stem: &str| -> usize {
        let mut g = live.df.get(stem).copied().unwrap_or(0);
        for sh in shards {
            g += sh.stem_df(stem);
        }
        g
    };

    let mut primary_terms: Vec<(String, f64)> = Vec::new();
    let mut concept_terms: Vec<(String, f64)> = Vec::new();
    let mut term_seen: HashSet<String> = HashSet::new();

    for st in &q_stems {
        let w = if target_speaker_terms.contains(st) { 0.20 } else { 1.0 };
        primary_terms.push((st.clone(), w));
        term_seen.insert(st.clone());

        if global_df_of(st) == 0 {
            let mut fz = live.fuzzy_recover_oov(st);
            for sh in shards {
                fz.extend(sh.fuzzy_recover_oov(st));
            }
            fz.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            for (cand, sim) in fz.into_iter().take(2) {
                if term_seen.insert(cand.clone()) {
                    primary_terms.push((cand, 0.75 * sim));
                }
            }
        }
        for &abbr in expand_abbreviation(st) {
            let ab = light_stem(abbr);
            if global_df_of(&ab) > 0 && term_seen.insert(ab.clone()) {
                primary_terms.push((ab, 0.85));
            }
        }
    }
    for w in &raw_q_words {
        for &abbr in expand_abbreviation(w) {
            let ab = light_stem(abbr);
            if global_df_of(&ab) > 0 && term_seen.insert(ab.clone()) {
                primary_terms.push((ab, 0.85));
            }
        }
    }

    let n_docs = total_turns as f64;
    let total_stem_len: f64 = shards.iter().map(|s| s.total_stem_len()).sum::<f64>()
        + live.total_stem_len_value();
    let avgdl = (total_stem_len / n_docs).max(1.0);
    let k1 = 1.2;
    let b = 0.5;

    if cfg.concept_weight > 0.0 && !all_lexicon.is_empty() {
        let max_lex_df = ((n_docs * 0.25).max(8.0)) as usize;
        for key in &q_stems {
            if target_speaker_terms.contains(key) {
                continue;
            }
            if let Some(exps) = all_lexicon.get(key) {
                for es in exps {
                    let df_v = global_df_of(es);
                    if df_v > 0 && df_v <= max_lex_df && term_seen.insert(es.clone()) {
                        concept_terms.push((es.clone(), cfg.concept_weight));
                    }
                }
            }
        }
    }

    let q_phon = crate::reasoning::extract_phonetic_tokens(query);
    let all_query_stems: Vec<String> = primary_terms
        .iter()
        .chain(concept_terms.iter())
        .map(|(s, _)| s.clone())
        .collect();

    // Per-shard 64-Kbit Bloom pruning decision
    let mut shard_active = vec![false; shards.len()];
    let narrow_date_scan = date_window.is_some_and(|(_, _, narrow)| narrow);
    for (s_idx, sh) in shards.iter().enumerate() {
        if sh.num_turns() == 0 {
            continue;
        }
        let stem_hit = sh.bloom_might_match_stems(&all_query_stems);
        let phon_hit = !q_phon.is_empty() && sh.bloom_might_match_phonetics(&q_phon);
        if stem_hit || phon_hit || narrow_date_scan {
            shard_active[s_idx] = true;
            mstats.shards_evaluated += 1;
        } else {
            mstats.shards_bloom_pruned += 1;
        }
    }

    let live_ord = shards.len() as u16;
    let mut base_sc: HashMap<MultiTurnRef, f64> = HashMap::new();
    let mut rrf_sc: HashMap<MultiTurnRef, f64> = HashMap::new();
    let mut active_facets = 0usize;
    let mut matched_per_turn: HashMap<MultiTurnRef, Vec<usize>> = HashMap::new();
    let mut term_idfs = Vec::with_capacity(primary_terms.len() + concept_terms.len());

    let turn_dl = |tref: MultiTurnRef| -> f64 {
        if tref.shard_ord == live_ord {
            live.turns
                .get(tref.turn_idx as usize)
                .map_or(avgdl, |t| t.stem_len)
        } else {
            let sh = shards[tref.shard_ord as usize];
            sh.turn_meta_v3(tref.turn_idx as usize)
                .map(|m| m.stem_len())
                .or_else(|| sh.v2_turn_stem_lens.get(tref.turn_idx as usize).copied())
                .unwrap_or(avgdl)
        }
    };
    let is_target_speaker_turn = |tref: MultiTurnRef| -> bool {
        if tref.shard_ord == live_ord {
            live.turns
                .get(tref.turn_idx as usize)
                .and_then(|t| t.speaker_stem.as_ref())
                .is_some_and(|ss| target_speakers.contains(ss))
        } else {
            shards[tref.shard_ord as usize]
                .turn_meta_v3(tref.turn_idx as usize)
                .is_some_and(|m| m.speaker_hash32 != 0 && target_speaker_hashes.contains(&m.speaker_hash32))
        }
    };

    for (qi, (st, weight)) in primary_terms.iter().enumerate() {
        let gdf = global_df_of(st);
        if gdf == 0 {
            term_idfs.push(0.0);
            continue;
        }
        let df_f = gdf as f64;
        let idf = ((n_docs - df_f + 0.5) / (df_f + 0.5) + 1.0).ln();
        let weighted_idf = idf * (*weight);
        term_idfs.push(weighted_idf);

        let do_rrf = *weight >= 0.5 && !target_speaker_terms.contains(st) && weighted_idf >= 1.5;
        let mut facet_hits: Vec<(MultiTurnRef, f64)> = Vec::new();

        for (s_idx, sh) in shards.iter().enumerate() {
            if !shard_active[s_idx] {
                continue;
            }
            let s_ord = s_idx as u16;
            sh.visit_stem_postings(st, |doc, tf| {
                let tref = MultiTurnRef {
                    shard_ord: s_ord,
                    turn_idx: doc as u32,
                };
                let dl = turn_dl(tref);
                let raw_bm = bm25_term_score(tf as f64, dl, avgdl, idf, k1, b);
                *base_sc.entry(tref).or_insert(0.0) += (*weight) * raw_bm;
                matched_per_turn.entry(tref).or_default().push(qi);
                if do_rrf {
                    let mut fsc = bm25_term_score(tf as f64, dl, avgdl, weighted_idf, k1, b);
                    if single_named_speaker && is_target_speaker_turn(tref) {
                        fsc *= 1.35;
                    }
                    facet_hits.push((tref, fsc));
                }
            });
        }
        if let Some(dlist) = live.postings.get(st) {
            for &ti in dlist {
                let tref = MultiTurnRef {
                    shard_ord: live_ord,
                    turn_idx: ti as u32,
                };
                let tf = *live.turns[ti].stem_tf.get(st).unwrap_or(&1) as f64;
                let dl = live.turns[ti].stem_len;
                let raw_bm = bm25_term_score(tf, dl, avgdl, idf, k1, b);
                *base_sc.entry(tref).or_insert(0.0) += (*weight) * raw_bm;
                matched_per_turn.entry(tref).or_default().push(qi);
                if do_rrf {
                    let mut fsc = bm25_term_score(tf, dl, avgdl, weighted_idf, k1, b);
                    if single_named_speaker && is_target_speaker_turn(tref) {
                        fsc *= 1.35;
                    }
                    facet_hits.push((tref, fsc));
                }
            }
        }

        if do_rrf && !facet_hits.is_empty() {
            active_facets += 1;
            facet_hits.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            for (rank, &(tref, _)) in facet_hits.iter().take(24).enumerate() {
                *rrf_sc.entry(tref).or_insert(0.0) +=
                    (weighted_idf.min(5.0) * 1.6) / (12.0 + (rank as f64));
            }
        }
    }

    if active_facets >= 2 {
        for (tref, add) in rrf_sc {
            *base_sc.entry(tref).or_insert(0.0) += add;
        }
    }

    // Caller-injected lexicon concept terms
    let primary_count = primary_terms.len();
    let mut concept_sc: HashMap<MultiTurnRef, f64> = HashMap::new();
    for (ci, (st, weight)) in concept_terms.iter().enumerate() {
        let gdf = global_df_of(st);
        if gdf == 0 {
            term_idfs.push(0.0);
            continue;
        }
        let df_f = gdf as f64;
        let idf = ((n_docs - df_f + 0.5) / (df_f + 0.5) + 1.0).ln();
        term_idfs.push(idf * (*weight) * 0.45);
        for (s_idx, sh) in shards.iter().enumerate() {
            if !shard_active[s_idx] {
                continue;
            }
            let s_ord = s_idx as u16;
            sh.visit_stem_postings(st, |doc, _tf| {
                let tref = MultiTurnRef {
                    shard_ord: s_ord,
                    turn_idx: doc as u32,
                };
                let dl = turn_dl(tref);
                let len_norm = (avgdl / dl.max(avgdl)).sqrt();
                *concept_sc.entry(tref).or_insert(0.0) += (*weight) * idf * len_norm;
                matched_per_turn.entry(tref).or_default().push(primary_count + ci);
            });
        }
        if let Some(dlist) = live.postings.get(st) {
            for &ti in dlist {
                let tref = MultiTurnRef {
                    shard_ord: live_ord,
                    turn_idx: ti as u32,
                };
                let dl = live.turns[ti].stem_len;
                let len_norm = (avgdl / dl.max(avgdl)).sqrt();
                *concept_sc.entry(tref).or_insert(0.0) += (*weight) * idf * len_norm;
                matched_per_turn.entry(tref).or_default().push(primary_count + ci);
            }
        }
    }
    for (tref, csc) in concept_sc {
        *base_sc.entry(tref).or_insert(0.0) += csc.min(cfg.concept_cap * 0.5);
    }

    // Cross-script Katakana <-> ASCII phonetic postings across active shards + live
    if !q_phon.is_empty() {
        for (s_idx, sh) in shards.iter().enumerate() {
            if !shard_active[s_idx] {
                continue;
            }
            let s_ord = s_idx as u16;
            sh.visit_phonetic_matches(&q_phon, |doc, df, is_exact| {
                let tref = MultiTurnRef {
                    shard_ord: s_ord,
                    turn_idx: doc as u32,
                };
                let df_f = df.max(1) as f64;
                let idf = ((n_docs - df_f + 0.5) / (df_f + 0.5) + 1.0).ln().max(1.0);
                let exact_w = if is_exact { 1.15 } else { 0.90 };
                let dl = turn_dl(tref);
                *base_sc.entry(tref).or_insert(0.0) +=
                    exact_w * bm25_term_score(1.0, dl, avgdl, idf, k1, b);
            });
        }
        let has_q_kata = q_phon.iter().any(|p| p.is_katakana);
        if has_q_kata || !live.katakana_phon_postings.is_empty() {
            for qt in &q_phon {
                let target_map = if qt.is_katakana {
                    &live.ascii_phon_postings
                } else {
                    if live.katakana_phon_postings.is_empty() {
                        continue;
                    }
                    &live.katakana_phon_postings
                };
                for (skel, dlist) in target_map {
                    if crate::reasoning::phonetic_skeletons_match(&qt.skeleton, skel) {
                        let df_v = dlist.len() as f64;
                        let idf = ((n_docs - df_v + 0.5) / (df_v + 0.5) + 1.0).ln().max(1.0);
                        let exact_w = if skel == &qt.skeleton { 1.15 } else { 0.90 };
                        for &ti in dlist {
                            let tref = MultiTurnRef {
                                shard_ord: live_ord,
                                turn_idx: ti as u32,
                            };
                            let dl = live.turns[ti].stem_len;
                            *base_sc.entry(tref).or_insert(0.0) +=
                                exact_w * bm25_term_score(1.0, dl, avgdl, idf, k1, b);
                        }
                    }
                }
            }
        }
    }

    // Narrow relative date-window seeding ("yesterday", "3 days ago") if lexical matches are sparse
    if let Some((min_d, max_d, true)) = date_window {
        if base_sc.len() < 16 {
            for (s_idx, sh) in shards.iter().enumerate() {
                let s_ord = s_idx as u16;
                for ti in 0..sh.num_turns() {
                    let day_opt = sh
                        .turn_meta_v3(ti)
                        .map(|m| m.day)
                        .or_else(|| sh.turn_view(ti).map(|(d, _, _, _)| d));
                    if let Some(d) = day_opt {
                        if d >= min_d && d <= max_d {
                            base_sc
                                .entry(MultiTurnRef {
                                    shard_ord: s_ord,
                                    turn_idx: ti as u32,
                                })
                                .or_insert(0.0);
                        }
                    }
                }
            }
            for (ti, t) in live.turns.iter().enumerate() {
                if t.day >= min_d && t.day <= max_d {
                    base_sc
                        .entry(MultiTurnRef {
                            shard_ord: live_ord,
                            turn_idx: ti as u32,
                        })
                        .or_insert(0.0);
                }
            }
        }
    }

    // Same-session ±1 / ±2 adjacency propagation + sparse session topical gravity
    let turn_session_id = |tref: MultiTurnRef| -> Option<String> {
        if tref.shard_ord == live_ord {
            live.turns
                .get(tref.turn_idx as usize)
                .map(|t| t.session_id.clone())
        } else {
            shards[tref.shard_ord as usize]
                .turn_view(tref.turn_idx as usize)
                .map(|(_, sid, _, _)| sid.to_string())
        }
    };

    let base_keys: Vec<(MultiTurnRef, f64)> =
        base_sc.iter().map(|(&k, &v)| (k, v)).collect();
    let mut candidate_set: HashSet<MultiTurnRef> = base_keys.iter().map(|(k, _)| *k).collect();
    let mut sess_hits: HashMap<String, Vec<f64>> = HashMap::new();

    for &(tref, sc) in &base_keys {
        if sc <= 0.05 {
            continue;
        }
        let Some(sid) = turn_session_id(tref) else {
            continue;
        };
        if sc > 0.08 {
            sess_hits.entry(sid.clone()).or_default().push(sc);
        }
        let shard_len = if tref.shard_ord == live_ord {
            live.len()
        } else {
            shards[tref.shard_ord as usize].num_turns()
        };
        let ti = tref.turn_idx as usize;
        for delta in [-2isize, -1, 1, 2] {
            if (delta.abs() == 1 && cfg.neighbor_weight <= 0.0)
                || (delta.abs() == 2 && cfg.neighbor2_weight <= 0.0)
            {
                continue;
            }
            let n_ti = ti as isize + delta;
            if n_ti >= 0 && (n_ti as usize) < shard_len {
                let nref = MultiTurnRef {
                    shard_ord: tref.shard_ord,
                    turn_idx: n_ti as u32,
                };
                if turn_session_id(nref).as_deref() == Some(sid.as_str()) {
                    candidate_set.insert(nref);
                }
            }
        }
    }

    let mut sess_sc: HashMap<String, f64> = HashMap::new();
    if cfg.session_weight > 0.0 {
        for (sid, mut vals) in sess_hits {
            vals.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
            let tk = vals.len().min(3);
            let mean = vals.iter().take(tk).sum::<f64>() / (tk as f64);
            sess_sc.insert(sid, mean);
        }
    }

    let q_bigrams: Vec<(String, String)> = raw_q_stems
        .windows(2)
        .filter(|w| !target_speaker_terms.contains(&w[0]) && !target_speaker_terms.contains(&w[1]))
        .map(|w| (w[0].clone(), w[1].clone()))
        .collect();
    let is_temp_q = is_temporal_query(query);

    mstats.sparse_turns_scored = candidate_set.len();
    let mut scored_candidates: Vec<(MultiTurnRef, f64)> = Vec::with_capacity(candidate_set.len());

    for tref in candidate_set {
        let mut sc = base_sc.get(&tref).copied().unwrap_or(0.0);
        let Some((day, sid_str, _tid_str, norm_txt, has_temp, is_user_t, is_asst_t)) = (if tref.shard_ord == live_ord {
            live.turns.get(tref.turn_idx as usize).map(|t| {
                let iu = if any_explicit_ua {
                    t.speaker.as_deref() == Some("user")
                } else {
                    t.pos_in_session % 2 == 0
                };
                let ia = if any_explicit_ua {
                    t.speaker.as_deref() == Some("assistant")
                } else {
                    t.pos_in_session % 2 == 1
                };
                (
                    t.day,
                    t.session_id.as_str(),
                    t.turn_id.as_str(),
                    t.norm_text.as_str(),
                    t.has_temporal_cue,
                    iu,
                    ia,
                )
            })
        } else {
            let sh = shards[tref.shard_ord as usize];
            let ti = tref.turn_idx as usize;
            sh.turn_view(ti).map(|(d, sid, tid, txt)| {
                let (ht, iu, ia) = if let Some(m) = sh.turn_meta_v3(ti) {
                    let u = if any_explicit_ua {
                        m.is_user_speaker()
                    } else {
                        m.pos_in_session % 2 == 0
                    };
                    let a = if any_explicit_ua {
                        m.is_assistant_speaker()
                    } else {
                        m.pos_in_session % 2 == 1
                    };
                    (m.has_temporal_cue(), u, a)
                } else {
                    (has_temporal_cue(txt), ti % 2 == 0, ti % 2 == 1)
                };
                (d, sid, tid, txt, ht, iu, ia)
            })
        }) else {
            continue;
        };

        let ti = tref.turn_idx as usize;
        if cfg.neighbor_weight > 0.0 {
            if ti > 0 {
                let prev = MultiTurnRef {
                    shard_ord: tref.shard_ord,
                    turn_idx: (ti - 1) as u32,
                };
                if let Some(&psc) = base_sc.get(&prev) {
                    if turn_session_id(prev).as_deref() == Some(sid_str) {
                        sc += cfg.neighbor_weight * psc;
                    }
                }
            }
            let next = MultiTurnRef {
                shard_ord: tref.shard_ord,
                turn_idx: (ti + 1) as u32,
            };
            if let Some(&nsc) = base_sc.get(&next) {
                if turn_session_id(next).as_deref() == Some(sid_str) {
                    sc += cfg.neighbor_weight * nsc;
                }
            }
        }
        if cfg.neighbor2_weight > 0.0 {
            if ti >= 2 {
                let prev2 = MultiTurnRef {
                    shard_ord: tref.shard_ord,
                    turn_idx: (ti - 2) as u32,
                };
                if let Some(&psc) = base_sc.get(&prev2) {
                    if turn_session_id(prev2).as_deref() == Some(sid_str) {
                        sc += cfg.neighbor2_weight * psc;
                    }
                }
            }
            let next2 = MultiTurnRef {
                shard_ord: tref.shard_ord,
                turn_idx: (ti + 2) as u32,
            };
            if let Some(&nsc) = base_sc.get(&next2) {
                if turn_session_id(next2).as_deref() == Some(sid_str) {
                    sc += cfg.neighbor2_weight * nsc;
                }
            }
        }

        if cfg.session_weight > 0.0 {
            let ss = sess_sc.get(sid_str).copied().unwrap_or(0.0);
            if sc > 0.05 {
                sc += cfg.session_weight * ss;
            } else if ss > 0.0 {
                sc += (if is_user_assistant_log { 1.0 } else { 0.30 }) * cfg.session_weight * ss;
            }
        }

        if cfg.bigram_weight > 0.0 && sc > 0.1 && !q_bigrams.is_empty() {
            let (_, body) = split_speaker(norm_txt);
            let t_stems = content_stems(body);
            let bg_hits = q_bigrams
                .iter()
                .filter(|(a, b_st)| t_stems.windows(2).any(|w| &w[0] == a && &w[1] == b_st))
                .count();
            sc += cfg.bigram_weight * (bg_hits as f64);
        }
        if cfg.temporal_weight > 0.0 && is_temp_q && has_temp && sc > 0.1 {
            sc += cfg.temporal_weight;
        }
        if let Some((min_d, max_d, is_narrow)) = date_window {
            let d = day;
            if d >= min_d && d <= max_d {
                let boost = if is_narrow {
                    cfg.date_window_weight * 1.4
                } else {
                    cfg.date_window_weight * 0.55
                };
                if sc > 0.0 || is_narrow {
                    sc += boost;
                }
            } else if is_narrow && d >= min_d - 5 && d <= max_d + 5 && sc > 0.0 {
                sc += cfg.date_window_weight * 0.65;
            }
        }

        let b_raw = base_sc.get(&tref).copied().unwrap_or(0.0);
        if single_named_speaker && cfg.speaker_boost > 1.0 {
            if is_target_speaker_turn(tref) {
                if sc > 0.0 {
                    sc *= cfg.speaker_boost;
                } else {
                    sc = 0.05;
                }
            } else if sc > 0.0 {
                if b_raw > 0.5 {
                    sc *= 0.90;
                } else {
                    sc *= 0.65;
                }
            }
        } else if is_user_assistant_log && sc > 0.0 {
            if is_user_t {
                if first_person && !asks_assistant {
                    sc *= 1.65;
                }
            } else if is_asst_t {
                if asks_assistant {
                    sc *= 1.20;
                } else if first_person {
                    sc *= 0.40;
                }
            }
        }

        if sc > 0.0 {
            scored_candidates.push((tref, sc));
        }
    }

    // Deduplicate `(session_id, turn_id)` newest-shard-first (live_ord > newer shard > older shard)
    scored_candidates.sort_by(|a, b| {
        b.0.shard_ord
            .cmp(&a.0.shard_ord)
            .then_with(|| b.0.turn_idx.cmp(&a.0.turn_idx))
    });
    let mut seen_turn_ids: HashSet<(String, String)> = HashSet::new();
    scored_candidates.retain(|&(tref, _)| {
        let pair = if tref.shard_ord == live_ord {
            live.turns
                .get(tref.turn_idx as usize)
                .map(|t| (t.session_id.clone(), t.turn_id.clone()))
        } else {
            shards[tref.shard_ord as usize]
                .turn_view(tref.turn_idx as usize)
                .map(|(_, s, t, _)| (s.to_string(), t.to_string()))
        };
        match pair {
            Some((s, t)) if !t.is_empty() => seen_turn_ids.insert((s, t)),
            Some(_) => true,
            None => false,
        }
    });

    scored_candidates.sort_by(|a, b| {
        b.1.partial_cmp(&a.1)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| b.0.shard_ord.cmp(&a.0.shard_ord))
            .then_with(|| a.0.turn_idx.cmp(&b.0.turn_idx))
    });
    scored_candidates.truncate(cfg.candidate_pool);

    let q_tok_set: HashSet<TokenId> = tokenizer.encode_text(query).into_iter().collect();
    let mut covered = vec![0u32; primary_terms.len() + concept_terms.len()];
    let mut taken = vec![false; scored_candidates.len()];
    let mut tok_cache: Vec<Option<Vec<TokenId>>> = vec![None; scored_candidates.len()];
    let mut used_tokens = 0usize;
    let mut hits: Vec<MemoryPackHit> = Vec::new();
    let mut out_tokens: Vec<TokenId> = Vec::new();
    let delim = tokenizer.delimiter();

    let get_cand_tokens = |idx: usize,
                           tref: MultiTurnRef,
                           cache: &mut [Option<Vec<TokenId>>]|
     -> Vec<TokenId> {
        if let Some(ref c) = cache[idx] {
            return c.clone();
        }
        let toks = if tref.shard_ord == live_ord {
            live.turns[tref.turn_idx as usize].tokens(tokenizer).to_vec()
        } else {
            shards[tref.shard_ord as usize].turn_tokens_or_encode(tref.turn_idx as usize, tokenizer)
        };
        cache[idx] = Some(toks.clone());
        toks
    };

    loop {
        let mut best_i: Option<usize> = None;
        let mut best_val = -1.0f64;

        for (idx, &(tref, sc)) in scored_candidates.iter().enumerate() {
            if taken[idx] {
                continue;
            }
            let text_byte_len = if tref.shard_ord == live_ord {
                live.turns[tref.turn_idx as usize].norm_text.len()
            } else {
                shards[tref.shard_ord as usize]
                    .turn_meta_v3(tref.turn_idx as usize)
                    .map_or(64, |m| m.text_len as usize)
            };
            let approx_ex_len = if text_byte_len >= cfg.max_excerpt_tokens * 6 {
                cfg.max_excerpt_tokens
            } else {
                get_cand_tokens(idx, tref, &mut tok_cache)
                    .len()
                    .min(cfg.max_excerpt_tokens)
                    .max(1)
            };
            let extra = if hits.is_empty() {
                approx_ex_len
            } else {
                approx_ex_len + 1
            };
            if used_tokens + extra > cfg.budget_tokens {
                continue;
            }

            let cov = matched_per_turn
                .get(&tref)
                .map(|mq| submodular_marginal_gain(&term_idfs, mq, &covered, cfg.coverage_gamma))
                .unwrap_or(0.0);
            let val = sc + cfg.coverage_weight * cov;
            if val > best_val {
                best_val = val;
                best_i = Some(idx);
            }
        }

        let Some(bi) = best_i else {
            break;
        };
        taken[bi] = true;
        let (tref, sc) = scored_candidates[bi];
        let turn_tokens = get_cand_tokens(bi, tref, &mut tok_cache);
        let excerpt = best_token_window(&turn_tokens, &q_tok_set, cfg.max_excerpt_tokens);
        let delim_cost = if hits.is_empty() { 0 } else { 1 };
        if used_tokens + delim_cost + excerpt.len() > cfg.budget_tokens {
            continue;
        }
        if delim_cost == 1 {
            out_tokens.push(delim);
        }
        out_tokens.extend_from_slice(&excerpt);
        used_tokens = out_tokens.len();

        if let Some(mq) = matched_per_turn.get(&tref) {
            for &qi in mq {
                if qi < covered.len() {
                    covered[qi] += 1;
                }
            }
        }

        let (sid, tid) = if tref.shard_ord == live_ord {
            let t = &live.turns[tref.turn_idx as usize];
            (t.session_id.clone(), t.turn_id.clone())
        } else {
            let (_, s, t, _) = shards[tref.shard_ord as usize]
                .turn_view(tref.turn_idx as usize)
                .unwrap_or((0, "", "", ""));
            (s.to_string(), t.to_string())
        };
        hits.push(MemoryPackHit {
            session_id: sid,
            turn_id: tid,
            score: sc,
            excerpt_tokens: excerpt,
        });
    }

    (
        MemoryPack {
            hits,
            total_tokens: out_tokens.len(),
            tokens: out_tokens,
        },
        mstats,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::O200kTokenizer;

    #[test]
    fn stemmer_unifies_silent_e_and_doubled_consonants() {
        assert_eq!(light_stem("bike"), light_stem("bikes"));
        assert_eq!(light_stem("bike"), light_stem("biking"));
        assert_eq!(light_stem("bake"), light_stem("baking"));
        assert_eq!(light_stem("movie"), light_stem("movies"));
        assert_eq!(light_stem("jog"), light_stem("jogging"));
        assert_eq!(light_stem("wedding"), light_stem("weddings"));
        assert_eq!(light_stem("broke"), light_stem("broken"));
        assert_eq!(light_stem("volunteer"), light_stem("volunteering"));
        assert_eq!(light_stem("order"), light_stem("ordering"));
    }

    #[test]
    fn memory_index_packs_within_exact_budget_and_recalls_multihop() {
        let tok = O200kTokenizer::try_new().expect("o200k");
        let mut idx = MemoryIndex::new();
        idx.add_turn(
            &tok,
            "D1",
            "D1:1",
            19500,
            "Caroline: I painted a sunrise over the lake yesterday.",
        );
        idx.add_turn(
            &tok,
            "D1",
            "D1:2",
            19500,
            "Mel: That sounds relaxing! Did you use watercolors?",
        );
        idx.add_turn(
            &tok,
            "D2",
            "D2:1",
            19510,
            "Mel: I adopted a rescue puppy named Biscuit last week.",
        );
        idx.add_turn(
            &tok,
            "D3",
            "D3:1",
            19520,
            "Caroline: The weather is nice today.",
        );

        let cfg = MemoryConfig {
            budget_tokens: 60,
            max_excerpt_tokens: 10,
            ..MemoryConfig::default()
        };
        let pack = idx.retrieve_and_pack(
            &tok,
            "What did Caroline paint and what pet did Mel adopt?",
            &cfg,
        );
        assert!(pack.total_tokens <= 60);
        let tids: HashSet<&str> = pack.hits.iter().map(|h| h.turn_id.as_str()).collect();
        assert!(tids.contains("D1:1"), "expected painting turn, got {tids:?}");
        assert!(tids.contains("D2:1"), "expected puppy turn, got {tids:?}");
    }

    #[test]
    fn memory_index_supports_japanese_cjk_bigrams() {
        let tok = O200kTokenizer::new();
        let mut idx = MemoryIndex::new();
        idx.add_turn(&tok, "s1", "t1", 19800, "田中: 来週の火曜日に名古屋駅で打ち合わせします。");
        idx.add_turn(&tok, "s1", "t2", 19800, "佐藤: 了解です、資料を準備しておきます。");
        idx.add_turn(&tok, "s2", "t3", 19805, "田中: 新しいサーバーのメモリは64GBにしました。");

        let cfg = MemoryConfig::default();
        let pack = idx.retrieve_and_pack(&tok, "名古屋駅での打ち合わせはいつ？", &cfg);
        assert!(!pack.hits.is_empty());
        assert_eq!(pack.hits[0].turn_id, "t1");
        assert!(pack.total_tokens <= cfg.budget_tokens);
    }

    #[test]
    fn memory_index_optional_caller_lexicon_expands_without_defaults() {
        let tok = O200kTokenizer::new();
        let mut idx = MemoryIndex::new();
        idx.add_turn(&tok, "s1", "t1", 19800, "Alice: I spent the weekend making ceramic pottery.");
        idx.add_turn(&tok, "s2", "t2", 19802, "Bob: The weather was sunny yesterday.");

        let cfg = MemoryConfig::default();
        // Default index has an empty lexicon (zero hardcoded domain thesaurus).
        let pack_default = idx.retrieve_and_pack(&tok, "What hobby does Alice enjoy?", &cfg);
        assert!(pack_default.hits.iter().all(|h| h.turn_id != "t1" || h.score < 1.0));

        // Opt-in caller-injected domain alias resolves the semantic gap cleanly.
        idx.add_alias("hobby", &["pottery", "hiking"]);
        let pack_lex = idx.retrieve_and_pack(&tok, "What hobby does Alice enjoy?", &cfg);
        assert!(!pack_lex.hits.is_empty());
        assert_eq!(pack_lex.hits[0].turn_id, "t1");
    }

    #[test]
    fn u1_memory_index_bmem_persistence_and_mapped_search() {
        let tok = O200kTokenizer::new();
        let mut idx = MemoryIndex::new();
        idx.add_turn(&tok, "s1", "t1", 19800, "Alice: I bought a red gravel bicycle in Kyoto.");
        idx.add_turn(&tok, "s2", "t2", 19805, "Bob: The Tokyo train schedule changed on Monday.");
        idx.add_alias("bike", &["bicycle"]);

        let dir = std::env::temp_dir().join(format!("babelea_u1_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("mem.bmem");

        let written = idx.save_to_path(&path).unwrap();
        assert!(written > 32);

        // 1. Full round-trip restore including caller-injected alias
        let restored = MemoryIndex::load_from_path(&path, &tok).unwrap();
        assert_eq!(restored.len(), 2);
        let pack = restored.retrieve_and_pack(&tok, "Where did Alice buy her bike?", &MemoryConfig::default());
        assert!(!pack.hits.is_empty());
        assert_eq!(pack.hits[0].turn_id, "t1");

        // 2. Direct zero-copy MappedMemoryPack BM25 search
        let mapped = MappedMemoryPack::open(&path).unwrap();
        assert_eq!(mapped.num_turns(), 2);
        let hits = mapped.search_bm25("Kyoto gravel bicycle", 2);
        assert!(!hits.is_empty());
        let (_, _, tid, txt) = mapped.turn_view(hits[0].0).unwrap();
        assert_eq!(tid, "t1");
        assert!(txt.contains("Kyoto"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn memory_index_from_bytes_preserves_stemmed_and_cjk_lexicon_without_double_stemming() {
        let tok = O200kTokenizer::new();
        let mut idx = MemoryIndex::new();
        idx.add_turn(&tok, "s1", "t1", 19_800, "Alice: I visited the college campus in Kyoto.");
        idx.add_alias("university", &["college", "大学"]);
        idx.add_alias("大学のキャンパス", &["university"]);

        let expected_lex = idx.lexicon_clone();
        assert!(expected_lex.contains_key("univers"));

        // Roundtrip twice through `.bmem` v3 and ensure zero double-stemming or CJK key drift.
        let bytes1 = idx.try_to_bytes_with_tokenizer(&tok).unwrap();
        let restored1 = MemoryIndex::from_bytes(&bytes1, &tok).unwrap();
        assert_eq!(restored1.lexicon_clone(), expected_lex);

        let bytes2 = restored1.try_to_bytes_with_tokenizer(&tok).unwrap();
        let restored2 = MemoryIndex::from_bytes(&bytes2, &tok).unwrap();
        assert_eq!(restored2.lexicon_clone(), expected_lex);
        assert!(restored2.lexicon_clone().contains_key("univers"));
        assert!(!restored2.lexicon_clone().contains_key("univ"));
    }

    #[test]
    fn encode_bmem_v3_truncates_overlong_multibyte_utf8_on_char_boundary() {
        let tok = O200kTokenizer::new();
        let mut idx = MemoryIndex::new();
        // Both exceed their byte caps with a 3-byte UTF-8 char straddling the raw byte limit.
        let long_sid = format!("a{}", "あ".repeat(22_000));
        let long_tid = format!("a{}", "あ".repeat(1_400));
        assert!(long_sid.len() > u16::MAX as usize);
        assert!(long_tid.len() > TURN_TID_LEN_MASK as usize);
        assert!(!long_sid.is_char_boundary(u16::MAX as usize));
        assert!(!long_tid.is_char_boundary(TURN_TID_LEN_MASK as usize));

        idx.add_turn(&tok, long_sid, long_tid, 19_800, "Alice: multibyte boundary test");
        let bytes = idx.try_to_bytes().unwrap();
        let mapped = MappedMemoryPack::from_bytes(bytes).unwrap();
        assert!(mapped.verify_integrity());

        let (_, sid, tid, txt) = mapped.turn_view(0).expect("truncated sid/tid must remain valid UTF-8");
        assert!(sid.len() <= u16::MAX as usize);
        assert!(tid.len() <= TURN_TID_LEN_MASK as usize);
        assert!(sid.starts_with("aあ"));
        assert!(tid.starts_with("aあ"));
        assert!(txt.contains("multibyte boundary test"));
    }

    struct HighIdTokenizer;
    impl Tokenizer for HighIdTokenizer {
        fn id(&self) -> &str {
            "test-high-u32"
        }
        fn encode_fact(&self, text: &str) -> crate::fact::TokenBlock {
            crate::fact::TokenBlock { tokens: self.encode_text(text) }
        }
        fn encode_text(&self, text: &str) -> Vec<TokenId> {
            vec![0x01_02_03_04, 0x02_00_00_00 + (text.len() as u32)]
        }
        fn decode(&self, _tokens: &[TokenId]) -> String {
            String::new()
        }
        fn delimiter(&self) -> TokenId {
            0x01_FF_FF_FF
        }
    }

    #[test]
    fn merge_bmem_shards_widens_u24_to_u32_and_rejects_corrupt_token_arena() {
        let o200k = O200kTokenizer::new();
        let high_tok = HighIdTokenizer;

        // Shard 1: u24 pre-encoded tokens
        let mut idx_u24 = MemoryIndex::new();
        idx_u24.add_turn(&o200k, "s1", "t_u24", 19_800, "Alice: espresso grinder");
        let sh_u24 = MappedMemoryPack::from_bytes(idx_u24.to_bytes_with_tokenizer(&o200k)).unwrap();
        assert!(sh_u24.has_preencoded_tokens() && sh_u24.is_u24_token_arena());
        let expected_u24_tokens = sh_u24.turn_tokens_or_encode(0, &o200k);
        assert!(!expected_u24_tokens.is_empty());

        // Shard 2: u32 pre-encoded tokens (IDs >= 1<<24)
        let mut idx_u32 = MemoryIndex::new();
        idx_u32.add_turn(&high_tok, "s2", "t_u32", 19_801, "Bob: telescope mirror");
        let sh_u32 = MappedMemoryPack::from_bytes(idx_u32.to_bytes_with_tokenizer(&high_tok)).unwrap();
        assert!(sh_u32.has_preencoded_tokens() && !sh_u32.is_u24_token_arena());
        let expected_u32_tokens = sh_u32.turn_tokens_or_encode(0, &high_tok);
        assert!(expected_u32_tokens.iter().all(|&id| id >= (1u32 << 24)));

        // A) Mixed u24 + u32 with tokenizer: None widens u24 -> u32 without dropping tokens.
        let merged_mixed =
            merge_bmem_shards::<O200kTokenizer>(&[&sh_u24, &sh_u32], None).unwrap();
        let merged_mixed_pack = MappedMemoryPack::from_bytes(merged_mixed).unwrap();
        assert!(merged_mixed_pack.has_preencoded_tokens());
        assert!(!merged_mixed_pack.is_u24_token_arena());
        assert_eq!(merged_mixed_pack.num_turns(), 2);
        // Pass HighIdTokenizer so any accidental fallback re-encode would mismatch expected_u24_tokens.
        assert_eq!(merged_mixed_pack.turn_tokens_or_encode(0, &high_tok), expected_u24_tokens);
        assert_eq!(merged_mixed_pack.turn_tokens_or_encode(1, &o200k), expected_u32_tokens);

        // B) u24 shard + tokenless shard re-encoded with HighIdTokenizer widens dynamically without truncating high bits.
        let mut idx_no_tok = MemoryIndex::new();
        idx_no_tok.add_turn(&o200k, "s3", "t_reenc", 19_802, "Carol: pottery wheel");
        let sh_no_tok = MappedMemoryPack::from_bytes(idx_no_tok.to_bytes()).unwrap();
        assert!(!sh_no_tok.has_preencoded_tokens());

        let merged_reenc = merge_bmem_shards(&[&sh_u24, &sh_no_tok], Some(&high_tok)).unwrap();
        let merged_reenc_pack = MappedMemoryPack::from_bytes(merged_reenc).unwrap();
        assert!(merged_reenc_pack.has_preencoded_tokens());
        assert!(!merged_reenc_pack.is_u24_token_arena());
        assert_eq!(merged_reenc_pack.turn_tokens_or_encode(0, &high_tok), expected_u24_tokens);
        let reenc_tokens = merged_reenc_pack.turn_tokens_or_encode(1, &o200k);
        assert_eq!(reenc_tokens[0], 0x01_02_03_04);
        assert!(reenc_tokens[1] >= 0x02_00_00_00);

        // C) Corrupt TurnMetaV3 tok_len exceeding SEC_MEM_TOKEN_ARENA returns Err(InvalidData) instead of panicking.
        let mut corrupt_bytes = idx_u24.to_bytes_with_tokenizer(&o200k);
        let meta_off = u64::from_le_bytes(
            corrupt_bytes[BMEM_V3_HEADER_LEN..BMEM_V3_HEADER_LEN + 8]
                .try_into()
                .unwrap(),
        ) as usize;
        // tok_packed is at byte offset 28..36 inside TurnMetaV3; tok_len is in its top 16 bits (34..36).
        corrupt_bytes[meta_off + 34..meta_off + 36].copy_from_slice(&u16::MAX.to_le_bytes());
        let new_hdr_crc = compute_bmem_v3_header_crc(&corrupt_bytes);
        corrupt_bytes[48..56].copy_from_slice(&new_hdr_crc.to_le_bytes());
        let corrupt_shard = MappedMemoryPack::from_bytes(corrupt_bytes).unwrap();
        let err = merge_bmem_shards::<O200kTokenizer>(&[&corrupt_shard], None)
            .expect_err("corrupt token arena slice must return Err instead of panicking");
        assert_eq!(err.kind(), std::io::ErrorKind::InvalidData);
    }

    fn build_legacy_bmem_v2(
        turns: &[(Day, &str, &str, &str)],
        aliases: &[(&str, &[&str])],
    ) -> Vec<u8> {
        let mut payload = Vec::new();
        put_varint(&mut payload, turns.len() as u64);
        for (pos_in_session, &(day, sid, tid, text)) in turns.iter().enumerate() {
            payload.extend_from_slice(&day.to_le_bytes());
            put_str(&mut payload, sid);
            put_str(&mut payload, tid);
            put_str(&mut payload, text);
            put_varint(&mut payload, pos_in_session as u64);
            payload.push(0);
        }

        let mut postings: std::collections::BTreeMap<String, Vec<(u64, u64)>> =
            std::collections::BTreeMap::new();
        for (ti, &(_, _, _, text)) in turns.iter().enumerate() {
            let (_, body) = split_speaker(text);
            let mut tf_map: HashMap<String, u64> = HashMap::new();
            for st in content_stems(body) {
                *tf_map.entry(st).or_insert(0) += 1;
            }
            for (st, tf) in tf_map {
                postings.entry(st).or_default().push((ti as u64, tf));
            }
        }

        let post_off = payload.len() as u64;
        put_varint(&mut payload, postings.len() as u64);
        let mut stem_offs = Vec::with_capacity(postings.len());
        for (stem, docs) in &postings {
            stem_offs.push(payload.len() as u64);
            put_str(&mut payload, stem);
            put_varint(&mut payload, docs.len() as u64);
            let mut prev = 0u64;
            for &(doc_id, tf) in docs {
                put_varint(&mut payload, doc_id - prev);
                put_varint(&mut payload, tf);
                prev = doc_id;
            }
        }

        put_varint(&mut payload, aliases.len() as u64);
        for &(k, exps) in aliases {
            put_str(&mut payload, k);
            put_varint(&mut payload, exps.len() as u64);
            for &e in exps {
                put_str(&mut payload, e);
            }
        }

        let stem_dir_off = payload.len() as u64;
        for off in &stem_offs {
            payload.extend_from_slice(&off.to_le_bytes());
        }

        let crc = bmem_fnv1a(&payload);
        let mut out = Vec::with_capacity(BMEM_V2_HEADER_LEN + payload.len());
        out.extend_from_slice(&BMEM_V2_MAGIC);
        out.extend_from_slice(&(turns.len() as u32).to_le_bytes());
        out.extend_from_slice(&(postings.len() as u32).to_le_bytes());
        out.extend_from_slice(&post_off.to_le_bytes());
        out.extend_from_slice(&stem_dir_off.to_le_bytes());
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&payload);
        out
    }

    #[test]
    fn bmem_v2_from_backing_restores_speaker_stems_and_lexicon() {
        let v2_bytes = build_legacy_bmem_v2(
            &[
                (19_700, "s1", "t1", "Alice: vintage espresso grinder"),
                (19_701, "s1", "t2", "Bob: repaired the road bicycle"),
                (19_702, "s1", "t3", "Alice: brewed a second cup"),
            ],
            &[("bike", &["bicycle"]), ("coffee", &["espresso"])],
        );
        let mapped = MappedMemoryPack::from_bytes(v2_bytes).unwrap();
        assert_eq!(mapped.version(), 2);
        assert_eq!(mapped.num_turns(), 3);
        assert_eq!(
            mapped.speaker_stems(),
            &[light_stem("alice"), light_stem("bob")]
        );
        assert_eq!(
            mapped.lexicon_entries(),
            &[
                ("bike".to_string(), vec!["bicycle".to_string()]),
                ("coffee".to_string(), vec!["espresso".to_string()]),
            ]
        );
    }

    #[test]
    fn merge_bmem_shards_v2_with_none_tokenizer_preserves_turns_dedup_and_lexicon() {
        let tok = O200kTokenizer::new();
        let mut old_v3_idx = MemoryIndex::new();
        old_v3_idx.add_turn(&tok, "s1", "shared_t1", 19_690, "Alice: old v3 version");
        old_v3_idx.add_turn(&tok, "s1", "v3_only", 19_691, "Carol: unique v3 nebula note");
        let old_v3 = MappedMemoryPack::from_bytes(old_v3_idx.to_bytes_with_tokenizer(&tok)).unwrap();

        let v2_bytes = build_legacy_bmem_v2(
            &[
                (19_700, "s1", "shared_t1", "Alice: superseded v2 draft"),
                (19_701, "s1", "shared_t1", "Alice: latest v2 espresso update"),
                (19_702, "s2", "v2_only", "Bob: ceramic kiln temperature"),
            ],
            &[("java", &["espresso"])],
        );
        let new_v2 = MappedMemoryPack::from_bytes(v2_bytes).unwrap();

        // Merging v3 + v2 with tokenizer: None must NOT drop v2 turns and must apply latest-wins dedup.
        let merged_none =
            merge_bmem_shards::<O200kTokenizer>(&[&old_v3, &new_v2], None).unwrap();
        let merged_pack = MappedMemoryPack::from_bytes(merged_none).unwrap();
        assert_eq!(merged_pack.version(), BMEM_VERSION);
        assert!(merged_pack.verify_integrity());
        assert_eq!(merged_pack.num_turns(), 3);

        let turns: Vec<(String, String, String)> = (0..merged_pack.num_turns())
            .map(|i| {
                let (_, sid, tid, txt) = merged_pack.turn_view(i).unwrap();
                (sid.to_string(), tid.to_string(), txt.to_string())
            })
            .collect();
        assert_eq!(turns[0].1, "v3_only");
        assert!(turns[0].2.contains("nebula"));
        assert_eq!(turns[1].1, "shared_t1");
        assert!(turns[1].2.contains("latest v2 espresso update"));
        assert_eq!(turns[2].1, "v2_only");
        assert!(turns[2].2.contains("ceramic kiln"));

        assert!(merged_pack.speaker_stems().contains(&light_stem("alice")));
        assert!(merged_pack.speaker_stems().contains(&light_stem("bob")));
        assert!(merged_pack.speaker_stems().contains(&light_stem("carol")));
        assert!(merged_pack
            .lexicon_entries()
            .iter()
            .any(|(k, exps)| k == &light_stem("java") && exps.contains(&light_stem("espresso"))));
        assert!(!merged_pack.search_bm25("espresso", 2).is_empty());

        // Merging v2 with tokenizer: Some(&tok) also applies latest-wins within-shard dedup and preserves lexicon.
        let merged_tok = merge_bmem_shards(&[&old_v3, &new_v2], Some(&tok)).unwrap();
        let merged_tok_pack = MappedMemoryPack::from_bytes(merged_tok).unwrap();
        assert_eq!(merged_tok_pack.version(), BMEM_VERSION);
        assert!(merged_tok_pack.has_preencoded_tokens());
        assert_eq!(merged_tok_pack.num_turns(), 3);
        let (_, _, tid1, txt1) = merged_tok_pack.turn_view(1).unwrap();
        assert_eq!(tid1, "shared_t1");
        assert!(txt1.contains("latest v2 espresso update"));
    }

    #[test]
    fn merge_bmem_shards_v2_fallback_does_not_double_stem_lexicon() {
        // "national" stems once to "nation", which would double-stem to "na" if re-stemmed.
        let tok = O200kTokenizer::new();
        let once_key = light_stem("national");
        let once_exp = light_stem("functional");
        assert_ne!(
            once_key,
            light_stem(&once_key),
            "test precondition: key must be non-idempotent under light_stem"
        );
        assert_ne!(
            once_exp,
            light_stem(&once_exp),
            "test precondition: expansion must be non-idempotent under light_stem"
        );

        let mut v3_idx = MemoryIndex::new();
        v3_idx.add_turn(&tok, "s1", "t1", 19_700, "Alice: policy briefing");
        v3_idx.add_alias("national", &["functional"]);
        let v3_pack = MappedMemoryPack::from_bytes(v3_idx.to_bytes_with_tokenizer(&tok)).unwrap();

        let v2_bytes = build_legacy_bmem_v2(
            &[(19_701, "s2", "t2", "Bob: field report")],
            &[(once_key.as_str(), &[once_exp.as_str()])],
        );
        let v2_pack = MappedMemoryPack::from_bytes(v2_bytes).unwrap();

        let merged = merge_bmem_shards::<O200kTokenizer>(&[&v3_pack, &v2_pack], None).unwrap();
        let merged_pack = MappedMemoryPack::from_bytes(merged.clone()).unwrap();
        assert!(
            merged_pack
                .lexicon_entries()
                .iter()
                .any(|(k, exps)| k == &once_key && exps.contains(&once_exp)),
            "expected pre-stemmed lexicon entry ({once_key} -> {once_exp}), got {:?}",
            merged_pack.lexicon_entries()
        );

        // Reloading via MemoryIndex::from_bytes must also preserve exact stems without double-stemming.
        let reloaded = MemoryIndex::from_bytes(&merged, &tok).unwrap();
        let reloaded_pack = MappedMemoryPack::from_bytes(reloaded.to_bytes()).unwrap();
        assert!(
            reloaded_pack
                .lexicon_entries()
                .iter()
                .any(|(k, exps)| k == &once_key && exps.contains(&once_exp)),
            "expected reloaded lexicon entry ({once_key} -> {once_exp}), got {:?}",
            reloaded_pack.lexicon_entries()
        );
    }


    #[test]
    fn japanese_and_multiword_english_speakers_match_queries() {
        // Issue #67: 3+ char Japanese speakers and 2-word English speakers must be
        // indexed in content_stems units and matched as target speakers.
        let tok = O200kTokenizer::new();
        let mut idx = MemoryIndex::new();
        idx.add_turn(&tok, "s1", "ja_alice", 19800, "アリス: 好きな食べ物はラーメンです。");
        idx.add_turn(&tok, "s1", "ja_bob", 19800, "ボブ: 今日は天気が良いですね。");
        idx.add_turn(&tok, "s2", "ja_tanaka", 19801, "田中太郎: 来週の金曜日に大阪へ出張します。");
        idx.add_turn(&tok, "s2", "ja_sato", 19801, "佐藤花子: 資料を確認しておきます。");
        idx.add_turn(&tok, "s3", "en_john", 19802, "John Smith: I enjoy hiking in the Alps.");
        idx.add_turn(&tok, "s3", "en_jane", 19802, "Jane Doe: I prefer reading mystery novels.");

        let cfg = MemoryConfig::default();

        // 3-char Katakana speaker (both topical and speaker-only queries)
        let pack_alice = idx.retrieve_and_pack(&tok, "アリスの好きな食べ物は？", &cfg);
        assert!(!pack_alice.hits.is_empty());
        assert_eq!(pack_alice.hits[0].turn_id, "ja_alice");

        let pack_alice_only = idx.retrieve_and_pack(&tok, "アリス", &cfg);
        assert!(!pack_alice_only.hits.is_empty());
        assert_eq!(pack_alice_only.hits[0].turn_id, "ja_alice");

        // 4-char Kanji speaker
        let pack_tanaka = idx.retrieve_and_pack(&tok, "田中太郎の出張先は？", &cfg);
        assert!(!pack_tanaka.hits.is_empty());
        assert_eq!(pack_tanaka.hits[0].turn_id, "ja_tanaka");

        // 2-word English speaker
        let pack_john = idx.retrieve_and_pack(&tok, "What does John Smith enjoy?", &cfg);
        assert!(!pack_john.hits.is_empty());
        assert_eq!(pack_john.hits[0].turn_id, "en_john");

        let pack_john_only = idx.retrieve_and_pack(&tok, "John Smith", &cfg);
        assert!(!pack_john_only.hits.is_empty());
        assert_eq!(pack_john_only.hits[0].turn_id, "en_john");
    }

    #[test]
    fn split_speaker_ignores_times_urls_and_common_headings() {
        // Issue #67: times, URLs, and common headings must not be misclassified as speakers.
        for non_speaker in [
            "10:30 に集合します。",
            "Meeting 10:30 in Room A",
            "https://example.com/docs を参照してください。",
            "http://localhost:8080/health",
            "注意：この操作は取り消せません。",
            "備考：詳細は別紙参照。",
            "Note: remember to update the config.",
            "Warning: disk space low.",
            "TODO: refactor parser.",
        ] {
            let (sp, body) = split_speaker(non_speaker);
            assert!(
                sp.is_none(),
                "expected no speaker for {non_speaker:?}, got {sp:?}"
            );
            assert_eq!(body, non_speaker);
        }

        // Valid speakers continue to split cleanly.
        assert_eq!(
            split_speaker("アリス: こんにちは"),
            (Some("アリス".to_string()), "こんにちは")
        );
        assert_eq!(
            split_speaker("田中太郎：お疲れ様です"),
            (Some("田中太郎".to_string()), "お疲れ様です")
        );
        assert_eq!(
            split_speaker("John Smith: Hello there"),
            (Some("john smith".to_string()), "Hello there")
        );
    }

    #[test]
    fn sec_mem_aux_meta_caps_and_reader_skip_preserve_stream_sync() {
        // Issue #67: writer caps match reader bounds, and reader skips excess entries
        // without desynchronizing subsequent alias entries.
        let tok = O200kTokenizer::new();
        let mut idx = MemoryIndex::new();
        idx.add_turn(&tok, "s1", "t1", 19800, "Alice: hello world");
        for i in 0..(BMEM_AUX_MAX_SPEAKERS + 20) {
            idx.speaker_stems.insert(format!("sp{i:05}"));
        }
        let many_exps: Vec<String> = (0..(BMEM_AUX_MAX_ALIAS_EXPANSIONS + 10))
            .map(|i| format!("exp{i:04}"))
            .collect();
        let many_refs: Vec<&str> = many_exps.iter().map(String::as_str).collect();
        idx.add_alias("alphabig", &many_refs);
        idx.add_alias("zetatail", &["keepword"]);

        let bytes = idx.to_bytes();
        let mapped = MappedMemoryPack::from_bytes(bytes).expect("open capped .bmem v3");
        assert_eq!(mapped.speaker_stems().len(), BMEM_AUX_MAX_SPEAKERS);
        let lex = mapped.lexicon_entries();
        let big = lex.iter().find(|(k, _)| k == "alphabig").expect("alphabig");
        assert_eq!(big.1.len(), BMEM_AUX_MAX_ALIAS_EXPANSIONS);
        let tail = lex.iter().find(|(k, _)| k == "zetatail").expect("zetatail");
        assert_eq!(tail.1, vec!["keepword".to_string()]);

        // Also test a legacy/uncapped aux section with >4096 speakers and >256 expansions:
        // reader must skip excess items without desynchronizing the binary stream.
        let mut aux_sec = Vec::new();
        let over_sp = BMEM_AUX_MAX_SPEAKERS + 15;
        put_varint(&mut aux_sec, over_sp as u64);
        for i in 0..over_sp {
            put_str(&mut aux_sec, &format!("legacy_sp_{i:05}"));
        }
        put_varint(&mut aux_sec, 2);
        put_str(&mut aux_sec, "big_alias");
        let over_exp = BMEM_AUX_MAX_ALIAS_EXPANSIONS + 12;
        put_varint(&mut aux_sec, over_exp as u64);
        for i in 0..over_exp {
            put_str(&mut aux_sec, &format!("legacy_exp_{i:04}"));
        }
        put_str(&mut aux_sec, "tail_alias");
        put_varint(&mut aux_sec, 1);
        put_str(&mut aux_sec, "synced_ok");

        let raw_v3 = assemble_bmem_v3_file(
            0,
            0,
            0,
            BMEM_FLAG_HEADER_CRC_O1,
            0,
            [&[], &[], &[], &[], &[], &[], &[0u8; BMEM_SHARD_BLOOM_BYTES], &aux_sec],
        );
        let mapped_legacy =
            MappedMemoryPack::from_bytes(raw_v3).expect("reader must skip excess aux entries");
        assert_eq!(mapped_legacy.speaker_stems().len(), BMEM_AUX_MAX_SPEAKERS);
        let legacy_lex = mapped_legacy.lexicon_entries();
        assert_eq!(legacy_lex.len(), 2);
        assert_eq!(legacy_lex[0].0, "big_alias");
        assert_eq!(legacy_lex[0].1.len(), BMEM_AUX_MAX_ALIAS_EXPANSIONS);
        assert_eq!(legacy_lex[1].0, "tail_alias");
        assert_eq!(legacy_lex[1].1, vec!["synced_ok".to_string()]);
    }

    #[test]
    fn neighbor_resonance_uses_session_turns_on_interleaved_sessions() {
        // Issue #67: ±1/±2 neighbor resonance must follow session_turns[sid] positions,
        // not global turn indices ti ± k.
        let tok = O200kTokenizer::new();
        let mut idx = MemoryIndex::new();
        idx.add_turn(
            &tok,
            "S1",
            "s1_t0",
            19800,
            "Alice: We discussed quantum entanglement.",
        );
        idx.add_turn(
            &tok,
            "S2",
            "s2_t0",
            19800,
            "Bob: The cafeteria served pasta.",
        );
        idx.add_turn(
            &tok,
            "S1",
            "s1_t1",
            19800,
            "Alice: It happened inside Building Nine.",
        );
        idx.add_turn(
            &tok,
            "S2",
            "s2_t1",
            19800,
            "Bob: Tomorrow is Tuesday.",
        );
        idx.add_turn(
            &tok,
            "S1",
            "s1_t2",
            19800,
            "Alice: Bring your visitor badge.",
        );

        let cfg = MemoryConfig {
            session_weight: 0.0,
            bridge_weight: 0.0,
            concept_weight: 0.0,
            neighbor_weight: 0.35,
            neighbor2_weight: 0.22,
            ..MemoryConfig::default()
        };
        let pack = idx.retrieve_and_pack(&tok, "quantum entanglement", &cfg);
        let score_of = |tid: &str| {
            pack.hits
                .iter()
                .find(|h| h.turn_id == tid)
                .map(|h| h.score)
        };
        let sc1 = score_of("s1_t1").expect("±1 same-session neighbor must resonate");
        let sc2 = score_of("s1_t2").expect("±2 same-session neighbor must resonate");
        assert!(sc1 > sc2, "±1 neighbor ({sc1}) should outscore ±2 ({sc2})");
        assert!(score_of("s2_t0").is_none(), "other session must not resonate");
        assert!(score_of("s2_t1").is_none(), "other session must not resonate");
    }
}
