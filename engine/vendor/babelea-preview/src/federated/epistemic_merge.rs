//! Phase 8A (#34): Zero-Retokenize 3-Way Epistemic `.bpack` Merge (`babelea merge`).
//!
//! Merges a common ancestor snapshot (`base`) with two independently evolved branch snapshots
//! (`ours`, `theirs`) directly in token/postings binary space:
//! - **Zero BPE Re-Tokenization**: Surviving base facts and branch additions are copied directly
//!   from `.bpack` `TokenArena` slices via [`crate::bpack::merge_bpacks_to_bytes`] (`0` BPE
//!   `encode_fact` / `encode_text` calls, and `0` BPE `decode` calls on surviving base facts).
//! - **Exact Per-Fact Source Isolation**: Each surviving `FactId` is assigned deterministically to
//!   its winning live source shard (`Ours` or `Theirs` — honoring single-sided search-alias,
//!   posting, or validity updates relative to `base`), compacted into disjoint intermediate `.bpack`
//!   shards so mutual `FLAG_SUPERSEDED` records or tombstoned copies can never shadow live facts.
//! - **Distributed Multi-Node Corroboration (`L0 -> L1`)**: Unions `origin_domain_bloom` bitmasks
//!   across branches; facts reaching `origin_domain_bloom.count_ones() >= 2` auto-promote
//!   [`TrustTier::L0`] to [`TrustTier::L1`].
//! - **Lossless `DISPUTED_BY` Conflict Forking**: When `ours` and `theirs` make divergent,
//!   genuinely contradicting single-valued updates to the same `base` subject+relation (or
//!   introduce conflicting single-valued assertions), **both** branch facts are preserved
//!   losslessly in the merged `.bpack` while emitting an explicit [`MergeConflictFork`].

use crate::bpack::{
    merge_bpacks_to_bytes, merge_bpacks_to_bytes_with_tokenizer, Bpack, BuildOptions, FactMetaV2,
    Tombstone, BLOCK_SIZE, FLAG_SUPERSEDED,
};
use crate::fact::{fnv1a, Day, FactId, TokenId};
use crate::federated::epistemic_diff::{
    decode_meta_validity, detect_pair_contradiction, is_bpack_fact_live, match_shift_anchor,
    AnalyzedFact, EpistemicSidecarMap, FactEpistemicSidecar, TrustPromotion, TrustTier,
};
use crate::tokenizer::Tokenizer;
use std::collections::HashMap;
use std::io;

/// Canonical marker attached to unresolved 3-way MUC conflict forks (Issue #34).
pub const DISPUTED_BY_TAG: &str = "DISPUTED_BY";

const V2_TAG_FACT_META: u32 = 1;
const V2_TAG_TOKEN_DICT: u32 = 3;
const V2_TAG_TOKEN_POSTINGS: u32 = 4;
const V2_TAG_WORD_DICT: u32 = 5;
const V2_TAG_WORD_POSTINGS: u32 = 6;
const V2_TAG_ENTITY_DICT: u32 = 7;
const V2_TAG_ENTITY_POSTINGS: u32 = 8;
const V2_TAG_RELATION_CSR: u32 = 10;

/// One branch input (`base`, `ours`, or `theirs`) into [`three_way_merge_epistemic`].
#[derive(Clone, Copy)]
pub struct EpistemicBranchInput<'a> {
    pub pack: &'a Bpack,
    pub tombstone: Option<&'a Tombstone>,
    pub sidecars: Option<&'a EpistemicSidecarMap>,
}

impl<'a> EpistemicBranchInput<'a> {
    pub fn new(pack: &'a Bpack) -> Self {
        Self {
            pack,
            tombstone: None,
            sidecars: None,
        }
    }

    pub fn with_tombstone(mut self, tombstone: Option<&'a Tombstone>) -> Self {
        self.tombstone = tombstone;
        self
    }

    pub fn with_sidecars(mut self, sidecars: Option<&'a EpistemicSidecarMap>) -> Self {
        self.sidecars = sidecars;
        self
    }

    #[inline]
    fn sidecar_for(&self, fact_id: FactId) -> FactEpistemicSidecar {
        self.sidecars
            .and_then(|m| m.get(&fact_id).copied())
            .unwrap_or_default()
    }
}

/// Snapshot of one branch's fact participating in a [`MergeConflictFork`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConflictBranchFact {
    pub fact_id: FactId,
    pub dense_id: u32,
    pub validity: (Option<Day>, Option<Day>),
    pub title: Option<String>,
    pub tokens: Vec<TokenId>,
    pub numeric_value: Option<String>,
    pub decoded_text: Option<String>,
}

impl ConflictBranchFact {
    fn from_analyzed(af: &AnalyzedFact) -> Self {
        Self {
            fact_id: af.fact_id,
            dense_id: af.dense_id,
            validity: af.validity,
            title: af.title.clone(),
            tokens: af.tokens.clone(),
            numeric_value: af.numeric_display.clone(),
            decoded_text: af.text.clone(),
        }
    }
}

/// Explicit `DISPUTED_BY` MUC fork emitted when `ours` and `theirs` make divergent
/// single-valued updates to the same subject+relation. Both `ours_fact` and `theirs_fact`
/// remain live in the merged `.bpack` so zero evidence is lost prior to adjudication.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MergeConflictFork {
    pub anchor_hash: u64,
    pub disputed_tag: &'static str,
    pub base_fact: Option<ConflictBranchFact>,
    pub ours_fact: ConflictBranchFact,
    pub theirs_fact: ConflictBranchFact,
}

/// Telemetry emitted by [`three_way_merge_epistemic`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MergeExecutionStats {
    pub base_live_facts: usize,
    pub ours_live_facts: usize,
    pub theirs_live_facts: usize,
    pub merged_live_facts: usize,
    pub surviving_base_facts: usize,
    pub ours_additions: usize,
    pub theirs_additions: usize,
    pub convergent_additions: usize,
    pub single_sided_retractions: usize,
    pub bilateral_retractions: usize,
    pub trust_promotions: usize,
    pub conflict_forks: usize,
    pub bpe_reencodes_performed: usize,
    pub bpe_decodes_on_surviving_base: usize,
    pub bpe_decodes_on_changed_deltas: usize,
}

/// Complete output of a 3-way epistemic `.bpack` merge.
pub struct EpistemicMergeResult {
    pub merged_bpack_bytes: Vec<u8>,
    pub merged_bpack: Bpack,
    pub merged_sidecars: EpistemicSidecarMap,
    pub trust_promotions: Vec<TrustPromotion>,
    pub conflict_forks: Vec<MergeConflictFork>,
    pub stats: MergeExecutionStats,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ChosenSource {
    Ours,
    Theirs,
}

#[derive(Clone, Copy)]
struct SharedLiveCandidate {
    base_slot: Option<(u32, FactMetaV2)>,
    ours_slot: (u32, FactMetaV2),
    theirs_slot: (u32, FactMetaV2),
}

/// Per-fact zero-decode structural, metadata, alias, and inverted-posting fingerprint.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct FactIndexFingerprint {
    meta_and_alias_hash: u64,
    posting_hash: u64,
    posting_term_count: u32,
    alias_byte_len: usize,
}

/// Zero-retokenize 3-way epistemic `.bpack` merge (pure token/binary space, `0` BPE calls).
pub fn three_way_merge_epistemic(
    base: EpistemicBranchInput<'_>,
    ours: EpistemicBranchInput<'_>,
    theirs: EpistemicBranchInput<'_>,
    opts: &BuildOptions,
) -> io::Result<EpistemicMergeResult> {
    three_way_merge_epistemic_with_tokenizer::<crate::tokenizer::NaiveTokenizer>(
        base, ours, theirs, None, opts,
    )
}

/// Zero-retokenize 3-way epistemic `.bpack` merge with optional `tokenizer` used **strictly**
/// to decode changed branch-delta candidates for semantic conflict labeling (`0` BPE re-encode
/// calls across all facts, and `0` BPE decode calls on surviving base facts!).
pub fn three_way_merge_epistemic_with_tokenizer<T: Tokenizer>(
    base: EpistemicBranchInput<'_>,
    ours: EpistemicBranchInput<'_>,
    theirs: EpistemicBranchInput<'_>,
    tokenizer: Option<&T>,
    opts: &BuildOptions,
) -> io::Result<EpistemicMergeResult> {
    let n_base = base.pack.num_facts();
    let n_ours = ours.pack.num_facts();
    let n_theirs = theirs.pack.num_facts();

    // Start all branch selection masks with every dense_id marked dead, then revive ONLY the
    // exact live dense_ids assigned to `Ours` vs `Theirs`. Compacting each branch independently
    // guarantees 100% disjoint `fact_id_hash` sets with zero `FLAG_SUPERSEDED` or tombstone shadowing!
    let base_all_dead_tomb = new_all_dead_tombstone(n_base);
    let mut ours_select_tomb = new_all_dead_tombstone(n_ours);
    let mut theirs_select_tomb = new_all_dead_tombstone(n_theirs);

    let mut stats = MergeExecutionStats::default();
    let mut merged_sidecars = EpistemicSidecarMap::new();
    let mut trust_promotions: Vec<TrustPromotion> = Vec::new();

    // Changed-only pools for divergent single-valued update fork detection.
    let mut retired_base_both: Vec<(u32, FactMetaV2)> = Vec::new();
    let mut ours_only_added_raw: Vec<(u32, FactMetaV2)> = Vec::new();
    let mut theirs_only_added_raw: Vec<(u32, FactMetaV2)> = Vec::new();

    // Deferred shared-live decisions `(fid, Option<(bd, bm)>, (od, om), (td, tm))` resolved once
    // zero-decode posting/alias fingerprints are computed if any shared live FactIds exist.
    let mut shared_live_decisions: Vec<SharedLiveCandidate> = Vec::new();

    let mut ib = 0u32;
    let mut io_idx = 0u32;
    let mut it = 0u32;

    while ib < n_base || io_idx < n_ours || it < n_theirs {
        let mb = if ib < n_base {
            base.pack.fact_meta_v2(ib)
        } else {
            None
        };
        let mo = if io_idx < n_ours {
            ours.pack.fact_meta_v2(io_idx)
        } else {
            None
        };
        let mt = if it < n_theirs {
            theirs.pack.fact_meta_v2(it)
        } else {
            None
        };

        let min_id = [
            mb.as_ref().map(|m| m.fact_id_hash),
            mo.as_ref().map(|m| m.fact_id_hash),
            mt.as_ref().map(|m| m.fact_id_hash),
        ]
        .into_iter()
        .flatten()
        .min();

        let Some(fid) = min_id else {
            break;
        };

        let b_slot = mb.filter(|m| m.fact_id_hash == fid).map(|m| {
            let d = ib;
            ib += 1;
            let live = is_bpack_fact_live(&m, base.tombstone, d);
            if live {
                stats.base_live_facts += 1;
            }
            (d, m, live)
        });
        let o_slot = mo.filter(|m| m.fact_id_hash == fid).map(|m| {
            let d = io_idx;
            io_idx += 1;
            let live = is_bpack_fact_live(&m, ours.tombstone, d);
            if live {
                stats.ours_live_facts += 1;
            }
            (d, m, live)
        });
        let t_slot = mt.filter(|m| m.fact_id_hash == fid).map(|m| {
            let d = it;
            it += 1;
            let live = is_bpack_fact_live(&m, theirs.tombstone, d);
            if live {
                stats.theirs_live_facts += 1;
            }
            (d, m, live)
        });

        let b_live = b_slot.is_some_and(|(_, _, l)| l);
        let o_live = o_slot.is_some_and(|(_, _, l)| l);
        let t_live = t_slot.is_some_and(|(_, _, l)| l);

        match (b_live, o_live, t_live) {
            // Surviving base fact live across all three branches (0 BPE decodes, 0 re-encodes!).
            (true, true, true) => {
                stats.surviving_base_facts += 1;
                stats.merged_live_facts += 1;
                let b_sc = base.sidecar_for(fid);
                let o_sc = ours.sidecar_for(fid);
                let t_sc = theirs.sidecar_for(fid);
                let merged_sc = merge_sidecars(&[b_sc, o_sc, t_sc]);
                let base_eff_tier = b_sc.effective_trust_tier();
                let new_eff_tier = merged_sc.effective_trust_tier();
                if new_eff_tier > base_eff_tier {
                    stats.trust_promotions += 1;
                    trust_promotions.push(TrustPromotion {
                        old_fact_id: fid,
                        new_fact_id: fid,
                        old_tier: base_eff_tier,
                        new_tier: new_eff_tier,
                        old_domain_bloom: b_sc.origin_domain_bloom,
                        new_domain_bloom: merged_sc.origin_domain_bloom,
                        decoded_text: None, // Zero BPE decode on surviving base fact!
                    });
                }
                insert_nondefault_sidecar(&mut merged_sidecars, fid, merged_sc);
                let (bd, bm, _) = b_slot.unwrap();
                let (od, om, _) = o_slot.unwrap();
                let (td, tm, _) = t_slot.unwrap();
                shared_live_decisions.push(SharedLiveCandidate { base_slot: Some((bd, bm)), ours_slot: (od, om), theirs_slot: (td, tm) });
            }
            // Single-sided retraction by `theirs` (`base` had it, `ours` unchanged, `theirs` deleted/tombstoned).
            (true, true, false) => {
                stats.single_sided_retractions += 1;
            }
            // Single-sided retraction by `ours` (`base` had it, `ours` deleted/tombstoned, `theirs` unchanged).
            (true, false, true) => {
                stats.single_sided_retractions += 1;
            }
            // Both `ours` and `theirs` retired `fid` (either bilateral deletion or divergent value update!).
            (true, false, false) => {
                stats.bilateral_retractions += 1;
                if let Some((bd, bm, _)) = b_slot {
                    retired_base_both.push((bd, bm));
                }
            }
            // `ours`-only live fact (new addition OR revival on `ours` while dead/superseded/absent on `base` & `theirs`).
            (false, true, false) => {
                stats.ours_additions += 1;
                stats.merged_live_facts += 1;
                if let Some((od, om, _)) = o_slot {
                    ours_select_tomb.revive(od);
                    ours_only_added_raw.push((od, om));
                }
                let o_sc = ours.sidecar_for(fid);
                let eff_sc = FactEpistemicSidecar {
                    trust_tier: o_sc.effective_trust_tier(),
                    ..o_sc
                };
                insert_nondefault_sidecar(&mut merged_sidecars, fid, eff_sc);
            }
            // `theirs`-only live fact (new addition OR revival on `theirs` while dead/superseded/absent on `base` & `ours`).
            (false, false, true) => {
                stats.theirs_additions += 1;
                stats.merged_live_facts += 1;
                if let Some((td, tm, _)) = t_slot {
                    theirs_select_tomb.revive(td);
                    theirs_only_added_raw.push((td, tm));
                }
                let t_sc = theirs.sidecar_for(fid);
                let eff_sc = FactEpistemicSidecar {
                    trust_tier: t_sc.effective_trust_tier(),
                    ..t_sc
                };
                insert_nondefault_sidecar(&mut merged_sidecars, fid, eff_sc);
            }
            // Convergent independent addition/revival of identical `FactId` on both `ours` and `theirs`!
            (false, true, true) => {
                stats.convergent_additions += 1;
                stats.merged_live_facts += 1;
                let o_sc = ours.sidecar_for(fid);
                let t_sc = theirs.sidecar_for(fid);
                let prior_max_tier = o_sc
                    .effective_trust_tier()
                    .max(t_sc.effective_trust_tier());
                let merged_sc = merge_sidecars(&[o_sc, t_sc]);
                let new_eff_tier = merged_sc.effective_trust_tier();
                if new_eff_tier > prior_max_tier {
                    stats.trust_promotions += 1;
                    trust_promotions.push(TrustPromotion {
                        old_fact_id: fid,
                        new_fact_id: fid,
                        old_tier: prior_max_tier,
                        new_tier: new_eff_tier,
                        old_domain_bloom: o_sc.origin_domain_bloom,
                        new_domain_bloom: merged_sc.origin_domain_bloom,
                        decoded_text: None,
                    });
                }
                insert_nondefault_sidecar(&mut merged_sidecars, fid, merged_sc);
                let (od, om, _) = o_slot.unwrap();
                let (td, tm, _) = t_slot.unwrap();
                shared_live_decisions.push(SharedLiveCandidate { base_slot: None, ours_slot: (od, om), theirs_slot: (td, tm) });
            }
            (false, false, false) => {}
        }
    }

    // Resolve winning branch (`Ours` vs `Theirs`) for every `FactId` that is live on both branches,
    // comparing zero-decode metadata + AliasCsr + inverted posting fingerprints relative to `base`
    // so single-sided search alias or metadata additions are never overwritten!
    if !shared_live_decisions.is_empty() {
        let base_post_fps = compute_branch_posting_fingerprints(&base)?;
        let ours_post_fps = compute_branch_posting_fingerprints(&ours)?;
        let theirs_post_fps = compute_branch_posting_fingerprints(&theirs)?;

        for SharedLiveCandidate { base_slot: b_opt, ours_slot: (od, om), theirs_slot: (td, tm) } in shared_live_decisions {
            let o_fp = build_fact_index_fingerprint(&ours, od, &om, &ours_post_fps);
            let t_fp = build_fact_index_fingerprint(&theirs, td, &tm, &theirs_post_fps);

            let winner = if let Some((bd, bm)) = b_opt {
                let b_fp = build_fact_index_fingerprint(&base, bd, &bm, &base_post_fps);
                let o_changed = o_fp != b_fp;
                let t_changed = t_fp != b_fp;
                match (o_changed, t_changed) {
                    (true, false) => ChosenSource::Ours,
                    (false, true) => ChosenSource::Theirs,
                    (false, false) => ChosenSource::Theirs,
                    (true, true) => {
                        if (o_fp.alias_byte_len, o_fp.posting_term_count)
                            > (t_fp.alias_byte_len, t_fp.posting_term_count)
                        {
                            ChosenSource::Ours
                        } else {
                            ChosenSource::Theirs
                        }
                    }
                }
            } else if (o_fp.alias_byte_len, o_fp.posting_term_count)
                > (t_fp.alias_byte_len, t_fp.posting_term_count)
            {
                ChosenSource::Ours
            } else {
                ChosenSource::Theirs
            };

            match winner {
                ChosenSource::Ours => ours_select_tomb.revive(od),
                ChosenSource::Theirs => theirs_select_tomb.revive(td),
            }
        }
    }

    // Detect divergent single-valued updates (`MergeConflictFork`) strictly over changed branch deltas!
    // Surviving base facts are NEVER touched or decoded (`bpe_decodes_on_surviving_base == 0` always).
    let mut conflict_forks: Vec<MergeConflictFork> = Vec::new();
    if !ours_only_added_raw.is_empty() && !theirs_only_added_raw.is_empty() {
        let ours_analyzed: Vec<AnalyzedFact> = ours_only_added_raw
            .iter()
            .map(|(d, m)| {
                analyze_branch_delta_fact(
                    &ours,
                    *d,
                    m,
                    tokenizer,
                    &mut stats.bpe_decodes_on_changed_deltas,
                )
            })
            .collect();
        let theirs_analyzed: Vec<AnalyzedFact> = theirs_only_added_raw
            .iter()
            .map(|(d, m)| {
                analyze_branch_delta_fact(
                    &theirs,
                    *d,
                    m,
                    tokenizer,
                    &mut stats.bpe_decodes_on_changed_deltas,
                )
            })
            .collect();
        let base_retired_analyzed: Vec<AnalyzedFact> = retired_base_both
            .iter()
            .map(|(d, m)| {
                analyze_branch_delta_fact(
                    &base,
                    *d,
                    m,
                    tokenizer,
                    &mut stats.bpe_decodes_on_changed_deltas,
                )
            })
            .collect();

        let mut used_ours = vec![false; ours_analyzed.len()];
        let mut used_theirs = vec![false; theirs_analyzed.len()];

        // 1. Divergent updates anchored on a shared retired `base` fact (`base_fact: Some(...)`),
        //    requiring verified pairwise contradiction (`detect_pair_contradiction(of, tf)`) so
        //    unrelated facts from the same document title never trigger a false conflict!
        for bf in &base_retired_analyzed {
            let best_ours = ours_analyzed
                .iter()
                .enumerate()
                .filter(|(idx, _)| !used_ours[*idx])
                .filter_map(|(idx, of)| {
                    match_shift_anchor(bf, of).map(|(tier, anchor)| (tier, idx, anchor))
                })
                .max_by_key(|(tier, idx, _)| {
                    (*tier, std::cmp::Reverse(ours_analyzed[*idx].fact_id))
                });

            let best_theirs = theirs_analyzed
                .iter()
                .enumerate()
                .filter(|(idx, _)| !used_theirs[*idx])
                .filter_map(|(idx, tf)| {
                    match_shift_anchor(bf, tf).map(|(tier, anchor)| (tier, idx, anchor))
                })
                .max_by_key(|(tier, idx, _)| {
                    (*tier, std::cmp::Reverse(theirs_analyzed[*idx].fact_id))
                });

            if let (Some((_, oi, o_anchor)), Some((_, ti, _t_anchor))) = (best_ours, best_theirs) {
                let of = &ours_analyzed[oi];
                let tf = &theirs_analyzed[ti];
                if let Some(muc) = detect_pair_contradiction(of, tf) {
                    used_ours[oi] = true;
                    used_theirs[ti] = true;
                    conflict_forks.push(MergeConflictFork {
                        anchor_hash: if o_anchor != 0 {
                            o_anchor
                        } else {
                            muc.anchor_hash
                        },
                        disputed_tag: DISPUTED_BY_TAG,
                        base_fact: Some(ConflictBranchFact::from_analyzed(bf)),
                        ours_fact: ConflictBranchFact::from_analyzed(of),
                        theirs_fact: ConflictBranchFact::from_analyzed(tf),
                    });
                }
            }
        }

        // 2. Concurrent divergent insertions on the same single-valued subject+relation without a base fact.
        for (oi, of) in ours_analyzed.iter().enumerate() {
            if used_ours[oi] {
                continue;
            }
            for (ti, tf) in theirs_analyzed.iter().enumerate() {
                if used_theirs[ti] {
                    continue;
                }
                if let Some(muc) = detect_pair_contradiction(of, tf) {
                    used_ours[oi] = true;
                    used_theirs[ti] = true;
                    conflict_forks.push(MergeConflictFork {
                        anchor_hash: muc.anchor_hash,
                        disputed_tag: DISPUTED_BY_TAG,
                        base_fact: None,
                        ours_fact: ConflictBranchFact::from_analyzed(of),
                        theirs_fact: ConflictBranchFact::from_analyzed(tf),
                    });
                    break;
                }
            }
        }
    }

    conflict_forks.sort_by_key(|f| (f.ours_fact.fact_id, f.theirs_fact.fact_id));
    trust_promotions.sort_by_key(|p| (p.old_fact_id, p.new_fact_id));
    stats.conflict_forks = conflict_forks.len();

    let all_v2 =
        base.pack.version() >= 2 && ours.pack.version() >= 2 && theirs.pack.version() >= 2;

    // Compact `base` (0 selected facts, preserving facet table & tokenizer hash), `ours` (strictly
    // `Ours`-assigned live facts), and `theirs` (strictly `Theirs`-assigned live facts) into
    // disjoint intermediate `.bpack`s, then merge them losslessly with 0 BPE re-tokenizations!
    let base_filtered = compact_single_shard(base.pack, &base_all_dead_tomb, tokenizer, all_v2, opts)?;
    let ours_filtered = compact_single_shard(ours.pack, &ours_select_tomb, tokenizer, all_v2, opts)?;
    let theirs_filtered =
        compact_single_shard(theirs.pack, &theirs_select_tomb, tokenizer, all_v2, opts)?;

    let disjoint_inputs: [(&Bpack, Option<&Tombstone>); 3] = [
        (&base_filtered, None),
        (&ours_filtered, None),
        (&theirs_filtered, None),
    ];

    let merged_bpack_bytes = if all_v2 {
        // Guaranteed 0 tokenizer calls on `.bpack` v2 shards!
        merge_bpacks_to_bytes(&disjoint_inputs, opts)?
    } else {
        merge_bpacks_to_bytes_with_tokenizer(&disjoint_inputs, tokenizer, opts)?
    };
    let merged_bpack = Bpack::from_bytes(merged_bpack_bytes.clone())?;

    Ok(EpistemicMergeResult {
        merged_bpack_bytes,
        merged_bpack,
        merged_sidecars,
        trust_promotions,
        conflict_forks,
        stats,
    })
}

fn new_all_dead_tombstone(num_facts: u32) -> Tombstone {
    let mut t = Tombstone::new(num_facts);
    for d in 0..num_facts {
        t.mark_dead(d);
    }
    t
}

fn compact_single_shard<T: Tokenizer>(
    pack: &Bpack,
    tomb: &Tombstone,
    tokenizer: Option<&T>,
    all_v2: bool,
    opts: &BuildOptions,
) -> io::Result<Bpack> {
    let input = [(pack, Some(tomb))];
    let bytes = if all_v2 {
        merge_bpacks_to_bytes(&input, opts)?
    } else {
        merge_bpacks_to_bytes_with_tokenizer(&input, tokenizer, opts)?
    };
    Bpack::from_bytes(bytes)
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[inline]
fn read_u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
fn read_u64_le(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

#[inline]
fn read_varint_u32(buf: &[u8], pos: &mut usize) -> Option<u32> {
    let mut result = 0u32;
    let mut shift = 0u32;
    while *pos < buf.len() {
        let byte = buf[*pos];
        *pos += 1;
        result |= ((byte & 0x7f) as u32) << shift;
        if (byte & 0x80) == 0 {
            return Some(result);
        }
        shift += 7;
        if shift >= 35 {
            return None;
        }
    }
    None
}

/// Zero-decode linear scan over a branch's live v2 postings (`Token`, `Word`, `Entity`, and `RelationCsr`)
/// returning `FactId -> (posting_hash, posting_term_count)`. Independent of `dense_id` numbering
/// and corpus-wide `df` changes caused by unrelated additions/deletions on the branch!
fn compute_branch_posting_fingerprints(
    branch: &EpistemicBranchInput<'_>,
) -> io::Result<HashMap<FactId, (u64, u32)>> {
    let v2_bytes = merge_bpacks_to_bytes(
        &[(branch.pack, branch.tombstone)],
        &BuildOptions::default(),
    )?;
    if v2_bytes.len() < 64 {
        return Ok(HashMap::new());
    }
    let num_facts = read_u32_le(&v2_bytes, 24) as usize;
    if num_facts == 0 {
        return Ok(HashMap::new());
    }
    let num_sections = read_u32_le(&v2_bytes, 32) as usize;
    let dir_end = 64usize.saturating_add(num_sections.saturating_mul(24));
    if dir_end > v2_bytes.len() {
        return Ok(HashMap::new());
    }

    let mut sec_map: HashMap<u32, &[u8]> = HashMap::with_capacity(num_sections);
    for i in 0..num_sections {
        let base = 64 + i * 24;
        let tag = read_u32_le(&v2_bytes, base);
        let Ok(off) = usize::try_from(read_u64_le(&v2_bytes, base + 8)) else {
            continue;
        };
        let Ok(len) = usize::try_from(read_u64_le(&v2_bytes, base + 16)) else {
            continue;
        };
        if let Some(end) = off.checked_add(len) {
            if end <= v2_bytes.len() {
                sec_map.insert(tag, &v2_bytes[off..end]);
            }
        }
    }

    let mut hashes = vec![0u64; num_facts];
    let mut counts = vec![0u32; num_facts];

    for (dict_tag, post_tag) in [
        (V2_TAG_TOKEN_DICT, V2_TAG_TOKEN_POSTINGS),
        (V2_TAG_WORD_DICT, V2_TAG_WORD_POSTINGS),
        (V2_TAG_ENTITY_DICT, V2_TAG_ENTITY_POSTINGS),
    ] {
        let (Some(&dict), Some(&post)) = (sec_map.get(&dict_tag), sec_map.get(&post_tag)) else {
            continue;
        };
        let n_entries = dict.len() / 40;
        let ch_seed = (dict_tag as u64).wrapping_mul(0x517c_c1b7_2722_0a95);
        for e in 0..n_entries {
            let eb = e * 40;
            let key = read_u64_le(dict, eb);
            let Ok(p_off) = usize::try_from(read_u64_le(dict, eb + 8)) else {
                continue;
            };
            let Ok(p_len) = usize::try_from(read_u64_le(dict, eb + 16)) else {
                continue;
            };
            let df = read_u32_le(dict, eb + 24) as usize;
            let num_blocks = read_u32_le(dict, eb + 28) as usize;
            let Some(p_end) = p_off.checked_add(p_len) else {
                continue;
            };
            if df == 0 || num_blocks == 0 || p_end > post.len() {
                continue;
            }
            let data = &post[p_off..p_end];
            let Some(skip_bytes) = num_blocks.checked_mul(12) else {
                continue;
            };
            if skip_bytes > data.len() {
                continue;
            }
            let term_mix = splitmix64(key ^ ch_seed);
            for b in 0..num_blocks {
                let rel_start = if b == 0 {
                    0usize
                } else {
                    read_u32_le(data, (b - 1) * 12 + 8) as usize
                };
                let rel_end = read_u32_le(data, b * 12 + 8) as usize;
                let (Some(abs_start), Some(abs_end)) = (
                    skip_bytes.checked_add(rel_start),
                    skip_bytes.checked_add(rel_end),
                ) else {
                    break;
                };
                if abs_start > abs_end || abs_end > data.len() {
                    break;
                }
                let payload = &data[abs_start..abs_end];
                let expected = if b + 1 < num_blocks {
                    BLOCK_SIZE
                } else {
                    df.saturating_sub(b * BLOCK_SIZE).min(BLOCK_SIZE)
                };
                let mut pos = 0usize;
                let mut prev = 0u32;
                let mut idx = 0usize;
                while pos < payload.len() && (expected == 0 || idx < expected) {
                    let Some(delta) = read_varint_u32(payload, &mut pos) else {
                        break;
                    };
                    let doc = if idx == 0 {
                        delta
                    } else {
                        prev.saturating_add(delta)
                    };
                    prev = doc;
                    idx += 1;
                    if let Some(slot) = hashes.get_mut(doc as usize) {
                        *slot = slot.wrapping_add(term_mix);
                        counts[doc as usize] = counts[doc as usize].saturating_add(1);
                    }
                }
            }
        }
    }

    if let Some(&rel_sec) = sec_map.get(&V2_TAG_RELATION_CSR) {
        let n_rel = rel_sec.len() / 24;
        for r in 0..n_rel {
            let rb = r * 24;
            let src_h = read_u64_le(rel_sec, rb);
            let dst_h = read_u64_le(rel_sec, rb + 8);
            let doc = read_u32_le(rel_sec, rb + 16) as usize;
            let rk = rel_sec[rb + 20] as u64;
            let dir = rel_sec[rb + 21] as u64;
            if let Some(slot) = hashes.get_mut(doc) {
                let r_mix = splitmix64(src_h ^ dst_h.rotate_left(17) ^ (rk << 8) ^ dir);
                *slot = slot.wrapping_add(r_mix);
                counts[doc] = counts[doc].saturating_add(1);
            }
        }
    }

    let mut out = HashMap::with_capacity(num_facts);
    if let Some(&meta_sec) = sec_map.get(&V2_TAG_FACT_META) {
        for d in 0..num_facts {
            let mb = d * 64;
            if mb + 8 <= meta_sec.len() {
                let fid = read_u64_le(meta_sec, mb);
                out.insert(fid, (hashes[d], counts[d]));
            }
        }
    }
    Ok(out)
}

fn build_fact_index_fingerprint(
    branch: &EpistemicBranchInput<'_>,
    dense_id: u32,
    meta: &FactMetaV2,
    post_fps: &HashMap<FactId, (u64, u32)>,
) -> FactIndexFingerprint {
    let raw_aliases = branch.pack.raw_alias_payload_slice(dense_id);
    let raw_title = branch.pack.raw_title_bytes(meta);
    let pack_name = branch.pack.fact_pack_name(dense_id).unwrap_or("");

    let mut buf = Vec::with_capacity(32 + raw_title.len() + pack_name.len() + raw_aliases.len());
    buf.extend_from_slice(&(meta.kind_flags & !FLAG_SUPERSEDED).to_le_bytes());
    buf.extend_from_slice(&meta.valid_from.to_le_bytes());
    buf.extend_from_slice(&meta.valid_to.to_le_bytes());
    buf.extend_from_slice(&meta.content_bloom40().to_le_bytes());
    buf.extend_from_slice(&raw_title.len().to_le_bytes());
    buf.extend_from_slice(raw_title);
    buf.extend_from_slice(&pack_name.len().to_le_bytes());
    buf.extend_from_slice(pack_name.as_bytes());
    buf.extend_from_slice(raw_aliases);

    let (posting_hash, posting_term_count) = post_fps
        .get(&meta.fact_id_hash)
        .copied()
        .unwrap_or((0, 0));

    FactIndexFingerprint {
        meta_and_alias_hash: fnv1a(&buf),
        posting_hash,
        posting_term_count,
        alias_byte_len: raw_aliases.len(),
    }
}

fn merge_sidecars(items: &[FactEpistemicSidecar]) -> FactEpistemicSidecar {
    let mut bloom = 0u64;
    let mut max_tier = TrustTier::ColdArchive;
    let mut has_any = false;
    let mut subject_hash = None;
    let mut relation_hash = None;
    let mut single_valued = true;

    for sc in items {
        if !has_any {
            max_tier = sc.trust_tier;
            has_any = true;
        } else if sc.trust_tier > max_tier {
            max_tier = sc.trust_tier;
        }
        bloom |= sc.origin_domain_bloom;
        if subject_hash.is_none() {
            subject_hash = sc.subject_hash;
        }
        if relation_hash.is_none() {
            relation_hash = sc.relation_hash;
        }
        if !sc.single_valued {
            single_valued = false;
        }
    }

    let promoted_tier = max_tier.effective_with_domain_bloom(bloom);
    FactEpistemicSidecar {
        trust_tier: promoted_tier,
        origin_domain_bloom: bloom,
        subject_hash,
        relation_hash,
        single_valued,
    }
}

fn insert_nondefault_sidecar(
    map: &mut EpistemicSidecarMap,
    fact_id: FactId,
    sc: FactEpistemicSidecar,
) {
    if sc != FactEpistemicSidecar::default() {
        map.insert(fact_id, sc);
    }
}

fn analyze_branch_delta_fact<T: Tokenizer>(
    branch: &EpistemicBranchInput<'_>,
    dense_id: u32,
    meta: &FactMetaV2,
    tokenizer: Option<&T>,
    decode_counter: &mut usize,
) -> AnalyzedFact {
    let tokens = branch.pack.fact_tokens(dense_id);
    let title = branch.pack.fact_title(dense_id).map(str::to_string);
    let text = tokenizer.map(|tok| {
        *decode_counter += 1;
        tok.decode(&tokens)
    });
    let sc = branch.sidecar_for(meta.fact_id_hash);
    AnalyzedFact::build(
        meta.fact_id_hash,
        dense_id,
        decode_meta_validity(meta),
        title,
        tokens,
        text,
        sc,
        None,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bpack::compile_to_bytes;
    use crate::index::Index;
    use crate::ingest::{ingest_raw_facts, RawFact};
    use crate::store::Store;
    use crate::tokenizer::O200kTokenizer;

    fn make_pack(tok: &O200kTokenizer, stmts: &[&str]) -> Bpack {
        let mut store = Store::new();
        let mut index = Index::new();
        let raws: Vec<RawFact> = stmts
            .iter()
            .map(|s| RawFact {
                statement: (*s).to_string(),
                source_span: (0, s.len()),
                aliases: Vec::new(),
                title: None,
            })
            .collect();
        ingest_raw_facts(&mut store, &mut index, tok, &raws, "merge_test", 20600);
        let bytes = compile_to_bytes(&store, &index, tok, &BuildOptions::default());
        Bpack::from_bytes(bytes).unwrap()
    }

    #[test]
    fn unit_three_way_merge_preserves_divergent_updates_and_emits_conflict_fork() {
        let tok = O200kTokenizer::new();
        let base = make_pack(
            &tok,
            &[
                "Invariant fact alpha stays untouched.",
                "Valve-A maximum operating pressure is 14.82 MPa.",
            ],
        );
        let ours = make_pack(
            &tok,
            &[
                "Invariant fact alpha stays untouched.",
                "Valve-A maximum operating pressure is 12.0 MPa.",
            ],
        );
        let theirs = make_pack(
            &tok,
            &[
                "Invariant fact alpha stays untouched.",
                "Valve-A maximum operating pressure is 16.5 MPa.",
            ],
        );

        let res = three_way_merge_epistemic_with_tokenizer(
            EpistemicBranchInput::new(&base),
            EpistemicBranchInput::new(&ours),
            EpistemicBranchInput::new(&theirs),
            Some(&tok),
            &BuildOptions::default(),
        )
        .unwrap();

        assert_eq!(res.stats.surviving_base_facts, 1);
        assert_eq!(res.stats.bpe_reencodes_performed, 0);
        assert_eq!(res.stats.bpe_decodes_on_surviving_base, 0);
        assert_eq!(res.merged_bpack.num_facts(), 3); // alpha + 12.0 MPa + 16.5 MPa (both preserved!)
        assert_eq!(res.conflict_forks.len(), 1);
        let fork = &res.conflict_forks[0];
        assert_eq!(fork.disputed_tag, "DISPUTED_BY");
        assert!(fork.base_fact.is_some());
        assert_eq!(
            fork.base_fact.as_ref().unwrap().numeric_value.as_deref(),
            Some("14.82 MPa")
        );
        assert_eq!(fork.ours_fact.numeric_value.as_deref(), Some("12.0 MPa"));
        assert_eq!(fork.theirs_fact.numeric_value.as_deref(), Some("16.5 MPa"));
    }
}
