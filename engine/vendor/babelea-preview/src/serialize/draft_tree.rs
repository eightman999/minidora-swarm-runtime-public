//! Phase 7B (Sub-Issue #29): Sub-10µs Model-Free Draft Continuation Tree Builder.
//!
//! Implements a zero-model, lossless speculative decoding draft tree generator
//! inspired by REST (`arXiv:2311.08252`) and SAM-Decoding (`arXiv:2411.10666`),
//! operating directly over pre-tokenized BPE [`TokenId`] sequences from active
//! evidence facts and `.bpack` `u24` `TokenArena` blocks (`Bpack::fact_tokens_into`).
//!
//! Given the trailing suffix (`2..=8` BPE tokens) of the active generation prefix,
//! [`build_continuation_draft_tree`] locates the longest matching suffix in `< 10µs`
//! with zero heap allocations and constructs a flat parent-indexed
//! [`ContinuationDraftTree`] (`max_depth <= 16`, `max_branch <= 4`) ready for
//! single-pass parallel tree-attention verification.

use crate::bpack::Bpack;
use crate::fact::{FactId, TokenId};
use crate::store::Store;

/// Minimum suffix match window in BPE tokens.
pub const MIN_SUFFIX_TOKENS: usize = 2;
/// Maximum suffix match window in BPE tokens.
pub const MAX_SUFFIX_TOKENS: usize = 8;
/// Hard ceiling on continuation tree depth.
pub const MAX_DRAFT_DEPTH: usize = 16;
/// Hard ceiling on outgoing branches per tree node.
pub const MAX_DRAFT_BRANCH: usize = 4;
/// Fixed stack capacity of [`ContinuationDraftTree`] (supports 128-bit causal attention masks).
pub const MAX_TREE_NODES: usize = 128;

const ARENA_SENTINEL: TokenId = u32::MAX;
const NO_POS: u32 = u32::MAX;
const HASH_BITS: u32 = 12;
const HASH_BUCKETS: usize = 1 << HASH_BITS; // 4,096 buckets (16 KiB L1-resident table)
const HASH_MASK: usize = HASH_BUCKETS - 1;
const MAX_CHAIN_PROBES: usize = 4_096;

const MAX_BRANCH_GROUPS: usize = 64;
const MAX_SUBPATHS_PER_GROUP: usize = 8;
const EXTRA_SUBPATH_CAP: usize = 128;

/// Configuration for [`build_continuation_draft_tree`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftTreeConfig {
    /// Minimum suffix length required to trigger a draft continuation (`2..=8`).
    pub min_suffix_len: usize,
    /// Maximum suffix length matched against indexed evidence (`min_suffix_len..=8`).
    pub max_suffix_len: usize,
    /// Maximum continuation depth emitted into the tree (`1..=16`).
    pub max_depth: usize,
    /// Maximum branching factor at the root and every internal node (`1..=4`).
    pub max_branch: usize,
    /// Maximum total candidate nodes emitted in a single draft tree (`1..=128`).
    pub max_nodes: usize,
}

impl Default for DraftTreeConfig {
    fn default() -> Self {
        Self {
            min_suffix_len: MIN_SUFFIX_TOKENS,
            max_suffix_len: MAX_SUFFIX_TOKENS,
            max_depth: MAX_DRAFT_DEPTH,
            max_branch: MAX_DRAFT_BRANCH,
            max_nodes: 64,
        }
    }
}

impl DraftTreeConfig {
    pub fn with_suffix_window(mut self, min_len: usize, max_len: usize) -> Self {
        let lo = min_len.clamp(MIN_SUFFIX_TOKENS, MAX_SUFFIX_TOKENS);
        let hi = max_len.clamp(lo, MAX_SUFFIX_TOKENS);
        self.min_suffix_len = lo;
        self.max_suffix_len = hi;
        self
    }

    pub fn with_max_depth(mut self, max_depth: usize) -> Self {
        self.max_depth = max_depth.clamp(1, MAX_DRAFT_DEPTH);
        self
    }

    pub fn with_max_branch(mut self, max_branch: usize) -> Self {
        self.max_branch = max_branch.clamp(1, MAX_DRAFT_BRANCH);
        self
    }

    pub fn with_max_nodes(mut self, max_nodes: usize) -> Self {
        self.max_nodes = max_nodes.clamp(1, MAX_TREE_NODES);
        self
    }

    #[inline]
    fn sanitized(self) -> Self {
        let min_s = self.min_suffix_len.clamp(MIN_SUFFIX_TOKENS, MAX_SUFFIX_TOKENS);
        let max_s = self.max_suffix_len.clamp(min_s, MAX_SUFFIX_TOKENS);
        Self {
            min_suffix_len: min_s,
            max_suffix_len: max_s,
            max_depth: self.max_depth.clamp(1, MAX_DRAFT_DEPTH),
            max_branch: self.max_branch.clamp(1, MAX_DRAFT_BRANCH),
            max_nodes: self.max_nodes.clamp(1, MAX_TREE_NODES),
        }
    }
}

/// One candidate BPE token node inside a flat [`ContinuationDraftTree`].
///
/// Nodes are topologically ordered (`parent < index as i16`), enabling single-pass
/// parallel tree-attention mask construction without pointer chasing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DraftNode {
    /// Candidate BPE token ID at this tree position.
    pub token: TokenId,
    /// Parent node index in [`ContinuationDraftTree::nodes`], or `-1` for depth-1 root children.
    pub parent: i16,
    /// 1-based continuation depth (`1..=max_depth`).
    pub depth: u8,
    /// Number of matching evidence occurrences supporting this prefix path.
    pub support_count: u16,
    /// 0-based ordinal of the primary supporting evidence fact in [`DraftTreeArena`].
    pub source_fact_ord: u16,
}

/// Zero-heap-churn flat draft continuation tree ready for parallel tree-attention verification.
#[derive(Clone, Debug)]
pub struct ContinuationDraftTree {
    nodes: [DraftNode; MAX_TREE_NODES],
    len: u16,
    matched_suffix_len: u8,
    max_depth_reached: u8,
}

impl Default for ContinuationDraftTree {
    fn default() -> Self {
        Self::empty()
    }
}

impl ContinuationDraftTree {
    /// Construct an empty stack-resident draft tree with zero heap allocations.
    #[inline]
    pub const fn empty() -> Self {
        Self {
            nodes: [DraftNode {
                token: 0,
                parent: -1,
                depth: 0,
                support_count: 0,
                source_fact_ord: 0,
            }; MAX_TREE_NODES],
            len: 0,
            matched_suffix_len: 0,
            max_depth_reached: 0,
        }
    }

    /// Reset the tree in O(1) time without zeroing unused capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
        self.matched_suffix_len = 0;
        self.max_depth_reached = 0;
    }

    /// Active slice of topologically ordered draft nodes.
    #[inline]
    pub fn nodes(&self) -> &[DraftNode] {
        &self.nodes[..self.len as usize]
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len as usize
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Length (`2..=8`, or `0` when empty) of the longest prefix suffix matched in the arena.
    #[inline]
    pub fn matched_suffix_len(&self) -> usize {
        self.matched_suffix_len as usize
    }

    /// Maximum continuation depth present among emitted nodes.
    #[inline]
    pub fn max_depth_reached(&self) -> usize {
        self.max_depth_reached as usize
    }

    /// Iterate `(node_index, &DraftNode)` for direct children of `parent_idx` (`-1` for root).
    pub fn children_of(&self, parent_idx: i16) -> impl Iterator<Item = (usize, &DraftNode)> {
        self.nodes()
            .iter()
            .enumerate()
            .filter(move |(_, n)| n.parent == parent_idx)
    }

    /// Build a 128-bit causal ancestor bitmask for `node_idx` in parallel tree attention:
    /// bit `j` is `1` iff node `j` lies on the root-to-`node_idx` path (inclusive).
    #[inline]
    pub fn attention_ancestor_mask(&self, node_idx: usize) -> u128 {
        if node_idx >= self.len() {
            return 0;
        }
        let mut mask = 0u128;
        let mut cur = node_idx as i16;
        while cur >= 0 {
            let idx = cur as usize;
            mask |= 1u128 << idx;
            cur = self.nodes[idx].parent;
        }
        mask
    }

    /// Lossless greedy tree-verification oracle: walks the draft tree matching
    /// `oracle_continuation` step-by-step from `parent = -1` and returns the number
    /// of consecutively accepted draft tokens (`0..=max_depth`).
    pub fn verify_greedy_continuation(&self, oracle_continuation: &[TokenId]) -> usize {
        let active = self.nodes();
        if active.is_empty() || oracle_continuation.is_empty() {
            return 0;
        }
        let mut cur_parent: i16 = -1;
        let mut accepted = 0usize;
        for &target_tok in oracle_continuation {
            let mut next_parent: Option<i16> = None;
            for (idx, node) in active.iter().enumerate() {
                if node.parent == cur_parent && node.token == target_tok {
                    next_parent = Some(idx as i16);
                    break;
                }
            }
            match next_parent {
                Some(p) => {
                    cur_parent = p;
                    accepted += 1;
                }
                None => break,
            }
        }
        accepted
    }
}

#[inline]
fn hash_bigram(t0: TokenId, t1: TokenId) -> usize {
    let combined = ((t0 as u64) << 32) | (t1 as u64);
    let mixed = combined.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    ((mixed >> (64 - HASH_BITS)) as usize) & HASH_MASK
}

#[inline]
fn hash_trigram(t0: TokenId, t1: TokenId, t2: TokenId) -> usize {
    let mut h = ((t0 as u64) << 32) | (t1 as u64);
    h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ ((t2 as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    ((h >> (64 - HASH_BITS)) as usize) & HASH_MASK
}

#[inline]
fn hash_quadgram(t0: TokenId, t1: TokenId, t2: TokenId, t3: TokenId) -> usize {
    let lo = ((t0 as u64) << 32) | (t1 as u64);
    let hi = ((t2 as u64) << 32) | (t3 as u64);
    let mixed = lo
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ hi.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let fin = mixed.wrapping_mul(0x94D0_49BB_1331_11EB);
    ((fin >> (64 - HASH_BITS)) as usize) & HASH_MASK
}

/// Pre-indexed contiguous BPE token arena for `< 10µs` longest-suffix continuation lookup.
///
/// Maintains forward-ordered (FIFO) 2-gram, 3-gram, and 4-gram hash chains so higher-order
/// context matches (`>= 3` tokens) are located in O(1) without ever being starved by high-frequency
/// 2-gram collisions, and earlier higher-priority facts retain natural head priority.
#[derive(Clone, Debug)]
pub struct DraftTreeArena {
    tokens: Vec<TokenId>,
    fact_ord_by_pos: Vec<u16>,

    next_pos2: Vec<u32>,
    head2: Vec<u32>,
    tail2: Vec<u32>,
    dirty_buckets2: Vec<u16>,

    next_pos3: Vec<u32>,
    head3: Vec<u32>,
    tail3: Vec<u32>,
    dirty_buckets3: Vec<u16>,

    next_pos4: Vec<u32>,
    head4: Vec<u32>,
    tail4: Vec<u32>,
    dirty_buckets4: Vec<u16>,

    fact_count: u16,
    scratch: Vec<TokenId>,
}

impl Default for DraftTreeArena {
    fn default() -> Self {
        Self::new()
    }
}

impl DraftTreeArena {
    pub fn new() -> Self {
        Self::with_capacity(32, 1024)
    }

    pub fn with_capacity(expected_facts: usize, expected_tokens: usize) -> Self {
        let cap = expected_tokens.saturating_add(expected_facts).max(64);
        Self {
            tokens: Vec::with_capacity(cap),
            fact_ord_by_pos: Vec::with_capacity(cap),
            next_pos2: Vec::with_capacity(cap),
            head2: vec![NO_POS; HASH_BUCKETS],
            tail2: vec![NO_POS; HASH_BUCKETS],
            dirty_buckets2: Vec::with_capacity(256),
            next_pos3: Vec::with_capacity(cap),
            head3: vec![NO_POS; HASH_BUCKETS],
            tail3: vec![NO_POS; HASH_BUCKETS],
            dirty_buckets3: Vec::with_capacity(256),
            next_pos4: Vec::with_capacity(cap),
            head4: vec![NO_POS; HASH_BUCKETS],
            tail4: vec![NO_POS; HASH_BUCKETS],
            dirty_buckets4: Vec::with_capacity(256),
            fact_count: 0,
            scratch: Vec::with_capacity(128),
        }
    }

    /// O(used_buckets) zero-deallocation reset for per-turn reuse.
    pub fn clear(&mut self) {
        for &b in &self.dirty_buckets2 {
            self.head2[b as usize] = NO_POS;
            self.tail2[b as usize] = NO_POS;
        }
        self.dirty_buckets2.clear();

        for &b in &self.dirty_buckets3 {
            self.head3[b as usize] = NO_POS;
            self.tail3[b as usize] = NO_POS;
        }
        self.dirty_buckets3.clear();

        for &b in &self.dirty_buckets4 {
            self.head4[b as usize] = NO_POS;
            self.tail4[b as usize] = NO_POS;
        }
        self.dirty_buckets4.clear();

        self.tokens.clear();
        self.fact_ord_by_pos.clear();
        self.next_pos2.clear();
        self.next_pos3.clear();
        self.next_pos4.clear();
        self.fact_count = 0;
    }

    #[inline]
    pub fn num_facts(&self) -> usize {
        self.fact_count as usize
    }

    #[inline]
    pub fn num_tokens(&self) -> usize {
        self.tokens
            .iter()
            .filter(|&&t| t != ARENA_SENTINEL)
            .count()
    }

    /// Append a pre-encoded BPE token block into the arena and index all internal 2/3/4-token contexts.
    pub fn push_fact_tokens(&mut self, block: &[TokenId]) -> Option<u16> {
        if block.is_empty() || self.fact_count == u16::MAX {
            return None;
        }
        if self.tokens.len().saturating_add(block.len() + 2) >= (u32::MAX as usize) {
            return None;
        }
        let ord = self.fact_count;
        self.fact_count += 1;

        if !self.tokens.is_empty() {
            self.tokens.push(ARENA_SENTINEL);
            self.fact_ord_by_pos.push(ord);
            self.next_pos2.push(NO_POS);
            self.next_pos3.push(NO_POS);
            self.next_pos4.push(NO_POS);
        }

        let start = self.tokens.len();
        for &tok in block {
            let safe_tok = if tok == ARENA_SENTINEL {
                ARENA_SENTINEL - 1
            } else {
                tok
            };
            self.tokens.push(safe_tok);
            self.fact_ord_by_pos.push(ord);
            self.next_pos2.push(NO_POS);
            self.next_pos3.push(NO_POS);
            self.next_pos4.push(NO_POS);
        }
        let end = self.tokens.len();
        let block_len = end.saturating_sub(start);

        // Append in FIFO forward order so higher-priority (earlier) facts sit at the head of each chain.
        if block_len >= 3 {
            for i in (start + 1)..(end - 1) {
                let pos_u32 = i as u32;
                let b2 = hash_bigram(self.tokens[i - 1], self.tokens[i]);
                if self.head2[b2] == NO_POS {
                    self.dirty_buckets2.push(b2 as u16);
                    self.head2[b2] = pos_u32;
                    self.tail2[b2] = pos_u32;
                } else {
                    let prev_tail = self.tail2[b2] as usize;
                    self.next_pos2[prev_tail] = pos_u32;
                    self.tail2[b2] = pos_u32;
                }

                if i >= start + 2 {
                    let b3 = hash_trigram(self.tokens[i - 2], self.tokens[i - 1], self.tokens[i]);
                    if self.head3[b3] == NO_POS {
                        self.dirty_buckets3.push(b3 as u16);
                        self.head3[b3] = pos_u32;
                        self.tail3[b3] = pos_u32;
                    } else {
                        let prev_tail = self.tail3[b3] as usize;
                        self.next_pos3[prev_tail] = pos_u32;
                        self.tail3[b3] = pos_u32;
                    }
                }

                if i >= start + 3 {
                    let b4 = hash_quadgram(
                        self.tokens[i - 3],
                        self.tokens[i - 2],
                        self.tokens[i - 1],
                        self.tokens[i],
                    );
                    if self.head4[b4] == NO_POS {
                        self.dirty_buckets4.push(b4 as u16);
                        self.head4[b4] = pos_u32;
                        self.tail4[b4] = pos_u32;
                    } else {
                        let prev_tail = self.tail4[b4] as usize;
                        self.next_pos4[prev_tail] = pos_u32;
                        self.tail4[b4] = pos_u32;
                    }
                }
            }
        }
        Some(ord)
    }

    /// Build an arena from arbitrary pre-tokenized slices.
    pub fn from_token_slices<S: AsRef<[TokenId]>>(slices: &[S]) -> Self {
        let total: usize = slices.iter().map(|s| s.as_ref().len()).sum();
        let mut arena = Self::with_capacity(slices.len(), total);
        for s in slices {
            arena.push_fact_tokens(s.as_ref());
        }
        arena
    }

    /// Index active evidence facts from an in-memory [`Store`].
    pub fn extend_from_store(&mut self, store: &Store, fact_ids: &[FactId]) {
        for &id in fact_ids {
            if let Some(fact) = store.get(id) {
                self.push_fact_tokens(&fact.block.tokens);
            }
        }
    }

    /// Build an arena directly from active [`Store`] facts.
    pub fn from_store_facts(store: &Store, fact_ids: &[FactId]) -> Self {
        let mut arena = Self::with_capacity(fact_ids.len(), fact_ids.len() * 32);
        arena.extend_from_store(store, fact_ids);
        arena
    }

    /// Zero-allocation read & indexing directly from `.bpack` `TokenArena` (`u24` or `u32`)
    /// via [`Bpack::fact_tokens_into`].
    pub fn extend_from_bpack(&mut self, bpack: &Bpack, dense_ids: &[u32]) {
        let mut buf = std::mem::take(&mut self.scratch);
        for &dense_id in dense_ids {
            bpack.fact_tokens_into(dense_id, &mut buf);
            if !buf.is_empty() {
                self.push_fact_tokens(&buf);
            }
        }
        buf.clear();
        self.scratch = buf;
    }

    /// Build an arena directly from `.bpack` dense fact IDs.
    pub fn from_bpack(bpack: &Bpack, dense_ids: &[u32]) -> Self {
        let mut arena = Self::with_capacity(dense_ids.len(), dense_ids.len() * 32);
        arena.extend_from_bpack(bpack, dense_ids);
        arena
    }
}

#[derive(Clone, Copy, Default)]
struct SubPath {
    cont_pos: u32,
    fact_ord: u16,
    weight: u16,
}

#[derive(Clone, Copy, Default)]
struct BranchGroup {
    first_tok: TokenId,
    total_freq: u16,
    accounted_freq: u16,
    min_fact_ord: u16,
    sub_count: u8,
    sub_indices: [u16; MAX_SUBPATHS_PER_GROUP],
}

#[derive(Clone, Copy)]
struct CandidateCollector {
    groups: [BranchGroup; MAX_BRANCH_GROUPS],
    groups_len: usize,
    primary_subpaths: [SubPath; MAX_BRANCH_GROUPS],
    extra_subpaths: [SubPath; EXTRA_SUBPATH_CAP],
    extra_len: usize,
}

impl CandidateCollector {
    #[inline]
    fn new() -> Self {
        Self {
            groups: [BranchGroup::default(); MAX_BRANCH_GROUPS],
            groups_len: 0,
            primary_subpaths: [SubPath::default(); MAX_BRANCH_GROUPS],
            extra_subpaths: [SubPath::default(); EXTRA_SUBPATH_CAP],
            extra_len: 0,
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.groups_len = 0;
        self.extra_len = 0;
    }

    #[inline]
    fn get_subpath(&self, pool_idx: u16) -> SubPath {
        let idx = pool_idx as usize;
        if idx < MAX_BRANCH_GROUPS {
            self.primary_subpaths[idx]
        } else {
            self.extra_subpaths[idx - MAX_BRANCH_GROUPS]
        }
    }

    #[inline]
    fn get_subpath_mut(&mut self, pool_idx: u16) -> &mut SubPath {
        let idx = pool_idx as usize;
        if idx < MAX_BRANCH_GROUPS {
            &mut self.primary_subpaths[idx]
        } else {
            &mut self.extra_subpaths[idx - MAX_BRANCH_GROUPS]
        }
    }

    #[inline]
    fn record(
        &mut self,
        arena_tokens: &[TokenId],
        max_depth: usize,
        cont_pos: u32,
        fact_ord: u16,
        first_tok: TokenId,
    ) {
        for g in 0..self.groups_len {
            if self.groups[g].first_tok == first_tok {
                self.groups[g].total_freq = self.groups[g].total_freq.saturating_add(1);
                if fact_ord < self.groups[g].min_fact_ord {
                    self.groups[g].min_fact_ord = fact_ord;
                }
                let sc = self.groups[g].sub_count as usize;
                for s in 0..sc {
                    let pidx = self.groups[g].sub_indices[s];
                    let existing_pos = self.get_subpath(pidx).cont_pos as usize;
                    if continuation_slices_equal(
                        arena_tokens,
                        existing_pos,
                        cont_pos as usize,
                        max_depth,
                    ) {
                        let sp = self.get_subpath_mut(pidx);
                        sp.weight = sp.weight.saturating_add(1);
                        if fact_ord < sp.fact_ord {
                            sp.fact_ord = fact_ord;
                        }
                        self.groups[g].accounted_freq =
                            self.groups[g].accounted_freq.saturating_add(1);
                        return;
                    }
                }
                if sc < MAX_SUBPATHS_PER_GROUP && self.extra_len < EXTRA_SUBPATH_CAP {
                    let pidx = (MAX_BRANCH_GROUPS + self.extra_len) as u16;
                    self.extra_subpaths[self.extra_len] = SubPath {
                        cont_pos,
                        fact_ord,
                        weight: 1,
                    };
                    self.extra_len += 1;
                    self.groups[g].sub_indices[sc] = pidx;
                    self.groups[g].sub_count += 1;
                    self.groups[g].accounted_freq = self.groups[g].accounted_freq.saturating_add(1);
                }
                return;
            }
        }

        if self.groups_len < MAX_BRANCH_GROUPS {
            let g = self.groups_len;
            self.primary_subpaths[g] = SubPath {
                cont_pos,
                fact_ord,
                weight: 1,
            };
            let mut sub_indices = [0u16; MAX_SUBPATHS_PER_GROUP];
            sub_indices[0] = g as u16;
            self.groups[g] = BranchGroup {
                first_tok,
                total_freq: 1,
                accounted_freq: 1,
                min_fact_ord: fact_ord,
                sub_count: 1,
                sub_indices,
            };
            self.groups_len += 1;
        }
    }

    fn sort_and_emit(
        &mut self,
        arena_tokens: &[TokenId],
        cfg: &DraftTreeConfig,
        out: &mut ContinuationDraftTree,
        first_child: &mut [i16; MAX_TREE_NODES + 1],
        next_sibling: &mut [i16; MAX_TREE_NODES],
        child_count: &mut [u8; MAX_TREE_NODES + 1],
    ) {
        if self.groups_len == 0 {
            return;
        }
        // Sort root branch groups by `(total_freq DESC, min_fact_ord ASC)`.
        for i in 1..self.groups_len {
            let key = self.groups[i];
            let mut j = i;
            while j > 0
                && (self.groups[j - 1].total_freq < key.total_freq
                    || (self.groups[j - 1].total_freq == key.total_freq
                        && self.groups[j - 1].min_fact_ord > key.min_fact_ord))
            {
                self.groups[j] = self.groups[j - 1];
                j -= 1;
            }
            self.groups[j] = key;
        }

        let root_slot = MAX_TREE_NODES;
        for g in 0..self.groups_len {
            let mut grp = self.groups[g];
            let sc = grp.sub_count as usize;
            // Sort subpaths within this root branch by `(weight DESC, fact_ord ASC)`.
            for i in 1..sc {
                let key_idx = grp.sub_indices[i];
                let key_sp = self.get_subpath(key_idx);
                let mut j = i;
                while j > 0 {
                    let prev_sp = self.get_subpath(grp.sub_indices[j - 1]);
                    if prev_sp.weight < key_sp.weight
                        || (prev_sp.weight == key_sp.weight && prev_sp.fact_ord > key_sp.fact_ord)
                    {
                        grp.sub_indices[j] = grp.sub_indices[j - 1];
                        j -= 1;
                    } else {
                        break;
                    }
                }
                grp.sub_indices[j] = key_idx;
            }

            // Do NOT break early on `out.len >= cfg.max_nodes`: remaining paths must still
            // traverse already-existing prefix nodes to accumulate exact `support_count`.
            for &pidx in &grp.sub_indices[..sc] {
                let sp = self.get_subpath(pidx);
                insert_continuation_path(
                    arena_tokens,
                    cfg,
                    sp,
                    out,
                    first_child,
                    next_sibling,
                    child_count,
                );
            }

            // If this root branch had more than `MAX_SUBPATHS_PER_GROUP` distinct deeper tails,
            // credit the remaining `total_freq - accounted_freq` occurrences to the root child node.
            let extra_root_support = grp.total_freq.saturating_sub(grp.accounted_freq);
            if extra_root_support > 0 {
                let mut ci = first_child[root_slot];
                while ci >= 0 {
                    let idx = ci as usize;
                    if out.nodes[idx].token == grp.first_tok {
                        out.nodes[idx].support_count =
                            out.nodes[idx].support_count.saturating_add(extra_root_support);
                        break;
                    }
                    ci = next_sibling[idx];
                }
            }
        }
    }
}

#[inline]
fn continuation_slices_equal(
    tokens: &[TokenId],
    pos_a: usize,
    pos_b: usize,
    max_depth: usize,
) -> bool {
    if pos_a == pos_b {
        return true;
    }
    let len = tokens.len();
    for step in 0..max_depth {
        let ia = pos_a + step;
        let ib = pos_b + step;
        let ta = if ia < len { tokens[ia] } else { ARENA_SENTINEL };
        let tb = if ib < len { tokens[ib] } else { ARENA_SENTINEL };
        if ta != tb {
            return false;
        }
        if ta == ARENA_SENTINEL {
            return true;
        }
    }
    true
}

#[inline]
fn insert_continuation_path(
    arena_tokens: &[TokenId],
    cfg: &DraftTreeConfig,
    sp: SubPath,
    out: &mut ContinuationDraftTree,
    first_child: &mut [i16; MAX_TREE_NODES + 1],
    next_sibling: &mut [i16; MAX_TREE_NODES],
    child_count: &mut [u8; MAX_TREE_NODES + 1],
) {
    let root_slot = MAX_TREE_NODES;
    let mut cur_parent: i16 = -1;
    let start = sp.cont_pos as usize;
    let limit = (start + cfg.max_depth).min(arena_tokens.len());

    for (step, &tok) in arena_tokens[start..limit].iter().enumerate() {
        if tok == ARENA_SENTINEL {
            break;
        }
        let p_slot = if cur_parent < 0 {
            root_slot
        } else {
            cur_parent as usize
        };

        let mut child_idx = first_child[p_slot];
        let mut matched_idx: Option<usize> = None;
        while child_idx >= 0 {
            let ci = child_idx as usize;
            if out.nodes[ci].token == tok {
                matched_idx = Some(ci);
                break;
            }
            child_idx = next_sibling[ci];
        }

        if let Some(ci) = matched_idx {
            out.nodes[ci].support_count = out.nodes[ci].support_count.saturating_add(sp.weight);
            cur_parent = ci as i16;
            continue;
        }

        if (child_count[p_slot] as usize) >= cfg.max_branch || (out.len as usize) >= cfg.max_nodes {
            break;
        }

        let new_idx = out.len as usize;
        let depth = (step + 1) as u8;
        out.nodes[new_idx] = DraftNode {
            token: tok,
            parent: cur_parent,
            depth,
            support_count: sp.weight,
            source_fact_ord: sp.fact_ord,
        };
        if first_child[p_slot] < 0 {
            first_child[p_slot] = new_idx as i16;
        } else {
            let mut tail = first_child[p_slot] as usize;
            while next_sibling[tail] >= 0 {
                tail = next_sibling[tail] as usize;
            }
            next_sibling[tail] = new_idx as i16;
        }
        child_count[p_slot] += 1;
        out.len += 1;
        if depth > out.max_depth_reached {
            out.max_depth_reached = depth;
        }
        cur_parent = new_idx as i16;
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn record_hit_by_len(
    arena_tokens: &[TokenId],
    cfg: &DraftTreeConfig,
    m: usize,
    cont_pos: u32,
    fact_ord: u16,
    first_tok: TokenId,
    best_len: &mut usize,
    fallback_best_len: &mut usize,
    primary: &mut CandidateCollector,
    fallback: &mut CandidateCollector,
) {
    if m > *best_len {
        if *best_len >= cfg.min_suffix_len && primary.groups_len > 0 {
            *fallback = *primary;
            *fallback_best_len = *best_len;
        }
        *best_len = m;
        primary.clear();
        primary.record(arena_tokens, cfg.max_depth, cont_pos, fact_ord, first_tok);
    } else if m == *best_len {
        primary.record(arena_tokens, cfg.max_depth, cont_pos, fact_ord, first_tok);
    } else if m >= cfg.min_suffix_len {
        if m > *fallback_best_len {
            *fallback_best_len = m;
            fallback.clear();
            fallback.record(arena_tokens, cfg.max_depth, cont_pos, fact_ord, first_tok);
        } else if m == *fallback_best_len {
            fallback.record(arena_tokens, cfg.max_depth, cont_pos, fact_ord, first_tok);
        }
    }
}

/// Build a zero-heap-churn [`ContinuationDraftTree`] matching the longest suffix (`2..=8` BPE tokens)
/// of `prefix_tokens` against `arena` in `< 10µs`.
#[inline]
pub fn build_continuation_draft_tree(
    arena: &DraftTreeArena,
    prefix_tokens: &[TokenId],
    cfg: &DraftTreeConfig,
) -> ContinuationDraftTree {
    let mut tree = ContinuationDraftTree::empty();
    build_continuation_draft_tree_into(arena, prefix_tokens, cfg, &mut tree);
    tree
}

/// In-place variant of [`build_continuation_draft_tree`] reusing an existing [`ContinuationDraftTree`].
pub fn build_continuation_draft_tree_into(
    arena: &DraftTreeArena,
    prefix_tokens: &[TokenId],
    raw_cfg: &DraftTreeConfig,
    out: &mut ContinuationDraftTree,
) {
    out.clear();
    let cfg = raw_cfg.sanitized();
    let plen = prefix_tokens.len();
    if plen < cfg.min_suffix_len || arena.tokens.len() < 3 {
        return;
    }

    let t_last = prefix_tokens[plen - 1];
    let t_prev = prefix_tokens[plen - 2];
    if t_last == ARENA_SENTINEL || t_prev == ARENA_SENTINEL {
        return;
    }

    let max_window = cfg.max_suffix_len.min(plen);
    let mut best_len: usize = 0;
    let mut fallback_best_len: usize = 0;
    let mut primary = CandidateCollector::new();
    let mut fallback = CandidateCollector::new();

    // 1) Order-4 probe (`m >= 4`): completely isolated from 2-gram and 3-gram hash collisions.
    let mut probed_order4 = false;
    if max_window >= 4 {
        let t_m3 = prefix_tokens[plen - 3];
        let t_m4 = prefix_tokens[plen - 4];
        if t_m3 != ARENA_SENTINEL && t_m4 != ARENA_SENTINEL {
            probed_order4 = true;
            let b4 = hash_quadgram(t_m4, t_m3, t_prev, t_last);
            let mut cur = arena.head4[b4];
            let mut probes = 0usize;
            while cur != NO_POS && probes < MAX_CHAIN_PROBES {
                probes += 1;
                let pos = cur as usize;
                cur = arena.next_pos4[pos];

                if pos < 3
                    || arena.tokens[pos] != t_last
                    || arena.tokens[pos - 1] != t_prev
                    || arena.tokens[pos - 2] != t_m3
                    || arena.tokens[pos - 3] != t_m4
                {
                    continue;
                }
                let cont_pos = pos + 1;
                if cont_pos >= arena.tokens.len() {
                    continue;
                }
                let first_tok = arena.tokens[cont_pos];
                if first_tok == ARENA_SENTINEL {
                    continue;
                }

                let mut m = 4usize;
                while m < max_window && pos >= m {
                    let at = arena.tokens[pos - m];
                    if at == ARENA_SENTINEL || at != prefix_tokens[plen - 1 - m] {
                        break;
                    }
                    m += 1;
                }
                if m < cfg.min_suffix_len {
                    continue;
                }
                record_hit_by_len(
                    &arena.tokens,
                    &cfg,
                    m,
                    cont_pos as u32,
                    arena.fact_ord_by_pos[pos],
                    first_tok,
                    &mut best_len,
                    &mut fallback_best_len,
                    &mut primary,
                    &mut fallback,
                );
            }
        }
    }

    // 2) Order-3 probe (`m == 3` when Order-4 ran, else `m >= 3`): completely isolated from 2-gram noise.
    let mut probed_order3 = false;
    let need_order3 = max_window >= 3
        && (best_len == 0
            || (cfg.min_suffix_len <= 3
                && primary.groups_len + fallback.groups_len < cfg.max_branch));
    if need_order3 {
        let t_m3 = prefix_tokens[plen - 3];
        if t_m3 != ARENA_SENTINEL {
            probed_order3 = true;
            let b3 = hash_trigram(t_m3, t_prev, t_last);
            let mut cur = arena.head3[b3];
            let mut probes = 0usize;
            while cur != NO_POS && probes < MAX_CHAIN_PROBES {
                probes += 1;
                let pos = cur as usize;
                cur = arena.next_pos3[pos];

                if pos < 2
                    || arena.tokens[pos] != t_last
                    || arena.tokens[pos - 1] != t_prev
                    || arena.tokens[pos - 2] != t_m3
                {
                    continue;
                }
                let cont_pos = pos + 1;
                if cont_pos >= arena.tokens.len() {
                    continue;
                }
                let first_tok = arena.tokens[cont_pos];
                if first_tok == ARENA_SENTINEL {
                    continue;
                }

                let mut m = 3usize;
                while m < max_window && pos >= m {
                    let at = arena.tokens[pos - m];
                    if at == ARENA_SENTINEL || at != prefix_tokens[plen - 1 - m] {
                        break;
                    }
                    m += 1;
                }
                if probed_order4 && m >= 4 {
                    continue;
                }
                if m < cfg.min_suffix_len {
                    continue;
                }
                record_hit_by_len(
                    &arena.tokens,
                    &cfg,
                    m,
                    cont_pos as u32,
                    arena.fact_ord_by_pos[pos],
                    first_tok,
                    &mut best_len,
                    &mut fallback_best_len,
                    &mut primary,
                    &mut fallback,
                );
            }
        }
    }

    // 3) Order-2 probe (`m == 2` when Order-3 ran, else `m >= 2`).
    let need_order2 = cfg.min_suffix_len <= 2
        && (best_len == 0 || primary.groups_len + fallback.groups_len < cfg.max_branch);
    if need_order2 {
        let b2 = hash_bigram(t_prev, t_last);
        let mut cur = arena.head2[b2];
        let mut probes = 0usize;
        while cur != NO_POS && probes < MAX_CHAIN_PROBES {
            probes += 1;
            let pos = cur as usize;
            cur = arena.next_pos2[pos];

            if arena.tokens[pos] != t_last || arena.tokens[pos - 1] != t_prev {
                continue;
            }
            let cont_pos = pos + 1;
            if cont_pos >= arena.tokens.len() {
                continue;
            }
            let first_tok = arena.tokens[cont_pos];
            if first_tok == ARENA_SENTINEL {
                continue;
            }

            let mut m = 2usize;
            while m < max_window && pos >= m {
                let at = arena.tokens[pos - m];
                if at == ARENA_SENTINEL || at != prefix_tokens[plen - 1 - m] {
                    break;
                }
                m += 1;
            }
            if probed_order3 && m >= 3 {
                continue;
            }
            if probed_order4 && m >= 4 {
                continue;
            }
            if m < cfg.min_suffix_len {
                continue;
            }
            record_hit_by_len(
                &arena.tokens,
                &cfg,
                m,
                cont_pos as u32,
                arena.fact_ord_by_pos[pos],
                first_tok,
                &mut best_len,
                &mut fallback_best_len,
                &mut primary,
                &mut fallback,
            );
        }
    }

    if primary.groups_len == 0 {
        return;
    }

    out.matched_suffix_len = best_len as u8;

    let mut first_child = [-1i16; MAX_TREE_NODES + 1];
    let mut next_sibling = [-1i16; MAX_TREE_NODES];
    let mut child_count = [0u8; MAX_TREE_NODES + 1];
    let root_slot = MAX_TREE_NODES;

    primary.sort_and_emit(
        &arena.tokens,
        &cfg,
        out,
        &mut first_child,
        &mut next_sibling,
        &mut child_count,
    );

    if (child_count[root_slot] as usize) < cfg.max_branch && fallback.groups_len > 0 {
        fallback.sort_and_emit(
            &arena.tokens,
            &cfg,
            out,
            &mut first_child,
            &mut next_sibling,
            &mut child_count,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::{O200kTokenizer, Tokenizer};

    #[test]
    fn continuation_tree_matches_longest_suffix_and_respects_bounds() {
        let tok = O200kTokenizer::new();
        let f1 = tok.encode_text(
            "According to arXiv:2411.10666, SAM-Decoding achieves 2.3x lossless speedup.",
        );
        let f2 = tok.encode_text(
            "According to arXiv:2311.08252, REST builds retrieval draft trees without weights.",
        );
        let arena = DraftTreeArena::from_token_slices(&[f1.as_slice(), f2.as_slice()]);

        let prefix = tok.encode_text("In our benchmark, According to arXiv:");
        let cfg = DraftTreeConfig::default().with_max_depth(12).with_max_branch(4);
        let tree = build_continuation_draft_tree(&arena, &prefix, &cfg);

        assert!(!tree.is_empty());
        assert!(tree.matched_suffix_len() >= 2);
        assert!(tree.max_depth_reached() <= 12);

        let root_branches: Vec<_> = tree.children_of(-1).collect();
        assert!(root_branches.len() >= 2 && root_branches.len() <= 4);

        let prefix_in_f1 = tok.encode_text("According to arXiv:");
        let oracle_tail = &f1[prefix_in_f1.len()..];
        let accepted = tree.verify_greedy_continuation(oracle_tail);
        assert!(accepted >= 6, "expected >= 6 accepted tokens, got {accepted}");
    }

    #[test]
    fn longer_suffix_not_starved_by_128_later_bigram_collisions() {
        // Regression test for Devin #61-1: `[7, 10, 20, 30]` followed by >128 facts `[10, 20, X]`.
        let mut arena = DraftTreeArena::new();
        arena.push_fact_tokens(&[7, 10, 20, 30, 31]);
        for x in 0..200u32 {
            arena.push_fact_tokens(&[10, 20, 1000 + x]);
        }

        let cfg = DraftTreeConfig::default().with_suffix_window(3, 8);
        let tree = build_continuation_draft_tree(&arena, &[7, 10, 20], &cfg);
        assert!(!tree.is_empty(), "3-token match must not be starved by 200 bigram collisions");
        assert_eq!(tree.matched_suffix_len(), 3);
        assert_eq!(tree.nodes()[0].token, 30);
    }

    #[test]
    fn repeated_branch_does_not_evict_distinct_root_branches() {
        // Regression test for Devin #61-2: `[10, 20, 40]` followed by >32 occurrences of `[10, 20, 30, X]`.
        let mut arena = DraftTreeArena::new();
        arena.push_fact_tokens(&[10, 20, 40]);
        for x in 0..48u32 {
            arena.push_fact_tokens(&[10, 20, 30, 500 + x]);
        }

        let cfg = DraftTreeConfig::default().with_max_branch(4);
        let tree = build_continuation_draft_tree(&arena, &[10, 20], &cfg);
        let root_children: Vec<&DraftNode> = tree.children_of(-1).map(|(_, n)| n).collect();
        assert_eq!(root_children.len(), 2, "both branches 30 and 40 must be retained");
        assert_eq!(root_children[0].token, 30);
        assert_eq!(root_children[0].support_count, 48);
        assert_eq!(root_children[1].token, 40);
        assert_eq!(root_children[1].support_count, 1);
    }

    #[test]
    fn max_nodes_cap_still_accumulates_support_counts_on_existing_nodes() {
        // Regression test for Devin #61-3: `[10, 20, 30, 40]` + `[10, 20, 30, 50]` with `max_nodes = 1`.
        let arena = DraftTreeArena::from_token_slices(&[
            &[10u32, 20, 30, 40][..],
            &[10u32, 20, 30, 50][..],
        ]);
        let cfg = DraftTreeConfig::default().with_max_nodes(1).with_max_branch(4);
        let tree = build_continuation_draft_tree(&arena, &[10, 20], &cfg);
        assert_eq!(tree.len(), 1);
        assert_eq!(tree.nodes()[0].token, 30);
        assert_eq!(
            tree.nodes()[0].support_count, 2,
            "existing node 30 must count both matching paths even when max_nodes=1"
        );
    }
}
