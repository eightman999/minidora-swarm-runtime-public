//! Phase 6B Sub-Issue #22: CHASE-Style Bottleneck Dynamic Programming with
//! Split-Conformal Pruning (`arXiv:2612.09862`).
//!
//! Operates over merged weighted relation (`TAG_RELATION_CSR`) and associative
//! PPMI (`TAG_PPMI_CSR`) edges in Compressed Sparse Row (CSR) layout with hard
//! depth cap `max_hops <= 3` and zero LLM calls.
//!
//! Path nonconformity is defined lexicographically as:
//! $$z(p) = \left(\max_{e \in p} \psi(e),\; \sum_{e \in p} \psi(e)\right)$$
//! Because the primary bottleneck coordinate is monotone non-decreasing under
//! path extension ($\psi(e) \ge 0$), pruning every state whose bottleneck
//! exceeds the finite-sample split-conformal quantile $\hat{q}_{1-\alpha}$
//! preserves **100% exact output set equality** (and identical optimal
//! [`PathCost`] values) with [`unpruned_bottleneck_dp`] below
//! $\hat{q}_{1-\alpha}$, while enforcing a deterministic **Hit@1 safety floor**
//! whenever all reachable paths exceed $\hat{q}_{1-\alpha}$.

use std::cmp::Ordering;
use std::collections::HashMap;

use crate::bpack::CompactRelationEdge;

/// Hard hop ceiling enforced by Phase 6B CHASE traversal (`max_hops <= 3`).
pub const MAX_CHASE_HOPS: usize = 3;

/// Provenance class of an edge in the merged CHASE CSR graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ChaseEdgeKind {
    /// Typed relation edge originating from `TAG_RELATION_CSR`.
    Relation { rel_kind: u8 },
    /// Compaction-time associative edge originating from `TAG_PPMI_CSR`.
    AssociativePpmi,
}

/// Unpacked edge builder record consumed by [`ChaseCsrGraph::from_edges`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChaseEdgeInput {
    pub src: u32,
    pub dst: u32,
    pub fact_dense_id: u32,
    /// Non-negative edge nonconformity score $\psi(e) \ge 0$.
    pub psi: f64,
    pub kind: ChaseEdgeKind,
}

/// Compact CSR adjacency entry sorted by ascending `psi` within each source row
/// so conformal pruning terminates neighbor scans via an $O(d_{\le \hat{q}})$ early `break`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChaseCsrEdge {
    pub dst: u32,
    pub fact_dense_id: u32,
    pub psi: f64,
    pub kind: ChaseEdgeKind,
}

/// Compressed Sparse Row (CSR) adjacency structure over weighted relation and
/// associative PPMI edges.
#[derive(Clone, Debug, Default)]
pub struct ChaseCsrGraph {
    row_offsets: Vec<usize>,
    edges: Vec<ChaseCsrEdge>,
}

impl ChaseCsrGraph {
    /// Builds an immutable CSR graph over `0..num_nodes`. Within every source row,
    /// outgoing edges are sorted by `(psi, dst, fact_dense_id)` ascending to enable
    /// early cutoff when `edge.psi > q_quantile`.
    pub fn from_edges(num_nodes: usize, raw_edges: &[ChaseEdgeInput]) -> Self {
        let mut buckets: Vec<Vec<ChaseCsrEdge>> = vec![Vec::new(); num_nodes];
        for e in raw_edges {
            let src = e.src as usize;
            if src >= num_nodes || (e.dst as usize) >= num_nodes || !e.psi.is_finite() {
                continue;
            }
            buckets[src].push(ChaseCsrEdge {
                dst: e.dst,
                fact_dense_id: e.fact_dense_id,
                psi: e.psi.max(0.0),
                kind: e.kind,
            });
        }

        let mut row_offsets = Vec::with_capacity(num_nodes + 1);
        let total_edges: usize = buckets.iter().map(Vec::len).sum();
        let mut edges = Vec::with_capacity(total_edges);
        row_offsets.push(0);

        for row in &mut buckets {
            row.sort_unstable_by(|a, b| {
                a.psi
                    .total_cmp(&b.psi)
                    .then_with(|| a.dst.cmp(&b.dst))
                    .then_with(|| a.fact_dense_id.cmp(&b.fact_dense_id))
            });
            edges.extend_from_slice(row);
            row_offsets.push(edges.len());
        }

        Self { row_offsets, edges }
    }

    /// Builds a [`ChaseCsrGraph`] directly from `.bpack` [`CompactRelationEdge`] records
    /// paired with calibrated per-edge nonconformity weights `edge_psis`, returning the
    /// graph together with the dense `entity_hash -> node_id` dictionary.
    pub fn from_compact_relation_edges(
        rel_edges: &[(CompactRelationEdge, f64)],
    ) -> (Self, HashMap<u64, u32>) {
        let mut node_of: HashMap<u64, u32> = HashMap::new();
        let mut next_id = 0u32;
        let mut inputs = Vec::with_capacity(rel_edges.len());

        for &(edge, psi) in rel_edges {
            let u = *node_of.entry(edge.src_entity_hash).or_insert_with(|| {
                let id = next_id;
                next_id += 1;
                id
            });
            let v = *node_of.entry(edge.dst_entity_hash).or_insert_with(|| {
                let id = next_id;
                next_id += 1;
                id
            });
            inputs.push(ChaseEdgeInput {
                src: u,
                dst: v,
                fact_dense_id: edge.fact_dense_id,
                psi,
                kind: ChaseEdgeKind::Relation {
                    rel_kind: edge.rel_kind,
                },
            });
        }

        (Self::from_edges(next_id as usize, &inputs), node_of)
    }

    #[inline]
    pub fn num_nodes(&self) -> usize {
        self.row_offsets.len().saturating_sub(1)
    }

    #[inline]
    pub fn num_edges(&self) -> usize {
        self.edges.len()
    }

    #[inline]
    pub fn neighbors(&self, node: u32) -> &[ChaseCsrEdge] {
        let idx = node as usize;
        if idx + 1 >= self.row_offsets.len() {
            return &[];
        }
        &self.edges[self.row_offsets[idx]..self.row_offsets[idx + 1]]
    }
}

/// Lexicographic path nonconformity $z(p) = (\max_{e \in p} \psi(e), \sum_{e \in p} \psi(e))$.
#[derive(Clone, Copy, Debug)]
pub struct PathCost {
    pub bottleneck: f64,
    pub total: f64,
}

impl PathCost {
    #[inline]
    pub fn new(bottleneck: f64, total: f64) -> Self {
        Self {
            bottleneck: bottleneck.max(0.0),
            total: total.max(0.0),
        }
    }

    #[inline]
    pub fn extend(self, edge_psi: f64) -> Self {
        let psi = edge_psi.max(0.0);
        Self {
            bottleneck: self.bottleneck.max(psi),
            total: self.total + psi,
        }
    }
}

impl PartialEq for PathCost {
    fn eq(&self, other: &Self) -> bool {
        self.bottleneck.to_bits() == other.bottleneck.to_bits()
            && self.total.to_bits() == other.total.to_bits()
    }
}

impl Eq for PathCost {}

impl PartialOrd for PathCost {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for PathCost {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.bottleneck
            .total_cmp(&other.bottleneck)
            .then_with(|| self.total.total_cmp(&other.total))
    }
}

/// Anchor seed initiating a bounded CHASE search.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChaseSeed {
    pub node: u32,
    /// Seed nonconformity $\psi_0 \ge 0$ (`0.0` for exact lexical/entity anchors).
    pub initial_psi: f64,
    /// Optional 0-hop anchor fact associated directly with the seed node.
    pub seed_fact_id: Option<u32>,
}

impl ChaseSeed {
    #[inline]
    pub fn exact(node: u32) -> Self {
        Self {
            node,
            initial_psi: 0.0,
            seed_fact_id: None,
        }
    }
}

/// Optimal reachable premise fact discovered by CHASE bottleneck DP.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChaseCandidate {
    pub fact_dense_id: u32,
    pub target_node: u32,
    pub hops: u8,
    pub cost: PathCost,
    /// `true` iff emitted exclusively via the Hit@1 safety floor when all reachable
    /// paths exceeded $\hat{q}_{1-\alpha}$.
    pub via_safety_floor: bool,
}

impl PartialOrd for ChaseCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for ChaseCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.cost
            .cmp(&other.cost)
            .then_with(|| self.hops.cmp(&other.hops))
            .then_with(|| self.fact_dense_id.cmp(&other.fact_dense_id))
            .then_with(|| self.target_node.cmp(&other.target_node))
    }
}

/// Computes the exact finite-sample Split-Conformal order-statistic rank
/// $\lceil (n + 1)(1 - \alpha) \rceil = (n + 1) - \lfloor (n + 1)\alpha \rfloor$
/// for an IEEE-754 `f64` miscoverage rate $\alpha \in (0, 1)$ using exact `u128`
/// dyadic mantissa-and-exponent integer arithmetic (zero floating-point rounding
/// or fixed-epsilon drift).
#[inline]
fn exact_split_conformal_rank(n: usize, alpha: f64) -> u128 {
    let total = (n as u128) + 1;
    let bits = alpha.to_bits();
    let biased_exp = ((bits >> 52) & 0x7ff) as i32;
    let frac = bits & ((1u64 << 52) - 1);

    let (mantissa, shift_right): (u128, u32) = if biased_exp == 0 {
        // Subnormal positive float: alpha = frac * 2^-1074
        (frac as u128, 1074)
    } else {
        // Normal float in (0, 1) => 1 <= biased_exp <= 1022:
        // alpha = ((1 << 52) | frac) * 2^(biased_exp - 1075), so shift_right in 53..=1074.
        (((1u64 << 52) | frac) as u128, (1075 - biased_exp) as u32)
    };

    // Since total <= 2^64 and mantissa < 2^53, total * mantissa < 2^117 < u128::MAX.
    let floor_prod = if shift_right >= 128 {
        0u128
    } else {
        (total * mantissa) >> shift_right
    };
    total.saturating_sub(floor_prod)
}

/// Computes the finite-sample Split-Conformal Prediction quantile
/// $\hat{q}_{1-\alpha} = s_{(\lceil (n + 1)(1 - \alpha) \rceil)}$ over calibration
/// nonconformity scores `scores` at miscoverage level `alpha` ($\alpha \in (0, 1)$).
///
/// Treats `alpha` as its exact IEEE-754 `f64` dyadic value via
/// $(n + 1) - \lfloor (n + 1)\alpha \rfloor$ in `u128` integer arithmetic, and returns
/// `f64::INFINITY` when `scores` is empty, `alpha` is `NaN` or $\le 0$, or
/// $\lceil (n + 1)(1 - \alpha) \rceil > n$, preserving exact finite-sample marginal
/// coverage $\mathbb{P}(Z_{n+1} \le \hat{q}_{1-\alpha}) \ge 1 - \alpha$.
pub fn calibrate_split_conformal_quantile(scores: &[f64], alpha: f64) -> f64 {
    if alpha.is_nan() || alpha <= 0.0 {
        return f64::INFINITY;
    }
    let mut clean: Vec<f64> = scores
        .iter()
        .copied()
        .filter(|s| s.is_finite())
        .map(|s| s.max(0.0))
        .collect();
    let n = clean.len();
    if n == 0 {
        return f64::INFINITY;
    }
    if alpha >= 1.0 {
        return 0.0;
    }

    let rank = exact_split_conformal_rank(n, alpha);
    if rank == 0 {
        let (_, &mut min_val, _) = clean.select_nth_unstable_by(0, f64::total_cmp);
        min_val
    } else if rank > (n as u128) {
        f64::INFINITY
    } else {
        let idx = (rank - 1) as usize;
        let (_, &mut q_val, _) = clean.select_nth_unstable_by(idx, f64::total_cmp);
        q_val
    }
}

/// Reference unpruned 3-hop CHASE bottleneck DP over `adj` (`max_hops = 3`).
pub fn unpruned_bottleneck_dp(seeds: &[ChaseSeed], adj: &ChaseCsrGraph) -> Vec<ChaseCandidate> {
    unpruned_bottleneck_dp_with_hops(seeds, adj, MAX_CHASE_HOPS)
}

/// Reference unpruned CHASE bottleneck DP with explicit hop limit (`clamped to <= 3`).
pub fn unpruned_bottleneck_dp_with_hops(
    seeds: &[ChaseSeed],
    adj: &ChaseCsrGraph,
    max_hops: usize,
) -> Vec<ChaseCandidate> {
    run_bottleneck_dp_kernel(seeds, adj, None, max_hops.min(MAX_CHASE_HOPS))
}

/// Split-conformal pruned 3-hop CHASE bottleneck DP (`max_hops = 3`).
///
/// Guarantees:
/// 1. **100% Exact Output Set Equality**: Whenever at least one reachable candidate has
///    `cost.bottleneck <= q_quantile`, the output vector is bit-for-bit identical to
///    `unpruned_bottleneck_dp(seeds, adj)` filtered to `c.cost.bottleneck <= q_quantile`.
/// 2. **Hit@1 Safety Floor**: Whenever all reachable candidates exceed `q_quantile` (so the
///    conformal sublevel set is empty), returns the single globally lowest-nonconformity
///    reachable candidate marked with `via_safety_floor = true`.
pub fn conformal_pruned_dp(
    seeds: &[ChaseSeed],
    adj: &ChaseCsrGraph,
    q_quantile: f64,
) -> Vec<ChaseCandidate> {
    conformal_pruned_dp_with_hops(seeds, adj, q_quantile, MAX_CHASE_HOPS)
}

/// Split-conformal pruned CHASE bottleneck DP with explicit hop limit (`clamped to <= 3`).
pub fn conformal_pruned_dp_with_hops(
    seeds: &[ChaseSeed],
    adj: &ChaseCsrGraph,
    q_quantile: f64,
    max_hops: usize,
) -> Vec<ChaseCandidate> {
    let hops_cap = max_hops.min(MAX_CHASE_HOPS);
    let threshold = if q_quantile.is_nan() {
        f64::INFINITY
    } else {
        q_quantile.max(0.0)
    };
    let pruned = run_bottleneck_dp_kernel(seeds, adj, Some(threshold), hops_cap);
    if !pruned.is_empty() {
        return pruned;
    }

    // Hit@1 safety floor: only executed when the conformal sublevel set is completely empty.
    if let Some(mut best) = find_global_top1_fallback(seeds, adj, hops_cap) {
        best.via_safety_floor = true;
        vec![best]
    } else {
        Vec::new()
    }
}

/// Hop-stratified Pareto bottleneck DP kernel.
///
/// Because path extension `extend(psi)` maps `(b, t) -> (max(b, psi), t + psi)`, a path with
/// strictly larger `bottleneck` but smaller `total` at hop 1 or 2 can beat a lower-bottleneck
/// path if both traverse a higher-`psi` edge later. Maintaining the tiny per-node Pareto frontier
/// of `(bottleneck, total)` (ordered by strictly increasing `bottleneck` and strictly decreasing
/// `total`) guarantees true global optimality across all `<= max_hops` paths while keeping
/// sublevel pruning `bottleneck <= q` 100% invariant.
fn run_bottleneck_dp_kernel(
    seeds: &[ChaseSeed],
    adj: &ChaseCsrGraph,
    cutoff: Option<f64>,
    max_hops: usize,
) -> Vec<ChaseCandidate> {
    let n = adj.num_nodes();
    if n == 0 || seeds.is_empty() {
        return Vec::new();
    }

    // `all_dominators[u]` holds the union Pareto frontier achieved at node `u` across hops `0..=h`.
    // Any new state at hop `h' >= h` dominated on both `(bottleneck <=, total <=)` by an earlier
    // or equal-hop state at `u` can never yield a better suffix and is discarded in O(1).
    let mut all_dominators: Vec<Vec<PathCost>> = vec![Vec::new(); n];
    let mut curr_frontier: Vec<Vec<PathCost>> = vec![Vec::new(); n];
    let mut curr_active_nodes: Vec<u32> = Vec::new();

    // Best candidate per `fact_dense_id`: `(cost, hops, target_node)`.
    let mut best_facts: HashMap<u32, (PathCost, u8, u32)> = HashMap::new();

    for s in seeds {
        let u = s.node as usize;
        if u >= n || !s.initial_psi.is_finite() {
            continue;
        }
        let psi0 = s.initial_psi.max(0.0);
        if let Some(q) = cutoff {
            if psi0 > q {
                continue;
            }
        }
        let c0 = PathCost::new(psi0, psi0);
        if let Some(fid) = s.seed_fact_id {
            record_fact(&mut best_facts, fid, c0, 0, s.node);
        }
        if insert_pareto(&mut all_dominators[u], c0) {
            if curr_frontier[u].is_empty() {
                curr_active_nodes.push(s.node);
            }
            insert_pareto(&mut curr_frontier[u], c0);
        }
    }

    curr_active_nodes.sort_unstable();
    curr_active_nodes.dedup();

    let mut next_frontier: Vec<Vec<PathCost>> = vec![Vec::new(); n];
    let mut next_active_nodes: Vec<u32> = Vec::new();

    for hop in 1..=max_hops {
        if curr_active_nodes.is_empty() {
            break;
        }
        let hop_u8 = hop as u8;

        for &u in &curr_active_nodes {
            let parent_states = &curr_frontier[u as usize];
            let edges = adj.neighbors(u);
            for edge in edges {
                if let Some(q) = cutoff {
                    // CSR rows are pre-sorted by ascending `edge.psi`: once `edge.psi > q`,
                    // every remaining edge in `edges` also has `psi > q` and can be skipped!
                    if edge.psi > q {
                        break;
                    }
                }
                for &p_cost in parent_states {
                    let cand_cost = p_cost.extend(edge.psi);
                    if let Some(q) = cutoff {
                        if cand_cost.bottleneck > q {
                            continue;
                        }
                    }
                    record_fact(
                        &mut best_facts,
                        edge.fact_dense_id,
                        cand_cost,
                        hop_u8,
                        edge.dst,
                    );

                    if hop < max_hops {
                        let v = edge.dst as usize;
                        if !is_dominated(&all_dominators[v], cand_cost) {
                            if next_frontier[v].is_empty() {
                                next_active_nodes.push(edge.dst);
                            }
                            insert_pareto(&mut next_frontier[v], cand_cost);
                        }
                    }
                }
            }
        }

        // Commit `next_frontier` into `all_dominators` and swap layers for `hop + 1`.
        for &u in &curr_active_nodes {
            curr_frontier[u as usize].clear();
        }
        curr_active_nodes.clear();

        next_active_nodes.sort_unstable();
        next_active_nodes.dedup();

        for &v in &next_active_nodes {
            let vi = v as usize;
            let mut surviving = Vec::with_capacity(next_frontier[vi].len());
            for &c in &next_frontier[vi] {
                if insert_pareto(&mut all_dominators[vi], c) {
                    surviving.push(c);
                }
            }
            next_frontier[vi].clear();
            if !surviving.is_empty() {
                curr_frontier[vi] = surviving;
                curr_active_nodes.push(v);
            }
        }
        next_active_nodes.clear();
    }

    let mut out: Vec<ChaseCandidate> = best_facts
        .into_iter()
        .map(|(fact_dense_id, (cost, hops, target_node))| ChaseCandidate {
            fact_dense_id,
            target_node,
            hops,
            cost,
            via_safety_floor: false,
        })
        .collect();
    out.sort_unstable();
    out
}

#[inline]
fn record_fact(
    best_facts: &mut HashMap<u32, (PathCost, u8, u32)>,
    fact_dense_id: u32,
    cost: PathCost,
    hops: u8,
    target_node: u32,
) {
    let next_tuple = (cost, hops, target_node);
    best_facts
        .entry(fact_dense_id)
        .and_modify(|cur| {
            if next_tuple < *cur {
                *cur = next_tuple;
            }
        })
        .or_insert(next_tuple);
}

/// Returns `true` iff an existing state in `frontier` dominates `cand` on both coordinates
/// (`existing.bottleneck <= cand.bottleneck && existing.total <= cand.total`).
#[inline]
fn is_dominated(frontier: &[PathCost], cand: PathCost) -> bool {
    frontier
        .iter()
        .any(|e| e.bottleneck <= cand.bottleneck && e.total <= cand.total)
}

/// Inserts `cand` into a 2D Pareto frontier maintained in ascending `bottleneck` (and strictly
/// descending `total`) order. Returns `true` iff `cand` is non-dominated and was inserted.
fn insert_pareto(frontier: &mut Vec<PathCost>, cand: PathCost) -> bool {
    if is_dominated(frontier, cand) {
        return false;
    }
    frontier.retain(|e| !(cand.bottleneck <= e.bottleneck && cand.total <= e.total));
    let pos = frontier.partition_point(|e| e.bottleneck < cand.bottleneck);
    frontier.insert(pos, cand);
    true
}

/// Computes the exact single best reachable [`ChaseCandidate`] when `q_quantile` pruned everything,
/// enforcing a progressive dynamic bound equal to the best candidate bottleneck seen so far.
fn find_global_top1_fallback(
    seeds: &[ChaseSeed],
    adj: &ChaseCsrGraph,
    max_hops: usize,
) -> Option<ChaseCandidate> {
    // Tight upper bound from the single best 0-hop seed fact or 1-hop CSR head edge (`edges[0]`).
    let mut upper_bound = f64::INFINITY;
    for s in seeds {
        if (s.node as usize) >= adj.num_nodes() || !s.initial_psi.is_finite() {
            continue;
        }
        let psi0 = s.initial_psi.max(0.0);
        if s.seed_fact_id.is_some() && psi0 < upper_bound {
            upper_bound = psi0;
        }
        if max_hops >= 1 {
            if let Some(first_edge) = adj.neighbors(s.node).first() {
                let b1 = psi0.max(first_edge.psi);
                if b1 < upper_bound {
                    upper_bound = b1;
                }
            }
        }
    }
    if !upper_bound.is_finite() {
        return None;
    }
    run_bottleneck_dp_kernel(seeds, adj, Some(upper_bound), max_hops)
        .into_iter()
        .next()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_conformal_quantile_matches_finite_sample_rank() {
        let scores: Vec<f64> = (1..=19).map(|i| i as f64 * 0.05).collect();
        // n = 19, alpha = 0.10 -> ceil(20 * (1 - 0.10f64)) = 20 - floor(20 * 0.10f64) = 18 -> 0.90
        let q = calibrate_split_conformal_quantile(&scores, 0.10);
        assert!((q - 0.90).abs() < 1e-12);

        // Too small sample for alpha = 0.01 -> ceil(20 * 0.99) = 20 > 19 -> +inf
        assert!(calibrate_split_conformal_quantile(&scores, 0.01).is_infinite());

        // NaN or non-positive alpha must conservatively return +inf (never clean[0]).
        assert!(calibrate_split_conformal_quantile(&scores, f64::NAN).is_infinite());
        assert!(calibrate_split_conformal_quantile(&scores, 0.0).is_infinite());
        assert_eq!(calibrate_split_conformal_quantile(&scores, 1.0), 0.0);
    }

    #[test]
    fn split_conformal_quantile_exact_dyadic_rank_at_49999_and_ulp_boundaries() {
        // Regression test for Devin #46-1: n = 49_999, alpha = 0.45f64.
        // Floating-point `50_000.0 * (1.0 - 0.45)` rounds to `27500.0000000000036...`, which
        // exceeded `1e-12` and wrongly picked rank 27,501 instead of 27,500.
        let mut cal = vec![0.40f64; 27_500];
        cal.resize(49_999, 0.60f64);
        let q_hat = calibrate_split_conformal_quantile(&cal, 0.45);
        assert_eq!(q_hat, 0.40);

        let graph = ChaseCsrGraph::from_edges(
            3,
            &[
                ChaseEdgeInput {
                    src: 0,
                    dst: 1,
                    fact_dense_id: 1,
                    psi: 0.40,
                    kind: ChaseEdgeKind::Relation { rel_kind: 1 },
                },
                ChaseEdgeInput {
                    src: 0,
                    dst: 2,
                    fact_dense_id: 2,
                    psi: 0.50,
                    kind: ChaseEdgeKind::AssociativePpmi,
                },
            ],
        );
        let pruned = conformal_pruned_dp(&[ChaseSeed::exact(0)], &graph, q_hat);
        assert_eq!(pruned.len(), 1);
        assert_eq!(pruned[0].fact_dense_id, 1);

        // Exact dyadic boundary n = 7 (total = 8) around alpha = 0.25 (rank = 6):
        // - 1 ULP below 0.25 => 8 * (1 - alpha) = 6 + 2^-52 > 6 => rank MUST be 7!
        // - exact 0.25       => 8 * (1 - alpha) = 6             => rank MUST be 6!
        // - 1 ULP above 0.25 => 8 * (1 - alpha) = 6 - 2^-51 < 6 => rank MUST be 6!
        let small = [0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70];
        let alpha_exact = 0.25f64;
        let alpha_below = f64::from_bits(alpha_exact.to_bits() - 1);
        let alpha_above = f64::from_bits(alpha_exact.to_bits() + 1);

        assert_eq!(
            calibrate_split_conformal_quantile(&small, alpha_below),
            0.70
        );
        assert_eq!(
            calibrate_split_conformal_quantile(&small, alpha_exact),
            0.60
        );
        assert_eq!(
            calibrate_split_conformal_quantile(&small, alpha_above),
            0.60
        );
    }

    #[test]
    fn pareto_dp_resolves_bottleneck_vs_sum_crossover_identically() {
        let graph = ChaseCsrGraph::from_edges(
            4,
            &[
                ChaseEdgeInput {
                    src: 0,
                    dst: 1,
                    fact_dense_id: 10,
                    psi: 0.3,
                    kind: ChaseEdgeKind::Relation { rel_kind: 1 },
                },
                ChaseEdgeInput {
                    src: 1,
                    dst: 2,
                    fact_dense_id: 20,
                    psi: 0.3,
                    kind: ChaseEdgeKind::Relation { rel_kind: 1 },
                },
                ChaseEdgeInput {
                    src: 0,
                    dst: 2,
                    fact_dense_id: 21,
                    psi: 0.4,
                    kind: ChaseEdgeKind::AssociativePpmi,
                },
                ChaseEdgeInput {
                    src: 2,
                    dst: 3,
                    fact_dense_id: 30,
                    psi: 0.5,
                    kind: ChaseEdgeKind::Relation { rel_kind: 2 },
                },
            ],
        );
        let seeds = [ChaseSeed::exact(0)];
        let unpruned = unpruned_bottleneck_dp(&seeds, &graph);
        let pruned = conformal_pruned_dp(&seeds, &graph, 0.5);
        assert_eq!(unpruned, pruned);

        let f30 = pruned
            .iter()
            .find(|c| c.fact_dense_id == 30)
            .expect("fact 30 reached");
        assert_eq!(f30.cost, PathCost::new(0.5, 0.9));
        assert_eq!(f30.hops, 2);
    }

    #[test]
    fn hit_at_1_safety_floor_activates_when_all_edges_exceed_quantile() {
        let graph = ChaseCsrGraph::from_edges(
            3,
            &[
                ChaseEdgeInput {
                    src: 0,
                    dst: 1,
                    fact_dense_id: 100,
                    psi: 0.85,
                    kind: ChaseEdgeKind::AssociativePpmi,
                },
                ChaseEdgeInput {
                    src: 0,
                    dst: 2,
                    fact_dense_id: 101,
                    psi: 0.62,
                    kind: ChaseEdgeKind::Relation { rel_kind: 0 },
                },
            ],
        );
        let out = conformal_pruned_dp(&[ChaseSeed::exact(0)], &graph, 0.10);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].fact_dense_id, 101);
        assert!(out[0].via_safety_floor);
    }
}
