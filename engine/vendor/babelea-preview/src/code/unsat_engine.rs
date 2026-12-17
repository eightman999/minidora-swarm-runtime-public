//! Phase 7A (#26): Zero-dependency, stack-friendly `< 10µs` Difference-Logic &
//! Allen Temporal Interval UNSAT detector (`check_neighborhood_satisfiability`).
//!
//! Operates over at most [`MAX_NEIGHBORHOOD_ATOMS`] (256) neighborhood constraint
//! atoms and difference-logic edges with zero heap allocations on the satisfiable
//! fast path:
//! 1. **Allen Temporal + Functional Value Interval Clashes**: detects overlapping
//!    validity windows (`max(from1, from2) <= min(to1, to2)`) on single-valued
//!    `(subj_hash32, prop_id)` attributes whose normalized `f32` numeric ranges are
//!    disjoint (`lo > hi`, exact strict boundary collision `lo == hi && strict`, or
//!    `Ne` point violation when an interval is pinned to the excluded value,
//!    including 3-way `<= v` + `>= v` + `!= v` point squeezes).
//! 2. **Bellman-Ford Negative-Cycle Detection ($x_u - x_v \le c$ / $< c$)**: maps
//!    explicit [`DifferenceConstraint`] edges, compiled `ConstraintOp::DiffLe` atoms,
//!    and unary lower/upper bounds anchored at virtual node $x_0 = 0$ onto fixed-size
//!    stack arrays using canonical `(subj_hash32, prop_id)` keys (`difference_var_key`)
//!    and extracts simple negative-weight or strict zero-weight cycles via parent
//!    pointers, respecting Helly temporal intersection across active edges.

pub use crate::code::constraint_atoms::difference_var_key;
use crate::code::constraint_atoms::{
    ConstraintOp, TypedConstraintAtom, UnitDimension, SAFE_HASH30_MASK, VALID_DAY_MAX,
    VALID_DAY_MIN,
};

/// Maximum neighborhood atoms/edges evaluated per micro-solver invocation.
pub const MAX_NEIGHBORHOOD_ATOMS: usize = 256;

const MAX_GRAPH_NODES: usize = 1025;
const MAX_GRAPH_EDGES: usize = 1024;
const F64_GUARD_REL: f64 = 1e-13;

/// Explicit difference-logic constraint $x_u - x_v \le \text{max\_diff}$ active over
/// Allen temporal interval `[valid_from_day, valid_to_day]`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DifferenceConstraint {
    pub dense_id: u32,
    pub var_u: u32,
    pub var_v: u32,
    pub max_diff: f32,
    pub valid_from_day: i16,
    pub valid_to_day: i16,
}

impl DifferenceConstraint {
    /// Construct a temporally unbounded difference constraint $x_u - x_v \le \text{max\_diff}$.
    #[inline]
    pub const fn unbounded(dense_id: u32, var_u: u32, var_v: u32, max_diff: f32) -> Self {
        Self {
            dense_id,
            var_u: var_u & SAFE_HASH30_MASK,
            var_v: var_v & SAFE_HASH30_MASK,
            max_diff,
            valid_from_day: VALID_DAY_MIN,
            valid_to_day: VALID_DAY_MAX,
        }
    }

    /// Construct a temporally bounded difference constraint $x_u - x_v \le \text{max\_diff}$.
    #[inline]
    pub const fn with_validity(
        dense_id: u32,
        var_u: u32,
        var_v: u32,
        max_diff: f32,
        valid_from_day: i16,
        valid_to_day: i16,
    ) -> Self {
        let (from, to) = if valid_from_day <= valid_to_day {
            (valid_from_day, valid_to_day)
        } else {
            (valid_to_day, valid_from_day)
        };
        Self {
            dense_id,
            var_u: var_u & SAFE_HASH30_MASK,
            var_v: var_v & SAFE_HASH30_MASK,
            max_diff,
            valid_from_day: from,
            valid_to_day: to,
        }
    }
}

/// Classification of the detected unsatisfiability cause.
#[derive(Clone, Debug, PartialEq)]
pub enum UnsatKind {
    /// Single-valued functional attribute has disjoint numeric ranges or a `Ne` point clash
    /// on an overlapping Allen temporal window `[overlap_from_day, overlap_to_day]`.
    DisjointValueInterval {
        subj_hash32: u32,
        prop_id: u16,
        overlap_from_day: i16,
        overlap_to_day: i16,
    },
    /// Difference-logic graph ($x_u - x_v \le c$) contains a negative-weight directed cycle
    /// simultaneously active on `[overlap_from_day, overlap_to_day]`.
    NegativeDifferenceCycle {
        cycle_weight: f64,
        overlap_from_day: i16,
        overlap_to_day: i16,
    },
}

/// Witness certificate returned when a neighborhood is unsatisfiable.
#[derive(Clone, Debug, PartialEq)]
pub struct UnsatWitness {
    pub kind: UnsatKind,
    /// Conflicting `dense_id`s witnessing unsatisfiability (deduplicated in encounter/cycle order).
    pub witness_dense_ids: Vec<u32>,
}

/// Result of `< 10µs` neighborhood satisfiability checking.
#[derive(Clone, Debug, PartialEq)]
pub enum SatResult {
    Sat,
    Unsat(UnsatWitness),
}

impl SatResult {
    #[inline]
    pub fn is_sat(&self) -> bool {
        matches!(self, Self::Sat)
    }

    #[inline]
    pub fn is_unsat(&self) -> bool {
        matches!(self, Self::Unsat(_))
    }

    #[inline]
    pub fn witness(&self) -> Option<&UnsatWitness> {
        match self {
            Self::Sat => None,
            Self::Unsat(w) => Some(w),
        }
    }
}

#[inline]
fn units_compatible(u1: UnitDimension, u2: UnitDimension) -> bool {
    u1 == u2 || u1 == UnitDimension::Dimensionless || u2 == UnitDimension::Dimensionless
}

/// Half-ULP quantization bound for non-integer `f32` literals (0.0 for exact `f32` integers
/// such as `14_820_000.0` vs `14_820_001.0`, $0.5 \cdot \text{ULP}_{f32}(|v|)$ for binary fractions
/// such as `0.1_f32` or `303.15_f32`).
#[inline]
fn f32_fractional_half_ulp(v: f32) -> f64 {
    let a = v.abs();
    if !a.is_finite() || a == 0.0 || a.fract() == 0.0 {
        return 0.0;
    }
    let next = f32::from_bits(a.to_bits() + 1);
    0.5 * ((next as f64) - (a as f64))
}

fn check_single_atom_validity(atom: &TypedConstraintAtom) -> Option<UnsatWitness> {
    if atom.op() == ConstraintOp::DiffLe || atom.op() == ConstraintOp::Ne {
        return None;
    }
    let lo = atom.val_lo;
    let hi = atom.val_hi;
    let empty = lo > hi || (lo == hi && (atom.is_strict_lo() || atom.is_strict_hi()));
    if empty {
        Some(UnsatWitness {
            kind: UnsatKind::DisjointValueInterval {
                subj_hash32: atom.subj_hash32,
                prop_id: atom.prop_id,
                overlap_from_day: atom.valid_from_day,
                overlap_to_day: atom.valid_to_day,
            },
            witness_dense_ids: vec![atom.dense_id],
        })
    } else {
        None
    }
}

fn check_pair_functional_clash(
    a: &TypedConstraintAtom,
    b: &TypedConstraintAtom,
) -> Option<UnsatWitness> {
    if !a.is_single_valued() || !b.is_single_valued() {
        return None;
    }
    if a.op() == ConstraintOp::DiffLe || b.op() == ConstraintOp::DiffLe {
        return None;
    }
    if !units_compatible(a.unit(), b.unit()) {
        return None;
    }
    let ov_from = a.valid_from_day.max(b.valid_from_day);
    let ov_to = a.valid_to_day.min(b.valid_to_day);
    if ov_from > ov_to {
        return None;
    }

    let a_op = a.op();
    let b_op = b.op();
    let conflict = match (a_op == ConstraintOp::Ne, b_op == ConstraintOp::Ne) {
        (true, true) => false,
        (true, false) => is_point_pinned_to(b, a.val_lo),
        (false, true) => is_point_pinned_to(a, b.val_lo),
        (false, false) => intervals_disjoint(a, b),
    };

    if conflict {
        let mut ids = Vec::with_capacity(2);
        ids.push(a.dense_id);
        if b.dense_id != a.dense_id {
            ids.push(b.dense_id);
        }
        Some(UnsatWitness {
            kind: UnsatKind::DisjointValueInterval {
                subj_hash32: a.subj_hash32,
                prop_id: a.prop_id,
                overlap_from_day: ov_from,
                overlap_to_day: ov_to,
            },
            witness_dense_ids: ids,
        })
    } else {
        None
    }
}

#[inline]
fn is_point_pinned_to(atom: &TypedConstraintAtom, target: f32) -> bool {
    atom.val_lo.is_finite()
        && atom.val_hi.is_finite()
        && !atom.is_strict_lo()
        && !atom.is_strict_hi()
        && atom.val_lo == target
        && atom.val_hi == target
}

#[inline]
fn intervals_disjoint(a: &TypedConstraintAtom, b: &TypedConstraintAtom) -> bool {
    let lo = a.val_lo.max(b.val_lo);
    let hi = a.val_hi.min(b.val_hi);

    if lo > hi {
        return true;
    }
    if lo == hi && lo.is_finite() {
        let strict_lo = if a.val_lo > b.val_lo {
            a.is_strict_lo()
        } else if b.val_lo > a.val_lo {
            b.is_strict_lo()
        } else {
            a.is_strict_lo() || b.is_strict_lo()
        };
        let strict_hi = if a.val_hi < b.val_hi {
            a.is_strict_hi()
        } else if b.val_hi < a.val_hi {
            b.is_strict_hi()
        } else {
            a.is_strict_hi() || b.is_strict_hi()
        };
        if strict_lo || strict_hi {
            return true;
        }
    }
    false
}

#[derive(Clone, Copy)]
struct StackEdge {
    from: u16,
    to: u16,
    weight: f64,
    half_ulp: f64,
    strict: i8,
    dense_id: u32,
    valid_from: i16,
    valid_to: i16,
}

impl Default for StackEdge {
    fn default() -> Self {
        Self {
            from: 0,
            to: 0,
            weight: 0.0,
            half_ulp: 0.0,
            strict: 0,
            dense_id: 0,
            valid_from: VALID_DAY_MIN,
            valid_to: VALID_DAY_MAX,
        }
    }
}

#[inline]
fn intern_var(vars: &mut [u32; MAX_GRAPH_NODES], num_vars: &mut usize, key: u32) -> Option<u16> {
    if key == 0 {
        return Some(0);
    }
    let mut i = 1usize;
    while i < *num_vars {
        if vars[i] == key {
            return Some(i as u16);
        }
        i += 1;
    }
    if *num_vars >= MAX_GRAPH_NODES {
        return None;
    }
    let idx = *num_vars;
    vars[idx] = key;
    *num_vars += 1;
    Some(idx as u16)
}

#[inline]
fn find_interned_var(vars: &[u32; MAX_GRAPH_NODES], num_vars: usize, key: u32) -> Option<u16> {
    let mut i = 1usize;
    while i < num_vars {
        if vars[i] == key {
            return Some(i as u16);
        }
        i += 1;
    }
    None
}

/// Check satisfiability of up to 256 neighborhood [`TypedConstraintAtom`]s and
/// [`DifferenceConstraint`]s in `< 10µs` using zero-allocation stack buffers.
pub fn check_neighborhood_satisfiability(
    atoms: &[TypedConstraintAtom],
    diff_edges: &[DifferenceConstraint],
) -> SatResult {
    let n_atoms = atoms.len().min(MAX_NEIGHBORHOOD_ATOMS);
    let atoms = &atoms[..n_atoms];
    let n_diffs = diff_edges.len().min(MAX_NEIGHBORHOOD_ATOMS);
    let diff_edges = &diff_edges[..n_diffs];

    // ------------------------------------------------------------------------
    // Pass 1: Stack-sorted functional attribute + Allen temporal interval check
    // ------------------------------------------------------------------------
    let mut order = [0u16; MAX_NEIGHBORHOOD_ATOMS];
    let mut has_inline_diff = false;
    for (i, atom) in atoms.iter().enumerate() {
        if atom.op() == ConstraintOp::DiffLe {
            has_inline_diff = true;
        } else if let Some(w) = check_single_atom_validity(atom) {
            return SatResult::Unsat(w);
        }
        order[i] = i as u16;
    }

    // Shell sort `order[..n_atoms]` on stack by `(subj_hash32, prop_id, valid_from_day)`.
    let mut gap = n_atoms / 2;
    while gap > 0 {
        let mut i = gap;
        while i < n_atoms {
            let tmp = order[i];
            let a_tmp = &atoms[tmp as usize];
            let key_tmp = (a_tmp.subj_hash32, a_tmp.prop_id, a_tmp.valid_from_day);
            let mut j = i;
            while j >= gap {
                let prev = order[j - gap];
                let a_prev = &atoms[prev as usize];
                if (a_prev.subj_hash32, a_prev.prop_id, a_prev.valid_from_day) <= key_tmp {
                    break;
                }
                order[j] = prev;
                j -= gap;
            }
            order[j] = tmp;
            i += 1;
        }
        gap /= 2;
    }

    let mut group_start = 0usize;
    while group_start < n_atoms {
        let first = &atoms[order[group_start] as usize];
        let key = (first.subj_hash32, first.prop_id);
        let mut group_end = group_start + 1;
        while group_end < n_atoms {
            let cur = &atoms[order[group_end] as usize];
            if (cur.subj_hash32, cur.prop_id) != key {
                break;
            }
            group_end += 1;
        }

        // Pairwise check within equal-`(subj_hash32, prop_id)` group.
        let mut p = group_start;
        while p < group_end {
            let a = &atoms[order[p] as usize];
            let mut q = p + 1;
            while q < group_end {
                let b = &atoms[order[q] as usize];
                // Sorted by `valid_from_day`: once `b.valid_from_day > a.valid_to_day`, no
                // later atom in this group can overlap `a`.
                if b.valid_from_day > a.valid_to_day {
                    break;
                }
                if let Some(witness) = check_pair_functional_clash(a, b) {
                    return SatResult::Unsat(witness);
                }
                q += 1;
            }
            p += 1;
        }

        // 3-atom exact point squeeze check: `x <= v` (non-strict), `x >= v` (non-strict),
        // and `x != v` overlapping simultaneously.
        if group_end - group_start >= 3 {
            let mut ne_idx = group_start;
            while ne_idx < group_end {
                let ne_atom = &atoms[order[ne_idx] as usize];
                if ne_atom.op() == ConstraintOp::Ne
                    && ne_atom.is_single_valued()
                    && ne_atom.val_lo.is_finite()
                {
                    let target = ne_atom.val_lo;
                    let mut u_idx = group_start;
                    while u_idx < group_end {
                        let upper = &atoms[order[u_idx] as usize];
                        if u_idx != ne_idx
                            && upper.is_single_valued()
                            && upper.op() != ConstraintOp::Ne
                            && upper.op() != ConstraintOp::DiffLe
                            && !upper.is_strict_hi()
                            && units_compatible(ne_atom.unit(), upper.unit())
                            && upper.val_hi == target
                        {
                            let mut l_idx = group_start;
                            while l_idx < group_end {
                                let lower = &atoms[order[l_idx] as usize];
                                if l_idx != ne_idx
                                    && l_idx != u_idx
                                    && lower.is_single_valued()
                                    && lower.op() != ConstraintOp::Ne
                                    && lower.op() != ConstraintOp::DiffLe
                                    && !lower.is_strict_lo()
                                    && units_compatible(ne_atom.unit(), lower.unit())
                                    && lower.val_lo == target
                                {
                                    let ov_from = ne_atom
                                        .valid_from_day
                                        .max(upper.valid_from_day)
                                        .max(lower.valid_from_day);
                                    let ov_to = ne_atom
                                        .valid_to_day
                                        .min(upper.valid_to_day)
                                        .min(lower.valid_to_day);
                                    if ov_from <= ov_to {
                                        let mut ids = vec![upper.dense_id];
                                        if !ids.contains(&lower.dense_id) {
                                            ids.push(lower.dense_id);
                                        }
                                        if !ids.contains(&ne_atom.dense_id) {
                                            ids.push(ne_atom.dense_id);
                                        }
                                        return SatResult::Unsat(UnsatWitness {
                                            kind: UnsatKind::DisjointValueInterval {
                                                subj_hash32: key.0,
                                                prop_id: key.1,
                                                overlap_from_day: ov_from,
                                                overlap_to_day: ov_to,
                                            },
                                            witness_dense_ids: ids,
                                        });
                                    }
                                }
                                l_idx += 1;
                            }
                        }
                        u_idx += 1;
                    }
                }
                ne_idx += 1;
            }
        }

        group_start = group_end;
    }

    if n_diffs == 0 && !has_inline_diff {
        return SatResult::Sat;
    }

    // ------------------------------------------------------------------------
    // Pass 2: Stack Bellman-Ford Difference-Logic Negative Cycle Detection
    //         Constraint `x_u - x_v <= c` <=> directed edge `v -> u` weight `c`
    // ------------------------------------------------------------------------
    let mut vars = [0u32; MAX_GRAPH_NODES];
    let mut var_units = [UnitDimension::Dimensionless; MAX_GRAPH_NODES];
    let mut num_vars = 1usize; // node 0 = virtual zero variable x_0 = 0
    let mut edges = [StackEdge::default(); MAX_GRAPH_EDGES];
    let mut num_edges = 0usize;

    for dc in diff_edges {
        if !dc.max_diff.is_finite() || num_edges >= MAX_GRAPH_EDGES {
            continue;
        }
        let u_key = dc.var_u & SAFE_HASH30_MASK;
        let v_key = dc.var_v & SAFE_HASH30_MASK;
        let (Some(u_node), Some(v_node)) = (
            intern_var(&mut vars, &mut num_vars, u_key),
            intern_var(&mut vars, &mut num_vars, v_key),
        ) else {
            continue;
        };
        edges[num_edges] = StackEdge {
            from: v_node,
            to: u_node,
            weight: dc.max_diff as f64,
            half_ulp: f32_fractional_half_ulp(dc.max_diff),
            strict: 0,
            dense_id: dc.dense_id,
            valid_from: dc.valid_from_day,
            valid_to: dc.valid_to_day,
        };
        num_edges += 1;
    }

    for atom in atoms {
        if atom.op() == ConstraintOp::DiffLe {
            if !atom.val_hi.is_finite() || num_edges >= MAX_GRAPH_EDGES {
                continue;
            }
            let u_key = difference_var_key(atom.subj_hash32, atom.prop_id);
            let Some(raw_v) = atom.diff_rhs_var_hash32() else {
                continue;
            };
            let v_key = if atom.prop_id == 0 {
                raw_v
            } else {
                difference_var_key(raw_v, atom.prop_id)
            };
            let (Some(u_node), Some(v_node)) = (
                intern_var(&mut vars, &mut num_vars, u_key),
                intern_var(&mut vars, &mut num_vars, v_key),
            ) else {
                continue;
            };
            let dim = atom.unit();
            if dim != UnitDimension::Dimensionless {
                if var_units[u_node as usize] == UnitDimension::Dimensionless {
                    var_units[u_node as usize] = dim;
                }
                if var_units[v_node as usize] == UnitDimension::Dimensionless {
                    var_units[v_node as usize] = dim;
                }
            }
            edges[num_edges] = StackEdge {
                from: v_node,
                to: u_node,
                weight: atom.val_hi as f64,
                half_ulp: f32_fractional_half_ulp(atom.val_hi),
                strict: if atom.is_strict_hi() { -1 } else { 0 },
                dense_id: atom.dense_id,
                valid_from: atom.valid_from_day,
                valid_to: atom.valid_to_day,
            };
            num_edges += 1;
        }
    }

    if num_edges == 0 {
        return SatResult::Sat;
    }

    // Anchor unary bounds (`x_u <= hi` -> `0 -> u` weight `hi`; `x_u >= lo` -> `u -> 0` weight `-lo`)
    // strictly on matching canonical `(subj_hash32, prop_id)` keys (`difference_var_key`),
    // never leaking a property bound (`timer.delay`) onto a bare subject (`timer`).
    for atom in atoms {
        if matches!(atom.op(), ConstraintOp::DiffLe | ConstraintOp::Ne) {
            continue;
        }
        let key_exact = difference_var_key(atom.subj_hash32, atom.prop_id);
        let Some(u_node) = find_interned_var(&vars, num_vars, key_exact) else {
            continue;
        };
        if !units_compatible(var_units[u_node as usize], atom.unit()) {
            continue;
        }

        if atom.val_hi.is_finite() && num_edges < MAX_GRAPH_EDGES {
            edges[num_edges] = StackEdge {
                from: 0,
                to: u_node,
                weight: atom.val_hi as f64,
                half_ulp: f32_fractional_half_ulp(atom.val_hi),
                strict: if atom.is_strict_hi() { -1 } else { 0 },
                dense_id: atom.dense_id,
                valid_from: atom.valid_from_day,
                valid_to: atom.valid_to_day,
            };
            num_edges += 1;
        }
        if atom.val_lo.is_finite() && num_edges < MAX_GRAPH_EDGES {
            edges[num_edges] = StackEdge {
                from: u_node,
                to: 0,
                weight: -(atom.val_lo as f64),
                half_ulp: f32_fractional_half_ulp(atom.val_lo),
                strict: if atom.is_strict_lo() { -1 } else { 0 },
                dense_id: atom.dense_id,
                valid_from: atom.valid_from_day,
                valid_to: atom.valid_to_day,
            };
            num_edges += 1;
        }
    }

    // Collect distinct `valid_from` Helly test points across all graph edges.
    let mut probe_days = [0i16; MAX_GRAPH_EDGES];
    let mut num_probes = 0usize;
    let mut e_i = 0usize;
    while e_i < num_edges {
        let day = edges[e_i].valid_from;
        let mut seen = false;
        let mut p_i = 0usize;
        while p_i < num_probes {
            if probe_days[p_i] == day {
                seen = true;
                break;
            }
            p_i += 1;
        }
        if !seen {
            probe_days[num_probes] = day;
            num_probes += 1;
        }
        e_i += 1;
    }

    let mut p_idx = 0usize;
    while p_idx < num_probes {
        let day = probe_days[p_idx];
        if let Some(witness) = bellman_ford_at_day(&edges[..num_edges], num_vars, day) {
            return SatResult::Unsat(witness);
        }
        p_idx += 1;
    }

    SatResult::Sat
}

fn bellman_ford_at_day(
    edges: &[StackEdge],
    num_vars: usize,
    probe_day: i16,
) -> Option<UnsatWitness> {
    // Phase A: Detect genuinely negative cycles under quantization-safe upper weights
    // `w_eff = e.weight + e.half_ulp` so `f32` binary-fraction rounding (`0.1 + 0.2 - 0.3`)
    // never falsely triggers a negative cycle while integer bounds (`half_ulp == 0`) stay exact.
    let mut dist = [0.0f64; MAX_GRAPH_NODES];
    let mut pred_node = [u16::MAX; MAX_GRAPH_NODES];
    let mut pred_edge = [u16::MAX; MAX_GRAPH_NODES];

    let mut has_strict_edge = false;
    let mut last_relaxed_node = u16::MAX;
    let mut iter = 0usize;
    while iter < num_vars {
        let mut changed = false;
        last_relaxed_node = u16::MAX;
        for (e_idx, e) in edges.iter().enumerate() {
            if probe_day < e.valid_from || probe_day > e.valid_to {
                continue;
            }
            if iter == 0 && e.strict < 0 {
                has_strict_edge = true;
            }
            let u = e.from as usize;
            let v = e.to as usize;
            let cand = dist[u] + (e.weight + e.half_ulp);
            let guard = cand.abs().max(dist[v].abs()) * F64_GUARD_REL;
            if cand + guard < dist[v] {
                dist[v] = cand;
                pred_node[v] = e.from;
                pred_edge[v] = e_idx as u16;
                changed = true;
                last_relaxed_node = e.to;
            }
        }
        if !changed {
            last_relaxed_node = u16::MAX;
            break;
        }
        iter += 1;
    }

    if last_relaxed_node != u16::MAX {
        // Walk back `num_vars` steps to guarantee `anchor` lies strictly on the negative cycle.
        let mut anchor = last_relaxed_node as usize;
        let mut step = 0usize;
        let mut valid_chain = true;
        while step < num_vars {
            let pn = pred_node[anchor];
            if pn == u16::MAX {
                valid_chain = false;
                break;
            }
            anchor = pn as usize;
            step += 1;
        }

        if valid_chain {
            let mut cycle_edges = [0u16; MAX_GRAPH_NODES];
            let mut cycle_len = 0usize;
            let mut visited_pos = [usize::MAX; MAX_GRAPH_NODES];
            let mut cur = anchor;

            while cycle_len < MAX_GRAPH_NODES {
                if visited_pos[cur] != usize::MAX {
                    let start_pos = visited_pos[cur];
                    let slice = &cycle_edges[start_pos..cycle_len];
                    let mut total_weight = 0.0f64;
                    let mut total_half_ulp = 0.0f64;
                    let mut max_abs = 0.0f64;
                    let mut ov_from = VALID_DAY_MIN;
                    let mut ov_to = VALID_DAY_MAX;
                    let mut ids: Vec<u32> = Vec::with_capacity(slice.len());

                    for &ei in slice.iter().rev() {
                        let edge = &edges[ei as usize];
                        total_weight += edge.weight;
                        total_half_ulp += edge.half_ulp;
                        max_abs = max_abs.max(edge.weight.abs());
                        ov_from = ov_from.max(edge.valid_from);
                        ov_to = ov_to.min(edge.valid_to);
                        if !ids.contains(&edge.dense_id) {
                            ids.push(edge.dense_id);
                        }
                    }
                    if total_weight + total_half_ulp < -(max_abs * F64_GUARD_REL) {
                        return Some(UnsatWitness {
                            kind: UnsatKind::NegativeDifferenceCycle {
                                cycle_weight: total_weight,
                                overlap_from_day: ov_from,
                                overlap_to_day: ov_to,
                            },
                            witness_dense_ids: ids,
                        });
                    }
                    break;
                }
                visited_pos[cur] = cycle_len;
                let pe = pred_edge[cur];
                let pn = pred_node[cur];
                if pe == u16::MAX || pn == u16::MAX {
                    break;
                }
                cycle_edges[cycle_len] = pe;
                cycle_len += 1;
                cur = pn as usize;
            }
        }
    }

    if !has_strict_edge {
        return None;
    }

    // Phase B: Strict zero-weight cycle detection.
    // Because Phase A proved `sum(w_eff) >= 0` on every cycle, single-source shortest path under
    // `w_eff` from `se.to` to `se.from` for each strict edge `se` is guaranteed negative-cycle-free!
    for se in edges {
        if probe_day < se.valid_from || probe_day > se.valid_to || se.strict >= 0 {
            continue;
        }
        if se.from == se.to {
            if se.weight <= se.half_ulp {
                return Some(UnsatWitness {
                    kind: UnsatKind::NegativeDifferenceCycle {
                        cycle_weight: se.weight,
                        overlap_from_day: se.valid_from,
                        overlap_to_day: se.valid_to,
                    },
                    witness_dense_ids: vec![se.dense_id],
                });
            }
            continue;
        }

        let src = se.to as usize;
        let dst = se.from as usize;
        let mut s_dist = [f64::INFINITY; MAX_GRAPH_NODES];
        let mut s_pred_node = [u16::MAX; MAX_GRAPH_NODES];
        let mut s_pred_edge = [u16::MAX; MAX_GRAPH_NODES];
        s_dist[src] = 0.0;

        let mut pass = 0usize;
        while pass + 1 < num_vars {
            let mut changed = false;
            for (e_idx, e) in edges.iter().enumerate() {
                if probe_day < e.valid_from || probe_day > e.valid_to {
                    continue;
                }
                let u = e.from as usize;
                let du = s_dist[u];
                if !du.is_finite() {
                    continue;
                }
                let v = e.to as usize;
                let cand = du + (e.weight + e.half_ulp);
                let dv = s_dist[v];
                let better = if !dv.is_finite() {
                    true
                } else {
                    let guard = cand.abs().max(dv.abs()) * F64_GUARD_REL;
                    cand + guard < dv
                };
                if better {
                    s_dist[v] = cand;
                    s_pred_node[v] = e.from;
                    s_pred_edge[v] = e_idx as u16;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
            pass += 1;
        }

        if !s_dist[dst].is_finite() {
            continue;
        }

        let mut path_edges = [0u16; MAX_GRAPH_NODES];
        let mut path_len = 0usize;
        let mut cur = dst;
        let mut valid_path = true;
        while cur != src {
            if path_len >= num_vars {
                valid_path = false;
                break;
            }
            let pe = s_pred_edge[cur];
            let pn = s_pred_node[cur];
            if pe == u16::MAX || pn == u16::MAX {
                valid_path = false;
                break;
            }
            path_edges[path_len] = pe;
            path_len += 1;
            cur = pn as usize;
        }
        if !valid_path {
            continue;
        }

        let mut total_weight = se.weight;
        let mut total_half_ulp = se.half_ulp;
        let mut max_abs = se.weight.abs();
        let mut ov_from = se.valid_from;
        let mut ov_to = se.valid_to;
        for &ei in path_edges[..path_len].iter().rev() {
            let edge = &edges[ei as usize];
            total_weight += edge.weight;
            total_half_ulp += edge.half_ulp;
            max_abs = max_abs.max(edge.weight.abs());
            ov_from = ov_from.max(edge.valid_from);
            ov_to = ov_to.min(edge.valid_to);
        }

        if total_weight <= total_half_ulp + (max_abs * F64_GUARD_REL) {
            let mut ids: Vec<u32> = Vec::with_capacity(path_len + 1);
            for &ei in path_edges[..path_len].iter().rev() {
                let did = edges[ei as usize].dense_id;
                if !ids.contains(&did) {
                    ids.push(did);
                }
            }
            if !ids.contains(&se.dense_id) {
                ids.push(se.dense_id);
            }
            return Some(UnsatWitness {
                kind: UnsatKind::NegativeDifferenceCycle {
                    cycle_weight: total_weight,
                    overlap_from_day: ov_from,
                    overlap_to_day: ov_to,
                },
                witness_dense_ids: ids,
            });
        }
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::code::constraint_atoms::{compile_batch_constraint_atoms, compile_constraint_atoms};

    #[test]
    fn detects_allen_overlap_disjoint_value_and_allows_disjoint_dates() {
        let clash = compile_batch_constraint_atoms(&[
            (14, "ValveA.pressure <= 14.0 MPa (from 2026-01 to 2026-06)"),
            (88, "ValveA.pressure >= 14_820 kPa (from 2026-05 to 2026-12)"),
        ]);
        let res = check_neighborhood_satisfiability(&clash, &[]);
        assert!(res.is_unsat(), "{res:?}");
        assert_eq!(res.witness().unwrap().witness_dense_ids, vec![14, 88]);

        let non_overlapping = compile_batch_constraint_atoms(&[
            (14, "ValveA.pressure <= 14.0 MPa (from 2026-01 to 2026-04)"),
            (88, "ValveA.pressure >= 14_820 kPa (from 2026-05 to 2026-12)"),
        ]);
        assert!(check_neighborhood_satisfiability(&non_overlapping, &[]).is_sat());
    }

    #[test]
    fn detects_strict_boundary_and_ne_violations() {
        let strict_clash = compile_batch_constraint_atoms(&[
            (1, "バルブAの最大圧力は 14.82 MPa 未満"),
            (2, "バルブAの最大圧力は 14820 kPa 以上"),
        ]);
        assert!(check_neighborhood_satisfiability(&strict_clash, &[]).is_unsat());

        let ne_clash = compile_batch_constraint_atoms(&[
            (3, "Port.number == 8080"),
            (4, "Port.number != 8080"),
        ]);
        let res = check_neighborhood_satisfiability(&ne_clash, &[]);
        assert_eq!(res.witness().unwrap().witness_dense_ids, vec![3, 4]);
    }

    #[test]
    fn detects_3hop_bellman_ford_negative_cycle_and_grounded_bounds() {
        let edges = [
            DifferenceConstraint::unbounded(101, 1, 2, -10.0),
            DifferenceConstraint::unbounded(102, 2, 3, -15.0),
            DifferenceConstraint::unbounded(103, 3, 1, 20.0),
        ];
        let res = check_neighborhood_satisfiability(&[], &edges);
        assert!(res.is_unsat(), "{res:?}");
        let w = res.witness().unwrap();
        assert_eq!(w.witness_dense_ids.len(), 3);
        assert!(
            w.witness_dense_ids.contains(&101)
                && w.witness_dense_ids.contains(&102)
                && w.witness_dense_ids.contains(&103)
        );

        let mixed = [
            compile_constraint_atoms(201, "t_start >= 100 ms")[0],
            compile_constraint_atoms(202, "t_mid - t_start >= 30 ms")[0],
            compile_constraint_atoms(203, "t_end - t_mid >= 25 ms")[0],
            compile_constraint_atoms(204, "t_end <= 140 ms")[0],
        ];
        let res2 = check_neighborhood_satisfiability(&mixed, &[]);
        assert!(res2.is_unsat(), "{res2:?}");
        assert_eq!(res2.witness().unwrap().witness_dense_ids.len(), 4);
    }

    #[test]
    fn property_qualified_diff_keys_connect_without_leaking_onto_bare_subject() {
        // PR #48 Comment 1: `timer.start` and `timer.end` connect across unary and DiffLe.
        let dotted_unsat = compile_batch_constraint_atoms(&[
            (1, "timer.start >= 100 ms"),
            (2, "timer.end <= 110 ms"),
            (3, "timer.end - timer.start >= 25 ms"),
        ]);
        let r1 = check_neighborhood_satisfiability(&dotted_unsat, &[]);
        assert!(r1.is_unsat(), "{r1:?}");
        assert_eq!(r1.witness().unwrap().witness_dense_ids.len(), 3);

        // PR #48 Comment 2: `timer.delay <= 20 ms` must NOT leak onto bare `timer`.
        let no_leak_sat = compile_batch_constraint_atoms(&[
            (10, "timer.delay <= 20 ms"),
            (11, "timer >= 100 ms"),
            (12, "timer - reference <= 10 ms"),
        ]);
        assert!(
            check_neighborhood_satisfiability(&no_leak_sat, &[]).is_sat(),
            "property bound must not leak onto bare subject"
        );
    }

    #[test]
    fn celsius_fahrenheit_and_kelvin_temperature_differences_combine_with_absolute_bounds() {
        // PR #48 Comment 3: hot == 30 °C, cold == 20 °C => diff is 10 K (10 °C / 18 °F).
        let sat_c = compile_batch_constraint_atoms(&[
            (1, "hot == 30 °C"),
            (2, "cold == 20 °C"),
            (3, "hot - cold >= 5 °C"),
        ]);
        assert!(check_neighborhood_satisfiability(&sat_c, &[]).is_sat());

        let sat_f = compile_batch_constraint_atoms(&[
            (1, "hot == 30 °C"),
            (2, "cold == 20 °C"),
            (3, "hot - cold >= 18 °F"),
        ]);
        assert!(check_neighborhood_satisfiability(&sat_f, &[]).is_sat());

        let unsat_c = compile_batch_constraint_atoms(&[
            (1, "hot == 30 °C"),
            (2, "cold == 20 °C"),
            (3, "hot - cold >= 15 °C"),
        ]);
        assert!(check_neighborhood_satisfiability(&unsat_c, &[]).is_unsat());

        let unsat_strict_f = compile_batch_constraint_atoms(&[
            (1, "hot == 30 °C"),
            (2, "cold == 20 °C"),
            (3, "hot - cold > 18 °F"),
        ]);
        assert!(check_neighborhood_satisfiability(&unsat_strict_f, &[]).is_unsat());
    }

    #[test]
    fn narrow_f32_intervals_strict_diff_bounds_and_sub_microsecond_cycles_are_exact() {
        // PR #48 Comment 4: 14_820_000 Pa and 14_820_001 Pa are distinct in f32!
        let narrow_sat = compile_batch_constraint_atoms(&[
            (1, "Valve.pressure > 14_820_000 Pa"),
            (2, "Valve.pressure <= 14_820_001 Pa"),
        ]);
        assert!(check_neighborhood_satisfiability(&narrow_sat, &[]).is_sat());

        let ne_distinct_sat = compile_batch_constraint_atoms(&[
            (3, "Valve.pressure == 14_820_000 Pa"),
            (4, "Valve.pressure != 14_820_001 Pa"),
        ]);
        assert!(check_neighborhood_satisfiability(&ne_distinct_sat, &[]).is_sat());

        let wide_ne_sat = compile_batch_constraint_atoms(&[
            (5, "Valve.pressure >= 14_820_000 Pa"),
            (6, "Valve.pressure <= 14_820_001 Pa"),
            (7, "Valve.pressure != 14_820_000 Pa"),
        ]);
        assert!(check_neighborhood_satisfiability(&wide_ne_sat, &[]).is_sat());

        // PR #45 Comment 5 + strict DiffLe integration: `a - b < 1 s` allows `0.9999995 s` but rejects `1 s`.
        let strict_diff_sat = compile_batch_constraint_atoms(&[
            (8, "a - b < 1 s"),
            (9, "a - b >= 0.9999995 s"),
        ]);
        assert!(check_neighborhood_satisfiability(&strict_diff_sat, &[]).is_sat());

        let strict_diff_unsat = compile_batch_constraint_atoms(&[
            (10, "a - b < 1 s"),
            (11, "a - b >= 1 s"),
        ]);
        assert!(check_neighborhood_satisfiability(&strict_diff_unsat, &[]).is_unsat());

        // Sub-microsecond nanosecond conflict (`200 ns` vs `500 ns`) must not be masked by 1e-6 tolerance.
        let ns_unsat = compile_batch_constraint_atoms(&[
            (12, "clk_a - clk_b <= 200 ns"),
            (13, "clk_a - clk_b >= 500 ns"),
        ]);
        assert!(check_neighborhood_satisfiability(&ns_unsat, &[]).is_unsat());
    }
}
