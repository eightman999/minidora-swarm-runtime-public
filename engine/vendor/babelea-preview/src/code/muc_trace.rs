//! Phase 7A (#27): Minimal Unsatisfiable Core (MUC) Extractor, Proof-Trace
//! Formatter (`[UNSAT #s14 vs #s88]`), and Write-Time `L0Staging` Isolation Gate.
//!
//! Guarantees strict subset minimality: for every returned [`MinimalUnsatCore`] $M$,
//! the induced sub-instance $(A|_M, D|_M)$ is unsatisfiable, and removing **any**
//! single `dense_id` $d \in M$ restores satisfiability.

use crate::code::constraint_atoms::{TypedConstraintAtom, SAFE_HASH30_MASK};
use crate::code::unsat_engine::{
    check_neighborhood_satisfiability, difference_var_key, DifferenceConstraint, SatResult,
    UnsatKind, MAX_NEIGHBORHOOD_ATOMS,
};
use std::collections::{HashSet, VecDeque};

const MAX_HST_SEARCH_NODES: usize = 256;

/// Certified Minimal Unsatisfiable Core (MUC) over `dense_id` records.
#[derive(Clone, Debug, PartialEq)]
pub struct MinimalUnsatCore {
    /// Sorted, deduplicated minimal conflicting `dense_id` subset.
    pub dense_ids: Vec<u32>,
    /// Underlying unsatisfiability kind of the minimal core.
    pub kind: UnsatKind,
    /// True iff subset unsatisfiability and 1-deletion satisfiability were both verified.
    pub verified_minimal: bool,
}

impl MinimalUnsatCore {
    /// Render the compact query-time proof trace, e.g. `"[UNSAT #s14 vs #s88]"`.
    #[inline]
    pub fn format_trace(&self) -> String {
        format_unsat_trace(&self.dense_ids)
    }
}

/// Destination write tier assigned by [`route_incoming_with_muc`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum WriteTierRoute {
    /// Incoming record is consistent with committed neighborhood; safe to commit.
    CommittedStore,
    /// Incoming record completes a contradiction (or its connected neighborhood exceeds
    /// solver capacity, failing closed); isolated into `L0_Staging` alongside its payload
    /// and minimal proof trace.
    L0Staging,
}

/// Write-time staging classification result for an incoming record, retaining owned
/// constraint payloads whenever quarantined to [`WriteTierRoute::L0Staging`].
#[derive(Clone, Debug, PartialEq)]
pub struct StagingClassification {
    pub incoming_dense_id: u32,
    pub route: WriteTierRoute,
    pub muc: Option<MinimalUnsatCore>,
    pub trace: Option<String>,
    /// True when the transitively connected relevant neighborhood exceeded solver capacity
    /// (`MAX_NEIGHBORHOOD_ATOMS`), causing fail-closed quarantine to `L0Staging`.
    pub capacity_exceeded: bool,
    /// Owned copy of incoming [`TypedConstraintAtom`]s preserved on quarantine to `L0Staging`.
    pub staged_atoms: Vec<TypedConstraintAtom>,
    /// Owned copy of incoming [`DifferenceConstraint`]s preserved on quarantine to `L0Staging`.
    pub staged_diffs: Vec<DifferenceConstraint>,
}

/// Format a slice of conflicting `dense_id`s into the canonical compact Babelea Σ
/// proof trace: `"[UNSAT #s14 vs #s88]"` or `"[UNSAT #s10 vs #s11 vs #s12]"`.
pub fn format_unsat_trace(dense_ids: &[u32]) -> String {
    if dense_ids.is_empty() {
        return String::new();
    }
    let mut out = String::with_capacity(12 + dense_ids.len() * 8);
    out.push_str("[UNSAT ");
    for (idx, id) in dense_ids.iter().enumerate() {
        if idx > 0 {
            out.push_str(" vs ");
        }
        out.push_str("#s");
        out.push_str(&id.to_string());
    }
    out.push(']');
    out
}

#[inline]
fn diff_atom_var_keys(atom: &TypedConstraintAtom) -> Option<(u32, u32)> {
    let raw_v = atom.diff_rhs_var_hash32()?;
    let u = difference_var_key(atom.subj_hash32, atom.prop_id);
    let v = if atom.prop_id == 0 {
        raw_v
    } else {
        difference_var_key(raw_v, atom.prop_id)
    };
    Some((u, v))
}

/// Filter `existing_atoms` and `existing_diffs` to the exact subset relevant to
/// `(target_atoms, target_diffs)`:
/// 1. Same `(subj_hash32, prop_id)` functional attributes, and
/// 2. The full transitively connected undirected component of `difference_var_key` variables
///    across `DifferenceConstraint`s and `ConstraintOp::DiffLe` atoms (plus unary bounds
///    anchoring any variable in that connected component).
///
/// Returns `(relevant_existing_atoms, relevant_existing_diffs, capacity_exceeded)`.
pub fn select_relevant_neighborhood(
    target_atoms: &[TypedConstraintAtom],
    target_diffs: &[DifferenceConstraint],
    existing_atoms: &[TypedConstraintAtom],
    existing_diffs: &[DifferenceConstraint],
) -> (Vec<TypedConstraintAtom>, Vec<DifferenceConstraint>, bool) {
    let mut attr_keys: HashSet<(u32, u16)> = HashSet::with_capacity(target_atoms.len());
    let mut var_keys: HashSet<u32> =
        HashSet::with_capacity((target_atoms.len() + target_diffs.len()) * 2);

    for a in target_atoms {
        if let Some((u, v)) = diff_atom_var_keys(a) {
            var_keys.insert(u);
            var_keys.insert(v);
        } else {
            attr_keys.insert((a.subj_hash32, a.prop_id));
            var_keys.insert(difference_var_key(a.subj_hash32, a.prop_id));
        }
    }
    for d in target_diffs {
        var_keys.insert(d.var_u & SAFE_HASH30_MASK);
        var_keys.insert(d.var_v & SAFE_HASH30_MASK);
    }

    // Fixed-point transitive closure over difference-logic edges.
    loop {
        let mut expanded = false;
        for d in existing_diffs {
            let u = d.var_u & SAFE_HASH30_MASK;
            let v = d.var_v & SAFE_HASH30_MASK;
            let has_u = var_keys.contains(&u);
            let has_v = var_keys.contains(&v);
            if has_u && !has_v {
                var_keys.insert(v);
                expanded = true;
            } else if has_v && !has_u {
                var_keys.insert(u);
                expanded = true;
            }
        }
        for a in existing_atoms {
            if let Some((u, v)) = diff_atom_var_keys(a) {
                let has_u = var_keys.contains(&u);
                let has_v = var_keys.contains(&v);
                if has_u && !has_v {
                    var_keys.insert(v);
                    expanded = true;
                } else if has_v && !has_u {
                    var_keys.insert(u);
                    expanded = true;
                }
            }
        }
        if !expanded {
            break;
        }
    }

    let rel_atoms: Vec<TypedConstraintAtom> = existing_atoms
        .iter()
        .copied()
        .filter(|a| {
            if let Some((u, v)) = diff_atom_var_keys(a) {
                var_keys.contains(&u) || var_keys.contains(&v)
            } else {
                attr_keys.contains(&(a.subj_hash32, a.prop_id))
                    || var_keys.contains(&difference_var_key(a.subj_hash32, a.prop_id))
            }
        })
        .collect();

    let rel_diffs: Vec<DifferenceConstraint> = existing_diffs
        .iter()
        .copied()
        .filter(|d| {
            var_keys.contains(&(d.var_u & SAFE_HASH30_MASK))
                || var_keys.contains(&(d.var_v & SAFE_HASH30_MASK))
        })
        .collect();

    let capacity_exceeded = target_atoms.len() + rel_atoms.len() > MAX_NEIGHBORHOOD_ATOMS
        || target_diffs.len() + rel_diffs.len() > MAX_NEIGHBORHOOD_ATOMS;

    (rel_atoms, rel_diffs, capacity_exceeded)
}

fn filter_by_ids(
    atoms: &[TypedConstraintAtom],
    diff_edges: &[DifferenceConstraint],
    keep_ids: &[u32],
) -> (Vec<TypedConstraintAtom>, Vec<DifferenceConstraint>) {
    let sub_atoms = atoms
        .iter()
        .copied()
        .filter(|a| keep_ids.contains(&a.dense_id))
        .collect();
    let sub_diffs = diff_edges
        .iter()
        .copied()
        .filter(|d| keep_ids.contains(&d.dense_id))
        .collect();
    (sub_atoms, sub_diffs)
}

fn collect_all_dense_ids(
    atoms: &[TypedConstraintAtom],
    diff_edges: &[DifferenceConstraint],
) -> Vec<u32> {
    let mut ids = Vec::with_capacity(atoms.len() + diff_edges.len());
    for a in atoms.iter().take(MAX_NEIGHBORHOOD_ATOMS) {
        if !ids.contains(&a.dense_id) {
            ids.push(a.dense_id);
        }
    }
    for d in diff_edges.iter().take(MAX_NEIGHBORHOOD_ATOMS) {
        if !ids.contains(&d.dense_id) {
            ids.push(d.dense_id);
        }
    }
    ids.sort_unstable();
    ids
}

/// Verify the two defining MUC invariants explicitly:
/// 1. `(atoms, diff_edges)` restricted to `muc_ids` is `Unsat`.
/// 2. Removing any single `d` from `muc_ids` makes the restricted instance `Sat`.
pub fn verify_muc_minimality(
    muc_ids: &[u32],
    atoms: &[TypedConstraintAtom],
    diff_edges: &[DifferenceConstraint],
) -> bool {
    if muc_ids.is_empty() {
        return false;
    }
    let (core_atoms, core_diffs) = filter_by_ids(atoms, diff_edges, muc_ids);
    if check_neighborhood_satisfiability(&core_atoms, &core_diffs).is_sat() {
        return false;
    }
    for &drop_id in muc_ids {
        let reduced: Vec<u32> = muc_ids.iter().copied().filter(|&x| x != drop_id).collect();
        let (r_atoms, r_diffs) = filter_by_ids(atoms, diff_edges, &reduced);
        if check_neighborhood_satisfiability(&r_atoms, &r_diffs).is_unsat() {
            return false;
        }
    }
    true
}

/// Shrink an unsatisfiable candidate `dense_id` set down to an exact 1-minimal MUC
/// via witness-guided deletion minimization. When `prefer_keep` is provided, other
/// elements are tested for deletion first so a core involving `prefer_keep` is retained
/// whenever `prefer_keep` participates in an unsatisfiable core of `candidate_ids`.
fn minimize_core_with_preference(
    atoms: &[TypedConstraintAtom],
    diff_edges: &[DifferenceConstraint],
    initial_witness_ids: &[u32],
    prefer_keep: Option<u32>,
) -> Option<MinimalUnsatCore> {
    let mut active: Vec<u32> = Vec::with_capacity(initial_witness_ids.len());
    for &id in initial_witness_ids {
        if !active.contains(&id) {
            active.push(id);
        }
    }
    active.sort_unstable();

    // When a target `prefer_keep` is present in the slice, include `prefer_keep` in the
    // starting subset if `initial_witness_ids` happened to land on a disjoint background core
    // only when `active` itself is not self-contained.
    let (w_atoms, w_diffs) = filter_by_ids(atoms, diff_edges, &active);
    let mut current_unsat = match check_neighborhood_satisfiability(&w_atoms, &w_diffs) {
        SatResult::Unsat(w) => w,
        SatResult::Sat => {
            active = collect_all_dense_ids(atoms, diff_edges);
            let (all_a, all_d) = filter_by_ids(atoms, diff_edges, &active);
            match check_neighborhood_satisfiability(&all_a, &all_d) {
                SatResult::Unsat(w) => w,
                SatResult::Sat => return None,
            }
        }
    };

    // Order deletion candidates so `prefer_keep` (if present) is tested last.
    let mut trial_order = active.clone();
    if let Some(pin) = prefer_keep {
        if let Some(pos) = trial_order.iter().position(|&x| x == pin) {
            trial_order.remove(pos);
            trial_order.push(pin);
        }
    }

    for candidate in trial_order {
        if !active.contains(&candidate) {
            continue;
        }
        let without: Vec<u32> = active.iter().copied().filter(|&x| x != candidate).collect();
        let (sub_a, sub_d) = filter_by_ids(atoms, diff_edges, &without);
        if let SatResult::Unsat(shorter_witness) =
            check_neighborhood_satisfiability(&sub_a, &sub_d)
        {
            let mut tightened: Vec<u32> = shorter_witness.witness_dense_ids.clone();
            tightened.sort_unstable();
            tightened.dedup();
            // Only jump directly to `tightened` if we are not discarding `prefer_keep` prematurely.
            let preserves_pin = prefer_keep
                .is_none_or(|pin| !without.contains(&pin) || tightened.contains(&pin));
            if preserves_pin {
                let (ta, td) = filter_by_ids(atoms, diff_edges, &tightened);
                if let SatResult::Unsat(tw) = check_neighborhood_satisfiability(&ta, &td) {
                    active = tightened;
                    current_unsat = tw;
                    continue;
                }
            }
            active = without;
            current_unsat = shorter_witness;
        }
    }

    active.sort_unstable();
    active.dedup();
    let (final_a, final_d) = filter_by_ids(atoms, diff_edges, &active);
    let final_kind = match check_neighborhood_satisfiability(&final_a, &final_d) {
        SatResult::Unsat(w) => w.kind,
        SatResult::Sat => current_unsat.kind,
    };
    let verified = verify_muc_minimality(&active, atoms, diff_edges);

    Some(MinimalUnsatCore {
        dense_ids: active,
        kind: final_kind,
        verified_minimal: verified,
    })
}

/// Extract an exact, verified [`MinimalUnsatCore`] from a neighborhood of constraint atoms
/// and difference constraints, returning `None` if the neighborhood is satisfiable.
pub fn extract_minimal_unsat_core(
    atoms: &[TypedConstraintAtom],
    diff_edges: &[DifferenceConstraint],
) -> Option<MinimalUnsatCore> {
    let n_atoms = atoms.len().min(MAX_NEIGHBORHOOD_ATOMS);
    let n_diffs = diff_edges.len().min(MAX_NEIGHBORHOOD_ATOMS);
    let atoms = &atoms[..n_atoms];
    let diff_edges = &diff_edges[..n_diffs];

    match check_neighborhood_satisfiability(atoms, diff_edges) {
        SatResult::Sat => None,
        SatResult::Unsat(witness) => {
            minimize_core_with_preference(atoms, diff_edges, &witness.witness_dense_ids, None)
        }
    }
}

fn search_target_mucs_in_window(
    win_atoms: &[TypedConstraintAtom],
    win_diffs: &[DifferenceConstraint],
    target: u32,
    cap: usize,
    found: &mut Vec<MinimalUnsatCore>,
) {
    let initial_ids = collect_all_dense_ids(win_atoms, win_diffs);
    if !initial_ids.contains(&target) {
        return;
    }

    let mut queue: VecDeque<Vec<u32>> = VecDeque::new();
    let mut visited: HashSet<Vec<u32>> = HashSet::new();
    visited.insert(initial_ids.clone());
    queue.push_back(initial_ids);

    let mut explored = 0usize;
    while found.len() < cap && explored < MAX_HST_SEARCH_NODES {
        let Some(cur_ids) = queue.pop_front() else {
            break;
        };
        if !cur_ids.contains(&target) {
            continue;
        }
        explored += 1;

        let (cur_a, cur_d) = filter_by_ids(win_atoms, win_diffs, &cur_ids);
        let SatResult::Unsat(witness) = check_neighborhood_satisfiability(&cur_a, &cur_d) else {
            continue;
        };
        let Some(muc) = minimize_core_with_preference(
            &cur_a,
            &cur_d,
            &witness.witness_dense_ids,
            Some(target),
        ) else {
            continue;
        };

        if muc.dense_ids.contains(&target) {
            if !found.iter().any(|m| m.dense_ids == muc.dense_ids) {
                found.push(muc.clone());
                if found.len() >= cap {
                    break;
                }
            }
            // Branch across excluding EACH non-target peer to discover all distinct MUCs for `target`.
            for &peer in &muc.dense_ids {
                if peer == target {
                    continue;
                }
                let next: Vec<u32> = cur_ids.iter().copied().filter(|&id| id != peer).collect();
                if visited.insert(next.clone()) {
                    queue.push_back(next);
                }
            }
        } else {
            // Pre-existing conflict not containing `target`: branch across excluding EACH member
            // of the pre-existing core so a shared member (e.g. `#s1` in `{#s1, #s2}` when `{#s1, #s3}`
            // is the target MUC) is never blindly discarded!
            for &member in &muc.dense_ids {
                let next: Vec<u32> = cur_ids.iter().copied().filter(|&id| id != member).collect();
                if visited.insert(next.clone()) {
                    queue.push_back(next);
                }
            }
        }
    }
}

/// Extract multiple distinct [`MinimalUnsatCore`]s by Hitting-Set Tree search.
///
/// When `focus_dense_id` is `Some(target)`:
/// - Reserves solver capacity for `target`'s constraints first and pre-filters all other
///   constraints to `target`'s relevant subject/property + transitively connected difference
///   neighborhood (so 256+ unrelated specs never push `target` past the solver cap).
/// - Branches across every member of any pre-existing background core so shared premises
///   are never lost.
pub fn extract_mucs_for_target(
    atoms: &[TypedConstraintAtom],
    diff_edges: &[DifferenceConstraint],
    focus_dense_id: Option<u32>,
    max_cores: usize,
) -> Vec<MinimalUnsatCore> {
    let cap = max_cores.max(1);
    let mut found: Vec<MinimalUnsatCore> = Vec::new();

    if let Some(target) = focus_dense_id {
        let mut target_atoms = Vec::new();
        let mut other_atoms = Vec::new();
        for &a in atoms {
            if a.dense_id == target {
                target_atoms.push(a);
            } else {
                other_atoms.push(a);
            }
        }
        let mut target_diffs = Vec::new();
        let mut other_diffs = Vec::new();
        for &d in diff_edges {
            if d.dense_id == target {
                target_diffs.push(d);
            } else {
                other_diffs.push(d);
            }
        }

        if target_atoms.is_empty() && target_diffs.is_empty() {
            return found;
        }

        let (rel_atoms, rel_diffs, _) = select_relevant_neighborhood(
            &target_atoms,
            &target_diffs,
            &other_atoms,
            &other_diffs,
        );

        let t_a_cap = target_atoms.len().min(MAX_NEIGHBORHOOD_ATOMS);
        let t_d_cap = target_diffs.len().min(MAX_NEIGHBORHOOD_ATOMS);
        let avail_a = MAX_NEIGHBORHOOD_ATOMS - t_a_cap;
        let avail_d = MAX_NEIGHBORHOOD_ATOMS - t_d_cap;

        let atom_chunks: Vec<&[TypedConstraintAtom]> = if rel_atoms.is_empty() || avail_a == 0 {
            vec![&[]]
        } else {
            rel_atoms.chunks(avail_a).collect()
        };
        let diff_chunks: Vec<&[DifferenceConstraint]> = if rel_diffs.is_empty() || avail_d == 0 {
            vec![&[]]
        } else {
            rel_diffs.chunks(avail_d).collect()
        };

        for a_chunk in &atom_chunks {
            for d_chunk in &diff_chunks {
                if found.len() >= cap {
                    break;
                }
                let mut win_atoms = Vec::with_capacity(t_a_cap + a_chunk.len());
                win_atoms.extend_from_slice(&target_atoms[..t_a_cap]);
                win_atoms.extend_from_slice(a_chunk);

                let mut win_diffs = Vec::with_capacity(t_d_cap + d_chunk.len());
                win_diffs.extend_from_slice(&target_diffs[..t_d_cap]);
                win_diffs.extend_from_slice(d_chunk);

                search_target_mucs_in_window(&win_atoms, &win_diffs, target, cap, &mut found);
            }
        }

        return found;
    }

    // Unfocused sweep: excise each disjoint MUC to uncover independent conflicts.
    let n_atoms = atoms.len().min(MAX_NEIGHBORHOOD_ATOMS);
    let n_diffs = diff_edges.len().min(MAX_NEIGHBORHOOD_ATOMS);
    let base_atoms = &atoms[..n_atoms];
    let base_diffs = &diff_edges[..n_diffs];
    let mut working_ids = collect_all_dense_ids(base_atoms, base_diffs);

    while found.len() < cap && !working_ids.is_empty() {
        let (cur_a, cur_d) = filter_by_ids(base_atoms, base_diffs, &working_ids);
        let SatResult::Unsat(witness) = check_neighborhood_satisfiability(&cur_a, &cur_d) else {
            break;
        };
        let Some(muc) = minimize_core_with_preference(
            &cur_a,
            &cur_d,
            &witness.witness_dense_ids,
            None,
        ) else {
            break;
        };
        for &id in &muc.dense_ids {
            working_ids.retain(|&x| x != id);
        }
        found.push(muc);
    }

    found
}

/// Write-time staging classifier isolating 2-way or multi-record split contradictions
/// (and fail-closed solver-capacity overflows on the relevant connected neighborhood)
/// into [`WriteTierRoute::L0Staging`] while preserving owned incoming payloads.
pub fn route_incoming_with_muc(
    committed_atoms: &[TypedConstraintAtom],
    committed_diffs: &[DifferenceConstraint],
    incoming_dense_id: u32,
    incoming_atoms: &[TypedConstraintAtom],
    incoming_diffs: &[DifferenceConstraint],
) -> StagingClassification {
    if incoming_atoms.is_empty() && incoming_diffs.is_empty() {
        return StagingClassification {
            incoming_dense_id,
            route: WriteTierRoute::CommittedStore,
            muc: None,
            trace: None,
            capacity_exceeded: false,
            staged_atoms: Vec::new(),
            staged_diffs: Vec::new(),
        };
    }

    let norm_incoming_atoms: Vec<TypedConstraintAtom> = incoming_atoms
        .iter()
        .copied()
        .map(|mut a| {
            a.dense_id = incoming_dense_id;
            a
        })
        .collect();
    let norm_incoming_diffs: Vec<DifferenceConstraint> = incoming_diffs
        .iter()
        .copied()
        .map(|mut d| {
            d.dense_id = incoming_dense_id;
            d
        })
        .collect();

    let (rel_atoms, rel_diffs, capacity_exceeded) = select_relevant_neighborhood(
        &norm_incoming_atoms,
        &norm_incoming_diffs,
        committed_atoms,
        committed_diffs,
    );

    let mut combined_atoms = Vec::with_capacity(norm_incoming_atoms.len() + rel_atoms.len());
    combined_atoms.extend_from_slice(&norm_incoming_atoms);
    combined_atoms.extend_from_slice(&rel_atoms);

    let mut combined_diffs = Vec::with_capacity(norm_incoming_diffs.len() + rel_diffs.len());
    combined_diffs.extend_from_slice(&norm_incoming_diffs);
    combined_diffs.extend_from_slice(&rel_diffs);

    let mucs = extract_mucs_for_target(
        &combined_atoms,
        &combined_diffs,
        Some(incoming_dense_id),
        1,
    );

    if let Some(muc) = mucs.into_iter().next() {
        let trace = muc.format_trace();
        StagingClassification {
            incoming_dense_id,
            route: WriteTierRoute::L0Staging,
            muc: Some(muc),
            trace: Some(trace),
            capacity_exceeded,
            staged_atoms: norm_incoming_atoms,
            staged_diffs: norm_incoming_diffs,
        }
    } else if capacity_exceeded {
        // Relevant connected neighborhood exceeded 256 constraints without a local chunk MUC:
        // fail closed to L0Staging rather than admitting an unverified record into CommittedStore.
        StagingClassification {
            incoming_dense_id,
            route: WriteTierRoute::L0Staging,
            muc: None,
            trace: Some(format!("[CAPACITY_EXCEEDED #s{incoming_dense_id}]")),
            capacity_exceeded: true,
            staged_atoms: norm_incoming_atoms,
            staged_diffs: norm_incoming_diffs,
        }
    } else {
        StagingClassification {
            incoming_dense_id,
            route: WriteTierRoute::CommittedStore,
            muc: None,
            trace: None,
            capacity_exceeded: false,
            staged_atoms: Vec::new(),
            staged_diffs: Vec::new(),
        }
    }
}

/// Stateful write-time staging accumulator tracking committed constraints vs isolated
/// `L0Staging` records (including their full quarantined constraint payloads) across
/// sequential multi-record ingestion streams.
#[derive(Clone, Debug, Default)]
pub struct MucStagingGate {
    pub committed_atoms: Vec<TypedConstraintAtom>,
    pub committed_diffs: Vec<DifferenceConstraint>,
    pub staged_records: Vec<StagingClassification>,
}

impl MucStagingGate {
    pub fn new() -> Self {
        Self::default()
    }

    /// Look up a quarantined `L0Staging` record (and its preserved `staged_atoms` / `staged_diffs`)
    /// by `incoming_dense_id`.
    pub fn get_staged_record(&self, dense_id: u32) -> Option<&StagingClassification> {
        self.staged_records
            .iter()
            .find(|r| r.incoming_dense_id == dense_id)
    }

    /// Route an incoming record: commits its constraints if consistent and completely verified,
    /// or isolates it into `staged_records` (`L0Staging`) with owned payloads and proof trace.
    pub fn ingest_record(
        &mut self,
        incoming_dense_id: u32,
        incoming_atoms: &[TypedConstraintAtom],
        incoming_diffs: &[DifferenceConstraint],
    ) -> StagingClassification {
        let decision = route_incoming_with_muc(
            &self.committed_atoms,
            &self.committed_diffs,
            incoming_dense_id,
            incoming_atoms,
            incoming_diffs,
        );
        match decision.route {
            WriteTierRoute::CommittedStore => {
                for mut a in incoming_atoms.iter().copied() {
                    a.dense_id = incoming_dense_id;
                    self.committed_atoms.push(a);
                }
                for mut d in incoming_diffs.iter().copied() {
                    d.dense_id = incoming_dense_id;
                    self.committed_diffs.push(d);
                }
            }
            WriteTierRoute::L0Staging => {
                self.staged_records.push(decision.clone());
            }
        }
        decision
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::code::constraint_atoms::{
        compile_batch_constraint_atoms, compile_constraint_atoms, ConstraintOp, UnitDimension,
        VALID_DAY_MAX, VALID_DAY_MIN,
    };

    #[test]
    fn muc_extraction_drops_decoys_and_verifies_exact_minimality() {
        let atoms = compile_batch_constraint_atoms(&[
            (1, "Motor.rpm <= 6000"),
            (2, "Motor.rpm >= 1000"),
            (14, "ValveA.pressure <= 14.0 MPa (from 2026-01 to 2026-06)"),
            (55, "Sensor.temp <= 85 °C"),
            (88, "ValveA.pressure >= 14_820 kPa (from 2026-05 to 2026-12)"),
        ]);
        let muc = extract_minimal_unsat_core(&atoms, &[]).expect("must extract MUC");
        assert!(muc.verified_minimal);
        assert_eq!(muc.dense_ids, vec![14, 88]);
        assert_eq!(muc.format_trace(), "[UNSAT #s14 vs #s88]");
    }

    #[test]
    fn split_4record_negative_cycle_isolates_final_completing_record_and_retains_payload() {
        let mut gate = MucStagingGate::new();

        let r10 = gate.ingest_record(10, &[], &[DifferenceConstraint::unbounded(10, 1, 2, -10.0)]);
        assert_eq!(r10.route, WriteTierRoute::CommittedStore);

        let r20 = gate.ingest_record(20, &[], &[DifferenceConstraint::unbounded(20, 2, 3, -10.0)]);
        assert_eq!(r20.route, WriteTierRoute::CommittedStore);

        let r50 = gate.ingest_record(
            50,
            &compile_constraint_atoms(50, "Aux.limit <= 512 MiB"),
            &[DifferenceConstraint::unbounded(50, 9, 8, 100.0)],
        );
        assert_eq!(r50.route, WriteTierRoute::CommittedStore);

        let r30 = gate.ingest_record(30, &[], &[DifferenceConstraint::unbounded(30, 3, 4, -10.0)]);
        assert_eq!(r30.route, WriteTierRoute::CommittedStore);

        // Pass temporary slice inside inner block so temporary lifetime ends immediately.
        let r40 = {
            let tmp_atoms = compile_constraint_atoms(40, "Aux.tag == 7");
            let tmp_diffs = [DifferenceConstraint::unbounded(40, 4, 1, 25.0)];
            gate.ingest_record(40, &tmp_atoms, &tmp_diffs)
        };
        assert_eq!(r40.route, WriteTierRoute::L0Staging);
        let muc = r40.muc.expect("must attach MUC");
        assert!(muc.verified_minimal);
        assert_eq!(muc.dense_ids, vec![10, 20, 30, 40]);
        assert_eq!(
            r40.trace.as_deref(),
            Some("[UNSAT #s10 vs #s20 vs #s30 vs #s40]")
        );

        // PR #51 Comment 2: Full quarantined payload is retrievable from gate after temporary drop!
        let stored = gate.get_staged_record(40).expect("must retain staged record 40");
        assert_eq!(stored.staged_atoms.len(), 1);
        assert_eq!(stored.staged_atoms[0].dense_id, 40);
        assert_eq!(
            stored.staged_diffs,
            vec![DifferenceConstraint::unbounded(40, 4, 1, 25.0)]
        );

        assert!(
            check_neighborhood_satisfiability(&gate.committed_atoms, &gate.committed_diffs)
                .is_sat()
        );
    }

    #[test]
    fn relevant_filtering_catches_257th_conflict_and_fails_closed_when_component_exceeds_cap() {
        // PR #51 Comment 1: 255 unrelated decoys + 256th `Reactor.pressure <= 10 Pa`,
        // followed by 257th conflicting `Reactor.pressure >= 20 Pa`.
        let mut gate = MucStagingGate::new();
        for i in 1..=255u32 {
            let stmt = format!("Decoy{i}.val <= 100 Pa");
            let atoms = compile_constraint_atoms(i, &stmt);
            assert_eq!(
                gate.ingest_record(i, &atoms, &[]).route,
                WriteTierRoute::CommittedStore
            );
        }
        let a256 = compile_constraint_atoms(256, "Reactor.pressure <= 10 Pa");
        assert_eq!(
            gate.ingest_record(256, &a256, &[]).route,
            WriteTierRoute::CommittedStore
        );

        let a257 = compile_constraint_atoms(257, "Reactor.pressure >= 20 Pa");
        let d257 = gate.ingest_record(257, &a257, &[]);
        assert_eq!(d257.route, WriteTierRoute::L0Staging);
        assert!(!d257.capacity_exceeded);
        assert_eq!(d257.trace.as_deref(), Some("[UNSAT #s256 vs #s257]"));

        // Fail-closed test when a SINGLE connected component exceeds 256 difference edges without local clash.
        let mut chain_gate = MucStagingGate::new();
        for i in 1..=256u32 {
            let dc = DifferenceConstraint::unbounded(i, i, i + 1, 10.0);
            assert_eq!(
                chain_gate.ingest_record(i, &[], &[dc]).route,
                WriteTierRoute::CommittedStore
            );
        }
        // 257th connected edge brings connected component to 257 > 256 -> must fail closed to L0Staging!
        let dc257 = DifferenceConstraint::unbounded(257, 257, 258, 10.0);
        let d_cap = chain_gate.ingest_record(257, &[], &[dc257]);
        assert_eq!(d_cap.route, WriteTierRoute::L0Staging);
        assert!(d_cap.capacity_exceeded);
        assert_eq!(chain_gate.committed_diffs.len(), 256);
    }

    #[test]
    fn targeted_hst_branching_finds_muc_sharing_member_with_preexisting_conflict() {
        // PR #51 Comment 3: pre-existing `#s1: A.x <= 10`, `#s2: A.x >= 20`, incoming `#s3: A.x >= 30`.
        // Initial witness `{#s1, #s2}` omits `#s3`, and `#s1` is needed for `{#s1, #s3}`!
        let committed = compile_batch_constraint_atoms(&[(1, "A.x <= 10"), (2, "A.x >= 20")]);
        let incoming = compile_constraint_atoms(3, "A.x >= 30");

        let decision = route_incoming_with_muc(&committed, &[], 3, &incoming, &[]);
        assert_eq!(decision.route, WriteTierRoute::L0Staging);
        assert_eq!(decision.trace.as_deref(), Some("[UNSAT #s1 vs #s3]"));

        // Multi-MUC enumeration sharing `#s1`: `{1, 2, 99}` and `{1, 3, 99}`.
        let shared = [
            TypedConstraintAtom::new(
                1,
                100,
                0,
                ConstraintOp::Ge,
                UnitDimension::Dimensionless,
                10.0,
                f32::INFINITY,
                VALID_DAY_MIN,
                VALID_DAY_MAX,
            ),
            TypedConstraintAtom::new(
                99,
                200,
                0,
                ConstraintOp::Le,
                UnitDimension::Dimensionless,
                f32::NEG_INFINITY,
                25.0,
                VALID_DAY_MIN,
                VALID_DAY_MAX,
            ),
        ];
        let diffs = [
            DifferenceConstraint::unbounded(2, 100, 200, -20.0), // x200 - x100 >= 20
            DifferenceConstraint::unbounded(3, 100, 200, -30.0), // x200 - x100 >= 30
        ];
        let mucs = extract_mucs_for_target(&shared, &diffs, Some(99), 4);
        assert_eq!(mucs.len(), 2);
        assert!(mucs.iter().any(|m| m.dense_ids == vec![1, 2, 99]));
        assert!(mucs.iter().any(|m| m.dense_ids == vec![1, 3, 99]));
    }
}
