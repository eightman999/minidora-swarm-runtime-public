//! Phase 9 (`#40`): Babelea Sigma JSON-RPC methods, `SigmaFeatureToggles`,
//! and optional `Babelea-Minidora` L3 `AssociativeCoprocessor` integration trait.
//!
//! Preserves 100% compatibility with the 16 existing MCP tools in `src/serve.rs`
//! and enforces strict bound-directory path confinement (including symlink rejection
//! on both explicit and default sidecar paths) plus atomic `.bproof` writes.

use super::bproof::{
    check_fact_bitemporal_window, hex_decode, hex_decode_32, hex_encode, hex_encode_32,
    lookup_engine_fact_span, verify_bproof_offline, BproofCertificate, BproofIssueParams,
    BproofSpanInput, BproofVerifyContext, BsrcMerkleTree, BPROOF_HEADER_BYTES, BPROOF_PAGE_SIZE,
    BPROOF_SPAN_BYTES, TRUST_TIER_L1_CORROBORATED, TRUST_TIER_L3_SOVEREIGN,
};
use super::{
    current_utc_day, normalize_for_compare, obj, parse_fact_id_val, parse_optional_day_arg,
    str_list, tool_schema, JsonVal, MAX_BUDGET_TOKENS, MAX_TOP_K,
};
use crate::bpack::BsrcStore;
use crate::fact::FactId;
use crate::overlay::OverlayEngine;
use crate::tokenizer::Tokenizer;
use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};

/// Reference L3-resident memory footprint (`7.55 MiB`) of `Babelea-Minidora`.
pub const MINIDORA_L3_FOOTPRINT_BYTES: usize = 7_916_748;

/// Default deterministic seed for `babelea_sigma_bench` when `seed` is omitted.
pub const DEFAULT_SIGMA_BENCH_SEED: u64 = 0x516A_2026;

/// Maximum batch size for `spans`, `fact_ids`, `revoked_fact_ids`, and `live_trust_tiers` in RPC calls.
pub const MAX_RPC_PROOF_BATCH: usize = 4096;

const BSRC_FILE_MAGIC: [u8; 8] = *b"BSRC\x00\x01\x00\x00";

// ---------------------------------------------------------------------------
// Optional Babelea-Minidora L3 AssociativeCoprocessor trait
// ---------------------------------------------------------------------------

/// One associative seed hint suggested by an attached [`AssociativeCoprocessor`].
#[derive(Clone, Debug, PartialEq)]
pub struct AssociativeSeedHint {
    pub surface: String,
    pub boost_weight: f64,
    pub surprise_score: f64,
}

/// Pluggable hook for an L3-resident associative memory coprocessor (such as
/// `Babelea-Minidora` 7.55 MiB zero-dependency associative memory) providing
/// sub-microsecond seed hints and surprise scoring without coupling core crates.
pub trait AssociativeCoprocessor: Send + Sync {
    /// Human-readable coprocessor identifier (e.g. `"null"` or `"babelea-minidora-l3"`).
    fn name(&self) -> &'static str;

    /// Whether an active associative memory instance is attached.
    fn is_attached(&self) -> bool;

    /// Resident memory footprint in bytes (`0` for [`NullCoprocessor`]).
    fn resident_bytes(&self) -> usize;

    /// Suggest up to `max_hints` associative anchor phrases for `query`.
    fn suggest_seeds(&self, query: &str, max_hints: usize) -> Vec<AssociativeSeedHint>;

    /// Compute an associative surprise score in `[0.0, 1.0]` for `span_text`.
    fn score_surprise(&self, span_text: &str) -> f64;

    /// Optional plastic feedback hook after an accepted retrieval turn.
    fn observe_feedback(&mut self, _query: &str, _accepted_spans: &[String]) {}
}

/// Zero-overhead default when no external `Babelea-Minidora` L3 coprocessor is attached.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct NullCoprocessor;

impl AssociativeCoprocessor for NullCoprocessor {
    #[inline]
    fn name(&self) -> &'static str {
        "null"
    }

    #[inline]
    fn is_attached(&self) -> bool {
        false
    }

    #[inline]
    fn resident_bytes(&self) -> usize {
        0
    }

    #[inline]
    fn suggest_seeds(&self, _query: &str, _max_hints: usize) -> Vec<AssociativeSeedHint> {
        Vec::new()
    }

    #[inline]
    fn score_surprise(&self, _span_text: &str) -> f64 {
        0.0
    }
}

/// Deterministic in-memory L3 associative adapter modeling `Babelea-Minidora`
/// cue-to-seed associations and novelty/surprise scoring for embedded harnesses.
#[derive(Clone, Debug)]
pub struct L3AssociativeAdapter {
    associations: BTreeMap<String, Vec<AssociativeSeedHint>>,
    familiar_terms: BTreeMap<String, f64>,
    footprint_bytes: usize,
}

impl Default for L3AssociativeAdapter {
    fn default() -> Self {
        Self::new(MINIDORA_L3_FOOTPRINT_BYTES)
    }
}

impl L3AssociativeAdapter {
    pub fn new(footprint_bytes: usize) -> Self {
        Self {
            associations: BTreeMap::new(),
            familiar_terms: BTreeMap::new(),
            footprint_bytes,
        }
    }

    pub fn register_association(
        &mut self,
        cue: &str,
        seed_surface: &str,
        boost_weight: f64,
        surprise_score: f64,
    ) {
        let key = cue.trim().to_ascii_lowercase();
        if key.is_empty() || seed_surface.trim().is_empty() {
            return;
        }
        self.associations
            .entry(key)
            .or_default()
            .push(AssociativeSeedHint {
                surface: seed_surface.trim().to_string(),
                boost_weight: boost_weight.clamp(0.0, 16.0),
                surprise_score: surprise_score.clamp(0.0, 1.0),
            });
    }

    pub fn register_familiarity(&mut self, token: &str, familiarity: f64) {
        let key = token.trim().to_ascii_lowercase();
        if !key.is_empty() {
            self.familiar_terms
                .insert(key, familiarity.clamp(0.0, 1.0));
        }
    }
}

impl AssociativeCoprocessor for L3AssociativeAdapter {
    fn name(&self) -> &'static str {
        "babelea-minidora-l3"
    }

    fn is_attached(&self) -> bool {
        true
    }

    fn resident_bytes(&self) -> usize {
        self.footprint_bytes
    }

    fn suggest_seeds(&self, query: &str, max_hints: usize) -> Vec<AssociativeSeedHint> {
        if max_hints == 0 {
            return Vec::new();
        }
        let lowered = query.to_ascii_lowercase();
        let mut out = Vec::new();
        for (cue, hints) in &self.associations {
            if lowered.contains(cue.as_str()) {
                for h in hints {
                    if !out
                        .iter()
                        .any(|existing: &AssociativeSeedHint| existing.surface == h.surface)
                    {
                        out.push(h.clone());
                        if out.len() >= max_hints {
                            return out;
                        }
                    }
                }
            }
        }
        out
    }

    fn score_surprise(&self, span_text: &str) -> f64 {
        let mut total = 0usize;
        let mut novel_sum = 0.0f64;
        for word in span_text.split(|c: char| !c.is_alphanumeric()) {
            if word.len() < 3 {
                continue;
            }
            total += 1;
            let fam = self
                .familiar_terms
                .get(&word.to_ascii_lowercase())
                .copied()
                .unwrap_or(0.15);
            novel_sum += 1.0 - fam;
        }
        if total == 0 {
            0.0
        } else {
            (novel_sum / (total as f64)).clamp(0.0, 1.0)
        }
    }

    fn observe_feedback(&mut self, _query: &str, accepted_spans: &[String]) {
        for sp in accepted_spans {
            for word in sp.split(|c: char| !c.is_alphanumeric()) {
                if word.len() >= 3 {
                    let entry = self
                        .familiar_terms
                        .entry(word.to_ascii_lowercase())
                        .or_insert(0.3);
                    *entry = (*entry + 0.2).min(1.0);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Runtime SigmaFeatureToggles (JSON & environment parsing)
// ---------------------------------------------------------------------------

/// Per-feature runtime enable/disable toggles for Babelea Sigma capabilities.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SigmaFeatureToggles {
    pub bproof_verifier: bool,
    pub associative_coprocessor: bool,
    pub conformal_packing: bool,
    pub unsat_gate: bool,
    pub vocab_mask: bool,
    pub epistemic_git: bool,
    pub benchmark_suite: bool,
}

impl Default for SigmaFeatureToggles {
    fn default() -> Self {
        Self {
            bproof_verifier: true,
            associative_coprocessor: true,
            conformal_packing: true,
            unsat_gate: true,
            vocab_mask: true,
            epistemic_git: true,
            benchmark_suite: true,
        }
    }
}

fn parse_env_bool(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" | "enabled" => Some(true),
        "0" | "false" | "no" | "off" | "disabled" => Some(false),
        _ => None,
    }
}

impl SigmaFeatureToggles {
    /// Parse feature toggles from process environment variables (`BABELEA_SIGMA_*`),
    /// defaulting each unspecified flag to `true`.
    pub fn from_env() -> Self {
        let keys = [
            "BABELEA_SIGMA_BPROOF",
            "BABELEA_SIGMA_COPROCESSOR",
            "BABELEA_SIGMA_CONFORMAL",
            "BABELEA_SIGMA_UNSAT",
            "BABELEA_SIGMA_VOCAB_MASK",
            "BABELEA_SIGMA_EPISTEMIC_GIT",
            "BABELEA_SIGMA_BENCH",
        ];
        let mut owned = Vec::new();
        for k in keys {
            if let Ok(v) = std::env::var(k) {
                owned.push((k, v));
            }
        }
        Self::from_env_pairs(owned.iter().map(|(k, v)| (*k, v.as_str())))
    }

    /// Pure deterministic parser over `(ENV_KEY, ENV_VALUE)` pairs.
    pub fn from_env_pairs<'a, I>(pairs: I) -> Self
    where
        I: IntoIterator<Item = (&'a str, &'a str)>,
    {
        let mut t = Self::default();
        for (k, v) in pairs {
            let Some(flag) = parse_env_bool(v) else {
                continue;
            };
            match k {
                "BABELEA_SIGMA_BPROOF" => t.bproof_verifier = flag,
                "BABELEA_SIGMA_COPROCESSOR" => t.associative_coprocessor = flag,
                "BABELEA_SIGMA_CONFORMAL" => t.conformal_packing = flag,
                "BABELEA_SIGMA_UNSAT" => t.unsat_gate = flag,
                "BABELEA_SIGMA_VOCAB_MASK" => t.vocab_mask = flag,
                "BABELEA_SIGMA_EPISTEMIC_GIT" => t.epistemic_git = flag,
                "BABELEA_SIGMA_BENCH" => t.benchmark_suite = flag,
                _ => {}
            }
        }
        t
    }

    /// Parse feature toggles from a [`JsonVal`] object, inheriting unspecified fields from `Self::default()`.
    pub fn from_json(val: &JsonVal) -> Result<Self, String> {
        Self::default().with_json_overrides(Some(val))
    }

    /// Return a copy of `self` with boolean overrides applied from an optional JSON object.
    pub fn with_json_overrides(&self, val: Option<&JsonVal>) -> Result<Self, String> {
        let Some(v) = val else {
            return Ok(*self);
        };
        if matches!(v, JsonVal::Null) {
            return Ok(*self);
        }
        let Some(map) = v.as_obj() else {
            return Err("expected JSON object for feature toggles".to_string());
        };
        let mut out = *self;
        for (k, raw_v) in map {
            let b = raw_v
                .as_bool()
                .ok_or_else(|| format!("feature toggle '{k}' must be a boolean"))?;
            match k.as_str() {
                "bproof_verifier" => out.bproof_verifier = b,
                "associative_coprocessor" => out.associative_coprocessor = b,
                "conformal_packing" => out.conformal_packing = b,
                "unsat_gate" => out.unsat_gate = b,
                "vocab_mask" => out.vocab_mask = b,
                "epistemic_git" => out.epistemic_git = b,
                "benchmark_suite" => out.benchmark_suite = b,
                unknown => return Err(format!("unknown Sigma feature toggle '{unknown}'")),
            }
        }
        Ok(out)
    }

    pub fn to_json(&self) -> JsonVal {
        obj(vec![
            ("bproof_verifier", JsonVal::Bool(self.bproof_verifier)),
            (
                "associative_coprocessor",
                JsonVal::Bool(self.associative_coprocessor),
            ),
            ("conformal_packing", JsonVal::Bool(self.conformal_packing)),
            ("unsat_gate", JsonVal::Bool(self.unsat_gate)),
            ("vocab_mask", JsonVal::Bool(self.vocab_mask)),
            ("epistemic_git", JsonVal::Bool(self.epistemic_git)),
            ("benchmark_suite", JsonVal::Bool(self.benchmark_suite)),
        ])
    }
}

// ---------------------------------------------------------------------------
// Bound-directory path confinement helpers
// ---------------------------------------------------------------------------

fn contains_traversal_or_nul(raw: &str) -> bool {
    if raw.is_empty() || raw.contains('\0') {
        return true;
    }
    Path::new(raw)
        .components()
        .any(|c| matches!(c, Component::ParentDir))
}

/// Resolve a requested sidecar path (`bsrc_path` or `proof_path`), strictly confining
/// all filesystem reads/writes to the canonical parent directory of the engine's bound `.bpack`,
/// rejecting symlink sidecars (both live and dangling), and enforcing `expected_ext`.
pub fn resolve_bound_sidecar_path(
    engine: &OverlayEngine,
    raw_path: &str,
    field_name: &str,
    expected_ext: &str,
) -> Result<PathBuf, String> {
    let trimmed = raw_path.trim();
    if contains_traversal_or_nul(trimmed) {
        return Err(format!(
            "refusing '{field_name}': path traversal or empty path is forbidden"
        ));
    }
    let Some(bound_bpack) = engine.bpack_path() else {
        return Err(format!(
            "server is not bound to a .bpack path; refusing unbound '{field_name}' filesystem access"
        ));
    };
    let Some(bound_parent) = bound_bpack.parent() else {
        return Err("bound .bpack path has no parent directory".to_string());
    };
    let bound_dir = normalize_for_compare(bound_parent)
        .ok_or_else(|| "unable to canonicalize server bound directory".to_string())?;

    let candidate = if Path::new(trimmed).is_absolute() {
        PathBuf::from(trimmed)
    } else {
        bound_dir.join(trimmed)
    };
    if let Ok(sym_meta) = std::fs::symlink_metadata(&candidate) {
        if sym_meta.file_type().is_symlink() {
            return Err(format!(
                "refusing '{field_name}': symlink sidecar paths are forbidden"
            ));
        }
    }

    let normalized = normalize_for_compare(&candidate)
        .ok_or_else(|| format!("refusing '{field_name}': unable to normalize target path"))?;

    if normalized.parent() != Some(bound_dir.as_path()) {
        return Err(format!(
            "refusing '{field_name}' outside server's bound directory ({})",
            bound_dir.display()
        ));
    }
    if let Ok(norm_meta) = std::fs::symlink_metadata(&normalized) {
        if norm_meta.file_type().is_symlink() {
            return Err(format!(
                "refusing '{field_name}': symlink sidecar paths are forbidden"
            ));
        }
    }
    let ext_ok = normalized
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case(expected_ext));
    if !ext_ok {
        return Err(format!(
            "refusing '{field_name}': expected '.{expected_ext}' sidecar extension"
        ));
    }
    Ok(normalized)
}

fn decode_bsrc_file_bytes(raw_bytes: Vec<u8>, label: &str) -> Result<Vec<u8>, String> {
    if raw_bytes.len() >= BSRC_FILE_MAGIC.len() && raw_bytes[..8] == BSRC_FILE_MAGIC {
        let store =
            BsrcStore::from_bytes(raw_bytes).map_err(|e| format!("corrupt {label} .bsrc: {e}"))?;
        return Ok(store.as_str().as_bytes().to_vec());
    }
    Ok(raw_bytes)
}

fn load_bsrc_bytes_from_args(engine: &OverlayEngine, args: &JsonVal) -> Result<Vec<u8>, String> {
    if let Some(txt_val) = args.get("bsrc_text") {
        if !matches!(txt_val, JsonVal::Null) {
            let txt = txt_val
                .as_str()
                .ok_or_else(|| "field 'bsrc_text' must be a string".to_string())?;
            return Ok(txt.as_bytes().to_vec());
        }
    }
    if let Some(hex_val) = args.get("bsrc_hex") {
        if !matches!(hex_val, JsonVal::Null) {
            let hex_s = hex_val
                .as_str()
                .ok_or_else(|| "field 'bsrc_hex' must be a hex string".to_string())?;
            return hex_decode(hex_s).map_err(|e| format!("invalid 'bsrc_hex': {e}"));
        }
    }
    if let Some(raw_p) = args.get("bsrc_path") {
        if !matches!(raw_p, JsonVal::Null) {
            let Some(p_str) = raw_p.as_str() else {
                return Err("field 'bsrc_path' must be a string".to_string());
            };
            let path = resolve_bound_sidecar_path(engine, p_str, "bsrc_path", "bsrc")?;
            let raw_bytes =
                std::fs::read(&path).map_err(|e| format!("failed to read bound .bsrc: {e}"))?;
            return decode_bsrc_file_bytes(raw_bytes, "bound");
        }
    }
    // SEC_0001: Confine & canonicalize even the default sibling `<bound_stem>.bsrc` against
    // the bound directory so a symlinked default `<pack>.bsrc` can never escape the workspace.
    if let Some(bound_bpack) = engine.bpack_path() {
        let default_bsrc = bound_bpack.with_extension("bsrc");
        if let Ok(sym_meta) = std::fs::symlink_metadata(&default_bsrc) {
            if sym_meta.file_type().is_symlink() {
                return Err(
                    "refusing default sibling .bsrc: symlink sidecar paths are forbidden"
                        .to_string(),
                );
            }
            let Some(fname) = default_bsrc.file_name().and_then(|n| n.to_str()) else {
                return Err("invalid default sibling .bsrc filename".to_string());
            };
            let confined_path =
                resolve_bound_sidecar_path(engine, fname, "default_bsrc_path", "bsrc")?;
            if confined_path.is_file() {
                let raw_bytes = std::fs::read(&confined_path)
                    .map_err(|e| format!("failed to read sibling .bsrc: {e}"))?;
                return decode_bsrc_file_bytes(raw_bytes, "sibling");
            }
        }
    }
    Err("missing .bsrc payload: provide 'bsrc_text', 'bsrc_hex', or a bound 'bsrc_path'".to_string())
}

fn parse_u8_field(args: &JsonVal, field: &str, default: u8) -> Result<u8, String> {
    let Some(v) = args.get(field) else {
        return Ok(default);
    };
    if matches!(v, JsonVal::Null) {
        return Ok(default);
    }
    let Some(u) = v.as_u64() else {
        return Err(format!("invalid '{field}': expected integer in 0..=255"));
    };
    u8::try_from(u).map_err(|_| format!("invalid '{field}': value {u} exceeds 0..=255"))
}

fn parse_trust_tier_field(args: &JsonVal, field: &str, default: u8) -> Result<u8, String> {
    let tier = parse_u8_field(args, field, default)?;
    if tier > TRUST_TIER_L3_SOVEREIGN {
        return Err(format!(
            "invalid '{field}': trust tier {tier} exceeds valid Biba range 0..={TRUST_TIER_L3_SOVEREIGN}"
        ));
    }
    Ok(tier)
}

fn parse_bool_field(args: &JsonVal, field: &str, default: bool) -> Result<bool, String> {
    let Some(v) = args.get(field) else {
        return Ok(default);
    };
    if matches!(v, JsonVal::Null) {
        return Ok(default);
    }
    v.as_bool()
        .ok_or_else(|| format!("invalid '{field}': expected boolean"))
}

// ---------------------------------------------------------------------------
// Sigma MCP tool schemas & method routing
// ---------------------------------------------------------------------------

/// Return JSON-RPC / MCP tool schemas for the 4 Phase 9 Sigma methods.
pub fn sigma_tool_schemas() -> Vec<JsonVal> {
    vec![
        tool_schema(
            "babelea_issue_proof",
            "Issue a 64-byte BproofCertificate sealing .bsrc 4KiB page Merkle inclusion proofs, manifest generation, bitemporal as_of_day, Biba trust tiers, and UNSAT status.",
            vec![
                ("bsrc_text", "string", "Inline UTF-8 verbatim .bsrc source text."),
                ("bsrc_path", "string", "Optional .bsrc filename inside the server's bound .bpack directory."),
                ("query", "string", "Optional query to retrieve and seal matching live .bsrc-backed facts."),
                ("fact_ids", "array", "Optional non-empty list of 64-bit decimal FactId strings to seal (max 4096)."),
                ("as_of_day", "integer", "Optional Unix day anchor (defaults to current UTC day)."),
                ("min_trust_tier", "integer", "Minimum Biba trust tier (0..=4, default 2 = L1)."),
                ("default_span_trust_tier", "integer", "Default span trust tier when sealing fact_ids/query hits (0..=4, default 2 = L1)."),
                ("modality", "integer", "Modality tag (0..=255, default 0)."),
                ("conformal_alpha_q8", "integer", "Conformal risk alpha in Q0.8 (0..=255, default 13)."),
                ("unsat_checked", "boolean", "Whether MUC/constraint UNSAT gate passed (default true)."),
            ],
            &[],
        ),
        tool_schema(
            "babelea_verify_proof",
            "Verify a 64-byte BproofCertificate offline against .bsrc bytes, bound OverlayEngine tombstones and span bindings, Biba trust-tier floors, and bitemporal policy.",
            vec![
                ("certificate_hex", "string", "Hex-encoded BproofCertificate wire bytes."),
                ("proof_path", "string", "Optional .bproof filename inside the server's bound .bpack directory."),
                ("bsrc_text", "string", "Inline UTF-8 verbatim .bsrc source text."),
                ("bsrc_path", "string", "Optional .bsrc filename inside the server's bound .bpack directory."),
                ("expected_merkle_root_hex", "string", "Optional 64-char hex expected 256-bit Merkle root."),
                ("expected_commitment_hex", "string", "Optional 64-char hex expected 256-bit envelope commitment digest."),
                ("expected_manifest_gen", "integer", "Optional expected manifest generation."),
                ("required_as_of_day", "integer", "Optional required bitemporal Unix day."),
                ("required_min_trust_tier", "integer", "Minimum required Biba trust tier (0..=4, default 0)."),
                ("require_unsat_checked", "boolean", "Require authenticated unsat_checked == 1 (default false)."),
                ("check_engine_liveness", "boolean", "Check live tombstone/supersession/span-binding state in resident OverlayEngine (default true)."),
                ("full_source_audit", "boolean", "Audit all 4KiB pages of .bsrc (default true; set false for O(k log N) page-inclusion mode)."),
            ],
            &[],
        ),
        tool_schema(
            "babelea_sigma_capabilities",
            "Inspect Babelea Sigma protocol capabilities, active SigmaFeatureToggles, bound path confinement state, and attached AssociativeCoprocessor metadata.",
            vec![
                ("probe_query", "string", "Optional query string to probe AssociativeCoprocessor seed hints and surprise scoring."),
            ],
            &[],
        ),
        tool_schema(
            "babelea_sigma_bench",
            "Run deterministic zero-GPU, zero-network Babelea Sigma evaluation benchmark and return structured JSON scores plus a Markdown report table.",
            vec![
                ("seed", "integer", "Deterministic PRNG seed (default 1365909542 / 0x516A2026)."),
            ],
            &[],
        ),
    ]
}

/// Whether `method` names one of the Phase 9 Sigma JSON-RPC / MCP methods.
pub fn is_sigma_rpc_method(method: &str) -> bool {
    matches!(
        method,
        "babelea_verify_proof"
            | "babelea/verify_proof"
            | "babelea_issue_proof"
            | "babelea/issue_proof"
            | "babelea_sigma_capabilities"
            | "babelea/sigma_capabilities"
            | "babelea_sigma_bench"
            | "babelea/sigma_bench"
    )
}

/// Dispatch helper used by `src/serve.rs` fallback routing (`None` if `method` is not a Sigma method).
pub fn try_dispatch_sigma_tool<T: Tokenizer>(
    engine: &mut OverlayEngine,
    tokenizer: &T,
    method: &str,
    args: &JsonVal,
) -> Option<Result<JsonVal, String>> {
    if !is_sigma_rpc_method(method) {
        return None;
    }
    Some(handle_sigma_rpc_method(engine, tokenizer, method, args))
}

/// Handle a Phase 9 Sigma JSON-RPC method using process-env [`SigmaFeatureToggles`]
/// and the zero-overhead [`NullCoprocessor`] default.
pub fn handle_sigma_rpc_method<T: Tokenizer>(
    engine: &mut OverlayEngine,
    tokenizer: &T,
    method: &str,
    args: &JsonVal,
) -> Result<JsonVal, String> {
    let toggles = SigmaFeatureToggles::from_env();
    let null_coproc = NullCoprocessor;
    handle_sigma_rpc_method_with(engine, tokenizer, &null_coproc, &toggles, method, args)
}

/// Handle a Phase 9 Sigma JSON-RPC method with an explicit [`AssociativeCoprocessor`]
/// and [`SigmaFeatureToggles`].
pub fn handle_sigma_rpc_method_with<T: Tokenizer, C: AssociativeCoprocessor>(
    engine: &mut OverlayEngine,
    tokenizer: &T,
    coprocessor: &C,
    base_toggles: &SigmaFeatureToggles,
    method: &str,
    args: &JsonVal,
) -> Result<JsonVal, String> {
    let effective_toggles = base_toggles.with_json_overrides(args.get("toggles"))?;

    match method {
        "babelea_issue_proof" | "babelea/issue_proof" => {
            if !effective_toggles.bproof_verifier {
                return Err(
                    "Sigma feature 'bproof_verifier' is disabled by feature toggles".to_string(),
                );
            }
            let bsrc_bytes = load_bsrc_bytes_from_args(engine, args)?;
            let tree = BsrcMerkleTree::build(&bsrc_bytes);

            let day64 =
                parse_optional_day_arg(args, "as_of_day")?.unwrap_or_else(current_utc_day);
            let as_of_day = i32::try_from(day64)
                .map_err(|_| format!("'as_of_day' {day64} exceeds i32 bounds"))?;
            let min_trust_tier =
                parse_trust_tier_field(args, "min_trust_tier", TRUST_TIER_L1_CORROBORATED)?;
            let default_span_tier =
                parse_trust_tier_field(args, "default_span_trust_tier", min_trust_tier)?;
            let modality = parse_u8_field(args, "modality", 0)?;
            let conformal_alpha_q8 = if effective_toggles.conformal_packing {
                parse_u8_field(args, "conformal_alpha_q8", 13)?
            } else {
                0
            };
            let unsat_checked = if effective_toggles.unsat_gate {
                parse_bool_field(args, "unsat_checked", true)?
            } else {
                false
            };
            let manifest_gen = match args.get("manifest_gen") {
                None | Some(JsonVal::Null) => engine.manifest_generation(),
                Some(v) => v
                    .as_u64()
                    .ok_or_else(|| "invalid 'manifest_gen': expected unsigned integer".to_string())?,
            };
            let bind_engine_spans = parse_bool_field(args, "check_engine_liveness", true)?;

            let params = BproofIssueParams {
                manifest_gen,
                as_of_day,
                modality,
                conformal_alpha_q8,
                min_trust_tier,
                unsat_checked,
            };

            let mut coproc_hints_used: Vec<String> = Vec::new();
            let cert = if let Some(spans_val) =
                args.get("spans").filter(|v| !matches!(v, JsonVal::Null))
            {
                let spans_arr = spans_val
                    .as_arr()
                    .ok_or_else(|| "field 'spans' must be an array".to_string())?;
                if spans_arr.is_empty() {
                    return Err("field 'spans' must not be empty".to_string());
                }
                if spans_arr.len() > MAX_RPC_PROOF_BATCH {
                    return Err(format!(
                        "'spans' length {} exceeds maximum batch size {MAX_RPC_PROOF_BATCH}",
                        spans_arr.len()
                    ));
                }
                let mut inputs = Vec::with_capacity(spans_arr.len());
                for item in spans_arr {
                    let fid_val = item
                        .get("fact_id")
                        .ok_or_else(|| "each span entry requires 'fact_id'".to_string())?;
                    let fact_id = parse_fact_id_val(fid_val, "fact_id")?;
                    let byte_start = item
                        .get("byte_start")
                        .and_then(JsonVal::as_usize)
                        .ok_or_else(|| "each span entry requires integer 'byte_start'".to_string())?;
                    let byte_len = item
                        .get("byte_len")
                        .and_then(JsonVal::as_usize)
                        .ok_or_else(|| "each span entry requires integer 'byte_len'".to_string())?;
                    if byte_len == 0 {
                        return Err(format!(
                            "span for fact_id {fact_id} has zero 'byte_len'; empty spans are forbidden"
                        ));
                    }
                    let trust_tier =
                        parse_trust_tier_field(item, "trust_tier", default_span_tier)?;
                    if bind_engine_spans {
                        if !engine.is_fact_alive(fact_id) {
                            return Err(format!(
                                "fact_id {fact_id} not found or already revoked in engine"
                            ));
                        }
                        let (eng_s, eng_e) =
                            lookup_engine_fact_span(engine, fact_id).ok_or_else(|| {
                                format!(
                                    "fact_id {fact_id} has no verbatim .bsrc provenance span"
                                )
                            })?;
                        if eng_s != byte_start || (eng_e - eng_s) != byte_len {
                            return Err(format!(
                                "span ({byte_start}..+{byte_len}) does not match engine provenance span ({eng_s}..{eng_e}) for fact_id {fact_id}"
                            ));
                        }
                        if !check_fact_bitemporal_window(engine, fact_id, as_of_day) {
                            return Err(format!(
                                "fact_id {fact_id} is outside bitemporal validity window at as_of_day {as_of_day}"
                            ));
                        }
                    }
                    inputs.push(BproofSpanInput {
                        fact_id,
                        byte_start,
                        byte_len,
                        trust_tier,
                    });
                }
                BproofCertificate::issue(&tree, params, &inputs).map_err(|e| e.to_string())?
            } else if let Some(fid_val) = args
                .get("fact_ids")
                .filter(|v| !matches!(v, JsonVal::Null))
            {
                let fid_arr = fid_val
                    .as_arr()
                    .ok_or_else(|| "field 'fact_ids' must be an array".to_string())?;
                if fid_arr.is_empty() {
                    return Err("field 'fact_ids' must not be empty".to_string());
                }
                if fid_arr.len() > MAX_RPC_PROOF_BATCH {
                    return Err(format!(
                        "'fact_ids' length {} exceeds maximum batch size {MAX_RPC_PROOF_BATCH}",
                        fid_arr.len()
                    ));
                }
                let mut fact_tiers = Vec::with_capacity(fid_arr.len());
                for fv in fid_arr {
                    let fid = parse_fact_id_val(fv, "fact_id")?;
                    fact_tiers.push((fid, default_span_tier));
                }
                BproofCertificate::issue_from_engine(engine, &tree, params, &fact_tiers)
                    .map_err(|e| e.to_string())?
            } else if let Some(q_val) =
                args.get("query").filter(|v| !matches!(v, JsonVal::Null))
            {
                let query = q_val
                    .as_str()
                    .ok_or_else(|| "field 'query' must be a string".to_string())?;
                if query.trim().is_empty() {
                    return Err("field 'query' must not be empty".to_string());
                }
                let top_k = match args.get("top_k") {
                    None | Some(JsonVal::Null) => 16,
                    Some(v) => v
                        .as_usize()
                        .ok_or_else(|| "invalid 'top_k': expected positive integer".to_string())?
                        .clamp(1, MAX_TOP_K),
                };
                let budget = match args.get("budget_tokens") {
                    None | Some(JsonVal::Null) => 256,
                    Some(v) => v
                        .as_usize()
                        .ok_or_else(|| {
                            "invalid 'budget_tokens': expected positive integer".to_string()
                        })?
                        .clamp(1, MAX_BUDGET_TOKENS),
                };
                let mut anchors = str_list(args.get("anchors"));
                if effective_toggles.associative_coprocessor && coprocessor.is_attached() {
                    for hint in coprocessor.suggest_seeds(query, 8) {
                        if !anchors.contains(&hint.surface) {
                            coproc_hints_used.push(hint.surface.clone());
                            anchors.push(hint.surface);
                        }
                    }
                }
                let effective_query = if coproc_hints_used.is_empty() {
                    query.to_string()
                } else {
                    format!("{query} {}", coproc_hints_used.join(" "))
                };
                let (hits, stats) =
                    engine.search(tokenizer, &effective_query, &anchors, None, top_k);
                let eligible_hits: Vec<_> = hits
                    .into_iter()
                    .filter(|h| {
                        check_fact_bitemporal_window(engine, h.fact_id, as_of_day)
                            && lookup_engine_fact_span(engine, h.fact_id)
                                .is_some_and(|(s, e)| e > s && e <= bsrc_bytes.len())
                    })
                    .collect();
                let packed = engine.pack_hits(tokenizer, &eligible_hits, budget, 0.0, stats);
                if packed.hits.is_empty() {
                    return Err(format!(
                        "no .bsrc-backed live facts matched query within as_of_day {as_of_day} validity window; refusing to issue empty proof"
                    ));
                }
                let fact_tiers: Vec<(FactId, u8)> = packed
                    .hits
                    .iter()
                    .map(|h| (h.fact_id, default_span_tier))
                    .collect();
                BproofCertificate::issue_from_engine(engine, &tree, params, &fact_tiers)
                    .map_err(|e| e.to_string())?
            } else {
                return Err(
                    "missing proof target: provide non-empty 'fact_ids', 'query', or 'spans'"
                        .to_string(),
                );
            };

            let wire_bytes = cert.to_bytes();
            let commitment_hex = hex_encode_32(&cert.commitment_digest());
            if let Some(out_raw) = args
                .get("out_proof_path")
                .filter(|v| !matches!(v, JsonVal::Null))
            {
                let Some(out_s) = out_raw.as_str() else {
                    return Err("field 'out_proof_path' must be a string".to_string());
                };
                let out_path =
                    resolve_bound_sidecar_path(engine, out_s, "out_proof_path", "bproof")?;
                crate::bpack::write_atomic_bytes(&out_path, &wire_bytes)
                    .map_err(|e| format!("failed to write bound .bproof: {e}"))?;
            }

            Ok(obj(vec![
                ("certificate_hex", JsonVal::Str(hex_encode(&wire_bytes))),
                ("commitment_digest_hex", JsonVal::Str(commitment_hex)),
                ("header_bytes", JsonVal::UInt(BPROOF_HEADER_BYTES as u64)),
                ("total_bytes", JsonVal::UInt(wire_bytes.len() as u64)),
                (
                    "bsrc_merkle_root_hex",
                    JsonVal::Str(hex_encode_32(&cert.header.bsrc_merkle_root)),
                ),
                ("bsrc_num_pages", JsonVal::UInt(cert.header.bsrc_num_pages as u64)),
                ("manifest_gen", JsonVal::UInt(cert.header.manifest_gen)),
                ("as_of_day", JsonVal::Num(cert.header.as_of_day as f64)),
                ("min_trust_tier", JsonVal::UInt(cert.header.min_trust_tier as u64)),
                ("unsat_checked", JsonVal::Bool(cert.header.unsat_checked != 0)),
                ("num_spans", JsonVal::UInt(cert.header.num_spans as u64)),
                (
                    "coprocessor_hints_used",
                    JsonVal::Arr(coproc_hints_used.into_iter().map(JsonVal::Str).collect()),
                ),
            ]))
        }

        "babelea_verify_proof" | "babelea/verify_proof" => {
            if !effective_toggles.bproof_verifier {
                return Err(
                    "Sigma feature 'bproof_verifier' is disabled by feature toggles".to_string(),
                );
            }
            let cert_bytes = if let Some(cert_val) = args
                .get("certificate_hex")
                .filter(|v| !matches!(v, JsonVal::Null))
            {
                let hex_s = cert_val
                    .as_str()
                    .ok_or_else(|| "field 'certificate_hex' must be a hex string".to_string())?;
                hex_decode(hex_s).map_err(|e| format!("invalid 'certificate_hex': {e}"))?
            } else if let Some(raw_p) = args
                .get("proof_path")
                .filter(|v| !matches!(v, JsonVal::Null))
            {
                let Some(p_str) = raw_p.as_str() else {
                    return Err("field 'proof_path' must be a string".to_string());
                };
                let path = resolve_bound_sidecar_path(engine, p_str, "proof_path", "bproof")?;
                std::fs::read(&path).map_err(|e| format!("failed to read bound .bproof: {e}"))?
            } else {
                return Err(
                    "missing proof certificate: provide 'certificate_hex' or bound 'proof_path'"
                        .to_string(),
                );
            };

            let cert = BproofCertificate::from_bytes(&cert_bytes)
                .map_err(|e| format!("malformed BproofCertificate: {e}"))?;
            let bsrc_bytes = load_bsrc_bytes_from_args(engine, args)?;

            let expected_merkle_root = match args.get("expected_merkle_root_hex") {
                None | Some(JsonVal::Null) => None,
                Some(JsonVal::Str(s)) if s.trim().is_empty() => None,
                Some(JsonVal::Str(s)) => Some(
                    hex_decode_32(s)
                        .map_err(|e| format!("invalid 'expected_merkle_root_hex': {e}"))?,
                ),
                Some(_) => {
                    return Err("'expected_merkle_root_hex' must be a hex string".to_string())
                }
            };
            let expected_commitment_digest = match args.get("expected_commitment_hex") {
                None | Some(JsonVal::Null) => None,
                Some(JsonVal::Str(s)) if s.trim().is_empty() => None,
                Some(JsonVal::Str(s)) => Some(
                    hex_decode_32(s)
                        .map_err(|e| format!("invalid 'expected_commitment_hex': {e}"))?,
                ),
                Some(_) => {
                    return Err("'expected_commitment_hex' must be a hex string".to_string())
                }
            };

            let expected_manifest_gen = match args.get("expected_manifest_gen") {
                None | Some(JsonVal::Null) => None,
                Some(v) => Some(
                    v.as_u64()
                        .ok_or_else(|| "invalid 'expected_manifest_gen'".to_string())?,
                ),
            };
            let required_as_of_day = match parse_optional_day_arg(args, "required_as_of_day")? {
                Some(d) => Some(
                    i32::try_from(d)
                        .map_err(|_| format!("'required_as_of_day' {d} exceeds i32 bounds"))?,
                ),
                None => None,
            };
            let required_min_trust_tier =
                parse_trust_tier_field(args, "required_min_trust_tier", 0)?;
            let require_unsat_checked =
                parse_bool_field(args, "require_unsat_checked", false)?;
            let max_conformal_alpha_q8 = match args.get("max_conformal_alpha_q8") {
                None | Some(JsonVal::Null) => None,
                Some(_) => Some(parse_u8_field(args, "max_conformal_alpha_q8", 255)?),
            };
            let check_liveness = parse_bool_field(args, "check_engine_liveness", true)?;
            let enforce_bitemporal_window =
                parse_bool_field(args, "enforce_bitemporal_window", check_liveness)?;
            let full_source_audit = parse_bool_field(args, "full_source_audit", true)?;

            let mut revoked_ids = Vec::new();
            if let Some(rev_val) = args
                .get("revoked_fact_ids")
                .filter(|v| !matches!(v, JsonVal::Null))
            {
                let arr = rev_val
                    .as_arr()
                    .ok_or_else(|| "field 'revoked_fact_ids' must be an array".to_string())?;
                if arr.len() > MAX_RPC_PROOF_BATCH {
                    return Err(format!(
                        "'revoked_fact_ids' length {} exceeds maximum list size {MAX_RPC_PROOF_BATCH}",
                        arr.len()
                    ));
                }
                revoked_ids.reserve(arr.len());
                for item in arr {
                    revoked_ids.push(parse_fact_id_val(item, "revoked_fact_ids")?);
                }
            }

            let mut live_tiers = Vec::new();
            if let Some(tiers_val) = args
                .get("live_trust_tiers")
                .filter(|v| !matches!(v, JsonVal::Null))
            {
                let map = tiers_val
                    .as_obj()
                    .ok_or_else(|| "field 'live_trust_tiers' must be a JSON object".to_string())?;
                if map.len() > MAX_RPC_PROOF_BATCH {
                    return Err(format!(
                        "'live_trust_tiers' length {} exceeds maximum map size {MAX_RPC_PROOF_BATCH}",
                        map.len()
                    ));
                }
                live_tiers.reserve(map.len());
                for (k, v) in map {
                    let fid: u64 = k
                        .parse()
                        .map_err(|_| format!("invalid FactId key '{k}' in 'live_trust_tiers'"))?;
                    let tier_u64 = v.as_u64().ok_or_else(|| {
                        format!("invalid tier for FactId '{k}' in 'live_trust_tiers'")
                    })?;
                    let tier = u8::try_from(tier_u64)
                        .map_err(|_| format!("trust tier {tier_u64} exceeds u8"))?;
                    if tier > TRUST_TIER_L3_SOVEREIGN {
                        return Err(format!(
                            "trust tier {tier} for FactId '{k}' exceeds valid Biba range 0..={TRUST_TIER_L3_SOVEREIGN}"
                        ));
                    }
                    live_tiers.push((fid, tier));
                }
            }

            let verify_ctx = BproofVerifyContext {
                expected_merkle_root,
                expected_commitment_digest,
                expected_manifest_gen,
                required_as_of_day,
                required_min_trust_tier,
                require_unsat_checked,
                max_conformal_alpha_q8,
                engine: if check_liveness { Some(engine) } else { None },
                revoked_fact_ids: &revoked_ids,
                live_trust_tiers: &live_tiers,
                expected_fact_spans: &[],
                enforce_bitemporal_window,
                full_source_audit,
            };

            let report = verify_bproof_offline(&cert, &bsrc_bytes, &verify_ctx);
            let elapsed_us = (report.elapsed_us() * 1000.0).round() / 1000.0;
            Ok(obj(vec![
                ("valid", JsonVal::Bool(report.valid)),
                (
                    "failure_code",
                    match &report.reject_reason {
                        Some(r) => JsonVal::Str(r.code().to_string()),
                        None => JsonVal::Null,
                    },
                ),
                ("verified_spans", JsonVal::UInt(report.verified_spans as u64)),
                ("elapsed_ns", JsonVal::UInt(report.elapsed_ns)),
                ("elapsed_us", JsonVal::Num(elapsed_us)),
                ("within_100us_sla", JsonVal::Bool(report.elapsed_us() < 100.0)),
                ("manifest_gen", JsonVal::UInt(cert.header.manifest_gen)),
                ("as_of_day", JsonVal::Num(cert.header.as_of_day as f64)),
                (
                    "bsrc_merkle_root_hex",
                    JsonVal::Str(hex_encode_32(&cert.header.bsrc_merkle_root)),
                ),
                (
                    "commitment_digest_hex",
                    JsonVal::Str(hex_encode_32(&cert.commitment_digest())),
                ),
            ]))
        }

        "babelea_sigma_capabilities" | "babelea/sigma_capabilities" => {
            let coproc_active =
                effective_toggles.associative_coprocessor && coprocessor.is_attached();
            let (probe_hints, probe_surprise) =
                if let Some(q) = args.get("probe_query").and_then(JsonVal::as_str) {
                    if coproc_active {
                        let hints = coprocessor
                            .suggest_seeds(q, 8)
                            .into_iter()
                            .map(|h| {
                                obj(vec![
                                    ("surface", JsonVal::Str(h.surface)),
                                    (
                                        "boost_weight",
                                        JsonVal::Num((h.boost_weight * 1000.0).round() / 1000.0),
                                    ),
                                    (
                                        "surprise_score",
                                        JsonVal::Num((h.surprise_score * 1000.0).round() / 1000.0),
                                    ),
                                ])
                            })
                            .collect();
                        let surp = (coprocessor.score_surprise(q) * 1000.0).round() / 1000.0;
                        (hints, JsonVal::Num(surp))
                    } else {
                        (Vec::new(), JsonVal::Num(0.0))
                    }
                } else {
                    (Vec::new(), JsonVal::Null)
                };

            Ok(obj(vec![
                ("sigma_phase", JsonVal::UInt(9)),
                ("protocol", JsonVal::Str("babelea-sigma/1.0".to_string())),
                ("bproof_header_bytes", JsonVal::UInt(BPROOF_HEADER_BYTES as u64)),
                ("bproof_span_bytes", JsonVal::UInt(BPROOF_SPAN_BYTES as u64)),
                ("bproof_page_bytes", JsonVal::UInt(BPROOF_PAGE_SIZE as u64)),
                ("bound_bpack", JsonVal::Bool(engine.bpack_path().is_some())),
                ("bound_mem_repo", JsonVal::Bool(engine.mem_repo().is_some())),
                ("feature_toggles", effective_toggles.to_json()),
                (
                    "coprocessor",
                    obj(vec![
                        ("name", JsonVal::Str(coprocessor.name().to_string())),
                        ("attached", JsonVal::Bool(coprocessor.is_attached())),
                        ("active", JsonVal::Bool(coproc_active)),
                        (
                            "resident_bytes",
                            JsonVal::UInt(coprocessor.resident_bytes() as u64),
                        ),
                        ("probe_hints", JsonVal::Arr(probe_hints)),
                        ("probe_surprise", probe_surprise),
                    ]),
                ),
                (
                    "methods",
                    JsonVal::Arr(
                        [
                            "babelea_issue_proof",
                            "babelea_verify_proof",
                            "babelea_sigma_capabilities",
                            "babelea_sigma_bench",
                        ]
                        .into_iter()
                        .map(|m| JsonVal::Str(m.to_string()))
                        .collect(),
                    ),
                ),
            ]))
        }

        "babelea_sigma_bench" | "babelea/sigma_bench" => {
            if !effective_toggles.benchmark_suite {
                return Err(
                    "Sigma feature 'benchmark_suite' is disabled by feature toggles".to_string(),
                );
            }
            let seed = match args.get("seed") {
                None | Some(JsonVal::Null) => DEFAULT_SIGMA_BENCH_SEED,
                Some(v) => v
                    .as_u64()
                    .ok_or_else(|| "invalid 'seed': expected unsigned 64-bit integer".to_string())?,
            };
            Ok(super::sigma_bench::run_sigma_benchmark_suite(seed).to_json())
        }

        other => Err(format!("unknown Sigma RPC method '{other}'")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn null_coprocessor_is_zero_overhead_and_toggles_parse_env_and_json() {
        let null_c = NullCoprocessor;
        assert_eq!(null_c.name(), "null");
        assert!(!null_c.is_attached());
        assert_eq!(null_c.resident_bytes(), 0);
        assert!(null_c.suggest_seeds("reactor pressure", 4).is_empty());
        assert_eq!(null_c.score_surprise("reactor pressure"), 0.0);

        let toggles = SigmaFeatureToggles::from_env_pairs([
            ("BABELEA_SIGMA_VOCAB_MASK", "false"),
            ("BABELEA_SIGMA_BENCH", "0"),
            ("BABELEA_SIGMA_BPROOF", "true"),
        ]);
        assert!(toggles.bproof_verifier);
        assert!(!toggles.vocab_mask);
        assert!(!toggles.benchmark_suite);

        let override_json =
            super::super::parse_json(r#"{"vocab_mask":true,"unsat_gate":false}"#).unwrap();
        let merged = toggles.with_json_overrides(Some(&override_json)).unwrap();
        assert!(merged.vocab_mask);
        assert!(!merged.unsat_gate);
    }
}
