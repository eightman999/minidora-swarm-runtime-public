//! Federated multi-`.bpack` mount with deterministic query-surface routing,
//! persistent reusable Condvar worker thread pool (PR #3 port), conflict-safe
//! near-duplicate filtering, and unified exact-budget packing (E2).

use crate::fact::{FactId, TokenBlock, TokenId};
use crate::overlay::{OverlayEngine, OverlayHit};
use crate::text_norm::{DedupSignature, DEFAULT_DEDUP_THRESHOLD};
use crate::tokenizer::Tokenizer;
use std::collections::HashSet;
use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackDomain {
    Code,
    Knowledge,
    Memory,
    General,
}

pub struct MountedPack {
    pub name: String,
    pub domain: PackDomain,
    pub engine: OverlayEngine,
}

#[derive(Clone, Debug)]
pub struct FederatedHit {
    pub mount_name: String,
    pub domain: PackDomain,
    pub hit: OverlayHit,
    pub routed_score: f64,
    pub tokens: Vec<TokenId>,
}

#[derive(Clone, Debug)]
pub struct FederatedPack {
    pub hits: Vec<FederatedHit>,
    pub tokens: Vec<TokenId>,
    pub text: String,
    pub total_tokens: usize,
}

/// Activation trace of one mounted `.bpack` shard during Multi-Wave Stigmergic Relay.
#[derive(Clone, Debug, PartialEq)]
pub struct ShardWaveActivation {
    pub mount_name: String,
    pub domain: PackDomain,
    pub wave: usize,
    pub top_score: f64,
}

/// Multi-wave cross-shard associative recall result produced by [`FederatedMount::pack_stigmergic`].
#[derive(Clone, Debug)]
pub struct StigmergicFederatedPack {
    pub passthrough: bool,
    pub pack: FederatedPack,
    pub waves_fired: usize,
    pub activated_shards: Vec<ShardWaveActivation>,
    pub blackboard_symbols: Vec<String>,
    pub intrinsic_premise: String,
}

/// Extracts outgoing callees, structured identifiers, and RHS bridge entities from a recalled
/// fact to post onto the Stigmergic Blackboard for downstream wave activation.
pub fn extract_stigmergic_blackboard_symbols(fact_text: &str, query: &str) -> Vec<String> {
    let q_low = query.to_ascii_lowercase();
    let mut syms = Vec::new();
    let mut push_sym = |s: String| {
        let trimmed = s.trim_matches(|c: char| !c.is_alphanumeric() && c != '_' && c != '-');
        if trimmed.chars().count() < 2 {
            return;
        }
        let low = trimmed.to_ascii_lowercase();
        if query.contains(trimmed)
            || q_low.contains(&low)
            || syms.iter().any(|x: &String| x.eq_ignore_ascii_case(trimmed))
        {
            return;
        }
        syms.push(trimmed.to_string());
    };

    // 1. Structured code/host identifiers (`handle_checkout`, `pay-gw-02`, `PoolConfig`, etc.)
    for id in crate::repack::extract_anchor_identifiers(fact_text) {
        push_sym(id);
    }
    // 2. Explicit call/dependency targets (`calls foo`, `-> bar`, `connects to baz`)
    let low = fact_text.to_ascii_lowercase();
    for marker in ["calls ", "connects to ", "implements ", "uses ", "-> "] {
        let mut search_from = 0usize;
        while let Some(pos) = low[search_from..].find(marker) {
            let after = &fact_text[search_from + pos + marker.len()..];
            for tok in after.split(|c: char| c.is_whitespace() || c == ',' || c == ';') {
                let clean = tok.trim_matches(|c: char| !c.is_alphanumeric() && c != '_' && c != '-');
                if clean.len() >= 3
                    && !matches!(
                        clean.to_ascii_lowercase().as_str(),
                        "and" | "the" | "with" | "host" | "node" | "cluster" | "service"
                    )
                {
                    push_sym(clean.to_string());
                    break;
                }
            }
            search_from += pos + marker.len();
        }
    }
    // 3. Directional RHS bridge entities (Japanese & English)
    for b in crate::reasoning::extract_rhs_bridge_entities(fact_text, query) {
        push_sym(b);
    }
    syms
}

/// Checks whether a candidate fact in Wave `w >= 2` defines, is anchored on, or directly binds
/// a Blackboard symbol posted by the preceding wave.
pub fn fact_resonates_with_blackboard_symbol(fact_text: &str, sym: &str) -> bool {
    if crate::reasoning::fact_lhs_mentions_entity(fact_text, sym) {
        return true;
    }
    let low = fact_text.to_ascii_lowercase();
    let sym_low = sym.to_ascii_lowercase();
    for pat in [
        format!("fn {sym_low}"),
        format!("def {sym_low}"),
        format!("class {sym_low}"),
        format!("struct {sym_low}"),
        format!("{sym_low} calls "),
        format!("{sym_low} defined in"),
        format!("{sym_low} connects "),
        format!("{sym_low} runs "),
        format!("{sym_low} has "),
    ] {
        if low.contains(&pat) {
            return true;
        }
    }
    let is_structured = sym.contains('_')
        || sym.contains('-')
        || sym
            .chars()
            .zip(sym.chars().skip(1))
            .any(|(a, b)| a.is_ascii_lowercase() && b.is_ascii_uppercase());
    is_structured && sym.len() >= 4 && low.contains(&sym_low)
}

#[derive(Clone, Copy)]
struct ErasedTokenizer(*const (dyn Tokenizer + Sync));

unsafe impl Send for ErasedTokenizer {}
unsafe impl Sync for ErasedTokenizer {}

impl Tokenizer for ErasedTokenizer {
    fn id(&self) -> &str {
        unsafe { (&*self.0).id() }
    }

    fn encode_fact(&self, text: &str) -> TokenBlock {
        unsafe { (&*self.0).encode_fact(text) }
    }

    fn encode_text(&self, text: &str) -> Vec<TokenId> {
        unsafe { (&*self.0).encode_text(text) }
    }

    fn decode(&self, tokens: &[TokenId]) -> String {
        unsafe { (&*self.0).decode(tokens) }
    }

    fn delimiter(&self) -> TokenId {
        unsafe { (&*self.0).delimiter() }
    }
}

#[derive(Clone, Copy)]
struct ScopedShardJob {
    mounts_ptr: *const MountedPack,
    mounts_len: usize,
    tok: ErasedTokenizer,
    query_ptr: *const u8,
    query_len: usize,
    anchors_ptr: *const String,
    anchors_len: usize,
    per_mount_k: usize,
    out_slots_ptr: *mut Vec<FederatedHit>,
}

impl Default for ScopedShardJob {
    fn default() -> Self {
        Self {
            mounts_ptr: std::ptr::null(),
            mounts_len: 0,
            tok: ErasedTokenizer(std::ptr::null::<crate::tokenizer::NaiveTokenizer>()),
            query_ptr: std::ptr::null(),
            query_len: 0,
            anchors_ptr: std::ptr::null(),
            anchors_len: 0,
            per_mount_k: 0,
            out_slots_ptr: std::ptr::null_mut(),
        }
    }
}

unsafe impl Send for ScopedShardJob {}
unsafe impl Sync for ScopedShardJob {}

struct PoolState {
    generation: u64,
    active_workers: usize,
    shutdown: bool,
    panicked: bool,
    job: ScopedShardJob,
}

struct SharedPoolControl {
    state: Mutex<PoolState>,
    start_cv: Condvar,
    done_cv: Condvar,
}

struct ShardWorkerPool {
    num_workers: usize,
    ctrl: Arc<SharedPoolControl>,
    worker_slots: Vec<Vec<FederatedHit>>,
    handles: Vec<JoinHandle<()>>,
}

impl ShardWorkerPool {
    fn try_new(num_workers: usize) -> Option<Self> {
        Self::try_new_with_spawner(num_workers, |worker_id, f| {
            std::thread::Builder::new()
                .name(format!("babelea-fed-{worker_id}"))
                .spawn(f)
        })
    }

    fn try_new_with_spawner<F>(num_workers: usize, mut spawner: F) -> Option<Self>
    where
        F: FnMut(usize, Box<dyn FnOnce() + Send + 'static>) -> io::Result<JoinHandle<()>>,
    {
        if num_workers == 0 {
            return None;
        }
        let ctrl = Arc::new(SharedPoolControl {
            state: Mutex::new(PoolState {
                generation: 0,
                active_workers: 0,
                shutdown: false,
                panicked: false,
                job: ScopedShardJob::default(),
            }),
            start_cv: Condvar::new(),
            done_cv: Condvar::new(),
        });
        let mut handles = Vec::with_capacity(num_workers);
        for worker_id in 0..num_workers {
            let c = Arc::clone(&ctrl);
            let worker_fn: Box<dyn FnOnce() + Send + 'static> = Box::new(move || {
                let mut local_scratch: Vec<FederatedHit> = Vec::with_capacity(32);
                let mut seen_gen = 0u64;
                loop {
                    let job = {
                        let mut st = c.state.lock().unwrap_or_else(|e| e.into_inner());
                        while !st.shutdown && st.generation == seen_gen {
                            st = c.start_cv.wait(st).unwrap_or_else(|e| e.into_inner());
                        }
                        if st.shutdown {
                            break;
                        }
                        seen_gen = st.generation;
                        st.job
                    };

                    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        local_scratch.clear();
                        let mounts = unsafe {
                            std::slice::from_raw_parts(job.mounts_ptr, job.mounts_len)
                        };
                        let query = unsafe {
                            std::str::from_utf8_unchecked(std::slice::from_raw_parts(
                                job.query_ptr,
                                job.query_len,
                            ))
                        };
                        let anchors = unsafe {
                            std::slice::from_raw_parts(job.anchors_ptr, job.anchors_len)
                        };

                        let mut idx = worker_id;
                        while idx < mounts.len() {
                            let m = &mounts[idx];
                            let mult = FederatedMount::domain_multiplier(query, m.domain);
                            let (hits, _) = m.engine.search(
                                &job.tok,
                                query,
                                anchors,
                                None,
                                job.per_mount_k,
                            );
                            for h in hits {
                                let toks = m.engine.hit_tokens(&h);
                                let routed_score = h.score * mult;
                                local_scratch.push(FederatedHit {
                                    mount_name: m.name.clone(),
                                    domain: m.domain,
                                    hit: h,
                                    routed_score,
                                    tokens: toks,
                                });
                            }
                            idx += num_workers;
                        }

                        let out_slot = unsafe { &mut *job.out_slots_ptr.add(worker_id) };
                        out_slot.clear();
                        out_slot.append(&mut local_scratch);
                    }));

                    let mut st = c.state.lock().unwrap_or_else(|e| e.into_inner());
                    if res.is_err() {
                        st.panicked = true;
                    }
                    st.active_workers -= 1;
                    if st.active_workers == 0 {
                        c.done_cv.notify_one();
                    }
                }
            });
            match spawner(worker_id, worker_fn) {
                Ok(h) => handles.push(h),
                Err(_) => {
                    // Partial spawn failure: wake already-spawned workers and join them
                    // cleanly so no threads deadlock or leak.
                    {
                        let mut st = ctrl.state.lock().unwrap_or_else(|e| e.into_inner());
                        st.shutdown = true;
                        ctrl.start_cv.notify_all();
                    }
                    for h in handles {
                        let _ = h.join();
                    }
                    return None;
                }
            }
        }

        Some(Self {
            num_workers,
            ctrl,
            worker_slots: (0..num_workers).map(|_| Vec::with_capacity(32)).collect(),
            handles,
        })
    }

    fn execute<T: Tokenizer + Sync>(
        &mut self,
        mounts: &[MountedPack],
        tokenizer: &T,
        query: &str,
        anchors: &[String],
        per_mount_k: usize,
    ) -> Result<Vec<FederatedHit>, ()> {
        let dyn_tok: &(dyn Tokenizer + Sync) = tokenizer;
        // SAFETY: `raw_tok` is only dereferenced while `active_workers > 0`, during which
        // `tokenizer` remains borrowed by this stack frame, and `st.job` is cleared to null
        // immediately once `active_workers == 0`.
        let raw_tok: *const (dyn Tokenizer + Sync + 'static) = unsafe {
            std::mem::transmute::<*const (dyn Tokenizer + Sync + '_), *const (dyn Tokenizer + Sync + 'static)>(
                dyn_tok as *const (dyn Tokenizer + Sync + '_),
            )
        };

        let panicked = {
            let mut st = self.ctrl.state.lock().unwrap_or_else(|e| e.into_inner());
            st.panicked = false;
            st.active_workers = self.num_workers;
            st.job = ScopedShardJob {
                mounts_ptr: mounts.as_ptr(),
                mounts_len: mounts.len(),
                tok: ErasedTokenizer(raw_tok),
                query_ptr: query.as_ptr(),
                query_len: query.len(),
                anchors_ptr: anchors.as_ptr(),
                anchors_len: anchors.len(),
                per_mount_k,
                out_slots_ptr: self.worker_slots.as_mut_ptr(),
            };
            st.generation = st.generation.wrapping_add(1);
            self.ctrl.start_cv.notify_all();
            while st.active_workers > 0 {
                st = self.ctrl.done_cv.wait(st).unwrap_or_else(|e| e.into_inner());
            }
            st.job = ScopedShardJob::default();
            st.panicked
        };

        if panicked {
            for slot in &mut self.worker_slots {
                slot.clear();
            }
            return Err(());
        }

        let total: usize = self.worker_slots.iter().map(Vec::len).sum();
        let mut merged = Vec::with_capacity(total);
        for slot in &mut self.worker_slots {
            merged.append(slot);
        }
        Ok(merged)
    }
}

impl Drop for ShardWorkerPool {
    fn drop(&mut self) {
        {
            let mut st = self.ctrl.state.lock().unwrap_or_else(|e| e.into_inner());
            st.shutdown = true;
            self.ctrl.start_cv.notify_all();
        }
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

pub struct FederatedMount {
    mounts: Vec<MountedPack>,
    pool: Mutex<Option<ShardWorkerPool>>,
    pool_dispatches: AtomicUsize,
}

impl Default for FederatedMount {
    fn default() -> Self {
        Self::new()
    }
}

impl FederatedMount {
    pub fn new() -> Self {
        Self {
            mounts: Vec::new(),
            pool: Mutex::new(None),
            pool_dispatches: AtomicUsize::new(0),
        }
    }

    fn invalidate_pool(&mut self) {
        let mut guard = self.pool.lock().unwrap_or_else(|e| e.into_inner());
        *guard = None;
    }

    pub fn mount(&mut self, name: impl Into<String>, domain: PackDomain, engine: OverlayEngine) {
        self.invalidate_pool();
        self.mounts.push(MountedPack {
            name: name.into(),
            domain,
            engine,
        });
    }

    pub fn mount_path(
        &mut self,
        name: impl Into<String>,
        domain: PackDomain,
        bpack_path: &Path,
        tombstone_path: Option<&Path>,
    ) -> io::Result<()> {
        let engine = OverlayEngine::open(bpack_path, tombstone_path)?;
        self.mount(name, domain, engine);
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.mounts.len()
    }

    pub fn is_empty(&self) -> bool {
        self.mounts.is_empty()
    }

    pub fn get(&self, name: &str) -> Option<&MountedPack> {
        self.mounts.iter().find(|m| m.name == name)
    }

    pub fn get_mut(&mut self, name: &str) -> Option<&mut MountedPack> {
        self.mounts.iter_mut().find(|m| m.name == name)
    }

    pub fn pool_dispatch_count(&self) -> usize {
        self.pool_dispatches.load(Ordering::Relaxed)
    }

    fn contains_code_extension(query: &str, ext: &str) -> bool {
        let bytes = query.as_bytes();
        let mut start = 0;
        while let Some(rel) = query[start..].find(ext) {
            let pos = start + rel;
            let end = pos + ext.len();
            let right_ok =
                end == bytes.len() || (!bytes[end].is_ascii_alphanumeric() && bytes[end] != b'_');
            if right_ok {
                return true;
            }
            start = pos + 1;
        }
        false
    }

    fn contains_ascii_word(haystack: &str, needle: &str) -> bool {
        let bytes = haystack.as_bytes();
        let mut start = 0;
        while let Some(rel) = haystack[start..].find(needle) {
            let pos = start + rel;
            let end = pos + needle.len();
            let left_ok = pos == 0 || !bytes[pos - 1].is_ascii_alphanumeric();
            let right_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
            if left_ok && right_ok {
                return true;
            }
            start = pos + 1;
        }
        false
    }

    pub fn domain_multiplier(query: &str, domain: PackDomain) -> f64 {
        let is_code_query = query.contains("::")
            || query.contains("->")
            || query.contains("()")
            || Self::contains_code_extension(query, ".rs")
            || Self::contains_code_extension(query, ".py")
            || Self::contains_code_extension(query, ".ts")
            || Self::contains_code_extension(query, ".go")
            || query.split_whitespace().any(|w| {
                let t = w.trim_matches(|c: char| !c.is_alphanumeric() && c != '_');
                t.contains('_') && t.len() >= 4
            });
        let low = query.to_ascii_lowercase();
        let is_memory_query = Self::contains_ascii_word(&low, "yesterday")
            || Self::contains_ascii_word(&low, "last week")
            || Self::contains_ascii_word(&low, "ago")
            || query.contains("昨日")
            || query.contains("先週")
            || query.contains("日前")
            || low.split_whitespace().any(|w| {
                matches!(
                    w.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'' && c != '-'),
                    "i" | "my" | "me" | "we" | "our"
                )
            });

        match domain {
            PackDomain::Code => {
                if is_code_query {
                    1.35
                } else {
                    0.95
                }
            }
            PackDomain::Memory => {
                if is_memory_query {
                    1.35
                } else {
                    1.0
                }
            }
            PackDomain::Knowledge => {
                if !is_code_query {
                    1.10
                } else {
                    0.95
                }
            }
            PackDomain::General => 1.0,
        }
    }

    fn desired_workers(&self) -> usize {
        let hw = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        self.mounts.len().min(hw).min(32)
    }

    fn search_scoped_fallback<T: Tokenizer + Sync>(
        &self,
        tokenizer: &T,
        query: &str,
        anchors: &[String],
        per_mount_k: usize,
    ) -> Vec<FederatedHit> {
        let mut out = Vec::new();
        for m in &self.mounts {
            let mult = Self::domain_multiplier(query, m.domain);
            let (hits, _) = m.engine.search(tokenizer, query, anchors, None, per_mount_k);
            for h in hits {
                let toks = m.engine.hit_tokens(&h);
                let routed_score = h.score * mult;
                out.push(FederatedHit {
                    mount_name: m.name.clone(),
                    domain: m.domain,
                    hit: h,
                    routed_score,
                    tokens: toks,
                });
            }
        }
        out
    }

    pub fn search<T: Tokenizer + Sync>(
        &self,
        tokenizer: &T,
        query: &str,
        anchors: &[String],
        top_k: usize,
    ) -> Vec<FederatedHit> {
        if top_k == 0 || self.mounts.is_empty() || query.trim().is_empty() {
            return Vec::new();
        }
        let per_mount_k = top_k.max(16);
        let workers = self.desired_workers();

        let mut all_hits: Vec<FederatedHit> = if self.mounts.len() <= 1 || workers <= 1 {
            self.search_scoped_fallback(tokenizer, query, anchors, per_mount_k)
        } else {
            let pool_res = match self.pool.try_lock() {
                Ok(mut guard) => {
                    let needs_init = guard.as_ref().is_none_or(|p| p.num_workers != workers);
                    if needs_init {
                        *guard = ShardWorkerPool::try_new(workers);
                    }
                    if let Some(pool) = guard.as_mut() {
                        self.pool_dispatches.fetch_add(1, Ordering::Relaxed);
                        Some(pool.execute(&self.mounts, tokenizer, query, anchors, per_mount_k))
                    } else {
                        None
                    }
                }
                Err(std::sync::TryLockError::WouldBlock) => None,
                Err(std::sync::TryLockError::Poisoned(poisoned)) => {
                    let mut guard = poisoned.into_inner();
                    *guard = ShardWorkerPool::try_new(workers);
                    if let Some(pool) = guard.as_mut() {
                        self.pool_dispatches.fetch_add(1, Ordering::Relaxed);
                        Some(pool.execute(&self.mounts, tokenizer, query, anchors, per_mount_k))
                    } else {
                        None
                    }
                }
            };
            // Guard is dropped BEFORE any panic so `self.pool` is never poisoned.
            match pool_res {
                Some(Ok(hits)) => hits,
                Some(Err(())) => panic!("federated shard worker panicked during search"),
                None => self.search_scoped_fallback(tokenizer, query, anchors, per_mount_k),
            }
        };

        all_hits.sort_by(|a, b| {
            b.routed_score
                .partial_cmp(&a.routed_score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.mount_name.cmp(&b.mount_name))
                .then_with(|| a.hit.fact_id.cmp(&b.hit.fact_id))
        });
        all_hits.truncate(top_k);
        all_hits
    }

    pub fn pack<T: Tokenizer + Sync>(
        &self,
        tokenizer: &T,
        query: &str,
        anchors: &[String],
        budget_tokens: usize,
        top_k: usize,
    ) -> FederatedPack {
        let hits = self.search(tokenizer, query, anchors, top_k);
        let delim = tokenizer.delimiter();
        let mut selected = Vec::new();
        let mut out_tokens = Vec::new();
        let mut seen_tokens: HashSet<Vec<TokenId>> = HashSet::new();
        let mut seen_ids: HashSet<(String, FactId)> = HashSet::new();

        for fh in hits {
            if fh.tokens.is_empty()
                || !seen_ids.insert((fh.mount_name.clone(), fh.hit.fact_id))
                || !seen_tokens.insert(fh.tokens.clone())
            {
                continue;
            }
            let delim_cost = if selected.is_empty() { 0 } else { 1 };
            if out_tokens.len() + delim_cost + fh.tokens.len() > budget_tokens {
                continue;
            }
            if delim_cost == 1 {
                out_tokens.push(delim);
            }
            out_tokens.extend_from_slice(&fh.tokens);
            selected.push(fh);
        }

        let text = tokenizer.decode(&out_tokens);
        let total_tokens = out_tokens.len();
        FederatedPack {
            hits: selected,
            tokens: out_tokens,
            text,
            total_tokens,
        }
    }

    pub fn pack_dedup<T: Tokenizer + Sync>(
        &self,
        tokenizer: &T,
        query: &str,
        anchors: &[String],
        budget_tokens: usize,
        top_k: usize,
        dedup_threshold: f64,
    ) -> FederatedPack {
        let hits = self.search(tokenizer, query, anchors, top_k);
        let delim = tokenizer.delimiter();
        let mut selected = Vec::new();
        let mut out_tokens = Vec::new();
        let mut seen_tokens: HashSet<Vec<TokenId>> = HashSet::new();
        let mut seen_ids: HashSet<(String, FactId)> = HashSet::new();
        let mut dedup_pool: Vec<DedupSignature> = Vec::new();

        for fh in hits {
            if fh.tokens.is_empty()
                || !seen_ids.insert((fh.mount_name.clone(), fh.hit.fact_id))
                || !seen_tokens.insert(fh.tokens.clone())
            {
                continue;
            }
            let delim_cost = if selected.is_empty() { 0 } else { 1 };
            if out_tokens.len() + delim_cost + fh.tokens.len() > budget_tokens {
                continue;
            }
            let decoded = tokenizer.decode(&fh.tokens);
            let sig = DedupSignature::from_text(&decoded);
            if sig.is_near_duplicate_of(&dedup_pool, dedup_threshold) {
                continue;
            }
            dedup_pool.push(sig);
            if delim_cost == 1 {
                out_tokens.push(delim);
            }
            out_tokens.extend_from_slice(&fh.tokens);
            selected.push(fh);
        }

        let text = tokenizer.decode(&out_tokens);
        let total_tokens = out_tokens.len();
        FederatedPack {
            hits: selected,
            tokens: out_tokens,
            text,
            total_tokens,
        }
    }

    pub fn pack_dedup_default<T: Tokenizer + Sync>(
        &self,
        tokenizer: &T,
        query: &str,
        anchors: &[String],
        budget_tokens: usize,
        top_k: usize,
    ) -> FederatedPack {
        self.pack_dedup(
            tokenizer,
            query,
            anchors,
            budget_tokens,
            top_k,
            DEFAULT_DEDUP_THRESHOLD,
        )
    }

    /// Multi-Wave Stigmergic Blackboard Search (`Wave 1 -> Blackboard -> Wave 2 -> Wave 3+`):
    /// relays symbols, callees, and RHS entities recalled from one `.bpack` shard (e.g. `Memory`)
    /// across all other mounted `.bpack` shards (e.g. `Code`, `Knowledge`) in parallel.
    pub fn search_stigmergic<T: Tokenizer + Sync>(
        &self,
        tokenizer: &T,
        query: &str,
        anchors: &[String],
        top_k: usize,
        max_waves: usize,
    ) -> (
        Vec<FederatedHit>,
        usize,
        Vec<ShardWaveActivation>,
        Vec<String>,
    ) {
        if top_k == 0 || self.mounts.is_empty() || query.trim().is_empty() {
            return (Vec::new(), 0, Vec::new(), Vec::new());
        }
        let total_waves = max_waves.min(crate::reasoning::stigmergy_max_waves_cap()).clamp(1, 5);
        let q_units = crate::reasoning::extract_content_units(query);
        let q_phons = crate::reasoning::extract_phonetic_tokens(query);
        let mut wave1_all = self.search(tokenizer, query, anchors, top_k.max(24));
        if wave1_all.is_empty() {
            return (Vec::new(), 0, Vec::new(), Vec::new());
        }
        let wave1_decoded: Vec<String> = wave1_all
            .iter()
            .map(|fh| tokenizer.decode(&fh.tokens))
            .collect();
        let active_q_phons = crate::reasoning::filter_phonetic_tokens_for_lexical_matches(
            query,
            &q_phons,
            &wave1_decoded,
        );
        for (fh, dec) in wave1_all.iter_mut().zip(wave1_decoded.iter()) {
            let dec_low = dec.to_ascii_lowercase();
            let unit_hits = q_units
                .iter()
                .filter(|u| dec.contains(u.as_str()) || dec_low.contains(&u.to_ascii_lowercase()))
                .count();
            let phon_hits = if active_q_phons.is_empty() {
                0
            } else {
                crate::reasoning::count_cross_script_phonetic_hits(
                    &active_q_phons,
                    &crate::reasoning::extract_phonetic_tokens(dec),
                )
            };
            fh.routed_score += (unit_hits as f64) * 2.5 + (phon_hits as f64) * 0.75;
        }
        wave1_all.sort_by(|a, b| {
            b.routed_score
                .partial_cmp(&a.routed_score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });

        let top1_fh = &wave1_all[0];
        let top1_live = self
            .get(&top1_fh.mount_name)
            .map(|m| m.engine.stats().total_live)
            .unwrap_or(0);
        let top1_gate_score = if top1_live <= 1 && top1_fh.hit.score <= 0.0 {
            let dec = tokenizer.decode(&top1_fh.tokens);
            let dec_low = dec.to_ascii_lowercase();
            let u_hits = q_units
                .iter()
                .filter(|u| dec.contains(u.as_str()) || dec_low.contains(&u.to_ascii_lowercase()))
                .count();
            (u_hits as f64) * 1.5
        } else {
            top1_fh.hit.score
        };
        let top1_scored: Vec<(f64, Vec<TokenId>)> =
            vec![(top1_gate_score, top1_fh.tokens.clone())];
        let top1_conf = crate::pack::assess_hit_confidence(tokenizer, query, &top1_scored);
        if top1_conf.level == crate::pack::PackConfidence::Insufficient
            || top1_conf.top_score < 1.5
            || top1_conf.query_coverage < 0.20
        {
            return (Vec::new(), 0, Vec::new(), Vec::new());
        }
        let top_w1 = wave1_all[0].routed_score;
        let mut seen_keys: HashSet<(String, FactId)> = HashSet::new();
        let mut activated_shards: Vec<ShardWaveActivation> = Vec::new();
        let mut coalition: Vec<FederatedHit> = Vec::new();
        let mut frontier: Vec<(FederatedHit, String)> = Vec::new();

        for fh in &wave1_all {
            if frontier.len() < 6 && fh.routed_score >= top_w1 * 0.45 {
                seen_keys.insert((fh.mount_name.clone(), fh.hit.fact_id));
                let decoded = tokenizer.decode(&fh.tokens);
                if !activated_shards
                    .iter()
                    .any(|a| a.mount_name == fh.mount_name && a.wave == 1)
                {
                    activated_shards.push(ShardWaveActivation {
                        mount_name: fh.mount_name.clone(),
                        domain: fh.domain,
                        wave: 1,
                        top_score: fh.routed_score,
                    });
                }
                coalition.push(fh.clone());
                frontier.push((fh.clone(), decoded));
            }
        }

        let mut blackboard: Vec<String> = Vec::new();
        let mut waves_fired = 1usize;

        for wave in 2..=total_waves {
            if frontier.is_empty() {
                break;
            }
            let mut wave_syms: Vec<String> = Vec::new();
            for (_, text) in &frontier {
                for sym in extract_stigmergic_blackboard_symbols(text, query) {
                    if wave_syms.len() < 6
                        && !blackboard.iter().any(|b| b.eq_ignore_ascii_case(&sym))
                    {
                        blackboard.push(sym.clone());
                        wave_syms.push(sym);
                    }
                }
            }
            if wave_syms.is_empty() {
                break;
            }

            let relay_query = wave_syms.join(" ");
            let wave_cands = self.search(tokenizer, &relay_query, &wave_syms, top_k.max(16));
            let primary_mount = frontier
                .first()
                .map(|(f, _)| f.mount_name.as_str())
                .unwrap_or("");
            let wave_decay = 0.88_f64.powi((wave - 1) as i32);

            let mut wave_seen: HashSet<(String, FactId)> = HashSet::new();
            let mut next_frontier: Vec<(FederatedHit, String)> = Vec::new();
            for mut fh in wave_cands {
                let key = (fh.mount_name.clone(), fh.hit.fact_id);
                if seen_keys.contains(&key) || !wave_seen.insert(key) {
                    continue;
                }
                let decoded = tokenizer.decode(&fh.tokens);
                let resonates = wave_syms
                    .iter()
                    .any(|sym| fact_resonates_with_blackboard_symbol(&decoded, sym));
                if !resonates {
                    continue;
                }
                let cross_bonus = if fh.mount_name != primary_mount {
                    1.05
                } else {
                    1.00
                };
                let wave_cap = top_w1 * (0.95_f64.powi((wave - 1) as i32));
                fh.routed_score = (top_w1 * wave_decay * cross_bonus)
                    .max(fh.routed_score * 0.80)
                    .min(wave_cap);
                next_frontier.push((fh, decoded));
            }

            if next_frontier.is_empty() {
                break;
            }
            waves_fired = wave;
            next_frontier.sort_by(|a, b| {
                b.0.routed_score
                    .partial_cmp(&a.0.routed_score)
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then_with(|| a.0.mount_name.cmp(&b.0.mount_name))
                    .then_with(|| a.0.hit.fact_id.cmp(&b.0.hit.fact_id))
            });
            next_frontier.truncate(6);

            for (fh, _) in &next_frontier {
                seen_keys.insert((fh.mount_name.clone(), fh.hit.fact_id));
                if !activated_shards
                    .iter()
                    .any(|a| a.mount_name == fh.mount_name && a.wave == wave)
                {
                    activated_shards.push(ShardWaveActivation {
                        mount_name: fh.mount_name.clone(),
                        domain: fh.domain,
                        wave,
                        top_score: fh.routed_score,
                    });
                }
                coalition.push(fh.clone());
            }
            frontier = next_frontier;
        }

        // Fill any remaining tail capacity from Wave-1 hits not yet in coalition.
        for fh in wave1_all {
            if coalition.len() >= top_k {
                break;
            }
            if seen_keys.insert((fh.mount_name.clone(), fh.hit.fact_id)) {
                coalition.push(fh);
            }
        }
        coalition.sort_by(|a, b| {
            b.routed_score
                .partial_cmp(&a.routed_score)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.mount_name.cmp(&b.mount_name))
                .then_with(|| a.hit.fact_id.cmp(&b.hit.fact_id))
        });
        coalition.truncate(top_k);
        let final_scored: Vec<(f64, Vec<TokenId>)> = coalition
            .iter()
            .take(8)
            .map(|fh| (fh.routed_score, fh.tokens.clone()))
            .collect();
        let final_conf = crate::pack::assess_hit_confidence(tokenizer, query, &final_scored);
        if final_conf.level == crate::pack::PackConfidence::Insufficient {
            return (Vec::new(), waves_fired, Vec::new(), Vec::new());
        }
        (coalition, waves_fired, activated_shards, blackboard)
    }

    /// Multi-Wave Stigmergic Blackboard Pack under an exact token budget with conflict-safe
    /// deduplication and unlabeled intrinsic premise rendering.
    pub fn pack_stigmergic<T: Tokenizer + Sync>(
        &self,
        tokenizer: &T,
        query: &str,
        anchors: &[String],
        budget_tokens: usize,
        top_k: usize,
        max_waves: usize,
    ) -> StigmergicFederatedPack {
        let (hits, waves_fired, activated_shards, blackboard_symbols) =
            self.search_stigmergic(tokenizer, query, anchors, top_k, max_waves);
        let delim = tokenizer.delimiter();
        let mut selected = Vec::new();
        let mut out_tokens = Vec::new();
        let mut seen_tokens: HashSet<Vec<TokenId>> = HashSet::new();
        let mut dedup_pool: Vec<DedupSignature> = Vec::new();
        let mut premise_sents: Vec<String> = Vec::new();

        for fh in hits {
            if fh.tokens.is_empty() || !seen_tokens.insert(fh.tokens.clone()) {
                continue;
            }
            let delim_cost = if selected.is_empty() { 0 } else { 1 };
            if out_tokens.len() + delim_cost + fh.tokens.len() > budget_tokens {
                continue;
            }
            let decoded = tokenizer.decode(&fh.tokens);
            let sig = DedupSignature::from_text(&decoded);
            if sig.is_near_duplicate_of(&dedup_pool, DEFAULT_DEDUP_THRESHOLD) {
                continue;
            }
            dedup_pool.push(sig);
            if delim_cost == 1 {
                out_tokens.push(delim);
            }
            out_tokens.extend_from_slice(&fh.tokens);
            let clean = crate::reasoning::clean_premise_sentence(&decoded);
            if !clean.is_empty() && !premise_sents.contains(&clean) {
                premise_sents.push(clean);
            }
            selected.push(fh);
        }

        let text = tokenizer.decode(&out_tokens);
        let total_tokens = out_tokens.len();
        let passthrough = total_tokens == 0;
        let intrinsic_premise = crate::reasoning::join_premise_sentences(&premise_sents);
        StigmergicFederatedPack {
            passthrough,
            pack: FederatedPack {
                hits: selected,
                tokens: out_tokens,
                text,
                total_tokens,
            },
            waves_fired,
            activated_shards,
            blackboard_symbols,
            intrinsic_premise,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bpack::{compile_to_bytes, Bpack, BuildOptions};
    use crate::index::Index;
    use crate::ingest::{ingest_raw_facts, RawFact};
    use crate::store::Store;
    use crate::tokenizer::O200kTokenizer;

    fn make_engine(tok: &O200kTokenizer, pack_name: &str, facts: &[&str]) -> OverlayEngine {
        let mut store = Store::new();
        let mut index = Index::new();
        let raws: Vec<RawFact> = facts
            .iter()
            .map(|s| RawFact {
                statement: (*s).to_string(),
                source_span: (0, s.len()),
                aliases: Vec::new(),
                title: None,
            })
            .collect();
        ingest_raw_facts(&mut store, &mut index, tok, &raws, pack_name, 19800);
        let bytes = compile_to_bytes(&store, &index, tok, &BuildOptions::default());
        OverlayEngine::from_bpack(Bpack::from_bytes(bytes).unwrap())
    }

    #[test]
    fn federated_mount_routes_and_packs_across_multiple_bpacks() {
        let tok = O200kTokenizer::new();
        let mut fed = FederatedMount::new();
        fed.mount(
            "code",
            PackDomain::Code,
            make_engine(
                &tok,
                "code",
                &[
                    "fn parse_header() parses the 64-byte BPACK header in src/bpack.rs.",
                    "struct OverlayEngine manages base bpack and delta store.",
                ],
            ),
        );
        fed.mount(
            "wiki",
            PackDomain::Knowledge,
            make_engine(
                &tok,
                "wiki",
                &[
                    "Tokyo is the capital city of Japan.",
                    "Mount Fuji is the tallest mountain in Japan.",
                ],
            ),
        );

        let code_pack =
            fed.pack(&tok, "How does parse_header() work in src/bpack.rs?", &[], 64, 8);
        assert!(!code_pack.hits.is_empty());
        assert_eq!(code_pack.hits[0].mount_name, "code");
        assert!(code_pack.total_tokens <= 64);

        let wiki_pack = fed.pack(&tok, "What is the capital city of Japan?", &[], 64, 8);
        assert!(!wiki_pack.hits.is_empty());
        assert_eq!(wiki_pack.hits[0].mount_name, "wiki");
        assert!(wiki_pack.total_tokens <= 64);
    }

    #[test]
    fn persistent_worker_pool_reuses_threads_and_preserves_conflicts_in_pack_dedup() {
        let tok = O200kTokenizer::new();
        let mut fed = FederatedMount::new();
        fed.mount(
            "s1",
            PackDomain::Knowledge,
            make_engine(&tok, "s1", &["Pro subscription tier costs 8 dollars per month."]),
        );
        fed.mount(
            "s2",
            PackDomain::Knowledge,
            make_engine(&tok, "s2", &["Pro subscription tier costs 8 dollars a month."]),
        );
        fed.mount(
            "s3",
            PackDomain::Knowledge,
            make_engine(&tok, "s3", &["Basic subscription tier costs 4 dollars per month."]),
        );

        for _ in 0..16 {
            let p = fed.pack_dedup_default(&tok, "subscription tier costs dollars month", &[], 128, 8);
            assert_eq!(p.hits.len(), 2);
        }
        if std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            >= 2
        {
            assert_eq!(fed.pool_dispatch_count(), 16);
        }

        std::thread::scope(|s| {
            for _ in 0..4 {
                s.spawn(|| {
                    let hits = fed.search(&tok, "subscription tier costs dollars", &[], 8);
                    assert_eq!(hits.len(), 3);
                });
            }
        });
    }

    #[test]
    fn multi_wave_stigmergic_blackboard_relays_memory_to_code_to_knowledge() {
        let tok = O200kTokenizer::new();
        let mut fed = FederatedMount::new();
        fed.mount(
            "incidents",
            PackDomain::Memory,
            make_engine(
                &tok,
                "incidents",
                &["昨日の決済障害で handle_checkout がタイムアウトした。"],
            ),
        );
        fed.mount(
            "code_ast",
            PackDomain::Code,
            make_engine(
                &tok,
                "code_ast",
                &[
                    "fn handle_checkout calls charge_stripe_gateway and write_receipt.",
                    "fn render_footer formats copyright text.",
                ],
            ),
        );
        fed.mount(
            "infra_ops",
            PackDomain::Knowledge,
            make_engine(
                &tok,
                "infra_ops",
                &[
                    "charge_stripe_gateway routes outbound traffic to pay-gw-02 with a 3000ms deadline.",
                    "mail-relay-01 runs in eu-west-1.",
                ],
            ),
        );

        let flat = fed.pack_dedup_default(&tok, "昨日の決済障害のルーティング先と制限時間は？", &[], 200, 12);
        assert!(
            !flat.text.contains("pay-gw-02"),
            "1-wave flat unexpectedly reached wave 3: {}",
            flat.text
        );

        let stig = fed.pack_stigmergic(&tok, "昨日の決済障害のルーティング先と制限時間は？", &[], 200, 12, 3);
        assert_eq!(
            stig.waves_fired, 3,
            "expected 3 waves, got: {:?}",
            stig.activated_shards
        );
        assert!(stig.blackboard_symbols.iter().any(|s| s == "handle_checkout"));
        assert!(stig
            .blackboard_symbols
            .iter()
            .any(|s| s == "charge_stripe_gateway"));
        assert!(
            stig.intrinsic_premise.contains("pay-gw-02"),
            "premise: {}",
            stig.intrinsic_premise
        );
        assert!(
            stig.intrinsic_premise.contains("3000ms"),
            "premise: {}",
            stig.intrinsic_premise
        );
    }

    #[test]
    fn worker_pool_partial_spawn_failure_exits_cleanly_without_deadlock() {
        let exited = Arc::new(AtomicUsize::new(0));
        let exited_clone = Arc::clone(&exited);
        let pool = ShardWorkerPool::try_new_with_spawner(4, move |worker_id, f| {
            if worker_id == 2 {
                return Err(io::Error::other("simulated thread spawn failure"));
            }
            let counter = Arc::clone(&exited_clone);
            std::thread::Builder::new()
                .name(format!("babelea-fed-test-{worker_id}"))
                .spawn(move || {
                    f();
                    counter.fetch_add(1, Ordering::SeqCst);
                })
        });
        assert!(pool.is_none());
        assert_eq!(
            exited.load(Ordering::SeqCst),
            2,
            "all already-spawned workers must exit cleanly on partial spawn failure"
        );
    }

    #[test]
    fn scoped_fallback_runs_sequentially_and_matches_search() {
        let tok = O200kTokenizer::new();
        let mut fed = FederatedMount::new();
        for idx in 0..4 {
            fed.mount(
                format!("shard_{idx}"),
                PackDomain::Knowledge,
                make_engine(
                    &tok,
                    &format!("shard_{idx}"),
                    &[&format!("Shard {idx} handles routing_target_{idx} traffic.")],
                ),
            );
        }

        let fallback_hits = fed.search_scoped_fallback(&tok, "routing_target_2 traffic", &[], 8);
        assert!(!fallback_hits.is_empty());
        assert!(fallback_hits.iter().any(|h| h.mount_name == "shard_2"));
    }

    #[test]
    fn domain_multiplier_respects_word_and_extension_boundaries() {
        // "ago" inside "Chicago" and "last week" inside "blast weekly" must not boost Memory.
        assert_eq!(
            FederatedMount::domain_multiplier("Chicago weather forecast", PackDomain::Memory),
            1.0
        );
        assert_eq!(
            FederatedMount::domain_multiplier("blast weekly newsletter", PackDomain::Memory),
            1.0
        );
        assert_eq!(
            FederatedMount::domain_multiplier("incident 3 days ago?", PackDomain::Memory),
            1.35
        );
        assert_eq!(
            FederatedMount::domain_multiplier("last week's incident", PackDomain::Memory),
            1.35
        );

        // ".go" inside "example.gov" and ".rs" inside "feed.rss" must not boost Code.
        assert_eq!(
            FederatedMount::domain_multiplier("Check example.gov and feed.rss", PackDomain::Code),
            0.95
        );
        assert_eq!(
            FederatedMount::domain_multiplier("Check data.tsv and notes.rst", PackDomain::Code),
            0.95
        );
        assert_eq!(
            FederatedMount::domain_multiplier("Inspect main.go and src/lib.rs?", PackDomain::Code),
            1.35
        );
        assert_eq!(
            FederatedMount::domain_multiplier("Edit app.py:42 and index.ts", PackDomain::Code),
            1.35
        );
    }

    #[test]
    fn stigmergic_truncated_wave_candidates_remain_eligible_for_later_waves() {
        let tok = O200kTokenizer::new();
        let mut fed = FederatedMount::new();
        fed.mount(
            "mem",
            PackDomain::Memory,
            make_engine(
                &tok,
                "mem",
                &["Yesterday alpha_hub triggered an alert."],
            ),
        );
        // 6 high-priority facts in `code` + 1 fact in `ops` that also mentions alpha_hub
        // and resonates with `beta_sink` posted by Wave 2's top frontier.
        fed.mount(
            "code",
            PackDomain::Code,
            make_engine(
                &tok,
                "code",
                &[
                    "fn alpha_hub calls beta_sink for primary dispatch.",
                    "fn alpha_hub calls worker_one for batching.",
                    "fn alpha_hub calls worker_two for batching.",
                    "fn alpha_hub calls worker_three for batching.",
                    "fn alpha_hub calls worker_four for batching.",
                    "fn alpha_hub calls worker_five for batching.",
                ],
            ),
        );
        fed.mount(
            "ops",
            PackDomain::Knowledge,
            make_engine(
                &tok,
                "ops",
                &[
                    "fn beta_sink handles alpha_hub overflow and routes to gamma-node-99.",
                ],
            ),
        );

        let (coalition, waves_fired, _, _) =
            fed.search_stigmergic(&tok, "Yesterday alpha_hub alert", &[], 20, 3);
        assert!(waves_fired >= 2);
        let texts: Vec<String> = coalition.iter().map(|h| tok.decode(&h.tokens)).collect();
        assert!(
            texts.iter().any(|t| t.contains("gamma-node-99")),
            "truncated Wave-2 candidate must remain eligible for Wave 3, got: {texts:?}"
        );
    }


    #[test]
    fn issue_82_stigmergic_wave1_blocks_attr_trap_u4_trap_and_weak_single_word_boost() {
        let tok = O200kTokenizer::new();
        let mut fed = FederatedMount::new();
        fed.mount(
            "catalog",
            PackDomain::Knowledge,
            make_engine(
                &tok,
                "catalog",
                &[
                    "青い折りたたみ傘の在庫は stock_umbrella_01 で管理されている。",
                    "赤いレインコートは雨天用ギアである。",
                    "黒いバックパックは防水仕様である。",
                    "決済APIの担当者は高橋であり、handle_checkout を保守している。",
                    "認証APIの担当者は佐藤である。",
                    "通知APIの担当者は鈴木である。",
                ],
            ),
        );
        fed.mount(
            "common_docs",
            PackDomain::Knowledge,
            make_engine(
                &tok,
                "common_docs",
                &[
                    "共通設定は cfg_loader_01 を呼び出す。",
                    "共通設定のバックアップ手順。",
                    "共通設定の履歴ログ。",
                    "共通設定の監視アラート。",
                    "独立ドキュメントのメモ。",
                ],
            ),
        );
        fed.mount(
            "downstream",
            PackDomain::Code,
            make_engine(
                &tok,
                "downstream",
                &[
                    "stock_umbrella_01 connects to warehouse-east-03 with 42 units.",
                    "fn handle_checkout calls charge_stripe_gateway.",
                    "fn cfg_loader_01 loads default_timeout_ms from disk.",
                ],
            ),
        );

        // 1. Interrogative attribute trap (asks price without price evidence):
        // must be blocked at Wave 1 without firing Wave 2-3.
        let price_trap = fed.pack_stigmergic(
            &tok,
            "青い折りたたみ傘の値段はいくらですか？",
            &[],
            200,
            12,
            3,
        );
        assert!(price_trap.passthrough, "price attr_trap must passthrough");
        assert_eq!(
            price_trap.waves_fired, 0,
            "price attr_trap must not fire waves, got: {:?}",
            price_trap.activated_shards
        );
        assert!(price_trap.pack.hits.is_empty());

        // 2. U4 possessive trap (asks 自宅住所 when only 担当者 is known):
        // must be blocked at Wave 1 without firing Wave 2-3.
        let poss_trap = fed.pack_stigmergic(
            &tok,
            "決済APIの担当者の自宅住所はどこですか？",
            &[],
            200,
            12,
            3,
        );
        assert!(poss_trap.passthrough, "U4 possessive trap must passthrough");
        assert_eq!(
            poss_trap.waves_fired, 0,
            "U4 possessive trap must not fire waves, got: {:?}",
            poss_trap.activated_shards
        );
        assert!(poss_trap.pack.hits.is_empty());

        // 3. High-df single common 2-char word match ("設定", df=4/5 -> raw_sc < 1.5):
        // previously u_hits * 2.5 boosted score >= 1.5 and bypassed Wave 1 gate.
        let weak_single = fed.pack_stigmergic(
            &tok,
            "設定 ランチ 音楽",
            &[],
            200,
            12,
            3,
        );
        assert!(
            weak_single.passthrough,
            "weak single-word match with raw_sc < 1.5 must passthrough, got: {}",
            weak_single.intrinsic_premise
        );
        assert_eq!(
            weak_single.waves_fired, 0,
            "weak single-word match must not fire waves"
        );
        assert!(weak_single.pack.hits.is_empty());
    }
}

pub mod epistemic_diff;
pub mod epistemic_merge;
pub mod peer_handoff;
