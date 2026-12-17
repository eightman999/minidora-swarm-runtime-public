"""General-purpose non-translation corpora for honest calibration, evaluation, and OOD shift testing.

Explicitly contains ZERO English-Japanese translation pairs and ZERO memorized lookup dictionaries.
Three distinct domains:
  - Domain A (Prose): Technical/scientific computer systems & algorithms prose (split into calib vs eval)
  - Domain B (Code): Real Python & Rust systems code snippets (held-out OOD domain)
  - Domain C (Structured/Synthetic): Logs, mathematical formulas, JSON-like records (strict OOD shift)
"""
from __future__ import annotations

DOMAIN_A_CALIB: tuple[str, ...] = (
    "Virtual memory subsystems map process address spaces onto physical frames using multi-level page tables and translation lookaside buffers.",
    "Segmented least recently used caches separate probationary entries from protected working sets so sequential scans do not evict hot blocks.",
    "Non-volatile memory express solid-state drives expose deep submission queues that benefit from asynchronous batched reads and offset sorting.",
    "Rotary spinning magnetic disks incur mechanical seek and rotational latency penalties whenever random small reads scatter across tracks.",
    "Fast Walsh-Hadamard transforms rotate high-dimensional feature vectors orthogonally in O(D log D) additions without storing dense matrices.",
    "Randomized binary quantization compresses normalized residuals into one bit per coordinate while preserving inner product error bounds.",
    "Mixture-of-Experts neural layers route each token to a sparse subset of feed-forward subnetworks using learned gating logits and biases.",
    "Conditional memory modules index static n-gram embedding tables via deterministic prime-modulus hashing across multiple independent heads.",
    "Manifold-constrained hyper-connections project multi-stream residual mixing matrices onto the Birkhoff polytope through Sinkhorn iterations.",
    "Pinned host memory enables direct memory access transfers over PCI Express concurrently with graphics processor kernel execution streams.",
    "Hierarchical roofline models characterize throughput limits across compute bandwidth, high-bandwidth memory, host interconnects, and storage.",
    "Count-Min sketches approximate item access frequencies within sublinear memory using pairwise independent hash functions and periodic halving.",
    "Adaptive expert pruning reduces per-token feed-forward bandwidth when top gating probabilities concentrate sharply on two dominant experts.",
    "Deterministic cryptographic digests detect silent file drift across immutable model shards before any byte-offset reads are dispatched.",
    "Linear attention recurrences maintain fixed-size associative key-value states per head using input-dependent exponential decay gates.",
    "Elevator disk scheduling sorts pending storage offsets monotonically so actuator heads sweep sequentially across contiguous cylinders.",
    "Asymmetric inner-product estimation quantizes query vectors to four bit planes and evaluates bitwise intersections with hardware popcount.",
    "Speculative prefetching hides storage latency only when lead time exceeds transfer duration and prediction precision stays above the roofline.",
    "Closed-loop feedback governors monitor rolling cache hit precision and throttle speculative admission whenever distribution shift occurs.",
    "Feed-forward transformer layers behave as unnormalized key-value memories where input rows detect patterns and output columns update residuals.",
    "Block-wise floating-point quantization pairs four-bit mantissa nibbles with shared power-of-two exponents over thirty-two element groups.",
    "Context-aware RMS-normalized gating modulates external memory injections according to cosine alignment with the active residual stream.",
    "Inverted file indices partition embedding spaces around coarse cluster centroids so approximate nearest-neighbor scans touch few lists.",
    "Co-activation matrices across adjacent transformer layers reveal temporal and structural locality in expert selection trajectories.",
)

DOMAIN_A_EVAL: tuple[str, ...] = (
    "Page cache eviction via POSIX_FADV_DONTNEED ensures cold storage benchmarks measure physical media latency rather than kernel RAM hits.",
    "Direct memory-mapped and pread shard readers avoid duplicating multi-hundred-gigabyte parameter archives across local storage tiers.",
    "Multi-peer recurrent controllers combine local lexical windows, full sequence context, and delimiter boundaries to gauge routing uncertainty.",
    "When expert weights stay packed in four-bit format inside GPU memory, cache slot capacity expands nearly fourfold over sixteen-bit storage.",
    "Exact rescoring of a compact candidate shortlist recovers near-perfect recall while transferring less than one percent of an embedding table.",
    "Logit Kullback-Leibler divergence against an exact partial-layer oracle quantifies functional degradation far better than cosine similarity alone.",
    "Dynamic activation quantization scales thirty-two-element hidden slices by power-of-two factors prior to low-precision matrix multiplication.",
    "Byte-level recurrent encoders operate uniformly across natural language prose, structured telemetry, and source code without language templates.",
    "Cold random reads across ninety-five-gigabyte spinning-disk tables stall for half a second unless hot rows are promoted into Optane or RAM.",
    "Zipfian activation skew means a small popularity prior can outperform uniform random routing, making popularity a mandatory baseline.",
    "Order-one Markov transition tables predict next-layer experts purely from previous-layer activations with negligible computational overhead.",
    "Pre-gating projects layer L hidden states directly through layer L plus one gating weights to overlap expert transfers with attention compute.",
)

DOMAIN_B_CODE_OOD: tuple[str, ...] = (
    "fn fwht_1024(buf: &mut [f32]) { let mut h = 1; while h < 1024 { for i in (0..1024).step_by(h*2) { for j in i..i+h { let (x, y) = (buf[j], buf[j+h]); buf[j] = x + y; buf[j+h] = x - y; } } h *= 2; } }",
    "def dequant_fp4(packed, scale, lut): low = lut[(packed & 15).long()]; high = lut[(packed >> 4).long()]; return (torch.stack((low, high), -1).reshape(-1, 32) * scale.reshape(-1, 1))",
    "pub fn read_exact_at(file: &File, offset: u64, buf: &mut [u8]) -> io::Result<()> { let mut done = 0; while done < buf.len() { let n = file.read_at(&mut buf[done..], offset + done as u64)?; if n == 0 { break; } done += n; } Ok(()) }",
    "class SegmentedLRU: def __init__(self, cap): self.prot = OrderedDict(); self.prob = OrderedDict(); self.prot_cap = int(cap * 0.8); self.prob_cap = cap - self.prot_cap",
    "for layer_idx in range(8): scores = F.softplus(F.linear(x, gate_w)).sqrt(); topk = (scores + gate_b).topk(6, dim=-1).indices; weights = scores.gather(1, topk)",
    "struct SectionEntry { section_id: u32, flags: u32, offset: u64, len: u64, sha256_prefix: u64 }",
    "with torch.cuda.stream(prefetch_stream): dst_gpu.copy_(src_pinned_ram, non_blocking=True); ready_event.record(prefetch_stream)",
    "SELECT shard_id, layer, expert_id, COUNT(*) AS hits FROM expert_traces WHERE latency_ms > 5.0 GROUP BY 1, 2, 3 ORDER BY hits DESC LIMIT 32;",
    "export CARGO_TARGET_X86_64_UNKNOWN_LINUX_MUSL_RUSTFLAGS='-C linker=rust-lld'; cargo build --offline --release --target x86_64-unknown-linux-musl",
    "async fn handle_rpc(line: &str, state: &mut RuntimeState) -> JsonValue { match parse_json(line) { Ok(req) => dispatch(req, state), Err(e) => rpc_err(-32700, &e) } }",
)

DOMAIN_C_SYNTHETIC_OOD: tuple[str, ...] = (
    "{\"ts\":1765934401,\"host\":\"node-a\",\"tier\":\"L1_VRAM\",\"slot\":247,\"evictions\":12,\"read_bytes\":18800640,\"hit_rate\":0.942}",
    "2026-12-17T01:40:12Z WARN io_governor precision=0.281 threshold=0.350 action=raise_tau_pref old_tau=0.22 new_tau=0.45",
    "E[|x_hat - x|^2] <= (1/D) * ||r||_2^2 * (pi/2 - 1), where D=5120, nlist=1024, nprobe=16, rerank_k=64, B_query=4",
    "PCIe Gen3 x16 theoretical=15.75 GB/s; measured_unpinned=1.62 GB/s; measured_pinned=6.84 GB/s; SATA_MX500=0.31 GB/s; HDD_7200=0.011 MB/s_rand",
    "shard=00047 layer=1 rows=384006168 primes=[16000057,16000061,16000069,16000097] stride_w=256 stride_s=8 fused=264B",
    "SEQ_ALPHA_019 :: 0x7F3A -> 0xB81C :: checksum=5e795aa0798a65f8 :: crc=OK :: delta_kl=0.00142 :: cos=0.9987",
    "metric,tier,p50_ms,p95_ms,p99_ms,vram_mib,read_bytes\nslru_packed_fp4,L1,3.62,4.11,11.84,6820,0\nlru_bf16,L3,58.40,79.10,84.22,6840,112803840",
    "matrix[5120x2304] -> blocks[5120x72] * ue8m0_scale -> silu(clamp(gate, max=10.0)) * clamp(up, -10.0, 10.0) -> w2[2304x5120]",
)


def get_corpus(name: str) -> list[str]:
    if name == "calib":
        return list(DOMAIN_A_CALIB)
    if name == "eval_prose":
        return list(DOMAIN_A_EVAL)
    if name == "ood_code":
        return list(DOMAIN_B_CODE_OOD)
    if name == "ood_synthetic":
        return list(DOMAIN_C_SYNTHETIC_OOD)
    if name == "all_eval":
        return list(DOMAIN_A_EVAL) + list(DOMAIN_B_CODE_OOD) + list(DOMAIN_C_SYNTHETIC_OOD)
    raise ValueError(f"Unknown corpus: {name}")
