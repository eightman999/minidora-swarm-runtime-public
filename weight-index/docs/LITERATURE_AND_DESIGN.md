# Minidora-Swarm × Static Weight Indexing: Literature Survey & System Architecture

This document records the design and evaluation plan. See the [runtime guide and measurements](../README.md) for the implemented CLI, actual index size, and observed results.

---

## 1. Executive Summary

Large Mixture-of-Experts (MoE) and conditional-memory LLMs (such as **DeepSeek-V4.1-Flash-1214**, 510.29 GB total, of which **265.06 GB across 12 verified shards** reside on the reference host) store vast structured knowledge inside **static, immutable weights**—token/output embeddings, fine-grained FP4 MoE experts, and massive $O(1)$-addressed FP8 Engram N-gram memory tables. Executing all 40 layers on a 12 GB consumer GPU is impossible without crippling PCIe/storage stalls, yet naive prior work fell into two traps:
1. **Unindexed full-matrix or FP32 caching** (e.g., an earlier prototype caching only `cap=9` FP32 experts at 141.6 MB each, causing 53–83 ms SATA SSD misses and 545 ms HDD Engram stalls).
2. **Potemkin-village shortcuts** (e.g., memorized 4,000-term lookup tables or gradient-forced Q-vector byte puppetry).

Grounded in **23 primary research papers (2024–2026 + key foundations)** and **direct empirical profiling of the reference host**, this document specifies a clean, principled, general-purpose **Minidora-Swarm × Static Weight Index** runtime:

1. **Zero-Duplication Sidecar Index (`.widx v1`, ~180 MB total):** Indexes immutable `.safetensors` shards by exact `(shard_id, byte_offset, byte_len)` without duplicating 265 GB of weights. Combines **RaBitQ 1-bit rotated binary codes + coarse IVF centroids** (SIGMOD 2024/2025) for sub-millisecond retrieval over `embed.weight` (`129,280 × 5,120`), `head.weight` (`129,280 × 5,120`), and `3,072` MoE expert key-prototypes (`L0–L7 × 384`), plus exact $O(1)$ deterministic **Engram N-gram** hashing (`L1` & `L14`, 384M rows each).
2. **Three-Tier Hardware-Aware Weight Cache:**
   - **MoE Experts:** Stores GPU-cached experts in **native packed FP4 + UE8M0 format (`18.80 MB/expert`)** instead of BF16 (`70.78 MB`) or FP32 (`141.56 MB`), expanding RTX 3060 VRAM capacity **3.76×–7.53×** (`256–320` packed experts in 4.8–6.0 GB VRAM, plus a `16`-slot FP16 hot-slab for zero-dequant hits, backed by a `640`-slot pinned-RAM L2 cache that cuts VRAM-miss latency from **53–83 ms SATA SSD** down to **~2–4 ms pinned H2D**). Uses **Segmented LRU (SLRU) / W-TinyLFU** (80% protected / 20% probationary) to prevent bursty MoE thrashing and speculative prefetch pollution.
   - **Engram N-Gram Tables:** Eliminates the empirically measured **545.24 ms** cold HDD seek penalty (48 random seeks for 24 rows) via (a) L1 RAM + L2 Optane or NVMe fused 264-byte hot-row caching (**0.27 ms warm — 2,012× speedup**), (b) offset-sorted batch `pread` (elevator scheduling) on HDD misses, and (c) $O(1)$ pre-layer-0 async prefetching directly from input token IDs.
3. **Principled Minidora-Swarm Routing & Prefetching (with Honest Baselines):** Uses the frozen 8.17M-parameter Minidora GLA (`d=256`) as a lightweight 3-peer swarm controller for **confidence-gated probationary prefetching** and **adaptive top-$k$ expert budgeting**—evaluated head-to-head against strong non-trivial baselines (exact native-gate top-6 oracle, demand-only LRU/SLRU, global popularity prior, order-1 Markov/persistence prefetcher, native-gate pre-gating, and 1-peer solo Minidora) plus mandatory **anti-Potemkin negative controls** (cold `POSIX_FADV_DONTNEED` + `/proc/self/io`, permuted experts, salt-shifted Engram rows, clone/adversarial peers, and OOD distribution shift).
4. **Pure-`std` Rust + PyTorch/CUDA Split:** A zero-external-crate Rust 1.100.1 musl engine (`FileExt::read_at` `pread`, RaBitQ scanner, Engram hasher, SLRU cache directory, optional MCP bridge into `engine/`) paired with a PyTorch CUDA worker on the reference host that owns VRAM slabs, FP4/FP8+UE8M0 dequantization, `L0–L7` partial execution, and Minidora GLA inference.

---

## 2. Primary Literature Survey (2024–2026)

We group the 23 primary papers into four axes that directly govern our design.

### 2.1 Conditional Memory, Static Table Lookup & Ultra-Sparse Memory Networks

| # | Paper (Year) | Authors | Identifier / URL | Core Mechanism | Direct Transfer to Minidora-Swarm × Static Weight Index |
|---|---|---|---|---|---|
| 1 | **Conditional Memory via Scalable Lookup: A New Axis of Sparsity for Large Language Models (Engram)** (Jan 2026) | Xin Cheng, Wangding Zeng, Damai Dai et al. (PKU & DeepSeek-AI) | [arXiv:2601.07372](https://arxiv.org/abs/2601.07372) | Adds deterministic $O(1)$ multi-head hashed $N$-gram static embedding tables alongside MoE; context-aware RMS-normalized gating fuses retrieved values into the residual stream; establishes a U-shaped MoE/Engram sparsity scaling law and demonstrates that deterministic addressing enables host/tiered offloading and prefetching before layer execution. | Directly explains and governs `model-00047` (`layers.1.engram`) and `model-00048` (`layers.14.engram`) on the reference host. Because Engram indices depend *only* on compressed input token IDs, we compute all 24 row hashes before L0 executes and prefetch asynchronously into RAM/Optane. |
| 2 | **mHC: Manifold-Constrained Hyper-Connections** (Dec 2025) | Zhenda Xie, Yixuan Wei, Wenfeng Liang et al. (DeepSeek-AI) | [arXiv:2512.24880](https://arxiv.org/abs/2512.24880) | Projects $m$-stream residual hyper-connections (`hc_mult=4`) onto the Birkhoff polytope (doubly stochastic matrices via Sinkhorn-Knopp iterations) to preserve identity-mapping stability at scale with ~6.7% overhead. | Governs exact 4-stream residual mixing (`hc_attn_*`, `hc_ffn_*`, 20 Sinkhorn steps) across `L0–L7` on the reference host, ensuring our partial-layer functional oracle is bit-faithful to DeepSeek-V4.1-Flash. |
| 3 | **Mixture of A Million Experts (PEER)** (Jul 2024) | Xu Owen He (Google DeepMind) | [arXiv:2407.04153](https://arxiv.org/abs/2407.04153) | Parameter Efficient Expert Retrieval: uses product-key indexing to sparsely retrieve from $10^6+$ single-neuron FFN experts in $O(\sqrt{N})$ routing cost, decoupling memory capacity from per-token FLOPs. | Inspires treating static FFN weights as fine-grained addressable key-value slots indexed by structured sub-space codes rather than monolithic dense blocks. |
| 4 | **Ultra-Sparse Memory Network (UltraMem)** (Nov 2024) & **UltraMemV2** (Aug 2025) | ByteDance Seed Research | [arXiv:2411.12364](https://arxiv.org/abs/2411.12364), [arXiv:2508.18756](https://arxiv.org/abs/2508.18756) | Replaces high-bandwidth MoE decoding with Tucker-decomposed query-key memory lookup across millions of static value slots (UltraMemV2 scales to 120B with FFN-value refinement), achieving MoE parity at dramatically lower memory-access cost. | Motivates decoupling *cheap routing/index lookup* (tiny key prototypes in RAM/VRAM) from *sparse value fetch* (selective `pread` of only winning expert/Engram payloads). |
| 5 | **Memory³: Language Modeling with Explicit Memory** (Jul 2024) | Hongkang Yang et al. | [arXiv:2407.01178](https://arxiv.org/abs/2407.01178) | Formalizes explicit externalized static memory as a third memory hierarchy alongside implicit weights and working KV state, keeping active neural compute focused on routing/reasoning. | Matches our separation of frozen small-model state (Minidora GLA 8.17M working/routing state) from indexed static knowledge weights (DeepSeek shards). |

### 2.2 MoE Expert Offloading, Multi-Tier Caching & Predictive Prefetching

| # | Paper (Year) | Authors | Identifier / URL | Core Mechanism | Direct Transfer to Our Architecture |
|---|---|---|---|---|---|
| 6 | **Pre-gated MoE: An Algorithm-System Co-Design for Fast and Scalable Mixture-of-Expert Inference** (ISCA 2024) | Ranggi Hwang, Jianyu Wei, Shijie Cao, Changho Hwang, Xiaohu Tang, Ting Cao, Mao Yang | [arXiv:2308.12066](https://arxiv.org/abs/2308.12066) | Uses layer $l$'s representation to pre-gate and prefetch layer $l+1$'s experts, overlapping PCIe transfer with layer $l$ compute. | Forms our **strong Baseline #6** (native pre-gating: projecting layer $l$ residual through layer $l+1$'s frozen `ffn.gate.weight`) and inspires async CUDA-stream overlap. |
| 7 | **Fast Inference of Mixture-of-Experts Language Models with Offloading (Mixtral-offloading)** (Dec 2023 / 2024) | Artyom Eliseev, Denis Mazur | [arXiv:2312.17238](https://arxiv.org/abs/2312.17238) | Consumer-GPU MoE offloading pairing quantized expert storage with a GPU LRU cache and speculative cross-layer expert prefetching. | Forms our **Baseline #2** (demand-only LRU) and validates keeping experts quantized across the PCIe bus and inside VRAM cache. |
| 8 | **MoE-Infinity: Offloading-Efficient MoE Model Serving** (2024/2025) | Leyang Xue, Yao Fu, Zhan Lu, Luo Mai, Mahesh K. Marina | [arXiv:2401.14361](https://arxiv.org/abs/2401.14361) | Request-level Expert Activation Matrix (EAM) tracing captures skewed reuse, group co-activation, and temporal locality to drive priority-based prefetching and cache replacement. | Motivates tracking per-layer activation frequency + co-activation matrices for our W-TinyLFU / SLRU admission policy and Order-1 Markov baseline. |
| 9 | **SwapMoE: Serving Off-the-shelf MoE-based Large Language Models with Tunable Memory Budget** (ACL 2024) | Rui Kong, Yuanchun Li, Qingtian Feng, Weijun Wang et al. | [arXiv:2308.15030](https://arxiv.org/abs/2308.15030) | Maintains a fixed-budget set of resident "Virtual Experts" in GPU memory, adapting expert residency to workload locality instead of thrashing on every token miss. | Motivates our **cache-aware / budget-aware selective reading** mode and hard VRAM ceiling enforcement on RTX 3060 12 GB. |
| 10 | **Fiddler: CPU-GPU Orchestration for Fast Inference of Mixture-of-Experts Models** (ICLR 2025) | Keisuke Kamahori, Yile Gu, Kan Zhu, Baris Kasikci | [arXiv:2402.07033](https://arxiv.org/abs/2402.07033) | Exploits the roofline insight that for single-token / small-batch misses, transferring a huge expert over PCIe can exceed executing it on CPU—orchestrating CPU vs GPU execution by batch size and locality. | Guides our **L2 Pinned-RAM vs L3 SSD cost model**: on the reference host, pinned H2D (2–4 ms) + GPU FP4 dequant (3.6 ms) beats i5-9400F CPU matmul for packed FP4 experts, whereas SATA SSD cold reads (53–83 ms) dominate and must be hidden via L2 RAM + prefetching. |
| 11 | **AdapMoE: Adaptive Sensitivity-based Expert Gating and Management for Efficient MoE Inference** (Aug 2024) | Shuzhang Zhong et al. | [arXiv:2408.10284](https://arxiv.org/abs/2408.10284) | Dynamically reduces the number of activated experts per token/layer based on gating-score sensitivity and adapts cache allocation across layers. | Directly justifies our **adaptive top-$k \in \{0, 2, 4, 6\}$ selective reading policy**: when top-2 gate scores dominate (high margin / low swarm entropy), skipping lower-weight experts saves I/O with minimal functional fidelity loss. |
| 12 | **ProMoE: Fast MoE-based LLM Serving using Proactive Caching** (Oct 2024 / 2025) | Xiaoniu Song et al. | [arXiv:2410.22134](https://arxiv.org/abs/2410.22134) | Replaces passive LRU with learned stride/lookahead predictors evaluated by **GOODPRED** (joint accuracy + lead-time metric), taking weight transfers off the critical path. | We adopt **GOODPRED** (prefetch precision, recall, and lead-time coverage) as a core metric in Section 6 so prefetching is judged on actual stall reduction, not raw hit count. |
| 13 | **HOBBIT: A Mixed Precision Expert Offloading System for Fast MoE Inference** (Nov 2024 / 2025) | Peng Tang et al. | [arXiv:2411.01433](https://arxiv.org/abs/2411.01433) | Substitutes lower-precision experts on cache misses for less critical activations, achieving up to 9.93× decoding speedup via token-level dynamic loading, layer-level adaptive prefetch, and sequence-level caching. | Reinforces keeping experts in **native packed FP4+UE8M0 (`18.80 MB`)** across SSD→RAM→VRAM and reserving full FP16/BF16 dequantized slots (`70.78 MB`) strictly for the tiny L0 hot-slab. |
| 14 | **MoE-Lightning: High-Throughput MoE Inference on Memory-constrained GPUs** (ASPLOS 2025) | Shiyi Cao, Shu Liu, Tyler Griggs, Peter Schafhalter, Xiaoxuan Liu, Ying Sheng, Joseph E. Gonzalez, Matei Zaharia, Ion Stoica | [arXiv:2411.11217](https://arxiv.org/abs/2411.11217) | Introduces a **Hierarchical Roofline Model (HRM)** and **CGOPipe** (CPU–GPU–I/O pipelined paged weights) for memory-constrained GPUs. | Guides our two-stream CUDA execution pipeline (Stream 0: compute & dequant; Stream 1: async pinned-RAM→VRAM prefetch) and roofline accounting of VRAM/PCIe/SSD/HDD bottlenecks. |
| 15 | **DuoServe-MoE: Dual-Phase Expert Prefetch and Caching for LLM Inference QoS Assurance** (Sep 2025 – Apr 2026) | — | [arXiv:2509.07379](https://arxiv.org/abs/2509.07379) | Decouples prefill (dense multi-expert batching with two-stream CUDA overlap) from decode (sparse lightweight offline-trained layer predictor without modifying base weights). | Directly shapes our dual-mode runtime: batched sorted expert loading during prefill/sequence ingestion vs confidence-gated lookahead prefetching during step-by-step decoding. |
| 16 | **MoE-SpeQ: Speculative Quantized Decoding with Proactive Expert Prefetching and Offloading** (Nov 2025) | Wenfeng Wang, Jiacheng Liu, Xiaofeng Hou, Xinfeng Xia, Peng Tang, Mingxuan Zhang, Chao Li, Minyi Guo | [arXiv:2511.14102](https://arxiv.org/abs/2511.14102) | Uses a **small on-device draft model** to predict upcoming token/expert trajectories for proactive host-to-GPU expert prefetching, controlled by an **Amortization Roofline Governor**. | **Closest conceptual cousin to Minidora-Swarm!** Validates using a tiny on-device model (our 8.17M Minidora GLA) to drive proactive prefetching over frozen MoE shards—*and* highlights the necessity of a closed-loop governor to stop bad prefetches from polluting the cache. |

### 2.3 FFN Key-Value Memory, Contextual Sparsity & Partial-Layer Selective Reading

| # | Paper (Year) | Authors | Identifier / URL | Core Mechanism | Direct Transfer to Our Architecture |
|---|---|---|---|---|---|
| 17 | **Transformer Feed-Forward Layers Are Key-Value Memories** (EMNLP 2021, foundational) | Mor Geva, Roei Schuster, Jonathan Berant, Omer Levy | [arXiv:2012.14913](https://arxiv.org/abs/2012.14913) | Proves FFN `W_in` rows act as pattern-matching keys and `W_out` columns act as value distributions written additively into the residual stream; early layers encode local/surface patterns while deeper layers encode abstract semantics. | Justifies indexing each MoE expert by a **key-space prototype** (combining its native `ffn.gate.weight` row + top-SVD/mean key sketch of `w1`) for zero-forward static expert retrieval, and motivates honesty about what `L0–L7` can and cannot represent without `L8–L39`. |
| 18 | **PowerInfer** (SOSP 2024) & **PowerInfer-2** (Jun 2024) | Yixin Song, Zeyu Mi, Haotong Xie, Haibo Chen (SJTU) | [arXiv:2312.12456](https://arxiv.org/abs/2312.12456), [arXiv:2406.06282](https://arxiv.org/abs/2406.06282) | Exploits power-law activation locality to keep "hot" neurons in GPU memory and cold neurons in RAM/flash via neuron-cluster I/O-compute pipelining. | Confirms heavy power-law hot/cold skew in both MoE experts and Engram rows, justifying our tiered L0/L1/L2/L3 cache hierarchy and Optane/NVMe hot-row tier. |
| 19 | **ProSparse: Introducing and Enhancing Intrinsic Activation Sparsity** (Feb 2024) | Chenyang Song, Xu Han, Zhengyan Zhang et al. (Tsinghua) | [arXiv:2402.13516](https://arxiv.org/abs/2402.13516) | Analyzes and enhances ~90% intrinsic activation sparsity for selective neuron reading without dense computation. | Informs optional intra-expert neuron/channel pruning extensions if future work moves below expert granularity. |
| 20 | **CATS: Contextually-Aware Thresholding for Sparsity** (Apr 2024) | Jeyong Lee et al. (Stanford) | [arXiv:2404.08763](https://arxiv.org/abs/2404.08763) | Post-training contextual thresholding induces ~50% SwiGLU FFN sparsity with minimal quality loss and real wall-clock GPU speedup. | Directly applicable to DeepSeek's SwiGLU experts (`silu(clamp(w1·x)) * clamp(w3·x)`) as a clean post-training sparsity baseline. |
| 21 | **LayerSkip: Enabling Early Exit Inference and Self-Speculative Decoding** (ACL 2024) | Mostafa Elhoushi, Akshat Shrivastava, Diana Liskovich et al. (Meta) | [arXiv:2404.16710](https://arxiv.org/abs/2404.16710) | Studies partial-depth execution (early-layer residual states projected to `lm_head`) as a fast draft signal before deeper verification. | Directly validates evaluating `L0–L7` partial execution + `head.weight` unembedding as a **functional partial-depth representation**, while cautioning against pretending `L0–L7` equals a full 40-layer forward pass. |
| 22 | **ShadowLLM: Predictor-based Contextual Sparsity** (EMNLP 2024) | Yash Akhauri, Ahmed F. AbouElhamayed, Zhiru Zhang, Alexander M. Rush, Mohamed S. Abdelfattah et al. | [arXiv:2406.16635](https://arxiv.org/abs/2406.16635) | A lightweight "shadow" predictor tracks context-aware structural importance across layers, outperforming magnitude-only heuristics by >15% accuracy and ~20% latency over Deja Vu. | Provides the theoretical framing for our frozen Minidora GLA acting as a **shadow predictor** alongside DeepSeek's `L0–L7` residual stream. |

### 2.4 Compact High-Dimensional Vector & Static Weight-Row Indexing

| # | Paper (Year) | Authors | Identifier / URL | Core Mechanism | Direct Transfer to Our Architecture |
|---|---|---|---|---|---|
| 23 | **RaBitQ** (SIGMOD 2024) & **Extended RaBitQ** (SIGMOD 2025) | Jianyang Gao, Cheng Long et al. (NTU) | [arXiv:2405.12497](https://arxiv.org/abs/2405.12497), [arXiv:2409.09913](https://arxiv.org/abs/2409.09913) | Applies a random orthogonal rotation $P$ to $D$-dim vectors, quantizes to 1-bit (32× compression) or arbitrary $B$-bit scalar codes with **sharp, asymptotically optimal theoretical inner-product error bounds**, evaluated via ultra-fast XOR + `popcount` + 2 FMAs. | **Replaces ad-hoc unrotated sign hashing** with mathematically grounded **RaBitQ 1-bit + coarse IVF** indexing over `embed.weight` (`129,280 × 5,120` → ~86 MB), `head.weight` (~86 MB), and `3,072` MoE expert prototypes (~2.1 MB), followed by exact BF16 `pread` rescoring of top-$R$ candidates! |

---

## 3. Reference hardware and static weights

### 3.1 Compute, memory and storage

| Resource | Reference configuration | Role |
|---|---|---|
| GPU | RTX 3060, 12 GB | Resident tensors, packed experts and CUDA execution |
| RAM | 31 GiB | Pinned expert buffers, Engram rows and the sidecar index |
| Fast storage | Intel Optane and NVMe | Engram cache and runtime files |
| SATA SSD | 61.98 GB of weights | Embedding, output head and early MoE layers |
| 7200 RPM HDD | 203.07 GB of weights | Engram tables at layers 1 and 14 |
| Worker | Python 3.12, CUDA-enabled PyTorch and Rust targeting x86-64 Linux musl | Benchmark and CLI execution |

### 3.2 Static weights

#### A. DeepSeek-V4.1-Flash-1214 Shards
- `WIDX_DEEPSEEK_DIR` holds 12 of the 48 shards, totaling 265.06 GB.
- **Architecture params (`config.json`):** `vocab_size=129280`, `hidden_size=5120`, `moe_intermediate_size=2304`, `n_routed_experts=384`, `n_shared_experts=1`, `num_experts_per_tok=6`, `scoring_func="sqrtsoftplus"`, `routed_scaling_factor=1.5`, `hc_mult=4` (mHC, 20 Sinkhorn steps), `engram_layer_ids=[1, 14]`, `engram_max_ngram_size=4`, `engram_n_heads=8`, `engram_head_dim=256`, `engram_compressed_vocab_size=99092`.

| Shard File | Media | Size | Key Tensors & Exact Shapes / Dtypes | Indexing & Caching Role |
|---|---|---:|---|---|
| `model-00002-of-00048.safetensors` | SATA SSD | 1.32 GB | `embed.weight` `BF16 [129280, 5120]` (10,240 B/row) | Selective row `pread` + RaBitQ 1-bit/IVF index (~86 MB) |
| `model-00003`..`00010` (8 shards) | SATA SSD | 59.34 GB (7.42 GB ea.) | **Layers 0..7**: per layer `384 × {w1,w2,w3}.{weight: I8 FP4, scale: F8_E8M0}` (**18.80 MB packed / 70.78 MB FP16 per expert**); `ffn.gate.weight` `BF16 [384, 5120]` (3.93 MB) + `gate.bias` `F32 [384]`; `ffn.shared_experts.{w1,w2,w3}` `F8_E4M3+E8M0` (35.42 MB); `attn.*` `F8_E4M3` (~126.7 MB; L2 also has `attn.indexer.*` + `attn.compressor.*`); `hc_attn_*`/`hc_ffn_*` (3.93 MB) | Gates + shared experts + mHC always resident in VRAM (~346 MB for L0–L7); **3,072 routed experts** indexed by exact byte offset + key-prototypes, cached across L0 FP16 / L1 packed-FP4 VRAM / L2 Pinned RAM |
| `model-00043-of-00048.safetensors` | SATA SSD | 1.32 GB | `head.weight` `BF16 [129280, 5120]`, `norm.weight` `BF16 [5120]` | Selective row `pread` + RaBitQ 1-bit/IVF index (~86 MB) for partial-depth unembedding & associative token retrieval |
| `model-00047-of-00048.safetensors` | HDD (symlink in SSD) | 101.54 GB | `layers.1.engram.embed.weight` `F8_E4M3 [384006168, 256]` (98.31 GB), `.scale` `F8_E8M0 [384006168, 8]` (3.07 GB), `wkv.weight` `F8_E4M3 [25600, 6144]` (157.29 MB), `q_weight`/`k_weight` `BF16 [4, 5120]` | $O(1)$ deterministic N-gram hash lookup (24 rows/token = 6,336 B raw); `wkv` resident in VRAM (157 MB); hot fused 264 B rows cached in L1 RAM + L2 Optane/NVMe |
| `model-00048-of-00048.safetensors` | HDD (symlink in SSD) | 101.54 GB | `layers.14.engram.embed.weight` `F8_E4M3 [384016682, 256]`, `.scale` `F8_E8M0 [384016682, 8]`, `wkv.*`, `q_weight`/`k_weight` | Same $O(1)$ static conditional memory lookup at deeper semantic N-gram table (`layer_id=14` distinct prime/multiplier set) |

#### B. Minidora GLA 8.17M (Frozen Small-Model Swarm Controller)
- `WIDX_MINIDORA_CKPT` points to the frozen checkpoint.
- **Exact Fingerprint:** `16,363,808 B` (`16.36 MB`), `131` tensors, **`8,172,068` parameters**, `sha256 = 5e795aa0798a65f8213c7e408916cda4ec2ab10bb2de8c584b6b94b0223862ce`.
- **Architecture (`d=256`):** 3-byte RGB chunk embeddings (`e0, e1, e2`), 4 recurrent backbone blocks (`blks.0..3`), 4 Gated Linear Attention blocks (`af_blocks.0..3`, 8 heads × 32 dim + causal depthwise conv1d kernel 7 + SwiGLU MLP `256→1024→256`), and `comm_router` (`layer_logits [4]`, `norm [256]`). Footprint in FP32 VRAM: **32.7 MB** (sub-millisecond forward pass on RTX 3060!).

### 3.3 Reference microbenchmarks

Direct read-only probe run on the reference host against `model-00003` (SATA SSD) and `model-00047` (Seagate HDD) with RTX 3060 CUDA:

| Operation (Real Shards on the reference host) | Payload | Measured Latency | System Implication |
|---|---:|---:|---|
| Single FP4 expert `pread` (cold SATA SSD, `experts.{0,127,255}`) | 18.80 MB | **53.37 – 83.48 ms** | **Primary MoE bottleneck** (~225–352 MB/s); MUST hide behind L1 VRAM + L2 pinned-RAM cache & async prefetching! |
| Single FP4 expert H2D transfer (unpinned pageable host → RTX 3060) | 18.80 MB | **9.93 – 13.28 ms** | Pinning L2 RAM buffers (`pin_memory()`) cuts H2D to **~2–4 ms** (PCIe Gen3 x16) and enables CUDA stream overlap. |
| Single FP4+UE8M0 → FP16 GPU dequantize (warm CUDA kernels) | 18.80 → 70.78 MB | **3.54 – 3.80 ms** | **Huge win:** caching packed FP4 in VRAM gives **3.76× more slots** than BF16 (and **7.53×** vs FP32) for only 3.6 ms compute! |
| 24 random Engram rows `pread` from Seagate HDD (48 separate seeks: 24×256 B + 24×8 B) | 6,336 B | **545.24 ms (cold)** | Spinning-disk seek wall (~11.3 ms/seek)! Unusable without caching + fused-row staging + offset-sorted batching. |
| Same 24 Engram rows warm in OS page cache | 6,336 B | **0.271 ms (warm)** | **2,012× speedup!** Proves both (a) massive value of RAM + Optane/NVMe fused 264 B cache, and (b) why cold benchmarks MUST drop page cache (`POSIX_FADV_DONTNEED`)! |

---

## 4. Concrete System Architecture (`Minidora-Swarm × Static Weight Index`)

### 4.1 High-Level Component & Process Topology

```
Mac Client (CLI / MCP stdio)
  └── SSH bridge (weight-index-ssh, or optional hook in engine/minidora-engine-ssh)
        └── Linux worker ($WIDX_ROOT)
              ├── [Rust pure-std binary: widx-server / widx-cli] (rustc 1.100.1 musl)
              │     ├── .widx v1 Builder & Integrity Verifier (SHA-256 / size / mtime)
              │     ├── RaBitQ 1-bit + IVF Scanner (u64 XOR-popcount, seeded ortho rotation)
              │     ├── Exact Byte-Offset pread Engine (FileExt::read_at, POSIX_FADV_RANDOM)
              │     ├── Deterministic Engram Hasher (compressed vocab 99,092 + 48 primes)
              │     ├── Fused 264B Engram L1 RAM + L2 Optane/NVMe Cache + Offset-Sorted HDD Batcher
              │     ├── SLRU / W-TinyLFU Cache Directory & Telemetry (/proc/self/io read_bytes)
              │     └── JSON-RPC 2.0 MCP stdio & Unix Socket Server
              │
              └── [PyTorch CUDA Worker: worker_cli.py] (RTX 3060 12 GB)
                    ├── Always-Resident GPU Statics (~1.35 GB): L0–L7 gates, shared experts, mHC, L1 Engram wkv, Minidora GLA
                    ├── L0 GPU FP16 Hot-Slab (16 slots = 1.13 GB, zero dequant)
                    ├── L1 GPU Packed-FP4 SLRU Cache (256–320 slots = 4.81–6.02 GB, 80% protected / 20% probationary)
                    ├── L2 Host Pinned-RAM Packed-FP4 SLRU Cache (640 slots = 12.03 GB DDR4)
                    ├── Two-Stream CUDA Pipeline (Stream 0: compute/dequant; Stream 1: async H2D prefetch)
                    ├── Exact FP4+UE8M0 & FP8+UE8M0 Dequant Kernels
                    ├── Partial-Layer L0–L7 MoE + L1 Engram Executor (Exact Oracle + Adaptive top-k)
                    └── Minidora GLA 8.17M 3-Peer Swarm Prefetcher & Closed-Loop Governor
```

**Strict Architectural Boundary (zero duplication of parsing or math):**
- **Rust owns** `.widx v1` format, shard verification, RaBitQ 1-bit/IVF scanning, Engram N-gram hashing, disk `pread` scheduling, L1/L2 Engram cache, and MCP/CLI transport. **Rust NEVER implements FP4/FP8/BF16 tensor math.**
- **PyTorch/CUDA owns** GPU VRAM slabs, pinned-RAM L2 expert buffers, FP4/FP8+UE8M0 dequantization, `L0–L7` forward math, and Minidora GLA 8.17M inference. **Python NEVER parses raw `.safetensors` headers at query time**—it consumes exact `(shard_id, offset, length)` descriptors or pre-fetched byte buffers from Rust over local Unix domain socket (NDJSON control + binary frame / shared file/memfd for 18.8 MB blobs).

---

### 4.2 Sidecar Binary Index Format (`.widx v1`)

**Critical Design Choice:** Unlike naive repackers, `.widx v1` is a **lightweight immutable sidecar (~180 MB total)** that **never duplicates** the 59.34 GB of MoE shards or 203.07 GB of Engram shards. It stores compact search indices + verified byte-offset directories pointing directly into the read-only `.safetensors` files.

#### Binary Layout (All Little-Endian, 4 KiB-Aligned Sections)

```
Offset 0x0000  [Header: 4096 B]
  0..4     magic = b"WIDX" (0x58444957)
  4..6     version = 1 (u16)
  6..8     flags (u16; bit0=embed_rabitq, bit1=head_rabitq, bit2=expert_rabitq, bit3=engram_meta)
  8..16    total_file_bytes (u64)
  16..24   created_unix_sec (u64)
  24..32   rabitq_seed (u64)         -- deterministic orthogonal rotation seed
  32..36   shard_count (u32)         -- 12 shards
  36..40   section_count (u32)
  40..44   embed_rows (u32 = 129280), 44..48 hidden_dim (u32 = 5120)
  48..52   num_moe_layers (u32 = 8),  52..56 experts_per_layer (u32 = 384)
  56..64   engram_l1_rows (u64 = 384006168), 64..72 engram_l14_rows (u64 = 384016682)
  72..104  header_sha256 (32 B of bytes 104..4096)
  104..616 section_table[16] × 32 B: { section_id: u32, flags: u32, offset: u64, len: u64, sha256_prefix: u64 }
  616..4096 zero-padded reserved

Section 1: SHARD_TABLE (4 KiB aligned)
  12 entries: { shard_id: u16, media_tier: u8 (0=optane,1=nvme,2=ssd,3=hdd), reserved: u8,
                file_size: u64, mtime_ns: u64, st_data_base: u64 (8 + safetensors_header_len),
                sha256: [u8; 32], path_len: u16, path_utf8: [u8; path_len] }
  * On open, Rust verifies (file_size, mtime_ns) of every shard (and optional full SHA-256 on SSD shards) -> hard error on drift!

Section 2: EXPERT_OFFSET_DIR (4 KiB aligned; 3,072 entries × 96 B = 294,912 B ≈ 288 KiB)
  Indexed directly by `layer * 384 + expert_id` (0..3071):
  { shard_id: u16, layer: u16, expert_id: u16, reserved: u16,
    w1_w_off: u64, w1_w_len: u32, w1_s_off: u64, w1_s_len: u32,
    w2_w_off: u64, w2_w_len: u32, w2_s_off: u64, w2_s_len: u32,
    w3_w_off: u64, w3_w_len: u32, w3_s_off: u64, w3_s_len: u32,
    total_packed_bytes: u32 (= 18,800,640) }
  * Plus a small STATIC_TENSOR_DIR for embed.weight, head.weight, norm.weight, L0-L7 gates/shared/attn/mHC, and L1/L14 Engram base offsets.

Section 3: ENGRAM_HASH_META (4 KiB aligned; ~520 KiB)
  - compressed_vocab_size: u32 (= 99092), pad_compressed_id: u32
  - token_map: [u32; 129280]  (exact NFKC/NFD/lowercase compressed mapping from engram.py)
  - layer_1_primes: [u64; 24], layer_1_offsets: [u64; 24], layer_1_mults: [i64; 4]
  - layer_14_primes: [u64; 24], layer_14_offsets: [u64; 24], layer_14_mults: [i64; 4]
  - l1_weight_base_off: u64, l1_scale_base_off: u64, l14_weight_base_off: u64, l14_scale_base_off: u64
  * Row `r` byte offsets are O(1) exact arithmetic: weight = base + 256*r (256 B), scale = scale_base + 8*r (8 B). Zero 6 GB directory needed!

Section 4: RABITQ_EMBED_BLOCK (~86.4 MB) & Section 5: RABITQ_HEAD_BLOCK (~86.4 MB)
  - Coarse IVF centroids: `nlist = 1024` × `5120` × `f32` (20.97 MB) — or shared/f16 (`10.48 MB`)
  - CSR list offsets: `[u64; nlist + 1]`
  - Contiguous list entries (656 B each, padded to 64 B = 704 B, or compact 656 B):
      { row_id: u32, l2_norm: f32, rabitq_corr_c: f32, residual_norm: f32, bits: [u64; 80] (640 B = 5,120 bits) }

Section 6: RABITQ_EXPERT_PROTO_BLOCK (~2.15 MB)
  - 3,072 entries (`L0–L7 × 384`), `nlist = 64` coarse centroids
  - Each expert prototype vector `p_{l,e} ∈ R^{5120}` is built purely from static frozen weights (NO training labels!):
      `p_{l,e} = normalize(gate_weight[l, e])` (primary routing key), plus optional secondary key `u1(w1_{l,e})` (top-1 right singular vector of `w1`, capturing Geva et al. FFN key-space direction).
  - Enables zero-forward discovery of which static experts across `L0–L7` match any query representation!

Tail (last 32 B): SHA-256 of bytes [0..total_file_bytes - 32).
```

#### RaBitQ 1-Bit Distance Estimation Math (Gao & Long, SIGMOD 2024)
For a data vector $x \in \mathbb{R}^{5120}$ centered around its IVF centroid $c_m$ ($r = x - c_m$) and rotated by a deterministic seeded orthogonal transform $P$ (implemented as a fast $O(D \log D)$ **Randomized Walsh–Hadamard Transform (FWHT)** with 3 seeded $\pm 1$ diagonal sign flips — zero $5120 \times 5120$ matrix storage, exact orthogonality, <50 µs per query in pure-std Rust!):
1. Store $\bar{b} = \text{sign}(P r) \in \{-1, +1\}^{5120}$ packed into 80 `u64` words (640 B), $\|r\|_2$, and the exact RaBitQ correction factor $\langle \bar{b} / \sqrt{D}, P r / \|r\|_2 \rangle$.
2. At query time, for query $q$ and probed centroid $c_m$ ($q_r = q - c_m$), compute $P q_r$ once via FWHT, quantize query scalar/binary representation, and score every vector in the probed list (`nprobe = 12..16`, ~1,500–2,000 rows ≈ 1.3 MB contiguous scan, **<0.4 ms on CPU**) using `u64` bitwise `XOR` + `.count_ones()` (`POPCNT`).
3. Take the top-$R$ candidates ($R = 32..64$) and perform **exact BF16 `pread` rescoring** (`R × 10,240 B = 320–640 KB` from SSD/RAM) to return exact cosine/inner-product top-$K$!

---

### 4.3 Three-Tier Hardware-Aware Weight Caching & Prefetching

#### A. RTX 3060 (12 GB) + 31 GB RAM Memory Budget (Exact Quantitative Allocation)

| Tier | Contents | Unit Size | Capacity | Total Memory | Hit Latency |
|---|---|---:|---:|---:|---:|
| **VRAM Static** | Minidora GLA 8.17M (FP32) + L0–L7 `ffn.gate` (31.5 MB) + L0–L7 `shared_experts` (283.4 MB) + L0–L7 `mHC` (31.5 MB) + L1 Engram `wkv` (157.3 MB) + L0–L7 active-layer `attn` working copy (~250 MB) + PyTorch/CUDA workspace (~550 MB) | — | Resident | **~1.35 GB** | 0 ms |
| **VRAM L0 Hot-Slab** | Dequantized **FP16/BF16** ultra-hot MoE experts (`w1, w2, w3`) | 70.78 MB | **16 slots** | **1.13 GB** | **~0.0 ms** (compute only) |
| **VRAM L1 SLRU** | **Packed FP4 + UE8M0** MoE experts (`w1..w3` + scales) — **80% Protected (240 slots) + 20% Probationary (60 slots)** | 18.80 MB | **300 slots** | **5.64 GB** | **~3.6 ms** (GPU dequant only) |
| **VRAM Safety Headroom** | Activations, temporary FP16 dequant scratch buffer (1 expert = 71 MB), CUDA fragmentation reserve | — | — | **~3.88 GB** | — |
| **VRAM Total** | — | — | **316 GPU experts** | **8.12 GB active / 12.0 GB** | — |
| **Host RAM L2 SLRU** | **Pinned (`pin_memory`) Packed FP4 + UE8M0** MoE experts | 18.80 MB | **640 slots** | **12.03 GB** | **~2–4 ms** (async H2D) + 3.6 ms dequant |
| **Host RAM L1 Engram** | Fused 264 B Engram rows (`256 B FP8 + 8 B E8M0`) in hash-table SLRU | 264 B | **4,000,000 rows** | **1.06 GB** | **<0.01 ms** |
| **Host RAM Index** | `.widx v1` RaBitQ + IVF + offset directory (mmap / resident) | — | Full index | **~0.20 GB** | **<0.4 ms** |
| **Optane / NVMe L2 Engram** | Persistent fused 264 B Engram hot-row store (write-through from HDD misses + corpus-warmed) | 264 B | **15M–35M rows** | **4–10 GB** | **~0.1–0.3 ms** |
| **Cold Tier (L3)** | Immutable `.safetensors` on SATA SSD (`L0–L7`, `embed`, `head`) & Seagate HDD (`L1`/`L14` Engram) | 18.80 MB / 264 B | Full 265.06 GB | Read-only | **53–83 ms** (MoE) / **545 ms** (24 Engram HDD seeks, reduced by offset sorting) |

#### B. Scan-Resistant Cache Policy: Segmented LRU (SLRU) + Frequency Admission (W-TinyLFU)
Addressing `openai-benefit`'s critique of pure LRU thrashing:
1. **Two-Segment GPU L1 (`Protected` 80% + `Probationary` 20%):**
   - Every **speculative prefetch** enters strictly into `Probationary` (never evicting `Protected` slots).
   - A demand hit inside `Probationary` promotes the expert to `Protected` (and a high-frequency expert exceeding promotion count $c \ge 3$ within the current window can be promoted to **L0 FP16 Hot-Slab**).
   - When `Protected` is full, its LRU victim demotes to `Probationary` (or L2 Pinned RAM), NOT straight to disk!
2. **Layer-Aware Cost & Pinning:**
   - Optional frequency-sketch (4-bit Count-Min Sketch, <16 KB) prevents one-hit-wonder tokens from evicting Zipfian core experts (classic W-TinyLFU).
   - Evicted VRAM L1 experts write-back / remain resident in **L2 Pinned RAM** (`640` slots), giving a combined **~956 unique experts** in VRAM+RAM (31% of all 3,072 `L0–L7` experts—covering >90% of Zipfian token traffic after warmup!).

#### C. Engram HDD Mitigation Pipeline (2,012× Latency Cliff Fix)
1. **Pre-L0 $O(1)$ Addressing:** As soon as input token IDs arrive, Rust computes all 24 Engram row IDs per position for `L1` (and optionally `L14`) before Layer 0 begins.
2. **Tiered Lookup:** Check L1 RAM fused-row cache → check L2 Optane/NVMe fused-row slab → collect only true cold misses.
3. **Elevator-Scheduled Batch `pread`:** Deduplicate cold miss row IDs across the prompt/batch and **sort strictly by ascending file offset** (`embed.weight` first in ascending order, then `embed.scale` in ascending order) so the Seagate HDD performs a single monotonic sweep instead of random thrashing, then write-through fused 264-byte records into L1 RAM + L2 Optane/NVMe!

---

### 4.4 Principled Minidora-Swarm Routing, Prefetching & Selective Reading

We eliminate **all** Potemkin shortcuts from prior experiments (`steer.py`, `writer.py`, fixed 4,000-word dictionaries, hardcoded Japanese prefixes) and define **three clean, falsifiable operational modes**:

#### Mode 1: Exact Partial-Layer Execution + Selective Expert/Engram Reading (`L0..L7`)
- Executes DeepSeek-V4.1-Flash's real frozen layers `0..L` ($L \in [0, 7]$) on arbitrary tokenized text/code inputs:
  - Selective `embed.weight` row `pread` (reads only unique input token IDs, never loads 1.32 GB into VRAM!).
  - Exact mHC 4-stream mixing (`hc_attn`, `hc_ffn`), attention (`attn.*`), `shared_experts`, and exact native router scores:
    $$s_e = \sqrt{\text{softplus}(x \cdot W_{\text{gate}, e}^\top)}, \quad \text{top-}k = \text{TopK}(s + b_{\text{gate}}, k)$$
  - At Layer 1, fuses deterministic `layers.1.engram` values via exact RMS-normalized context gating (`engram_features.py` equations, verified to $<3\times 10^{-5}$ error).
  - **Adaptive Top-$k$ Budget (AdapMoE-style):** Default `k=6` (exact oracle); optional adaptive `k ∈ {2, 4, 6}` triggered when normalized top-2 routing mass $\sum_{i=1}^2 \tilde{w}_i \ge \tau_{\text{mass}}$ or low swarm dispersion—explicitly reporting fidelity vs I/O savings!

#### Mode 2: Minidora-Swarm Multi-Peer Lookahead Prefetcher & Budget Controller
- Runs **3 parallel instances (peers) of the frozen 8.17M Minidora GLA** (`d=256`) over the raw UTF-8 byte stream (zero Japanese templates, zero language-specific hacks!):
  - **Peer 0 (Local Context):** Short sliding window (last 12 bytes / ~3–4 tokens) — tracks immediate lexical/subword cues.
  - **Peer 1 (Sequence Context):** Full running GLA recurrent state — tracks document/topic context.
  - **Peer 2 (Structural / Boundary Monitor):** Strided/delimiter-emphasized byte stream (whitespace, punctuation, code/structural delimiters) — detects phase/domain shifts.
- **Consensus & Uncertainty Signals (from `d=256` peer states $z_0, z_1, z_2$):**
  - Centrality-weighted consensus field $\bar{z}$ (cosine similarity graph across peers).
  - Peer dispersion $D_{\text{swarm}} = \frac{1}{3}\sum_{p} \big(H(p_{\text{byte}}^{(p)}) + D_{\text{KL}}(p_{\text{byte}}^{(p)} \| \bar{p}) + \frac{1}{2}(1 - \cos(z_p, \bar{z}))\big)$ (measures routing uncertainty without needing labels!).
- **Lightweight Lookahead Probe (Principled, Held-Out Calibrated):**
  - A tiny frozen-backbone linear/low-rank head $W_{\text{pref}}^{(l)} \in \mathbb{R}^{384 \times 768}$ per layer (total **2.36M params / 4.7 MB FP16** across L0–L7, trained *strictly* on an unlabeled calibration corpus of native DeepSeek `L0–L7` gate traces, **never** on eval/test corpora!) predicts next-layer expert probabilities $\hat{p}_{l+1}(e \mid z_0, z_1, z_2)$.
- **Confidence-Gated Prefetch + Closed-Loop Governor (Anti-Pollution):**
  - Only prefetch expert $e$ if $\hat{p}_{l+1}(e) \ge \tau_{\text{pref}}$ AND $e \notin \text{VRAM}$ AND async CUDA Stream 1 queue depth $< Q_{\max}$.
  - Prefetched experts enter **L1 Probationary** only.
  - Closed-loop controller monitors rolling 64-token **prefetch precision** $\pi_{\text{pref}}$ (fraction of prefetched experts actually selected by the native gate): if $\pi_{\text{pref}} < \pi_{\min}$ (e.g., 0.35 on OOD shift), automatically raise $\tau_{\text{pref}}$ or fall back to Order-1 Markov / demand-only SLRU!

#### Mode 3: Zero-Forward Static Weight Retrieval (Index-Only Mode)
- Operates **without running any DeepSeek attention or FFN layers**:
  1. **Associative Token/Embedding Retrieval:** Query `embed.weight` or `head.weight` via `.widx` RaBitQ 1-bit + IVF → exact BF16 `pread` rescore of top-$R$ rows.
  2. **Zero-Forward Expert Discovery:** Query `RABITQ_EXPERT_PROTO_BLOCK` (`3,072` experts across `L0–L7`) to find static experts aligned with a query embedding or hidden state, then selectively `pread` and apply only those experts.
  3. **Direct Engram Contextual Lookup:** Compute 2/3/4-gram hashes for any text span, fetch 24 rows from RAM/Optane/HDD, project through `layers.1.engram.wkv` (157 MB), and inspect/score static associative memory activations.

---

### 4.5 Optional MCP Integration with `engine/` (`minidora-engine`)

`engine/src/mcp.rs` implements a clean pure-`std` JSON-RPC 2.0 (`2024-11-05`) stdio server. To keep `engine/` untouched by default while allowing seamless integration:
- `weight-index` provides its own standalone pure-`std` Rust binary **`widx-server`** + Mac SSH wrapper **`weight-index/weight-index-ssh`** speaking the exact same JSON-RPC 2.0 (`2024-11-05`) MCP stdio protocol!
- Exposes **5 focused, non-overlapping MCP tools**:
  1. `weight_index_status` — Shard verification status, `.widx` fingerprint, VRAM/RAM/Optane/HDD cache stats, and CUDA worker health.
  2. `weight_index_scan` — RaBitQ 1-bit + IVF scan over `embed`, `head`, or `experts` (returns top-$K$ IDs, exact rescored similarities, bytes read, latency).
  3. `weight_index_engram` — $O(1)$ deterministic N-gram hash lookup over `L1`/`L14` Engram tables (returns cache hit tier, projected norm/gate stats, bytes read, cold/warm latency).
  4. `weight_index_route` — Runs `L0..L_max` selective MoE+Engram execution with selectable policy (`exact_oracle`, `slru`, `markov`, `pregate`, `swarm`, `solo`, `random`, `permuted`) and returns routing trace, functional fidelity vs oracle, VRAM, and I/O telemetry.
  5. `weight_index_bench` — Executes reproducible cold/warm benchmark & ablation suites on the reference host, writing JSON/CSV reports to `weight-index/benchmarks/`.

---

## 5. Honest, Non-Translation Evaluation Plan & Anti-Potemkin Controls

Every benchmark MUST run on **general-purpose non-translation corpora** (e.g., held-out Wikipedia/technical prose, source code snippets from Python/Rust, and synthetic/OOD sequences—ZERO EN-JP pairs, ZERO CAT-Translate!).

### 5.1 Primary Quantitative Metrics (All Measured Real on the reference host)

1. **System Efficiency Metrics:**
   - **Peak GPU VRAM (`torch.cuda.max_memory_allocated` & `reserved`, MiB)** and **Host RSS (MiB)**.
   - **Logical vs Physical Disk I/O:** Application `pread` bytes (`logical_read_bytes`) **AND** Linux `/proc/self/io` `read_bytes` (actual storage-device bytes, catching OS page-cache cheating!) + `rchar`.
   - **Tiered Cache Hit Rates:** L0 FP16 hit %, L1 GPU Packed-FP4 hit %, L2 Pinned-RAM hit %, L3 SSD/HDD miss %.
   - **Latency Distribution:** Cold latency (after `posix_fadvise(POSIX_FADV_DONTNEED)`) vs Warm latency (ms/query, ms/token; p50, p95, p99).
   - **ProMoE GOODPRED Metrics:** Prefetch precision, prefetch recall@k, cache-pollution evictions, and net wall-clock stall reduction (ms).
2. **Retrieval & Functional Fidelity Metrics (NO hollow similarity-only claims!):**
   - **RaBitQ Index Fidelity:** Recall@10 and Recall@50 against **exact BF16 brute-force** inner product on `embed.weight` / `head.weight` and `3,072` expert prototypes, plus compression ratio (15.3× vs BF16) and speedup.
   - **Routing Fidelity:** Expert Recall@6 / Recall@k against exact native `ffn.gate.weight` top-6 choices across `L0–L7`.
   - **Functional Output Fidelity:** Relative L2 error $\|y - y_{\text{oracle}}\|_2 / \|y_{\text{oracle}}\|_2$, cosine similarity $\cos(y, y_{\text{oracle}})$, and **projected unembedding logit KL divergence** $D_{\text{KL}}(P_{\text{head}}(y_{\text{oracle}}) \| P_{\text{head}}(y))$ against the exact `L0–L7` top-6 FP4→BF16 oracle!
   - **Engram Functional Contribution:** Layer-1 gate activation statistics, update magnitude $\|\Delta h_{\text{engram}}\| / \|h\|$, and delta in unembedding log-likelihood / logit KL vs no-Engram and salt-shifted controls.

### 5.2 Mandatory Baseline Ladder (Matched I/O & VRAM Budget)

| # | Policy / Baseline | What It Tests | Kill Condition / Honesty Standard |
|---|---|---|---|
| B0 | **Exact Native-Gate Top-6 Oracle (No Prefetch)** | Upper bound on functional fidelity for `L0–L7` | Reference ground truth (`KL = 0`, `cos = 1.0`) |
| B1 | **Demand-Only Pure LRU (BF16 vs Packed FP4)** | Quantifies the **3.76× packed-FP4 VRAM advantage** | Packed-FP4 VRAM must beat BF16 VRAM hit rate at equal GB budget |
| B2 | **Demand-Only SLRU / W-TinyLFU (L0+L1+L2)** | Quantifies scan-resistant multi-tier caching without any predictor | Must beat pure LRU under bursty multi-layer traffic |
| B3 | **Global Popularity Top-$k$ Prior** | Exposes the **Zipfian popularity trap** (memorizing popular experts looks good vs random!) | Any learned router/prefetcher MUST beat popularity prior on held-out tokens |
| B4 | **Order-1 Markov / Last-Token Persistence Prefetcher** | Strong, zero-neural, ~10-line systems baseline (`openai-benefit` recommendation) | Honest bar: Minidora-Swarm is only claimed better if it beats B4 on held-out/OOD GOODPRED or stall latency! |
| B5 | **Native Pre-Gating (`Pre-gated MoE`, Hwang et al.)** | Projects layer $l$ residual through frozen `layers.(l+1).ffn.gate.weight` | Strong algorithm-system baseline using native LLM weights |
| B6 | **Solo 1-Peer Minidora GLA Prefetcher** | Ablates the multi-peer swarm down to 1 model | Isolates whether 3 peers genuinely add value over 1 peer |
| B7 | **Minidora-Swarm (3-Peer) + Confidence-Gated SLRU** | Full proposed system (with closed-loop prefetch governor) | Must report honest wins *and* any regimes where B4/B5 match or win! |

### 5.3 Mandatory Anti-Potemkin Negative Controls

Every single control below MUST be implemented in the benchmark harness and logged in `weight-index/benchmarks/`:

1. **Cold Page-Cache Drop Control (`posix_fadvise(POSIX_FADV_DONTNEED)` + `/proc/self/io`):** Before cold runs, evict shard pages via `posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED)` and record `/proc/self/io` `read_bytes`. Verify cold runs produce real physical disk reads (`read_bytes > 0`, matching `pread` scale) while warm cache hits produce `read_bytes ≈ 0`.
2. **Permuted-Expert Control:** Randomly permute expert IDs `0..383` in `L0–L7` at evaluation time (keeping token stream unchanged). Functional fidelity (cosine / logit KL) and learned routing recall MUST collapse sharply toward random; if they do not, the metric or router is vacuous/leaking.
3. **Salt-Shifted Engram Control:** Shift every Engram row lookup by `dims[head] // 2` within each prime bucket (`(row - offset + dim//2) % dim + offset`). Verifies that real Engram lookup yields measurably stronger gating / coherent residual contribution than random valid-format Engram rows.
4. **Random-Router & Random-Index Control:** Replace RaBitQ ranking / expert routing with uniform random IDs at matched byte budget; verify RaBitQ recall@50 (`>0.90` target) and routed fidelity crush random.
5. **Swarm Clone-Peer & Adversarial-Peer Control:** Compare 3 distinct peers vs (a) 3 identical clones (detects fake ensemble diversity) and (b) 1 adversarial peer whose predictions are permuted (tests whether consensus/governor bounds degradation instead of blind averaging).
6. **OOD Distribution-Shift Control:** Calibrate probes/hot-caches on Domain A (e.g., English technical prose) and evaluate strictly untouched on Domain B (e.g., Rust/Python code + synthetic structured tokens). Verify closed-loop prefetch governor detects precision drop and avoids negative-speedup cache pollution.
