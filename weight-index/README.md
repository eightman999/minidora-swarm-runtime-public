# Minidora-Swarm × Static Weight Index (`widx`)

General-purpose static/frozen LLM weight indexing, multi-tier hardware-aware caching, and selective reading runtime for **DeepSeek-V4.1-Flash-1214** (265.06 GB across 12 verified shards) + frozen **Minidora GLA 8.17M** on a reference GPU host (RTX 3060 12 GB, 31 GiB RAM, Intel Optane + NVMe + SATA SSD + 7200 RPM HDD).

> **Explicit Non-Goals:** English–Japanese translation, CAT reverse-translation, gradient-forced byte-by-byte output puppetry (`steer.py`/`writer.py`), and memorized finite lookup tables. All evaluations run on general non-translation corpora (technical prose, Python/Rust code, and synthetic/structured OOD sequences).

---

## Architecture

- **Pure-`std` Rust Engine ([Cargo.toml](Cargo.toml), [src/rust/](src/rust/)):** Zero external crates (`rustc 1.100.1 --target x86_64-unknown-linux-musl` offline static binary). Owns `.widx v1` format & SHA-256 integrity verification, exact 5,120-dim 3-round block-FWHT + 4-bit asymmetric **RaBitQ 1-bit + IVF** scanner (`AND + popcount`, unbiased quantized query sum), deterministic **Engram** N-gram hashing (`L1` & `L14`), ring-buffered key-verified fused 264-byte L1 RAM + L2 Intel Optane cache + elevator-sorted HDD `pread`, scan-resistant SLRU + 4-bit Count-Min Sketch (W-TinyLFU), `/proc/self/io` + `fsync` + `POSIX_FADV_DONTNEED` telemetry, and a hardened JSON-RPC 2.0 (`2024-11-05`) MCP stdio server with bounded line reading and strict input validation.
- **PyTorch/CUDA Worker ([src/python/](src/python/)):** Owns RTX 3060 VRAM slabs, pinned host-RAM L2 cache (`pin_memory` with stream-synchronized buffer reuse), two-stream CUDA async H2D prefetch, bit-verified FP4+UE8M0 & FP8+UE8M0 dequantization, exact DeepSeek-V4.1-Flash `L0–L7` partial-layer execution (mHC Sinkhorn, compressed KV attention, native/adaptive top-$k$ MoE, Layer-1 RMS-gated Engram fusion, selective `embed`/`head` `pread`), frozen Minidora GLA 8.17M 3-peer swarm controller + closed-loop prefetch governor with gentle empty-probe recovery, Baselines `B0–B7`, and Anti-Potemkin Controls `#1–#6`.
- **Zero-Duplication Sidecar Index (`.widx v1`):** `205.73 MiB` (`215,724,064 B`, **1,288× smaller** than the 265.06 GB immutable shards; tail SHA-256 `d2558910b36ae1c147d6ebdc3488b7447f1231d05ad5e27af87fe6f5c0851e35`), indexing 12 shards, 3,072 FP4 MoE experts, 95 static tensors, Engram `L1`/`L14` hash tables (99,092 compressed vocab, 48 unique primes), and RaBitQ+IVF blocks for `embed.weight`, `head.weight`, and `L0–L7` expert prototypes.

---

## Reference GPU benchmarks

The reference run used an RTX 3060 12 GB, SATA SSD, 7200 RPM HDD, and Intel Optane. File paths in the report have been shortened to filenames. One synthetic example now uses a generic host label. The archived numbers come from the original run. See the [verification notes](VERIFICATION.md) and the archived data in [bench_full.json](benchmarks/bench_full.json), [workload3_cache_tiers_full.csv](benchmarks/workload3_cache_tiers_full.csv), [functional_fidelity_full.csv](benchmarks/functional_fidelity_full.csv), [workload4_prefetch_ladder_full.csv](benchmarks/workload4_prefetch_ladder_full.csv).

### 1. Workload 1 — RaBitQ 1-bit + IVF Scan vs Exact GPU Brute-Force & Random Control (#4)

| Static Table | Rows × Dim | `nprobe` / `rerank_k` | Recall@10 | Recall@50 | Random Ctrl R@10 | Rust Scan p50 | Rust Total p50 | GPU Brute-Force | I/O Reduction |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `embed.weight` | 129,280 × 5,120 | 32 / 128 | **0.905** | **0.853** | 0.000 | 7.84 ms | **40.61 ms** | 48.00 ms | **1,010×** (1.31 MB / 1.32 GB) |
| `head.weight` | 129,280 × 5,120 | 32 / 128 | **0.855** | **0.806** | 0.000 | 8.48 ms | 41.98 ms | 32.35 ms | **1,010×** (1.31 MB / 1.32 GB) |
| `L0–L7 experts` | 3,072 × 5,120 | 16 / 64 | **0.975** | **0.970** | 0.015 | 1.25 ms | 8.71 ms | 1.53 ms | **48.0×** (655 KB / 31.5 MB) |

### 2. Workload 2 — Engram 101 GB HDD Latency Cliff Elimination (`L1` & `L14`, Same-Row A/B + `fsync`ed Optane Slab)

All four `L1` measurements run on the **exact same 384 unique rows** (101.4 KB fused) with `os.fsync` + `POSIX_FADV_DONTNEED` before each storage-tier test:

| Tier / Mode (Same 384 `L1` Rows = 101.4 KB Fused) | L1 RAM Hits | L2 Optane Hits | L3 HDD Misses | `/proc/self/io` `read_bytes` | Latency | Speedup vs Cold HDD |
|---|---:|---:|---:|---:|---:|---:|
| Cold HDD Unsorted (`POSIX_FADV_DONTNEED`) | 0 | 0 | 384 | 3,264,512 B | 8,237.96 ms | 1.0× |
| Cold HDD Elevator-Sorted (monotonic offsets) | 0 | 0 | 384 | 3,264,512 B | **4,911.73 ms** | **1.68×** |
| Warm L2 Intel Optane Fused-264B Slab (`fsync`+drop) | 0 | 384 | 0 | **106,496 B** (physical Optane!) | **1.661 ms** | **4,959.1×** |
| Warm L1 RAM SLRU | 384 | 0 | 0 | 0 B | **0.485 ms** | **16,973.6×** |

*(Second 101 GB shard `L14`, 96 rows: `1,343.88 ms` cold HDD [`815,104 B` physical] → `1.515 ms` warm L1 RAM [`0 B`], **887× speedup**.)*

### 3. Workload 3 — Equal-VRAM Token-Level MoE Cache Ablation (3,456 Real `L0–L7` Calls)

| Config | VRAM Budget / Peak | L0 / L1 / L2 Hits | L3 SSD Misses | VRAM Hit % | RAM+VRAM Hit % | Logical `pread` | `/proc/self/io` | Wall Time |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `B1a` Pure LRU **BF16** (`34` slots) | 2.41 GB / 2,537 MiB | 0 / 0 / 0 | 3,456 | 0.00% | 0.00% | 61,965 MiB | 24,201 MiB\* | 91.78 s |
| `B1b` Pure LRU **Packed-FP4** (`128` slots) | 2.41 GB / 2,537 MiB | 0 / 1,500 / 0 | 1,956 | **43.40%** | 43.40% | 35,070 MiB | 25,989 MiB\* | 89.98 s |
| `B2a` **SLRU + TinyLFU Packed-FP4** (`128` slots) | 2.41 GB / 2,537 MiB | 0 / 1,433 / 0 | 2,023 | 41.46% | 41.46% | 36,272 MiB | **22,598 MiB** | **82.03 s** |
| `B2b` **Full 3-Tier SLRU** (`L0=16, L1=240, L2=640`) | 5.63 GB / 5,628 MiB | 84 / 1,892 / 778 | **702** | **57.18%** | **79.69%** | **12,587 MiB** | **12,591 MiB** | **52.75 s** |

> **\*OS Page-Cache Absorption Note (Workload 3):** Although each config starts after `POSIX_FADV_DONTNEED`, `B1a` (`61,965 MiB` logical vs `24,201 MiB` physical `/proc/self/io`) and `B1b` (`35,070` logical vs `25,989` physical) re-read recently evicted experts that still reside in the host's 31 GiB Linux kernel page cache during the 90-second replay. This partially masks `B1a`'s raw SATA wall-clock penalty compared to a memory-starved host; the logical `pread` and `vram_hit_rate` columns (`0.0%` vs `43.4%` at identical `2,537 MiB` VRAM, and `79.69%` RAM+VRAM hit / `12,591 MiB` physical for `B2b`) expose the true tiering win.

- **Control #1 (`POSIX_FADV_DONTNEED` on experts, `embed`, `head`, and `fsync`ed Engram slab — `L0–L7`):**
  - Cold: `15,044.8 ms`, `proc_io_read_bytes = 4.47 GB`, `184` SSD misses, Engram L2 Optane `144` hits (`159,744 B` physical, `1.563 ms`).
  - Warm repeat: **`1,356.5 ms`**, `proc_io_read_bytes = 0 B`, **`vram_hit_rate = 100.0%`**, Engram L1 RAM `144` hits (`0 B`, `0.496 ms`) — **11.09× speedup**.

### 4. Functional Fidelity & Anti-Potemkin Controls (`L0–L7`, Peak VRAM `7,799 MiB`)

| Mode / Control | Avg Active $k$ | Rel. L2 Error | Cosine Sim | Projected Logit KL | Top-1 Head Agree | Engram Gate Mean |
|---|---:|---:|---:|---:|---:|---:|
| `B0` Exact Oracle ($k=6$, real Engram) | 6.000 | 0.000 | **1.0000** | **0.0000** | **1.0000** | 0.0444 |
| `adaptive_k` ($\tau=0.45$, AdapMoE-style) | **3.113** (-48.1%) | 0.338 | **0.9428** | 0.4801 | 0.5312 | 0.0463 |
| `top2_fixed_budget` ($k=2$) | 2.000 | 0.445 | 0.8998 | 0.7629 | 0.4531 | 0.0465 |
| `engram_off` ablation | 6.000 | 0.567 | 0.8262 | 1.1867 | 0.3906 | — |
| **Control #3:** Salt-Shifted Engram | 6.000 | 0.582 | 0.8166 | **1.2795** (worse than off!) | 0.3750 | 0.0757 |
| **Control #2:** Permuted Experts | 6.000 | 0.962 | **0.5370** | **4.1793** | **0.0312** | 0.0440 |
| **Control #4:** Random Router | 6.000 | 0.960 | **0.5394** | **3.9519** | **0.0781** | 0.0441 |

### 5. Workload 4 — Honest Prefetching Ladder (`B3–B7`) & OOD / Swarm Controls (#5 & #6)

> **Scope & Honesty Disclosures (Workload 4):**
> 1. Workload 4 evaluates **offline trace prediction accuracy** (ProMoE GOODPRED precision, recall, and polluted prefetches over real `L0–L7` native gate traces), **not** end-to-end async prefetch wall-clock latency (live async CUDA Stream 1 prefetching is verified separately via `weight_index_route` with `policy="pregate"` and `policy="swarm"`).
> 2. **Global Popularity Prior (`B3`) outperformed ungated `B6` Solo and `B7` Swarm across all 3 domains** (`0.6339` vs `0.6183` prose; `0.4342` vs `0.4107` code; `0.3333` vs `0.3214` synth) because fitting a 768→384 ridge probe on $n=16$ calibration sequences ($n \ll d$) lacks enough signal to beat Zipfian frequency priors or DeepSeek's native 5,120-d residual.
> 3. **`B7` Governed trades recall sharply for pollution suppression under OOD shift:** on `ood_code`, it issues `187/896` prefetches (`recall = 0.0371`, `precision = 0.4599`, cutting polluted prefetches `80.9%` from `528 → 101`); on `ood_synthetic`, it issues `54/672` prefetches (`recall = 0.0118`, `precision = 0.3704`, cutting polluted prefetches `92.5%` from `456 → 34`).

| Predictor (Budget = 16 experts/layer) | In-Domain Prose (Prec / Rec) | OOD Code (Prec / Rec) | OOD Synthetic (Prec / Rec) | Key Honest Finding |
|---|---|---|---|---|
| **`B5` Native Pre-Gating (Hwang et al.)** | **0.8315 / 0.3031** | **0.8047 / 0.3113** | **0.8006 / 0.3176** | **Overall winner across all domains** (uses frozen `ffn.gate.weight`) |
| **`B4` Order-1 Markov Co-Activation** | **0.8225 / 0.2998** | 0.5792 / 0.2241 | 0.5402 / 0.2143 | Strong zero-neural #2; degrades moderately under OOD shift |
| `B3` Global Popularity Prior | 0.6339 / 0.2311 | 0.4342 / 0.1680 | 0.3333 / 0.1322 | Beats ungated `B6`/`B7` across all 3 domains ($n=16 \ll d$) |
| `B6` Solo 1-Peer Minidora GLA | 0.6183 / 0.2254 | 0.3906 / 0.1511 | 0.3080 / 0.1222 | Frozen 8.17M byte-level probe lags native residual & popularity |
| `B7` Minidora-Swarm 3-Peer (Ungated) | 0.6183 / 0.2254 | 0.4107 / 0.1589 | 0.3214 / 0.1275 | Slightly beats Solo `B6` on OOD, does NOT beat `B3`/`B4`/`B5` |
| **`B7` Minidora-Swarm 3-Peer (Governed)** | 0.6183 / 0.2254 (`0` thr.) | **0.4599 / 0.0371** (`187/896`, `9` thr.) | **0.3704 / 0.0118** (`54/672`, `15` thr.) | Cuts OOD cache pollution `80.9%–92.5%` at the cost of low recall |
| Control #5a: Clone Peers (3× identical) | 0.6016 / 0.2193 (`D=1.94`) | 0.4018 / 0.1554 (`D=2.17`) | 0.3229 / 0.1281 (`D=1.67`) | Lower dispersion (`D`) than distinct 3-peer swarm (`2.91/2.78/2.69`) |
| Control #5b: 1 Adversarial Permuted Peer | 0.5982 / 0.2181 (`D=3.15`) | 0.4074 / 0.1576 (`D=3.01`) | 0.3170 / 0.1257 (`D=2.87`) | Dispersion spikes cleanly while centrality bounds loss `<0.02` |
| Control #4: Uniform Random Prefetch | 0.1116 / 0.0407 | 0.1038 / 0.0402 | 0.1161 / 0.0460 | Floor control (crushed 3×–7.5× by all principled methods) |

---

## Worker setup

The local Rust tests run without a GPU or model files. From the repository root, run the Python tests with a Python 3.12 environment containing NumPy, PyTorch, safetensors and tokenizers.

```sh
cargo test --locked --offline --manifest-path weight-index/Cargo.toml
python -m unittest discover -s weight-index/tests -v
```

For the full run, prepare a Linux CUDA host with a dedicated writable directory. The SSH bridge uses `WIDX_SSH_HOST` and `WIDX_REMOTE_ROOT` on the client. The following settings belong on the **worker**. Use the default layout, symlinks to your model store, or absolute paths in the worker's noninteractive environment.

| Variable | Default relative to the runtime root | Purpose |
| --- | --- | --- |
| `WIDX_PYTHON` | `.venv/bin/python` | Python interpreter with the dependencies above and CUDA-enabled PyTorch |
| `WIDX_DEEPSEEK_DIR` | `models/deepseek/` | `tokenizer.json` and model shards 2–10, 43, 47 and 48 from DeepSeek-V4.1-Flash-1214 |
| `WIDX_MINIDORA_CKPT` | `models/minidora/model.safetensors` | Frozen 8.17M-parameter GLA checkpoint matching the SHA-256 in [config.py](src/python/config.py) |
| `WIDX_OPTANE_DIR` | `engram_l2/` | Writable fast storage for the Engram cache |

Use `--root` or `WIDX_ROOT` for a local Rust invocation. The Rust default is the current directory. The Python worker defaults to the directory containing `src/`. The bridge and benchmark script set the runtime root automatically.

### Remote execution

Follow the [remote setup](../README.md#optional-remote-setup) and adapt the [MCP client example](mcp-config.example.json). The benchmark script builds the index if missing, verifies the shards and downloads the results to the ignored `weight-index/benchmarks/local/` directory. Even the quick run needs all the listed shards. Rebuild the index when moving model files.

```sh
./weight-index/scripts/deploy.sh
./weight-index/scripts/run_benchmarks.sh quick
./weight-index/scripts/run_benchmarks.sh full
```

### Direct CLI Examples

```sh
# Health, shard verification, and Optane/RAM cache stats
./weight-index/weight-index-ssh status
./weight-index/weight-index-ssh verify

# Zero-forward RaBitQ+IVF scan + exact BF16 pread rescoring
./weight-index/weight-index-ssh call weight_index_scan '{"target":"experts","query_row_id":42,"top_k":5,"nprobe":16,"rerank_k":64}'

# O(1) deterministic Engram lookup (L1 or L14, optional salt_shift/cold control)
./weight-index/weight-index-ssh call weight_index_engram '{"token_ids":[0,1234,5678,42],"layer_id":1}'

# Partial L0..L7 DeepSeek selective execution with live async prefetching (exact_oracle|slru|lru|pregate|swarm|solo|random|permuted|salt_shift)
./weight-index/weight-index-ssh call weight_index_route '{"text":"Segmented LRU protects hot experts.","policy":"pregate","max_layer":1,"prefetch_budget":6}'
```
