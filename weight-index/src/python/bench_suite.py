"""Reproducible GPU benchmark & ablation suite covering:
  - Workload 1: RaBitQ 1-bit + IVF static weight scan vs Exact BF16 brute force & Random control (#4)
  - Workload 2: Engram L1/L14 HDD cold vs elevator-sorted vs Optane L2 vs RAM L1 + Salt-Shifted control (#3)
  - Workload 3: MoE 3-tier cache ablation (B1 Pure LRU BF16 vs Packed-FP4 vs B2 SLRU/W-TinyLFU) with cold page-cache drop (#1)
  - Workload 4: Full L0-L7 execution + Prefetching Ladder (B0-B7), Adaptive Top-k fidelity/KL, Permuted-Expert (#2),
                Clone/Adversarial Peers (#5), and OOD Distribution-Shift + Closed-Loop Governor (#6)
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from baselines import (
    GoodPredMetrics,
    Order1MarkovPredictor,
    PopularityPriorPredictor,
    native_pregate_predict,
)
from cache import ProcIoSnapshot, ThreeTierExpertCache
from config import DEEPSEEK_DIR, HIDDEN_SIZE, N_ROUTED_EXPERTS, NUM_AVAILABLE_MOE_LAYERS, RUNTIME_ROOT
from corpora import get_corpus
from deepseek_partial import DeepSeekPartialExecutor
from engram_runtime import EngramRuntime
from minidora_swarm import FrozenMinidoraGLA, GovernorState, SwarmLookaheadProbe
from widx_io import WidxReader


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    keys: list[str] = []
    for r in rows:
        for k in r.keys():
            if k not in keys:
                keys.append(k)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


@torch.inference_mode()
def bench_workload1_rabitq(
    widx: WidxReader,
    widx_bin: Path,
    index_path: Path,
    n_queries: int = 20,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Workload 1: Rust RaBitQ+IVF scan recall@10/50 & latency vs Exact BF16 brute-force & Random control (#4)."""
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(20261217)
    results: dict[str, Any] = {}

    for target, tensor_name, shard_id, total_rows, nprobe, rerank_k in (
        ("embed", "embed.weight", 2, 129_280, 32, 128),
        ("head", "head.weight", 43, 129_280, 32, 128),
        ("experts", "layers.0.ffn.gate.weight", 3, 3072, 16, 64),
    ):
        # Load exact matrix once for ground-truth brute-force Recall@10/50 evaluation
        t_load = time.monotonic()
        if target in ("embed", "head"):
            st = widx.statics[tensor_name]
            with open(widx.shards[shard_id]["path"], "rb") as f:
                f.seek(st["offset"])
                raw = f.read(st["len"])
            mat = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(total_rows, HIDDEN_SIZE)
            del raw
            mat_unit = F.normalize(mat.float(), dim=-1)
            del mat
        else:
            parts = []
            for lyr in range(NUM_AVAILABLE_MOE_LAYERS):
                st = widx.statics[f"layers.{lyr}.ffn.gate.weight"]
                with open(widx.shards[lyr + 3]["path"], "rb") as f:
                    f.seek(st["offset"])
                    raw = f.read(st["len"])
                parts.append(torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(N_ROUTED_EXPERTS, HIDDEN_SIZE).float())
            mat_unit = F.normalize(torch.cat(parts, dim=0), dim=-1)

        q_ids = rng.choice(total_rows, size=min(n_queries, total_rows), replace=False).tolist()

        # Exact brute-force timing on GPU (or CPU)
        t_bf = time.monotonic()
        gt_top10: list[set[int]] = []
        gt_top50: list[set[int]] = []
        mat_dev = mat_unit.to(dev, dtype=torch.float16) if dev.type == "cuda" else mat_unit
        for qid in q_ids:
            qv = mat_dev[qid]
            sims = mat_dev @ qv
            top50 = sims.topk(50).indices.cpu().tolist()
            gt_top10.append(set(top50[:10]))
            gt_top50.append(set(top50[:50]))
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        bf_ms_per_q = (time.monotonic() - t_bf) * 1000.0 / len(q_ids)
        del mat_dev
        if dev.type == "cuda":
            torch.cuda.empty_cache()

        # Measure real Rust `widx` RaBitQ+IVF scan + exact BF16 pread rescore!
        rec10_list, rec50_list = [], []
        rand_rec10_list = []
        scan_ms_list, rescore_ms_list, total_ms_list, read_bytes_list = [], [], [], []
        for idx_q, qid in enumerate(q_ids):
            args_json = json.dumps(
                {
                    "target": target,
                    "query_row_id": int(qid),
                    "top_k": 50,
                    "nprobe": nprobe,
                    "rerank_k": rerank_k,
                    "cold": (idx_q == 0),
                }
            )
            proc = subprocess.run(
                [str(widx_bin), "--index", str(index_path), "call", "weight_index_scan", args_json],
                capture_output=True,
                text=True,
                check=True,
            )
            res = json.loads(proc.stdout)
            hits = res["hits"]
            hit_ids = [h.get("row_id", h.get("id")) for h in hits]
            r10 = len(set(hit_ids[:10]) & gt_top10[idx_q]) / 10.0
            r50 = len(set(hit_ids[:50]) & gt_top50[idx_q]) / 50.0
            rec10_list.append(r10)
            rec50_list.append(r50)
            scan_ms_list.append(res["scan_ms"])
            rescore_ms_list.append(res["rescore_ms"])
            total_ms_list.append(res["total_ms"])
            read_bytes_list.append(res["logical_read_bytes"])

            # Control #4: Uniform random index at matched rerank budget
            rand_ids = set(rng.choice(total_rows, size=rerank_k, replace=False).tolist())
            rand_rec10_list.append(len(rand_ids & gt_top10[idx_q]) / 10.0)

        results[target] = {
            "total_rows": total_rows,
            "n_queries": len(q_ids),
            "nprobe": nprobe,
            "rerank_k": rerank_k,
            "recall_at_10": round(float(np.mean(rec10_list)), 4),
            "recall_at_50": round(float(np.mean(rec50_list)), 4),
            "random_control_recall_at_10": round(float(np.mean(rand_rec10_list)), 4),
            "rust_rabitq_scan_ms_p50": round(float(np.median(scan_ms_list)), 3),
            "rust_pread_rescore_ms_p50": round(float(np.median(rescore_ms_list)), 3),
            "rust_total_ms_p50": round(float(np.median(total_ms_list)), 3),
            "gpu_bruteforce_ms_per_q": round(bf_ms_per_q, 3),
            "avg_logical_pread_bytes": int(np.mean(read_bytes_list)),
            "full_table_bf16_bytes": total_rows * HIDDEN_SIZE * 2,
            "io_reduction_factor": round((total_rows * HIDDEN_SIZE * 2) / max(1, np.mean(read_bytes_list)), 1),
        }
    return results


def bench_workload2_engram(
    widx: WidxReader,
    executor: DeepSeekPartialExecutor,
    engram: EngramRuntime,
    texts: list[str],
) -> dict[str, Any]:
    """Workload 2: Clean Engram HDD cold unsorted vs cold elevator-sorted vs Optane L2 vs RAM L1."""
    from config import default_engram_l2_path

    # Use a fresh isolated benchmark slab so cold HDD tests NEVER hit leftovers from earlier runs!
    bench_slab = default_engram_l2_path().with_name("engram_l2_bench_isolated.bin")
    bench_slab.unlink(missing_ok=True)
    eg_bench = EngramRuntime(widx, device=str(engram.device), l1_ram_cap=200_000, l2_slab_path=bench_slab, enable_l2_slab=True, load_l1_proj=False)
    try:
        # Use the EXACT SAME row set (`probe_rows_1`) across all 4 L1 measurements for an unconfounded A/B!
        token_seqs = [executor.tokenize(t, max_tokens=16) for t in texts[:2]]
        probe_rows = eg_bench.hash_sequence(token_seqs[0], layer_id=1, salt_shift=False)

        # 1. True Cold HDD unsorted (naive random seeks, NO L1, NO L2, page cache dropped!)
        eg_bench.clear_l1_ram()
        eg_bench.drop_os_page_cache()
        _, _, tel_unsorted = eg_bench.fetch_rows(probe_rows, layer_id=1, elevator_sort=False, use_l1_ram=False, use_l2_slab=False)

        # 2. True Cold HDD elevator-sorted on the EXACT SAME rows (page cache dropped, populates L1 + Optane L2!)
        eg_bench.clear_l1_ram()
        eg_bench.drop_os_page_cache()
        _, _, tel_elevator = eg_bench.fetch_rows(probe_rows, layer_id=1, elevator_sort=True, use_l1_ram=True, use_l2_slab=True)

        # 3. True physical L2 Intel Optane slab hit (fsync + POSIX_FADV_DONTNEED flushes dirty slab pages first!)
        eg_bench.clear_l1_ram()
        eg_bench.drop_os_page_cache()
        _, _, tel_l2_optane = eg_bench.fetch_rows(probe_rows, layer_id=1, elevator_sort=True, use_l1_ram=True, use_l2_slab=True)

        # 4. Warm L1 RAM hit
        _, _, tel_l1_ram = eg_bench.fetch_rows(probe_rows, layer_id=1, elevator_sort=True, use_l1_ram=True, use_l2_slab=True)

        # 5. Layer-14 Engram verification (second 101GB shard: true cold HDD -> warm L1 RAM!)
        rows_l14 = eg_bench.hash_sequence(token_seqs[0][:4], layer_id=14, salt_shift=False)
        eg_bench.drop_os_page_cache()
        _, _, tel_l14_cold = eg_bench.fetch_rows(rows_l14, layer_id=14, elevator_sort=True, use_l1_ram=True, use_l2_slab=True)
        _, _, tel_l14_warm = eg_bench.fetch_rows(rows_l14, layer_id=14, elevator_sort=True, use_l1_ram=True, use_l2_slab=True)

        return {
            "l1_cold_hdd_unsorted": tel_unsorted.to_dict(),
            "l1_cold_hdd_elevator_sorted": tel_elevator.to_dict(),
            "l1_warm_l2_optane_slab": tel_l2_optane.to_dict(),
            "l1_warm_l1_ram": tel_l1_ram.to_dict(),
            "l14_cold_hdd_elevator": tel_l14_cold.to_dict(),
            "l14_warm_l1_ram": tel_l14_warm.to_dict(),
            "optane_slab_path": bench_slab.name,
            "speedup_elevator_vs_unsorted_cold_hdd": round(tel_unsorted.elapsed_ms / max(0.001, tel_elevator.elapsed_ms), 2),
            "speedup_optane_vs_cold_hdd": round(tel_unsorted.elapsed_ms / max(0.001, tel_l2_optane.elapsed_ms), 1),
            "speedup_l1_ram_vs_cold_hdd": round(tel_unsorted.elapsed_ms / max(0.001, tel_l1_ram.elapsed_ms), 1),
        }
    finally:
        eg_bench.close()
        bench_slab.unlink(missing_ok=True)


def bench_workload3_cache_tiers(
    widx: WidxReader,
    calib_token_traces: list[list[list[list[int]]]],
    eval_token_traces: list[list[list[list[int]]]],
    device: str = "cuda:0",
) -> list[dict[str, Any]]:
    """Workload 3: Equal-VRAM-budget (~2.41 GiB L1) token-by-token decoding cache comparison:
      - B1a: Pure LRU BF16 (34 slots * 70.78 MB = 2.41 GB VRAM, L2=0)
      - B1b: Pure LRU Packed-FP4 (128 slots * 18.80 MB = 2.41 GB VRAM, L2=0)
      - B2a: Demand SLRU + W-TinyLFU Packed-FP4 (128 slots VRAM, 80/20, L2=0)
      - B2b: Full 3-Tier SLRU Packed-FP4 (L0=16 FP16 + L1=240 Packed-FP4 + L2=640 Pinned RAM)
    Replays REAL token-by-token DeepSeek L0-L7 native_top6 decoding traces (48 experts/token across 8 layers),
    with a mid-stream one-shot scan burst to test scan resistance!
    """
    # Convert [seq][layer][pos][6] -> token-by-token stream: for each token pos, execute L0..L7 top-6
    def seq_to_token_calls(seq_layers: list[list[list[int]]], max_toks: int = 12) -> list[tuple[int, int]]:
        calls: list[tuple[int, int]] = []
        n_toks = min(max_toks, len(seq_layers[0])) if seq_layers else 0
        for pos in range(n_toks):
            for lyr, layer_toks in enumerate(seq_layers):
                for eid in layer_toks[pos]:
                    calls.append((lyr, int(eid)))
        return calls

    hot_stream: list[tuple[int, int]] = []
    for seq in eval_token_traces[:3]:
        hot_stream.extend(seq_to_token_calls(seq, max_toks=10))
    burst_stream: list[tuple[int, int]] = []
    for seq in calib_token_traces[:2]:
        burst_stream.extend(seq_to_token_calls(seq, max_toks=6))

    # Realistic serving stream: hot working set -> one-shot scan burst -> return to hot working set
    replay_stream = hot_stream + burst_stream + hot_stream

    configs = [
        ("B1a_pure_lru_bf16_2.4GB", dict(l0_fp16_slots=0, l1_vram_slots=34, l2_pinned_ram_slots=0, policy="lru", use_tinylfu=False, storage_format="bf16")),
        ("B1b_pure_lru_packed_fp4_2.4GB", dict(l0_fp16_slots=0, l1_vram_slots=128, l2_pinned_ram_slots=0, policy="lru", use_tinylfu=False, storage_format="packed_fp4")),
        ("B2a_slru_packed_fp4_2.4GB", dict(l0_fp16_slots=0, l1_vram_slots=128, l2_pinned_ram_slots=0, policy="slru", use_tinylfu=True, storage_format="packed_fp4")),
        ("B2b_3tier_slru_l0_l1_l2", dict(l0_fp16_slots=16, l1_vram_slots=240, l2_pinned_ram_slots=640, policy="slru", use_tinylfu=True, storage_format="packed_fp4")),
    ]

    rows: list[dict[str, Any]] = []
    for name, cfg in configs:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        cache = ThreeTierExpertCache(widx, device=device, **cfg)
        cache.drop_os_page_cache()
        io_before = ProcIoSnapshot.read()
        t0 = time.monotonic()

        for lyr, eid in replay_stream:
            w1, w2, w3 = cache.get_expert_matrices(lyr, eid)
            del w1, w2, w3

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        proc_delta = ProcIoSnapshot.read().delta(io_before)
        peak_vram = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2) if torch.cuda.is_available() else 0.0
        st = cache.stats.to_dict()
        cache.close()

        rows.append(
            {
                "config": name,
                "storage_format": cfg["storage_format"],
                "policy": cfg["policy"],
                "l0_slots": cfg["l0_fp16_slots"],
                "l1_slots": cfg["l1_vram_slots"],
                "l2_slots": cfg["l2_pinned_ram_slots"],
                "total_expert_calls": st["total_requests"],
                "l0_hits": st["l0_hits"],
                "l1_hits": st["l1_hits_protected"] + st["l1_hits_probationary"],
                "l2_ram_hits": st["l2_ram_hits"],
                "l3_ssd_misses": st["l3_ssd_misses"],
                "vram_hit_rate": st["vram_hit_rate"],
                "ram_or_vram_hit_rate": st["ram_or_vram_hit_rate"],
                "logical_pread_mib": round(st["logical_pread_bytes"] / (1024 * 1024), 2),
                "proc_io_read_mib": round(proc_delta.read_bytes / (1024 * 1024), 2),
                "ssd_read_ms": st["ssd_read_ms"],
                "h2d_ms": st["h2d_ms"],
                "dequant_ms": st["dequant_ms"],
                "total_wall_ms": round(elapsed_ms, 2),
                "peak_vram_mib": peak_vram,
            }
        )
    return rows


@torch.inference_mode()
def run_full_benchmark_suite(
    index_path: Path,
    output_dir: Path,
    suite: str = "full",
    device: str = "cuda:0",
    widx_bin: Path | None = None,
) -> dict[str, Any]:
    """Run all 4 workloads, Baselines B0-B7, and Anti-Potemkin Controls #1-#6 on a CUDA host."""
    output_dir.mkdir(parents=True, exist_ok=True)
    widx = WidxReader(index_path)
    if widx_bin is None:
        widx_bin = RUNTIME_ROOT / "bin" / "widx"

    max_layer = 3 if suite == "quick" else 7
    n_calib = 10 if suite == "quick" else 16
    n_eval = 5 if suite == "quick" else 8
    n_ood = 5 if suite == "quick" else 8
    n_rabitq_q = 10 if suite == "quick" else 20

    calib_texts = get_corpus("calib")[:n_calib]
    eval_prose_texts = get_corpus("eval_prose")[:n_eval]
    ood_code_texts = get_corpus("ood_code")[:n_ood]
    ood_synth_texts = get_corpus("ood_synthetic")[: min(6, n_ood)]

    report: dict[str, Any] = {
        "suite": suite,
        "timestamp_unix": int(time.time()),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "index_path": index_path.name,
        "index_tail_sha256": widx.tail_sha256,
        "max_layer": max_layer,
    }

    # --- Workload 1: RaBitQ 1-bit + IVF Scan vs Exact Brute Force & Random Control (#4) ---
    print(f"[bench] Phase 1/6: Workload 1 RaBitQ+IVF scan ({n_rabitq_q} queries x 3 targets)...", file=sys.stderr, flush=True)
    if widx_bin.exists():
        report["workload1_rabitq"] = bench_workload1_rabitq(widx, widx_bin, index_path, n_queries=n_rabitq_q, device=device)
    else:
        report["workload1_rabitq"] = {"skipped": f"widx binary not found at {widx_bin}"}

    # --- Initialize Executor, Engram, and Frozen Minidora GLA 8.17M ---
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    print("[bench] Phase 2/6: Loading resident statics, 3-tier cache (L0=16, L1=280, L2=640), Engram, Minidora GLA...", file=sys.stderr, flush=True)
    expert_cache = ThreeTierExpertCache(
        widx,
        device=device,
        l0_fp16_slots=16,
        l1_vram_slots=280,
        l2_pinned_ram_slots=640,
        policy="slru",
        use_tinylfu=True,
        storage_format="packed_fp4",
    )
    engram = EngramRuntime(widx, device=device, l1_ram_cap=500_000, enable_l2_slab=True)
    executor = DeepSeekPartialExecutor(widx, expert_cache, engram, device=device, max_layer=max_layer)
    minidora = FrozenMinidoraGLA(device=device, verify_sha=True)

    # --- Workload 2: Engram Tiered Cache & Elevator Scheduling ---
    print("[bench] Phase 3/6: Workload 2 Engram HDD cold vs elevator vs Optane L2 vs RAM L1...", file=sys.stderr, flush=True)
    report["workload2_engram"] = bench_workload2_engram(widx, executor, engram, eval_prose_texts)

    # --- Collect Unlabeled Calibration Traces strictly from Domain-A Calib (NO eval/OOD!) ---
    print(f"[bench] Phase 4/6: Collecting Domain-A calibration traces ({len(calib_texts)} seqs, L0..L{max_layer})...", file=sys.stderr, flush=True)
    calib_swarm_feats: list[torch.Tensor] = []
    calib_solo_feats: list[torch.Tensor] = []
    calib_layer_freq_rows: list[list[torch.Tensor]] = [[] for _ in range(max_layer + 1)]
    calib_layer_counts = [np.zeros(N_ROUTED_EXPERTS, dtype=np.float64) for _ in range(max_layer + 1)]
    calib_seq_experts: list[list[list[int]]] = []
    calib_token_traces: list[list[list[list[int]]]] = []

    for text in calib_texts:
        toks = executor.tokenize(text, max_tokens=16)
        res = executor.forward_sequence(toks, max_layer=max_layer, engram_mode="real")
        sw = minidora.encode_swarm(text, mode="swarm")
        so = minidora.encode_swarm(text, mode="solo")
        calib_swarm_feats.append(sw["feat"].cpu())
        calib_solo_feats.append(so["feat"].cpu())
        seq_exp: list[list[int]] = []
        seq_tok_exp: list[list[list[int]]] = []
        for tr in res["layer_traces"]:
            lyr = tr["layer"]
            freq = torch.zeros(N_ROUTED_EXPERTS, dtype=torch.float32)
            for pos_ids in tr["native_top6"]:
                for eid in pos_ids:
                    freq[eid] += 1.0
                    calib_layer_counts[lyr][eid] += 1.0
            freq /= max(1, len(tr["native_top6"]))
            calib_layer_freq_rows[lyr].append(freq)
            seq_exp.append(tr["unique_experts"])
            seq_tok_exp.append(tr["native_top6"])
        calib_seq_experts.append(seq_exp)
        calib_token_traces.append(seq_tok_exp)

    # Fit B3 Popularity, B4 Order-1 Markov, B6 Solo Probe, B7 Swarm Probe strictly on Domain-A Calib
    b3_pop = PopularityPriorPredictor(num_layers=max_layer + 1)
    b3_pop.fit(calib_layer_counts)
    b4_markov = Order1MarkovPredictor(num_layers=max_layer + 1)
    b4_markov.fit(calib_seq_experts)

    b6_solo_probe = SwarmLookaheadProbe(feat_dim=256, num_layers=max_layer + 1, device=device)
    b6_solo_probe.fit_from_calibration_traces(
        torch.stack(calib_solo_feats),
        [torch.stack(rows) for rows in calib_layer_freq_rows],
    )
    b7_swarm_probe = SwarmLookaheadProbe(feat_dim=768, num_layers=max_layer + 1, device=device)
    b7_swarm_probe.fit_from_calibration_traces(
        torch.stack(calib_swarm_feats),
        [torch.stack(rows) for rows in calib_layer_freq_rows],
    )

    # --- Select a fixed 1024-row head.weight subset (covering actual tokens + uniform sample) for exact logit KL ---
    rng_head = np.random.default_rng(777)
    head_row_ids = sorted(set(rng_head.choice(129_280, size=1024, replace=False).tolist()))
    eval_head_rows, _ = executor.read_head_subset(head_row_ids)

    # --- Evaluate B0 Exact Oracle + Functional Fidelity Ablations + Anti-Potemkin Controls (#2, #3, #4) ---
    eval_oracle_records: list[dict[str, Any]] = []
    eval_token_traces_for_w3: list[list[list[list[int]]]] = []
    eval_texts_combined = (
        [("prose", t) for t in eval_prose_texts]
        + [("ood_code", t) for t in ood_code_texts]
        + [("ood_synthetic", t) for t in ood_synth_texts]
    )

    # Measure cold vs warm latency on exact oracle (Control #1: POSIX_FADV_DONTNEED + /proc/self/io)
    # Drop ALL shard page caches (experts, engram + fsynced slab, embed, head) and report Engram telemetry!
    expert_cache.clear()
    expert_cache.reset_stats()
    expert_cache.drop_os_page_cache()
    engram.clear_l1_ram()
    engram.drop_os_page_cache()
    executor.drop_os_page_cache()
    first_toks = executor.tokenize(eval_prose_texts[0], max_tokens=6)
    cold_oracle_run = executor.forward_sequence(first_toks, max_layer=max_layer, engram_mode="real")
    cold_io = {
        "elapsed_ms": cold_oracle_run["elapsed_ms"],
        "proc_io_read_bytes": cold_oracle_run["proc_io_read_bytes"],
        "logical_expert_pread_bytes": expert_cache.stats.logical_pread_bytes,
        "embed_pread_bytes": cold_oracle_run["embed_pread_bytes"],
        "l3_ssd_misses": expert_cache.stats.l3_ssd_misses,
        "engram_telemetry": cold_oracle_run["engram_telemetry"],
    }
    expert_cache.reset_stats()
    warm_oracle_run = executor.forward_sequence(first_toks, max_layer=max_layer, engram_mode="real")
    warm_io = {
        "elapsed_ms": warm_oracle_run["elapsed_ms"],
        "proc_io_read_bytes": warm_oracle_run["proc_io_read_bytes"],
        "logical_expert_pread_bytes": expert_cache.stats.logical_pread_bytes,
        "embed_pread_bytes": warm_oracle_run["embed_pread_bytes"],
        "vram_hit_rate": expert_cache.stats.vram_hit_rate,
        "ram_or_vram_hit_rate": expert_cache.stats.ram_or_vram_hit_rate,
        "engram_telemetry": warm_oracle_run["engram_telemetry"],
    }
    report["control1_cold_vs_warm_page_cache"] = {
        "cold_after_fadv_dontneed": cold_io,
        "warm_cached_repeat": warm_io,
        "cold_to_warm_speedup": round(cold_io["elapsed_ms"] / max(0.01, warm_io["elapsed_ms"]), 2),
    }

    # Collect B0 oracle outputs across eval_prose + ood_code + ood_synthetic
    print(f"[bench] Phase 5/6: Evaluating B0 oracle ({len(eval_texts_combined)} seqs) + fidelity controls + B3-B7 prefetch ladder...", file=sys.stderr, flush=True)
    for dom, text in eval_texts_combined:
        toks = executor.tokenize(text, max_tokens=16)
        out = executor.forward_sequence(toks, max_layer=max_layer, engram_mode="real")
        eval_oracle_records.append({"domain": dom, "text": text, "toks": toks, "oracle": out})
        if dom == "prose":
            eval_token_traces_for_w3.append([tr["native_top6"] for tr in out["layer_traces"]])

    # Functional fidelity & Anti-Potemkin Controls (#2 Permuted Experts, #3 Salt-Shifted Engram, #4 Random Router, Adaptive-k)
    fidelity_subset = eval_oracle_records[: min(4, len(eval_oracle_records))]
    rng_ctrl = np.random.default_rng(2026)
    expert_perm = np.stack([rng_ctrl.permutation(N_ROUTED_EXPERTS) for _ in range(NUM_AVAILABLE_MOE_LAYERS)])

    fidelity_modes = [
        ("B0_exact_oracle_k6", dict(top_k=6, adaptive_k_threshold=None, engram_mode="real", expert_perm=None, random_router_rng=None)),
        ("adaptive_k_tau0.45", dict(top_k=6, adaptive_k_threshold=0.45, engram_mode="real", expert_perm=None, random_router_rng=None)),
        ("top2_fixed_budget", dict(top_k=2, adaptive_k_threshold=None, engram_mode="real", expert_perm=None, random_router_rng=None)),
        ("engram_off_ablation", dict(top_k=6, adaptive_k_threshold=None, engram_mode="off", expert_perm=None, random_router_rng=None)),
        ("control3_engram_salt_shift", dict(top_k=6, adaptive_k_threshold=None, engram_mode="salt_shift", expert_perm=None, random_router_rng=None)),
        ("control2_permuted_experts", dict(top_k=6, adaptive_k_threshold=None, engram_mode="real", expert_perm=expert_perm, random_router_rng=None)),
        ("control4_random_router", dict(top_k=6, adaptive_k_threshold=None, engram_mode="real", expert_perm=None, random_router_rng=np.random.default_rng(1337))),
    ]
    fidelity_rows: list[dict[str, Any]] = []
    for mode_name, mcfg in fidelity_modes:
        l2s, coss, kls, top1s, avg_ks, gate_means, engram_deltas = [], [], [], [], [], [], []
        for rec in fidelity_subset:
            out = executor.forward_sequence(rec["toks"], max_layer=max_layer, **mcfg)
            fid = executor.compute_functional_fidelity(rec["oracle"]["h_final"], out["h_final"], eval_head_rows)
            l2s.append(fid["rel_l2_error"])
            coss.append(fid["cosine_sim"])
            kls.append(fid["projected_logit_kl"])
            top1s.append(fid["top1_head_agreement"])
            avg_ks.append(float(np.mean([tr["avg_k"] for tr in out["layer_traces"]])))
            if out["engram_gate_stats"] is not None:
                gate_means.append(out["engram_gate_stats"]["gate_mean"])
                engram_deltas.append(out["engram_gate_stats"]["delta_over_input_norm"])
        fidelity_rows.append(
            {
                "mode": mode_name,
                "avg_active_k": round(float(np.mean(avg_ks)), 3),
                "rel_l2_error": round(float(np.mean(l2s)), 6),
                "cosine_sim": round(float(np.mean(coss)), 6),
                "projected_logit_kl": round(float(np.mean(kls)), 6),
                "top1_head_agreement": round(float(np.mean(top1s)), 4),
                "engram_gate_mean": round(float(np.mean(gate_means)), 5) if gate_means else None,
                "engram_delta_norm_ratio": round(float(np.mean(engram_deltas)), 5) if engram_deltas else None,
            }
        )
    report["functional_fidelity_and_controls"] = fidelity_rows

    # --- Workload 4: Prefetching & Routing Baseline Ladder (B3-B7 + Controls #5 & #6) on In-Domain vs OOD ---
    prefetch_budget = 16
    predictor_rows: list[dict[str, Any]] = []
    for dom_group, subset in (
        ("in_domain_prose", [r for r in eval_oracle_records if r["domain"] == "prose"]),
        ("ood_code", [r for r in eval_oracle_records if r["domain"] == "ood_code"]),
        ("ood_synthetic", [r for r in eval_oracle_records if r["domain"] == "ood_synthetic"]),
    ):
        for pred_name in (
            "B3_popularity_prior",
            "B4_order1_markov",
            "B5_native_pregate",
            "B6_solo_minidora",
            "B7_swarm_3peer_ungated",
            "B7_swarm_3peer_governed",
            "control5a_swarm_clone_peers",
            "control5b_swarm_adversarial_peer",
            "control4_random_prefetch",
        ):
            gp = GoodPredMetrics()
            gov = GovernorState(tau_pref=0.06, min_precision=0.35)
            rng_p = np.random.default_rng(4242)
            dispersions: list[float] = []

            for rec in subset:
                text = rec["text"]
                oracle = rec["oracle"]
                sw_info = None
                if pred_name == "B6_solo_minidora":
                    sw_info = minidora.encode_swarm(text, mode="solo")
                elif pred_name in ("B7_swarm_3peer_ungated", "B7_swarm_3peer_governed"):
                    sw_info = minidora.encode_swarm(text, mode="swarm")
                elif pred_name == "control5a_swarm_clone_peers":
                    sw_info = minidora.encode_swarm(text, mode="clone")
                elif pred_name == "control5b_swarm_adversarial_peer":
                    sw_info = minidora.encode_swarm(text, mode="adversarial", adversarial_rng=rng_p)
                if sw_info is not None:
                    dispersions.append(sw_info["dispersion"])

                for lyr in range(max_layer):
                    next_lyr = lyr + 1
                    actual_next = set(oracle["layer_traces"][next_lyr]["unique_experts"])
                    cur_active = oracle["layer_traces"][lyr]["unique_experts"]
                    x_cur = oracle["ffn_inputs"][lyr].to(device)

                    if pred_name == "B3_popularity_prior":
                        preds = b3_pop.predict_next(next_lyr, prefetch_budget)
                    elif pred_name == "B4_order1_markov":
                        preds = b4_markov.predict_next(lyr, cur_active, prefetch_budget)
                    elif pred_name == "B5_native_pregate":
                        preds = native_pregate_predict(x_cur, executor.gates_w[next_lyr], executor.gates_b[next_lyr], prefetch_budget)
                    elif pred_name == "B6_solo_minidora":
                        probs = b6_solo_probe.predict_probs(next_lyr, sw_info["feat"])
                        preds = probs.topk(prefetch_budget).indices.cpu().tolist()
                    elif pred_name in ("B7_swarm_3peer_ungated", "control5a_swarm_clone_peers", "control5b_swarm_adversarial_peer"):
                        probs = b7_swarm_probe.predict_probs(next_lyr, sw_info["feat"])
                        preds = probs.topk(prefetch_budget).indices.cpu().tolist()
                    elif pred_name == "B7_swarm_3peer_governed":
                        probs = b7_swarm_probe.predict_probs(next_lyr, sw_info["feat"])
                        top_vals, top_idx = probs.topk(prefetch_budget)
                        preds = [int(i.item()) for v, i in zip(top_vals, top_idx) if float(v.item()) >= gov.tau_pref]
                        gov.record(preds, actual_next)
                    else:
                        preds = rng_p.choice(N_ROUTED_EXPERTS, size=prefetch_budget, replace=False).tolist()

                    gp.update(preds, actual_next)

            m = gp.to_dict()
            predictor_rows.append(
                {
                    "domain": dom_group,
                    "predictor": pred_name,
                    "budget": prefetch_budget,
                    **m,
                    "governor_final_tau": round(gov.tau_pref, 4) if pred_name == "B7_swarm_3peer_governed" else None,
                    "governor_throttled_steps": gov.throttled_steps if pred_name == "B7_swarm_3peer_governed" else 0,
                    "mean_swarm_dispersion": round(float(np.mean(dispersions)), 4) if dispersions else None,
                }
            )
    report["workload4_prefetch_ladder"] = predictor_rows

    # Release main executor VRAM before Workload 3 cache-tier sweep so peak VRAM measurements are clean
    report["executor_peak_vram_mib"] = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 2) if torch.cuda.is_available() else 0.0
    )
    executor.close()
    expert_cache.close()
    engram.close()
    del executor, expert_cache, engram, minidora, eval_head_rows
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # --- Workload 3: Equal-VRAM Cache Tier Ablation (B1 BF16 LRU vs Packed-FP4 LRU vs B2 SLRU vs 3-Tier) ---
    print("[bench] Phase 6/6: Workload 3 equal-VRAM token-level cache tier ablation (B1a/B1b/B2a/B2b)...", file=sys.stderr, flush=True)
    w3_rows = bench_workload3_cache_tiers(widx, calib_token_traces, eval_token_traces_for_w3, device=device)
    report["workload3_cache_tiers"] = w3_rows

    # Save reproducible JSON & CSV files
    (output_dir / f"bench_{suite}.json").write_text(json.dumps(report, indent=2))
    _write_csv(output_dir / f"workload3_cache_tiers_{suite}.csv", w3_rows)
    _write_csv(output_dir / f"functional_fidelity_{suite}.csv", fidelity_rows)
    _write_csv(output_dir / f"workload4_prefetch_ladder_{suite}.csv", predictor_rows)

    return report


@torch.inference_mode()
def refresh_affected_benchmarks(
    index_path: Path,
    output_dir: Path,
    device: str = "cuda:0",
    widx_bin: Path | None = None,
) -> dict[str, Any]:
    """Re-run all benchmark sections affected by post-audit fixes (W1 RaBitQ, W2 Optane/HDD,
    Control #1 full page-cache drop, and W4 governor) and update bench_full.json + W4 CSV in place."""
    base_json = output_dir / "bench_full.json"
    if not base_json.exists():
        return run_full_benchmark_suite(index_path, output_dir, suite="full", device=device, widx_bin=widx_bin)

    report = json.loads(base_json.read_text())
    report["index_path"] = index_path.name
    widx = WidxReader(index_path)
    if widx_bin is None:
        widx_bin = RUNTIME_ROOT / "bin" / "widx"
    max_layer = int(report.get("max_layer", 7))

    calib_texts = get_corpus("calib")[:16]
    eval_prose_texts = get_corpus("eval_prose")[:8]
    ood_code_texts = get_corpus("ood_code")[:8]
    ood_synth_texts = get_corpus("ood_synthetic")[:6]

    print("[refresh] 1/4: Re-running Workload 1 RaBitQ+IVF (post-bias fix)...", file=sys.stderr, flush=True)
    report["workload1_rabitq"] = bench_workload1_rabitq(widx, widx_bin, index_path, n_queries=20, device=device)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    expert_cache = ThreeTierExpertCache(
        widx,
        device=device,
        l0_fp16_slots=16,
        l1_vram_slots=280,
        l2_pinned_ram_slots=640,
        policy="slru",
        use_tinylfu=True,
        storage_format="packed_fp4",
    )
    engram = EngramRuntime(widx, device=device, l1_ram_cap=500_000, enable_l2_slab=True)
    executor = DeepSeekPartialExecutor(widx, expert_cache, engram, device=device, max_layer=max_layer)
    minidora = FrozenMinidoraGLA(device=device, verify_sha=True)

    print("[refresh] 2/4: Re-running Workload 2 Engram (fsync Optane + same-row A/B)...", file=sys.stderr, flush=True)
    report["workload2_engram"] = bench_workload2_engram(widx, executor, engram, eval_prose_texts)

    print("[refresh] 3/4: Re-running Control #1 (full embed/head/expert/engram page-cache drop)...", file=sys.stderr, flush=True)
    expert_cache.clear()
    expert_cache.reset_stats()
    expert_cache.drop_os_page_cache()
    engram.clear_l1_ram()
    engram.drop_os_page_cache()
    executor.drop_os_page_cache()
    first_toks = executor.tokenize(eval_prose_texts[0], max_tokens=6)
    cold_run = executor.forward_sequence(first_toks, max_layer=max_layer, engram_mode="real")
    cold_io = {
        "elapsed_ms": cold_run["elapsed_ms"],
        "proc_io_read_bytes": cold_run["proc_io_read_bytes"],
        "logical_expert_pread_bytes": expert_cache.stats.logical_pread_bytes,
        "embed_pread_bytes": cold_run["embed_pread_bytes"],
        "l3_ssd_misses": expert_cache.stats.l3_ssd_misses,
        "engram_telemetry": cold_run["engram_telemetry"],
    }
    expert_cache.reset_stats()
    warm_run = executor.forward_sequence(first_toks, max_layer=max_layer, engram_mode="real")
    warm_io = {
        "elapsed_ms": warm_run["elapsed_ms"],
        "proc_io_read_bytes": warm_run["proc_io_read_bytes"],
        "logical_expert_pread_bytes": expert_cache.stats.logical_pread_bytes,
        "embed_pread_bytes": warm_run["embed_pread_bytes"],
        "vram_hit_rate": expert_cache.stats.vram_hit_rate,
        "ram_or_vram_hit_rate": expert_cache.stats.ram_or_vram_hit_rate,
        "engram_telemetry": warm_run["engram_telemetry"],
    }
    report["control1_cold_vs_warm_page_cache"] = {
        "cold_after_fadv_dontneed": cold_io,
        "warm_cached_repeat": warm_io,
        "cold_to_warm_speedup": round(cold_io["elapsed_ms"] / max(0.01, warm_io["elapsed_ms"]), 2),
    }

    print("[refresh] 4/4: Re-running Workload 4 prefetch ladder (post-governor recovery fix)...", file=sys.stderr, flush=True)
    calib_swarm_feats, calib_solo_feats = [], []
    calib_layer_freq_rows: list[list[torch.Tensor]] = [[] for _ in range(max_layer + 1)]
    calib_layer_counts = [np.zeros(N_ROUTED_EXPERTS, dtype=np.float64) for _ in range(max_layer + 1)]
    calib_seq_experts: list[list[list[int]]] = []
    for text in calib_texts:
        toks = executor.tokenize(text, max_tokens=16)
        res = executor.forward_sequence(toks, max_layer=max_layer, engram_mode="real")
        calib_swarm_feats.append(minidora.encode_swarm(text, mode="swarm")["feat"].cpu())
        calib_solo_feats.append(minidora.encode_swarm(text, mode="solo")["feat"].cpu())
        seq_exp = []
        for tr in res["layer_traces"]:
            lyr = tr["layer"]
            freq = torch.zeros(N_ROUTED_EXPERTS, dtype=torch.float32)
            for pos_ids in tr["native_top6"]:
                for eid in pos_ids:
                    freq[eid] += 1.0
                    calib_layer_counts[lyr][eid] += 1.0
            freq /= max(1, len(tr["native_top6"]))
            calib_layer_freq_rows[lyr].append(freq)
            seq_exp.append(tr["unique_experts"])
        calib_seq_experts.append(seq_exp)

    b3_pop = PopularityPriorPredictor(num_layers=max_layer + 1)
    b3_pop.fit(calib_layer_counts)
    b4_markov = Order1MarkovPredictor(num_layers=max_layer + 1)
    b4_markov.fit(calib_seq_experts)
    b6_solo_probe = SwarmLookaheadProbe(feat_dim=256, num_layers=max_layer + 1, device=device)
    b6_solo_probe.fit_from_calibration_traces(torch.stack(calib_solo_feats), [torch.stack(r) for r in calib_layer_freq_rows])
    b7_swarm_probe = SwarmLookaheadProbe(feat_dim=768, num_layers=max_layer + 1, device=device)
    b7_swarm_probe.fit_from_calibration_traces(torch.stack(calib_swarm_feats), [torch.stack(r) for r in calib_layer_freq_rows])

    eval_oracle_records = []
    for dom, text in (
        [("prose", t) for t in eval_prose_texts]
        + [("ood_code", t) for t in ood_code_texts]
        + [("ood_synthetic", t) for t in ood_synth_texts]
    ):
        toks = executor.tokenize(text, max_tokens=16)
        out = executor.forward_sequence(toks, max_layer=max_layer, engram_mode="real")
        eval_oracle_records.append({"domain": dom, "text": text, "toks": toks, "oracle": out})

    prefetch_budget = 16
    predictor_rows: list[dict[str, Any]] = []
    for dom_group, subset in (
        ("in_domain_prose", [r for r in eval_oracle_records if r["domain"] == "prose"]),
        ("ood_code", [r for r in eval_oracle_records if r["domain"] == "ood_code"]),
        ("ood_synthetic", [r for r in eval_oracle_records if r["domain"] == "ood_synthetic"]),
    ):
        for pred_name in (
            "B3_popularity_prior",
            "B4_order1_markov",
            "B5_native_pregate",
            "B6_solo_minidora",
            "B7_swarm_3peer_ungated",
            "B7_swarm_3peer_governed",
            "control5a_swarm_clone_peers",
            "control5b_swarm_adversarial_peer",
            "control4_random_prefetch",
        ):
            gp = GoodPredMetrics()
            gov = GovernorState(tau_pref=0.06, min_precision=0.35)
            rng_p = np.random.default_rng(4242)
            dispersions: list[float] = []
            for rec in subset:
                text = rec["text"]
                oracle = rec["oracle"]
                sw_info = None
                if pred_name == "B6_solo_minidora":
                    sw_info = minidora.encode_swarm(text, mode="solo")
                elif pred_name in ("B7_swarm_3peer_ungated", "B7_swarm_3peer_governed"):
                    sw_info = minidora.encode_swarm(text, mode="swarm")
                elif pred_name == "control5a_swarm_clone_peers":
                    sw_info = minidora.encode_swarm(text, mode="clone")
                elif pred_name == "control5b_swarm_adversarial_peer":
                    sw_info = minidora.encode_swarm(text, mode="adversarial", adversarial_rng=rng_p)
                if sw_info is not None:
                    dispersions.append(sw_info["dispersion"])
                for lyr in range(max_layer):
                    next_lyr = lyr + 1
                    actual_next = set(oracle["layer_traces"][next_lyr]["unique_experts"])
                    cur_active = oracle["layer_traces"][lyr]["unique_experts"]
                    x_cur = oracle["ffn_inputs"][lyr].to(device)
                    if pred_name == "B3_popularity_prior":
                        preds = b3_pop.predict_next(next_lyr, prefetch_budget)
                    elif pred_name == "B4_order1_markov":
                        preds = b4_markov.predict_next(lyr, cur_active, prefetch_budget)
                    elif pred_name == "B5_native_pregate":
                        preds = native_pregate_predict(x_cur, executor.gates_w[next_lyr], executor.gates_b[next_lyr], prefetch_budget)
                    elif pred_name == "B6_solo_minidora":
                        preds = b6_solo_probe.predict_probs(next_lyr, sw_info["feat"]).topk(prefetch_budget).indices.cpu().tolist()
                    elif pred_name in ("B7_swarm_3peer_ungated", "control5a_swarm_clone_peers", "control5b_swarm_adversarial_peer"):
                        preds = b7_swarm_probe.predict_probs(next_lyr, sw_info["feat"]).topk(prefetch_budget).indices.cpu().tolist()
                    elif pred_name == "B7_swarm_3peer_governed":
                        probs = b7_swarm_probe.predict_probs(next_lyr, sw_info["feat"])
                        top_vals, top_idx = probs.topk(prefetch_budget)
                        preds = [int(i.item()) for v, i in zip(top_vals, top_idx) if float(v.item()) >= gov.tau_pref]
                        gov.record(preds, actual_next)
                    else:
                        preds = rng_p.choice(N_ROUTED_EXPERTS, size=prefetch_budget, replace=False).tolist()
                    gp.update(preds, actual_next)
            predictor_rows.append(
                {
                    "domain": dom_group,
                    "predictor": pred_name,
                    "budget": prefetch_budget,
                    **gp.to_dict(),
                    "governor_final_tau": round(gov.tau_pref, 4) if pred_name == "B7_swarm_3peer_governed" else None,
                    "governor_throttled_steps": gov.throttled_steps if pred_name == "B7_swarm_3peer_governed" else 0,
                    "mean_swarm_dispersion": round(float(np.mean(dispersions)), 4) if dispersions else None,
                }
            )

    report["workload4_prefetch_ladder"] = predictor_rows
    report["timestamp_unix"] = int(time.time())
    report["post_audit_refreshed_sections"] = [
        "workload1_rabitq",
        "workload2_engram",
        "control1_cold_vs_warm_page_cache",
        "workload4_prefetch_ladder",
    ]
    executor.close()
    expert_cache.close()
    engram.close()

    base_json.write_text(json.dumps(report, indent=2))
    _write_csv(output_dir / "workload4_prefetch_ladder_full.csv", predictor_rows)
    return report
