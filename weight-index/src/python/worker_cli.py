#!/usr/bin/env python3
"""Python/CUDA worker CLI invoked by Rust `widx` or directly on a CUDA host.

Subcommands:
  - build-index : Build `.widx v1` sidecar index from 12 verified DeepSeek shards
  - route       : Execute L0..L_max partial DeepSeek forward with selectable policy/controls
  - bench       : Run full or quick reproducible GPU benchmark suite (Workloads 1-4, B0-B7, Controls #1-#6)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

# Ensure `src/python` is importable regardless of cwd
sys.path.insert(0, str(Path(__file__).resolve().parent))

from baselines import native_pregate_predict
from bench_suite import refresh_affected_benchmarks, run_full_benchmark_suite
from cache import ThreeTierExpertCache
from config import DEEPSEEK_DIR, N_ROUTED_EXPERTS, NUM_AVAILABLE_MOE_LAYERS, RUNTIME_ROOT
from deepseek_partial import DeepSeekPartialExecutor
from engram_runtime import EngramRuntime
from minidora_swarm import FrozenMinidoraGLA
from widx_io import WidxReader, build_widx_v1

SUPPORTED_ROUTE_POLICIES = (
    "exact_oracle",
    "slru",
    "lru",
    "pregate",
    "swarm",
    "solo",
    "random",
    "permuted",
    "salt_shift",
)


def cmd_build_index(args: argparse.Namespace) -> None:
    res = build_widx_v1(
        output_path=Path(args.index),
        deepseek_dir=Path(args.deepseek_dir),
        nlist_embed=args.nlist_embed,
        nlist_head=args.nlist_head,
        nlist_experts=args.nlist_experts,
        full_ssd_sha=args.full_ssd_sha,
    )
    print(json.dumps(res))


def cmd_route(args: argparse.Namespace) -> None:
    payload = json.loads(args.args_json)
    text = payload.get("text", "")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Missing non-empty 'text' string")
    policy = payload.get("policy", "exact_oracle")
    if policy not in SUPPORTED_ROUTE_POLICIES:
        raise ValueError(f"Unsupported policy '{policy}'. Allowed: {SUPPORTED_ROUTE_POLICIES}")
    max_layer = int(payload.get("max_layer", 7))
    if not (0 <= max_layer < NUM_AVAILABLE_MOE_LAYERS):
        raise ValueError(f"max_layer must be in 0..{NUM_AVAILABLE_MOE_LAYERS - 1}")
    adaptive_k = bool(payload.get("adaptive_k", False))
    cold = bool(payload.get("cold", False))
    prefetch_budget = int(payload.get("prefetch_budget", 8))

    widx = WidxReader(Path(args.index))
    cache = ThreeTierExpertCache(
        widx,
        l0_fp16_slots=16,
        l1_vram_slots=240,
        l2_pinned_ram_slots=384,
        policy="lru" if policy == "lru" else "slru",
        use_tinylfu=(policy != "lru"),
    )
    engram = EngramRuntime(widx, enable_l2_slab=True)
    executor = DeepSeekPartialExecutor(widx, cache, engram, max_layer=max_layer)
    try:
        if cold:
            cache.drop_os_page_cache()
            engram.drop_os_page_cache()
            executor.drop_os_page_cache()
        toks = executor.tokenize(text, max_tokens=24)

        expert_perm = None
        rand_rng = None
        engram_mode = "real"
        prefetch_hook = None
        swarm_info = None

        if policy == "permuted":
            expert_perm = np.stack([np.random.default_rng(2026 + l).permutation(N_ROUTED_EXPERTS) for l in range(NUM_AVAILABLE_MOE_LAYERS)])
        elif policy == "random":
            rand_rng = np.random.default_rng(1337)
        elif policy == "salt_shift":
            engram_mode = "salt_shift"
        elif policy == "pregate":
            def _pregate_hook(lyr: int, x_ffn: torch.Tensor, _toks: list[int]) -> list[int]:
                preds = native_pregate_predict(x_ffn, executor.gates_w[lyr + 1], executor.gates_b[lyr + 1], prefetch_budget)
                issued = []
                for eid in preds:
                    if cache.prefetch(lyr + 1, eid, allow_ssd=True):
                        issued.append(eid)
                return issued
            prefetch_hook = _pregate_hook
        elif policy in ("swarm", "solo"):
            minidora = FrozenMinidoraGLA(verify_sha=True)
            swarm_info = minidora.encode_swarm(text, mode=policy)
            # Confidence-gated async pre-gating modulated by swarm dispersion:
            # higher dispersion shrinks speculative prefetch budget to prevent cache pollution.
            disp = swarm_info["dispersion"]
            eff_budget = max(2, min(prefetch_budget, int(round(prefetch_budget / max(1.0, disp * 0.5)))))
            def _swarm_hook(lyr: int, x_ffn: torch.Tensor, _toks: list[int]) -> list[int]:
                preds = native_pregate_predict(x_ffn, executor.gates_w[lyr + 1], executor.gates_b[lyr + 1], eff_budget)
                issued = []
                for eid in preds:
                    if cache.prefetch(lyr + 1, eid, allow_ssd=True):
                        issued.append(eid)
                return issued
            prefetch_hook = _swarm_hook

        res = executor.forward_sequence(
            toks,
            max_layer=max_layer,
            adaptive_k_threshold=0.45 if adaptive_k else None,
            engram_mode=engram_mode,
            expert_perm=expert_perm,
            random_router_rng=rand_rng,
            prefetch_hook=prefetch_hook,
        )
        out = {
            "policy": policy,
            "max_layer": max_layer,
            "num_tokens": len(toks),
            "elapsed_ms": res["elapsed_ms"],
            "peak_vram_mib": res["peak_vram_mib"],
            "embed_pread_bytes": res["embed_pread_bytes"],
            "proc_io_read_bytes": res["proc_io_read_bytes"],
            "cache_stats": cache.stats.to_dict(),
            "engram_telemetry": res["engram_telemetry"],
            "engram_gate_stats": res["engram_gate_stats"],
            "swarm_dispersion": round(swarm_info["dispersion"], 4) if swarm_info else None,
            "layer_expert_counts": [
                {
                    "layer": tr["layer"],
                    "unique_experts": len(tr["unique_experts"]),
                    "avg_k": tr["avg_k"],
                    "prefetched_next": len(tr["prefetched_next"]),
                }
                for tr in res["layer_traces"]
            ],
        }
        print(json.dumps(out))
    finally:
        executor.close()
        cache.close()
        engram.close()


def cmd_bench(args: argparse.Namespace) -> None:
    payload = json.loads(args.args_json)
    suite = payload.get("suite", "quick")
    out_dir = Path(payload.get("output_dir", str(RUNTIME_ROOT / "benchmarks")))
    if suite == "refresh_affected":
        report = refresh_affected_benchmarks(index_path=Path(args.index), output_dir=out_dir)
    else:
        report = run_full_benchmark_suite(
            index_path=Path(args.index),
            output_dir=out_dir,
            suite=suite,
        )
    print(json.dumps(report))


def main() -> None:
    parser = argparse.ArgumentParser(description="Minidora-Swarm x Static Weight Index CUDA Worker")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build-index")
    p_build.add_argument("--index", default=str(RUNTIME_ROOT / "index/deepseek_v41_l0_l7.widx"))
    p_build.add_argument("--deepseek-dir", default=str(DEEPSEEK_DIR))
    p_build.add_argument("--nlist-embed", type=int, default=1024)
    p_build.add_argument("--nlist-head", type=int, default=1024)
    p_build.add_argument("--nlist-experts", type=int, default=64)
    p_build.add_argument("--full-ssd-sha", action="store_true")

    p_route = sub.add_parser("route")
    p_route.add_argument("--index", default=str(RUNTIME_ROOT / "index/deepseek_v41_l0_l7.widx"))
    p_route.add_argument("--args-json", default="{}")

    p_bench = sub.add_parser("bench")
    p_bench.add_argument("--index", default=str(RUNTIME_ROOT / "index/deepseek_v41_l0_l7.widx"))
    p_bench.add_argument("--args-json", default="{}")

    args = parser.parse_args()
    if args.cmd == "build-index":
        cmd_build_index(args)
    elif args.cmd == "route":
        cmd_route(args)
    elif args.cmd == "bench":
        cmd_bench(args)


if __name__ == "__main__":
    main()
