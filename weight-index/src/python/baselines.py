"""Honest baseline ladder (B0-B7) and ProMoE GOODPRED prefetch evaluator.

Baselines:
  B0: Exact Native-Gate Top-6 Oracle
  B1: Demand-Only Pure LRU (BF16 vs Packed-FP4 at matched VRAM GB budget)
  B2: Demand-Only SLRU / W-TinyLFU
  B3: Global Popularity Top-k Prior (calibrated strictly on Domain-A)
  B4: Order-1 Markov / Co-Activation Persistence Prefetcher (calibrated strictly on Domain-A)
  B5: Native Pre-Gating (Pre-gated MoE, Hwang et al. — frozen layers.(l+1).ffn.gate.weight)
  B6: Solo 1-Peer Minidora GLA Prefetcher
  B7: Minidora-Swarm 3-Peer + Confidence-Gated SLRU + Closed-Loop Governor (+ Clone & Adversarial controls)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from config import N_ROUTED_EXPERTS, NUM_AVAILABLE_MOE_LAYERS


@dataclass
class GoodPredMetrics:
    total_prefetched: int = 0
    useful_prefetched: int = 0  # prefetched AND actually selected by native gate
    total_actual_experts: int = 0
    covered_actual_experts: int = 0  # actual experts present in prefetch set
    polluted_prefetches: int = 0  # prefetched but NOT selected

    def update(self, predicted: list[int], actual: set[int]) -> None:
        pred_set = set(predicted)
        hits = len(pred_set & actual)
        self.total_prefetched += len(pred_set)
        self.useful_prefetched += hits
        self.polluted_prefetches += len(pred_set) - hits
        self.total_actual_experts += len(actual)
        self.covered_actual_experts += hits

    @property
    def precision(self) -> float:
        return self.useful_prefetched / max(1, self.total_prefetched)

    @property
    def recall(self) -> float:
        return self.covered_actual_experts / max(1, self.total_actual_experts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_prefetched": self.total_prefetched,
            "useful_prefetched": self.useful_prefetched,
            "polluted_prefetches": self.polluted_prefetches,
            "prefetch_precision": round(self.precision, 4),
            "prefetch_recall": round(self.recall, 4),
        }


class PopularityPriorPredictor:
    """B3: Global Popularity Prior calibrated strictly on Domain-A unlabeled native gate traces."""

    def __init__(self, num_layers: int = NUM_AVAILABLE_MOE_LAYERS) -> None:
        self.num_layers = num_layers
        self.top_experts: list[list[int]] = [[] for _ in range(num_layers)]

    def fit(self, layer_counts: list[np.ndarray]) -> None:
        for lyr in range(self.num_layers):
            self.top_experts[lyr] = np.argsort(-layer_counts[lyr]).tolist()

    def predict_next(self, next_layer: int, budget: int) -> list[int]:
        return self.top_experts[next_layer][:budget]


class Order1MarkovPredictor:
    """B4: Order-1 Markov co-activation predictor P(e_{l+1} | e_l) calibrated strictly on Domain-A traces."""

    def __init__(self, num_layers: int = NUM_AVAILABLE_MOE_LAYERS) -> None:
        self.num_layers = num_layers
        # transition[l] shape [384, 384]: co-activation frequency from layer l -> l+1
        self.transitions: list[np.ndarray] = [
            np.zeros((N_ROUTED_EXPERTS, N_ROUTED_EXPERTS), dtype=np.float32)
            for _ in range(max(1, num_layers - 1))
        ]

    def fit(self, sequence_layer_experts: list[list[list[int]]]) -> None:
        """Fit from list of sequences, each a list over layers of active expert IDs."""
        for seq_layers in sequence_layer_experts:
            for lyr in range(min(len(seq_layers) - 1, self.num_layers - 1)):
                cur = seq_layers[lyr]
                nxt = seq_layers[lyr + 1]
                for e_cur in cur:
                    for e_nxt in nxt:
                        self.transitions[lyr][e_cur, e_nxt] += 1.0
        for lyr in range(len(self.transitions)):
            row_sum = self.transitions[lyr].sum(axis=1, keepdims=True)
            self.transitions[lyr] = self.transitions[lyr] / np.maximum(row_sum, 1.0)

    def predict_next(self, cur_layer: int, cur_active_experts: list[int], budget: int) -> list[int]:
        if cur_layer >= len(self.transitions) or not cur_active_experts:
            return []
        scores = self.transitions[cur_layer][cur_active_experts].sum(axis=0)
        if scores.max() <= 0:
            return []
        top_ids = np.argsort(-scores)[:budget]
        return [int(x) for x in top_ids if scores[x] > 0]


@torch.inference_mode()
def native_pregate_predict(
    x_ffn_cur: torch.Tensor,
    next_gate_w: torch.Tensor,
    next_gate_b: torch.Tensor,
    budget: int,
) -> list[int]:
    """B5: Pre-gated MoE (Hwang et al. ISCA 2024) — project layer l residual through layer l+1 frozen gate."""
    scores = F.softplus(F.linear(x_ffn_cur.float(), next_gate_w)).sqrt() + next_gate_b
    # Aggregate across sequence positions to find top predicted experts for layer l+1
    topk_per_tok = scores.topk(6, dim=-1).indices.flatten()
    counts = torch.bincount(topk_per_tok, minlength=N_ROUTED_EXPERTS)
    top_ids = counts.topk(min(budget, N_ROUTED_EXPERTS)).indices
    return [int(x.item()) for x in top_ids if counts[x].item() > 0]
