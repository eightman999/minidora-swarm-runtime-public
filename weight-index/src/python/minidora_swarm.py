"""Frozen 8.17M Minidora GLA 3-peer swarm controller, unlabeled-trace lookahead probe,
and closed-loop prefetch governor (ZERO translation templates, ZERO gradient-forced puppetry).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from config import MINIDORA_GLA_CKPT, MINIDORA_GLA_SHA256, N_ROUTED_EXPERTS, NUM_AVAILABLE_MOE_LAYERS


def _layer_norm(w: dict[str, torch.Tensor], key: str, x: torch.Tensor) -> torch.Tensor:
    return F.layer_norm(x, (256,), w[key + ".weight"], w[key + ".bias"], 1e-5)


def _linear(w: dict[str, torch.Tensor], key: str, x: torch.Tensor) -> torch.Tensor:
    return F.linear(x, w[key + ".weight"], w.get(key + ".bias"))


def _gla_mixer(w: dict[str, torch.Tensor], p: str, x: torch.Tensor) -> torch.Tensor:
    batch, length, dim = x.shape
    q, k, v, g = _linear(w, p + "qkvg", x).chunk(4, dim=-1)
    shape = (batch, length, 8, 32)
    q, k, v = F.silu(q.view(shape)), F.silu(k.view(shape)), v.view(shape)
    alpha = (_linear(w, p + "decay_proj", x) + 2.0).sigmoid()
    state = x.new_zeros((batch, 8, 32, 32))
    values = []
    for i in range(length):
        state = alpha[:, i, :, None, None] * state + torch.einsum("bhd,bhe->bhde", k[:, i], v[:, i])
        values.append(torch.einsum("bhd,bhde->bhe", q[:, i], state))
    out = torch.stack(values, dim=1).reshape(batch, length, dim)
    return _linear(w, p + "proj", out * F.silu(g))


def encode_bytes_rgb(data: bytes, fixed_triples: int = 32) -> torch.Tensor:
    """Pack raw UTF-8 bytes into 3-byte RGB chunks [fixed_triples, 3] (general-purpose, language-agnostic)."""
    n_bytes = fixed_triples * 3
    trimmed = data[-n_bytes:]
    padded = trimmed.rjust(n_bytes, b" ")
    arr = np.frombuffer(padded, dtype=np.uint8).astype(np.int64).reshape(fixed_triples, 3)
    return torch.from_numpy(arr)


def make_peer_views(text: str, mode: str = "swarm") -> list[bytes]:
    """Build 3 language-agnostic UTF-8 byte views for the 3 Minidora GLA peers.

    - Peer 0 (Local Context): trailing 12 bytes (~3-4 tokens)
    - Peer 1 (Sequence Context): full sequence UTF-8 bytes (last 96 bytes)
    - Peer 2 (Structural / Boundary Monitor): punctuation/whitespace/delimiters + strided context
    - If mode == 'clone' (Anti-Potemkin Control #5a): 3 identical copies of Peer 1
    - If mode == 'solo': [Peer 1] only
    """
    raw = text.encode("utf-8", errors="replace")
    if mode == "solo":
        return [raw[-96:]]
    if mode == "clone":
        v = raw[-96:]
        return [v, v, v]
    local_view = raw[-12:]
    seq_view = raw[-96:]
    # Structural view: keep structural delimiters & every 2nd alphanumeric byte
    delims = set(b" \t\n\r.,;:!?()[]{}<>\"'`=+-*/\\|@#$_")
    struct_bytes = bytes(b for idx, b in enumerate(raw[-144:]) if (b in delims) or (idx % 2 == 0))
    if not struct_bytes:
        struct_bytes = raw[-48:]
    return [local_view, seq_view, struct_bytes[-96:]]


class FrozenMinidoraGLA:
    """Strictly frozen 8.17M Minidora GLA backbone (d=256) with SHA-256 verification."""

    def __init__(self, ckpt_path: Path = MINIDORA_GLA_CKPT, device: str = "cuda:0", verify_sha: bool = True) -> None:
        self.ckpt_path = Path(ckpt_path)
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        if verify_sha:
            h = hashlib.sha256(self.ckpt_path.read_bytes()).hexdigest()
            if h != MINIDORA_GLA_SHA256:
                raise ValueError(f"Minidora GLA SHA-256 mismatch: {h} != {MINIDORA_GLA_SHA256}")
        raw = load_file(str(self.ckpt_path), device=str(self.device))
        self.w: dict[str, torch.Tensor] = {}
        for k, v in raw.items():
            t = v.float().detach()
            t.requires_grad_(False)
            self.w[k] = t
        if "comm_router.layer_logits" not in self.w:
            raise ValueError("Expected GLA Minidora checkpoint with comm_router.layer_logits")

    @torch.inference_mode()
    def forward_states(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(routed_last [B, 256], byte_probs [B, 256])` with zero grad."""
        w = self.w
        x = w["e0"][ids[:, :, 0]] + w["e1"][ids[:, :, 1]] + w["e2"][ids[:, :, 2]]
        for i in range(4):
            p = f"blks.{i}."
            u = F.linear(F.rms_norm(x, (256,), w[p + "n1"], 1e-6), w[p + "wi"])
            h = torch.zeros_like(x[:, 0])
            hs = []
            a = w[p + "la"].sigmoid()
            U = w[p + "U"]
            W = w[p + "W"]
            for ut in u.unbind(1):
                q = (h.view(-1, 8, 1, 32) * U).sum(-1) * 0.8
                rec = (q.unsqueeze(-1) * W).sum(2).reshape(-1, 256)
                h = a * h + (1.0 - a) * (ut + rec).tanh()
                hs.append(h)
            x = x + F.linear(torch.stack(hs, 1), w[p + "wo"])
            g, v = F.linear(F.rms_norm(x, (256,), w[p + "n2"], 1e-6), w[p + "wgu"]).chunk(2, -1)
            x = x + F.linear(F.silu(g) * v, w[p + "wd"])

        x = F.rms_norm(x, (256,), w["nf"], 1e-6)
        layer_w = w["comm_router.layer_logits"].softmax(0)
        routed = torch.zeros_like(x)
        for i in range(4):
            p = f"af_blocks.{i}."
            h = _layer_norm(w, p + "norm_conv", x)
            conv = F.conv1d(
                F.pad(h.transpose(1, 2), (6, 0)),
                w[p + "conv.conv.weight"],
                w[p + "conv.conv.bias"],
                groups=256,
            ).transpose(1, 2)
            x = x + conv * _linear(w, p + "conv_gate", h).sigmoid()
            x = x + _gla_mixer(w, p + "mixer.", _layer_norm(w, p + "norm_mix", x))
            m = _layer_norm(w, p + "norm_mlp", x)
            f_mlp = F.silu(_linear(w, p + "w_gate", m)) * _linear(w, p + "w_up", m)
            x = x + _linear(w, p + "w_down", f_mlp)
            routed = routed + layer_w[i] * x

        last = routed[:, -1, :]
        normed = _layer_norm(w, "comm_router.norm", last)
        probs = F.linear(normed, w["wr"], w["br"]).softmax(dim=-1)
        return last, probs

    @torch.inference_mode()
    def encode_swarm(
        self,
        text: str,
        mode: str = "swarm",
        adversarial_rng: np.random.Generator | None = None,
    ) -> dict[str, Any]:
        """Run 3 peers (or 1 solo peer) and compute centrality consensus field + dispersion."""
        views = make_peer_views(text, mode=("swarm" if mode == "adversarial" else mode))
        batch_ids = torch.stack([encode_bytes_rgb(v, fixed_triples=32) for v in views], dim=0).to(self.device)
        states, probs = self.forward_states(batch_ids)  # [P, 256], [P, 256]

        if mode == "adversarial" and states.shape[0] == 3:
            # Anti-Potemkin Control #5b: corrupt peer 2 with random permutation
            rng = adversarial_rng if adversarial_rng is not None else np.random.default_rng(999)
            perm = torch.from_numpy(rng.permutation(256)).to(self.device, dtype=torch.long)
            states = states.clone()
            probs = probs.clone()
            states[2] = states[2, perm]
            probs[2] = probs[2, perm]

        unit_s = F.normalize(states, dim=-1)
        if states.shape[0] == 1:
            central = torch.ones(1, device=self.device)
            field = unit_s[0]
            mixed = unit_s
            p_bar = probs[0]
            ent = -(probs * probs.clamp_min(1e-20).log()).sum(-1)
            dispersion = float(ent.mean().item())
            feat = unit_s[0]  # [256]
        else:
            cos = unit_s @ unit_s.T  # [3, 3]
            # Centrality downweights an outlier / adversarial peer automatically!
            central = cos.mean(dim=-1).softmax(dim=-1)  # [3]
            field = F.normalize((central[:, None] * unit_s).sum(dim=0), dim=-1)  # [256]
            mixed = F.normalize(0.65 * unit_s + 0.35 * field[None, :], dim=-1)  # [3, 256]
            p_bar = (central[:, None] * probs).sum(dim=0, keepdim=True)
            ent = -(probs * probs.clamp_min(1e-20).log()).sum(-1)
            kl = (probs * (probs.clamp_min(1e-20).log() - p_bar.clamp_min(1e-20).log())).sum(-1)
            geom = 0.5 * (1.0 - (mixed * field[None, :]).sum(-1))
            dispersion = float((ent + kl + geom).mean().item())
            feat = torch.cat([mixed[0], mixed[1], mixed[2]], dim=-1)  # [768]

        return {
            "feat": feat,
            "consensus_field": field,
            "centrality": central.cpu().tolist(),
            "dispersion": dispersion,
        }


@dataclass
class GovernorState:
    tau_pref: float = 0.08
    tau_min: float = 0.04
    tau_max: float = 0.65
    min_precision: float = 0.35
    window_size: int = 64
    throttled_steps: int = 0
    history_hits: list[int] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.history_hits is None:
            self.history_hits = []

    def record(self, prefetched_ids: list[int], actual_ids: set[int]) -> float:
        if not prefetched_ids:
            # Gentle decay when completely throttled so the governor can recover after returning in-domain
            self.tau_pref = max(self.tau_min, self.tau_pref * 0.96)
            return sum(self.history_hits) / max(1, len(self.history_hits))
        for eid in prefetched_ids:
            self.history_hits.append(1 if eid in actual_ids else 0)
        if len(self.history_hits) > self.window_size:
            self.history_hits = self.history_hits[-self.window_size :]
        prec = sum(self.history_hits) / max(1, len(self.history_hits))
        if len(self.history_hits) >= 12:
            if prec < self.min_precision:
                self.tau_pref = min(self.tau_max, self.tau_pref * 1.35 + 0.02)
                self.throttled_steps += 1
            elif prec > self.min_precision + 0.20:
                self.tau_pref = max(self.tau_min, self.tau_pref * 0.92)
        return prec


class SwarmLookaheadProbe:
    """Lightweight ridge/logistic linear probe trained STRICTLY on unlabeled Domain-A calibration traces.

    Maps frozen Minidora GLA peer features (768-d for 3-peer swarm, 256-d for solo) -> 384 expert probabilities
    for each layer `0..7`. Zero eval/OOD leakage!
    """

    def __init__(self, feat_dim: int, num_layers: int = NUM_AVAILABLE_MOE_LAYERS, device: str = "cuda:0") -> None:
        self.feat_dim = feat_dim
        self.num_layers = num_layers
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.weights: list[torch.Tensor] = [
            torch.zeros((feat_dim, N_ROUTED_EXPERTS), device=self.device) for _ in range(num_layers)
        ]
        self.biases: list[torch.Tensor] = [
            torch.zeros(N_ROUTED_EXPERTS, device=self.device) for _ in range(num_layers)
        ]

    @torch.inference_mode()
    def fit_from_calibration_traces(
        self,
        features: torch.Tensor,  # [N_calib, feat_dim]
        layer_expert_freqs: list[torch.Tensor],  # list of [N_calib, 384] target activation frequencies in [0, 1]
        ridge_lambda: float = 2.0,
    ) -> None:
        """Closed-form ridge calibration on unlabeled Domain-A native gate traces (fast, deterministic, reproducible)."""
        X = features.to(self.device, dtype=torch.float32)
        x_mean = X.mean(dim=0, keepdim=True)
        Xc = X - x_mean
        n, d = Xc.shape
        # Dual / primal ridge solve
        gram = Xc.T @ Xc + ridge_lambda * torch.eye(d, device=self.device)
        gram_inv = torch.linalg.pinv(gram)
        for lyr in range(self.num_layers):
            Y = layer_expert_freqs[lyr].to(self.device, dtype=torch.float32)
            y_mean = Y.mean(dim=0)
            Yc = Y - y_mean[None, :]
            W = gram_inv @ (Xc.T @ Yc)  # [d, 384]
            b = y_mean - (x_mean.squeeze(0) @ W)
            self.weights[lyr] = W
            self.biases[lyr] = b

    @torch.inference_mode()
    def predict_probs(self, layer: int, feat: torch.Tensor) -> torch.Tensor:
        scores = feat.to(self.device, dtype=torch.float32) @ self.weights[layer] + self.biases[layer]
        return scores.clamp(0.0, 1.0)
