"""Exact DeepSeek-V4.1-Flash partial-layer L0..L7 executor driven by `.widx v1` + ThreeTierExpertCache + EngramRuntime.

- Selective `embed.weight` row pread (never loads 1.32 GB into VRAM)
- Exact mHC 4-stream Sinkhorn mixing, L0-L1 window attention, L2-L7 compressed KV attention
- Exact native gate (`sqrt(softplus(x @ W_gate^T)) + bias`), optional adaptive top-k, permuted-expert & random controls
- Layer-1 Engram deterministic lookup & RMS-gated fusion (real, salt-shifted, or disabled)
- Selective `head.weight` unembedding projection for honest functional logit KL divergence vs exact oracle
"""
from __future__ import annotations

import math
import os
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer

from cache import ProcIoSnapshot, ThreeTierExpertCache, advise_random, drop_page_cache
from config import (
    DEEPSEEK_DIR,
    HC_EPS,
    HC_SINKHORN_ITERS,
    HIDDEN_SIZE,
    N_ROUTED_EXPERTS,
    NUM_AVAILABLE_MOE_LAYERS,
    NUM_EXPERTS_PER_TOK,
    ROUTED_SCALING_FACTOR,
)
from engram_runtime import EngramRuntime
from quant import apply_swiglu_expert, dequant_fp8_e8m0, quant_act_fp8, round_bf16, rstd
from widx_io import WidxReader


def _rope(x: torch.Tensor, phase: torch.Tensor) -> None:
    tail = x[..., -64:]
    pairs = torch.view_as_complex(tail.unflatten(-1, (32, 2)))
    tail.copy_(round_bf16(torch.view_as_real(pairs * phase).flatten(-2)))


def _rope_phase(layer: int, device: torch.device, length: int) -> torch.Tensor:
    idx = torch.arange(32, device=device, dtype=torch.float32)
    base = 10000.0 if layer < 2 else 160000.0
    freq = 1.0 / (base ** (idx / 32.0))
    if layer >= 2:
        def corrected_dim(rotations: float) -> float:
            return 32.0 * math.log(65536.0 / (rotations * 2.0 * math.pi)) / math.log(base)

        low = max(math.floor(corrected_dim(32.0)), 0)
        high = min(math.ceil(corrected_dim(1.0)), 63)
        smooth = 1.0 - ((idx - low) / max(high - low, 1e-3)).clamp(0.0, 1.0)
        freq = freq / 16.0 * (1.0 - smooth) + freq * smooth
    angles = torch.outer(torch.arange(length, device=device, dtype=torch.float32), freq)
    return torch.polar(torch.ones_like(angles), angles)


def _fp4_kv(x: torch.Tensor) -> torch.Tensor:
    z = x.unflatten(-1, (-1, 16))
    peak = z.abs().amax(-1, keepdim=True).clamp_min_(6.0 * 2.0 ** -9)
    scale = (peak / 6.0).to(torch.float8_e4m3fn).float()
    v = (z / scale).clamp_(-6.0, 6.0)
    mag = v.abs()
    step = torch.where(mag < 2.0, 0.5, torch.where(mag < 4.0, 1.0, 2.0))
    return round_bf16(((v / step).round() * step * scale).flatten(-2))


class DeepSeekPartialExecutor:
    """Executes DeepSeek-V4.1-Flash L0..L7 with resident gates/shared/mHC and tiered cached FP4 experts."""

    def __init__(
        self,
        widx: WidxReader,
        expert_cache: ThreeTierExpertCache,
        engram: EngramRuntime,
        deepseek_dir: Path = DEEPSEEK_DIR,
        device: str = "cuda:0",
        max_layer: int = 7,
    ) -> None:
        self.widx = widx
        self.cache = expert_cache
        self.engram = engram
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.max_layer = min(max_layer, NUM_AVAILABLE_MOE_LAYERS - 1)
        self.tokenizer = Tokenizer.from_file(str(deepseek_dir / "tokenizer.json"))

        # Selective pread FDs for embed.weight and head.weight (never load full 1.32 GB into VRAM!)
        self.embed_fd = os.open(widx.shards[2]["path"], os.O_RDONLY)
        self.head_fd = os.open(widx.shards[43]["path"], os.O_RDONLY)
        advise_random(self.embed_fd)
        advise_random(self.head_fd)

        # Resident small norm.weight [5120]
        norm_st = widx.statics["norm.weight"]
        raw_norm = os.pread(self.head_fd, norm_st["len"], norm_st["offset"])
        self.final_norm_w = torch.frombuffer(bytearray(raw_norm), dtype=torch.bfloat16).float().to(self.device)

        # Resident small per-layer statics (~346 MB total for L0-L7): gates, biases, norms, mHC, shared experts
        # Plus host-RAM cached packed FP8 attention weights (~1.0 GB RAM total, avoids re-reading SSD every seq)
        self.gates_w: list[torch.Tensor] = []
        self.gates_b: list[torch.Tensor] = []
        self.shared_experts: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self.layer_smalls: list[dict[str, torch.Tensor]] = []
        self.attn_packed_cpu: list[dict[str, tuple[torch.Tensor, torch.Tensor]]] = []
        self._load_resident_layer_statics()

    def _load_resident_layer_statics(self) -> None:
        for lyr in range(self.max_layer + 1):
            shard_path = self.widx.shards[lyr + 3]["path"]
            pref = f"layers.{lyr}."
            with safe_open(shard_path, framework="pt", device="cpu") as f:
                gw = f.get_tensor(pref + "ffn.gate.weight").float().to(self.device)
                gb = f.get_tensor(pref + "ffn.gate.bias").float().to(self.device)
                self.gates_w.append(gw)
                self.gates_b.append(gb)

                # Shared expert (FP8 E4M3 + E8M0 -> BF16 resident: ~35.4 MB/layer)
                sw1 = dequant_fp8_e8m0(
                    f.get_tensor(pref + "ffn.shared_experts.w1.weight").to(self.device),
                    f.get_tensor(pref + "ffn.shared_experts.w1.scale").to(self.device),
                    2304, 5120, row_block=32, out_dtype=torch.float16,
                )
                sw2 = dequant_fp8_e8m0(
                    f.get_tensor(pref + "ffn.shared_experts.w2.weight").to(self.device),
                    f.get_tensor(pref + "ffn.shared_experts.w2.scale").to(self.device),
                    5120, 2304, row_block=32, out_dtype=torch.float16,
                )
                sw3 = dequant_fp8_e8m0(
                    f.get_tensor(pref + "ffn.shared_experts.w3.weight").to(self.device),
                    f.get_tensor(pref + "ffn.shared_experts.w3.scale").to(self.device),
                    2304, 5120, row_block=32, out_dtype=torch.float16,
                )
                self.shared_experts.append((sw1, sw2, sw3))

                small: dict[str, torch.Tensor] = {}
                for k in (
                    "attn_norm.weight",
                    "ffn_norm.weight",
                    "attn.q_norm.weight",
                    "attn.kv_norm.weight",
                    "attn.attn_sink",
                    "hc_attn_fn",
                    "hc_attn_scale",
                    "hc_attn_base",
                    "hc_ffn_fn",
                    "hc_ffn_scale",
                    "hc_ffn_base",
                ):
                    small[k] = f.get_tensor(pref + k).float().to(self.device)
                if lyr == 2:
                    for k in ("attn.compressor.wkv.weight", "attn.compressor.wgate.weight", "attn.compressor.norm.weight"):
                        small[k] = f.get_tensor(pref + k).float().to(self.device)
                self.layer_smalls.append(small)

                # Cache packed FP8 attention weights in host RAM (~126 MB/layer = ~1.0 GB total)
                attn_pack: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
                for k in ("wq_a", "wq_b", "wkv", "wo_a", "wo_b"):
                    attn_pack[k] = (
                        f.get_tensor(pref + "attn." + k + ".weight").contiguous(),
                        f.get_tensor(pref + "attn." + k + ".scale").contiguous(),
                    )
                self.attn_packed_cpu.append(attn_pack)

    def close(self) -> None:
        for fd in (self.embed_fd, self.head_fd):
            try:
                os.close(fd)
            except OSError:
                pass

    def drop_os_page_cache(self) -> None:
        drop_page_cache([self.embed_fd, self.head_fd])

    def tokenize(self, text: str, max_tokens: int = 32) -> list[int]:
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        if not ids:
            ids = [3]
        return [0] + ids[: max_tokens - 1]

    def read_embed_rows(self, token_ids: list[int]) -> tuple[torch.Tensor, int]:
        """Selective BF16 row pread from `embed.weight` (reads ONLY unique token IDs!)."""
        st = self.widx.statics["embed.weight"]
        row_bytes = HIDDEN_SIZE * 2
        uniq, inv = np.unique(np.asarray(token_ids, dtype=np.int64), return_inverse=True)
        buf = bytearray(len(uniq) * row_bytes)
        for i, tid in enumerate(uniq.tolist()):
            chunk = os.pread(self.embed_fd, row_bytes, st["offset"] + tid * row_bytes)
            buf[i * row_bytes : (i + 1) * row_bytes] = chunk
        emb = torch.frombuffer(buf, dtype=torch.bfloat16).reshape(len(uniq), HIDDEN_SIZE).to(self.device)
        return emb[torch.from_numpy(inv).to(self.device)], len(uniq) * row_bytes

    def read_head_subset(self, row_ids: list[int]) -> tuple[torch.Tensor, int]:
        """Selective BF16 row pread from `head.weight` for exact projected logit evaluation."""
        st = self.widx.statics["head.weight"]
        row_bytes = HIDDEN_SIZE * 2
        buf = bytearray(len(row_ids) * row_bytes)
        for i, rid in enumerate(row_ids):
            chunk = os.pread(self.head_fd, row_bytes, st["offset"] + rid * row_bytes)
            buf[i * row_bytes : (i + 1) * row_bytes] = chunk
        mat = torch.frombuffer(buf, dtype=torch.bfloat16).reshape(len(row_ids), HIDDEN_SIZE).float().to(self.device)
        return mat, len(row_ids) * row_bytes

    def _load_layer_attn(self, layer: int) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for k, (w_cpu, s_cpu) in self.attn_packed_cpu[layer].items():
            w = w_cpu.to(self.device, non_blocking=(self.device.type == "cuda"))
            s = s_cpu.to(self.device, non_blocking=(self.device.type == "cuda"))
            out[k] = dequant_fp8_e8m0(w, s, w.shape[0], w.shape[1], row_block=32, out_dtype=torch.float16)
        return out

    def _norm(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        return round_bf16(x.float() * rstd(x.float()) * w)

    def _mix(self, h: torch.Tensor, small: dict[str, torch.Tensor], name: str):
        x = h.flatten(-2).float()
        m = F.linear(x, small[name + "_fn"]) * rstd(x)
        scale = small[name + "_scale"]
        base = small[name + "_base"]
        pre = (m[..., :4] * scale[0] + base[:4]).sigmoid() + HC_EPS
        post = 2.0 * (m[..., 4:8] * scale[1] + base[4:8]).sigmoid()
        c = (m[..., 8:] * scale[2] + base[8:]).unflatten(-1, (4, 4)).softmax(-1) + HC_EPS
        for i in range(HC_SINKHORN_ITERS):
            if i:
                c = c / (c.sum(-1, keepdim=True) + HC_EPS)
            c = c / (c.sum(-2, keepdim=True) + HC_EPS)
        return pre, post, c

    @staticmethod
    def _post(h: torch.Tensor, y: torch.Tensor, post: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        return (c.transpose(-1, -2) @ h.float() + post[..., None] * y.unsqueeze(-2)).bfloat16()

    def _attention(
        self,
        layer: int,
        x_3d: torch.Tensor,
        attn_w: dict[str, torch.Tensor],
        small: dict[str, torch.Tensor],
        shared_comp: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        b, t, _ = x_3d.shape
        phase = _rope_phase(layer, self.device, t)
        normed = self._norm(x_3d, small["attn_norm.weight"])
        if layer == 2:
            n = t // 2
            pos = torch.arange(t, device=self.device)
            blocked = torch.arange(n, device=self.device)[None, :] >= ((pos + 1) // 2)[:, None]
            if n == 0:
                shared_comp = (normed.new_empty((b, 0, 512)), blocked)
            else:
                xc = normed[:, : 2 * n].float()
                kv_c = F.linear(xc, small["attn.compressor.wkv.weight"]).view(b, n, 2, 512)
                sc_c = F.linear(xc, small["attn.compressor.wgate.weight"]).view(b, n, 2, 512)
                pooled = (kv_c * sc_c.softmax(dim=2)).sum(dim=2)
                latent = self._norm(round_bf16(pooled), small["attn.compressor.norm.weight"])
                _rope(latent, phase[: 2 * n : 2])
                shared_comp = (_fp4_kv(latent), blocked)

        xq = quant_act_fp8(normed).to(torch.float16)
        qr = self._norm(F.linear(xq, attn_w["wq_a"]).float(), small["attn.q_norm.weight"])
        q = round_bf16(F.linear(quant_act_fp8(qr).to(torch.float16), attn_w["wq_b"]).float()).view(b, t, 64, 512)
        kv = self._norm(F.linear(xq, attn_w["wkv"]).float(), small["attn.kv_norm.weight"])
        _rope(q, phase[:, None])
        _rope(kv, phase)
        kv = quant_act_fp8(kv)
        if layer >= 2 and shared_comp is not None:
            extra, blocked = shared_comp
            kv = torch.cat((kv, extra), dim=1)
            mask = torch.cat((torch.ones(t, t, dtype=torch.bool, device=self.device).triu(1), blocked), dim=1)
        else:
            mask = torch.ones(t, t, dtype=torch.bool, device=self.device).triu(1)

        score = torch.einsum("bthd,bsd->bths", q, kv) * (512.0 ** -0.5)
        score.masked_fill_(mask[:, None], -torch.inf)
        peak = score.amax(-1, keepdim=True)
        numer = (score - peak).exp()
        sink = small["attn.attn_sink"][:, None]
        denom = numer.sum(-1, keepdim=True) + (sink - peak).exp()
        out = round_bf16(torch.einsum("bths,bsd->bthd", round_bf16(numer), kv) / denom)
        _rope(out, phase.conj()[:, None])
        grouped = quant_act_fp8(out.reshape(b, t, 8, 4096)).to(torch.float16)
        wo_a = attn_w["wo_a"].view(8, 1024, 4096)
        low = torch.einsum("btgd,grd->btgr", grouped, wo_a).float()
        res = round_bf16(F.linear(quant_act_fp8(round_bf16(low.flatten(2))).to(torch.float16), attn_w["wo_b"]).float())
        return res, shared_comp

    def native_gate_scores(self, layer: int, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(scores [T, 384], top6_ids [T, 6], top6_weights [T, 6])` using exact DeepSeek gate."""
        scores = F.softplus(F.linear(x.float(), self.gates_w[layer])).sqrt()
        ids = (scores + self.gates_b[layer]).topk(NUM_EXPERTS_PER_TOK, dim=-1).indices
        weights = scores.gather(1, ids)
        weights = weights / (weights.sum(-1, keepdim=True) + 1e-20) * ROUTED_SCALING_FACTOR
        return scores, ids, weights

    @torch.inference_mode()
    def forward_sequence(
        self,
        token_ids: list[int],
        max_layer: int | None = None,
        top_k: int = 6,
        adaptive_k_threshold: float | None = None,
        engram_mode: str = "real",  # "real" | "salt_shift" | "off"
        expert_perm: np.ndarray | None = None,  # Control #2: permuted expert IDs [8, 384]
        random_router_rng: np.random.Generator | None = None,  # Control #4: uniform random experts
        prefetch_hook: Callable[[int, torch.Tensor, list[int]], list[int]] | None = None,
        skip_attention: bool = False,
        elevator_sort_engram: bool = True,
    ) -> dict[str, Any]:
        """Run L0..L_max on a single tokenized sequence with full telemetry and optional prefetch/controls."""
        t0 = time.monotonic()
        io_before = ProcIoSnapshot.read()
        end_layer = self.max_layer if max_layer is None else min(max_layer, self.max_layer)

        # Pre-L0 O(1) Engram addressing directly from input token IDs (Engram arXiv:2601.07372)
        engram_tel: dict[str, Any] | None = None
        engram_gate_stats: dict[str, float] | None = None
        engram_table = None
        engram_pick = None
        if engram_mode != "off" and end_layer >= 0:
            eg_rows = self.engram.hash_sequence(token_ids, layer_id=1, salt_shift=(engram_mode == "salt_shift"))
            engram_table, engram_pick, etel = self.engram.fetch_rows(
                eg_rows, layer_id=1, elevator_sort=elevator_sort_engram
            )
            engram_tel = etel.to_dict()

        embed, embed_bytes = self.read_embed_rows(token_ids)
        t_len = len(token_ids)
        h = embed[:, None, :].expand(-1, 4, -1).contiguous()
        pre = torch.zeros(t_len, 4, device=self.device, dtype=torch.float32)
        pre[:, 0] = 1.0

        shared_comp: tuple[torch.Tensor, torch.Tensor] | None = None
        layer_traces: list[dict[str, Any]] = []
        ffn_inputs: list[torch.Tensor] = []

        for lyr in range(end_layer + 1):
            small = self.layer_smalls[lyr]
            first, post, comb = self._mix(h, small, "hc_attn")
            if not skip_attention:
                attn_w = self._load_layer_attn(lyr)
                batch_in = round_bf16((pre[:, :, None] * h.float()).sum(1)).unsqueeze(0)
                attn_out, shared_comp = self._attention(lyr, batch_in, attn_w, small, shared_comp)
                del attn_w
                h = self._post(h, attn_out.squeeze(0), post, comb)

            carry, ffn_post, ffn_comb = self._mix(h, small, "hc_ffn")
            x_ffn = self._norm(round_bf16((first[:, :, None] * h.float()).sum(1)), small["ffn_norm.weight"])
            ffn_inputs.append(x_ffn.detach())

            # Optional lookahead prefetch hook for NEXT layer (lyr + 1) before running current experts
            prefetched_next: list[int] = []
            if prefetch_hook is not None and lyr < end_layer:
                prefetched_next = prefetch_hook(lyr, x_ffn, token_ids)

            scores, native_ids, native_w = self.native_gate_scores(lyr, x_ffn)

            # Determine active expert IDs and weights according to mode/controls
            if random_router_rng is not None:
                rand_ids = np.stack(
                    [random_router_rng.choice(N_ROUTED_EXPERTS, size=top_k, replace=False) for _ in range(t_len)]
                )
                sel_ids = torch.from_numpy(rand_ids).to(self.device, dtype=torch.long)
                sel_w = torch.full((t_len, top_k), ROUTED_SCALING_FACTOR / top_k, device=self.device)
                eff_k_list = [top_k] * t_len
            else:
                sel_ids_full = native_ids
                if expert_perm is not None:
                    perm_t = torch.from_numpy(expert_perm[lyr]).to(self.device, dtype=torch.long)
                    sel_ids_full = perm_t[sel_ids_full]

                # Adaptive top-k budgeting (AdapMoE-style): reduce k when top-2 routing mass dominates
                eff_k_list = []
                if adaptive_k_threshold is not None:
                    norm_w = native_w / native_w.sum(-1, keepdim=True).clamp_min(1e-12)
                    top2_mass = norm_w[:, :2].sum(-1)
                    top4_mass = norm_w[:, :4].sum(-1)
                    for pos in range(t_len):
                        if float(top2_mass[pos]) >= adaptive_k_threshold:
                            eff_k_list.append(2)
                        elif float(top4_mass[pos]) >= min(0.95, adaptive_k_threshold + 0.25):
                            eff_k_list.append(4)
                        else:
                            eff_k_list.append(top_k)
                else:
                    eff_k_list = [top_k] * t_len
                sel_ids = sel_ids_full[:, :top_k]
                sel_w = native_w[:, :top_k]

            # Execute selected experts via ThreeTierExpertCache
            y = torch.zeros_like(x_ffn)
            expert_to_slots: dict[int, list[tuple[int, float]]] = {}
            for pos in range(t_len):
                k_use = eff_k_list[pos]
                w_row = sel_w[pos, :k_use]
                if k_use < NUM_EXPERTS_PER_TOK:
                    w_row = w_row / w_row.sum().clamp_min(1e-12) * ROUTED_SCALING_FACTOR
                for s_i in range(k_use):
                    eid = int(sel_ids[pos, s_i].item())
                    expert_to_slots.setdefault(eid, []).append((pos, float(w_row[s_i].item())))

            for eid in sorted(expert_to_slots.keys()):
                slots = expert_to_slots[eid]
                rows_idx = torch.tensor([p for p, _ in slots], device=self.device, dtype=torch.long)
                w_col = torch.tensor([[w] for _, w in slots], device=self.device, dtype=torch.float32)
                w1, w2, w3 = self.cache.get_expert_matrices(lyr, eid)
                out_e = apply_swiglu_expert(x_ffn[rows_idx], w1, w2, w3, routing_weight=w_col)
                y.index_add_(0, rows_idx, out_e)

            # Resident shared expert
            sw1, sw2, sw3 = self.shared_experts[lyr]
            y = round_bf16(y + apply_swiglu_expert(x_ffn, sw1, sw2, sw3))
            h = self._post(h, y, ffn_post, ffn_comb)
            pre = carry

            layer_traces.append(
                {
                    "layer": lyr,
                    "unique_experts": sorted(expert_to_slots.keys()),
                    "native_top6": native_ids.cpu().tolist(),
                    "avg_k": round(sum(eff_k_list) / len(eff_k_list), 3),
                    "prefetched_next": prefetched_next,
                }
            )

            # Layer-1 Engram injection immediately after Block 0 (exact match to backbone.py)
            if lyr == 0 and engram_table is not None and engram_pick is not None:
                h, engram_gate_stats = self.engram.inject_layer1(h, engram_table, engram_pick)
                del engram_table

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        proc_delta = ProcIoSnapshot.read().delta(io_before)

        # Final normalized representation (mean over 4 mHC streams, last token + mean pooled)
        h_mean = h.float().mean(dim=1)  # [T, 5120]
        h_normed = self._norm(h_mean, self.final_norm_w)

        return {
            "token_ids": token_ids,
            "h_final": h_normed.cpu(),
            "h_last": h_normed[-1].cpu(),
            "ffn_inputs": [t.cpu() for t in ffn_inputs],
            "layer_traces": layer_traces,
            "embed_pread_bytes": embed_bytes,
            "engram_telemetry": engram_tel,
            "engram_gate_stats": engram_gate_stats,
            "elapsed_ms": round(elapsed_ms, 3),
            "proc_io_read_bytes": proc_delta.read_bytes,
            "peak_vram_mib": round(torch.cuda.max_memory_allocated(self.device) / (1024 * 1024), 2)
            if self.device.type == "cuda"
            else 0.0,
        }

    @torch.inference_mode()
    def compute_functional_fidelity(
        self,
        h_oracle: torch.Tensor,
        h_test: torch.Tensor,
        eval_head_rows: torch.Tensor,
    ) -> dict[str, float]:
        """Compute honest functional fidelity: relative L2 error, cosine similarity, and projected unembedding KL."""
        ho = h_oracle.to(self.device, dtype=torch.float32)
        ht = h_test.to(self.device, dtype=torch.float32)
        rel_l2 = float((ht - ho).norm() / ho.norm().clamp_min(1e-12))
        cos = float(F.cosine_similarity(ho, ht, dim=-1).mean().item())

        logits_o = F.linear(ho, eval_head_rows)
        logits_t = F.linear(ht, eval_head_rows)
        log_p_o = F.log_softmax(logits_o, dim=-1)
        log_p_t = F.log_softmax(logits_t, dim=-1)
        p_o = log_p_o.exp()
        kl = float((p_o * (log_p_o - log_p_t)).sum(dim=-1).mean().item())
        top1_agree = float((logits_o.argmax(dim=-1) == logits_t.argmax(dim=-1)).float().mean().item())
        return {
            "rel_l2_error": round(rel_l2, 6),
            "cosine_sim": round(cos, 6),
            "projected_logit_kl": round(max(0.0, kl), 6),
            "top1_head_agreement": round(top1_agree, 4),
        }
