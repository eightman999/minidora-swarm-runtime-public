"""Deterministic DeepSeek L1/L14 Engram runtime:
- Exact O(1) N-gram hashing from `.widx v1` metadata (zero safetensors header parsing at query time)
- L1 RAM SLRU fused 264-byte row cache + L2 Optane/NVMe persistent fused 264-byte slab
- Elevator-scheduled (offset-sorted) HDD batch pread vs unsorted control
- Exact RMS-normalized context-aware Engram gating & injection (matches engram_features.py to <3e-5)
"""
from __future__ import annotations

import math
import os
import struct
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from cache import ProcIoSnapshot, advise_random, drop_page_cache
from config import (
    ENGRAM_COLS,
    ENGRAM_FUSED_ROW_BYTES,
    ENGRAM_MAX_NGRAM,
    ENGRAM_N_HEADS,
    ENGRAM_SCALE_WIDTH,
    ENGRAM_WEIGHT_WIDTH,
    default_engram_l2_path,
)
from quant import dequant_fp8_e8m0, quant_act_fp8, round_bf16
from widx_io import WidxReader

_SLAB_RECORD_BYTES = 8 + ENGRAM_FUSED_ROW_BYTES  # 272 B


class PersistentEngramSlab:
    """Persistent L2 Optane/NVMe fused 264-byte hot-row slab (ring-buffered with key verification)."""

    def __init__(self, path: Path, max_slots: int = 4_000_000) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fd = os.open(str(self.path), os.O_RDWR | os.O_CREAT, 0o600)
        advise_random(self.fd)
        self.max_slots = max(4, max_slots)
        self.slots: dict[int, int] = {}  # key -> slot_index
        self.slot_keys: dict[int, int] = {}  # slot_index -> key (for clean wraparound eviction)
        st = os.fstat(self.fd)
        existing = min(st.st_size // _SLAB_RECORD_BYTES, self.max_slots)
        # Load existing key -> slot index sequentially (fast)
        if existing > 0:
            raw = os.pread(self.fd, existing * _SLAB_RECORD_BYTES, 0)
            for i in range(existing):
                off = i * _SLAB_RECORD_BYTES
                (key,) = struct.unpack_from("<Q", raw, off)
                old_slot = self.slots.get(key)
                if old_slot is not None:
                    self.slot_keys.pop(old_slot, None)
                self.slots[key] = i
                self.slot_keys[i] = key
        self.next_slot = existing

    def close(self) -> None:
        try:
            os.close(self.fd)
        except OSError:
            pass

    def get(self, key: int) -> bytes | None:
        slot = self.slots.get(key)
        if slot is None:
            return None
        off = slot * _SLAB_RECORD_BYTES
        rec = os.pread(self.fd, _SLAB_RECORD_BYTES, off)
        if len(rec) != _SLAB_RECORD_BYTES:
            return None
        (stored_key,) = struct.unpack_from("<Q", rec, 0)
        if stored_key != key:
            # Slot was overwritten or corrupted — evict stale entry instead of returning wrong row
            self.slots.pop(key, None)
            return None
        return rec[8:]

    def put(self, key: int, row: bytes) -> None:
        if key in self.slots:
            return
        slot = self.next_slot % self.max_slots
        old_key = self.slot_keys.pop(slot, None)
        if old_key is not None:
            self.slots.pop(old_key, None)
        off = slot * _SLAB_RECORD_BYTES
        rec = struct.pack("<Q", key) + row
        os.pwrite(self.fd, rec, off)
        self.slots[key] = slot
        self.slot_keys[slot] = key
        self.next_slot += 1

    def drop_page_cache(self) -> None:
        # Flush dirty pages to physical Optane/NVMe BEFORE POSIX_FADV_DONTNEED so cold tests hit real media!
        os.fsync(self.fd)
        drop_page_cache([self.fd])


@dataclass
class EngramTelemetry:
    total_lookups: int = 0
    unique_rows: int = 0
    l1_ram_hits: int = 0
    l2_slab_hits: int = 0
    l3_hdd_misses: int = 0
    logical_pread_bytes: int = 0
    proc_io_read_bytes: int = 0
    elapsed_ms: float = 0.0
    elevator_sorted: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_lookups": self.total_lookups,
            "unique_rows": self.unique_rows,
            "l1_ram_hits": self.l1_ram_hits,
            "l2_slab_hits": self.l2_slab_hits,
            "l3_hdd_misses": self.l3_hdd_misses,
            "logical_pread_bytes": self.logical_pread_bytes,
            "proc_io_read_bytes": self.proc_io_read_bytes,
            "elapsed_ms": round(self.elapsed_ms, 3),
            "elevator_sorted": self.elevator_sorted,
        }


def compute_engram_gates(h: torch.Tensor, key: torch.Tensor, qk: torch.Tensor) -> torch.Tensor:
    """Exact RMS-normalized context-aware Engram gate (matches engram_features.py to <3e-5)."""
    a = h.float()
    b = key.float()
    dot = (
        (a * qk * b).sum(dim=-1)
        * (a.square().mean(dim=-1) + 1e-20).rsqrt()
        * (b.square().mean(dim=-1) + 1e-20).rsqrt()
        * (5120.0 ** -0.5)
    )
    return torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))


class EngramRuntime:
    """O(1) Engram N-gram lookup + tiered RAM/Optane/HDD cache + L1 residual injection."""

    def __init__(
        self,
        widx: WidxReader,
        device: str = "cuda:0",
        l1_ram_cap: int = 500_000,
        l2_slab_path: Path | None = None,
        enable_l2_slab: bool = True,
        load_l1_proj: bool = True,
    ) -> None:
        self.widx = widx
        self.meta = widx.engram_meta
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.l1_cap = max(64, l1_ram_cap)
        self.l1_ram: OrderedDict[int, bytes] = OrderedDict()

        self.fds: dict[int, int] = {}
        for layer_id, lmeta in self.meta["layers"].items():
            sid = lmeta["shard_id"]
            fd = os.open(widx.shards[sid]["path"], os.O_RDONLY)
            advise_random(fd)
            self.fds[layer_id] = fd

        if enable_l2_slab:
            slab_p = l2_slab_path if l2_slab_path is not None else default_engram_l2_path()
            self.l2_slab: PersistentEngramSlab | None = PersistentEngramSlab(slab_p)
        else:
            self.l2_slab = None

        self.wkv_l1: torch.Tensor | None = None
        self.qk_l1: torch.Tensor | None = None
        if load_l1_proj:
            self._load_l1_projection()

    def _load_l1_projection(self) -> None:
        fd = self.fds[1]

        def read_static(name: str, shape: tuple[int, ...], dtype_np: Any) -> np.ndarray:
            st = self.widx.statics[name]
            raw = os.pread(fd, st["len"], st["offset"])
            if len(raw) != st["len"]:
                raise IOError(f"incomplete read for {name}")
            return np.frombuffer(raw, dtype=dtype_np).copy().reshape(shape)

        w_raw = read_static("layers.1.engram.wkv.weight", (25600, 6144), np.uint8)
        s_raw = read_static("layers.1.engram.wkv.scale", (800, 192), np.uint8)
        self.wkv_l1 = dequant_fp8_e8m0(
            torch.from_numpy(w_raw).to(self.device),
            torch.from_numpy(s_raw).to(self.device),
            25600,
            6144,
            row_block=32,
            out_dtype=torch.bfloat16,
        )
        q_raw = read_static("layers.1.engram.q_weight", (4, 5120), np.uint16)
        k_raw = read_static("layers.1.engram.k_weight", (4, 5120), np.uint16)
        q_t = torch.from_numpy(q_raw).view(torch.bfloat16).float().to(self.device)
        k_t = torch.from_numpy(k_raw).view(torch.bfloat16).float().to(self.device)
        self.qk_l1 = q_t * k_t

    def close(self) -> None:
        for fd in self.fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
        self.fds.clear()
        if self.l2_slab is not None:
            self.l2_slab.close()
        self.l1_ram.clear()

    def drop_os_page_cache(self) -> None:
        drop_page_cache(list(self.fds.values()))
        if self.l2_slab is not None:
            self.l2_slab.drop_page_cache()

    def clear_l1_ram(self) -> None:
        self.l1_ram.clear()

    def hash_sequence(
        self,
        token_ids: list[int],
        layer_id: int = 1,
        salt_shift: bool = False,
    ) -> np.ndarray:
        """Return int64 [seq_len, 24] exact Engram row IDs (bit-identical to reference/engram.py & Rust)."""
        lmeta = self.meta["layers"][layer_id]
        token_map = self.meta["token_map"]
        pad = int(self.meta["pad_compressed_id"])
        primes = lmeta["primes"].astype(np.int64)
        offsets = lmeta["offsets"].astype(np.int64)
        mults = lmeta["mults"].astype(np.int64)

        seq_len = len(token_ids)
        comp = np.array([int(token_map[tid]) for tid in token_ids], dtype=np.int64)
        out = np.empty((seq_len, ENGRAM_COLS), dtype=np.int64)
        for pos in range(seq_len):
            toks = [comp[pos - s] if pos >= s else pad for s in range(ENGRAM_MAX_NGRAM)]
            prods = [int(np.int64(toks[s]) * np.int64(mults[s])) for s in range(ENGRAM_MAX_NGRAM)]
            rolling = prods[0]
            for ng in range(1, ENGRAM_MAX_NGRAM):
                rolling ^= prods[ng]
                base = (ng - 1) * ENGRAM_N_HEADS
                for h in range(ENGRAM_N_HEADS):
                    c = base + h
                    p = int(primes[c])
                    rem = rolling % p
                    if salt_shift:
                        rem = (rem + p // 2) % p
                    out[pos, c] = rem + int(offsets[c])
        return out

    @staticmethod
    def _make_key(layer_id: int, row_id: int) -> int:
        return (layer_id << 48) | (row_id & ((1 << 48) - 1))

    def fetch_rows(
        self,
        row_ids_2d: np.ndarray,
        layer_id: int = 1,
        elevator_sort: bool = True,
        use_l1_ram: bool = True,
        use_l2_slab: bool = True,
    ) -> tuple[torch.Tensor, np.ndarray, EngramTelemetry]:
        """Fetch and decode unique Engram rows -> `(table_bf16 [U, 256], inverse_pick [N, 24], telemetry)`."""
        t0 = time.monotonic()
        io_before = ProcIoSnapshot.read()
        lmeta = self.meta["layers"][layer_id]
        fd = self.fds[layer_id]
        w_base = int(lmeta["weight_base_off"])
        s_base = int(lmeta["scale_base_off"])

        flat = row_ids_2d.reshape(-1)
        unique, pick = np.unique(flat, return_inverse=True)
        if not elevator_sort:
            # Preserve first-appearance unsorted order (to honestly measure elevator-sort speedup!)
            seen_idx: dict[int, int] = {}
            unsorted_unique: list[int] = []
            unsorted_pick = np.empty(len(flat), dtype=np.int64)
            for i, rid in enumerate(flat.tolist()):
                idx = seen_idx.get(rid)
                if idx is None:
                    idx = len(unsorted_unique)
                    seen_idx[rid] = idx
                    unsorted_unique.append(rid)
                unsorted_pick[i] = idx
            unique = np.array(unsorted_unique, dtype=np.int64)
            pick = unsorted_pick

        tel = EngramTelemetry(
            total_lookups=int(flat.size),
            unique_rows=int(len(unique)),
            elevator_sorted=elevator_sort,
        )

        rows_bytes: list[bytes | None] = [None] * len(unique)
        cold_indices: list[tuple[int, int]] = []  # (idx_in_unique, row_id)

        for idx, rid_np in enumerate(unique):
            rid = int(rid_np)
            k = self._make_key(layer_id, rid)
            if use_l1_ram and k in self.l1_ram:
                self.l1_ram.move_to_end(k)
                rows_bytes[idx] = self.l1_ram[k]
                tel.l1_ram_hits += 1
                continue
            if use_l2_slab and self.l2_slab is not None:
                hit = self.l2_slab.get(k)
                if hit is not None:
                    tel.l2_slab_hits += 1
                    tel.logical_pread_bytes += ENGRAM_FUSED_ROW_BYTES
                    if use_l1_ram:
                        if len(self.l1_ram) >= self.l1_cap:
                            self.l1_ram.popitem(last=False)
                        self.l1_ram[k] = hit
                    rows_bytes[idx] = hit
                    continue
            cold_indices.append((idx, rid))

        if cold_indices:
            tel.l3_hdd_misses = len(cold_indices)
            if elevator_sort:
                # Two monotonic sweeps: all weights ascending, then all scales ascending
                cold_indices.sort(key=lambda x: x[1])
                w_bufs = [os.pread(fd, ENGRAM_WEIGHT_WIDTH, w_base + rid * ENGRAM_WEIGHT_WIDTH) for _, rid in cold_indices]
                s_bufs = [os.pread(fd, ENGRAM_SCALE_WIDTH, s_base + rid * ENGRAM_SCALE_WIDTH) for _, rid in cold_indices]
                for (idx, rid), wb, sb in zip(cold_indices, w_bufs, s_bufs):
                    fused = wb + sb
                    rows_bytes[idx] = fused
                    tel.logical_pread_bytes += ENGRAM_FUSED_ROW_BYTES
                    k = self._make_key(layer_id, rid)
                    if use_l1_ram:
                        if len(self.l1_ram) >= self.l1_cap:
                            self.l1_ram.popitem(last=False)
                        self.l1_ram[k] = fused
                    if use_l2_slab and self.l2_slab is not None:
                        self.l2_slab.put(k, fused)
            else:
                # Naive interleaved unsorted seeks (control baseline!)
                for idx, rid in cold_indices:
                    wb = os.pread(fd, ENGRAM_WEIGHT_WIDTH, w_base + rid * ENGRAM_WEIGHT_WIDTH)
                    sb = os.pread(fd, ENGRAM_SCALE_WIDTH, s_base + rid * ENGRAM_SCALE_WIDTH)
                    fused = wb + sb
                    rows_bytes[idx] = fused
                    tel.logical_pread_bytes += ENGRAM_FUSED_ROW_BYTES

        raw = np.frombuffer(b"".join(rows_bytes), dtype=np.uint8).reshape(len(unique), ENGRAM_FUSED_ROW_BYTES).copy()
        w_t = torch.from_numpy(raw[:, :ENGRAM_WEIGHT_WIDTH]).to(self.device)
        s_t = torch.from_numpy(raw[:, ENGRAM_WEIGHT_WIDTH:]).to(self.device)
        table = dequant_fp8_e8m0(w_t, s_t, len(unique), ENGRAM_WEIGHT_WIDTH, row_block=1, out_dtype=torch.bfloat16)

        tel.elapsed_ms = (time.monotonic() - t0) * 1000.0
        tel.proc_io_read_bytes = ProcIoSnapshot.read().delta(io_before).read_bytes
        return table, pick.reshape(row_ids_2d.shape), tel

    @torch.inference_mode()
    def inject_layer1(
        self,
        h: torch.Tensor,
        table: torch.Tensor,
        pick: np.ndarray,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Inject Layer-1 Engram values into 4-stream residual `h [N, 4, 5120]` via exact RMS gating."""
        assert self.wkv_l1 is not None and self.qk_l1 is not None
        pick_t = torch.as_tensor(pick, device=self.device, dtype=torch.long)
        x = quant_act_fp8(table[pick_t].flatten(1)).to(self.wkv_l1.dtype)
        kv = F.linear(x, self.wkv_l1).bfloat16()
        key = kv[:, :20480].reshape(-1, 4, 5120)
        val = kv[:, 20480:].float()
        g = compute_engram_gates(h, key, self.qk_l1)
        delta = g[:, :, None] * val[:, None, :]
        h_out = (h.float() + delta).bfloat16()
        rel_delta = float(delta.norm() / h.float().norm().clamp_min(1e-12))
        stats = {
            "gate_mean": float(g.mean().item()),
            "gate_std": float(g.std().item()),
            "gate_p50": float(g.median().item()),
            "delta_over_input_norm": rel_delta,
        }
        return h_out, stats
