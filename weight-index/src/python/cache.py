"""Three-tier hardware-aware MoE expert cache (L0 FP16 hot-slab, L1 GPU Packed-FP4 SLRU, L2 Pinned-RAM SLRU)
with two-stream CUDA async prefetch, /proc/self/io physical read telemetry, and POSIX_FADV_DONTNEED.
"""
from __future__ import annotations

import os
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

from config import (
    EXPERT_TOTAL_PACKED_BYTES,
    EXPERT_W1_S_BYTES,
    EXPERT_W1_W_BYTES,
    EXPERT_W2_S_BYTES,
    EXPERT_W2_W_BYTES,
    EXPERT_W3_S_BYTES,
    EXPERT_W3_W_BYTES,
    HIDDEN_SIZE,
    MOE_INTERMEDIATE_SIZE,
)
from quant import dequant_fp4_e8m0
from widx_io import ExpertOffsetEntry, WidxReader


@dataclass
class ProcIoSnapshot:
    rchar: int = 0
    wchar: int = 0
    syscr: int = 0
    read_bytes: int = 0
    write_bytes: int = 0
    available: bool = False

    @classmethod
    def read(cls) -> "ProcIoSnapshot":
        p = Path("/proc/self/io")
        if not p.exists():
            return cls()
        vals: dict[str, int] = {}
        try:
            for line in p.read_text().splitlines():
                if ":" in line:
                    k, v = line.split(":", 1)
                    vals[k.strip()] = int(v.strip())
        except OSError:
            return cls()
        return cls(
            rchar=vals.get("rchar", 0),
            wchar=vals.get("wchar", 0),
            syscr=vals.get("syscr", 0),
            read_bytes=vals.get("read_bytes", 0),
            write_bytes=vals.get("write_bytes", 0),
            available=True,
        )

    def delta(self, earlier: "ProcIoSnapshot") -> "ProcIoSnapshot":
        return ProcIoSnapshot(
            rchar=max(0, self.rchar - earlier.rchar),
            wchar=max(0, self.wchar - earlier.wchar),
            syscr=max(0, self.syscr - earlier.syscr),
            read_bytes=max(0, self.read_bytes - earlier.read_bytes),
            write_bytes=max(0, self.write_bytes - earlier.write_bytes),
            available=self.available and earlier.available,
        )


def advise_random(fd: int) -> None:
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_RANDOM"):
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_RANDOM)
        except OSError:
            pass


def drop_page_cache(fds: list[int]) -> None:
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        for fd in fds:
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass


class FrequencySketch:
    """4-bit Count-Min Sketch for W-TinyLFU scan/prefetch admission."""

    _SALTS = (
        0x9E3779B97F4A7C15,
        0xBF58476D1CE4E5B9,
        0x94D049BB133111EB,
        0xD6E8FEB86659FD93,
    )

    def __init__(self, cap_hint: int = 512) -> None:
        w = 1
        while w < max(256, cap_hint * 2):
            w <<= 1
        self.width = min(w, 8192)
        self.mask = self.width - 1
        self.tables = [bytearray(self.width) for _ in range(4)]
        self.total = 0
        self.reset_at = self.width * 10

    def _idx(self, key: int, salt: int) -> int:
        x = ((key * salt + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF)
        x ^= x >> 33
        x = (x * 0xFF51AFD7ED558CCD) & 0xFFFFFFFFFFFFFFFF
        x ^= x >> 33
        return x & self.mask

    def increment(self, key: int) -> None:
        for i, salt in enumerate(self._SALTS):
            idx = self._idx(key, salt)
            if self.tables[i][idx] < 15:
                self.tables[i][idx] += 1
        self.total += 1
        if self.total >= self.reset_at:
            for t in self.tables:
                for j in range(self.width):
                    t[j] >>= 1
            self.total >>= 1

    def estimate(self, key: int) -> int:
        return min(self.tables[i][self._idx(key, salt)] for i, salt in enumerate(self._SALTS))


@dataclass
class CacheTelemetry:
    l0_hits: int = 0
    l1_hits_protected: int = 0
    l1_hits_probationary: int = 0
    l2_ram_hits: int = 0
    l3_ssd_misses: int = 0
    l0_promotions: int = 0
    l1_promotions: int = 0
    l1_demotions: int = 0
    l1_evictions: int = 0
    prefetch_issued: int = 0
    prefetch_hits: int = 0
    prefetch_pollutions: int = 0
    logical_pread_bytes: int = 0
    ssd_read_ms: float = 0.0
    h2d_ms: float = 0.0
    dequant_ms: float = 0.0

    @property
    def total_requests(self) -> int:
        return (
            self.l0_hits
            + self.l1_hits_protected
            + self.l1_hits_probationary
            + self.l2_ram_hits
            + self.l3_ssd_misses
        )

    @property
    def vram_hit_rate(self) -> float:
        tot = self.total_requests
        if tot == 0:
            return 0.0
        return (self.l0_hits + self.l1_hits_protected + self.l1_hits_probationary) / tot

    @property
    def ram_or_vram_hit_rate(self) -> float:
        tot = self.total_requests
        if tot == 0:
            return 0.0
        return (tot - self.l3_ssd_misses) / tot

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_requests": self.total_requests,
            "l0_hits": self.l0_hits,
            "l1_hits_protected": self.l1_hits_protected,
            "l1_hits_probationary": self.l1_hits_probationary,
            "l2_ram_hits": self.l2_ram_hits,
            "l3_ssd_misses": self.l3_ssd_misses,
            "vram_hit_rate": round(self.vram_hit_rate, 5),
            "ram_or_vram_hit_rate": round(self.ram_or_vram_hit_rate, 5),
            "l0_promotions": self.l0_promotions,
            "l1_promotions": self.l1_promotions,
            "l1_demotions": self.l1_demotions,
            "l1_evictions": self.l1_evictions,
            "prefetch_issued": self.prefetch_issued,
            "prefetch_hits": self.prefetch_hits,
            "prefetch_pollutions": self.prefetch_pollutions,
            "logical_pread_bytes": self.logical_pread_bytes,
            "ssd_read_ms": round(self.ssd_read_ms, 3),
            "h2d_ms": round(self.h2d_ms, 3),
            "dequant_ms": round(self.dequant_ms, 3),
        }


# Layout inside one contiguous 18,800,640-byte packed FP4+UE8M0 expert buffer:
# [w1_w | w1_s | w2_w | w2_s | w3_w | w3_s]
_SLICE_OFFSETS = (
    (0, EXPERT_W1_W_BYTES),
    (EXPERT_W1_W_BYTES, EXPERT_W1_W_BYTES + EXPERT_W1_S_BYTES),
)
_O0 = 0
_O1 = _O0 + EXPERT_W1_W_BYTES
_O2 = _O1 + EXPERT_W1_S_BYTES
_O3 = _O2 + EXPERT_W2_W_BYTES
_O4 = _O3 + EXPERT_W2_S_BYTES
_O5 = _O4 + EXPERT_W3_W_BYTES
_O6 = _O5 + EXPERT_W3_S_BYTES
assert _O6 == EXPERT_TOTAL_PACKED_BYTES


def unpack_packed_expert_to_fp16(
    packed_gpu_u8: torch.Tensor,
    out_dtype: torch.dtype = torch.float16,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dequantize one packed 18.80 MB GPU buffer into `(w1, w2, w3)` in FP16/BF16/FP32."""
    w1 = dequant_fp4_e8m0(packed_gpu_u8[_O0:_O1], packed_gpu_u8[_O1:_O2], MOE_INTERMEDIATE_SIZE, HIDDEN_SIZE, out_dtype)
    w2 = dequant_fp4_e8m0(packed_gpu_u8[_O2:_O3], packed_gpu_u8[_O3:_O4], HIDDEN_SIZE, MOE_INTERMEDIATE_SIZE, out_dtype)
    w3 = dequant_fp4_e8m0(packed_gpu_u8[_O4:_O5], packed_gpu_u8[_O5:_O6], MOE_INTERMEDIATE_SIZE, HIDDEN_SIZE, out_dtype)
    return w1, w2, w3


def pread_packed_expert_into(fd: int, rec: ExpertOffsetEntry, dst_u8: torch.Tensor) -> int:
    """Read the 6 tensors of one FP4+UE8M0 expert via exact-offset `os.pread` into a contiguous uint8 tensor."""
    mv = memoryview(dst_u8.numpy())
    spans = (
        (rec.w1_w_off, rec.w1_w_len, _O0),
        (rec.w1_s_off, rec.w1_s_len, _O1),
        (rec.w2_w_off, rec.w2_w_len, _O2),
        (rec.w2_s_off, rec.w2_s_len, _O3),
        (rec.w3_w_off, rec.w3_w_len, _O4),
        (rec.w3_s_off, rec.w3_s_len, _O5),
    )
    total = 0
    for file_off, length, dst_off in spans:
        chunk = os.pread(fd, length, file_off)
        if len(chunk) != length:
            raise IOError(f"incomplete expert pread at {file_off}: {len(chunk)} != {length}")
        mv[dst_off : dst_off + length] = chunk
        total += length
    return total


@dataclass
class _L1Meta:
    payload: Any  # packed GPU uint8 tensor OR (w1, w2, w3) FP16/BF16 tuple if storage_format=="bf16"
    from_prefetch: bool = False
    touched_by_demand: bool = True
    ready_event: torch.cuda.Event | None = None
    demand_hits: int = 0


class ThreeTierExpertCache:
    """L0 GPU FP16 hot-slab + L1 GPU Packed-FP4 SLRU (80/20) + L2 Pinned-RAM SLRU + 2-stream CUDA prefetch.

    Supports both:
      - `policy="slru"` (80% protected / 20% probationary + optional W-TinyLFU)
      - `policy="lru"` (pure LRU baseline B1)
      - `storage_format="packed_fp4"` (18.80 MB/slot) vs `"bf16"` (70.78 MB/slot for B1 equal-VRAM ablation!)
    """

    def __init__(
        self,
        widx: WidxReader,
        device: str = "cuda:0",
        l0_fp16_slots: int = 16,
        l1_vram_slots: int = 240,
        l2_pinned_ram_slots: int = 384,
        policy: str = "slru",
        use_tinylfu: bool = True,
        storage_format: str = "packed_fp4",
        protected_ratio: float = 0.80,
        l0_promote_hits: int = 3,
        out_dtype: torch.dtype = torch.float16,
    ) -> None:
        self.widx = widx
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.is_cuda = self.device.type == "cuda"
        self.policy = policy
        self.use_tinylfu = use_tinylfu and (policy == "slru")
        self.storage_format = storage_format
        self.l0_cap = l0_fp16_slots if storage_format == "packed_fp4" else 0
        self.l1_cap = max(2, l1_vram_slots)
        self.l2_cap = max(0, l2_pinned_ram_slots)
        self.l0_promote_hits = l0_promote_hits
        self.out_dtype = out_dtype

        if policy == "slru":
            self.prot_cap = max(1, min(self.l1_cap - 1, int(round(self.l1_cap * protected_ratio))))
            self.prob_cap = self.l1_cap - self.prot_cap
        else:
            self.prot_cap = 0
            self.prob_cap = self.l1_cap

        self.sketch = FrequencySketch(self.l1_cap)
        self.l0_hot: OrderedDict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = OrderedDict()
        self.l1_prot: OrderedDict[tuple[int, int], _L1Meta] = OrderedDict()
        self.l1_prob: OrderedDict[tuple[int, int], _L1Meta] = OrderedDict()
        self.l2_ram: OrderedDict[tuple[int, int], torch.Tensor] = OrderedDict()

        self.prefetch_stream = torch.cuda.Stream(device=self.device) if self.is_cuda else None
        self.stats = CacheTelemetry()

        self.fds: dict[int, int] = {}
        for sid, sinfo in widx.shards.items():
            if 3 <= sid <= 10:
                fd = os.open(sinfo["path"], os.O_RDONLY)
                advise_random(fd)
                self.fds[sid] = fd

        # Reusable host staging buffer for SSD reads when L2 is disabled or during direct load
        self._stage_buf = self._alloc_host_buf()

    def _alloc_host_buf(self) -> torch.Tensor:
        if self.is_cuda:
            return torch.empty(EXPERT_TOTAL_PACKED_BYTES, dtype=torch.uint8, pin_memory=True)
        return torch.empty(EXPERT_TOTAL_PACKED_BYTES, dtype=torch.uint8)

    def close(self) -> None:
        for fd in self.fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
        self.fds.clear()
        self.clear()

    def clear(self) -> None:
        self.l0_hot.clear()
        self.l1_prot.clear()
        self.l1_prob.clear()
        self.l2_ram.clear()
        if self.is_cuda:
            torch.cuda.empty_cache()

    def drop_os_page_cache(self) -> None:
        drop_page_cache(list(self.fds.values()))

    def reset_stats(self) -> None:
        self.stats = CacheTelemetry()

    def is_in_vram(self, key: tuple[int, int]) -> bool:
        return key in self.l0_hot or key in self.l1_prot or key in self.l1_prob

    def is_in_ram(self, key: tuple[int, int]) -> bool:
        return key in self.l2_ram

    @staticmethod
    def _sketch_key(key: tuple[int, int]) -> int:
        return (key[0] << 16) | key[1]

    def _put_l2(self, key: tuple[int, int], host_buf: torch.Tensor) -> None:
        if self.l2_cap <= 0:
            return
        if key in self.l2_ram:
            self.l2_ram.move_to_end(key)
            return
        if len(self.l2_ram) >= self.l2_cap:
            self.l2_ram.popitem(last=False)
        self.l2_ram[key] = host_buf

    def _evict_probationary_if_full(self) -> None:
        # True Karedla SLRU invariant: Probationary uses full remaining capacity until Protected fills,
        # and once Protected is at prot_cap (80%), Probationary is bounded to prob_cap (20%).
        while (len(self.l1_prot) + len(self.l1_prob)) > self.l1_cap and len(self.l1_prob) > 0:
            vic_k, vic_meta = self.l1_prob.popitem(last=False)
            self.stats.l1_evictions += 1
            if vic_meta.from_prefetch and not vic_meta.touched_by_demand:
                self.stats.prefetch_pollutions += 1
            del vic_meta

    def _insert_l1_probationary(self, key: tuple[int, int], meta: _L1Meta, is_prefetch: bool) -> bool:
        if (
            self.use_tinylfu
            and is_prefetch
            and (len(self.l1_prot) + len(self.l1_prob)) >= self.l1_cap
            and len(self.l1_prob) > 0
        ):
            vic_k = next(iter(self.l1_prob.keys()))
            if self.sketch.estimate(self._sketch_key(key)) < self.sketch.estimate(self._sketch_key(vic_k)):
                return False
        self.l1_prob[key] = meta
        self._evict_probationary_if_full()
        return True

    def _promote_l0_if_hot(self, key: tuple[int, int], mats: tuple[torch.Tensor, torch.Tensor, torch.Tensor], hits: int) -> None:
        if self.l0_cap <= 0 or hits < self.l0_promote_hits or key in self.l0_hot:
            return
        if len(self.l0_hot) >= self.l0_cap:
            self.l0_hot.popitem(last=False)
        self.l0_hot[key] = mats
        self.stats.l0_promotions += 1

    def _load_host_packed(self, key: tuple[int, int]) -> tuple[torch.Tensor, bool]:
        """Return `(pinned_host_u8, was_l2_hit)`."""
        if key in self.l2_ram:
            self.l2_ram.move_to_end(key)
            return self.l2_ram[key], True
        rec = self.widx.experts[key]
        fd = self.fds[rec.shard_id]
        if self.l2_cap > 0:
            if len(self.l2_ram) >= self.l2_cap:
                # Synchronize prefetch stream before reusing an evicted pinned host buffer (prevents H2D DMA race)
                if self.is_cuda and self.prefetch_stream is not None:
                    self.prefetch_stream.synchronize()
                _, buf = self.l2_ram.popitem(last=False)
            else:
                buf = self._alloc_host_buf()
        else:
            if self.is_cuda and self.prefetch_stream is not None:
                self.prefetch_stream.synchronize()
            buf = self._stage_buf
        t0 = time.monotonic()
        nbytes = pread_packed_expert_into(fd, rec, buf)
        self.stats.ssd_read_ms += (time.monotonic() - t0) * 1000.0
        self.stats.logical_pread_bytes += nbytes
        if self.l2_cap > 0:
            self.l2_ram[key] = buf
        return buf, False

    def prefetch(self, layer: int, expert_id: int, allow_ssd: bool = False) -> bool:
        """Speculatively prefetch an expert into L1 Probationary on CUDA Stream 1 (async H2D overlap)."""
        key = (layer, expert_id)
        if self.is_in_vram(key):
            return False
        if not allow_ssd and key not in self.l2_ram:
            return False
        if self.use_tinylfu and len(self.l1_prob) >= self.prob_cap and len(self.l1_prob) > 0:
            vic_k = next(iter(self.l1_prob.keys()))
            if self.sketch.estimate(self._sketch_key(key)) < self.sketch.estimate(self._sketch_key(vic_k)):
                return False

        host_buf, _was_l2 = self._load_host_packed(key)

        if self.is_cuda and self.prefetch_stream is not None:
            evt = torch.cuda.Event()
            with torch.cuda.stream(self.prefetch_stream):
                gpu_buf = host_buf.to(self.device, non_blocking=True)
                if self.storage_format == "bf16":
                    payload: Any = unpack_packed_expert_to_fp16(gpu_buf, out_dtype=torch.bfloat16)
                    del gpu_buf
                else:
                    payload = gpu_buf
                evt.record(self.prefetch_stream)
            meta = _L1Meta(payload=payload, from_prefetch=True, touched_by_demand=False, ready_event=evt)
        else:
            gpu_buf = host_buf.to(self.device)
            payload = (
                unpack_packed_expert_to_fp16(gpu_buf, out_dtype=torch.bfloat16)
                if self.storage_format == "bf16"
                else gpu_buf
            )
            meta = _L1Meta(payload=payload, from_prefetch=True, touched_by_demand=False)

        admitted = self._insert_l1_probationary(key, meta, is_prefetch=True)
        if admitted:
            self.stats.prefetch_issued += 1
        return admitted

    def get_expert_matrices(self, layer: int, expert_id: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Demand-fetch `(w1, w2, w3)` ready for GPU GEMM, updating SLRU/LRU and telemetry."""
        key = (layer, expert_id)
        self.sketch.increment(self._sketch_key(key))

        # Tier L0: Dequantized FP16 Hot-Slab (zero dequant!)
        if key in self.l0_hot:
            self.l0_hot.move_to_end(key)
            self.stats.l0_hits += 1
            return self.l0_hot[key]

        # Tier L1 Protected
        if key in self.l1_prot:
            meta = self.l1_prot[key]
            self.l1_prot.move_to_end(key)
            meta.demand_hits += 1
            meta.touched_by_demand = True
            self.stats.l1_hits_protected += 1
            if meta.ready_event is not None and self.is_cuda:
                torch.cuda.current_stream(self.device).wait_event(meta.ready_event)
                meta.ready_event = None
            if self.storage_format == "bf16":
                return meta.payload
            t0 = time.monotonic()
            mats = unpack_packed_expert_to_fp16(meta.payload, out_dtype=self.out_dtype)
            if self.is_cuda:
                torch.cuda.synchronize(self.device)
            self.stats.dequant_ms += (time.monotonic() - t0) * 1000.0
            self._promote_l0_if_hot(key, mats, meta.demand_hits)
            return mats

        # Tier L1 Probationary (promotes to Protected under SLRU!)
        if key in self.l1_prob:
            meta = self.l1_prob.pop(key)
            if meta.from_prefetch and not meta.touched_by_demand:
                self.stats.prefetch_hits += 1
            meta.touched_by_demand = True
            meta.demand_hits += 1
            self.stats.l1_hits_probationary += 1
            if meta.ready_event is not None and self.is_cuda:
                torch.cuda.current_stream(self.device).wait_event(meta.ready_event)
                meta.ready_event = None

            if self.policy == "slru":
                self.l1_prot[key] = meta
                self.stats.l1_promotions += 1
                if len(self.l1_prot) > self.prot_cap:
                    dem_k, dem_meta = self.l1_prot.popitem(last=False)
                    self.l1_prob[dem_k] = dem_meta
                    self.stats.l1_demotions += 1
                    self._evict_probationary_if_full()
            else:
                self.l1_prob[key] = meta

            if self.storage_format == "bf16":
                return meta.payload
            t0 = time.monotonic()
            mats = unpack_packed_expert_to_fp16(meta.payload, out_dtype=self.out_dtype)
            if self.is_cuda:
                torch.cuda.synchronize(self.device)
            self.stats.dequant_ms += (time.monotonic() - t0) * 1000.0
            self._promote_l0_if_hot(key, mats, meta.demand_hits)
            return mats

        # VRAM Miss -> check L2 Pinned RAM or L3 SATA SSD
        host_buf, was_l2 = self._load_host_packed(key)
        if was_l2:
            self.stats.l2_ram_hits += 1
        else:
            self.stats.l3_ssd_misses += 1

        t_h2d = time.monotonic()
        gpu_buf = host_buf.to(self.device, non_blocking=self.is_cuda)
        if self.is_cuda:
            torch.cuda.synchronize(self.device)
        self.stats.h2d_ms += (time.monotonic() - t_h2d) * 1000.0

        t_dq = time.monotonic()
        if self.storage_format == "bf16":
            mats = unpack_packed_expert_to_fp16(gpu_buf, out_dtype=torch.bfloat16)
            del gpu_buf
            payload: Any = mats
        else:
            mats = unpack_packed_expert_to_fp16(gpu_buf, out_dtype=self.out_dtype)
            payload = gpu_buf
        if self.is_cuda:
            torch.cuda.synchronize(self.device)
        self.stats.dequant_ms += (time.monotonic() - t_dq) * 1000.0

        meta = _L1Meta(payload=payload, from_prefetch=False, touched_by_demand=True, demand_hits=1)
        self._insert_l1_probationary(key, meta, is_prefetch=False)
        return mats
