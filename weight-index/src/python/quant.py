"""Bit-verified DeepSeek-V4.1-Flash FP4+UE8M0, FP8+UE8M0 dequantization and dynamic FP8 activation quant."""
from __future__ import annotations

import torch
import torch.nn.functional as F

FP4_LUT_VALUES = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)

_LUT_CACHE: dict[tuple[str, torch.dtype], torch.Tensor] = {}


def get_fp4_lut(device: torch.device | str, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    key = (str(device), dtype)
    lut = _LUT_CACHE.get(key)
    if lut is None:
        lut = torch.tensor(FP4_LUT_VALUES, device=device, dtype=dtype)
        _LUT_CACHE[key] = lut
    return lut


def quant_act_fp8(x: torch.Tensor) -> torch.Tensor:
    """Dynamic block-32 E4M3FN activation quantization simulation (exact match to block0._quant)."""
    z = x.float().unflatten(-1, (-1, 32))
    peak = z.abs().amax(-1, keepdim=True).clamp_min_(1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(peak / 448.0)))
    codes = (z / scale).clamp_(-448.0, 448.0).to(torch.float8_e4m3fn)
    return (codes.float() * scale).view_as(x)


def round_bf16(x: torch.Tensor) -> torch.Tensor:
    return x.bfloat16().float()


def rstd(x: torch.Tensor, eps: float = 1e-20) -> torch.Tensor:
    return (x.square().mean(-1, keepdim=True) + eps).rsqrt()


def dequant_fp4_e8m0(
    packed_u8: torch.Tensor,
    scale_u8: torch.Tensor,
    rows: int,
    cols: int,
    out_dtype: torch.dtype = torch.float16,
) -> torch.Tensor:
    """Dequantize packed 4-bit FP4 weights + UE8M0 block-32 scales into [rows, cols].

    Uses the DeepSeek-V4.1-Flash packed weight layout.
    """
    p = packed_u8.view(torch.uint8).reshape(rows, cols // 2)
    lut = get_fp4_lut(p.device, torch.float32)
    # Unpack low nibble then high nibble along last axis
    low = lut[(p & 0x0F).long()]
    high = lut[(p >> 4).long()]
    unpacked = torch.stack((low, high), dim=-1).reshape(rows, cols // 32, 32)
    scale = scale_u8.view(torch.float8_e8m0fnu).float().reshape(rows, cols // 32, 1)
    out = (unpacked * scale).reshape(rows, cols)
    if out_dtype != torch.float32:
        out = out.to(out_dtype)
    return out


def dequant_fp8_e8m0(
    weight_u8: torch.Tensor,
    scale_u8: torch.Tensor,
    rows: int,
    cols: int,
    row_block: int = 32,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantize blockwise FP8 E4M3FN weights + UE8M0 scales.

    - For attention/shared_experts/engram.wkv: row_block=32 (32x32 tiles)
    - For engram.embed rows: row_block=1 (1x32 per-row scales)
    """
    w = weight_u8.view(torch.float8_e4m3fn).float().reshape(rows // row_block, row_block, cols // 32, 32)
    s = scale_u8.view(torch.float8_e8m0fnu).float().reshape(rows // row_block, 1, cols // 32, 1)
    out = (w * s).reshape(rows, cols)
    if out_dtype != torch.float32:
        out = out.to(out_dtype)
    return out


def apply_swiglu_expert(
    x: torch.Tensor,
    w1: torch.Tensor,
    w2: torch.Tensor,
    w3: torch.Tensor,
    routing_weight: torch.Tensor | None = None,
    swiglu_limit: float = 10.0,
) -> torch.Tensor:
    """Exact DeepSeek-V4.1-Flash SwiGLU expert application with dynamic FP8 activations."""
    z = quant_act_fp8(x)
    if w1.dtype != z.dtype:
        z_in = z.to(w1.dtype)
        gate = F.linear(z_in, w1).float().bfloat16().float().clamp_max_(swiglu_limit)
        up = F.linear(z_in, w3).float().bfloat16().float().clamp_(-swiglu_limit, swiglu_limit)
        mid = F.silu(gate) * up
        if routing_weight is not None:
            mid = mid * routing_weight
        mid_q = quant_act_fp8(round_bf16(mid)).to(w2.dtype)
        return F.linear(mid_q, w2).float().bfloat16().float()
    gate = round_bf16(F.linear(z, w1)).clamp_max_(swiglu_limit)
    up = round_bf16(F.linear(z, w3)).clamp_(-swiglu_limit, swiglu_limit)
    mid = F.silu(gate) * up
    if routing_weight is not None:
        mid = mid * routing_weight
    return round_bf16(F.linear(quant_act_fp8(round_bf16(mid)), w2))
