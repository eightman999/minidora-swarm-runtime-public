"""Bit-exact `.widx v1` builder & reader matching Rust `src/rust/widx_format.rs`, `rabitq.rs`, and `engram.rs`."""
from __future__ import annotations

import hashlib
import json
import os
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from config import (
    DEEPSEEK_DIR,
    DEEPSEEK_SHARDS,
    ENGRAM_COLS,
    ENGRAM_COMPRESSED_VOCAB_SIZE,
    ENGRAM_LAYER_IDS,
    ENGRAM_MAX_NGRAM,
    ENGRAM_N_HEADS,
    ENGRAM_NUM_EMBEDDINGS,
    ENGRAM_PAD_TOKEN_ID,
    ENGRAM_VOCAB_SIZE,
    EXPERT_TOTAL_PACKED_BYTES,
    FWHT_BLOCK,
    FWHT_BLOCKS,
    FWHT_ROUNDS,
    HIDDEN_SIZE,
    N_ROUTED_EXPERTS,
    NUM_AVAILABLE_MOE_LAYERS,
    PERM_STRIDE,
    RABITQ_DIM,
    RABITQ_SEED,
    RABITQ_WORDS,
    VOCAB_SIZE,
)

WIDX_MAGIC = b"WIDX"
WIDX_VERSION = 1
HEADER_SIZE = 4096
ALIGN_SIZE = 4096
MAX_SECTIONS = 16

SEC_SHARD_TABLE = 1
SEC_EXPERT_OFFSET_DIR = 2
SEC_ENGRAM_HASH_META = 3
SEC_RABITQ_EMBED = 4
SEC_RABITQ_HEAD = 5
SEC_RABITQ_EXPERT_PROTO = 6
SEC_STATIC_TENSOR_DIR = 7

DTYPE_CODES = {"BF16": 0, "F32": 1, "F8_E4M3": 2, "F8_E8M0": 3, "I8": 4}


def _align_up(n: int, align: int = ALIGN_SIZE) -> int:
    return (n + align - 1) & ~(align - 1)


def _splitmix64(state: int) -> tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = z ^ (z >> 31)
    return state, z


def generate_sign_vectors(seed: int) -> np.ndarray:
    """Return float32 [FWHT_ROUNDS, RABITQ_DIM] of +-1 matching Rust `generate_sign_masks`."""
    state = seed & 0xFFFFFFFFFFFFFFFF
    signs = np.ones((FWHT_ROUNDS, RABITQ_DIM), dtype=np.float32)
    for r in range(FWHT_ROUNDS):
        for w in range(RABITQ_WORDS):
            state, bits = _splitmix64(state)
            base = w * 64
            for b in range(64):
                if (bits >> b) & 1:
                    signs[r, base + b] = -1.0
    return signs


def _fwht_1024_torch(x: torch.Tensor) -> torch.Tensor:
    """Normalized 1024-pt FWHT along the last dimension (matches Rust `fwht_1024_inplace`)."""
    # x: [..., 1024]
    y = x.clone()
    h = 1
    while h < FWHT_BLOCK:
        y = y.view(*x.shape[:-1], -1, 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = torch.stack((a + b, a - b), dim=-2).reshape(*x.shape)
        h <<= 1
    return y * (1.0 / (FWHT_BLOCK ** 0.5))


def orthogonal_rotate_torch(x: torch.Tensor, seed: int) -> torch.Tensor:
    """Exact orthogonal 3-round block-FWHT + permutation matching Rust `orthogonal_rotate`."""
    assert x.shape[-1] == RABITQ_DIM
    device = x.device
    signs = torch.from_numpy(generate_sign_vectors(seed)).to(device=device, dtype=torch.float32)
    perm = torch.tensor([(i * PERM_STRIDE) % RABITQ_DIM for i in range(RABITQ_DIM)], device=device, dtype=torch.long)
    cur = x.float()
    orig_shape = cur.shape
    cur = cur.reshape(-1, RABITQ_DIM)
    for r in range(FWHT_ROUNDS):
        cur = cur * signs[r]
        cur = _fwht_1024_torch(cur.view(-1, FWHT_BLOCKS, FWHT_BLOCK)).reshape(-1, RABITQ_DIM)
        cur = cur.index_select(1, perm)
    return cur.reshape(orig_shape)


def _is_prime_64(n: int) -> bool:
    """Deterministic Miller-Rabin primality test (exact for all 64-bit integers)."""
    if n < 2:
        return False
    for p in (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37):
        if n == p:
            return True
        if n % p == 0:
            return False
    d = n - 1
    s = 0
    while (d & 1) == 0:
        d >>= 1
        s += 1
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if a % n == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _find_next_prime(start: int, seen: set[int]) -> int:
    cand = start + 1
    while not _is_prime_64(cand) or cand in seen:
        cand += 1
    return cand


def build_engram_token_map(tokenizer_path: Path) -> tuple[list[int], int]:
    """Exact replica of `reference/engram.py:build_compressed_token_map`."""
    from tokenizers import Regex, Tokenizer, normalizers

    tok = Tokenizer.from_file(str(tokenizer_path))
    sentinel = "\ue000"
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )
    vocab_n = tok.get_vocab_size()
    key_to_new: dict[str, int] = {}
    lookup = [0] * vocab_n
    for tid in range(vocab_n):
        text = tok.decode([tid], skip_special_tokens=False)
        if "\ufffd" in text:
            key = tok.id_to_token(tid)
        else:
            normed = normalizer.normalize_str(text)
            key = normed if normed else text
        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[tid] = new_id
    return lookup, len(key_to_new)


def compute_engram_layout_params(compressed_vocab_size: int) -> dict[int, dict[str, Any]]:
    """Compute exact 24 primes, 24 offsets, and 4 multipliers per Engram layer (1 and 14)."""
    seen: set[int] = set()
    max_long = np.iinfo(np.int64).max
    mult_bound = max(1, (max_long // compressed_vocab_size) // 2)
    out: dict[int, dict[str, Any]] = {}
    for idx, layer_id in enumerate(ENGRAM_LAYER_IDS):
        primes: list[int] = []
        for _ in range(ENGRAM_MAX_NGRAM - 1):
            cur = ENGRAM_VOCAB_SIZE - 1
            for _ in range(ENGRAM_N_HEADS):
                cur = _find_next_prime(cur, seen)
                seen.add(cur)
                primes.append(cur)
        offsets = np.cumsum([0, *primes[:-1]], dtype=np.int64).tolist()
        rng = np.random.default_rng(10007 * layer_id)
        vals = rng.integers(low=0, high=mult_bound, size=(ENGRAM_MAX_NGRAM,), dtype=np.int64)
        mults = (vals * 2 + 1).tolist()
        out[layer_id] = {
            "layer_id": layer_id,
            "num_embeddings": ENGRAM_NUM_EMBEDDINGS[idx],
            "primes": primes,
            "offsets": offsets,
            "mults": mults,
        }
    return out


def _read_safetensors_header(path: Path) -> tuple[int, dict[str, Any]]:
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        if n > 64 * 1024 * 1024:
            raise ValueError(f"safetensors header too large: {n}")
        hdr = json.loads(f.read(n).decode("utf-8"))
    return 8 + n, hdr


def _sha256_file_sample_or_full(path: Path, full: bool) -> bytes:
    """Compute SHA-256 of shard (full for SSD shards if requested; header+size+ends for 101GB HDD shards)."""
    h = hashlib.sha256()
    st = path.stat()
    if full:
        with path.open("rb") as f:
            while True:
                chunk = f.read(4 * 1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
        return h.digest()
    # Fast deterministic fingerprint for 101GB HDD shards: file size + first 4MiB + last 4MiB
    h.update(struct.pack("<Q", st.st_size))
    with path.open("rb") as f:
        h.update(f.read(4 * 1024 * 1024))
        if st.st_size > 4 * 1024 * 1024:
            f.seek(st.st_size - 4 * 1024 * 1024)
            h.update(f.read(4 * 1024 * 1024))
    return h.digest()


@torch.inference_mode()
def build_rabitq_ivf_bytes(
    vectors_f32: torch.Tensor,
    nlist: int,
    seed: int = RABITQ_SEED,
    kmeans_iters: int = 12,
    device: str = "cuda:0",
) -> bytes:
    """Build serialized `RaBitQIvfBlock` matching Rust `rabitq.rs:RaBitQIvfBlock::deserialize`."""
    n, d = vectors_f32.shape
    assert d == RABITQ_DIM
    dev = torch.device(device if torch.cuda.is_available() else "cpu")
    nlist = min(nlist, n)

    # Spherical mini-batch / batched GPU k-means on normalized vectors for balanced IVF clusters
    g = torch.Generator(device="cpu").manual_seed(seed & 0x7FFFFFFF)
    init_idx = torch.randperm(n, generator=g)[:nlist]
    centroids = vectors_f32[init_idx].to(dev, dtype=torch.float32)
    centroids_unit = torch.nn.functional.normalize(centroids, dim=-1)

    # Assign in chunks so 129,280 x 5120 stays well under RTX 3060 12GB VRAM
    batch_sz = 8192
    for _ in range(kmeans_iters):
        sums = torch.zeros_like(centroids)
        counts = torch.zeros(nlist, device=dev, dtype=torch.float32)
        for s in range(0, n, batch_sz):
            xb = vectors_f32[s : s + batch_sz].to(dev, dtype=torch.float32)
            xb_u = torch.nn.functional.normalize(xb, dim=-1)
            assign = (xb_u @ centroids_unit.T).argmax(dim=-1)
            sums.index_add_(0, assign, xb)
            counts.index_add_(0, assign, torch.ones_like(assign, dtype=torch.float32))
        non_empty = counts > 0
        centroids[non_empty] = sums[non_empty] / counts[non_empty, None]
        centroids_unit = torch.nn.functional.normalize(centroids, dim=-1)

    # Final assignment
    all_assign = torch.empty(n, dtype=torch.int64)
    for s in range(0, n, batch_sz):
        xb = vectors_f32[s : s + batch_sz].to(dev, dtype=torch.float32)
        xb_u = torch.nn.functional.normalize(xb, dim=-1)
        all_assign[s : s + batch_sz] = (xb_u @ centroids_unit.T).argmax(dim=-1).cpu()

    # Sort row_ids by cluster assignment to form contiguous CSR lists
    order = torch.argsort(all_assign, stable=True)
    sorted_assign = all_assign[order]
    counts_cpu = torch.bincount(sorted_assign, minlength=nlist).numpy()
    list_offsets = np.zeros(nlist + 1, dtype=np.uint64)
    list_offsets[1:] = np.cumsum(counts_cpu, dtype=np.uint64)

    # Encode RaBitQ entries in GPU batches (exact match to Rust `RaBitQEntry::encode`)
    out = bytearray()
    out.extend(struct.pack("<IIQQ", nlist, d, n, seed & 0xFFFFFFFFFFFFFFFF))
    out.extend(centroids.cpu().contiguous().numpy().astype("<f4").tobytes())
    out.extend(list_offsets.astype("<u8").tobytes())

    bit_weights = (1 << torch.arange(8, device=dev, dtype=torch.uint8))  # LSB-first packing per byte
    inv_sqrt_d = 1.0 / (d ** 0.5)
    entry_dtype = np.dtype(
        [
            ("row_id", "<u4"),
            ("l2_norm", "<f4"),
            ("corr_c", "<f4"),
            ("residual_norm", "<f4"),
            ("bits", "u1", 640),
        ]
    )
    assert entry_dtype.itemsize == 656

    enc_batch = 4096
    for s in range(0, n, enc_batch):
        idx_chunk = order[s : s + enc_batch]
        cid_chunk = sorted_assign[s : s + enc_batch].to(dev)
        xb = vectors_f32[idx_chunk].to(dev, dtype=torch.float32)
        cb = centroids[cid_chunk]
        l2_norm = xb.norm(dim=-1)
        residual = xb - cb
        res_norm = residual.norm(dim=-1)
        safe_res = torch.where(res_norm[:, None] > 1e-12, residual / res_norm[:, None].clamp_min(1e-12), torch.zeros_like(residual))
        rotated = orthogonal_rotate_torch(safe_res, seed)
        pos_bits = (rotated >= 0.0).to(torch.uint8)  # [B, 5120]
        # Pack LSB-first into bytes (matches Rust `bits[i/64] |= 1u64 << (i%64)` in little-endian!)
        packed = (pos_bits.view(-1, 640, 8) * bit_weights).sum(dim=-1).to(torch.uint8)
        abs_sum = rotated.abs().sum(dim=-1) * inv_sqrt_d
        corr_c = torch.where(res_norm > 1e-12, abs_sum.clamp_min(1e-6), torch.ones_like(abs_sum))

        arr = np.empty(len(idx_chunk), dtype=entry_dtype)
        arr["row_id"] = idx_chunk.numpy().astype(np.uint32)
        arr["l2_norm"] = l2_norm.cpu().numpy().astype(np.float32)
        arr["corr_c"] = corr_c.cpu().numpy().astype(np.float32)
        arr["residual_norm"] = res_norm.cpu().numpy().astype(np.float32)
        arr["bits"] = packed.cpu().numpy()
        out.extend(arr.tobytes())

    return bytes(out)


def build_widx_v1(
    output_path: Path,
    deepseek_dir: Path = DEEPSEEK_DIR,
    nlist_embed: int = 1024,
    nlist_head: int = 1024,
    nlist_experts: int = 64,
    full_ssd_sha: bool = False,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Build complete `.widx v1` sidecar index directly from the 12 verified DeepSeek shards."""
    t0 = time.monotonic()
    shard_records: list[dict[str, Any]] = []
    shard_headers: dict[int, tuple[int, dict[str, Any], Path]] = {}

    for shard_id, fname, tier in DEEPSEEK_SHARDS:
        p = deepseek_dir / fname
        if not p.exists():
            raise FileNotFoundError(f"Missing DeepSeek shard: {p}")
        st = p.stat()
        data_base, hdr = _read_safetensors_header(p)
        digest = _sha256_file_sample_or_full(p, full=(full_ssd_sha and tier <= 2))
        shard_records.append(
            {
                "shard_id": shard_id,
                "media_tier": tier,
                "file_size": st.st_size,
                "mtime_ns": st.st_mtime_ns,
                "st_data_base": data_base,
                "sha256": digest,
                "path": str(p),
            }
        )
        shard_headers[shard_id] = (data_base, hdr, p)

    # Section 1: SHARD_TABLE
    sec_shards = bytearray(struct.pack("<I", len(shard_records)))
    for s in shard_records:
        pb = s["path"].encode("utf-8")
        sec_shards.extend(
            struct.pack(
                "<HBBQQQ32sH",
                s["shard_id"],
                s["media_tier"],
                0,
                s["file_size"],
                s["mtime_ns"],
                s["st_data_base"],
                s["sha256"],
                len(pb),
            )
        )
        sec_shards.extend(pb)

    # Section 2: EXPERT_OFFSET_DIR (3,072 entries across L0..L7)
    expert_records: list[bytes] = []
    expert_protos = torch.empty((NUM_AVAILABLE_MOE_LAYERS * N_ROUTED_EXPERTS, HIDDEN_SIZE), dtype=torch.float32)
    static_records: list[tuple[int, int, int, int, int, int, str]] = []

    def add_static(shard_id: int, data_base: int, hdr: dict[str, Any], name: str) -> None:
        info = hdr[name]
        a, b = info["data_offsets"]
        shape = info["shape"]
        rows = shape[0] if len(shape) >= 1 else 1
        cols = int(np.prod(shape[1:])) if len(shape) >= 2 else 1
        dt_code = DTYPE_CODES.get(info["dtype"], 0)
        static_records.append((shard_id, dt_code, data_base + a, b - a, rows, cols, name))

    # Shard 2: embed.weight
    base2, hdr2, path2 = shard_headers[2]
    add_static(2, base2, hdr2, "embed.weight")

    # Shard 43: head.weight, norm.weight
    base43, hdr43, path43 = shard_headers[43]
    add_static(43, base43, hdr43, "head.weight")
    add_static(43, base43, hdr43, "norm.weight")

    # Shards 3..10: Layers 0..7
    for layer in range(NUM_AVAILABLE_MOE_LAYERS):
        sid = layer + 3
        base_l, hdr_l, path_l = shard_headers[sid]
        gate_key = f"layers.{layer}.ffn.gate.weight"
        add_static(sid, base_l, hdr_l, gate_key)
        add_static(sid, base_l, hdr_l, f"layers.{layer}.ffn.gate.bias")
        for extra in (
            "attn_norm.weight",
            "ffn_norm.weight",
            "ffn.shared_experts.w1.weight",
            "ffn.shared_experts.w1.scale",
            "ffn.shared_experts.w2.weight",
            "ffn.shared_experts.w2.scale",
            "ffn.shared_experts.w3.weight",
            "ffn.shared_experts.w3.scale",
        ):
            k = f"layers.{layer}.{extra}"
            if k in hdr_l:
                add_static(sid, base_l, hdr_l, k)

        # Read gate weight [384, 5120] BF16 for static expert prototypes (NO training labels!)
        ginfo = hdr_l[gate_key]
        ga, gb = ginfo["data_offsets"]
        with path_l.open("rb") as f:
            f.seek(base_l + ga)
            raw_gate = f.read(gb - ga)
        g_t = torch.frombuffer(bytearray(raw_gate), dtype=torch.bfloat16).reshape(N_ROUTED_EXPERTS, HIDDEN_SIZE).float()
        expert_protos[layer * N_ROUTED_EXPERTS : (layer + 1) * N_ROUTED_EXPERTS] = g_t

        for e in range(N_ROUTED_EXPERTS):
            pref = f"layers.{layer}.ffn.experts.{e}."
            offs = []
            total_b = 0
            for j in (1, 2, 3):
                for ext in ("weight", "scale"):
                    a, b = hdr_l[f"{pref}w{j}.{ext}"]["data_offsets"]
                    offs.append((base_l + a, b - a))
                    total_b += b - a
            assert total_b == EXPERT_TOTAL_PACKED_BYTES, (layer, e, total_b)
            rec = struct.pack(
                "<HHHHQIQIQIQIQIQIII",
                sid,
                layer,
                e,
                0,
                offs[0][0], offs[0][1],
                offs[1][0], offs[1][1],
                offs[2][0], offs[2][1],
                offs[3][0], offs[3][1],
                offs[4][0], offs[4][1],
                offs[5][0], offs[5][1],
                total_b,
                0,
            )
            assert len(rec) == 88
            expert_records.append(rec)

    sec_experts = bytearray(struct.pack("<I", len(expert_records)))
    for rec in expert_records:
        sec_experts.extend(rec)

    # Shards 47 & 48: Engram L1 & L14
    engram_bases: dict[int, tuple[int, int, int]] = {}
    for layer_id, sid in ((1, 47), (14, 48)):
        base_e, hdr_e, _ = shard_headers[sid]
        for suffix in ("embed.weight", "embed.scale", "wkv.weight", "wkv.scale", "q_weight", "k_weight"):
            add_static(sid, base_e, hdr_e, f"layers.{layer_id}.engram.{suffix}")
        w_off = base_e + hdr_e[f"layers.{layer_id}.engram.embed.weight"]["data_offsets"][0]
        s_off = base_e + hdr_e[f"layers.{layer_id}.engram.embed.scale"]["data_offsets"][0]
        engram_bases[layer_id] = (sid, w_off, s_off)

    # Section 7: STATIC_TENSOR_DIR
    sec_statics = bytearray(struct.pack("<I", len(static_records)))
    for sid, dt_code, off, length, rows, cols, name in static_records:
        nb = name.encode("utf-8")
        sec_statics.extend(struct.pack("<HBBQQQQH", sid, dt_code, 0, off, length, rows, cols, len(nb)))
        sec_statics.extend(nb)

    # Section 3: ENGRAM_HASH_META
    token_map, comp_vocab = build_engram_token_map(deepseek_dir / "tokenizer.json")
    assert comp_vocab == ENGRAM_COMPRESSED_VOCAB_SIZE, (comp_vocab, ENGRAM_COMPRESSED_VOCAB_SIZE)
    assert len(token_map) == VOCAB_SIZE
    pad_comp = token_map[ENGRAM_PAD_TOKEN_ID]
    layout_params = compute_engram_layout_params(comp_vocab)
    sec_engram = bytearray(struct.pack("<III", comp_vocab, pad_comp, len(token_map)))
    sec_engram.extend(np.asarray(token_map, dtype="<u4").tobytes())
    for layer_id in ENGRAM_LAYER_IDS:
        lp = layout_params[layer_id]
        sid, w_off, s_off = engram_bases[layer_id]
        sec_engram.extend(struct.pack("<IHHQ", layer_id, sid, 0, lp["num_embeddings"]))
        sec_engram.extend(np.asarray(lp["primes"], dtype="<u8").tobytes())
        sec_engram.extend(np.asarray(lp["offsets"], dtype="<u8").tobytes())
        sec_engram.extend(np.asarray(lp["mults"], dtype="<i8").tobytes())
        sec_engram.extend(struct.pack("<QQ", w_off, s_off))

    # Section 4: RABITQ_EMBED_BLOCK
    ea, eb = hdr2["embed.weight"]["data_offsets"]
    with path2.open("rb") as f:
        f.seek(base2 + ea)
        embed_raw = f.read(eb - ea)
    embed_f32 = torch.frombuffer(bytearray(embed_raw), dtype=torch.bfloat16).reshape(VOCAB_SIZE, HIDDEN_SIZE).float()
    del embed_raw
    sec_rabitq_embed = build_rabitq_ivf_bytes(embed_f32, nlist=nlist_embed, seed=RABITQ_SEED, device=device)
    del embed_f32

    # Section 5: RABITQ_HEAD_BLOCK
    ha, hb = hdr43["head.weight"]["data_offsets"]
    with path43.open("rb") as f:
        f.seek(base43 + ha)
        head_raw = f.read(hb - ha)
    head_f32 = torch.frombuffer(bytearray(head_raw), dtype=torch.bfloat16).reshape(VOCAB_SIZE, HIDDEN_SIZE).float()
    del head_raw
    sec_rabitq_head = build_rabitq_ivf_bytes(head_f32, nlist=nlist_head, seed=RABITQ_SEED, device=device)
    del head_f32

    # Section 6: RABITQ_EXPERT_PROTO_BLOCK
    sec_rabitq_experts = build_rabitq_ivf_bytes(expert_protos, nlist=nlist_experts, seed=RABITQ_SEED, device=device)
    del expert_protos

    sections: list[tuple[int, bytes]] = [
        (SEC_SHARD_TABLE, bytes(sec_shards)),
        (SEC_EXPERT_OFFSET_DIR, bytes(sec_experts)),
        (SEC_STATIC_TENSOR_DIR, bytes(sec_statics)),
        (SEC_ENGRAM_HASH_META, bytes(sec_engram)),
        (SEC_RABITQ_EMBED, sec_rabitq_embed),
        (SEC_RABITQ_HEAD, sec_rabitq_head),
        (SEC_RABITQ_EXPERT_PROTO, sec_rabitq_experts),
    ]

    sec_table = bytearray(MAX_SECTIONS * 32)
    cur_off = HEADER_SIZE
    for i, (sec_id, data) in enumerate(sections):
        prefix = struct.unpack("<Q", hashlib.sha256(data).digest()[:8])[0]
        struct.pack_into("<IIQQQ", sec_table, i * 32, sec_id, 0, cur_off, len(data), prefix)
        cur_off = _align_up(cur_off + len(data), ALIGN_SIZE)
    total_file_bytes = cur_off + 32

    flags = (1 << 0) | (1 << 1) | (1 << 2) | (1 << 3)
    hdr_tail = bytearray(HEADER_SIZE - 104)
    hdr_tail[0 : len(sec_table)] = sec_table
    hdr_sha = hashlib.sha256(hdr_tail).digest()

    hdr_front = struct.pack(
        "<4sHHQQQIIIIIIQQ32s",
        WIDX_MAGIC,
        WIDX_VERSION,
        flags,
        total_file_bytes,
        int(time.time()),
        RABITQ_SEED,
        len(shard_records),
        len(sections),
        VOCAB_SIZE,
        HIDDEN_SIZE,
        NUM_AVAILABLE_MOE_LAYERS,
        N_ROUTED_EXPERTS,
        ENGRAM_NUM_EMBEDDINGS[0],
        ENGRAM_NUM_EMBEDDINGS[1],
        hdr_sha,
    )
    assert len(hdr_front) == 104
    header_bytes = hdr_front + bytes(hdr_tail)
    assert len(header_bytes) == HEADER_SIZE

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".widx.tmp")
    full_hash = hashlib.sha256()
    with tmp_path.open("wb") as f:
        f.write(header_bytes)
        full_hash.update(header_bytes)
        for _sec_id, data in sections:
            f.write(data)
            full_hash.update(data)
            pad = _align_up(len(data), ALIGN_SIZE) - len(data)
            if pad > 0:
                zeros = b"\x00" * pad
                f.write(zeros)
                full_hash.update(zeros)
        tail_sha = full_hash.digest()
        f.write(tail_sha)
    os.replace(tmp_path, output_path)
    elapsed = time.monotonic() - t0
    return {
        "index_path": str(output_path),
        "total_bytes": total_file_bytes,
        "total_mib": round(total_file_bytes / (1024 * 1024), 2),
        "tail_sha256": tail_sha.hex(),
        "build_seconds": round(elapsed, 2),
        "sections": {sid: len(d) for sid, d in sections},
    }


@dataclass
class ExpertOffsetEntry:
    shard_id: int
    layer: int
    expert_id: int
    w1_w_off: int
    w1_w_len: int
    w1_s_off: int
    w1_s_len: int
    w2_w_off: int
    w2_w_len: int
    w2_s_off: int
    w2_s_len: int
    w3_w_off: int
    w3_w_len: int
    w3_s_off: int
    w3_s_len: int
    total_packed_bytes: int


class WidxReader:
    """Lightweight Python reader for `.widx v1` metadata (shards, expert offsets, statics, engram meta)."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.shards: dict[int, dict[str, Any]] = {}
        self.experts: dict[tuple[int, int], ExpertOffsetEntry] = {}
        self.statics: dict[str, dict[str, Any]] = {}
        self.engram_meta: dict[str, Any] = {}
        self.header: dict[str, Any] = {}
        self.tail_sha256: str = ""
        self._load()

    def _load(self) -> None:
        with self.path.open("rb") as f:
            hdr = f.read(HEADER_SIZE)
            if hdr[:4] != WIDX_MAGIC:
                raise ValueError("Invalid WIDX magic")
            unpacked = struct.unpack("<4sHHQQQIIIIIIQQ32s", hdr[:104])
            (
                _magic,
                ver,
                flags,
                total_bytes,
                created_sec,
                seed,
                shard_cnt,
                sec_cnt,
                embed_rows,
                hidden_dim,
                num_layers,
                exp_per_layer,
                eg1_rows,
                eg14_rows,
                hdr_sha,
            ) = unpacked
            if ver != WIDX_VERSION:
                raise ValueError(f"Unsupported WIDX version {ver}")
            if hashlib.sha256(hdr[104:HEADER_SIZE]).digest() != hdr_sha:
                raise ValueError("WIDX header SHA-256 mismatch")
            self.header = {
                "version": ver,
                "flags": flags,
                "total_file_bytes": total_bytes,
                "created_unix_sec": created_sec,
                "rabitq_seed": seed,
                "shard_count": shard_cnt,
                "section_count": sec_cnt,
                "embed_rows": embed_rows,
                "hidden_dim": hidden_dim,
                "num_moe_layers": num_layers,
                "experts_per_layer": exp_per_layer,
                "engram_l1_rows": eg1_rows,
                "engram_l14_rows": eg14_rows,
            }
            f.seek(total_bytes - 32)
            self.tail_sha256 = f.read(32).hex()

            for i in range(sec_cnt):
                sec_id, _sflags, off, length, sha_pref = struct.unpack_from("<IIQQQ", hdr, 104 + i * 32)
                if sec_id not in (SEC_SHARD_TABLE, SEC_EXPERT_OFFSET_DIR, SEC_STATIC_TENSOR_DIR, SEC_ENGRAM_HASH_META):
                    continue
                f.seek(off)
                buf = f.read(length)
                got_pref = struct.unpack("<Q", hashlib.sha256(buf).digest()[:8])[0]
                if got_pref != sha_pref:
                    raise ValueError(f"WIDX section {sec_id} SHA-256 mismatch")
                if sec_id == SEC_SHARD_TABLE:
                    self._parse_shards(buf)
                elif sec_id == SEC_EXPERT_OFFSET_DIR:
                    self._parse_experts(buf)
                elif sec_id == SEC_STATIC_TENSOR_DIR:
                    self._parse_statics(buf)
                elif sec_id == SEC_ENGRAM_HASH_META:
                    self._parse_engram(buf)

    def _parse_shards(self, buf: bytes) -> None:
        (cnt,) = struct.unpack_from("<I", buf, 0)
        pos = 4
        for _ in range(cnt):
            sid, tier, _r, fsz, mtime_ns, st_base, sha_b, plen = struct.unpack_from("<HBBQQQ32sH", buf, pos)
            pos += 62
            path = buf[pos : pos + plen].decode("utf-8")
            pos += plen
            self.shards[sid] = {
                "shard_id": sid,
                "media_tier": tier,
                "file_size": fsz,
                "mtime_ns": mtime_ns,
                "st_data_base": st_base,
                "sha256": sha_b.hex(),
                "path": path,
            }

    def _parse_experts(self, buf: bytes) -> None:
        (cnt,) = struct.unpack_from("<I", buf, 0)
        for i in range(cnt):
            vals = struct.unpack_from("<HHHHQIQIQIQIQIQIII", buf, 4 + i * 88)
            ent = ExpertOffsetEntry(
                shard_id=vals[0],
                layer=vals[1],
                expert_id=vals[2],
                w1_w_off=vals[4],
                w1_w_len=vals[5],
                w1_s_off=vals[6],
                w1_s_len=vals[7],
                w2_w_off=vals[8],
                w2_w_len=vals[9],
                w2_s_off=vals[10],
                w2_s_len=vals[11],
                w3_w_off=vals[12],
                w3_w_len=vals[13],
                w3_s_off=vals[14],
                w3_s_len=vals[15],
                total_packed_bytes=vals[16],
            )
            self.experts[(ent.layer, ent.expert_id)] = ent

    def _parse_statics(self, buf: bytes) -> None:
        (cnt,) = struct.unpack_from("<I", buf, 0)
        pos = 4
        for _ in range(cnt):
            sid, dt, _r, off, length, rows, cols, nlen = struct.unpack_from("<HBBQQQQH", buf, pos)
            pos += 38
            name = buf[pos : pos + nlen].decode("utf-8")
            pos += nlen
            self.statics[name] = {
                "shard_id": sid,
                "dtype_code": dt,
                "offset": off,
                "len": length,
                "rows": rows,
                "cols": cols,
            }

    def _parse_engram(self, buf: bytes) -> None:
        comp_vocab, pad_comp, map_len = struct.unpack_from("<III", buf, 0)
        pos = 12
        token_map = np.frombuffer(buf, dtype="<u4", count=map_len, offset=pos).copy()
        pos += map_len * 4
        layers = {}
        for _ in range(2):
            layer_id, sid, _r, num_emb = struct.unpack_from("<IHHQ", buf, pos)
            pos += 16
            primes = np.frombuffer(buf, dtype="<u8", count=ENGRAM_COLS, offset=pos).copy()
            pos += ENGRAM_COLS * 8
            offsets = np.frombuffer(buf, dtype="<u8", count=ENGRAM_COLS, offset=pos).copy()
            pos += ENGRAM_COLS * 8
            mults = np.frombuffer(buf, dtype="<i8", count=ENGRAM_MAX_NGRAM, offset=pos).copy()
            pos += ENGRAM_MAX_NGRAM * 8
            w_off, s_off = struct.unpack_from("<QQ", buf, pos)
            pos += 16
            layers[layer_id] = {
                "layer_id": layer_id,
                "shard_id": sid,
                "num_embeddings": num_emb,
                "primes": primes,
                "offsets": offsets,
                "mults": mults,
                "weight_base_off": w_off,
                "scale_base_off": s_off,
            }
        self.engram_meta = {
            "compressed_vocab_size": comp_vocab,
            "pad_compressed_id": pad_comp,
            "token_map": token_map,
            "layers": layers,
        }
