"""Runtime paths, architecture constants, and reference hardware budgets."""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

# Paths are local to the runtime unless explicitly configured on the worker.
RUNTIME_ROOT = Path(os.environ.get("WIDX_ROOT", Path(__file__).resolve().parents[2])).resolve()
DEEPSEEK_DIR = Path(os.environ.get("WIDX_DEEPSEEK_DIR", RUNTIME_ROOT / "models" / "deepseek"))
MINIDORA_GLA_CKPT = Path(
    os.environ.get("WIDX_MINIDORA_CKPT", RUNTIME_ROOT / "models" / "minidora" / "model.safetensors")
)
OPTANE_DIR = Path(os.environ.get("WIDX_OPTANE_DIR", RUNTIME_ROOT / "engram_l2"))
MINIDORA_GLA_SHA256 = "5e795aa0798a65f8213c7e408916cda4ec2ab10bb2de8c584b6b94b0223862ce"

# DeepSeek-V4.1-Flash-1214 architecture parameters (verified from config.json)
VOCAB_SIZE = 129_280
HIDDEN_SIZE = 5120
MOE_INTERMEDIATE_SIZE = 2304
NUM_AVAILABLE_MOE_LAYERS = 8  # L0..L7 (shards 3..10)
N_ROUTED_EXPERTS = 384
N_SHARED_EXPERTS = 1
NUM_EXPERTS_PER_TOK = 6
ROUTED_SCALING_FACTOR = 1.5
HC_MULT = 4
HC_SINKHORN_ITERS = 20
HC_EPS = 1e-6
RMS_NORM_EPS = 1e-20
SWIGLU_LIMIT = 10.0

ENGRAM_LAYER_IDS = (1, 14)
ENGRAM_NUM_EMBEDDINGS = (384_006_168, 384_016_682)
ENGRAM_MAX_NGRAM = 4
ENGRAM_VOCAB_SIZE = 16_000_000
ENGRAM_N_HEADS = 8
ENGRAM_HEAD_DIM = 256
ENGRAM_PAD_TOKEN_ID = 2
ENGRAM_COMPRESSED_VOCAB_SIZE = 99_092
ENGRAM_COLS = (ENGRAM_MAX_NGRAM - 1) * ENGRAM_N_HEADS  # 24
ENGRAM_WEIGHT_WIDTH = 256
ENGRAM_SCALE_WIDTH = 8
ENGRAM_FUSED_ROW_BYTES = 264

# 12 DeepSeek shards used for the reference measurements: (shard_id, filename, media_tier)
# media_tier: 0=optane, 1=nvme, 2=ssd, 3=hdd
DEEPSEEK_SHARDS = (
    (2, "model-00002-of-00048.safetensors", 2),
    (3, "model-00003-of-00048.safetensors", 2),
    (4, "model-00004-of-00048.safetensors", 2),
    (5, "model-00005-of-00048.safetensors", 2),
    (6, "model-00006-of-00048.safetensors", 2),
    (7, "model-00007-of-00048.safetensors", 2),
    (8, "model-00008-of-00048.safetensors", 2),
    (9, "model-00009-of-00048.safetensors", 2),
    (10, "model-00010-of-00048.safetensors", 2),
    (43, "model-00043-of-00048.safetensors", 2),
    (47, "model-00047-of-00048.safetensors", 3),
    (48, "model-00048-of-00048.safetensors", 3),
)

# Packed FP4 + UE8M0 exact byte sizes per MoE expert
EXPERT_W1_W_BYTES = MOE_INTERMEDIATE_SIZE * (HIDDEN_SIZE // 2)  # 5,898,240
EXPERT_W1_S_BYTES = MOE_INTERMEDIATE_SIZE * (HIDDEN_SIZE // 32)  # 368,640
EXPERT_W2_W_BYTES = HIDDEN_SIZE * (MOE_INTERMEDIATE_SIZE // 2)  # 5,898,240
EXPERT_W2_S_BYTES = HIDDEN_SIZE * (MOE_INTERMEDIATE_SIZE // 32)  # 368,640
EXPERT_W3_W_BYTES = EXPERT_W1_W_BYTES
EXPERT_W3_S_BYTES = EXPERT_W1_S_BYTES
EXPERT_TOTAL_PACKED_BYTES = 3 * (EXPERT_W1_W_BYTES + EXPERT_W1_S_BYTES)  # 18,800,640

RABITQ_SEED = 0x2026_1217_4D49_4E49
RABITQ_DIM = 5120
RABITQ_WORDS = 80
FWHT_BLOCK = 1024
FWHT_BLOCKS = 5
PERM_STRIDE = 1027
FWHT_ROUNDS = 3


def default_engram_l2_path() -> Path:
    try:
        OPTANE_DIR.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=OPTANE_DIR) as probe:
            probe.write(b"ok")
        return OPTANE_DIR / "engram_l2_slab.bin"
    except OSError:
        fallback = RUNTIME_ROOT / "engram_l2"
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback / "engram_l2_slab.bin"
