#!/usr/bin/env python3
"""Unit tests for Minidora-Swarm x Static Weight Index (runs locally and on CUDA hosts)."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "python"))

try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class TestCorporaAndPurePython(unittest.TestCase):
    def test_corpora_non_empty_and_non_translation(self) -> None:
        from corpora import get_corpus

        calib = get_corpus("calib")
        eval_p = get_corpus("eval_prose")
        ood_c = get_corpus("ood_code")
        ood_s = get_corpus("ood_synthetic")
        self.assertGreaterEqual(len(calib), 20)
        self.assertGreaterEqual(len(eval_p), 10)
        self.assertGreaterEqual(len(ood_c), 8)
        self.assertGreaterEqual(len(ood_s), 6)
        # Strict disjointness between calibration and held-out sets
        self.assertTrue(set(calib).isdisjoint(set(eval_p)))
        self.assertTrue(set(calib).isdisjoint(set(ood_c)))
        self.assertTrue(set(calib).isdisjoint(set(ood_s)))


@unittest.skipUnless(HAS_NUMPY and HAS_TORCH, "NumPy/PyTorch not installed in local python")
class TestBaselinesAndGovernor(unittest.TestCase):

    def test_frequency_sketch_and_goodpred(self) -> None:
        from baselines import GoodPredMetrics, Order1MarkovPredictor, PopularityPriorPredictor
        from cache import FrequencySketch

        sk = FrequencySketch(64)
        for _ in range(5):
            sk.increment(42)
        sk.increment(7)
        self.assertGreaterEqual(sk.estimate(42), 5)
        self.assertLessEqual(sk.estimate(7), 2)

        pop = PopularityPriorPredictor(num_layers=2)
        c0 = np.zeros(384)
        c1 = np.zeros(384)
        c0[10] = 50
        c1[99] = 100
        c1[5] = 40
        pop.fit([c0, c1])
        self.assertEqual(pop.predict_next(1, 2), [99, 5])

        mk = Order1MarkovPredictor(num_layers=2)
        mk.fit([[[1, 2], [7, 8]], [[1], [7]]])
        self.assertEqual(mk.predict_next(0, [1], 2)[0], 7)

        gp = GoodPredMetrics()
        gp.update([1, 2, 3, 4], {2, 4, 9})
        self.assertAlmostEqual(gp.precision, 0.5)
        self.assertAlmostEqual(gp.recall, 2.0 / 3.0)

    def test_closed_loop_governor_throttles_and_recovers(self) -> None:
        from minidora_swarm import GovernorState

        gov = GovernorState(tau_pref=0.06, min_precision=0.35)
        initial_tau = gov.tau_pref
        for _ in range(5):
            gov.record([1, 2, 3, 4], {100, 101, 102})
        self.assertGreater(gov.tau_pref, initial_tau)
        self.assertGreater(gov.throttled_steps, 0)
        # Verify empty-prefetch probe gently decays tau_pref instead of freezing permanently
        peak_tau = gov.tau_pref
        gov.record([], {100})
        self.assertLess(gov.tau_pref, peak_tau)

    def test_engram_slab_wraparound_evicts_and_verifies_key(self) -> None:
        import tempfile
        from engram_runtime import PersistentEngramSlab

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "slab.bin"
            slab = PersistentEngramSlab(p, max_slots=4)
            try:
                for k in range(1, 7):
                    slab.put(k, bytes([k]) * 264)
                self.assertIsNone(slab.get(1))
                self.assertIsNone(slab.get(2))
                for k in range(3, 7):
                    self.assertEqual(slab.get(k), bytes([k]) * 264)
            finally:
                slab.close()

    def test_engram_primes_and_multipliers(self) -> None:
        from config import ENGRAM_COMPRESSED_VOCAB_SIZE
        from widx_io import compute_engram_layout_params

        params = compute_engram_layout_params(ENGRAM_COMPRESSED_VOCAB_SIZE)
        self.assertIn(1, params)
        self.assertIn(14, params)
        # All 48 primes across L1 and L14 must be strictly unique & > 16,000,000
        all_p = params[1]["primes"] + params[14]["primes"]
        self.assertEqual(len(all_p), 48)
        self.assertEqual(len(set(all_p)), 48)
        self.assertGreater(min(all_p), 16_000_000)
        # All multipliers must be odd int64
        for m in params[1]["mults"] + params[14]["mults"]:
            self.assertEqual(m % 2, 1)


@unittest.skipUnless(HAS_TORCH, "PyTorch not installed in local Mac python")
class TestTorchMathAndQuant(unittest.TestCase):
    def test_fwht_exact_orthogonality(self) -> None:
        from config import RABITQ_DIM, RABITQ_SEED
        from widx_io import orthogonal_rotate_torch

        g = torch.Generator().manual_seed(1234)
        x = torch.randn(4, RABITQ_DIM, generator=g)
        y = torch.randn(4, RABITQ_DIM, generator=g)
        rx = orthogonal_rotate_torch(x, RABITQ_SEED)
        ry = orthogonal_rotate_torch(y, RABITQ_SEED)
        torch.testing.assert_close(x.norm(dim=-1), rx.norm(dim=-1), rtol=1e-4, atol=1e-4)
        torch.testing.assert_close((x * y).sum(dim=-1), (rx * ry).sum(dim=-1), rtol=1e-4, atol=1e-3)

    def test_fp4_and_fp8_dequant_exact_reference(self) -> None:
        from quant import FP4_LUT_VALUES, dequant_fp4_e8m0, dequant_fp8_e8m0

        # FP4 + UE8M0 check against independent numpy reference
        rng = np.random.default_rng(7)
        rows, cols = 4, 64
        packed_np = rng.integers(0, 256, size=(rows, cols // 2), dtype=np.uint8)
        scale_np = rng.integers(120, 134, size=(rows, cols // 32), dtype=np.uint8)
        out = dequant_fp4_e8m0(
            torch.from_numpy(packed_np),
            torch.from_numpy(scale_np),
            rows,
            cols,
            out_dtype=torch.float32,
        ).numpy()

        lut = np.array(FP4_LUT_VALUES, dtype=np.float64)
        low = lut[packed_np & 0x0F]
        high = lut[packed_np >> 4]
        vals = np.stack((low, high), axis=-1).reshape(rows, cols)
        scales = np.repeat(np.ldexp(1.0, scale_np.astype(np.int32) - 127), 32, axis=1)
        expected = (vals * scales).astype(np.float32)
        np.testing.assert_allclose(out, expected, rtol=1e-6, atol=1e-6)

        # FP8 E4M3FN + UE8M0 check (avoid NaN code 0x7F / 0xFF)
        fp8_codes = rng.integers(0, 120, size=(32, 64), dtype=np.uint8)
        s_codes = rng.integers(122, 132, size=(1, 2), dtype=np.uint8)
        dq8 = dequant_fp8_e8m0(
            torch.from_numpy(fp8_codes),
            torch.from_numpy(s_codes),
            32,
            64,
            row_block=32,
            out_dtype=torch.float32,
        ).numpy()
        # Independent float64 decode matching engram_features.py
        n = fp8_codes.astype(np.int32)
        e = (n >> 3) & 15
        m = n & 7
        f_val = np.where(n & 128, -1.0, 1.0) * np.where(e == 0, m / 512.0, np.ldexp(1.0 + m / 8.0, e - 7))
        s_val = np.repeat(np.repeat(np.ldexp(1.0, s_codes.astype(np.int32) - 127), 32, axis=0), 32, axis=1)
        np.testing.assert_allclose(dq8, (f_val * s_val).astype(np.float32), rtol=1e-6, atol=1e-6)

    def test_engram_gate_matches_float64(self) -> None:
        from engram_runtime import compute_engram_gates

        g = torch.Generator().manual_seed(99)
        h = torch.randn(8, 4, 5120, generator=g)
        key = torch.randn(8, 4, 5120, generator=g)
        qk = torch.randn(4, 5120, generator=g)
        got = compute_engram_gates(h, key, qk).numpy()

        a = h.double().numpy()
        b = key.double().numpy()
        w = qk.double().numpy()
        prod = (a * b * w).sum(-1) / np.sqrt((a * a).mean(-1) + 1e-20) / np.sqrt((b * b).mean(-1) + 1e-20) / math.sqrt(5120)
        exp = 1.0 / (1.0 + np.exp(-np.copysign(np.sqrt(np.maximum(np.abs(prod), 1e-6)), prod)))
        self.assertLess(np.abs(got - exp).max(), 3e-5)

    def test_peer_views_language_agnostic(self) -> None:
        from minidora_swarm import encode_bytes_rgb, make_peer_views

        views = make_peer_views("fn main() { println!(\"hello\"); }", mode="swarm")
        self.assertEqual(len(views), 3)
        self.assertNotEqual(views[0], views[1])
        clones = make_peer_views("fn main() { println!(\"hello\"); }", mode="clone")
        self.assertEqual(clones[0], clones[1])
        self.assertEqual(clones[1], clones[2])
        rgb = encode_bytes_rgb(views[1], fixed_triples=32)
        self.assertEqual(tuple(rgb.shape), (32, 3))


if __name__ == "__main__":
    unittest.main()
