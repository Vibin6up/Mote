# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Integration tests for SpecOrth-FP16 inside Mote (`cortical_plasticity`, `nf4`, `dream_node`)."""

from __future__ import annotations

import math
import unittest

import torch

from mote import (
    SPECORTH_SC6_45,
    SPECORTH_SC7_TF71,
    BlindEvalProbe,
    DreamReplayEpisode,
    LocalPredictiveCodingDictionary,
    ShadowDreamVerifierNode,
    ToriMind,
    evaluate_polar_dual_gate,
    fp16_philox_stochastic_round,
    orthogonalize_plasticity_update,
    polar_express_bf16,
    polar_express_ozaki_bf16,
    specorth_polar_fp16,
    specorth_route,
)


def _make_kappa_matrix(
    rows: int,
    cols: int,
    kappa: float,
    *,
    seed: int = 20270101,
    device: str = "cpu",
    weak_spike: bool = False,
) -> torch.Tensor:
    """Build a deterministic FP32 matrix with exact singular-value condition number `kappa`."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    hi, lo = max(rows, cols), min(rows, cols)
    u, _ = torch.linalg.qr(torch.randn((hi, lo), generator=gen, dtype=torch.float64), mode="reduced")
    v, _ = torch.linalg.qr(torch.randn((lo, lo), generator=gen, dtype=torch.float64), mode="reduced")
    if weak_spike:
        s = torch.ones((lo,), dtype=torch.float64)
        s[-1] = 1.0 / float(kappa)
    else:
        s = torch.logspace(0.0, -math.log10(float(kappa)), lo, dtype=torch.float64)
    mat = (u * s.unsqueeze(0)) @ v.T
    if rows < cols:
        mat = mat.T.contiguous()
    return mat.to(device=device, dtype=torch.float32)


class TestSpecOrthIntegration(unittest.TestCase):
    @classmethod
    def tearDownClass(cls) -> None:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def test_01_fp16_philox_stochastic_round_unbiased_and_safe(self) -> None:
        devs = ["cpu", "cuda:0"] if torch.cuda.is_available() else ["cpu"]
        for dev in devs:
            # Exact unbiased expectation across positive, negative, and subnormal values
            for val in (0.1234567, -0.3141592, 1.0 / 3.0, 2.0 ** -15 * 1.37):
                x = torch.full((32_768,), val, dtype=torch.float32, device=dev)
                r1 = fp16_philox_stochastic_round(x, step_seed=7)
                r2 = fp16_philox_stochastic_round(x, step_seed=7)
                self.assertEqual(r1.dtype, torch.float16)
                self.assertTrue(torch.equal(r1, r2))
                mean_r = float(r1.float().mean().item())
                tol = max(abs(val) * 0.015, 2.0 ** -18)
                self.assertLess(abs(mean_r - val), tol, f"bias on {dev} val={val}: got {mean_r}")

            # Finite clamping and zero/non-finite handling
            edge = torch.tensor([0.0, -0.0, 1e20, -1e20, float("inf"), float("-inf"), float("nan")], device=dev)
            re = fp16_philox_stochastic_round(edge, step_seed=1)
            self.assertEqual(float(re[0].item()), 0.0)
            self.assertEqual(float(re[2].item()), 65_504.0)
            self.assertEqual(float(re[3].item()), -65_504.0)
            self.assertTrue(bool(torch.isposinf(re[4]).item()))
            self.assertTrue(bool(torch.isneginf(re[5]).item()))
            self.assertTrue(bool(torch.isnan(re[6]).item()))

    def test_02_specorth_route_and_kappa1000_dual_gate_cpu_and_cuda(self) -> None:
        self.assertEqual(len(SPECORTH_SC6_45), 6)
        self.assertEqual(len(SPECORTH_SC7_TF71), 7)
        self.assertEqual(specorth_route(256, 256), "direct")
        self.assertEqual(specorth_route(1024, 512), "direct")
        self.assertEqual(specorth_route(1024, 256), "tall")
        self.assertEqual(specorth_route(4096, 256), "tall")
        with self.assertRaises(ValueError):
            specorth_route(64, 128)

        # Edge cases: empty, zero, non-finite
        self.assertEqual(tuple(specorth_polar_fp16(torch.empty((0, 8))).shape), (0, 8))
        z0, info0 = specorth_polar_fp16(torch.zeros((16, 4)), return_info=True)
        self.assertEqual(info0["route"], "zero")
        self.assertEqual(float(z0.float().abs().max().item()), 0.0)
        with self.assertRaises(FloatingPointError):
            specorth_polar_fp16(torch.tensor([[1.0, float("nan")], [0.0, 1.0]]))
        with self.assertRaises(FloatingPointError):
            specorth_polar_fp16(torch.tensor([[1.0, float("inf")], [0.0, 1.0]]))

        # Full-rank kappa=1000 stress panel (direct, tall, wide transpose)
        shapes = [
            (256, 256, "direct", False),
            (512, 512, "direct", False),
            (1024, 512, "direct", False),
            (1024, 256, "tall", True),
            (4096, 256, "tall", False),
            (256, 1024, "tall", True),
        ]
        devs = ["cpu", "cuda:0"] if torch.cuda.is_available() else ["cpu"]
        for dev in devs:
            for idx, (r, c, exp_route, wk) in enumerate(shapes):
                x = _make_kappa_matrix(r, c, 1000.0, seed=9000 + idx, device=dev, weak_spike=wk)
                q, info = specorth_polar_fp16(x, step_seed=11 + idx, return_info=True)
                self.assertEqual(q.dtype, torch.bfloat16)
                self.assertEqual(info["route"], exp_route)
                gate = evaluate_polar_dual_gate(q, x)
                self.assertTrue(
                    bool(gate["passed"]),
                    f"SpecOrth failed ({r}x{c}, dev={dev}, weak={wk}): O2={gate['o2']:.5f}, P2={gate['p2']:.5f}",
                )
                self.assertLessEqual(float(gate["o2"]), 0.05)
                self.assertLessEqual(float(gate["p2"]), 0.05)

        # Verify rotated tall weak-mode improvement over naive ||X||_F-scaled Polar Express
        dev_cmp = "cuda:0" if torch.cuda.is_available() else "cpu"
        x_weak = _make_kappa_matrix(1024, 256, 1000.0, seed=202, device=dev_cmp, weak_spike=True)
        q_sp = specorth_polar_fp16(x_weak, step_seed=5)
        q_pe = polar_express_bf16(x_weak)
        q_oz = polar_express_ozaki_bf16(x_weak)
        g_sp = evaluate_polar_dual_gate(q_sp, x_weak)
        g_pe = evaluate_polar_dual_gate(q_pe, x_weak)
        g_oz = evaluate_polar_dual_gate(q_oz, x_weak)
        self.assertTrue(bool(g_sp["passed"]))
        self.assertLess(float(g_sp["p2"]), float(g_pe["p2"]))
        self.assertFalse(bool(g_pe["passed"]) and bool(g_oz["passed"]))

        # Verify CUDA tall 8192x512 kappa=1000 clears dual gate cleanly
        if torch.cuda.is_available():
            x_big = _make_kappa_matrix(8192, 512, 1000.0, seed=777, device="cuda:0")
            q_big, info_big = specorth_polar_fp16(x_big, step_seed=3, return_info=True)
            self.assertEqual(info_big["route"], "tall")
            g_big = evaluate_polar_dual_gate(q_big, x_big)
            self.assertTrue(bool(g_big["passed"]), f"8192x512 failed: {g_big}")

    def test_03_rank_deficient_dual_gate_and_regime_router(self) -> None:
        # Rank-deficient matrix does not crash or emit NaNs in either solver or dual gate
        u = torch.randn((64, 4), dtype=torch.float32)
        v = torch.randn((4, 8), dtype=torch.float32)
        x_low = u @ v
        q_low = specorth_polar_fp16(x_low, step_seed=2)
        self.assertTrue(bool(torch.isfinite(q_low.float()).all().item()))
        g_low = evaluate_polar_dual_gate(q_low, x_low, rank_tol=1e-5)
        self.assertFalse(bool(g_low["full_rank"]))
        self.assertEqual(int(g_low["effective_rank"]), 4)
        self.assertTrue(bool(g_low["finite_ok"]))

        # Regime router dispatches cleanly across all 3 modes
        q_mp, m_mp = orthogonalize_plasticity_update(torch.randn((64, 16)), noise_std=0.05)
        self.assertEqual(m_mp, "mp_soft")
        self.assertEqual(q_mp.dtype, torch.bfloat16)

        q_small, m_small = orthogonalize_plasticity_update(torch.randn((32, 32)))
        self.assertEqual(m_small, "polar_express_ozaki")
        self.assertEqual(q_small.dtype, torch.bfloat16)

        q_tall, m_tall = orthogonalize_plasticity_update(torch.randn((256, 32)))
        self.assertEqual(m_tall, "specorth")
        self.assertEqual(q_tall.dtype, torch.bfloat16)

        q_wide_d, m_wide_d = orthogonalize_plasticity_update(torch.randn((256, 256)))
        self.assertEqual(m_wide_d, "specorth")
        self.assertEqual(q_wide_d.dtype, torch.bfloat16)

        with self.assertRaises(ValueError):
            orthogonalize_plasticity_update(torch.randn((8, 8)), mode="invalid_mode")

    def test_04_dictionary_orthogonalize_atoms_and_sleep_consolidation(self) -> None:
        # 1. LocalPredictiveCodingDictionary whitening reduces mutual coherence & keeps unit columns
        dct = LocalPredictiveCodingDictionary(48, 12, seed=42)
        # Artificially correlate atoms so coherence before whitening is high
        base_atom = dct.atoms[:, 0:1].clone()
        dct.atoms = 0.7 * base_atom + 0.3 * dct.atoms
        dct.atoms = dct.atoms / dct.atoms.norm(dim=0, keepdim=True).clamp_min(1e-6)
        rep = dct.orthogonalize_atoms(mode="specorth", step_seed=19)
        self.assertEqual(rep["mode"], "specorth")
        self.assertLess(float(rep["coherence_after"]), float(rep["coherence_before"]))
        self.assertLess(float(rep["coherence_after"]), 0.06)
        self.assertTrue(bool(rep["dual_gate"]["passed"]))
        col_norms = dct.atoms.norm(dim=0)
        self.assertLess(float((col_norms - 1.0).abs().max().item()), 1e-5)

        # 2. ShadowDreamVerifierNode end-to-end opt-in SpecOrth consolidation + rollback safety
        tori = ToriMind(pool_capacity_motes=32, device="cpu")
        try:
            gen = torch.Generator(device="cpu").manual_seed(123)
            k_rep = torch.randn((128,), generator=gen)
            k_rep = k_rep / k_rep.norm()
            v_rep = torch.randn((128,), generator=gen)
            v_rep = v_rep / v_rep.norm()
            # Orthogonal blind probe key
            k_bl = torch.randn((128,), generator=gen)
            k_bl = k_bl - float((k_bl * k_rep).sum().item()) * k_rep
            k_bl = k_bl / k_bl.norm()
            v_bl = torch.randn((128,), generator=gen)
            v_bl = v_bl / v_bl.norm()
            tori.holon.write_verified_episode("seed_ep", k_bl, v_bl, source_tag="VERIFIED")

            # Dirty 2 awake slots across warps 0..5 while keeping warps 6..7 untouched (exact 0.0)
            c0, c1 = 0, 1
            s0 = tori.pool.acquire_awake_slot(c0, overlay=tori.overlay)
            s1 = tori.pool.acquire_awake_slot(c1, overlay=tori.overlay)
            taps_before = tori.pool.nf4_taps_u32[[c0, c1]].clone()
            scales_before = tori.pool.scales_fp16[[c0, c1]].clone()
            for sl in (s0, s1):
                dw = torch.randn((256, 6), generator=gen) * 0.05
                dw[192:, :].zero_()
                tori.overlay.delta_w_bf16[sl] = dw.to(torch.bfloat16)

            dreamer = ShadowDreamVerifierNode()
            ep = [DreamReplayEpisode("ep_new", k_rep, v_rep, source_tag="VERIFIED")]
            pr = [BlindEvalProbe("pr_holdout", k_bl, v_bl)]

            # Corrupt dream rolls back with exact 0.0-bit live drift
            bad_rep = dreamer.run_sleep_cycle(
                tori,
                replay_episodes=ep,
                blind_probes=pr,
                inject_corrupt_dream=True,
                specorth_consolidate_delta=True,
            )
            self.assertFalse(bad_rep.committed)
            self.assertTrue(torch.equal(tori.pool.nf4_taps_u32[[c0, c1]], taps_before))
            self.assertTrue(torch.equal(tori.pool.scales_fp16[[c0, c1]], scales_before))

            # Clean dream commits cleanly with untouched warps 6..7 bit-identical
            good_rep = dreamer.run_sleep_cycle(
                tori,
                replay_episodes=ep,
                blind_probes=pr,
                specorth_consolidate_delta=True,
                seed=77,
            )
            self.assertTrue(good_rep.committed)
            self.assertIsNotNone(good_rep.polar_dual_gate)
            assert good_rep.polar_dual_gate is not None
            self.assertEqual(good_rep.polar_dual_gate["route"], "tall")
            self.assertTrue(bool(good_rep.polar_dual_gate["finite_ok"]))
            # Untouched warps 6..7 (spinors 192..255) stay bit-identical
            self.assertTrue(torch.equal(tori.pool.nf4_taps_u32[[c0, c1], 192:], taps_before[:, 192:]))
            self.assertTrue(torch.equal(tori.pool.scales_fp16[[c0, c1], 6:], scales_before[:, 6:]))
        finally:
            tori.close()


if __name__ == "__main__":
    unittest.main()
