# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Sprint M1 (Gate M-02): NF4/BF16 overlay, SM_86 0-spill laminar kernel & PKM router tests."""

from __future__ import annotations

import time
import unittest

import torch

from mote.column_engine import (
    SparseMoteColumnPool,
    Tier0ControlPlane,
    mote_laminar_sparse_step_pytorch,
)
from mote.cuda_kernels import build_and_load_sm86_lib
from mote.nf4 import (
    FP16_MIN_NORMAL,
    AwakePlasticityOverlay,
    bud_nf4_zero_shock,
    pack_mote_taps_nf4_u32,
    pack_nf4_uint32,
    unpack_mote_taps_nf4_u32,
    unpack_nf4_uint32,
)
from mote.pkm_router import (
    ProductKeyThalamicRouter,
    deflate_mote_to_quiescent_2560b,
    inflate_quiescent_2560b_psi,
    pack_mote_header_128b,
    unpack_mote_header_128b,
)


class TestSprintM1SparseCudaEngine(unittest.TestCase):
    def test_01_nf4_sqnr_fp16_floor_and_oneshot_btsp(self) -> None:
        gen = torch.Generator().manual_seed(7)
        w = torch.randn(4096, generator=gen) * 0.5
        packed, scales = pack_nf4_uint32(w, group_size=32)
        recon = unpack_nf4_uint32(packed, scales, w.shape, group_size=32)
        noise = (w - recon).pow(2).sum().item()
        sig = w.pow(2).sum().item()
        sqnr_db = 10.0 * torch.log10(torch.tensor(sig / max(noise, 1e-12))).item()
        self.assertGreaterEqual(sqnr_db, 19.5)

        # Tiny weights never underflow FP16 scale to exact 0.0
        tiny = torch.full((64,), 1e-8)
        _, tiny_sc = pack_nf4_uint32(tiny, group_size=32)
        self.assertTrue(bool((tiny_sc.float() >= FP16_MIN_NORMAL * 0.99).all().item()))

        # Exact zero-shock NF4 split via fp16 scale halving
        pa, pb, sa, sb = bud_nf4_zero_shock(packed, scales)
        ra = unpack_nf4_uint32(pa, sa, w.shape, group_size=32)
        rb = unpack_nf4_uint32(pb, sb, w.shape, group_size=32)
        self.assertLess((ra + rb - recon).abs().max().item(), 1e-6)

        # One-shot BTSP regression check: first tick with prev_elig==0 MUST update delta_w_bf16!
        overlay = AwakePlasticityOverlay(max_awake=16, device="cpu")
        self.assertEqual(overlay.delta_bytes_per_mote, 3_072)
        overlay.three_factor_step(
            torch.tensor([0, 0], dtype=torch.int32),  # duplicate slot tests index_add_ safety!
            torch.full((2, 256, 6), 0.01),
            mod_gain=1.0,
            gate_vip_sst=1.0,
        )
        self.assertGreater(float(overlay.delta_w_bf16[0].float().mean().item()), 0.015)

        # Stochastic-rounded BF16 -> NF4 consolidation defeats 4-bit deadzone
        mote_w = torch.randn(2, 256, 6, generator=gen) * 0.25
        mp, ms = pack_mote_taps_nf4_u32(mote_w, generator=gen)
        before = unpack_mote_taps_nf4_u32(mp, ms)[0].clone()
        slots = torch.tensor([1, -1], dtype=torch.int32)
        corr = torch.full((2, 256, 6), 0.002)
        for _ in range(40):
            overlay.three_factor_step(slots, corr, mod_gain=0.1, gate_vip_sst=1.0)
        d_norm = overlay.consolidate_slot_to_nf4(0, 1, mp, ms, stochastic_round=True, generator=gen)
        self.assertGreater(d_norm, 0.0)
        after = unpack_mote_taps_nf4_u32(mp, ms)[0]
        self.assertGreater((after - before).mean().item(), 0.01)

    def test_02_sm86_kernel_zero_spills_l2_pin_and_pytorch_parity(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA unavailable")

        _, report = build_and_load_sm86_lib()
        self.assertTrue(report.zero_spills, f"Non-zero SM_86 spills detected: {report}")

        cp = Tier0ControlPlane(device="cuda:0", pin_l2=True)
        try:
            self.assertEqual(cp.nbytes, 837_632)
            self.assertEqual(cp.l2_pin_rc, 0)

            n_motes = 32
            pool_gpu = SparseMoteColumnPool(n_motes, device="cuda:0", control_plane=cp, max_awake=16)
            gen = torch.Generator(device="cpu").manual_seed(123)
            psi_init = torch.randn(n_motes, 256, 4, generator=gen)
            psi_init = psi_init * (0.65 / psi_init.norm(dim=-1, keepdim=True).clamp_min(1e-6))
            # Plant one exact-zero spinor inside col 0 to verify zero-trap recovery (Theorem 6!)
            psi_init[0, 5] = 0.0
            w_init = torch.randn(n_motes, 256, 6, generator=gen) * 0.35
            mp, ms = pack_mote_taps_nf4_u32(w_init)
            areal_ff = torch.randn(64, 64, 4, generator=gen).to("cuda:0") * 0.4
            areal_fb = torch.randn(64, 32, 4, generator=gen).to("cuda:0") * 0.4

            pool_gpu.psi_pool.copy_(psi_init.to("cuda:0"))
            pool_gpu.nf4_taps_u32.copy_(mp.to("cuda:0"))
            pool_gpu.scales_fp16.copy_(ms.to("cuda:0"))
            pool_gpu.w_out_scale_fp16[0] = 0.5  # Test mitotic readout scaling
            pool_gpu.col_area_ids.copy_(torch.arange(n_motes, dtype=torch.int32) % 64)
            pool_gpu.col_archetypes.copy_(torch.arange(n_motes, dtype=torch.uint8) % 4)
            pool_gpu.col_awake_slots[:8].copy_(torch.arange(8, dtype=torch.int32))
            pool_gpu.col_ahp_mask[::2] = 1
            pool_gpu.bf16_overlay[:8].copy_(
                (torch.randn(8, 256, 6, generator=gen) * 0.05).to("cuda:0", torch.bfloat16)
            )

            psi_ref = pool_gpu.psi_pool.clone()
            active_ids = torch.tensor([0, 1, 2, 3, 7, 10, 15, 29], dtype=torch.int32, device="cuda:0")

            # Duplicate IDs MUST be rejected (prevents multi-block race)
            with self.assertRaises(ValueError):
                pool_gpu.step_sparse(torch.tensor([0, 0], dtype=torch.int32, device="cuda:0"))

            res_cuda = pool_gpu.step_sparse(
                active_ids, areal_ff=areal_ff, areal_fb=areal_fb, steps=3, use_cuda_kernel=True
            )
            torch.cuda.synchronize()
            self.assertEqual(res_cuda.launch_rc, 0)
            # Zero-seeded spinor escaped to Phi >= 0.04!
            phi_recovered = float((pool_gpu.psi_pool[0, 5] ** 2).sum().item())
            self.assertGreaterEqual(phi_recovered, 0.039)

            pm_ref, gp_ref, l23_ref, l5_ref = mote_laminar_sparse_step_pytorch(
                psi_pool=psi_ref,
                nf4_taps_u32=pool_gpu.nf4_taps_u32,
                scales_fp16=pool_gpu.scales_fp16,
                w_out_scale_fp16=pool_gpu.w_out_scale_fp16,
                bf16_overlay=pool_gpu.bf16_overlay,
                omega_pool=pool_gpu.omega_pool,
                active_ids=active_ids,
                col_area_ids=pool_gpu.col_area_ids,
                col_archetypes=pool_gpu.col_archetypes,
                col_awake_slots=pool_gpu.col_awake_slots,
                col_ahp_mask=pool_gpu.col_ahp_mask,
                areal_ff=areal_ff,
                areal_fb=areal_fb,
                steps=3,
            )
            self.assertLess((pool_gpu.psi_pool - psi_ref).abs().max().item(), 1e-6)
            self.assertLess((res_cuda.phi_mean - pm_ref).abs().max().item(), 1e-6)
            self.assertLess((res_cuda.g_plast - gp_ref).abs().max().item(), 1e-6)
            self.assertLess((res_cuda.l23_err - l23_ref).abs().max().item(), 1e-6)
            self.assertLess((res_cuda.l5_out - l5_ref).abs().max().item(), 1e-6)
        finally:
            cp.close()

    def test_03_pkm_router_header_128b_and_16m_vram_throughput(self) -> None:
        dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        router = ProductKeyThalamicRouter(device=dev, max_prefetch_per_tick=16)
        self.assertEqual(router.addressable_cells, 1_073_741_824)
        self.assertEqual(router.codebook_nbytes, 258_048)

        gen = torch.Generator().manual_seed(99)
        for cid in range(320):
            sub = (
                "a1_mgn_hearing" if cid < 32
                else "v1_it_sc_vision" if cid < 80
                else "diva_crus_vocal" if cid < 104
                else "open_association_dmn"
            )
            router.register_column(cid, torch.randn(126, generator=gen), subsystem=sub, vram_resident=(cid < 280))
        # Re-registering column 0 must NOT leak duplicate postings
        router.register_column(0, torch.randn(126, generator=gen), subsystem="a1_mgn_hearing", vram_resident=True)
        total_postings = sum(len(v) for v in router._postings.values())
        self.assertEqual(total_postings, 320)

        dec = router.route_query(torch.randn(126, generator=gen), k_active=256)
        self.assertEqual(int(dec.vram_hit_ids.numel()), 256)
        self.assertLessEqual(int(dec.prefetch_miss_ids.numel()), 16)
        self.assertEqual(dec.quota_counts["a1_mgn_hearing"], 32)
        self.assertEqual(dec.quota_counts["v1_it_sc_vision"], 48)
        self.assertEqual(dec.quota_counts["diva_crus_vocal"], 24)
        self.assertEqual(dec.quota_counts["open_association_dmn"], 152)

        # Full 128 B header round-trip inside 2,560 B quiescent blob
        scales = torch.linspace(0.1, 0.8, 8, dtype=torch.float16)
        hdr = pack_mote_header_128b(
            scales_fp16=scales, w_out_scale_fp16=0.25, omega_mean=1.15, area_id=19, archetype=2, generation=7
        )
        psi = torch.randn(256, 4, generator=gen).clamp(-0.95, 0.95)
        nf4 = torch.randint(0, 255, (1408,), generator=gen, dtype=torch.uint8)
        blob = deflate_mote_to_quiescent_2560b(psi, hdr, nf4)
        self.assertEqual(len(blob), 2_560)
        psi_rt, hdr_rt, nf4_rt = inflate_quiescent_2560b_psi(blob)
        meta = unpack_mote_header_128b(hdr_rt.numpy().tobytes())
        self.assertEqual((meta.area_id, meta.archetype, meta.generation), (19, 2, 7))
        self.assertAlmostEqual(meta.w_out_scale_fp16, 0.25, places=3)
        self.assertLess((psi - psi_rt).abs().max().item(), 0.01)
        self.assertTrue(bool((nf4 == nf4_rt).all().item()))

        if torch.cuda.is_available():
            pool = SparseMoteColumnPool(65_536, device="cuda:0", max_awake=1024)
            self.assertEqual(pool.total_neurons, 16_777_216)
            ids = torch.arange(0, 65_536, 256, dtype=torch.int32, device="cuda:0")  # Guaranteed unique!
            pool.step_sparse(ids, steps=1, use_cuda_kernel=True)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            iters = 100
            for _ in range(iters):
                pool.step_sparse(ids, steps=1, use_cuda_kernel=True, clone_outputs=False)
            torch.cuda.synchronize()
            avg_ms = (time.perf_counter() - t0) * 1000.0 / iters
            self.assertLess(avg_ms, 5.0, f"Too slow: {avg_ms:.3f} ms/tick")


if __name__ == "__main__":
    unittest.main()
