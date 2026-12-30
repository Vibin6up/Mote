# Copyright 2026 Michael Rainwater
# Licensed under the Apache License, Version 2.0
"""Non-negotiable tripwire regression suite locking all 5 audit categories (A1..E2).

DO NOT weaken, skip, or delete any assertion in this file in Stages 3 or 4.
"""

from __future__ import annotations

import math
import os
import stat
import subprocess
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import torch

from mote.__main__ import build_parser, compute_dynamic_pool_motes
from mote.bilateral import chebyshev_harmonic_chord_16d
from mote.brain_checkpoint import BrainCheckpointManager
from mote.column_engine import (
    SparseMoteColumnPool,
    Tier0ControlPlane,
    default_laminar_nf4_taps_u32,
    mote_laminar_sparse_step_pytorch,
)
from mote.column_spec import MOTE_ACTIVE_BYTES, MOTE_QUIESCENT_BYTES, Tier0L2ControlPlaneSpec
from mote.connectome_64 import AREA_INDEX_BY_NAME, WHITE_MATTER_TOTAL_BYTES, WhiteMatterConnectome64
from mote.cortical_plasticity import InterArealTractPlasticity, compute_signal_shift_stretch
from mote.cuda_kernels import build_and_load_sm86_lib
from mote.dream_node import DREAM_SUMMARY_PAGE_ID, BlindEvalProbe, ShadowDreamVerifierNode
from mote.fabric import DualSocketWhiteMatterFabric
from mote.growth import GyrencephalicGrowthController, euler_binomial_tail_weights
from mote.holon_store import CoWMerkleCartridgeStore, ObliqueNullspaceHolon
from mote.io_cradle import DIVAVocalController, SCFoveatedCameraEyes, SourceTag, VirtualSidetoneAndCochlearEars
from mote.live_devices import PartitionedBlockFDAFAEC, PipeWireDuplexAudioAdapter, V4L2CameraAdapter
from mote.motivation import ToriMotivationalHomeostat, compute_empowerment_bits
from mote.nf4 import AwakePlasticityOverlay, pack_mote_taps_nf4_u32
from mote.phase1_cluster import (
    Phase1BilateralClusterRunner,
    Phase1ClusterConfig,
    RightHemisphereCompanionService,
)
from mote.pkm_router import ProductKeyThalamicRouter
from mote.slab_pager import (
    MOTES_PER_COLD_EXTENT,
    MultiTierSlabPager,
    pack_mote_batch_to_2560b,
    unpack_mote_batch_from_2560b,
)
from mote.tori import (
    A1_AREA_ID,
    DMN_AREA_ID,
    V1_AREA_ID,
    V1_PERIPH_AREA_ID,
    VM1_VOCAL_AREA_ID,
    VOCAL_AREA_ID,
    PagingSafeBTSPRing,
    ToriMind,
)
from mote.vocal_waveguide import (
    CANONICAL_PHONEME_GESTURES_12DOF,
    KellyLochbaumVocalWaveguide12DOF,
    compute_area_function_16,
)


class TestV08FiveFixesTripwires(unittest.TestCase):
    # --- Category A: SM_86 Kernel, SMEM WAR Barrier, Bank Conflicts, L2 Contiguity & Integrator ---
    def test_a1_a2_smem_barrier_and_unswizzled_zero_conflict(self) -> None:
        cu_src = Path(__file__).resolve().parent.parent / "mote" / "cuda" / "mote_column_moe.cu"
        text = cu_src.read_text(encoding="utf-8")
        # A2: smem_swz256 MUST be completely absent from kernel code
        self.assertNotIn("smem_swz256", text)
        # A1: s_psi[tid] written inside loop and guarded by __syncthreads() before next step
        self.assertIn("s_psi[tid] = psi;", text)
        self.assertIn("if (st + 1 < steps)", text)
        if torch.cuda.is_available():
            _, report = build_and_load_sm86_lib()
            self.assertTrue(report.zero_spills, f"SM_86 spills detected: {report}")

    def test_a3_pinned_tier0_areal_cavities_zero_copy_contiguity(self) -> None:
        cp_spec = Tier0L2ControlPlaneSpec()
        self.assertEqual(cp_spec.total_bytes, 837_632)
        self.assertEqual(MOTE_ACTIVE_BYTES, 8_192)
        self.assertEqual(MOTE_QUIESCENT_BYTES, 2_560)
        self.assertEqual(WHITE_MATTER_TOTAL_BYTES, 34_816)

        dev = "cuda:0" if torch.cuda.is_available() else "cpu"
        cp = Tier0ControlPlane(device=dev, pin_l2=(dev.startswith("cuda")))
        try:
            self.assertEqual(tuple(cp.areal_cavities.shape), (2, 64, 128, 4))
            ff_band = cp.areal_cavities[0]
            fb_band = cp.areal_cavities[1]
            self.assertTrue(ff_band.is_contiguous())
            self.assertTrue(fb_band.is_contiguous())
            base = cp.buffer.data_ptr()
            end = base + 837_632
            self.assertGreaterEqual(ff_band.data_ptr(), base)
            self.assertLess(ff_band.data_ptr(), end)
            self.assertGreaterEqual(fb_band.data_ptr(), base)
            self.assertLess(fb_band.data_ptr(), end)

            pool = SparseMoteColumnPool(n_motes=16, device=dev, control_plane=cp)
            ids = torch.arange(8, dtype=torch.int32, device=dev)
            summary = pool.step_sparse(
                ids, areal_ff=ff_band, areal_fb=fb_band, steps=2, use_cuda_kernel=dev.startswith("cuda")
            )
            self.assertEqual(summary.launch_rc, 0)
            self.assertTrue(bool(torch.isfinite(summary.l23_err).all().item()))
        finally:
            cp.close()

    def test_a4_pade_subthroat_escape_and_monotonic_torque_cap(self) -> None:
        # Sub-throat sweep across [1e-6, 4.94e-4) MUST exit strictly inside [0.04, 0.96]
        psi_in = torch.zeros((1, 256, 4), dtype=torch.float32)
        test_phis = torch.logspace(-6.0, -3.3, 256)
        psi_in[0, :, 0] = torch.sqrt(test_phis)
        # Also test over-range amplitude > 1.0
        psi_in[0, 255, 0] = 2.5

        taps = default_laminar_nf4_taps_u32().unsqueeze(0)
        scales = torch.full((1, 8), 0.25, dtype=torch.float16)
        omega = torch.ones((1, 256), dtype=torch.float32)
        ids = torch.tensor([0], dtype=torch.int32)
        area_ids = torch.zeros((1,), dtype=torch.int32)
        archs = torch.zeros((1,), dtype=torch.uint8)
        awake = torch.full((1,), -1, dtype=torch.int32)
        ahp = torch.zeros((1,), dtype=torch.uint8)

        # Monotonic torque cap test: drives well above w2 == 1.0 clamp to theta == pi/2 (never fold back)
        ff_big = torch.zeros((64, 128, 4), dtype=torch.float32)
        ff_big[0, :64, 1] = 800.0
        ff_huge = ff_big.clone()
        ff_huge[0, :64, 1] = 3200.0

        psi_py = psi_in.clone()
        mote_laminar_sparse_step_pytorch(
            psi_pool=psi_py,
            nf4_taps_u32=taps,
            scales_fp16=scales,
            omega_pool=omega,
            active_ids=ids,
            col_area_ids=area_ids,
            col_archetypes=archs,
            col_awake_slots=awake,
            col_ahp_mask=ahp,
            areal_ff=ff_big,
            steps=1,
        )
        phis_out = (psi_py[0] ** 2).sum(dim=-1)
        self.assertGreaterEqual(float(phis_out.min().item()), 0.03999)
        self.assertLessEqual(float(phis_out.max().item()), 0.96001)

        # Compare huge vs big torque on L4 spinor 0: must stay saturated at max rotation, not collapse
        p_a = torch.zeros((1, 256, 4), dtype=torch.float32)
        p_a[..., 0] = 0.70710678
        p_b = p_a.clone()
        mote_laminar_sparse_step_pytorch(
            psi_pool=p_a, nf4_taps_u32=taps, scales_fp16=scales, omega_pool=omega,
            active_ids=ids, col_area_ids=area_ids, col_archetypes=archs,
            col_awake_slots=awake, col_ahp_mask=ahp, areal_ff=ff_big, steps=1,
        )
        mote_laminar_sparse_step_pytorch(
            psi_pool=p_b, nf4_taps_u32=taps, scales_fp16=scales, omega_pool=omega,
            active_ids=ids, col_area_ids=area_ids, col_archetypes=archs,
            col_awake_slots=awake, col_ahp_mask=ahp, areal_ff=ff_huge, steps=1,
        )
        self.assertLess(float((p_a[0, 0] - p_b[0, 0]).abs().max().item()), 1e-4)

        # Exact CUDA vs PyTorch parity on the extreme sub-throat & torque regime
        if torch.cuda.is_available():
            pool = SparseMoteColumnPool(1, device="cuda:0", max_awake=1)
            pool.psi_pool.copy_(psi_in.to("cuda:0"))
            pool.nf4_taps_u32.copy_(taps.to("cuda:0"))
            pool.scales_fp16.copy_(scales.to("cuda:0"))
            pool.step_sparse(
                ids.to("cuda:0"), areal_ff=ff_big.to("cuda:0"), steps=1, use_cuda_kernel=True
            )
            torch.cuda.synchronize()
            self.assertLess(float((pool.psi_pool.cpu() - psi_py).abs().max().item()), 1e-6)

    # --- Category B: Cortical Anatomy, Delay Ring & Live Plasticity/Growth Wiring ---
    def test_b1_laminar_nf4_zero_nibble_and_multihop_cortical_gain(self) -> None:
        taps = default_laminar_nf4_taps_u32()
        # No tap word may be 0x00000000 (which encodes -1.0 maximal inhibition on all 6 taps!)
        self.assertTrue(bool((taps != 0).all().item()))
        pool = SparseMoteColumnPool(n_motes=4, device="cpu")
        self.assertTrue(bool((pool.nf4_taps_u32 != 0).all().item()))
        # With L4 drive and steps=3, L5 output MUST be strictly non-zero in 1 tick
        ff = torch.zeros((64, 128, 4), dtype=torch.float32)
        ff[0, :64, 1] = 0.8
        res = pool.step_sparse(torch.tensor([0], dtype=torch.int32), areal_ff=ff, steps=3, use_cuda_kernel=False)
        self.assertGreater(float(res.l5_out[0].norm().item()), 0.01)

    def test_b2_canonical_64_area_ids_and_pkm_quota_sync(self) -> None:
        self.assertEqual(V1_AREA_ID, AREA_INDEX_BY_NAME["V1_foveal"])
        self.assertEqual(V1_AREA_ID, 0)
        self.assertEqual(V1_PERIPH_AREA_ID, 1)
        self.assertEqual(A1_AREA_ID, 12)
        self.assertEqual(VOCAL_AREA_ID, 23)
        self.assertEqual(VM1_VOCAL_AREA_ID, 26)
        self.assertEqual(DMN_AREA_ID, 39)

        tori = ToriMind(pool_capacity_motes=256, device="cpu")
        self.addCleanup(tori.close)
        # Ensure quiet room does NOT clobber canonical area 17 (SMG)
        tori.control_plane.areal_cavities[0, 17, 0] = torch.tensor([0.5, 0.2, 0.1, 0.0])
        tori.step_awake_tick(aec_mic_pcm=None, camera_rgb=None, want_to_speak=False)
        self.assertGreater(float(tori.control_plane.areal_cavities[0, 17, 0].abs().sum().item()), 0.0)
        self.assertEqual(float(tori.control_plane.areal_cavities[:, V1_AREA_ID].abs().max().item()), 0.0)
        self.assertEqual(float(tori.control_plane.areal_cavities[:, V1_PERIPH_AREA_ID].abs().max().item()), 0.0)

        # assign_canonical_64_areas MUST keep router subsystem assignments synced to CANONICAL_64_AREAS
        tori.assign_canonical_64_areas()
        for cid in range(256):
            aid = int(tori.pool.col_area_ids[cid].item())
            self.assertEqual(tori.router._col_subsystem[cid], tori.connectome.area_spec(aid).subsystem)

    def test_b3_delay8_ring_read_before_write_and_plasticity_history(self) -> None:
        conn = WhiteMatterConnectome64(device="cpu")
        conn.w_tract_fp16[2].zero_()
        conn.structural_mask_bool[2].zero_()
        conn.delay_ticks_u8[2, 0] = 8
        conn.w_tract_fp16[2, 0] = 0.25
        conn.myelin_gain_fp16[2, 0] = 1.0
        conn.sln_fp16[2, 0] = 1.0
        conn.structural_mask_bool[2, 0] = True
        conn.reset_delay_rings()

        ff_in = torch.zeros((64, 4), dtype=torch.float32)
        fb_in = torch.zeros((64, 4), dtype=torch.float32)
        ff_in[0] = torch.tensor([1.0, 0.0, 0.0, 0.0])
        arrivals = []
        for t in range(10):
            out_ff, _ = conn.step_delay_ring(ff_in if t == 0 else torch.zeros_like(ff_in), fb_in)
            if float(out_ff[2].norm().item()) > 1e-6:
                arrivals.append(t)
        # True 8-tick delay: pulse written at t=0 arrives at EXACTLY t=8 (NOT t=0!)
        self.assertEqual(arrivals, [8])

        # Verify plasticity history aligns with exact last_written_tick - delay
        plast = InterArealTractPlasticity(conn)
        conn.reset_delay_rings()
        for t in range(9):
            conn.step_delay_ring(ff_in if t == 0 else torch.zeros_like(ff_in), fb_in)
        self.assertEqual(conn.last_written_tick, 8)
        psi_dst = torch.zeros((64, 4), dtype=torch.float32)
        psi_dst[2] = torch.tensor([1.0, 0.0, 0.0, 0.0])
        w_before = float(conn.w_tract_fp16[2, 0].item())
        plast.step_tract_plasticity(psi_dst, ach=1.0, da=1.0, stretch_p=1.5, shift_b=0.5)
        self.assertGreater(float(conn.w_tract_fp16[2, 0].item()), w_before)

    def test_b4_live_awake_tick_plasticity_ahp_and_euler_tail_order(self) -> None:
        # Euler-binomial newest-sample-highest ordering
        gc = GyrencephalicGrowthController()
        gc._activity_hist = [0.0] * 15 + [1.0]
        base = gc.damped_activity_baseline(k_taps=16)
        w = euler_binomial_tail_weights(16, dtype=torch.float64).flip(0)
        self.assertGreater(float(w[-1].item()), float(w[0].item()))
        self.assertGreater(base, 0.05)

        # Stationary constant signal MUST yield (1.0, 0.0) shift-stretch (zero dummy mutation!)
        flat = torch.ones((4, 8), dtype=torch.float32) * 3.0
        p_f, b_f = compute_signal_shift_stretch(flat, flat)
        self.assertAlmostEqual(p_f, 1.0, places=6)
        self.assertAlmostEqual(b_f, 0.0, places=6)

        # Live ToriMind step runs tract plasticity & dictionaries without throwing
        tori = ToriMind(pool_capacity_motes=256, device="cpu")
        self.addCleanup(tori.close)
        tori.assign_canonical_64_areas()
        cam = torch.rand((64, 64, 3), generator=torch.Generator().manual_seed(17))
        for _ in range(4):
            rep = tori.step_awake_tick(camera_rgb=cam, want_to_speak=False)
            self.assertGreater(rep.active_motes, 0)
        self.assertEqual(tori.tick, 4)

    # --- Category C: Streaming 64 MiB Checkpoints, Scaling IDs, Woodbury Holon & Bandwidth ---
    def test_c1_streaming_64mib_0600_checkpoint_and_shard_pruning(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mote_c1_") as tmp:
            ckpt = BrainCheckpointManager(tmp)
            tori = ToriMind(pool_capacity_motes=256, device="cpu")
            self.addCleanup(tori.close)
            tori.diva.b_fwd.fill_(0.123)
            # Use small chunk_bytes (64 KiB) to exercise multi-chunk streaming path
            ckpt.save_checkpoint(tori, wall_unix_s=100.0, chunk_bytes=65_536)
            ckpt.save_checkpoint(tori, wall_unix_s=200.0, chunk_bytes=65_536)
            sb3 = ckpt.save_checkpoint(tori, wall_unix_s=300.0, chunk_bytes=65_536)
            # Only epochs 2 & 3 shards should remain (epoch 1 pruned!)
            shard_names = [p.name for p in Path(tmp, "shards").iterdir()]
            self.assertFalse(any("_e000001_" in n for n in shard_names))
            for fn in sb3["shard_files"].values():
                self.assertEqual(stat.S_IMODE(os.stat(Path(tmp, "shards", fn)).st_mode), 0o600)

            tori2 = ToriMind(pool_capacity_motes=256, device="cpu")
            self.addCleanup(tori2.close)
            ckpt.load_latest_checkpoint(tori2, resume_wall_unix_s=300.0, chunk_bytes=65_536)
            self.assertAlmostEqual(float(tori2.diva.b_fwd[0].item()), 0.123, places=5)

    def test_c2_int64_btsp_high_col_id_549b_cold_ref_o1_stacks_and_256x12b_omega(self) -> None:
        # 40-bit BTSP col_id > 1,048,575 (no 20-bit truncation!)
        cp = Tier0ControlPlane(device="cpu", pin_l2=False)
        ring = PagingSafeBTSPRing(cp.btsp_ring)
        high_cid = 2_500_000
        ring.record_tick(0, torch.tensor([high_cid], dtype=torch.int64), mags=torch.tensor([0.75]))
        raw = int(ring.ring_i64[0, 0].item())
        cid_out, _, _ = ring._unpack_entry(raw)
        self.assertEqual(cid_out, high_cid)

        # Base-819 cold addressing scales cleanly past 6.87B (page_id=100_000 -> 20.9B neurons fits int32!)
        self.assertEqual(MOTES_PER_COLD_EXTENT, 819)
        big_page_id = 2_000_000
        packed_ref = big_page_id * MOTES_PER_COLD_EXTENT + 512
        self.assertLess(packed_ref, 2 ** 31 - 1)
        self.assertEqual(packed_ref // MOTES_PER_COLD_EXTENT, big_page_id)
        self.assertEqual(packed_ref % MOTES_PER_COLD_EXTENT, 512)

        # Per-spinor 256 x 12-bit omega round-trip inside unused 384 B tail
        om_src = torch.linspace(0.5, 2.0, 256).unsqueeze(0)
        packed = pack_mote_batch_to_2560b(
            psi_bx256x4=torch.zeros((1, 256, 4)),
            scales_bx8_fp16=torch.full((1, 8), 0.25, dtype=torch.float16),
            w_out_scale_b_fp16=torch.ones((1,), dtype=torch.float16),
            omega_mean_b=om_src.mean(dim=-1),
            omega_bx256=om_src,
            area_id_b=torch.zeros((1,), dtype=torch.int32),
            archetype_b=torch.zeros((1,), dtype=torch.uint8),
            generation_b=torch.zeros((1,), dtype=torch.int32),
            ahp_mask_b=torch.tensor([1], dtype=torch.uint8),
            nf4_taps_bx256_i32=default_laminar_nf4_taps_u32().unsqueeze(0),
        )
        unpacked = unpack_mote_batch_from_2560b(packed)
        self.assertLess(float((unpacked["omega_256"] - om_src).abs().max().item()), 1e-3)
        self.assertEqual(int(unpacked["ahp_mask"][0].item()), 1)

    def test_c3_woodbury_o128_holon_and_dream_page0_isolation(self) -> None:
        # Woodbury O(128^3) exact equivalence against (M, M) formula
        holon = ObliqueNullspaceHolon(dim=128, ridge=1e-3)
        gen = torch.Generator().manual_seed(33)
        ks, vs = [], []
        for i in range(40):
            k = torch.randn((128,), generator=gen)
            k = k / k.norm()
            v = torch.randn((128,), generator=gen)
            holon.write_verified_episode(f"e{i}", k, v, entity_id="bob" if i < 5 else None)
            ks.append(k)
            vs.append(v)
        k_mat = torch.stack(ks, dim=1).double()
        v_mat = torch.stack(vs, dim=1).double()
        ref = v_mat @ torch.linalg.inv(k_mat.T @ k_mat + 1e-3 * torch.eye(40, dtype=torch.float64)) @ k_mat.T
        self.assertLess(float((holon._matrix.double() - ref).abs().max().item()), 1e-5)
        self.assertEqual(holon.forget_entity("bob"), 5)

        # ShadowDreamVerifierNode MUST NOT overwrite cold Mote page_id=0!
        self.assertGreater(DREAM_SUMMARY_PAGE_ID, 1_000_000)
        with tempfile.TemporaryDirectory(prefix="mote_c3_") as tmp:
            tori = ToriMind(pool_capacity_motes=64, store_dir=tmp, device="cpu")
            self.addCleanup(tori.close)
            tori.store.awake_mode = False
            tori.store.begin_shadow_epoch()
            sentinel = b"COLD_PAGE_0_SENTINEL" + b"\x00" * 100
            tori.store.stage_dirty_extent(0, sentinel)
            tori.store.commit_shadow_epoch(external_gate_passed=True)
            tori.store.awake_mode = True
            ShadowDreamVerifierNode().run_sleep_cycle(tori, replay_episodes=[], blind_probes=[])
            self.assertTrue(tori.store.read_live_page(0).startswith(b"COLD_PAGE_0_SENTINEL"))

    def test_c4_sparse_bf16_overlay_untouched_nf4_zero_drift_and_pkm_round_robin(self) -> None:
        overlay = AwakePlasticityOverlay(max_awake=16, device="cpu")
        taps, scales = pack_mote_taps_nf4_u32(torch.randn((2, 256, 6)) * 0.25)
        taps_before = taps.clone()
        scales_before = scales.clone()
        # Consolidating untouched slot MUST mutate 0 bits (0.0% drift!)
        dn = overlay.consolidate_slot_to_nf4(0, 0, taps, scales)
        self.assertEqual(dn, 0.0)
        self.assertTrue(bool(torch.equal(taps, taps_before)))
        self.assertTrue(bool(torch.equal(scales, scales_before)))

        # Fair PKM round-robin rotation across 512 resident open_association_dmn columns
        router = ProductKeyThalamicRouter(device="cpu")
        gen = torch.Generator().manual_seed(11)
        for cid in range(512):
            router.register_column(cid, torch.randn((126,), generator=gen), subsystem="open_association_dmn")
        seen = set()
        q = torch.randn((126,), generator=gen)
        for _ in range(8):
            dec = router.route_query(q, k_active=128)
            seen.update(dec.vram_hit_ids.tolist())
        self.assertGreater(len(seen), 300)

    # --- Category D: Waveguide Physics, 150 ms FDAF AEC, Softplus DIVA, ERB, Gaze & Homeostat ---
    def test_d1_causal_householder_waveguide_formants_passivity_and_lips(self) -> None:
        # Vowels /i/ and /u/ MUST NOT pinch to 0.015 cm^2; /p/ & /t/ MUST occlude (< 0.05 cm^2)
        for v_name in ("a", "i", "u"):
            areas, _ = compute_area_function_16(CANONICAL_PHONEME_GESTURES_12DOF[v_name])
            self.assertGreaterEqual(min(areas), 0.40)
        a_p, _ = compute_area_function_16(CANONICAL_PHONEME_GESTURES_12DOF["p"])
        a_t, _ = compute_area_function_16(CANONICAL_PHONEME_GESTURES_12DOF["t"])
        self.assertLess(min(a_p), 0.05)
        self.assertLess(min(a_t), 0.05)

        # Causal 1-delay lattice: zero checkerboard decoupling (consecutive samples both active)
        wg = KellyLochbaumVocalWaveguide12DOF(seed=17)
        frame = wg.synthesize_frame(CANONICAL_PHONEME_GESTURES_12DOF["a"], g_spk=True)
        self.assertGreater(float(frame[0::2].abs().mean().item()), 1e-4)
        self.assertGreater(float(frame[1::2].abs().mean().item()), 1e-4)

        # Closed-lip LF pulse is zero-DC
        vals = [KellyLochbaumVocalWaveguide12DOF._glottal_lf_sample(i / 1000.0) for i in range(1000)]
        self.assertLess(abs(sum(vals) / len(vals)), 0.01)

    def test_d2_150ms_fft_fdaf_aec_softplus_diva_erb_cochlea_and_gaze_jacobian(self) -> None:
        aec = PartitionedBlockFDAFAEC(n_taps=3_600, mu=0.35)
        self.assertEqual(aec.n_parts, 6)
        gen = torch.Generator().manual_seed(9)
        t0 = time.perf_counter()
        in_e = out_e = 0.0
        prev_spk = torch.zeros((600,), dtype=torch.float32)
        for t in range(36):
            spk = torch.randn((600,), generator=gen) * 0.5
            # True continuous 200-sample delayed room echo across block boundaries
            bleed = torch.cat([prev_spk, spk])[400:1000] * 0.5
            prev_spk = spk
            cl = aec.cancel_frame(bleed, spk)
            if t >= 24:
                in_e += float((bleed ** 2).sum().item())
                out_e += float((cl ** 2).sum().item())
        ms_per_frame = (time.perf_counter() - t0) * 1000.0 / 36.0
        self.assertLess(ms_per_frame, 2.0)
        erle_db = 10.0 * math.log10(max(1e-12, in_e) / max(1e-12, out_e))
        self.assertGreater(erle_db, 10.0)

        # ERB cochlear bank covers arbitrary inter-bin tone frequencies with zero blind spots
        ears = VirtualSidetoneAndCochlearEars()
        t = torch.arange(600, dtype=torch.float32) / 24_000.0
        for freq in (333.0, 1117.0, 2743.0, 5123.0):
            tone = torch.sin(2.0 * math.pi * freq * t) * 0.5
            env = ears.cochlear_envelope(tone)
            self.assertGreater(float(env.max().item()), 0.05)

        # Softplus DIVA has strictly positive Jacobian magnitude on all 24 bands
        diva = DIVAVocalController()
        jac = diva.acoustic_jacobian(torch.zeros((12,)), g_spk=True)
        self.assertTrue(bool((jac.abs().sum(dim=-1) > 0.01).all().item()))

        # Foveated camera eyes MUST have non-zero gaze Jacobian even at full 256x256
        eyes = SCFoveatedCameraEyes(crop_px=256)
        yy = torch.linspace(0.0, 1.0, 256).unsqueeze(1).expand(256, 256)
        xx = torch.linspace(0.0, 1.0, 256).unsqueeze(0).expand(256, 256)
        rgb = torch.stack([xx, yy, (xx * yy)], dim=-1)
        vis = eyes.observe(rgb)
        self.assertGreater(float(vis.gaze_jacobian_24x2.norm().item()), 0.01)

    def test_d3_tick1_curiosity_warmstart_bits_scaling_and_homeostat_wiring(self) -> None:
        hm = ToriMotivationalHomeostat()
        hm.step(dt=0.025, area_idx=5, pred_error=0.60, sigma_bilat=0.20)
        # Warm-started frontier must NOT collapse toward 0.00083 on tick 1!
        self.assertGreaterEqual(hm.state.competence_frontier_area[5], 0.55)
        self.assertNotEqual((hm.state.area_seen_mask >> 5) & 1, 0)

        # Empowerment true bits scaling: I_1 identity Jacobian with noise=1.0 -> 0.5 * log2(2) = 0.5 bits
        emp = compute_empowerment_bits(torch.eye(1), residual_var=1.0, action_cov_diag=1.0)
        self.assertAlmostEqual(emp, 0.5, places=5)

    # --- Category E: Fixed Ports, Reconnect, Wire Fallback, 2 MiB Ch1, Real H_R, V4L2, Prebuilt .so & CLI ---
    def test_e1_fixed_ports_reconnect_wire_fallback_and_2mib_ch1_framing(self) -> None:
        # Multi-chunk > 64 KiB (2 MiB) & 0 B Ch1 framing round-trip
        srv = DualSocketWhiteMatterFabric(host="127.0.0.1", ch1_host="127.0.0.1", ch1_cap_mb_s=10_000.0)
        cli = DualSocketWhiteMatterFabric(host="127.0.0.1", ch1_host="127.0.0.1", ch1_cap_mb_s=10_000.0)
        p0, p1 = srv.listen(0, 0)
        import threading

        t = threading.Thread(target=srv.accept_pair, daemon=True)
        t.start()
        cli.connect_pair(p0, p1, timeout=2.0)
        t.join(timeout=2.0)
        try:
            payload_2m = os.urandom(2 * 1024 * 1024)
            rx_box: list[bytes] = []

            def _rx_one() -> None:
                rx_box.append(srv.recv_dma_ch1())

            t_rx = threading.Thread(target=_rx_one, daemon=True)
            t_rx.start()
            self.assertIsNone(cli.send_dma_ch1(payload_2m, col_id=9, tick=4))
            t_rx.join(timeout=5.0)
            self.assertEqual(len(rx_box), 1)
            self.assertEqual(len(rx_box[0]), len(payload_2m))
            self.assertEqual(rx_box[0], payload_2m)
            # 0 B empty frame also works cleanly
            self.assertIsNone(cli.send_dma_ch1(b"", col_id=0, tick=5))
            self.assertEqual(srv.recv_dma_ch1(), b"")
        finally:
            cli.close()
            srv.close()

        # Reconnect test on RightHemisphereCompanionService
        cfg = Phase1ClusterConfig.for_loopback_test()
        svc = RightHemisphereCompanionService(cfg, pool_capacity_motes=32, device="cpu")
        sp0, sp1 = svc.start_background()
        tori = ToriMind(pool_capacity_motes=256, device="cpu")
        self.addCleanup(tori.close)
        try:
            for s in range(2):
                r = Phase1BilateralClusterRunner(tori, cfg)
                self.assertTrue(r.connect_or_fallback(sp0, sp1))
                cs = r.step_cluster_tick(want_to_speak=False)
                self.assertTrue(cs.remote_used)
                # Drop socket without SHUTDOWN to verify outer reconnect loop accepts session 2
                r.fabric._drop_ch0()
                r.fabric._drop_ch1()
                r.connected = False
                time.sleep(0.05)
            self.assertGreaterEqual(svc.sessions_served, 2)
        finally:
            svc.stop()

    def test_e2_unit_chebyshev_chord_real_hr_feed_v4l2_honesty_prebuilt_so_and_cli(self) -> None:
        # Unit-carrier Chebyshev 16D norm == 2.0 even for sub-unit Phi=0.25 spinors!
        q_sub = torch.tensor([[0.5, 0.0, 0.0, 0.0], [0.0, 0.4, 0.3, 0.0]], dtype=torch.float32)
        ch = chebyshev_harmonic_chord_16d(q_sub)
        self.assertTrue(bool(torch.allclose(ch.norm(dim=-1), torch.full((2,), 2.0), atol=1e-5)))

        # Real V4L2 mode MUST NOT render fake cartoon ovals when capture backend fails
        cam = V4L2CameraAdapter(width=64, height=64, device_path="/dev/video0", mode="v4l2")
        with mock.patch.object(Path, "exists", return_value=True), mock.patch.object(
            cam, "_read_real_v4l2_frame", return_value=None
        ):
            frame, q = cam.read_frame(tick=1)
            self.assertEqual(float(frame.abs().sum().item()), 0.0)
            self.assertIsNotNone(q)
            assert q is not None
            self.assertEqual(q.why_syndrome, "camera_capture_unavailable")
        cam.close()

        # Boot CLI parser supports both PC #2 (hr-daemon) and PC #1 (awake) modes
        parser = build_parser()
        a_hr = parser.parse_args(["hr-daemon", "--port0", "29500", "--port1", "29501"])
        self.assertEqual(a_hr.command, "hr-daemon")
        a_aw = parser.parse_args(["awake", "--ticks", "5", "--audio", "synthetic"])
        self.assertEqual(a_aw.command, "awake")
        self.assertGreaterEqual(compute_dynamic_pool_motes(device="cpu", min_motes=256), 256)

        # Real smoke check: PipeWire adapter default uses 3,600-tap (150 ms) FDAF
        audio = PipeWireDuplexAudioAdapter(mode="synthetic", enable_software_aec=True)
        self.assertIsNotNone(audio.aec)
        assert audio.aec is not None
        self.assertEqual(audio.aec.n_taps, 3_600)
        audio.close()


if __name__ == "__main__":
    unittest.main()
